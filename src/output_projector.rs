//! Fullscreen and windowed output projectors.
//!
//! A projector mirrors one source — the program, the preview, a scene, a
//! source or the multiview — onto a monitor or onto a window. Sessions are
//! persisted in the data folder so the command line, the served RPC surface
//! and the GUI all see the same projectors. Rendering reads a real input
//! picture (PPM, BMP or PNG) or composes a real preview pattern and writes
//! real PNG, BMP or MP4 frames with aspect-ratio-preserving framing,
//! optional safe-area guides and an optional on-screen display badge.
//!
//! Everything runs in this process: no external program is started, no
//! frame is synthesised without real pixels behind it, and every written
//! file is checked against the format its name claims.

use crate::disc::R;
use crate::projector_window::{
    ProjectorPicture, ProjectorWindow, ProjectorWindowSpec, WindowStyle,
};
use crate::screen_capture::studio::scene::SceneSet;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The file the projector sessions persist in, under the data folder.
const STATE_FILE_NAME: &str = "output_projector.json";
/// The largest edge a rendered projector frame may carry.
const MAX_CANVAS_EDGE: u32 = disc_library::projector_limits::MAX_PICTURE_EDGE as u32;
/// The largest window edge the program accepts: the edge the renderer can
/// draw, so a window no frame can fill is refused at the door.
const MAX_WINDOW_EDGE: i64 = disc_library::projector_limits::MAX_PICTURE_EDGE;
/// The largest badge the on-screen display carries.
const MAX_BADGE_LEN: usize = disc_library::projector_limits::MAX_BADGE_LEN;
/// The size of the built-in preview pattern.
const PREVIEW_WIDTH: u32 = 1_280;
const PREVIEW_HEIGHT: u32 = 720;

/// The persisted default for the opening mode.
const KEY_DEFAULT_MODE: &str = "output_projector.default_mode";
/// The persisted default for the always-on-top flag.
const KEY_ALWAYS_ON_TOP: &str = "output_projector.always_on_top";
/// The persisted default for save-on-exit.
const KEY_SAVE_ON_EXIT: &str = "output_projector.save_projectors_on_exit";
/// The persisted default for hiding the cursor.
const KEY_HIDE_CURSOR: &str = "output_projector.hide_cursor";
/// The persisted default for aspect-ratio preservation.
const KEY_PRESERVE_ASPECT: &str = "output_projector.preserve_aspect_ratio";
/// The persisted default monitor binding.
const KEY_DEFAULT_MONITOR: &str = "output_projector.default_monitor";
/// The persisted default window width.
const KEY_DEFAULT_WINDOW_WIDTH: &str = "output_projector.default_window_width";
/// The persisted default window height.
const KEY_DEFAULT_WINDOW_HEIGHT: &str = "output_projector.default_window_height";

/// Every persisted `output_projector.*` setting, in request-field order.
const SETTING_FIELDS: [&str; 8] = [
    "default_mode",
    "always_on_top",
    "save_projectors_on_exit",
    "hide_cursor",
    "preserve_aspect_ratio",
    "default_monitor",
    "default_window_width",
    "default_window_height",
];

/// Every action the operation carries.
pub const ACTIONS: [&str; 7] = [
    "targets",
    "open",
    "render_frame",
    "configure",
    "close",
    "close_all",
    "status",
];

// ---------------------------------------------------------------------------
// The picture frame and its budget
// ---------------------------------------------------------------------------

/// One RGBA picture the projector composes.
#[derive(Clone, Debug, PartialEq)]
struct Raster<T> {
    width: u32,
    height: u32,
    pixels: Vec<T>,
}

type Frame = Raster<u8>;

impl<T: Copy + Default> Raster<T> {
    fn new(width: u32, height: u32) -> R<Self> {
        let area = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or("projector frame dimensions overflow".to_owned())?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(area).map_err(|e| e.to_string())?;
        pixels.resize(area, T::default());
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    #[cfg(test)]
    fn get(&self, x: u32, y: u32) -> [T; 4] {
        let offset = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.pixels[offset],
            self.pixels[offset + 1],
            self.pixels[offset + 2],
            self.pixels[offset + 3],
        ]
    }

    fn put(&mut self, x: u32, y: u32, color: [T; 4]) {
        let offset = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        self.pixels[offset..offset + 4].copy_from_slice(&color);
    }
}

/// The picture of a source target.
///
/// The picture is the live one the studio renders when the studio keeps a
/// show; a studio that keeps no show has nothing to show, and the preview
/// pattern stands in for it.
fn source_frame(target: &str) -> R<(Frame, String)> {
    if crate::projector_feed::ProjectorFeed::show_exists() {
        let mut feed = crate::projector_feed::ProjectorFeed::load()?;
        feed.refresh_live_targets(&[target.to_owned()]);
        let picture = feed.raw_picture_for(target)?;
        return Ok((
            Frame {
                width: picture.width,
                height: picture.height,
                pixels: picture.rgba,
            },
            format!("live {target}"),
        ));
    }
    Ok((
        preview_frame(PREVIEW_WIDTH, PREVIEW_HEIGHT)?,
        "preview pattern".to_owned(),
    ))
}

/// Validate a frame's dimensions and in-process byte budget before it is
/// opened or drawn. Shared by settings validation, `open`, and `render_frame`
/// so no dimension accepted at open can be refused at render under the same
/// memory budget.
fn validate_pixel_budget(width: u32, height: u32, budget_bytes: usize) -> R<()> {
    if width == 0 || height == 0 {
        return Err("projector frame dimensions must be positive".to_owned());
    }
    if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "projector frame edge {width}x{height} exceeds the {MAX_CANVAS_EDGE}-pixel limit"
        ));
    }
    let bytes = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(4);
    if bytes > budget_bytes as u64 {
        return Err(format!(
            "projector frame {width}x{height} needs {bytes} bytes, exceeding the {budget_bytes}-byte memory budget"
        ));
    }
    Ok(())
}

/// The byte budget one render may draw under.
///
/// The budget comes directly from the product's R16 memory budget policy:
/// Standard mode keeps resident work within 50% of measured usable host RAM,
/// Performance mode raises it to usable host RAM, YOLO mode removes the cap,
/// and explicit `memory_budget` ceiling caps (`ceiling_bytes`) are honored
/// verbatim.
fn default_operation_budget_bytes() -> usize {
    let policy = crate::memory_budget::shared_system_policy();
    let ceiling = policy.system_ceiling();
    usize::try_from(ceiling).unwrap_or(usize::MAX)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// Reject `.` and `..` components in a supplied path.
///
/// A path that walks out of the folder it was given, or one that steps
/// through the folder it was given, is refused before it reaches the disk.
fn reject_path_traversal(path: &Path, label: &str) -> R<()> {
    for component in path.components() {
        match component {
            Component::Normal(_) | Component::Prefix(_) | Component::RootDir => {}
            Component::CurDir => {
                return Err(format!("{label} must not contain '.'"));
            }
            Component::ParentDir => {
                return Err(format!("{label} must not contain '..'"));
            }
        }
    }
    Ok(())
}

/// Validate a supplied input picture path: non-empty, no traversal, and a
/// real file once symlinks are resolved.
fn validate_source_path(path: &Path) -> R<std::path::PathBuf> {
    if path.as_os_str().is_empty() {
        return Err("source_path is empty".to_owned());
    }
    reject_path_traversal(path, "source_path")?;
    let root = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("source_path: {e}"))?
            .join(path)
    };
    let canonical =
        fs::canonicalize(&root).map_err(|e| format!("source_path {}: {e}", root.display()))?;
    if !canonical.is_file() {
        return Err(format!("source_path {} is not a file", canonical.display()));
    }
    Ok(canonical)
}

/// Validate a supplied output path.
///
/// The path names a real file: a link is refused whatever it points at, a
/// dangling link included; a file that is already there is kept unless the
/// caller asked for it to be replaced; and the folder the file sits in
/// must be a real folder, because the write goes through a temporary file
/// beside it.
fn validate_output_writable(path: &Path, overwrite: bool) -> R<std::path::PathBuf> {
    if path.as_os_str().is_empty() {
        return Err("output is empty".to_owned());
    }
    reject_path_traversal(path, "output")?;
    let target = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("output: {e}"))?
            .join(path)
    };
    match fs::symlink_metadata(&target) {
        Ok(metadata) => {
            let is_reparse_link = {
                #[cfg(windows)]
                {
                    use std::os::windows::fs::MetadataExt;
                    (metadata.file_attributes() & 0x0400) != 0
                }
                #[cfg(not(windows))]
                {
                    false
                }
            };
            if metadata.file_type().is_symlink() || is_reparse_link {
                return Err(format!("output {} is a symbolic link", target.display()));
            }
            if metadata.is_dir() {
                return Err(format!("output {} is a directory", target.display()));
            }
            if !overwrite {
                return Err(format!(
                    "output {} already exists; pass overwrite to replace it",
                    target.display()
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("cannot read {}: {error}", target.display())),
    }
    let parent = target
        .parent()
        .ok_or_else(|| format!("output {} names no folder", target.display()))?;
    let canonical_parent =
        fs::canonicalize(parent).map_err(|e| format!("output folder {}: {e}", parent.display()))?;
    if !canonical_parent.is_dir() {
        return Err(format!(
            "output folder {} is not a folder",
            canonical_parent.display()
        ));
    }
    let name = target
        .file_name()
        .ok_or_else(|| format!("output {} names no file", target.display()))?;
    Ok(canonical_parent.join(name))
}

/// The name of the temporary file a write goes through.
///
/// The name carries the process and a counter, so two writers in the same
/// folder never share one temporary file.
fn temporary_file_name(name: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".{name}.{}.{counter}.tmp", std::process::id())
}

/// The path of the temporary file a write goes through, beside its
/// target.
fn temporary_path(path: &Path) -> std::path::PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().unwrap_or_default();
    parent.join(temporary_file_name(&name.to_string_lossy()))
}

/// Write bytes to a path without leaving a half-written file behind.
///
/// The bytes go to a temporary file beside the target and are renamed over
/// it, so a reader either sees the old file or the new one. A write that
/// fails leaves the target as it was and takes the temporary file with it.
fn write_file_atomic(path: &Path, bytes: &[u8]) -> R<()> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("{} names no folder", path.display()))?;
    let name = path
        .file_name()
        .ok_or_else(|| format!("{} names no file", path.display()))?;
    let temporary = parent.join(temporary_file_name(&name.to_string_lossy()));
    let result = (|| -> R<()> {
        fs::write(&temporary, bytes)
            .map_err(|e| format!("cannot write {}: {e}", temporary.display()))?;
        fs::rename(&temporary, path)
            .map_err(|e| format!("cannot replace {}: {e}", path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

/// Refuse a value outside a fixed list, naming the whole list in the error.
fn format_enum(label: &str, value: &str, allowed: &[&str]) -> R<String> {
    if allowed.contains(&value) {
        return Ok(value.to_owned());
    }
    Err(format!(
        "Unsupported {label}. Supported: {}",
        allowed.join(", ")
    ))
}

// ---------------------------------------------------------------------------
// PNG decoding (RFC 1951 deflate, RFC 2083 PNG)
// ---------------------------------------------------------------------------

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const PNG_MAX_CHUNKS: usize = 8_192;
/// The extra bits each length code 257..=285 carries (RFC 1951 3.2.5).
const PNG_LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// The base length each length code 257..=285 starts from.
const PNG_LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
/// The extra bits each distance code 0..=29 carries (RFC 1951 3.2.5).
const PNG_DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The base distance each distance code 0..=29 starts from.
const PNG_DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

fn be_u32(bytes: &[u8]) -> R<u32> {
    if bytes.len() < 4 {
        return Err("projector picture is truncated".to_owned());
    }
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn chunk_name(bytes: &[u8; 4]) -> &'static str {
    match bytes {
        b"IHDR" => "IHDR",
        b"PLTE" => "PLTE",
        b"tRNS" => "tRNS",
        b"IDAT" => "IDAT",
        b"IEND" => "IEND",
        _ => "unknown",
    }
}

fn crc32_chunk(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (index, entry) in table.iter_mut().enumerate() {
        let mut value = index as u32;
        for _ in 0..8 {
            value = if value & 1 != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
        }
        *entry = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for byte in kind.iter().chain(data.iter()) {
        crc = table[((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn try_grow(buffer: &mut Vec<u8>, additional: usize) -> R<()> {
    let budget = default_operation_budget_bytes();
    if buffer.len().saturating_add(additional) > budget {
        return Err(format!(
            "projector picture exceeds the {budget}-byte budget"
        ));
    }
    buffer.reserve(additional);
    Ok(())
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    fn bits(&mut self, count: usize) -> R<u32> {
        let mut value = 0u32;
        for position in 0..count {
            let byte = (self.bit + position) / 8;
            let byte_value = *self
                .bytes
                .get(byte)
                .ok_or("projector picture stream ended inside a code".to_owned())?;
            value |= u32::from((byte_value >> ((self.bit + position) % 8)) & 1) << position;
        }
        self.bit += count;
        Ok(value)
    }

    fn align(&mut self) {
        self.bit = (self.bit + 7) / 8 * 8;
    }
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in bytes {
        s1 = (s1 + u32::from(byte)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// A canonical Huffman code: how many codes each length holds, each length's
/// starting canonical code, where each length's symbols begin, and the symbols
/// themselves ordered by length.
struct HuffmanCode {
    counts: [u16; 16],
    bases: [u32; 16],
    offsets: [u16; 16],
    symbols: Vec<u16>,
}

fn huffman_build(lengths: &[u8]) -> R<HuffmanCode> {
    let mut counts = [0u16; 16];
    for &length in lengths {
        let len = usize::from(length);
        if len >= counts.len() {
            return Err("projector picture Huffman code length is out of range".to_owned());
        }
        if len != 0 {
            counts[len] += 1;
        }
    }
    let mut left = 1i32;
    for &count in &counts[1..16] {
        left <<= 1;
        left -= i32::from(count);
        if left < 0 {
            return Err("projector picture Huffman table is oversubscribed".to_owned());
        }
    }
    let mut bases = [0u32; 16];
    let mut offsets = [0u16; 16];
    let mut next_code = 0u32;
    let mut total = 0u16;
    for length in 1..16 {
        bases[length] = next_code;
        next_code = (next_code + u32::from(counts[length])) << 1;
        offsets[length] = total;
        total = total
            .checked_add(counts[length])
            .ok_or_else(|| "projector picture Huffman table overflows".to_owned())?;
    }
    let mut symbols = vec![0u16; usize::from(total)];
    let mut cursor = offsets;
    for (symbol, &length) in lengths.iter().enumerate() {
        if length != 0 {
            let len = usize::from(length);
            symbols[usize::from(cursor[len])] = symbol as u16;
            cursor[len] += 1;
        }
    }
    Ok(HuffmanCode {
        counts,
        bases,
        offsets,
        symbols,
    })
}

/// Decode one canonical Huffman symbol, reading bits most-significant first.
fn huffman_decode(reader: &mut BitReader, code: &HuffmanCode) -> R<u16> {
    let mut value = 0u32;
    for length in 1..=15usize {
        value = (value << 1) | reader.bits(1)?;
        let span = u32::from(code.counts[length]);
        if span > 0 && value >= code.bases[length] && value - code.bases[length] < span {
            let index = usize::from(code.offsets[length]) + (value - code.bases[length]) as usize;
            return Ok(*code
                .symbols
                .get(index)
                .ok_or("projector picture Huffman table is truncated".to_owned())?);
        }
    }
    Err("projector picture contains an invalid Huffman code".to_owned())
}

/// Read the code-length table of a dynamic block and build the literal and
/// distance trees it describes.
fn read_dynamic_trees(reader: &mut BitReader) -> R<(HuffmanCode, HuffmanCode)> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = 257 + reader.bits(5)? as usize;
    let hdist = 1 + reader.bits(5)? as usize;
    let hclen = 4 + reader.bits(4)? as usize;
    let mut code_lengths = [0u8; 19];
    for index in 0..hclen {
        code_lengths[ORDER[index]] = reader.bits(3)? as u8;
    }
    let cl_code = huffman_build(&code_lengths)?;
    let mut lengths = vec![0u8; hlit + hdist];
    let mut pos = 0usize;
    while pos < lengths.len() {
        let symbol = huffman_decode(reader, &cl_code)?;
        match symbol {
            0..=15 => {
                lengths[pos] = symbol as u8;
                pos += 1;
            }
            16 => {
                if pos == 0 {
                    return Err(
                        "projector picture repeats a code length before one exists".to_owned()
                    );
                }
                let previous = lengths[pos - 1];
                let repeat = 3 + reader.bits(2)? as usize;
                for _ in 0..repeat {
                    if pos >= lengths.len() {
                        return Err("projector picture code length table is too long".to_owned());
                    }
                    lengths[pos] = previous;
                    pos += 1;
                }
            }
            17 => {
                let repeat = 3 + reader.bits(3)? as usize;
                for _ in 0..repeat {
                    if pos >= lengths.len() {
                        return Err("projector picture code length table is too long".to_owned());
                    }
                    lengths[pos] = 0;
                    pos += 1;
                }
            }
            18 => {
                let repeat = 11 + reader.bits(7)? as usize;
                for _ in 0..repeat {
                    if pos >= lengths.len() {
                        return Err("projector picture code length table is too long".to_owned());
                    }
                    lengths[pos] = 0;
                    pos += 1;
                }
            }
            _ => {
                return Err("projector picture contains an unknown code-length symbol".to_owned());
            }
        }
    }
    Ok((
        huffman_build(&lengths[..hlit])?,
        huffman_build(&lengths[hlit..])?,
    ))
}

fn fixed_literal_code() -> HuffmanCode {
    let mut lengths = [0u8; 288];
    for (symbol, length) in lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    huffman_build(&lengths).expect("fixed literal Huffman table is valid")
}

fn fixed_distance_code() -> HuffmanCode {
    huffman_build(&[5u8; 30]).expect("fixed distance Huffman table is valid")
}

/// Inflate one RFC 1950 zlib stream (2-byte header, RFC 1951 DEFLATE blocks,
/// and 4-byte Adler-32 trailer) into the raw PNG scanline bytes.
fn inflate(data: &[u8], budget_bytes: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("projector picture zlib stream is truncated".to_owned());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err("projector picture zlib compression method is unsupported".to_owned());
    }
    if (cmf >> 4) > 7 {
        return Err("projector picture zlib window size is unsupported".to_owned());
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("projector picture zlib header check failed".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("projector picture zlib preset dictionary is unsupported".to_owned());
    }
    let deflate = &data[2..];
    let mut reader = BitReader::new(deflate);
    let mut out = Vec::new();
    loop {
        let final_block = reader.bits(1)? == 1;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                let byte_offset = reader.bit / 8;
                if byte_offset + 4 > deflate.len() {
                    return Err("projector picture stored block is truncated".to_owned());
                }
                let length = u16::from_le_bytes([deflate[byte_offset], deflate[byte_offset + 1]]);
                let complement =
                    u16::from_le_bytes([deflate[byte_offset + 2], deflate[byte_offset + 3]]);
                if length != !complement {
                    return Err("projector picture stored block is corrupt".to_owned());
                }
                let block_start = byte_offset + 4;
                let block_end = block_start + usize::from(length);
                if block_end > deflate.len() {
                    return Err("projector picture stored block is truncated".to_owned());
                }
                if out.len().saturating_add(usize::from(length)) > budget_bytes {
                    return Err(format!(
                        "projector picture exceeds the {budget_bytes}-byte budget"
                    ));
                }
                out.extend_from_slice(&deflate[block_start..block_end]);
                reader.bit = block_end * 8;
            }
            1 | 2 => {
                let (literal, distance) = if kind == 1 {
                    (fixed_literal_code(), fixed_distance_code())
                } else {
                    read_dynamic_trees(&mut reader)?
                };
                loop {
                    let symbol = huffman_decode(&mut reader, &literal)?;
                    match symbol {
                        0..=255 => {
                            if out.len().saturating_add(1) > budget_bytes {
                                return Err(format!(
                                    "projector picture exceeds the {budget_bytes}-byte budget"
                                ));
                            }
                            out.push(symbol as u8);
                        }
                        256 => break,
                        length_symbol => {
                            let index =
                                usize::from(length_symbol).checked_sub(257).ok_or_else(|| {
                                    "projector picture carries an unknown length code".to_owned()
                                })?;
                            if index >= PNG_LENGTH_EXTRA.len() {
                                return Err(
                                    "projector picture carries an unknown length code".to_owned()
                                );
                            }
                            let length = u32::from(PNG_LENGTH_BASE[index])
                                + reader.bits(usize::from(PNG_LENGTH_EXTRA[index]))?;
                            let distance_symbol = huffman_decode(&mut reader, &distance)?;
                            let distance_index = usize::from(distance_symbol);
                            if distance_index >= PNG_DISTANCE_EXTRA.len() {
                                return Err(
                                    "projector picture carries an unknown distance code".to_owned()
                                );
                            }
                            let distance = u32::from(PNG_DISTANCE_BASE[distance_index])
                                + reader.bits(usize::from(PNG_DISTANCE_EXTRA[distance_index]))?;
                            if distance == 0 || distance as usize > out.len() {
                                return Err(
                                    "projector picture distance reaches before the picture"
                                        .to_owned(),
                                );
                            }
                            if out.len().saturating_add(length as usize) > budget_bytes {
                                return Err(format!(
                                    "projector picture exceeds the {budget_bytes}-byte budget"
                                ));
                            }
                            out.reserve(length as usize);
                            let start = out.len() - distance as usize;
                            for offset in 0..length as usize {
                                let byte = out[start + offset];
                                out.push(byte);
                            }
                        }
                    }
                }
            }
            _ => return Err("projector picture carries an unknown block type".to_owned()),
        }
        if final_block {
            break;
        }
    }
    reader.align();
    let trailer = reader.bit / 8;
    if trailer + 4 > deflate.len() {
        return Err("projector picture zlib checksum is truncated".to_owned());
    }
    let expected_adler = u32::from_be_bytes([
        deflate[trailer],
        deflate[trailer + 1],
        deflate[trailer + 2],
        deflate[trailer + 3],
    ]);
    if adler32(&out) != expected_adler {
        return Err("projector picture zlib checksum does not match".to_owned());
    }
    Ok(out)
}

/// Decode PNG bytes into an RGBA frame.
fn decode_png(data: &[u8]) -> R<Frame> {
    png_raster(data, |s| (s >> 8) as u8)
}

fn png_raster<T: Copy + Default>(data: &[u8], convert: fn(u16) -> T) -> R<Raster<T>> {
    if data.len() < 8 || data[..8] != PNG_SIGNATURE {
        return Err("projector picture is not a PNG".to_owned());
    }
    let mut offset = 8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color = 0u8;
    let mut interlace = 0u8;
    let mut compression = 0u8;
    let mut filter = 0u8;
    let mut palette = Vec::new();
    let mut transparency = None;
    let mut compressed = Vec::new();
    let mut ended = false;
    for _ in 0..PNG_MAX_CHUNKS {
        if offset + 12 > data.len() {
            return Err("projector picture PNG is truncated".to_owned());
        }
        let length = be_u32(&data[offset..])? as usize;
        let kind = [
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ];
        let name = chunk_name(&kind);
        if offset + 12 + length > data.len() {
            return Err("projector picture PNG chunk is truncated".to_owned());
        }
        let payload = &data[offset + 8..offset + 8 + length];
        let expected_crc = be_u32(&data[offset + 8 + length..])?;
        if crc32_chunk(&kind, payload) != expected_crc {
            return Err(format!("projector picture PNG {name} CRC does not match"));
        }
        match name {
            "IHDR" => {
                if length != 13 {
                    return Err("projector picture PNG IHDR has the wrong length".to_owned());
                }
                width = be_u32(payload)?;
                height = be_u32(&payload[4..])?;
                depth = payload[8];
                color = payload[9];
                compression = payload[10];
                filter = payload[11];
                interlace = payload[12];
                if width == 0 || height == 0 {
                    return Err("projector picture PNG carries a zero dimension".to_owned());
                }
            }
            "PLTE" => {
                if length % 3 != 0 || length > 768 {
                    return Err("projector picture PNG palette is malformed".to_owned());
                }
                palette = payload.to_vec();
            }
            "tRNS" => {
                transparency = Some(payload.to_vec());
            }
            "IDAT" => {
                try_grow(&mut compressed, length)?;
                compressed.extend_from_slice(payload);
            }
            "IEND" => {
                ended = true;
                break;
            }
            _ => {}
        }
        offset += 12 + length;
    }
    if !ended || width == 0 || height == 0 {
        return Err("projector picture PNG is missing IHDR or IEND".to_owned());
    }
    if compression != 0 || filter != 0 {
        return Err("projector picture PNG uses an unsupported compression or filter".to_owned());
    }
    if interlace > 1 {
        return Err("projector picture PNG uses an unsupported interlace method".to_owned());
    }
    let channels = match color {
        0 => 1u8,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("projector picture PNG colour type is unsupported".to_owned()),
    };
    if color == 3 && palette.is_empty() {
        return Err("projector picture PNG indexed image is missing PLTE".to_owned());
    }
    let allowed_depths: &[u8] = match color {
        0 => &[1, 2, 4, 8, 16],
        3 => &[1, 2, 4, 8],
        _ => &[8, 16],
    };
    if !allowed_depths.contains(&depth) {
        return Err(format!(
            "projector picture PNG depth {depth} is unsupported for colour type {color}"
        ));
    }
    let budget = default_operation_budget_bytes();
    validate_pixel_budget(width, height, budget)?;
    let filter_overhead = if interlace == 0 {
        height as usize
    } else {
        (height as usize).saturating_mul(2)
    };
    let raw = inflate(&compressed, budget.saturating_add(filter_overhead))?;
    // Every pixel appears once, including in an interlaced image. Check this
    // lower bound before allocating a canvas for a truncated source.
    let bits = u64::from(width) * u64::from(height) * u64::from(channels) * u64::from(depth);
    if bits.div_ceil(8) > raw.len() as u64 {
        return Err("projector picture PNG pixel data is truncated".to_owned());
    }
    let bpp = (usize::from(channels) * usize::from(depth))
        .div_ceil(8)
        .max(1);
    let mut frame = Raster::new(width, height)?;
    let mut input = 0usize;
    if interlace == 0 {
        let stride = (width as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
        let expected_raw = (stride + 1)
            .checked_mul(height as usize)
            .ok_or_else(|| "projector picture PNG dimensions overflow".to_owned())?;
        if raw.len() < expected_raw {
            return Err("projector picture PNG pixel data is truncated".to_owned());
        }
        let mut previous = vec![0u8; stride];
        let mut current = vec![0u8; stride];
        for y in 0..height {
            let filter_kind = raw[input];
            input += 1;
            current.copy_from_slice(&raw[input..input + stride]);
            input += stride;
            defilter(filter_kind, &mut current, &previous, bpp)?;
            for x in 0..width {
                frame.put(
                    x,
                    y,
                    decode_png_sample(
                        &current,
                        x,
                        color,
                        channels,
                        depth,
                        &palette,
                        transparency.as_deref(),
                    )?
                    .map(convert),
                );
            }
            previous.copy_from_slice(&current);
        }
    } else {
        const ADAM7: [(u32, u32, u32, u32); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        for (x0, y0, dx, dy) in ADAM7 {
            if x0 >= width || y0 >= height {
                continue;
            }
            let pass_w = (width - x0).div_ceil(dx);
            let pass_h = (height - y0).div_ceil(dy);
            let stride = (pass_w as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
            let pass_bytes = (stride + 1)
                .checked_mul(pass_h as usize)
                .ok_or_else(|| "projector picture PNG dimensions overflow".to_owned())?;
            if input.saturating_add(pass_bytes) > raw.len() {
                return Err("projector picture PNG pixel data is truncated".to_owned());
            }
            let mut previous = vec![0u8; stride];
            let mut current = vec![0u8; stride];
            for py in 0..pass_h {
                let filter_kind = raw[input];
                input += 1;
                current.copy_from_slice(&raw[input..input + stride]);
                input += stride;
                defilter(filter_kind, &mut current, &previous, bpp)?;
                let y = y0 + py * dy;
                for px in 0..pass_w {
                    frame.put(
                        x0 + px * dx,
                        y,
                        decode_png_sample(
                            &current,
                            px,
                            color,
                            channels,
                            depth,
                            &palette,
                            transparency.as_deref(),
                        )?
                        .map(convert),
                    );
                }
                previous.copy_from_slice(&current);
            }
        }
    }
    Ok(frame)
}

/// Read one pixel out of a defiltered PNG row.
fn decode_png_sample(
    row: &[u8],
    x: u32,
    color: u8,
    channels: u8,
    depth: u8,
    palette: &[u8],
    transparency: Option<&[u8]>,
) -> R<[u16; 4]> {
    let d = usize::from(depth);
    let c = usize::from(channels);
    let read_bits = |bit: usize, bits: usize| -> R<u32> {
        if bits == 8 || bits == 16 {
            let bytes = row
                .get(bit / 8..(bit + bits) / 8)
                .ok_or("Truncated PNG sample")?;
            return Ok(if bits == 8 {
                bytes[0] as u32
            } else {
                u16::from_be_bytes([bytes[0], bytes[1]]) as u32
            });
        }
        let mut value = 0u32;
        for b in 0..bits {
            let position = bit + b;
            let source = *row
                .get(position / 8)
                .ok_or("projector picture PNG sample is truncated".to_owned())?;
            value = (value << 1) | u32::from((source >> (7 - (position % 8))) & 1);
        }
        Ok(value)
    };
    let scale = |value: u32, bits: u32| (value * (65535 / ((1 << bits) - 1))) as u16;
    let base = x as usize * c * d;
    match color {
        0 => {
            let value = read_bits(base, d)?;
            let gray = scale(value, u32::from(depth));
            let alpha = transparency
                .map(|values| {
                    if values.len() == 2
                        && u32::from(u16::from_be_bytes([values[0], values[1]])) == value
                    {
                        0
                    } else {
                        u16::MAX
                    }
                })
                .unwrap_or(u16::MAX);
            Ok([gray, gray, gray, alpha])
        }
        2 => {
            let r_raw = read_bits(base, d)?;
            let g_raw = read_bits(base + d, d)?;
            let b_raw = read_bits(base + 2 * d, d)?;
            let alpha = transparency
                .map(|values| {
                    if values.len() == 6
                        && u32::from(u16::from_be_bytes([values[0], values[1]])) == r_raw
                        && u32::from(u16::from_be_bytes([values[2], values[3]])) == g_raw
                        && u32::from(u16::from_be_bytes([values[4], values[5]])) == b_raw
                    {
                        0
                    } else {
                        u16::MAX
                    }
                })
                .unwrap_or(u16::MAX);
            Ok([
                scale(r_raw, u32::from(depth)),
                scale(g_raw, u32::from(depth)),
                scale(b_raw, u32::from(depth)),
                alpha,
            ])
        }
        3 => {
            let index = read_bits(base, d)? as usize;
            let start = index * 3;
            if start + 2 >= palette.len() {
                return Err("projector picture PNG palette index is outside the palette".to_owned());
            }
            let alpha = transparency
                .and_then(|values| values.get(index).copied())
                .unwrap_or(255);
            Ok([
                palette[start],
                palette[start + 1],
                palette[start + 2],
                alpha,
            ]
            .map(crate::scene_transitions::lift8))
        }
        4 => {
            let gray = scale(read_bits(base, d)?, u32::from(depth));
            let alpha = scale(read_bits(base + d, d)?, u32::from(depth));
            Ok([gray, gray, gray, alpha])
        }
        6 => {
            let r = scale(read_bits(base, d)?, u32::from(depth));
            let g = scale(read_bits(base + d, d)?, u32::from(depth));
            let b = scale(read_bits(base + 2 * d, d)?, u32::from(depth));
            let a = scale(read_bits(base + 3 * d, d)?, u32::from(depth));
            Ok([r, g, b, a])
        }
        _ => Err("projector picture PNG colour type is unsupported".to_owned()),
    }
}

fn defilter(kind: u8, current: &mut [u8], previous: &[u8], bpp: usize) -> R<()> {
    let stride = current.len();
    match kind {
        0 => {}
        1 => {
            for x in bpp..stride {
                current[x] = current[x].wrapping_add(current[x - bpp]);
            }
        }
        2 => {
            for x in 0..stride {
                current[x] = current[x].wrapping_add(previous[x]);
            }
        }
        3 => {
            for x in 0..stride {
                let left = if x >= bpp {
                    u32::from(current[x - bpp])
                } else {
                    0
                };
                let up = u32::from(previous[x]);
                current[x] = current[x].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for x in 0..stride {
                let left = if x >= bpp {
                    u32::from(current[x - bpp])
                } else {
                    0
                };
                let up = u32::from(previous[x]);
                let up_left = if x >= bpp {
                    u32::from(previous[x - bpp])
                } else {
                    0
                };
                current[x] = current[x].wrapping_add(paeth_predictor(left, up, up_left) as u8);
            }
        }
        _ => {
            return Err(format!(
                "projector picture PNG row filter {kind} is unsupported"
            ))
        }
    }
    Ok(())
}

fn paeth_predictor(left: u32, up: u32, up_left: u32) -> u32 {
    let (left, up, up_left) = (i64::from(left), i64::from(up), i64::from(up_left));
    let p = left + up - up_left;
    let pa = (p - left).abs();
    let pb = (p - up).abs();
    let pc = (p - up_left).abs();
    if pa <= pb && pa <= pc {
        left as u32
    } else if pb <= pc {
        up as u32
    } else {
        up_left as u32
    }
}

// ---------------------------------------------------------------------------
// PPM reading
// ---------------------------------------------------------------------------

fn read_ppm_bytes(data: &[u8], path: &Path) -> R<Frame> {
    ppm_raster(data, path, 255, |v| v as u8)
}

fn ppm_raster<T: Copy + Default + Send>(
    data: &[u8],
    path: &Path,
    full: u32,
    convert: fn(u32) -> T,
) -> R<Raster<T>> {
    fn is_ppm_ws(byte: u8) -> bool {
        matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
    }
    fn skip_ws_and_comments(data: &[u8], cursor: &mut usize) {
        loop {
            while *cursor < data.len() && is_ppm_ws(data[*cursor]) {
                *cursor += 1;
            }
            if *cursor < data.len() && data[*cursor] == b'#' {
                while *cursor < data.len() && data[*cursor] != b'\n' && data[*cursor] != b'\r' {
                    *cursor += 1;
                }
                if *cursor < data.len() {
                    *cursor += 1;
                }
            } else {
                break;
            }
        }
    }
    fn token(data: &[u8], cursor: &mut usize) -> R<String> {
        skip_ws_and_comments(data, cursor);
        let start = *cursor;
        while *cursor < data.len() && !is_ppm_ws(data[*cursor]) && data[*cursor] != b'#' {
            *cursor += 1;
        }
        if start == *cursor {
            return Err("projector picture PPM is truncated".to_owned());
        }
        String::from_utf8(data[start..*cursor].to_vec())
            .map_err(|_| "projector picture PPM carries invalid header text".to_owned())
    }
    let mut cursor = 0usize;
    let magic = token(data, &mut cursor)?;
    if magic != "P6" {
        return Err(format!(
            "{}: unsupported PPM magic {magic}; expected P6",
            path.display()
        ));
    }
    let width: u32 = token(data, &mut cursor)?
        .parse()
        .map_err(|_| "projector picture PPM width is invalid".to_owned())?;
    let height: u32 = token(data, &mut cursor)?
        .parse()
        .map_err(|_| "projector picture PPM height is invalid".to_owned())?;
    let maxval: u32 = token(data, &mut cursor)?
        .parse()
        .map_err(|_| "projector picture PPM maximum value is invalid".to_owned())?;
    if maxval == 0 || maxval > 65_535 {
        return Err(format!(
            "{}: projector picture PPM maximum value {maxval} is out of range (1..=65535)",
            path.display()
        ));
    }
    // Per Netpbm P6, consume exactly ONE whitespace delimiter byte after maxval
    // (or an immediately attached `#...\n` header comment whose line ending acts
    // as that single delimiter) so binary pixels starting with 0x09/0x0A/0x0B/
    // 0x0C/0x0D/0x20 or `#` (0x23) are never consumed as header whitespace.
    if cursor >= data.len() {
        return Err("projector picture PPM header is truncated before pixel data".to_owned());
    }
    if data[cursor] == b'#' {
        while cursor < data.len() && data[cursor] != b'\n' && data[cursor] != b'\r' {
            cursor += 1;
        }
        if cursor >= data.len() {
            return Err("projector picture PPM header comment is unterminated".to_owned());
        }
        cursor += 1;
    } else if is_ppm_ws(data[cursor]) {
        cursor += 1;
    } else {
        return Err(
            "projector picture PPM header is missing whitespace before pixel data".to_owned(),
        );
    }
    if width == 0 || height == 0 {
        return Err("projector picture PPM carries a zero dimension".to_owned());
    }
    validate_pixel_budget(width, height, default_operation_budget_bytes())?;
    let bytes_per_sample: usize = if maxval > 255 { 2 } else { 1 };
    let bytes_per_pixel = bytes_per_sample * 3;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "projector picture PPM dimensions overflow".to_owned())?;
    let required = pixel_count
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "projector picture PPM pixel data size overflows".to_owned())?;
    if data.len().saturating_sub(cursor) < required {
        return Err("projector picture PPM pixel data is truncated".to_owned());
    }
    let raster = &data[cursor..cursor + required];
    let mut frame = Raster::new(width, height)?;
    let workers = crate::projector_window::projector_worker_count(height as usize, pixel_count);
    let dst_row_bytes = width as usize * 4;
    let src_row_bytes = width as usize * bytes_per_pixel;
    let scale_sample =
        move |sample: u32| convert((sample.min(maxval) * full + maxval / 2) / maxval);
    crate::projector_window::run_row_bands(
        &mut frame.pixels,
        dst_row_bytes,
        height as usize,
        workers,
        |start_y, band| {
            for (local_y, dst_row) in band.chunks_exact_mut(dst_row_bytes).enumerate() {
                let y = start_y + local_y;
                let src_row = &raster[y * src_row_bytes..(y + 1) * src_row_bytes];
                if bytes_per_sample == 1 {
                    for (dst, src) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(3)) {
                        dst[0] = scale_sample(u32::from(src[0]));
                        dst[1] = scale_sample(u32::from(src[1]));
                        dst[2] = scale_sample(u32::from(src[2]));
                        dst[3] = convert(full);
                    }
                } else {
                    for (dst, src) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(6)) {
                        let r = u16::from_be_bytes([src[0], src[1]]);
                        let g = u16::from_be_bytes([src[2], src[3]]);
                        let b = u16::from_be_bytes([src[4], src[5]]);
                        dst[0] = scale_sample(u32::from(r));
                        dst[1] = scale_sample(u32::from(g));
                        dst[2] = scale_sample(u32::from(b));
                        dst[3] = convert(full);
                    }
                }
            }
        },
    );
    Ok(frame)
}

// ---------------------------------------------------------------------------
// BMP decoding and encoding
// ---------------------------------------------------------------------------

const BMP_HEADER: usize = 54;

fn decode_bmp_bytes(data: &[u8], path: &Path) -> R<Frame> {
    if data.len() < BMP_HEADER {
        return Err(format!("{}: BMP header is truncated", path.display()));
    }
    if &data[..2] != b"BM" {
        return Err(format!("{}: BMP signature is missing", path.display()));
    }
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let header_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]) as usize;
    if header_size < 40 {
        return Err(format!(
            "{}: BMP header size {header_size} is unsupported",
            path.display()
        ));
    }
    let min_offset = 14usize
        .checked_add(header_size)
        .ok_or_else(|| format!("{}: BMP header size overflows", path.display()))?;
    if pixel_offset < min_offset || pixel_offset > data.len() {
        return Err(format!(
            "{}: BMP pixel offset {pixel_offset} is invalid (header ends at {min_offset})",
            path.display()
        ));
    }
    let width = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let planes = u16::from_le_bytes([data[26], data[27]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if planes != 1 {
        return Err(format!(
            "{}: BMP plane count {planes} is unsupported",
            path.display()
        ));
    }
    if compression != 0 {
        return Err(format!(
            "{}: BMP compression {compression} is unsupported; expected BI_RGB",
            path.display()
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "{}: BMP depth {bpp} is unsupported",
            path.display()
        ));
    }
    if width <= 0 || height == 0 {
        return Err(format!(
            "{}: BMP dimensions {width}x{height} are unsupported",
            path.display()
        ));
    }
    let top_down = height < 0;
    let width = width as u32;
    let height = height.unsigned_abs();
    let channels = usize::from(bpp) / 8;
    let stride = (width as usize * channels + 3) / 4 * 4;
    validate_pixel_budget(width, height, default_operation_budget_bytes())?;
    let required = stride
        .checked_mul(height as usize)
        .and_then(|bytes| pixel_offset.checked_add(bytes))
        .ok_or_else(|| format!("{}: BMP pixel data size overflows", path.display()))?;
    if data.len() < required {
        return Err(format!("{}: BMP pixel data is truncated", path.display()));
    }
    let mut frame = Frame::new(width, height)?;
    let workers = crate::projector_window::projector_worker_count(
        height as usize,
        width as usize * height as usize,
    );
    let dst_row_bytes = width as usize * 4;
    crate::projector_window::run_row_bands(
        &mut frame.pixels,
        dst_row_bytes,
        height as usize,
        workers,
        |start_y, band| {
            for (local_y, dst_row) in band.chunks_exact_mut(dst_row_bytes).enumerate() {
                let row = (start_y + local_y) as u32;
                let source_row = if top_down { row } else { height - 1 - row };
                let base = pixel_offset + source_row as usize * stride;
                for x in 0..width as usize {
                    let pixel = base + x * channels;
                    let dst = x * 4;
                    dst_row[dst] = data[pixel + 2];
                    dst_row[dst + 1] = data[pixel + 1];
                    dst_row[dst + 2] = data[pixel];
                    dst_row[dst + 3] = if channels == 4 { data[pixel + 3] } else { 255 };
                }
            }
        },
    );
    Ok(frame)
}

/// Encode an RGBA frame as a 24-bit bottom-up BMP using bounded multicore row bands.
fn encode_bmp(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let workers = crate::projector_window::projector_worker_count(
        height as usize,
        width as usize * height as usize,
    );
    encode_bmp_with_workers(width, height, rgba, workers)
}

fn encode_bmp_with_workers(width: u32, height: u32, rgba: &[u8], workers: usize) -> Vec<u8> {
    let row_bytes = (width as usize * 3 + 3) / 4 * 4;
    let pixel_bytes = row_bytes * height as usize;
    let file_size = 14 + 40 + pixel_bytes;
    let mut out = vec![0u8; file_size];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[6..10].copy_from_slice(&0u32.to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(height as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[30..34].copy_from_slice(&0u32.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out[38..42].copy_from_slice(&0i32.to_le_bytes());
    out[42..46].copy_from_slice(&0i32.to_le_bytes());
    out[46..50].copy_from_slice(&0u32.to_le_bytes());
    out[50..54].copy_from_slice(&0u32.to_le_bytes());
    let src_row_bytes = width as usize * 4;
    let h = height as usize;
    crate::projector_window::run_row_bands(
        &mut out[54..],
        row_bytes,
        h,
        workers,
        |start_dst_row, band| {
            for (local_row, dst_row) in band.chunks_exact_mut(row_bytes).enumerate() {
                let dst_idx = start_dst_row + local_row;
                let src_y = h - 1 - dst_idx;
                let src_row = &rgba[src_y * src_row_bytes..(src_y + 1) * src_row_bytes];
                for x in 0..width as usize {
                    let s = x * 4;
                    let d = x * 3;
                    dst_row[d] = src_row[s + 2];
                    dst_row[d + 1] = src_row[s + 1];
                    dst_row[d + 2] = src_row[s];
                }
            }
        },
    );
    out
}

// ---------------------------------------------------------------------------
// Input picture dispatch
// ---------------------------------------------------------------------------

/// Decode an image file (PNG, BMP, or PPM) into a `ProjectorPicture` for live studio media layers.
pub(crate) fn decode_picture_for_feed(path: &Path) -> R<ProjectorPicture> {
    let frame = decode_input_picture(path)?;
    Ok(ProjectorPicture {
        width: frame.width,
        height: frame.height,
        rgba: frame.pixels,
    })
}

/// Offline composition keeps all source samples until the delivery codec.
pub(crate) fn still_picture(path: &Path, data: &[u8]) -> R<crate::scene_transitions::Picture> {
    use crate::scene_transitions::Picture;
    let raster = if data.starts_with(&PNG_SIGNATURE) {
        png_raster(data, std::convert::identity)?
    } else if data.starts_with(b"P6") {
        ppm_raster(data, path, 65535, |v| v as u16)?
    } else if data.starts_with(b"BM") {
        let mut frame = decode_bmp_bytes(data, path)?;
        // BI_RGB's unused fourth byte is often zero, even on opaque pictures.
        if frame.pixels.chunks_exact(4).all(|p| p[3] == 0) {
            for p in frame.pixels.chunks_exact_mut(4) {
                p[3] = 255;
            }
        }
        return Picture::from_rgba8(frame.width, frame.height, &frame.pixels);
    } else {
        return Err("Unsupported photo. Choose baseline JPEG, PNG, BMP or binary PPM".into());
    };
    Picture::new(raster.width, raster.height, raster.pixels)
}

/// Decode the input picture named by its extension.
fn decode_input_picture(path: &Path) -> R<Frame> {
    let format = parse_input_format(path)?;
    let data = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    match format {
        "png" => decode_png(&data).map_err(|err| format!("{}: {err}", path.display())),
        "bmp" => decode_bmp_bytes(&data, path),
        _ => read_ppm_bytes(&data, path),
    }
}

/// The input formats the projector reads.
fn parse_input_format(path: &Path) -> R<&'static str> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase());
    match extension.as_deref() {
        Some("png") => Ok("png"),
        Some("bmp") => Ok("bmp"),
        Some("ppm") => Ok("ppm"),
        _ => Err("Unsupported input format. Supported: bmp, ppm, png".to_owned()),
    }
}

/// The output formats the projector writes.
fn parse_output_format(path: &Path) -> R<&'static str> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase());
    match extension.as_deref() {
        Some("png") => Ok("png"),
        Some("bmp") => Ok("bmp"),
        Some("mp4") => Ok("mp4"),
        _ => Err("Unsupported output format. Supported: bmp, mp4, png".to_owned()),
    }
}

// ---------------------------------------------------------------------------
// The preview pattern, framing, guides and badge
// ---------------------------------------------------------------------------

/// Compose the built-in preview pattern: a gradient, a crosshair and a
/// colour-bar strip, all real pixels.
fn preview_frame(width: u32, height: u32) -> R<Frame> {
    let mut frame = Frame::new(width, height)?;
    for y in 0..height {
        let shade = (20 + (y * 48) / height.max(1)) as u8;
        for x in 0..width {
            frame.put(x, y, [shade, shade, shade.saturating_add(4), 255]);
        }
    }
    let centre_x = width / 2;
    let centre_y = height / 2;
    for y in 0..height {
        frame.put(centre_x.min(width - 1), y, [128, 128, 128, 255]);
    }
    for x in 0..width {
        frame.put(x, centre_y.min(height - 1), [128, 128, 128, 255]);
    }
    const BARS: [[u8; 3]; 7] = [
        [255, 255, 255],
        [255, 255, 0],
        [0, 255, 255],
        [0, 255, 0],
        [255, 0, 255],
        [255, 0, 0],
        [0, 0, 255],
    ];
    let bars_height = (height / 7).max(1);
    let bar_width = width / 7;
    for (index, bar) in BARS.iter().enumerate() {
        let start = index as u32 * bar_width;
        let end = if index == 6 { width } else { start + bar_width };
        for y in height - bars_height..height {
            for x in start..end {
                frame.put(x, y, [bar[0], bar[1], bar[2], 255]);
            }
        }
    }
    Ok(frame)
}

/// How a source picture was fitted into the projector canvas.
#[derive(Clone, Debug, PartialEq)]
struct Framing {
    mode: &'static str,
    top: u32,
    bottom: u32,
    left: u32,
    right: u32,
}

/// Fit a source frame into the canvas using bounded multicore row bands.
/// With aspect preservation the source is scaled to fit and centred, leaving
/// black letterbox or pillarbox bars; without it the source is stretched to fill.
fn frame_fitted(
    frame: &Frame,
    canvas_width: u32,
    canvas_height: u32,
    preserve: bool,
) -> (Vec<u8>, Framing) {
    let pixels = (canvas_width as usize).saturating_mul(canvas_height as usize);
    let workers = crate::projector_window::projector_worker_count(canvas_height as usize, pixels);
    frame_fitted_with_workers(frame, canvas_width, canvas_height, preserve, workers)
}

fn frame_fitted_with_workers(
    frame: &Frame,
    canvas_width: u32,
    canvas_height: u32,
    preserve: bool,
    workers: usize,
) -> (Vec<u8>, Framing) {
    let canvas_row_bytes = canvas_width as usize * 4;
    let src_row_bytes = frame.width as usize * 4;
    let mut out = vec![0u8; canvas_row_bytes * canvas_height as usize];
    if !preserve {
        crate::projector_window::run_row_bands(
            &mut out,
            canvas_row_bytes,
            canvas_height as usize,
            workers,
            |start_y, band| {
                for (local_y, dst_row) in band.chunks_exact_mut(canvas_row_bytes).enumerate() {
                    let y = (start_y + local_y) as u32;
                    let source_y = ((u64::from(y) * u64::from(frame.height))
                        / u64::from(canvas_height)) as u32;
                    let source_y = source_y.min(frame.height - 1) as usize;
                    let src_row =
                        &frame.pixels[source_y * src_row_bytes..(source_y + 1) * src_row_bytes];
                    for x in 0..canvas_width {
                        let source_x = ((u64::from(x) * u64::from(frame.width))
                            / u64::from(canvas_width))
                            as u32;
                        let source_x = source_x.min(frame.width - 1) as usize;
                        let s = source_x * 4;
                        let d = x as usize * 4;
                        dst_row[d..d + 4].copy_from_slice(&src_row[s..s + 4]);
                    }
                }
            },
        );
        return (
            out,
            Framing {
                mode: "stretch",
                top: 0,
                bottom: 0,
                left: 0,
                right: 0,
            },
        );
    }
    let scale = (f64::from(canvas_width) / f64::from(frame.width))
        .min(f64::from(canvas_height) / f64::from(frame.height));
    let drawn_width = ((f64::from(frame.width) * scale).floor() as u32)
        .max(1)
        .min(canvas_width);
    let drawn_height = ((f64::from(frame.height) * scale).floor() as u32)
        .max(1)
        .min(canvas_height);
    let left = (canvas_width - drawn_width) / 2;
    let top = (canvas_height - drawn_height) / 2;
    let right = canvas_width - drawn_width - left;
    let bottom = canvas_height - drawn_height - top;
    let drawn_start = top as usize * canvas_row_bytes;
    let drawn_end = (top as usize + drawn_height as usize) * canvas_row_bytes;
    let left_bytes = left as usize * 4;
    crate::projector_window::run_row_bands(
        &mut out[drawn_start..drawn_end],
        canvas_row_bytes,
        drawn_height as usize,
        workers,
        |start_y, band| {
            for (local_y, dst_row) in band.chunks_exact_mut(canvas_row_bytes).enumerate() {
                let y = (start_y + local_y) as u32;
                let source_y = (y as f64 / scale) as u32;
                let source_y = source_y.min(frame.height - 1) as usize;
                let src_row =
                    &frame.pixels[source_y * src_row_bytes..(source_y + 1) * src_row_bytes];
                let dst_strip = &mut dst_row[left_bytes..left_bytes + drawn_width as usize * 4];
                for x in 0..drawn_width {
                    let source_x = (x as f64 / scale) as u32;
                    let source_x = source_x.min(frame.width - 1) as usize;
                    let s = source_x * 4;
                    let d = x as usize * 4;
                    dst_strip[d..d + 4].copy_from_slice(&src_row[s..s + 4]);
                }
            }
        },
    );
    let mode = if left > 0 || right > 0 {
        "pillarbox"
    } else if top > 0 || bottom > 0 {
        "letterbox"
    } else {
        "exact"
    };
    (
        out,
        Framing {
            mode,
            top,
            bottom,
            left,
            right,
        },
    )
}

fn set_pixel(pixels: &mut [u8], canvas_width: u32, x: u32, y: u32, color: [u8; 4]) {
    if x >= canvas_width || y as usize >= pixels.len() / (canvas_width as usize * 4) {
        return;
    }
    let offset = (y as usize * canvas_width as usize + x as usize) * 4;
    pixels[offset..offset + 4].copy_from_slice(&color);
}

/// Draw the action-safe (90%) and title-safe (80%) guide rectangles.
fn draw_safe_guides(pixels: &mut [u8], canvas_width: u32, canvas_height: u32) {
    for percent in [90u32, 80] {
        let width = ((canvas_width * percent) / 100).max(2);
        let height = ((canvas_height * percent) / 100).max(2);
        let left = (canvas_width - width) / 2;
        let top = (canvas_height - height) / 2;
        for x in left..(left + width) {
            set_pixel(pixels, canvas_width, x, top, [255, 255, 255, 255]);
            set_pixel(
                pixels,
                canvas_width,
                x,
                top + height - 1,
                [255, 255, 255, 255],
            );
        }
        for y in top..(top + height) {
            set_pixel(pixels, canvas_width, left, y, [255, 255, 255, 255]);
            set_pixel(
                pixels,
                canvas_width,
                left + width - 1,
                y,
                [255, 255, 255, 255],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The badge font
// ---------------------------------------------------------------------------

/// A 5x7 bitmap font for the on-screen badge. Each glyph carries seven row
/// bytes; bit 4 (`0x10`) is the leftmost pixel of the row and bit 0 (`0x01`)
/// is the rightmost pixel. The table covers every printable ASCII code point
/// from space to tilde.
const FONT: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // space
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // !
    [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00], // "
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // #
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x0F, 0x04], // $
    [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13], // %
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // &
    [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // '
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // (
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // )
    [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00], // *
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // +
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08], // ,
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // -
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04], // .
    [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10], // /
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // 0
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // 1
    [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F], // 2
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // 3
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // 4
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // 5
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // 6
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 7
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // 8
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // 9
    [0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00], // :
    [0x00, 0x00, 0x04, 0x00, 0x04, 0x04, 0x08], // ;
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // <
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // =
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // >
    [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04], // ?
    [0x0E, 0x11, 0x17, 0x15, 0x16, 0x10, 0x0C], // @
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // A
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // B
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // C
    [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E], // D
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // E
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // F
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E], // G
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // H
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // I
    [0x01, 0x01, 0x01, 0x01, 0x11, 0x11, 0x0E], // J
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // K
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // L
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // M
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // N
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // O
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // P
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // Q
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // R
    [0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E], // S
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // T
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // U
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // V
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A], // W
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // X
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // Y
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // Z
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // [
    [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01], // backslash
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ]
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // ^
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // _
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // `
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // a
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E], // b
    [0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E], // c
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F], // d
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // e
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // f
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E], // g
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // h
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // i
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // j
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // k
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // l
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15], // m
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // n
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // o
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10], // p
    [0x00, 0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01], // q
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // r
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // s
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // t
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // u
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // v
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // w
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // x
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // y
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // z
    [0x06, 0x08, 0x08, 0x10, 0x08, 0x08, 0x06], // {
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // |
    [0x0C, 0x02, 0x02, 0x04, 0x02, 0x02, 0x0C], // }
    [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00], // ~
];

fn glyph_for(character: char) -> [u8; 7] {
    let code = character as u32;
    if (0x20..=0x7E).contains(&code) {
        FONT[(code - 0x20) as usize]
    } else {
        [0x00; 7]
    }
}

/// Draw badge text at `scale`, one pixel gap between glyphs.
fn draw_text(
    pixels: &mut [u8],
    canvas_width: u32,
    text: &str,
    origin_x: u32,
    origin_y: u32,
    scale: u32,
    color: [u8; 4],
) {
    for (index, character) in text.chars().enumerate() {
        let glyph = glyph_for(character);
        for row in 0..7u32 {
            for column in 0..5u32 {
                if glyph[row as usize] & (1u8 << (4 - column)) == 0 {
                    continue;
                }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let x = origin_x + (index as u32 * 6 + column) * scale + dx;
                        let y = origin_y + row * scale + dy;
                        set_pixel(pixels, canvas_width, x, y, color);
                    }
                }
            }
        }
    }
}

/// Draw the on-screen display badge: a dark bar carrying the text.
fn draw_badge(pixels: &mut [u8], canvas_width: u32, canvas_height: u32, text: &str) {
    const SCALE: u32 = 2;
    const PADDING: u32 = 4;
    let characters = text.chars().count() as u32;
    let text_width = characters.saturating_mul(6).saturating_sub(1) * SCALE;
    let bar_width = text_width + PADDING * 2 * SCALE;
    let bar_height = 7 * SCALE + PADDING * 2 * SCALE;
    let origin_x = 6;
    let origin_y = 6;
    for y in origin_y..(origin_y + bar_height).min(canvas_height) {
        for x in origin_x..(origin_x + bar_width).min(canvas_width) {
            set_pixel(pixels, canvas_width, x, y, [16, 16, 16, 255]);
        }
    }
    draw_text(
        pixels,
        canvas_width,
        text,
        origin_x + PADDING * SCALE,
        origin_y + PADDING * SCALE,
        SCALE,
        [255, 255, 255, 255],
    );
}

// ---------------------------------------------------------------------------
// Source targets
// ---------------------------------------------------------------------------

/// Validate a projector source target: `program`, `preview`, `multiview`,
/// `scene:<name>` or `source:<name>`.
fn validate_source_target(name: &str) -> R<String> {
    if name == "program" || name == "preview" || name == "multiview" {
        return Ok(name.to_owned());
    }
    for prefix in ["scene:", "source:"] {
        if let Some(rest) = name.strip_prefix(prefix) {
            if rest.is_empty() {
                return Err(format!(
                    "source target '{name}' carries an empty {prefix} name"
                ));
            }
            if rest.len() > 128 {
                return Err(format!(
                    "source target '{name}' carries a name longer than 128 characters"
                ));
            }
            if !rest
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '_' | '.' | '-' | '/'))
            {
                return Err(format!(
                    "source target '{name}' carries an unsupported name character"
                ));
            }
            return Ok(format!("{prefix}{rest}"));
        }
    }
    Err(
        "Unsupported source target. Supported: program, preview, multiview, scene:<name>, source:<name>"
            .to_owned(),
    )
}

/// Validate a badge: printable ASCII within the badge length.
fn validate_badge(text: &str) -> R<String> {
    if text.chars().count() > MAX_BADGE_LEN {
        return Err(format!("badge is longer than {MAX_BADGE_LEN} characters"));
    }
    if !text.chars().all(|c| (0x20..=0x7E).contains(&(c as u32))) {
        return Err("badge must carry printable ASCII characters".to_owned());
    }
    Ok(text.to_owned())
}

// ---------------------------------------------------------------------------
// Monitor bindings and geometry
// ---------------------------------------------------------------------------

/// One live display the projector can bind to.
#[derive(Clone, Debug, PartialEq)]
struct LiveDisplay {
    index: i64,
    id: String,
    name: String,
    x: i64,
    y: i64,
    width: i64,
    height: i64,
    primary: bool,
}

fn live_displays() -> Vec<LiveDisplay> {
    crate::capture_select::list_displays()
        .into_iter()
        .map(|display| LiveDisplay {
            index: display.index as i64,
            id: display.id,
            name: display.name,
            x: i64::from(display.x),
            y: i64::from(display.y),
            width: i64::from(display.width),
            height: i64::from(display.height),
            primary: display.primary,
        })
        .collect()
}

fn display_json(display: &LiveDisplay) -> Value {
    json!({
        "index": display.index,
        "id": display.id,
        "name": display.name,
        "x": display.x,
        "y": display.y,
        "width": display.width,
        "height": display.height,
        "primary": display.primary,
    })
}

/// A monitor binding: an index or a display id.
#[derive(Clone, Debug, PartialEq)]
enum MonitorRef {
    Index(i64),
    Id(String),
}

impl MonitorRef {
    fn to_json(&self) -> Value {
        match self {
            Self::Index(index) => json!(index),
            Self::Id(id) => json!(id),
        }
    }

    fn from_json(value: &Value) -> R<Self> {
        match value {
            Value::Number(number) => number
                .as_i64()
                .map(Self::Index)
                .ok_or("monitor must be a whole number".to_owned()),
            Value::String(text) => Ok(Self::Id(text.clone())),
            _ => Err("monitor must be a monitor index or id".to_owned()),
        }
    }
}

/// Parse and validate a monitor binding against the live displays.
fn parse_monitor(
    value: Option<&Value>,
    default_monitor: i64,
    displays: &[LiveDisplay],
) -> R<MonitorRef> {
    let raw = match value {
        Some(value) => value.clone(),
        None => json!(default_monitor),
    };
    match &raw {
        Value::String(text) => {
            if let Ok(index) = text.parse::<i64>() {
                return validate_monitor_index(index, displays).map(MonitorRef::Index);
            }
            if displays.is_empty() {
                return Err(format!("unknown monitor id '{text}'; no displays are live"));
            }
            if displays.iter().any(|display| display.id == *text) {
                return Ok(MonitorRef::Id(text.clone()));
            }
            Err(format!("unknown monitor id '{text}'"))
        }
        Value::Number(number) => match number.as_i64() {
            Some(index) => validate_monitor_index(index, displays).map(MonitorRef::Index),
            None => Err("monitor must be a whole number".to_owned()),
        },
        _ => Err("monitor must be a monitor index or id".to_owned()),
    }
}

/// Validate a monitor binding against the displays the host reports.
///
/// The host's display list governs: the index has to name a display the
/// host carries. A host that reports no display has no monitor to bind to,
/// so only the default binding is accepted there.
fn validate_monitor_index(index: i64, displays: &[LiveDisplay]) -> R<i64> {
    let count = displays.len();
    if disc_library::projector_limits::monitor_index_binds(index, count) {
        return Ok(index);
    }
    Err(disc_library::projector_limits::monitor_index_refusal(
        index, count,
    ))
}

/// Validate windowed geometry: positive dimensions within the edge the
/// renderer can draw and a top-left corner inside the virtual desktop.
///
/// The dimensions are bounded by the frame the renderer can fill, so a
/// window no frame can carry is refused. The corner is bounded by the
/// desktop the host reports; a host that reports no display has no
/// desktop to sit in, so only a negative corner is refused there.
fn validate_window_geometry(
    x: i64,
    y: i64,
    width: i64,
    height: i64,
    displays: &[LiveDisplay],
) -> R<()> {
    if width < 1 || width > MAX_WINDOW_EDGE {
        return Err(format!(
            "width {width} is out of range (1..={MAX_WINDOW_EDGE})"
        ));
    }
    if height < 1 || height > MAX_WINDOW_EDGE {
        return Err(format!(
            "height {height} is out of range (1..={MAX_WINDOW_EDGE})"
        ));
    }
    validate_pixel_budget(
        width as u32,
        height as u32,
        default_operation_budget_bytes(),
    )?;
    if displays.is_empty() {
        if x < 0 {
            return Err(format!("x {x} is out of range (0..)"));
        }
        if y < 0 {
            return Err(format!("y {y} is out of range (0..)"));
        }
        return Ok(());
    }
    let min_x = displays.iter().map(|display| display.x).min().unwrap_or(0);
    let min_y = displays.iter().map(|display| display.y).min().unwrap_or(0);
    let max_x = displays
        .iter()
        .map(|display| display.x + display.width)
        .max()
        .unwrap_or(0);
    let max_y = displays
        .iter()
        .map(|display| display.y + display.height)
        .max()
        .unwrap_or(0);
    if x < min_x || x >= max_x {
        return Err(format!(
            "x {x} is out of range: outside the virtual desktop ({min_x}..{max_x})"
        ));
    }
    if y < min_y || y >= max_y {
        return Err(format!(
            "y {y} is out of range: outside the virtual desktop ({min_y}..{max_y})"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Persisted settings defaults
// ---------------------------------------------------------------------------

/// The effective `output_projector.*` defaults one operation reads.
#[derive(Clone, Debug, PartialEq)]
struct Defaults {
    default_mode: String,
    always_on_top: bool,
    save_projectors_on_exit: bool,
    hide_cursor: bool,
    preserve_aspect_ratio: bool,
    default_monitor: i64,
    default_window_width: i64,
    default_window_height: i64,
}

fn builtin_defaults() -> Defaults {
    Defaults {
        default_mode: "fullscreen".to_owned(),
        always_on_top: true,
        save_projectors_on_exit: false,
        hide_cursor: false,
        preserve_aspect_ratio: true,
        default_monitor: 0,
        default_window_width: 1_280,
        default_window_height: 720,
    }
}

fn field_text(fields: &Map<String, Value>, key: &str, fallback: &str) -> R<String> {
    match fields.get(key) {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(format!(
            "{key} must be a string, found {}",
            json_kind(other)
        )),
        None => Ok(fallback.to_owned()),
    }
}

fn field_bool(fields: &Map<String, Value>, key: &str, fallback: bool) -> R<bool> {
    match fields.get(key) {
        Some(Value::Bool(value)) => Ok(*value),
        Some(other) => Err(format!(
            "{key} must be true or false, found {}",
            json_kind(other)
        )),
        None => Ok(fallback),
    }
}

fn field_int(fields: &Map<String, Value>, key: &str, fallback: i64) -> R<i64> {
    match fields.get(key) {
        Some(Value::Number(number)) => number
            .as_i64()
            .ok_or_else(|| format!("{key} must be a whole number")),
        Some(other) => Err(format!(
            "{key} must be a whole number, found {}",
            json_kind(other)
        )),
        None => Ok(fallback),
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Read the effective defaults from the merged request fields, falling back
/// to the built-in defaults for anything absent.
fn defaults_from_fields(fields: &Map<String, Value>) -> R<Defaults> {
    let builtin = builtin_defaults();
    Ok(Defaults {
        default_mode: field_text(fields, "default_mode", &builtin.default_mode)?,
        always_on_top: field_bool(fields, "always_on_top", builtin.always_on_top)?,
        save_projectors_on_exit: field_bool(
            fields,
            "save_projectors_on_exit",
            builtin.save_projectors_on_exit,
        )?,
        hide_cursor: field_bool(fields, "hide_cursor", builtin.hide_cursor)?,
        preserve_aspect_ratio: field_bool(
            fields,
            "preserve_aspect_ratio",
            builtin.preserve_aspect_ratio,
        )?,
        default_monitor: field_int(fields, "default_monitor", builtin.default_monitor)?,
        default_window_width: field_int(
            fields,
            "default_window_width",
            builtin.default_window_width,
        )?,
        default_window_height: field_int(
            fields,
            "default_window_height",
            builtin.default_window_height,
        )?,
    })
}

// ---------------------------------------------------------------------------
// Persisted projector state
// ---------------------------------------------------------------------------

/// One receipt a render left behind.
#[derive(Clone, Debug, PartialEq)]
struct FrameReceipt {
    path: String,
    width: u32,
    height: u32,
    format: String,
    bytes: u64,
    rendered_ms: u64,
}

/// One open projector session.
#[derive(Clone, Debug, PartialEq)]
struct ProjectorSession {
    id: String,
    mode: String,
    source: String,
    badge: String,
    safe_guides: bool,
    monitor: Option<MonitorRef>,
    style: Option<String>,
    x: i64,
    y: i64,
    width: i64,
    height: i64,
    always_on_top: bool,
    hide_cursor: bool,
    save_on_exit: bool,
    resizable: bool,
    aspect_locked: bool,
    monitor_live: bool,
    opened_ms: u64,
    frames: u64,
    last_frame: Option<FrameReceipt>,
}

impl ProjectorSession {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "mode": self.mode,
            "source": self.source,
            "badge": self.badge,
            "safe_guides": self.safe_guides,
            "monitor": self.monitor.as_ref().map(MonitorRef::to_json),
            "style": self.style,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "always_on_top": self.always_on_top,
            "hide_cursor": self.hide_cursor,
            "save_on_exit": self.save_on_exit,
            "resizable": self.resizable,
            "aspect_locked": self.aspect_locked,
            "monitor_live": self.monitor_live,
            "opened_ms": self.opened_ms,
            "frames": self.frames,
            "last_frame": self.last_frame.as_ref().map(|receipt| json!({
                "path": receipt.path,
                "width": receipt.width,
                "height": receipt.height,
                "format": receipt.format,
                "bytes": receipt.bytes,
                "rendered_ms": receipt.rendered_ms,
            })),
        })
    }

    fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("a projector session must be an object")?;
        let required = |key: &str| -> R<&Value> {
            object
                .get(key)
                .ok_or_else(|| format!("the projector session is missing {key}"))
        };
        let monitor = match object.get("monitor") {
            Some(Value::Null) | None => None,
            Some(value) => Some(MonitorRef::from_json(value)?),
        };
        let style = match object.get("style") {
            Some(Value::Null) | None => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(_) => return Err("the projector session style must be a string".to_owned()),
        };
        let last_frame = match object.get("last_frame") {
            Some(Value::Null) | None => None,
            Some(value) => {
                let receipt = value.as_object().ok_or("last_frame must be an object")?;
                Some(FrameReceipt {
                    path: receipt
                        .get("path")
                        .and_then(Value::as_str)
                        .ok_or("last_frame is missing path")?
                        .to_owned(),
                    width: receipt
                        .get("width")
                        .and_then(Value::as_u64)
                        .ok_or("last_frame is missing width")? as u32,
                    height: receipt
                        .get("height")
                        .and_then(Value::as_u64)
                        .ok_or("last_frame is missing height")? as u32,
                    format: receipt
                        .get("format")
                        .and_then(Value::as_str)
                        .ok_or("last_frame is missing format")?
                        .to_owned(),
                    bytes: receipt
                        .get("bytes")
                        .and_then(Value::as_u64)
                        .ok_or("last_frame is missing bytes")?,
                    rendered_ms: receipt
                        .get("rendered_ms")
                        .and_then(Value::as_u64)
                        .ok_or("last_frame is missing rendered_ms")?,
                })
            }
        };
        Ok(Self {
            id: required("id")?.as_str().ok_or("session id")?.to_owned(),
            mode: required("mode")?.as_str().ok_or("session mode")?.to_owned(),
            source: required("source")?
                .as_str()
                .ok_or("session source")?
                .to_owned(),
            badge: object
                .get("badge")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            safe_guides: object
                .get("safe_guides")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            monitor,
            style,
            x: required("x")?.as_i64().ok_or("session x")?,
            y: required("y")?.as_i64().ok_or("session y")?,
            width: required("width")?.as_i64().ok_or("session width")?,
            height: required("height")?.as_i64().ok_or("session height")?,
            always_on_top: required("always_on_top")?
                .as_bool()
                .ok_or("always_on_top")?,
            hide_cursor: required("hide_cursor")?.as_bool().ok_or("hide_cursor")?,
            save_on_exit: required("save_on_exit")?.as_bool().ok_or("save_on_exit")?,
            resizable: required("resizable")?.as_bool().ok_or("resizable")?,
            aspect_locked: required("aspect_locked")?
                .as_bool()
                .ok_or("aspect_locked")?,
            monitor_live: required("monitor_live")?.as_bool().ok_or("monitor_live")?,
            opened_ms: required("opened_ms")?.as_u64().ok_or("opened_ms")?,
            frames: required("frames")?.as_u64().ok_or("frames")?,
            last_frame,
        })
    }
}

/// The persisted projector state.
#[derive(Clone, Debug, Default, PartialEq)]
struct ProjectorState {
    projectors: Vec<ProjectorSession>,
    saved_layouts: Vec<ProjectorSession>,
    next_id: u64,
}

fn state_path() -> std::path::PathBuf {
    crate::queue::home().join(STATE_FILE_NAME)
}

fn load_state() -> R<ProjectorState> {
    let path = state_path();
    if !path.exists() {
        return Ok(ProjectorState::default());
    }
    let text =
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let document: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let object = document
        .as_object()
        .ok_or_else(|| format!("{}: the projector state must be an object", path.display()))?;
    let read_sessions = |key: &str| -> R<Vec<ProjectorSession>> {
        match object.get(key) {
            Some(Value::Array(entries)) => {
                entries.iter().map(ProjectorSession::from_json).collect()
            }
            Some(Value::Null) | None => Ok(Vec::new()),
            Some(_) => Err(format!("{key} must be an array")),
        }
    };
    let projectors = read_sessions("projectors")?;
    let saved_layouts = read_sessions("saved_layouts")?;
    let next_id = match object.get("next_id") {
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or("next_id must be a whole number")?
            .max(1),
        Some(Value::Null) | None => {
            let highest = projectors
                .iter()
                .chain(saved_layouts.iter())
                .filter_map(|session| {
                    session
                        .id
                        .rsplit_once('-')
                        .and_then(|(_, suffix)| suffix.parse::<u64>().ok())
                })
                .max()
                .unwrap_or(0);
            highest + 1
        }
        Some(_) => return Err("next_id must be a whole number".to_owned()),
    };
    Ok(ProjectorState {
        projectors,
        saved_layouts,
        next_id,
    })
}

fn save_state(state: &ProjectorState) -> R<()> {
    let path = state_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let document = json!({
        "projectors": state.projectors.iter().map(ProjectorSession::to_json).collect::<Vec<_>>(),
        "saved_layouts": state.saved_layouts.iter().map(ProjectorSession::to_json).collect::<Vec<_>>(),
        "next_id": state.next_id,
    });
    write_file_atomic(&path, document.to_string().as_bytes())?;
    Ok(())
}

fn epoch_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Settings status
// ---------------------------------------------------------------------------

/// Read the current effective values and origins of every persisted
/// `output_projector.*` setting.
fn settings_status() -> R<Value> {
    let settings = crate::engine_cli::runtime_settings().map_err(|e| e.to_string())?;
    let mut entries = serde_json::Map::new();
    for key in [
        KEY_DEFAULT_MODE,
        KEY_ALWAYS_ON_TOP,
        KEY_SAVE_ON_EXIT,
        KEY_HIDE_CURSOR,
        KEY_PRESERVE_ASPECT,
        KEY_DEFAULT_MONITOR,
        KEY_DEFAULT_WINDOW_WIDTH,
        KEY_DEFAULT_WINDOW_HEIGHT,
    ] {
        let (value, origin) = settings
            .get_with_origin(key)
            .map_err(|e| format!("{key}: {e}"))?;
        entries.insert(
            key.rsplit_once('.')
                .map(|(_, field)| field)
                .unwrap_or(key)
                .to_owned(),
            json!({"value": value.to_json(), "origin": format!("{origin:?}")}),
        );
    }
    Ok(Value::Object(entries))
}

// ---------------------------------------------------------------------------
// Strict field validation
// ---------------------------------------------------------------------------

/// The fields one action carries beyond the persisted settings.
fn action_fields(action: &str) -> &'static [&'static str] {
    match action {
        "open" => &[
            "mode",
            "source",
            "monitor",
            "style",
            "x",
            "y",
            "width",
            "height",
            "always_on_top",
            "hide_cursor",
            "save_on_exit",
            "resizable",
            "aspect_locked",
            "source_path",
            "safe_guides",
            "badge",
        ],
        "render_frame" => &[
            "projector",
            "source",
            "source_path",
            "output",
            "safe_guides",
            "badge",
            "overwrite",
        ],
        "close" => &["projector"],
        _ => &[],
    }
}

/// Every field one action accepts, including the persisted settings.
pub fn allowed_fields_for_action(action: &str) -> Vec<&'static str> {
    let mut allowed: Vec<&'static str> = vec!["action"];
    allowed.extend(SETTING_FIELDS.iter().copied());
    allowed.extend(action_fields(action).iter().copied());
    allowed.sort_unstable();
    allowed.dedup();
    allowed
}

fn check_field_type(key: &str, value: &Value) -> R<()> {
    match key {
        "action" | "mode" | "default_mode" | "source" | "style" | "projector" | "output"
        | "source_path" | "badge" => match value {
            Value::String(_) => Ok(()),
            _ => Err(format!(
                "{key} must be a string, found {}",
                json_kind(value)
            )),
        },
        "monitor" => match value {
            Value::String(_) => Ok(()),
            Value::Number(number) => number
                .as_i64()
                .map(|_| ())
                .ok_or_else(|| "monitor must be a whole number".to_owned()),
            _ => Err(format!(
                "monitor must be a monitor index or id, found {}",
                json_kind(value)
            )),
        },
        "default_monitor" => value.as_i64().map(|_| ()).ok_or_else(|| {
            format!(
                "default_monitor must be a whole number, found {}",
                json_kind(value)
            )
        }),
        "x" | "y" | "width" | "height" | "default_window_width" | "default_window_height" => value
            .as_i64()
            .map(|_| ())
            .ok_or_else(|| format!("{key} must be a whole number, found {}", json_kind(value))),
        "always_on_top"
        | "hide_cursor"
        | "save_on_exit"
        | "resizable"
        | "aspect_locked"
        | "safe_guides"
        | "save_projectors_on_exit"
        | "preserve_aspect_ratio"
        | "overwrite" => value
            .as_bool()
            .map(|_| ())
            .ok_or_else(|| format!("{key} must be true or false, found {}", json_kind(value))),
        _ => Ok(()),
    }
}

/// Validate the strict shape of explicit request fields: a known action,
/// known fields for that action, and strict types.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    let action = match fields.get("action") {
        None => "status",
        Some(value) => {
            let action = value
                .as_str()
                .ok_or_else(|| format!("action must be a string, found {}", json_kind(value)))?;
            if !ACTIONS.contains(&action) {
                return Err(format!(
                    "Unsupported action. Supported: {}",
                    ACTIONS.join(", ")
                ));
            }
            action
        }
    };
    let allowed = allowed_fields_for_action(action);
    for (key, value) in fields {
        if key == "action" {
            continue;
        }
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Unknown field: {key}. Supported fields: {}",
                allowed.join(", ")
            ));
        }
        check_field_type(key, value)?;
    }
    Ok(())
}

/// Validate the persisted `output_projector` operation defaults: only the
/// persisted settings may be saved, each with a strict type and, where the
/// value carries a bound, a value inside that bound.
pub fn validate_persisted_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("the persisted output projector defaults must be an object")?;
    for (key, value) in fields {
        if !SETTING_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown output_projector default field: {key}. Supported: {}",
                SETTING_FIELDS.join(", ")
            ));
        }
        check_field_type(key, value)?;
    }
    if let Some(value) = fields.get("default_mode") {
        let mode = value
            .as_str()
            .ok_or_else(|| format!("default_mode must be a string, found {}", json_kind(value)))?;
        format_enum("default mode", mode, &["fullscreen", "windowed"])?;
    }
    if let Some(value) = fields.get("default_monitor") {
        let index = value.as_i64().ok_or_else(|| {
            format!(
                "default_monitor must be a whole number, found {}",
                json_kind(value)
            )
        })?;
        let displays = live_displays();
        if !disc_library::projector_limits::monitor_index_binds(index, displays.len()) {
            return Err(disc_library::projector_limits::monitor_index_refusal(
                index,
                displays.len(),
            ));
        }
    }
    for key in ["default_window_width", "default_window_height"] {
        if let Some(value) = fields.get(key) {
            let edge = value.as_i64().ok_or_else(|| {
                format!("{key} must be a whole number, found {}", json_kind(value))
            })?;
            if edge < 1 || edge > MAX_WINDOW_EDGE {
                return Err(format!(
                    "{key} {edge} is out of range (1..={MAX_WINDOW_EDGE})"
                ));
            }
        }
    }
    if fields.contains_key("default_window_width") || fields.contains_key("default_window_height") {
        let defaults = defaults_from_fields(fields)?;
        validate_pixel_budget(
            defaults.default_window_width as u32,
            defaults.default_window_height as u32,
            default_operation_budget_bytes(),
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Native projector windows
// ---------------------------------------------------------------------------

/// One native window this process holds open.
struct OpenWindow {
    /// The projector the window belongs to.
    id: String,
    /// The studio source target this projector mirrors.
    source: String,
    /// Whether the live picture preserves aspect ratio with letterbox/pillarbox bars.
    aspect_locked: bool,
    /// Whether the live picture draws action/title safe-area guides.
    safe_guides: bool,
    /// Optional on-screen badge drawn over the live picture.
    badge: String,
    /// True after an explicit static `source_path` render so the live studio
    /// refresh loop does not overwrite an explicitly rendered file frame.
    pinned_frame: bool,
    /// Last `capture-scenes` content stamp presented onto this window.
    last_scene_stamp: Option<(u64, u64)>,
    /// Last presented `(width, height)` so user resizes trigger an immediate re-compose.
    last_size: (u32, u32),
    /// The window itself.
    window: ProjectorWindow,
}

/// The native windows this process holds open.
static OPEN_WINDOWS: Mutex<Vec<OpenWindow>> = Mutex::new(Vec::new());
/// Serialises concurrent `output_projector.json` state mutations across RPC, CLI, and callbacks.
static STATE_LOCK: Mutex<()> = Mutex::new(());
/// Push wakeup signal for the live projector refresh thread whenever studio
/// scenes or open projector windows change.
static LIVE_REFRESH_WAKE: OnceLock<(Mutex<u64>, Condvar)> = OnceLock::new();
/// Set when this process has restored, opened, or mutated projector sessions.
/// Unrelated CLI commands and read-only queries never set this flag so their
/// process exit never rewrites `output_projector.json`.
static SESSION_MUTATED_OR_RESTORED: AtomicBool = AtomicBool::new(false);

/// Wake the live projector refresh loop immediately after a studio scene edit,
/// scene switch, or projector window lifecycle change.
pub(crate) fn notify_live_refresh() {
    if let Some((lock, condvar)) = LIVE_REFRESH_WAKE.get() {
        if let Ok(mut generation) = lock.lock() {
            *generation = generation.wrapping_add(1);
            condvar.notify_all();
        }
    }
}

/// Whether this process has owned, restored, or mutated projector sessions.
pub fn has_session_activity() -> bool {
    SESSION_MUTATED_OR_RESTORED.load(Ordering::Acquire)
        || OPEN_WINDOWS
            .lock()
            .map(|windows| !windows.is_empty())
            .unwrap_or(false)
}

/// Compose a live frame onto a `(width, height)` projector surface with the
/// session's aspect lock, safe guides, and badge applied consistently.
fn compose_surface_picture(
    source_frame: &Frame,
    width: u32,
    height: u32,
    aspect_locked: bool,
    safe_guides: bool,
    badge: &str,
) -> ProjectorPicture {
    let (mut pixels, _) = frame_fitted(source_frame, width, height, aspect_locked);
    if safe_guides {
        draw_safe_guides(&mut pixels, width, height);
    }
    if !badge.is_empty() {
        draw_badge(&mut pixels, width, height, badge);
    }
    ProjectorPicture {
        width,
        height,
        rgba: pixels,
    }
}

/// Studio frame cadence (60 Hz) used while any open unpinned projector views a
/// live capture source (`Screen`, `Window`, `Srt`, `NetworkStream`, `WhepStream`).
const LIVE_CAPTURE_FRAME_INTERVAL: Duration = Duration::from_micros(16_667);
/// Fast stamp-check cadence (40 Hz) used when open projectors view static
/// color/media scenes without in-process push notifications (e.g., cross-process edits).
const STATIC_SCENE_POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Idle wait cadence when no live unpinned projector window is open.
const IDLE_REFRESH_INTERVAL: Duration = Duration::from_millis(50);

/// Ensure the adaptive background refresh thread for live studio scenes is running.
///
/// Reuses one `ProjectorFeed` (and its persistent capture handles + in-memory
/// `SceneSet` cache keyed by `scene_file_stamp()`) across ticks, paces live
/// capture sources at 60 Hz with deadline compensation, and wakes immediately
/// via `Condvar` when in-process studio scenes switch or windows open.
fn ensure_live_refresh_started() {
    let wake = LIVE_REFRESH_WAKE.get_or_init(|| (Mutex::new(0u64), Condvar::new()));
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("projector-live-feed".to_owned())
            .spawn(move || {
                let mut cached_feed: Option<crate::projector_feed::ProjectorFeed> = None;
                let mut observed_gen = 0u64;
                loop {
                    let tick_start = Instant::now();
                    let targets: Vec<(
                        String,
                        String,
                        bool,
                        bool,
                        String,
                        Option<(u64, u64)>,
                        (u32, u32),
                        u32,
                        u32,
                    )> = {
                        let Ok(mut windows) = OPEN_WINDOWS.lock() else {
                            std::thread::sleep(IDLE_REFRESH_INTERVAL);
                            continue;
                        };
                        windows.retain(|open| !open.window.is_closed_by_user());
                        windows
                            .iter()
                            .filter(|open| !open.pinned_frame)
                            .map(|open| {
                                let (_, _, w, h) = open.window.geometry();
                                (
                                    open.id.clone(),
                                    open.source.clone(),
                                    open.aspect_locked,
                                    open.safe_guides,
                                    open.badge.clone(),
                                    open.last_scene_stamp,
                                    open.last_size,
                                    w.max(1),
                                    h.max(1),
                                )
                            })
                            .collect()
                    };

                    if targets.is_empty() || !crate::projector_feed::ProjectorFeed::show_exists() {
                        // Release any persistent capture handles while idle.
                        cached_feed = None;
                        let (lock, condvar) = wake;
                        if let Ok(guard) = lock.lock() {
                            if *guard == observed_gen {
                                let (guard, _) = condvar
                                    .wait_timeout(guard, IDLE_REFRESH_INTERVAL)
                                    .unwrap_or_else(|e| e.into_inner());
                                observed_gen = *guard;
                            } else {
                                observed_gen = *guard;
                            }
                        }
                        continue;
                    }

                    let stamp = crate::projector_feed::ProjectorFeed::scene_file_stamp();
                    let feed_ready = match cached_feed.as_mut() {
                        Some(feed) => {
                            if feed.sync_scenes(stamp).is_err() {
                                cached_feed = None;
                                false
                            } else {
                                true
                            }
                        }
                        None => match crate::projector_feed::ProjectorFeed::load() {
                            Ok(loaded) => {
                                cached_feed = Some(loaded);
                                true
                            }
                            Err(_) => false,
                        },
                    };

                    let mut any_live_capture = false;
                    if feed_ready {
                        if let Some(feed) = cached_feed.as_mut() {
                            let active_sources: Vec<String> = if feed.has_live_capture_sources() {
                                targets
                                    .iter()
                                    .filter(|(_, source, _, _, _, _, _, _, _)| {
                                        feed.has_live_capture_for_target(source)
                                    })
                                    .map(|(_, source, _, _, _, _, _, _, _)| source.clone())
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            any_live_capture = !active_sources.is_empty();
                            if any_live_capture {
                                feed.refresh_live_targets(&active_sources);
                            }

                            for (
                                id,
                                source,
                                aspect_locked,
                                safe_guides,
                                badge,
                                last_stamp,
                                last_size,
                                w,
                                h,
                            ) in targets
                            {
                                let scene_changed = stamp != last_stamp;
                                let size_changed = (w, h) != last_size;
                                let target_is_live = feed.has_live_capture_for_target(&source);
                                if !scene_changed && !size_changed && !target_is_live {
                                    continue;
                                }
                                let Ok(raw) = feed.raw_picture_for(&source) else {
                                    continue;
                                };
                                let frame = Frame {
                                    width: raw.width,
                                    height: raw.height,
                                    pixels: raw.rgba,
                                };
                                let picture = compose_surface_picture(
                                    &frame,
                                    w,
                                    h,
                                    aspect_locked,
                                    safe_guides,
                                    &badge,
                                );
                                if let Ok(mut windows) = OPEN_WINDOWS.lock() {
                                    if let Some(open) = windows.iter_mut().find(|open| {
                                        open.id == id
                                            && !open.pinned_frame
                                            && !open.window.is_closed_by_user()
                                    }) {
                                        if open.window.present(&picture).is_ok() {
                                            open.last_scene_stamp = stamp;
                                            open.last_size = (w, h);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let interval = if any_live_capture {
                        LIVE_CAPTURE_FRAME_INTERVAL
                    } else {
                        STATIC_SCENE_POLL_INTERVAL
                    };
                    let remaining = interval.saturating_sub(tick_start.elapsed());
                    if !remaining.is_zero() {
                        let (lock, condvar) = wake;
                        if let Ok(guard) = lock.lock() {
                            if *guard == observed_gen {
                                let (guard, _) = condvar
                                    .wait_timeout(guard, remaining)
                                    .unwrap_or_else(|e| e.into_inner());
                                observed_gen = *guard;
                            } else {
                                observed_gen = *guard;
                            }
                        }
                    }
                }
            });
    });
    notify_live_refresh();
}

/// The window style a session asks for.
fn window_style(session: &ProjectorSession) -> WindowStyle {
    session
        .style
        .as_deref()
        .and_then(WindowStyle::parse)
        .unwrap_or(WindowStyle::Borderless)
}

/// The picture a projector window shows.
///
/// The picture is the live one the studio renders: the program, the
/// preview, a scene, a source or the multiview, drawn by the product's
/// own studio compositor. A studio that keeps no scene collection shows
/// the built-in preview pattern.
fn projector_picture(session: &ProjectorSession) -> R<ProjectorPicture> {
    let width = session.width.max(1) as u32;
    let height = session.height.max(1) as u32;
    let frame = if crate::projector_feed::ProjectorFeed::show_exists() {
        let mut feed = crate::projector_feed::ProjectorFeed::load()?;
        feed.refresh_live_targets(&[session.source.clone()]);
        let raw = feed.raw_picture_for(&session.source)?;
        Frame {
            width: raw.width,
            height: raw.height,
            pixels: raw.rgba,
        }
    } else {
        preview_frame(width, height)?
    };
    Ok(compose_surface_picture(
        &frame,
        width,
        height,
        session.aspect_locked,
        session.safe_guides,
        &session.badge,
    ))
}

/// Opens the native window a projector session asks for.
///
/// A host with no display cannot open a window. That is reported rather
/// than failed: the projector still runs, it just has no screen of its
/// own to run on.
fn open_native_window(session: &ProjectorSession) -> Value {
    if session.width <= 0 || session.height <= 0 {
        return json!({
            "native": false,
            "reason": "the projector has no live screen to open a window on",
        });
    }
    let spec = ProjectorWindowSpec {
        title: format!("Disc Library - {}", session.source),
        x: session.x as i32,
        y: session.y as i32,
        width: session.width.max(1) as u32,
        height: session.height.max(1) as u32,
        style: window_style(session),
        always_on_top: session.always_on_top,
        hide_cursor: session.hide_cursor,
        resizable: session.resizable,
    };
    let close_id = session.id.clone();
    let on_user_close: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(mut state) = load_state() {
            let before_open = state.projectors.len();
            let before_saved = state.saved_layouts.len();
            state.projectors.retain(|s| s.id != close_id);
            state.saved_layouts.retain(|s| s.id != close_id);
            if state.projectors.len() != before_open || state.saved_layouts.len() != before_saved {
                let _ = save_state(&state);
            }
        }
    });
    let mut window = match ProjectorWindow::open(&spec, Some(on_user_close)) {
        Ok(window) => window,
        Err(error) => {
            return json!({
                "native": false,
                "reason": error,
            });
        }
    };
    let scene_stamp = crate::projector_feed::ProjectorFeed::scene_file_stamp();
    let shown = match projector_picture(session) {
        Ok(picture) => window.present(&picture).is_ok(),
        // A window whose picture cannot be drawn still shows a plain field
        // rather than whatever the window system left in it.
        Err(_) => ProjectorPicture::solid(spec.width, spec.height, [16, 16, 20, 255])
            .and_then(|plain| window.present(&plain))
            .is_ok(),
    };
    let window_id = window.id();
    let traits = window.traits();
    if let Ok(mut windows) = OPEN_WINDOWS.lock() {
        windows.retain(|open| open.id != session.id && !open.window.is_closed_by_user());
        windows.push(OpenWindow {
            id: session.id.clone(),
            source: session.source.clone(),
            aspect_locked: session.aspect_locked,
            safe_guides: session.safe_guides,
            badge: session.badge.clone(),
            pinned_frame: false,
            last_scene_stamp: scene_stamp,
            last_size: (spec.width, spec.height),
            window,
        });
    }
    SESSION_MUTATED_OR_RESTORED.store(true, Ordering::Release);
    ensure_live_refresh_started();
    json!({
        "native": true,
        "window_id": window_id,
        "shown": shown,
        "style": traits.style.name(),
        "always_on_top": traits.always_on_top,
        "hide_cursor": traits.hide_cursor,
        "resizable": traits.resizable,
    })
}

/// Shows a picture in the native window of a projector.
fn present_native_window(
    session: &ProjectorSession,
    picture: &ProjectorPicture,
    pin_frame: bool,
) -> Option<Value> {
    let mut windows = OPEN_WINDOWS.lock().ok()?;
    windows.retain(|open| !open.window.is_closed_by_user());
    let open = windows.iter_mut().find(|open| open.id == session.id)?;
    open.pinned_frame = pin_frame;
    open.last_scene_stamp = crate::projector_feed::ProjectorFeed::scene_file_stamp();
    open.last_size = (picture.width, picture.height);
    let shown = open.window.present(picture).is_ok();
    let window_id = open.window.id();
    let traits = open.window.traits();
    drop(windows);
    notify_live_refresh();
    Some(json!({
        "native": true,
        "window_id": window_id,
        "shown": shown,
        "style": traits.style.name(),
        "always_on_top": traits.always_on_top,
        "hide_cursor": traits.hide_cursor,
        "resizable": traits.resizable,
    }))
}

/// Shows the live picture in the native window of a projector.
fn refresh_native_window(session: &ProjectorSession) -> Option<Value> {
    let picture = projector_picture(session).ok()?;
    present_native_window(session, &picture, false)
}

/// Closes the native window of a projector.
fn close_native_window(id: &str) -> bool {
    let Ok(mut windows) = OPEN_WINDOWS.lock() else {
        return false;
    };
    windows.retain(|open| !open.window.is_closed_by_user());
    let Some(index) = windows.iter().position(|open| open.id == id) else {
        return false;
    };
    let open = windows.remove(index);
    let _ = open.window.close();
    true
}

/// Closes every native window this process holds open.
fn close_all_native_windows() -> usize {
    let Ok(mut windows) = OPEN_WINDOWS.lock() else {
        return 0;
    };
    let count = windows.len();
    for open in windows.drain(..) {
        let _ = open.window.close();
    }
    count
}

/// Closes every native window on clean process shutdown without mutating
/// persisted session or saved-layout state.
pub fn close_all_native_windows_on_exit() {
    let _ = close_all_native_windows();
}

/// The layouts this process will save when it ends.
fn pending_layout_count(state: &ProjectorState) -> usize {
    state
        .projectors
        .iter()
        .filter(|session| session.save_on_exit)
        .count()
}

fn apply_live_geometries_and_save_layouts(live_geometries: &[(String, i64, i64, i64, i64)]) {
    let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !state_path().exists() {
        return;
    }
    let Ok(mut state) = load_state() else {
        return;
    };
    let mut changed = false;
    // Persist live moved/resized window geometries back onto `state.projectors`
    // for `save_on_exit` sessions before deriving `saved_layouts` so subsequent
    // saves after windows close remain idempotent and never revert to open-time
    // geometry, while leaving non-saved session geometry untouched.
    for (id, x, y, w, h) in live_geometries {
        if let Some(session) = state
            .projectors
            .iter_mut()
            .find(|s| s.id == *id && s.save_on_exit)
        {
            if session.x != *x || session.y != *y || session.width != *w || session.height != *h {
                session.x = *x;
                session.y = *y;
                session.width = *w;
                session.height = *h;
                changed = true;
            }
        }
    }
    let layouts: Vec<ProjectorSession> = state
        .projectors
        .iter()
        .filter(|session| session.save_on_exit)
        .cloned()
        .collect();
    if state.saved_layouts != layouts {
        state.saved_layouts = layouts;
        changed = true;
    }
    if changed {
        let _ = save_state(&state);
    }
}

/// Saves the layout of every projector that asked for it when this
/// process ends, pruning any previously saved layout whose projector was
/// closed before exit.
///
/// The layout is written when the process ends, not when the projector
/// opens: the layout that survives is the layout the projector had when
/// it was last on the screen.
pub fn save_layouts_on_exit() {
    // Snapshot live window geometry without holding STATE_LOCK so lock order
    // never nests OPEN_WINDOWS and STATE_LOCK.
    let live_geometries: Vec<(String, i64, i64, i64, i64)> = OPEN_WINDOWS
        .lock()
        .map(|mut windows| {
            windows.retain(|open| !open.window.is_closed_by_user());
            windows
                .iter()
                .filter_map(|open| {
                    let (x, y, w, h) = open.window.geometry();
                    (w > 0 && h > 0).then(|| {
                        (
                            open.id.clone(),
                            i64::from(x),
                            i64::from(y),
                            i64::from(w),
                            i64::from(h),
                        )
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    apply_live_geometries_and_save_layouts(&live_geometries);
}

/// Opens the projectors whose layout was saved when the last process ended
/// and reconciles active `state.projectors` with `state.saved_layouts` so
/// restored sessions are inspectable and closable while non-saved sessions
/// from a prior process do not linger without native windows.
///
/// Called at interactive GUI startup and `--serve` startup once per process.
pub fn restore_saved_layouts() {
    static RESTORED: Once = Once::new();
    RESTORED.call_once(|| {
        let layouts_to_open: Vec<ProjectorSession> = {
            let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if !state_path().exists() {
                return;
            }
            let Ok(mut state) = load_state() else {
                return;
            };
            let saved = state.saved_layouts.clone();
            let mut changed = false;
            if state.projectors != saved {
                state.projectors = saved.clone();
                changed = true;
            }
            for layout in &saved {
                if let Some(suffix) = layout
                    .id
                    .rsplit_once('-')
                    .and_then(|(_, n)| n.parse::<u64>().ok())
                {
                    if state.next_id <= suffix {
                        state.next_id = suffix + 1;
                        changed = true;
                    }
                }
            }
            if changed {
                let _ = save_state(&state);
            }
            saved
        };
        if !layouts_to_open.is_empty() {
            SESSION_MUTATED_OR_RESTORED.store(true, Ordering::Release);
        }
        for layout in &layouts_to_open {
            let _ = open_native_window(layout);
        }
    });
}

// ---------------------------------------------------------------------------
// The actions
// ---------------------------------------------------------------------------

fn action_targets() -> R<Value> {
    let displays = live_displays();
    let mut sources: Vec<Value> = vec![json!("program"), json!("preview"), json!("multiview")];
    let scene_catalog = if !SceneSet::path().exists() {
        "absent"
    } else {
        match SceneSet::load() {
            Ok(set) => {
                for scene in &set.scenes {
                    sources.push(json!(format!("scene:{}", scene.name)));
                    for layer in &scene.layers {
                        sources.push(json!(format!("source:{}", layer.name)));
                    }
                }
                "loaded"
            }
            Err(_) => "invalid",
        }
    };
    Ok(json!({
        "action": "targets",
        "displays": displays.iter().map(display_json).collect::<Vec<_>>(),
        "sources": sources,
        "scene_catalog": scene_catalog,
    }))
}

fn action_open(fields: &Map<String, Value>) -> R<Value> {
    let defaults = defaults_from_fields(fields)?;
    let mode = match fields.get("mode") {
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| format!("mode must be a string, found {}", json_kind(value)))?;
            format_enum("mode", text, &["fullscreen", "windowed"])?
        }
        None => format_enum("mode", &defaults.default_mode, &["fullscreen", "windowed"])?,
    };
    let source = match fields.get("source") {
        Some(value) => validate_source_target(
            value
                .as_str()
                .ok_or_else(|| format!("source must be a string, found {}", json_kind(value)))?,
        )?,
        None => "program".to_owned(),
    };
    // A field the mode does not take is refused rather than ignored: a
    // request that carries a window size for a fullscreen projector, or a
    // monitor for a windowed one, asks for something the projector cannot
    // honour.
    for (key, applies) in [
        ("monitor", mode == "fullscreen"),
        ("style", mode == "fullscreen"),
        ("source_path", false),
        ("x", mode == "windowed"),
        ("y", mode == "windowed"),
        ("width", mode == "windowed"),
        ("height", mode == "windowed"),
        ("resizable", mode == "windowed"),
    ] {
        if !applies && fields.contains_key(key) {
            return Err(format!("{key} does not apply to a {mode} projector"));
        }
    }
    let displays = live_displays();
    let always_on_top = field_bool(fields, "always_on_top", defaults.always_on_top)?;
    let hide_cursor = field_bool(fields, "hide_cursor", defaults.hide_cursor)?;
    let save_on_exit = field_bool(fields, "save_on_exit", defaults.save_projectors_on_exit)?;
    let aspect_locked = field_bool(fields, "aspect_locked", defaults.preserve_aspect_ratio)?;
    let badge = match fields.get("badge") {
        Some(value) => validate_badge(
            value
                .as_str()
                .ok_or_else(|| format!("badge must be a string, found {}", json_kind(value)))?,
        )?,
        None => String::new(),
    };
    let safe_guides = field_bool(fields, "safe_guides", false)?;
    let (monitor, style, x, y, width, height, resizable, monitor_live) = if mode == "fullscreen" {
        let monitor = parse_monitor(fields.get("monitor"), defaults.default_monitor, &displays)?;
        let style = match fields.get("style") {
            Some(value) => {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("style must be a string, found {}", json_kind(value)))?;
                format_enum("style", text, &["borderless", "exclusive"])?
            }
            None => "borderless".to_owned(),
        };
        let (live, x, y, width, height) = match &monitor {
            MonitorRef::Index(index) => match displays.iter().find(|d| d.index == *index) {
                Some(display) => (true, display.x, display.y, display.width, display.height),
                None => (false, 0, 0, 0, 0),
            },
            MonitorRef::Id(display_id) => match displays.iter().find(|d| &d.id == display_id) {
                Some(display) => (true, display.x, display.y, display.width, display.height),
                None => (false, 0, 0, 0, 0),
            },
        };
        (Some(monitor), Some(style), x, y, width, height, false, live)
    } else {
        let x = field_int(fields, "x", 0)?;
        let y = field_int(fields, "y", 0)?;
        let width = field_int(fields, "width", defaults.default_window_width)?;
        let height = field_int(fields, "height", defaults.default_window_height)?;
        validate_window_geometry(x, y, width, height, &displays)?;
        let resizable = field_bool(fields, "resizable", true)?;
        (None, None, x, y, width, height, resizable, false)
    };
    let (session, active_projectors, saved_layouts) = {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = load_state()?;
        let id = format!("projector-{}", state.next_id);
        state.next_id += 1;
        let session = ProjectorSession {
            id,
            mode: mode.clone(),
            source: source.clone(),
            badge: badge.clone(),
            safe_guides,
            monitor: monitor.clone(),
            style: style.clone(),
            x,
            y,
            width,
            height,
            always_on_top,
            hide_cursor,
            save_on_exit,
            resizable,
            aspect_locked,
            monitor_live,
            opened_ms: epoch_millis(),
            frames: 0,
            last_frame: None,
        };
        // The layout of a projector that asked for it is saved when this
        // process ends, not now: the layout that survives is the layout the
        // projector had when it was last on the screen.
        state.projectors.push(session.clone());
        save_state(&state)?;
        SESSION_MUTATED_OR_RESTORED.store(true, Ordering::Release);
        (
            session,
            state.projectors.len(),
            pending_layout_count(&state),
        )
    };
    let window = open_native_window(&session);
    Ok(json!({
        "action": "open",
        "projector": session.to_json(),
        "active_projectors": active_projectors,
        "saved_layouts": saved_layouts,
        "window": window,
    }))
}

/// Encode one frame as a single-frame H.264 MP4 container, writing it to
/// `path` and returning the bytes plus the even dimensions it carries.
fn encode_mp4(
    canvas_width: u32,
    canvas_height: u32,
    rgba: &[u8],
    path: &Path,
) -> R<(Vec<u8>, u32, u32)> {
    use crate::media_pipeline::{color::rgb24_to_yuv420p, h264::RealH264Encoder, mp4::Mp4Writer};
    let w = canvas_width as usize & !1;
    let h = canvas_height as usize & !1;
    if w < 2 || h < 2 {
        return Err("MP4 output requires an even frame of at least 2x2".to_owned());
    }
    let stride = canvas_width as usize;
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = y * stride * 4;
        for x in 0..w {
            let p = row + x * 4;
            rgb.extend_from_slice(&[rgba[p], rgba[p + 1], rgba[p + 2]]);
        }
    }
    let (y_plane, u_plane, v_plane) = rgb24_to_yuv420p(&rgb, w, h)?;
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let mut encoder = RealH264Encoder::new(w, h, 30, 8_000);
    let (compressed, _) = encoder.encode_yuv420p(&topology, &y_plane, &u_plane, &v_plane, 0, true);
    let result = (|| -> R<()> {
        let mut writer = Mp4Writer::create(path, w as u32, h as u32, 30, &Default::default(), &[])?;
        writer.set_video_config(encoder.avcc_record());
        writer.write_video_sample(&compressed.avcc_sample, true)?;
        writer.finish()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
        result?;
    }
    let encoded =
        fs::read(path).map_err(|e| format!("cannot read back {}: {e}", path.display()))?;
    if encoded.len() < 8 || &encoded[4..8] != b"ftyp" {
        return Err("the MP4 writer did not produce an MP4".to_owned());
    }
    Ok((encoded, w as u32, h as u32))
}

fn action_render_frame(fields: &Map<String, Value>) -> R<Value> {
    let defaults = defaults_from_fields(fields)?;
    let session = {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let state = load_state()?;
        let projector_id = match fields.get("projector") {
            Some(value) => value
                .as_str()
                .ok_or_else(|| format!("projector must be a string, found {}", json_kind(value)))?
                .to_owned(),
            None => state
                .projectors
                .first()
                .map(|session| session.id.clone())
                .ok_or("no active projector; open one first")?,
        };
        state
            .projectors
            .iter()
            .find(|session| session.id == projector_id)
            .cloned()
            .ok_or_else(|| format!("unknown projector '{projector_id}'"))?
    };
    let source = match fields.get("source") {
        Some(value) => validate_source_target(
            value
                .as_str()
                .ok_or_else(|| format!("source must be a string, found {}", json_kind(value)))?,
        )?,
        None => session.source.clone(),
    };
    let (canvas_width, canvas_height) = if session.mode == "windowed" || session.monitor_live {
        (session.width as u32, session.height as u32)
    } else {
        (
            defaults.default_window_width as u32,
            defaults.default_window_height as u32,
        )
    };
    validate_pixel_budget(
        canvas_width,
        canvas_height,
        default_operation_budget_bytes(),
    )?;
    let (frame, input) = match fields.get("source_path") {
        Some(value) => {
            let text = value.as_str().ok_or_else(|| {
                format!("source_path must be a string, found {}", json_kind(value))
            })?;
            let candidate = Path::new(text);
            if candidate.as_os_str().is_empty() {
                return Err("source_path is empty".to_owned());
            }
            reject_path_traversal(candidate, "source_path")?;
            // source_path names a file. A name that names no file is
            // refused rather than read as a source of the show: the show
            // sources are named by the source field, and a file that does
            // not exist is not a picture to draw.
            if !candidate.is_file() {
                return Err(format!("source_path {text} is not a file"));
            }
            let path = validate_source_path(candidate)?;
            let frame = decode_input_picture(&path)?;
            (frame, format!("file {}", path.display()))
        }
        None => source_frame(&source)?,
    };
    let overwrite = field_bool(fields, "overwrite", false)?;
    let output_text = fields
        .get("output")
        .and_then(Value::as_str)
        .ok_or("render_frame requires an output path")?;
    let output = validate_output_writable(Path::new(output_text), overwrite)?;
    let format = parse_output_format(&output)?;
    let safe_guides = field_bool(fields, "safe_guides", session.safe_guides)?;
    let badge = match fields.get("badge") {
        Some(value) => validate_badge(
            value
                .as_str()
                .ok_or_else(|| format!("badge must be a string, found {}", json_kind(value)))?,
        )?,
        None => session.badge.clone(),
    };
    let (mut pixels, framing) =
        frame_fitted(&frame, canvas_width, canvas_height, session.aspect_locked);
    if safe_guides {
        draw_safe_guides(&mut pixels, canvas_width, canvas_height);
    }
    if !badge.is_empty() {
        draw_badge(&mut pixels, canvas_width, canvas_height, &badge);
    }
    let (bytes, out_width, out_height) = match format {
        "png" => {
            let mut rgb = Vec::with_capacity(canvas_width as usize * canvas_height as usize);
            for pixel in pixels.chunks_exact(4) {
                rgb.push(
                    (u32::from(pixel[0]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[2]),
                );
            }
            let encoded = crate::snapshot_png::encode(
                canvas_width as usize,
                canvas_height as usize,
                &rgb,
                &[],
            );
            if !encoded.starts_with(&PNG_SIGNATURE) {
                return Err("the PNG encoder did not produce a PNG".to_owned());
            }
            (encoded, canvas_width, canvas_height)
        }
        "bmp" => {
            let encoded = encode_bmp(canvas_width, canvas_height, &pixels);
            if encoded.len() < 2 || &encoded[..2] != b"BM" {
                return Err("the BMP encoder did not produce a BMP".to_owned());
            }
            (encoded, canvas_width, canvas_height)
        }
        _ => {
            // The container is written beside the target and renamed over
            // it, so a reader never sees a half-written file.
            let temporary = temporary_path(&output);
            match encode_mp4(canvas_width, canvas_height, &pixels, &temporary) {
                Ok((bytes, width, height)) => {
                    fs::rename(&temporary, &output)
                        .map_err(|e| format!("cannot replace {}: {e}", output.display()))?;
                    (bytes, width, height)
                }
                Err(error) => {
                    let _ = fs::remove_file(&temporary);
                    return Err(error);
                }
            }
        }
    };
    if format != "mp4" {
        write_file_atomic(&output, &bytes)?;
    }
    let written = fs::metadata(&output)
        .map_err(|e| format!("cannot read back {}: {e}", output.display()))?
        .len();
    if written != bytes.len() as u64 {
        return Err(format!(
            "the written file carries {written} bytes, expected {}",
            bytes.len()
        ));
    }
    let receipt = FrameReceipt {
        path: output.display().to_string(),
        width: out_width,
        height: out_height,
        format: format.to_owned(),
        bytes: bytes.len() as u64,
        rendered_ms: epoch_millis(),
    };
    let frames = {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = load_state()?;
        if let Some(live) = state.projectors.iter_mut().find(|s| s.id == session.id) {
            live.frames += 1;
            live.last_frame = Some(receipt.clone());
            let count = live.frames;
            save_state(&state)?;
            count
        } else {
            session.frames + 1
        }
    };
    // The rendered frame is the picture the projector window shows.
    let pin_static = fields.contains_key("source_path");
    let window =
        if i64::from(canvas_width) == session.width && i64::from(canvas_height) == session.height {
            present_native_window(
                &session,
                &ProjectorPicture {
                    width: canvas_width,
                    height: canvas_height,
                    rgba: pixels.clone(),
                },
                pin_static,
            )
        } else {
            refresh_native_window(&session)
        };
    Ok(json!({
        "action": "render_frame",
        "projector": session.id,
        "source": source,
        "input": input,
        "width": out_width,
        "height": out_height,
        "format": format,
        "bytes": receipt.bytes,
        "output": receipt.path,
        "overwrite": overwrite,
        "window": window,
        "framing": {
            "mode": framing.mode,
            "top": framing.top,
            "bottom": framing.bottom,
            "left": framing.left,
            "right": framing.right,
        },
        "safe_guides": safe_guides,
        "badge": badge,
        "frames": frames,
        "rendered_ms": receipt.rendered_ms,
    }))
}

fn action_configure(fields: &Map<String, Value>) -> R<Value> {
    use crate::settings_registry::SettingValue;
    let mut settings = crate::engine_cli::runtime_settings().map_err(|e| e.to_string())?;
    let mut written: Vec<String> = Vec::new();
    let mut values = serde_json::Map::new();
    if let Some(value) = fields.get("default_mode") {
        let mode = format_enum(
            "default mode",
            value.as_str().ok_or("default_mode must be a string")?,
            &["fullscreen", "windowed"],
        )?;
        settings
            .set_user(KEY_DEFAULT_MODE, SettingValue::Text(mode.clone()))
            .map_err(|e| e.to_string())?;
        written.push(KEY_DEFAULT_MODE.to_owned());
        values.insert("default_mode".to_owned(), json!(mode));
    }
    for (key, field) in [
        (KEY_ALWAYS_ON_TOP, "always_on_top"),
        (KEY_SAVE_ON_EXIT, "save_projectors_on_exit"),
        (KEY_HIDE_CURSOR, "hide_cursor"),
        (KEY_PRESERVE_ASPECT, "preserve_aspect_ratio"),
    ] {
        if let Some(value) = fields.get(field) {
            let boolean = value
                .as_bool()
                .ok_or_else(|| format!("{field} must be true or false"))?;
            settings
                .set_user(key, SettingValue::Bool(boolean))
                .map_err(|e| e.to_string())?;
            written.push(key.to_owned());
            values.insert(field.to_owned(), json!(boolean));
        }
    }
    if let Some(value) = fields.get("default_monitor") {
        let index = value
            .as_i64()
            .ok_or("default_monitor must be a whole number")?;
        let displays = live_displays();
        if !disc_library::projector_limits::monitor_index_binds(index, displays.len()) {
            return Err(disc_library::projector_limits::monitor_index_refusal(
                index,
                displays.len(),
            ));
        }
        settings
            .set_user(KEY_DEFAULT_MONITOR, SettingValue::Int(i128::from(index)))
            .map_err(|e| e.to_string())?;
        written.push(KEY_DEFAULT_MONITOR.to_owned());
        values.insert("default_monitor".to_owned(), json!(index));
    }
    for (key, field) in [
        (KEY_DEFAULT_WINDOW_WIDTH, "default_window_width"),
        (KEY_DEFAULT_WINDOW_HEIGHT, "default_window_height"),
    ] {
        if let Some(value) = fields.get(field) {
            let edge = value
                .as_i64()
                .ok_or("the dimension must be a whole number")?;
            if edge < 1 || edge > MAX_WINDOW_EDGE {
                return Err(format!(
                    "{key} {edge} is out of range (1..={MAX_WINDOW_EDGE})"
                ));
            }
            settings
                .set_user(key, SettingValue::Int(i128::from(edge)))
                .map_err(|e| e.to_string())?;
            written.push(key.to_owned());
            values.insert(field.to_owned(), json!(edge));
        }
    }
    if written.is_empty() {
        return Err("configure requires at least one output_projector setting".to_owned());
    }
    let eff_w = settings
        .get_int(KEY_DEFAULT_WINDOW_WIDTH)
        .map_err(|e| e.to_string())? as u32;
    let eff_h = settings
        .get_int(KEY_DEFAULT_WINDOW_HEIGHT)
        .map_err(|e| e.to_string())? as u32;
    validate_pixel_budget(eff_w, eff_h, default_operation_budget_bytes())?;
    crate::engine_cli::save_runtime_settings(&settings).map_err(|e| e.to_string())?;
    Ok(json!({
        "action": "configure",
        "settings": Value::Object(values),
        "saved": written,
        "defaults": settings_status()?,
    }))
}

fn action_close(fields: &Map<String, Value>) -> R<Value> {
    let projector_id = fields
        .get("projector")
        .and_then(Value::as_str)
        .ok_or("close requires a projector id")?;
    let (closed, active_projectors, saved_layouts) = {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = load_state()?;
        let index = state
            .projectors
            .iter()
            .position(|session| session.id == projector_id)
            .ok_or_else(|| format!("unknown projector '{projector_id}'"))?;
        let closed = state.projectors.remove(index);
        state
            .saved_layouts
            .retain(|layout| layout.id != projector_id);
        save_state(&state)?;
        SESSION_MUTATED_OR_RESTORED.store(true, Ordering::Release);
        (closed, state.projectors.len(), pending_layout_count(&state))
    };
    let window_closed = close_native_window(projector_id);
    Ok(json!({
        "action": "close",
        "closed": closed.to_json(),
        "active_projectors": active_projectors,
        "saved_layouts": saved_layouts,
        "window_closed": window_closed,
    }))
}

fn action_close_all() -> R<Value> {
    let (closed, saved_layouts) = {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = load_state()?;
        let closed: Vec<String> = state
            .projectors
            .iter()
            .map(|session| session.id.clone())
            .collect();
        state.projectors.clear();
        state.saved_layouts.clear();
        save_state(&state)?;
        SESSION_MUTATED_OR_RESTORED.store(true, Ordering::Release);
        (closed, pending_layout_count(&state))
    };
    let windows_closed = close_all_native_windows();
    Ok(json!({
        "action": "close_all",
        "closed": closed,
        "closed_count": closed.len(),
        "active_projectors": 0,
        "saved_layouts": saved_layouts,
        "windows_closed": windows_closed,
    }))
}

fn action_status() -> R<Value> {
    let state = {
        let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        load_state()?
    };
    let windows = OPEN_WINDOWS
        .lock()
        .map(|mut windows| {
            windows.retain(|open| !open.window.is_closed_by_user());
            windows
                .iter()
                .map(|open| {
                    json!({
                        "projector": open.id,
                        "window_id": open.window.id(),
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    // The scenes the studio keeps are the targets a projector may show, so
    // the status names them.
    let scenes = crate::projector_feed::ProjectorFeed::load()
        .map(|feed| feed.scene_names())
        .unwrap_or_default();
    Ok(json!({
        "action": "status",
        "projectors": state.projectors.iter().map(ProjectorSession::to_json).collect::<Vec<_>>(),
        "saved_layouts": state.saved_layouts.iter().map(ProjectorSession::to_json).collect::<Vec<_>>(),
        "settings": settings_status()?,
        "active_count": state.projectors.len(),
        "saved_layout_count": state.saved_layouts.len(),
        "windows": windows,
        "scenes": scenes,
    }))
}

// ---------------------------------------------------------------------------
// The operation entry point
// ---------------------------------------------------------------------------

/// Run one output projector operation.
pub fn operation(input: &Value) -> R<Value> {
    let fields: Map<String, Value> = input
        .as_object()
        .cloned()
        .ok_or("the output projector input must be an object")?;
    validate_request_fields(&fields)?;
    let action = match fields.get("action") {
        Some(value) => value.as_str().ok_or("action must be a string")?.to_owned(),
        None => "status".to_owned(),
    };
    match action.as_str() {
        "targets" => action_targets(),
        "open" => action_open(&fields),
        "render_frame" => action_render_frame(&fields),
        "configure" => action_configure(&fields),
        "close" => action_close(&fields),
        "close_all" => action_close_all(),
        _ => action_status(),
    }
}

#[cfg(test)]
mod projector_regression_tests {
    use super::*;

    #[test]
    fn negative_multimonitor_coordinates_inside_virtual_desktop_are_accepted() {
        let displays = vec![
            LiveDisplay {
                index: 0,
                id: "left".to_owned(),
                name: "Left".to_owned(),
                x: -1920,
                y: -120,
                width: 1920,
                height: 1080,
                primary: false,
            },
            LiveDisplay {
                index: 1,
                id: "primary".to_owned(),
                name: "Primary".to_owned(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                primary: true,
            },
        ];
        assert!(
            validate_window_geometry(-1920, -120, 640, 360, &displays).is_ok(),
            "negative top-left coordinates on a left/above secondary display must be accepted"
        );
        assert!(
            validate_window_geometry(-500, 100, 640, 360, &displays).is_ok(),
            "negative x inside virtual desktop must be accepted"
        );
        let too_left = validate_window_geometry(-1921, 0, 640, 360, &displays).unwrap_err();
        assert!(too_left.contains("-1921"), "{too_left}");
        let too_high = validate_window_geometry(0, -121, 640, 360, &displays).unwrap_err();
        assert!(too_high.contains("-121"), "{too_high}");
    }

    #[test]
    fn pixel_budget_honors_memory_budget_without_hardcoded_8k_cap() {
        let two_gib = 2usize * 1024 * 1024 * 1024;
        assert!(
            validate_pixel_budget(16_384, 16_384, two_gib).is_ok(),
            "16384x16384 must be allowed when within the active memory budget"
        );
        let small = 64usize * 1024 * 1024;
        assert!(
            validate_pixel_budget(16_384, 16_384, small).is_err(),
            "16384x16384 must be refused when exceeding the active memory budget"
        );
    }

    // --- Pure-Rust PNG/zlib test helpers for comprehensive decoder coverage ---

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                used: 0,
            }
        }

        fn write_lsb(&mut self, value: u32, count: usize) {
            for i in 0..count {
                let bit = ((value >> i) & 1) as u8;
                self.cur |= bit << self.used;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }

        fn write_msb(&mut self, value: u32, count: usize) {
            for i in (0..count).rev() {
                let bit = ((value >> i) & 1) as u8;
                self.cur |= bit << self.used;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.used > 0 {
                self.bytes.push(self.cur);
            }
            self.bytes
        }
    }

    fn zlib_wrap_raw_deflate(deflate: &[u8], raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + deflate.len() + 4);
        out.extend_from_slice(&[0x78, 0x9c]);
        out.extend_from_slice(deflate);
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    /// Encode raw bytes as a fixed-Huffman (BTYPE=01) zlib stream with LZ77 back-references.
    fn zlib_fixed_huffman(raw: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write_lsb(1, 1); // BFINAL = 1
        w.write_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
        let write_lit = |w: &mut BitWriter, sym: u16| match sym {
            0..=143 => w.write_msb(0x30 + u32::from(sym), 8),
            144..=255 => w.write_msb(0x190 + u32::from(sym - 144), 9),
            256..=279 => w.write_msb(u32::from(sym - 256), 7),
            280..=287 => w.write_msb(0xC0 + u32::from(sym - 280), 8),
            _ => unreachable!(),
        };
        let mut i = 0usize;
        while i < raw.len() {
            // Exercise distance codes >= 2 (0 extra bits for dist 3/4, 1+ extra bits for dist >= 5)
            // as well as distance 1 RLE.
            let mut matched = false;
            for &(dist, dcode, dextra_bits, dextra_val) in &[
                (6usize, 4u32, 1usize, 1u32),
                (5usize, 4u32, 1usize, 0u32),
                (4usize, 3u32, 0usize, 0u32),
                (3usize, 2u32, 0usize, 0u32),
                (1usize, 0u32, 0usize, 0u32),
            ] {
                if i >= dist && i + 3 <= raw.len() {
                    let mut run = 0usize;
                    while i + run < raw.len() && raw[i + run] == raw[i + run - dist] && run < 10 {
                        run += 1;
                    }
                    if run >= 3 {
                        write_lit(&mut w, 257 + (run as u16 - 3));
                        w.write_msb(dcode, 5);
                        if dextra_bits > 0 {
                            w.write_lsb(dextra_val, dextra_bits);
                        }
                        i += run;
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                write_lit(&mut w, u16::from(raw[i]));
                i += 1;
            }
        }
        write_lit(&mut w, 256); // end-of-block
        zlib_wrap_raw_deflate(&w.finish(), raw)
    }

    /// Encode raw bytes as a dynamic-Huffman (BTYPE=10) zlib stream exercising
    /// `read_dynamic_trees`, code-length repeats (16/17/18), and LZ77 distance codes.
    fn zlib_dynamic_huffman(raw: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write_lsb(1, 1); // BFINAL = 1
        w.write_lsb(2, 2); // BTYPE = 10 (dynamic Huffman)
                           // HLIT = 258 (symbols 0..=257), HDIST = 2 (distance codes 0..=1), HCLEN = 19.
        w.write_lsb(258 - 257, 5);
        w.write_lsb(2 - 1, 5);
        w.write_lsb(19 - 4, 4);
        // Code-length alphabet: give symbols 0, 1, 8, 9, 16, 17, 18 explicit 3-bit lengths.
        // ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
        let mut cl_lens = [0u8; 19];
        cl_lens[0] = 3;
        cl_lens[1] = 3;
        cl_lens[8] = 3;
        cl_lens[9] = 3;
        cl_lens[16] = 3;
        cl_lens[17] = 3;
        cl_lens[18] = 3;
        const ORDER: [usize; 19] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];
        for &sym in &ORDER {
            w.write_lsb(u32::from(cl_lens[sym]), 3);
        }
        // Canonical 3-bit codes for sorted symbols [0, 1, 8, 9, 16, 17, 18] are 0..=6:
        // 0 -> 000, 1 -> 001, 8 -> 010, 9 -> 011, 16 -> 100, 17 -> 101, 18 -> 110.
        let write_cl = |w: &mut BitWriter, sym: u8| {
            let code = match sym {
                0 => 0u32,
                1 => 1,
                8 => 2,
                9 => 3,
                16 => 4,
                17 => 5,
                18 => 6,
                _ => unreachable!(),
            };
            w.write_msb(code, 3);
        };
        // Literal/length lengths for 258 symbols:
        // 0..=253 -> length 8 (254 symbols), 254..=257 -> length 9 (4 symbols).
        // Check Kraft: 254 * 2^-8 + 4 * 2^-9 = 508/512 + 4/512 = 1.0 exact!
        write_cl(&mut w, 8); // symbol 0 = 8
        let mut remaining = 253usize;
        while remaining > 0 {
            if remaining >= 3 {
                let rep = remaining.min(6);
                write_cl(&mut w, 16); // repeat previous (8)
                w.write_lsb((rep - 3) as u32, 2);
                remaining -= rep;
            } else {
                write_cl(&mut w, 8);
                remaining -= 1;
            }
        }
        for _ in 0..4 {
            write_cl(&mut w, 9); // symbols 254, 255, 256 (EOB), 257 (len=3)
        }
        // Distance lengths for 2 symbols: 0 -> 1, 1 -> 1. (2 * 2^-1 = 1.0 exact!)
        write_cl(&mut w, 1);
        write_cl(&mut w, 1);

        // Canonical codes for lit/len:
        // len 8: symbols 0..=253 -> codes 0..=253
        // len 9: symbols 254..=257 -> codes (254 << 1) + (0..=3) = 508..=511
        let write_sym = |w: &mut BitWriter, sym: u16| {
            if sym <= 253 {
                w.write_msb(u32::from(sym), 8);
            } else {
                w.write_msb(508 + u32::from(sym - 254), 9);
            }
        };
        let mut i = 0usize;
        while i < raw.len() {
            if i >= 2
                && i + 3 <= raw.len()
                && raw[i] == raw[i - 2]
                && raw[i + 1] == raw[i - 1]
                && raw[i + 2] == raw[i - 2]
            {
                write_sym(&mut w, 257); // length 3
                w.write_msb(1, 1); // distance code 1 -> distance 2
                i += 3;
            } else {
                write_sym(&mut w, u16::from(raw[i]));
                i += 1;
            }
        }
        write_sym(&mut w, 256); // EOB
        zlib_wrap_raw_deflate(&w.finish(), raw)
    }

    fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32_chunk(kind, payload).to_be_bytes());
    }

    fn encode_test_png(
        width: u32,
        height: u32,
        depth: u8,
        color: u8,
        interlace: u8,
        palette: Option<&[u8]>,
        trns: Option<&[u8]>,
        raw_scanlines: &[u8],
        mode: &str,
    ) -> Vec<u8> {
        let mut out = PNG_SIGNATURE.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[depth, color, 0, 0, interlace]);
        png_chunk(&mut out, b"IHDR", &ihdr);
        if let Some(plte) = palette {
            png_chunk(&mut out, b"PLTE", plte);
        }
        if let Some(t) = trns {
            png_chunk(&mut out, b"tRNS", t);
        }
        let zlib = match mode {
            "fixed" => zlib_fixed_huffman(raw_scanlines),
            "dynamic" => zlib_dynamic_huffman(raw_scanlines),
            _ => {
                let mut z = vec![0x78, 0x01];
                let mut chunks = raw_scanlines.chunks(65_535).peekable();
                while let Some(c) = chunks.next() {
                    z.push(if chunks.peek().is_none() { 1 } else { 0 });
                    z.extend_from_slice(&(c.len() as u16).to_le_bytes());
                    z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
                    z.extend_from_slice(c);
                }
                z.extend_from_slice(&adler32(raw_scanlines).to_be_bytes());
                z
            }
        };
        png_chunk(&mut out, b"IDAT", &zlib);
        png_chunk(&mut out, b"IEND", &[]);
        out
    }

    fn apply_png_filter(kind: u8, row: &[u8], prev: &[u8], bpp: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(row.len() + 1);
        out.push(kind);
        for x in 0..row.len() {
            let left = if x >= bpp { u32::from(row[x - bpp]) } else { 0 };
            let up = u32::from(prev[x]);
            let up_left = if x >= bpp {
                u32::from(prev[x - bpp])
            } else {
                0
            };
            let pred = match kind {
                0 => 0u8,
                1 => left as u8,
                2 => up as u8,
                3 => ((left + up) / 2) as u8,
                4 => paeth_predictor(left, up, up_left) as u8,
                _ => unreachable!(),
            };
            out.push(row[x].wrapping_sub(pred));
        }
        out
    }

    #[test]
    fn decode_png_roundtrips_self_emitted_small_and_multiblock_pngs() {
        // 1. Small 16x12 patterned RGB PNG written by snapshot_png::encode.
        let (w, h) = (16u32, 12u32);
        let mut rgb = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 17) & 0xFF) as u8;
                let g = ((y * 21) & 0xFF) as u8;
                let b = (((x + y) * 9) & 0xFF) as u8;
                rgb.push((u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b));
            }
        }
        let encoded = crate::snapshot_png::encode(w as usize, h as usize, &rgb, &[]);
        let decoded = decode_png(&encoded).expect("self-emitted PNG must decode cleanly");
        assert_eq!((decoded.width, decoded.height), (w, h));
        for y in 0..h {
            for x in 0..w {
                let expected = [
                    ((x * 17) & 0xFF) as u8,
                    ((y * 21) & 0xFF) as u8,
                    (((x + y) * 9) & 0xFF) as u8,
                    255,
                ];
                assert_eq!(decoded.get(x, y), expected, "mismatch at ({x},{y})");
            }
        }

        // 2. Multi-block (> 65535 raw bytes) PNG written by snapshot_png::encode (200x160 = 96160 raw bytes).
        let (mw, mh) = (200u32, 160u32);
        let mut mrgb = Vec::with_capacity((mw * mh) as usize);
        for y in 0..mh {
            for x in 0..mw {
                let r = ((x.wrapping_mul(3) + y) & 0xFF) as u8;
                let g = ((y.wrapping_mul(5)) & 0xFF) as u8;
                let b = ((x ^ y) & 0xFF) as u8;
                mrgb.push((u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b));
            }
        }
        let multi = crate::snapshot_png::encode(mw as usize, mh as usize, &mrgb, &[]);
        let mdecoded = decode_png(&multi).expect("multi-block stored PNG must decode cleanly");
        assert_eq!((mdecoded.width, mdecoded.height), (mw, mh));
        for (x, y) in [(0u32, 0u32), (199, 0), (100, 80), (0, 159), (199, 159)] {
            let expected = [
                ((x.wrapping_mul(3) + y) & 0xFF) as u8,
                ((y.wrapping_mul(5)) & 0xFF) as u8,
                ((x ^ y) & 0xFF) as u8,
                255,
            ];
            assert_eq!(
                mdecoded.get(x, y),
                expected,
                "multi-block mismatch at ({x},{y})"
            );
        }
    }

    #[test]
    fn decode_png_handles_all_five_filters_fixed_and_dynamic_huffman_and_color_types() {
        // Verify RFC 1951 distance and length table continuity invariants.
        for i in 0..PNG_DISTANCE_BASE.len() - 1 {
            let expected_next = u32::from(PNG_DISTANCE_BASE[i]) + (1u32 << PNG_DISTANCE_EXTRA[i]);
            assert_eq!(
                expected_next,
                u32::from(PNG_DISTANCE_BASE[i + 1]),
                "distance table discontinuity at code {i}"
            );
        }
        for i in 0..PNG_LENGTH_BASE.len() - 2 {
            let expected_next = u32::from(PNG_LENGTH_BASE[i]) + (1u32 << PNG_LENGTH_EXTRA[i]);
            assert_eq!(
                expected_next,
                u32::from(PNG_LENGTH_BASE[i + 1]),
                "length table discontinuity at code {}",
                257 + i
            );
        }

        let (w, h) = (10u32, 10u32);
        // Build a rich RGB image where every row uses a different filter (0..=4 cycling).
        let mut rows: Vec<Vec<u8>> = Vec::new();
        for y in 0..h {
            let mut row = Vec::with_capacity(w as usize * 3);
            for x in 0..w {
                row.push(((x * 25 + y * 7) & 0xFF) as u8);
                row.push(((y * 23 + 40) & 0xFF) as u8);
                row.push((((x * 13) ^ (y * 19)) & 0xFF) as u8);
            }
            rows.push(row);
        }
        let mut raw = Vec::new();
        let zero = vec![0u8; w as usize * 3];
        for y in 0..h as usize {
            let prev = if y == 0 { &zero[..] } else { &rows[y - 1][..] };
            raw.extend_from_slice(&apply_png_filter((y % 5) as u8, &rows[y], prev, 3));
        }
        for mode in ["stored", "fixed", "dynamic"] {
            let png = encode_test_png(w, h, 8, 2, 0, None, None, &raw, mode);
            let decoded = decode_png(&png)
                .unwrap_or_else(|e| panic!("RGB {mode} all-filters PNG failed: {e}"));
            for y in 0..h {
                for x in 0..w {
                    let i = x as usize * 3;
                    let expected = [
                        rows[y as usize][i],
                        rows[y as usize][i + 1],
                        rows[y as usize][i + 2],
                        255,
                    ];
                    assert_eq!(
                        decoded.get(x, y),
                        expected,
                        "{mode} RGB mismatch at ({x},{y})"
                    );
                }
            }
        }

        // RGBA (color=6, bpp=4) with Paeth filter + dynamic Huffman.
        let mut rgba_rows: Vec<Vec<u8>> = Vec::new();
        for y in 0..5u32 {
            let mut row = Vec::new();
            for x in 0..6u32 {
                row.extend_from_slice(&[
                    (x * 40) as u8,
                    (y * 50) as u8,
                    ((x + y) * 20) as u8,
                    200u8.wrapping_add(x as u8),
                ]);
            }
            rgba_rows.push(row);
        }
        let mut rgba_raw = Vec::new();
        let zero4 = vec![0u8; 6 * 4];
        for y in 0..5 {
            let prev = if y == 0 {
                &zero4[..]
            } else {
                &rgba_rows[y - 1][..]
            };
            rgba_raw.extend_from_slice(&apply_png_filter(4, &rgba_rows[y], prev, 4));
        }
        let rgba_png = encode_test_png(6, 5, 8, 6, 0, None, None, &rgba_raw, "dynamic");
        let rgba_dec = decode_png(&rgba_png).expect("RGBA Paeth dynamic PNG must decode");
        assert_eq!(rgba_dec.get(3, 2), [120, 100, 100, 203]);

        // Grayscale (color=0) with tRNS key + Grayscale+Alpha (color=4) + Indexed Palette (color=3) with tRNS.
        let gray_raw = [0u8, 10, 42, 200, 0, 42, 255, 0];
        let gray_png = encode_test_png(3, 2, 8, 0, 0, None, Some(&[0, 42]), &gray_raw, "fixed");
        let gray_dec = decode_png(&gray_png).expect("Grayscale+tRNS PNG must decode");
        assert_eq!(gray_dec.get(0, 0), [10, 10, 10, 255]);
        assert_eq!(gray_dec.get(1, 0), [42, 42, 42, 0]);
        assert_eq!(gray_dec.get(2, 0), [200, 200, 200, 255]);

        let ga_raw = [0u8, 90, 128, 180, 255];
        let ga_png = encode_test_png(2, 1, 8, 4, 0, None, None, &ga_raw, "fixed");
        let ga_dec = decode_png(&ga_png).expect("Grayscale+Alpha PNG must decode");
        assert_eq!(ga_dec.get(0, 0), [90, 90, 90, 128]);
        assert_eq!(ga_dec.get(1, 0), [180, 180, 180, 255]);

        let palette = [255u8, 0, 0, 0, 255, 0, 0, 0, 255];
        let trns = [255u8, 128, 0];
        let pal_raw = [0u8, 0, 1, 2];
        let pal_png = encode_test_png(
            3,
            1,
            8,
            3,
            0,
            Some(&palette),
            Some(&trns),
            &pal_raw,
            "fixed",
        );
        let pal_dec = decode_png(&pal_png).expect("Indexed Palette+tRNS PNG must decode");
        assert_eq!(pal_dec.get(0, 0), [255, 0, 0, 255]);
        assert_eq!(pal_dec.get(1, 0), [0, 255, 0, 128]);
        assert_eq!(pal_dec.get(2, 0), [0, 0, 255, 0]);

        // Corrupt Adler-32 trailer is cleanly rejected.
        let mut corrupt = rgba_png.clone();
        // Rebuild IDAT with bad Adler-32.
        let mut bad_zlib = zlib_fixed_huffman(&ga_raw);
        let last = bad_zlib.len() - 1;
        bad_zlib[last] ^= 0xFF;
        corrupt.clear();
        corrupt.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 4, 0, 0, 0]);
        png_chunk(&mut corrupt, b"IHDR", &ihdr);
        png_chunk(&mut corrupt, b"IDAT", &bad_zlib);
        png_chunk(&mut corrupt, b"IEND", &[]);
        let err = decode_png(&corrupt).unwrap_err();
        assert!(
            err.contains("checksum"),
            "expected checksum error, got {err}"
        );
    }

    #[test]
    fn photo_slideshow_keeps_png_low_bits_and_projector_pixels() {
        let raw = [0, 0x80, 0xff, 0x20, 0x1c, 0xa0, 0xfc, 0x55, 0x31];
        let bytes = encode_test_png(1, 1, 16, 6, 0, None, None, &raw, "fixed");
        let still = still_picture(Path::new("photo.png"), &bytes).unwrap();
        assert_eq!(still.samples().as_ref(), &[0x80ff, 0x201c, 0xa0fc, 0x5531]);
        assert_eq!(
            decode_png(&bytes).unwrap().get(0, 0),
            [0x80, 0x20, 0xa0, 0x55]
        );
        let short = encode_test_png(1024, 512, 16, 6, 1, None, None, &raw, "fixed");
        assert!(still_picture(Path::new("short.png"), &short)
            .unwrap_err()
            .contains("truncated"));
    }

    #[test]
    fn decode_bmp_bytes_uses_bfoffbits_not_dib_header_size() {
        // 1. Standard 24-bit bottom-up BMP emitted by encode_bmp (bfOffBits == 54, biSize == 40).
        let (w, h) = (16u32, 12u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[255, 0, 0, 255]);
                let _ = (x, y);
            }
        }
        let bmp = encode_bmp(w, h, &rgba);
        let decoded = decode_bmp_bytes(&bmp, Path::new("red.bmp")).expect("24-bit BMP must decode");
        assert_eq!((decoded.width, decoded.height), (w, h));
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    decoded.get(x, y),
                    [255, 0, 0, 255],
                    "pixel ({x},{y}) must stay pure red without bfOffBits shift"
                );
            }
        }

        // 2. Extended 32-bit top-down BMP with custom padding before bfOffBits (bfOffBits == 70, biSize == 40).
        let mut ext = vec![0u8; 70 + 2 * 4 * 2];
        ext[0..2].copy_from_slice(b"BM");
        let file_len = ext.len() as u32;
        ext[2..6].copy_from_slice(&file_len.to_le_bytes());
        ext[10..14].copy_from_slice(&70u32.to_le_bytes()); // bfOffBits = 70
        ext[14..18].copy_from_slice(&40u32.to_le_bytes()); // biSize = 40
        ext[18..22].copy_from_slice(&2i32.to_le_bytes()); // width = 2
        ext[22..26].copy_from_slice(&(-2i32).to_le_bytes()); // top-down height = -2
        ext[26..28].copy_from_slice(&1u16.to_le_bytes());
        ext[28..30].copy_from_slice(&32u16.to_le_bytes());
        // Pixel (0,0) = BGRA(10, 20, 30, 240) -> RGBA(30, 20, 10, 240)
        ext[70..74].copy_from_slice(&[10, 20, 30, 240]);
        // Pixel (1,0) = BGRA(40, 50, 60, 255)
        ext[74..78].copy_from_slice(&[40, 50, 60, 255]);
        // Pixel (0,1) = BGRA(70, 80, 90, 128)
        ext[78..82].copy_from_slice(&[70, 80, 90, 128]);
        // Pixel (1,1) = BGRA(100, 110, 120, 255)
        ext[82..86].copy_from_slice(&[100, 110, 120, 255]);
        let dec_ext =
            decode_bmp_bytes(&ext, Path::new("topdown.bmp")).expect("32-bit top-down BMP");
        assert_eq!(dec_ext.get(0, 0), [30, 20, 10, 240]);
        assert_eq!(dec_ext.get(1, 0), [60, 50, 40, 255]);
        assert_eq!(dec_ext.get(0, 1), [90, 80, 70, 128]);
        assert_eq!(dec_ext.get(1, 1), [120, 110, 100, 255]);

        // 3. Invalid bfOffBits < 14 + biSize is refused cleanly.
        let mut bad = bmp.clone();
        bad[10..14].copy_from_slice(&40u32.to_le_bytes());
        let err = decode_bmp_bytes(&bad, Path::new("bad.bmp")).unwrap_err();
        assert!(
            err.contains("pixel offset"),
            "expected offset error, got {err}"
        );
    }

    #[test]
    fn badge_glyphs_render_left_to_right_without_horizontal_mirroring() {
        let sample = "LFPJ/\\2()";
        let width = (sample.len() as u32) * 6 + 4;
        let height = 10u32;
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        draw_text(&mut pixels, width, sample, 0, 0, 1, [255, 255, 255, 255]);
        let lit = |glyph_idx: u32, col: u32, row: u32| -> bool {
            let x = glyph_idx * 6 + col;
            let off = ((row * width + x) * 4) as usize;
            pixels[off] == 255
        };
        let glyph_rows = |glyph_idx: u32| -> Vec<String> {
            (0..7u32)
                .map(|row| {
                    (0..5u32)
                        .map(|col| if lit(glyph_idx, col, row) { '#' } else { '.' })
                        .collect::<String>()
                })
                .collect()
        };
        assert_eq!(
            glyph_rows(0),
            vec!["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
            "'L' must have its stem on the left (col 0)"
        );
        assert_eq!(
            glyph_rows(1),
            vec!["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
            "'F' must have its stem on the left and middle bar leaving col 4 dark"
        );
        assert_eq!(
            glyph_rows(2),
            vec!["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
            "'P' must open on the right"
        );
        assert_eq!(
            glyph_rows(3),
            vec!["....#", "....#", "....#", "....#", "#...#", "#...#", ".###."],
            "'J' must have its vertical stem on the right (col 4)"
        );
        assert_eq!(
            glyph_rows(4),
            vec!["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
            "'/' must slant top-right to bottom-left"
        );
        assert_eq!(
            glyph_rows(5),
            vec!["#....", ".#...", ".#...", "..#..", "...#.", "...#.", "....#"],
            "'\\' must slant top-left to bottom-right"
        );
        assert_eq!(
            glyph_rows(6),
            vec![".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"],
            "'2' must render unmirrored"
        );
        assert_eq!(
            glyph_rows(7),
            vec!["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
            "'(' must curve left"
        );
        assert_eq!(
            glyph_rows(8),
            vec![".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
            "')' must curve right"
        );

        // Verify draw_badge at scale 2 renders 'L' and 'F' unmirrored at expected offsets.
        let (bw, bh) = (128u32, 64u32);
        let mut badge_px = vec![0u8; (bw * bh * 4) as usize];
        draw_badge(&mut badge_px, bw, bh, "LF");
        let badge_lit = |glyph_idx: u32, col: u32, row: u32| -> bool {
            let x = 14 + (glyph_idx * 6 + col) * 2;
            let y = 14 + row * 2;
            let off = ((y * bw + x) * 4) as usize;
            badge_px[off] == 255
        };
        assert!(
            badge_lit(0, 0, 0) && !badge_lit(0, 4, 0),
            "badge 'L' top-left stem"
        );
        assert!(
            badge_lit(1, 0, 3) && !badge_lit(1, 4, 3),
            "badge 'F' mid bar left-aligned"
        );
    }

    #[test]
    fn save_layouts_on_exit_preserves_live_resized_geometry_across_close_and_second_save() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("projector-double-save-exit");
        let session = ProjectorSession {
            id: "projector-0".to_owned(),
            mode: "windowed".to_owned(),
            source: "program".to_owned(),
            badge: String::new(),
            safe_guides: false,
            monitor: None,
            style: None,
            x: 10,
            y: 20,
            width: 320,
            height: 180,
            always_on_top: true,
            hide_cursor: false,
            save_on_exit: true,
            resizable: true,
            aspect_locked: true,
            monitor_live: false,
            opened_ms: 1,
            frames: 0,
            last_frame: None,
        };
        let transient = ProjectorSession {
            id: "projector-1".to_owned(),
            width: 9000,
            height: 8000,
            save_on_exit: false,
            ..session.clone()
        };
        {
            let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let state = ProjectorState {
                next_id: 2,
                projectors: vec![session, transient],
                saved_layouts: Vec::new(),
            };
            save_state(&state).expect("write initial state");
        }

        // First exit save captures the user-moved & resized live geometry for
        // save_on_exit sessions while leaving non-saved sessions untouched.
        apply_live_geometries_and_save_layouts(&[
            ("projector-0".to_owned(), 240, 150, 960, 540),
            ("projector-1".to_owned(), 0, 0, 1920, 1080),
        ]);
        // Closing native windows drains OPEN_WINDOWS before a potential second exit save.
        close_all_native_windows_on_exit();
        // A second save_layouts_on_exit() with empty OPEN_WINDOWS must never revert geometry.
        save_layouts_on_exit();

        let state = {
            let _guard = STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            load_state().expect("reload state")
        };
        assert_eq!(state.saved_layouts.len(), 1);
        let saved = &state.saved_layouts[0];
        assert_eq!(
            (saved.x, saved.y, saved.width, saved.height),
            (240, 150, 960, 540),
            "saved_layouts must keep moved/resized geometry after window close and second save"
        );
        assert_eq!(state.projectors.len(), 2);
        let proj = &state.projectors[0];
        assert_eq!(
            (proj.x, proj.y, proj.width, proj.height),
            (240, 150, 960, 540),
            "projectors must keep moved/resized geometry after first save"
        );
        let non_saved = &state.projectors[1];
        assert_eq!(
            (non_saved.width, non_saved.height),
            (9000, 8000),
            "non-saved session canvas dimensions must not be overwritten on exit"
        );
    }

    #[test]
    fn read_ppm_bytes_handles_whitespace_first_pixels_comments_and_maxval_scaling() {
        // 1. Dark gray [32, 32, 32] (0x20 space bytes) immediately following single `\n` delimiter.
        let mut dark_gray = b"P6\n4 4\n255\n".to_vec();
        for _ in 0..16 {
            dark_gray.extend_from_slice(&[32, 32, 32]);
        }
        let decoded = read_ppm_bytes(&dark_gray, Path::new("dark_gray.ppm"))
            .expect("P6 PPM starting with 0x20 pixel bytes must decode cleanly");
        assert_eq!((decoded.width, decoded.height), (4, 4));
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(decoded.get(x, y), [32, 32, 32, 255]);
            }
        }

        // 2. First pixel starting with LF (0x0A), TAB (0x09), VT (0x0B), FF (0x0C), CR (0x0D), and `#` (0x23).
        let special_pixels: [[u8; 3]; 6] = [
            [10, 128, 200],
            [9, 11, 12],
            [13, 32, 35],
            [35, 100, 200],
            [0x0b, 0x0c, 0x0d],
            [255, 0, 10],
        ];
        for (idx, first) in special_pixels.iter().enumerate() {
            let mut ppm = b"P6\n2 1\n255\n".to_vec();
            ppm.extend_from_slice(first);
            ppm.extend_from_slice(&[200, 150, 100]);
            let frame = read_ppm_bytes(&ppm, Path::new("ws_pixel.ppm"))
                .unwrap_or_else(|e| panic!("case {idx} first={first:?} failed: {e}"));
            assert_eq!(frame.get(0, 0), [first[0], first[1], first[2], 255]);
            assert_eq!(frame.get(1, 0), [200, 150, 100, 255]);
        }

        // 3. Netpbm `#` comments in multiple header positions (including inline after tokens).
        let mut commented =
            b"P6\n# Created by Netpbm\n# Second comment\n2 # width\n2 # height\n255\n".to_vec();
        commented.extend_from_slice(&[10, 20, 30, 32, 32, 32, 35, 40, 45, 250, 251, 252]);
        let frame = read_ppm_bytes(&commented, Path::new("commented.ppm"))
            .expect("P6 PPM with header comments must decode cleanly");
        assert_eq!(frame.get(0, 0), [10, 20, 30, 255]);
        assert_eq!(frame.get(1, 0), [32, 32, 32, 255]);
        assert_eq!(frame.get(0, 1), [35, 40, 45, 255]);
        assert_eq!(frame.get(1, 1), [250, 251, 252, 255]);

        // 4. Non-255 8-bit maxval (15) and 16-bit big-endian maxval (65535) scaling.
        let mut max15 = b"P6 2 1 15 ".to_vec();
        max15.extend_from_slice(&[0, 15, 8, 15, 0, 5]);
        let scaled8 = read_ppm_bytes(&max15, Path::new("max15.ppm")).expect("maxval=15 PPM");
        assert_eq!(scaled8.get(0, 0), [0, 255, 136, 255]);
        assert_eq!(scaled8.get(1, 0), [255, 0, 85, 255]);

        let mut max16 = b"P6\n# 16-bit big-endian\n2 1\n65535\n".to_vec();
        // Pixel (0,0): R=0x0A00 (2560 -> 10), G=0x8000 (32768 -> 128), B=0xFFFF (65535 -> 255)
        max16.extend_from_slice(&[0x0A, 0x00, 0x80, 0x00, 0xFF, 0xFF]);
        // Pixel (1,0): R=0x2020 (8224 -> 32), G=0x0000 (0), B=0xC8C8 (51400 -> 200)
        max16.extend_from_slice(&[0x20, 0x20, 0x00, 0x00, 0xC8, 0xC8]);
        let scaled16 = read_ppm_bytes(&max16, Path::new("max16.ppm")).expect("16-bit P6 PPM");
        assert_eq!(scaled16.get(0, 0), [10, 128, 255, 255]);
        assert_eq!(scaled16.get(1, 0), [32, 0, 200, 255]);

        // 5. Out-of-range maxval (0 or 65536) is rejected cleanly.
        assert!(read_ppm_bytes(b"P6\n1 1\n0\n\x00\x00\x00", Path::new("z.ppm")).is_err());
        assert!(read_ppm_bytes(
            b"P6\n1 1\n65536\n\x00\x00\x00\x00\x00\x00",
            Path::new("hi.ppm")
        )
        .is_err());

        // 6. Corrupt `.png` file returns a PNG error instead of falling back to PPM.
        // Use a local scratch directory that does not mutate `DISC_LIBRARY_DATA`,
        // keeping this unit test completely free of process-environment races.
        let dir = LocalScratchDir::new("corrupt-png-no-ppm-fallback");
        let corrupt_png = dir.path.join("broken.png");
        fs::write(&corrupt_png, b"not-a-valid-png-payload").unwrap();
        let err = decode_input_picture(&corrupt_png).unwrap_err();
        assert!(
            err.contains("PNG") && !err.contains("PPM"),
            "corrupt .png must fail with a PNG error rather than PPM fallback: {err}"
        );
    }

    struct LocalScratchDir {
        path: std::path::PathBuf,
    }

    impl LocalScratchDir {
        fn new(label: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "disc-library-output-projector-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create local scratch dir");
            Self { path }
        }
    }

    impl Drop for LocalScratchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn corrupt_png_decode_scratch_dir_never_mutates_disc_library_data() {
        let _lock = crate::overrides::test_env_lock();
        let before = std::env::var_os("DISC_LIBRARY_DATA");
        {
            let dir = LocalScratchDir::new("env-isolation-check");
            assert_eq!(
                std::env::var_os("DISC_LIBRARY_DATA"),
                before,
                "LocalScratchDir must not mutate DISC_LIBRARY_DATA"
            );
            let corrupt_png = dir.path.join("broken.png");
            fs::write(&corrupt_png, b"not-a-png").unwrap();
            let err = decode_input_picture(&corrupt_png).unwrap_err();
            assert!(err.contains("PNG") && !err.contains("PPM"), "{err}");
            assert_eq!(
                std::env::var_os("DISC_LIBRARY_DATA"),
                before,
                "decode_input_picture must not mutate DISC_LIBRARY_DATA"
            );
        }
        assert_eq!(
            std::env::var_os("DISC_LIBRARY_DATA"),
            before,
            "dropping LocalScratchDir must leave DISC_LIBRARY_DATA untouched"
        );
    }

    #[test]
    fn render_frame_rejects_source_path_traversal_before_existence_check() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("projector-source-path-traversal");
        let targets = operation(&json!({"action": "targets"})).expect("targets");
        let (x, y) = targets["displays"]
            .as_array()
            .and_then(|list| list.first())
            .map(|d| (d["x"].as_i64().unwrap_or(0), d["y"].as_i64().unwrap_or(0)))
            .unwrap_or((0, 0));
        let open = operation(&json!({
            "action": "open",
            "mode": "windowed",
            "source": "program",
            "x": x,
            "y": y,
            "width": 320,
            "height": 180
        }))
        .expect("open windowed projector");
        let projector_id = open["projector"]["id"]
            .as_str()
            .expect("projector id")
            .to_owned();
        let out_path = data.path.join("out.png");

        // 1. Nonexistent parent-dir traversal fails with '..' traversal error, not 'is not a file'.
        let err_parent = operation(&json!({
            "action": "render_frame",
            "projector": projector_id,
            "source_path": "../does-not-exist.png",
            "output": out_path.to_string_lossy()
        }))
        .unwrap_err();
        assert!(
            err_parent.contains("must not contain '..'"),
            "nonexistent '..' source_path must report traversal first: {err_parent}"
        );

        // 2. Nonexistent cur-dir traversal fails with '.' traversal error, not 'is not a file'.
        let err_cur = operation(&json!({
            "action": "render_frame",
            "projector": projector_id,
            "source_path": "./does-not-exist.png",
            "output": out_path.to_string_lossy()
        }))
        .unwrap_err();
        assert!(
            err_cur.contains("must not contain '.'"),
            "nonexistent '.' source_path must report traversal first: {err_cur}"
        );

        // 3. Regular missing file without traversal still reports 'is not a file'.
        let missing = data.path.join("no-such-picture.png");
        let err_missing = operation(&json!({
            "action": "render_frame",
            "projector": projector_id,
            "source_path": missing.to_string_lossy(),
            "output": out_path.to_string_lossy()
        }))
        .unwrap_err();
        assert!(
            err_missing.contains("is not a file"),
            "regular missing source_path must report 'is not a file': {err_missing}"
        );

        // Clean up any opened native window on this host.
        let _ = operation(&json!({"action": "close_all"}));
    }

    #[test]
    fn frame_fitted_and_encode_bmp_multicore_match_single_worker_bit_for_bit() {
        let mut src = Frame::new(320, 200).expect("source frame");
        for y in 0..src.height {
            for x in 0..src.width {
                src.put(
                    x,
                    y,
                    [
                        ((x * 5 + y * 3) & 0xff) as u8,
                        ((y * 9 + x) & 0xff) as u8,
                        ((x ^ y) & 0xff) as u8,
                        255,
                    ],
                );
            }
        }
        // Stretch, letterbox, and pillarbox canvases all exceed PARALLEL_PIXEL_THRESHOLD (65_536).
        for (cw, ch, preserve) in [
            (512u32, 384u32, false),
            (640u32, 240u32, true),
            (256u32, 480u32, true),
        ] {
            let (px1, fr1) = frame_fitted_with_workers(&src, cw, ch, preserve, 1);
            let (px4, fr4) = frame_fitted_with_workers(&src, cw, ch, preserve, 4);
            let (px_auto, fr_auto) = frame_fitted(&src, cw, ch, preserve);
            assert_eq!(fr1, fr4);
            assert_eq!(fr1, fr_auto);
            assert_eq!(
                px1, px4,
                "frame_fitted {cw}x{ch} preserve={preserve} mismatch"
            );
            assert_eq!(px1, px_auto);

            let bmp1 = encode_bmp_with_workers(cw, ch, &px1, 1);
            let bmp4 = encode_bmp_with_workers(cw, ch, &px1, 4);
            let bmp_auto = encode_bmp(cw, ch, &px1);
            assert_eq!(bmp1, bmp4, "encode_bmp {cw}x{ch} multicore mismatch");
            assert_eq!(bmp1, bmp_auto);
        }
    }
}
