// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust parser and multicore decoder for Amiga CDXL video streams.
//!
//! CDXL consists of a sequential chain of self-contained PAN chunks without a
//! global file header. Each chunk begins with a 32-byte big-endian PAN header
//! followed by optional color map entries, uncompressed video data (bit-planar,
//! line-interleaved bit-planar, chunky, byte-planar, or byte-line), optional
//! interleaved 8-bit signed PCM audio (mono or planar stereo where `audio_size`
//! gives the byte count per channel), and optional trailing chunk padding.
//!
//! Supported color modes include OCS/ECS 12-bit (`0x0RGB`) and AGA 24-bit
//! (`RRGGBB`) palettes, indexed RGB, Extra Half-Brite (EHB), Hold-And-Modify
//! (HAM6 and HAM8), direct 24-bit RGB, and YUV. Frame decoding is intra-coded
//! and runs in parallel across the configured CPU worker pool with
//! deterministic frame-order assembly and cooperative cancellation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Fixed byte length of every CDXL PAN chunk header.
pub const HEADER_SIZE: usize = 32;

/// Default audio sample rate in Hz when a standard CDXL header carries none.
pub const DEFAULT_SAMPLE_RATE: u32 = 11_025;

/// Default video frame rate when neither custom fps nor audio timing exists.
pub const DEFAULT_FPS: (u32, u32) = (15, 1);

/// Maximum single frame pixel count permitted by the parser (32 megapixels).
const MAX_FRAME_PIXELS: usize = 32 * 1024 * 1024;

/// Maximum palette size in bytes (256 entries × 3 bytes for 24-bit AGA).
const MAX_PALETTE_BYTES: usize = 768;

/// PAN chunk type byte (`header[0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    /// Custom/extended CDXL (`0`), including AGA extensions in bytes 24..32.
    Custom,
    /// Standard Commodore CDXL (`1`).
    Standard,
    /// Special CDXL (`2`).
    Special,
}

impl FileType {
    pub fn from_byte(byte: u8) -> Result<Self, String> {
        match byte {
            0 => Ok(Self::Custom),
            1 => Ok(Self::Standard),
            2 => Ok(Self::Special),
            other => Err(format!("Unsupported CDXL chunk type {other}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::Standard => "standard",
            Self::Special => "special",
        }
    }
}

/// Video color encoding (`header[1] & 0x07`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoding {
    /// Direct or palette-indexed RGB (including Extra Half-Brite).
    Rgb,
    /// Amiga Hold-And-Modify (HAM6 at 6 bpp, HAM8 at 8 bpp).
    Ham,
    /// YUV color encoding (paletted or 24-bit).
    Yuv,
    /// AVM / DCTV proprietary encoding (recognized for reporting, refused on decode).
    Avm,
}

impl VideoEncoding {
    pub fn from_bits(bits: u8) -> Result<Self, String> {
        match bits & 0x07 {
            0 => Ok(Self::Rgb),
            1 => Ok(Self::Ham),
            2 => Ok(Self::Yuv),
            3 => Ok(Self::Avm),
            other => Err(format!("Unknown CDXL video encoding code {other}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::Ham => "ham",
            Self::Yuv => "yuv",
            Self::Avm => "avm",
        }
    }
}

/// Pixel/plane storage layout (`header[1] & 0xE0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Plane-by-plane bitplanes (`0x00`), each row padded to a 16-bit word.
    BitPlanar,
    /// Chunky pixels (`0x20`): 8-bit indexed/HAM8 or 24-bit direct triplets.
    Chunky,
    /// Byte-planar (`0x40`): full planes of 8-bit component bytes.
    BytePlanar,
    /// Line-interleaved bitplanes (`0x80`), each row padded to a 16-bit word.
    BitLine,
    /// Line-interleaved byte planes (`0xC0`).
    ByteLine,
}

impl PixelFormat {
    pub fn from_bits(bits: u8) -> Result<Self, String> {
        match bits & 0xE0 {
            0x00 => Ok(Self::BitPlanar),
            0x20 => Ok(Self::Chunky),
            0x40 => Ok(Self::BytePlanar),
            0x80 => Ok(Self::BitLine),
            0xC0 => Ok(Self::ByteLine),
            other => Err(format!("Unknown CDXL pixel layout 0x{other:02x}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BitPlanar => "bit_planar",
            Self::Chunky => "chunky",
            Self::BytePlanar => "byte_planar",
            Self::BitLine => "bit_line",
            Self::ByteLine => "byte_line",
        }
    }
}

/// Palette color entry representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteFormat {
    /// No palette bytes present.
    None,
    /// OCS/ECS 12-bit big-endian `0x0RGB` (2 bytes per entry).
    Rgb12,
    /// AGA 24-bit `R, G, B` (3 bytes per entry).
    Rgb24,
}

impl PaletteFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Rgb12 => "12-bit",
            Self::Rgb24 => "24-bit",
        }
    }
}

/// Parsed 32-byte PAN header and payload offsets for a single CDXL chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkHeader {
    pub file_type: FileType,
    pub info: u8,
    pub encoding: VideoEncoding,
    pub pixel_format: PixelFormat,
    pub stereo: bool,
    pub multi_palette: bool,
    pub current_size: u32,
    pub previous_size: u32,
    pub frame_number: u32,
    pub width: u16,
    pub height: u16,
    pub reserved: u8,
    pub bpp: u8,
    pub palette_size: u16,
    /// Per-channel audio byte count declared in the PAN header.
    pub audio_size_per_channel: u16,
    /// Total audio byte count (`audio_size_per_channel * channels`).
    pub audio_total_bytes: usize,
    /// Optional AGA custom header sample rate in Hz (`0` when unspecified).
    pub header_sample_rate: u16,
    /// Optional AGA custom header frame rate (`0` when unspecified).
    pub header_fps: u8,
    /// Optional AGA custom `info2` byte (`0` for standard chunks).
    pub info2: u8,
    pub palette_format: PaletteFormat,
    pub ehb: bool,
    /// Byte offset of this chunk within the source buffer.
    pub offset: usize,
    pub palette_offset: usize,
    pub video_offset: usize,
    pub video_bytes: usize,
    pub audio_offset: usize,
}

impl ChunkHeader {
    /// Number of audio channels declared by this chunk (1 = mono, 2 = stereo).
    pub fn channels(&self) -> usize {
        if self.stereo { 2 } else { 1 }
    }
}

/// Parsed CDXL container summary covering every chunk in the stream.
#[derive(Debug, Clone)]
pub struct Container {
    pub width: u16,
    pub height: u16,
    pub file_type: FileType,
    pub encoding: VideoEncoding,
    pub pixel_format: PixelFormat,
    pub bpp: u8,
    pub palette_format: PaletteFormat,
    pub ehb: bool,
    pub has_audio: bool,
    pub channels: usize,
    pub header_sample_rate: Option<u32>,
    pub header_fps: Option<u32>,
    pub total_audio_frames: u64,
    pub variable_audio_chunks: bool,
    pub chunks: Vec<ChunkHeader>,
}

/// Frame timing resolved for a CDXL stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimingPlan {
    /// Audio sample rate in Hz (used both for audio and audio-derived frame timing).
    pub sample_rate: u32,
    /// Clock timescale in ticks per second for `frame_durations`.
    pub timescale: u32,
    /// Exact duration of every video frame in `timescale` ticks.
    pub frame_durations: Vec<u32>,
    /// Reduced nominal rational frame rate `(numerator, denominator)`.
    pub fps: (u32, u32),
    /// True when frame durations vary across the stream.
    pub variable_frame_rate: bool,
    /// Source of the timing ("override", "header", "audio", or "default").
    pub timing_source: &'static str,
    /// Total duration in milliseconds.
    pub duration_ms: u64,
}

/// Fully decoded CDXL video frames and optional PCM audio.
#[derive(Debug, Clone)]
pub struct DecodedCdxl {
    pub width: usize,
    pub height: usize,
    /// Decoded packed RGB24 frames (`width * height * 3` bytes each).
    pub frames: Vec<Vec<u8>>,
    /// Interleaved normalized `f32` PCM samples when audio is present.
    pub audio_samples: Vec<f32>,
    pub audio_channels: usize,
    pub audio_frames: usize,
    pub timing: TimingPlan,
    pub participants: usize,
    pub elapsed_us: u64,
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<(), String> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err("Cancelled".into())
    } else {
        Ok(())
    }
}

fn u16be(bytes: &[u8], at: usize) -> Result<u16, String> {
    let slice = bytes
        .get(at..at + 2)
        .ok_or_else(|| "Truncated CDXL header".to_string())?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn u32be(bytes: &[u8], at: usize) -> Result<u32, String> {
    let slice = bytes
        .get(at..at + 4)
        .ok_or_else(|| "Truncated CDXL header".to_string())?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn reduce_u32_fraction(num: u64, den: u64) -> (u32, u32) {
    if num == 0 || den == 0 {
        return DEFAULT_FPS;
    }
    let g = gcd_u64(num, den);
    let mut n = num / g;
    let mut d = den / g;
    while n > u64::from(u32::MAX) || d > u64::from(u32::MAX) {
        n = (n / 2).max(1);
        d = (d / 2).max(1);
    }
    (n as u32, d as u32)
}

/// Exact row stride in bytes for bitplanar / bit-line modes (16-bit word aligned).
pub fn bitplane_row_bytes(width: usize) -> Result<usize, String> {
    width
        .checked_add(15)
        .map(|w| (w / 16) * 2)
        .ok_or_else(|| "CDXL row stride overflow".to_string())
}

/// Exact video payload byte length for a chunk header.
fn expected_video_bytes(
    width: usize,
    height: usize,
    bpp: u8,
    pixel_format: PixelFormat,
) -> Result<usize, String> {
    if bpp == 0 {
        return Ok(0);
    }
    match pixel_format {
        PixelFormat::BitPlanar | PixelFormat::BitLine => {
            if bpp > 8 {
                return Err(format!(
                    "Unsupported CDXL bitplane depth {bpp} for {}",
                    pixel_format.as_str()
                ));
            }
            let row = bitplane_row_bytes(width)?;
            row.checked_mul(height)
                .and_then(|plane| plane.checked_mul(usize::from(bpp)))
                .ok_or_else(|| "CDXL bitplane video payload size overflow".to_string())
        }
        PixelFormat::Chunky | PixelFormat::BytePlanar | PixelFormat::ByteLine => match bpp {
            8 | 24 => {
                let bytes_per_pixel = usize::from(bpp / 8);
                width
                    .checked_mul(height)
                    .and_then(|px| px.checked_mul(bytes_per_pixel))
                    .ok_or_else(|| "CDXL video payload size overflow".to_string())
            }
            other => Err(format!(
                "Unsupported CDXL bit depth {other} for {} pixel layout",
                pixel_format.as_str()
            )),
        },
    }
}

/// Parse one 32-byte PAN chunk header at `offset` within `bytes`.
fn parse_chunk_header(
    bytes: &[u8],
    offset: usize,
    chunk_index: usize,
    expected_previous_size: u32,
) -> Result<ChunkHeader, String> {
    let hdr = bytes
        .get(offset..offset + HEADER_SIZE)
        .ok_or_else(|| format!("CDXL chunk {chunk_index} header is truncated at byte {offset}"))?;

    let file_type = FileType::from_byte(hdr[0])?;
    let info = hdr[1];
    let encoding = VideoEncoding::from_bits(info)?;
    let pixel_format = PixelFormat::from_bits(info)?;
    let multi_palette = (info & 0x08) != 0;
    let stereo = (info & 0x10) != 0;
    let current_size = u32be(hdr, 2)?;
    let previous_size = u32be(hdr, 6)?;
    let frame_number = u32be(hdr, 10)?;
    let width = u16be(hdr, 14)?;
    let height = u16be(hdr, 16)?;
    let reserved = hdr[18];
    let bpp = hdr[19];
    let palette_size = u16be(hdr, 20)?;
    let audio_size_per_channel = u16be(hdr, 22)?;

    if current_size < HEADER_SIZE as u32 {
        return Err(format!(
            "CDXL chunk {chunk_index} declares size {current_size} smaller than the 32-byte header"
        ));
    }
    let chunk_end = offset
        .checked_add(current_size as usize)
        .ok_or_else(|| format!("CDXL chunk {chunk_index} size overflows address space"))?;
    if chunk_end > bytes.len() {
        return Err(format!(
            "CDXL chunk {chunk_index} is truncated: declared {current_size} bytes at offset {offset}, file ends at {}",
            bytes.len()
        ));
    }
    if previous_size != expected_previous_size {
        return Err(format!(
            "CDXL chunk {chunk_index} back-link mismatch: header has {previous_size}, expected {expected_previous_size}"
        ));
    }
    if width == 0 || height == 0 {
        return Err(format!(
            "CDXL chunk {chunk_index} has invalid zero dimensions ({width}x{height})"
        ));
    }
    let pixels = usize::from(width)
        .checked_mul(usize::from(height))
        .ok_or_else(|| "CDXL frame pixel count overflow".to_string())?;
    if pixels > MAX_FRAME_PIXELS {
        return Err(format!(
            "CDXL chunk {chunk_index} dimensions {width}x{height} exceed supported frame limit"
        ));
    }

    let (header_sample_rate, header_fps, info2, palette_pad, video_pad) =
        if file_type == FileType::Custom {
            let freq = u16be(hdr, 24)?;
            let fps = hdr[26];
            let i2 = hdr[27];
            let pad_word = u16be(hdr, 28)?;
            let v_pad = usize::from((pad_word >> 4) & 0x0F);
            let p_pad = usize::from((pad_word >> 8) & 0x0F);
            (freq, fps, i2, p_pad, v_pad)
        } else {
            (0, 0, 0, 0, 0)
        };

    let wants_24bit_palette = file_type == FileType::Custom && (info2 & 0x10) != 0;
    let kill_ehb = file_type == FileType::Custom && (info2 & 0x20) != 0;

    let palette_size_usize = usize::from(palette_size);
    let palette_format = if palette_size_usize == 0 {
        PaletteFormat::None
    } else if wants_24bit_palette {
        if palette_size_usize % 3 != 0 || palette_size_usize > MAX_PALETTE_BYTES {
            return Err(format!(
                "CDXL chunk {chunk_index} has invalid 24-bit palette size {palette_size_usize}"
            ));
        }
        PaletteFormat::Rgb24
    } else {
        if palette_size_usize % 2 != 0 || palette_size_usize > 512 {
            return Err(format!(
                "CDXL chunk {chunk_index} has invalid 12-bit palette size {palette_size_usize}"
            ));
        }
        PaletteFormat::Rgb12
    };

    if encoding == VideoEncoding::Ham && bpp != 6 && bpp != 8 {
        return Err(format!(
            "CDXL chunk {chunk_index} HAM encoding requires 6 or 8 bits per pixel, got {bpp}"
        ));
    }
    if encoding == VideoEncoding::Ham && bpp == 24 {
        return Err(format!(
            "CDXL chunk {chunk_index} HAM encoding does not support 24-bit direct pixels"
        ));
    }

    let video_bytes =
        expected_video_bytes(usize::from(width), usize::from(height), bpp, pixel_format)?;
    let channels = if stereo { 2usize } else { 1usize };
    let audio_total_bytes = usize::from(audio_size_per_channel)
        .checked_mul(channels)
        .ok_or_else(|| "CDXL audio size overflow".to_string())?;

    let palette_offset = offset + HEADER_SIZE;
    let video_offset = palette_offset
        .checked_add(palette_size_usize)
        .and_then(|v| v.checked_add(palette_pad))
        .ok_or_else(|| "CDXL video offset overflow".to_string())?;
    let audio_offset = video_offset
        .checked_add(video_bytes)
        .and_then(|v| v.checked_add(video_pad))
        .ok_or_else(|| "CDXL audio offset overflow".to_string())?;
    let payload_end = audio_offset
        .checked_add(audio_total_bytes)
        .ok_or_else(|| "CDXL payload end overflow".to_string())?;

    if payload_end > chunk_end {
        return Err(format!(
            "CDXL chunk {chunk_index} payload ({} bytes) exceeds declared chunk size {current_size}",
            payload_end - offset
        ));
    }

    let palette_entries = match palette_format {
        PaletteFormat::None => 0,
        PaletteFormat::Rgb12 => palette_size_usize / 2,
        PaletteFormat::Rgb24 => palette_size_usize / 3,
    };
    let ehb = encoding == VideoEncoding::Rgb && bpp == 6 && palette_entries == 32 && !kill_ehb;

    Ok(ChunkHeader {
        file_type,
        info,
        encoding,
        pixel_format,
        stereo,
        multi_palette,
        current_size,
        previous_size,
        frame_number,
        width,
        height,
        reserved,
        bpp,
        palette_size,
        audio_size_per_channel,
        audio_total_bytes,
        header_sample_rate,
        header_fps,
        info2,
        palette_format,
        ehb,
        offset,
        palette_offset,
        video_offset,
        video_bytes,
        audio_offset,
    })
}

/// Fast structural probe checking whether `bytes` begins with a valid CDXL stream.
///
/// CDXL has no ASCII magic signature, so this requires a complete valid first
/// chunk header with `previous_size == 0` and either an exact single-chunk file
/// or a valid second chunk whose `previous_size` links back to the first chunk.
pub fn looks_like_cdxl(bytes: &[u8]) -> bool {
    if bytes.len() < HEADER_SIZE {
        return false;
    }
    let Ok(first) = parse_chunk_header(bytes, 0, 0, 0) else {
        return false;
    };
    if first.encoding == VideoEncoding::Avm {
        return false;
    }
    let first_end = first.current_size as usize;
    if first_end == bytes.len() {
        // Single-frame CDXL: require zero reserved/padding on standard chunks
        // and reject ambiguous zero-pixel-depth empty shells.
        if first.file_type == FileType::Standard
            && (first.reserved != 0 || bytes[24..32].iter().any(|&b| b != 0))
        {
            return false;
        }
        return first.bpp > 0 || first.audio_total_bytes > 0;
    }
    if first_end + HEADER_SIZE > bytes.len() {
        return false;
    }
    match parse_chunk_header(bytes, first_end, 1, first.current_size) {
        Ok(second) => second.width == first.width && second.height == first.height,
        Err(_) => false,
    }
}

/// Parse and validate every chunk header in a CDXL byte slice.
pub fn parse(bytes: &[u8]) -> Result<Container, String> {
    if bytes.is_empty() {
        return Err("CDXL input is empty".into());
    }
    if bytes.len() < HEADER_SIZE {
        return Err(format!(
            "CDXL input is truncated ({} bytes, need at least {HEADER_SIZE})",
            bytes.len()
        ));
    }

    let mut chunks = Vec::new();
    let mut offset = 0usize;
    let mut prev_size = 0u32;

    while offset < bytes.len() {
        let idx = chunks.len();
        let chunk = parse_chunk_header(bytes, offset, idx, prev_size)?;
        if idx == 0 {
            let needs_palette = chunk.bpp > 0
                && chunk.bpp <= 8
                && matches!(chunk.encoding, VideoEncoding::Rgb | VideoEncoding::Ham | VideoEncoding::Yuv);
            if needs_palette && chunk.palette_size == 0 {
                return Err("CDXL frame 0 requires a color palette for indexed or HAM video".into());
            }
        } else {
            let first: &ChunkHeader = &chunks[0];
            if chunk.width != first.width || chunk.height != first.height {
                return Err(format!(
                    "CDXL chunk {idx} dimensions {}x{} differ from frame 0 ({}x{})",
                    chunk.width, chunk.height, first.width, first.height
                ));
            }
            if chunk.audio_total_bytes > 0
                && chunks.iter().any(|c| c.audio_total_bytes > 0 && c.stereo != chunk.stereo)
            {
                return Err(format!(
                    "CDXL chunk {idx} changes audio channel layout mid-stream"
                ));
            }
        }
        prev_size = chunk.current_size;
        offset = offset
            .checked_add(chunk.current_size as usize)
            .ok_or_else(|| "CDXL stream offset overflow".to_string())?;
        chunks.push(chunk);
    }

    if chunks.is_empty() {
        return Err("CDXL stream contains no frames".into());
    }

    let first = &chunks[0];
    let has_audio = chunks.iter().any(|c| c.audio_total_bytes > 0);
    let channels = chunks
        .iter()
        .find(|c| c.audio_total_bytes > 0)
        .map_or(0, ChunkHeader::channels);
    let total_audio_frames: u64 = chunks
        .iter()
        .map(|c| u64::from(c.audio_size_per_channel))
        .sum();
    let first_audio = chunks
        .iter()
        .find(|c| c.audio_size_per_channel > 0)
        .map(|c| c.audio_size_per_channel)
        .unwrap_or(0);
    let variable_audio_chunks = has_audio
        && chunks
            .iter()
            .any(|c| c.audio_size_per_channel != first_audio);

    let header_sample_rate = (first.header_sample_rate > 0).then(|| u32::from(first.header_sample_rate));
    let header_fps = (first.header_fps > 0).then(|| u32::from(first.header_fps));

    Ok(Container {
        width: first.width,
        height: first.height,
        file_type: first.file_type,
        encoding: first.encoding,
        pixel_format: first.pixel_format,
        bpp: first.bpp,
        palette_format: first.palette_format,
        ehb: first.ehb,
        has_audio,
        channels,
        header_sample_rate,
        header_fps,
        total_audio_frames,
        variable_audio_chunks,
        chunks,
    })
}

/// Resolve frame timing and audio sample rate for a parsed CDXL container.
///
/// Precedence:
/// 1. Explicit `fps_override` (> 0.0) sets uniform frame timing.
/// 2. Else AGA custom header `header_fps` (> 0) sets uniform frame timing.
/// 3. Else when audio is present, each frame lasts exactly its interleaved
///    per-channel sample count on the audio clock (`sample_rate` Hz), keeping
///    video and audio in exact sample-accurate lockstep even when chunk audio
///    lengths vary.
/// 4. Else falls back to standard CDXL 15 fps.
pub fn resolve_timing(
    container: &Container,
    sample_rate_override: Option<u32>,
    fps_override: Option<f64>,
) -> Result<TimingPlan, String> {
    let sample_rate = match sample_rate_override.filter(|&r| r > 0) {
        Some(rate) => rate,
        None => container.header_sample_rate.unwrap_or(DEFAULT_SAMPLE_RATE),
    };
    if sample_rate == 0 {
        return Err("CDXL sample rate must be positive".into());
    }

    let frame_count = container.chunks.len();

    if let Some(fps_val) = fps_override.filter(|&f| f > 0.0) {
        if !fps_val.is_finite() || fps_val <= 0.0 || fps_val > 1000.0 {
            return Err("fps must be a finite number between 0 and 1000".into());
        }
        let scale = 1000u64;
        let num_raw = (fps_val * scale as f64).round().max(1.0) as u64;
        let (fps_num, fps_den) = reduce_u32_fraction(num_raw, scale);
        let duration_ms = ((frame_count as u128 * u128::from(fps_den) * 1000)
            + u128::from(fps_num) / 2)
            / u128::from(fps_num);
        return Ok(TimingPlan {
            sample_rate,
            timescale: fps_num,
            frame_durations: vec![fps_den; frame_count],
            fps: (fps_num, fps_den),
            variable_frame_rate: false,
            timing_source: "override",
            duration_ms: duration_ms as u64,
        });
    }

    if let Some(h_fps) = container.header_fps {
        let fps = (h_fps, 1u32);
        let duration_ms = ((frame_count as u128 * 1000) + u128::from(h_fps) / 2) / u128::from(h_fps);
        return Ok(TimingPlan {
            sample_rate,
            timescale: h_fps,
            frame_durations: vec![1u32; frame_count],
            fps,
            variable_frame_rate: false,
            timing_source: "header",
            duration_ms: duration_ms as u64,
        });
    }

    if container.has_audio && container.total_audio_frames > 0 {
        // Compute fallback duration for any silent frame inside an audio stream.
        let avg_samples = (container.total_audio_frames / frame_count as u64).max(1);
        let mut durations = Vec::with_capacity(frame_count);
        for chunk in &container.chunks {
            let d = if chunk.audio_size_per_channel > 0 {
                u32::from(chunk.audio_size_per_channel)
            } else {
                u32::try_from(avg_samples).unwrap_or(u32::MAX)
            };
            durations.push(d);
        }
        let first_d = durations[0];
        let variable = durations.iter().any(|&d| d != first_d);
        let total_ticks: u128 = durations.iter().map(|&d| u128::from(d)).sum();
        let fps = if !variable {
            reduce_u32_fraction(u64::from(sample_rate), u64::from(first_d))
        } else {
            let num = (frame_count as u128).saturating_mul(u128::from(sample_rate));
            let den = total_ticks.max(1);
            let mut n = num;
            let mut d = den;
            while n > u128::from(u64::MAX) || d > u128::from(u64::MAX) {
                n = (n / 2).max(1);
                d = (d / 2).max(1);
            }
            reduce_u32_fraction(n as u64, d as u64)
        };
        let duration_ms = ((total_ticks * 1000) + u128::from(sample_rate) / 2)
            / u128::from(sample_rate);
        return Ok(TimingPlan {
            sample_rate,
            timescale: sample_rate,
            frame_durations: durations,
            fps,
            variable_frame_rate: variable,
            timing_source: "audio",
            duration_ms: duration_ms as u64,
        });
    }

    let (fps_num, fps_den) = DEFAULT_FPS;
    let duration_ms = ((frame_count as u128 * u128::from(fps_den) * 1000)
        + u128::from(fps_num) / 2)
        / u128::from(fps_num);
    Ok(TimingPlan {
        sample_rate,
        timescale: fps_num,
        frame_durations: vec![fps_den; frame_count],
        fps: (fps_num, fps_den),
        variable_frame_rate: false,
        timing_source: "default",
        duration_ms: duration_ms as u64,
    })
}

#[inline]
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let yf = f32::from(y);
    let uf = f32::from(u) - 128.0;
    let vf = f32::from(v) - 128.0;
    let r = (yf + 1.402 * vf).round().clamp(0.0, 255.0) as u8;
    let g = (yf - 0.344_136 * uf - 0.714_136 * vf)
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = (yf + 1.772 * uf).round().clamp(0.0, 255.0) as u8;
    [r, g, b]
}

/// Decode a chunk's color palette into a 256-entry RGB table.
fn decode_palette(chunk: &ChunkHeader, bytes: &[u8]) -> Result<[[u8; 3]; 256], String> {
    let mut table = [[0u8; 3]; 256];
    let pal = &bytes[chunk.palette_offset..chunk.palette_offset + usize::from(chunk.palette_size)];
    match chunk.palette_format {
        PaletteFormat::None => {}
        PaletteFormat::Rgb12 => {
            let count = (pal.len() / 2).min(256);
            for i in 0..count {
                let word = u16::from_be_bytes([pal[i * 2], pal[i * 2 + 1]]);
                let r = (((word >> 8) & 0x0F) as u8) * 0x11;
                let g = (((word >> 4) & 0x0F) as u8) * 0x11;
                let b = ((word & 0x0F) as u8) * 0x11;
                table[i] = if chunk.encoding == VideoEncoding::Yuv {
                    yuv_to_rgb(r, g, b)
                } else {
                    [r, g, b]
                };
            }
        }
        PaletteFormat::Rgb24 => {
            let count = (pal.len() / 3).min(256);
            for i in 0..count {
                let c0 = pal[i * 3];
                let c1 = pal[i * 3 + 1];
                let c2 = pal[i * 3 + 2];
                table[i] = if chunk.encoding == VideoEncoding::Yuv {
                    yuv_to_rgb(c0, c1, c2)
                } else {
                    [c0, c1, c2]
                };
            }
        }
    }
    if chunk.ehb {
        for i in 0..32 {
            let [r, g, b] = table[i];
            table[32 + i] = [r >> 1, g >> 1, b >> 1];
        }
    }
    Ok(table)
}

/// Unpack planar or chunky indexed pixel codes (`width * height` bytes).
fn unpack_indices(chunk: &ChunkHeader, video: &[u8]) -> Result<Vec<u8>, String> {
    let width = usize::from(chunk.width);
    let height = usize::from(chunk.height);
    let bpp = usize::from(chunk.bpp);
    let mut indices = vec![0u8; width * height];

    match chunk.pixel_format {
        PixelFormat::BitPlanar => {
            let row_bytes = bitplane_row_bytes(width)?;
            let plane_bytes = row_bytes * height;
            for p in 0..bpp {
                let plane = &video[p * plane_bytes..(p + 1) * plane_bytes];
                let bit_val = 1u8 << p;
                for y in 0..height {
                    let src_row = &plane[y * row_bytes..(y + 1) * row_bytes];
                    let dst_row = &mut indices[y * width..(y + 1) * width];
                    for (x, pixel) in dst_row.iter_mut().enumerate() {
                        if (src_row[x >> 3] & (0x80 >> (x & 7))) != 0 {
                            *pixel |= bit_val;
                        }
                    }
                }
            }
        }
        PixelFormat::BitLine => {
            let row_bytes = bitplane_row_bytes(width)?;
            let line_stride = row_bytes * bpp;
            for y in 0..height {
                let line = &video[y * line_stride..(y + 1) * line_stride];
                let dst_row = &mut indices[y * width..(y + 1) * width];
                for p in 0..bpp {
                    let src_row = &line[p * row_bytes..(p + 1) * row_bytes];
                    let bit_val = 1u8 << p;
                    for (x, pixel) in dst_row.iter_mut().enumerate() {
                        if (src_row[x >> 3] & (0x80 >> (x & 7))) != 0 {
                            *pixel |= bit_val;
                        }
                    }
                }
            }
        }
        PixelFormat::Chunky | PixelFormat::BytePlanar | PixelFormat::ByteLine => {
            indices.copy_from_slice(&video[..width * height]);
        }
    }

    Ok(indices)
}

/// Decode a single CDXL video chunk into packed RGB24 bytes (`width * height * 3`).
fn decode_video_frame(
    chunk: &ChunkHeader,
    bytes: &[u8],
    palette: &[[u8; 3]; 256],
) -> Result<Vec<u8>, String> {
    if chunk.encoding == VideoEncoding::Avm {
        return Err("CDXL AVM/DCTV video encoding is not supported".into());
    }
    let width = usize::from(chunk.width);
    let height = usize::from(chunk.height);
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "CDXL pixel count overflow".to_string())?;
    let rgb_len = pixels
        .checked_mul(3)
        .ok_or_else(|| "CDXL RGB frame size overflow".to_string())?;
    let mut rgb = vec![0u8; rgb_len];

    if chunk.bpp == 0 {
        let bg = palette[0];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        return Ok(rgb);
    }

    let video = &bytes[chunk.video_offset..chunk.video_offset + chunk.video_bytes];

    // Direct 24-bit modes (Chunky, BytePlanar, ByteLine)
    if chunk.bpp == 24 {
        let is_yuv = chunk.encoding == VideoEncoding::Yuv;
        match chunk.pixel_format {
            PixelFormat::Chunky => {
                if !is_yuv {
                    rgb.copy_from_slice(&video[..rgb_len]);
                } else {
                    for (src, dst) in video.chunks_exact(3).zip(rgb.chunks_exact_mut(3)) {
                        dst.copy_from_slice(&yuv_to_rgb(src[0], src[1], src[2]));
                    }
                }
            }
            PixelFormat::BytePlanar => {
                let p0 = &video[0..pixels];
                let p1 = &video[pixels..pixels * 2];
                let p2 = &video[pixels * 2..pixels * 3];
                for i in 0..pixels {
                    let color = if is_yuv {
                        yuv_to_rgb(p0[i], p1[i], p2[i])
                    } else {
                        [p0[i], p1[i], p2[i]]
                    };
                    rgb[i * 3..i * 3 + 3].copy_from_slice(&color);
                }
            }
            PixelFormat::ByteLine => {
                let line_stride = width * 3;
                for y in 0..height {
                    let line = &video[y * line_stride..(y + 1) * line_stride];
                    let p0 = &line[0..width];
                    let p1 = &line[width..width * 2];
                    let p2 = &line[width * 2..width * 3];
                    for x in 0..width {
                        let color = if is_yuv {
                            yuv_to_rgb(p0[x], p1[x], p2[x])
                        } else {
                            [p0[x], p1[x], p2[x]]
                        };
                        let out = (y * width + x) * 3;
                        rgb[out..out + 3].copy_from_slice(&color);
                    }
                }
            }
            _ => {
                return Err(format!(
                    "Unsupported 24-bit CDXL pixel layout {}",
                    chunk.pixel_format.as_str()
                ));
            }
        }
        return Ok(rgb);
    }

    // Indexed or HAM modes (1..=8 bpp)
    let indices = unpack_indices(chunk, video)?;
    match chunk.encoding {
        VideoEncoding::Rgb | VideoEncoding::Yuv => {
            for (idx, dst) in indices.iter().zip(rgb.chunks_exact_mut(3)) {
                dst.copy_from_slice(&palette[usize::from(*idx)]);
            }
        }
        VideoEncoding::Ham => {
            if chunk.bpp == 6 {
                for y in 0..height {
                    let mut current = palette[0];
                    let row_idx = &indices[y * width..(y + 1) * width];
                    let row_rgb = &mut rgb[y * width * 3..(y + 1) * width * 3];
                    for (x, &val) in row_idx.iter().enumerate() {
                        let ctrl = (val >> 4) & 0x03;
                        let data = val & 0x0F;
                        match ctrl {
                            0 => current = palette[usize::from(data)],
                            1 => current[2] = (data << 4) | data,
                            2 => current[0] = (data << 4) | data,
                            _ => current[1] = (data << 4) | data,
                        }
                        row_rgb[x * 3..x * 3 + 3].copy_from_slice(&current);
                    }
                }
            } else if chunk.bpp == 8 {
                for y in 0..height {
                    let mut current = palette[0];
                    let row_idx = &indices[y * width..(y + 1) * width];
                    let row_rgb = &mut rgb[y * width * 3..(y + 1) * width * 3];
                    for (x, &val) in row_idx.iter().enumerate() {
                        let ctrl = (val >> 6) & 0x03;
                        let data = val & 0x3F;
                        match ctrl {
                            0 => current = palette[usize::from(data)],
                            1 => current[2] = (data << 2) | (current[2] & 0x03),
                            2 => current[0] = (data << 2) | (current[0] & 0x03),
                            _ => current[1] = (data << 2) | (current[1] & 0x03),
                        }
                        row_rgb[x * 3..x * 3 + 3].copy_from_slice(&current);
                    }
                }
            } else {
                return Err(format!("Unsupported CDXL HAM bit depth {}", chunk.bpp));
            }
        }
        VideoEncoding::Avm => {
            return Err("CDXL AVM/DCTV video encoding is not supported".into());
        }
    }

    Ok(rgb)
}

/// Decode interleaved 8-bit signed PCM audio across every CDXL chunk.
///
/// Mono chunks store `audio_size` signed 8-bit samples. Stereo chunks store
/// planar signed 8-bit samples: `audio_size` left bytes followed by
/// `audio_size` right bytes, which are interleaved as `[L, R, L, R, ...]`.
fn decode_audio(container: &Container, bytes: &[u8]) -> Result<(Vec<f32>, usize, usize), String> {
    if !container.has_audio || container.total_audio_frames == 0 {
        return Ok((Vec::new(), 0, 0));
    }
    let channels = container.channels;
    let total_frames = usize::try_from(container.total_audio_frames)
        .map_err(|_| "CDXL audio frame count exceeds address space".to_string())?;
    let total_samples = total_frames
        .checked_mul(channels)
        .ok_or_else(|| "CDXL audio sample count overflow".to_string())?;
    let mut out = Vec::with_capacity(total_samples);

    for chunk in &container.chunks {
        let n = usize::from(chunk.audio_size_per_channel);
        if n == 0 {
            continue;
        }
        let raw = &bytes[chunk.audio_offset..chunk.audio_offset + chunk.audio_total_bytes];
        if channels == 1 {
            for &b in &raw[..n] {
                out.push(f32::from(b as i8) / 128.0);
            }
        } else {
            let left = &raw[..n];
            let right = &raw[n..n * 2];
            for i in 0..n {
                out.push(f32::from(left[i] as i8) / 128.0);
                out.push(f32::from(right[i] as i8) / 128.0);
            }
        }
    }

    Ok((out, channels, total_frames))
}

/// Decode all video frames and interleaved PCM audio from a parsed CDXL stream.
///
/// Video frame decoding is parallelized across `workers` CPU threads (`0` uses
/// all usable CPU cores) with deterministic frame ordering and cooperative
/// cancellation.
pub fn decode(
    bytes: &[u8],
    container: &Container,
    sample_rate_override: Option<u32>,
    fps_override: Option<f64>,
    workers: usize,
    cancel: Option<&AtomicBool>,
) -> Result<DecodedCdxl, String> {
    let started = Instant::now();
    check_cancel(cancel)?;
    let timing = resolve_timing(container, sample_rate_override, fps_override)?;

    // Resolve each chunk's active palette sequentially first so chunks with
    // `palette_size == 0` inherit the preceding frame's color map cleanly,
    // allowing pixel decoding to execute independently in parallel.
    let mut palettes = Vec::with_capacity(container.chunks.len());
    let mut current_palette = [[0u8; 3]; 256];
    for chunk in &container.chunks {
        check_cancel(cancel)?;
        if chunk.palette_size > 0 {
            current_palette = decode_palette(chunk, bytes)?;
        }
        palettes.push(current_palette);
    }

    let frame_count = container.chunks.len();
    let max_workers = if workers == 0 {
        crate::memory_budget::host_cpu_cores().max(1)
    } else {
        workers
    };
    let participants = max_workers.min(frame_count).max(1);

    let frames = if participants == 1 {
        let mut decoded = Vec::with_capacity(frame_count);
        for (chunk, palette) in container.chunks.iter().zip(palettes.iter()) {
            check_cancel(cancel)?;
            decoded.push(decode_video_frame(chunk, bytes, palette)?);
        }
        decoded
    } else {
        let per_worker = frame_count.div_ceil(participants);
        let mut slots: Vec<Result<Vec<Vec<u8>>, String>> = Vec::with_capacity(participants);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(participants);
            for w in 0..participants {
                let start = w * per_worker;
                let end = (start + per_worker).min(frame_count);
                if start >= end {
                    continue;
                }
                let chunk_slice = &container.chunks[start..end];
                let pal_slice = &palettes[start..end];
                handles.push(scope.spawn(move || -> Result<Vec<Vec<u8>>, String> {
                    let mut local = Vec::with_capacity(end - start);
                    for (chunk, palette) in chunk_slice.iter().zip(pal_slice.iter()) {
                        check_cancel(cancel)?;
                        local.push(decode_video_frame(chunk, bytes, palette)?);
                    }
                    Ok(local)
                }));
            }
            for handle in handles {
                let part = handle
                    .join()
                    .map_err(|_| "CDXL video decode worker panicked".to_string())?;
                slots.push(Ok(part?));
            }
            Ok::<(), String>(())
        })?;
        let mut combined = Vec::with_capacity(frame_count);
        for slot in slots {
            combined.extend(slot?);
        }
        combined
    };

    check_cancel(cancel)?;
    let (audio_samples, audio_channels, audio_frames) = decode_audio(container, bytes)?;
    check_cancel(cancel)?;

    Ok(DecodedCdxl {
        width: usize::from(container.width),
        height: usize::from(container.height),
        frames,
        audio_samples,
        audio_channels,
        audio_frames,
        timing,
        participants,
        elapsed_us: started.elapsed().as_micros() as u64,
    })
}
