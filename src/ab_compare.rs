//! The A/B comparison view: side-by-side, split, difference, and heatmap
//! comparison of two real media inputs with picture quality metrics, built
//! entirely on the product's own decoders and writers.
//!
//! Inputs are still images (PNG or BMP, decoded by the in-tree readers below)
//! or video streams (MP4, MKV, MOV, AVI, MPEG and friends, decoded by
//! [`crate::footage::read_picture_only`]). Every comparison runs over the
//! frames the two inputs hold in common; a still image contributes one frame.
//! The five comparison modes place the two pictures side by side, wipe between
//! them at a configurable split position, amplify their pixel difference, or
//! paint a false-colour error heatmap. Quality metrics are computed on the
//! exact decoded pixels before any container padding: MSE, RMSE, PSNR,
//! windowed SSIM, MAE, the maximum pixel delta, and per-channel statistics.
//!
//! Outputs are PNG or BMP still frames written by the in-tree encoders, or
//! comparison videos muxed by [`crate::container_recording`] into MP4, MKV,
//! MOV, TS, FLV, fMP4 or Hybrid MP4. An unsupported output extension is
//! refused before any file is written, so a comparison never lands MP4 bytes
//! under a Matroska name.

use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer,
};
use crate::media_pipeline::compute::{parallel_for, parallel_map, ComputeTopology, SyncPtr};
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{ResourceMode, UNBOUNDED_CEILING};

type R<T> = Result<T, String>;

/// The comparison views the operation offers.
const MODES: [&str; 5] = [
    "side_by_side",
    "split_horizontal",
    "split_vertical",
    "difference",
    "heatmap",
];

/// The comparison output rate used when both inputs are still images and a
/// video container is asked for.
const STILL_VIDEO_FPS: (u32, u32) = (25, 1);

/// The mux rate the comparison videos carry, matching the product's render
/// default.
const VIDEO_BITRATE_KBPS: u32 = 6000;

/// The smallest picture the container muxers accept.
const MIN_VIDEO_EDGE: usize = 16;

/// Minimum pixel count before fanning a single frame across row bands on the
/// multicore worker pool, avoiding wake-up overhead on tiny icons while
/// keeping full-resolution and 4K/8K stills parallelized.
const PARALLEL_ROW_PIXEL_THRESHOLD: usize = 4096;

/// Base frame batch size for bounded streaming comparisons in Standard and
/// Performance modes. High-core hosts scale above this bound to match their
/// worker count whenever RAM headroom permits, and R16 YOLO mode lifts the
/// batch cap completely.
const MAX_STREAM_BATCH_FRAMES: usize = 32;

/// Peak number of full-frame `f64` planes held simultaneously by windowed SSIM
/// (`ya`/`mean_square_x`, `yb`/`mean_square_y`, `horizontal`, `mu_x`, `mu_y`,
/// and `product`/`mean_product`).
const SSIM_PEAK_PLANES: u64 = 6;

// ---------------------------------------------------------------------------
// R16 memory budget & R20 compute topology
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BudgetGuard {
    mode: ResourceMode,
    ceiling_bytes: u64,
    reserved_bytes: u64,
}

impl BudgetGuard {
    #[cfg(test)]
    fn active() -> Self {
        let shared = crate::memory_budget::shared_policy();
        Self {
            mode: shared.mode,
            ceiling_bytes: shared.system_ceiling(),
            reserved_bytes: 0,
        }
    }

    fn from_topology(topology: &ComputeTopology) -> Self {
        let mode = match topology.memory.policy {
            MemoryPolicy::Standard => ResourceMode::Standard,
            MemoryPolicy::Performance => ResourceMode::Performance,
            MemoryPolicy::Yolo => ResourceMode::Yolo,
        };
        Self {
            mode,
            ceiling_bytes: topology.memory.resident_ceiling_bytes,
            reserved_bytes: 0,
        }
    }

    #[cfg(test)]
    fn with_ceiling(mode: ResourceMode, ceiling_bytes: u64) -> Self {
        Self {
            mode,
            ceiling_bytes,
            reserved_bytes: 0,
        }
    }

    fn with_reserved(&self, additional_bytes: u64, context: &str) -> R<Self> {
        self.check(additional_bytes, context)?;
        Ok(Self {
            mode: self.mode,
            ceiling_bytes: self.ceiling_bytes,
            reserved_bytes: self.reserved_bytes.saturating_add(additional_bytes),
        })
    }

    fn check(&self, required_bytes: u64, context: &str) -> R<()> {
        if self.mode.is_yolo() || self.ceiling_bytes == UNBOUNDED_CEILING {
            return Ok(());
        }
        let total_bytes = self.reserved_bytes.saturating_add(required_bytes);
        if total_bytes > self.ceiling_bytes {
            return Err(format!(
                "ab_compare {context} requires {total_bytes} bytes, exceeding active {} memory budget ceiling of {} bytes",
                self.mode.label(),
                self.ceiling_bytes
            ));
        }
        Ok(())
    }

    fn alloc_vec_u8(&self, capacity: usize, context: &str) -> R<Vec<u8>> {
        self.check(capacity as u64, context)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(capacity)
            .map_err(|_| format!("ab_compare allocation failure for {context} ({capacity} bytes)"))?;
        Ok(buf)
    }

    fn alloc_zeroed(&self, len: usize, context: &str) -> R<Vec<u8>> {
        let mut buf = self.alloc_vec_u8(len, context)?;
        buf.resize(len, 0);
        Ok(buf)
    }

    fn alloc_f64(&self, len: usize, context: &str) -> R<Vec<f64>> {
        let bytes = len
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| format!("ab_compare {context} buffer size overflows"))?;
        self.check(bytes as u64, context)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| format!("ab_compare allocation failure for {context} ({bytes} bytes)"))?;
        buf.resize(len, 0.0);
        Ok(buf)
    }

    fn alloc_band_slots<T>(&self, len: usize, context: &str) -> R<Vec<BandSlot<T>>> {
        let bytes = len
            .checked_mul(std::mem::size_of::<BandSlot<T>>())
            .ok_or_else(|| format!("ab_compare {context} buffer size overflows"))?;
        self.check(bytes as u64, context)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(len)
            .map_err(|_| format!("ab_compare allocation failure for {context} ({bytes} bytes)"))?;
        for _ in 0..len {
            slots.push(BandSlot::empty());
        }
        Ok(slots)
    }
}

fn memory_policy_for(mode: ResourceMode) -> MemoryPolicy {
    match mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    }
}

/// R20 accelerator policy: discovered compatible accelerators are enabled by
/// default unless the user explicitly disables them by selecting `"cpu"`.
fn accelerators_enabled_by_policy() -> bool {
    if crate::accelerator::options()
        .accelerator
        .trim()
        .eq_ignore_ascii_case("cpu")
    {
        return false;
    }
    if let Ok((saved, _, _, _)) = crate::overrides::accelerator_options() {
        if saved.trim().eq_ignore_ascii_case("cpu") {
            return false;
        }
    }
    true
}

fn active_topology() -> ComputeTopology {
    let shared = crate::memory_budget::shared_policy();
    let policy = memory_policy_for(shared.mode);
    let mut topology = ComputeTopology::discover(policy, accelerators_enabled_by_policy());
    topology.memory.resident_ceiling_bytes = shared.system_ceiling();
    if shared.capacity.system_total > 0 {
        topology.memory.total_system_bytes = shared.capacity.system_total;
        topology.memory.unified_memory = shared.capacity.unified;
    }
    topology
}

fn should_parallelize_rows(
    topology: &ComputeTopology,
    width: usize,
    height: usize,
    inside_frame_parallel: bool,
) -> bool {
    !inside_frame_parallel
        && topology.cpu_cores > 1
        && height >= 8
        && width.saturating_mul(height) >= PARALLEL_ROW_PIXEL_THRESHOLD
}

/// Disjoint per-band output slot for deterministic multicore reductions.
struct BandSlot<T>(UnsafeCell<Option<T>>);
unsafe impl<T: Send> Sync for BandSlot<T> {}

impl<T> BandSlot<T> {
    fn empty() -> Self {
        Self(UnsafeCell::new(None))
    }

    unsafe fn set(&self, value: T) {
        *self.0.get() = Some(value);
    }

    fn take(self) -> T {
        self.0
            .into_inner()
            .expect("every parallel band wrote its slot")
    }
}

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------

/// One decoded picture: top-down 24-bit RGB preserving exact source dimensions.
#[derive(Clone, Debug)]
struct Frame {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl Frame {
    fn new(width: usize, height: usize, rgb: Vec<u8>) -> Self {
        Self { width, height, rgb }
    }
}

/// Provenance recorded from a loaded comparison input before its frames are
/// drained during chunked evaluation.
#[derive(Clone)]
struct InputMeta {
    path: PathBuf,
    width: usize,
    height: usize,
    frames: usize,
    fps: Option<(u32, u32)>,
}

/// A loaded comparison input: its provenance, and the frames to compare.
struct LoadedInput {
    meta: InputMeta,
    frames: Vec<Frame>,
}

// ---------------------------------------------------------------------------
// Inflate (RFC 1951) and zlib (RFC 1950) behind the PNG reader
// ---------------------------------------------------------------------------

struct Inflate<'a> {
    data: &'a [u8],
    pos: usize,
    cache: u64,
    count: u32,
    out: Vec<u8>,
    max_out: usize,
}

impl<'a> Inflate<'a> {
    fn fill(&mut self) {
        while self.count <= 56 && self.pos < self.data.len() {
            self.cache |= (self.data[self.pos] as u64) << self.count;
            self.pos += 1;
            self.count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> R<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.count < n {
            self.fill();
        }
        if self.count < n {
            return Err("Truncated deflate stream".into());
        }
        let value = (self.cache & ((1u64 << n) - 1)) as u32;
        self.cache >>= n;
        self.count -= n;
        Ok(value)
    }

    /// Drop the partial byte the decoder is sitting in and rewind any whole
    /// unread bytes pulled ahead into the bit cache.
    fn align(&mut self) {
        let drop = self.count % 8;
        self.count -= drop;
        self.cache >>= drop;
        let unread_bytes = (self.count / 8) as usize;
        self.pos = self.pos.saturating_sub(unread_bytes);
        self.count = 0;
        self.cache = 0;
    }

    fn push_byte(&mut self, byte: u8) -> R<()> {
        if self.out.len() >= self.max_out {
            return Err(format!(
                "Deflate output exceeds expected size limit ({} bytes)",
                self.max_out
            ));
        }
        if self.out.len() == self.out.capacity() {
            self.out
                .try_reserve(1)
                .map_err(|_| "Deflate output allocation failed".to_string())?;
        }
        self.out.push(byte);
        Ok(())
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

fn build_huffman(lengths: &[u8]) -> R<Huffman> {
    let mut counts = [0u16; 16];
    for &length in lengths {
        if length > 15 {
            return Err(format!("Invalid deflate Huffman code length {length}"));
        }
        counts[length as usize] += 1;
    }
    counts[0] = 0;
    let mut left: i32 = 1;
    for len in 1..=15 {
        left = (left << 1) - counts[len] as i32;
        if left < 0 {
            return Err("Over-subscribed deflate Huffman tree".into());
        }
    }
    let mut offsets = [0u16; 16];
    for i in 1..16 {
        offsets[i] = offsets[i - 1] + counts[i - 1];
    }
    let total: usize = lengths.iter().filter(|&&l| l > 0).count();
    let mut symbols = vec![0u16; total];
    for (symbol, &length) in lengths.iter().enumerate() {
        if length > 0 {
            symbols[offsets[length as usize] as usize] = symbol as u16;
            offsets[length as usize] += 1;
        }
    }
    Ok(Huffman { counts, symbols })
}

impl Huffman {
    fn decode(&self, input: &mut Inflate) -> R<u16> {
        if self.symbols.is_empty() {
            return Err("Empty deflate Huffman table".into());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= input.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let slot = (index - first + code) as usize;
                return self
                    .symbols
                    .get(slot)
                    .copied()
                    .ok_or_else(|| "Malformed deflate Huffman index".into());
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("Malformed deflate Huffman code".into())
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_literal_tree() -> R<Huffman> {
    let mut lengths = vec![0u8; 288];
    for (symbol, length) in lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    build_huffman(&lengths)
}

fn fixed_distance_tree() -> R<Huffman> {
    build_huffman(&vec![5u8; 30])
}

fn inflate_raw_bounded(data: &[u8], max_out: usize) -> R<(Vec<u8>, usize)> {
    let literals = fixed_literal_tree()?;
    let distances = fixed_distance_tree()?;
    let mut input = Inflate {
        data,
        pos: 0,
        cache: 0,
        count: 0,
        out: Vec::new(),
        max_out,
    };
    loop {
        let final_block = input.read_bits(1)?;
        let kind = input.read_bits(2)?;
        match kind {
            0 => {
                input.align();
                if input.pos.checked_add(4).map_or(true, |end| end > input.data.len()) {
                    return Err("Truncated stored deflate block".into());
                }
                let length =
                    u16::from_le_bytes([input.data[input.pos], input.data[input.pos + 1]]) as usize;
                let complement = u16::from_le_bytes([
                    input.data[input.pos + 2],
                    input.data[input.pos + 3],
                ]);
                if length as u16 ^ 0xFFFF != complement {
                    return Err("Corrupt stored deflate block".into());
                }
                input.pos += 4;
                if input
                    .pos
                    .checked_add(length)
                    .map_or(true, |end| end > input.data.len())
                {
                    return Err("Truncated stored deflate block".into());
                }
                if input
                    .out
                    .len()
                    .checked_add(length)
                    .map_or(true, |n| n > input.max_out)
                {
                    return Err(format!(
                        "Deflate output exceeds expected size limit ({} bytes)",
                        input.max_out
                    ));
                }
                input
                    .out
                    .try_reserve(length)
                    .map_err(|_| "Deflate output allocation failed".to_string())?;
                input
                    .out
                    .extend_from_slice(&input.data[input.pos..input.pos + length]);
                input.pos += length;
            }
            1 | 2 => {
                if kind == 1 {
                    decode_deflate_block(&mut input, &literals, &distances)?;
                } else {
                    let (literal_tree, distance_tree) = read_dynamic_trees(&mut input)?;
                    decode_deflate_block(&mut input, &literal_tree, &distance_tree)?;
                }
            }
            _ => return Err("Reserved deflate block type".into()),
        }
        if final_block == 1 {
            input.align();
            return Ok((input.out, input.pos));
        }
    }
}

#[cfg(test)]
fn inflate_raw(data: &[u8]) -> R<Vec<u8>> {
    inflate_raw_bounded(data, 64 * 1024 * 1024).map(|(out, _)| out)
}

fn read_dynamic_trees(input: &mut Inflate) -> R<(Huffman, Huffman)> {
    let literal_count = input.read_bits(5)? as usize + 257;
    let distance_count = input.read_bits(5)? as usize + 1;
    let code_length_count = input.read_bits(4)? as usize + 4;
    if literal_count > 286 || distance_count > 30 {
        return Err("Deflate tree exceeds the format limits".into());
    }
    let mut code_length_lengths = [0u8; 19];
    for slot in 0..code_length_count {
        code_length_lengths[CODE_LENGTH_ORDER[slot]] = input.read_bits(3)? as u8;
    }
    let code_length_tree = build_huffman(&code_length_lengths)?;
    let total = literal_count + distance_count;
    let mut lengths = vec![0u8; total];
    let mut index = 0;
    while index < total {
        let symbol = code_length_tree.decode(input)?;
        match symbol {
            0..=15 => {
                lengths[index] = symbol as u8;
                index += 1;
            }
            16 => {
                if index == 0 {
                    return Err("Deflate repeat without a previous length".into());
                }
                let repeat = 3 + input.read_bits(2)? as usize;
                let previous = lengths[index - 1];
                for _ in 0..repeat {
                    if index >= total {
                        return Err("Truncated deflate code lengths".into());
                    }
                    lengths[index] = previous;
                    index += 1;
                }
            }
            17 | 18 => {
                let (base, bits) = if symbol == 17 { (3, 3) } else { (11, 7) };
                let repeat = base + input.read_bits(bits)? as usize;
                for _ in 0..repeat {
                    if index >= total {
                        return Err("Truncated deflate code lengths".into());
                    }
                    lengths[index] = 0;
                    index += 1;
                }
            }
            other => return Err(format!("Reserved deflate code length {other}")),
        }
    }
    if lengths[256] == 0 {
        return Err("Dynamic deflate literal tree omits end-of-block symbol".into());
    }
    let literal_tree = build_huffman(&lengths[..literal_count])?;
    let distance_tree = build_huffman(&lengths[literal_count..])?;
    Ok((literal_tree, distance_tree))
}

fn decode_deflate_block(
    input: &mut Inflate,
    literals: &Huffman,
    distances: &Huffman,
) -> R<()> {
    loop {
        let symbol = literals.decode(input)?;
        match symbol {
            256 => return Ok(()),
            0..=255 => input.push_byte(symbol as u8)?,
            257..=285 => {
                let index = (symbol - 257) as usize;
                let length =
                    LENGTH_BASE[index] as usize + input.read_bits(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = distances.decode(input)? as usize;
                if distance_symbol >= DISTANCE_BASE.len() {
                    return Err("Reserved deflate distance code".into());
                }
                let distance = DISTANCE_BASE[distance_symbol] as usize
                    + input.read_bits(DISTANCE_EXTRA[distance_symbol])? as usize;
                if distance == 0 || distance > input.out.len() {
                    return Err("Deflate distance behind the output start".into());
                }
                if input
                    .out
                    .len()
                    .checked_add(length)
                    .map_or(true, |n| n > input.max_out)
                {
                    return Err(format!(
                        "Deflate output exceeds expected size limit ({} bytes)",
                        input.max_out
                    ));
                }
                input
                    .out
                    .try_reserve(length)
                    .map_err(|_| "Deflate output allocation failed".to_string())?;
                let start = input.out.len() - distance;
                for offset in 0..length {
                    let byte = input.out[start + offset];
                    input.out.push(byte);
                }
            }
            other => return Err(format!("Reserved deflate literal {other}")),
        }
    }
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in bytes.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

/// Unwrap the zlib container PNG data sits in, inflate it with a strict upper
/// output bound, and verify the trailing Adler-32 checksum.
fn inflate_zlib(data: &[u8], max_out: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("Truncated zlib stream".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 {
        return Err("PNG data uses an unsupported deflate method".into());
    }
    if (cmf >> 4) > 7 {
        return Err("PNG data uses an unsupported deflate window".into());
    }
    if ((cmf as u16) * 256 + flg as u16) % 31 != 0 {
        return Err("Corrupt zlib header".into());
    }
    if flg & 0x20 != 0 {
        return Err("PNG zlib preset dictionary (FDICT) is not supported".into());
    }
    let start = 2usize;
    if start + 4 > data.len() {
        return Err("Truncated zlib header".into());
    }
    let (out, consumed) = inflate_raw_bounded(&data[start..], max_out)?;
    let trailer = start + consumed;
    if trailer + 4 > data.len() {
        return Err("Truncated zlib Adler-32 checksum".into());
    }
    let expected = u32::from_be_bytes(data[trailer..trailer + 4].try_into().unwrap());
    let actual = adler32(&out);
    if actual != expected {
        return Err(format!(
            "PNG zlib Adler-32 checksum mismatch (expected {expected:#010x}, computed {actual:#010x})"
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PNG reading (1/2/4/8/16-bit, colour types 0/2/3/4/6, non-interlaced & Adam7)
// ---------------------------------------------------------------------------

fn crc32_parts(parts: &[&[u8]]) -> u32 {
    let mut table = [0u32; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let mut value = i as u32;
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
    for part in parts {
        for &byte in *part {
            crc = table[((crc ^ byte as u32) & 0xFF) as usize] ^ (crc >> 8);
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn crc32(bytes: &[u8]) -> u32 {
    crc32_parts(&[bytes])
}

fn paeth_predictor(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn defilter_pass(
    raw: &[u8],
    stride: usize,
    height: usize,
    filter_bpp: usize,
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let row_bytes = stride
        .checked_add(1)
        .ok_or_else(|| "PNG scanline stride overflows".to_string())?;
    let expected_raw = height
        .checked_mul(row_bytes)
        .ok_or_else(|| "PNG scanline byte count overflows".to_string())?;
    if raw.len() != expected_raw {
        return Err(format!(
            "PNG scanline data holds {} bytes, expected {expected_raw}",
            raw.len()
        ));
    }
    let out_bytes = stride
        .checked_mul(height)
        .ok_or_else(|| "PNG image stride overflows".to_string())?;
    let mut out = budget.alloc_zeroed(out_bytes, "PNG defilter buffer")?;
    for y in 0..height {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        let filter = row[0];
        if filter > 4 {
            return Err(format!("Unknown PNG scanline filter {filter}"));
        }
        let base = y * stride;
        let up = if y == 0 { 0 } else { (y - 1) * stride };
        for x in 0..stride {
            let raw_byte = row[1 + x] as i32;
            let left = if x >= filter_bpp {
                out[base + x - filter_bpp] as i32
            } else {
                0
            };
            let above = if y == 0 { 0 } else { out[up + x] as i32 };
            let up_left = if x >= filter_bpp && y > 0 {
                out[up + x - filter_bpp] as i32
            } else {
                0
            };
            out[base + x] = match filter {
                0 => raw_byte as u8,
                1 => (raw_byte as u8).wrapping_add(left as u8),
                2 => (raw_byte as u8).wrapping_add(above as u8),
                3 => {
                    let prediction = (left + above) / 2;
                    (raw_byte + prediction) as u8
                }
                _ => (raw_byte + paeth_predictor(left, above, up_left)) as u8,
            };
        }
    }
    Ok(out)
}

#[inline]
fn scale_u16_to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32768) / 65535) as u8
}

#[inline]
fn scale_subbyte_grey(sample: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => sample * 255,
        2 => sample * 85,
        4 => sample * 17,
        _ => sample,
    }
}

#[inline]
fn read_packed_sample(row: &[u8], x: usize, bit_depth: u8) -> u8 {
    let shift_depth = bit_depth as usize;
    let bit_offset = x * shift_depth;
    let byte = row[bit_offset / 8];
    let shift = 8 - shift_depth - (bit_offset % 8);
    let mask = ((1u16 << bit_depth) - 1) as u8;
    (byte >> shift) & mask
}

fn png_samples_per_pixel(color_type: u8, bit_depth: u8) -> R<usize> {
    match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => Ok(1),
        (2, 8 | 16) => Ok(3),
        (3, 1 | 2 | 4 | 8) => Ok(1),
        (4, 8 | 16) => Ok(2),
        (6, 8 | 16) => Ok(4),
        (0 | 2 | 3 | 4 | 6, other) => Err(format!(
            "PNG bit depth {other} is not valid for colour type {color_type}"
        )),
        (other, _) => Err(format!("PNG colour type {other} is not supported")),
    }
}

fn png_pass_stride(pass_width: usize, bits_per_pixel: usize) -> R<usize> {
    pass_width
        .checked_mul(bits_per_pixel)
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .ok_or_else(|| "PNG scanline width overflows".to_string())
}

#[allow(clippy::too_many_arguments)]
fn unpack_png_pass_into_rgb(
    pixels: &[u8],
    stride: usize,
    pass_w: usize,
    pass_h: usize,
    x_start: usize,
    y_start: usize,
    x_step: usize,
    y_step: usize,
    full_w: usize,
    color_type: u8,
    bit_depth: u8,
    palette: Option<&[u8]>,
    rgb: &mut [u8],
) -> R<()> {
    let palette_entries = palette.map_or(0, |p| p.len() / 3);
    for py in 0..pass_h {
        let row = &pixels[py * stride..(py + 1) * stride];
        let dy = y_start + py * y_step;
        for px in 0..pass_w {
            let dx = x_start + px * x_step;
            let dst = (dy * full_w + dx) * 3;
            let (r, g, b) = match (color_type, bit_depth) {
                (0, 1 | 2 | 4) => {
                    let grey = scale_subbyte_grey(read_packed_sample(row, px, bit_depth), bit_depth);
                    (grey, grey, grey)
                }
                (0, 8) => {
                    let grey = row[px];
                    (grey, grey, grey)
                }
                (0, 16) => {
                    let grey = scale_u16_to_u8(u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]));
                    (grey, grey, grey)
                }
                (2, 8) => (row[px * 3], row[px * 3 + 1], row[px * 3 + 2]),
                (2, 16) => {
                    let base = px * 6;
                    (
                        scale_u16_to_u8(u16::from_be_bytes([row[base], row[base + 1]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 2], row[base + 3]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 4], row[base + 5]])),
                    )
                }
                (3, 1 | 2 | 4 | 8) => {
                    let idx = if bit_depth == 8 {
                        row[px] as usize
                    } else {
                        read_packed_sample(row, px, bit_depth) as usize
                    };
                    let pal = palette.ok_or_else(|| "Indexed PNG carries no PLTE chunk".to_string())?;
                    if idx >= palette_entries {
                        return Err(format!(
                            "Indexed PNG pixel references palette index {idx} out of {palette_entries}"
                        ));
                    }
                    (pal[idx * 3], pal[idx * 3 + 1], pal[idx * 3 + 2])
                }
                (4, 8) => {
                    let grey = row[px * 2];
                    (grey, grey, grey)
                }
                (4, 16) => {
                    let base = px * 4;
                    let grey = scale_u16_to_u8(u16::from_be_bytes([row[base], row[base + 1]]));
                    (grey, grey, grey)
                }
                (6, 8) => {
                    let base = px * 4;
                    (row[base], row[base + 1], row[base + 2])
                }
                (6, 16) => {
                    let base = px * 8;
                    (
                        scale_u16_to_u8(u16::from_be_bytes([row[base], row[base + 1]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 2], row[base + 3]])),
                        scale_u16_to_u8(u16::from_be_bytes([row[base + 4], row[base + 5]])),
                    )
                }
                _ => return Err("Unsupported PNG pixel layout".into()),
            };
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
        }
    }
    Ok(())
}

/// Decode a PNG (1/2/4/8/16-bit, greyscale, truecolour, indexed palette,
/// greyscale+alpha, truecolour+alpha, non-interlaced or Adam7 interlaced)
/// into top-down 24-bit RGB while enforcing R16 memory budgets and checksums.
fn decode_png_with_budget(bytes: &[u8], budget: &BudgetGuard) -> R<Frame> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];

    if bytes.len() < 8 || bytes[..8] != SIGNATURE {
        return Err("Not a PNG file".into());
    }
    let inner_budget = budget.with_reserved(bytes.len() as u64, "PNG input buffer")?;

    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Option<&[u8]> = None;
    let mut idat_slices: Vec<&[u8]> = Vec::new();
    let mut total_idat_len = 0usize;
    let mut have_ihdr = false;
    while pos + 8 <= bytes.len() {
        let length = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let chunk_end = pos
            .checked_add(12)
            .and_then(|n| n.checked_add(length))
            .ok_or_else(|| "PNG chunk length overflows".to_string())?;
        if chunk_end > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let data = &bytes[pos + 8..pos + 8 + length];
        let stored_crc =
            u32::from_be_bytes(bytes[pos + 8 + length..chunk_end].try_into().unwrap());
        if crc32_parts(&[kind, data]) != stored_crc {
            return Err(format!(
                "PNG chunk {:?} carries a bad CRC",
                std::str::from_utf8(kind).unwrap_or("?")
            ));
        }
        match kind {
            b"IHDR" => {
                if have_ihdr || length != 13 {
                    return Err("Malformed PNG IHDR".into());
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
                if width == 0 || height == 0 {
                    return Err("PNG declares a zero dimension".into());
                }
                let _ = png_samples_per_pixel(color_type, bit_depth)?;
                if data[10] != 0 || data[11] != 0 {
                    return Err("PNG uses an unsupported compression or filter method".into());
                }
                if !matches!(interlace, 0 | 1) {
                    return Err(format!("PNG interlace method {interlace} is not supported"));
                }
                have_ihdr = true;
            }
            b"PLTE" => {
                if !have_ihdr {
                    return Err("PNG PLTE chunk appears before IHDR".into());
                }
                if palette.is_some() || length == 0 || length % 3 != 0 || length > 768 {
                    return Err("Malformed PNG PLTE chunk".into());
                }
                palette = Some(data);
            }
            b"IDAT" => {
                if !have_ihdr {
                    return Err("PNG IDAT chunk appears before IHDR".into());
                }
                total_idat_len = total_idat_len
                    .checked_add(data.len())
                    .ok_or_else(|| "PNG IDAT length overflows".to_string())?;
                idat_slices
                    .try_reserve(1)
                    .map_err(|_| "ab_compare allocation failure for PNG IDAT index".to_string())?;
                idat_slices.push(data);
            }
            b"IEND" => break,
            _ => {}
        }
        pos = chunk_end;
    }
    if !have_ihdr {
        return Err("PNG carries no IHDR".into());
    }
    if color_type == 3 && palette.is_none() {
        return Err("Indexed PNG carries no PLTE chunk".into());
    }
    if total_idat_len == 0 {
        return Err("PNG carries no IDAT image data".into());
    }

    let samples_per_pixel = png_samples_per_pixel(color_type, bit_depth)?;
    let bits_per_pixel = samples_per_pixel
        .checked_mul(bit_depth as usize)
        .ok_or_else(|| "PNG pixel depth overflows".to_string())?;
    let filter_bpp = bits_per_pixel.div_ceil(8).max(1);
    let rgb_bytes = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "PNG pixel buffer size overflows".to_string())?;

    let passes: Vec<(usize, usize, usize, usize, usize, usize, usize)> = if interlace == 0 {
        let stride = png_pass_stride(width, bits_per_pixel)?;
        vec![(0, 0, 1, 1, width, height, stride)]
    } else {
        let mut list = Vec::with_capacity(7);
        for (xs, ys, xstep, ystep) in ADAM7 {
            let pw = if width > xs {
                (width - xs).div_ceil(xstep)
            } else {
                0
            };
            let ph = if height > ys {
                (height - ys).div_ceil(ystep)
            } else {
                0
            };
            if pw > 0 && ph > 0 {
                let stride = png_pass_stride(pw, bits_per_pixel)?;
                list.push((xs, ys, xstep, ystep, pw, ph, stride));
            }
        }
        list
    };

    let mut expected_raw_bytes = 0usize;
    let mut max_pass_defilter_bytes = 0usize;
    for &(_, _, _, _, _, ph, stride) in &passes {
        let row_bytes = stride
            .checked_add(1)
            .ok_or_else(|| "PNG scanline size overflows".to_string())?;
        let pass_raw = ph
            .checked_mul(row_bytes)
            .ok_or_else(|| "PNG raw image size overflows".to_string())?;
        expected_raw_bytes = expected_raw_bytes
            .checked_add(pass_raw)
            .ok_or_else(|| "PNG total raw byte size overflows".to_string())?;
        let pass_def = ph
            .checked_mul(stride)
            .ok_or_else(|| "PNG defiltered pass size overflows".to_string())?;
        max_pass_defilter_bytes = max_pass_defilter_bytes.max(pass_def);
    }

    let idat_copy_bytes = if idat_slices.len() > 1 {
        total_idat_len as u64
    } else {
        0
    };
    let peak_bytes = (expected_raw_bytes as u64).saturating_add(
        idat_copy_bytes.max((max_pass_defilter_bytes as u64).saturating_add(rgb_bytes as u64)),
    );
    inner_budget.check(peak_bytes, "PNG decode")?;

    let idat: Cow<'_, [u8]> = if idat_slices.len() == 1 {
        Cow::Borrowed(idat_slices[0])
    } else {
        let mut assembled = inner_budget.alloc_vec_u8(total_idat_len, "PNG IDAT stream")?;
        for slice in idat_slices {
            assembled.extend_from_slice(slice);
        }
        Cow::Owned(assembled)
    };
    let inflated = inflate_zlib(&idat, expected_raw_bytes)?;
    drop(idat);
    if inflated.len() != expected_raw_bytes {
        return Err(format!(
            "PNG inflated scanlines hold {} bytes, expected {expected_raw_bytes}",
            inflated.len()
        ));
    }

    let unpack_budget =
        inner_budget.with_reserved(inflated.len() as u64, "PNG inflated scanlines")?;
    let mut rgb = unpack_budget.alloc_zeroed(rgb_bytes, "PNG RGB frame")?;
    let pass_budget = unpack_budget.with_reserved(rgb.len() as u64, "PNG RGB frame")?;
    let mut raw_offset = 0usize;
    for (xs, ys, xstep, ystep, pw, ph, stride) in passes {
        let pass_raw_len = ph * (stride + 1);
        let pass_pixels = defilter_pass(
            &inflated[raw_offset..raw_offset + pass_raw_len],
            stride,
            ph,
            filter_bpp,
            &pass_budget,
        )?;
        raw_offset += pass_raw_len;
        unpack_png_pass_into_rgb(
            &pass_pixels,
            stride,
            pw,
            ph,
            xs,
            ys,
            xstep,
            ystep,
            width,
            color_type,
            bit_depth,
            palette,
            &mut rgb,
        )?;
    }

    Ok(Frame::new(width, height, rgb))
}

#[cfg(test)]
fn decode_png(bytes: &[u8]) -> R<Frame> {
    decode_png_with_budget(bytes, &BudgetGuard::active())
}

// ---------------------------------------------------------------------------
// BMP reading (BI_RGB & BI_BITFIELDS, 16/24/32-bit, v1..v5) and writing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BitfieldMask {
    mask: u32,
    shift: u32,
    max_val: u32,
}

impl BitfieldMask {
    fn parse(mask: u32, bits: u16, label: &str) -> R<Self> {
        if mask == 0 {
            return Err(format!("BMP BI_BITFIELDS {label} channel mask is zero"));
        }
        if bits == 16 && (mask & !0xFFFF) != 0 {
            return Err(format!(
                "BMP BI_BITFIELDS {label} channel mask {mask:#x} exceeds 16-bit pixel width"
            ));
        }
        let shift = mask.trailing_zeros();
        let shifted = mask >> shift;
        let width = shifted.trailing_ones();
        if width == 0 || (shifted >> width) != 0 {
            return Err(format!(
                "BMP BI_BITFIELDS {label} channel mask {mask:#x} is not contiguous"
            ));
        }
        let max_val = shifted;
        Ok(Self {
            mask,
            shift,
            max_val,
        })
    }

    #[inline]
    fn extract(self, pixel: u32) -> u8 {
        let value = (pixel & self.mask) >> self.shift;
        if self.max_val == 255 {
            value as u8
        } else {
            ((u64::from(value) * 255 + u64::from(self.max_val) / 2) / u64::from(self.max_val)) as u8
        }
    }
}

/// Decode an uncompressed 16/24/32-bit BI_RGB or 16/32-bit BI_BITFIELDS BMP
/// into top-down 24-bit RGB with checked arithmetic and R16 budget checks.
fn decode_bmp_with_budget(bytes: &[u8], budget: &BudgetGuard) -> R<Frame> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return Err("Not a BMP file".into());
    }
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let header_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    if !matches!(header_size, 40 | 52 | 56 | 108 | 124) {
        return Err(format!("BMP header size {header_size} is not supported"));
    }
    let header_end = 14usize
        .checked_add(header_size)
        .ok_or_else(|| "BMP header size overflows".to_string())?;
    if bytes.len() < header_end {
        return Err("Truncated BMP header".into());
    }
    if data_offset < header_end {
        return Err("BMP pixel data overlaps header".into());
    }
    let inner_budget = budget.with_reserved(bytes.len() as u64, "BMP input buffer")?;
    let raw_width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let raw_height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let planes = u16::from_le_bytes(bytes[26..28].try_into().unwrap());
    let bits = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if raw_width <= 0 || raw_height == 0 {
        return Err("BMP declares a zero or negative width/height".into());
    }
    if planes != 1 {
        return Err(format!("BMP carries {planes} planes; one is required"));
    }
    if !matches!(bits, 16 | 24 | 32) {
        return Err(format!(
            "BMP depth {bits} is not supported; 16, 24 or 32 is required"
        ));
    }

    let masks: Option<(BitfieldMask, BitfieldMask, BitfieldMask)> = match compression {
        0 => {
            if bits == 16 {
                Some((
                    BitfieldMask::parse(0x7C00, 16, "red")?,
                    BitfieldMask::parse(0x03E0, 16, "green")?,
                    BitfieldMask::parse(0x001F, 16, "blue")?,
                ))
            } else {
                None
            }
        }
        3 | 6 => {
            if !matches!(bits, 16 | 32) {
                return Err(format!(
                    "BMP BI_BITFIELDS requires 16-bit or 32-bit pixels, got {bits}"
                ));
            }
            let mask_end = if compression == 6 && header_size == 40 {
                70usize
            } else {
                66usize
            };
            if bytes.len() < mask_end || data_offset < mask_end {
                return Err("Truncated BMP BI_BITFIELDS channel masks".into());
            }
            let rm = u32::from_le_bytes(bytes[54..58].try_into().unwrap());
            let gm = u32::from_le_bytes(bytes[58..62].try_into().unwrap());
            let bm = u32::from_le_bytes(bytes[62..66].try_into().unwrap());
            if (rm & gm) != 0 || (rm & bm) != 0 || (gm & bm) != 0 {
                return Err("BMP BI_BITFIELDS RGB masks overlap".into());
            }
            Some((
                BitfieldMask::parse(rm, bits, "red")?,
                BitfieldMask::parse(gm, bits, "green")?,
                BitfieldMask::parse(bm, bits, "blue")?,
            ))
        }
        other => {
            return Err(format!(
                "BMP compression {other} is not supported; uncompressed BI_RGB or BI_BITFIELDS is required"
            ));
        }
    };

    let top_down = raw_height < 0;
    let width = raw_width as usize;
    let height = raw_height.unsigned_abs() as usize;
    let row_bits = width
        .checked_mul(bits as usize)
        .and_then(|b| b.checked_add(31))
        .ok_or_else(|| "BMP row stride overflows".to_string())?;
    let stride = (row_bits / 32)
        .checked_mul(4)
        .ok_or_else(|| "BMP row stride overflows".to_string())?;
    let pixel_data_bytes = height
        .checked_mul(stride)
        .ok_or_else(|| "BMP pixel data size overflows".to_string())?;
    let end = data_offset
        .checked_add(pixel_data_bytes)
        .ok_or_else(|| "BMP pixel data offset overflows".to_string())?;
    if end > bytes.len() {
        return Err("Truncated BMP pixel data".into());
    }
    let rgb_bytes = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "BMP RGB buffer size overflows".to_string())?;
    let mut rgb = inner_budget.alloc_zeroed(rgb_bytes, "BMP decode")?;

    let pixel_bytes = (bits / 8) as usize;
    for y in 0..height {
        let source_row = if top_down { y } else { height - 1 - y };
        let row = &bytes[data_offset + source_row * stride..data_offset + (source_row + 1) * stride];
        if let Some((rm, gm, bm)) = masks {
            for x in 0..width {
                let raw_px = if pixel_bytes == 2 {
                    u32::from(u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]))
                } else {
                    u32::from_le_bytes([
                        row[x * 4],
                        row[x * 4 + 1],
                        row[x * 4 + 2],
                        row[x * 4 + 3],
                    ])
                };
                let dst = (y * width + x) * 3;
                rgb[dst] = rm.extract(raw_px);
                rgb[dst + 1] = gm.extract(raw_px);
                rgb[dst + 2] = bm.extract(raw_px);
            }
        } else {
            for x in 0..width {
                let blue = row[x * pixel_bytes];
                let green = row[x * pixel_bytes + 1];
                let red = row[x * pixel_bytes + 2];
                let dst = (y * width + x) * 3;
                rgb[dst] = red;
                rgb[dst + 1] = green;
                rgb[dst + 2] = blue;
            }
        }
    }
    Ok(Frame::new(width, height, rgb))
}

#[cfg(test)]
fn decode_bmp(bytes: &[u8]) -> R<Frame> {
    decode_bmp_with_budget(bytes, &BudgetGuard::active())
}

/// Compute the exact serialized byte size of a still output image.
fn still_encode_bytes(format: &OutputFormat, width: usize, height: usize) -> R<u64> {
    match format {
        OutputFormat::Png => {
            let row_bytes = width
                .checked_mul(3)
                .and_then(|n| n.checked_add(1))
                .ok_or_else(|| "PNG output row stride overflows".to_string())?;
            let raw_len = height
                .checked_mul(row_bytes)
                .ok_or_else(|| "PNG output raw size overflows".to_string())?;
            let num_blocks = if raw_len == 0 {
                1
            } else {
                raw_len.div_ceil(65_535)
            };
            let idat_len = raw_len
                .checked_add(2)
                .and_then(|n| n.checked_add(num_blocks.checked_mul(5)?))
                .and_then(|n| n.checked_add(4))
                .ok_or_else(|| "PNG IDAT size overflows".to_string())?;
            let _ = u32::try_from(idat_len)
                .map_err(|_| "PNG output exceeds 4 GiB chunk size limit".to_string())?;
            // 8-byte signature + 25-byte IHDR chunk + (12 + idat_len) IDAT + 12-byte IEND.
            let total = idat_len
                .checked_add(8 + 25 + 12 + 12)
                .ok_or_else(|| "PNG output file size overflows".to_string())?;
            Ok(total as u64)
        }
        OutputFormat::Bmp => {
            let row_bits = width
                .checked_mul(24)
                .and_then(|b| b.checked_add(31))
                .ok_or_else(|| "BMP output stride overflows".to_string())?;
            let stride = (row_bits / 32)
                .checked_mul(4)
                .ok_or_else(|| "BMP output stride overflows".to_string())?;
            let image_size = stride
                .checked_mul(height)
                .ok_or_else(|| "BMP output size overflows".to_string())?;
            let total = image_size
                .checked_add(54)
                .ok_or_else(|| "BMP output file size overflows".to_string())?;
            let _ = u32::try_from(total)
                .map_err(|_| "BMP output exceeds 4 GiB header size limit".to_string())?;
            Ok(total as u64)
        }
        OutputFormat::Video(_) => Ok(0),
    }
}

/// Write top-down 24-bit RGB directly into a single budget-checked PNG buffer
/// with stored RFC 1951 deflate blocks, Adler-32, and chunk CRC-32 checksums.
fn encode_png_with_budget(
    width: usize,
    height: usize,
    rgb: &[u8],
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let w32 = u32::try_from(width).map_err(|_| "PNG output width overflows u32".to_string())?;
    let h32 = u32::try_from(height).map_err(|_| "PNG output height overflows u32".to_string())?;
    let expected_rgb = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "PNG output pixel count overflows".to_string())?;
    if rgb.len() != expected_rgb {
        return Err("PNG output RGB buffer length mismatch".into());
    }
    let total_len = still_encode_bytes(&OutputFormat::Png, width, height)? as usize;
    let row_rgb_len = width * 3;
    let raw_len = height * (row_rgb_len + 1);
    let num_blocks = if raw_len == 0 {
        1
    } else {
        raw_len.div_ceil(65_535)
    };
    let idat_len = 2 + raw_len + num_blocks * 5 + 4;

    let mut out = budget.alloc_vec_u8(total_len, "PNG output encode")?;
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    // IHDR
    out.extend_from_slice(&13u32.to_be_bytes());
    let ihdr_body_start = out.len();
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&w32.to_be_bytes());
    out.extend_from_slice(&h32.to_be_bytes());
    out.extend_from_slice(&[8, 2, 0, 0, 0]);
    let ihdr_crc = crc32(&out[ihdr_body_start..]);
    out.extend_from_slice(&ihdr_crc.to_be_bytes());

    // IDAT
    out.extend_from_slice(&(idat_len as u32).to_be_bytes());
    let idat_body_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&[0x78, 0x01]);

    const MAX_BLOCK: usize = 65_535;
    let mut remaining = raw_len;
    let mut block_left = 0usize;
    let mut adler_a = 1u32;
    let mut adler_b = 0u32;
    let mut adler_run = 0usize;

    let push_slice = |out: &mut Vec<u8>,
                      mut slice: &[u8],
                      remaining: &mut usize,
                      block_left: &mut usize,
                      adler_a: &mut u32,
                      adler_b: &mut u32,
                      adler_run: &mut usize| {
        while !slice.is_empty() {
            if *block_left == 0 {
                let take = (*remaining).min(MAX_BLOCK);
                let is_final = take == *remaining;
                out.push(if is_final { 1 } else { 0 });
                let len16 = take as u16;
                out.extend_from_slice(&len16.to_le_bytes());
                out.extend_from_slice(&(!len16).to_le_bytes());
                *block_left = take;
            }
            let take = slice.len().min(*block_left);
            let part = &slice[..take];
            out.extend_from_slice(part);
            for &byte in part {
                *adler_a += byte as u32;
                *adler_b += *adler_a;
                *adler_run += 1;
                if *adler_run == 5552 {
                    *adler_a %= 65521;
                    *adler_b %= 65521;
                    *adler_run = 0;
                }
            }
            slice = &slice[take..];
            *remaining -= take;
            *block_left -= take;
        }
    };

    if raw_len == 0 {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    } else {
        for y in 0..height {
            push_slice(
                &mut out,
                &[0u8],
                &mut remaining,
                &mut block_left,
                &mut adler_a,
                &mut adler_b,
                &mut adler_run,
            );
            let row = &rgb[y * row_rgb_len..(y + 1) * row_rgb_len];
            push_slice(
                &mut out,
                row,
                &mut remaining,
                &mut block_left,
                &mut adler_a,
                &mut adler_b,
                &mut adler_run,
            );
        }
    }
    adler_a %= 65521;
    adler_b %= 65521;
    let checksum = (adler_b << 16) | adler_a;
    out.extend_from_slice(&checksum.to_be_bytes());
    let idat_crc = crc32(&out[idat_body_start..]);
    out.extend_from_slice(&idat_crc.to_be_bytes());

    // IEND
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&crc32(b"IEND").to_be_bytes());
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Write top-down 24-bit RGB as an uncompressed bottom-up BMP inside a single
/// budget-checked allocation.
fn encode_bmp_with_budget(
    width: usize,
    height: usize,
    rgb: &[u8],
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let w32 = i32::try_from(width).map_err(|_| "BMP output width overflows i32".to_string())?;
    let h32 = i32::try_from(height).map_err(|_| "BMP output height overflows i32".to_string())?;
    let total_size = still_encode_bytes(&OutputFormat::Bmp, width, height)? as usize;
    let image_size = total_size - 54;
    let stride = if height == 0 { 0 } else { image_size / height };
    let mut out = budget.alloc_zeroed(total_size, "BMP output encode")?;
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(total_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&w32.to_le_bytes());
    out[22..26].copy_from_slice(&h32.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(image_size as u32).to_le_bytes());
    out[38..42].copy_from_slice(&2835i32.to_le_bytes());
    out[42..46].copy_from_slice(&2835i32.to_le_bytes());
    for y in 0..height {
        let src_row = &rgb[y * width * 3..(y + 1) * width * 3];
        let dst_row_idx = height - 1 - y;
        let dst_row = &mut out[54 + dst_row_idx * stride..54 + (dst_row_idx + 1) * stride];
        for x in 0..width {
            dst_row[x * 3] = src_row[x * 3 + 2];
            dst_row[x * 3 + 1] = src_row[x * 3 + 1];
            dst_row[x * 3 + 2] = src_row[x * 3];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Input loading
// ---------------------------------------------------------------------------

/// Peek at the leading bytes and size of a regular input file so we can verify
/// its declared extension against its magic bytes and enforce R16 budgets
/// before reading the full file into memory.
fn peek_head(path: &Path) -> R<(Vec<u8>, u64)> {
    use std::io::Read;
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: expected a regular media file", path.display()));
    }
    let file_len = meta.len();
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = [0u8; 576];
    let mut filled = 0usize;
    while filled < head.len() {
        let count = file
            .read(&mut head[filled..])
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if count == 0 {
            break;
        }
        filled += count;
    }
    Ok((head[..filled].to_vec(), file_len))
}

/// Read an entire file under the active R16 memory budget using checked
/// reservation before and during the read.
fn read_file_with_budget(path: &Path, expected_len: u64, budget: &BudgetGuard) -> R<Vec<u8>> {
    use std::io::Read;
    budget.check(expected_len, "input file read")?;
    let initial_cap = usize::try_from(expected_len)
        .map_err(|_| format!("{}: file size exceeds addressable memory", path.display()))?;
    let mut buf = budget.alloc_vec_u8(initial_cap, "input file read")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut chunk = [0u8; 65_536];
    loop {
        let count = file
            .read(&mut chunk)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if count == 0 {
            break;
        }
        let next_len = buf
            .len()
            .checked_add(count)
            .ok_or_else(|| format!("{}: file size overflows", path.display()))?;
        budget.check(next_len as u64, "input file read")?;
        if buf.capacity() < next_len {
            buf.try_reserve(count)
                .map_err(|_| format!("ab_compare allocation failure reading {}", path.display()))?;
        }
        buf.extend_from_slice(&chunk[..count]);
    }
    Ok(buf)
}

/// Read one comparison input: a PNG or BMP still image, or a video stream
/// through the product's own picture-only footage decoder. Inputs whose file
/// extension contradicts their magic bytes are refused. Exact source
/// dimensions are preserved without padding.
fn load_input(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    let (head, file_len) = peek_head(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let has_png_magic = head.starts_with(&[0x89, b'P', b'N', b'G']);
    let has_bmp_magic = head.starts_with(b"BM");

    if has_png_magic {
        if ext.as_deref() != Some("png") {
            return Err(format!(
                "{}: input carries PNG image data, which contradicts its file extension",
                path.display()
            ));
        }
        let bytes = read_file_with_budget(path, file_len, budget)?;
        let frame = decode_png_with_budget(&bytes, budget)?;
        let meta = InputMeta {
            path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            frames: 1,
            fps: None,
        };
        return Ok(LoadedInput {
            meta,
            frames: vec![frame],
        });
    }
    if has_bmp_magic {
        if ext.as_deref() != Some("bmp") {
            return Err(format!(
                "{}: input carries BMP image data, which contradicts its file extension",
                path.display()
            ));
        }
        let bytes = read_file_with_budget(path, file_len, budget)?;
        let frame = decode_bmp_with_budget(&bytes, budget)?;
        let meta = InputMeta {
            path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            frames: 1,
            fps: None,
        };
        return Ok(LoadedInput {
            meta,
            frames: vec![frame],
        });
    }
    if ext.as_deref() == Some("png") {
        return Err(format!(
            "{}: file carries a .png extension without PNG image magic bytes",
            path.display()
        ));
    }
    if ext.as_deref() == Some("bmp") {
        return Err(format!(
            "{}: file carries a .bmp extension without BMP image magic bytes",
            path.display()
        ));
    }
    if let Some(ext_str) = ext.as_deref() {
        if matches!(
            ext_str,
            "txt"
                | "json"
                | "md"
                | "csv"
                | "xml"
                | "html"
                | "htm"
                | "yaml"
                | "yml"
                | "toml"
                | "log"
                | "ini"
                | "cfg"
                | "pdf"
                | "rs"
                | "py"
                | "js"
                | "sh"
        ) {
            return Err(format!(
                "{}: unsupported non-media input extension {ext_str:?}",
                path.display()
            ));
        }
    }

    let is_ts = crate::media_pipeline::transport::packet_layout(&head).is_some();
    let is_ebml = head.len() >= 4 && head[..4] == [0x1A, 0x45, 0xDF, 0xA3];
    let is_isobmff = !is_ts
        && head.len() >= 8
        && (&head[4..8] == b"ftyp"
            || (matches!(
                &head[4..8],
                b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
            ) && {
                let first_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
                first_size == 1 || first_size >= 8 || (&head[4..8] == b"mdat" && first_size == 0)
            }));
    let is_avi = head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"AVI ";
    let is_flv = head.len() >= 4 && &head[..4] == b"FLV\x01";
    let has_flv_sig = head.len() >= 3 && &head[..3] == b"FLV";

    if is_ts && !matches!(ext.as_deref(), Some("ts" | "m2ts" | "mts" | "m2t")) {
        return Err(format!(
            "{}: input carries MPEG-TS data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_isobmff
        && !matches!(
            ext.as_deref(),
            Some("mp4" | "m4v" | "mov" | "fmp4" | "hybrid_mp4")
        )
    {
        return Err(format!(
            "{}: input carries ISO BMFF data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_ebml && !matches!(ext.as_deref(), Some("mkv" | "webm")) {
        return Err(format!(
            "{}: input carries Matroska/EBML data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_avi && !matches!(ext.as_deref(), Some("avi")) {
        return Err(format!(
            "{}: input carries AVI data, which contradicts its file extension",
            path.display()
        ));
    }
    if has_flv_sig && !matches!(ext.as_deref(), Some("flv")) {
        return Err(format!(
            "{}: input carries FLV data, which contradicts its file extension",
            path.display()
        ));
    }

    match ext.as_deref() {
        Some("ts" | "m2ts" | "mts" | "m2t") if !is_ts => {
            return Err(format!(
                "{}: file carries an MPEG-TS extension without transport stream sync headers",
                path.display()
            ));
        }
        Some("mp4" | "m4v" | "mov" | "fmp4" | "hybrid_mp4") if !is_isobmff => {
            return Err(format!(
                "{}: file carries an ISO BMFF extension without ISO BMFF container headers",
                path.display()
            ));
        }
        Some("mkv" | "webm") if !is_ebml => {
            return Err(format!(
                "{}: file carries a Matroska/WebM extension without EBML container headers",
                path.display()
            ));
        }
        Some("avi") if !is_avi => {
            return Err(format!(
                "{}: file carries an .avi extension without RIFF AVI container headers",
                path.display()
            ));
        }
        Some("flv") if !is_flv => {
            return Err(format!(
                "{}: file carries an .flv extension without FLV container headers",
                path.display()
            ));
        }
        _ => {}
    }

    // Pre-check probed video dimensions against the active R16 memory budget
    // before decoding the stream into RAM when header metadata is available.
    if let Ok(info) = crate::media_pipeline::source::probe(path) {
        let w = info.size.0 as u64;
        let h = info.size.1 as u64;
        if w > 0 && h > 0 {
            let one_frame = w.saturating_mul(h).saturating_mul(3);
            let est_frames = if info.ticks > 0 && info.fps.0 > 0 && info.fps.1 > 0 {
                ((info.ticks as u128 * info.fps.0 as u128)
                    / (10_000_000u128 * info.fps.1 as u128))
                    .max(1) as u64
            } else {
                1
            };
            budget.check(
                one_frame.saturating_mul(est_frames),
                "probed video input decode",
            )?;
        }
    }

    let clip = crate::footage::read_picture_only(path)?;
    loaded_from_raw_frames(
        path,
        clip.width,
        clip.height,
        Some(clip.fps),
        clip.frames,
        budget,
    )
}

fn loaded_from_raw_frames(
    path: &Path,
    width: usize,
    height: usize,
    fps: Option<(u32, u32)>,
    raw_frames: Vec<Vec<u8>>,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    if raw_frames.is_empty() {
        return Err(format!("{}: the video holds no decodable frames", path.display()));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| format!("{}: decoded video dimensions overflow", path.display()))?;
    let total_bytes = (expected as u64).saturating_mul(raw_frames.len() as u64);
    budget.check(total_bytes, "decoded video frames")?;
    let mut frames = Vec::with_capacity(raw_frames.len());
    for frame in raw_frames {
        if frame.len() != expected {
            return Err(format!(
                "{}: decoded video frame holds {} bytes, expected {}",
                path.display(),
                frame.len(),
                expected
            ));
        }
        frames.push(Frame::new(width, height, frame));
    }
    let meta = InputMeta {
        path: path.to_path_buf(),
        width,
        height,
        frames: frames.len(),
        fps,
    };
    Ok(LoadedInput { meta, frames })
}

// ---------------------------------------------------------------------------
// Full-range RGB separable Lanczos-3 resampler (no YUV420p chroma loss)
// ---------------------------------------------------------------------------

#[inline]
fn lanczos3_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-9 {
        1.0
    } else if ax < 3.0 {
        let pi_x = std::f64::consts::PI * ax;
        let pi_x3 = pi_x / 3.0;
        (pi_x.sin() / pi_x) * (pi_x3.sin() / pi_x3)
    } else {
        0.0
    }
}

struct ResampleAxis {
    /// Start index into `indices` / `weights` for each destination coordinate,
    /// with length `dst_len + 1`.
    ranges: Vec<usize>,
    indices: Vec<usize>,
    weights: Vec<f64>,
}

fn build_lanczos3_axis(src_len: usize, dst_len: usize) -> ResampleAxis {
    let scale = src_len as f64 / dst_len.max(1) as f64;
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;
    let max_idx = src_len.saturating_sub(1) as isize;
    let mut ranges = Vec::with_capacity(dst_len + 1);
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    ranges.push(0);
    for d in 0..dst_len {
        let center = (d as f64 + 0.5) * scale - 0.5;
        let lo = (center - support).ceil() as isize;
        let hi = (center + support).floor() as isize;
        let start = weights.len();
        let mut sum = 0.0f64;
        if lo <= hi {
            for s in lo..=hi {
                let w = lanczos3_weight((s as f64 - center) / filter_scale);
                if w != 0.0 {
                    indices.push(s.clamp(0, max_idx) as usize);
                    weights.push(w);
                    sum += w;
                }
            }
        }
        if sum.abs() > 1e-12 {
            for w in &mut weights[start..] {
                *w /= sum;
            }
        } else {
            indices.truncate(start);
            weights.truncate(start);
            indices.push((center.round() as isize).clamp(0, max_idx) as usize);
            weights.push(1.0);
        }
        ranges.push(weights.len());
    }
    ResampleAxis {
        ranges,
        indices,
        weights,
    }
}

/// Resample a full-range RGB frame directly in RGB space using separable
/// anti-aliased Lanczos-3 filtering, preserving exact full-range [0..255]
/// precision and arbitrary odd/even dimensions without YUV420p degradation.
fn scale_frame(
    source: &Frame,
    dst_w: usize,
    dst_h: usize,
    budget: &BudgetGuard,
    parallel_rows: bool,
) -> R<Frame> {
    if source.width == dst_w && source.height == dst_h {
        let mut copy = budget.alloc_vec_u8(source.rgb.len(), "RGB frame copy")?;
        copy.extend_from_slice(&source.rgb);
        return Ok(Frame::new(dst_w, dst_h, copy));
    }
    if source.width == 0 || source.height == 0 || dst_w == 0 || dst_h == 0 {
        return Err("Cannot resample a zero-dimension frame".into());
    }
    let horiz_len = source
        .height
        .checked_mul(dst_w)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "Resample horizontal buffer overflows".to_string())?;
    let out_len = dst_w
        .checked_mul(dst_h)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "Resample output buffer overflows".to_string())?;
    let horiz_bytes = (horiz_len as u64).saturating_mul(std::mem::size_of::<f64>() as u64);
    budget.check(
        horiz_bytes.saturating_add(out_len as u64),
        "RGB frame resampling",
    )?;

    let x_axis = build_lanczos3_axis(source.width, dst_w);
    let y_axis = build_lanczos3_axis(source.height, dst_h);

    let mut horiz = budget.alloc_f64(horiz_len, "RGB resample horizontal pass")?;
    let src_w = source.width;
    let src_h = source.height;
    let src_rgb = &source.rgb;

    // Pass 1: horizontal Lanczos-3 per row.
    if parallel_rows && src_h >= 8 {
        let horiz_ptr = SyncPtr(horiz.as_mut_ptr());
        parallel_for(src_h, |sy| unsafe {
            let src_row = &src_rgb[sy * src_w * 3..(sy + 1) * src_w * 3];
            let dst_row =
                std::slice::from_raw_parts_mut(horiz_ptr.offset(sy * dst_w * 3), dst_w * 3);
            for dx in 0..dst_w {
                let start = x_axis.ranges[dx];
                let end = x_axis.ranges[dx + 1];
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                for tap in start..end {
                    let sx = x_axis.indices[tap] * 3;
                    let w = x_axis.weights[tap];
                    r += src_row[sx] as f64 * w;
                    g += src_row[sx + 1] as f64 * w;
                    b += src_row[sx + 2] as f64 * w;
                }
                dst_row[dx * 3] = r;
                dst_row[dx * 3 + 1] = g;
                dst_row[dx * 3 + 2] = b;
            }
        });
    } else {
        for sy in 0..src_h {
            let src_row = &src_rgb[sy * src_w * 3..(sy + 1) * src_w * 3];
            let dst_row = &mut horiz[sy * dst_w * 3..(sy + 1) * dst_w * 3];
            for dx in 0..dst_w {
                let start = x_axis.ranges[dx];
                let end = x_axis.ranges[dx + 1];
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                for tap in start..end {
                    let sx = x_axis.indices[tap] * 3;
                    let w = x_axis.weights[tap];
                    r += src_row[sx] as f64 * w;
                    g += src_row[sx + 1] as f64 * w;
                    b += src_row[sx + 2] as f64 * w;
                }
                dst_row[dx * 3] = r;
                dst_row[dx * 3 + 1] = g;
                dst_row[dx * 3 + 2] = b;
            }
        }
    }

    // Pass 2: vertical Lanczos-3 per destination row.
    let pass2_budget = budget.with_reserved(horiz_bytes, "RGB resample horizontal pass")?;
    let mut rgb = pass2_budget.alloc_zeroed(out_len, "RGB resample output")?;
    let horiz_ref = &horiz;
    if parallel_rows && dst_h >= 8 {
        let out_ptr = SyncPtr(rgb.as_mut_ptr());
        parallel_for(dst_h, |dy| unsafe {
            let dst_row =
                std::slice::from_raw_parts_mut(out_ptr.offset(dy * dst_w * 3), dst_w * 3);
            let start = y_axis.ranges[dy];
            let end = y_axis.ranges[dy + 1];
            for dx in 0..dst_w {
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                for tap in start..end {
                    let base = (y_axis.indices[tap] * dst_w + dx) * 3;
                    let w = y_axis.weights[tap];
                    r += horiz_ref[base] * w;
                    g += horiz_ref[base + 1] * w;
                    b += horiz_ref[base + 2] * w;
                }
                dst_row[dx * 3] = r.round().clamp(0.0, 255.0) as u8;
                dst_row[dx * 3 + 1] = g.round().clamp(0.0, 255.0) as u8;
                dst_row[dx * 3 + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        });
    } else {
        for dy in 0..dst_h {
            let dst_row = &mut rgb[dy * dst_w * 3..(dy + 1) * dst_w * 3];
            let start = y_axis.ranges[dy];
            let end = y_axis.ranges[dy + 1];
            for dx in 0..dst_w {
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                for tap in start..end {
                    let base = (y_axis.indices[tap] * dst_w + dx) * 3;
                    let w = y_axis.weights[tap];
                    r += horiz_ref[base] * w;
                    g += horiz_ref[base + 1] * w;
                    b += horiz_ref[base + 2] * w;
                }
                dst_row[dx * 3] = r.round().clamp(0.0, 255.0) as u8;
                dst_row[dx * 3 + 1] = g.round().clamp(0.0, 255.0) as u8;
                dst_row[dx * 3 + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Ok(Frame::new(dst_w, dst_h, rgb))
}

// ---------------------------------------------------------------------------
// Quality metrics (multicore row-band deterministic evaluation for stills)
// ---------------------------------------------------------------------------

/// Per-channel picture difference statistics.
#[derive(Clone, Copy)]
struct ChannelMetrics {
    mean_delta: f64,
    rmse: f64,
}

/// The quality metrics one frame pair carries.
#[derive(Clone, Copy)]
struct FrameMetrics {
    mse: f64,
    rmse: f64,
    psnr_db: Option<f64>,
    identical: bool,
    ssim: f64,
    mae: f64,
    max_delta: u32,
    channels: [ChannelMetrics; 3],
}

fn metrics_json(metrics: &FrameMetrics, index: usize) -> Value {
    let psnr = match metrics.psnr_db {
        Some(value) => json!(value),
        None => Value::Null,
    };
    json!({
        "index": index,
        "mse": metrics.mse,
        "rmse": metrics.rmse,
        "psnr_db": psnr,
        "identical": metrics.identical,
        "ssim": metrics.ssim,
        "mae": metrics.mae,
        "max_delta": metrics.max_delta,
        "channels": {
            "red": {"mean_delta": metrics.channels[0].mean_delta, "rmse": metrics.channels[0].rmse},
            "green": {"mean_delta": metrics.channels[1].mean_delta, "rmse": metrics.channels[1].rmse},
            "blue": {"mean_delta": metrics.channels[2].mean_delta, "rmse": metrics.channels[2].rmse},
        }
    })
}

fn ssim_working_bytes(width: usize, height: usize) -> R<u64> {
    let planes = if width < 11 || height < 11 {
        2u64
    } else {
        SSIM_PEAK_PLANES
    };
    (width as u64)
        .checked_mul(height as u64)
        .and_then(|p| p.checked_mul(std::mem::size_of::<f64>() as u64))
        .and_then(|b| b.checked_mul(planes))
        .ok_or_else(|| "SSIM working buffer size overflows".to_string())
}

fn luma_plane(frame: &Frame, budget: &BudgetGuard, parallel_rows: bool) -> R<Vec<f64>> {
    let width = frame.width;
    let height = frame.height;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "SSIM luma plane dimensions overflow".to_string())?;
    let mut out = budget.alloc_f64(pixels, "SSIM luma plane")?;
    let rgb = &frame.rgb;
    if parallel_rows && height >= 8 {
        let out_ptr = SyncPtr(out.as_mut_ptr());
        parallel_for(height, |y| unsafe {
            let row_rgb = &rgb[y * width * 3..(y + 1) * width * 3];
            let row_out = std::slice::from_raw_parts_mut(out_ptr.offset(y * width), width);
            for x in 0..width {
                let p = x * 3;
                row_out[x] = 0.299 * row_rgb[p] as f64
                    + 0.587 * row_rgb[p + 1] as f64
                    + 0.114 * row_rgb[p + 2] as f64;
            }
        });
    } else {
        for (dst, pixel) in out.iter_mut().zip(rgb.chunks_exact(3)) {
            *dst = 0.299 * pixel[0] as f64
                + 0.587 * pixel[1] as f64
                + 0.114 * pixel[2] as f64;
        }
    }
    Ok(out)
}

fn gaussian_kernel() -> [f64; 11] {
    let sigma = 1.5f64;
    let mut kernel = [0f64; 11];
    let mut sum = 0.0;
    for (i, entry) in kernel.iter_mut().enumerate() {
        let x = i as f64 - 5.0;
        *entry = (-(x * x) / (2.0 * sigma * sigma)).exp();
        sum += *entry;
    }
    for entry in kernel.iter_mut() {
        *entry /= sum;
    }
    kernel
}

fn convolve_horizontal(
    plane: &[f64],
    horizontal: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel_rows: bool,
) {
    let radius = (kernel.len() / 2) as i64;
    if parallel_rows && height >= 8 {
        let h_ptr = SyncPtr(horizontal.as_mut_ptr());
        parallel_for(height, |y| unsafe {
            let dst = std::slice::from_raw_parts_mut(h_ptr.offset(y * width), width);
            let row_base = y * width;
            for x in 0..width {
                let mut acc = 0.0;
                for (i, &weight) in kernel.iter().enumerate() {
                    let sx = x as i64 + i as i64 - radius;
                    if sx >= 0 && (sx as usize) < width {
                        acc += weight * plane[row_base + sx as usize];
                    }
                }
                dst[x] = acc;
            }
        });
    } else {
        for y in 0..height {
            let row_base = y * width;
            for x in 0..width {
                let mut acc = 0.0;
                for (i, &weight) in kernel.iter().enumerate() {
                    let sx = x as i64 + i as i64 - radius;
                    if sx >= 0 && (sx as usize) < width {
                        acc += weight * plane[row_base + sx as usize];
                    }
                }
                horizontal[row_base + x] = acc;
            }
        }
    }
}

fn convolve_vertical(
    horizontal: &[f64],
    vertical: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel_rows: bool,
) {
    let radius = (kernel.len() / 2) as i64;
    if parallel_rows && height >= 8 {
        let v_ptr = SyncPtr(vertical.as_mut_ptr());
        parallel_for(height, |y| unsafe {
            let dst = std::slice::from_raw_parts_mut(v_ptr.offset(y * width), width);
            for x in 0..width {
                let mut acc = 0.0;
                for (i, &weight) in kernel.iter().enumerate() {
                    let sy = y as i64 + i as i64 - radius;
                    if sy >= 0 && (sy as usize) < height {
                        acc += weight * horizontal[sy as usize * width + x];
                    }
                }
                dst[x] = acc;
            }
        });
    } else {
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0;
                for (i, &weight) in kernel.iter().enumerate() {
                    let sy = y as i64 + i as i64 - radius;
                    if sy >= 0 && (sy as usize) < height {
                        acc += weight * horizontal[sy as usize * width + x];
                    }
                }
                vertical[y * width + x] = acc;
            }
        }
    }
}

fn convolve_separable_into(
    plane: &[f64],
    horizontal: &mut [f64],
    vertical: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel_rows: bool,
) {
    convolve_horizontal(plane, horizontal, kernel, width, height, parallel_rows);
    convolve_vertical(horizontal, vertical, kernel, width, height, parallel_rows);
}

fn convolve_separable_in_place(
    plane: &mut [f64],
    horizontal: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel_rows: bool,
) {
    convolve_horizontal(plane, horizontal, kernel, width, height, parallel_rows);
    convolve_vertical(horizontal, plane, kernel, width, height, parallel_rows);
}

const SSIM_C1: f64 = 6.5025;
const SSIM_C2: f64 = 58.5225;

#[inline]
fn ssim_value(mu_x: f64, mu_y: f64, var_x: f64, var_y: f64, cov: f64) -> f64 {
    let numerator = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov + SSIM_C2);
    let denominator = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2);
    numerator / denominator
}

/// Windowed SSIM on the luminance channel: an 11x11 Gaussian window, the
/// structural constants of Wang et al., averaged over every window that sits
/// fully inside the picture. A picture smaller than the window is measured
/// as one whole-picture window. Peak live allocation is strictly bounded to
/// `SSIM_PEAK_PLANES` (6) `f64` planes (2 for sub-window frames) with every
/// allocation checked against the active R16 [`BudgetGuard`].
fn ssim(
    first: &Frame,
    second: &Frame,
    budget: &BudgetGuard,
    parallel_rows: bool,
) -> R<f64> {
    let width = first.width;
    let height = first.height;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "SSIM frame dimensions overflow".to_string())?;
    let plane_bytes = (pixels as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| "SSIM plane size overflows".to_string())?;
    let peak_bytes = ssim_working_bytes(width, height)?;
    budget.check(peak_bytes, "SSIM working planes")?;

    let mut ya = luma_plane(first, budget, parallel_rows)?;
    let b1 = budget.with_reserved(plane_bytes, "SSIM luma X plane")?;
    let mut yb = luma_plane(second, &b1, parallel_rows)?;
    if width < 11 || height < 11 {
        let n = pixels as f64;
        let mu_x = ya.iter().sum::<f64>() / n;
        let mu_y = yb.iter().sum::<f64>() / n;
        let var_x = ya.iter().map(|v| (v - mu_x) * (v - mu_x)).sum::<f64>() / n;
        let var_y = yb.iter().map(|v| (v - mu_y) * (v - mu_y)).sum::<f64>() / n;
        let cov = ya
            .iter()
            .zip(yb.iter())
            .map(|(x, y)| (x - mu_x) * (y - mu_y))
            .sum::<f64>()
            / n;
        return Ok(ssim_value(mu_x, mu_y, var_x.max(0.0), var_y.max(0.0), cov));
    }

    let kernel = gaussian_kernel();
    let b2 = b1.with_reserved(plane_bytes, "SSIM luma Y plane")?;
    let mut horizontal = b2.alloc_f64(pixels, "SSIM convolution scratch")?;
    let b3 = b2.with_reserved(plane_bytes, "SSIM convolution scratch")?;
    let mut mu_x = b3.alloc_f64(pixels, "SSIM mean X plane")?;
    convolve_separable_into(&ya, &mut horizontal, &mut mu_x, &kernel, width, height, parallel_rows);

    let b4 = b3.with_reserved(plane_bytes, "SSIM mean X plane")?;
    let mut mu_y = b4.alloc_f64(pixels, "SSIM mean Y plane")?;
    convolve_separable_into(&yb, &mut horizontal, &mut mu_y, &kernel, width, height, parallel_rows);

    let b5 = b4.with_reserved(plane_bytes, "SSIM mean Y plane")?;
    let mut product = b5.alloc_f64(pixels, "SSIM cross-product plane")?;
    // Reuse `ya` and `yb` in place for `square_x` and `square_y` so live
    // allocation never exceeds 6 `f64` planes (`SSIM_PEAK_PLANES`).
    if parallel_rows && height >= 8 {
        let ya_ptr = SyncPtr(ya.as_mut_ptr());
        let yb_ptr = SyncPtr(yb.as_mut_ptr());
        let pr_ptr = SyncPtr(product.as_mut_ptr());
        parallel_for(height, |y| unsafe {
            let base = y * width;
            let sx = std::slice::from_raw_parts_mut(ya_ptr.offset(base), width);
            let sy = std::slice::from_raw_parts_mut(yb_ptr.offset(base), width);
            let pr = std::slice::from_raw_parts_mut(pr_ptr.offset(base), width);
            for x in 0..width {
                let a = sx[x];
                let b = sy[x];
                sx[x] = a * a;
                sy[x] = b * b;
                pr[x] = a * b;
            }
        });
    } else {
        for i in 0..pixels {
            let a = ya[i];
            let b = yb[i];
            ya[i] = a * a;
            yb[i] = b * b;
            product[i] = a * b;
        }
    }

    // Convolve `square_x`, `square_y`, and `product` in place using the
    // single `horizontal` scratch plane so peak remains exactly 6 planes.
    convolve_separable_in_place(&mut ya, &mut horizontal, &kernel, width, height, parallel_rows);
    convolve_separable_in_place(&mut yb, &mut horizontal, &kernel, width, height, parallel_rows);
    convolve_separable_in_place(
        &mut product,
        &mut horizontal,
        &kernel,
        width,
        height,
        parallel_rows,
    );
    drop(horizontal);

    let mean_square_x = ya;
    let mean_square_y = yb;
    let mean_product = product;

    let inner_rows = height - 10;
    let inner_cols = width - 10;
    let count = (inner_rows * inner_cols) as u64;
    if count == 0 {
        return Ok(1.0);
    }
    let total = if parallel_rows && inner_rows >= 8 {
        let slots: Vec<BandSlot<f64>> = b5.alloc_band_slots(inner_rows, "SSIM row reduction")?;
        parallel_for(inner_rows, |row_idx| {
            let y = row_idx + 5;
            let mut row_sum = 0.0f64;
            for x in 5..width - 5 {
                let index = y * width + x;
                let var_x = (mean_square_x[index] - mu_x[index] * mu_x[index]).max(0.0);
                let var_y = (mean_square_y[index] - mu_y[index] * mu_y[index]).max(0.0);
                let cov = mean_product[index] - mu_x[index] * mu_y[index];
                row_sum += ssim_value(mu_x[index], mu_y[index], var_x, var_y, cov);
            }
            unsafe {
                slots[row_idx].set(row_sum);
            }
        });
        slots.into_iter().map(BandSlot::take).sum::<f64>()
    } else {
        let mut sum = 0.0f64;
        for y in 5..height - 5 {
            let mut row_sum = 0.0f64;
            for x in 5..width - 5 {
                let index = y * width + x;
                let var_x = (mean_square_x[index] - mu_x[index] * mu_x[index]).max(0.0);
                let var_y = (mean_square_y[index] - mu_y[index] * mu_y[index]).max(0.0);
                let cov = mean_product[index] - mu_x[index] * mu_y[index];
                row_sum += ssim_value(mu_x[index], mu_y[index], var_x, var_y, cov);
            }
            sum += row_sum;
        }
        sum
    };
    Ok(total / count as f64)
}

#[derive(Clone, Copy)]
struct RowAccum {
    squared: f64,
    absolute: f64,
    max_delta: u32,
    channel_squared: [f64; 3],
    channel_absolute: [f64; 3],
}

fn accumulate_row(first_row: &[u8], second_row: &[u8]) -> RowAccum {
    let mut acc = RowAccum {
        squared: 0.0,
        absolute: 0.0,
        max_delta: 0,
        channel_squared: [0.0; 3],
        channel_absolute: [0.0; 3],
    };
    let pixels = first_row.len() / 3;
    for x in 0..pixels {
        let base = x * 3;
        for channel in 0..3 {
            let delta = first_row[base + channel] as f64 - second_row[base + channel] as f64;
            let sq = delta * delta;
            let ab = delta.abs();
            acc.squared += sq;
            acc.absolute += ab;
            acc.channel_squared[channel] += sq;
            acc.channel_absolute[channel] += ab;
            let mag = ab as u32;
            if mag > acc.max_delta {
                acc.max_delta = mag;
            }
        }
    }
    acc
}

/// Measure one frame pair on the exact decoded pixels under the active R16
/// memory budget.
fn compare_frames(
    first: &Frame,
    second: &Frame,
    budget: &BudgetGuard,
    parallel_rows: bool,
) -> R<FrameMetrics> {
    let width = first.width;
    let height = first.height;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "Comparison frame dimensions overflow".to_string())?;
    let total = pixels
        .checked_mul(3)
        .ok_or_else(|| "Comparison frame sample count overflows".to_string())?;
    let row_bytes = width
        .checked_mul(3)
        .ok_or_else(|| "Comparison frame row stride overflows".to_string())?;

    let mut squared = 0f64;
    let mut absolute = 0f64;
    let mut max_delta = 0u32;
    let mut channel_squared = [0f64; 3];
    let mut channel_absolute = [0f64; 3];

    if parallel_rows && height >= 8 {
        let slots: Vec<BandSlot<RowAccum>> =
            budget.alloc_band_slots(height, "frame metric row reduction")?;
        parallel_for(height, |y| {
            let start = y * row_bytes;
            let acc = accumulate_row(
                &first.rgb[start..start + row_bytes],
                &second.rgb[start..start + row_bytes],
            );
            unsafe {
                slots[y].set(acc);
            }
        });
        for slot in slots {
            let acc = slot.take();
            squared += acc.squared;
            absolute += acc.absolute;
            if acc.max_delta > max_delta {
                max_delta = acc.max_delta;
            }
            for c in 0..3 {
                channel_squared[c] += acc.channel_squared[c];
                channel_absolute[c] += acc.channel_absolute[c];
            }
        }
    } else {
        for y in 0..height {
            let start = y * row_bytes;
            let acc = accumulate_row(
                &first.rgb[start..start + row_bytes],
                &second.rgb[start..start + row_bytes],
            );
            squared += acc.squared;
            absolute += acc.absolute;
            if acc.max_delta > max_delta {
                max_delta = acc.max_delta;
            }
            for c in 0..3 {
                channel_squared[c] += acc.channel_squared[c];
                channel_absolute[c] += acc.channel_absolute[c];
            }
        }
    }

    let mse = squared / total as f64;
    let mae = absolute / total as f64;
    let identical = mse == 0.0;
    let psnr_db = if identical {
        None
    } else {
        Some(10.0 * (255.0 * 255.0 / mse).log10())
    };
    let channels = [
        ChannelMetrics {
            mean_delta: channel_absolute[0] / pixels as f64,
            rmse: (channel_squared[0] / pixels as f64).sqrt(),
        },
        ChannelMetrics {
            mean_delta: channel_absolute[1] / pixels as f64,
            rmse: (channel_squared[1] / pixels as f64).sqrt(),
        },
        ChannelMetrics {
            mean_delta: channel_absolute[2] / pixels as f64,
            rmse: (channel_squared[2] / pixels as f64).sqrt(),
        },
    ];
    let ssim_score = ssim(first, second, budget, parallel_rows)?;
    Ok(FrameMetrics {
        mse,
        rmse: mse.sqrt(),
        psnr_db,
        identical,
        ssim: ssim_score,
        mae,
        max_delta,
        channels,
    })
}

fn aggregate_json(all: &[FrameMetrics]) -> Value {
    let frames = all.len();
    let differing: Vec<&FrameMetrics> = all.iter().filter(|m| !m.identical).collect();
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let psnr_db = if differing.is_empty() {
        Value::Null
    } else {
        json!(mean(
            &differing
                .iter()
                .filter_map(|m| m.psnr_db)
                .collect::<Vec<f64>>()
        ))
    };
    let max_delta = all.iter().map(|m| m.max_delta).max().unwrap_or(0);
    json!({
        "frames_compared": frames,
        "identical_frames": frames - differing.len(),
        "mean_mse": mean(&all.iter().map(|m| m.mse).collect::<Vec<f64>>()),
        "mean_rmse": mean(&all.iter().map(|m| m.rmse).collect::<Vec<f64>>()),
        "mean_psnr_db": psnr_db,
        "mean_ssim": mean(&all.iter().map(|m| m.ssim).collect::<Vec<f64>>()),
        "mean_mae": mean(&all.iter().map(|m| m.mae).collect::<Vec<f64>>()),
        "max_delta": max_delta,
    })
}

// ---------------------------------------------------------------------------
// Comparison views (multicore row-band rendering for stills)
// ---------------------------------------------------------------------------

fn heat_colour(t: f64) -> [u8; 3] {
    const STOPS: [(f64, [u8; 3]); 5] = [
        (0.0, [0, 0, 255]),
        (0.25, [0, 255, 255]),
        (0.5, [0, 255, 0]),
        (0.75, [255, 255, 0]),
        (1.0, [255, 0, 0]),
    ];
    let t = t.clamp(0.0, 1.0);
    for window in STOPS.windows(2) {
        if t <= window[1].0 {
            let span = window[1].0 - window[0].0;
            let blend = if span == 0.0 {
                0.0
            } else {
                (t - window[0].0) / span
            };
            let from = window[0].1;
            let to = window[1].1;
            return [
                (from[0] as f64 + (to[0] as f64 - from[0] as f64) * blend) as u8,
                (from[1] as f64 + (to[1] as f64 - from[1] as f64) * blend) as u8,
                (from[2] as f64 + (to[2] as f64 - from[2] as f64) * blend) as u8,
            ];
        }
    }
    STOPS[4].1
}

/// Render one comparison frame for the requested mode under the active R16
/// memory budget.
fn render_comparison(
    mode: &str,
    first: &Frame,
    second: &Frame,
    split_ratio: f64,
    gain: f64,
    budget: &BudgetGuard,
    parallel_rows: bool,
) -> R<Frame> {
    match mode {
        "side_by_side" => {
            let width = first
                .width
                .checked_add(second.width)
                .ok_or_else(|| "Comparison output width overflows".to_string())?;
            let height = first.height.max(second.height);
            let rgb_len = width
                .checked_mul(height)
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| "Comparison output buffer size overflows".to_string())?;
            let mut rgb = budget.alloc_zeroed(rgb_len, "comparison side_by_side frame")?;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                if row < first.height {
                    let src = &first.rgb[row * first.width * 3..(row + 1) * first.width * 3];
                    dst_row[..first.width * 3].copy_from_slice(src);
                }
                if row < second.height {
                    let src = &second.rgb[row * second.width * 3..(row + 1) * second.width * 3];
                    let off = first.width * 3;
                    dst_row[off..off + second.width * 3].copy_from_slice(src);
                }
            };
            if parallel_rows && height >= 8 {
                let ptr = SyncPtr(rgb.as_mut_ptr());
                parallel_for(height, |row| unsafe {
                    let dst = std::slice::from_raw_parts_mut(ptr.offset(row * width * 3), width * 3);
                    render_row(row, dst);
                });
            } else {
                for row in 0..height {
                    let dst = &mut rgb[row * width * 3..(row + 1) * width * 3];
                    render_row(row, dst);
                }
            }
            Ok(Frame::new(width, height, rgb))
        }
        "split_vertical" => {
            let cut = ((split_ratio * first.width as f64).round() as usize).min(first.width);
            let rgb_len = first
                .width
                .checked_mul(first.height)
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| "Comparison output buffer size overflows".to_string())?;
            let mut rgb = budget.alloc_zeroed(rgb_len, "comparison split_vertical frame")?;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                let f_row = &first.rgb[row * first.width * 3..(row + 1) * first.width * 3];
                dst_row.copy_from_slice(f_row);
                if cut < first.width && row < second.height && cut < second.width {
                    let copy_pixels = (first.width - cut).min(second.width - cut);
                    let src_start = (row * second.width + cut) * 3;
                    let dst_start = cut * 3;
                    let byte_len = copy_pixels * 3;
                    dst_row[dst_start..dst_start + byte_len]
                        .copy_from_slice(&second.rgb[src_start..src_start + byte_len]);
                }
            };
            if parallel_rows && first.height >= 8 {
                let ptr = SyncPtr(rgb.as_mut_ptr());
                parallel_for(first.height, |row| unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        ptr.offset(row * first.width * 3),
                        first.width * 3,
                    );
                    render_row(row, dst);
                });
            } else {
                for row in 0..first.height {
                    let dst = &mut rgb[row * first.width * 3..(row + 1) * first.width * 3];
                    render_row(row, dst);
                }
            }
            Ok(Frame::new(first.width, first.height, rgb))
        }
        "split_horizontal" => {
            let cut = ((split_ratio * first.height as f64).round() as usize).min(first.height);
            let rgb_len = first
                .width
                .checked_mul(first.height)
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| "Comparison output buffer size overflows".to_string())?;
            let mut rgb = budget.alloc_zeroed(rgb_len, "comparison split_horizontal frame")?;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                if row < cut {
                    let src = &first.rgb[row * first.width * 3..(row + 1) * first.width * 3];
                    dst_row.copy_from_slice(src);
                } else {
                    let srow = row.min(second.height - 1);
                    let src = &second.rgb[srow * second.width * 3..(srow + 1) * second.width * 3];
                    let span = dst_row.len().min(src.len());
                    dst_row[..span].copy_from_slice(&src[..span]);
                }
            };
            if parallel_rows && first.height >= 8 {
                let ptr = SyncPtr(rgb.as_mut_ptr());
                parallel_for(first.height, |row| unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        ptr.offset(row * first.width * 3),
                        first.width * 3,
                    );
                    render_row(row, dst);
                });
            } else {
                for row in 0..first.height {
                    let dst = &mut rgb[row * first.width * 3..(row + 1) * first.width * 3];
                    render_row(row, dst);
                }
            }
            Ok(Frame::new(first.width, first.height, rgb))
        }
        "difference" => {
            let mut rgb = budget.alloc_zeroed(first.rgb.len(), "comparison difference frame")?;
            let row_bytes = first.width * 3;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                let base = row * row_bytes;
                let a = &first.rgb[base..base + row_bytes];
                let b = &second.rgb[base..base + row_bytes];
                for i in 0..row_bytes {
                    let delta = (a[i] as f64 - b[i] as f64).abs() * gain;
                    dst_row[i] = delta.min(255.0) as u8;
                }
            };
            if parallel_rows && first.height >= 8 {
                let ptr = SyncPtr(rgb.as_mut_ptr());
                parallel_for(first.height, |row| unsafe {
                    let dst = std::slice::from_raw_parts_mut(ptr.offset(row * row_bytes), row_bytes);
                    render_row(row, dst);
                });
            } else {
                for row in 0..first.height {
                    let dst = &mut rgb[row * row_bytes..(row + 1) * row_bytes];
                    render_row(row, dst);
                }
            }
            Ok(Frame::new(first.width, first.height, rgb))
        }
        _ => {
            let mut rgb = budget.alloc_zeroed(first.rgb.len(), "comparison heatmap frame")?;
            let row_bytes = first.width * 3;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                let base = row * row_bytes;
                let a = &first.rgb[base..base + row_bytes];
                let b = &second.rgb[base..base + row_bytes];
                for x in 0..first.width {
                    let p = x * 3;
                    let mut delta = 0u32;
                    for channel in 0..3 {
                        let mag = (a[p + channel] as f64 - b[p + channel] as f64).abs() as u32;
                        if mag > delta {
                            delta = mag;
                        }
                    }
                    let colour = heat_colour((delta as f64 * gain / 255.0).clamp(0.0, 1.0));
                    dst_row[p] = colour[0];
                    dst_row[p + 1] = colour[1];
                    dst_row[p + 2] = colour[2];
                }
            };
            if parallel_rows && first.height >= 8 {
                let ptr = SyncPtr(rgb.as_mut_ptr());
                parallel_for(first.height, |row| unsafe {
                    let dst = std::slice::from_raw_parts_mut(ptr.offset(row * row_bytes), row_bytes);
                    render_row(row, dst);
                });
            } else {
                for row in 0..first.height {
                    let dst = &mut rgb[row * row_bytes..(row + 1) * row_bytes];
                    render_row(row, dst);
                }
            }
            Ok(Frame::new(first.width, first.height, rgb))
        }
    }
}

/// Convert a rendered comparison frame into an even-dimension BGRA buffer
/// suitable for 4:2:0 video container muxing. Any 1-pixel right/bottom odd
/// border is padded with opaque black solely at the video encoding boundary,
/// after metrics have already been measured on exact source pixels.
fn frame_to_even_bgra(
    frame: &Frame,
    enc_width: usize,
    enc_height: usize,
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let bgra_len = enc_width
        .checked_mul(enc_height)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| "Comparison video BGRA buffer size overflows".to_string())?;
    let mut bgra = budget.alloc_zeroed(bgra_len, "comparison video BGRA frame")?;
    for px in bgra.chunks_exact_mut(4) {
        px[3] = 255;
    }
    for y in 0..frame.height {
        let src_row = &frame.rgb[y * frame.width * 3..(y + 1) * frame.width * 3];
        let dst_row = &mut bgra[y * enc_width * 4..(y * enc_width + frame.width) * 4];
        for x in 0..frame.width {
            dst_row[x * 4] = src_row[x * 3 + 2];
            dst_row[x * 4 + 1] = src_row[x * 3 + 1];
            dst_row[x * 4 + 2] = src_row[x * 3];
            dst_row[x * 4 + 3] = 255;
        }
    }
    Ok(bgra)
}

// ---------------------------------------------------------------------------
// Output writing
// ---------------------------------------------------------------------------

/// The output shape the comparison lands in, resolved from the file name
/// before anything is written.
enum OutputFormat {
    Png,
    Bmp,
    Video(RecordingContainer),
}

fn parse_output_format(path: &Path) -> R<OutputFormat> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .ok_or_else(|| format!("The comparison output {} carries no extension", path.display()))?;
    match extension.as_str() {
        "png" => Ok(OutputFormat::Png),
        "bmp" => Ok(OutputFormat::Bmp),
        other => RecordingContainer::parse(other)
            .map(OutputFormat::Video)
            .ok_or_else(|| {
                format!(
                    "Unsupported comparison output extension {other:?}; expected png, bmp, mp4, mkv, mov, ts, flv, fmp4 or hybrid_mp4"
                )
            }),
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Removes a staged sibling temporary file automatically unless committed.
struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn reject_parent_dir(path: &Path, key: &str) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "The ab_compare {key} path must not contain parent directory traversal ('..')"
        ));
    }
    Ok(())
}

fn ensure_output_absent(path: &Path, label: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(format!(
                    "Refusing to write {label} through symlink {}",
                    path.display()
                ))
            } else {
                Err(format!(
                    "Refusing to overwrite existing {label} {}",
                    path.display()
                ))
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("{}: {err}", path.display())),
    }
}

fn resolve_target_path(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Some(canonical);
    }
    let parent = parent_dir(path);
    let canonical_parent = std::fs::canonicalize(parent).ok()?;
    let name = path.file_name()?;
    Some(canonical_parent.join(name))
}

fn same_file_target(candidate: &Path, input: &Path) -> bool {
    if candidate == input {
        return true;
    }
    if let (Ok(a), Ok(b)) = (std::path::absolute(candidate), std::path::absolute(input)) {
        if a == b {
            return true;
        }
    }
    if let (Some(a), Some(b)) = (resolve_target_path(candidate), resolve_target_path(input)) {
        if a == b {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(candidate), std::fs::metadata(input)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
        if let (Ok(ma), Ok(mb)) = (
            std::fs::symlink_metadata(candidate),
            std::fs::symlink_metadata(input),
        ) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

fn reserve_temp_sibling(target: &Path) -> R<(TempFileGuard, std::fs::File)> {
    let parent = parent_dir(target);
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Invalid output file name {}", target.display()))?;
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".ab_compare.{pid}.{seq}.{file_name}"));
        match std::fs::File::create_new(&candidate) {
            Ok(file) => return Ok((TempFileGuard::new(candidate), file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("{}: {err}", target.display())),
        }
    }
    Err(format!(
        "Unable to allocate temporary staging file beside {}",
        target.display()
    ))
}

fn write_bytes_staged(target: &Path, bytes: &[u8]) -> R<TempFileGuard> {
    let (guard, mut file) = reserve_temp_sibling(target)?;
    file.write_all(bytes)
        .and_then(|_| file.sync_data())
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(guard)
}

fn commit_no_clobber(mut guard: TempFileGuard, target: &Path, label: &str) -> R<()> {
    ensure_output_absent(target, label)?;
    match std::fs::hard_link(guard.path(), target) {
        Ok(()) => {
            let _ = std::fs::remove_file(guard.path());
            guard.disarm();
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(format!(
            "Refusing to overwrite existing {label} {}",
            target.display()
        )),
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            ensure_output_absent(target, label)?;
            std::fs::rename(guard.path(), target)
                .map_err(|e| format!("{}: {e}", target.display()))?;
            guard.disarm();
            Ok(())
        }
        Err(err) => Err(format!("{}: {err}", target.display())),
    }
}

fn commit_pair(
    staged_output: TempFileGuard,
    output: &Path,
    staged_sidecar: Option<(PathBuf, TempFileGuard)>,
) -> R<Option<String>> {
    commit_no_clobber(staged_output, output, "comparison output")?;
    if let Some((sidecar, guard)) = staged_sidecar {
        if let Err(err) = commit_no_clobber(guard, &sidecar, "metrics sidecar") {
            let _ = std::fs::remove_file(output);
            return Err(err);
        }
        let abs_sidecar = std::path::absolute(&sidecar).unwrap_or(sidecar);
        Ok(Some(abs_sidecar.display().to_string()))
    } else {
        Ok(None)
    }
}

fn stage_still(
    path: &Path,
    format: &OutputFormat,
    frame: &Frame,
    budget: &BudgetGuard,
) -> R<TempFileGuard> {
    let stage_budget = budget.with_reserved(frame.rgb.len() as u64, "still output frame")?;
    let bytes = match format {
        OutputFormat::Png => {
            encode_png_with_budget(frame.width, frame.height, &frame.rgb, &stage_budget)?
        }
        OutputFormat::Bmp => {
            encode_bmp_with_budget(frame.width, frame.height, &frame.rgb, &stage_budget)?
        }
        OutputFormat::Video(_) => unreachable!("the still path never carries a video"),
    };
    write_bytes_staged(path, &bytes)
}

fn metrics_sidecar_path(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("comparison");
    let mut path = output.to_path_buf();
    path.set_file_name(format!("{stem}.metrics.json"));
    path
}

fn input_json(meta: &InputMeta) -> Value {
    json!({
        "path": meta.path.display().to_string(),
        "width": meta.width,
        "height": meta.height,
        "frames": meta.frames,
        "fps": match meta.fps {
            Some((num, den)) => json!([num, den]),
            None => Value::Null,
        },
    })
}

/// Choose a frame batch size that saturates available CPU cores while honoring
/// R16 memory budgets:
/// - In YOLO mode, software batch caps (`MAX_STREAM_BATCH_FRAMES`) are lifted
///   completely so every available core runs without artificial throttling.
/// - In Standard and Performance modes, the batch bound scales with
///   `topology.default_workers` (never capping >32-core hosts below their core
///   count when RAM headroom permits) while staying within `budget.ceiling_bytes`.
fn choose_stream_batch_size(
    topology: &ComputeTopology,
    budget: &BudgetGuard,
    common_frames: usize,
    resident_input_bytes: u64,
    per_frame_working_bytes: u64,
) -> R<usize> {
    let frames = common_frames.max(1);
    let workers = topology.default_workers.max(1);
    if budget.mode.is_yolo() {
        return Ok(frames);
    }
    let single_total = resident_input_bytes.saturating_add(per_frame_working_bytes);
    budget.check(single_total, "comparison working set")?;
    let worker_bound = workers
        .saturating_mul(2)
        .min(MAX_STREAM_BATCH_FRAMES.max(workers));
    let max_batch = worker_bound.min(frames);
    if budget.ceiling_bytes == UNBOUNDED_CEILING {
        return Ok(max_batch);
    }
    let headroom = budget.ceiling_bytes.saturating_sub(resident_input_bytes);
    let fit = if per_frame_working_bytes == 0 {
        max_batch
    } else {
        (headroom / per_frame_working_bytes).max(1) as usize
    };
    Ok(fit.min(max_batch).max(1))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

fn mode_of(x: &Value) -> R<String> {
    match x.get("mode") {
        None | Some(Value::Null) => Ok("side_by_side".to_owned()),
        Some(Value::String(mode)) => {
            let mode = mode.trim();
            if MODES.contains(&mode) {
                Ok(mode.to_owned())
            } else {
                Err(format!(
                    "Unknown ab_compare mode {mode:?}; expected one of {}",
                    MODES.join(", ")
                ))
            }
        }
        Some(other) => Err(format!("The ab_compare mode must be text, got {other:?}")),
    }
}

fn number_of(x: &Value, key: &str, default: f64) -> R<f64> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("The ab_compare {key} must be a finite number")),
    }
}

fn bool_of(x: &Value, key: &str, default: bool) -> R<bool> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("The ab_compare {key} must be a switch")),
    }
}

fn path_of(x: &Value, key: &str) -> R<PathBuf> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| format!("The A/B comparison needs {key}"))
}

/// Run one A/B comparison: validate strictly, load both inputs under the
/// active R16 memory budget, compare the frames they hold in common in
/// bounded chunks (with row-band multicore execution for stills and frame
/// parallelism for clips), and commit the comparison output and optional
/// metrics sidecar atomically.
pub fn operation(input: &Value) -> R<Value> {
    const ALLOWED: [&str; 7] = [
        "source",
        "second",
        "output",
        "mode",
        "split_ratio",
        "difference_gain",
        "metrics",
    ];
    if let Some(object) = input.as_object() {
        for key in object.keys() {
            if !ALLOWED.contains(&key.as_str()) {
                return Err(format!("Unknown ab_compare field {key:?}"));
            }
        }
    }
    let source = path_of(input, "source")?;
    let second = path_of(input, "second")?;
    let output = path_of(input, "output")?;
    reject_parent_dir(&source, "source")?;
    reject_parent_dir(&second, "second")?;
    reject_parent_dir(&output, "output")?;
    let mode = mode_of(input)?;
    let split_ratio = number_of(input, "split_ratio", 0.5)?;
    if !(0.0..=1.0).contains(&split_ratio) {
        return Err(format!(
            "The ab_compare split_ratio {split_ratio} must sit between 0 and 1"
        ));
    }
    let gain = number_of(input, "difference_gain", 1.0)?;
    if gain <= 0.0 {
        return Err("The ab_compare difference_gain must be larger than zero".into());
    }
    let want_metrics = bool_of(input, "metrics", false)?;
    let format = parse_output_format(&output)?;
    let sidecar_path = want_metrics.then(|| metrics_sidecar_path(&output));

    if same_file_target(&output, &source) || same_file_target(&output, &second) {
        return Err(format!(
            "Refusing to overwrite input file with comparison output {}",
            output.display()
        ));
    }
    ensure_output_absent(&output, "comparison output")?;
    if let Some(ref sidecar) = sidecar_path {
        if same_file_target(sidecar, &source)
            || same_file_target(sidecar, &second)
            || same_file_target(sidecar, &output)
        {
            return Err(format!(
                "Refusing to overwrite input or output file with metrics sidecar {}",
                sidecar.display()
            ));
        }
        ensure_output_absent(sidecar, "metrics sidecar")?;
    }

    let topology = active_topology();
    let budget = BudgetGuard::from_topology(&topology);

    let mut first = load_input(&source, &budget)?;
    let first_loaded_bytes = (first.meta.width as u64)
        .saturating_mul(first.meta.height as u64)
        .saturating_mul(3)
        .saturating_mul(first.frames.len() as u64);
    let second_budget = budget.with_reserved(first_loaded_bytes, "first comparison input")?;
    let mut second = load_input(&second, &second_budget)?;
    let first_meta = first.meta.clone();
    let second_meta = second.meta.clone();
    let common_frames = first.frames.len().min(second.frames.len());
    if common_frames == 0 {
        return Err("The two inputs hold no frames in common".into());
    }
    first.frames.truncate(common_frames);
    first.frames.shrink_to_fit();
    second.frames.truncate(common_frames);
    second.frames.shrink_to_fit();

    let raw_out_w = if mode == "side_by_side" {
        first_meta
            .width
            .checked_mul(2)
            .ok_or_else(|| "Comparison output width overflows".to_string())?
    } else {
        first_meta.width
    };
    let raw_out_h = first_meta.height;

    let first_frame_bytes = (first_meta.width as u64)
        .saturating_mul(first_meta.height as u64)
        .saturating_mul(3);
    let second_frame_bytes = (second_meta.width as u64)
        .saturating_mul(second_meta.height as u64)
        .saturating_mul(3);
    let needs_scale =
        second_meta.width != first_meta.width || second_meta.height != first_meta.height;
    let out_frame_rgb_bytes = (raw_out_w as u64)
        .saturating_mul(raw_out_h as u64)
        .saturating_mul(3);
    let retained_still_bytes = if common_frames > 1 && !matches!(format, OutputFormat::Video(_)) {
        out_frame_rgb_bytes
    } else {
        0
    };
    let resident_input_bytes = first_frame_bytes
        .saturating_add(second_frame_bytes)
        .saturating_mul(common_frames as u64)
        .saturating_add(retained_still_bytes);
    let scale_horiz_bytes = if needs_scale {
        (second_meta.height as u64)
            .checked_mul(first_meta.width as u64)
            .and_then(|p| p.checked_mul(3))
            .and_then(|c| c.checked_mul(std::mem::size_of::<f64>() as u64))
            .ok_or_else(|| "Resample horizontal scratch size overflows".to_string())?
    } else {
        0
    };
    let aligned_b_bytes = if needs_scale { first_frame_bytes } else { 0 };
    let ssim_scratch_bytes = ssim_working_bytes(first_meta.width, first_meta.height)?;
    let bgra_bytes = match &format {
        OutputFormat::Video(_) => ((raw_out_w + raw_out_w % 2) as u64)
            .saturating_mul((raw_out_h + raw_out_h % 2) as u64)
            .saturating_mul(4),
        _ => 0,
    };
    let scale_peak = if needs_scale {
        scale_horiz_bytes.saturating_add(first_frame_bytes)
    } else {
        0
    };
    let compare_peak = aligned_b_bytes.saturating_add(ssim_scratch_bytes);
    let render_peak = aligned_b_bytes
        .saturating_add(out_frame_rgb_bytes)
        .saturating_add(bgra_bytes);
    let per_frame_working_bytes = scale_peak.max(compare_peak).max(render_peak);

    if !matches!(format, OutputFormat::Video(_)) {
        let still_bytes = still_encode_bytes(&format, raw_out_w, raw_out_h)?;
        budget.check(
            out_frame_rgb_bytes.saturating_add(still_bytes),
            "still output encode",
        )?;
    }

    let batch_size = choose_stream_batch_size(
        &topology,
        &budget,
        common_frames,
        resident_input_bytes,
        per_frame_working_bytes,
    )?;
    let work_budget = budget.with_reserved(resident_input_bytes, "comparison inputs")?;

    let mut all_metrics: Vec<FrameMetrics> = Vec::with_capacity(common_frames);
    let mut first_iter = first.frames.into_iter();
    let mut second_iter = second.frames.into_iter();

    let (staged_output, output_width, output_height) = match &format {
        OutputFormat::Video(container) => {
            let enc_w = raw_out_w + (raw_out_w % 2);
            let enc_h = raw_out_h + (raw_out_h % 2);
            if enc_w < MIN_VIDEO_EDGE || enc_h < MIN_VIDEO_EDGE {
                return Err(format!(
                    "The comparison canvas {raw_out_w}x{raw_out_h} cannot be muxed; the container needs dimensions of at least {MIN_VIDEO_EDGE}x{MIN_VIDEO_EDGE}"
                ));
            }
            let fps = match first_meta.fps {
                Some((num, den)) if num > 0 && den > 0 => (num, den),
                _ => STILL_VIDEO_FPS,
            };
            let (guard, file) = reserve_temp_sibling(&output)?;
            // Release reservation handle before the muxer opens the staged file (required on Windows).
            drop(file);
            // The muxer claims its output path exclusively, so release the
            // reservation and let it create the staged file itself.
            std::fs::remove_file(guard.path())
                .map_err(|e| format!("{}: {e}", guard.path().display()))?;
            let options = ContainerEncodeOptions::basic_default(
                *container,
                enc_w,
                enc_h,
                fps,
                VIDEO_BITRATE_KBPS,
                None,
            );
            let mut sink = ContainerMediaSink::create(guard.path(), options)?;
            let mut processed = 0usize;
            while processed < common_frames {
                let take = (common_frames - processed).min(batch_size);
                let mut pairs: Vec<(Frame, Frame)> = Vec::with_capacity(take);
                for _ in 0..take {
                    if let (Some(a), Some(b)) = (first_iter.next(), second_iter.next()) {
                        pairs.push((a, b));
                    }
                }
                let use_frame_parallel = pairs.len() > 1
                    && !(pairs.len() < topology.cpu_cores
                        && first_meta.width.saturating_mul(first_meta.height) >= 262_144);
                let batch_results: Vec<R<(FrameMetrics, Vec<u8>)>> = if use_frame_parallel {
                    let (res, _receipt) = parallel_map(
                        &topology,
                        "ab_compare_video_batch",
                        &pairs,
                        |(a, b)| {
                            let aligned_b;
                            let (b_ref, frame_budget) = if b.width == a.width && b.height == a.height
                            {
                                (b, work_budget)
                            } else {
                                aligned_b =
                                    scale_frame(b, a.width, a.height, &work_budget, false)?;
                                let fb = work_budget.with_reserved(
                                    aligned_b.rgb.len() as u64,
                                    "scaled comparison frame",
                                )?;
                                (&aligned_b, fb)
                            };
                            let metrics = compare_frames(a, b_ref, &frame_budget, false)?;
                            let rendered = render_comparison(
                                &mode,
                                a,
                                b_ref,
                                split_ratio,
                                gain,
                                &frame_budget,
                                false,
                            )?;
                            let bgra_budget = frame_budget.with_reserved(
                                rendered.rgb.len() as u64,
                                "rendered comparison frame",
                            )?;
                            let bgra = frame_to_even_bgra(&rendered, enc_w, enc_h, &bgra_budget)?;
                            Ok((metrics, bgra))
                        },
                    );
                    res
                } else {
                    let mut res = Vec::with_capacity(pairs.len());
                    for (a, b) in &pairs {
                        let par_rows = should_parallelize_rows(&topology, a.width, a.height, false);
                        let aligned_b;
                        let (b_ref, frame_budget) = if b.width == a.width && b.height == a.height {
                            (b, work_budget)
                        } else {
                            aligned_b =
                                scale_frame(b, a.width, a.height, &work_budget, par_rows)?;
                            let fb = work_budget.with_reserved(
                                aligned_b.rgb.len() as u64,
                                "scaled comparison frame",
                            )?;
                            (&aligned_b, fb)
                        };
                        let metrics = compare_frames(a, b_ref, &frame_budget, par_rows)?;
                        let rendered = render_comparison(
                            &mode,
                            a,
                            b_ref,
                            split_ratio,
                            gain,
                            &frame_budget,
                            par_rows,
                        )?;
                        let bgra_budget = frame_budget.with_reserved(
                            rendered.rgb.len() as u64,
                            "rendered comparison frame",
                        )?;
                        let bgra = frame_to_even_bgra(&rendered, enc_w, enc_h, &bgra_budget)?;
                        res.push(Ok((metrics, bgra)));
                    }
                    res
                };
                drop(pairs);
                for item in batch_results {
                    let (metrics, bgra) = item?;
                    sink.push_bgra(&bgra)?;
                    all_metrics.push(metrics);
                }
                processed += take;
            }
            drop(first_iter);
            drop(second_iter);
            sink.finish()?;
            (guard, enc_w, enc_h)
        }
        still => {
            let mut rendered_first: Option<Frame> = None;
            let mut processed = 0usize;
            while processed < common_frames {
                let take = (common_frames - processed).min(batch_size);
                let mut pairs: Vec<(usize, Frame, Frame)> = Vec::with_capacity(take);
                for offset in 0..take {
                    if let (Some(a), Some(b)) = (first_iter.next(), second_iter.next()) {
                        pairs.push((processed + offset, a, b));
                    }
                }
                let use_frame_parallel = pairs.len() > 1
                    && !(pairs.len() < topology.cpu_cores
                        && first_meta.width.saturating_mul(first_meta.height) >= 262_144);
                let batch_results: Vec<R<(FrameMetrics, Option<Frame>)>> = if use_frame_parallel {
                    let (res, _receipt) = parallel_map(
                        &topology,
                        "ab_compare_still_batch",
                        &pairs,
                        |(idx, a, b)| {
                            let aligned_b;
                            let (b_ref, frame_budget) = if b.width == a.width && b.height == a.height
                            {
                                (b, work_budget)
                            } else {
                                aligned_b =
                                    scale_frame(b, a.width, a.height, &work_budget, false)?;
                                let fb = work_budget.with_reserved(
                                    aligned_b.rgb.len() as u64,
                                    "scaled comparison frame",
                                )?;
                                (&aligned_b, fb)
                            };
                            let metrics = compare_frames(a, b_ref, &frame_budget, false)?;
                            let rendered = if *idx == 0 {
                                Some(render_comparison(
                                    &mode,
                                    a,
                                    b_ref,
                                    split_ratio,
                                    gain,
                                    &frame_budget,
                                    false,
                                )?)
                            } else {
                                None
                            };
                            Ok((metrics, rendered))
                        },
                    );
                    res
                } else {
                    let mut res = Vec::with_capacity(pairs.len());
                    for (idx, a, b) in &pairs {
                        let par_rows = should_parallelize_rows(&topology, a.width, a.height, false);
                        let aligned_b;
                        let (b_ref, frame_budget) = if b.width == a.width && b.height == a.height {
                            (b, work_budget)
                        } else {
                            aligned_b =
                                scale_frame(b, a.width, a.height, &work_budget, par_rows)?;
                            let fb = work_budget.with_reserved(
                                aligned_b.rgb.len() as u64,
                                "scaled comparison frame",
                            )?;
                            (&aligned_b, fb)
                        };
                        let metrics = compare_frames(a, b_ref, &frame_budget, par_rows)?;
                        let rendered = if *idx == 0 {
                            Some(render_comparison(
                                &mode,
                                a,
                                b_ref,
                                split_ratio,
                                gain,
                                &frame_budget,
                                par_rows,
                            )?)
                        } else {
                            None
                        };
                        res.push(Ok((metrics, rendered)));
                    }
                    res
                };
                drop(pairs);
                for item in batch_results {
                    let (metrics, maybe_frame) = item?;
                    all_metrics.push(metrics);
                    if let Some(frame) = maybe_frame {
                        rendered_first = Some(frame);
                    }
                }
                processed += take;
            }
            drop(first_iter);
            drop(second_iter);
            let frame = rendered_first
                .ok_or_else(|| "Comparison rendered no output frame".to_string())?;
            let w = frame.width;
            let h = frame.height;
            let guard = stage_still(&output, still, &frame, &budget)?;
            (guard, w, h)
        }
    };

    let aggregate = aggregate_json(&all_metrics);

    // Stage the metrics sidecar before committing the main output so any
    // serialization or write error leaves zero partial files behind.
    let staged_sidecar = if let Some(ref sidecar) = sidecar_path {
        let report = json!({
            "operation": "ab_compare",
            "mode": mode,
            "split_ratio": split_ratio,
            "difference_gain": gain,
            "first": input_json(&first_meta),
            "second": input_json(&second_meta),
            "frames_compared": common_frames,
            "frames": all_metrics.iter().enumerate().map(|(i, m)| metrics_json(m, i)).collect::<Vec<Value>>(),
            "aggregate": aggregate,
        });
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        Some((sidecar.clone(), write_bytes_staged(sidecar, text.as_bytes())?))
    } else {
        None
    };

    let committed_sidecar = commit_pair(staged_output, &output, staged_sidecar)?;

    let absolute = std::path::absolute(&output).unwrap_or(output);
    Ok(json!({
        "output": absolute.display().to_string(),
        "format": match &format {
            OutputFormat::Png => "png",
            OutputFormat::Bmp => "bmp",
            OutputFormat::Video(container) => container.key(),
        },
        "width": output_width,
        "height": output_height,
        "frames": common_frames,
        "mode": mode,
        "split_ratio": split_ratio,
        "difference_gain": gain,
        "first": input_json(&first_meta),
        "second": input_json(&second_meta),
        "metrics": aggregate,
        "metrics_path": committed_sidecar,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut covered = Vec::with_capacity(kind.len() + data.len());
        covered.extend_from_slice(kind);
        covered.extend_from_slice(data);
        out.extend_from_slice(&covered);
        out.extend_from_slice(&crc32(&covered).to_be_bytes());
    }

    fn zlib_stored_bytes(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        if payload.is_empty() {
            out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
        } else {
            let chunks: Vec<&[u8]> = payload.chunks(0xFFFF).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                out.push(if idx + 1 == chunks.len() { 1 } else { 0 });
                let len = chunk.len() as u16;
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&(!len).to_le_bytes());
                out.extend_from_slice(chunk);
            }
        }
        out.extend_from_slice(&adler32(payload).to_be_bytes());
        out
    }

    fn build_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
        palette: Option<&[u8]>,
        raw_scanlines: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, interlace]);
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        if let Some(pal) = palette {
            push_png_chunk(&mut out, b"PLTE", pal);
        }
        push_png_chunk(&mut out, b"IDAT", &zlib_stored_bytes(raw_scanlines));
        push_png_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn commit_pair_rolls_back_main_output_when_sidecar_commit_fails() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-compare-rollback");
        let output = dir.path.join("cmp.png");
        let sidecar = dir.path.join("cmp.metrics.json");

        let staged_out = write_bytes_staged(&output, b"main-output-bytes").unwrap();
        let staged_sc = write_bytes_staged(&sidecar, b"{\"ok\":true}").unwrap();
        // Simulate a concurrent writer creating the sidecar between staging and commit.
        std::fs::write(&sidecar, b"SENTINEL_SIDECAR").unwrap();

        let err = commit_pair(staged_out, &output, Some((sidecar.clone(), staged_sc)))
            .expect_err("sidecar collision must fail commit_pair");
        assert!(err.contains("Refusing to overwrite"), "{err}");
        assert!(
            !output.exists(),
            "main output must be rolled back when metrics sidecar commit fails"
        );
        assert_eq!(
            std::fs::read(&sidecar).unwrap(),
            b"SENTINEL_SIDECAR",
            "existing sidecar must remain untouched"
        );
        for entry in std::fs::read_dir(&dir.path).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".ab_compare."),
                "staged temp file left behind after rollback: {name}"
            );
        }
    }

    #[test]
    fn decode_png_handles_multi_block_stored_deflate_and_snapshot_output() {
        for (width, height) in [(256usize, 256usize), (320usize, 120usize)] {
            let mut pixels = Vec::with_capacity(width * height);
            let mut expected_rgb = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                for x in 0..width {
                    let r = ((x * 5 + y * 3) & 0xFF) as u8;
                    let g = ((y * 7 + x) & 0xFF) as u8;
                    let b = ((x ^ (y * 2)) & 0xFF) as u8;
                    pixels.push(((r as u32) << 16) | ((g as u32) << 8) | b as u32);
                    expected_rgb.extend_from_slice(&[r, g, b]);
                }
            }
            let encoded = crate::snapshot_png::encode(width, height, &pixels, &[]);
            assert!(
                encoded.len() > 65_535,
                "{width}x{height} stored PNG must span multiple deflate blocks"
            );
            let decoded = decode_png(&encoded).expect("multi-block stored PNG must decode");
            assert_eq!(decoded.width, width);
            assert_eq!(decoded.height, height);
            assert_eq!(decoded.rgb, expected_rgb);
        }
    }

    #[test]
    fn inflate_raw_handles_multiple_consecutive_stored_blocks() {
        let block_a = vec![0xA5u8; 70];
        let block_b = vec![0x3Cu8; 50];
        let block_c = vec![0x7Eu8; 19];
        let mut stream = Vec::new();
        for (index, block) in [&block_a, &block_b, &block_c].iter().enumerate() {
            let is_final = index == 2;
            stream.push(if is_final { 0x01 } else { 0x00 });
            let len = block.len() as u16;
            stream.extend_from_slice(&len.to_le_bytes());
            stream.extend_from_slice(&(!len).to_le_bytes());
            stream.extend_from_slice(block);
        }
        let inflated = inflate_raw(&stream).expect("multi-block stored deflate stream must inflate");
        let mut expected = Vec::new();
        expected.extend_from_slice(&block_a);
        expected.extend_from_slice(&block_b);
        expected.extend_from_slice(&block_c);
        assert_eq!(inflated, expected);
    }

    #[test]
    fn inflate_rejects_truncated_dynamic_huffman_and_bad_adler32_and_bombs() {
        // Truncated dynamic Huffman block (bfinal=1, btype=2, followed by zero bytes)
        // must fail with EOF rather than looping infinitely on synthetic zeros.
        let truncated_dynamic = [0x05u8, 0x00];
        let err = inflate_raw_bounded(&truncated_dynamic, 1024)
            .expect_err("truncated dynamic Huffman must return EOF error");
        assert!(
            err.contains("Truncated") || err.contains("Huffman") || err.contains("Deflate"),
            "{err}"
        );

        // Corrupt Adler-32 trailer must be rejected by inflate_zlib.
        let mut z = zlib_stored_bytes(b"hello world");
        let last = z.len() - 1;
        z[last] ^= 0xFF;
        let err = inflate_zlib(&z, 64).expect_err("bad Adler-32 must fail");
        assert!(err.contains("Adler-32"), "{err}");

        // Output exceeding max_out cap must be rejected immediately.
        let z_ok = zlib_stored_bytes(&[0x42u8; 512]);
        let err = inflate_zlib(&z_ok, 128).expect_err("exceeding max_out must fail");
        assert!(err.contains("exceeds expected size limit"), "{err}");
    }

    #[test]
    fn decode_png_supports_16bit_palette_gray_alpha_and_adam7() {
        // 1. 16-bit RGB PNG (2x2).
        let mut raw_16 = Vec::new();
        let samples_16: [[[u16; 3]; 2]; 2] = [
            [[0xFFFF, 0x0000, 0x8080], [0x1010, 0x4040, 0xC0C0]],
            [[0x0101, 0xFEFE, 0x7F7F], [0xAAAA, 0x5555, 0x0000]],
        ];
        for row in &samples_16 {
            raw_16.push(0);
            for px in row {
                for &c in px {
                    raw_16.extend_from_slice(&c.to_be_bytes());
                }
            }
        }
        let png16 = build_png(2, 2, 16, 2, 0, None, &raw_16);
        let decoded16 = decode_png(&png16).expect("16-bit RGB PNG decodes");
        assert_eq!(decoded16.width, 2);
        assert_eq!(decoded16.height, 2);
        assert_eq!(
            decoded16.rgb,
            vec![255, 0, 128, 16, 64, 192, 1, 254, 127, 170, 85, 0]
        );

        // 2. Indexed palette PNG (4-bit, 3x2) with odd width.
        let palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let raw_pal = vec![
            0, 0x01, 0x20, // row 0: indices 0, 1, 2
            0, 0x32, 0x10, // row 1: indices 3, 2, 1
        ];
        let png_pal = build_png(3, 2, 4, 3, 0, Some(&palette), &raw_pal);
        let decoded_pal = decode_png(&png_pal).expect("4-bit indexed PNG decodes");
        assert_eq!(decoded_pal.width, 3);
        assert_eq!(decoded_pal.height, 2);
        assert_eq!(
            decoded_pal.rgb,
            vec![
                255, 0, 0, 0, 255, 0, 0, 0, 255,
                255, 255, 0, 0, 0, 255, 0, 255, 0,
            ]
        );

        // 3. Greyscale + Alpha PNG (8-bit, 2x1).
        let raw_ga = vec![0, 42, 255, 200, 128];
        let png_ga = build_png(2, 1, 8, 4, 0, None, &raw_ga);
        let decoded_ga = decode_png(&png_ga).expect("greyscale+alpha PNG decodes");
        assert_eq!(decoded_ga.rgb, vec![42, 42, 42, 200, 200, 200]);

        // 4. Adam7 interlaced 8-bit RGB PNG (5x3 odd dimensions).
        let mut expected = vec![0u8; 5 * 3 * 3];
        for y in 0..3usize {
            for x in 0..5usize {
                let p = (y * 5 + x) * 3;
                expected[p] = (x * 40 + 10) as u8;
                expected[p + 1] = (y * 70 + 20) as u8;
                expected[p + 2] = ((x + y) * 30) as u8;
            }
        }
        const ADAM7: [(usize, usize, usize, usize); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let mut raw_adam7 = Vec::new();
        for (xs, ys, xstep, ystep) in ADAM7 {
            let pw = if 5 > xs { (5 - xs).div_ceil(xstep) } else { 0 };
            let ph = if 3 > ys { (3 - ys).div_ceil(ystep) } else { 0 };
            if pw == 0 || ph == 0 {
                continue;
            }
            for py in 0..ph {
                raw_adam7.push(0);
                let y = ys + py * ystep;
                for px in 0..pw {
                    let x = xs + px * xstep;
                    let p = (y * 5 + x) * 3;
                    raw_adam7.extend_from_slice(&expected[p..p + 3]);
                }
            }
        }
        let png_adam7 = build_png(5, 3, 8, 2, 1, None, &raw_adam7);
        let decoded_adam7 = decode_png(&png_adam7).expect("Adam7 interlaced PNG decodes");
        assert_eq!(decoded_adam7.width, 5);
        assert_eq!(decoded_adam7.height, 3);
        assert_eq!(decoded_adam7.rgb, expected);
    }

    #[test]
    fn decode_bmp_rejects_overflow_and_supports_bi_bitfields() {
        // Extreme width/height overflow (2^31-1 x -2^31) must return Err, never panic/wrap.
        let mut malicious = vec![0u8; 64];
        malicious[0..2].copy_from_slice(b"BM");
        malicious[10..14].copy_from_slice(&54u32.to_le_bytes());
        malicious[14..18].copy_from_slice(&40u32.to_le_bytes());
        malicious[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
        malicious[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
        malicious[26..28].copy_from_slice(&1u16.to_le_bytes());
        malicious[28..30].copy_from_slice(&32u16.to_le_bytes());
        malicious[30..34].copy_from_slice(&0u32.to_le_bytes());
        let err = decode_bmp(&malicious).expect_err("overflow BMP dimensions must be refused");
        assert!(err.contains("overflow") || err.contains("Truncated"), "{err}");

        // Valid 32-bit BITMAPV4HEADER (108 bytes) BI_BITFIELDS BMP (2x1, top-down).
        let mut bmp = vec![0u8; 14 + 108 + 8];
        let bmp_len = bmp.len() as u32;
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&bmp_len.to_le_bytes());
        bmp[10..14].copy_from_slice(&((14 + 108) as u32).to_le_bytes());
        bmp[14..18].copy_from_slice(&108u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&(-1i32).to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&32u16.to_le_bytes());
        bmp[30..34].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
        // RGBA channel masks: R=0x000000FF, G=0x0000FF00, B=0x00FF0000
        bmp[54..58].copy_from_slice(&0x0000_00FFu32.to_le_bytes());
        bmp[58..62].copy_from_slice(&0x0000_FF00u32.to_le_bytes());
        bmp[62..66].copy_from_slice(&0x00FF_0000u32.to_le_bytes());
        // Pixel 0: R=12, G=34, B=56; Pixel 1: R=200, G=150, B=100
        let px0 = 12u32 | (34u32 << 8) | (56u32 << 16) | (255u32 << 24);
        let px1 = 200u32 | (150u32 << 8) | (100u32 << 16) | (255u32 << 24);
        bmp[122..126].copy_from_slice(&px0.to_le_bytes());
        bmp[126..130].copy_from_slice(&px1.to_le_bytes());
        let decoded = decode_bmp(&bmp).expect("v4 BI_BITFIELDS BMP decodes");
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 1);
        assert_eq!(decoded.rgb, vec![12, 34, 56, 200, 150, 100]);
    }

    #[test]
    fn loaded_from_raw_frames_preserves_exact_odd_dimensions() {
        let raw = vec![128u8; 17 * 13 * 3];
        let loaded = loaded_from_raw_frames(
            Path::new("odd_sample.m2v"),
            17,
            13,
            Some((25, 1)),
            vec![raw],
            &BudgetGuard::active(),
        )
        .expect("odd-dimension clip preserves exact dimensions");
        assert_eq!(loaded.meta.width, 17);
        assert_eq!(loaded.meta.height, 13);
        assert_eq!(loaded.frames[0].width, 17);
        assert_eq!(loaded.frames[0].height, 13);
    }

    #[test]
    fn odd_dimension_metrics_are_exact_without_padding_distortion() {
        let mut red = Vec::with_capacity(17 * 13 * 3);
        let mut green = Vec::with_capacity(17 * 13 * 3);
        for _ in 0..(17 * 13) {
            red.extend_from_slice(&[255, 0, 0]);
            green.extend_from_slice(&[0, 255, 0]);
        }
        let fa = Frame::new(17, 13, red);
        let fb = Frame::new(17, 13, green);
        let m = compare_frames(&fa, &fb, &BudgetGuard::active(), false).unwrap();
        // True MSE = (255^2 + 255^2 + 0^2) / 3 = 43350.0 exactly.
        assert!((m.mse - 43350.0).abs() < 1e-9, "expected 43350.0, got {}", m.mse);
        assert_eq!(m.max_delta, 255);
    }

    #[test]
    fn rgb_lanczos3_scaling_preserves_full_range_colors_without_yuv_loss() {
        // Pure full-range RGB colour [255, 0, 128] scaled from 17x13 -> 31x23
        // must remain bit-exact [255, 0, 128] with zero BT.601 [16..235] clipping
        // or 4:2:0 chroma subsampling blur.
        let mut src_rgb = Vec::with_capacity(17 * 13 * 3);
        for _ in 0..(17 * 13) {
            src_rgb.extend_from_slice(&[255, 0, 128]);
        }
        let src = Frame::new(17, 13, src_rgb);
        let scaled = scale_frame(&src, 31, 23, &BudgetGuard::active(), true)
            .expect("full-range RGB Lanczos-3 scaling succeeds");
        assert_eq!(scaled.width, 31);
        assert_eq!(scaled.height, 23);
        for px in scaled.rgb.chunks_exact(3) {
            assert_eq!(px, &[255, 0, 128]);
        }
    }

    #[test]
    fn r16_budget_guard_enforces_standard_and_lifts_caps_in_yolo() {
        let standard = BudgetGuard::with_ceiling(ResourceMode::Standard, 1024);
        let err = standard
            .check(2048, "PNG decode")
            .expect_err("Standard mode must refuse allocations above ceiling");
        assert!(err.contains("Standard") && err.contains("1024"), "{err}");

        let yolo = BudgetGuard::with_ceiling(ResourceMode::Yolo, 1024);
        yolo.check(16 * 1024 * 1024, "PNG decode")
            .expect("YOLO mode lifts software memory budget caps");
    }

    #[test]
    fn memory_policy_mapping_and_default_r20_accelerator_discovery() {
        assert_eq!(
            memory_policy_for(ResourceMode::Standard),
            MemoryPolicy::Standard
        );
        assert_eq!(
            memory_policy_for(ResourceMode::Performance),
            MemoryPolicy::Performance
        );
        assert_eq!(memory_policy_for(ResourceMode::Yolo), MemoryPolicy::Yolo);

        // Under a clean data dir, default accelerator policy is "auto" so
        // R20 accelerator discovery must NOT be hardcoded to false.
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("ab-compare-r20-topo");
        let topo = active_topology();
        assert!(
            topo.accelerators_enabled,
            "active_topology must enable accelerator discovery by default under R20"
        );
    }

    #[test]
    fn multicore_row_still_metrics_and_render_match_single_core_exactly() {
        let (w, h) = (96usize, 72usize);
        let mut rgb_a = vec![0u8; w * h * 3];
        let mut rgb_b = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                rgb_a[p] = ((x * 3 + y * 5) & 0x7F) as u8;
                rgb_a[p + 1] = ((y * 7 + x) & 0x7F) as u8;
                rgb_a[p + 2] = ((x ^ (y * 2)) & 0x7F) as u8;
                rgb_b[p] = rgb_a[p] + ((x % 19) as u8);
                rgb_b[p + 1] = rgb_a[p + 1] + ((y % 11) as u8);
                rgb_b[p + 2] = rgb_a[p + 2];
            }
        }
        let fa = Frame::new(w, h, rgb_a);
        let fb = Frame::new(w, h, rgb_b);
        let budget = BudgetGuard::active();

        let seq_m = compare_frames(&fa, &fb, &budget, false).unwrap();
        let par_m = compare_frames(&fa, &fb, &budget, true).unwrap();
        assert_eq!(seq_m.max_delta, par_m.max_delta);
        assert_eq!(seq_m.mse.to_bits(), par_m.mse.to_bits());
        assert_eq!(seq_m.mae.to_bits(), par_m.mae.to_bits());
        assert_eq!(seq_m.ssim.to_bits(), par_m.ssim.to_bits());

        for mode in MODES {
            let seq_f = render_comparison(mode, &fa, &fb, 0.37, 2.5, &budget, false).unwrap();
            let par_f = render_comparison(mode, &fa, &fb, 0.37, 2.5, &budget, true).unwrap();
            assert_eq!(seq_f.width, par_f.width);
            assert_eq!(seq_f.height, par_f.height);
            assert_eq!(seq_f.rgb, par_f.rgb, "mode {mode} diverged under row parallelism");
        }

        let seq_scaled = scale_frame(&fb, 73, 55, &budget, false).unwrap();
        let par_scaled = scale_frame(&fb, 73, 55, &budget, true).unwrap();
        assert_eq!(seq_scaled.rgb, par_scaled.rgb);
    }

    #[test]
    fn parallel_frame_evaluation_is_deterministic_across_frames() {
        let mut frames_a = Vec::new();
        let mut frames_b = Vec::new();
        for f in 0..8usize {
            let mut rgb_a = vec![0u8; 32 * 32 * 3];
            let mut rgb_b = vec![0u8; 32 * 32 * 3];
            for p in 0..32 * 32 {
                let base = ((p + f * 17) & 0x7F) as u8;
                rgb_a[p * 3] = base;
                rgb_a[p * 3 + 1] = base.wrapping_add(10);
                rgb_a[p * 3 + 2] = base.wrapping_add(20);
                rgb_b[p * 3] = base + (f as u8 + 1) * 4;
                rgb_b[p * 3 + 1] = base.wrapping_add(10);
                rgb_b[p * 3 + 2] = base.wrapping_add(20);
            }
            frames_a.push(Frame::new(32, 32, rgb_a));
            frames_b.push(Frame::new(32, 32, rgb_b));
        }

        let topology = active_topology();
        let budget = BudgetGuard::from_topology(&topology);
        let indices: Vec<usize> = (0..frames_a.len()).collect();
        let (parallel, _) = parallel_map(&topology, "ab_compare_frames", &indices, |&i| {
            (
                compare_frames(&frames_a[i], &frames_b[i], &budget, false).unwrap(),
                render_comparison("heatmap", &frames_a[i], &frames_b[i], 0.5, 3.0, &budget, false)
                    .unwrap(),
            )
        });
        for (i, (par_m, par_f)) in parallel.iter().enumerate() {
            let seq_m = compare_frames(&frames_a[i], &frames_b[i], &budget, false).unwrap();
            let seq_f =
                render_comparison("heatmap", &frames_a[i], &frames_b[i], 0.5, 3.0, &budget, false)
                    .unwrap();
            assert_eq!(par_m.max_delta, seq_m.max_delta);
            assert_eq!(par_m.mse.to_bits(), seq_m.mse.to_bits());
            assert_eq!(par_m.ssim.to_bits(), seq_m.ssim.to_bits());
            assert_eq!(par_f.rgb, seq_f.rgb);
        }
    }

    #[test]
    fn ssim_render_bgra_stage_still_and_load_input_enforce_r16_budget_guard() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-compare-r16-guards");

        // 1. SSIM exact 6-plane peak enforcement (32x32 -> 6 * 32 * 32 * 8 = 49,152 B).
        let (w, h) = (32usize, 32usize);
        let mut rgb_a = vec![0u8; w * h * 3];
        let mut rgb_b = vec![0u8; w * h * 3];
        for i in 0..w * h {
            rgb_a[i * 3] = (i % 200) as u8;
            rgb_a[i * 3 + 1] = ((i * 3) % 200) as u8;
            rgb_a[i * 3 + 2] = ((i * 7) % 200) as u8;
            rgb_b[i * 3] = rgb_a[i * 3].saturating_add(15);
            rgb_b[i * 3 + 1] = rgb_a[i * 3 + 1];
            rgb_b[i * 3 + 2] = rgb_a[i * 3 + 2];
        }
        let fa = Frame::new(w, h, rgb_a);
        let fb = Frame::new(w, h, rgb_b);

        let exact_ssim_bytes = ssim_working_bytes(w, h).unwrap();
        assert_eq!(exact_ssim_bytes, 6 * (w * h * 8) as u64);

        let tight_ssim = BudgetGuard::with_ceiling(ResourceMode::Standard, exact_ssim_bytes - 1);
        let err = ssim(&fa, &fb, &tight_ssim, false)
            .expect_err("SSIM must refuse when ceiling is 1 byte below exact 6-plane peak");
        assert!(err.contains("memory budget ceiling"), "{err}");

        let exact_budget = BudgetGuard::with_ceiling(ResourceMode::Standard, exact_ssim_bytes);
        let score_seq = ssim(&fa, &fb, &exact_budget, false)
            .expect("SSIM must succeed at exact 6-plane peak (scalar)");
        let score_par = ssim(&fa, &fb, &exact_budget, true)
            .expect("SSIM must succeed at exact 6-plane peak (parallel)");
        assert_eq!(score_seq.to_bits(), score_par.to_bits());
        assert!(score_seq > 0.0 && score_seq < 1.0);

        // 2. render_comparison enforces BudgetGuard across all 5 modes.
        for mode in MODES {
            let expected_out = if mode == "side_by_side" {
                (w * 2 * h * 3) as u64
            } else {
                (w * h * 3) as u64
            };
            let too_small = BudgetGuard::with_ceiling(ResourceMode::Standard, expected_out - 1);
            let err = render_comparison(mode, &fa, &fb, 0.5, 2.0, &too_small, false)
                .expect_err("render_comparison must enforce R16 ceiling");
            assert!(err.contains("memory budget ceiling"), "{mode}: {err}");

            let exact = BudgetGuard::with_ceiling(ResourceMode::Standard, expected_out);
            let rendered = render_comparison(mode, &fa, &fb, 0.5, 2.0, &exact, false)
                .expect("render_comparison must succeed at exact output size");
            assert_eq!(rendered.rgb.len() as u64, expected_out);
        }

        // 3. frame_to_even_bgra enforces BudgetGuard.
        let bgra_bytes = (w * h * 4) as u64;
        let bgra_too_small = BudgetGuard::with_ceiling(ResourceMode::Standard, bgra_bytes - 1);
        let err = frame_to_even_bgra(&fa, w, h, &bgra_too_small)
            .expect_err("frame_to_even_bgra must enforce R16 ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");
        let bgra_ok = frame_to_even_bgra(
            &fa,
            w,
            h,
            &BudgetGuard::with_ceiling(ResourceMode::Standard, bgra_bytes),
        )
        .expect("frame_to_even_bgra must succeed at exact BGRA size");
        assert_eq!(bgra_ok.len() as u64, bgra_bytes);

        // 4. stage_still enforces BudgetGuard for both PNG and BMP and round-trips bit-exact
        //    (including multi-block >65535 B PNGs).
        for (ext, format) in [("png", OutputFormat::Png), ("bmp", OutputFormat::Bmp)] {
            let encoded_bytes = still_encode_bytes(&format, w, h).unwrap();
            let exact_stage = fa.rgb.len() as u64 + encoded_bytes;
            let out_path = dir.path.join(format!("stage_test.{ext}"));
            let too_small = BudgetGuard::with_ceiling(ResourceMode::Standard, exact_stage - 1);
            let err = stage_still(&out_path, &format, &fa, &too_small)
                .err()
                .expect("stage_still must enforce R16 ceiling");
            assert!(err.contains("memory budget ceiling"), "{ext}: {err}");

            let guard = stage_still(
                &out_path,
                &format,
                &fa,
                &BudgetGuard::with_ceiling(ResourceMode::Standard, exact_stage),
            )
            .expect("stage_still must succeed at exact frame+encoded ceiling");
            let staged_bytes = std::fs::read(guard.path()).unwrap();
            assert_eq!(staged_bytes.len() as u64, encoded_bytes);
            let decoded = match format {
                OutputFormat::Png => decode_png(&staged_bytes).unwrap(),
                OutputFormat::Bmp => decode_bmp(&staged_bytes).unwrap(),
                OutputFormat::Video(_) => unreachable!(),
            };
            assert_eq!(decoded.rgb, fa.rgb);
        }

        // Verify multi-block (>65535 B) encode_png_with_budget round-trips bit-exact.
        let (mw, mh) = (256usize, 256usize);
        let mut big_rgb = vec![0u8; mw * mh * 3];
        for (i, byte) in big_rgb.iter_mut().enumerate() {
            *byte = ((i * 13 + 7) & 0xFF) as u8;
        }
        let big_png = encode_png_with_budget(mw, mh, &big_rgb, &BudgetGuard::active())
            .expect("multi-block PNG encodes");
        assert!(big_png.len() > 65_535);
        let big_dec = decode_png(&big_png).expect("multi-block PNG decodes");
        assert_eq!(big_dec.width, mw);
        assert_eq!(big_dec.height, mh);
        assert_eq!(big_dec.rgb, big_rgb);

        // 5. load_input enforces meta.len() before reading AND accounts for cumulative
        //    first + second residency via reserved_bytes.
        let png_path = dir.path.join("input_32.png");
        let png_bytes = encode_png_with_budget(w, h, &fa.rgb, &BudgetGuard::active()).unwrap();
        std::fs::write(&png_path, &png_bytes).unwrap();

        let tiny_file_budget =
            BudgetGuard::with_ceiling(ResourceMode::Standard, (png_bytes.len() - 1) as u64);
        let err = load_input(&png_path, &tiny_file_budget)
            .err()
            .expect("load_input must refuse before reading when file size exceeds ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");

        // Single PNG decode fits in 4 * rgb_len + file_len, but reserving first input pushes
        // combined residency over a tight ceiling.
        let single_peak = png_bytes.len() as u64 + (h * (w * 3 + 1)) as u64 + (w * h * 3) as u64 * 2;
        let combined_ceiling = single_peak + 1024;
        let base_budget = BudgetGuard::with_ceiling(ResourceMode::Standard, combined_ceiling);
        let loaded_first = load_input(&png_path, &base_budget)
            .expect("first input fits within ceiling");
        let first_bytes = loaded_first.frames[0].rgb.len() as u64;
        let budget_with_first = base_budget
            .with_reserved(first_bytes, "first comparison input")
            .unwrap();
        let err = load_input(&png_path, &budget_with_first)
            .err()
            .expect("second input must be refused when first + second decode exceeds ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");
    }

    #[test]
    fn r16_yolo_lifts_max_stream_batch_frames_and_high_core_scales_with_workers() {
        let mut high_core = active_topology();
        high_core.cpu_cores = 64;
        high_core.default_workers = 64;

        // YOLO mode lifts MAX_STREAM_BATCH_FRAMES (32) completely and ignores tight ceiling.
        let yolo_budget = BudgetGuard::with_ceiling(ResourceMode::Yolo, 1024);
        let yolo_batch = choose_stream_batch_size(&high_core, &yolo_budget, 128, 1_000_000, 500_000)
            .expect("YOLO mode lifts all software memory and batch caps");
        assert_eq!(yolo_batch, 128);
        assert!(yolo_batch > MAX_STREAM_BATCH_FRAMES);

        // Standard mode on a 64-core host scales batch size up to worker count (64 > 32)
        // when RAM headroom permits.
        let generous_std = BudgetGuard::with_ceiling(ResourceMode::Standard, 16 * 1024 * 1024 * 1024);
        let std_high_core =
            choose_stream_batch_size(&high_core, &generous_std, 128, 10_000_000, 1_000_000)
                .expect("Standard mode scales batch to high-core worker count");
        assert_eq!(std_high_core, 64);

        // Standard mode still clamps batch size strictly when RAM headroom is tight.
        let tight_std = BudgetGuard::with_ceiling(ResourceMode::Standard, 22_000_000);
        let std_clamped =
            choose_stream_batch_size(&high_core, &tight_std, 128, 10_000_000, 1_000_000)
                .expect("Standard mode clamps batch to available RAM headroom");
        assert_eq!(std_clamped, 12);

        // Smaller hosts (8 cores) keep bounded streaming batches (workers * 2 = 16).
        let mut small_host = high_core;
        small_host.cpu_cores = 8;
        small_host.default_workers = 8;
        let std_small =
            choose_stream_batch_size(&small_host, &generous_std, 128, 10_000_000, 1_000_000)
                .expect("Standard mode bounds batch for smaller hosts");
        assert_eq!(std_small, 16);
    }

    #[test]
    fn inflate_zlib_and_decode_png_reject_fdict_preset_dictionary() {
        // Construct a valid RFC 1950 header with FDICT=1 (CMF=0x78, FLG=0xBB:
        // (0x78 * 256 + 0xBB) = 30907, 30907 % 31 == 0, FLG & 0x20 == 0x20),
        // followed by a 4-byte DICTID and a valid stored deflate block + Adler-32.
        let raw_scanlines = [0u8, 10, 20, 30]; // 1x1 RGB PNG scanline
        let mut fdict_zlib = vec![0x78, 0xBB, 0x01, 0x02, 0x03, 0x04];
        fdict_zlib.push(1); // final stored block
        let len = raw_scanlines.len() as u16;
        fdict_zlib.extend_from_slice(&len.to_le_bytes());
        fdict_zlib.extend_from_slice(&(!len).to_le_bytes());
        fdict_zlib.extend_from_slice(&raw_scanlines);
        fdict_zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

        let err = inflate_zlib(&fdict_zlib, raw_scanlines.len())
            .expect_err("ISO/IEC 15948 forbids PNG zlib preset dictionaries (FDICT=1)");
        assert!(
            err.contains("FDICT") || err.contains("preset dictionary"),
            "{err}"
        );

        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_png_chunk(&mut png, b"IHDR", &ihdr);
        push_png_chunk(&mut png, b"IDAT", &fdict_zlib);
        push_png_chunk(&mut png, b"IEND", &[]);

        let err = decode_png(&png)
            .expect_err("decode_png must reject valid-CRC PNG carrying FDICT=1 zlib stream");
        assert!(
            err.contains("FDICT") || err.contains("preset dictionary"),
            "{err}"
        );
    }
}
