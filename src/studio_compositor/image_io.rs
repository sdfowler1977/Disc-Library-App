//! Pure-Rust PNG (1/2/4/8/16-bit, Adam7, tRNS) and BMP (24/32-bit BI_RGB)
//! decoders producing normalized linear-range `f32` RGBA pixels for the studio
//! compositor without external decoder dependencies or 8-bit truncation.
//!
//! Streaming readers reserve source, intermediate, and output working-set
//! memory in the shared `WorkingSet` ledger before allocating, honor the
//! configured image budget while keeping YOLO uncapped, and check cancellation
//! throughout reads, inflation, and scanline decoding.

use std::fs::File;
use std::io::{Cursor, ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use crate::memory_budget::WorkingSet;
use crate::studio_compositor::surface::ReservedBuffer;
use crate::studio_compositor::R;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const STREAM_CHUNK_BYTES: usize = 16 * 1024;
const STACK_BUF_BYTES: usize = 8 * 1024;

const PNG_LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const PNG_LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const PNG_DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const PNG_DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut index = 0usize;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if (value & 1) != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
};

struct Crc32(u32);

impl Crc32 {
    fn new() -> Self {
        Self(0xFFFF_FFFF)
    }

    fn update(&mut self, data: &[u8]) {
        let mut crc = self.0;
        for &byte in data {
            crc = CRC32_TABLE[((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
        }
        self.0 = crc;
    }

    fn finish(self) -> u32 {
        self.0 ^ 0xFFFF_FFFF
    }
}

#[cfg(test)]
fn crc32_chunk(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = Crc32::new();
    crc.update(kind);
    crc.update(data);
    crc.finish()
}

fn image_budget_bytes(user_limit: Option<usize>) -> usize {
    let policy = crate::memory_budget::shared_policy();
    let ceiling = usize::try_from(policy.system_ceiling()).unwrap_or(usize::MAX);
    if policy.mode.is_yolo() {
        ceiling
    } else {
        user_limit.map_or(ceiling, |limit| ceiling.min(limit))
    }
}

fn validate_rgba_f32_budget(width: u32, height: u32, budget: usize) -> R<usize> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "Source image dimensions overflow".to_owned())?;
    let bytes = pixels
        .checked_mul(std::mem::size_of::<[f32; 4]>())
        .ok_or_else(|| "Source image buffer size overflows".to_owned())?;
    if bytes > budget {
        return Err(format!(
            "Source image {width}x{height} requires {bytes} bytes, exceeding budget {budget}"
        ));
    }
    Ok(bytes)
}

/// Tracks the aggregate live working set of a single image decode against both
/// the per-image budget (uncapped in YOLO mode) and the process-wide
/// `WorkingSet` ledger before any heap buffer is allocated.
struct DecodeBudget {
    budget: usize,
    live_bytes: usize,
}

impl DecodeBudget {
    fn new(user_limit: Option<usize>) -> Self {
        Self {
            budget: image_budget_bytes(user_limit),
            live_bytes: 0,
        }
    }

    fn budget(&self) -> usize {
        self.budget
    }

    fn preflight(&self, additional: usize, label: &str) -> R<()> {
        let total = self
            .live_bytes
            .checked_add(additional)
            .ok_or_else(|| format!("{label} size overflows"))?;
        if total > self.budget {
            return Err(format!(
                "{label} requires {total} bytes, exceeding budget {}",
                self.budget
            ));
        }
        let probe = WorkingSet::reserve(additional)?;
        drop(probe);
        Ok(())
    }

    fn reserve(&mut self, bytes: usize, label: &str) -> R<WorkingSet> {
        let next = self
            .live_bytes
            .checked_add(bytes)
            .ok_or_else(|| format!("{label} size overflows"))?;
        if next > self.budget {
            return Err(format!(
                "{label} requires {next} bytes, exceeding budget {}",
                self.budget
            ));
        }
        let mem = WorkingSet::reserve(bytes)?;
        self.live_bytes = next;
        Ok(mem)
    }

    fn grow(&mut self, memory: &mut WorkingSet, additional: usize, label: &str) -> R<()> {
        if additional == 0 {
            return Ok(());
        }
        let next = self
            .live_bytes
            .checked_add(additional)
            .ok_or_else(|| format!("{label} size overflows"))?;
        if next > self.budget {
            return Err(format!(
                "{label} requires {next} bytes, exceeding budget {}",
                self.budget
            ));
        }
        memory.grow(additional)?;
        self.live_bytes = next;
        Ok(())
    }

    fn shrink_to(&mut self, memory: &mut WorkingSet, target: usize) {
        let before = usize::try_from(memory.bytes()).unwrap_or(self.live_bytes);
        memory.shrink_to(target);
        let after = usize::try_from(memory.bytes()).unwrap_or(0);
        self.live_bytes = self.live_bytes.saturating_sub(before.saturating_sub(after));
    }

    fn release(&mut self, memory: WorkingSet) {
        let bytes = usize::try_from(memory.bytes()).unwrap_or(self.live_bytes);
        self.live_bytes = self.live_bytes.saturating_sub(bytes);
        drop(memory);
    }
}

/// Reserve `WorkingSet` and per-decode budget for `out` before growing it,
/// always accounting for the vector's actual allocated `capacity()`.
fn ensure_vec_capacity(
    out: &mut Vec<u8>,
    memory: &mut WorkingSet,
    budget: &mut DecodeBudget,
    needed_total: usize,
    allow_geometric: bool,
    label: &str,
) -> R<()> {
    let current_cap = out.capacity();
    let reserved = usize::try_from(memory.bytes()).unwrap_or(usize::MAX);
    debug_assert!(reserved >= current_cap);
    if needed_total <= current_cap {
        return Ok(());
    }
    let min_additional = needed_total.saturating_sub(reserved);
    let remaining_budget = budget.budget().saturating_sub(budget.live_bytes);
    if min_additional > remaining_budget {
        return Err(format!(
            "{label} requires {} bytes, exceeding budget {}",
            budget.live_bytes.saturating_add(min_additional),
            budget.budget()
        ));
    }
    let target_cap = if allow_geometric && current_cap > 0 {
        let geometric = current_cap
            .saturating_mul(2)
            .max(current_cap.saturating_add(4096));
        let max_budget_cap = reserved.saturating_add(remaining_budget);
        needed_total.max(geometric.min(max_budget_cap))
    } else {
        needed_total
    };
    let desired_additional = target_cap.saturating_sub(reserved);
    if desired_additional > 0 {
        if let Err(err) = budget.grow(memory, desired_additional, label) {
            if desired_additional > min_additional {
                budget.grow(memory, min_additional, label)?;
            } else {
                return Err(err);
            }
        }
    }
    let reserved_after = usize::try_from(memory.bytes()).unwrap_or(usize::MAX);
    let reserve_from_len = reserved_after.saturating_sub(out.len());
    if let Err(e) = out.try_reserve_exact(reserve_from_len) {
        budget.shrink_to(memory, out.capacity());
        return Err(format!("Cannot allocate {label}: {e}"));
    }
    let actual_cap = out.capacity();
    if actual_cap > reserved_after {
        if let Err(err) = budget.grow(memory, actual_cap - reserved_after, label) {
            out.shrink_to_fit();
            budget.shrink_to(memory, out.capacity());
            return Err(err);
        }
    }
    Ok(())
}

/// Reserve budget and allocate an exact-capacity vector, reconciling actual
/// allocated capacity if the allocator rounds up.
fn reserve_exact_vec<T>(
    len: usize,
    budget: &mut DecodeBudget,
    label: &str,
) -> R<(Vec<T>, WorkingSet)> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| format!("{label} size overflows"))?;
    let mut memory = budget.reserve(bytes, label)?;
    let mut vec = Vec::new();
    if let Err(e) = vec.try_reserve_exact(len) {
        budget.release(memory);
        return Err(format!("Cannot allocate {label}: {e}"));
    }
    let actual_bytes = vec
        .capacity()
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| format!("{label} size overflows"))?;
    let reserved = usize::try_from(memory.bytes()).unwrap_or(usize::MAX);
    if actual_bytes > reserved {
        if let Err(err) = budget.grow(&mut memory, actual_bytes - reserved, label) {
            drop(vec);
            budget.release(memory);
            return Err(err);
        }
    }
    Ok((vec, memory))
}

/// Stack-buffered reader that performs zero heap allocation while tracking
/// consumed bytes and checking cancellation on every refill.
struct StackReader<'a, Rdr: ?Sized> {
    inner: &'a mut Rdr,
    buf: [u8; STACK_BUF_BYTES],
    pos: usize,
    len: usize,
    bytes_read: u64,
}

enum StreamError {
    Cancel(String),
    UnexpectedEof,
    Io(std::io::Error),
}

impl<'a, Rdr: Read + ?Sized> StackReader<'a, Rdr> {
    fn new(inner: &'a mut Rdr) -> Self {
        Self {
            inner,
            buf: [0u8; STACK_BUF_BYTES],
            pos: 0,
            len: 0,
            bytes_read: 0,
        }
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn refill(&mut self, check_cancel: &mut dyn FnMut() -> R<()>) -> Result<usize, StreamError> {
        loop {
            check_cancel().map_err(StreamError::Cancel)?;
            match self.inner.read(&mut self.buf) {
                Ok(n) => {
                    self.pos = 0;
                    self.len = n;
                    return Ok(n);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(StreamError::Io(e)),
            }
        }
    }

    /// Read at most `dst.len()` bytes, returning `0` only on clean EOF.
    fn read_some(
        &mut self,
        dst: &mut [u8],
        check_cancel: &mut dyn FnMut() -> R<()>,
    ) -> Result<usize, StreamError> {
        check_cancel().map_err(StreamError::Cancel)?;
        if dst.is_empty() {
            return Ok(0);
        }
        if self.pos == self.len {
            let n = self.refill(check_cancel)?;
            if n == 0 {
                return Ok(0);
            }
        }
        let avail = self.len - self.pos;
        let take = avail.min(dst.len());
        dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
        self.pos += take;
        self.bytes_read = self.bytes_read.saturating_add(take as u64);
        Ok(take)
    }

    /// Read exactly `dst.len()` bytes with periodic cancellation checks.
    fn read_exact(
        &mut self,
        dst: &mut [u8],
        check_cancel: &mut dyn FnMut() -> R<()>,
    ) -> Result<(), StreamError> {
        let mut filled = 0usize;
        while filled < dst.len() {
            let step = (dst.len() - filled).min(STREAM_CHUNK_BYTES);
            let n = self.read_some(&mut dst[filled..filled + step], check_cancel)?;
            if n == 0 {
                return Err(StreamError::UnexpectedEof);
            }
            filled += n;
        }
        Ok(())
    }

    /// Read exactly `dst.len()` bytes, or return `Ok(false)` if EOF occurred
    /// before reading a single byte.
    fn read_exact_or_eof(
        &mut self,
        dst: &mut [u8],
        check_cancel: &mut dyn FnMut() -> R<()>,
    ) -> Result<bool, StreamError> {
        if dst.is_empty() {
            return Ok(true);
        }
        let first = self.read_some(dst, check_cancel)?;
        if first == 0 {
            return Ok(false);
        }
        if first < dst.len() {
            self.read_exact(&mut dst[first..], check_cancel)?;
        }
        Ok(true)
    }
}

fn map_png_stream_err(err: StreamError, truncated: &str) -> String {
    match err {
        StreamError::Cancel(msg) => msg,
        StreamError::UnexpectedEof => truncated.to_owned(),
        StreamError::Io(e) => format!("Cannot read PNG source: {e}"),
    }
}

fn be_u32(bytes: &[u8]) -> R<u32> {
    if bytes.len() < 4 {
        return Err("Source PNG is truncated".to_owned());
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
                .ok_or_else(|| "Source PNG stream ended inside a code".to_owned())?;
            value |= u32::from((byte_value >> ((self.bit + position) % 8)) & 1) << position;
        }
        self.bit += count;
        Ok(value)
    }

    fn align(&mut self) {
        self.bit = (self.bit + 7) / 8 * 8;
    }
}

fn adler32_cancellable(bytes: &[u8], check_cancel: &mut dyn FnMut() -> R<()>) -> R<u32> {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in bytes.chunks(65_536) {
        check_cancel()?;
        for &byte in chunk {
            s1 = (s1 + u32::from(byte)) % MOD;
            s2 = (s2 + s1) % MOD;
        }
    }
    Ok((s2 << 16) | s1)
}

#[cfg(test)]
fn adler32(bytes: &[u8]) -> u32 {
    adler32_cancellable(bytes, &mut || Ok(())).expect("uncancellable adler32 succeeds")
}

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
            return Err("Source PNG Huffman code length is out of range".to_owned());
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
            return Err("Source PNG Huffman table is oversubscribed".to_owned());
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
            .ok_or_else(|| "Source PNG Huffman table overflows".to_owned())?;
    }
    let mut symbols = Vec::new();
    symbols
        .try_reserve_exact(usize::from(total))
        .map_err(|e| format!("Cannot allocate PNG Huffman table: {e}"))?;
    symbols.resize(usize::from(total), 0u16);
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

fn huffman_decode(reader: &mut BitReader, code: &HuffmanCode) -> R<u16> {
    let mut value = 0u32;
    for length in 1..=15usize {
        value = (value << 1) | reader.bits(1)?;
        let span = u32::from(code.counts[length]);
        if span > 0 && value >= code.bases[length] && value - code.bases[length] < span {
            let index =
                usize::from(code.offsets[length]) + (value - code.bases[length]) as usize;
            return Ok(*code
                .symbols
                .get(index)
                .ok_or_else(|| "Source PNG Huffman table is truncated".to_owned())?);
        }
    }
    Err("Source PNG contains an invalid Huffman code".to_owned())
}

fn read_dynamic_trees(
    reader: &mut BitReader,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(HuffmanCode, HuffmanCode)> {
    check_cancel()?;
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
    let mut lengths = [0u8; 288 + 32];
    let total_lengths = hlit + hdist;
    if total_lengths > lengths.len() {
        return Err("Source PNG code length table is too long".to_owned());
    }
    let mut pos = 0usize;
    while pos < total_lengths {
        let symbol = huffman_decode(reader, &cl_code)?;
        match symbol {
            0..=15 => {
                lengths[pos] = symbol as u8;
                pos += 1;
            }
            16 => {
                if pos == 0 {
                    return Err("Source PNG repeats a code length before one exists".to_owned());
                }
                let previous = lengths[pos - 1];
                let repeat = 3 + reader.bits(2)? as usize;
                for _ in 0..repeat {
                    if pos >= total_lengths {
                        return Err("Source PNG code length table is too long".to_owned());
                    }
                    lengths[pos] = previous;
                    pos += 1;
                }
            }
            17 => {
                let repeat = 3 + reader.bits(3)? as usize;
                for _ in 0..repeat {
                    if pos >= total_lengths {
                        return Err("Source PNG code length table is too long".to_owned());
                    }
                    lengths[pos] = 0;
                    pos += 1;
                }
            }
            18 => {
                let repeat = 11 + reader.bits(7)? as usize;
                for _ in 0..repeat {
                    if pos >= total_lengths {
                        return Err("Source PNG code length table is too long".to_owned());
                    }
                    lengths[pos] = 0;
                    pos += 1;
                }
            }
            _ => return Err("Source PNG contains an unknown code-length symbol".to_owned()),
        }
    }
    Ok((
        huffman_build(&lengths[..hlit])?,
        huffman_build(&lengths[hlit..total_lengths])?,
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

#[inline]
fn ensure_inflate_capacity(
    out: &mut Vec<u8>,
    memory: &mut WorkingSet,
    budget: &mut DecodeBudget,
    needed_total: usize,
) -> R<()> {
    if needed_total <= out.capacity() {
        return Ok(());
    }
    ensure_vec_capacity(
        out,
        memory,
        budget,
        needed_total,
        true,
        "Source PNG inflated data",
    )
}

fn inflate(
    data: &[u8],
    expected_raw: usize,
    budget: &mut DecodeBudget,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(Vec<u8>, WorkingSet)> {
    check_cancel()?;
    if data.len() < 6 {
        return Err("Source PNG zlib stream is truncated".to_owned());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err("Source PNG zlib compression method is unsupported".to_owned());
    }
    if (cmf >> 4) > 7 {
        return Err("Source PNG zlib window size is unsupported".to_owned());
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("Source PNG zlib header check failed".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("Source PNG zlib preset dictionary is unsupported".to_owned());
    }
    let mut raw_memory = WorkingSet::empty();
    let mut out = Vec::new();
    if let Err(err) = ensure_vec_capacity(
        &mut out,
        &mut raw_memory,
        budget,
        expected_raw,
        false,
        "Source PNG inflated data",
    ) {
        drop(out);
        budget.release(raw_memory);
        return Err(err);
    }

    let deflate = &data[2..];
    let mut reader = BitReader::new(deflate);
    let mut ops = 0u32;
    let result = (|| -> R<()> {
        loop {
            check_cancel()?;
            let final_block = reader.bits(1)? == 1;
            let kind = reader.bits(2)?;
            match kind {
                0 => {
                    reader.align();
                    let byte_offset = reader.bit / 8;
                    if byte_offset + 4 > deflate.len() {
                        return Err("Source PNG stored block is truncated".to_owned());
                    }
                    let length =
                        u16::from_le_bytes([deflate[byte_offset], deflate[byte_offset + 1]]);
                    let complement =
                        u16::from_le_bytes([deflate[byte_offset + 2], deflate[byte_offset + 3]]);
                    if length != !complement {
                        return Err("Source PNG stored block is corrupt".to_owned());
                    }
                    let block_start = byte_offset + 4;
                    let block_end = block_start + usize::from(length);
                    if block_end > deflate.len() {
                        return Err("Source PNG stored block is truncated".to_owned());
                    }
                    let target_len = out
                        .len()
                        .checked_add(usize::from(length))
                        .ok_or_else(|| "Source PNG inflated size overflows".to_owned())?;
                    ensure_inflate_capacity(&mut out, &mut raw_memory, budget, target_len)?;
                    for chunk in deflate[block_start..block_end].chunks(STREAM_CHUNK_BYTES) {
                        check_cancel()?;
                        out.extend_from_slice(chunk);
                    }
                    reader.bit = block_end * 8;
                }
                1 | 2 => {
                    let (literal, distance) = if kind == 1 {
                        (fixed_literal_code(), fixed_distance_code())
                    } else {
                        read_dynamic_trees(&mut reader, check_cancel)?
                    };
                    loop {
                        ops = ops.wrapping_add(1);
                        if (ops & 0x0FFF) == 0 {
                            check_cancel()?;
                        }
                        let symbol = huffman_decode(&mut reader, &literal)?;
                        match symbol {
                            0..=255 => {
                                let target_len = out
                                    .len()
                                    .checked_add(1)
                                    .ok_or_else(|| "Source PNG inflated size overflows".to_owned())?;
                                ensure_inflate_capacity(
                                    &mut out,
                                    &mut raw_memory,
                                    budget,
                                    target_len,
                                )?;
                                out.push(symbol as u8);
                            }
                            256 => break,
                            length_symbol => {
                                let index = usize::from(length_symbol)
                                    .checked_sub(257)
                                    .ok_or_else(|| {
                                        "Source PNG carries an unknown length code".to_owned()
                                    })?;
                                if index >= PNG_LENGTH_EXTRA.len() {
                                    return Err(
                                        "Source PNG carries an unknown length code".to_owned()
                                    );
                                }
                                let length = u32::from(PNG_LENGTH_BASE[index])
                                    + reader.bits(usize::from(PNG_LENGTH_EXTRA[index]))?;
                                let distance_symbol = huffman_decode(&mut reader, &distance)?;
                                let distance_index = usize::from(distance_symbol);
                                if distance_index >= PNG_DISTANCE_EXTRA.len() {
                                    return Err(
                                        "Source PNG carries an unknown distance code".to_owned()
                                    );
                                }
                                let distance = u32::from(PNG_DISTANCE_BASE[distance_index])
                                    + reader.bits(usize::from(PNG_DISTANCE_EXTRA[distance_index]))?;
                                if distance == 0 || distance as usize > out.len() {
                                    return Err(
                                        "Source PNG distance reaches before the picture".to_owned()
                                    );
                                }
                                let target_len = out
                                    .len()
                                    .checked_add(length as usize)
                                    .ok_or_else(|| "Source PNG inflated size overflows".to_owned())?;
                                ensure_inflate_capacity(
                                    &mut out,
                                    &mut raw_memory,
                                    budget,
                                    target_len,
                                )?;
                                let start = out.len() - distance as usize;
                                for offset in 0..length as usize {
                                    let byte = out[start + offset];
                                    out.push(byte);
                                }
                            }
                        }
                    }
                }
                _ => return Err("Source PNG carries an unknown block type".to_owned()),
            }
            if final_block {
                break;
            }
        }
        reader.align();
        let trailer = reader.bit / 8;
        if trailer + 4 > deflate.len() {
            return Err("Source PNG zlib checksum is truncated".to_owned());
        }
        let expected_adler = u32::from_be_bytes([
            deflate[trailer],
            deflate[trailer + 1],
            deflate[trailer + 2],
            deflate[trailer + 3],
        ]);
        if adler32_cancellable(&out, check_cancel)? != expected_adler {
            return Err("Source PNG zlib checksum does not match".to_owned());
        }
        Ok(())
    })();

    if let Err(err) = result {
        drop(out);
        budget.release(raw_memory);
        return Err(err);
    }
    Ok((out, raw_memory))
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

fn defilter(
    kind: u8,
    current: &mut [u8],
    previous: &[u8],
    bpp: usize,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<()> {
    let stride = current.len();
    match kind {
        0 => {}
        1 => {
            for x in bpp..stride {
                if (x & 0xFFFF) == 0 {
                    check_cancel()?;
                }
                current[x] = current[x].wrapping_add(current[x - bpp]);
            }
        }
        2 => {
            for x in 0..stride {
                if x != 0 && (x & 0xFFFF) == 0 {
                    check_cancel()?;
                }
                current[x] = current[x].wrapping_add(previous[x]);
            }
        }
        3 => {
            for x in 0..stride {
                if x != 0 && (x & 0xFFFF) == 0 {
                    check_cancel()?;
                }
                let left = if x >= bpp { u32::from(current[x - bpp]) } else { 0 };
                let up = u32::from(previous[x]);
                current[x] = current[x].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for x in 0..stride {
                if x != 0 && (x & 0xFFFF) == 0 {
                    check_cancel()?;
                }
                let left = if x >= bpp { u32::from(current[x - bpp]) } else { 0 };
                let up = u32::from(previous[x]);
                let up_left = if x >= bpp { u32::from(previous[x - bpp]) } else { 0 };
                current[x] = current[x].wrapping_add(paeth_predictor(left, up, up_left) as u8);
            }
        }
        _ => return Err(format!("Source PNG row filter {kind} is unsupported")),
    }
    Ok(())
}

const ADAM7: [(u32, u32, u32, u32); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

fn png_expected_layout(
    width: u32,
    height: u32,
    channels: u8,
    depth: u8,
    interlace: u8,
) -> R<(usize, usize)> {
    let bits_per_pixel = usize::from(channels) * usize::from(depth);
    let stride_for = |w: u32| -> R<usize> {
        let bits = (w as usize)
            .checked_mul(bits_per_pixel)
            .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
        Ok(bits.div_ceil(8))
    };
    if interlace == 0 {
        let stride = stride_for(width)?;
        let expected_raw = stride
            .checked_add(1)
            .and_then(|row| row.checked_mul(height as usize))
            .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
        Ok((expected_raw, stride))
    } else {
        let mut expected_raw = 0usize;
        let mut max_stride = 0usize;
        for (x0, y0, dx, dy) in ADAM7 {
            if x0 >= width || y0 >= height {
                continue;
            }
            let pass_w = (width - x0).div_ceil(dx);
            let pass_h = (height - y0).div_ceil(dy);
            let stride = stride_for(pass_w)?;
            max_stride = max_stride.max(stride);
            let pass_bytes = stride
                .checked_add(1)
                .and_then(|row| row.checked_mul(pass_h as usize))
                .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
            expected_raw = expected_raw
                .checked_add(pass_bytes)
                .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
        }
        Ok((expected_raw, max_stride))
    }
}

fn read_chunk_into_vec<Rdr: Read + ?Sized>(
    stream: &mut StackReader<'_, Rdr>,
    length: usize,
    known_remaining: bool,
    out: &mut Vec<u8>,
    memory: &mut WorkingSet,
    budget: &mut DecodeBudget,
    crc: &mut Crc32,
    label: &str,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<()> {
    if length == 0 {
        return Ok(());
    }
    if known_remaining {
        let target_len = out
            .len()
            .checked_add(length)
            .ok_or_else(|| format!("{label} size overflows"))?;
        ensure_vec_capacity(out, memory, budget, target_len, out.capacity() > 0, label)?;
        let mut tmp = [0u8; STREAM_CHUNK_BYTES];
        let mut left = length;
        while left > 0 {
            check_cancel()?;
            let step = left.min(tmp.len());
            stream
                .read_exact(&mut tmp[..step], check_cancel)
                .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
            crc.update(&tmp[..step]);
            out.extend_from_slice(&tmp[..step]);
            left -= step;
        }
    } else {
        let mut tmp = [0u8; STREAM_CHUNK_BYTES];
        let mut left = length;
        while left > 0 {
            check_cancel()?;
            let step = left.min(tmp.len());
            stream
                .read_exact(&mut tmp[..step], check_cancel)
                .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
            let target_len = out
                .len()
                .checked_add(step)
                .ok_or_else(|| format!("{label} size overflows"))?;
            ensure_vec_capacity(out, memory, budget, target_len, true, label)?;
            crc.update(&tmp[..step]);
            out.extend_from_slice(&tmp[..step]);
            left -= step;
        }
    }
    Ok(())
}

fn skip_chunk_bytes<Rdr: Read + ?Sized>(
    stream: &mut StackReader<'_, Rdr>,
    length: usize,
    crc: &mut Crc32,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<()> {
    let mut tmp = [0u8; STREAM_CHUNK_BYTES];
    let mut left = length;
    while left > 0 {
        check_cancel()?;
        let step = left.min(tmp.len());
        stream
            .read_exact(&mut tmp[..step], check_cancel)
            .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
        crc.update(&tmp[..step]);
        left -= step;
    }
    Ok(())
}

/// Decode a PNG stream into normalized `f32` RGBA pixels backed by a live
/// `WorkingSet` reservation. Source chunks, inflated data, scanlines, and
/// output pixels are reserved before allocation, and cancellation is checked
/// throughout reading, inflation, and pixel decoding.
pub fn decode_png_reader_reserved<Rdr: Read + ?Sized>(
    reader: &mut Rdr,
    input_len: Option<u64>,
    image_limit: Option<usize>,
    chunk_limit: Option<usize>,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(u32, u32, ReservedBuffer<[f32; 4]>)> {
    check_cancel()?;
    let mut stream = StackReader::new(reader);
    let mut sig = [0u8; 8];
    match stream.read_exact(&mut sig, check_cancel) {
        Ok(()) => {}
        Err(StreamError::Cancel(msg)) => return Err(msg),
        Err(StreamError::UnexpectedEof) => return Err("Source image is not a PNG".to_owned()),
        Err(StreamError::Io(e)) => return Err(format!("Cannot read PNG source: {e}")),
    }
    if sig != PNG_SIGNATURE {
        return Err("Source image is not a PNG".to_owned());
    }

    let mut budget = DecodeBudget::new(image_limit);
    let chunk_limit = if crate::memory_budget::shared_policy().mode.is_yolo() {
        None
    } else {
        chunk_limit
    };

    let mut seen_ihdr = false;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color = 0u8;
    let mut channels = 0u8;
    let mut interlace = 0u8;
    let mut expected_raw = 0usize;
    let mut max_stride = 0usize;
    let mut pixel_bytes = 0usize;

    let mut palette: Vec<u8> = Vec::new();
    let mut palette_memory = WorkingSet::empty();
    let mut transparency: Option<Vec<u8>> = None;
    let mut transparency_memory = WorkingSet::empty();
    let mut compressed: Vec<u8> = Vec::new();
    let mut compressed_memory = WorkingSet::empty();
    let mut ended = false;
    let mut chunks = 0usize;

    let mut header = [0u8; 8];
    let mut crc_bytes = [0u8; 4];
    while stream
        .read_exact_or_eof(&mut header, check_cancel)
        .map_err(|e| map_png_stream_err(e, "Source PNG is truncated"))?
    {
        check_cancel()?;
        chunks = chunks
            .checked_add(1)
            .ok_or_else(|| "Source PNG chunk count overflows".to_owned())?;
        if chunk_limit.is_some_and(|limit| chunks > limit) {
            return Err("Source PNG exceeds the configured chunk limit".to_owned());
        }
        let length = be_u32(&header[0..4])? as usize;
        let kind = [header[4], header[5], header[6], header[7]];
        let name = chunk_name(&kind);
        let known_remaining = if let Some(total) = input_len {
            let need = (length as u64)
                .checked_add(4)
                .and_then(|n| stream.bytes_read().checked_add(n))
                .ok_or_else(|| "Source PNG chunk length overflows".to_owned())?;
            if need > total {
                return Err("Source PNG chunk is truncated".to_owned());
            }
            true
        } else {
            false
        };

        let mut crc = Crc32::new();
        crc.update(&kind);

        match name {
            "IHDR" => {
                if seen_ihdr {
                    return Err("Source PNG contains duplicate IHDR".to_owned());
                }
                if length != 13 {
                    return Err("Source PNG IHDR has the wrong length".to_owned());
                }
                let mut payload = [0u8; 13];
                stream
                    .read_exact(&mut payload, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                crc.update(&payload);
                stream
                    .read_exact(&mut crc_bytes, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                if crc.finish() != be_u32(&crc_bytes)? {
                    return Err("Source PNG IHDR CRC does not match".to_owned());
                }

                width = be_u32(&payload[0..4])?;
                height = be_u32(&payload[4..8])?;
                depth = payload[8];
                color = payload[9];
                let compression = payload[10];
                let filter = payload[11];
                interlace = payload[12];
                if width == 0 || height == 0 {
                    return Err("Source PNG carries a zero dimension".to_owned());
                }
                if compression != 0 || filter != 0 || interlace > 1 {
                    return Err(
                        "Source PNG uses an unsupported compression, filter, or interlace"
                            .to_owned(),
                    );
                }
                channels = match color {
                    0 => 1,
                    2 => 3,
                    3 => 1,
                    4 => 2,
                    6 => 4,
                    _ => return Err("Source PNG colour type is unsupported".to_owned()),
                };
                let allowed_depths: &[u8] = match color {
                    0 => &[1, 2, 4, 8, 16],
                    3 => &[1, 2, 4, 8],
                    _ => &[8, 16],
                };
                if !allowed_depths.contains(&depth) {
                    return Err(format!(
                        "Source PNG depth {depth} is unsupported for colour type {color}"
                    ));
                }

                pixel_bytes = validate_rgba_f32_budget(width, height, budget.budget())?;
                let (exp_raw, stride) =
                    png_expected_layout(width, height, channels, depth, interlace)?;
                expected_raw = exp_raw;
                max_stride = stride;
                let scanline_bytes = max_stride
                    .checked_mul(2)
                    .ok_or_else(|| "Source PNG scanline size overflows".to_owned())?;

                // Preflight the aggregate working set required once inflated so
                // oversized PNGs are refused at IHDR before buffering IDAT.
                let decode_working_set = expected_raw
                    .checked_add(pixel_bytes)
                    .and_then(|n| n.checked_add(scanline_bytes))
                    .ok_or_else(|| "Source PNG buffer size overflows".to_owned())?;
                budget.preflight(decode_working_set, &format!("Source PNG {width}x{height}"))?;
                seen_ihdr = true;
            }
            "PLTE" => {
                if length % 3 != 0 || length > 768 {
                    return Err("Source PNG palette is malformed".to_owned());
                }
                palette = Vec::new();
                let old = std::mem::replace(&mut palette_memory, WorkingSet::empty());
                budget.release(old);
                read_chunk_into_vec(
                    &mut stream,
                    length,
                    known_remaining,
                    &mut palette,
                    &mut palette_memory,
                    &mut budget,
                    &mut crc,
                    "Source PNG palette",
                    check_cancel,
                )?;
                stream
                    .read_exact(&mut crc_bytes, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                if crc.finish() != be_u32(&crc_bytes)? {
                    return Err("Source PNG PLTE CRC does not match".to_owned());
                }
            }
            "tRNS" => {
                drop(transparency.take());
                let old = std::mem::replace(&mut transparency_memory, WorkingSet::empty());
                budget.release(old);
                let mut trns = Vec::new();
                read_chunk_into_vec(
                    &mut stream,
                    length,
                    known_remaining,
                    &mut trns,
                    &mut transparency_memory,
                    &mut budget,
                    &mut crc,
                    "Source PNG transparency",
                    check_cancel,
                )?;
                stream
                    .read_exact(&mut crc_bytes, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                if crc.finish() != be_u32(&crc_bytes)? {
                    return Err("Source PNG tRNS CRC does not match".to_owned());
                }
                transparency = Some(trns);
            }
            "IDAT" => {
                if !seen_ihdr {
                    return Err("Source PNG is missing IHDR or IEND".to_owned());
                }
                read_chunk_into_vec(
                    &mut stream,
                    length,
                    known_remaining,
                    &mut compressed,
                    &mut compressed_memory,
                    &mut budget,
                    &mut crc,
                    "Source PNG compressed data",
                    check_cancel,
                )?;
                stream
                    .read_exact(&mut crc_bytes, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                if crc.finish() != be_u32(&crc_bytes)? {
                    return Err("Source PNG IDAT CRC does not match".to_owned());
                }
            }
            "IEND" => {
                skip_chunk_bytes(&mut stream, length, &mut crc, check_cancel)?;
                stream
                    .read_exact(&mut crc_bytes, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                if crc.finish() != be_u32(&crc_bytes)? {
                    return Err("Source PNG IEND CRC does not match".to_owned());
                }
                ended = true;
                break;
            }
            _ => {
                skip_chunk_bytes(&mut stream, length, &mut crc, check_cancel)?;
                stream
                    .read_exact(&mut crc_bytes, check_cancel)
                    .map_err(|e| map_png_stream_err(e, "Source PNG chunk is truncated"))?;
                if crc.finish() != be_u32(&crc_bytes)? {
                    return Err(format!("Source PNG {name} CRC does not match"));
                }
            }
        }
    }

    if !ended || !seen_ihdr || width == 0 || height == 0 {
        return Err("Source PNG is missing IHDR or IEND".to_owned());
    }
    if color == 3 && palette.is_empty() {
        return Err("Source PNG indexed image is missing PLTE".to_owned());
    }

    if compressed.capacity() > compressed.len() {
        compressed.shrink_to_fit();
        budget.shrink_to(&mut compressed_memory, compressed.capacity());
    }
    let (mut raw, mut raw_memory) = inflate(&compressed, expected_raw, &mut budget, check_cancel)?;
    // Release compressed IDAT data before reserving the decoded pixel surface.
    drop(compressed);
    budget.release(compressed_memory);

    if raw.len() < expected_raw {
        drop(raw);
        budget.release(raw_memory);
        return Err("Source PNG pixel data is truncated".to_owned());
    }
    if raw.capacity() > raw.len() {
        raw.shrink_to_fit();
        budget.shrink_to(&mut raw_memory, raw.capacity());
    }

    let bpp = (usize::from(channels) * usize::from(depth))
        .div_ceil(8)
        .max(1);
    let total = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "Source PNG pixel count overflow".to_owned())?;
    let (mut pixels, pixel_memory) =
        reserve_exact_vec::<[f32; 4]>(total, &mut budget, &format!("Source PNG {width}x{height}"))?;
    let (mut previous, previous_memory) =
        reserve_exact_vec::<u8>(max_stride, &mut budget, "Source PNG scanlines")?;
    let (mut current, current_memory) =
        reserve_exact_vec::<u8>(max_stride, &mut budget, "Source PNG scanlines")?;
    let _ = pixel_bytes;
    while pixels.len() < total {
        check_cancel()?;
        pixels.resize((pixels.len() + 65_536).min(total), [0.0f32; 4]);
    }

    let sample_f32 = |row: &[u8], x: u32| -> R<[f32; 4]> {
        let d = usize::from(depth);
        let c = usize::from(channels);
        let max_v = ((1u32 << depth) - 1) as f32;
        let read_bits = |bit: usize, bits: usize| -> R<u32> {
            let mut value = 0u32;
            for b in 0..bits {
                let pos = bit + b;
                let src = *row
                    .get(pos / 8)
                    .ok_or_else(|| "Source PNG sample is truncated".to_owned())?;
                value = (value << 1) | u32::from((src >> (7 - (pos % 8))) & 1);
            }
            Ok(value)
        };
        let base = x as usize * c * d;
        match color {
            0 => {
                let v = read_bits(base, d)?;
                let g = v as f32 / max_v;
                let a = transparency
                    .as_deref()
                    .map(|t| {
                        if t.len() == 2 && u32::from(u16::from_be_bytes([t[0], t[1]])) == v {
                            0.0
                        } else {
                            1.0
                        }
                    })
                    .unwrap_or(1.0);
                Ok([g, g, g, a])
            }
            2 => {
                let r = read_bits(base, d)?;
                let g = read_bits(base + d, d)?;
                let b = read_bits(base + 2 * d, d)?;
                let a = transparency
                    .as_deref()
                    .map(|t| {
                        if t.len() == 6
                            && u32::from(u16::from_be_bytes([t[0], t[1]])) == r
                            && u32::from(u16::from_be_bytes([t[2], t[3]])) == g
                            && u32::from(u16::from_be_bytes([t[4], t[5]])) == b
                        {
                            0.0
                        } else {
                            1.0
                        }
                    })
                    .unwrap_or(1.0);
                Ok([r as f32 / max_v, g as f32 / max_v, b as f32 / max_v, a])
            }
            3 => {
                let idx = read_bits(base, d)? as usize;
                let start = idx * 3;
                if start + 2 >= palette.len() {
                    return Err("Source PNG palette index out of range".to_owned());
                }
                let a = transparency
                    .as_deref()
                    .and_then(|t| t.get(idx).copied())
                    .unwrap_or(255);
                Ok([
                    palette[start] as f32 / 255.0,
                    palette[start + 1] as f32 / 255.0,
                    palette[start + 2] as f32 / 255.0,
                    a as f32 / 255.0,
                ])
            }
            4 => {
                let g = read_bits(base, d)? as f32 / max_v;
                let a = read_bits(base + d, d)? as f32 / max_v;
                Ok([g, g, g, a])
            }
            6 => {
                let r = read_bits(base, d)? as f32 / max_v;
                let g = read_bits(base + d, d)? as f32 / max_v;
                let b = read_bits(base + 2 * d, d)? as f32 / max_v;
                let a = read_bits(base + 3 * d, d)? as f32 / max_v;
                Ok([r, g, b, a])
            }
            _ => Err("Source PNG colour type is unsupported".to_owned()),
        }
    };

    let mut input = 0usize;
    if interlace == 0 {
        let stride = max_stride;
        previous.clear();
        previous.resize(stride, 0u8);
        current.clear();
        current.resize(stride, 0u8);
        for y in 0..height {
            check_cancel()?;
            let filter_kind = raw[input];
            input += 1;
            current.copy_from_slice(&raw[input..input + stride]);
            input += stride;
            defilter(filter_kind, &mut current, &previous, bpp, check_cancel)?;
            let row_off = y as usize * width as usize;
            for x in 0..width {
                if x != 0 && (x & 0x3FFF) == 0 {
                    check_cancel()?;
                }
                pixels[row_off + x as usize] = sample_f32(&current, x)?;
            }
            previous.copy_from_slice(&current);
        }
    } else {
        for (x0, y0, dx, dy) in ADAM7 {
            check_cancel()?;
            if x0 >= width || y0 >= height {
                continue;
            }
            let pass_w = (width - x0).div_ceil(dx);
            let pass_h = (height - y0).div_ceil(dy);
            let stride =
                (pass_w as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
            let pass_bytes = (stride + 1)
                .checked_mul(pass_h as usize)
                .ok_or_else(|| "Source PNG dimensions overflow".to_owned())?;
            if input.saturating_add(pass_bytes) > raw.len() {
                return Err("Source PNG pixel data is truncated".to_owned());
            }
            previous.clear();
            previous.resize(stride, 0u8);
            current.clear();
            current.resize(stride, 0u8);
            for py in 0..pass_h {
                check_cancel()?;
                let filter_kind = raw[input];
                input += 1;
                current.copy_from_slice(&raw[input..input + stride]);
                input += stride;
                defilter(filter_kind, &mut current, &previous, bpp, check_cancel)?;
                let y = (y0 + py * dy) as usize;
                for px in 0..pass_w {
                    if px != 0 && (px & 0x3FFF) == 0 {
                        check_cancel()?;
                    }
                    let x = (x0 + px * dx) as usize;
                    pixels[y * width as usize + x] = sample_f32(&current, px)?;
                }
                previous.copy_from_slice(&current);
            }
        }
    }

    drop(raw);
    budget.release(raw_memory);
    drop(previous);
    budget.release(previous_memory);
    drop(current);
    budget.release(current_memory);
    drop(palette);
    budget.release(palette_memory);
    drop(transparency);
    budget.release(transparency_memory);

    Ok((width, height, ReservedBuffer::new(pixels, pixel_memory)))
}

/// Stream-decode a PNG file on disk into a `WorkingSet`-backed RGBA `f32`
/// pixel buffer without reading the entire file into memory up front.
pub fn decode_png_file_reserved(
    path: &Path,
    image_limit: Option<usize>,
    chunk_limit: Option<usize>,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(u32, u32, ReservedBuffer<[f32; 4]>)> {
    check_cancel()?;
    let mut file = File::open(path).map_err(|e| format!("Cannot read PNG source: {e}"))?;
    let file_len = file.metadata().ok().map(|m| m.len());
    decode_png_reader_reserved(&mut file, file_len, image_limit, chunk_limit, check_cancel)
}

/// Decode in-memory PNG bytes into a `WorkingSet`-backed RGBA `f32` pixel
/// buffer with cancellation checks and pre-allocation budget reservation.
pub fn decode_png_rgba_f32_reserved(
    data: &[u8],
    image_limit: Option<usize>,
    chunk_limit: Option<usize>,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(u32, u32, ReservedBuffer<[f32; 4]>)> {
    let mut cursor = Cursor::new(data);
    decode_png_reader_reserved(
        &mut cursor,
        Some(data.len() as u64),
        image_limit,
        chunk_limit,
        check_cancel,
    )
}

/// Decode PNG bytes into straight normalized `f32` RGBA pixels, preserving
/// full 16-bit PNG sample precision without downsampling to 8-bit.
pub fn decode_png_rgba_f32(data: &[u8]) -> R<(u32, u32, Vec<[f32; 4]>)> {
    decode_png_rgba_f32_with_limits(data, None, None)
}

pub fn decode_png_rgba_f32_with_limits(
    data: &[u8],
    image_limit: Option<usize>,
    chunk_limit: Option<usize>,
) -> R<(u32, u32, Vec<[f32; 4]>)> {
    let (w, h, reserved) =
        decode_png_rgba_f32_reserved(data, image_limit, chunk_limit, &mut || Ok(()))?;
    Ok((w, h, reserved.into_parts().0))
}

/// Stream-decode an uncompressed 24/32-bit BI_RGB BMP stream into normalized
/// `f32` RGBA pixels backed by a live `WorkingSet` reservation.
pub fn decode_bmp_reader_reserved<Rdr: Read + Seek + ?Sized>(
    reader: &mut Rdr,
    input_len: Option<u64>,
    path: &Path,
    image_limit: Option<usize>,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(u32, u32, ReservedBuffer<[f32; 4]>)> {
    check_cancel()?;
    let mut header = [0u8; 54];
    {
        let mut filled = 0usize;
        while filled < header.len() {
            check_cancel()?;
            match reader.read(&mut header[filled..]) {
                Ok(0) => return Err(format!("{}: BMP header is truncated", path.display())),
                Ok(n) => filled += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(io) => return Err(format!("{}: Cannot read BMP source: {io}", path.display())),
            }
        }
    }
    if &header[..2] != b"BM" {
        return Err(format!("{}: BMP signature is missing", path.display()));
    }
    let pixel_offset =
        u32::from_le_bytes([header[10], header[11], header[12], header[13]]) as usize;
    let header_size =
        u32::from_le_bytes([header[14], header[15], header[16], header[17]]) as usize;
    if header_size < 40 {
        return Err(format!(
            "{}: BMP header size {header_size} is unsupported",
            path.display()
        ));
    }
    let min_offset = 14usize
        .checked_add(header_size)
        .ok_or_else(|| format!("{}: BMP header size overflows", path.display()))?;
    if pixel_offset < min_offset || input_len.is_some_and(|len| (pixel_offset as u64) > len) {
        return Err(format!(
            "{}: BMP pixel offset {pixel_offset} is invalid",
            path.display()
        ));
    }
    let width = i32::from_le_bytes([header[18], header[19], header[20], header[21]]);
    let height = i32::from_le_bytes([header[22], header[23], header[24], header[25]]);
    let planes = u16::from_le_bytes([header[26], header[27]]);
    let bpp = u16::from_le_bytes([header[28], header[29]]);
    let compression = u32::from_le_bytes([header[30], header[31], header[32], header[33]]);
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
        return Err(format!("{}: BMP depth {bpp} is unsupported", path.display()));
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
    let stride = (width as usize)
        .checked_mul(channels)
        .and_then(|n| n.checked_add(3))
        .map(|n| (n / 4) * 4)
        .ok_or_else(|| format!("{}: BMP row stride overflows", path.display()))?;
    let required = (stride as u64)
        .checked_mul(u64::from(height))
        .and_then(|bytes| (pixel_offset as u64).checked_add(bytes))
        .ok_or_else(|| format!("{}: BMP pixel data size overflows", path.display()))?;
    if input_len.is_some_and(|len| len < required) {
        return Err(format!("{}: BMP pixel data is truncated", path.display()));
    }

    let mut budget = DecodeBudget::new(image_limit);
    let pixel_bytes = validate_rgba_f32_budget(width, height, budget.budget())?;
    let total_needed = pixel_bytes
        .checked_add(stride)
        .ok_or_else(|| format!("{}: BMP working set overflows", path.display()))?;
    budget.preflight(total_needed, &format!("{}: BMP {width}x{height}", path.display()))?;

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("{}: BMP pixel count overflows", path.display()))?;
    let (mut pixels, pixel_memory) = reserve_exact_vec::<[f32; 4]>(
        pixel_count,
        &mut budget,
        &format!("{}: BMP {width}x{height}", path.display()),
    )?;
    while pixels.len() < pixel_count {
        check_cancel()?;
        pixels.resize((pixels.len() + 65_536).min(pixel_count), [0.0f32; 4]);
    }
    let (mut row_buf, row_memory) =
        reserve_exact_vec::<u8>(stride, &mut budget, "Source BMP scanline")?;
    while row_buf.len() < stride {
        check_cancel()?;
        row_buf.resize((row_buf.len() + 65_536).min(stride), 0u8);
    }

    check_cancel()?;
    reader
        .seek(SeekFrom::Start(pixel_offset as u64))
        .map_err(|e| format!("{}: Cannot seek BMP pixels: {e}", path.display()))?;
    let mut stream = StackReader::new(&mut *reader);
    for source_row in 0..height {
        check_cancel()?;
        stream
            .read_exact(&mut row_buf, check_cancel)
            .map_err(|e| match e {
                StreamError::Cancel(msg) => msg,
                StreamError::UnexpectedEof => {
                    format!("{}: BMP pixel data is truncated", path.display())
                }
                StreamError::Io(io) => format!("{}: Cannot read BMP source: {io}", path.display()),
            })?;
        let dst_y = if top_down {
            source_row
        } else {
            height - 1 - source_row
        };
        let dst_row = dst_y as usize * width as usize;
        for x in 0..width as usize {
            if x != 0 && (x & 0x3FFF) == 0 {
                check_cancel()?;
            }
            let pixel = x * channels;
            pixels[dst_row + x] = [
                row_buf[pixel + 2] as f32 / 255.0,
                row_buf[pixel + 1] as f32 / 255.0,
                row_buf[pixel] as f32 / 255.0,
                if channels == 4 {
                    row_buf[pixel + 3] as f32 / 255.0
                } else {
                    1.0
                },
            ];
        }
    }

    drop(row_buf);
    budget.release(row_memory);
    Ok((width, height, ReservedBuffer::new(pixels, pixel_memory)))
}

/// Stream-decode a BMP file on disk into a `WorkingSet`-backed RGBA `f32`
/// pixel buffer without reading the entire file into memory up front.
pub fn decode_bmp_file_reserved(
    path: &Path,
    image_limit: Option<usize>,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(u32, u32, ReservedBuffer<[f32; 4]>)> {
    check_cancel()?;
    let mut file = File::open(path).map_err(|e| format!("Cannot read BMP source: {e}"))?;
    let file_len = file.metadata().ok().map(|m| m.len());
    decode_bmp_reader_reserved(&mut file, file_len, path, image_limit, check_cancel)
}

/// Decode in-memory BMP bytes into a `WorkingSet`-backed RGBA `f32` pixel
/// buffer with cancellation checks and pre-allocation budget reservation.
pub fn decode_bmp_rgba_f32_reserved(
    data: &[u8],
    path: &Path,
    image_limit: Option<usize>,
    check_cancel: &mut dyn FnMut() -> R<()>,
) -> R<(u32, u32, ReservedBuffer<[f32; 4]>)> {
    let mut cursor = Cursor::new(data);
    decode_bmp_reader_reserved(
        &mut cursor,
        Some(data.len() as u64),
        path,
        image_limit,
        check_cancel,
    )
}

/// Decode uncompressed 24/32-bit BI_RGB BMP bytes into normalized `f32` RGBA pixels.
pub fn decode_bmp_rgba_f32(data: &[u8], path: &Path) -> R<(u32, u32, Vec<[f32; 4]>)> {
    decode_bmp_rgba_f32_with_limit(data, path, None)
}

pub fn decode_bmp_rgba_f32_with_limit(
    data: &[u8],
    path: &Path,
    image_limit: Option<usize>,
) -> R<(u32, u32, Vec<[f32; 4]>)> {
    let (w, h, reserved) = decode_bmp_rgba_f32_reserved(data, path, image_limit, &mut || Ok(()))?;
    Ok((w, h, reserved.into_parts().0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{
        self, BudgetConfig, Ceiling, ResourceMode, TEST_SHARED_BUDGET_LOCK as BUDGET_TEST_LOCK,
    };

    struct RestoreBudget(BudgetConfig);

    impl RestoreBudget {
        fn set(mode: ResourceMode, ceiling: Ceiling) -> Self {
            let prev = memory_budget::shared_config();
            memory_budget::apply_shared_config(BudgetConfig {
                mode,
                ceiling,
                reserve: Some(0),
            });
            Self(prev)
        }
    }

    impl Drop for RestoreBudget {
        fn drop(&mut self) {
            memory_budget::apply_shared_config(self.0);
        }
    }

    struct CountingCursor<'a> {
        inner: Cursor<&'a [u8]>,
        bytes_read: usize,
    }

    impl<'a> CountingCursor<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                inner: Cursor::new(data),
                bytes_read: 0,
            }
        }
    }

    impl Read for CountingCursor<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.bytes_read += n;
            Ok(n)
        }
    }

    impl Seek for CountingCursor<'_> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32_chunk(kind, payload).to_be_bytes());
    }

    fn build_stored_zlib(raw: &[u8]) -> Vec<u8> {
        let mut zlib = vec![0x78, 0x01];
        let mut pos = 0usize;
        while pos < raw.len() {
            let take = (raw.len() - pos).min(65_535);
            let is_final = pos + take == raw.len();
            zlib.push(if is_final { 0x01 } else { 0x00 });
            let len = take as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw[pos..pos + take]);
            pos += take;
        }
        zlib.extend_from_slice(&adler32(raw).to_be_bytes());
        zlib
    }

    fn build_test_png_rgba8(width: u32, height: u32, extra_note_bytes: usize) -> Vec<u8> {
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);

        let stride = width as usize * 4;
        let mut raw = Vec::with_capacity((stride + 1) * height as usize);
        for y in 0..height {
            raw.push(0); // filter None
            for x in 0..width {
                raw.extend_from_slice(&[
                    ((x * 3 + y) % 256) as u8,
                    ((y * 5) % 256) as u8,
                    42,
                    255,
                ]);
            }
        }
        let zlib = build_stored_zlib(&raw);
        let mut image = PNG_SIGNATURE.to_vec();
        chunk(&mut image, b"IHDR", &ihdr);
        if extra_note_bytes > 0 {
            let note = vec![b'x'; extra_note_bytes];
            chunk(&mut image, b"note", &note);
        }
        // Split IDAT across multiple chunks to exercise streaming accumulation.
        for piece in zlib.chunks(4096) {
            chunk(&mut image, b"IDAT", piece);
        }
        chunk(&mut image, b"IEND", &[]);
        image
    }

    fn build_test_bmp_24(width: u32, height: u32) -> Vec<u8> {
        let stride = (width as usize * 3 + 3) / 4 * 4;
        let pixel_bytes = stride * height as usize;
        let file_size = 54 + pixel_bytes;
        let mut out = Vec::with_capacity(file_size);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(file_size as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(width as i32).to_le_bytes());
        out.extend_from_slice(&(height as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        for row in 0..height {
            let mut line = vec![0u8; stride];
            for x in 0..width as usize {
                line[x * 3] = 20; // B
                line[x * 3 + 1] = (row % 256) as u8; // G
                line[x * 3 + 2] = (x % 256) as u8; // R
            }
            out.extend_from_slice(&line);
        }
        out
    }

    #[test]
    fn png_chunk_count_follows_input_length() {
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut image = PNG_SIGNATURE.to_vec();
        chunk(&mut image, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]);
        for _ in 0..8_193 {
            chunk(&mut image, b"note", &[]);
        }
        let raw = [0, 255, 0, 0, 255];
        let mut zlib = vec![0x78, 0x01, 0x01, 5, 0, 0xfa, 0xff];
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        chunk(&mut image, b"IDAT", &zlib);
        chunk(&mut image, b"IEND", &[]);
        let (width, height, pixels) = decode_png_rgba_f32(&image).unwrap();
        assert_eq!((width, height), (1, 1));
        assert_eq!(pixels, vec![[1.0, 0.0, 0.0, 1.0]]);
    }

    #[test]
    fn png_decode_reserves_before_allocating_and_respects_shared_headroom() {
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 64x64 RGBA8: pixels = 65536 bytes, raw = (256+1)*64 = 16448 bytes, scanlines = 512 bytes.
        let png = build_test_png_rgba8(64, 64, 32_768);
        let baseline = memory_budget::shared_status().resident_system;

        // 1. Ceiling that fits pixels alone (65536) but NOT raw+pixels+scanlines (82496)
        //    must refuse at IHDR before reading the rest of the stream.
        {
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 70_000),
            );
            let mut reader = CountingCursor::new(&png);
            let err = decode_png_reader_reserved(
                &mut reader,
                Some(png.len() as u64),
                None,
                None,
                &mut || Ok(()),
            )
            .unwrap_err();
            assert!(
                err.contains("Memory budget") || err.contains("exceeding budget"),
                "unexpected error: {err}"
            );
            assert!(
                reader.bytes_read < png.len() / 2,
                "IHDR preflight should stop before reading the whole PNG (read {} of {})",
                reader.bytes_read,
                png.len()
            );
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }

        // 2. Sufficient ceiling: verify WorkingSet increases during decode and stays
        //    reserved for pixel_bytes until the returned ReservedBuffer drops.
        {
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 256 * 1024),
            );
            let mut peak_resident = baseline;
            let (w, h, reserved) = decode_png_rgba_f32_reserved(&png, None, None, &mut || {
                peak_resident = peak_resident.max(memory_budget::shared_status().resident_system);
                Ok(())
            })
            .unwrap();
            assert_eq!((w, h), (64, 64));
            assert!(
                peak_resident >= baseline + 65_536 + 16_448,
                "WorkingSet must reserve raw+pixels during decode (peak {}, baseline {})",
                peak_resident,
                baseline
            );
            assert_eq!(reserved.reserved_bytes(), 65_536);
            assert_eq!(
                memory_budget::shared_status().resident_system,
                baseline + 65_536
            );
            drop(reserved);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }

        // 3. Configured image_limit is enforced in Standard mode and bypassed in YOLO mode.
        {
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 512 * 1024),
            );
            let err = decode_png_rgba_f32_reserved(&png, Some(70_000), None, &mut || Ok(()))
                .unwrap_err();
            assert!(err.contains("exceeding budget"), "{err}");
        }
        {
            let _restore = RestoreBudget::set(ResourceMode::Yolo, Ceiling::Bytes(1));
            let (w, h, reserved) =
                decode_png_rgba_f32_reserved(&png, Some(128), Some(1), &mut || Ok(())).unwrap();
            assert_eq!((w, h), (64, 64));
            assert_eq!(reserved.len(), 4096);
        }
    }

    #[test]
    fn bmp_decode_reserves_before_allocating_and_respects_shared_headroom() {
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = Path::new("sample.bmp");
        // 64x64 24-bit BMP: pixels = 65536 bytes, stride = 192 bytes.
        let bmp = build_test_bmp_24(64, 64);
        let baseline = memory_budget::shared_status().resident_system;

        // Ceiling below pixels+stride must refuse immediately after reading only the 54-byte header.
        {
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 65_536),
            );
            let mut reader = CountingCursor::new(&bmp);
            let err = decode_bmp_reader_reserved(
                &mut reader,
                Some(bmp.len() as u64),
                path,
                None,
                &mut || Ok(()),
            )
            .unwrap_err();
            assert!(
                err.contains("Memory budget") || err.contains("exceeding budget"),
                "unexpected error: {err}"
            );
            assert_eq!(
                reader.bytes_read, 54,
                "BMP refusal must stop at the 54-byte header before reading pixel rows"
            );
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }

        // Sufficient ceiling keeps pixel_bytes reserved until drop, and releases row buffer.
        {
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 128 * 1024),
            );
            let mut peak_resident = baseline;
            let (w, h, reserved) = decode_bmp_rgba_f32_reserved(&bmp, path, None, &mut || {
                peak_resident = peak_resident.max(memory_budget::shared_status().resident_system);
                Ok(())
            })
            .unwrap();
            assert_eq!((w, h), (64, 64));
            assert!(
                peak_resident >= baseline + 65_536 + 192,
                "BMP decode must reserve pixels + row buffer (peak {}, baseline {})",
                peak_resident,
                baseline
            );
            assert_eq!(reserved.reserved_bytes(), 65_536);
            assert_eq!(
                memory_budget::shared_status().resident_system,
                baseline + 65_536
            );
            // Bottom-up BMP: file row 0 maps to dst_y = 63 (G = 0), file row 63 maps to dst_y = 0 (G = 63/255).
            assert!((reserved[0][1] - 63.0 / 255.0).abs() < 1e-4);
            assert!((reserved[63 * 64][1] - 0.0).abs() < 1e-4);
            drop(reserved);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }

        // YOLO bypasses tiny ceiling and image_limit.
        {
            let _restore = RestoreBudget::set(ResourceMode::Yolo, Ceiling::Bytes(1));
            let (w, h, reserved) =
                decode_bmp_rgba_f32_reserved(&bmp, path, Some(64), &mut || Ok(())).unwrap();
            assert_eq!((w, h), (64, 64));
            assert_eq!(reserved.len(), 4096);
        }
    }

    #[test]
    fn png_and_bmp_reading_and_decoding_respond_to_cancellation() {
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let baseline = memory_budget::shared_status().resident_system;

        // 1. Cancel PNG mid-stream during ancillary/IDAT chunk reading before EOF.
        let png = build_test_png_rgba8(64, 64, 64 * 1024);
        let mut reader = CountingCursor::new(&png);
        let mut checks = 0usize;
        let err = decode_png_reader_reserved(
            &mut reader,
            Some(png.len() as u64),
            None,
            None,
            &mut || {
                checks += 1;
                if checks >= 4 {
                    Err("Compositor render cancelled".to_owned())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(
            reader.bytes_read < png.len(),
            "PNG streaming read should stop early on cancel (read {} of {})",
            reader.bytes_read,
            png.len()
        );
        assert_eq!(memory_budget::shared_status().resident_system, baseline);

        // 2. Cancel PNG during row defiltering/pixel decode (after reading completes).
        let small_png = build_test_png_rgba8(16, 64, 0);
        let mut total_checks = 0usize;
        decode_png_rgba_f32_reserved(&small_png, None, None, &mut || {
            total_checks += 1;
            Ok(())
        })
        .unwrap();
        assert!(total_checks > 64, "expected per-row cancellation checks, got {total_checks}");
        let cancel_at = total_checks - 20;
        let mut seen = 0usize;
        let err = decode_png_rgba_f32_reserved(&small_png, None, None, &mut || {
            seen += 1;
            if seen >= cancel_at {
                Err("Compositor render cancelled".to_owned())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(memory_budget::shared_status().resident_system, baseline);

        // 3. Cancel BMP mid-row-read before reading the remaining scanlines.
        let bmp = build_test_bmp_24(64, 64);
        let mut bmp_reader = CountingCursor::new(&bmp);
        let mut bmp_checks = 0usize;
        let err = decode_bmp_reader_reserved(
            &mut bmp_reader,
            Some(bmp.len() as u64),
            Path::new("cancel.bmp"),
            None,
            &mut || {
                bmp_checks += 1;
                if bmp_checks >= 12 {
                    Err("Compositor render cancelled".to_owned())
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(
            bmp_reader.bytes_read < bmp.len(),
            "BMP streaming read should stop early on cancel (read {} of {})",
            bmp_reader.bytes_read,
            bmp.len()
        );
        assert_eq!(memory_budget::shared_status().resident_system, baseline);
    }

    #[test]
    fn png_idat_accumulation_and_inflate_account_for_actual_allocated_capacity() {
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let baseline = memory_budget::shared_status().resident_system;

        // 1. Multi-chunk IDAT accumulation (both known and unknown stream length):
        //    WorkingSet and DecodeBudget must always match out.capacity() and never
        //    let Vec capacity double past the configured ceiling.
        {
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 30_000),
            );
            let mut budget = DecodeBudget::new(Some(24_000));
            let mut out = Vec::new();
            let mut mem = WorkingSet::empty();

            for chunk_idx in 0..5usize {
                let piece = vec![chunk_idx as u8; 4_096];
                let mut cursor = Cursor::new(piece.as_slice());
                let mut stream = StackReader::new(&mut cursor);
                let mut crc = Crc32::new();
                read_chunk_into_vec(
                    &mut stream,
                    piece.len(),
                    chunk_idx % 2 == 0,
                    &mut out,
                    &mut mem,
                    &mut budget,
                    &mut crc,
                    "Source PNG compressed data",
                    &mut || Ok(()),
                )
                .unwrap();
                assert_eq!(
                    mem.bytes() as usize,
                    out.capacity(),
                    "IDAT WorkingSet reservation must match actual Vec capacity at chunk {chunk_idx}"
                );
                assert_eq!(
                    budget.live_bytes,
                    out.capacity(),
                    "IDAT DecodeBudget live_bytes must match actual Vec capacity at chunk {chunk_idx}"
                );
                assert!(
                    out.capacity() <= 24_000,
                    "IDAT capacity {} must never overshoot budget 24000",
                    out.capacity()
                );
                assert_eq!(
                    memory_budget::shared_status().resident_system,
                    baseline + out.capacity() as u64
                );
            }

            // Adding another 4096 bytes pushes total to 24576 > 24000 and must be refused
            // without allocating or leaking any capacity.
            let cap_before = out.capacity();
            let extra = vec![9u8; 4_096];
            let mut cursor = Cursor::new(extra.as_slice());
            let mut stream = StackReader::new(&mut cursor);
            let mut crc = Crc32::new();
            let err = read_chunk_into_vec(
                &mut stream,
                extra.len(),
                true,
                &mut out,
                &mut mem,
                &mut budget,
                &mut crc,
                "Source PNG compressed data",
                &mut || Ok(()),
            )
            .unwrap_err();
            assert!(err.contains("exceeding budget"), "{err}");
            assert_eq!(out.capacity(), cap_before);
            assert_eq!(mem.bytes() as usize, out.capacity());

            drop(out);
            budget.release(mem);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }

        // 2. Inflate growth past expected_raw: WorkingSet and DecodeBudget must
        //    match actual allocated capacity and clamp growth to stay within budget
        //    (never silently doubling past the ceiling).
        {
            let payload: Vec<u8> = (0..12_000usize).map(|i| (i % 251) as u8).collect();
            let zlib = build_stored_zlib(&payload);

            // Budget allows 12_000 bytes (fits payload) but NOT 16_384/24_000 doubling.
            let _restore = RestoreBudget::set(
                ResourceMode::Standard,
                Ceiling::Bytes(baseline + 12_500),
            );
            let mut budget = DecodeBudget::new(Some(12_500));
            let (raw, raw_mem) = inflate(&zlib, 4_096, &mut budget, &mut || Ok(())).unwrap();
            assert_eq!(raw, payload);
            assert_eq!(
                raw_mem.bytes() as usize,
                raw.capacity(),
                "Inflate WorkingSet must match actual Vec capacity"
            );
            assert_eq!(budget.live_bytes, raw.capacity());
            assert!(
                raw.capacity() <= 12_500,
                "Inflate capacity {} must not exceed budget 12500",
                raw.capacity()
            );
            assert_eq!(
                memory_budget::shared_status().resident_system,
                baseline + raw.capacity() as u64
            );
            drop(raw);
            budget.release(raw_mem);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);

            // Budget smaller than inflated payload must refuse and release everything.
            let mut tight = DecodeBudget::new(Some(8_000));
            let err = inflate(&zlib, 4_096, &mut tight, &mut || Ok(())).unwrap_err();
            assert!(
                err.contains("exceeding budget") || err.contains("Memory budget"),
                "{err}"
            );
            assert_eq!(tight.live_bytes, 0);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);

            // YOLO mode keeps both multi-chunk IDAT and growing inflate uncapped
            // while still accounting for actual allocated capacity.
            let _yolo = RestoreBudget::set(ResourceMode::Yolo, Ceiling::Bytes(1));
            let mut yolo_budget = DecodeBudget::new(Some(64));
            let (yolo_raw, yolo_mem) =
                inflate(&zlib, 512, &mut yolo_budget, &mut || Ok(())).unwrap();
            assert_eq!(yolo_raw, payload);
            assert_eq!(yolo_mem.bytes() as usize, yolo_raw.capacity());
            drop(yolo_raw);
            yolo_budget.release(yolo_mem);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }
    }
}
