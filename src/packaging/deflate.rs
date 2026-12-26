//! Hand-rolled DEFLATE (RFC 1951) compression and decompression, the gzip
//! (RFC 1952) and zlib (RFC 1950) wrappers, and the CRC-32 / Adler-32 checksums
//! those wrappers carry. No external compression crate is available offline.
//!
//! The compressor emits fixed-Huffman blocks with real LZ77 matches, falling
//! back to stored blocks when Huffman coding would not shrink a block. The
//! decompressor implements stored, fixed and dynamic Huffman blocks so it can
//! read anything a standard tool produced as well as this module's own output.

/// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320) as used by gzip.
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for index in 0..256u32 {
        let mut value = index;
        for _ in 0..8 {
            value = if value & 1 != 0 { 0xEDB8_8320 ^ (value >> 1) } else { value >> 1 };
        }
        table[index as usize] = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc = table[((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

/// Adler-32 checksum as used by zlib.
pub fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const LENGTH_CODE: [u16; 29] = [
    257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274,
    275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

/// A little-endian bit sink. Non-Huffman values go in least-significant-bit
/// first; Huffman codes go in most-significant-bit first, per RFC 1951.
struct BitWriter {
    out: Vec<u8>,
    pending: u8,
    pending_bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { out: Vec::new(), pending: 0, pending_bits: 0 }
    }

    fn bit(&mut self, value: u8) {
        self.pending |= (value & 1) << self.pending_bits;
        self.pending_bits += 1;
        if self.pending_bits == 8 {
            self.out.push(self.pending);
            self.pending = 0;
            self.pending_bits = 0;
        }
    }

    fn value(&mut self, value: u32, bits: u32) {
        for index in 0..bits {
            self.bit(((value >> index) & 1) as u8);
        }
    }

    fn code(&mut self, code: u32, bits: u32) {
        for index in (0..bits).rev() {
            self.bit(((code >> index) & 1) as u8);
        }
    }

    fn align(&mut self) {
        if self.pending_bits != 0 {
            self.out.push(self.pending);
            self.pending = 0;
            self.pending_bits = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out
    }
}

/// Fixed-Huffman code for a literal byte (0-255).
fn fixed_literal_code(literal: u16) -> (u32, u32) {
    if literal <= 143 {
        (0x30 + literal as u32, 8)
    } else {
        (0x190 + (literal - 144) as u32, 9)
    }
}

/// Fixed-Huffman code for a length or end-of-block symbol (256-287). Symbols
/// 256-279 are 7-bit codes 0-23; symbols 280-287 are 8-bit codes 192-199.
fn fixed_symbol_code(symbol: u16) -> (u32, u32) {
    if symbol <= 279 {
        ((symbol - 256) as u32, 7)
    } else {
        (192 + (symbol - 280) as u32, 8)
    }
}

fn length_index(length: usize) -> usize {
    let mut index = 0;
    while index + 1 < LENGTH_BASE.len() && length >= LENGTH_BASE[index + 1] as usize {
        index += 1;
    }
    index
}

fn distance_index(distance: usize) -> usize {
    let mut index = 0;
    while index + 1 < DIST_BASE.len() && distance >= DIST_BASE[index + 1] as usize {
        index += 1;
    }
    index
}

const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_MATCH: usize = 258;
const MAX_CHAIN: usize = 128;

fn hash_at(data: &[u8], position: usize) -> Option<usize> {
    if position + 2 >= data.len() {
        return None;
    }
    let h = ((data[position] as u32) << 7)
        ^ ((data[position + 1] as u32) << 14)
        ^ (data[position + 2] as u32);
    Some(h as usize & (HASH_SIZE - 1))
}

/// Compress `data`, choosing the smaller of one fixed-Huffman block and a
/// stored-block encoding.
pub fn deflate(data: &[u8]) -> Vec<u8> {
    let huffman = deflate_fixed(data);
    let stored = deflate_stored(data);
    if stored.len() < huffman.len() {
        stored
    } else {
        huffman
    }
}

fn deflate_stored(data: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    if data.is_empty() {
        writer.value(1, 1);
        writer.value(0b00, 2);
        writer.align();
        writer.value(0, 16);
        writer.value(0xffff, 16);
        return writer.finish();
    }
    let mut offset = 0;
    while offset < data.len() {
        let end = (offset + 65535).min(data.len());
        let chunk = &data[offset..end];
        let last = end == data.len();
        writer.value(if last { 1 } else { 0 }, 1);
        writer.value(0b00, 2);
        writer.align();
        writer.value(chunk.len() as u32, 16);
        writer.value((!(chunk.len() as u32)) & 0xffff, 16);
        for &byte in chunk {
            writer.out.push(byte);
        }
        offset = end;
    }
    writer.finish()
}

fn deflate_fixed(data: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.value(1, 1);
    writer.value(0b01, 2);

    let mut head = vec![-1i64; HASH_SIZE];
    let mut prev = vec![-1i64; data.len().max(1)];

    let mut position = 0usize;
    while position < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if let Some(key) = hash_at(data, position) {
            let mut candidate = head[key];
            let mut tries = 0;
            let limit = (data.len() - position).min(MAX_MATCH);
            while candidate >= 0 && tries < MAX_CHAIN {
                let start = candidate as usize;
                let dist = position - start;
                if dist <= 32768 {
                    let mut length = 0;
                    while length < limit && data[start + length] == data[position + length] {
                        length += 1;
                    }
                    if length > best_len {
                        best_len = length;
                        best_dist = dist;
                        if length >= limit {
                            break;
                        }
                    }
                }
                candidate = prev[candidate as usize];
                tries += 1;
            }
        }

        if best_len >= 3 {
            let index = length_index(best_len);
            let (code, bits) = fixed_symbol_code(LENGTH_CODE[index]);
            writer.code(code, bits);
            writer.value((best_len - LENGTH_BASE[index] as usize) as u32, LENGTH_EXTRA[index]);
            let dindex = distance_index(best_dist);
            writer.code(dindex as u32, 5);
            writer.value((best_dist - DIST_BASE[dindex] as usize) as u32, DIST_EXTRA[dindex]);
            for step in 0..best_len {
                if let Some(key) = hash_at(data, position + step) {
                    prev[position + step] = head[key];
                    head[key] = position as i64 + step as i64;
                }
            }
            position += best_len;
        } else {
            let (code, bits) = fixed_literal_code(data[position] as u16);
            writer.code(code, bits);
            if let Some(key) = hash_at(data, position) {
                prev[position] = head[key];
                head[key] = position as i64;
            }
            position += 1;
        }
    }

    let (code, bits) = fixed_symbol_code(256);
    writer.code(code, bits);
    writer.finish()
}

/// Wrap a raw DEFLATE stream in a gzip member (RFC 1952).
pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);
    out.extend_from_slice(&deflate(data));
    out.extend_from_slice(&crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

/// Wrap a raw DEFLATE stream in a zlib stream (RFC 1950).
pub fn zlib(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.extend_from_slice(&[0x78, 0x9c]);
    out.extend_from_slice(&deflate(data));
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, bit_pos: 0 }
    }

    fn bits(&mut self, count: u32) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        let end = self.bit_pos + count as usize;
        if end > self.data.len() * 8 {
            return Err("Truncated DEFLATE stream".into());
        }
        let mut value = 0u32;
        for index in 0..count as usize {
            let position = self.bit_pos + index;
            let bit = (self.data[position / 8] >> (position % 8)) & 1;
            value |= (bit as u32) << index;
        }
        self.bit_pos = end;
        Ok(value)
    }

    fn align(&mut self) {
        self.bit_pos = (self.bit_pos + 7) / 8 * 8;
    }

    fn byte(&mut self) -> Result<u8, String> {
        let value = self.bits(8)?;
        Ok(value as u8)
    }
}

/// Canonical Huffman decoder built from code-length counts (the puff decode).
struct HuffmanTable {
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn new(lengths: &[u8]) -> Self {
        let max_bits = lengths.iter().copied().max().unwrap_or(0) as usize;
        let mut counts = vec![0u16; max_bits + 1];
        for &length in lengths {
            if length > 0 {
                counts[length as usize] += 1;
            }
        }
        let mut offsets = vec![0u16; max_bits + 2];
        for index in 1..=max_bits {
            offsets[index + 1] = offsets[index] + counts[index];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                symbols[offsets[length as usize] as usize] = symbol as u16;
                offsets[length as usize] += 1;
            }
        }
        HuffmanTable { counts, symbols }
    }

    fn decode(&self, reader: &mut BitReader) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for length in 1..self.counts.len() {
            code |= reader.bits(1)? as i32;
            let count = self.counts[length] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("Invalid Huffman code".into())
    }
}

const CORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_literal_table() -> HuffmanTable {
    let mut lengths = vec![0u8; 288];
    for index in 0..144 {
        lengths[index] = 8;
    }
    for index in 144..256 {
        lengths[index] = 9;
    }
    for index in 256..280 {
        lengths[index] = 7;
    }
    for index in 280..288 {
        lengths[index] = 8;
    }
    HuffmanTable::new(&lengths)
}

fn inflate_into(data: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let literals = fixed_literal_table();
    let distances = HuffmanTable::new(&vec![5u8; 30]);
    let mut reader = BitReader::new(data);
    loop {
        let last = reader.bits(1)?;
        let block_type = reader.bits(2)?;
        match block_type {
            0b00 => {
                reader.align();
                let len = reader.bits(16)? as usize;
                let _nlen = reader.bits(16)?;
                for _ in 0..len {
                    out.push(reader.byte()?);
                }
            }
            0b01 => {
                inflate_block(&mut reader, out, &literals, &distances)?;
            }
            0b10 => {
                let hlit = reader.bits(5)? as usize + 257;
                let hdist = reader.bits(5)? as usize + 1;
                let hclen = reader.bits(4)? as usize + 4;
                let mut code_lengths = [0u8; 19];
                for index in 0..hclen {
                    code_lengths[CORDER[index]] = reader.bits(3)? as u8;
                }
                let code_table = HuffmanTable::new(&code_lengths);
                let mut lengths = vec![0u8; hlit + hdist];
                let mut index = 0;
                while index < hlit + hdist {
                    let symbol = code_table.decode(&mut reader)?;
                    match symbol {
                        0..=15 => {
                            lengths[index] = symbol as u8;
                            index += 1;
                        }
                        16 => {
                            if index == 0 {
                                return Err("Repeat with no previous length".into());
                            }
                            let previous = lengths[index - 1];
                            let repeat = 3 + reader.bits(2)? as usize;
                            for _ in 0..repeat {
                                if index >= lengths.len() {
                                    return Err("Length code overruns the table".into());
                                }
                                lengths[index] = previous;
                                index += 1;
                            }
                        }
                        17 => {
                            let repeat = 3 + reader.bits(3)? as usize;
                            index += repeat;
                        }
                        18 => {
                            let repeat = 11 + reader.bits(7)? as usize;
                            index += repeat;
                        }
                        _ => return Err("Invalid code-length symbol".into()),
                    }
                }
                if index > hlit + hdist {
                    return Err("Code-length table overruns".into());
                }
                let literal_table = HuffmanTable::new(&lengths[..hlit]);
                let distance_table = HuffmanTable::new(&lengths[hlit..]);
                inflate_block(&mut reader, out, &literal_table, &distance_table)?;
            }
            _ => return Err("Invalid DEFLATE block type".into()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn inflate_block(
    reader: &mut BitReader,
    out: &mut Vec<u8>,
    literals: &HuffmanTable,
    distances: &HuffmanTable,
) -> Result<(), String> {
    loop {
        let symbol = literals.decode(reader)?;
        if symbol < 256 {
            out.push(symbol as u8);
        } else if symbol == 256 {
            return Ok(());
        } else {
            let index = length_index_from_symbol(symbol)?;
            let length =
                LENGTH_BASE[index] as usize + reader.bits(LENGTH_EXTRA[index])? as usize;
            let dsymbol = distances.decode(reader)? as usize;
            if dsymbol >= DIST_BASE.len() {
                return Err("Invalid distance symbol".into());
            }
            let dist = DIST_BASE[dsymbol] as usize + reader.bits(DIST_EXTRA[dsymbol])? as usize;
            if dist == 0 || dist > out.len() {
                return Err("Distance before start of output".into());
            }
            let start = out.len() - dist;
            for offset in 0..length {
                let byte = out[start + offset];
                out.push(byte);
            }
        }
    }
}

fn length_index_from_symbol(symbol: u16) -> Result<usize, String> {
    for (index, &code) in LENGTH_CODE.iter().enumerate() {
        if code == symbol {
            return Ok(index);
        }
    }
    Err("Invalid length symbol".into())
}

/// Decompress a raw DEFLATE stream.
pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    inflate_into(data, &mut out)?;
    Ok(out)
}

/// Decompress a gzip member, checking its CRC-32 and length.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b {
        return Err("Not a gzip member".into());
    }
    let mut offset = 10usize;
    let flags = data[3];
    if flags & 0x04 != 0 {
        if data.len() < offset + 2 {
            return Err("Truncated gzip FEXTRA".into());
        }
        let extra = u16::from_le_bytes([data[offset], data[offset + 1]]) as usize;
        offset += 2 + extra;
    }
    if flags & 0x08 != 0 {
        while data.get(offset).copied().unwrap_or(0) != 0 {
            offset += 1;
        }
        offset += 1;
    }
    if flags & 0x10 != 0 {
        while data.get(offset).copied().unwrap_or(0) != 0 {
            offset += 1;
        }
        offset += 1;
    }
    if flags & 0x02 != 0 {
        offset += 8;
    }
    if offset > data.len() - 8 {
        return Err("Truncated gzip member".into());
    }
    let inflated = inflate(&data[offset..data.len() - 8])?;
    let crc = u32::from_le_bytes([
        data[data.len() - 8],
        data[data.len() - 7],
        data[data.len() - 6],
        data[data.len() - 5],
    ]);
    if crc != crc32(&inflated) {
        return Err("gzip CRC-32 mismatch".into());
    }
    let stored_len = u32::from_le_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]) as usize;
    if stored_len != inflated.len() {
        return Err("gzip length mismatch".into());
    }
    Ok(inflated)
}

/// Decompress a zlib stream, checking its Adler-32.
pub fn zlib_inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("Not a zlib stream".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 {
        return Err("Unsupported zlib compression method".into());
    }
    if ((cmf as u16) << 8 | flg as u16) % 31 != 0 {
        return Err("zlib header check failed".into());
    }
    if flg & 0x20 != 0 {
        return Err("zlib PRESET dictionary unsupported".into());
    }
    let inflated = inflate(&data[2..data.len() - 4])?;
    let stored = u32::from_be_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]);
    if stored != adler32(&inflated) {
        return Err("zlib Adler-32 mismatch".into());
    }
    Ok(inflated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_and_adler32_known_values() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"abc"), 0x3524_41c2);
        assert_eq!(crc32(b"The quick brown fox jumps over the lazy dog"), 0x414f_a339);
        assert_eq!(adler32(b""), 1);
        assert_eq!(adler32(b"abc"), 0x024d_0127);
    }

    #[test]
    fn deflate_round_trips_text() {
        let text = "the quick brown fox jumps over the lazy dog".repeat(50);
        let compressed = deflate(text.as_bytes());
        let back = inflate(&compressed).unwrap();
        assert_eq!(back, text.as_bytes());
    }

    #[test]
    fn deflate_round_trips_incompressible() {
        let mut data = Vec::new();
        let mut state = 0x1234_5678u32;
        for _ in 0..5000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 24) as u8);
        }
        let compressed = deflate(&data);
        let back = inflate(&compressed).unwrap();
        assert_eq!(back, data);
    }

    #[test]
    fn deflate_actually_compresses_repeated_data() {
        let data = vec![0u8; 100_000];
        assert!(deflate(&data).len() < data.len() / 10);
    }

    #[test]
    fn gzip_and_zlib_round_trip() {
        let text = b"packaging round trip payload".repeat(20);
        let gz = gzip(text.as_slice());
        assert_eq!(gunzip(&gz).unwrap(), text.as_slice());
        let zl = zlib(text.as_slice());
        assert_eq!(zlib_inflate(&zl).unwrap(), text.as_slice());
    }

    #[test]
    fn empty_input_round_trips() {
        assert_eq!(inflate(&deflate(b"")).unwrap(), Vec::<u8>::new());
        assert_eq!(gunzip(&gzip(b"")).unwrap(), Vec::<u8>::new());
    }
}