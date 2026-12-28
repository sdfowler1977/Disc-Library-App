//! DEFLATE (RFC 1951) inside the zlib container (RFC 1950), written from
//! scratch for the OpenEXR image-sequence exporter.
//!
//! OpenEXR stores every ZIPS, ZIP and PXR24 pixel block as a zlib stream, so
//! the exporter needs a real compressor and a real decompressor: the writer
//! produces them and the probe action reads files other tools wrote. Both
//! directions are complete. The compressor matches with LZ77 over a 32 KiB
//! window with lazy matching and emits one dynamic-Huffman block, falling back
//! to a fixed-Huffman block when the code lengths would not fit in 15 bits and
//! to a stored block when neither pays. The decompressor decodes stored, fixed
//! and dynamic blocks and verifies the Adler-32 trailer.
//!
//! No third-party crate is involved: the whole codec is integer and bit
//! arithmetic over byte slices.

/// Smallest length the matcher may encode as a length/distance pair.
const MIN_MATCH: usize = 3;
/// Longest match the format can express.
const MAX_MATCH: usize = 258;
/// The sliding window is 32 KiB.
const WINDOW_SIZE: usize = 32768;
/// Hash table size for the 3-byte prefix index.
const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
/// Chain probes per position; bounded so a worst-case image stays linear.
const MAX_CHAIN: u32 = 128;
/// Below this match length a longer match one position later wins.
const GOOD_LENGTH: usize = 8;
/// The code-length code's symbol order (RFC 1951 section 3.2.7).
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
/// Length base values indexed by the RFC 1951 length codes.
const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
/// Extra length bits indexed by the RFC 1951 length codes.
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Distance base values indexed by the RFC 1951 distance codes.
const DISTANCE_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
/// Extra distance bits indexed by the RFC 1951 distance codes.
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

/// The Adler-32 checksum the zlib container ends with.
pub fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// Compress `data` into a zlib stream.
pub fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let cmf: u8 = 0x78;
    let mut flg: u8 = 0;
    while (((cmf as u16) << 8) | u16::from(flg)) % 31 != 0 {
        flg = flg.wrapping_add(1);
    }
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.push(cmf);
    out.push(flg);
    write_deflate(data, &mut out);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Expand a zlib stream, refusing anything that is not one.
pub fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("the zlib stream is too short to carry a header".to_owned());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 {
        return Err(format!(
            "the zlib stream uses compression method {:#04x}",
            cmf & 0x0f
        ));
    }
    if ((cmf as u16) << 8 | u16::from(flg)) % 31 != 0 {
        return Err("the zlib header check bits do not match".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("the zlib stream carries a preset dictionary this exporter does not read".to_owned());
    }
    let stored = u32::from_be_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]);
    let mut reader = BitReader::new(&data[2..data.len() - 4]);
    let mut out = Vec::new();
    inflate(&mut reader, &mut out)?;
    let checksum = adler32(&out);
    if checksum != stored {
        return Err(format!(
            "the zlib stream checksum is {stored:#010x} but the decoded bytes give {checksum:#010x}"
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Compressor
// ---------------------------------------------------------------------------

/// One literal, or one length/distance pair.
struct Token {
    /// A literal byte, or `257 + length code` for a match.
    symbol: u16,
    /// Extra bits that follow the length code.
    extra: u32,
    /// Zero for a literal, otherwise the raw distance.
    distance: u32,
}

fn hash_of(bytes: &[u8], at: usize) -> usize {
    let value =
        u32::from(bytes[at]) | (u32::from(bytes[at + 1]) << 8) | (u32::from(bytes[at + 2]) << 16);
    (value.wrapping_mul(0x1544_4257) >> (32 - HASH_BITS)) as usize
}

/// Encode `data` as a raw DEFLATE stream, choosing the cheapest block type.
fn write_deflate(data: &[u8], out: &mut Vec<u8>) {
    if data.is_empty() {
        out.push(0x01);
        out.extend_from_slice(&[0x00, 0x00, 0xff, 0xff]);
        return;
    }
    let tokens = match_tokens(data);
    let dynamic = encode_dynamic_block(&tokens);
    let fixed = encode_fixed_block(&tokens);
    let stored = encode_stored_block(data);
    let best = [dynamic, fixed, stored]
        .into_iter()
        .filter(|block| !block.is_empty())
        .min_by_key(|block| block.len())
        .unwrap_or_default();
    out.extend_from_slice(&best);
}

fn match_tokens(data: &[u8]) -> Vec<Token> {
    let n = data.len();
    let mut head = vec![usize::MAX; HASH_SIZE];
    let mut prev = vec![usize::MAX; n];
    for i in 0..n.saturating_sub(MIN_MATCH - 1) {
        let slot = hash_of(data, i);
        prev[i] = head[slot];
        head[slot] = i;
    }
    let mut tokens = Vec::with_capacity(n / 2 + 16);
    let mut i = 0usize;
    while i < n {
        let (best_length, best_distance) = longest_match(data, i, &head, &prev);
        // Lazy matching: when the next position starts a clearly better match
        // and this one is short, spend a literal instead.
        if best_length >= MIN_MATCH && best_length < GOOD_LENGTH {
            let (next_length, _) = longest_match(data, i + 1, &head, &prev);
            if next_length > best_length {
                tokens.push(Token { symbol: u16::from(data[i]), extra: 0, distance: 0 });
                i += 1;
                continue;
            }
        }
        if best_length >= MIN_MATCH {
            let code = length_code(best_length);
            tokens.push(Token {
                symbol: u16::try_from(257 + code).unwrap_or(257),
                extra: u32::try_from(best_length - LENGTH_BASE[code]).unwrap_or(0),
                distance: u32::try_from(best_distance).unwrap_or(1),
            });
            i += best_length;
        } else {
            tokens.push(Token { symbol: u16::from(data[i]), extra: 0, distance: 0 });
            i += 1;
        }
    }
    tokens
}

fn longest_match(data: &[u8], at: usize, head: &[usize], prev: &[usize]) -> (usize, usize) {
    if at + MIN_MATCH > data.len() {
        return (0, 0);
    }
    let mut candidate = head[hash_of(data, at)];
    let mut best_length = 0usize;
    let mut best_distance = 0usize;
    let limit = (at + MAX_MATCH).min(data.len());
    let mut probes = 0u32;
    while candidate != usize::MAX && probes < MAX_CHAIN {
        // The hash index is built over the whole input, so a bucket can hold a
        // position past `at`; those cannot be the source of a match here.
        if candidate >= at {
            candidate = prev[candidate];
            continue;
        }
        probes += 1;
        if candidate < at.saturating_sub(WINDOW_SIZE) {
            break;
        }
        if data[candidate] == data[at]
            && data[candidate + 1] == data[at + 1]
            && data[candidate + 2] == data[at + 2]
        {
            let mut length = 3usize;
            while at + length < limit && data[candidate + length] == data[at + length] {
                length += 1;
            }
            if length > best_length {
                best_length = length;
                best_distance = at - candidate;
                if length >= MAX_MATCH {
                    break;
                }
            }
        }
        candidate = prev[candidate];
    }
    (best_length, best_distance)
}

fn length_code(length: usize) -> usize {
    for index in (0..LENGTH_BASE.len()).rev() {
        if length >= LENGTH_BASE[index] {
            return index;
        }
    }
    0
}

fn distance_code(distance: usize) -> usize {
    for index in (0..DISTANCE_BASE.len()).rev() {
        if distance >= DISTANCE_BASE[index] {
            return index;
        }
    }
    0
}

/// A final block with the fixed Huffman tables, which always fit in 15 bits.
fn encode_fixed_block(tokens: &[Token]) -> Vec<u8> {
    let literal = Huffman::fixed_literal();
    let distance = Huffman::fixed_distance();
    let mut writer = BitWriter::new();
    writer.write_bits(1, 1); // BFINAL
    writer.write_bits(1, 2); // BTYPE = fixed
    write_tokens(&mut writer, &literal, &distance, tokens);
    writer.finish()
}

/// A final block with dynamic Huffman tables.
fn encode_dynamic_block(tokens: &[Token]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    let mut literal_counts = literal_frequencies(tokens);
    let distance_counts = distance_frequencies(tokens);
    // The end-of-block symbol is always emitted, so it always needs a code.
    literal_counts[256] = 1;
    let literal = match Huffman::from_frequencies(&literal_counts) {
        Some(table) => table,
        None => return Vec::new(),
    };
    let distance = match Huffman::from_frequencies(&distance_counts) {
        Some(table) => table,
        None => return Vec::new(),
    };
    let code_lengths = code_length_lengths(&literal.lengths, &distance.lengths);
    let code_table = match Huffman::from_lengths(&code_lengths) {
        Some(table) => table,
        None => return Vec::new(),
    };
    let mut hlit = 286;
    while hlit > 257 && literal.lengths[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = distance.lengths.len();
    while hdist > 1 && distance.lengths[hdist - 1] == 0 {
        hdist -= 1;
    }
    if hdist < 1 {
        hdist = 1;
    }
    let mut hclen = 19;
    while hclen > 4 && code_table.lengths[CODE_LENGTH_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }
    writer.write_bits(1, 1); // BFINAL
    writer.write_bits(2, 2); // BTYPE = dynamic
    writer.write_bits((hlit - 257) as u32, 5);
    writer.write_bits((hdist - 1) as u32, 5);
    writer.write_bits((hclen - 4) as u32, 4);
    for index in 0..hclen {
        writer.write_bits(u32::from(code_table.lengths[CODE_LENGTH_ORDER[index]]), 3);
    }
    // The decoder rebuilds exactly hlit + hdist lengths, so the table is
    // emitted over the trimmed slices and not over the full 286 + 30 arrays.
    let combined: Vec<u16> = literal
        .lengths[..hlit]
        .iter()
        .copied()
        .chain(distance.lengths[..hdist].iter().copied())
        .collect();
    write_run_lengths(&mut writer, &code_table, &combined);
    write_tokens(&mut writer, &literal, &distance, tokens);
    writer.finish()
}

/// Count the symbols the literal/length table carries. A match contributes its
/// length code here as well as its distance code in the other table, so this
/// counts every token by symbol and ignores the distance entirely.
fn literal_frequencies(tokens: &[Token]) -> Vec<u32> {
    let mut frequency = vec![0u32; 286];
    for token in tokens {
        let symbol = usize::from(token.symbol);
        if symbol < frequency.len() {
            frequency[symbol] += 1;
        }
    }
    frequency
}

/// Count the distance codes the match tokens use.
fn distance_frequencies(tokens: &[Token]) -> Vec<u32> {
    let mut frequency = vec![0u32; 30];
    for token in tokens {
        if token.distance == 0 {
            continue;
        }
        let symbol = distance_code(token.distance as usize);
        if symbol < frequency.len() {
            frequency[symbol] += 1;
        }
    }
    frequency
}

fn write_tokens(
    writer: &mut BitWriter,
    literal: &Huffman,
    distance: &Huffman,
    tokens: &[Token],
) {
    for token in tokens {
        literal.write(writer, token.symbol as usize);
        if token.distance == 0 {
            continue;
        }
        let code = token.symbol as usize - 257;
        writer.write_bits(token.extra, LENGTH_EXTRA[code]);
        let distance_code = distance_code(token.distance as usize);
        distance.write(writer, distance_code);
        let base = DISTANCE_BASE[distance_code];
        writer.write_bits(
            u32::try_from((token.distance as usize).saturating_sub(base)).unwrap_or(0),
            DISTANCE_EXTRA[distance_code],
        );
    }
    literal.write(writer, 256);
}

/// Emit the combined code-length table with the 16/17/18 repeat codes.
fn write_run_lengths(writer: &mut BitWriter, code_table: &Huffman, lengths: &[u16]) {
    let mut index = 0usize;
    while index < lengths.len() {
        let length = lengths[index];
        let mut run = 1usize;
        while index + run < lengths.len() && lengths[index + run] == length {
            run += 1;
        }
        index += run;
        if length == 0 {
            let mut remaining = run;
            // Code 18 carries seven extra bits, so one emission covers at most
            // 138 zeros; anything longer has to be split.
            while remaining >= 11 {
                let take = remaining.min(138);
                code_table.write(writer, 18);
                writer.write_bits(u32::try_from(take - 11).unwrap_or(0), 7);
                remaining -= take;
            }
            while remaining >= 3 {
                let take = remaining.min(10);
                code_table.write(writer, 17);
                writer.write_bits(u32::try_from(take - 3).unwrap_or(0), 3);
                remaining -= take;
            }
            for _ in 0..remaining {
                code_table.write(writer, 0);
            }
            continue;
        }
        code_table.write(writer, usize::from(length));
        let mut remaining = run - 1;
        while remaining >= 3 {
            let take = remaining.min(6);
            code_table.write(writer, 16);
            writer.write_bits(u32::try_from(take - 3).unwrap_or(0), 2);
            remaining -= take;
        }
        for _ in 0..remaining {
            code_table.write(writer, usize::from(length));
        }
    }
}

/// A final stored block, the fallback when compression does not pay.
fn encode_stored_block(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    let mut offset = 0usize;
    loop {
        let take = (data.len() - offset).min(65535);
        let last = offset + take >= data.len();
        out.push(u8::from(last));
        out.extend_from_slice(&(take as u16).to_le_bytes());
        out.extend_from_slice(&(!(take as u16)).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + take]);
        offset += take;
        if last {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Huffman tables
// ---------------------------------------------------------------------------

/// A canonical Huffman table: code lengths plus the codes themselves.
struct Huffman {
    lengths: Vec<u16>,
    codes: Vec<u32>,
}

impl Huffman {
    fn from_lengths(lengths: &[u16]) -> Option<Huffman> {
        if lengths.iter().all(|&length| length == 0) {
            return None;
        }
        if lengths.iter().any(|&length| u16::from(length) > 15) {
            return None;
        }
        let codes = canonical_codes(lengths);
        Some(Huffman { lengths: lengths.to_vec(), codes })
    }

    /// Canonical tables whose code lengths fit in 15 bits, raising the least
    /// frequent symbol until they do.
    fn from_frequencies(frequency: &[u32]) -> Option<Huffman> {
        let mut frequencies = frequency.to_vec();
        for _ in 0..4096 {
            let lengths = tree_lengths(&frequencies);
            if let Some(table) = Huffman::from_lengths(&lengths) {
                return Some(table);
            }
            let target = (0..frequencies.len())
                .filter(|&index| frequencies[index] > 0)
                .min_by_key(|&index| (frequencies[index], index))?;
            frequencies[target] += 1;
        }
        None
    }

    fn fixed_literal() -> Huffman {
        let mut lengths = vec![0u16; 288];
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
        Huffman::from_lengths(&lengths).expect("the fixed literal table always fits")
    }

    fn fixed_distance() -> Huffman {
        Huffman::from_lengths(&vec![5u16; 30]).expect("the fixed distance table always fits")
    }

    fn write(&self, writer: &mut BitWriter, symbol: usize) {
        let length = u32::from(self.lengths[symbol]);
        let code = self.codes[symbol];
        for bit in (0..length).rev() {
            writer.write_bits((code >> bit) & 1, 1);
        }
    }
}

/// The code-length code's own lengths. Symbols 16 to 18 are always available
/// so the repeat codes can be emitted even when a table happens to use none of
/// the lengths they stand for.
fn code_length_lengths(literal_lengths: &[u16], distance_lengths: &[u16]) -> Vec<u16> {
    let mut frequency = [0u32; 19];
    let mut zero = false;
    for length in literal_lengths.iter().chain(distance_lengths.iter()) {
        let value = u16::from(*length) as usize;
        if value == 0 {
            zero = true;
        } else if value < 16 {
            frequency[value] = 1;
        }
    }
    if zero {
        frequency[0] = 1;
    }
    frequency[16] = 1;
    frequency[17] = 1;
    frequency[18] = 1;
    tree_lengths(&frequency)
}

/// Canonical code lengths from symbol frequencies, or all zeros when nothing
/// is used. A single used symbol gets a one-bit code, which the format needs.
fn tree_lengths(frequency: &[u32]) -> Vec<u16> {
    let count = frequency.len();
    let mut lengths = vec![0u16; count];
    let used: Vec<usize> = (0..count).filter(|&index| frequency[index] > 0).collect();
    match used.len() {
        0 => return lengths,
        1 => {
            lengths[used[0]] = 1;
            return lengths;
        }
        _ => {}
    }
    // Merge the two lightest nodes until one tree remains, recording the
    // children so the depths can be read back off the finished tree. Leaf
    // nodes keep their symbol index and internal nodes are placed above every
    // symbol, so the two never collide.
    let mut weight = vec![0u64; count * 2];
    let mut left = vec![usize::MAX; count * 2];
    let mut right = vec![usize::MAX; count * 2];
    for &index in used.iter() {
        weight[index] = u64::from(frequency[index]);
    }
    let mut pool: Vec<usize> = used.clone();
    pool.sort_unstable_by_key(|&index| (weight[index], index));
    let mut cursor = count;
    while pool.len() > 1 {
        let first = pool.remove(0);
        let second = pool.remove(0);
        let total = weight[first] + weight[second];
        let slot = cursor;
        cursor += 1;
        weight[slot] = total;
        left[slot] = first;
        right[slot] = second;
        let position = pool.iter().position(|&index| weight[index] > total).unwrap_or(pool.len());
        pool.insert(position, slot);
    }
    if cursor == 0 {
        return lengths;
    }
    let root = cursor - 1;
    let mut stack = vec![(root, 0u16)];
    while let Some((node, depth)) = stack.pop() {
        if left[node] == usize::MAX && right[node] == usize::MAX {
            lengths[node] = depth.max(1);
            continue;
        }
        if left[node] != usize::MAX {
            stack.push((left[node], depth + 1));
        }
        if right[node] != usize::MAX {
            stack.push((right[node], depth + 1));
        }
    }
    lengths
}

/// Canonical codes for every symbol under `lengths`, assigned in order of
/// increasing length and, within a length, in order of increasing symbol.
fn canonical_codes(lengths: &[u16]) -> Vec<u32> {
    let longest = lengths.iter().fold(0usize, |acc, &value| acc.max(u16::from(value) as usize));
    let mut counts = vec![0u32; longest + 1];
    for &length in lengths {
        if length > 0 {
            counts[u16::from(length) as usize] += 1;
        }
    }
    let mut next = vec![0u32; longest + 1];
    let mut code = 0u32;
    for length in 1..=longest {
        code = (code + counts[length - 1]) << 1;
        next[length] = code;
    }
    let mut codes = vec![0u32; lengths.len()];
    for (symbol, &length) in lengths.iter().enumerate() {
        if length > 0 {
            let index = u16::from(length) as usize;
            codes[symbol] = next[index];
            next[index] += 1;
        }
    }
    codes
}

// ---------------------------------------------------------------------------
// Bit plumbing
// ---------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    accumulator: u32,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { out: Vec::new(), accumulator: 0, bits: 0 }
    }

    fn write_bits(&mut self, value: u32, count: u32) {
        self.accumulator |= value << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.out.push((self.accumulator & 0xff) as u8);
            self.accumulator >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.accumulator & 0xff) as u8);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    accumulator: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0, accumulator: 0, bits: 0 }
    }

    fn bits(&mut self, count: u32) -> Result<u32, String> {
        while self.bits < count {
            if self.position >= self.data.len() {
                return Err("the DEFLATE stream ends in the middle of a code".to_owned());
            }
            self.accumulator |= u64::from(self.data[self.position]) << self.bits;
            self.position += 1;
            self.bits += 8;
        }
        let value = (self.accumulator & ((1u64 << count) - 1)) as u32;
        self.accumulator >>= count;
        self.bits -= count;
        Ok(value)
    }

    fn bit(&mut self) -> Result<u32, String> {
        self.bits(1)
    }

    /// Discard the buffered bits so the next read starts on a byte boundary.
    fn align(&mut self) {
        let pad = self.bits % 8;
        self.accumulator >>= pad;
        self.bits -= pad;
    }
}

/// A canonical decoding table in the shape the bit-by-bit decoder wants.
struct DecodeTable {
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

fn decode_table(lengths: &[u16]) -> DecodeTable {
    let longest = lengths.iter().fold(0usize, |acc, &value| acc.max(u16::from(value) as usize));
    let mut counts = vec![0u16; longest + 1];
    for &length in lengths {
        if length > 0 {
            counts[u16::from(length) as usize] += 1;
        }
    }
    let mut offsets = vec![0usize; longest + 2];
    for length in 1..=longest {
        offsets[length + 1] = offsets[length] + usize::from(counts[length]);
    }
    let mut symbols = vec![0u16; offsets[longest + 1]];
    for (symbol, &length) in lengths.iter().enumerate() {
        if length > 0 {
            let index = u16::from(length) as usize;
            symbols[offsets[index]] = u16::try_from(symbol).unwrap_or(u16::MAX);
            offsets[index] += 1;
        }
    }
    DecodeTable { counts, symbols }
}

fn read_symbol(reader: &mut BitReader, table: &DecodeTable) -> Result<u16, String> {
    let mut code: i32 = 0;
    let mut first: i32 = 0;
    let mut index: i32 = 0;
    for length in 1..table.counts.len() {
        code |= reader.bit()? as i32;
        let count = i32::from(table.counts[length]);
        if code - first < count {
            let slot = usize::try_from(index + (code - first))
                .map_err(|_| "the DEFLATE stream reads a symbol slot out of range".to_owned())?;
            return Ok(*table.symbols.get(slot).ok_or("the symbol table is short")?);
        }
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    Err("the DEFLATE stream carries a code the tables do not know".to_owned())
}

fn inflate(reader: &mut BitReader, out: &mut Vec<u8>) -> Result<(), String> {
    loop {
        let last = reader.bit()?;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.align();
                if reader.position + 4 > reader.data.len() {
                    return Err("the stored block header is truncated".to_owned());
                }
                let length = u16::from_le_bytes([
                    reader.data[reader.position],
                    reader.data[reader.position + 1],
                ]) as usize;
                reader.position += 4;
                if reader.position + length > reader.data.len() {
                    return Err("the stored block body is truncated".to_owned());
                }
                out.extend_from_slice(&reader.data[reader.position..reader.position + length]);
                reader.position += length;
            }
            1 => {
                let literal = decode_table(&fixed_literal_lengths());
                let distance = decode_table(&fixed_distance_lengths());
                inflate_block(reader, out, &literal, &distance)?;
            }
            2 => {
                let hlit = reader.bits(5)? as usize + 257;
                let hdist = reader.bits(5)? as usize + 1;
                let hclen = reader.bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("the block header declares more codes than the format allows".to_owned());
                }
                let mut code_lengths = [0u16; 19];
                for index in 0..hclen {
                    code_lengths[CODE_LENGTH_ORDER[index]] = reader.bits(3)? as u16;
                }
                let code_table = decode_table(&code_lengths);
                let mut lengths = vec![0u16; hlit + hdist];
                let mut index = 0usize;
                while index < hlit + hdist {
                    let symbol = read_symbol(reader, &code_table)?;
                    match symbol {
                        0..=15 => {
                            lengths[index] = u16::from(symbol);
                            index += 1;
                        }
                        16 => {
                            if index == 0 {
                                return Err("a repeat code appears before any length".to_owned());
                            }
                            let previous = lengths[index - 1];
                            let repeat = 3 + reader.bits(2)? as usize;
                            for _ in 0..repeat {
                                if index >= lengths.len() {
                                    return Err("the code lengths run past the block header".to_owned());
                                }
                                lengths[index] = previous;
                                index += 1;
                            }
                        }
                        17 => {
                            let repeat = 3 + reader.bits(3)? as usize;
                            for _ in 0..repeat {
                                if index >= lengths.len() {
                                    return Err("the code lengths run past the block header".to_owned());
                                }
                                lengths[index] = 0;
                                index += 1;
                            }
                        }
                        _ => {
                            let repeat = 11 + reader.bits(7)? as usize;
                            for _ in 0..repeat {
                                if index >= lengths.len() {
                                    return Err("the code lengths run past the block header".to_owned());
                                }
                                lengths[index] = 0;
                                index += 1;
                            }
                        }
                    }
                }
                let literal = decode_table(&lengths[..hlit]);
                let distance = decode_table(&lengths[hlit..]);
                inflate_block(reader, out, &literal, &distance)?;
            }
            _ => return Err("the DEFLATE stream reserves block type 3".to_owned()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn inflate_block(
    reader: &mut BitReader,
    out: &mut Vec<u8>,
    literal: &DecodeTable,
    distance: &DecodeTable,
) -> Result<(), String> {
    loop {
        let symbol = read_symbol(reader, literal)?;
        if symbol < 256 {
            out.push(symbol as u8);
            continue;
        }
        if symbol == 256 {
            return Ok(());
        }
        // Length symbols 257..285 index LENGTH_BASE from the top.
        let code = usize::from(symbol) - 257;
        if code >= LENGTH_BASE.len() {
            return Err("the length code is out of range".to_owned());
        }
        let length = LENGTH_BASE[code] + reader.bits(LENGTH_EXTRA[code])? as usize;
        let distance_symbol = read_symbol(reader, distance)?;
        let distance_index = usize::from(distance_symbol);
        if distance_index >= DISTANCE_BASE.len() {
            return Err("the distance code is out of range".to_owned());
        }
        let distance = DISTANCE_BASE[distance_index] + reader.bits(DISTANCE_EXTRA[distance_index])? as usize;
        if distance > out.len() {
            return Err("a match reaches before the start of the block".to_owned());
        }
        let start = out.len() - distance;
        for offset in 0..length {
            let byte = out[start + offset];
            out.push(byte);
        }
    }
}

fn fixed_literal_lengths() -> Vec<u16> {
    let mut lengths = vec![0u16; 288];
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
    lengths
}

fn fixed_distance_lengths() -> Vec<u16> {
    vec![5u16; 30]
}
