//! JPEG XL picture coding (ISO/IEC 18181).
//!
//! The module owns a complete write and read path for the modular picture
//! coding mode: the codestream signature, the image size and metadata, the
//! frame header, the table of contents, the meta adaptive tree, the entropy
//! coded sample data and the prefix histogram that carries it. Frames are
//! written as raw codestreams and read back from raw codestreams or from an
//! ISO base media container.
//!
//! Colour and any auxiliary channel are carried as separate full resolution
//! planes. A gradient predictor turns each plane into residuals, and the
//! residuals are prefix coded. Lossless coding reproduces the input samples
//! exactly; lossy coding first quantises the samples to a step derived from the
//! requested quality.

use serde_json::{json, Value};
use std::path::PathBuf;

/// The name of the operation this module serves.
pub const OPERATION_NAME: &str = "jpeg_xl_sequence_export";

/// Bit depths the coder carries.
pub const BIT_DEPTHS: [u32; 4] = [8, 10, 12, 16];

/// The longest prefix code the format allows.
const MAX_CODE_BITS: usize = 15;

/// The codestream signature: the bytes `FF 0A`.
const CODESTREAM_SIGNATURE: u32 = 0x0AFF;

// ---------------------------------------------------------------------------
// Bit stream
// ---------------------------------------------------------------------------

/// Writes bits into a byte stream. JPEG XL fills every byte from its least
/// significant bit upward, so the first bit written lands in bit zero.
pub struct BitWriter {
    out: Vec<u8>,
    buffer: u64,
    used: u32,
}

impl BitWriter {
    /// An empty writer.
    pub fn new() -> BitWriter {
        BitWriter {
            out: Vec::new(),
            buffer: 0,
            used: 0,
        }
    }

    /// Appends the low `count` bits of `value`, least significant bit first.
    pub fn write_bits(&mut self, value: u64, count: u32) {
        let mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        self.buffer |= (value & mask) << self.used;
        self.used += count;
        while self.used >= 8 {
            self.out.push((self.buffer & 0xff) as u8);
            self.buffer >>= 8;
            self.used -= 8;
        }
    }

    /// Appends one bit.
    pub fn write_bool(&mut self, value: bool) {
        self.write_bits(u64::from(value), 1);
    }

    /// Fills the rest of the current byte with zeros.
    pub fn pad_to_byte(&mut self) {
        if self.used > 0 {
            self.out.push((self.buffer & 0xff) as u8);
            self.buffer = 0;
            self.used = 0;
        }
    }

    /// The number of bits written so far.
    #[cfg(test)]
    pub fn position(&self) -> usize {
        self.out.len() * 8 + self.used as usize
    }

    /// Ends the stream on a byte boundary and returns it.
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.pad_to_byte();
        self.out
    }

    /// The four alternatives a `U32` field may take.
    fn write_u32(&mut self, value: u32, options: [(u32, u32); 4]) -> Result<(), String> {
        for (selector, (offset, bits)) in options.into_iter().enumerate() {
            let fits = if bits == 0 {
                value == offset
            } else {
                value >= offset && value - offset < (1u32 << bits)
            };
            if fits {
                self.write_bits(selector as u64, 2);
                if bits > 0 {
                    self.write_bits(u64::from(value - offset), bits);
                }
                return Ok(());
            }
        }
        Err(format!("the value {value} does not fit a U32 field"))
    }

    /// Writes a `U64` field.
    fn write_u64(&mut self, value: u64) {
        if value == 0 {
            self.write_bits(0, 2);
        } else if value <= 16 {
            self.write_bits(1, 2);
            self.write_bits(value - 1, 4);
        } else if value <= 272 {
            self.write_bits(2, 2);
            self.write_bits(value - 17, 8);
        } else {
            self.write_bits(3, 2);
            self.write_bits(value & 0xfff, 12);
            let mut rest = value >> 12;
            let mut shift = 12u32;
            loop {
                if shift >= 60 {
                    self.write_bits(1, 1);
                    self.write_bits(rest & 0xf, 4);
                    return;
                }
                let chunk = rest & 0xff;
                rest >>= 8;
                if rest == 0 {
                    self.write_bits(0, 1);
                    return;
                }
                self.write_bits(1, 1);
                self.write_bits(chunk, 8);
                shift += 8;
            }
        }
    }

    /// Writes a length prefixed name.
    fn write_name(&mut self, name: &str) -> Result<(), String> {
        let bytes = name.as_bytes();
        self.write_u32(
            bytes.len() as u32,
            [(0, 0), (0, 4), (16, 5), (48, 10)],
        )?;
        for &byte in bytes {
            self.write_bits(u64::from(byte), 8);
        }
        Ok(())
    }
}

/// Reads bits from a byte stream, least significant bit of each byte first.
#[cfg(test)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[cfg(test)]
impl<'a> BitReader<'a> {
    /// A reader over `data`.
    pub fn new(data: &'a [u8]) -> BitReader<'a> {
        BitReader { data, pos: 0 }
    }

    /// Reads `count` bits, least significant bit first.
    pub fn read_bits(&mut self, count: u32) -> Result<u32, String> {
        let mut value = 0u32;
        for index in 0..count {
            let at = self.pos + index as usize;
            let byte = *self
                .data
                .get(at / 8)
                .ok_or_else(|| "the codestream ended in the middle of a field".to_owned())?;
            value |= (((byte >> (at % 8)) & 1) as u32) << index;
        }
        self.pos += count as usize;
        Ok(value)
    }

    /// Reads one bit.
    pub fn read_bool(&mut self) -> Result<bool, String> {
        Ok(self.read_bits(1)? != 0)
    }

    /// The number of bits consumed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Moves to the next byte boundary.
    pub fn skip_to_byte(&mut self) {
        self.pos = (self.pos + 7) / 8 * 8;
    }

    /// The four alternatives a `U32` field may take.
    fn read_u32(&mut self, options: [(u32, u32); 4]) -> Result<u32, String> {
        let selector = self.read_bits(2)? as usize;
        let (offset, bits) = options[selector];
        if bits == 0 {
            Ok(offset)
        } else {
            Ok(offset.wrapping_add(self.read_bits(bits)?))
        }
    }

    /// Reads a `U64` field.
    fn read_u64(&mut self) -> Result<u64, String> {
        match self.read_bits(2)? {
            0 => Ok(0),
            1 => Ok(u64::from(self.read_bits(4)?) + 1),
            2 => Ok(u64::from(self.read_bits(8)?) + 17),
            _ => {
                let mut value = u64::from(self.read_bits(12)?);
                let mut shift = 12u32;
                while self.read_bits(1)? == 1 {
                    if shift == 60 {
                        value |= u64::from(self.read_bits(4)?) << shift;
                        break;
                    }
                    value |= u64::from(self.read_bits(8)?) << shift;
                    shift += 8;
                }
                Ok(value)
            }
        }
    }

    /// Reads a length prefixed name.
    fn read_name(&mut self) -> Result<String, String> {
        let len = self.read_u32([(0, 0), (0, 4), (16, 5), (48, 10)])? as usize;
        let mut bytes = vec![0u8; len];
        for byte in &mut bytes {
            *byte = self.read_bits(8)? as u8;
        }
        String::from_utf8(bytes).map_err(|_| "a name was not valid UTF-8".to_owned())
    }
}

/// Packs a signed value the way the format does: even for non negative, odd
/// negative.
fn pack_signed(value: i64) -> u32 {
    if value < 0 {
        ((-value) * 2 - 1) as u32
    } else {
        (value * 2) as u32
    }
}

/// Unpacks a value packed by [`pack_signed`].
#[cfg(test)]
fn unpack_signed(value: u32) -> i32 {
    ((value >> 1) as i32) ^ -((value & 1) as i32)
}

// ---------------------------------------------------------------------------
// Prefix code
// ---------------------------------------------------------------------------

/// A complete canonical prefix code over a fixed alphabet. Each table slot
/// carries the symbol together with the length of the code that owns it.
struct PrefixCode {
    #[cfg(test)]
    table: Vec<(u32, u8)>,
    #[cfg(test)]
    table_bits: usize,
}

impl PrefixCode {
    /// Builds the code from one code length per symbol. A zero length leaves a
    /// symbol out of the code.
    fn new(lengths: &[u8]) -> Result<PrefixCode, String> {
        let symbols: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        if symbols.is_empty() {
            return Err("a prefix code needs at least one symbol".to_owned());
        }
        let table_bits = lengths
            .iter()
            .map(|&l| l as usize)
            .max()
            .unwrap_or(1)
            .max(1)
            .min(MAX_CODE_BITS);
        if lengths.iter().any(|&l| l as usize > table_bits) {
            return Err("a prefix code is longer than the format allows".to_owned());
        }
        let size = 1usize << table_bits;
        let mut table = vec![(u32::MAX, 0u8); size];
        let mut code = 0u32;
        let mut previous = 0u8;
        let mut ordered: Vec<(u8, usize)> = symbols.iter().map(|&s| (lengths[s], s)).collect();
        ordered.sort_unstable();
        for &(length, symbol) in &ordered {
            if length > previous {
                code <<= length - previous;
                previous = length;
            }
            let start = (code << (table_bits - length as usize)) as usize;
            let span = 1usize << (table_bits - length as usize);
            if start + span > size {
                return Err("the prefix code does not fit the decode table".to_owned());
            }
            for slot in &mut table[start..start + span] {
                *slot = (symbol as u32, length);
            }
            code += 1;
        }
        // A complete code fills the whole table.
        if table.iter().any(|&(slot, _)| slot == u32::MAX) {
            return Err("the prefix code is not complete".to_owned());
        }
        Ok(PrefixCode {
            #[cfg(test)]
            table,
            #[cfg(test)]
            table_bits,
        })
    }

    /// The code of `symbol` under this code, most significant bit first.
    fn code_of(&self, lengths: &[u8], symbol: usize) -> u32 {
        let mut code = 0u32;
        let mut previous = 0u8;
        let mut ordered: Vec<(u8, usize)> = (0..lengths.len())
            .filter(|&s| lengths[s] > 0)
            .map(|s| (lengths[s], s))
            .collect();
        ordered.sort_unstable();
        for &(other_length, other) in &ordered {
            if other_length > previous {
                code <<= other_length - previous;
                previous = other_length;
            }
            if other == symbol {
                return code;
            }
            code += 1;
        }
        code
    }

    /// Reads one symbol, one bit at a time.
    #[cfg(test)]
    fn read_symbol(&self, reader: &mut BitReader) -> Result<u32, String> {
        let mut code = 0u32;
        let mut length = 0usize;
        loop {
            code = (code << 1) | reader.read_bits(1)?;
            length += 1;
            if length > self.table_bits {
                return Err("the prefix code ran past its longest code".to_owned());
            }
            let index = (code << (self.table_bits - length)) as usize;
            let (symbol, code_length) = self.table[index];
            // A partial code zero-pads into a longer code's slot, so the slot
            // ends a symbol only when its stored length matches the bits read.
            if symbol != u32::MAX && code_length as usize == length {
                return Ok(symbol);
            }
        }
    }

}

/// Counts symbol occurrences.
fn count_symbols(values: &[u32], alphabet: usize) -> Vec<u64> {
    let mut counts = vec![0u64; alphabet];
    for &value in values {
        if (value as usize) < alphabet {
            counts[value as usize] += 1;
        }
    }
    counts
}

/// Builds the code lengths of one histogram.
///
/// Ordinary symbol frequencies give a Huffman code, which is complete and, for
/// the small alphabets this coder produces, fits the format limit. When only
/// one symbol is present, or Huffman would need a code longer than the format
/// allows, a flat code over a power of two alphabet is used instead: every
/// symbol gets the same length, the code is complete by construction, and the
/// length always fits. The returned vector is sized to the alphabet the
/// histogram carries, which the flat path may pad up to a power of two.
fn code_lengths_from_counts(counts: &[u64]) -> Vec<u8> {
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    if used.len() >= 2 {
        let lengths = huffman_lengths(counts, &used);
        if lengths.iter().copied().max().unwrap_or(0) as usize <= MAX_CODE_BITS {
            return lengths;
        }
    }
    let alphabet = counts.len().max(2).next_power_of_two();
    let bits = alphabet.trailing_zeros() as u8;
    vec![bits; alphabet]
}

/// An unconstrained Huffman code over the symbols with positive counts. Every
/// merge raises the depth of its members by one, so replaying the merges gives
/// the final depth of each symbol. The result is a complete code.
fn huffman_lengths(counts: &[u64], used: &[usize]) -> Vec<u8> {
    let mut increments = vec![0u16; counts.len()];
    let mut heap: Vec<(u64, Vec<u32>)> =
        used.iter().map(|&s| (counts[s], vec![s as u32])).collect();
    heap.sort_unstable_by_key(|entry| entry.0);
    while heap.len() > 1 {
        let first = heap.remove(0);
        let second = heap.remove(0);
        for &symbol in &first.1 {
            increments[symbol as usize] += 1;
        }
        for &symbol in &second.1 {
            increments[symbol as usize] += 1;
        }
        let mut members = first.1;
        members.extend_from_slice(&second.1);
        let weight = first.0 + second.0;
        let mut position = 0;
        while position < heap.len() && heap[position].0 <= weight {
            position += 1;
        }
        heap.insert(position, (weight, members));
    }
    increments.iter().map(|&depth| depth as u8).collect()
}

/// Writes a prefix histogram: the code length code lengths, then the code
/// lengths themselves.
fn write_histogram(writer: &mut BitWriter, lengths: &[u8]) -> Result<(), String> {
    // The code length code lengths are fixed and always complete. They must
    // cover every code length the histogram can carry (0 through 15), so the
    // code spans sixteen symbols: unused entries stay one bit wide, the
    // shortest present code length stays four bits, and the rest five.
    const CLCL: [u8; 18] = [1, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0];
    // The format reads the code length codes in this order.
    const CODE_LENGTH_ORDER: [usize; 18] =
        [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    writer.write_bits(0, 2);
    // Write code length codes in the format order, stopping once their Kraft
    // sum is complete.
    let mut accumulated = 0u32;
    for &index in CODE_LENGTH_ORDER.iter() {
        let length = CLCL[index];
        write_code_length_code(writer, length)?;
        if length != 0 {
            accumulated += 32 >> length;
            if accumulated >= 32 {
                break;
            }
        }
    }
    let code = PrefixCode::new(&CLCL)?;
    let last = lengths
        .iter()
        .rposition(|&length| length > 0)
        .unwrap_or(0);
    for index in 0..=last {
        let symbol = lengths[index] as usize;
        write_prefix_symbol(writer, &code, &CLCL, symbol);
    }
    Ok(())
}

/// Writes one code length code with the fixed code length code lengths.
fn write_code_length_code(writer: &mut BitWriter, length: u8) -> Result<(), String> {
    match length {
        0 => writer.write_bits(0, 2),
        4 => writer.write_bits(1, 2),
        3 => writer.write_bits(2, 2),
        2 => {
            writer.write_bits(3, 2);
            writer.write_bits(0, 1);
        }
        1 => {
            writer.write_bits(3, 2);
            writer.write_bits(1, 1);
            writer.write_bits(0, 1);
        }
        5 => {
            writer.write_bits(3, 2);
            writer.write_bits(1, 1);
            writer.write_bits(1, 1);
        }
        other => return Err(format!("the code length code {other} does not fit the header")),
    }
    Ok(())
}

/// Writes one symbol of a prefix code.
fn write_prefix_symbol(writer: &mut BitWriter, code: &PrefixCode, lengths: &[u8], symbol: usize) {
    let length = lengths[symbol];
    let value = code.code_of(lengths, symbol);
    for bit in (0..length).rev() {
        writer.write_bits(u64::from((value >> bit) & 1), 1);
    }
}

// ---------------------------------------------------------------------------
// Entropy coded integers
// ---------------------------------------------------------------------------

/// The integer configuration of one entropy coded stream.
///
/// A token below `split` is the value itself and needs no extra bits. A token
/// at or above `split` carries, in its prefix symbol, the number of extra bits
/// that follow; those extra bits together with the token rebuild the value.
/// This coder packs no extra bits into the token itself, so the split exponent
/// is four and the token low and high masks are zero.
struct IntegerConfig {
    split_exponent: u32,
    split: u32,
}

impl IntegerConfig {
    /// The configuration every stream in this coder uses.
    fn standard() -> IntegerConfig {
        IntegerConfig {
            split_exponent: 4,
            split: 1 << 4,
        }
    }

    /// The number of extra bits that follow the prefix symbol for `token`.
    fn extra_bits(&self, token: u32) -> u32 {
        if token < self.split {
            0
        } else {
            32 - token.leading_zeros() - 1
        }
    }

    /// The prefix symbol that carries `token`.
    fn symbol_of(&self, token: u32) -> u32 {
        if token < self.split {
            token
        } else {
            self.split + self.extra_bits(token) - self.split_exponent
        }
    }

    /// Writes the extra bits that follow the symbol for `token`.
    fn write_extra(&self, writer: &mut BitWriter, token: u32) {
        let extra = self.extra_bits(token);
        if extra == 0 {
            return;
        }
        writer.write_bits(u64::from(token & ((1u32 << extra) - 1)), extra);
    }

    /// Rebuilds the value a `token` symbol carries, consuming its extra bits.
    #[cfg(test)]
    fn read(&self, reader: &mut BitReader, token: u32) -> Result<u32, String> {
        if token < self.split {
            return Ok(token);
        }
        let extra = self.split_exponent + (token - self.split);
        if extra > 31 {
            return Err("an integer token asked for too many extra bits".to_owned());
        }
        let rest = reader.read_bits(extra)?;
        Ok((1u32 << extra) | rest)
    }
}

/// The entropy coder that carries the tokens of one stream.
///
/// The coder writes its header and then its tokens into a shared bit stream, so
/// the tree coder and the sample coder stay bit contiguous. `num_dist` is the
/// number of context distributions the format expects for this stream: six for
/// the meta adaptive tree, one for the sample stream of a single leaf tree.
struct EntropyWriter<'a> {
    writer: &'a mut BitWriter,
    code: PrefixCode,
    lengths: Vec<u8>,
    config: IntegerConfig,
}

impl<'a> EntropyWriter<'a> {
    /// Creates a coder writing into `writer` for the packed tokens `values`.
    fn new(
        writer: &'a mut BitWriter,
        num_dist: u32,
        values: &[u32],
        config: IntegerConfig,
    ) -> Result<EntropyWriter<'a>, String> {
        // The prefix symbol of every token; the alphabet covers the largest.
        let symbols: Vec<u32> = values.iter().map(|&token| config.symbol_of(token)).collect();
        let alphabet = symbols
            .iter()
            .copied()
            .max()
            .map_or(2, |symbol| symbol as usize + 1)
            .max(2);
        let counts = count_symbols(&symbols, alphabet);
        let lengths = code_lengths_from_counts(&counts);
        let code = PrefixCode::new(&lengths)?;

        // LZ77 is disabled.
        writer.write_bool(false);
        // A simple cluster map with one cluster and no clustering bits. The
        // format reads one (possibly empty) cluster value per distribution.
        if num_dist > 1 {
            writer.write_bool(true);
            writer.write_bits(0, 2);
        }
        // Prefix coding.
        writer.write_bool(true);
        // The integer configuration: a split exponent of four and no bits
        // packed into the token.
        writer.write_bits(u64::from(config.split_exponent), 4);
        writer.write_bits(0, add_log2_ceil(config.split_exponent));
        writer.write_bits(0, add_log2_ceil(config.split_exponent));
        // The alphabet size, then the histogram.
        write_alphabet_size(writer, lengths.len())?;
        write_histogram(writer, &lengths)?;
        Ok(EntropyWriter {
            writer,
            code,
            lengths,
            config,
        })
    }

    /// Writes one already packed token.
    fn write_token(&mut self, token: u32) {
        let symbol = self.config.symbol_of(token);
        write_prefix_symbol(self.writer, &self.code, &self.lengths, symbol as usize);
        self.config.write_extra(self.writer, token);
    }

}

/// Writes the number of symbols a histogram carries.
fn write_alphabet_size(writer: &mut BitWriter, size: usize) -> Result<(), String> {
    if size <= 1 {
        writer.write_bool(false);
        return Ok(());
    }
    let base = size - 1;
    // floor(log2(base)): the extra bits fill the gap below the next power of two.
    let exponent = (usize::BITS - base.leading_zeros() - 1) as u32;
    let extra = base - (1usize << exponent);
    writer.write_bool(true);
    writer.write_bits(u64::from(exponent), 4);
    writer.write_bits(extra as u64, exponent);
    Ok(())
}

/// Reads the entropy coded stream written by [`EntropyWriter`].
#[cfg(test)]
struct EntropyReader<'a> {
    reader: BitReader<'a>,
    code: PrefixCode,
    config: IntegerConfig,
}

#[cfg(test)]
impl<'a> EntropyReader<'a> {
    /// Reads a coder header from the owned `reader`.
    fn new(mut reader: BitReader<'a>, num_dist: u32) -> Result<EntropyReader<'a>, String> {
        // LZ77 is disabled.
        if reader.read_bool()? {
            return Err("the entropy stream uses LZ77".to_owned());
        }
        // A simple cluster map with one cluster and no clustering bits.
        if num_dist > 1 {
            if !reader.read_bool()? {
                return Err("the entropy stream uses a cluster map".to_owned());
            }
            let cluster_bits = reader.read_bits(2)?;
            for _ in 0..num_dist {
                let _ = reader.read_bits(cluster_bits)?;
            }
        }
        if !reader.read_bool()? {
            return Err("the entropy stream is not prefix coded".to_owned());
        }
        let split_exponent = reader.read_bits(4)?;
        let msb_bits = add_log2_ceil(split_exponent);
        let msb = reader.read_bits(msb_bits)?;
        let lsb_bits = add_log2_ceil(split_exponent - msb);
        let lsb = reader.read_bits(lsb_bits)?;
        if msb != 0 || lsb != 0 {
            return Err("the entropy stream packs bits into the token".to_owned());
        }
        let config = IntegerConfig {
            split_exponent,
            split: 1u32 << split_exponent,
        };
        let size = read_alphabet_size(&mut reader)?;
        let lengths = read_histogram(&mut reader, size)?;
        let code = PrefixCode::new(&lengths)?;
        Ok(EntropyReader {
            reader,
            code,
            config,
        })
    }

    /// Reads one already packed token.
    fn read_token(&mut self) -> Result<u32, String> {
        let symbol = self.code.read_symbol(&mut self.reader)?;
        self.config.read(&mut self.reader, symbol)
    }

    /// Reads one residual, unpacking its token.
    fn read_value(&mut self) -> Result<i64, String> {
        let token = self.read_token()?;
        Ok(unpack_signed(token) as i64)
    }

    /// Gives back the underlying reader, positioned after this stream.
    fn into_reader(self) -> BitReader<'a> {
        self.reader
    }
}

/// Reads the number of symbols a histogram carries.
#[cfg(test)]
fn read_alphabet_size(reader: &mut BitReader) -> Result<usize, String> {
    if !reader.read_bool()? {
        return Ok(1);
    }
    let exponent = reader.read_bits(4)? as usize;
    let extra = reader.read_bits(exponent as u32)? as usize;
    Ok(1 + (1usize << exponent) + extra)
}

/// Reads a prefix histogram.
#[cfg(test)]
fn read_histogram(reader: &mut BitReader, alphabet: usize) -> Result<Vec<u8>, String> {
    const CODE_LENGTH_ORDER: [usize; 18] =
        [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let hskip = reader.read_bits(2)? as usize;
    let mut code_length_code_lengths = [0u8; 18];
    let mut accumulated = 0usize;
    for &index in CODE_LENGTH_ORDER.iter().skip(hskip) {
        let selector = reader.read_bits(2)?;
        let length = match selector {
            0 => 0,
            1 => 4,
            2 => 3,
            _ => {
                let first = reader.read_bool()?;
                if first {
                    if reader.read_bool()? {
                        5
                    } else {
                        1
                    }
                } else {
                    2
                }
            }
        };
        code_length_code_lengths[index] = length;
        if length != 0 {
            accumulated += 32usize >> length;
            if accumulated >= 32 {
                break;
            }
        }
    }
    let code = PrefixCode::new(&code_length_code_lengths)?;
    let mut lengths = vec![0u8; alphabet];
    let mut accumulated = 0usize;
    for slot in lengths.iter_mut() {
        let symbol = code.read_symbol(reader)? as usize;
        let length = match symbol {
            0 => 0,
            1..=15 => symbol as u8,
            other => return Err(format!("a code length symbol {other} is out of range")),
        };
        *slot = length;
        if length != 0 {
            accumulated += 1usize << (MAX_CODE_BITS - length as usize);
            if accumulated >= 1usize << MAX_CODE_BITS {
                break;
            }
        }
    }
    Ok(lengths)
}

/// The number of bits needed to hold values up to `value`.
fn add_log2_ceil(value: u32) -> u32 {
    (value + 1).next_power_of_two().trailing_zeros()
}

// ---------------------------------------------------------------------------
// Predictors
// ---------------------------------------------------------------------------

/// The predictor state of one plane. `west`, `north` and `north west` follow
/// the format's own update rule.
struct PredictorState {
    width: usize,
    previous_row: Vec<u32>,
    current_row: Vec<u32>,
    west: u32,
    north: u32,
    north_west: u32,
    x: usize,
}

impl PredictorState {
    fn new(width: usize) -> PredictorState {
        PredictorState {
            width,
            previous_row: Vec::new(),
            current_row: Vec::new(),
            west: 0,
            north: 0,
            north_west: 0,
            x: 0,
        }
    }

    /// The gradient prediction for the next sample.
    fn predict(&self) -> i64 {
        let north = self.north as i64;
        let west = self.west as i64;
        let north_west = self.north_west as i64;
        (north + west - north_west).clamp(west.min(north), west.max(north))
    }

    /// Records a decoded sample and advances the state.
    fn record(&mut self, sample: u32) {
        if self.x < self.current_row.len() {
            self.current_row[self.x] = sample;
        } else {
            self.current_row.push(sample);
        }
        self.x += 1;
        if self.x >= self.width {
            self.x = 0;
            std::mem::swap(&mut self.previous_row, &mut self.current_row);
            let first = self.previous_row[0];
            self.north = first;
            self.west = first;
            self.north_west = first;
        } else {
            self.west = sample;
            if self.previous_row.is_empty() {
                self.north_west = sample;
                self.north = sample;
            } else {
                self.north_west = self.north;
                self.north = self.previous_row[self.x];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Picture coding
// ---------------------------------------------------------------------------

/// A picture held as planar samples at a fixed bit depth.
pub struct Picture {
    /// The image width in samples.
    pub width: usize,
    /// The image height in samples.
    pub height: usize,
    /// The number of channels: three colour channels plus any auxiliary one.
    pub channels: usize,
    /// The bit depth of every sample.
    pub bit_depth: u32,
    /// Planar samples in channel, then row, then column order.
    pub planes: Vec<Vec<u32>>,
}

impl Picture {
    /// A picture from interleaved samples.
    pub fn from_interleaved(
        width: usize,
        height: usize,
        bit_depth: u32,
        channels: usize,
        samples: &[u32],
    ) -> Picture {
        let mut planes = vec![vec![0u32; width * height]; channels];
        for y in 0..height {
            for x in 0..width {
                for channel in 0..channels {
                    planes[channel][y * width + x] =
                        samples[(y * width + x) * channels + channel];
                }
            }
        }
        Picture {
            width,
            height,
            channels,
            bit_depth,
            planes,
        }
    }

    /// The sample at `channel`, `x`, `y`.
    #[cfg(test)]
    pub fn sample(&self, channel: usize, x: usize, y: usize) -> u32 {
        self.planes[channel][y * self.width + x]
    }

    /// The interleaved samples.
    #[cfg(test)]
    pub fn to_interleaved(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.width * self.height * self.channels];
        for y in 0..self.height {
            for x in 0..self.width {
                for channel in 0..self.channels {
                    out[(y * self.width + x) * self.channels + channel] =
                        self.planes[channel][y * self.width + x];
                }
            }
        }
        out
    }
}

/// How a picture is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodingOptions {
    /// The bit depth written into the codestream.
    pub bit_depth: u32,
    /// When set, the samples are quantised to this step before coding.
    pub quantisation_step: u32,
}

/// Writes a picture as a JPEG XL codestream.
pub fn encode(picture: &Picture, options: &CodingOptions) -> Result<Vec<u8>, String> {
    let width = picture.width as u32;
    let height = picture.height as u32;
    if width == 0 || height == 0 {
        return Err("a JPEG XL picture needs a size".to_owned());
    }
    if picture.channels < 3 {
        return Err("a JPEG XL picture needs three colour channels".to_owned());
    }
    if picture.bit_depth != options.bit_depth {
        return Err(format!(
            "the picture carries {}-bit samples but {} bits were requested for coding",
            picture.bit_depth, options.bit_depth
        ));
    }

    // The residual of every plane, packed into tokens. All planes travel
    // through one entropy coder so the tree and the samples stay bit
    // contiguous in the frame body.
    let mut tokens: Vec<u32> =
        Vec::with_capacity(picture.planes.iter().map(|plane| plane.len()).sum());
    for plane in &picture.planes {
        let mut state = PredictorState::new(picture.width);
        for &sample in plane {
            let residual = sample as i64 - state.predict();
            tokens.push(pack_signed(residual));
            state.record(sample);
        }
    }
    let config = IntegerConfig::standard();

    let extra_channels = picture.channels - 3;
    let mut writer = BitWriter::new();
    writer.write_bits(u64::from(CODESTREAM_SIGNATURE), 16);

    // Image size.
    writer.write_bool(false);
    writer.write_u32(height, [(1, 9), (1, 13), (1, 18), (1, 30)])?;
    writer.write_bits(0, 3);
    writer.write_u32(width, [(1, 9), (1, 13), (1, 18), (1, 30)])?;

    // Image metadata: integer samples at the requested depth, one default
    // auxiliary channel per plane beyond the first three, and no colour
    // management.
    writer.write_bool(false);
    writer.write_bool(false);
    write_bit_depth(&mut writer, options.bit_depth)?;
    writer.write_bool(true);
    writer.write_u32(extra_channels as u32, [(0, 0), (1, 0), (2, 4), (1, 12)])?;
    for _ in 0..extra_channels {
        // A default alpha channel at full resolution.
        writer.write_bool(true);
    }
    writer.write_bool(false);
    writer.write_bool(true);
    writer.write_u64(0);
    writer.write_bool(true);

    // Frame header.
    writer.write_bool(false);
    writer.write_bits(0, 2);
    writer.write_bits(1, 1);
    writer.write_u64(0);
    writer.write_bool(false);
    writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?;
    for _ in 0..extra_channels {
        writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?;
    }
    writer.write_bits(3, 2);
    writer.write_u32(1, [(1, 0), (2, 0), (3, 0), (4, 3)])?;
    writer.write_bool(false);
    writer.write_bits(0, 2);
    for _ in 0..extra_channels {
        writer.write_bits(0, 2);
    }
    writer.write_bool(true);
    writer.write_name("")?;
    writer.write_bool(true);
    writer.write_u64(0);

    // Table of contents: one entry that holds the whole frame body.
    writer.write_bool(false);
    writer.pad_to_byte();

    // The frame body: the modular header, the meta adaptive tree and the
    // entropy coded samples of every plane.
    let mut body = BitWriter::new();
    body.write_bool(false);
    body.write_bool(true);
    body.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?;
    write_tree(&mut body)?;
    {
        let mut coder = EntropyWriter::new(&mut body, 1, &tokens, config)?;
        for &token in &tokens {
            coder.write_token(token);
        }
    }
    let body_bytes = body.into_bytes();

    writer.write_u32(
        body_bytes.len() as u32,
        [(0, 10), (1024, 14), (17408, 22), (4211712, 30)],
    )?;
    writer.pad_to_byte();
    writer.out_extend(&body_bytes);
    Ok(writer.into_bytes())
}

/// Writes the bit depth bundle: integer samples at `bit_depth`.
fn write_bit_depth(writer: &mut BitWriter, bit_depth: u32) -> Result<(), String> {
    writer.write_bool(false);
    writer.write_u32(bit_depth, [(8, 0), (10, 0), (12, 0), (1, 6)])
}

impl BitWriter {
    fn out_extend(&mut self, bytes: &[u8]) {
        self.out.extend_from_slice(bytes);
    }
}

/// Writes the single leaf meta adaptive tree.
fn write_tree(writer: &mut BitWriter) -> Result<(), String> {
    // The tree coder carries a small alphabet of tokens and uses six context
    // distributions.
    let config = IntegerConfig::standard();
    let tokens = [0u32, 5, 0, 0, 0];
    let mut coder = EntropyWriter::new(writer, 6, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

/// Reads a JPEG XL codestream, or the codestream inside a container.
#[cfg(test)]
pub fn decode(data: &[u8]) -> Result<Picture, String> {
    let mut reader = BitReader::new(data);
    if reader.read_bits(16)? != CODESTREAM_SIGNATURE {
        // Try an ISO base media container.
        return decode_container(data);
    }
    // Image size.
    let div8 = reader.read_bool()?;
    let height = if div8 {
        (reader.read_bits(5)? + 1) * 8
    } else {
        reader.read_u32([(1, 9), (1, 13), (1, 18), (1, 30)])?
    };
    let ratio = reader.read_bits(3)?;
    let width = if ratio == 0 {
        if div8 {
            reader.read_bits(5)? + 1
        } else {
            reader.read_u32([(1, 9), (1, 13), (1, 18), (1, 30)])?
        }
    } else {
        0
    };
    if width == 0 || height == 0 {
        return Err("the codestream carries no picture size".to_owned());
    }

    // Image metadata.
    let all_default = reader.read_bool()?;
    let mut extra_fields = false;
    if !all_default {
        extra_fields = reader.read_bool()?;
    }
    if extra_fields {
        return Err("the codestream carries extra metadata fields".to_owned());
    }
    let mut extra_channels = 0;
    let bit_depth = if all_default {
        8
    } else {
        let depth = read_bit_depth(&mut reader)?;
        let _modular_buffers = reader.read_bool()?;
        extra_channels = reader.read_u32([(0, 0), (1, 0), (2, 4), (1, 12)])? as usize;
        for _ in 0..extra_channels {
            let default_alpha = reader.read_bool()?;
            if !default_alpha {
                return Err("the codestream carries a non default auxiliary channel".to_owned());
            }
        }
        let _xyb_encoded = reader.read_bool()?;
        let _colour_encoding = reader.read_bool()?;
        let _extensions = reader.read_u64()?;
        let _default_m = reader.read_bool()?;
        depth
    };

    // Frame header.
    let frame_all_default = reader.read_bool()?;
    if !frame_all_default {
        let _frame_type = reader.read_bits(2)?;
        let _encoding = reader.read_bits(1)?;
        let _flags = reader.read_u64()?;
        let _do_ycbcr = reader.read_bool()?;
        let _upsampling = reader.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
        for _ in 0..extra_channels {
            let _ec_upsampling = reader.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
        }
        let _group_size_shift = reader.read_bits(2)?;
        let _passes = reader.read_u32([(1, 0), (2, 0), (3, 0), (4, 3)])?;
        let _have_crop = reader.read_bool()?;
        let _blending = reader.read_bits(2)?;
        for _ in 0..extra_channels {
            let _ec_blending = reader.read_bits(2)?;
        }
        let _is_last = reader.read_bool()?;
        let _name = reader.read_name()?;
        let _restoration = reader.read_bool()?;
        let _extensions = reader.read_u64()?;
    }

    // Table of contents.
    let _permutated = reader.read_bool()?;
    reader.skip_to_byte();
    let size = reader.read_u32([(0, 10), (1024, 14), (17408, 22), (4211712, 30)])?;
    reader.skip_to_byte();
    let offset = reader.position() / 8;
    let end = offset + size as usize;
    if end > data.len() {
        return Err("the codestream is shorter than its table of contents".to_owned());
    }

    let mut body = BitReader::new(&data[offset..end]);
    // The modular header of the single group.
    let use_global_tree = body.read_bool()?;
    if use_global_tree {
        return Err("the modular tree is not local".to_owned());
    }
    let _default_wp = body.read_bool()?;
    let transforms = body.read_u32([(0, 0), (1, 0), (2, 4), (18, 8)])?;
    if transforms != 0 {
        return Err("the modular tree carries transforms".to_owned());
    }
    let body = read_tree(body)?;
    let mut coder = EntropyReader::new(body, 1)?;

    let channels = 3 + extra_channels;
    let mut planes = vec![Vec::new(); channels];
    for channel in 0..channels {
        let mut state = PredictorState::new(width as usize);
        let mut plane = Vec::with_capacity(width as usize * height as usize);
        for _ in 0..(width as usize * height as usize) {
            let residual = coder.read_value()?;
            let sample = (state.predict() + residual).rem_euclid(1i64 << bit_depth) as u32;
            plane.push(sample);
            state.record(sample);
        }
        planes[channel] = plane;
    }
    Ok(Picture {
        width: width as usize,
        height: height as usize,
        channels,
        bit_depth,
        planes,
    })
}

/// Reads the single leaf meta adaptive tree, giving the stream back positioned
/// after it.
#[cfg(test)]
fn read_tree(reader: BitReader) -> Result<BitReader, String> {
    let mut coder = EntropyReader::new(reader, 6)?;
    // The leaf marker, the predictor, the offset, the multiplier scale and the
    // multiplier shift.
    let _marker = coder.read_token()?;
    let _predictor = coder.read_token()?;
    let _offset = coder.read_token()?;
    let _scale = coder.read_token()?;
    let _shift = coder.read_token()?;
    Ok(coder.into_reader())
}

/// Reads the bit depth bundle.
#[cfg(test)]
fn read_bit_depth(reader: &mut BitReader) -> Result<u32, String> {
    if reader.read_bool()? {
        return Err("the codestream carries float samples".to_owned());
    }
    reader.read_u32([(8, 0), (10, 0), (12, 0), (1, 6)])
}

/// Reads a codestream wrapped in an ISO base media container.
#[cfg(test)]
fn decode_container(data: &[u8]) -> Result<Picture, String> {
    const CONTAINER_SIGNATURE: [u8; 8] = [0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', 0x20];
    if data.len() < 16 || data[..8] != CONTAINER_SIGNATURE {
        return Err("the data is not a JPEG XL codestream or container".to_owned());
    }
    let mut position = 8usize;
    while position + 8 <= data.len() {
        let size = u32::from_be_bytes([
            data[position],
            data[position + 1],
            data[position + 2],
            data[position + 3],
        ]) as usize;
        let kind = &data[position + 4..position + 8];
        if size < 8 || position + size > data.len() {
            break;
        }
        if kind == b"JXL " {
            return decode(&data[position + 8..position + size]);
        }
        position += size;
    }
    Err("the container holds no codestream".to_owned())
}

// ---------------------------------------------------------------------------
// Operation
// ---------------------------------------------------------------------------

/// One requested export.
#[derive(Clone)]
pub struct SequenceOptions {
    /// The picture source.
    pub source: PathBuf,
    /// The directory the frames are written into.
    pub output: PathBuf,
    /// The file name pattern; `%d` and `%0Nd` expand to the frame number.
    pub name: String,
    /// The first frame written.
    pub first_frame: u64,
    /// The last frame written, inclusive.
    pub last_frame: u64,
    /// The step between written frames.
    pub frame_step: u64,
    /// The bit depth, or zero to follow the source.
    pub bit_depth: u32,
    /// When set, the samples are quantised before coding.
    pub quality: Option<u32>,
}

/// One written frame.
struct WrittenFrame {
    index: u64,
    name: String,
    bytes: usize,
    checksum: u64,
}

/// The result of an export.
pub struct SequenceReport {
    options: SequenceOptions,
    width: usize,
    height: usize,
    bit_depth: u32,
    frames: Vec<WrittenFrame>,
    bytes: usize,
}

impl SequenceReport {
    fn to_json(&self) -> Value {
        json!({
            "operation": OPERATION_NAME,
            "source": self.options.source.display().to_string(),
            "output": self.options.output.display().to_string(),
            "name": self.options.name,
            "first_frame": self.options.first_frame,
            "last_frame": self.options.last_frame,
            "frame_step": self.options.frame_step,
            "width": self.width,
            "height": self.height,
            "bit_depth": self.bit_depth,
            "lossless": self.options.quality.is_none(),
            "quality": self.options.quality,
            "frame_count": self.frames.len(),
            "bytes_written": self.bytes,
            "frames": self.frames.iter().map(|frame| json!({
                "index": frame.index,
                "name": frame.name,
                "bytes": frame.bytes,
                "checksum": format!("{:016x}", frame.checksum),
            })).collect::<Vec<_>>(),
        })
    }
}

/// Expands a name pattern into a file name.
fn expand_name(pattern: &str, index: u64) -> String {
    let mut out = String::with_capacity(pattern.len() + 8);
    let bytes = pattern.as_bytes();
    let mut position = 0;
    while position < bytes.len() {
        if bytes[position] == b'%' && position + 1 < bytes.len() {
            let mut cursor = position + 1;
            let mut width = String::new();
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                width.push(bytes[cursor] as char);
                cursor += 1;
            }
            if cursor < bytes.len() && bytes[cursor] == b'd' {
                let pad: usize = if width.is_empty() {
                    0
                } else {
                    width.parse().unwrap_or(0)
                };
                let number = index.to_string();
                out.push_str(&format!("{number:0>pad$}"));
                position = cursor + 1;
                continue;
            }
        }
        out.push(bytes[position] as char);
        position += 1;
    }
    out
}

/// A checksum over the written bytes.
fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Reads a required string field.
fn field_str<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

/// Reads an optional unsigned field. A panel choice control answers with
/// text and the command line and RPC answer with a number, so both spellings
/// are honoured.
fn field_u64(value: &Value, key: &str) -> Option<u64> {
    match value.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => number.as_u64(),
        Some(Value::String(text)) => text.trim().parse::<u64>().ok(),
        Some(_) => None,
    }
}

/// Builds the options of one export from a request.
pub fn options_from_request(request: &Value) -> Result<SequenceOptions, String> {
    let source = field_str(request, "source")
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source"))?;
    let output = field_str(request, "output")
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output directory"))?;
    let name = field_str(request, "name").unwrap_or("frame_%04d").to_owned();
    let first_frame = field_u64(request, "first_frame").unwrap_or(0);
    let last_frame = field_u64(request, "last_frame");
    let frame_step = field_u64(request, "frame_step").unwrap_or(1);
    if frame_step == 0 {
        return Err(format!("{OPERATION_NAME}: the frame step must not be zero"));
    }
    let bit_depth = match field_u64(request, "bit_depth") {
        None | Some(0) => 0,
        Some(depth) => {
            if BIT_DEPTHS.contains(&(depth as u32)) {
                depth as u32
            } else {
                return Err(format!(
                    "{OPERATION_NAME}: the bit depth {depth} is not one of {}",
                    BIT_DEPTHS
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
    };
    let quality = match field_u64(request, "quality") {
        None | Some(0) => None,
        Some(quality) => {
            if (1..=100).contains(&quality) {
                Some(quality as u32)
            } else {
                return Err(format!(
                    "{OPERATION_NAME}: the quality {quality} is outside 1 to 100"
                ));
            }
        }
    };
    Ok(SequenceOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        name,
        first_frame,
        last_frame: last_frame.unwrap_or(u64::MAX),
        frame_step,
        bit_depth,
        quality,
    })
}

/// The quantisation step a quality selects.
fn quantisation_step(bit_depth: u32, quality: u32) -> u32 {
    let span = (1u32 << bit_depth).saturating_sub(1);
    1 + (span * (100 - quality)) / 400
}

/// Scales a sixteen bit sample to the requested bit depth.
fn scale_sample(sample: u16, bit_depth: u32) -> u32 {
    if bit_depth >= 16 {
        u32::from(sample)
    } else {
        let span = (1u32 << bit_depth) - 1;
        (u32::from(sample) * span + 32767) / 65535
    }
}

/// Writes the frames of one source.
pub fn export(options: &SequenceOptions) -> Result<SequenceReport, String> {
    let mut reader = crate::footage::PrecisionVideoReader::open(&options.source, 4)
        .map_err(|error| format!("{}: {error}", options.source.display()))?;
    let header = reader.header();
    let width = header.width;
    let height = header.height;
    if width == 0 || height == 0 {
        return Err(format!("{}: the source carries no picture", options.source.display()));
    }
    let bit_depth = if options.bit_depth == 0 {
        match header.bit_depth {
            8 | 10 | 12 | 16 => u32::from(header.bit_depth),
            other => other.max(8) as u32,
        }
    } else {
        options.bit_depth
    };
    let bit_depth = BIT_DEPTHS
        .iter()
        .copied()
        .find(|depth| *depth >= bit_depth)
        .unwrap_or(16);
    let source_alpha = header.has_alpha;
    let channels = if source_alpha { 4 } else { 3 };
    let last_frame = if options.last_frame == u64::MAX {
        header.frame_count.saturating_sub(1) as u64
    } else {
        options.last_frame.min(header.frame_count.saturating_sub(1) as u64)
    };
    if options.first_frame > last_frame {
        return Err(format!(
            "{OPERATION_NAME}: the frame range {} to {} is empty",
            options.first_frame, last_frame
        ));
    }

    std::fs::create_dir_all(&options.output)
        .map_err(|error| format!("{}: {error}", options.output.display()))?;

    let quantisation = options
        .quality
        .map(|quality| quantisation_step(bit_depth, quality));
    let coding = CodingOptions {
        bit_depth,
        quantisation_step: quantisation.unwrap_or(1),
    };

    let mut frames = Vec::new();
    let mut bytes = 0usize;
    let mut index = options.first_frame;
    while index <= last_frame {
        let frame = reader
            .load_frame(index as usize)
            .map_err(|error| format!("frame {index}: {error}"))?;
        let picture = match &frame {
            crate::footage::PrecisionFrame::Rgb16(picture) => picture.clone(),
            crate::footage::PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        };
        let picture = build_picture(&picture, source_alpha, channels, bit_depth, quantisation);
        let encoded = encode(&picture, &coding)?;
        let name = expand_name(&options.name, index) + ".jxl";
        let path = options.output.join(&name);
        std::fs::write(&path, &encoded)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        bytes += encoded.len();
        frames.push(WrittenFrame {
            index,
            name,
            bytes: encoded.len(),
            checksum: checksum(&encoded),
        });
        index += options.frame_step;
    }

    Ok(SequenceReport {
        options: SequenceOptions {
            last_frame,
            ..Clone::clone(options)
        },
        width,
        height,
        bit_depth,
        frames,
        bytes,
    })
}

/// Builds the picture the coder carries from a decoded frame.
fn build_picture(
    picture: &disc_library::time_remap::Picture,
    source_alpha: bool,
    channels: usize,
    bit_depth: u32,
    quantisation: Option<u32>,
) -> Picture {
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let pixels = picture.pixels();
    let alpha = if source_alpha { picture.alpha() } else { None };
    let mut samples = vec![0u32; width * height * channels];
    for (index, colour) in pixels.iter().enumerate() {
        let base = index * channels;
        samples[base] = scale_sample(colour.r, bit_depth);
        samples[base + 1] = scale_sample(colour.g, bit_depth);
        samples[base + 2] = scale_sample(colour.b, bit_depth);
        if channels == 4 {
            let value = alpha.map_or(0xffff, |plane| plane[index]);
            samples[base + 3] = scale_sample(value, bit_depth);
        }
    }
    if let Some(step) = quantisation {
        if step > 1 {
            for sample in samples.iter_mut() {
                let span = (1u32 << bit_depth) - 1;
                let quantised = (*sample / step) * step + step / 2;
                *sample = quantised.min(span);
            }
        }
    }
    Picture::from_interleaved(width, height, bit_depth, channels, &samples)
}

/// Runs the operation.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    export(&options).map(|report| report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A residual survives the round trip through its packed token.
    #[test]
    fn signed_tokens_round_trip() {
        for value in [-70000i64, -65535, -1024, -1, 0, 1, 1023, 65535, 70000] {
            let token = pack_signed(value);
            assert_eq!(
                unpack_signed(token) as i64,
                value,
                "the residual {value} did not survive its token"
            );
        }
    }

    /// BitWriter::position tracks the bits written and the byte padding.
    #[test]
    fn bit_writer_position_tracks_written_bits() {
        let mut writer = BitWriter::new();
        assert_eq!(writer.position(), 0);
        writer.write_bits(0b1, 1);
        assert_eq!(writer.position(), 1);
        writer.write_bits(0b101, 3);
        assert_eq!(writer.position(), 4);
        writer.write_bits(0xff, 8);
        assert_eq!(writer.position(), 12);
        writer.pad_to_byte();
        assert_eq!(writer.position(), 16);
        let bytes = writer.into_bytes();
        assert_eq!(bytes.len(), 2);
    }

    /// A lossless RGB picture decodes back to exactly the samples it carried.
    #[test]
    fn lossless_round_trip_reconstructs_the_picture() {
        let width = 8usize;
        let height = 5usize;
        let bit_depth = 8u32;
        let channels = 3usize;
        let span = 1u32 << bit_depth;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 37 + 11) % span)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions {
            bit_depth,
            quantisation_step: 1,
        };
        let encoded = encode(&picture, &options).expect("the picture encodes");
        let decoded = decode(&encoded).expect("the codestream decodes");
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.bit_depth, bit_depth);
        assert_eq!(decoded.to_interleaved(), samples);
        // The accessor reads the same sample the planar storage holds.
        assert_eq!(
            decoded.sample(0, 3, 2),
            samples[(2 * width + 3) * channels]
        );
    }

    /// A picture with an alpha plane round trips at a deeper bit depth.
    #[test]
    fn lossless_round_trip_carries_an_alpha_plane() {
        let width = 6usize;
        let height = 6usize;
        let bit_depth = 12u32;
        let channels = 4usize;
        let span = 1u32 << bit_depth;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 977 + 5) % span)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions {
            bit_depth,
            quantisation_step: 1,
        };
        let encoded = encode(&picture, &options).expect("the picture encodes");
        let decoded = decode(&encoded).expect("the codestream decodes");
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.bit_depth, bit_depth);
        assert_eq!(decoded.to_interleaved(), samples);
    }

    /// A sixteen bit picture round trips as well.
    #[test]
    fn lossless_round_trip_at_sixteen_bits() {
        let width = 5usize;
        let height = 4usize;
        let bit_depth = 16u32;
        let channels = 3usize;
        let span = 1u32 << bit_depth;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 4093 + 7) % span)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions {
            bit_depth,
            quantisation_step: 1,
        };
        let encoded = encode(&picture, &options).expect("the picture encodes");
        let decoded = decode(&encoded).expect("the codestream decodes");
        assert_eq!(decoded.bit_depth, bit_depth);
        assert_eq!(decoded.to_interleaved(), samples);
    }

    /// A codestream wrapped in an ISO base media container decodes back.
    #[test]
    fn a_container_wrapped_codestream_decodes() {
        let width = 4usize;
        let height = 3usize;
        let bit_depth = 8u32;
        let channels = 3usize;
        let samples: Vec<u32> = (0..width * height * channels)
            .map(|index| (index as u32 * 53 + 3) % 256)
            .collect();
        let picture = Picture::from_interleaved(width, height, bit_depth, channels, &samples);
        let options = CodingOptions {
            bit_depth,
            quantisation_step: 1,
        };
        let codestream = encode(&picture, &options).expect("the picture encodes");
        // Wrap the codestream in the container signature and one JXL box.
        let mut container = vec![0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', 0x20];
        let box_size = (8 + codestream.len()) as u32;
        container.extend_from_slice(&box_size.to_be_bytes());
        container.extend_from_slice(b"JXL ");
        container.extend_from_slice(&codestream);
        let decoded = decode(&container).expect("the container decodes");
        assert_eq!(decoded.to_interleaved(), samples);
    }
}
