//! Native PNG picture encoding.
//!
//! Everything the encoder needs lives in this module: a DEFLATE compressor with
//! a runtime-selected compression level, the PNG chunk writer, per-row filter
//! selection and Adam7 interlacing. No third-party engine, no external program,
//! and no chunk that ties a written picture to the machine or user that wrote
//! it. Blocks compress independently, so independent blocks run on separate CPU
//! workers while the assembled stream stays deterministic.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// The smallest match DEFLATE encodes.
const MIN_MATCH: usize = 3;
/// The longest match DEFLATE encodes.
const MAX_MATCH: usize = 258;
/// The largest distance DEFLATE encodes.
const MAX_DISTANCE: usize = 32_768;
/// The sliding window DEFLATE reads from.
const WINDOW: usize = MAX_DISTANCE;
/// The window index mask.
const WINDOW_MASK: usize = WINDOW - 1;
/// The largest raw input one DEFLATE block carries.
const BLOCK_INPUT: usize = 65_535;
/// The literal/length alphabet size. The full 288-symbol table a PNG reader
/// builds, so the fixed tree's canonical codes match one symbol for symbol.
const LITERAL_SYMBOLS: usize = 288;
/// The end-of-block symbol.
const END_OF_BLOCK: usize = 256;
/// The distance alphabet size.
const DISTANCE_SYMBOLS: usize = 30;
/// The code-length alphabet size.
const CODE_LENGTH_SYMBOLS: usize = 19;
/// The largest code length the literal/length and distance trees carry.
const TREE_BITS: usize = 15;
/// The largest code length the code-length tree carries.
const CODE_LENGTH_BITS: usize = 7;
/// The order the code-length tree lengths are transmitted in.
const CODE_LENGTH_ORDER: [usize; CODE_LENGTH_SYMBOLS] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
/// The first length each length code names.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
/// The extra bits each length code carries.
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// The first distance each distance code names.
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
/// The extra bits each distance code carries.
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The PNG signature every written file opens with.
pub const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// The Adam7 pass origins and strides: `(x start, y start, x step, y step)`.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];
/// The bits one code-length tree length occupies in the block header.
const CODE_LENGTH_FIELD_BITS: u32 = 3;

/// The result of a native encode.
pub type R<T> = Result<T, String>;

/// The PNG colour type the encoder writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourType {
    /// Three samples per pixel: red, green, blue.
    Rgb,
    /// Four samples per pixel: red, green, blue, alpha.
    Rgba,
}

impl ColourType {
    /// Every colour type name the encoder accepts, in declaration order.
    pub const NAMES: [&'static str; 2] = ["rgb", "rgba"];

    /// The name the colour type carries.
    pub fn label(self) -> &'static str {
        match self {
            ColourType::Rgb => "rgb",
            ColourType::Rgba => "rgba",
        }
    }

    /// The colour type a name names.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "rgb" => Some(ColourType::Rgb),
            "rgba" => Some(ColourType::Rgba),
            _ => None,
        }
    }

    /// Samples per pixel this colour type holds.
    pub fn components(self) -> usize {
        match self {
            ColourType::Rgb => 3,
            ColourType::Rgba => 4,
        }
    }

    /// The colour type code the PNG header carries.
    pub fn code(self) -> u8 {
        match self {
            ColourType::Rgb => 2,
            ColourType::Rgba => 6,
        }
    }
}

/// The PNG row filter the encoder applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFilter {
    /// Every row filter, chosen per row by the smallest sum of absolute
    /// differences.
    Auto,
    /// The row is stored unchanged.
    None,
    /// Each sample subtracts the sample to its left.
    Sub,
    /// Each sample subtracts the sample above it.
    Up,
    /// Each sample subtracts the average of the samples left and above.
    Average,
    /// Each sample subtracts the Paeth predictor of left, above and above-left.
    Paeth,
}

impl RowFilter {
    /// Every row filter name the encoder accepts, in declaration order.
    pub const NAMES: [&'static str; 6] = ["auto", "none", "sub", "up", "avg", "paeth"];

    /// The name the row filter carries.
    pub fn label(self) -> &'static str {
        match self {
            RowFilter::Auto => "auto",
            RowFilter::None => "none",
            RowFilter::Sub => "sub",
            RowFilter::Up => "up",
            RowFilter::Average => "avg",
            RowFilter::Paeth => "paeth",
        }
    }

    /// The row filter a name names.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(RowFilter::Auto),
            "none" => Some(RowFilter::None),
            "sub" => Some(RowFilter::Sub),
            "up" => Some(RowFilter::Up),
            "avg" | "average" => Some(RowFilter::Average),
            "paeth" => Some(RowFilter::Paeth),
            _ => None,
        }
    }

    /// The filter code a PNG scanline prefix carries.
    fn code(self) -> u8 {
        match self {
            RowFilter::None => 0,
            RowFilter::Sub => 1,
            RowFilter::Up => 2,
            RowFilter::Average => 3,
            RowFilter::Paeth => 4,
            RowFilter::Auto => 0,
        }
    }
}

/// Whether the written picture is interlaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interlace {
    /// Every row in one pass, top to bottom.
    None,
    /// The seven Adam7 passes.
    Adam7,
}

impl Interlace {
    /// The interlace code the PNG header carries.
    pub fn code(self) -> u8 {
        match self {
            Interlace::None => 0,
            Interlace::Adam7 => 1,
        }
    }
}

/// One picture the encoder writes.
#[derive(Clone, Copy)]
pub struct Picture<'a> {
    /// Picture width in pixels.
    pub width: u32,
    /// Picture height in pixels.
    pub height: u32,
    /// Whether every sample occupies two bytes.
    pub two_byte: bool,
    /// Row-major samples in transmission order, most significant byte first.
    pub samples: &'a [u8],
}

impl<'a> Picture<'a> {
    /// A picture over samples that are already in transmission order.
    pub fn new(width: u32, height: u32, two_byte: bool, samples: &'a [u8]) -> Self {
        Self {
            width,
            height,
            two_byte,
            samples,
        }
    }
}

/// What the encoder writes.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The colour type written into the header and the sample layout.
    pub colour_type: ColourType,
    /// Bits per sample, eight or sixteen.
    pub bit_depth: u8,
    /// DEFLATE compression level, zero (stored) through nine.
    pub compression_level: u8,
    /// The row filter applied to every scanline.
    pub row_filter: RowFilter,
    /// Whether the picture is Adam7 interlaced.
    pub interlace: Interlace,
    /// CPU workers for independent blocks; zero picks from the host topology.
    pub workers: usize,
    /// Lifts the software memory ceiling for this encode.
    pub yolo: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            colour_type: ColourType::Rgb,
            bit_depth: 8,
            compression_level: 6,
            row_filter: RowFilter::Auto,
            interlace: Interlace::None,
            workers: 0,
            yolo: false,
        }
    }
}

impl Options {
    /// Whether samples occupy two bytes.
    pub fn two_byte(self) -> bool {
        self.bit_depth > 8
    }

    /// Bytes one sample occupies.
    pub fn sample_bytes(self) -> usize {
        if self.two_byte() {
            2
        } else {
            1
        }
    }

    /// Bytes one pixel occupies.
    pub fn pixel_bytes(self) -> usize {
        self.colour_type.components() * self.sample_bytes()
    }
}

/// The CRC-32 table, built once from the reflected polynomial.
const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut index = 0usize;
    while index < 256 {
        let mut value = index as u32;
        let mut step = 0u32;
        while step < 8 {
            value = if value & 1 != 0 {
                (value >> 1) ^ 0xEDB8_8320
            } else {
                value >> 1
            };
            step += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = crc_table();

/// The IEEE CRC-32 of `bytes`, the checksum every PNG chunk carries.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut value = 0xFFFF_FFFFu32;
    for byte in bytes {
        value = CRC_TABLE[((value ^ u32::from(*byte)) & 0xFF) as usize] ^ (value >> 8);
    }
    value ^ 0xFFFF_FFFF
}

/// The Adler-32 checksum the zlib stream carries.
pub fn adler32(bytes: &[u8]) -> u32 {
    const BASE: u32 = 65_521;
    let mut first = 1u32;
    let mut second = 0u32;
    for byte in bytes {
        first = (first + u32::from(*byte)) % BASE;
        second = (second + first) % BASE;
    }
    (second << 16) | first
}

/// The DEFLATE search settings one compression level selects.
#[derive(Clone, Copy)]
struct Tuning {
    /// Bits of the three-byte prefix hash.
    hash_bits: u32,
    /// Longest match for which a lookahead is still worth taking.
    max_lazy: usize,
    /// Match length past which a lookahead is skipped.
    good_length: usize,
    /// Match length that ends the search early.
    nice_length: usize,
    /// Chain steps one position may walk.
    max_chain: usize,
}

/// The search settings a compression level selects.
fn tuning_for(level: u8) -> Tuning {
    match level {
        0 => Tuning {
            hash_bits: 9,
            max_lazy: 0,
            good_length: 0,
            nice_length: 0,
            max_chain: 0,
        },
        1 => Tuning {
            hash_bits: 9,
            max_lazy: 4,
            good_length: 4,
            nice_length: 8,
            max_chain: 32,
        },
        2 => Tuning {
            hash_bits: 10,
            max_lazy: 8,
            good_length: 8,
            nice_length: 12,
            max_chain: 64,
        },
        3 => Tuning {
            hash_bits: 11,
            max_lazy: 12,
            good_length: 12,
            nice_length: 16,
            max_chain: 128,
        },
        4 => Tuning {
            hash_bits: 12,
            max_lazy: 16,
            good_length: 16,
            nice_length: 24,
            max_chain: 256,
        },
        5 => Tuning {
            hash_bits: 13,
            max_lazy: 24,
            good_length: 24,
            nice_length: 32,
            max_chain: 512,
        },
        6 => Tuning {
            hash_bits: 14,
            max_lazy: 32,
            good_length: 32,
            nice_length: 40,
            max_chain: 1_024,
        },
        7 => Tuning {
            hash_bits: 14,
            max_lazy: 64,
            good_length: 48,
            nice_length: 48,
            max_chain: 2_048,
        },
        8 => Tuning {
            hash_bits: 15,
            max_lazy: 128,
            good_length: 64,
            nice_length: 258,
            max_chain: 4_096,
        },
        _ => Tuning {
            hash_bits: 15,
            max_lazy: 258,
            good_length: 128,
            nice_length: 258,
            max_chain: 8_192,
        },
    }
}

/// One DEFLATE symbol: a literal byte or a length and distance match.
#[derive(Clone, Copy)]
enum Token {
    /// One literal byte.
    Literal(u8),
    /// A repeat of `length` bytes from `distance` bytes back.
    Match { length: u16, distance: u16 },
}

/// The longest match finder over one input buffer.
struct Matcher<'a> {
    data: &'a [u8],
    /// Hash bucket to the newest position carrying that prefix.
    head: Vec<i64>,
    /// Window slot to the position that preceded it in the chain, one more than
    /// the position so that zero means an empty slot.
    chain_position: Vec<u64>,
    /// Window slot to the hash that preceded it in the chain.
    chain_hash: Vec<u32>,
    /// Positions inserted into the hash so far.
    inserted: usize,
    hash_size: usize,
    tuning: Tuning,
}

impl<'a> Matcher<'a> {
    fn new(data: &'a [u8], tuning: Tuning) -> Self {
        let hash_size = 1usize << tuning.hash_bits;
        Self {
            data,
            head: vec![-1i64; hash_size],
            chain_position: vec![0u64; WINDOW],
            chain_hash: vec![0u32; WINDOW],
            inserted: 0,
            hash_size,
            tuning,
        }
    }

    /// The hash bucket the three bytes at `position` fall into.
    fn hash_at(&self, position: usize) -> usize {
        let byte = |offset: usize| u32::from(*self.data.get(position + offset).unwrap_or(&0));
        let prefix = (byte(0) << 16) | (byte(1) << 8) | byte(2);
        let mixed = prefix.wrapping_mul(0x9E37_79B1);
        ((mixed >> (32 - self.tuning.hash_bits)) as usize) & (self.hash_size - 1)
    }

    /// Insert every position below `limit` into the hash.
    fn ensure_inserted(&mut self, limit: usize) {
        let limit = limit.min(self.data.len());
        while self.inserted < limit {
            let position = self.inserted;
            let bucket = self.hash_at(position);
            let slot = position & WINDOW_MASK;
            self.chain_hash[slot] = bucket as u32;
            self.chain_position[slot] = u64::try_from(self.head[bucket]).unwrap_or(0) + 1;
            self.head[bucket] = position as i64;
            self.inserted += 1;
        }
    }

    /// Bytes two positions share from the same offset onward.
    fn shared_bytes(&self, from: usize, to: usize, limit: usize) -> usize {
        let mut length = 0;
        while length < limit
            && from + length < self.data.len()
            && to + length < self.data.len()
            && self.data[from + length] == self.data[to + length]
        {
            length += 1;
        }
        length
    }

    /// The longest match starting at `position`, and how far back it reaches.
    fn find_match(&self, position: usize) -> Option<(usize, usize)> {
        let bucket = self.hash_at(position);
        let mut candidate = self.head[bucket];
        if candidate < 0 {
            return None;
        }
        let limit = MAX_MATCH.min(self.data.len().saturating_sub(position));
        if limit < MIN_MATCH {
            return None;
        }
        let mut best_length = MIN_MATCH - 1;
        let mut best_distance = 0usize;
        let mut steps = 0usize;
        while steps < self.tuning.max_chain {
            let start = candidate as usize;
            if start >= position {
                break;
            }
            let distance = position - start;
            if distance > MAX_DISTANCE {
                break;
            }
            let shared = self.shared_bytes(start, position, limit);
            if shared > best_length {
                best_length = shared;
                best_distance = distance;
                if best_length >= self.tuning.nice_length {
                    break;
                }
            }
            steps += 1;
            let slot = start & WINDOW_MASK;
            if self.chain_hash[slot] != bucket as u32 || self.chain_position[slot] == 0 {
                break;
            }
            candidate = i64::try_from(self.chain_position[slot] - 1).unwrap_or(-1);
        }
        if best_length >= MIN_MATCH {
            Some((best_length, best_distance))
        } else {
            None
        }
    }
}

/// The length symbol, extra-bit count and base for one match length.
fn length_code(length: usize) -> (u16, u8, u16) {
    let mut index = 0usize;
    while index + 1 < LENGTH_BASE.len() && length >= LENGTH_BASE[index + 1] as usize {
        index += 1;
    }
    (
        (257 + index) as u16,
        LENGTH_EXTRA[index],
        LENGTH_BASE[index],
    )
}

/// The distance symbol, extra-bit count and base for one match distance.
fn distance_code(distance: usize) -> (u16, u8, u16) {
    let mut index = 0usize;
    while index + 1 < DISTANCE_BASE.len() && distance > DISTANCE_BASE[index] as usize {
        index += 1;
    }
    (index as u16, DISTANCE_EXTRA[index], DISTANCE_BASE[index])
}

/// Accumulates bits least significant first, the order DEFLATE stores them in.
struct BitWriter {
    bytes: Vec<u8>,
    accumulator: u32,
    held: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            accumulator: 0,
            held: 0,
        }
    }

    /// Appends the low `count` bits of `value`.
    fn write(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mask = if count >= 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        self.accumulator |= (value & mask) << self.held;
        self.held += count;
        while self.held >= 8 {
            self.bytes.push((self.accumulator & 0xFF) as u8);
            self.accumulator >>= 8;
            self.held -= 8;
        }
    }

    /// Appends one Huffman code, which DEFLATE stores most significant bit first.
    fn write_code(&mut self, code: u32, length: u32) {
        if length == 0 {
            return;
        }
        let mut reversed = 0u32;
        for bit in 0..length {
            reversed |= ((code >> bit) & 1) << (length - 1 - bit);
        }
        self.write(reversed, length);
    }

    /// Pads the stream to a byte boundary.
    fn align(&mut self) {
        if self.held > 0 {
            self.bytes.push((self.accumulator & 0xFF) as u8);
            self.accumulator = 0;
            self.held = 0;
        }
    }

    fn finish(self) -> Vec<u8> {
        let mut writer = self;
        writer.align();
        writer.bytes
    }
}

/// Code lengths of an optimal prefix code limited to `limit` bits.
///
/// The unconstrained Huffman depths come from a weight-ordered merge. Each depth
/// above the limit is then clamped down and paid for by lengthening the lightest
/// code still shorter than the limit, which keeps the Kraft sum at or below one
/// so the lengths always name a real prefix code.
fn code_lengths(weights: &[u32], limit: usize) -> Vec<u8> {
    let active: Vec<usize> = (0..weights.len())
        .filter(|index| weights[*index] > 0)
        .collect();
    let mut lengths = vec![0u8; weights.len()];
    match active.len() {
        0 => return lengths,
        1 => {
            lengths[active[0]] = 1;
            return lengths;
        }
        _ => {}
    }
    // Heap nodes are numbered by their slot in `active`; merged nodes are
    // numbered above every leaf slot. Each merge records its two children so
    // the depths can flow from the root down afterwards: a leaf's depth is the
    // number of merges it sits under, which the bottom-up merge alone never
    // assigns to a leaf.
    let mut heap = BinaryHeap::new();
    for (slot, index) in active.iter().enumerate() {
        heap.push(Reverse((u64::from(weights[*index]), slot)));
    }
    let mut children: Vec<(usize, usize)> = Vec::with_capacity(active.len().saturating_sub(1));
    let mut next = active.len();
    while heap.len() > 1 {
        let Reverse((left_weight, left)) = heap.pop().expect("the heap holds a node");
        let Reverse((right_weight, right)) = heap.pop().expect("the heap holds a node");
        children.push((left, right));
        heap.push(Reverse((left_weight + right_weight, next)));
        next += 1;
    }
    let Reverse((_, root)) = heap.pop().expect("the heap holds a node");
    let mut depth = vec![0u32; active.len() * 2];
    let mut frontier = vec![root];
    while let Some(node) = frontier.pop() {
        if node < active.len() {
            continue;
        }
        let (left, right) = children[node - active.len()];
        depth[left] = depth[node] + 1;
        depth[right] = depth[node] + 1;
        frontier.push(left);
        frontier.push(right);
    }
    for slot in 0..active.len() {
        lengths[active[slot]] = depth[slot] as u8;
    }

    // The Kraft sum in units of 2^-KRAFT_BITS. A depth at or beyond the shift
    // counts as one whole unit, which over-states its true share and so never
    // lets an invalid code through.
    const KRAFT_BITS: u32 = 64;
    let kraft = |lengths: &[u8]| -> u128 {
        lengths.iter().fold(0u128, |sum, length| {
            let depth = u32::from(*length);
            if depth == 0 {
                sum
            } else if depth >= KRAFT_BITS {
                sum + 1
            } else {
                sum + (1u128 << (KRAFT_BITS - depth))
            }
        })
    };
    let ceiling = 1u128 << KRAFT_BITS;
    loop {
        let Some(overflowing) = (0..weights.len())
            .filter(|index| lengths[*index] > limit as u8)
            .max_by_key(|index| (lengths[*index], weights[*index]))
        else {
            break;
        };
        lengths[overflowing] = limit as u8;
        let mut guard = 0usize;
        while kraft(&lengths) > ceiling && guard <= weights.len() {
            guard += 1;
            let Some(payer) = (0..weights.len())
                .filter(|index| {
                    weights[*index] > 0 && lengths[*index] > 0 && lengths[*index] < limit as u8
                })
                .min_by_key(|index| (weights[*index], lengths[*index]))
            else {
                break;
            };
            lengths[payer] += 1;
        }
    }
    lengths
}

/// Canonical codes for a set of code lengths.
fn canonical_codes(lengths: &[u8]) -> Vec<u32> {
    let deepest = lengths
        .iter()
        .map(|length| u32::from(*length))
        .max()
        .unwrap_or(0);
    let mut counts = vec![0u32; deepest as usize + 1];
    for length in lengths {
        if *length > 0 {
            counts[u32::from(*length) as usize] += 1;
        }
    }
    let mut next_code = vec![0u32; deepest as usize + 1];
    let mut code = 0u32;
    for bits in 1..=deepest as usize {
        code = (code + counts[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u32; lengths.len()];
    for (index, length) in lengths.iter().enumerate() {
        if *length > 0 {
            codes[index] = next_code[u32::from(*length) as usize];
            next_code[u32::from(*length) as usize] += 1;
        }
    }
    codes
}

/// A Huffman tree ready to emit symbols.
struct Tree {
    lengths: Vec<u8>,
    codes: Vec<u32>,
}

impl Tree {
    fn new(lengths: Vec<u8>) -> Self {
        let codes = canonical_codes(&lengths);
        Self { lengths, codes }
    }

    fn emit(&self, writer: &mut BitWriter, symbol: usize) {
        writer.write_code(self.codes[symbol], u32::from(self.lengths[symbol]));
    }
}

/// The fixed literal/length tree DEFLATE defines.
fn fixed_literal_tree() -> Tree {
    let mut lengths = vec![0u8; LITERAL_SYMBOLS];
    for symbol in 0..144 {
        lengths[symbol] = 8;
    }
    for symbol in 144..256 {
        lengths[symbol] = 9;
    }
    for symbol in 256..280 {
        lengths[symbol] = 7;
    }
    for symbol in 280..LITERAL_SYMBOLS {
        lengths[symbol] = 8;
    }
    Tree::new(lengths)
}

/// The fixed distance tree DEFLATE defines.
fn fixed_distance_tree() -> Tree {
    Tree::new(vec![5u8; DISTANCE_SYMBOLS])
}

/// Writes the run-length coded code-length tree of one dynamic block.
fn write_code_length_tree(writer: &mut BitWriter, literals: &Tree, distances: &Tree) {
    let mut literal_lengths = literals.lengths.clone();
    let mut distance_lengths = distances.lengths.clone();
    while literal_lengths.len() > 257 && literal_lengths[literal_lengths.len() - 1] == 0 {
        literal_lengths.pop();
    }
    while distance_lengths.len() > 1 && distance_lengths[distance_lengths.len() - 1] == 0 {
        distance_lengths.pop();
    }
    let hlit = literal_lengths.len();
    let hdist = distance_lengths.len();

    // HLIT and HDIST carry the symbol count less its floor.
    writer.write(u32::try_from(hlit - 257).unwrap_or(0), 5);
    writer.write(u32::try_from(hdist - 1).unwrap_or(0), 5);

    // Plan the run-length coded transmission of the two trees' lengths. Each
    // step is one code-length symbol plus the extra bits that follow it. The
    // plan counts every symbol it uses, so the code-length tree covers the
    // run-length codes themselves, which carry no tree length of their own
    // and would otherwise be emitted as empty codes.
    let value_at = |index: usize| -> u8 {
        if index < literal_lengths.len() {
            literal_lengths[index]
        } else {
            distance_lengths[index - literal_lengths.len()]
        }
    };
    let total = literal_lengths.len() + distance_lengths.len();
    let mut plan: Vec<(usize, u32, u32)> = Vec::new();
    let mut index = 0usize;
    while index < total {
        let value = value_at(index);
        let mut run = 1usize;
        while index + run < total && value_at(index + run) == value {
            run += 1;
        }
        index += run;
        if value == 0 {
            let mut pending = run;
            while pending >= 11 {
                let take = pending.min(138);
                plan.push((18, u32::try_from(take - 11).unwrap_or(0), 7));
                pending -= take;
            }
            while pending >= 3 {
                let take = pending.min(10);
                plan.push((17, u32::try_from(take - 3).unwrap_or(0), 3));
                pending -= take;
            }
            for _ in 0..pending {
                plan.push((0, 0, 0));
            }
        } else if run >= 4 {
            plan.push((value as usize, 0, 0));
            let mut pending = run - 1;
            while pending >= 3 {
                let take = pending.min(6);
                plan.push((16, u32::try_from(take - 3).unwrap_or(0), 2));
                pending -= take;
            }
            for _ in 0..pending {
                plan.push((value as usize, 0, 0));
            }
        } else {
            for _ in 0..run {
                plan.push((value as usize, 0, 0));
            }
        }
    }

    let mut used = [false; CODE_LENGTH_SYMBOLS];
    for &(symbol, _, _) in &plan {
        used[symbol] = true;
    }
    let mut code_length_count = CODE_LENGTH_SYMBOLS;
    while code_length_count > 4 && !used[CODE_LENGTH_ORDER[code_length_count - 1]] {
        code_length_count -= 1;
    }
    writer.write(u32::try_from(code_length_count - 4).unwrap_or(0), 4);

    let mut counts = [0u32; CODE_LENGTH_SYMBOLS];
    for &(symbol, _, _) in &plan {
        counts[symbol] += 1;
    }
    let code_lengths = code_lengths(&counts, CODE_LENGTH_BITS);
    // Each header entry is a three-bit count, not a Huffman code.
    for slot in 0..code_length_count {
        writer.write(
            u32::from(code_lengths[CODE_LENGTH_ORDER[slot]]),
            CODE_LENGTH_FIELD_BITS,
        );
    }

    let code_tree = Tree::new(code_lengths);
    for &(symbol, extra, extra_bits) in &plan {
        code_tree.emit(writer, symbol);
        if extra_bits > 0 {
            writer.write(extra, extra_bits);
        }
    }
}

/// Writes one symbol and the extra bits that follow it.
fn write_symbol(writer: &mut BitWriter, tree: &Tree, symbol: usize, extra: u32, extra_bits: u8) {
    tree.emit(writer, symbol);
    if extra_bits > 0 {
        writer.write(extra, u32::from(extra_bits));
    }
}

/// Writes the DEFLATE symbol pair one match needs.
fn write_match(
    writer: &mut BitWriter,
    literals: &Tree,
    distances: &Tree,
    length: u16,
    distance: u16,
) {
    let (symbol, extra_bits, base) = length_code(usize::from(length));
    write_symbol(
        writer,
        literals,
        usize::from(symbol),
        u32::from(length) - u32::from(base),
        extra_bits,
    );
    let (dsymbol, dextra, dbase) = distance_code(usize::from(distance));
    write_symbol(
        writer,
        distances,
        usize::from(dsymbol),
        u32::from(distance) - u32::from(dbase),
        dextra,
    );
}

/// Writes one DEFLATE block as stored blocks.
fn write_stored(raw: &[u8], last: bool, writer: &mut BitWriter) {
    let mut offset = 0usize;
    loop {
        let take = (raw.len() - offset).min(65_535);
        let final_block = offset + take >= raw.len();
        writer.write(u32::from(last && final_block), 1);
        writer.write(0, 2);
        writer.align();
        let length = u16::try_from(take).unwrap_or(u16::MAX);
        writer.bytes.extend_from_slice(&length.to_le_bytes());
        writer.bytes.extend_from_slice(&(!length).to_le_bytes());
        writer.bytes.extend_from_slice(&raw[offset..offset + take]);
        offset += take;
        if offset >= raw.len() {
            return;
        }
    }
}

/// Writes one DEFLATE block with the fixed trees.
fn write_fixed(tokens: &[Token], last: bool, writer: &mut BitWriter) {
    let literals = fixed_literal_tree();
    let distances = fixed_distance_tree();
    writer.write(u32::from(last), 1);
    writer.write(1, 2);
    for token in tokens {
        match *token {
            Token::Literal(byte) => literals.emit(writer, usize::from(byte)),
            Token::Match { length, distance } => {
                write_match(writer, &literals, &distances, length, distance);
            }
        }
    }
    literals.emit(writer, END_OF_BLOCK);
}

/// Writes one DEFLATE block with trees built from `tokens`.
fn write_dynamic(tokens: &[Token], last: bool, writer: &mut BitWriter) {
    let mut literal_counts = vec![0u32; LITERAL_SYMBOLS];
    let mut distance_counts = vec![0u32; DISTANCE_SYMBOLS];
    for token in tokens {
        match *token {
            Token::Literal(byte) => literal_counts[usize::from(byte)] += 1,
            Token::Match { length, distance } => {
                let (symbol, _, _) = length_code(usize::from(length));
                literal_counts[usize::from(symbol)] += 1;
                let (dsymbol, _, _) = distance_code(usize::from(distance));
                distance_counts[usize::from(dsymbol)] += 1;
            }
        }
    }
    // The end-of-block symbol is always present, and a distance tree with no
    // code at all is not a valid tree, so symbol zero always carries a count.
    literal_counts[END_OF_BLOCK] = 1;
    if distance_counts.iter().all(|count| *count == 0) {
        distance_counts[0] = 1;
    }
    let literals = Tree::new(code_lengths(&literal_counts, TREE_BITS));
    let distances = Tree::new(code_lengths(&distance_counts, TREE_BITS));

    writer.write(u32::from(last), 1);
    writer.write(2, 2);
    write_code_length_tree(writer, &literals, &distances);
    for token in tokens {
        match *token {
            Token::Literal(byte) => literals.emit(writer, usize::from(byte)),
            Token::Match { length, distance } => {
                write_match(writer, &literals, &distances, length, distance);
            }
        }
    }
    literals.emit(writer, END_OF_BLOCK);
}

/// Writes the cheapest of the stored, fixed and dynamic block encodings.
fn write_block(raw: &[u8], tokens: &[Token], last: bool, level: u8) -> Vec<u8> {
    if level == 0 {
        let mut writer = BitWriter::new();
        write_stored(raw, last, &mut writer);
        return writer.finish();
    }
    let mut stored = BitWriter::new();
    write_stored(raw, last, &mut stored);
    let stored = stored.finish();

    let mut fixed = BitWriter::new();
    write_fixed(tokens, last, &mut fixed);
    let fixed = fixed.finish();

    let mut dynamic = BitWriter::new();
    write_dynamic(tokens, last, &mut dynamic);
    let dynamic = dynamic.finish();

    let fixed_len = fixed.len();
    let dynamic_len = dynamic.len();
    let mut best = stored;
    if fixed_len < best.len() {
        best = fixed;
    }
    if dynamic_len < best.len() {
        best = dynamic;
    }
    best
}

/// Run `count` independent tasks across at most `workers.max(1).min(count)`
/// scoped CPU worker threads while preserving deterministic slot order.
fn run_bounded_workers<T, F>(count: usize, workers: usize, work: F) -> Vec<Option<T>>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let active_workers = workers.max(1).min(count);
    if active_workers <= 1 {
        for (index, slot) in results.iter_mut().enumerate() {
            *slot = Some(work(index));
        }
        return results;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next_ref = &next;
    let work_ref = &work;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(active_workers);
        for _ in 0..active_workers {
            handles.push(scope.spawn(move || {
                let mut completed = Vec::new();
                loop {
                    let index = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    completed.push((index, work_ref(index)));
                }
                completed
            }));
        }
        for handle in handles {
            if let Ok(completed) = handle.join() {
                for (index, value) in completed {
                    results[index] = Some(value);
                }
            }
        }
    });
    results
}

/// The DEFLATE stream for `data`, zlib framed.
///
/// `workers` selects how many CPU workers compress independent blocks; zero
/// picks from the measured host topology. Every block boundary and every tree is
/// fixed by the input, so the stream is byte-identical across runs and across
/// worker counts.
pub fn deflate(data: &[u8], level: u8, workers: usize) -> Vec<u8> {
    deflate_with_observer(data, level, workers, |_| {})
}

fn deflate_with_observer<F>(data: &[u8], level: u8, workers: usize, on_block: F) -> Vec<u8>
where
    F: Fn(usize) + Sync,
{
    let level = level.min(9);
    let tuning = tuning_for(level);
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < data.len() {
        let end = (start + BLOCK_INPUT).min(data.len());
        chunks.push((start, end));
        start = end;
    }
    if chunks.is_empty() {
        chunks.push((0, 0));
    }

    // Tokenising walks one match finder, so it stays sequential and its result
    // does not depend on the worker count.
    let mut matcher = Matcher::new(data, tuning);
    let mut tokenised: Vec<Vec<Token>> = Vec::with_capacity(chunks.len());
    for &(start, end) in &chunks {
        matcher.ensure_inserted((start + MAX_MATCH + MIN_MATCH + 1).min(data.len()));
        tokenised.push(tokenize(&mut matcher, data, start, end, &tuning));
    }

    let worker_count = if workers == 0 {
        crate::memory_budget::host_cpu_cores().max(1)
    } else {
        workers.max(1)
    };
    let last = chunks.len() - 1;
    // Independent blocks compress on a bounded worker pool capped at
    // `worker_count.min(chunks.len())`. Each block lands in its fixed index
    // slot, so the assembled stream never depends on completion order and any
    // block whose worker did not finish is written inline below.
    let mut encoded: Vec<Vec<u8>> = run_bounded_workers(chunks.len(), worker_count, |index| {
        on_block(index);
        let (start, end) = chunks[index];
        write_block(&data[start..end], &tokenised[index], index == last, level)
    })
    .into_iter()
    .enumerate()
    .map(|(index, slot)| {
        slot.unwrap_or_else(|| {
            let (start, end) = chunks[index];
            write_block(&data[start..end], &tokenised[index], index == last, level)
        })
    })
    .collect();

    // zlib framing: the compression method and flags, then the blocks, then the
    // Adler-32 checksum of the uncompressed input.
    let mut out = Vec::with_capacity(encoded.iter().map(Vec::len).sum::<usize>() + 6);
    out.push(0x78);
    out.push(0x9C);
    for block in encoded.drain(..) {
        out.extend_from_slice(&block);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Splits `data` into DEFLATE tokens over `[start, end)`.
fn tokenize(
    matcher: &mut Matcher,
    data: &[u8],
    start: usize,
    end: usize,
    tuning: &Tuning,
) -> Vec<Token> {
    let mut tokens = Vec::new();
    let lookahead = MAX_MATCH + MIN_MATCH + 1;
    let mut position = start;
    while position + MIN_MATCH <= end {
        matcher.ensure_inserted((position + lookahead).min(data.len()));
        let found = matcher.find_match(position);
        let mut deferred = false;
        if let Some((length, distance)) = found {
            if length < tuning.max_lazy && length < tuning.good_length {
                if let Some((longer, nearer)) = matcher.find_match(position + 1) {
                    if longer > length || (longer == length && nearer < distance) {
                        deferred = true;
                    }
                }
            }
        }
        match found {
            Some((length, distance)) if !deferred => {
                tokens.push(Token::Match {
                    length: length as u16,
                    distance: distance as u16,
                });
                position += length;
            }
            _ => {
                tokens.push(Token::Literal(data[position]));
                position += 1;
            }
        }
    }
    while position < end {
        tokens.push(Token::Literal(data[position]));
        position += 1;
    }
    tokens
}

/// Appends one PNG chunk: length, type, payload and checksum.
fn write_chunk(out: &mut Vec<u8>, kind: [u8; 4], payload: &[u8]) {
    out.extend_from_slice(&u32::try_from(payload.len()).unwrap_or(0).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(payload);
    let mut checksum = Vec::with_capacity(kind.len() + payload.len());
    checksum.extend_from_slice(&kind);
    checksum.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&checksum).to_be_bytes());
}

/// The Paeth predictor of a sample to the left, above and above-left.
fn paeth(left: u32, above: u32, corner: u32) -> u32 {
    let left = i64::from(left);
    let above = i64::from(above);
    let corner = i64::from(corner);
    let estimate = left + above - corner;
    let distance_left = (estimate - left).abs();
    let distance_above = (estimate - above).abs();
    let distance_corner = (estimate - corner).abs();
    if distance_left <= distance_above && distance_left <= distance_corner {
        left as u32
    } else if distance_above <= distance_corner {
        above as u32
    } else {
        corner as u32
    }
}

/// One filtered scanline: its filter code and its filtered bytes.
///
/// The PNG filters operate on the scanline's bytes, not on its samples: the
/// two bytes of a sixteen-bit sample are filtered independently, so a decoder
/// that rebuilds byte by byte recovers every sample exactly. Filtering whole
/// samples instead would let a borrow inside one sample leak into its other
/// byte, where no byte-wise decoder can undo it.
fn filter_row(previous: &[u8], current: &[u8], bpp: usize, filter: RowFilter) -> (u8, Vec<u8>) {
    let mut filtered = vec![0u8; current.len()];
    let at = |row: &[u8], index: usize| -> u8 { *row.get(index).unwrap_or(&0) };
    match filter {
        RowFilter::None => filtered.copy_from_slice(current),
        RowFilter::Sub => {
            for (index, byte) in current.iter().enumerate() {
                let left = if index >= bpp {
                    at(current, index - bpp)
                } else {
                    0
                };
                filtered[index] = byte.wrapping_sub(left);
            }
        }
        RowFilter::Up => {
            for (index, byte) in current.iter().enumerate() {
                filtered[index] = byte.wrapping_sub(at(previous, index));
            }
        }
        RowFilter::Average => {
            for (index, byte) in current.iter().enumerate() {
                let left = if index >= bpp {
                    u32::from(at(current, index - bpp))
                } else {
                    0
                };
                let above = u32::from(at(previous, index));
                filtered[index] = byte.wrapping_sub(((left + above) / 2) as u8);
            }
        }
        RowFilter::Paeth => {
            for (index, byte) in current.iter().enumerate() {
                let left = if index >= bpp {
                    at(current, index - bpp)
                } else {
                    0
                };
                let above = at(previous, index);
                let corner = if index >= bpp {
                    at(previous, index - bpp)
                } else {
                    0
                };
                filtered[index] =
                    byte.wrapping_sub(
                        paeth(u32::from(left), u32::from(above), u32::from(corner)) as u8
                    );
            }
        }
        RowFilter::Auto => unreachable!("the automatic filter selects among the five"),
    }
    (filter.code(), filtered)
}

/// Serialises one row of samples into the bytes a scanline carries.
fn scanline_bytes(sample_bytes: usize, row: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len() * sample_bytes);
    for sample in row {
        if sample_bytes == 2 {
            out.extend_from_slice(&sample.to_be_bytes());
        } else {
            out.push(*sample as u8);
        }
    }
    out
}

/// The sum of absolute differences of a filtered scanline, the PNG selection
/// rule for the filter that compresses best.
fn filter_cost(filtered: &[u8]) -> u64 {
    filtered.iter().map(|byte| u64::from(*byte)).sum()
}

/// Filters one pass of rows and returns the compressed scanlines. `bpp` is the
/// number of bytes one pixel occupies in the transmission order.
fn filtered_scanlines(
    width: usize,
    height: usize,
    bpp: usize,
    sample_bytes: usize,
    rows: &[&[u16]],
    filter: RowFilter,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(height * (1 + width * bpp));
    let mut previous: Vec<u8> = vec![0; width * bpp];
    for row in rows {
        let raw = scanline_bytes(sample_bytes, row);
        let (code, filtered) = match filter {
            RowFilter::Auto => {
                let mut best: Option<(u64, u8, Vec<u8>)> = None;
                for candidate in [
                    RowFilter::None,
                    RowFilter::Sub,
                    RowFilter::Up,
                    RowFilter::Average,
                    RowFilter::Paeth,
                ] {
                    let (_, candidate_filtered) = filter_row(&previous, &raw, bpp, candidate);
                    let cost = filter_cost(&candidate_filtered);
                    let better = match &best {
                        Some((best_cost, _, _)) => cost < *best_cost,
                        None => true,
                    };
                    if better {
                        best = Some((cost, candidate.code(), candidate_filtered));
                    }
                }
                let (_, code, filtered) = best.expect("five filters were considered");
                (code, filtered)
            }
            _ => filter_row(&previous, &raw, bpp, filter),
        };
        out.push(code);
        out.extend_from_slice(&filtered);
        // The next row's Up, Average and Paeth predict from the reconstructed
        // previous row, never from its filtered form.
        previous = raw;
    }
    out
}

/// Writes one picture as a PNG file body.
pub fn encode(picture: &Picture, options: &Options) -> R<Vec<u8>> {
    if picture.width == 0 || picture.height == 0 {
        return Err("png_encoder: needs a picture with a size".to_owned());
    }
    if options.bit_depth != 8 && options.bit_depth != 16 {
        return Err(format!(
            "png_encoder: unsupported bit depth {}; expected 8 or 16",
            options.bit_depth
        ));
    }
    if options.compression_level > 9 {
        return Err(format!(
            "png_encoder: unsupported compression level {}; the deflate standard carries 0 through 9",
            options.compression_level
        ));
    }
    let stride = options.colour_type.components();
    let sample_bytes = options.sample_bytes();
    if options.two_byte() != picture.two_byte {
        return Err(format!(
            "png_encoder: the picture samples are {} bytes and the options ask for {} bytes",
            if picture.two_byte { 2 } else { 1 },
            sample_bytes
        ));
    }
    let width = usize::try_from(picture.width)
        .map_err(|_| "png_encoder: the picture width overflows".to_owned())?;
    let height = usize::try_from(picture.height)
        .map_err(|_| "png_encoder: the picture height overflows".to_owned())?;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(stride * sample_bytes))
        .ok_or_else(|| "png_encoder: the picture size overflows".to_owned())?;
    if picture.samples.len() != expected {
        return Err(format!(
            "png_encoder: the picture holds {} sample bytes and the size asks for {expected}",
            picture.samples.len()
        ));
    }

    // The u16 row buffer, the raw stream and the compressed stream together
    // hold several scanlines per pixel row; reserve for all of it so a
    // budget-bound host refuses before allocating rather than while it.
    let working_bytes = u64::try_from(width)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::try_from(height).unwrap_or(u64::MAX))
        .saturating_mul(4 * u64::try_from(options.pixel_bytes()).unwrap_or(u64::MAX))
        .saturating_add(u64::try_from(height).unwrap_or(u64::MAX) + (1 << 20));
    let _lease = crate::memory_budget::reserve_host_memory(working_bytes, 0)
        .map_err(|error| format!("png_encoder: {error}"))?;

    // One sample of one pixel at one position, in transmission order.
    let sample_at = |x: usize, y: usize, channel: usize| -> u16 {
        let offset = (y * width + x) * stride * sample_bytes + channel * sample_bytes;
        if sample_bytes == 2 {
            u16::from_be_bytes([
                *picture.samples.get(offset).unwrap_or(&0),
                *picture.samples.get(offset + 1).unwrap_or(&0),
            ])
        } else {
            u16::from(*picture.samples.get(offset).unwrap_or(&0))
        }
    };

    let passes: &[(usize, usize, usize, usize)] = if options.interlace == Interlace::Adam7 {
        &ADAM7
    } else {
        // The single non-interlaced pass reads every pixel in order.
        const ONE_PASS: [(usize, usize, usize, usize); 1] = [(0, 0, 1, 1)];
        &ONE_PASS
    };

    let mut scanlines = Vec::new();
    for &(xstart, ystart, xstep, ystep) in passes {
        let pass_width = width.saturating_sub(xstart).div_ceil(xstep);
        let pass_height = height.saturating_sub(ystart).div_ceil(ystep);
        if pass_width == 0 || pass_height == 0 {
            continue;
        }
        let mut rows: Vec<Vec<u16>> = Vec::with_capacity(pass_height);
        for y in 0..pass_height {
            let row_y = ystart + y * ystep;
            let mut row = Vec::with_capacity(pass_width * stride);
            for x in 0..pass_width {
                for channel in 0..stride {
                    row.push(sample_at(xstart + x * xstep, row_y, channel));
                }
            }
            rows.push(row);
        }
        let row_refs: Vec<&[u16]> = rows.iter().map(Vec::as_slice).collect();
        scanlines.push(filtered_scanlines(
            pass_width,
            pass_height,
            stride * sample_bytes,
            sample_bytes,
            &row_refs,
            options.row_filter,
        ));
    }

    let mut raw = Vec::new();
    for scanline in &scanlines {
        raw.extend_from_slice(scanline);
    }
    let compressed = deflate(&raw, options.compression_level, options.workers);

    let mut out = Vec::with_capacity(SIGNATURE.len() + compressed.len() + 64);
    out.extend_from_slice(&SIGNATURE);
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&picture.width.to_be_bytes());
    header.extend_from_slice(&picture.height.to_be_bytes());
    header.push(options.bit_depth);
    header.push(options.colour_type.code());
    header.push(0);
    header.push(0);
    header.push(options.interlace.code());
    write_chunk(&mut out, *b"IHDR", &header);
    // The compressed scanlines go out in chunks a writer can stream, so a very
    // large picture never has to hold one oversized chunk in memory.
    let mut offset = 0usize;
    while offset < compressed.len() {
        let take = (compressed.len() - offset).min(1 << 20);
        write_chunk(&mut out, *b"IDAT", &compressed[offset..offset + take]);
        offset += take;
    }
    write_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

/// Expands eight-bit interleaved RGB into the transmission order the encoder
/// takes.
pub fn from_rgb8(width: u32, height: u32, rgb: &[u8]) -> R<Vec<u8>> {
    let pixels = usize::try_from(width)
        .map_err(|_| "png_encoder: the picture width overflows".to_owned())?
        .checked_mul(
            usize::try_from(height)
                .map_err(|_| "png_encoder: the picture height overflows".to_owned())?,
        )
        .ok_or_else(|| "png_encoder: the picture size overflows".to_owned())?;
    if rgb.len() != pixels * 3 {
        return Err(format!(
            "png_encoder: the picture holds {} rgb bytes and the size asks for {}",
            rgb.len(),
            pixels * 3
        ));
    }
    Ok(rgb.to_vec())
}

/// Expands sixteen-bit RGBA samples into the transmission order the encoder
/// takes.
pub fn from_rgba16(width: u32, height: u32, rgba: &[u16]) -> R<Vec<u8>> {
    let pixels = usize::try_from(width)
        .map_err(|_| "png_encoder: the picture width overflows".to_owned())?
        .checked_mul(
            usize::try_from(height)
                .map_err(|_| "png_encoder: the picture height overflows".to_owned())?,
        )
        .ok_or_else(|| "png_encoder: the picture size overflows".to_owned())?;
    if rgba.len() != pixels * 4 {
        return Err(format!(
            "png_encoder: the picture holds {} rgba samples and the size asks for {}",
            rgba.len(),
            pixels * 4
        ));
    }
    let mut out = Vec::with_capacity(pixels * 8);
    for sample in rgba {
        out.extend_from_slice(&sample.to_be_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checksums the published check values name.
    #[test]
    fn crc_and_adler_match_their_published_check_values() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(adler32(b"123456789"), 0x091E_01DE);
    }

    /// Code lengths respect their limit and still name a prefix code.
    #[test]
    fn code_lengths_stay_inside_the_limit_and_keep_their_kraft_sum() {
        let mut weights = vec![0u32; LITERAL_SYMBOLS];
        for (index, weight) in weights.iter_mut().enumerate() {
            *weight = if index < 20 { 50_000 } else { 1 };
        }
        let lengths = code_lengths(&weights, TREE_BITS);
        let kraft: f64 = lengths
            .iter()
            .filter(|length| **length > 0)
            .map(|length| 2f64.powi(-(u32::from(*length) as i32)))
            .sum();
        assert!(kraft <= 1.0 + 1e-12, "the kraft sum is {kraft}");
        assert!(kraft > 0.5, "the code is far too shallow: {kraft}");
        assert!(
            lengths
                .iter()
                .zip(weights.iter())
                .all(|(length, weight)| *weight == 0 || *length > 0),
            "an active symbol was left without a code"
        );
        assert!(lengths
            .iter()
            .all(|length| u32::from(*length) <= TREE_BITS as u32));
    }

    /// A skewed weight distribution still produces a valid bounded code.
    #[test]
    fn a_skewed_weight_distribution_produces_a_valid_bounded_code() {
        let mut weights = vec![0u32; DISTANCE_SYMBOLS];
        weights[0] = 1_000_000;
        for index in 1..DISTANCE_SYMBOLS {
            weights[index] = 1;
        }
        let lengths = code_lengths(&weights, TREE_BITS);
        let kraft: f64 = lengths
            .iter()
            .filter(|length| **length > 0)
            .map(|length| 2f64.powi(-(u32::from(*length) as i32)))
            .sum();
        assert!(kraft <= 1.0 + 1e-12);
        assert!(kraft > 0.5, "the code is far too shallow: {kraft}");
        assert!(
            lengths
                .iter()
                .zip(weights.iter())
                .all(|(length, weight)| *weight == 0 || *length > 0),
            "an active symbol was left without a code"
        );
        assert!(lengths
            .iter()
            .all(|length| u32::from(*length) <= TREE_BITS as u32));
    }

    /// The stream is byte-identical whichever worker count produced it.
    #[test]
    fn the_stream_does_not_depend_on_the_worker_count() {
        let raw: Vec<u8> = (0..150_000u32).map(|index| (index % 251) as u8).collect();
        let single = deflate(&raw, 6, 1);
        let many = deflate(&raw, 6, 4);
        assert_eq!(single, many);
    }

    /// The bounded worker pool never spawns more threads or runs more blocks
    /// concurrently than the configured `worker_count`, even when there are
    /// many more DEFLATE blocks than workers.
    #[test]
    fn deflate_honors_the_configured_worker_count_ceiling() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        // 9 DEFLATE blocks (each block is 65,535 bytes) so chunks.len() > worker_count.
        let raw: Vec<u8> = (0..(BLOCK_INPUT * 8 + 12_345))
            .map(|index| ((index.wrapping_mul(31) ^ (index >> 7)) & 0xFF) as u8)
            .collect();
        let baseline = deflate(&raw, 6, 1);

        for configured in [1usize, 2, 3] {
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let blocks_seen = AtomicUsize::new(0);
            let threads: Mutex<HashSet<std::thread::ThreadId>> = Mutex::new(HashSet::new());

            let stream = deflate_with_observer(&raw, 6, configured, |_block| {
                let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(current, Ordering::SeqCst);
                threads.lock().unwrap().insert(std::thread::current().id());
                blocks_seen.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(5));
                active.fetch_sub(1, Ordering::SeqCst);
            });

            assert_eq!(
                blocks_seen.load(Ordering::SeqCst),
                9,
                "every DEFLATE block must be observed"
            );
            let observed_peak = peak.load(Ordering::SeqCst);
            let distinct_threads = threads.lock().unwrap().len();
            assert!(
                observed_peak <= configured,
                "configured {configured} workers, but observed {observed_peak} concurrent workers"
            );
            assert!(
                distinct_threads <= configured,
                "configured {configured} workers, but spawned {distinct_threads} distinct worker threads"
            );
            assert_eq!(
                stream, baseline,
                "deflate output with {configured} workers must stay byte-identical"
            );
        }

        // Automatic (`0`) also produces the exact same stream.
        assert_eq!(deflate(&raw, 6, 0), baseline);
    }

    /// Every compression level writes a picture the product decoder reads back,
    /// and every level above stored shrinks a repetitive picture.
    #[test]
    fn every_level_round_trips_and_compresses_repetitive_input() {
        let (width, height) = (64u32, 48u32);
        let mut rgb = Vec::with_capacity((width * height) as usize * 3);
        for y in 0..height {
            for x in 0..width {
                rgb.push(((x / 4) & 0xFF) as u8);
                rgb.push(((y / 4) & 0xFF) as u8);
                rgb.push(0x40u8);
            }
        }
        let picture = Picture::new(width, height, false, &rgb);
        let raw_bytes = (height as usize) * (1 + (width as usize) * 3);
        let mut previous = None;
        for level in 0..=9u8 {
            let options = Options {
                colour_type: ColourType::Rgb,
                bit_depth: 8,
                compression_level: level,
                row_filter: RowFilter::Auto,
                interlace: Interlace::None,
                workers: 1,
                yolo: true,
            };
            let encoded = encode(&picture, &options).expect("the picture encodes");
            let decoded = crate::jpeg2000::image_io::decode_png(&encoded).expect("it decodes");
            assert_eq!(
                (decoded.width, decoded.height),
                (width as usize, height as usize)
            );
            for (index, sample) in rgb.iter().enumerate() {
                let channel = index % 3;
                let x = (index / 3) as u64 % u64::from(width);
                let y = (index / 3) as u64 / u64::from(width);
                assert_eq!(
                    u32::try_from(
                        decoded.components[channel].samples[(y * width as u64 + x) as usize]
                    )
                    .unwrap_or_default(),
                    u32::from(*sample),
                    "level {level} channel {channel} mismatch at ({x},{y})"
                );
            }
            if let Some((previous_level, previous_size)) = previous {
                assert!(
                    encoded.len() <= previous_size,
                    "level {level} grew over level {previous_level}: {} over {previous_size}",
                    encoded.len()
                );
            }
            previous = Some((level, encoded.len()));
        }
        assert!(previous.expect("ten levels ran").1 < raw_bytes);
    }

    /// Sixteen-bit RGBA and Adam7 interlacing round trip too.
    #[test]
    fn sixteen_bit_rgba_and_adam7_round_trip() {
        let (width, height) = (23u32, 17u32);
        let mut rgba: Vec<u16> = Vec::with_capacity((width * height) as usize * 4);
        for y in 0..height {
            for x in 0..width {
                rgba.push(((x * 977) & 0xFFFF) as u16);
                rgba.push(((y * 613) & 0xFFFF) as u16);
                rgba.push((((x + y) * 401) & 0xFFFF) as u16);
                rgba.push(if (x + y) % 3 == 0 { 0x1234 } else { 0xFFFF });
            }
        }
        let bytes = from_rgba16(width, height, &rgba).expect("the samples pack");
        let picture = Picture::new(width, height, true, &bytes);
        for interlace in [Interlace::None, Interlace::Adam7] {
            let options = Options {
                colour_type: ColourType::Rgba,
                bit_depth: 16,
                compression_level: 6,
                row_filter: RowFilter::Auto,
                interlace,
                workers: 1,
                yolo: true,
            };
            let encoded = encode(&picture, &options).expect("the picture encodes");
            let decoded = crate::jpeg2000::image_io::decode_png(&encoded).expect("it decodes");
            assert_eq!(
                (decoded.width, decoded.height),
                (width as usize, height as usize)
            );
            for (index, sample) in rgba.iter().enumerate() {
                let channel = index % 4;
                let x = (index / 4) as u64 % u64::from(width);
                let y = (index / 4) as u64 / u64::from(width);
                assert_eq!(
                    u32::try_from(
                        decoded.components[channel].samples[(y * width as u64 + x) as usize]
                    )
                    .unwrap_or_default(),
                    u32::from(*sample),
                    "{interlace:?} channel {channel} mismatch at ({x},{y})"
                );
            }
        }
    }

    /// A picture the options cannot describe is refused with a truthful reason.
    #[test]
    fn a_picture_the_options_cannot_describe_is_refused() {
        let rgb = vec![0u8; 12];
        let picture = Picture::new(2, 2, false, &rgb);
        let error = encode(
            &picture,
            &Options {
                colour_type: ColourType::Rgba,
                ..Options::default()
            },
        )
        .expect_err("two by two pixels of three samples is not four");
        assert!(
            error.contains("sample bytes"),
            "unexpected refusal: {error}"
        );

        let short = vec![0u8; 11];
        let wrong = Picture::new(2, 2, false, &short);
        assert!(encode(&wrong, &Options::default()).is_err());

        let wide = vec![0u8; 24];
        let depth_mismatch = Picture::new(2, 2, true, &wide);
        assert!(encode(&depth_mismatch, &Options::default()).is_err());

        let depth = encode(
            &Picture::new(1, 1, false, &[0u8; 3]),
            &Options {
                bit_depth: 12,
                ..Options::default()
            },
        );
        assert!(depth.is_err());
    }

    /// Every row filter on its own still round trips.
    #[test]
    fn every_row_filter_round_trips() {
        let (width, height) = (19u32, 9u32);
        let mut rgb = Vec::with_capacity((width * height) as usize * 3);
        for index in 0..(width * height) as usize * 3 {
            rgb.push((index * 37) as u8);
        }
        let picture = Picture::new(width, height, false, &rgb);
        for filter in [
            RowFilter::None,
            RowFilter::Sub,
            RowFilter::Up,
            RowFilter::Average,
            RowFilter::Paeth,
        ] {
            let encoded = encode(
                &picture,
                &Options {
                    row_filter: filter,
                    workers: 1,
                    yolo: true,
                    ..Options::default()
                },
            )
            .expect("the picture encodes");
            let decoded = crate::jpeg2000::image_io::decode_png(&encoded).expect("it decodes");
            for (index, sample) in rgb.iter().enumerate() {
                let channel = index % 3;
                let x = (index / 3) as u64 % u64::from(width);
                let y = (index / 3) as u64 / u64::from(width);
                assert_eq!(
                    u32::try_from(
                        decoded.components[channel].samples[(y * width as u64 + x) as usize]
                    )
                    .unwrap_or_default(),
                    u32::from(*sample),
                    "{} mismatch at sample {index}",
                    filter.label()
                );
            }
        }
    }
}
