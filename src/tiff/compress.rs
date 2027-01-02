//! Pure-Rust strip compressors for the TIFF codec: PackBits, the TIFF LZW
//! variant, and a Deflate encoder built from an LZ77 matcher and a canonical
//! Huffman coder. Every compressor is written from the published format
//! definitions, so the product needs no external codec at runtime (R1).

/// Deflate length code bases and their extra-bit counts.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Deflate distance code bases and their extra-bit counts.
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The order the code-length alphabet is transmitted in a dynamic block.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// One LZ77 token: either a literal byte or a length/distance pair.
#[derive(Clone, Copy)]
enum Token {
    Literal(u8),
    Match { length: u16, distance: u16 },
}

/// The literal/length symbol of a match length.
fn length_symbol(length: u16) -> usize {
    for index in (0..LENGTH_BASE.len()).rev() {
        if length >= LENGTH_BASE[index] {
            return 257 + index;
        }
    }
    257
}

/// The distance symbol of a match distance.
fn distance_symbol(distance: u16) -> usize {
    for index in (0..DISTANCE_BASE.len()).rev() {
        if distance >= DISTANCE_BASE[index] {
            return index;
        }
    }
    0
}

/// A least-significant-bit-first bit sink. Deflate writes whole integers
/// least-significant bit first and Huffman codes most-significant bit first.
struct BitSink {
    bytes: Vec<u8>,
    accumulator: u8,
    held: u32,
}

impl BitSink {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            accumulator: 0,
            held: 0,
        }
    }

    fn bit(&mut self, value: u32) {
        self.accumulator |= ((value & 1) as u8) << self.held;
        self.held += 1;
        if self.held == 8 {
            self.bytes.push(self.accumulator);
            self.accumulator = 0;
            self.held = 0;
        }
    }

    /// Append `width` bits of `value`, least-significant bit first.
    fn write_le(&mut self, value: u32, width: u32) {
        for bit in 0..width {
            self.bit((value >> bit) & 1);
        }
    }

    /// Append `width` bits of `value`, most-significant bit first.
    fn write_msb(&mut self, value: u32, width: u32) {
        for bit in (0..width).rev() {
            self.bit((value >> bit) & 1);
        }
    }

    /// Close the current byte so the next write starts on a byte boundary.
    fn align(&mut self) {
        if self.held != 0 {
            self.bytes.push(self.accumulator);
            self.accumulator = 0;
            self.held = 0;
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if self.held != 0 {
            self.bytes.push(self.accumulator);
        }
        self.bytes
    }
}

/// A most-significant-bit-first code packer for the LZW stream.
struct CodePacker {
    bytes: Vec<u8>,
    current: u8,
    held: u32,
}

impl CodePacker {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            current: 0,
            held: 0,
        }
    }

    fn write(&mut self, code: u32, width: u32) {
        for bit in (0..width).rev() {
            self.current = (self.current << 1) | ((code >> bit) & 1) as u8;
            self.held += 1;
            if self.held == 8 {
                self.bytes.push(self.current);
                self.current = 0;
                self.held = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.held != 0 {
            self.current <<= 8 - self.held;
            self.bytes.push(self.current);
        }
        self.bytes
    }
}

/// The zlib checksum of `data`.
pub fn adler32(data: &[u8]) -> u32 {
    let mut first = 1u32;
    let mut second = 0u32;
    for &byte in data {
        first = (first + u32::from(byte)) % 65_521;
        second = (second + first) % 65_521;
    }
    (second << 16) | first
}

/// PackBits run-length encoding (TIFF compression 32773).
///
/// Runs of three or more equal bytes become a repeat run; everything else is
/// carried as a literal run of at most 128 bytes. The decoder reads a repeat
/// header of `n` as `1 - n` copies, so a run of 129 would land on the no-op
/// byte 0x80 and runs are capped at 128 bytes.
pub fn packbits_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 64 + 1);
    let mut index = 0;
    while index < data.len() {
        let mut run = 1;
        while run < 128 && index + run < data.len() && data[index + run] == data[index] {
            run += 1;
        }
        if run >= 3 {
            out.push((257 - run) as u8);
            out.push(data[index]);
            index += run;
            continue;
        }
        let mut literal_end = (index + 128).min(data.len());
        let mut probe = index + 1;
        while probe < literal_end {
            let mut repeat = 1;
            while repeat < 3 && probe + repeat < literal_end && data[probe + repeat] == data[probe]
            {
                repeat += 1;
            }
            if repeat >= 3 {
                literal_end = probe;
                break;
            }
            probe += 1;
        }
        let count = literal_end - index;
        out.push(count as u8 - 1);
        out.extend_from_slice(&data[index..literal_end]);
        index = literal_end;
    }
    out
}

/// The TIFF LZW variant (TIFF compression 5).
///
/// Codes are written most-significant bit first, the table resets at 4096
/// entries, and the code width follows the 511/1023/2047 early-change
/// thresholds this product's still decoder reads.
pub fn lzw_encode(data: &[u8]) -> Vec<u8> {
    const CLEAR: u32 = 256;
    const END: u32 = 257;
    const FIRST: u32 = 258;
    const FULL: u32 = 4096;

    let mut packer = CodePacker::new();
    let mut dictionary: std::collections::HashMap<(u32, u8), u32> =
        std::collections::HashMap::with_capacity(4096);
    let mut next = FIRST;
    let mut width = 9u32;
    let mut previous: Option<u32> = None;
    packer.write(CLEAR, width);
    for &byte in data {
        let byte = u32::from(byte);
        match previous {
            None => previous = Some(byte),
            Some(code) => match dictionary.get(&(code, byte as u8)) {
                Some(&found) => previous = Some(found),
                None => {
                    packer.write(code, width);
                    if next < FULL {
                        dictionary.insert((code, byte as u8), next);
                        next += 1;
                        // The decoder builds its table one code later than this
                        // encoder builds its dictionary, so its 511/1023/2047
                        // table lengths line up with 512/1024/2048 dictionary
                        // entries here.
                        width = match next {
                            512 => 10,
                            1024 => 11,
                            2048 => 12,
                            _ => width,
                        };
                    }
                    previous = Some(byte);
                }
            },
        }
    }
    if let Some(code) = previous {
        packer.write(code, width);
    }
    packer.write(END, width);
    packer.finish()
}

/// The search effort a compression level asks of the LZ77 matcher.
struct SearchPlan {
    hash_bits: u32,
    chain: usize,
    lazy: bool,
    stored: bool,
}

fn search_plan(level: u32) -> SearchPlan {
    match level {
        0 => SearchPlan {
            hash_bits: 12,
            chain: 0,
            lazy: false,
            stored: true,
        },
        1 => SearchPlan {
            hash_bits: 12,
            chain: 16,
            lazy: false,
            stored: false,
        },
        2 => SearchPlan {
            hash_bits: 14,
            chain: 32,
            lazy: false,
            stored: false,
        },
        3 => SearchPlan {
            hash_bits: 15,
            chain: 48,
            lazy: false,
            stored: false,
        },
        4 => SearchPlan {
            hash_bits: 15,
            chain: 64,
            lazy: false,
            stored: false,
        },
        5 => SearchPlan {
            hash_bits: 15,
            chain: 96,
            lazy: true,
            stored: false,
        },
        6 => SearchPlan {
            hash_bits: 16,
            chain: 128,
            lazy: true,
            stored: false,
        },
        7 => SearchPlan {
            hash_bits: 16,
            chain: 192,
            lazy: true,
            stored: false,
        },
        8 => SearchPlan {
            hash_bits: 17,
            chain: 320,
            lazy: true,
            stored: false,
        },
        _ => SearchPlan {
            hash_bits: 17,
            chain: 512,
            lazy: true,
            stored: false,
        },
    }
}

/// The LZ77 matcher state, shared across the blocks of one stream.
struct Matcher {
    head: Vec<u32>,
    previous: Vec<u32>,
    hash_mask: u32,
    chain: usize,
    lazy: bool,
}

impl Matcher {
    fn new(length: usize, plan: &SearchPlan) -> Self {
        let size = 1usize << plan.hash_bits;
        Self {
            head: vec![0; size],
            previous: vec![0; length],
            hash_mask: (size as u32) - 1,
            chain: plan.chain,
            lazy: plan.lazy,
        }
    }

    fn hash(&self, data: &[u8], at: usize) -> u32 {
        let a = u32::from(*data.get(at).unwrap_or(&0));
        let b = u32::from(*data.get(at + 1).unwrap_or(&0));
        let c = u32::from(*data.get(at + 2).unwrap_or(&0));
        let mixed = (a << 21) ^ (b << 14) ^ (c << 7) ^ (a * 31 + b * 17 + c);
        mixed & self.hash_mask
    }

    fn link(&mut self, data: &[u8], at: usize) {
        let slot = self.hash(data, at) as usize;
        self.previous[at] = self.head[slot];
        self.head[slot] = u32::try_from(at + 1).unwrap_or(u32::MAX);
    }

    /// The longest match at `at`: its length and its distance.
    fn match_at(&self, data: &[u8], at: usize) -> (usize, u16) {
        if at + 2 >= data.len() {
            return (0, 0);
        }
        let slot = self.hash(data, at) as usize;
        let mut candidate = self.head[slot];
        let mut best_length = 0usize;
        let mut best_distance = 0u16;
        let mut steps = 0usize;
        while candidate != 0 && steps < self.chain {
            steps += 1;
            let start = (candidate - 1) as usize;
            if start < at && at - start <= 32_768 {
                let limit = (data.len() - at).min(258);
                let mut length = 0usize;
                while length < limit && data[start + length] == data[at + length] {
                    length += 1;
                }
                if length > best_length {
                    best_length = length;
                    best_distance = u16::try_from(at - start).unwrap_or(u16::MAX);
                    if length >= 258 {
                        break;
                    }
                }
            }
            candidate = self.previous[start];
        }
        if best_length >= 3 {
            (best_length, best_distance)
        } else {
            (0, 0)
        }
    }

    /// The tokens for `data[start..end]`, linking every position it covers.
    fn tokens(&mut self, data: &[u8], start: usize, end: usize) -> Vec<Token> {
        let mut tokens = Vec::new();
        let mut at = start;
        while at < end {
            let (length, distance) = self.match_at(data, at);
            if length >= 3 && self.lazy && at + 1 < end {
                let (later_length, later_distance) = self.match_at(data, at + 1);
                if later_length > length + 1 {
                    tokens.push(Token::Literal(data[at]));
                    self.link(data, at);
                    at += 1;
                    let stop = (at + later_length).min(end);
                    // A match clipped to the block edge can fall below the
                    // three-byte minimum a length symbol can carry.
                    if stop - at >= 3 {
                        tokens.push(Token::Match {
                            length: (stop - at) as u16,
                            distance: later_distance,
                        });
                    } else {
                        for position in at..stop {
                            tokens.push(Token::Literal(data[position]));
                        }
                    }
                    for follow in at..(at + later_length).min(data.len()) {
                        self.link(data, follow);
                    }
                    at = stop;
                    continue;
                }
            }
            if length >= 3 {
                let stop = (at + length).min(end);
                if stop - at >= 3 {
                    tokens.push(Token::Match {
                        length: (stop - at) as u16,
                        distance,
                    });
                } else {
                    for position in at..stop {
                        tokens.push(Token::Literal(data[position]));
                    }
                }
                for follow in at..(at + length).min(data.len()) {
                    self.link(data, follow);
                }
                at = stop;
                continue;
            }
            tokens.push(Token::Literal(data[at]));
            self.link(data, at);
            at += 1;
        }
        tokens
    }
}

/// A Huffman code table: one code length and one canonical code per symbol.
struct HuffmanTable {
    lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl HuffmanTable {
    fn empty(symbols: usize) -> Self {
        Self {
            lengths: vec![0; symbols],
            codes: vec![0; symbols],
        }
    }
}

/// Canonical codes for a table of code lengths.
fn canonical_codes(lengths: &[u8]) -> Vec<u16> {
    let mut counts = vec![0u16; 16];
    for &length in lengths.iter() {
        if length > 0 {
            counts[length as usize] = counts[length as usize].saturating_add(1);
        }
    }
    let mut next = vec![0u16; 16];
    let mut code = 0u32;
    for length in 1..=15usize {
        code = (code + u32::from(counts[length - 1])) << 1;
        next[length] = code as u16;
    }
    let mut codes = vec![0u16; lengths.len()];
    for (index, &length) in lengths.iter().enumerate() {
        if length > 0 {
            codes[index] = next[length as usize];
            next[length as usize] = next[length as usize].wrapping_add(1);
        }
    }
    codes
}

/// A Huffman table built by merging the two cheapest subtrees until one tree
/// remains, length-limited to `max_bits` via Kraft-preserving redistribution.
/// Ties break on the symbol index, so the result is deterministic.
fn build_huffman_limited(frequencies: &[u32], max_bits: u8) -> HuffmanTable {
    let mut lengths = vec![0u8; frequencies.len()];
    let live: Vec<usize> = (0..frequencies.len()).filter(|&i| frequencies[i] > 0).collect();
    match live.len() {
        0 => return HuffmanTable::empty(frequencies.len()),
        1 => {
            lengths[live[0]] = 1;
            return HuffmanTable {
                codes: canonical_codes(&lengths),
                lengths,
            };
        }
        _ => {}
    }
    // Internal nodes carry two child indexes; leaves carry -1.
    struct Node {
        weight: u64,
        left: i64,
        right: i64,
    }
    let mut nodes: Vec<Node> = Vec::with_capacity(2 * live.len());
    for &index in live.iter() {
        nodes.push(Node {
            weight: u64::from(frequencies[index]),
            left: -1,
            right: -1,
        });
    }
    #[derive(PartialOrd, Ord, Eq, PartialEq)]
    struct Item(u64, usize);
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<Item>> =
        std::collections::BinaryHeap::new();
    for position in 0..nodes.len() {
        heap.push(std::cmp::Reverse(Item(nodes[position].weight, position)));
    }
    while heap.len() > 1 {
        let left = heap.pop().expect("the merge heap holds a node").0 .1;
        let right = heap.pop().expect("the merge heap holds two nodes").0 .1;
        let merged = nodes.len();
        nodes.push(Node {
            weight: nodes[left].weight + nodes[right].weight,
            left: left as i64,
            right: right as i64,
        });
        heap.push(std::cmp::Reverse(Item(nodes[merged].weight, merged)));
    }
    let root = heap.pop().expect("the merge heap holds a root").0 .1;
    let mut stack = vec![(root, 0u16)];
    while let Some((position, depth)) = stack.pop() {
        let node = &nodes[position];
        if node.left < 0 {
            let symbol = live[position];
            lengths[symbol] = depth.min(255) as u8;
            continue;
        }
        stack.push((node.left as usize, depth + 1));
        stack.push((node.right as usize, depth + 1));
    }
    let mut clamped = false;
    for &sym in &live {
        if lengths[sym] > max_bits {
            lengths[sym] = max_bits;
            clamped = true;
        }
    }
    if clamped {
        let target = 1u64 << max_bits;
        let mut kraft: u64 = live
            .iter()
            .map(|&sym| 1u64 << (max_bits - lengths[sym]))
            .sum();
        while kraft > target {
            let chosen = live
                .iter()
                .copied()
                .filter(|&sym| lengths[sym] < max_bits)
                .max_by_key(|&sym| (lengths[sym], std::cmp::Reverse(frequencies[sym])))
                .expect("at least one symbol is shorter than max_bits");
            lengths[chosen] += 1;
            kraft -= 1u64 << (max_bits - lengths[chosen]);
        }
        while kraft < target {
            let deficit = target - kraft;
            let Some(chosen) = live
                .iter()
                .copied()
                .filter(|&sym| lengths[sym] > 1 && (1u64 << (max_bits - lengths[sym])) <= deficit)
                .max_by_key(|&sym| (frequencies[sym], std::cmp::Reverse(lengths[sym])))
            else {
                break;
            };
            kraft += 1u64 << (max_bits - lengths[chosen]);
            lengths[chosen] -= 1;
        }
    }
    HuffmanTable {
        codes: canonical_codes(&lengths),
        lengths,
    }
}

/// Build a 15-bit-limited Deflate Huffman table.
fn build_huffman(frequencies: &[u32]) -> HuffmanTable {
    build_huffman_limited(frequencies, 15)
}

/// The fixed literal/length and distance tables the standard defines.
fn fixed_tables() -> (HuffmanTable, HuffmanTable) {
    let mut lengths = vec![0u8; 288];
    let mut codes = vec![0u16; 288];
    for index in 0..=143usize {
        lengths[index] = 8;
        codes[index] = 0x30 + index as u16;
    }
    for index in 144..=255usize {
        lengths[index] = 9;
        codes[index] = 0x190 + (index - 144) as u16;
    }
    for index in 256..=279usize {
        lengths[index] = 7;
        codes[index] = index as u16 - 256;
    }
    for index in 280..=287usize {
        lengths[index] = 8;
        codes[index] = 0xc0 + (index - 280) as u16;
    }
    let fixed_length = HuffmanTable { lengths, codes };
    let fixed_distance = HuffmanTable {
        lengths: vec![5; 30],
        codes: (0..30).map(|index| index as u16).collect(),
    };
    (fixed_length, fixed_distance)
}

/// The bit cost of one block, for choosing between the fixed and dynamic
/// Huffman tables.
fn block_cost(tokens: &[Token], lengths: &HuffmanTable, distances: &HuffmanTable) -> u64 {
    let mut cost = 0u64;
    for token in tokens {
        match *token {
            Token::Literal(byte) => cost += u64::from(lengths.lengths[byte as usize]),
            Token::Match { length, distance } => {
                let symbol = length_symbol(length);
                let distance = distance_symbol(distance);
                cost += u64::from(lengths.lengths[symbol]);
                cost += u64::from(LENGTH_EXTRA[symbol - 257]);
                cost += u64::from(distances.lengths[distance]);
                cost += u64::from(DISTANCE_EXTRA[distance]);
            }
        }
    }
    cost
}

/// The bit cost of the dynamic header that describes two code tables.
fn dynamic_header_cost(lengths: &HuffmanTable, distances: &HuffmanTable) -> u64 {
    let mut cost = 3 + 5 + 5 + 4 + 19 * 3;
    for &length in lengths.lengths.iter().take(lengths.lengths.len()) {
        cost += u64::from(length);
    }
    for &length in distances.lengths.iter().take(30) {
        cost += u64::from(length);
    }
    cost
}

/// Write one deflate block holding `tokens`.
fn write_block(
    sink: &mut BitSink,
    tokens: &[Token],
    final_block: bool,
    lengths: &HuffmanTable,
    distances: &HuffmanTable,
) {
    let usable = lengths
        .lengths
        .iter()
        .all(|&length| length <= 15)
        && distances.lengths.iter().all(|&length| length <= 15);
    let dynamic_bits = if usable {
        block_cost(tokens, lengths, distances) + dynamic_header_cost(lengths, distances)
    } else {
        u64::MAX
    };
    let (fixed_length, fixed_distance) = fixed_tables();
    let fixed_bits = block_cost(tokens, &fixed_length, &fixed_distance);
    if dynamic_bits <= fixed_bits {
        sink.write_le(if final_block { 1 } else { 0 }, 1);
        sink.write_le(2, 2);
        write_dynamic_header(sink, lengths, distances);
        write_tokens(sink, tokens, lengths, distances);
    } else {
        sink.write_le(if final_block { 1 } else { 0 }, 1);
        sink.write_le(1, 2);
        write_tokens(sink, tokens, &fixed_length, &fixed_distance);
    }
}

fn write_tokens(
    sink: &mut BitSink,
    tokens: &[Token],
    lengths: &HuffmanTable,
    distances: &HuffmanTable,
) {
    for token in tokens {
        match *token {
            Token::Literal(byte) => {
                let symbol = byte as usize;
                sink.write_msb(
                    u32::from(lengths.codes[symbol]),
                    u32::from(lengths.lengths[symbol]),
                );
            }
            Token::Match { length, distance } => {
                let symbol = length_symbol(length);
                let distance_symbol = distance_symbol(distance);
                sink.write_msb(
                    u32::from(lengths.codes[symbol]),
                    u32::from(lengths.lengths[symbol]),
                );
                if LENGTH_EXTRA[symbol - 257] > 0 {
                    sink.write_le(
                        u32::from(length) - u32::from(LENGTH_BASE[symbol - 257]),
                        u32::from(LENGTH_EXTRA[symbol - 257]),
                    );
                }
                sink.write_msb(
                    u32::from(distances.codes[distance_symbol]),
                    u32::from(distances.lengths[distance_symbol]),
                );
                if DISTANCE_EXTRA[distance_symbol] > 0 {
                    sink.write_le(
                        u32::from(distance) - u32::from(DISTANCE_BASE[distance_symbol]),
                        u32::from(DISTANCE_EXTRA[distance_symbol]),
                    );
                }
            }
        }
    }
    sink.write_msb(
        u32::from(lengths.codes[256]),
        u32::from(lengths.lengths[256]),
    );
}

fn write_dynamic_header(sink: &mut BitSink, lengths: &HuffmanTable, distances: &HuffmanTable) {
    // The scan covers the whole literal/length alphabet, so a table that gave
    // the reserved symbols 286 and 287 codes still transmits a complete set.
    let mut last_length = 257;
    for symbol in (257..lengths.lengths.len()).rev() {
        if lengths.lengths[symbol] > 0 {
            last_length = symbol;
            break;
        }
    }
    let mut last_distance = 0;
    for symbol in (0..30).rev() {
        if distances.lengths[symbol] > 0 {
            last_distance = symbol;
            break;
        }
    }
    // The literal, end-of-block and length code lengths come first, then the
    // distance code lengths, in exactly the order the code-length decoder
    // rebuilds them.
    let mut sequence: Vec<u8> = Vec::with_capacity(last_length + last_distance + 2);
    sequence.extend_from_slice(&lengths.lengths[0..=last_length]);
    sequence.extend_from_slice(&distances.lengths[0..=last_distance]);

    // Run-length encode the sequence with the code-length alphabet.
    let mut runs: Vec<(u8, u32)> = Vec::new();
    let mut index = 0usize;
    while index < sequence.len() {
        let value = sequence[index];
        let mut repeat = 1usize;
        while index + repeat < sequence.len() && sequence[index + repeat] == value {
            repeat += 1;
        }
        runs.push((value, repeat as u32));
        index += repeat;
    }
    let mut symbols: Vec<(u8, u32)> = Vec::new();
    for &(value, repeat) in runs.iter() {
        let mut remaining = repeat;
        if value == 0 {
            while remaining >= 11 {
                let take = remaining.min(138);
                symbols.push((18, take));
                remaining -= take;
            }
            while remaining >= 3 {
                let take = remaining.min(10);
                symbols.push((17, take));
                remaining -= take;
            }
            while remaining > 0 {
                symbols.push((0, 1));
                remaining -= 1;
            }
            continue;
        }
        symbols.push((value, 1));
        remaining -= 1;
        while remaining >= 3 {
            let take = remaining.min(6);
            symbols.push((16, take));
            remaining -= take;
        }
        while remaining > 0 {
            symbols.push((value, 1));
            remaining -= 1;
        }
    }
    let mut frequency = vec![0u32; 19];
    for &(symbol, _) in symbols.iter() {
        frequency[symbol as usize] += 1;
    }
    // Code-length Huffman code lengths are encoded in 3 bits (RFC 1951), so
    // the code-length tree must be limited to at most 7 bits.
    let tree = build_huffman_limited(&frequency, 7);
    let mut count = 19;
    while count > 4 && tree.lengths[CODE_LENGTH_ORDER[count - 1]] == 0 {
        count -= 1;
    }
    sink.write_le(last_length as u32 - 256, 5);
    sink.write_le(last_distance as u32 + 1 - 1, 5);
    sink.write_le(count as u32 - 4, 4);
    for position in 0..count {
        sink.write_le(u32::from(tree.lengths[CODE_LENGTH_ORDER[position]]), 3);
    }
    for &(symbol, repeat) in symbols.iter() {
        sink.write_msb(
            u32::from(tree.codes[symbol as usize]),
            u32::from(tree.lengths[symbol as usize]),
        );
        match symbol {
            16 => sink.write_le(repeat - 3, 2),
            17 => sink.write_le(repeat - 3, 3),
            18 => sink.write_le(repeat - 11, 7),
            _ => {}
        }
    }
}

/// A zlib stream (RFC 1950) holding the deflate encoding of `data`.
///
/// The compression level selects the LZ77 search effort; level 0 stores the
/// input in uncompressed deflate blocks.
pub fn zlib_encode(data: &[u8], level: u32) -> Vec<u8> {
    let plan = search_plan(level);
    let mut sink = BitSink::new();
    if plan.stored {
        let mut start = 0;
        loop {
            let end = (start + 65_535).min(data.len());
            let final_block = end >= data.len();
            sink.write_le(if final_block { 1 } else { 0 }, 1);
            sink.write_le(0, 2);
            sink.align();
            let length = (end - start) as u16;
            sink.write_le(u32::from(length), 16);
            sink.write_le(!u32::from(length), 16);
            for &byte in &data[start..end] {
                sink.write_le(u32::from(byte), 8);
            }
            if final_block {
                break;
            }
            start = end;
        }
    } else {
        let mut matcher = Matcher::new(data.len(), &plan);
        let mut start = 0;
        loop {
            let end = (start + 65_535).min(data.len());
            let final_block = end >= data.len();
            let tokens = matcher.tokens(data, start, end);
            let mut length_frequency = vec![0u32; 288];
            let mut distance_frequency = vec![0u32; 30];
            // The end-of-block symbol always closes a block, so it always
            // needs a code of its own.
            length_frequency[256] = 1;
            for token in tokens.iter() {
                match *token {
                    Token::Literal(byte) => length_frequency[byte as usize] += 1,
                    Token::Match { length, distance } => {
                        length_frequency[length_symbol(length)] += 1;
                        distance_frequency[distance_symbol(distance)] += 1;
                    }
                }
            }
            let lengths = build_huffman(&length_frequency);
            let distances = build_huffman(&distance_frequency);
            write_block(&mut sink, &tokens, final_block, &lengths, &distances);
            if final_block {
                break;
            }
            start = end;
        }
    }
    let body = sink.into_bytes();
    let mut out = Vec::with_capacity(body.len() + 6);
    out.push(0x78);
    out.push(if level >= 6 { 0x9c } else { 0x01 });
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Unpacks a zlib stream (RFC 1950) into `size` bytes.
///
/// The stream is the one `zlib_encode` writes, and the number of bytes it
/// holds is named by the caller, because a zlib stream carries no length of
/// its own.
pub fn zlib_inflate(data: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(size);
    crate::preview_media_io::inflate_zlib_into_public(data, &mut out, size)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inflate a zlib stream with the product's own inflate and compare it.
    fn round_trip(data: &[u8], level: u32) -> Vec<u8> {
        let stream = zlib_encode(data, level);
        let mut out = Vec::new();
        crate::preview_media_io::inflate_zlib_into_public(&stream, &mut out, data.len() + 1)
            .expect("the product inflate reads the stream");
        out
    }

    #[test]
    fn packbits_covers_runs_and_literals() {
        let mut data = vec![7u8; 300];
        data.extend_from_slice(b"the quick brown fox jumps over the lazy dog");
        data.extend_from_slice(&[0u8; 128]);
        let encoded = packbits_encode(&data);
        let mut out = Vec::new();
        let mut index = 0;
        while index < encoded.len() {
            let header = encoded[index] as i8;
            index += 1;
            if header >= 0 {
                let count = header as usize + 1;
                out.extend_from_slice(&encoded[index..index + count]);
                index += count;
            } else if header != -128 {
                let count = (-i32::from(header)) as usize + 1;
                out.resize(out.len() + count, encoded[index]);
                index += 1;
            }
        }
        assert_eq!(out, data);
    }

    #[test]
    fn lzw_round_trips_through_the_product_decoder() {
        let mut data: Vec<u8> = Vec::new();
        for index in 0..40_000u32 {
            data.push((index % 251) as u8);
            if index % 97 == 0 {
                data.extend_from_slice(b"TIFFSEQUENCE");
            }
        }
        let encoded = lzw_encode(&data);
        let decoded = crate::preview_stills::tiff_lzw_decode(&encoded, data.len())
            .expect("the product LZW decoder reads the stream");
        assert_eq!(decoded, data);
    }

    #[test]
    fn deflate_round_trips_every_level() {
        let mut data = Vec::new();
        for index in 0..70_000u32 {
            data.extend_from_slice(&(index.wrapping_mul(2_654_435_761) >> 7).to_be_bytes());
        }
        let prefix = data[..20_000].to_vec();
        data.extend_from_slice(&prefix);
        for level in 0..=9 {
            let decoded = round_trip(&data, level);
            assert_eq!(decoded, data, "level {level}");
        }
    }

    #[test]
    fn deflate_handles_uniform_and_empty_input() {
        let uniform = vec![128u8; 100_000];
        assert_eq!(round_trip(&uniform, 6), uniform);
        assert_eq!(round_trip(&[], 6), Vec::<u8>::new());
        assert_eq!(round_trip(&[1, 2, 3], 9), vec![1, 2, 3]);
    }

    #[test]
    fn deflate_compresses_repetitive_raster_data() {
        let mut data = Vec::new();
        for row in 0..64u32 {
            for column in 0..64u32 {
                data.extend_from_slice(&[
                    ((column * 4 + row) % 256) as u8,
                    ((column * 2 + row) % 256) as u8,
                    ((column + row * 3) % 256) as u8,
                    255,
                ]);
            }
        }
        let stream = zlib_encode(&data, 6);
        assert!(stream.len() < data.len(), "the stream must be smaller");
        assert_eq!(round_trip(&data, 6), data);
    }

    #[test]
    fn huffman_tables_stay_within_fifteen_bits() {
        // A strongly skewed distribution is the case that can overflow the
        // fifteen-bit dynamic limit; the writer must still produce a stream.
        let mut frequency = vec![0u32; 288];
        frequency[0] = 1_000_000;
        for symbol in 1..288 {
            frequency[symbol] = 1;
        }
        let table = build_huffman(&frequency);
        assert!(table.lengths.iter().all(|&length| length <= 15));
        let tokens: Vec<Token> = (0..5_000u32)
            .map(|index| {
                if index % 4 == 0 {
                    Token::Literal(0)
                } else {
                    Token::Literal((index % 256) as u8)
                }
            })
            .collect();
        let distances = build_huffman(&vec![1; 30]);
        let mut sink = BitSink::new();
        write_block(&mut sink, &tokens, true, &table, &distances);
        let mut expected = Vec::new();
        for token in tokens.iter() {
            match *token {
                Token::Literal(byte) => expected.push(byte),
                Token::Match { .. } => {}
            }
        }
        let mut stream = vec![0x78, 0x9c];
        stream.extend_from_slice(&sink.into_bytes());
        stream.extend_from_slice(&adler32(&expected).to_be_bytes());
        let mut out = Vec::new();
        crate::preview_media_io::inflate_zlib_into_public(&stream, &mut out, 60_000)
            .expect("the skewed block inflates");
        assert_eq!(out, expected);
    }
}