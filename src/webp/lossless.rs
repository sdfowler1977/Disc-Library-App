//! The lossless (VP8L) encoder.
//!
//! The bitstream follows the WebP lossless format: a five byte header, an
//! optional transform chain, an optional colour cache, five prefix codes and
//! the coded pixels. Only this crate reads or writes it.
//!
//! Pixels travel as four bytes each in alpha, red, green and blue order, the
//! order the format packs them in.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::PLANE_OFFSETS;

/// The literal values one channel alphabet carries.
const LITERAL_CODES: usize = 256;
/// The length prefix codes the green alphabet carries.
const LENGTH_CODES: usize = 24;
/// The distance prefix codes the distance alphabet carries.
const DISTANCE_CODES: usize = 40;
/// The symbols the code-length alphabet carries.
const CODE_LENGTH_CODES: usize = 19;
/// The order the code-length symbols are written in.
const CODE_LENGTH_ORDER: [usize; CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
/// The longest code a channel alphabet may carry.
const MAX_CODE_LENGTH: u32 = 15;
/// The longest code the code-length alphabet may carry.
const MAX_CODE_LENGTH_CODE_LENGTH: u32 = 7;
/// The multiplier the colour cache hashes a pixel with.
const CACHE_MULTIPLIER: u32 = 0x1e35_a7bd;
/// The shortest copy worth coding.
const MIN_COPY: usize = 4;
/// The longest copy one length code carries.
const MAX_COPY: usize = 4096;
/// Forty distance symbols represent 20 bits including 120 plane codes.
const WINDOW: usize = (1 << 20) - 120;
/// The number of slots the match table keeps.
const MATCH_SLOTS: usize = 1 << 16;

/// The bitstream header the lossless format opens every picture with.
const SIGNATURE: u32 = 0x2f;

/// A writer that packs bits least significant first, the order the lossless
/// bitstream stores them in.
struct BitWriter {
    bytes: Vec<u8>,
    pending: u64,
    pending_bits: u32,
}

impl BitWriter {
    /// A writer with an empty stream.
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            pending: 0,
            pending_bits: 0,
        }
    }

    /// Write `count` bits of `value`, least significant bit first.
    fn write_bits(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        let masked = if count >= 32 {
            value
        } else {
            value & ((1u32 << count) - 1)
        };
        self.pending |= u64::from(masked) << self.pending_bits;
        self.pending_bits += count;
        while self.pending_bits >= 8 {
            self.bytes.push((self.pending & 0xff) as u8);
            self.pending >>= 8;
            self.pending_bits -= 8;
        }
    }

    /// Write a prefix code, the most significant bit of the code first.
    fn write_code(&mut self, code: u32, length: u32) {
        let mut reversed = 0u32;
        for bit in 0..length {
            reversed |= ((code >> (length - 1 - bit)) & 1) << bit;
        }
        self.write_bits(reversed, length);
    }

    /// The bytes written so far, padded to a whole byte.
    fn finish(mut self) -> Vec<u8> {
        if self.pending_bits > 0 {
            self.bytes.push((self.pending & 0xff) as u8);
        }
        self.bytes
    }
}

/// A canonical prefix code over one alphabet.
struct PrefixCode {
    /// The number of bits each symbol carries; zero marks an unused symbol.
    lengths: Vec<u8>,
    /// The code each symbol carries.
    codes: Vec<u32>,
    /// Whether the alphabet carries one symbol only.
    single: bool,
}

impl PrefixCode {
    /// The canonical codes the lengths describe.
    ///
    /// The codes grow with the length, and within one length the smaller
    /// symbol takes the smaller code, which is the order every reader of the
    /// format builds them in.
    fn canonical(lengths: &[u8]) -> PrefixCode {
        let mut counts = [0u32; 16];
        let mut used = 0usize;
        for &length in lengths {
            if length > 0 {
                counts[usize::from(length)] += 1;
                used += 1;
            }
        }
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for length in 1..16 {
            next[length] = code;
            code = (code + counts[length]) << 1;
        }
        let mut codes = vec![0u32; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                codes[symbol] = next[usize::from(length)];
                next[usize::from(length)] += 1;
            }
        }
        PrefixCode {
            lengths: lengths.to_vec(),
            codes,
            single: used <= 1,
        }
    }

    /// Write the code a symbol carries.
    ///
    /// An alphabet with one symbol spends no bits at all: the reader knows
    /// the symbol before it reads the picture.
    fn write_symbol(&self, writer: &mut BitWriter, symbol: usize) {
        if self.single {
            return;
        }
        writer.write_code(self.codes[symbol], u32::from(self.lengths[symbol]));
    }
}

/// The code lengths that give the symbols their shortest codes.
///
/// A tree deeper than the format allows cannot be written down. Flattening
/// the distribution keeps every symbol and shortens the deepest codes until
/// the tree fits, and a distribution of equal weights always fits.
fn huffman_lengths(frequencies: &[u64], max_length: u32) -> Vec<u8> {
    let mut weights = frequencies.to_vec();
    loop {
        let lengths = tree_lengths(&weights);
        if lengths
            .iter()
            .all(|&length| u32::from(length) <= max_length)
        {
            return lengths;
        }
        for weight in weights.iter_mut() {
            *weight = (*weight + 1) / 2;
        }
    }
}

/// The code lengths a Huffman tree over the weights gives.
fn tree_lengths(weights: &[u64]) -> Vec<u8> {
    let used: Vec<usize> = (0..weights.len()).filter(|&s| weights[s] > 0).collect();
    let mut lengths = vec![0u8; weights.len()];
    if used.is_empty() {
        return lengths;
    }
    if used.len() == 1 {
        lengths[used[0]] = 1;
        return lengths;
    }

    // The leaves come first, the nodes that merge them follow.
    let mut children: Vec<Option<(usize, usize)>> = vec![None; weights.len()];
    let mut heap: BinaryHeap<Reverse<(u64, u64)>> = BinaryHeap::new();
    let mut order_to_node: Vec<usize> = Vec::with_capacity(used.len() * 2);
    for (order, &symbol) in used.iter().enumerate() {
        heap.push(Reverse((weights[symbol], order as u64)));
        order_to_node.push(symbol);
    }
    let mut order = used.len() as u64;
    while heap.len() > 1 {
        let Reverse((left_weight, left_order)) = heap.pop().expect("a node remains");
        let Reverse((right_weight, right_order)) = heap.pop().expect("a node remains");
        let left = order_to_node[left_order as usize];
        let right = order_to_node[right_order as usize];
        let node = children.len();
        children.push(Some((left, right)));
        order_to_node.push(node);
        heap.push(Reverse((left_weight + right_weight, order)));
        order += 1;
    }
    let Reverse((_, root_order)) = *heap.peek().expect("the tree has a root");
    let root = order_to_node[root_order as usize];

    let mut stack = vec![(root, 0u32)];
    while let Some((node, depth)) = stack.pop() {
        match children[node] {
            Some((left, right)) => {
                stack.push((left, depth + 1));
                stack.push((right, depth + 1));
            }
            None => {
                lengths[node] = depth.min(255) as u8;
            }
        }
    }
    lengths
}

/// One code-length symbol and the value that follows it.
struct CodeLength {
    /// The code-length symbol.
    symbol: u8,
    /// The value the symbol's extra bits carry.
    extra: u32,
}

/// Compress the code lengths of one alphabet into code-length symbols.
fn code_length_symbols(lengths: &[u8]) -> Vec<CodeLength> {
    let mut out: Vec<CodeLength> = Vec::new();
    let mut index = 0usize;
    while index < lengths.len() {
        let value = lengths[index];
        if value == 0 {
            let mut run = 1usize;
            while index + run < lengths.len() && lengths[index + run] == 0 {
                run += 1;
            }
            let mut left = run;
            while left >= 11 {
                let take = left.min(138);
                out.push(CodeLength {
                    symbol: 18,
                    extra: (take - 11) as u32,
                });
                index += take;
                left -= take;
            }
            while left >= 3 {
                let take = left.min(10);
                out.push(CodeLength {
                    symbol: 17,
                    extra: (take - 3) as u32,
                });
                index += take;
                left -= take;
            }
            while left > 0 {
                out.push(CodeLength {
                    symbol: 0,
                    extra: 0,
                });
                index += 1;
                left -= 1;
            }
        } else {
            out.push(CodeLength {
                symbol: value,
                extra: 0,
            });
            index += 1;
            // The run counts the symbols that follow the one just written.
            let mut run = 0usize;
            while index + run < lengths.len() && lengths[index + run] == value {
                run += 1;
            }
            let mut left = run;
            while left >= 3 {
                let take = left.min(6);
                out.push(CodeLength {
                    symbol: 16,
                    extra: (take - 3) as u32,
                });
                index += take;
                left -= take;
            }
            while left > 0 {
                out.push(CodeLength {
                    symbol: value,
                    extra: 0,
                });
                index += 1;
                left -= 1;
            }
        }
    }
    out
}

/// Write one prefix code into the bitstream.
fn write_prefix_code(writer: &mut BitWriter, code: &PrefixCode) {
    let used: Vec<usize> = (0..code.lengths.len())
        .filter(|&symbol| code.lengths[symbol] > 0)
        .collect();
    if used.is_empty() {
        // An alphabet that carries nothing names a single symbol, which the
        // reader never reaches for.
        writer.write_bits(1, 1);
        writer.write_bits(0, 1);
        writer.write_bits(0, 1);
        writer.write_bits(0, 1);
        return;
    }
    // The simple form carries one or two symbols and spends fewer bits than
    // the general form, but it can only name symbols below 256.
    if used.len() <= 2 && used.iter().all(|&symbol| symbol < 256) {
        writer.write_bits(1, 1);
        writer.write_bits((used.len() - 1) as u32, 1);
        // The first symbol travels in one bit when it is small enough.
        let first_is_wide = used[0] >= 2;
        writer.write_bits(u32::from(first_is_wide), 1);
        if first_is_wide {
            writer.write_bits(used[0] as u32, 8);
        } else {
            writer.write_bits(used[0] as u32, 1);
        }
        if used.len() == 2 {
            writer.write_bits(used[1] as u32, 8);
        }
        return;
    }

    // The general form carries a code over the code-length symbols, and the
    // lengths of the alphabet under it.
    let symbols = code_length_symbols(&code.lengths);
    let mut frequencies = [0u64; CODE_LENGTH_CODES];
    for entry in &symbols {
        frequencies[usize::from(entry.symbol)] += 1;
    }
    let lengths = huffman_lengths(&frequencies, MAX_CODE_LENGTH_CODE_LENGTH);
    let lengths_code = PrefixCode::canonical(&lengths);

    let mut written = 4usize;
    for (position, &symbol) in CODE_LENGTH_ORDER.iter().enumerate() {
        if lengths[symbol] > 0 {
            written = written.max(position + 1);
        }
    }
    writer.write_bits(0, 1);
    writer.write_bits((written - 4) as u32, 4);
    for position in 0..written {
        writer.write_bits(u32::from(lengths[CODE_LENGTH_ORDER[position]]), 3);
    }
    // The reader takes the whole alphabet, so the lengths run to its end.
    writer.write_bits(0, 1);
    for entry in &symbols {
        let symbol = usize::from(entry.symbol);
        lengths_code.write_symbol(writer, symbol);
        match entry.symbol {
            16 => writer.write_bits(entry.extra, 2),
            17 => writer.write_bits(entry.extra, 3),
            18 => writer.write_bits(entry.extra, 7),
            _ => {}
        }
    }
}

/// One coded step of the picture.
#[derive(Clone, Copy)]
enum Step {
    /// A literal pixel, packed as alpha, red, green and blue.
    Literal(u32),
    /// A colour-cache hit carrying the same packed pixel.
    Cached(u32),
    /// A copy of `length` pixels from `distance` back.
    Copy { length: u16, distance: u32 },
}

/// Upper bound for match planning, coding and container assembly. A literal
/// consumes up to four 15-bit codes. Include a second stream for growth or
/// RIFF assembly and scratch for the prefix trees and match buckets.
pub(crate) fn working_bytes(pixels: u128) -> u128 {
    let tables = MATCH_SLOTS * std::mem::size_of::<i32>()
        + (4 * LITERAL_CODES + LENGTH_CODES + DISTANCE_CODES + (1 << 11)) * 128;
    let per_pixel = 4 + std::mem::size_of::<Step>() + std::mem::size_of::<i32>() + 2 * 8;
    tables as u128 + pixels * per_pixel as u128
}

/// The packed pixel at one position.
fn pixel_at(pixels: &[u8], index: usize) -> u32 {
    let offset = index * 4;
    u32::from(pixels[offset]) << 24
        | u32::from(pixels[offset + 1]) << 16
        | u32::from(pixels[offset + 2]) << 8
        | u32::from(pixels[offset + 3])
}

/// The slot a pixel occupies in the colour cache.
fn cache_slot(pixel: u32, bits: u32) -> usize {
    (pixel.wrapping_mul(CACHE_MULTIPLIER) >> (32 - bits)) as usize
}

/// Hash the entire shortest copy, so common first pixels with different
/// neighbours don't all compete for the same match chain.
fn match_hash(pixels: &[u8], index: usize) -> usize {
    let mut mixed = 0u32;
    for i in index..index + MIN_COPY {
        mixed = mixed.rotate_left(7) ^ pixel_at(pixels, i).wrapping_mul(CACHE_MULTIPLIER);
    }
    (mixed ^ (mixed >> 15)) as usize & (MATCH_SLOTS - 1)
}

/// How many pixels a copy of `distance` back reaches from `index`.
///
/// The copy repeats with its own period, so the pixel at a position has to
/// equal the pixel one period earlier, which is the rule the reader applies
/// when it fills the copy.
fn copy_length(pixels: &[u8], count: usize, index: usize, distance: usize) -> usize {
    let limit = (count - index).min(MAX_COPY);
    let mut length = 0usize;
    while length < limit {
        let here = (index + length) * 4;
        let there = (index + length - distance) * 4;
        if pixels[here..here + 4] != pixels[there..there + 4] {
            break;
        }
        length += 1;
    }
    length
}

/// The steps that code the picture.
fn plan(pixels: &[u8], count: usize, cache_bits: u32) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    steps.try_reserve_exact(count).map_err(|e| e.to_string())?;
    let mut cache = vec![0u32; 1usize << cache_bits];
    let mut heads = vec![-1i32; MATCH_SLOTS];
    let mut chains = Vec::new();
    chains.try_reserve_exact(count).map_err(|e| e.to_string())?;
    chains.resize(count, -1i32);
    let mut inserted = 0usize;
    let mut index = 0usize;
    while index < count {
        while inserted < index {
            if inserted + MIN_COPY <= count {
                let hash = match_hash(pixels, inserted);
                chains[inserted] = heads[hash];
                heads[hash] = inserted as i32;
            }
            inserted += 1;
        }

        let pixel = pixel_at(pixels, index);
        if cache_bits > 0 {
            let slot = cache_slot(pixel, cache_bits);
            if cache[slot] == pixel {
                steps.push(Step::Cached(pixel));
                index += 1;
                continue;
            }
        }

        let mut best_length = 0usize;
        let mut best_distance = 0usize;
        if index + MIN_COPY <= count {
            let hash = match_hash(pixels, index);
            let mut candidate = heads[hash];
            while candidate >= 0 {
                let position = candidate as usize;
                let distance = index - position;
                if distance > WINDOW {
                    break;
                }
                let length = copy_length(pixels, count, index, distance);
                if length > best_length {
                    best_length = length;
                    best_distance = distance;
                    if length == (count - index).min(MAX_COPY) {
                        break;
                    }
                }
                candidate = chains[position];
            }
        }

        if best_length >= MIN_COPY {
            steps.push(Step::Copy {
                length: best_length as u16,
                distance: best_distance as u32,
            });
            // The copied pixels travel through the colour cache as well.
            if cache_bits > 0 {
                for offset in 0..best_length {
                    let copied = pixel_at(pixels, index + offset);
                    let slot = cache_slot(copied, cache_bits);
                    cache[slot] = copied;
                }
            }
            index += best_length;
            continue;
        }

        steps.push(Step::Literal(pixel));
        if cache_bits > 0 {
            let slot = cache_slot(pixel, cache_bits);
            cache[slot] = pixel;
        }
        index += 1;
    }
    Ok(steps)
}

/// The length prefix code and its extra bits that carry a copy length.
fn length_code(length: usize) -> (u16, u32, u32) {
    if length <= 4 {
        return ((length - 1) as u16, 0, 0);
    }
    for code in 4..LENGTH_CODES {
        let extra_bits = ((code - 2) >> 1) as u32;
        let offset = (2 + (code & 1) as u32) << extra_bits;
        let span = 1u32 << extra_bits;
        if length as u32 >= offset + 1 && length as u32 <= offset + span {
            return (code as u16, length as u32 - offset - 1, extra_bits as u32);
        }
    }
    unreachable!("every copy length has a length code")
}

/// The offset and extra bits a prefix symbol carries.
fn prefix_range(symbol: u16) -> (u32, u32) {
    if symbol < 4 {
        return (u32::from(symbol), 0);
    }
    let extra_bits = u32::from((symbol - 2) >> 1);
    let offset = (2 + u32::from(symbol & 1)) << extra_bits;
    (offset, extra_bits)
}

/// The distance symbol and its extra bits that carry a plane code.
fn plane_symbol(plane: u32) -> (u16, u32, u32) {
    for symbol in 0..DISTANCE_CODES as u16 {
        let (offset, extra_bits) = prefix_range(symbol);
        let span = 1u32 << extra_bits;
        if plane >= offset + 1 && plane <= offset + span {
            return (symbol, plane - offset - 1, extra_bits);
        }
    }
    unreachable!("every plane code has a distance symbol")
}

/// The plane code and the symbol that carry a copy distance.
///
/// A distance that reaches no more than eight pixels sideways and no more
/// than seven rows back travels in the short form the format reserves for
/// it. A distance that reaches further sideways travels in the short form
/// too when the row above carries the same picture, because the offset may
/// name a column to the left of the row it starts in. Every other distance
/// travels in the long form, which names the distance outright.
fn distance_plane(distance: usize, width: usize) -> (u32, u16, u32, u32) {
    let rows = distance / width;
    let columns = distance % width;
    if columns <= 8 && rows < 8 {
        if let Some(plane) = plane_for(columns as i32, rows as i32) {
            let (symbol, extra, extra_bits) = plane_symbol(plane);
            return (plane, symbol, extra, extra_bits);
        }
    }
    // The row above reaches the same pixels with the column to the left of
    // the row it starts in, which the short form allows.
    if rows + 1 <= 7 && columns + 7 >= width {
        let left = columns as i64 - width as i64;
        if (-7..=8).contains(&left) {
            if let Some(plane) = plane_for(left as i32, (rows + 1) as i32) {
                let (symbol, extra, extra_bits) = plane_symbol(plane);
                return (plane, symbol, extra, extra_bits);
            }
        }
    }
    let plane = distance as u32 + 120;
    let (symbol, extra, extra_bits) = plane_symbol(plane);
    (plane, symbol, extra, extra_bits)
}

/// The plane code that names a column and row offset.
fn plane_for(columns: i32, rows: i32) -> Option<u32> {
    PLANE_OFFSETS
        .iter()
        .position(|&(x, y)| x == columns && y == rows)
        .map(|position| position as u32 + 1)
}

/// How many colour cache slots the picture earns.
fn cache_bits_for(count: usize) -> u32 {
    if count < 1024 {
        return 0;
    }
    let bits = u32::from(usize::BITS - count.leading_zeros());
    bits.saturating_sub(4).clamp(1, 11)
}

/// Both VP8L and compressed ALPH have byte-aligned headers. Keep the
/// header and compressed payload in a single allocation throughout.
fn encode_stream(
    mut writer: BitWriter,
    pixels: &[u8],
    width: usize,
    height: usize,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > 1 << 14 || height > 1 << 14 {
        return Err("the picture size is outside the range the format allows".into());
    }
    let count = width * height;
    if pixels.len() != count * 4 {
        return Err("the pixel buffer does not match the picture size".into());
    }
    let cache_bits = cache_bits_for(count);
    let steps = plan(pixels, count, cache_bits)?;

    let green_size = LITERAL_CODES
        + LENGTH_CODES
        + if cache_bits > 0 {
            1usize << cache_bits
        } else {
            0
        };
    let mut green = vec![0u64; green_size];
    let mut red = vec![0u64; LITERAL_CODES];
    let mut blue = vec![0u64; LITERAL_CODES];
    let mut alpha = vec![0u64; LITERAL_CODES];
    let mut distance = vec![0u64; DISTANCE_CODES];

    for step in &steps {
        match *step {
            Step::Literal(pixel) => {
                green[((pixel >> 8) & 0xff) as usize] += 1;
                red[((pixel >> 16) & 0xff) as usize] += 1;
                blue[(pixel & 0xff) as usize] += 1;
                alpha[((pixel >> 24) & 0xff) as usize] += 1;
            }
            Step::Cached(pixel) => {
                let slot = cache_slot(pixel, cache_bits);
                green[LITERAL_CODES + LENGTH_CODES + slot] += 1;
            }
            Step::Copy {
                length,
                distance: reach,
            } => {
                let (code, _, _) = length_code(usize::from(length));
                green[LITERAL_CODES + usize::from(code)] += 1;
                let (_, symbol, _, _) = distance_plane(reach as usize, width);
                distance[usize::from(symbol)] += 1;
            }
        }
    }

    let green_code = PrefixCode::canonical(&huffman_lengths(&green, MAX_CODE_LENGTH));
    let red_code = PrefixCode::canonical(&huffman_lengths(&red, MAX_CODE_LENGTH));
    let blue_code = PrefixCode::canonical(&huffman_lengths(&blue, MAX_CODE_LENGTH));
    let alpha_code = PrefixCode::canonical(&huffman_lengths(&alpha, MAX_CODE_LENGTH));
    let distance_code = PrefixCode::canonical(&huffman_lengths(&distance, MAX_CODE_LENGTH));

    // The picture travels without a transform.
    writer.write_bits(0, 1);
    if cache_bits > 0 {
        writer.write_bits(1, 1);
        writer.write_bits(cache_bits, 4);
    } else {
        writer.write_bits(0, 1);
    }
    // The picture carries one set of codes for the whole of it.
    writer.write_bits(0, 1);
    write_prefix_code(&mut writer, &green_code);
    write_prefix_code(&mut writer, &red_code);
    write_prefix_code(&mut writer, &blue_code);
    write_prefix_code(&mut writer, &alpha_code);
    write_prefix_code(&mut writer, &distance_code);

    // At most 60 bits per literal, 58 per copy, or 15 per cache hit.
    // Reserve before emitting pixels so allocation failure stays scoped.
    writer
        .bytes
        .try_reserve_exact(steps.len() * 8 + 1)
        .map_err(|e| e.to_string())?;
    for step in &steps {
        match *step {
            Step::Literal(pixel) => {
                let green_value = ((pixel >> 8) & 0xff) as usize;
                green_code.write_symbol(&mut writer, green_value);
                let red_value = ((pixel >> 16) & 0xff) as usize;
                red_code.write_symbol(&mut writer, red_value);
                let blue_value = (pixel & 0xff) as usize;
                blue_code.write_symbol(&mut writer, blue_value);
                let alpha_value = ((pixel >> 24) & 0xff) as usize;
                alpha_code.write_symbol(&mut writer, alpha_value);
            }
            Step::Cached(pixel) => {
                let slot = cache_slot(pixel, cache_bits);
                let symbol = LITERAL_CODES + LENGTH_CODES + slot;
                green_code.write_symbol(&mut writer, symbol);
            }
            Step::Copy {
                length,
                distance: reach,
            } => {
                let (code, extra, extra_bits) = length_code(usize::from(length));
                let symbol = LITERAL_CODES + usize::from(code);
                green_code.write_symbol(&mut writer, symbol);
                if extra_bits > 0 {
                    writer.write_bits(extra, extra_bits);
                }
                let (_, distance_symbol, distance_extra, distance_bits) =
                    distance_plane(reach as usize, width);
                distance_code.write_symbol(&mut writer, usize::from(distance_symbol));
                if distance_bits > 0 {
                    writer.write_bits(distance_extra, distance_bits);
                }
            }
        }
    }
    Ok(writer.finish())
}

pub(super) fn encode_alpha(pixels: &[u8], width: usize, height: usize) -> Result<Vec<u8>, String> {
    let mut writer = BitWriter::new();
    writer.write_bits(u32::from(super::ALPH_LOSSLESS), 8);
    encode_stream(writer, pixels, width, height)
}

/// The opaque flag is a decoder hint. The coded samples must agree with it
/// even if a caller supplies an ARGB buffer containing transparent pixels.
pub(super) fn encode(
    pixels: &[u8],
    width: usize,
    height: usize,
    alpha: bool,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > 1 << 14 || height > 1 << 14 {
        return Err("the picture size is outside the range the format allows".into());
    }
    if pixels.len() != width * height * 4 {
        return Err("the pixel buffer does not match the picture size".into());
    }
    let mut opaque = Vec::new();
    let pixels = if !alpha && pixels.chunks_exact(4).any(|p| p[0] != 255) {
        opaque
            .try_reserve_exact(pixels.len())
            .map_err(|e| e.to_string())?;
        opaque.extend_from_slice(pixels);
        for p in opaque.chunks_exact_mut(4) {
            p[0] = 255;
        }
        &opaque[..]
    } else {
        pixels
    };
    let mut writer = BitWriter::new();
    writer.write_bits(SIGNATURE, 8);
    writer.write_bits(width as u32 - 1, 14);
    writer.write_bits(height as u32 - 1, 14);
    writer.write_bits(u32::from(alpha), 1);
    writer.write_bits(0, 3);
    encode_stream(writer, pixels, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a few pixels in alpha, red, green and blue order.
    fn sample(count: usize) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(count * 4);
        for index in 0..count {
            pixels.push((index % 256) as u8);
            pixels.push(((index * 7) % 256) as u8);
            pixels.push(((index * 13) % 256) as u8);
            pixels.push(((index * 29) % 256) as u8);
        }
        pixels
    }

    #[test]
    fn the_header_names_the_picture_size() {
        let pixels = sample(16);
        let mut bytes = encode(&pixels, 4, 4, false).expect("the picture encodes");
        assert_eq!(bytes[0], 0x2f, "the signature opens the bitstream");
        let width = u32::from_le_bytes([bytes[1], bytes[2], 0, 0]) & 0x3fff;
        assert_eq!(width as usize + 1, 4, "the width travels in fourteen bits");
        let height = (u32::from_le_bytes([bytes[2], bytes[3], bytes[4], 0]) >> 6) & 0x3fff;
        assert_eq!(
            height as usize + 1,
            4,
            "the height travels in fourteen bits"
        );
        assert_eq!(bytes[4] & 0x10, 0, "an opaque picture names no alpha");
        bytes[4] |= 0x10;
        let decoded = disc_library::preview_stills::decode_vp8l_chunk(&bytes, 0).unwrap();
        assert!(decoded.rgba16.chunks_exact(4).all(|p| p[3] == u16::MAX));
    }

    #[test]
    fn a_repeated_picture_finds_the_copy() {
        let mut pixels = Vec::new();
        for _ in 0..8 {
            pixels.extend_from_slice(&[10, 20, 30, 255]);
        }
        let steps = plan(&pixels, 8, 0).unwrap();
        assert!(
            steps
                .iter()
                .any(|step| matches!(step, Step::Copy { length, .. } if *length == 7)),
            "a repeated picture codes one copy"
        );
    }

    #[test]
    fn a_copy_never_reaches_the_position_it_starts_at() {
        let pixels = sample(64);
        let steps = plan(&pixels, 64, 0).unwrap();
        for step in &steps {
            if let Step::Copy { distance, .. } = *step {
                assert!(distance > 0, "a copy reaches backwards");
            }
        }
    }

    #[test]
    fn a_short_distance_travels_in_the_short_form() {
        // One row up and one column left is the fourth plane code.
        let (plane, _, _, _) = distance_plane(9, 10);
        assert_eq!(plane, 4, "the plane code names the offset");
    }

    #[test]
    fn copies_reach_beyond_a_sixteen_bit_distance() {
        let distance = 70_000usize;
        let mut pixels = Vec::new();
        for i in 0..distance {
            pixels.extend_from_slice(&(i as u32).to_be_bytes());
        }
        pixels.extend_from_within(..64);
        let steps = plan(&pixels, distance + 16, 0).unwrap();
        assert!(matches!(
            steps.last(),
            Some(Step::Copy {
                length: 16,
                distance: 70_000
            })
        ));
        let (plane, symbol, extra, bits) = distance_plane(WINDOW, 32);
        assert_eq!(plane, 1 << 20);
        assert_eq!(symbol, 39);
        assert_eq!(extra, (1 << bits) - 1);
    }

    #[test]
    fn a_long_distance_names_itself() {
        let (plane, _, _, _) = distance_plane(9000, 100);
        assert_eq!(plane, 9120, "a long distance travels in the long form");
    }
}
