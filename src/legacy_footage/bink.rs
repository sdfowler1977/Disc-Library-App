//! Bink container parsing and picture and sound reconstruction.
//!
//! The reader deliberately rejects coding modes it cannot reconstruct. It
//! never turns packet bytes into a substitute picture or silently drops sound.

use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;

#[path = "bink/audio.rs"]
mod audio;
#[path = "bink/entropy.rs"]
mod entropy;
#[path = "bink/motion.rs"]
mod motion;
#[path = "bink/reconstruction.rs"]
mod reconstruction;
#[path = "bink/spatial.rs"]
mod spatial;

const ALPHA_FLAG: u32 = 0x0010_0000;
const SCALE_MASK: u32 = 0xf000_0000;

#[derive(Clone, Debug)]
struct AudioDescription {
    max_decoded_bytes: u32,
    rate: u32,
    flags: u16,
    id: u32,
}

#[derive(Clone, Debug)]
struct Header {
    second_generation: bool,
    revision: u8,
    declared_end: usize,
    frame_count: usize,
    width: usize,
    height: usize,
    fps: (u32, u32),
    flags: u32,
    audio: Vec<AudioDescription>,
    table_start: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct BinkDescription {
    pub(crate) frame_count: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) fps: (u32, u32),
    pub(crate) audio: Vec<BinkTrack>,
}

#[derive(Clone, Debug)]
pub(crate) struct BinkTrack {
    pub(crate) rate: u32,
    pub(crate) flags: u16,
    pub(crate) id: u32,
}

pub(crate) fn describe_header(bytes: &[u8], file_len: u64) -> Result<BinkDescription, String> {
    let actual_len = usize::try_from(file_len).map_err(|_| "Bink file exceeds address space")?;
    let header = parse_header_prefix(bytes, actual_len, false)?;
    Ok(BinkDescription {
        frame_count: header.frame_count,
        width: header.width,
        height: header.height,
        fps: header.fps,
        audio: header
            .audio
            .iter()
            .map(|track| BinkTrack {
                rate: track.rate,
                flags: track.flags,
                id: track.id,
            })
            .collect(),
    })
}

#[derive(Clone, Copy, Debug)]
struct FrameRange {
    start: usize,
    end: usize,
    keyframe: bool,
}

fn le16(bytes: &[u8], at: usize) -> Result<u16, String> {
    let end = at.checked_add(2).ok_or("Bink header offset overflow")?;
    let field = bytes.get(at..end).ok_or("Truncated Bink header")?;
    Ok(u16::from_le_bytes([field[0], field[1]]))
}

fn le32(bytes: &[u8], at: usize) -> Result<u32, String> {
    let end = at.checked_add(4).ok_or("Bink header offset overflow")?;
    let field = bytes.get(at..end).ok_or("Truncated Bink header")?;
    Ok(u32::from_le_bytes([field[0], field[1], field[2], field[3]]))
}

fn reserve<T>(items: &mut Vec<T>, count: usize, what: &str) -> Result<(), String> {
    items
        .try_reserve_exact(count)
        .map_err(|_| format!("Not enough memory for {what}"))
}

fn parse_header(bytes: &[u8]) -> Result<Header, String> {
    parse_header_prefix(bytes, bytes.len(), true)
}

fn parse_header_prefix(
    bytes: &[u8],
    actual_len: usize,
    require_index: bool,
) -> Result<Header, String> {
    if bytes.len() < 44 {
        return Err("Bink header is truncated".into());
    }
    let magic = &bytes[..3];
    let second_generation = match magic {
        b"BIK" => false,
        b"KB2" => true,
        _ => return Err("Not a Bink file".into()),
    };
    let revision = bytes[3];
    let declared_end = usize::try_from(le32(bytes, 4)? as u64 + 8)
        .map_err(|_| "Bink declared size exceeds address space")?;
    if declared_end < 44 || declared_end > actual_len {
        return Err("Bink declared size is outside the available file".into());
    }
    let frame_count =
        usize::try_from(le32(bytes, 8)?).map_err(|_| "Bink frame count exceeds address space")?;
    if frame_count == 0 {
        return Err("Bink file contains no frames".into());
    }
    let width = le32(bytes, 20)?;
    let height = le32(bytes, 24)?;
    if width == 0 || height == 0 {
        return Err("Bink picture dimensions are invalid".into());
    }
    if width & 1 != 0 || height & 1 != 0 {
        return Err("Bink 4:2:0 picture dimensions must be even".into());
    }
    let width = usize::try_from(width).map_err(|_| "Bink picture width exceeds address space")?;
    let height =
        usize::try_from(height).map_err(|_| "Bink picture height exceeds address space")?;
    let pixels = width
        .checked_mul(height)
        .ok_or("Bink picture dimensions overflow")?;
    let rgb_bytes = pixels
        .checked_mul(3)
        .ok_or("Bink packed picture size overflow")?;
    if rgb_bytes > isize::MAX as usize {
        return Err("Bink packed picture exceeds the addressable allocation size".into());
    }
    let fps_num = le32(bytes, 28)?;
    let fps_den = le32(bytes, 32)?;
    if fps_num == 0 || fps_den == 0 {
        return Err("Bink picture rate is invalid".into());
    }
    let flags = le32(bytes, 36)?;
    let track_count = usize::try_from(le32(bytes, 40)?)
        .map_err(|_| "Bink audio track count exceeds address space")?;
    let track_table_bytes = track_count
        .checked_mul(4)
        .ok_or("Bink audio table overflow")?;
    let table_start = 44usize
        .checked_add(
            track_table_bytes
                .checked_mul(3)
                .ok_or("Bink audio table overflow")?,
        )
        .ok_or("Bink audio table overflow")?;
    if table_start > declared_end {
        return Err("Bink audio headers exceed the declared file".into());
    }
    let table_end = table_start
        .checked_add(
            frame_count
                .checked_mul(4)
                .ok_or("Bink frame table overflow")?,
        )
        .ok_or("Bink frame table overflow")?;
    if table_end > declared_end || (require_index && table_end > bytes.len()) {
        return Err("Bink frame table is truncated".into());
    }
    let mut audio = Vec::new();
    reserve(&mut audio, track_count, "Bink audio descriptions")?;
    for track in 0..track_count {
        let max_size_at = 44usize
            .checked_add(track.checked_mul(4).ok_or("Bink audio offset overflow")?)
            .ok_or("Bink audio offset overflow")?;
        let rate_at = 44usize
            .checked_add(track_table_bytes)
            .and_then(|at| at.checked_add(track.checked_mul(4)?))
            .ok_or("Bink audio offset overflow")?;
        let id_at = 44usize
            .checked_add(
                track_table_bytes
                    .checked_mul(2)
                    .ok_or("Bink audio offset overflow")?,
            )
            .and_then(|at| at.checked_add(track.checked_mul(4)?))
            .ok_or("Bink audio offset overflow")?;
        let max_decoded_bytes = le32(bytes, max_size_at)?;
        let rate = u32::from(le16(bytes, rate_at)?);
        let flags = le16(bytes, rate_at + 2)?;
        let id = le32(bytes, id_at)?;
        if !(1..=384_000).contains(&rate) {
            return Err(format!(
                "Bink audio track {} has an invalid sample rate",
                track + 1
            ));
        }
        audio.push(AudioDescription {
            max_decoded_bytes,
            rate,
            flags,
            id,
        });
    }
    Ok(Header {
        second_generation,
        revision,
        declared_end,
        frame_count,
        width,
        height,
        fps: (fps_num, fps_den),
        flags,
        audio,
        table_start,
    })
}

fn frame_ranges(bytes: &[u8], header: &Header) -> Result<Vec<FrameRange>, String> {
    let mut entries = Vec::new();
    reserve(&mut entries, header.frame_count, "Bink frame index")?;
    for index in 0..header.frame_count {
        let at = header
            .table_start
            .checked_add(index.checked_mul(4).ok_or("Bink frame index overflow")?)
            .ok_or("Bink frame index overflow")?;
        entries.push(le32(bytes, at)?);
    }
    let table_end = header
        .table_start
        .checked_add(
            header
                .frame_count
                .checked_mul(4)
                .ok_or("Bink frame table overflow")?,
        )
        .ok_or("Bink frame table overflow")?;
    let mut ranges = Vec::new();
    reserve(&mut ranges, header.frame_count, "Bink frame ranges")?;
    let mut previous = table_end;
    for (index, entry) in entries.iter().copied().enumerate() {
        let start = usize::try_from(entry & !1).map_err(|_| "Bink frame offset overflow")?;
        let end = if let Some(next) = entries.get(index + 1) {
            usize::try_from(*next & !1).map_err(|_| "Bink frame offset overflow")?
        } else {
            header.declared_end
        };
        if start < table_end || start < previous || end <= start || end > header.declared_end {
            return Err(format!("Bink frame {} has an invalid byte range", index));
        }
        ranges.push(FrameRange {
            start,
            end,
            keyframe: entry & 1 != 0,
        });
        previous = start;
    }
    Ok(ranges)
}

#[derive(Clone, Debug)]
struct Huffman {
    table: u8,
    symbols: [u8; 16],
}

impl Huffman {
    fn identity() -> Self {
        let mut symbols = [0; 16];
        for (index, symbol) in symbols.iter_mut().enumerate() {
            *symbol = index as u8;
        }
        Self { table: 0, symbols }
    }

    fn read(bits: &mut Bits<'_>) -> Result<Self, String> {
        let table = bits.read(4)? as u8;
        let mut tree = Self::identity();
        tree.table = table;
        if table == 0 {
            return Ok(tree);
        }
        if bits.read(1)? != 0 {
            let extra = bits.read(3)? as usize;
            let mut used = [false; 16];
            let mut written = 0usize;
            for _ in 0..=extra {
                let symbol = bits.read(4)? as usize;
                if used[symbol] {
                    return Err("Bink Huffman symbol order repeats a symbol".into());
                }
                used[symbol] = true;
                tree.symbols[written] = symbol as u8;
                written += 1;
            }
            for (symbol, was_used) in used.into_iter().enumerate() {
                if !was_used {
                    tree.symbols[written] = symbol as u8;
                    written += 1;
                }
            }
        } else {
            let depth = bits.read(2)? as usize;
            for level in 0..=depth {
                let half = 1usize << level;
                let group = half << 1;
                let prior = tree.symbols;
                let mut merged = [0; 16];
                for start in (0..16).step_by(group) {
                    let (mut left, mut right, mut dest) = (start, start + half, start);
                    let left_end = right;
                    let right_end = start + group;
                    while left < left_end && right < right_end {
                        if bits.read(1)? == 0 {
                            merged[dest] = prior[left];
                            left += 1;
                        } else {
                            merged[dest] = prior[right];
                            right += 1;
                        }
                        dest += 1;
                    }
                    while left < left_end {
                        merged[dest] = prior[left];
                        left += 1;
                        dest += 1;
                    }
                    while right < right_end {
                        merged[dest] = prior[right];
                        right += 1;
                        dest += 1;
                    }
                }
                tree.symbols = merged;
            }
        }
        Ok(tree)
    }

    fn symbol(&self, bits: &mut Bits<'_>) -> Result<u8, String> {
        if self.table != 0 {
            return Err(format!(
                "Bink Huffman table {} is not implemented in this decoder",
                self.table
            ));
        }
        Ok(self.symbols[bits.read(4)? as usize])
    }
}

struct Bits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    fn read(&mut self, count: usize) -> Result<u32, String> {
        if count > 32 {
            return Err("Bink bit field is too wide".into());
        }
        let end = self
            .bit
            .checked_add(count)
            .ok_or("Bink bit offset overflow")?;
        if end > self.bytes.len().saturating_mul(8) {
            return Err("Bink picture packet is truncated".into());
        }
        let mut value = 0u32;
        for offset in 0..count {
            let position = self.bit + offset;
            let byte = self.bytes[position >> 3];
            value |= u32::from((byte >> (position & 7)) & 1) << offset;
        }
        self.bit = end;
        Ok(value)
    }

    fn align_word(&mut self) -> Result<(), String> {
        let aligned = self.bit.checked_add(31).ok_or("Bink bit offset overflow")? & !31;
        if aligned > self.bytes.len().saturating_mul(8) {
            return Err("Bink plane alignment exceeds its packet".into());
        }
        self.bit = aligned;
        Ok(())
    }
}

struct Bundle {
    length_bits: usize,
    tree: Huffman,
    values: Vec<i16>,
    position: usize,
    closed: bool,
}

impl Bundle {
    fn new(length_bits: usize, tree: Huffman) -> Self {
        Self {
            length_bits,
            tree,
            values: Vec::new(),
            position: 0,
            closed: false,
        }
    }

    fn has_value(&self) -> bool {
        self.position < self.values.len()
    }

    fn start(&mut self, bits: &mut Bits<'_>) -> Result<Option<usize>, String> {
        if self.has_value() || self.closed {
            return Ok(None);
        }
        let count = bits.read(self.length_bits)? as usize;
        if count == 0 {
            self.closed = true;
            return Ok(None);
        }
        Ok(Some(count))
    }

    fn put(&mut self, values: Vec<i16>) {
        self.values = values;
        self.position = 0;
    }

    fn take(&mut self, name: &str) -> Result<i16, String> {
        let value = self
            .values
            .get(self.position)
            .copied()
            .ok_or_else(|| format!("Bink picture packet has no remaining {name} values"))?;
        self.position += 1;
        Ok(value)
    }
}

struct PlaneBundles {
    block_type: Bundle,
    sub_block_type: Bundle,
    colors: Bundle,
    pattern: Bundle,
    x_motion: Bundle,
    y_motion: Bundle,
    intra_dc: Bundle,
    inter_dc: Bundle,
    run: Bundle,
    color_high: [Huffman; 16],
    color_last: usize,
    revision: u8,
}

impl PlaneBundles {
    fn read(
        bits: &mut Bits<'_>,
        width: usize,
        blocks_wide: usize,
        revision: u8,
    ) -> Result<Self, String> {
        let aligned_width = width.checked_add(7).ok_or("Bink plane width overflow")? & !7;
        let blocks_len = (aligned_width >> 3)
            .checked_add(511)
            .ok_or("Bink bundle width overflow")?
            .ilog2() as usize
            + 1;
        let color_len = blocks_wide
            .checked_mul(64)
            .and_then(|n| n.checked_add(511))
            .ok_or("Bink color bundle overflow")?
            .ilog2() as usize
            + 1;
        let pattern_len = blocks_wide
            .checked_mul(8)
            .and_then(|n| n.checked_add(511))
            .ok_or("Bink pattern bundle overflow")?
            .ilog2() as usize
            + 1;
        let run_len = blocks_wide
            .checked_mul(48)
            .and_then(|n| n.checked_add(511))
            .ok_or("Bink run bundle overflow")?
            .ilog2() as usize
            + 1;
        let block_tree = Huffman::read(bits)?;
        let sub_tree = Huffman::read(bits)?;
        let mut color_high = Vec::new();
        reserve(&mut color_high, 16, "Bink color trees")?;
        for _ in 0..16 {
            color_high.push(Huffman::read(bits)?);
        }
        let colors_tree = Huffman::read(bits)?;
        let pattern_tree = Huffman::read(bits)?;
        let x_tree = Huffman::read(bits)?;
        let y_tree = Huffman::read(bits)?;
        let run_tree = Huffman::read(bits)?;
        let color_high: [Huffman; 16] = color_high
            .try_into()
            .map_err(|_| "Bink color tree table is incomplete")?;
        Ok(Self {
            block_type: Bundle::new(blocks_len, block_tree),
            sub_block_type: Bundle::new(blocks_len, sub_tree),
            colors: Bundle::new(color_len, colors_tree),
            pattern: Bundle::new(pattern_len, pattern_tree),
            x_motion: Bundle::new(blocks_len, x_tree),
            y_motion: Bundle::new(blocks_len, y_tree),
            intra_dc: Bundle::new(blocks_len, Huffman::identity()),
            inter_dc: Bundle::new(blocks_len, Huffman::identity()),
            run: Bundle::new(run_len, run_tree),
            color_high,
            color_last: 0,
            revision,
        })
    }

    fn color_value(&self, high: usize, low: i16) -> i16 {
        let value = ((high as i16) << 4) | low;
        if self.revision >= b'i' {
            value
        } else if value & 0x80 == 0 {
            value + 128
        } else {
            128 - (value & 0x7f)
        }
    }

    fn read_block_types(
        bundle: &mut Bundle,
        bits: &mut Bits<'_>,
        name: &str,
    ) -> Result<(), String> {
        let Some(count) = bundle.start(bits)? else {
            return Ok(());
        };
        let mut values = Vec::new();
        reserve(&mut values, count, name)?;
        if bits.read(1)? != 0 {
            let value = bits.read(4)? as i16;
            values.resize(count, value);
        } else {
            let mut last = 0i16;
            while values.len() < count {
                let value = i16::from(bundle.tree.symbol(bits)?);
                if value < 12 {
                    last = value;
                    values.push(value);
                } else {
                    let run = [4usize, 8, 12, 32][(value - 12) as usize];
                    let end = values
                        .len()
                        .checked_add(run)
                        .ok_or("Bink block run overflow")?;
                    if end > count {
                        return Err("Bink block run exceeds its row bundle".into());
                    }
                    values.resize(end, last);
                }
            }
        }
        bundle.put(values);
        Ok(())
    }

    fn read_patterns(&mut self, bits: &mut Bits<'_>) -> Result<(), String> {
        let Some(count) = self.pattern.start(bits)? else {
            return Ok(());
        };
        let mut values = Vec::new();
        reserve(&mut values, count, "Bink patterns")?;
        for _ in 0..count {
            let low = self.pattern.tree.symbol(bits)?;
            let high = self.pattern.tree.symbol(bits)?;
            values.push(i16::from(low | (high << 4)));
        }
        self.pattern.put(values);
        Ok(())
    }

    fn read_runs(&mut self, bits: &mut Bits<'_>) -> Result<(), String> {
        let Some(count) = self.run.start(bits)? else {
            return Ok(());
        };
        let mut values = Vec::new();
        reserve(&mut values, count, "Bink run values")?;
        for _ in 0..count {
            values.push(i16::from(self.run.tree.symbol(bits)?));
        }
        self.run.put(values);
        Ok(())
    }

    fn read_colors(&mut self, bits: &mut Bits<'_>) -> Result<(), String> {
        let Some(count) = self.colors.start(bits)? else {
            return Ok(());
        };
        let mut values = Vec::new();
        reserve(&mut values, count, "Bink color values")?;
        if bits.read(1)? != 0 {
            let high = usize::from(self.color_high[self.color_last].symbol(bits)?);
            let low = i16::from(self.colors.tree.symbol(bits)?);
            self.color_last = high;
            values.resize(count, self.color_value(high, low));
        } else {
            for _ in 0..count {
                let high = usize::from(self.color_high[self.color_last].symbol(bits)?);
                let low = i16::from(self.colors.tree.symbol(bits)?);
                self.color_last = high;
                values.push(self.color_value(high, low));
            }
        }
        self.colors.put(values);
        Ok(())
    }

    fn read_motion(bundle: &mut Bundle, bits: &mut Bits<'_>, name: &str) -> Result<(), String> {
        let Some(count) = bundle.start(bits)? else {
            return Ok(());
        };
        let mut values = Vec::new();
        reserve(&mut values, count, name)?;
        if bits.read(1)? != 0 {
            let mut value = i16::from(bundle.tree.symbol(bits)?);
            if value != 0 && bits.read(1)? != 0 {
                value = -value;
            }
            values.resize(count, value);
        } else {
            for _ in 0..count {
                let mut value = i16::from(bundle.tree.symbol(bits)?);
                if value != 0 && bits.read(1)? != 0 {
                    value = -value;
                }
                values.push(value);
            }
        }
        bundle.put(values);
        Ok(())
    }

    fn read_dcs(bundle: &mut Bundle, bits: &mut Bits<'_>, signed: bool) -> Result<(), String> {
        let Some(count) = bundle.start(bits)? else {
            return Ok(());
        };
        let mut values = Vec::new();
        reserve(&mut values, count, "Bink DC values")?;
        let mut current = bits.read(if signed { 10 } else { 11 })? as i32;
        if signed && current != 0 && bits.read(1)? != 0 {
            current = -current;
        }
        values.push(i16::try_from(current).map_err(|_| "Bink DC value overflow")?);
        let remaining = count.saturating_sub(1);
        let mut produced = 0usize;
        while produced < remaining {
            let width = bits.read(4)? as usize;
            let amount = (remaining - produced).min(8);
            if width == 0 {
                for _ in 0..amount {
                    values.push(i16::try_from(current).map_err(|_| "Bink DC value overflow")?);
                }
            } else {
                for _ in 0..amount {
                    let mut delta = bits.read(width)? as i32;
                    if delta != 0 && bits.read(1)? != 0 {
                        delta = -delta;
                    }
                    current = current.checked_add(delta).ok_or("Bink DC value overflow")?;
                    values.push(i16::try_from(current).map_err(|_| "Bink DC value overflow")?);
                }
            }
            produced += amount;
        }
        bundle.put(values);
        Ok(())
    }

    fn read_row(&mut self, bits: &mut Bits<'_>) -> Result<(), String> {
        Self::read_block_types(&mut self.block_type, bits, "Bink block types")?;
        Self::read_block_types(&mut self.sub_block_type, bits, "Bink sub-block types")?;
        self.read_colors(bits)?;
        self.read_patterns(bits)?;
        Self::read_motion(&mut self.x_motion, bits, "Bink horizontal motion values")?;
        Self::read_motion(&mut self.y_motion, bits, "Bink vertical motion values")?;
        Self::read_dcs(&mut self.intra_dc, bits, false)?;
        Self::read_dcs(&mut self.inter_dc, bits, true)?;
        self.read_runs(bits)?;
        Ok(())
    }
}

#[derive(Clone)]
struct Plane {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Plane {
    fn new(width: usize, height: usize, previous: Option<&Plane>) -> Result<Self, String> {
        let len = width
            .checked_mul(height)
            .ok_or("Bink plane dimensions overflow")?;
        let mut pixels = Vec::new();
        reserve(&mut pixels, len, "Bink picture plane")?;
        if let Some(previous) = previous {
            if previous.width != width || previous.height != height || previous.pixels.len() != len
            {
                return Err("Bink reference picture dimensions changed".into());
            }
            pixels.extend_from_slice(&previous.pixels);
        } else {
            pixels.resize(len, 0);
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn fill(&mut self, x: usize, y: usize, width: usize, height: usize, value: u8) {
        let x_end = x.saturating_add(width).min(self.width);
        let y_end = y.saturating_add(height).min(self.height);
        for row in y.min(self.height)..y_end {
            self.pixels[row * self.width + x.min(self.width)..row * self.width + x_end].fill(value);
        }
    }

    fn copy_motion(
        &mut self,
        previous: &Plane,
        x: usize,
        y: usize,
        x_offset: i16,
        y_offset: i16,
    ) -> Result<(), String> {
        let source_x = isize::try_from(x).map_err(|_| "Bink motion coordinate overflow")?
            + isize::from(x_offset);
        let source_y = isize::try_from(y).map_err(|_| "Bink motion coordinate overflow")?
            + isize::from(y_offset);
        if source_x < 0
            || source_y < 0
            || source_x + 8 > previous.width as isize
            || source_y + 8 > previous.height as isize
        {
            return Err("Bink motion vector points outside the previous picture".into());
        }
        for row in 0..8 {
            let src = (source_y as usize + row) * previous.width + source_x as usize;
            let dst = (y + row) * self.width + x;
            let width = self.width.saturating_sub(x).min(8);
            if dst + width > self.pixels.len() || src + width > previous.pixels.len() {
                return Err("Bink motion block exceeds a picture plane".into());
            }
            self.pixels[dst..dst + width].copy_from_slice(&previous.pixels[src..src + width]);
        }
        Ok(())
    }
}

fn decode_plane(
    data: &[u8],
    width: usize,
    height: usize,
    previous: Option<&Plane>,
    keyframe: bool,
    revision: u8,
) -> Result<(Plane, usize), String> {
    let mut plane = Plane::new(width, height, if keyframe { None } else { previous })?;
    let blocks_wide = width.div_ceil(8);
    let blocks_high = height.div_ceil(8);
    let mut bits = Bits::new(data);
    let mut bundles = PlaneBundles::read(&mut bits, width, blocks_wide, revision)?;
    for block_y in 0..blocks_high {
        bundles.read_row(&mut bits)?;
        let mut block_x = 0usize;
        while block_x < blocks_wide {
            let block_type = bundles.block_type.take("block type")?;
            let x = block_x * 8;
            let y = block_y * 8;
            if block_type == 1 && (block_y & 1 != 0 || block_x & 1 != 0) {
                block_x += 2;
                continue;
            }
            match block_type {
                0 => {
                    if keyframe {
                        return Err("Bink key frame contains a previous-frame copy block".into());
                    }
                }
                1 => {
                    if block_x + 1 >= blocks_wide || block_y + 1 >= blocks_high {
                        return Err("Bink scaled block exceeds its plane".into());
                    }
                    let subtype = bundles.sub_block_type.take("sub-block type")?;
                    if subtype != 6 {
                        return Err(format!(
                            "Bink 16-by-16 block subtype {subtype} is not implemented"
                        ));
                    }
                    let color = u8::try_from(bundles.colors.take("color")?)
                        .map_err(|_| "Bink color value is outside the byte range")?;
                    plane.fill(x, y, 16, 16, color);
                    block_x += 2;
                    continue;
                }
                2 => {
                    if keyframe {
                        return Err("Bink key frame contains a motion block".into());
                    }
                    let x_offset = bundles.x_motion.take("horizontal motion")?;
                    let y_offset = bundles.y_motion.take("vertical motion")?;
                    let reference = previous.ok_or("Bink motion block has no reference frame")?;
                    plane.copy_motion(reference, x, y, x_offset, y_offset)?;
                }
                3 => {
                    return Err("Bink run-fill block needs the format scan tables".into());
                }
                4 => return Err("Bink motion-residue blocks are not implemented".into()),
                5 => return Err("Bink intra-DCT blocks are not implemented".into()),
                6 => {
                    let color = u8::try_from(bundles.colors.take("color")?)
                        .map_err(|_| "Bink color value is outside the byte range")?;
                    plane.fill(x, y, 8, 8, color);
                }
                7 => return Err("Bink inter-DCT blocks are not implemented".into()),
                8 => {
                    let first = u8::try_from(bundles.colors.take("pattern color")?)
                        .map_err(|_| "Bink color value is outside the byte range")?;
                    let second = u8::try_from(bundles.colors.take("pattern color")?)
                        .map_err(|_| "Bink color value is outside the byte range")?;
                    for row in 0..8 {
                        let mask = u8::try_from(bundles.pattern.take("pattern row")?)
                            .map_err(|_| "Bink pattern value is outside the byte range")?;
                        for column in 0..8 {
                            if x + column < plane.width && y + row < plane.height {
                                plane.pixels[(y + row) * plane.width + x + column] =
                                    if mask & (1 << column) != 0 {
                                        second
                                    } else {
                                        first
                                    };
                            }
                        }
                    }
                }
                9 => {
                    for row in 0..8 {
                        for column in 0..8 {
                            let color = u8::try_from(bundles.colors.take("raw color")?)
                                .map_err(|_| "Bink color value is outside the byte range")?;
                            if x + column < plane.width && y + row < plane.height {
                                plane.pixels[(y + row) * plane.width + x + column] = color;
                            }
                        }
                    }
                }
                _ => return Err(format!("Bink picture uses unknown block type {block_type}")),
            }
            block_x += 1;
        }
    }
    bits.align_word()?;
    Ok((plane, bits.bit / 8))
}

fn split_audio<'a>(
    bytes: &'a [u8],
    header: &Header,
    range: FrameRange,
) -> Result<(&'a [u8], Vec<Option<&'a [u8]>>), String> {
    let mut at = range.start;
    let mut packets = Vec::new();
    reserve(
        &mut packets,
        header.audio.len(),
        "Bink sound packet references",
    )?;
    for index in 0..header.audio.len() {
        let size_end = at.checked_add(4).ok_or("Bink sound offset overflow")?;
        if size_end > range.end {
            return Err(format!("Bink frame ends inside audio track {}", index + 1));
        }
        let packet_size = usize::try_from(le32(bytes, at)?)
            .map_err(|_| "Bink sound packet size exceeds address space")?;
        at = size_end;
        if packet_size == 0 {
            packets.push(None);
            continue;
        }
        if packet_size < 4 {
            return Err(format!(
                "Bink sound packet {} is shorter than its header",
                index + 1
            ));
        }
        let packet_end = at
            .checked_add(packet_size)
            .ok_or("Bink sound packet size overflow")?;
        if packet_end > range.end {
            return Err(format!("Bink sound packet {} exceeds its frame", index + 1));
        }
        packets.push(Some(&bytes[at..packet_end]));
        at = packet_end;
    }
    Ok((&bytes[at..range.end], packets))
}

fn decode_sound(
    header: &Header,
    frame_packets: &[Vec<Option<&[u8]>>],
) -> Result<Vec<Soundtrack>, String> {
    let mut tracks = Vec::new();
    reserve(&mut tracks, header.audio.len(), "Bink soundtracks")?;
    for (index, description) in header.audio.iter().enumerate() {
        let mut decoder = audio::Decoder::new(
            description.rate,
            description.flags,
            description.max_decoded_bytes,
        )
        .map_err(|error| {
            format!(
                "Bink sound track {} (id {}): {error}",
                index + 1,
                description.id
            )
        })?;
        let mut samples = Vec::new();
        for packets in frame_packets {
            if let Some(packet) = packets
                .get(index)
                .ok_or("Bink sound packet table is incomplete")?
            {
                let decoded = decoder.decode_packet(packet).map_err(|error| {
                    format!(
                        "Bink sound track {} (id {}): {error}",
                        index + 1,
                        description.id
                    )
                })?;
                samples
                    .try_reserve(decoded.len())
                    .map_err(|_| "Not enough memory for decoded Bink sound")?;
                samples.extend(decoded);
            }
        }
        if samples.is_empty() {
            return Err(format!(
                "Bink sound track {} (id {}) produced no samples",
                index + 1,
                description.id
            ));
        }
        let mut track = Soundtrack::new(description.rate, decoder.channels(), samples);
        track.name = if decoder.channels() == 2 {
            "Stereo".into()
        } else {
            "Mono".into()
        };
        tracks.push(track);
    }
    Ok(tracks)
}

/// A short picture has one slice after the flags word. Taller pictures store
/// the second slice's byte offset in the next word.
fn bink2_slices(
    packet: &[u8],
    height: usize,
) -> Result<(&[u8], Option<&[u8]>, u32, usize), String> {
    if packet.len() < 5 {
        return Err("Bink 2 picture packet is shorter than its flags word and slice".into());
    }
    let flags = le32(packet, 0)?;
    if flags & 0x10000 != 0 && flags & 0xc000 != 0xc000 {
        return Err("Bink 2 row/column block flag prefix is unsupported".into());
    }
    let aligned_height = height.checked_add(31).ok_or("Bink 2 height overflow")? & !31;
    let rows = aligned_height / 32;
    if aligned_height < 128 {
        return Ok((&packet[4..], None, flags, rows));
    }
    if packet.len() < 10 {
        return Err("Bink 2 picture packet is shorter than its two-slice header".into());
    }
    let first_height = height
        .checked_div(2)
        .and_then(|half| half.checked_add(16))
        .ok_or("Bink 2 slice height overflow")?
        & !31;
    let split_row = first_height / 32;
    if split_row == 0 || split_row >= rows {
        return Err("Bink 2 slice schedule is outside the picture".into());
    }
    let second = usize::try_from(le32(packet, 4)?)
        .map_err(|_| "Bink 2 second slice offset exceeds address space")?;
    if second <= 8 || second >= packet.len() {
        return Err("Bink 2 second slice offset is outside its picture packet".into());
    }
    Ok((
        &packet[8..second],
        Some(&packet[second..]),
        flags,
        split_row,
    ))
}

fn decode_bink1(bytes: &[u8], header: &Header, ranges: &[FrameRange]) -> Result<Clip, String> {
    if !matches!(header.revision, b'd' | b'f' | b'g' | b'h' | b'i') {
        return Err(format!(
            "Bink 1 revision '{}' is not implemented",
            char::from(header.revision)
        ));
    }
    if header.flags & ALPHA_FLAG != 0 {
        return Err("Bink alpha-plane decoding is not implemented".into());
    }
    if header.flags & SCALE_MASK != 0 {
        return Err("Bink picture scaling flags are not implemented".into());
    }
    let mut frames = Vec::new();
    reserve(&mut frames, ranges.len(), "decoded Bink pictures")?;
    let mut sound_packets = Vec::new();
    reserve(&mut sound_packets, ranges.len(), "Bink sound packet index")?;
    let (mut previous_y, mut previous_u, mut previous_v) = (None, None, None);
    for (frame_index, range) in ranges.iter().copied().enumerate() {
        let (packet, audio_packets) = split_audio(bytes, header, range)?;
        sound_packets.push(audio_packets);
        if packet.is_empty() {
            return Err(format!("Bink frame {} has no picture payload", frame_index));
        }
        if !range.keyframe && previous_y.is_none() {
            return Err("Bink first frame is not marked as a key frame".into());
        }
        let mut bit = Bits::new(packet);
        let plane_start = if header.revision >= b'i' {
            let plane_bytes = usize::try_from(bit.read(32)?)
                .map_err(|_| "Bink plane size exceeds address space")?;
            let start = bit.bit / 8;
            let end = start
                .checked_add(plane_bytes)
                .ok_or("Bink plane size overflow")?;
            if end > packet.len() {
                return Err("Bink picture planes exceed the frame packet".into());
            }
            start
        } else {
            0
        };
        let plane_end = if header.revision >= b'i' {
            let plane_bytes = usize::try_from(le32(packet, 0)?)
                .map_err(|_| "Bink plane size exceeds address space")?;
            plane_start
                .checked_add(plane_bytes)
                .ok_or("Bink plane size overflow")?
        } else {
            packet.len()
        };
        let mut decoded_planes = Vec::new();
        reserve(&mut decoded_planes, 3, "Bink decoded planes")?;
        let mut plane_offset = plane_start;
        for plane_index in 0..3 {
            let (width, height, previous) = match plane_index {
                0 => (header.width, header.height, previous_y.as_ref()),
                1 if matches!(header.revision, b'f' | b'g') => {
                    (header.width / 2, header.height / 2, previous_v.as_ref())
                }
                1 => (header.width / 2, header.height / 2, previous_u.as_ref()),
                2 if matches!(header.revision, b'f' | b'g') => {
                    (header.width / 2, header.height / 2, previous_u.as_ref())
                }
                _ => (header.width / 2, header.height / 2, previous_v.as_ref()),
            };
            let remaining = packet
                .get(plane_offset..plane_end)
                .ok_or("Bink plane offset exceeds its declared region")?;
            let (plane, consumed) = decode_plane(
                remaining,
                width,
                height,
                previous,
                range.keyframe,
                header.revision,
            )?;
            decoded_planes.push(plane);
            plane_offset = plane_offset
                .checked_add(consumed)
                .ok_or("Bink plane offset overflow")?;
        }
        if plane_offset > plane_end {
            return Err("Bink plane decoding exceeded its declared region".into());
        }
        let mut plane_iter = decoded_planes.into_iter();
        let y = plane_iter.next().ok_or("Bink picture plane is missing")?;
        let second = plane_iter.next().ok_or("Bink chroma plane is missing")?;
        let third = plane_iter.next().ok_or("Bink chroma plane is missing")?;
        let (u, v) = if matches!(header.revision, b'f' | b'g') {
            (third, second)
        } else {
            (second, third)
        };
        let rgb = crate::media_pipeline::color::yuv420p_to_rgb24(
            &y.pixels,
            &u.pixels,
            &v.pixels,
            header.width,
            header.height,
        )?;
        frames.push(rgb);
        previous_y = Some(y);
        previous_u = Some(u);
        previous_v = Some(v);
    }
    Ok(Clip {
        width: header.width,
        height: header.height,
        fps: header.fps,
        frames,
        audio: decode_sound(header, &sound_packets)?,
    })
}

/// Decode the supported picture path of a complete Bink container.
pub(super) fn decode(bytes: &[u8]) -> Result<Clip, String> {
    let header = parse_header(bytes)?;
    let ranges = frame_ranges(bytes, &header)?;
    if header.second_generation {
        if header.revision != b'g' {
            return Err(format!(
                "Bink 2 revision '{}' picture decoding is not implemented",
                char::from(header.revision)
            ));
        }
        if header.flags & ALPHA_FLAG != 0 {
            return Err("Bink 2 alpha plane is unsupported".into());
        }
        if header.flags & SCALE_MASK != 0 {
            return Err("Bink 2 picture scaling is unsupported".into());
        }
        if !ranges.first().is_some_and(|range| range.keyframe) {
            return Err("Bink 2 first frame is not marked as a key frame".into());
        }
        let mut frames = Vec::new();
        reserve(&mut frames, ranges.len(), "decoded Bink pictures")?;
        let mut sound_packets = Vec::new();
        reserve(&mut sound_packets, ranges.len(), "Bink sound packet index")?;
        let mut previous = None;
        for (index, range) in ranges.iter().copied().enumerate() {
            let (packet, audio_packets) = split_audio(bytes, &header, range)?;
            sound_packets.push(audio_packets);
            let (first, second, flags, split_row) = bink2_slices(packet, header.height)
                .map_err(|error| format!("Bink 2 frame {index}: {error}"))?;
            let picture = reconstruction::decode_frame(
                first,
                second,
                flags,
                range.keyframe,
                header.width,
                header.height,
                split_row,
                previous.as_ref(),
            )
            .map_err(|error| format!("Bink 2 frame {index}: {error}"))?;
            frames.push(picture.rgb24()?);
            previous = Some(picture);
        }
        return Ok(Clip {
            width: header.width,
            height: header.height,
            fps: header.fps,
            frames,
            audio: decode_sound(&header, &sound_packets)?,
        });
    }
    decode_bink1(bytes, &header, &ranges)
}

#[cfg(test)]
mod tests {
    use super::{bink2_slices, decode, parse_header};

    #[test]
    fn short_picture_uses_one_slice_after_flags_word() {
        let packet = [0x18, 0x20, 0, 0, 0xaa, 0xbb, 0xcc, 0xdd];
        let (first, second, flags, split_row) = bink2_slices(&packet, 96).expect("one slice");
        assert_eq!(flags, 0x2018);
        assert_eq!(first, &packet[4..]);
        assert!(second.is_none());
        assert_eq!(split_row, 3);
    }

    #[test]
    fn tall_picture_uses_geometry_based_slice_boundary() {
        let packet = [0x18, 0x20, 0, 0, 12, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8];
        let (first, second, _, split_row) = bink2_slices(&packet, 130).expect("two slices");
        assert_eq!(split_row, 2);
        assert_eq!(first, &packet[8..12]);
        assert_eq!(second.expect("second slice"), &packet[12..]);
    }

    #[test]
    fn block_flag_prefix_has_scoped_error() {
        let packet = [0, 0, 1, 0, 0xff];
        let error = bink2_slices(&packet, 96).expect_err("block flags need explicit handling");
        assert!(error.contains("row/column block flag prefix"));
    }

    struct Writer {
        bytes: Vec<u8>,
        bit: usize,
    }

    impl Writer {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit: 0,
            }
        }

        fn bits(&mut self, value: u32, count: usize) {
            for shift in 0..count {
                if self.bit / 8 == self.bytes.len() {
                    self.bytes.push(0);
                }
                self.bytes[self.bit / 8] |= (((value >> shift) & 1) as u8) << (self.bit % 8);
                self.bit += 1;
            }
        }

        fn align_word(&mut self) {
            while self.bit % 32 != 0 {
                self.bits(0, 1);
            }
        }
    }

    fn fill_plane(width: usize, height: usize, value: u8) -> Vec<u8> {
        let blocks_wide = width / 8;
        let blocks_high = height / 8;
        let mut bits = Writer::new();
        for _ in 0..23 {
            bits.bits(0, 4);
        }
        let bundle_bits = 10;
        bits.bits((blocks_wide * blocks_high) as u32, bundle_bits);
        bits.bits(1, 1);
        bits.bits(6, 4);
        bits.bits(0, bundle_bits);
        bits.bits((blocks_wide * blocks_high) as u32, bundle_bits);
        bits.bits(1, 1);
        bits.bits(u32::from(value >> 4), 4);
        bits.bits(u32::from(value & 15), 4);
        for _ in 0..6 {
            bits.bits(0, bundle_bits);
        }
        for _ in 0..blocks_high.saturating_sub(1) {
            bits.bits(0, bundle_bits);
        }
        bits.align_word();
        bits.bytes
    }

    fn picture() -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend(fill_plane(16, 16, 107));
        payload.extend(fill_plane(8, 8, 0));
        payload.extend(fill_plane(8, 8, 0));
        payload
    }

    fn fixture() -> Vec<u8> {
        let payload = picture();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"BIKf");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&30u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&49u32.to_le_bytes());
        bytes.extend_from_slice(&payload);
        let length = bytes.len() as u32;
        bytes[4..8].copy_from_slice(&length.saturating_sub(8).to_le_bytes());
        bytes
    }

    fn with_sound() -> Vec<u8> {
        let payload = picture();
        let audio_packet = [0u8; 4];
        let mut frame = Vec::new();
        frame.extend_from_slice(&(audio_packet.len() as u32).to_le_bytes());
        frame.extend_from_slice(&audio_packet);
        frame.extend_from_slice(&payload);

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"BIKf");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&30u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&256u32.to_le_bytes());
        bytes.extend_from_slice(&22050u16.to_le_bytes());
        bytes.extend_from_slice(&0x2000u16.to_le_bytes());
        bytes.extend_from_slice(&0x1234u32.to_le_bytes());
        bytes.extend_from_slice(&61u32.to_le_bytes());
        bytes.extend_from_slice(&frame);
        let length = bytes.len() as u32;
        bytes[4..8].copy_from_slice(&length.saturating_sub(8).to_le_bytes());
        bytes
    }

    #[test]
    fn decodes_bink_one_fill_frame() {
        let clip = decode(&fixture()).expect("valid Bink 1 fill frame");
        assert_eq!((clip.width, clip.height, clip.fps), (16, 16, (30, 1)));
        assert_eq!(clip.frames.len(), 1);
        assert_eq!(clip.frames[0].len(), 16 * 16 * 3);
        assert!(clip.frames[0]
            .chunks_exact(3)
            .all(|pixel| pixel == [255, 255, 255]));
        assert!(clip.audio.is_empty());
    }

    #[test]
    fn rejects_truncated_and_malformed_bink_packets() {
        assert!(decode(&fixture()[..43]).is_err());

        let mut invalid_index = fixture();
        invalid_index[44..48].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode(&invalid_index).is_err());

        let mut malformed_payload = fixture();
        malformed_payload[48..].fill(0xff);
        assert!(decode(&malformed_payload).is_err());
    }

    #[test]
    fn parses_audio_header_sections_before_frame_offsets() {
        let bytes = with_sound();
        let header = parse_header(&bytes).expect("valid Bink audio header");
        assert_eq!(header.table_start, 56);
        assert_eq!(header.audio.len(), 1);
        assert_eq!(header.audio[0].rate, 22_050);
        assert_eq!(header.audio[0].flags, 0x2000);
        assert_eq!(header.audio[0].id, 0x1234);
        assert_eq!(header.audio[0].max_decoded_bytes, 256);
        let error = decode(&bytes).expect_err("compressed audio must not be dropped");
        assert!(error.contains("Bink RDFT sound decoding is not implemented"));
        assert!(error.contains("id 4660"));
    }

    #[test]
    fn rejects_unsupported_bink_two() {
        let mut bytes = fixture();
        bytes[..3].copy_from_slice(b"KB2");
        assert!(decode(&bytes)
            .expect_err("Bink 2 must not be returned as decoded media")
            .contains("Bink 2 revision"));
    }

    #[test]
    fn accepts_dimensions_above_the_old_arbitrary_cap() {
        let mut bytes = fixture();
        bytes[20..24].copy_from_slice(&32_768u32.to_le_bytes());
        bytes[24..28].copy_from_slice(&32_768u32.to_le_bytes());
        let header = parse_header(&bytes).expect("dimension has no format-defined 32767 cap");
        assert_eq!((header.width, header.height), (32_768, 32_768));
    }
}
