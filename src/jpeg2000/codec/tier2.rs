//! Tier-2 packet coding: tag trees, bit-stuffed packet headers, and progression orders
//! (ITU-T T.800 Annex B.10 & B.12).

/// Progression order (ITU-T T.800 Table A.16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgressionOrder {
    /// Layer-Resolution-Component-Position (0).
    Lrcp = 0,
    /// Resolution-Layer-Component-Position (1).
    Rlcp = 1,
    /// Resolution-Position-Component-Layer (2).
    Rpcl = 2,
    /// Position-Component-Resolution-Layer (3).
    Pcrl = 3,
    /// Component-Position-Resolution-Layer (4).
    Cprl = 4,
}

impl ProgressionOrder {
    pub fn from_byte(b: u8) -> Result<Self, String> {
        match b {
            0 => Ok(Self::Lrcp),
            1 => Ok(Self::Rlcp),
            2 => Ok(Self::Rpcl),
            3 => Ok(Self::Pcrl),
            4 => Ok(Self::Cprl),
            _ => Err(format!("unsupported JPEG 2000 progression order {b}")),
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "lrcp" => Ok(Self::Lrcp),
            "rlcp" => Ok(Self::Rlcp),
            "rpcl" => Ok(Self::Rpcl),
            "pcrl" => Ok(Self::Pcrl),
            "cprl" => Ok(Self::Cprl),
            _ => Err(format!(
                "unknown progression order '{s}' (expected lrcp, rlcp, rpcl, pcrl, or cprl)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lrcp => "lrcp",
            Self::Rlcp => "rlcp",
            Self::Rpcl => "rpcl",
            Self::Pcrl => "pcrl",
            Self::Cprl => "cprl",
        }
    }
}

/// Bit-level writer for JPEG 2000 packet headers with ITU-T T.800 B.10.1
/// `0xFF` bit-stuffing (after emitting `0xFF`, the next byte carries 7 bits
/// with MSB = 0).
pub struct PacketBitWriter {
    out: Vec<u8>,
    buf: u8,
    bits_left: u8,
    after_ff: bool,
}

impl PacketBitWriter {
    pub fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits_left: 8,
            after_ff: false,
        }
    }

    #[inline]
    pub fn write_bit(&mut self, bit: u32) {
        self.bits_left -= 1;
        self.buf |= ((bit & 1) as u8) << self.bits_left;
        if self.bits_left == 0 {
            let byte = self.buf;
            self.out.push(byte);
            self.after_ff = byte == 0xff;
            self.bits_left = if self.after_ff { 7 } else { 8 };
            self.buf = 0;
        }
    }

    #[inline]
    pub fn write_bits(&mut self, value: u32, count: u32) {
        for shift in (0..count).rev() {
            self.write_bit((value >> shift) & 1);
        }
    }

    /// Byte-aligns the packet header stream per T.800 B.10.1 (if the last
    /// byte written was `0xFF`, an extra stuffed `0x00` byte MUST be emitted!).
    pub fn flush(&mut self) -> Vec<u8> {
        let full = if self.after_ff { 7 } else { 8 };
        if self.bits_left < full || self.after_ff {
            self.out.push(self.buf);
            self.buf = 0;
            self.after_ff = false;
            self.bits_left = 8;
        }
        std::mem::take(&mut self.out)
    }
}

/// Bit-level reader for JPEG 2000 packet headers with ITU-T T.800 B.10.1
/// `0xFF` bit-stuffing.
pub struct PacketBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u8,
    bits_left: u8,
    after_ff: bool,
}

impl<'a> PacketBitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits_left: 0,
            after_ff: false,
        }
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<u32, String> {
        if self.bits_left == 0 {
            if self.pos >= self.data.len() {
                return Err("unexpected end of packet header".into());
            }
            let b = self.data[self.pos];
            self.pos += 1;
            self.buf = b;
            self.bits_left = if self.after_ff { 7 } else { 8 };
            self.after_ff = b == 0xff;
        }
        self.bits_left -= 1;
        Ok(((self.buf >> self.bits_left) & 1) as u32)
    }

    #[inline]
    pub fn read_bits(&mut self, count: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..count {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    /// Finishes reading the packet header and aligns to the next byte boundary.
    /// Per T.800 B.10.1, if the last byte consumed was `0xFF` and `bits_left == 0`,
    /// the following stuffed `0x00` byte belongs to the header and must be consumed.
    pub fn align_byte(&mut self) -> Result<(), String> {
        if self.after_ff {
            if self.pos >= self.data.len() {
                return Err("unexpected end of packet header after 0xFF".into());
            }
            self.pos += 1;
            self.after_ff = false;
        }
        self.bits_left = 0;
        Ok(())
    }
}

/// Tag tree node (T.800 B.10.2).
#[derive(Clone, Debug)]
struct TagNode {
    parent: Option<usize>,
    value: u32,
    low: u32,
    known: bool,
}

/// A JPEG 2000 hierarchical tag tree for encoding/decoding code-block
/// first-inclusion layers and leading zero bit-plane counts.
#[derive(Clone, Debug)]
pub struct TagTree {
    w: usize,
    h: usize,
    nodes: Vec<TagNode>,
}

impl TagTree {
    /// Creates a new tag tree for a `w x h` grid of leaves.
    pub fn new(w: usize, h: usize) -> Self {
        if w == 0 || h == 0 {
            return Self {
                w: 0,
                h: 0,
                nodes: Vec::new(),
            };
        }
        let mut level_dims = Vec::new();
        let (mut cw, mut ch) = (w, h);
        loop {
            level_dims.push((cw, ch));
            if cw == 1 && ch == 1 {
                break;
            }
            cw = (cw + 1) / 2;
            ch = (ch + 1) / 2;
        }
        let total: usize = level_dims.iter().map(|(a, b)| a * b).sum();
        let mut nodes = vec![
            TagNode {
                parent: None,
                value: u32::MAX,
                low: 0,
                known: false,
            };
            total
        ];
        // Level 0 is leaves (index 0..w*h), last level is root.
        let mut offset = 0usize;
        for lvl in 0..level_dims.len() - 1 {
            let (lw, lh) = level_dims[lvl];
            let (pw, _ph) = level_dims[lvl + 1];
            let next_offset = offset + lw * lh;
            for y in 0..lh {
                for x in 0..lw {
                    let idx = offset + y * lw + x;
                    let pidx = next_offset + (y / 2) * pw + (x / 2);
                    nodes[idx].parent = Some(pidx);
                }
            }
            offset = next_offset;
        }
        Self { w, h, nodes }
    }

    /// Sets the value of leaf `(x, y)` before encoding and propagates minima upward.
    pub fn set_value(&mut self, x: usize, y: usize, val: u32) {
        if x >= self.w || y >= self.h {
            return;
        }
        let mut idx = y * self.w + x;
        while val < self.nodes[idx].value {
            self.nodes[idx].value = val;
            match self.nodes[idx].parent {
                Some(p) => idx = p,
                None => break,
            }
        }
    }

    /// Encodes leaf `(x, y)` up to `threshold` into `writer`.
    pub fn encode(&mut self, writer: &mut PacketBitWriter, x: usize, y: usize, threshold: u32) {
        let mut stack = Vec::new();
        let mut cur = Some(y * self.w + x);
        while let Some(idx) = cur {
            stack.push(idx);
            cur = self.nodes[idx].parent;
        }
        let mut low = 0u32;
        while let Some(idx) = stack.pop() {
            if self.nodes[idx].low < low {
                self.nodes[idx].low = low;
            } else {
                low = self.nodes[idx].low;
            }
            while low < threshold {
                if low >= self.nodes[idx].value {
                    if !self.nodes[idx].known {
                        writer.write_bit(1);
                        self.nodes[idx].known = true;
                    }
                    break;
                }
                writer.write_bit(0);
                low += 1;
            }
            self.nodes[idx].low = low;
        }
    }

    /// Decodes leaf `(x, y)` up to `threshold` from `reader`.
    /// Returns the decoded value (or `threshold` if the true value is `>= threshold`).
    pub fn decode(
        &mut self,
        reader: &mut PacketBitReader<'_>,
        x: usize,
        y: usize,
        threshold: u32,
    ) -> Result<u32, String> {
        let mut stack = Vec::new();
        let mut cur = Some(y * self.w + x);
        while let Some(idx) = cur {
            stack.push(idx);
            cur = self.nodes[idx].parent;
        }
        let mut low = 0u32;
        while let Some(idx) = stack.pop() {
            if self.nodes[idx].low < low {
                self.nodes[idx].low = low;
            } else {
                low = self.nodes[idx].low;
            }
            while low < threshold && !self.nodes[idx].known {
                if reader.read_bit()? == 1 {
                    self.nodes[idx].known = true;
                    self.nodes[idx].value = low;
                } else {
                    low += 1;
                }
            }
            self.nodes[idx].low = low;
        }
        Ok(self.nodes[y * self.w + x].low)
    }
}

/// Encodes the number of coding passes (1..=164) per ITU-T T.800 Table B.4.
pub fn write_num_passes(w: &mut PacketBitWriter, n: usize) {
    match n {
        1 => w.write_bit(0),
        2 => w.write_bits(0b10, 2),
        3..=5 => {
            w.write_bits(0b11, 2);
            w.write_bits((n - 3) as u32, 2);
        }
        6..=36 => {
            w.write_bits(0b1111, 4);
            w.write_bits((n - 6) as u32, 5);
        }
        37..=164 => {
            w.write_bits(0b1111_1111_1, 9);
            w.write_bits((n - 37) as u32, 7);
        }
        _ => {
            // Clamp gracefully if caller ever passes > 164
            w.write_bits(0b1111_1111_1, 9);
            w.write_bits(127, 7);
        }
    }
}

/// Decodes the number of coding passes per ITU-T T.800 Table B.4.
pub fn read_num_passes(r: &mut PacketBitReader<'_>) -> Result<usize, String> {
    if r.read_bit()? == 0 {
        return Ok(1);
    }
    if r.read_bit()? == 0 {
        return Ok(2);
    }
    let v2 = r.read_bits(2)?;
    if v2 < 3 {
        return Ok(3 + v2 as usize);
    }
    let v5 = r.read_bits(5)?;
    if v5 < 31 {
        return Ok(6 + v5 as usize);
    }
    let v7 = r.read_bits(7)?;
    Ok(37 + v7 as usize)
}

/// Floor of log2(n) for `n >= 1`.
#[inline]
pub fn floor_log2(n: usize) -> u32 {
    if n <= 1 {
        0
    } else {
        (usize::BITS - 1) - n.leading_zeros()
    }
}

/// Encodes a single codeword segment length `len` for `num_passes` passes,
/// updating `lblock` (initialized to 3 per code-block) per T.800 B.10.7.1.
pub fn write_segment_length(
    w: &mut PacketBitWriter,
    lblock: &mut u32,
    len: usize,
    num_passes: usize,
) {
    let min_bits = if len == 0 {
        1
    } else {
        floor_log2(len) + 1
    };
    let base_bits = *lblock + floor_log2(num_passes);
    let inc = min_bits.saturating_sub(base_bits);
    for _ in 0..inc {
        w.write_bit(1);
    }
    w.write_bit(0);
    *lblock += inc;
    let field_bits = *lblock + floor_log2(num_passes);
    w.write_bits(len as u32, field_bits);
}

/// Decodes a codeword segment length for `num_passes` passes, updating `lblock`.
pub fn read_segment_length(
    r: &mut PacketBitReader<'_>,
    lblock: &mut u32,
    num_passes: usize,
) -> Result<usize, String> {
    while r.read_bit()? == 1 {
        *lblock += 1;
    }
    let field_bits = *lblock + floor_log2(num_passes);
    Ok(r.read_bits(field_bits)? as usize)
}

/// Decodes comma-code `lblock` increment once, then reads segment lengths for
/// multiple terminated codeword segments within one packet contribution.
pub fn read_lblock_increment(r: &mut PacketBitReader<'_>, lblock: &mut u32) -> Result<(), String> {
    while r.read_bit()? == 1 {
        *lblock += 1;
    }
    Ok(())
}

/// Reads a single segment length given an already-updated `lblock`.
pub fn read_length_bits(
    r: &mut PacketBitReader<'_>,
    lblock: u32,
    seg_passes: usize,
) -> Result<usize, String> {
    let field_bits = lblock + floor_log2(seg_passes.max(1));
    Ok(r.read_bits(field_bits)? as usize)
}

/// Packet coordinate tuple `(layer, resolution, component, precinct)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketCoord {
    pub layer: usize,
    pub res: usize,
    pub comp: usize,
    pub prec: usize,
}

/// Resolution / precinct grid description for one component of one tile.
#[derive(Clone, Debug)]
pub struct CompResPrecincts {
    /// Number of resolution levels (`nl + 1`).
    pub num_res: usize,
    /// Number of precincts at each resolution level `r`.
    pub prec_counts: Vec<usize>,
    /// Precinct X/Y step on the reference grid at each resolution level `(dx, dy)`
    /// and tile-component grid bounds `(x0, y0, x1, y1)` for RPCL/PCRL/CPRL.
    pub xrsiz: usize,
    pub yrsiz: usize,
    pub prec_steps: Vec<(usize, usize)>,
    pub res_bounds: Vec<(usize, usize, usize, usize)>,
    pub prec_grid: Vec<(usize, usize, usize, usize)>, // (px0, py0, num_px, num_py)
}

/// Generates the exact ITU-T T.800 B.12 packet visitation order for a tile
/// (or POC segment).
pub fn packet_order(
    order: ProgressionOrder,
    num_layers: usize,
    comps: &[CompResPrecincts],
    tile_bounds: (usize, usize, usize, usize),
) -> Vec<PacketCoord> {
    let max_res = comps.iter().map(|c| c.num_res).max().unwrap_or(0);
    let num_comps = comps.len();
    let mut out = Vec::new();
    match order {
        ProgressionOrder::Lrcp => {
            for l in 0..num_layers {
                for r in 0..max_res {
                    for (c, comp) in comps.iter().enumerate() {
                        if r < comp.num_res {
                            for p in 0..comp.prec_counts[r] {
                                out.push(PacketCoord {
                                    layer: l,
                                    res: r,
                                    comp: c,
                                    prec: p,
                                });
                            }
                        }
                    }
                }
            }
        }
        ProgressionOrder::Rlcp => {
            for r in 0..max_res {
                for l in 0..num_layers {
                    for (c, comp) in comps.iter().enumerate() {
                        if r < comp.num_res {
                            for p in 0..comp.prec_counts[r] {
                                out.push(PacketCoord {
                                    layer: l,
                                    res: r,
                                    comp: c,
                                    prec: p,
                                });
                            }
                        }
                    }
                }
            }
        }
        ProgressionOrder::Rpcl => {
            let (tx0, ty0, tx1, ty1) = tile_bounds;
            for r in 0..max_res {
                let mut dx = usize::MAX;
                let mut dy = usize::MAX;
                for comp in comps {
                    if r < comp.num_res && comp.prec_counts[r] > 0 {
                        let (sx, sy) = comp.prec_steps[r];
                        dx = dx.min(sx.max(1));
                        dy = dy.min(sy.max(1));
                    }
                }
                if dx == usize::MAX {
                    continue;
                }
                let mut y = ty0;
                while y < ty1 {
                    let mut x = tx0;
                    while x < tx1 {
                        for (c, comp) in comps.iter().enumerate() {
                            if r >= comp.num_res || comp.prec_counts[r] == 0 {
                                continue;
                            }
                            if let Some(p) = precinct_at_ref_coord(comp, r, x, y, tx0, ty0) {
                                for l in 0..num_layers {
                                    out.push(PacketCoord {
                                        layer: l,
                                        res: r,
                                        comp: c,
                                        prec: p,
                                    });
                                }
                            }
                        }
                        let next_x = ((x / dx) + 1) * dx;
                        x = next_x.max(x + 1);
                    }
                    let next_y = ((y / dy) + 1) * dy;
                    y = next_y.max(y + 1);
                }
            }
        }
        ProgressionOrder::Pcrl => {
            let (tx0, ty0, tx1, ty1) = tile_bounds;
            let mut dx = usize::MAX;
            let mut dy = usize::MAX;
            for comp in comps {
                for r in 0..comp.num_res {
                    if comp.prec_counts[r] > 0 {
                        let (sx, sy) = comp.prec_steps[r];
                        dx = dx.min(sx.max(1));
                        dy = dy.min(sy.max(1));
                    }
                }
            }
            if dx != usize::MAX {
                let mut y = ty0;
                while y < ty1 {
                    let mut x = tx0;
                    while x < tx1 {
                        for (c, comp) in comps.iter().enumerate() {
                            for r in 0..comp.num_res {
                                if comp.prec_counts[r] == 0 {
                                    continue;
                                }
                                if let Some(p) = precinct_at_ref_coord(comp, r, x, y, tx0, ty0) {
                                    for l in 0..num_layers {
                                        out.push(PacketCoord {
                                            layer: l,
                                            res: r,
                                            comp: c,
                                            prec: p,
                                        });
                                    }
                                }
                            }
                        }
                        let next_x = ((x / dx) + 1) * dx;
                        x = next_x.max(x + 1);
                    }
                    let next_y = ((y / dy) + 1) * dy;
                    y = next_y.max(y + 1);
                }
            }
        }
        ProgressionOrder::Cprl => {
            let (tx0, ty0, tx1, ty1) = tile_bounds;
            for c in 0..num_comps {
                let comp = &comps[c];
                let mut dx = usize::MAX;
                let mut dy = usize::MAX;
                for r in 0..comp.num_res {
                    if comp.prec_counts[r] > 0 {
                        let (sx, sy) = comp.prec_steps[r];
                        dx = dx.min(sx.max(1));
                        dy = dy.min(sy.max(1));
                    }
                }
                if dx == usize::MAX {
                    continue;
                }
                let mut y = ty0;
                while y < ty1 {
                    let mut x = tx0;
                    while x < tx1 {
                        for r in 0..comp.num_res {
                            if comp.prec_counts[r] == 0 {
                                continue;
                            }
                            if let Some(p) = precinct_at_ref_coord(comp, r, x, y, tx0, ty0) {
                                for l in 0..num_layers {
                                    out.push(PacketCoord {
                                        layer: l,
                                        res: r,
                                        comp: c,
                                        prec: p,
                                    });
                                }
                            }
                        }
                        let next_x = ((x / dx) + 1) * dx;
                        x = next_x.max(x + 1);
                    }
                    let next_y = ((y / dy) + 1) * dy;
                    y = next_y.max(y + 1);
                }
            }
        }
    }
    out
}

/// Checks whether reference grid point `(x, y)` triggers a precinct at `(comp, r)`
/// per ITU-T T.800 B.12.1.3/4/5 and returns its linear precinct index.
fn precinct_at_ref_coord(
    comp: &CompResPrecincts,
    r: usize,
    x: usize,
    y: usize,
    tx0: usize,
    ty0: usize,
) -> Option<usize> {
    let (step_x, step_y) = comp.prec_steps[r];
    let (rx0, ry0, rx1, ry1) = comp.res_bounds[r];
    if rx1 <= rx0 || ry1 <= ry0 {
        return None;
    }
    let shift = comp.num_res - 1 - r;
    let res_x_hit = (x % step_x == 0) || (x == tx0 && ((rx0 << shift) * comp.xrsiz) % step_x != 0);
    let res_y_hit = (y % step_y == 0) || (y == ty0 && ((ry0 << shift) * comp.yrsiz) % step_y != 0);
    if !res_x_hit || !res_y_hit {
        return None;
    }
    let (px0, py0, num_px, num_py) = comp.prec_grid[r];
    if num_px == 0 || num_py == 0 {
        return None;
    }
    let ppx_shift = (step_x / (comp.xrsiz << shift)).trailing_zeros();
    let ppy_shift = (step_y / (comp.yrsiz << shift)).trailing_zeros();
    let cx = super::dwt::ceil_div(x, comp.xrsiz << shift);
    let cy = super::dwt::ceil_div(y, comp.yrsiz << shift);
    let px = (cx >> ppx_shift).saturating_sub(px0);
    let py = (cy >> ppy_shift).saturating_sub(py0);
    if px < num_px && py < num_py {
        Some(py * num_px + px)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_tree_round_trips_grid() {
        let vals = [
            [3u32, 1, 4, 1],
            [5, 9, 2, 6],
            [0, 3, 5, 8],
        ];
        let mut enc = TagTree::new(4, 3);
        for y in 0..3 {
            for x in 0..4 {
                enc.set_value(x, y, vals[y][x]);
            }
        }
        let mut w = PacketBitWriter::new();
        for y in 0..3 {
            for x in 0..4 {
                enc.encode(&mut w, x, y, vals[y][x] + 1);
            }
        }
        let bytes = w.flush();

        let mut dec = TagTree::new(4, 3);
        let mut r = PacketBitReader::new(&bytes);
        for y in 0..3 {
            for x in 0..4 {
                let got = dec.decode(&mut r, x, y, 100).unwrap();
                assert_eq!(got, vals[y][x], "tag tree mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn packet_bit_ff_stuffing_round_trips() {
        let mut w = PacketBitWriter::new();
        // Write 0xFF followed by 7 bits, then another 0xFF at the very end!
        w.write_bits(0xFF, 8);
        w.write_bits(0b101_0101, 7);
        w.write_bits(0xFF, 8);
        let bytes = w.flush();
        assert_eq!(bytes, vec![0xFF, 0x55, 0xFF, 0x00]);

        let mut r = PacketBitReader::new(&bytes);
        assert_eq!(r.read_bits(8).unwrap(), 0xFF);
        assert_eq!(r.read_bits(7).unwrap(), 0b101_0101);
        assert_eq!(r.read_bits(8).unwrap(), 0xFF);
        r.align_byte().unwrap();
        assert_eq!(r.position(), bytes.len());
    }

    #[test]
    fn num_passes_round_trips_all_values() {
        let mut w = PacketBitWriter::new();
        for n in 1..=164 {
            write_num_passes(&mut w, n);
        }
        let bytes = w.flush();
        let mut r = PacketBitReader::new(&bytes);
        for n in 1..=164 {
            assert_eq!(read_num_passes(&mut r).unwrap(), n);
        }
    }
}
