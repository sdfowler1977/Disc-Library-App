//! RFC 7932 decoding for the concatenated WOFF2 table stream.
use super::R;
#[path = "brotli_transforms.rs"]
mod transforms;
include!("brotli_context.rs");

struct Bits<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn read(&mut self, n: usize) -> R<usize> {
        let mut value = 0;
        for i in 0..n {
            let b = *self
                .bytes
                .get(self.pos / 8)
                .ok_or("truncated Brotli stream")?;
            value |= usize::from((b >> (self.pos % 8)) & 1) << i;
            self.pos += 1;
        }
        Ok(value)
    }
    fn align(&mut self) -> R<()> {
        if self.read((8 - self.pos % 8) % 8)? != 0 {
            return Err("invalid Brotli padding".into());
        }
        Ok(())
    }
    fn count(&mut self) -> R<usize> {
        if self.read(1)? == 0 {
            return Ok(1);
        }
        let n = self.read(3)?;
        Ok(1 + (1 << n) + self.read(n)?)
    }
    fn length(&mut self, code: usize, extra: &[usize], base: usize) -> R<usize> {
        Ok(base
            + extra[..code].iter().map(|&x| 1usize << x).sum::<usize>()
            + self.read(extra[code])?)
    }
}

// Canonical codes are transmitted most significant bit first within the bit stream.
#[derive(Default)]
struct Tree {
    count: [usize; 16],
    symbols: Vec<usize>,
}
impl Tree {
    fn new(lens: &[usize]) -> R<Self> {
        let mut t = Self::default();
        let mut slots = 1isize;
        for n in 1..16 {
            for (s, &len) in lens.iter().enumerate() {
                if len == n {
                    t.symbols.push(s);
                    t.count[n] += 1;
                }
            }
            slots = 2 * slots - t.count[n] as isize;
        }
        if slots != 0 && t.symbols.len() != 1 {
            return Err("invalid Brotli code space".into());
        }
        Ok(t)
    }
    fn symbol(&self, b: &mut Bits) -> R<usize> {
        if self.symbols.len() == 1 {
            return Ok(self.symbols[0]);
        }
        let (mut code, mut offset) = (0, 0);
        for &count in &self.count[1..] {
            code = code * 2 + b.read(1)?;
            if code < count {
                return Ok(self.symbols[offset + code]);
            }
            code -= count;
            offset += count;
        }
        Err("invalid Brotli symbol".into())
    }
    fn parse(b: &mut Bits, size: usize) -> R<Self> {
        let skip = b.read(2)?;
        let mut lens = vec![0; size];
        if skip == 1 {
            let n = b.read(2)? + 1;
            let mut ids = Vec::new();
            for _ in 0..n {
                let s = b.read(size.next_power_of_two().trailing_zeros() as usize)?;
                if s >= size || ids.contains(&s) {
                    return Err("invalid simple prefix code".into());
                }
                ids.push(s);
            }
            let lengths: &[usize] = match n {
                1 => &[1],
                2 => &[1, 1],
                3 => &[1, 2, 2],
                _ if b.read(1)? == 0 => &[2, 2, 2, 2],
                _ => &[1, 2, 3, 3],
            };
            for (s, &len) in ids.into_iter().zip(lengths) {
                lens[s] = len;
            }
        } else {
            let mut cl = [0; 18];
            let mut space = 32usize;
            for &j in &[1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15][skip..] {
                let len = match b.read(2)? {
                    0 => 0,
                    1 => 4,
                    2 => 3,
                    _ if b.read(1)? == 0 => 2,
                    _ if b.read(1)? == 0 => 1,
                    _ => 5,
                };
                cl[j] = len;
                if len > 0 {
                    space = space
                        .checked_sub(32 >> len)
                        .ok_or("invalid length alphabet")?;
                    if space == 0 {
                        break;
                    }
                }
            }
            let tree = Self::new(&cl)?;
            let (mut i, mut prev, mut repeat, mut repeated, mut space) = (0, 8, 0, 0, 32768usize);
            while i < size && space > 0 {
                let s = tree.symbol(b)?;
                let (len, n) = if s <= 15 {
                    repeat = 0;
                    if s != 0 {
                        prev = s;
                    }
                    (s, 1)
                } else {
                    let len = if s == 16 { prev } else { 0 };
                    if len != repeated {
                        repeat = 0;
                    }
                    repeated = len;
                    let old = repeat;
                    let bits = s - 14;
                    repeat = if old > 0 { (old - 2) << bits } else { 0 };
                    repeat += 3 + b.read(bits)?;
                    (len, repeat - old)
                };
                if i + n > size {
                    return Err("Brotli code repeat overflow".into());
                }
                lens[i..i + n].fill(len);
                i += n;
                if len > 0 {
                    space = space
                        .checked_sub(n * (32768 >> len))
                        .ok_or("oversubscribed Brotli tree")?;
                }
            }
            if space != 0 {
                return Err("incomplete Brotli tree".into());
            }
        }
        Self::new(&lens)
    }
}

struct Blocks {
    types: usize,
    cur: usize,
    prev: usize,
    left: usize,
    kind: Tree,
    run: Tree,
}
impl Blocks {
    fn parse(b: &mut Bits) -> R<Self> {
        let types = b.count()?;
        let mut block = Self {
            types,
            cur: 0,
            prev: 1,
            left: usize::MAX,
            kind: Tree::default(),
            run: Tree::default(),
        };
        if types > 1 {
            block.kind = Tree::parse(b, types + 2)?;
            block.run = Tree::parse(b, 26)?;
            block.reload(b)?;
        }
        Ok(block)
    }
    fn reload(&mut self, b: &mut Bits) -> R<()> {
        let code = self.run.symbol(b)?;
        self.left = b.length(
            code,
            &[
                2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
            ],
            1,
        )?;
        Ok(())
    }
    fn next(&mut self, b: &mut Bits) -> R<usize> {
        if self.left == 0 {
            let next = match self.kind.symbol(b)? {
                0 => self.prev,
                1 => (self.cur + 1) % self.types,
                n => n - 2,
            };
            self.prev = self.cur;
            self.cur = next;
            self.reload(b)?;
        }
        self.left -= 1;
        Ok(self.cur)
    }
}

fn contexts(b: &mut Bits, size: usize) -> R<(usize, Vec<usize>)> {
    let count = b.count()?;
    let mut map = Vec::with_capacity(size);
    if count == 1 {
        return Ok((1, vec![0; size]));
    }
    let runs = if b.read(1)? == 1 { b.read(4)? + 1 } else { 0 };
    let tree = Tree::parse(b, count + runs)?;
    while map.len() < size {
        let s = tree.symbol(b)?;
        if s > 0 && s <= runs {
            let len = (1 << s) + b.read(s)?;
            if len > size - map.len() {
                return Err("invalid Brotli context run".into());
            }
            map.resize(map.len() + len, 0);
        } else {
            map.push(s.saturating_sub(runs));
        }
    }
    if b.read(1)? != 0 {
        let mut order: Vec<_> = (0..count).collect();
        for v in &mut map {
            let i = *v;
            *v = order[i];
            order[..=i].rotate_right(1);
        }
    }
    Ok((count, map))
}

fn dictionary(out: &mut Vec<u8>, len: usize, index: usize) -> R<()> {
    const WIDTH: [usize; 25] = [
        0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5,
    ];
    let &bits = WIDTH
        .get(len)
        .filter(|&&n| n != 0)
        .ok_or("invalid dictionary length")?;
    let base = (4..len).map(|n| n << WIDTH[n]).sum::<usize>();
    let start = base + (index % (1 << bits)) * len;
    let t = transforms::TRANSFORMS
        .get(index >> bits)
        .ok_or("invalid dictionary transform")?;
    let mut word = include_bytes!("brotli.dict.bin")[start..start + len].to_vec();
    match t.code {
        1 | 2 => {
            let mut i = 0;
            while i < len {
                match word[i] {
                    0..=191 => {
                        word[i].make_ascii_uppercase();
                        i += 1;
                    }
                    192..=223 => {
                        if i + 1 < len {
                            word[i + 1] ^= 32;
                        }
                        i += 2;
                    }
                    _ => {
                        if i + 2 < len {
                            word[i + 2] ^= 5;
                        }
                        i += 3;
                    }
                }
                if t.code == 1 {
                    break;
                }
            }
        }
        3..=11 => {
            word.drain(..len.min(usize::from(t.code - 2)));
        }
        12..=20 => word.truncate(len.saturating_sub(usize::from(t.code - 11))),
        _ => {}
    }
    out.extend(t.prefix);
    out.extend(word);
    out.extend(t.suffix);
    Ok(())
}

fn compressed(
    b: &mut Bits,
    out: &mut Vec<u8>,
    end: usize,
    window: usize,
    recent: &mut [usize; 4],
) -> R<()> {
    let mut lit = Blocks::parse(b)?;
    let mut cmd = Blocks::parse(b)?;
    let mut dist = Blocks::parse(b)?;
    let post = b.read(2)?;
    let direct = b.read(4)? << post;
    let modes = (0..lit.types).map(|_| b.read(2)).collect::<R<Vec<_>>>()?;
    let (nl, lmap) = contexts(b, 64 * lit.types)?;
    let (nd, dmap) = contexts(b, 4 * dist.types)?;
    let mut trees = |n, size| (0..n).map(|_| Tree::parse(b, size)).collect::<R<Vec<_>>>();
    let literals = trees(nl, 256)?;
    let commands = trees(cmd.types, 704)?;
    let distances = trees(nd, 16 + direct + (48 << post))?;
    while out.len() < end {
        let c = commands[cmd.next(b)?].symbol(b)?;
        let (a, d) = [
            (0, 0),
            (0, 8),
            (0, 0),
            (0, 8),
            (8, 0),
            (8, 8),
            (0, 16),
            (16, 0),
            (8, 16),
            (16, 8),
            (16, 16),
        ][c >> 6];
        let insert = b.length(
            a + ((c >> 3) & 7),
            &[
                0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
            ],
            0,
        )?;
        let copy = b.length(
            d + (c & 7),
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
            ],
            2,
        )?;
        if insert > end - out.len() {
            return Err("Brotli insert exceeds block".into());
        }
        for _ in 0..insert {
            let kind = lit.next(b)?;
            let m = modes[kind] * 512;
            let p = |n| out.get(out.len().wrapping_sub(n)).copied().unwrap_or(0) as usize;
            let ctx = CONTEXT_TABLE[m + p(1)] | CONTEXT_TABLE[m + 256 + p(2)];
            out.push(literals[lmap[kind * 64 + ctx as usize]].symbol(b)? as u8);
        }
        if out.len() == end {
            break;
        }
        let s = if c < 128 {
            0
        } else {
            distances[dmap[4 * dist.next(b)? + (copy - 2).min(3)]].symbol(b)?
        };
        let distance = match s {
            0..=3 => recent[s],
            4..=15 => recent[(s - 4) / 6]
                .checked_add_signed([-1, 1, -2, 2, -3, 3][(s - 4) % 6])
                .filter(|&x| x != 0)
                .ok_or("invalid short distance")?,
            _ if s < 16 + direct => s - 15,
            _ => {
                let x = s - 16 - direct;
                let h = x >> post;
                let n = 1 + (h >> 1);
                let base = ((2 + (h & 1)) << n) - 4;
                direct + 1 + ((base + b.read(n)?) << post) + (x & ((1 << post) - 1))
            }
        };
        let max = window.min(out.len());
        if distance > max {
            dictionary(out, copy, distance - max - 1)?;
        } else {
            if s != 0 {
                recent.rotate_right(1);
                recent[0] = distance;
            }
            if copy > end - out.len() {
                return Err("Brotli copy exceeds block".into());
            }
            for _ in 0..copy {
                out.push(out[out.len() - distance]);
            }
        }
    }
    if out.len() != end {
        return Err("Brotli block length mismatch".into());
    }
    Ok(())
}

pub(super) fn decode(bytes: &[u8], limit: usize) -> R<Vec<u8>> {
    let mut b = Bits { bytes, pos: 0 };
    let bits = if b.read(1)? == 0 {
        16
    } else {
        match b.read(3)? {
            0 => match b.read(3)? {
                0 => 17,
                1 => return Err("reserved Brotli window".into()),
                n => 8 + n,
            },
            n => 17 + n,
        }
    };
    let mut out = Vec::new();
    let mut recent = [4, 11, 15, 16];
    loop {
        let last = b.read(1)? != 0;
        if last && b.read(1)? != 0 {
            break;
        }
        let n = b.read(2)? + 4;
        if n == 7 {
            if b.read(1)? != 0 {
                return Err("invalid Brotli metadata".into());
            }
            let k = b.read(2)?;
            let len = if k == 0 { 0 } else { b.read(k * 8)? + 1 };
            b.align()?;
            b.pos += len * 8;
        } else {
            let len = b.read(n * 4)? + 1;
            if n > 4 && len <= 1 << ((n - 1) * 4) {
                return Err("invalid Brotli block size".into());
            }
            if len > limit - out.len() {
                return Err("Brotli output exceeds table size".into());
            }
            out.try_reserve(len).map_err(|e| e.to_string())?;
            if !last && b.read(1)? != 0 {
                b.align()?;
                let start = b.pos / 8;
                out.extend_from_slice(bytes.get(start..start + len).ok_or("truncated raw block")?);
                b.pos += len * 8;
            } else {
                let end = out.len() + len;
                compressed(&mut b, &mut out, end, (1 << bits) - 16, &mut recent)?;
            }
        }
        if last {
            break;
        }
    }
    b.align()?;
    if b.pos / 8 != bytes.len() {
        return Err("Brotli stream length mismatch".into());
    }
    Ok(out)
}

#[cfg(test)]
#[path = "brotli_fixtures.rs"]
mod fixtures;
