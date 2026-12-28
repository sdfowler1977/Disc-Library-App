//! Smacker picture and sound decoding.
use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;

type R<T> = Result<T, String>;
fn bad() -> String {
    "Invalid Smacker data".into()
}
fn word(d: &[u8], n: usize) -> R<u32> {
    let b = d
        .get(n..n.checked_add(4).ok_or_else(bad)?)
        .ok_or_else(bad)?;
    Ok(u32::from_le_bytes(b.try_into().map_err(|_| bad())?))
}
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn take(&mut self, n: usize) -> R<u32> {
        if n > 24 || self.pos.checked_add(n).ok_or_else(bad)? > self.data.len().saturating_mul(8) {
            return Err(bad());
        }
        let mut v = 0;
        for i in 0..n {
            v |= u32::from((self.data[self.pos / 8] >> (self.pos % 8)) & 1) << i;
            self.pos += 1;
        }
        Ok(v)
    }
}
#[derive(Clone)]
enum Node {
    Leaf(u16),
    Fork([usize; 2]),
}
fn node<F: FnMut(&mut Bits<'_>) -> R<u16>>(bits: &mut Bits<'_>, value: &mut F) -> R<Vec<Node>> {
    let mut nodes = Vec::new();
    let mut pending: Vec<(usize, usize)> = Vec::new();
    loop {
        let next = if bits.take(1)? == 0 {
            Node::Leaf(value(bits)?)
        } else {
            Node::Fork([usize::MAX; 2])
        };
        let index = nodes.len();
        nodes.push(next);
        if let Some((parent, side)) = pending.pop() {
            if let Node::Fork(children) = &mut nodes[parent] {
                children[side] = index;
            }
        }
        if matches!(nodes[index], Node::Fork(_)) {
            pending.push((index, 1));
            pending.push((index, 0));
        }
        if pending.is_empty() {
            break;
        }
    }
    Ok(nodes)
}
fn byte_tree(bits: &mut Bits<'_>) -> R<Vec<Node>> {
    if bits.take(1)? == 0 {
        return Ok(vec![Node::Leaf(0)]);
    }
    let tree = node(bits, &mut |b| Ok(b.take(8)? as u16))?;
    bits.take(1)?;
    Ok(tree)
}
fn symbol(tree: &[Node], bits: &mut Bits<'_>) -> R<u16> {
    let mut index = 0;
    loop {
        match tree.get(index).ok_or_else(bad)? {
            Node::Leaf(v) => return Ok(*v),
            Node::Fork(children) => index = children[bits.take(1)? as usize],
        }
    }
}
struct BigTree {
    root: Vec<Node>,
    recent: [u16; 3],
    marks: [u16; 3],
}
impl BigTree {
    fn read(bits: &mut Bits<'_>) -> R<Self> {
        if bits.take(1)? == 0 {
            return Ok(Self {
                root: vec![Node::Leaf(0)],
                recent: [0; 3],
                marks: [0; 3],
            });
        }
        let lo = byte_tree(bits)?;
        let hi = byte_tree(bits)?;
        let mut marks = [0; 3];
        for v in &mut marks {
            *v = bits.take(16)? as u16;
        }
        let root = node(bits, &mut |b| Ok(symbol(&lo, b)? | (symbol(&hi, b)? << 8)))?;
        bits.take(1)?;
        Ok(Self {
            root,
            recent: [0; 3],
            marks,
        })
    }
    fn get(&mut self, bits: &mut Bits<'_>) -> R<u16> {
        let raw = symbol(&self.root, bits)?;
        let value = self
            .marks
            .iter()
            .position(|&m| m == raw)
            .map_or(raw, |i| self.recent[i]);
        if value != self.recent[0] {
            self.recent = [value, self.recent[0], self.recent[1]];
        }
        Ok(value)
    }
    fn reset(&mut self) {
        self.recent = [0; 3];
    }
}
fn palette(chunk: &[u8], old: &[[u8; 3]; 256]) -> R<[[u8; 3]; 256]> {
    let mut out = *old;
    let (mut p, mut i) = (0, 0);
    while i < 256 && p < chunk.len() {
        let c = chunk[p];
        p += 1;
        if c & 0x80 != 0 {
            let count = usize::from(c & 0x7f) + 1;
            if i + count > 256 {
                return Err(bad());
            }
            out[i..i + count].copy_from_slice(&old[i..i + count]);
            i += count;
        } else if c & 0x40 != 0 {
            let count = usize::from(c & 0x3f) + 1;
            let start = usize::from(*chunk.get(p).ok_or_else(bad)?);
            p += 1;
            if i + count > 256 || start + count > 256 {
                return Err(bad());
            }
            out[i..i + count].copy_from_slice(&old[start..start + count]);
            i += count;
        } else {
            let g = *chunk.get(p).ok_or_else(bad)?;
            let r = *chunk.get(p + 1).ok_or_else(bad)?;
            p += 2;
            if g > 63 || r > 63 {
                return Err(bad());
            }
            out[i] = [scale(r), scale(g), scale(c)];
            i += 1;
        }
    }
    if i != 256 {
        return Err(bad());
    }
    Ok(out)
}
fn scale(x: u8) -> u8 {
    (u16::from(x) * 255 / 63) as u8
}
fn audio_chunk(data: &[u8], flags: u32) -> R<Vec<f32>> {
    let stereo = flags & (1 << 28) != 0;
    let wide = flags & (1 << 29) != 0;
    let channels = if stereo { 2 } else { 1 };
    let raw = if flags & (1 << 31) == 0 {
        data.to_vec()
    } else {
        if flags & (3 << 26) != 0 {
            return Err("Unsupported Smacker audio coding".into());
        }
        let length = word(data, 0)? as usize;
        let mut b = Bits {
            data: data.get(4..).ok_or_else(bad)?,
            pos: 0,
        };
        if b.take(1)? == 0 {
            return Ok(Vec::new());
        }
        if (b.take(1)? != 0) != stereo || (b.take(1)? != 0) != wide {
            return Err(bad());
        }
        let parts = channels * if wide { 2 } else { 1 };
        if length % parts != 0 || length < parts {
            return Err(bad());
        }
        let mut trees = Vec::new();
        for _ in 0..parts {
            trees.push(byte_tree(&mut b)?);
        }
        let mut pred = vec![0u16; channels];
        for c in (0..channels).rev() {
            pred[c] = if wide {
                let hi = b.take(8)? as u16;
                let lo = b.take(8)? as u16;
                hi << 8 | lo
            } else {
                b.take(8)? as u16
            };
        }
        let mut out = Vec::new();
        out.try_reserve_exact(length).map_err(|_| bad())?;
        for sample in 0..(length / parts) {
            for c in 0..channels {
                if sample != 0 {
                    let delta = if wide {
                        symbol(&trees[c * 2], &mut b)? | (symbol(&trees[c * 2 + 1], &mut b)? << 8)
                    } else {
                        symbol(&trees[c], &mut b)?
                    };
                    pred[c] = pred[c].wrapping_add(delta);
                }
                if wide {
                    out.extend_from_slice(&pred[c].to_le_bytes());
                } else {
                    out.push(pred[c] as u8);
                }
            }
        }
        out
    };
    let stride = channels * if wide { 2 } else { 1 };
    if raw.len() % stride != 0 {
        return Err(bad());
    }
    Ok(if wide {
        raw.chunks_exact(2)
            .map(|v| f32::from(i16::from_le_bytes([v[0], v[1]])) / 32768.0)
            .collect()
    } else {
        raw.iter()
            .map(|&v| (f32::from(v) - 128.0) / 128.0)
            .collect()
    })
}
fn put(
    index: &mut [u8],
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    x: usize,
    y: usize,
    v: u8,
) {
    let px = bx * 4 + x;
    let py = by * 4 + y;
    if px < width && py < height {
        index[py * width + px] = v;
    }
}
fn decode_inner(
    data: &[u8],
    collect_audio: bool,
    mut load: impl FnMut(usize, usize) -> R<Vec<u8>>,
    mut emit: impl FnMut(usize, usize, (u32, u32), usize, &[u8]) -> R<()>,
) -> R<Clip> {
    if data.len() < 104 || !matches!(&data[..4], b"SMK2" | b"SMK4") {
        return Err(bad());
    }
    let version4 = &data[..4] == b"SMK4";
    let width = word(data, 4)? as usize;
    let height = word(data, 8)? as usize;
    let count = word(data, 12)? as usize;
    let timing = word(data, 16)? as i32;
    let flags = word(data, 20)?;
    let physical = count
        .checked_add(usize::from(flags & 1 != 0))
        .ok_or_else(bad)?;
    let pixels = width.checked_mul(height).ok_or_else(bad)?;
    let picture_bytes = pixels.checked_mul(3).ok_or_else(bad)?;
    let output = if collect_audio {
        picture_bytes.checked_mul(count).ok_or_else(bad)?
    } else {
        picture_bytes
    };
    if width == 0 || height == 0 || count == 0 || output > isize::MAX as usize {
        return Err(bad());
    }
    let sizes_end = 104usize
        .checked_add(physical.checked_mul(4).ok_or_else(bad)?)
        .ok_or_else(bad)?;
    let types_end = sizes_end.checked_add(physical).ok_or_else(bad)?;
    let types = data.get(sizes_end..types_end).ok_or_else(bad)?;
    let tree_end = types_end
        .checked_add(word(data, 52)? as usize)
        .ok_or_else(bad)?;
    let mut trees_bits = Bits {
        data: data.get(types_end..tree_end).ok_or_else(bad)?,
        pos: 0,
    };
    let mut trees = [
        BigTree::read(&mut trees_bits)?,
        BigTree::read(&mut trees_bits)?,
        BigTree::read(&mut trees_bits)?,
        BigTree::read(&mut trees_bits)?,
    ];
    let mut position = tree_end;
    let mut indexed = Vec::new();
    indexed.try_reserve_exact(pixels).map_err(|_| bad())?;
    indexed.resize(pixels, 0);
    let mut pal = [[0; 3]; 256];
    let mut frames = Vec::new();
    let mut tracks: [Vec<f32>; 7] = std::array::from_fn(|_| Vec::new());
    for frame in 0..physical {
        let length = (word(data, 104 + frame * 4)? & !3) as usize;
        let end = position.checked_add(length).ok_or_else(bad)?;
        let packet_bytes = load(position, length)?;
        if packet_bytes.len() != length {
            return Err(bad());
        }
        let packet = packet_bytes.as_slice();
        position = end;
        let mut at = 0;
        if types[frame] & 1 != 0 {
            let size = usize::from(*packet.first().ok_or_else(bad)?) * 4;
            if size < 4 || size > packet.len() {
                return Err(bad());
            }
            pal = palette(&packet[1..size], &pal)?;
            at = size;
        }
        for track in 0..7 {
            if types[frame] & (2 << track) == 0 {
                continue;
            }
            let size = word(packet, at)? as usize;
            let end = at.checked_add(size).ok_or_else(bad)?;
            if size < 4 || end > packet.len() {
                return Err(bad());
            }
            let config = word(data, 72 + track * 4)?;
            if config & (1 << 30) == 0 || config & 0x00ff_ffff == 0 {
                return Err(bad());
            }
            if collect_audio {
                tracks[track].extend(audio_chunk(&packet[at + 4..end], config)?);
            }
            at = end;
        }
        let bw = width.div_ceil(4);
        let bh = height.div_ceil(4);
        let blocks = bw.checked_mul(bh).ok_or_else(bad)?;
        let mut bits = Bits {
            data: &packet[at..],
            pos: 0,
        };
        for tree in &mut trees {
            tree.reset();
        }
        let mut block = 0;
        while block < blocks {
            let kind = trees[3].get(&mut bits)?;
            let run_index = ((kind >> 2) & 63) as usize;
            let run = if run_index < 59 {
                run_index + 1
            } else {
                128usize << (run_index - 59)
            };
            if run > blocks - block {
                return Err(bad());
            }
            let mode = if kind & 3 == 1 && version4 {
                if bits.take(1)? != 0 {
                    1
                } else if bits.take(1)? != 0 {
                    2
                } else {
                    0
                }
            } else {
                0
            };
            for _ in 0..run {
                let (bx, by) = (block % bw, block / bw);
                match kind & 3 {
                    0 => {
                        let clr = trees[1].get(&mut bits)?;
                        let map = trees[0].get(&mut bits)?;
                        for y in 0..4 {
                            for x in 0..4 {
                                put(
                                    &mut indexed,
                                    width,
                                    height,
                                    bx,
                                    by,
                                    x,
                                    y,
                                    if map & (1 << (y * 4 + x)) != 0 {
                                        (clr >> 8) as u8
                                    } else {
                                        clr as u8
                                    },
                                );
                            }
                        }
                    }
                    1 => match mode {
                        0 => {
                            for y in 0..4 {
                                let right = trees[2].get(&mut bits)?;
                                let left = trees[2].get(&mut bits)?;
                                for x in 0..4 {
                                    put(
                                        &mut indexed,
                                        width,
                                        height,
                                        bx,
                                        by,
                                        x,
                                        y,
                                        if x < 2 {
                                            (left >> (x * 8)) as u8
                                        } else {
                                            (right >> ((x - 2) * 8)) as u8
                                        },
                                    );
                                }
                            }
                        }
                        1 => {
                            for ypair in 0..2 {
                                let pair = trees[2].get(&mut bits)?;
                                for y in ypair * 2..ypair * 2 + 2 {
                                    for x in 0..4 {
                                        put(
                                            &mut indexed,
                                            width,
                                            height,
                                            bx,
                                            by,
                                            x,
                                            y,
                                            if x < 2 { pair as u8 } else { (pair >> 8) as u8 },
                                        );
                                    }
                                }
                            }
                        }
                        _ => {
                            for ypair in 0..2 {
                                let right = trees[2].get(&mut bits)?;
                                let left = trees[2].get(&mut bits)?;
                                for y in ypair * 2..ypair * 2 + 2 {
                                    for x in 0..4 {
                                        put(
                                            &mut indexed,
                                            width,
                                            height,
                                            bx,
                                            by,
                                            x,
                                            y,
                                            if x < 2 {
                                                (left >> (x * 8)) as u8
                                            } else {
                                                (right >> ((x - 2) * 8)) as u8
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    },
                    2 => {}
                    _ => {
                        for y in 0..4 {
                            for x in 0..4 {
                                put(&mut indexed, width, height, bx, by, x, y, (kind >> 8) as u8);
                            }
                        }
                    }
                }
                block += 1;
            }
        }
        if frame < count {
            let mut rgb = Vec::new();
            rgb.try_reserve_exact(pixels * 3).map_err(|_| bad())?;
            for &color in &indexed {
                rgb.extend_from_slice(&pal[color as usize]);
            }
            let fps = frame_rate(timing);
            emit(width, height, fps, frame, &rgb)?;
            if collect_audio {
                frames.try_reserve(1).map_err(|_| bad())?;
                frames.push(rgb);
            }
        }
    }
    let audio = tracks
        .into_iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let f = word(data, 72 + i * 4).ok()?;
            (!s.is_empty()).then(|| {
                Soundtrack::new(f & 0x00ff_ffff, if f & (1 << 28) != 0 { 2 } else { 1 }, s)
            })
        })
        .collect();
    let fps = frame_rate(timing);
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio,
    })
}

fn frame_rate(timing: i32) -> (u32, u32) {
    if timing > 0 {
        (1000, timing as u32)
    } else if timing < 0 {
        (100000, timing.unsigned_abs())
    } else {
        (10, 1)
    }
}

#[cfg(test)]
pub(crate) fn stream_pictures(
    data: &[u8],
    emit: impl FnMut(usize, usize, (u32, u32), usize, &[u8]) -> R<()>,
) -> R<()> {
    decode_inner(
        data,
        false,
        |at, length| {
            let source = data
                .get(at..at.checked_add(length).ok_or_else(bad)?)
                .ok_or_else(bad)?;
            let mut packet = Vec::new();
            packet.try_reserve_exact(length).map_err(|_| bad())?;
            packet.extend_from_slice(source);
            Ok(packet)
        },
        emit,
    )
    .map(|_| ())
}

pub(crate) fn stream_file<Rd: std::io::Read + std::io::Seek>(
    file: &mut Rd,
    file_len: u64,
    mut admit: impl FnMut(usize, usize) -> R<()>,
    mut poll: impl FnMut() -> R<()>,
    mut emit: impl FnMut(usize, usize, (u32, u32), usize, &[u8], usize) -> R<()>,
) -> R<()> {
    use std::io::SeekFrom;
    let mut head = [0u8; 104];
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    file.read_exact(&mut head).map_err(|e| e.to_string())?;
    if !matches!(&head[..4], b"SMK2" | b"SMK4") {
        return Err(bad());
    }
    let count = word(&head, 12)? as usize;
    let physical = count
        .checked_add(usize::from(word(&head, 20)? & 1 != 0))
        .ok_or_else(bad)?;
    let prefix_len = 104usize
        .checked_add(physical.checked_mul(5).ok_or_else(bad)?)
        .and_then(|n| n.checked_add(word(&head, 52).ok()? as usize))
        .ok_or_else(bad)?;
    if prefix_len as u64 > file_len {
        return Err(bad());
    }
    admit(prefix_len, 0)?;
    let mut prefix = Vec::new();
    prefix.try_reserve_exact(prefix_len).map_err(|_| bad())?;
    prefix.resize(prefix_len, 0);
    prefix[..104].copy_from_slice(&head);
    file.read_exact(&mut prefix[104..])
        .map_err(|e| e.to_string())?;
    let max_packet = (0..physical)
        .map(|i| word(&prefix, 104 + i * 4).map(|v| (v & !3) as usize))
        .try_fold(0usize, |max, n| n.map(|n| max.max(n)))?;
    admit(prefix_len, max_packet)?;
    let current = std::cell::Cell::new(0usize);
    decode_inner(
        &prefix,
        false,
        |at, length| {
            poll()?;
            let end = at.checked_add(length).ok_or_else(bad)?;
            if end as u64 > file_len {
                return Err(bad());
            }
            admit(prefix_len, length)?;
            current.set(length);
            let mut packet = Vec::new();
            packet.try_reserve_exact(length).map_err(|_| bad())?;
            packet.resize(length, 0);
            file.seek(SeekFrom::Start(at as u64))
                .map_err(|e| e.to_string())?;
            file.read_exact(&mut packet).map_err(|e| e.to_string())?;
            Ok(packet)
        },
        |w, h, fps, index, rgb| {
            emit(
                w,
                h,
                fps,
                index,
                rgb,
                prefix_len.saturating_mul(64).saturating_add(current.get()),
            )
        },
    )
    .map(|_| ())
}

pub(super) fn decode(data: &[u8]) -> R<Clip> {
    decode_inner(
        data,
        true,
        |at, length| {
            let source = data
                .get(at..at.checked_add(length).ok_or_else(bad)?)
                .ok_or_else(bad)?;
            let mut packet = Vec::new();
            packet.try_reserve_exact(length).map_err(|_| bad())?;
            packet.extend_from_slice(source);
            Ok(packet)
        },
        |_, _, _, _, _| Ok(()),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Writer {
        bytes: Vec<u8>,
        pos: usize,
    }
    impl Writer {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                pos: 0,
            }
        }
        fn bits(&mut self, value: u32, count: usize) {
            for bit in 0..count {
                if self.pos / 8 == self.bytes.len() {
                    self.bytes.push(0);
                }
                self.bytes[self.pos / 8] |= (((value >> bit) & 1) as u8) << (self.pos % 8);
                self.pos += 1;
            }
        }
        fn tree(&mut self, value: u16) {
            self.bits(1, 1);
            self.bits(1, 1);
            self.bits(0, 1);
            self.bits(value as u32 & 255, 8);
            self.bits(0, 1);
            self.bits(1, 1);
            self.bits(0, 1);
            self.bits((value >> 8) as u32, 8);
            self.bits(0, 1);
            for marker in [0xffff, 0xfffe, 0xfffd] {
                self.bits(marker, 16);
            }
            self.bits(0, 1);
            self.bits(0, 1);
            self.bits(0, 1);
        }
    }
    fn file(kind: u16, second_color: u8) -> Vec<u8> {
        let mut trees = Writer::new();
        for value in [0xffff, 0x0100, 0x0201, kind] {
            trees.tree(value);
        }
        let mut d = vec![0; 104];
        d[..4].copy_from_slice(b"SMK2");
        d[4..8].copy_from_slice(&4u32.to_le_bytes());
        d[8..12].copy_from_slice(&4u32.to_le_bytes());
        d[12..16].copy_from_slice(&2u32.to_le_bytes());
        d[16..20].copy_from_slice(&100u32.to_le_bytes());
        d[52..56].copy_from_slice(&(trees.bytes.len() as u32).to_le_bytes());
        let pal_a = [0, 0, 0, 0xff, 0xfe, 0, 0];
        let pal_b = [second_color, 0, 0, 0xff, 0xfe, 0, 0];
        let mut packets = Vec::new();
        for pal in [pal_a, pal_b] {
            let mut p = vec![2];
            p.extend_from_slice(&pal);
            packets.push(p);
        }
        for p in &packets {
            d.extend_from_slice(&(p.len() as u32).to_le_bytes());
        }
        d.extend_from_slice(&[1, 1]);
        d.extend_from_slice(&trees.bytes);
        for p in packets {
            d.extend_from_slice(&p);
        }
        d
    }
    #[test]
    fn palette_and_block_change_pixels() {
        let a = decode(&file(0x0003, 63)).unwrap();
        assert_eq!(a.frames.len(), 2);
        assert_eq!(&a.frames[0][..3], &[0, 0, 0]);
        assert_eq!(&a.frames[1][..3], &[0, 0, 255]);
        assert_eq!(a.frames[1].len(), 48);
    }

    #[test]
    fn streamed_pictures_match_clip_and_rate() {
        let bytes = file(0x0003, 63);
        let clip = decode(&bytes).unwrap();
        let mut count = 0;
        stream_pictures(&bytes, |width, height, fps, index, rgb| {
            assert_eq!(
                (width, height, fps, index),
                (clip.width, clip.height, clip.fps, count)
            );
            assert_eq!(rgb, clip.frames[count]);
            count += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(count, clip.frames.len());
        let mut cursor = std::io::Cursor::new(&bytes);
        let mut streamed = 0;
        stream_file(
            &mut cursor,
            bytes.len() as u64,
            |header, packet| {
                assert!(header <= bytes.len());
                assert!(packet <= bytes.len());
                Ok(())
            },
            || Ok(()),
            |w, h, fps, index, rgb, _| {
                assert_eq!(
                    (w, h, fps, index),
                    (clip.width, clip.height, clip.fps, streamed)
                );
                assert_eq!(rgb, clip.frames[streamed]);
                streamed += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(streamed, count);
    }
    #[test]
    fn invalid_input_refused() {
        assert!(decode(b"SMK2").is_err());
        let mut d = file(0x0003, 63);
        d.truncate(d.len() - 1);
        assert!(decode(&d).is_err());
    }
    #[test]
    fn tree_literal_and_palette_position() {
        let mut w = Writer::new();
        w.tree(0x0103);
        let mut b = Bits {
            data: &w.bytes,
            pos: 0,
        };
        assert_eq!(BigTree::read(&mut b).unwrap().get(&mut b).unwrap(), 0x0103);
        let p = palette(&[63, 0, 0, 0xff, 0xfe, 0, 0], &[[0; 3]; 256]).unwrap();
        assert_eq!(p[0], [0, 0, 255]);
        assert_eq!(p[1], [0, 0, 0]);
    }
    #[test]
    fn pcm_samples_follow_source_bytes() {
        let mono = audio_chunk(&[0, 128, 255], 1 << 30).unwrap();
        assert_eq!(mono, [-1.0, 0.0, 127.0 / 128.0]);
        let stereo = audio_chunk(&[0, 0, 255, 127], (1 << 30) | (1 << 29) | (1 << 28)).unwrap();
        assert_eq!(stereo, [0.0, 32767.0 / 32768.0]);
    }
}
