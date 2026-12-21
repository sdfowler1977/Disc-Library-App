//! Subtitle and chapter/episode boundary processing.
//!
//! Owned, pure-Rust implementations of the subtitle and timing surfaces a disc
//! library needs, with no external binaries and no `unsafe`:
//!
//! * an MPEG program-stream scanner with the five-byte presentation-timestamp
//!   decode/encode used by private-stream subpicture packets;
//! * a DVD subpicture (SPU) packet parser: big/little offset framing, the
//!   display-control command chain, and the two-field interlaced run-length
//!   bitmap decoder for both two-bit and eight-bit colour;
//! * a VobSub index (`.idx`) parser and a raw VobSub packet reader;
//! * a presentation-sequence (`.sup`) parser for the "SP" container;
//! * CEA-608 and CEA-708 closed-caption decoders;
//! * SRT, WebVTT and MP4 `tx3g` subtitle serializers;
//! * a chapter/episode boundary timing verifier (monotonicity, duration
//!   tolerance, multi-episode split detection).
//!
//! The subpicture run-length decoder, the display-control command chain and the
//! interlaced field layout follow the published DVD subpicture format; the
//! caption decoders follow the CEA-608/CEA-708 service data. Two reconstructions
//! are documented where the published layout was ambiguous: the raw VobSub
//! packet timestamp and the `tx3g` style/box records. Both are exercised by
//! round-trip unit tests.

pub type R<T> = Result<T, String>;

use std::path::Path;

/// A timed caption cue in milliseconds with its display text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

// ---------------------------------------------------------------------------
// MPEG program stream: presentation timestamps and PES scanning.
// ---------------------------------------------------------------------------

/// Decode the five-byte MPEG presentation timestamp into a 33-bit 90 kHz count.
///
/// The five bytes carry 33 timestamp bits interleaved with marker bits at the
/// low position of bytes 0, 2 and 4. The leading prefix nibble is ignored.
pub fn decode_pts(b: &[u8]) -> Option<u64> {
    if b.len() < 5 {
        return None;
    }
    Some(
        (((b[0] as u64) >> 1) & 0x07) << 30
            | ((b[1] as u64) << 22)
            | (((b[2] as u64) >> 1) & 0x7F) << 15
            | ((b[3] as u64) << 7)
            | (((b[4] as u64) >> 1) & 0x7F),
    )
}

/// Encode a 33-bit 90 kHz count into the five-byte MPEG presentation timestamp.
///
/// The prefix nibble is written as `0010` (PTS only) and the marker bits are
/// set, matching a standard MPEG program-stream PES header.
pub fn encode_pts(value: u64) -> [u8; 5] {
    let v = value & 0x1_FFFF_FFFF;
    [
        (0x20 | (((v >> 30) & 0x07) << 1) | 0x01) as u8,
        ((v >> 22) & 0xFF) as u8,
        ((((v >> 15) & 0x7F) << 1) | 0x01) as u8,
        ((v >> 7) & 0xFF) as u8,
        (((v & 0x7F) << 1) | 0x01) as u8,
    ]
}

/// Convert a 90 kHz presentation count to milliseconds.
pub fn pts_to_ms(pts: u64) -> u64 {
    pts / 90
}

/// A parsed picture element (PES) packet payload with its optional timestamp.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PesPacket {
    pub stream_id: u8,
    pub pts_ms: Option<u64>,
    pub payload: Vec<u8>,
}

/// True when the stream id carries a subpicture or private-stream-1 payload.
fn is_subpicture_stream(stream_id: u8) -> bool {
    stream_id == 0xBD || (0x20..=0x3F).contains(&stream_id)
}

/// Scan a program stream for subpicture PES packets.
///
/// Locates `00 00 01` start codes whose stream id is private-stream-1 (0xBD) or
/// an MPEG subpicture id (0x20..=0x3F), parses the PES header for the optional
/// presentation timestamp, and returns the payload of each matching packet.
pub fn scan_subpicture_pes(data: &[u8]) -> Vec<PesPacket> {
    let mut out = Vec::new();
    if data.len() < 7 {
        return out;
    }
    let mut i = 0usize;
    while i + 6 < data.len() {
        if data[i] != 0 || data[i + 1] != 0 || data[i + 2] != 1 {
            i += 1;
            continue;
        }
        let stream_id = data[i + 3];
        if !is_subpicture_stream(stream_id) {
            i += 1;
            continue;
        }
        // data[i+4..i+6] is the PES packet length; a zero length means the
        // payload runs to the end of the segment and is unbounded.
        let pes_len = ((data[i + 4] as u16) << 8) | data[i + 5] as u16;
        let marker = data[i + 6];
        if marker >> 6 != 0b10 {
            i += 1;
            continue;
        }
        if i + 9 > data.len() {
            break;
        }
        let pts_dts = (data[i + 7] >> 6) & 0b11;
        let hdr_len = data[i + 8] as usize;
        let mut pts_ms = None;
        if pts_dts == 0b10 || pts_dts == 0b11 {
            if i + 14 > data.len() {
                break;
            }
            pts_ms = decode_pts(&data[i + 9..i + 14]).map(pts_to_ms);
        }
        // The optional extension fields occupy hdr_len bytes starting at i+9.
        let payload_start = (i + 9 + hdr_len).min(data.len());
        // The PES packet length counts the bytes that follow the length field,
        // so the payload ends at i + 6 + pes_len rather than at the payload
        // start plus the length.
        let payload_end = if pes_len > 0 {
            (i + 6 + pes_len as usize).min(data.len())
        } else {
            data.len()
        };
        if payload_end > payload_start {
            out.push(PesPacket {
                stream_id,
                pts_ms,
                payload: data[payload_start..payload_end].to_vec(),
            });
        }
        i = payload_end.max(i + 1);
    }
    out
}

// ---------------------------------------------------------------------------
// A big-endian, most-significant-bit-first bit reader for subpicture RLE.
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    bit_len: usize,
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], bit_len: usize) -> Self {
        Self { data, bit_len, pos: 0 }
    }
    fn bits_read(&self) -> usize {
        self.pos
    }
    fn get_bits1(&mut self) -> u32 {
        if self.pos >= self.bit_len {
            self.pos += 1;
            return 0;
        }
        let byte = self.data[self.pos >> 3];
        let bit = ((byte >> (7 - (self.pos & 7))) & 1) as u32;
        self.pos += 1;
        bit
    }
    fn get_bits(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bits1();
        }
        v
    }
    fn align(&mut self) {
        if self.pos & 7 != 0 {
            self.pos = (self.pos + 7) & !7usize;
            if self.pos > self.bit_len {
                self.pos = self.bit_len;
            }
        }
    }
}

/// Decode one two-bit-colour subpicture run.
///
/// Nibbles are consumed while the accumulated value stays below the growing
/// threshold; the low two bits are the colour index and the value below four is
/// the "fill the rest of the line" code (reported as `i64::MAX`).
fn decode_run_2bit(gb: &mut BitReader) -> (i64, u8) {
    let mut v: u32 = 0;
    let mut t: u32 = 1;
    while v < t && t <= 0x40 {
        v = (v << 4) | gb.get_bits(4);
        t <<= 2;
    }
    let color = (v & 3) as u8;
    if v < 4 {
        (i64::MAX, color)
    } else {
        ((v >> 2) as i64, color)
    }
}

/// Decode one eight-bit-colour subpicture run.
///
/// A run flag, a colour-width selector and the colour are read first; the run
/// length then follows one of three encodings, with a seven-bit zero meaning
/// "fill the rest of the line".
fn decode_run_8bit(gb: &mut BitReader) -> (i64, u8) {
    let has_run = gb.get_bits1();
    let wide = gb.get_bits1();
    let color = gb.get_bits((2 + 6 * wide) as usize) as u8;
    let len = if has_run == 1 {
        if gb.get_bits1() == 1 {
            let l = gb.get_bits(7);
            if l == 0 {
                i64::MAX
            } else {
                l as i64 + 9
            }
        } else {
            gb.get_bits(3) as i64 + 2
        }
    } else {
        1
    };
    (len, color)
}

/// Decode one interlaced subpicture field into a colour-index bitmap.
///
/// Rows are filled left to right; when a row completes the reader byte-aligns
/// and advances to the next field row. `linesize` is the byte stride between
/// field rows in the destination bitmap (two bytes per pixel column for the
/// deinterlaced layout used by the packet parser).
fn decode_rle_field(
    bitmap: &mut [u8],
    linesize: usize,
    base: usize,
    w: usize,
    h: usize,
    used_color: &mut [u8; 256],
    data: &[u8],
    start: usize,
    is_8bit: bool,
) -> R<()> {
    if start >= data.len() {
        return Err("subpicture field offset past end of packet".to_string());
    }
    if w == 0 || h == 0 {
        return Err("empty subpicture field".to_string());
    }
    let bit_len = (data.len() - start) * 8;
    let mut gb = BitReader::new(&data[start..], bit_len);
    let mut x = 0usize;
    let mut y = 0usize;
    let mut d_off = base;
    loop {
        if gb.bits_read() > bit_len {
            return Err("subpicture RLE ran past end of packet".to_string());
        }
        let (len, color) = if is_8bit {
            decode_run_8bit(&mut gb)
        } else {
            decode_run_2bit(&mut gb)
        };
        let run = if len == i64::MAX {
            w - x
        } else {
            if (len as usize) > w - x {
                return Err("subpicture RLE run exceeds row width".to_string());
            }
            len as usize
        };
        for slot in bitmap[d_off + x..d_off + x + run].iter_mut() {
            *slot = color;
        }
        used_color[color as usize] = 1;
        x += run;
        if x >= w {
            y += 1;
            if y >= h {
                break;
            }
            d_off += linesize;
            x = 0;
            gb.align();
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DVD subpicture (SPU) packet parser.
// ---------------------------------------------------------------------------

/// A decoded DVD subpicture unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpuSubPicture {
    pub start_ms: u64,
    pub end_ms: u64,
    pub forced: bool,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Colour-index bitmap, `width * height` bytes, row-major.
    pub bitmap: Vec<u8>,
    pub is_8bit: bool,
    /// Four-entry two-bit colour map (nibble indices) when `!is_8bit`.
    pub colormap: [u8; 4],
}

fn read_offset(data: &[u8], at: usize, size: usize) -> i64 {
    match size {
        4 => {
            if at + 4 > data.len() {
                return -1;
            }
            ((data[at] as i64) << 24)
                | ((data[at + 1] as i64) << 16)
                | ((data[at + 2] as i64) << 8)
                | data[at + 3] as i64
        }
        _ => {
            if at + 2 > data.len() {
                return -1;
            }
            ((data[at] as i64) << 8) | data[at + 1] as i64
        }
    }
}

/// Parse a DVD subpicture packet into its displayed subpictures.
///
/// A packet whose first two bytes are zero uses four-byte offsets (high-density
/// subpictures); otherwise two-byte offsets are used. The display-control chain
/// is walked record by record; each record that carries a display area and pixel
/// offsets yields one deinterlaced subpicture. Timing comes from the record's
/// two-byte date scaled to milliseconds.
pub fn dvd_spu_parse(data: &[u8]) -> R<Vec<SpuSubPicture>> {
    if data.len() < 10 {
        return Err("subpicture packet too short".to_string());
    }
    let big = data[0] == 0 && data[1] == 0;
    let offset_size = if big { 4 } else { 2 };
    let size_at = if big { 2 } else { 0 };
    let _size = read_offset(data, size_at, offset_size);
    let mut cmd_pos = read_offset(data, if big { 6 } else { 2 }, offset_size);
    let limit = data.len() as i64 - 2 - offset_size as i64;
    if cmd_pos < 0 || cmd_pos > limit {
        return Err("subpicture control offset out of range".to_string());
    }

    let mut colormap = [0u8; 4];
    let mut alpha = [0xFFu8; 256];
    let mut out = Vec::new();
    let mut carried_start: u64 = 0;
    let mut carried_end: u64 = 0;

    while cmd_pos > 0 && cmd_pos <= limit {
        let at = cmd_pos as usize;
        let date = ((data[at] as u32) << 8) | data[at + 1] as u32;
        let next = read_offset(data, at + 2, offset_size);
        let mut pos = at + 2 + offset_size;
        let mut start_ms: Option<u64> = None;
        let mut end_ms: Option<u64> = None;
        let mut forced = false;
        let mut is_8bit = false;
        let mut x1: i64 = 0;
        let mut y1: i64 = 0;
        let mut x2: i64 = 0;
        let mut y2: i64 = 0;
        let mut offset1: i64 = -1;
        let mut offset2: i64 = -1;

        while pos < data.len() {
            let cmd = data[pos];
            pos += 1;
            match cmd {
                0x00 => forced = true,
                0x01 => start_ms = Some(((date as u64) << 10) / 90),
                0x02 => end_ms = Some(((date as u64) << 10) / 90),
                0x03 => {
                    if data.len() - pos < 2 {
                        break;
                    }
                    colormap[3] = data[pos] >> 4;
                    colormap[2] = data[pos] & 0x0F;
                    colormap[1] = data[pos + 1] >> 4;
                    colormap[0] = data[pos + 1] & 0x0F;
                    pos += 2;
                }
                0x04 => {
                    if data.len() - pos < 2 {
                        break;
                    }
                    alpha[3] = data[pos] >> 4;
                    alpha[2] = data[pos] & 0x0F;
                    alpha[1] = data[pos + 1] >> 4;
                    alpha[0] = data[pos + 1] & 0x0F;
                    pos += 2;
                }
                0x05 | 0x85 => {
                    if data.len() - pos < 6 {
                        break;
                    }
                    x1 = ((data[pos] as i64) << 4) | ((data[pos + 1] as i64) >> 4);
                    x2 = (((data[pos + 1] as i64) & 0x0F) << 8) | data[pos + 2] as i64;
                    y1 = ((data[pos + 3] as i64) << 4) | ((data[pos + 4] as i64) >> 4);
                    y2 = (((data[pos + 4] as i64) & 0x0F) << 8) | data[pos + 5] as i64;
                    if cmd & 0x80 != 0 {
                        is_8bit = true;
                    }
                    pos += 6;
                }
                0x06 => {
                    if data.len() - pos < 4 {
                        break;
                    }
                    offset1 = ((data[pos] as i64) << 8) | data[pos + 1] as i64;
                    offset2 = ((data[pos + 2] as i64) << 8) | data[pos + 3] as i64;
                    pos += 4;
                }
                0x86 => {
                    if data.len() - pos < 8 {
                        break;
                    }
                    offset1 = ((data[pos] as i64) << 24)
                        | ((data[pos + 1] as i64) << 16)
                        | ((data[pos + 2] as i64) << 8)
                        | data[pos + 3] as i64;
                    offset2 = ((data[pos + 4] as i64) << 24)
                        | ((data[pos + 5] as i64) << 16)
                        | ((data[pos + 6] as i64) << 8)
                        | data[pos + 7] as i64;
                    pos += 8;
                }
                0x83 => {
                    if data.len() - pos < 768 {
                        break;
                    }
                    pos += 768;
                }
                0x84 => {
                    if data.len() - pos < 256 {
                        break;
                    }
                    for (i, slot) in alpha.iter_mut().enumerate().take(256) {
                        *slot = 0xFF - data[pos + i];
                    }
                    pos += 256;
                }
                0xFF => break,
                _ => break,
            }
        }

        let start = start_ms.unwrap_or(carried_start);
        let end = end_ms.unwrap_or(carried_end);
        carried_start = start;
        carried_end = end;

        if offset1 >= 0 && offset2 >= 0 && x2 >= x1 && y2 >= y1 {
            let w = (x2 - x1 + 1) as usize;
            let h = (y2 - y1 + 1) as usize;
            if w > 0 && h > 1 {
                let mut bitmap = vec![0u8; w * h];
                let mut used_color = [0u8; 256];
                decode_rle_field(
                    &mut bitmap,
                    w * 2,
                    0,
                    w,
                    (h + 1) / 2,
                    &mut used_color,
                    data,
                    offset1 as usize,
                    is_8bit,
                )?;
                decode_rle_field(
                    &mut bitmap,
                    w * 2,
                    w,
                    w,
                    h / 2,
                    &mut used_color,
                    data,
                    offset2 as usize,
                    is_8bit,
                )?;
                out.push(SpuSubPicture {
                    start_ms: start,
                    end_ms: end,
                    forced,
                    x: x1.max(0) as u32,
                    y: y1.max(0) as u32,
                    width: w as u32,
                    height: h as u32,
                    bitmap,
                    is_8bit,
                    colormap,
                });
            }
        }

        if next < cmd_pos || next == cmd_pos {
            break;
        }
        cmd_pos = next;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// VobSub index and raw packet readers.
// ---------------------------------------------------------------------------

/// One timestamp/file-position entry from a VobSub index file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdxEntry {
    pub start_ms: u64,
    pub filepos: u64,
}

/// A parsed VobSub index file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdxFile {
    pub entries: Vec<IdxEntry>,
    pub lines: Vec<String>,
}

fn hms_ms(h: u64, m: u64, s: u64, ms: u64) -> u64 {
    ((h * 3600 + m * 60 + s) * 1000) + ms
}

/// Parse a VobSub `.idx` index file.
///
/// Reads `HH:MM:SS:mmm` timestamps followed by a hexadecimal `filepos`, keeping
/// every entry alongside the raw index lines for diagnostics.
pub fn vobsub_idx_parse(text: &str) -> R<IdxFile> {
    let mut file = IdxFile::default();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        file.lines.push(line.to_string());
        let mut tokens = line.split_whitespace();
        let Some(first) = tokens.next() else {
            continue;
        };
        let parts: Vec<&str> = first.split(':').collect();
        if parts.len() != 4 {
            continue;
        }
        let nums: Vec<u64> = parts
            .iter()
            .map(|p| p.trim().trim_end_matches(',').parse::<u64>().unwrap_or(0))
            .collect();
        let rest = tokens.collect::<Vec<_>>().join(" ");
        let rest_lower = rest.to_ascii_lowercase();
        let pos_field = match rest_lower.find("filepos") {
            Some(at) => &rest[at + "filepos".len()..],
            None => &rest[..],
        };
        let filepos = pos_field
            .trim()
            .trim_start_matches(':')
            .trim()
            .trim_start_matches(',')
            .trim()
            .trim_start_matches('=')
            .trim()
            .parse::<u64>()
            .or_else(|_| {
                u64::from_str_radix(
                    pos_field
                        .trim()
                        .trim_start_matches(':')
                        .trim()
                        .trim_start_matches(',')
                        .trim()
                        .trim_start_matches('=')
                        .trim(),
                    16,
                )
            })
            .unwrap_or(0);
        file.entries.push(IdxEntry {
            start_ms: hms_ms(nums[0], nums[1], nums[2], nums[3]),
            filepos,
        });
    }
    Ok(file)
}

/// One raw VobSub packet: a timestamp and its run-length bitmap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSubPacket {
    pub pts_ms: u64,
    pub rle: Vec<u8>,
}

/// Decode a raw VobSub bitmap run-length stream into rows of colour indices.
///
/// Rows are delimited by the fill-the-rest-of-line code, after which the reader
/// byte-aligns. This mirrors the two-bit subpicture run decoder; the raw packet
/// layout itself is a documented reconstruction (see module docs).
pub fn vobsub_rle_decode(rle: &[u8]) -> R<Vec<Vec<u8>>> {
    let mut gb = BitReader::new(rle, rle.len() * 8);
    let mut rows: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut guard = 0usize;
    loop {
        if gb.bits_read() >= gb.bit_len {
            break;
        }
        if guard > rle.len() * 16 + 16 {
            break;
        }
        guard += 1;
        let (len, color) = decode_run_2bit(&mut gb);
        if len == i64::MAX {
            rows.push(std::mem::take(&mut cur));
            gb.align();
        } else {
            for _ in 0..len.min(4096) {
                cur.push(color);
            }
        }
    }
    if !cur.is_empty() {
        rows.push(cur);
    }
    // Trailing padding past the last row decodes to empty rows; drop them so
    // callers see only the rows the stream actually encoded.
    rows.retain(|row| !row.is_empty());
    Ok(rows)
}

/// Parse a raw VobSub `.sub` byte stream into timed packets.
///
/// Each packet is a four-byte timestamp, a two-byte big-endian length, and that
/// many run-length bytes. The timestamp is reconstructed as a 26-bit 90 kHz
/// count from the low 30 bits of the first word (documented reconstruction).
pub fn vobsub_raw_parse(data: &[u8]) -> R<Vec<RawSubPacket>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 6 <= data.len() {
        let pts = (((data[i] as u32) & 0x3F) << 24)
            | ((data[i + 1] as u32) << 16)
            | ((data[i + 2] as u32) << 8)
            | data[i + 3] as u32;
        let size = ((data[i + 4] as usize) << 8) | data[i + 5] as usize;
        i += 6;
        if i + size > data.len() {
            break;
        }
        out.push(RawSubPacket {
            pts_ms: pts_to_ms(pts as u64),
            rle: data[i..i + size].to_vec(),
        });
        i += size;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Presentation-sequence ("SP") subtitle parser.
// ---------------------------------------------------------------------------

/// Parse a presentation-sequence subtitle stream into timed subpictures.
///
/// Each block begins with the two-byte `SP` marker followed by an eight-byte
/// little-endian 90 kHz presentation timestamp, then a subpicture unit whose
/// header is two zero bytes, a four-byte big-endian unit size and a four-byte
/// big-endian control-sequence offset. The control sequence is parsed with the
/// same display-control command set as the DVD subpicture packet.
pub fn sup_parse(data: &[u8]) -> R<Vec<SpuSubPicture>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 10 <= data.len() {
        if data[i] != b'S' || data[i + 1] != b'P' {
            i += 1;
            continue;
        }
        let mut pts = 0u64;
        for k in (0..8).rev() {
            pts = (pts << 8) | data[i + 2 + k] as u64;
        }
        let start_ms = pts_to_ms(pts);
        i += 10;
        // Unit header: two zero bytes, 4-byte BE size, 4-byte BE control offset.
        if i + 10 > data.len() {
            break;
        }
        let unit_size = ((data[i + 2] as u32) << 24)
            | ((data[i + 3] as u32) << 16)
            | ((data[i + 4] as u32) << 8)
            | data[i + 5] as u32;
        let ctrl = ((data[i + 6] as u32) << 24)
            | ((data[i + 7] as u32) << 16)
            | ((data[i + 8] as u32) << 8)
            | data[i + 9] as u32;
        if unit_size < 10 || ctrl < 10 || (ctrl as usize) >= unit_size as usize {
            // Not a well-formed unit; keep scanning.
            continue;
        }
        let unit_end = (i + unit_size as usize).min(data.len());
        let unit = &data[i..unit_end];
        let ctrl_abs = i + ctrl as usize;
        match parse_sup_unit(unit, ctrl_abs - i, start_ms) {
            Ok(mut pics) => out.append(&mut pics),
            Err(_) => {}
        }
        i = unit_end.max(i + 1);
    }
    Ok(out)
}

/// Parse the control sequence and bitmap of a single presentation-sequence unit.
fn parse_sup_unit(unit: &[u8], ctrl: usize, start_ms: u64) -> R<Vec<SpuSubPicture>> {
    let mut out = Vec::new();
    if ctrl >= unit.len() {
        return Err("control offset past unit".to_string());
    }
    let mut pos = ctrl;
    let mut forced = false;
    let mut is_8bit = false;
    let mut x1: i64 = 0;
    let mut y1: i64 = 0;
    let mut x2: i64 = 0;
    let mut y2: i64 = 0;
    let mut offset1: i64 = -1;
    let mut offset2: i64 = -1;
    let mut end_ms = start_ms;
    let mut colormap = [0u8; 4];

    while pos < unit.len() {
        let cmd = unit[pos];
        pos += 1;
        match cmd {
            0x00 => forced = true,
            0x01 => {}
            0x02 => {
                // Stop display: the delay word precedes the command sequence.
                if ctrl >= 2 {
                    let delay = ((unit[ctrl - 2] as u64) << 8) | unit[ctrl - 1] as u64;
                    end_ms = start_ms + (delay << 10) / 90;
                }
                break;
            }
            0x03 => {
                if unit.len() - pos < 2 {
                    break;
                }
                colormap[3] = unit[pos] >> 4;
                colormap[2] = unit[pos] & 0x0F;
                colormap[1] = unit[pos + 1] >> 4;
                colormap[0] = unit[pos + 1] & 0x0F;
                pos += 2;
            }
            0x04 => {
                pos += 2;
            }
            0x05 | 0x85 => {
                if unit.len() - pos < 6 {
                    break;
                }
                x1 = ((unit[pos] as i64) << 4) | ((unit[pos + 1] as i64) >> 4);
                x2 = (((unit[pos + 1] as i64) & 0x0F) << 8) | unit[pos + 2] as i64;
                y1 = ((unit[pos + 3] as i64) << 4) | ((unit[pos + 4] as i64) >> 4);
                y2 = (((unit[pos + 4] as i64) & 0x0F) << 8) | unit[pos + 5] as i64;
                if cmd & 0x80 != 0 {
                    is_8bit = true;
                }
                pos += 6;
            }
            0x06 => {
                if unit.len() - pos < 4 {
                    break;
                }
                offset1 = ((unit[pos] as i64) << 8) | unit[pos + 1] as i64;
                offset2 = ((unit[pos + 2] as i64) << 8) | unit[pos + 3] as i64;
                pos += 4;
            }
            0x86 => {
                if unit.len() - pos < 8 {
                    break;
                }
                offset1 = ((unit[pos] as i64) << 24)
                    | ((unit[pos + 1] as i64) << 16)
                    | ((unit[pos + 2] as i64) << 8)
                    | unit[pos + 3] as i64;
                offset2 = ((unit[pos + 4] as i64) << 24)
                    | ((unit[pos + 5] as i64) << 16)
                    | ((unit[pos + 6] as i64) << 8)
                    | unit[pos + 7] as i64;
                pos += 8;
            }
            0x83 => {
                if unit.len() - pos < 768 {
                    break;
                }
                pos += 768;
            }
            0x84 => {
                if unit.len() - pos < 256 {
                    break;
                }
                pos += 256;
            }
            0xFF => break,
            _ => break,
        }
    }

    if offset1 >= 0 && offset2 >= 0 && x2 >= x1 && y2 >= y1 {
        let w = (x2 - x1 + 1) as usize;
        let h = (y2 - y1 + 1) as usize;
        if w > 0 && h > 1 {
            let mut bitmap = vec![0u8; w * h];
            let mut used_color = [0u8; 256];
            decode_rle_field(&mut bitmap, w * 2, 0, w, (h + 1) / 2, &mut used_color, unit, offset1 as usize, is_8bit)?;
            decode_rle_field(&mut bitmap, w * 2, w, w, h / 2, &mut used_color, unit, offset2 as usize, is_8bit)?;
            out.push(SpuSubPicture {
                start_ms,
                end_ms: end_ms.max(start_ms + 1),
                forced,
                x: x1.max(0) as u32,
                y: y1.max(0) as u32,
                width: w as u32,
                height: h as u32,
                bitmap,
                is_8bit,
                colormap,
            });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// CEA-608 closed-caption decoder.
// ---------------------------------------------------------------------------

/// The CEA-608 caption screen is fifteen rows of thirty-two cells.
const CEA608_ROWS: usize = 15;
const CEA608_WIDTH: usize = 32;

/// PAC row lookup table, indexed by `((c1 << 1) & 14) | ((c2 >> 5) & 1)`.
const CEA608_ROW_DATA: [i32; 16] = [11, -1, 1, 2, 3, 4, 12, 13, 14, 15, 5, 6, 7, 8, 9, 10];

/// Preamble-address attribute table: `{color, font, indent}` for the thirty-two
/// colour/font/indent codes (0x40..0x5F mirrored at 0x60..0x7F).
const CEA608_PAC2_ATTRIBS: [(u8, u8, u8); 32] = [
    (0, 0, 0),
    (0, 2, 0),
    (1, 0, 0),
    (1, 2, 0),
    (2, 0, 0),
    (2, 2, 0),
    (3, 0, 0),
    (3, 2, 0),
    (4, 0, 0),
    (4, 2, 0),
    (5, 0, 0),
    (5, 2, 0),
    (6, 0, 0),
    (6, 2, 0),
    (0, 1, 0),
    (0, 3, 0),
    (0, 0, 0),
    (0, 2, 0),
    (0, 0, 4),
    (0, 2, 4),
    (0, 0, 8),
    (0, 2, 8),
    (0, 0, 12),
    (0, 2, 12),
    (0, 0, 16),
    (0, 2, 16),
    (0, 0, 20),
    (0, 2, 20),
    (0, 0, 24),
    (0, 2, 24),
    (0, 0, 28),
    (0, 2, 28),
];

/// Map a CEA-608 colour index to a human-readable name.
pub fn cea608_color_name(color: u8) -> &'static str {
    match color {
        0 => "white",
        1 => "green",
        2 => "blue",
        3 => "cyan",
        4 => "red",
        5 => "yellow",
        6 => "magenta",
        7 => "user",
        8 => "black",
        9 => "transparent",
        _ => "white",
    }
}

/// One CEA-608 caption screen emitted when the visible buffer changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cea608Cue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub channel: u8,
    /// Non-empty rows, trailing spaces trimmed, in screen order.
    pub rows: Vec<String>,
    /// Colour index of the last painted cell of each emitted row.
    pub colors: Vec<u8>,
}

#[derive(Clone)]
struct Cea608Screen {
    chars: Vec<u8>,
    colors: Vec<u8>,
    row_used: Vec<bool>,
    empty: bool,
}

impl Cea608Screen {
    fn new() -> Self {
        Self {
            chars: vec![b' '; CEA608_ROWS * CEA608_WIDTH],
            colors: vec![0; CEA608_ROWS * CEA608_WIDTH],
            row_used: vec![false; CEA608_ROWS],
            empty: true,
        }
    }
    fn clear(&mut self) {
        for i in 0..self.chars.len() {
            self.chars[i] = b' ';
            self.colors[i] = 0;
        }
        for r in self.row_used.iter_mut() {
            *r = false;
        }
        self.empty = true;
    }
    fn cell(&self, row: usize, col: usize) -> usize {
        row * CEA608_WIDTH + col
    }
}

/// The CEA-608 caption mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cea608Mode {
    PopOn,
    PaintOn,
    RollUp2,
    RollUp3,
    RollUp4,
    Text,
}

/// A stateful CEA-608 decoder for one caption channel.
///
/// Feed it the raw control pairs from one field (parity bits stripped by the
/// caller is optional: the decoder masks `0x7F` itself). Captions are emitted
/// when the visible buffer is replaced or erased; call [`Cea608::flush`] once
/// at end of stream to release the caption that is still on screen.
pub struct Cea608 {
    mode: Cea608Mode,
    visible_buffer: usize,
    channel: u8,
    new_channel: u8,
    my_channel: u8,
    cursor_row: i32,
    cursor_column: i32,
    have_cursor_position: bool,
    rollup_base_row: i32,
    last_c1: i32,
    last_c2: i32,
    current_color: u8,
    rollup_from_popon: bool,
    ts_start_of_current_line: i64,
    current_visible_start_ms: u64,
    buffers: [Cea608Screen; 2],
}

impl Default for Cea608 {
    fn default() -> Self {
        Self::new(1)
    }
}

impl Cea608 {
    /// Create a decoder bound to caption channel `channel` (1 or 2).
    pub fn new(channel: u8) -> Self {
        Self {
            mode: Cea608Mode::PopOn,
            visible_buffer: 1,
            channel: 1,
            new_channel: 1,
            my_channel: channel,
            cursor_row: 0,
            cursor_column: 0,
            have_cursor_position: false,
            rollup_base_row: 14,
            last_c1: 0,
            last_c2: 0,
            current_color: 0,
            rollup_from_popon: false,
            ts_start_of_current_line: -1,
            current_visible_start_ms: 0,
            buffers: [Cea608Screen::new(), Cea608Screen::new()],
        }
    }

    fn writing_buffer(&mut self) -> &mut Cea608Screen {
        // Pop-on writes the non-visible buffer; every other mode writes the
        // visible one directly.
        let idx = match self.mode {
            Cea608Mode::PopOn => if self.visible_buffer == 1 { 1 } else { 0 },
            _ => if self.visible_buffer == 1 { 0 } else { 1 },
        };
        &mut self.buffers[idx]
    }
    fn writing_buffer_idx(&self) -> usize {
        match self.mode {
            Cea608Mode::PopOn => if self.visible_buffer == 1 { 1 } else { 0 },
            _ => if self.visible_buffer == 1 { 0 } else { 1 },
        }
    }
    fn visible_screen(&self) -> &Cea608Screen {
        &self.buffers[if self.visible_buffer == 1 { 0 } else { 1 }]
    }
    fn visible_screen_mut(&mut self) -> &mut Cea608Screen {
        let idx = if self.visible_buffer == 1 { 0 } else { 1 };
        &mut self.buffers[idx]
    }
    fn other_screen_mut(&mut self) -> &mut Cea608Screen {
        let idx = if self.visible_buffer == 1 { 1 } else { 0 };
        &mut self.buffers[idx]
    }

    fn write_char(&mut self, c: u8, now_ms: u64) {
        if self.mode == Cea608Mode::Text {
            return;
        }
        if self.cursor_row < 0
            || self.cursor_row >= CEA608_ROWS as i32
            || self.cursor_column < 0
            || self.cursor_column >= CEA608_WIDTH as i32
        {
            return;
        }
        let row = self.cursor_row as usize;
        let col = self.cursor_column as usize;
        let color = self.current_color;
        let starts_now = self.mode != Cea608Mode::PopOn && !self.rollup_from_popon;
        let idx = self.writing_buffer_idx();
        let buf = &mut self.buffers[idx];
        let at = buf.cell(row, col);
        let was_empty = buf.empty;
        buf.chars[at] = c;
        buf.colors[at] = color;
        buf.row_used[row] = true;
        buf.empty = false;
        if was_empty && starts_now {
            self.current_visible_start_ms = now_ms;
        }
        if self.cursor_column < CEA608_WIDTH as i32 - 1 {
            self.cursor_column += 1;
        }
        if self.ts_start_of_current_line == -1 {
            self.ts_start_of_current_line = now_ms as i64;
        }
    }

    fn delete_to_end_of_row(&mut self) {
        if self.mode == Cea608Mode::Text {
            return;
        }
        if self.cursor_row < 0 || self.cursor_row >= CEA608_ROWS as i32 {
            return;
        }
        let row = self.cursor_row as usize;
        let col0 = self.cursor_column.max(0) as usize;
        let idx = self.writing_buffer_idx();
        let buf = &mut self.buffers[idx];
        for col in col0..CEA608_WIDTH {
            let at = buf.cell(row, col);
            buf.chars[at] = b' ';
            buf.colors[at] = 0;
        }
    }

    fn erase_memory(&mut self, displayed: bool) {
        let buf = if displayed {
            self.visible_screen_mut()
        } else {
            self.other_screen_mut()
        };
        buf.clear();
    }

    fn emit_visible(&mut self, now_ms: u64) -> Option<Cea608Cue> {
        let screen = self.visible_screen();
        if screen.empty {
            return None;
        }
        let mut rows = Vec::new();
        let mut colors = Vec::new();
        for row in 0..CEA608_ROWS {
            let mut text = String::new();
            let mut row_color = 0u8;
            for col in 0..CEA608_WIDTH {
                let at = screen.cell(row, col);
                text.push(screen.chars[at] as char);
                if screen.chars[at] != b' ' {
                    row_color = screen.colors[at];
                }
            }
            let trimmed = text.trim_end().to_string();
            if !trimmed.is_empty() {
                rows.push(trimmed);
                colors.push(row_color);
            }
        }
        if rows.is_empty() {
            return None;
        }
        Some(Cea608Cue {
            start_ms: self.current_visible_start_ms,
            end_ms: now_ms.max(self.current_visible_start_ms + 1),
            channel: self.my_channel,
            rows,
            colors,
        })
    }

    fn keep_lines(&self) -> usize {
        match self.mode {
            Cea608Mode::RollUp2 => 2,
            Cea608Mode::RollUp3 => 3,
            Cea608Mode::RollUp4 => 4,
            Cea608Mode::Text => 7,
            _ => 1,
        }
    }

    fn check_roll_up(&self) -> bool {
        let keep = self.keep_lines();
        let screen = self.visible_screen();
        if screen.row_used[0] {
            return true;
        }
        let mut firstrow = -1i32;
        let mut lastrow = -1i32;
        for i in 0..CEA608_ROWS {
            if screen.row_used[i] {
                if firstrow == -1 {
                    firstrow = i as i32;
                }
                lastrow = i as i32;
            }
        }
        if lastrow == -1 {
            return false;
        }
        if (lastrow - firstrow + 1) >= keep as i32 {
            return true;
        }
        (firstrow - 1) <= self.cursor_row - keep as i32
    }

    fn roll_up(&mut self) {
        let keep = self.keep_lines();
        let cursor_row = self.cursor_row;
        let mut lastrow = -1i32;
        {
            let screen = self.visible_screen_mut();
            for i in 0..CEA608_ROWS {
                if screen.row_used[i] {
                    lastrow = i as i32;
                }
            }
            if lastrow == -1 {
                return;
            }
            let lastrow = lastrow as usize;
            for j in (lastrow + 1 - keep).max(1)..lastrow {
                let from = screen.cell(j + 1, 0);
                let to = screen.cell(j, 0);
                screen.chars.copy_within(from..from + CEA608_WIDTH, to);
                screen.colors.copy_within(from..from + CEA608_WIDTH, to);
                let used = screen.row_used[j + 1];
                screen.row_used[j] = used;
            }
            let clear_top = (1 + cursor_row - keep as i32).max(0) as usize;
            for j in 0..clear_top.min(CEA608_ROWS) {
                for col in 0..CEA608_WIDTH {
                    let at = screen.cell(j, col);
                    screen.chars[at] = b' ';
                    screen.colors[at] = 0;
                }
                screen.row_used[j] = false;
            }
            for col in 0..CEA608_WIDTH {
                let at = screen.cell(lastrow, col);
                screen.chars[at] = b' ';
                screen.colors[at] = 0;
            }
            screen.row_used[lastrow] = false;
            let mut rows_now = 0;
            for i in 0..CEA608_ROWS {
                if screen.row_used[i] {
                    rows_now += 1;
                }
            }
            if rows_now == 0 {
                screen.empty = true;
            }
        }
    }

    fn handle_command(&mut self, c1: u8, c2: u8, now_ms: u64, out: &mut Vec<Cea608Cue>) {
        self.channel = self.new_channel;
        if self.channel != self.my_channel {
            return;
        }
        let c1 = if c1 == 0x15 { 0x14 } else { c1 };
        let is_global = c1 == 0x14 || c1 == 0x1C;
        if is_global {
            match c2 {
                0x21 => {
                    if self.cursor_column > 0 {
                        self.cursor_column -= 1;
                        let row = self.cursor_row.clamp(0, CEA608_ROWS as i32 - 1) as usize;
                        let col = self.cursor_column as usize;
                        let idx = self.writing_buffer_idx();
                        let at = row * CEA608_WIDTH + col;
                        self.buffers[idx].chars[at] = b' ';
                    }
                    return;
                }
                0x20 => {
                    self.mode = Cea608Mode::PopOn;
                    return;
                }
                0x2B => {
                    self.mode = Cea608Mode::Text;
                    return;
                }
                0x22 | 0x23 => return,
                0x24 => {
                    self.delete_to_end_of_row();
                    return;
                }
                0x25 => self.set_rollup(Cea608Mode::RollUp2, now_ms),
                0x26 => self.set_rollup(Cea608Mode::RollUp3, now_ms),
                0x27 => self.set_rollup(Cea608Mode::RollUp4, now_ms),
                0x29 => {
                    self.mode = Cea608Mode::PaintOn;
                    return;
                }
                0x2C => {
                    if let Some(cue) = self.emit_visible(now_ms) {
                        out.push(cue);
                    }
                    self.erase_memory(true);
                    self.current_visible_start_ms = now_ms;
                    return;
                }
                0x2D => {
                    self.carriage_return(now_ms, out);
                    return;
                }
                0x2E => {
                    self.erase_memory(false);
                    return;
                }
                0x2F => {
                    if let Some(cue) = self.emit_visible(now_ms) {
                        out.push(cue);
                    }
                    self.visible_buffer = if self.visible_buffer == 1 { 2 } else { 1 };
                    self.current_visible_start_ms = now_ms;
                    self.cursor_column = 0;
                    self.cursor_row = 0;
                    self.current_color = 0;
                    self.mode = Cea608Mode::PopOn;
                    return;
                }
                _ => {}
            }
        }
        if (c1 == 0x17 || c1 == 0x1F) && (0x21..=0x23).contains(&c2) {
            let off = (c2 - 0x20) as i32;
            self.cursor_column += off;
            if self.cursor_column > CEA608_WIDTH as i32 - 1 {
                self.cursor_column = CEA608_WIDTH as i32 - 1;
            }
        }
    }

    fn set_rollup(&mut self, mode: Cea608Mode, now_ms: u64) {
        if self.mode == Cea608Mode::PopOn || self.mode == Cea608Mode::PaintOn {
            if let Some(cue) = self.emit_visible(now_ms) {
                // The leaving screen is released without advancing the clock.
                let _ = cue;
            }
            self.erase_memory(true);
            self.rollup_from_popon = true;
            self.ts_start_of_current_line = -1;
        }
        self.erase_memory(false);
        if self.mode != Cea608Mode::Text && !self.have_cursor_position {
            self.cursor_row = 14;
            self.cursor_column = 0;
            self.have_cursor_position = true;
        }
        self.mode = mode;
    }

    fn carriage_return(&mut self, now_ms: u64, out: &mut Vec<Cea608Cue>) {
        if self.mode == Cea608Mode::PaintOn {
            return;
        }
        if self.mode == Cea608Mode::PopOn {
            self.cursor_column = 0;
            if self.cursor_row < CEA608_ROWS as i32 {
                self.cursor_row += 1;
            }
            return;
        }
        let changes = self.check_roll_up();
        if changes {
            if self.rollup_from_popon && self.ts_start_of_current_line > 0 {
                self.current_visible_start_ms = self.ts_start_of_current_line as u64;
                self.rollup_from_popon = false;
            }
            if let Some(cue) = self.emit_visible(now_ms) {
                out.push(cue);
            }
        }
        self.roll_up();
        if self.rollup_from_popon && !changes {
            self.ts_start_of_current_line = now_ms as i64;
        } else {
            self.ts_start_of_current_line = -1;
        }
        if changes {
            self.current_visible_start_ms = now_ms;
        }
        self.cursor_column = 0;
    }

    fn check_channel(&self, c1: u8) -> u8 {
        let mut newchan = self.channel;
        if (0x10..=0x17).contains(&c1) {
            newchan = 1;
        } else if (0x18..=0x1E).contains(&c1) {
            newchan = 2;
        }
        newchan
    }

    fn handle_pac(&mut self, c1: u8, mut c2: u8) {
        if self.new_channel > 2 {
            self.new_channel -= 2;
        }
        self.channel = self.new_channel;
        if self.channel != self.my_channel {
            return;
        }
        let idx = (((c1 as i32) << 1) & 14) | (((c2 as i32) >> 5) & 1);
        let row = CEA608_ROW_DATA[idx as usize];
        if (0x40..=0x5F).contains(&c2) {
            c2 -= 0x40;
        } else if (0x60..=0x7F).contains(&c2) {
            c2 -= 0x60;
        } else {
            return;
        }
        let attrib = CEA608_PAC2_ATTRIBS[c2 as usize];
        self.current_color = attrib.0;
        let indent = attrib.2;
        if self.mode != Cea608Mode::Text {
            self.cursor_row = row - 1;
        }
        self.rollup_base_row = row - 1;
        self.cursor_column = indent as i32;
        self.have_cursor_position = true;
        if matches!(
            self.mode,
            Cea608Mode::RollUp2 | Cea608Mode::RollUp3 | Cea608Mode::RollUp4
        ) {
            let buf = self.writing_buffer();
            for j in row.max(0) as usize..CEA608_ROWS {
                if buf.row_used[j] {
                    for col in 0..CEA608_WIDTH {
                        let at = buf.cell(j, col);
                        buf.chars[at] = b' ';
                        buf.colors[at] = 0;
                    }
                    buf.row_used[j] = false;
                }
            }
        }
    }

    fn handle_text_attr(&mut self, c2: u8) {
        self.channel = self.new_channel;
        if self.channel != self.my_channel {
            return;
        }
        let i = (c2 - 0x20) as usize;
        if let Some(attrib) = CEA608_PAC2_ATTRIBS.get(i) {
            self.current_color = attrib.0;
        }
        self.write_char(0x20, 0);
    }

    fn handle_double(&mut self, c2: u8, now_ms: u64) {
        if self.channel != self.my_channel {
            return;
        }
        if (0x30..=0x3F).contains(&c2) {
            let c = c2 + 0x50;
            self.write_char(c, now_ms);
        }
    }

    fn handle_extended(&mut self, hi: u8, lo: u8, now_ms: u64) -> bool {
        if self.new_channel > 2 {
            self.new_channel -= 2;
        }
        self.channel = self.new_channel;
        if self.channel != self.my_channel {
            return false;
        }
        if (0x20..=0x3F).contains(&lo) && (hi == 0x12 || hi == 0x13) {
            let c = if hi == 0x12 { lo + 0x70 } else { lo + 0x90 };
            if self.cursor_column > 0 {
                self.cursor_column -= 1;
            }
            self.write_char(c, now_ms);
        }
        true
    }

    fn handle_single(&mut self, c1: u8, now_ms: u64) {
        if c1 < 0x20 || self.channel != self.my_channel {
            return;
        }
        self.write_char(c1, now_ms);
    }

    fn dis_command(&mut self, hi: u8, lo: u8, now_ms: u64, out: &mut Vec<Cea608Cue>) {
        self.new_channel = self.check_channel(hi);
        let mut hi = hi;
        if (0x18..=0x1F).contains(&hi) {
            hi -= 8;
        }
        match hi {
            0x10 => {
                if (0x40..=0x5F).contains(&lo) {
                    self.handle_pac(hi, lo);
                }
            }
            0x11 => {
                if (0x20..=0x2F).contains(&lo) {
                    self.handle_text_attr(lo);
                }
                if (0x30..=0x3F).contains(&lo) {
                    self.handle_double(lo, now_ms);
                }
                if (0x40..=0x7F).contains(&lo) {
                    self.handle_pac(hi, lo);
                }
            }
            0x12 | 0x13 => {
                if (0x20..=0x3F).contains(&lo) {
                    self.handle_extended(hi, lo, now_ms);
                }
                if (0x40..=0x7F).contains(&lo) {
                    self.handle_pac(hi, lo);
                }
            }
            0x14 | 0x15 => {
                if (0x20..=0x2F).contains(&lo) {
                    self.handle_command(hi, lo, now_ms, out);
                }
                if (0x40..=0x7F).contains(&lo) {
                    self.handle_pac(hi, lo);
                }
            }
            0x16 => {
                if (0x40..=0x7F).contains(&lo) {
                    self.handle_pac(hi, lo);
                }
            }
            0x17 => {
                if (0x21..=0x23).contains(&lo) {
                    self.handle_command(hi, lo, now_ms, out);
                }
                if (0x2E..=0x2F).contains(&lo) {
                    self.handle_text_attr(lo);
                }
                if (0x40..=0x7F).contains(&lo) {
                    self.handle_pac(hi, lo);
                }
            }
            _ => {}
        }
    }

    /// Feed one control pair or character pair; parity bits are masked off.
    ///
    /// `data` holds raw CC data bytes (two bytes per control/character pair).
    /// Returns any caption screens released by this packet.
    pub fn feed(&mut self, data: &[u8], now_ms: u64) -> Vec<Cea608Cue> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i + 1 < data.len() {
            let hi = data[i] & 0x7F;
            let lo = data[i + 1] & 0x7F;
            i += 2;
            if hi == 0 && lo == 0 {
                continue;
            }
            if (0x01..=0x0E).contains(&hi) {
                self.channel = 3;
                continue;
            }
            if hi == 0x0F {
                self.channel = self.new_channel;
                continue;
            }
            if (0x10..=0x1F).contains(&hi) {
                if self.last_c1 == hi as i32 && self.last_c2 == lo as i32 {
                    self.last_c1 = -1;
                    self.last_c2 = -1;
                    continue;
                }
                self.last_c1 = hi as i32;
                self.last_c2 = lo as i32;
                self.dis_command(hi, lo, now_ms, &mut out);
            } else {
                self.last_c1 = -1;
                self.last_c2 = -1;
                if hi >= 0x20 {
                    if self.channel != self.my_channel {
                        continue;
                    }
                    self.handle_single(hi, now_ms);
                    self.handle_single(lo, now_ms);
                    self.last_c1 = 0;
                    self.last_c2 = 0;
                }
            }
        }
        out
    }

    /// Release the caption still on screen (call once at end of stream).
    pub fn flush(&mut self, now_ms: u64) -> Vec<Cea608Cue> {
        let mut out = Vec::new();
        if let Some(cue) = self.emit_visible(now_ms) {
            out.push(cue);
        }
        out
    }
}

/// Decode a stream of CEA-608 control pairs into caption cues.
///
/// Each element of `packets` is one CC data packet paired with the presentation
/// time in milliseconds at which it was received. The decoder is stateful across
/// packets and flushes any remaining caption at the final timestamp.
pub fn cea608_decode_channel(packets: &[(Vec<u8>, u64)], channel: u8) -> Vec<Cea608Cue> {
    let mut dec = Cea608::new(channel);
    let mut out = Vec::new();
    let mut last = 0u64;
    for (data, now_ms) in packets {
        last = *now_ms;
        out.extend(dec.feed(data, *now_ms));
    }
    out.extend(dec.flush(last.saturating_add(1)));
    out
}

// ---------------------------------------------------------------------------
// CEA-708 digital television closed-caption decoder.
// ---------------------------------------------------------------------------

/// CEA-708 geometry limits: eight windows of fifteen rows by sixty-four columns
/// composited onto a seventy-five row by two hundred ten column screen grid.
const CEA708_MAX_WINDOWS: usize = 8;
const CEA708_MAX_ROWS: usize = 15;
const CEA708_MAX_COLUMNS: usize = 64;
const CEA708_SCREENGRID_ROWS: usize = 75;
const CEA708_SCREENGRID_COLUMNS: usize = 210;

/// Musical note symbol that replaces the ASCII delete code in the G0 set.
const CEA708_MUSICAL_NOTE: u16 = 9836;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cea708PrintDir {
    LeftRight,
    RightLeft,
    TopBottom,
    BottomTop,
}

#[derive(Clone)]
struct Cea708Window {
    defined: bool,
    visible: bool,
    priority: u8,
    row_count: usize,
    col_count: usize,
    pen_row: usize,
    pen_column: usize,
    print_dir: Cea708PrintDir,
    /// Text justification within the window: 0 left, 1 right, 2 centre, 3 full.
    justify: u8,
    /// Row/column symbol grid, `CEA708_MAX_ROWS * CEA708_MAX_COLUMNS` entries.
    cells: Vec<u16>,
    /// Per-cell initialised flag matching `cells`.
    init: Vec<bool>,
}

impl Cea708Window {
    fn new() -> Self {
        Self {
            defined: false,
            visible: false,
            priority: 0,
            row_count: 0,
            col_count: 0,
            pen_row: 0,
            pen_column: 0,
            print_dir: Cea708PrintDir::LeftRight,
            justify: 0,
            cells: vec![0; CEA708_MAX_ROWS * CEA708_MAX_COLUMNS],
            init: vec![false; CEA708_MAX_ROWS * CEA708_MAX_COLUMNS],
        }
    }
    fn clear_text(&mut self) {
        for i in 0..self.cells.len() {
            self.cells[i] = 0;
            self.init[i] = false;
        }
        self.pen_row = 0;
        self.pen_column = 0;
    }
    fn cell(&self, row: usize, col: usize) -> usize {
        row * CEA708_MAX_COLUMNS + col
    }
    fn clear_row(&mut self, row: usize) {
        for col in 0..CEA708_MAX_COLUMNS {
            let at = self.cell(row, col);
            self.cells[at] = 0;
            self.init[at] = false;
        }
    }
}

/// Spread the words of `text` across `width` columns by widening the gaps
/// between words; a line of one word or an already full line is unchanged.
fn justify_full(text: &str, width: usize) -> String {
    let words: Vec<&str> = text.split(' ').filter(|w| !w.is_empty()).collect();
    if words.len() < 2 {
        return text.to_string();
    }
    let total: usize = words.iter().map(|w| w.chars().count()).sum();
    let extra = width.saturating_sub(total);
    if extra == 0 {
        return text.to_string();
    }
    let gaps = words.len() - 1;
    let base = extra / gaps;
    let rem = extra % gaps;
    let mut out = String::new();
    for (i, word) in words.iter().enumerate() {
        if i > 0 {
            out.push_str(&" ".repeat(base + usize::from(i <= rem)));
        }
        out.push_str(word);
    }
    out
}

/// One CEA-708 caption screen emitted when the visible composition changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cea708Cue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub service: u8,
    pub text: String,
    /// The pen colour in effect when the cue was released, `0xRRGGBB`.
    pub color: u32,
}

/// A stateful CEA-708 decoder.
///
/// Feed it CEA-708 service-block payloads (one or more service blocks, the
/// leading sequence byte already stripped). Windows, pens and the four character
/// sets are tracked; the composition of visible windows is emitted whenever it
/// changes, and [`Cea708::flush`] releases the final composition.
pub struct Cea708 {
    windows: Vec<Cea708Window>,
    current_window: i32,
    pen_color: u32,
    prev_text: String,
    prev_start_ms: u64,
    started: bool,
}

impl Default for Cea708 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea708 {
    /// Create an empty decoder with eight undefined windows.
    pub fn new() -> Self {
        Self {
            windows: (0..CEA708_MAX_WINDOWS).map(|_| Cea708Window::new()).collect(),
            current_window: -1,
            pen_color: 0x3F,
            prev_text: String::new(),
            prev_start_ms: 0,
            started: false,
        }
    }

    fn write_symbol(&mut self, sym: u16) {
        let cw = self.current_window;
        if cw < 0 {
            return;
        }
        let win = &mut self.windows[cw as usize];
        if !win.defined {
            return;
        }
        if win.pen_row >= win.row_count.max(1) || win.pen_column >= win.col_count.max(1) {
            return;
        }
        let at = win.cell(win.pen_row, win.pen_column);
        win.cells[at] = sym;
        win.init[at] = true;
        match win.print_dir {
            Cea708PrintDir::LeftRight => {
                if win.pen_column + 1 < win.col_count {
                    win.pen_column += 1;
                }
            }
            Cea708PrintDir::RightLeft => {
                if win.pen_column > 0 {
                    win.pen_column -= 1;
                }
            }
            Cea708PrintDir::TopBottom => {
                if win.pen_row + 1 < win.row_count {
                    win.pen_row += 1;
                }
            }
            Cea708PrintDir::BottomTop => {
                if win.pen_row > 0 {
                    win.pen_row -= 1;
                }
            }
        }
    }

    fn handle_c0(&mut self, data: &[u8]) -> usize {
        let c0 = data[0];
        match c0 {
            0x00 | 0x05 => 1, // NUL / ENQ: no action
            0x08 => {
                // Backspace: move the pen against the print direction.
                if self.current_window >= 0 {
                    let win = &mut self.windows[self.current_window as usize];
                    match win.print_dir {
                        Cea708PrintDir::LeftRight => {
                            if win.pen_column > 0 {
                                win.pen_column -= 1;
                            }
                        }
                        Cea708PrintDir::RightLeft => {
                            if win.pen_column + 1 < win.col_count {
                                win.pen_column += 1;
                            }
                        }
                        Cea708PrintDir::TopBottom => {
                            if win.pen_row > 0 {
                                win.pen_row -= 1;
                            }
                        }
                        Cea708PrintDir::BottomTop => {
                            if win.pen_row + 1 < win.row_count {
                                win.pen_row += 1;
                            }
                        }
                    }
                }
                1
            }
            0x0C => {
                // Form feed: park the pen at the window origin.
                if self.current_window >= 0 {
                    let win = &mut self.windows[self.current_window as usize];
                    win.pen_row = 0;
                    win.pen_column = 0;
                }
                1
            }
            0x0D => {
                // Carriage return: advance per print direction, roll up if full.
                if self.current_window >= 0 {
                    let cw = self.current_window as usize;
                    let rollup = {
                        let win = &mut self.windows[cw];
                        match win.print_dir {
                            Cea708PrintDir::LeftRight => {
                                win.pen_column = 0;
                                if win.pen_row + 1 < win.row_count {
                                    win.pen_row += 1;
                                    false
                                } else {
                                    true
                                }
                            }
                            Cea708PrintDir::RightLeft => {
                                win.pen_column = win.col_count;
                                if win.pen_row + 1 < win.row_count {
                                    win.pen_row += 1;
                                    false
                                } else {
                                    true
                                }
                            }
                            Cea708PrintDir::TopBottom => {
                                win.pen_row = 0;
                                if win.pen_column + 1 < win.col_count {
                                    win.pen_column += 1;
                                    false
                                } else {
                                    true
                                }
                            }
                            Cea708PrintDir::BottomTop => {
                                win.pen_row = win.row_count;
                                if win.pen_column + 1 < win.col_count {
                                    win.pen_column += 1;
                                    false
                                } else {
                                    true
                                }
                            }
                        }
                    };
                    if rollup {
                        self.window_rollup(cw);
                    }
                }
                1
            }
            0x0E => {
                // Hide carriage return: column zero and clear the current row.
                if self.current_window >= 0 {
                    let cw = self.current_window as usize;
                    let row = {
                        let win = &mut self.windows[cw];
                        win.pen_column = 0;
                        win.pen_row
                    };
                    self.windows[cw].clear_row(row);
                }
                1
            }
            0x18 => {
                // PE16: a sixteen-bit symbol follows.
                if data.len() >= 3 {
                    let sym = if data[1] != 0 {
                        ((data[1] as u16) << 8) | data[2] as u16
                    } else {
                        data[2] as u16
                    };
                    self.write_symbol(sym);
                }
                3
            }
            c if (0x10..=0x17).contains(&c) => 2,
            _ => 1,
        }
    }

    fn window_rollup(&mut self, cw: usize) {
        let win = &mut self.windows[cw];
        let keep = win.row_count;
        if keep == 0 {
            return;
        }
        for row in 0..keep - 1 {
            let from = row + 1;
            for col in 0..CEA708_MAX_COLUMNS {
                let src = win.cell(from, col);
                let dst = win.cell(row, col);
                win.cells[dst] = win.cells[src];
                win.init[dst] = win.init[src];
            }
        }
        win.clear_row(keep - 1);
    }

    fn handle_c1(&mut self, data: &[u8]) -> usize {
        let cmd = data[0];
        // Length table for the C1 command set, indexed by `cmd - 0x80`.
        const C1_LEN: [usize; 32] = [
            1, 1, 1, 1, 1, 1, 1, 1, // CW0..CW7
            2, 2, 2, 2, 2, 2, 1, 1, // CLW DSW HDW TGW DLW DLY DLC RST
            3, 4, 3, 1, 1, 1, 1, 5, // SPA SPC SPL RSV93..96 SWA
            7, 7, 7, 7, 7, 7, 7, 7, // DF0..DF7
        ];
        let idx = (cmd - 0x80) as usize;
        let len = C1_LEN.get(idx).copied().unwrap_or(1);
        if len > data.len() {
            return data.len();
        }
        match cmd {
            0x80..=0x87 => {
                let id = (cmd - 0x80) as usize;
                if self.windows[id].defined {
                    self.current_window = id as i32;
                }
            }
            0x88 => {
                // Clear windows.
                let bitmap = data[1];
                for i in 0..CEA708_MAX_WINDOWS {
                    if bitmap & (1 << i) != 0 && self.windows[i].defined {
                        self.windows[i].clear_text();
                    }
                }
            }
            0x89 => {
                let bitmap = data[1];
                for i in 0..CEA708_MAX_WINDOWS {
                    if bitmap & (1 << i) != 0 && self.windows[i].defined {
                        self.windows[i].visible = true;
                    }
                }
            }
            0x8A => {
                let bitmap = data[1];
                for i in 0..CEA708_MAX_WINDOWS {
                    if bitmap & (1 << i) != 0 && self.windows[i].defined {
                        self.windows[i].visible = false;
                    }
                }
            }
            0x8B => {
                let bitmap = data[1];
                for i in 0..CEA708_MAX_WINDOWS {
                    if bitmap & (1 << i) != 0 && self.windows[i].defined {
                        self.windows[i].visible = !self.windows[i].visible;
                    }
                }
            }
            0x8C => {
                let bitmap = data[1];
                for i in 0..CEA708_MAX_WINDOWS {
                    if bitmap & (1 << i) != 0 {
                        self.windows[i] = Cea708Window::new();
                        if self.current_window == i as i32 {
                            self.current_window = -1;
                        }
                    }
                }
            }
            0x8D => {
                // Delay: recorded, the caller drives timing.
            }
            0x8E => {
                // Delay cancel: no pending delay tracked.
            }
            0x8F => {
                // Reset: forget every window and the current selection.
                for win in self.windows.iter_mut() {
                    *win = Cea708Window::new();
                }
                self.current_window = -1;
            }
            0x90 => {
                // Set pen attributes: size, offset, text and font tags, edge,
                // underline and italic. The composition is text only and keeps
                // no per-cell attributes, so the command is consumed as-is.
            }
            0x91 => {
                // Set pen colour: foreground/background RGB.
                if data.len() >= 4 {
                    self.pen_color = ((data[1] as u32) << 16)
                        | ((data[2] as u32) << 8)
                        | data[3] as u32;
                }
            }
            0x92 => {
                // Set pen location within the current window.
                if data.len() >= 3 && self.current_window >= 0 {
                    let cw = self.current_window as usize;
                    let win = &mut self.windows[cw];
                    win.pen_row = (data[1] as usize).min(win.row_count.saturating_sub(1));
                    win.pen_column = (data[2] as usize).min(win.col_count.saturating_sub(1));
                }
            }
            0x97 => {
                // Set window attributes on the current window. The third
                // argument byte carries justification in bits 0-1, scroll
                // direction in bits 2-3, print direction in bits 4-5 and word
                // wrap in bit 6.
                if data.len() >= 5 && self.current_window >= 0 {
                    let cw = self.current_window as usize;
                    let justify = data[3] & 0x03;
                    let print_dir = (data[3] >> 4) & 0x03;
                    let win = &mut self.windows[cw];
                    win.justify = justify;
                    win.print_dir = match print_dir {
                        1 => Cea708PrintDir::RightLeft,
                        2 => Cea708PrintDir::TopBottom,
                        3 => Cea708PrintDir::BottomTop,
                        _ => Cea708PrintDir::LeftRight,
                    };
                }
            }
            0x98..=0x9F => {
                // Define window n.
                let id = (cmd - 0x98) as usize;
                if data.len() >= 7 {
                    self.define_window(id, &data[1..7]);
                }
            }
            _ => {}
        }
        len
    }

    fn define_window(&mut self, id: usize, d: &[u8]) {
        let d1 = d[0];
        let d2 = d[1];
        let d3 = d[2];
        let d4 = d[3];
        let d5 = d[4];
        let d6 = d[5];
        let priority = d1 & 0x7;
        let visible = (d1 >> 5) & 0x1 != 0;
        // Anchor position and lock flags are part of the window definition but
        // this decoder composites visible windows in order rather than by screen
        // position, so they are recorded for fidelity without driving layout.
        let _anchor_v = d2 & 0x7F;
        let _rel_pos = d2 >> 7;
        let _anchor_h = d3;
        let row_count = (((d4 & 0xF) + 1) as usize).min(CEA708_MAX_ROWS);
        let _anchor_pt = d4 >> 4;
        let col_count = (((d5 & 0x3F) + 1) as usize).min(CEA708_MAX_COLUMNS);
        debug_assert!(row_count <= CEA708_SCREENGRID_ROWS);
        debug_assert!(col_count <= CEA708_SCREENGRID_COLUMNS);
        let win_style = (d6 >> 3) & 0x7;
        let _ = (&_anchor_v, &_anchor_h, &_rel_pos, &_anchor_pt, priority);
        let win = &mut self.windows[id];
        let redefined = win.defined;
        win.defined = true;
        win.priority = priority;
        win.visible = visible;
        win.row_count = row_count;
        win.col_count = col_count;
        if !redefined || win_style != 0 {
            win.print_dir = match win_style {
                2 => Cea708PrintDir::TopBottom,
                3 => Cea708PrintDir::BottomTop,
                _ => Cea708PrintDir::LeftRight,
            };
            // Predefined styles 3 and 6 are the centred caption styles; every
            // other style left-justifies.
            win.justify = if win_style == 3 || win_style == 6 { 2 } else { 0 };
        }
        if !redefined {
            win.clear_text();
        }
        self.current_window = id as i32;
    }

    fn handle_extended(&mut self, data: &[u8]) -> usize {
        if data.is_empty() {
            return 0;
        }
        let code = data[0];
        if code <= 0x1F {
            // C2 extended control codes: consume per spec length bands.
            if code <= 0x07 {
                1
            } else if code <= 0x0F {
                2
            } else if code <= 0x17 {
                3
            } else {
                4
            }
        } else if code <= 0x7F {
            // G2 extended miscellaneous characters.
            let sym = if (0x20..=0x3F).contains(&code) {
                (code - 0x20) as u16
            } else if (0x60..=0x7F).contains(&code) {
                (code + 0x20) as u16
            } else {
                0x20
            };
            self.write_symbol(sym);
            1
        } else if code <= 0x9F {
            // C3 extended control codes.
            if code <= 0x87 {
                5
            } else if code <= 0x8F {
                6
            } else {
                1
            }
        } else {
            // G3: the closed-caption sign, everything else reserved.
            let sym = if code == 0xA0 { 0x06 } else { 0x20 };
            self.write_symbol(sym);
            1
        }
    }

    fn process_service_block(&mut self, data: &[u8]) {
        let mut i = 0usize;
        while i < data.len() {
            let b = data[i];
            if b == 0x10 {
                // EXT1: the next byte selects an extended set or control.
                if i + 1 >= data.len() {
                    i += 1;
                } else {
                    let used = self.handle_extended(&data[i + 1..]);
                    i += used + 1;
                }
            } else if b <= 0x1F {
                let used = self.handle_c0(&data[i..]);
                i += used.max(1);
            } else if b <= 0x7F {
                // G0: ASCII, with the delete code replaced by a musical note.
                let sym = if b == 0x7F {
                    CEA708_MUSICAL_NOTE
                } else {
                    b as u16
                };
                self.write_symbol(sym);
                i += 1;
            } else if b <= 0x9F {
                let used = self.handle_c1(&data[i..]);
                i += used.max(1);
            } else {
                // G1: ISO 8859-1 maps straight through to Unicode.
                self.write_symbol(b as u16);
                i += 1;
            }
        }
    }

    fn render_visible(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        for win in self.windows.iter() {
            if !win.defined || !win.visible {
                continue;
            }
            for row in 0..win.row_count.min(CEA708_MAX_ROWS) {
                let mut text = String::new();
                for col in 0..win.col_count.min(CEA708_MAX_COLUMNS) {
                    let at = win.cell(row, col);
                    if !win.init[at] {
                        continue;
                    }
                    let sym = win.cells[at];
                    if sym == 0 {
                        continue;
                    }
                    if let Some(c) = char::from_u32(sym as u32) {
                        if !c.is_control() || c == ' ' {
                            text.push(c);
                        }
                    }
                }
                let trimmed = text.trim_end().to_string();
                if !trimmed.is_empty() {
                    let width = win.col_count.min(CEA708_MAX_COLUMNS);
                    let line = match win.justify {
                        1 => format!("{:>width$}", trimmed, width = width),
                        2 => {
                            let pad = width.saturating_sub(trimmed.chars().count());
                            format!("{}{}", " ".repeat(pad / 2), trimmed)
                        }
                        3 => justify_full(&trimmed, width),
                        _ => trimmed,
                    };
                    lines.push(line);
                }
            }
        }
        lines.join("\n")
    }

    fn commit(&mut self, now_ms: u64, service: u8, out: &mut Vec<Cea708Cue>) {
        let cur = self.render_visible();
        if cur == self.prev_text {
            return;
        }
        if self.started && !self.prev_text.is_empty() {
            out.push(Cea708Cue {
                start_ms: self.prev_start_ms,
                end_ms: now_ms.max(self.prev_start_ms + 1),
                service,
                text: self.prev_text.clone(),
                color: self.pen_color,
            });
        }
        self.prev_text = cur;
        self.prev_start_ms = now_ms;
        self.started = true;
    }

    /// Feed one CEA-708 packet payload (service blocks, sequence byte stripped).
    ///
    /// Returns any caption composition released by this packet.
    pub fn feed(&mut self, data: &[u8], now_ms: u64, service: u8) -> Vec<Cea708Cue> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let header = data[pos];
            let mut svc = (header & 0xE0) >> 5;
            let len = (header & 0x1F) as usize;
            pos += 1;
            if svc == 7 {
                if pos >= data.len() {
                    break;
                }
                svc = data[pos] & 0x3F;
                pos += 1;
            }
            if svc == 0 && len != 0 {
                // Terminator: the rest of the packet belongs to no service.
                break;
            }
            let end = (pos + len).min(data.len());
            if len != 0 && svc > 0 {
                self.process_service_block(&data[pos..end]);
            }
            pos = end;
        }
        self.commit(now_ms, service, &mut out);
        out
    }

    /// Release the composition still on screen (call once at end of stream).
    pub fn flush(&mut self, now_ms: u64, service: u8) -> Vec<Cea708Cue> {
        let mut out = Vec::new();
        if self.started && !self.prev_text.is_empty() {
            out.push(Cea708Cue {
                start_ms: self.prev_start_ms,
                end_ms: now_ms.max(self.prev_start_ms + 1),
                service,
                text: self.prev_text.clone(),
                color: self.pen_color,
            });
        }
        out
    }
}

/// Decode a stream of CEA-708 service-block packets into caption cues.
///
/// Each element pairs one packet payload (service blocks, sequence byte
/// stripped) with its receive time and the service number it carries.
pub fn cea708_decode(packets: &[(Vec<u8>, u64, u8)]) -> Vec<Cea708Cue> {
    let mut dec = Cea708::new();
    let mut out = Vec::new();
    let mut last = 0u64;
    for (data, now_ms, service) in packets {
        last = *now_ms;
        out.extend(dec.feed(data, *now_ms, *service));
    }
    out.extend(dec.flush(last.saturating_add(1), packets.last().map(|p| p.2).unwrap_or(1)));
    out
}

// ---------------------------------------------------------------------------
// SRT and WebVTT subtitle serializers.
// ---------------------------------------------------------------------------

/// Format a millisecond count as an SRT timestamp `HH:MM:SS,mmm`.
pub fn format_srt_ms(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let milli = ms % 1_000;
    format!("{h:02}:{m:02}:{s:02},{milli:03}")
}

/// Format a millisecond count as a WebVTT timestamp `HH:MM:SS.mmm`.
pub fn format_vtt_ms(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let milli = ms % 1_000;
    format!("{h:02}:{m:02}:{s:02}.{milli:03}")
}

/// Render cues as an SRT document: an index, a timestamp pair and the text.
pub fn srt_render(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (i, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_srt_ms(cue.start_ms),
            format_srt_ms(cue.end_ms),
            cue.text
        ));
    }
    out
}

/// Render cues as a WebVTT document: the `WEBVTT` header, then cue blocks.
pub fn vtt_render(cues: &[Cue]) -> String {
    let mut out = String::new();
    out.push_str("WEBVTT\n\n");
    for (i, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_vtt_ms(cue.start_ms),
            format_vtt_ms(cue.end_ms),
            cue.text
        ));
    }
    out
}

/// Parse one timestamp field (`HH:MM:SS`, optionally with a millisecond part
/// separated by `:`, `,` or `.`) into milliseconds.
fn parse_timestamp_field(field: &str) -> Option<u64> {
    let parts: Vec<&str> = field
        .split([':', ',', '.'])
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() < 3 || parts.len() > 4 {
        return None;
    }
    let nums: Vec<u64> = parts
        .iter()
        .map(|p| p.parse::<u64>().ok())
        .collect::<Option<Vec<_>>>()?;
    let (h, m, s, milli) = if nums.len() == 4 {
        (nums[0], nums[1], nums[2], nums[3].min(999))
    } else {
        (nums[0], nums[1], nums[2], 0)
    };
    Some(hms_ms(h, m, s, milli))
}

/// Split a `start --> end` line into its two millisecond counts; WebVTT cue
/// settings after the end timestamp are ignored.
fn split_timestamp_line(line: &str) -> Option<(u64, u64)> {
    let (lhs, rhs) = line.split_once("-->")?;
    let start = parse_timestamp_field(lhs.trim())?;
    let end = parse_timestamp_field(rhs.split_whitespace().next()?)?;
    Some((start, end))
}

/// Parse one SRT or WebVTT block into a cue. Blocks without a timestamp line
/// (the WebVTT header, note and style blocks) yield `None`.
fn take_subtitle_block(block: &[String]) -> Option<Cue> {
    let mut start = None;
    let mut end = None;
    let mut text_at = 0usize;
    for (i, line) in block.iter().enumerate() {
        if let Some((a, b)) = split_timestamp_line(line) {
            start = Some(a);
            end = Some(b);
            text_at = i + 1;
            break;
        }
    }
    let (Some(start), Some(end)) = (start, end) else {
        return None;
    };
    let text = block[text_at..].join("\n");
    Some(Cue {
        start_ms: start,
        end_ms: end,
        text,
    })
}

/// Parse an SRT or WebVTT document into cues.
///
/// Blocks are separated by blank lines; index lines, WebVTT cue identifiers,
/// note blocks and cue settings are ignored. Multi-line cue text is preserved
/// as long as it contains no blank line.
pub fn parse_subtitle_text(text: &str) -> R<Vec<Cue>> {
    let mut cues = Vec::new();
    let mut block: Vec<String> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            if let Some(cue) = take_subtitle_block(&block) {
                cues.push(cue);
            }
            block.clear();
        } else {
            block.push(line.to_string());
        }
    }
    if let Some(cue) = take_subtitle_block(&block) {
        cues.push(cue);
    }
    Ok(cues)
}

/// Parse an SRT document into cues.
pub fn srt_parse(text: &str) -> R<Vec<Cue>> {
    parse_subtitle_text(text)
}

/// Parse a WebVTT document into cues.
pub fn vtt_parse(text: &str) -> R<Vec<Cue>> {
    parse_subtitle_text(text)
}

// ---------------------------------------------------------------------------
// MP4 tx3g subtitle serializer.
// ---------------------------------------------------------------------------

/// The style record of a `tx3g` text sample.
///
/// Documented reconstruction: the field set and sizes mirror the published
/// style record (style flags, text colour, font size) of the MP4 text format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tx3gStyleRecord {
    /// Bit 0 bold, bit 1 italic, bit 2 underline.
    pub style_flags: u32,
    /// Foreground colour, `0x00RRGGBB`.
    pub text_color: u32,
    /// Font size in points.
    pub font_size: u32,
}

/// The display-box record of a `tx3g` text sample.
///
/// Documented reconstruction mirroring the published box record (top, left,
/// bottom and right edges); all-zero means the default display box.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tx3gBoxRecord {
    pub top: u16,
    pub left: u16,
    pub bottom: u16,
    pub right: u16,
}

/// One styled text run of a `tx3g` sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tx3gRun {
    pub style: Tx3gStyleRecord,
    pub box_record: Tx3gBoxRecord,
    pub text: String,
}

impl Tx3gRun {
    /// Serialize one run: style record, box record, then the length-prefixed
    /// UTF-8 text.
    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.style.style_flags.to_be_bytes());
        out.extend_from_slice(&self.style.text_color.to_be_bytes());
        out.extend_from_slice(&self.style.font_size.to_be_bytes());
        out.extend_from_slice(&self.box_record.top.to_be_bytes());
        out.extend_from_slice(&self.box_record.left.to_be_bytes());
        out.extend_from_slice(&self.box_record.bottom.to_be_bytes());
        out.extend_from_slice(&self.box_record.right.to_be_bytes());
        out.extend_from_slice(&(self.text.len() as u16).to_be_bytes());
        out.extend_from_slice(self.text.as_bytes());
    }

    /// Parse one run from the front of `data`; returns the run and the number
    /// of bytes consumed.
    pub fn read(data: &[u8]) -> R<(Tx3gRun, usize)> {
        if data.len() < 22 {
            return Err("tx3g run truncated".to_string());
        }
        let style = Tx3gStyleRecord {
            style_flags: u32::from_be_bytes([data[0], data[1], data[2], data[3]]),
            text_color: u32::from_be_bytes([data[4], data[5], data[6], data[7]]),
            font_size: u32::from_be_bytes([data[8], data[9], data[10], data[11]]),
        };
        let box_record = Tx3gBoxRecord {
            top: u16::from_be_bytes([data[12], data[13]]),
            left: u16::from_be_bytes([data[14], data[15]]),
            bottom: u16::from_be_bytes([data[16], data[17]]),
            right: u16::from_be_bytes([data[18], data[19]]),
        };
        let len = ((data[20] as usize) << 8) | data[21] as usize;
        if data.len() < 22 + len {
            return Err("tx3g run text truncated".to_string());
        }
        let text = String::from_utf8(data[22..22 + len].to_vec())
            .map_err(|e| format!("tx3g run text is not UTF-8: {e}"))?;
        Ok((
            Tx3gRun {
                style,
                box_record,
                text,
            },
            22 + len,
        ))
    }
}

/// Serialize a `tx3g` sample: the styled runs back to back.
pub fn tx3g_render(runs: &[Tx3gRun]) -> Vec<u8> {
    let mut out = Vec::new();
    for run in runs {
        run.write(&mut out);
    }
    out
}

/// Parse a `tx3g` sample back into its styled runs.
pub fn tx3g_parse(sample: &[u8]) -> R<Vec<Tx3gRun>> {
    let mut runs = Vec::new();
    let mut pos = 0usize;
    while pos < sample.len() {
        let (run, used) = Tx3gRun::read(&sample[pos..])?;
        runs.push(run);
        pos += used;
    }
    Ok(runs)
}

/// Serialize cues as `tx3g` samples, one sample per cue, under a default style.
pub fn tx3g_render_cues(
    cues: &[Cue],
    style: &Tx3gStyleRecord,
    box_record: &Tx3gBoxRecord,
) -> Vec<Vec<u8>> {
    cues.iter()
        .map(|cue| {
            tx3g_render(&[Tx3gRun {
                style: *style,
                box_record: *box_record,
                text: cue.text.clone(),
            }])
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Timed-text tracks: the subtitles a media file carries.
// ---------------------------------------------------------------------------

/// One timed-text sample of an MP4 text track.
///
/// The payload holds the text records of a cue in the published sample
/// layout: every record is the length of its text in bytes followed by the
/// text itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextSample {
    /// The time the sample is shown at, in milliseconds from the start of the
    /// movie.
    pub at_ms: u64,
    pub payload: Vec<u8>,
}

/// Serialize the text of a timed-text sample.
///
/// A sample holds one length-prefixed UTF-8 string; line breaks inside it are
/// carriage returns, as the timed-text format specifies.
pub fn tx3g_sample(records: &[&str]) -> R<Vec<u8>> {
    let text = records.join("\r");
    let bytes = text.as_bytes();
    let len = u16::try_from(bytes.len()).map_err(|_| {
        format!(
            "The text is {} bytes long, which is more than a text sample can hold",
            bytes.len()
        )
    })?;
    let mut out = Vec::with_capacity(2 + bytes.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(bytes);
    Ok(out)
}

/// The sample that takes the text off the screen.
///
/// A text of no length ends the text of a sample, so a sample that holds
/// nothing but that length shows no text.
pub fn tx3g_clear_sample() -> Vec<u8> {
    vec![0, 0]
}

/// Read the lines of text of a timed-text sample back.
///
/// Modifier boxes that follow the text are left out. Carriage returns are the
/// line breaks of the format and are reported as newlines.
pub fn tx3g_sample_text(sample: &[u8]) -> R<Vec<String>> {
    if sample.len() < 2 {
        return Err("The text record is cut short".into());
    }
    let len = u16::from_be_bytes([sample[0], sample[1]]) as usize;
    if 2 + len > sample.len() {
        return Err("The text record is cut short".into());
    }
    let text = String::from_utf8(sample[2..2 + len].to_vec())
        .map_err(|e| format!("The text record is not UTF-8: {e}"))?;
    Ok(text
        .split('\r')
        .map(|line| line.trim_end_matches('\n').to_string())
        .collect())
}

/// The subtitles of one language, ready to be written as a text track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleTrack {
    /// The ISO 639-2 three-letter code of the language of the track.
    pub language: [u8; 3],
    /// The name a player shows for the track.
    pub name: String,
    /// The cues of the track, in the order they are shown.
    pub cues: Vec<Cue>,
}

/// One chapter marker of a media file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterMarker {
    /// The time the chapter begins at, in milliseconds.
    pub start_ms: u64,
    /// The title of the chapter.
    pub title: String,
}

/// The name of a language from its ISO 639-2 code.
///
/// The name is what a player shows next to the track, so a track that was
/// written without a name still reads as the right language.
pub fn language_name(code: &[u8; 3]) -> &'static str {
    let mut lower = *code;
    lower.make_ascii_lowercase();
    match &lower {
        b"eng" => "English",
        b"fra" => "French",
        b"deu" => "German",
        b"spa" => "Spanish",
        b"ita" => "Italian",
        b"nld" => "Dutch",
        b"por" => "Portuguese",
        b"rus" => "Russian",
        b"jpn" => "Japanese",
        b"kor" => "Korean",
        b"zho" => "Chinese",
        b"ara" => "Arabic",
        b"hin" => "Hindi",
        _ => "Undetermined",
    }
}

/// Lay the cues of a track out as the samples of a text track.
///
/// Every cue opens with the text that is shown and closes with a sample that
/// takes the text away again, so a cue that has ended is really gone from
/// the screen. A cue that ends at the moment the next one begins does not
/// need the closing sample, because the next cue takes its place.
pub fn cue_samples(cues: &[Cue]) -> R<Vec<TextSample>> {
    let starts: std::collections::BTreeSet<u64> = cues.iter().map(|cue| cue.start_ms).collect();
    let mut plan: std::collections::BTreeMap<u64, Vec<u8>> = Default::default();
    for cue in cues {
        if cue.end_ms <= cue.start_ms {
            return Err(format!(
                "The cue at {} ms ends before it begins",
                cue.start_ms
            ));
        }
        let records: Vec<&str> = cue
            .text
            .lines()
            .map(|line| line.trim_end())
            .filter(|line| !line.is_empty())
            .collect();
        plan.insert(cue.start_ms, tx3g_sample(&records)?);
        if !starts.contains(&cue.end_ms) {
            plan.entry(cue.end_ms).or_insert_with(tx3g_clear_sample);
        }
    }
    Ok(plan
        .into_iter()
        .map(|(at_ms, payload)| TextSample { at_ms, payload })
        .collect())
}

/// What the attach operation produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachReport {
    /// The file that was written.
    pub output: String,
    /// The number of picture tracks that were copied.
    pub video_tracks: usize,
    /// The number of sound tracks that were copied.
    pub audio_tracks: usize,
    /// The number of subtitle tracks that were written.
    pub subtitle_tracks: usize,
    /// The ISO 639-2 codes of the languages of the subtitle tracks, in the
    /// order they were written.
    pub languages: Vec<String>,
    /// The number of cues that were written.
    pub cues: usize,
    /// The number of chapter markers that were written.
    pub chapters: usize,
    /// The length of the file, in milliseconds.
    pub duration_ms: u64,
}

/// Supported output container formats for [`attach`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttachContainer {
    Mp4,
    M4v,
    Mov,
    Mkv,
}

fn resolve_attach_container(output: &Path) -> R<AttachContainer> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("mp4") => Ok(AttachContainer::Mp4),
        Some("m4v") => Ok(AttachContainer::M4v),
        Some("mov") => Ok(AttachContainer::Mov),
        Some("mkv") => Ok(AttachContainer::Mkv),
        Some(other) => Err(format!(
            "Unsupported output container extension '.{other}'; supported containers are .mp4, .m4v, .mov, and .mkv"
        )),
        None => Err(
            "Output path must specify a supported container extension (.mp4, .m4v, .mov, or .mkv)"
                .into(),
        ),
    }
}

/// Copy a media file into a new file that carries the given subtitle tracks
/// and chapter markers.
///
/// The picture and the sound of the source are copied sample by sample, so
/// the new file holds the same picture and the same sound in every language
/// the source had. The output container format is selected strictly from the
/// extension of `output` (`.mp4`, `.m4v`, `.mov`, or `.mkv`); any other
/// extension is refused before any file is created.
pub fn attach(
    source: &Path,
    output: &Path,
    subtitles: &[SubtitleTrack],
    chapters: &[ChapterMarker],
) -> R<AttachReport> {
    use crate::media_pipeline::mp4::{
        read_sample, read_tracks, AudioCodec, AudioTrackSpec, ContainerBrand, Mp4Track, Mp4Writer,
        TextTrackSpec,
    };
    use crate::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags};

    // Validate the target container extension and all subtitle cues before
    // opening or creating any output or scratch files.
    let container = resolve_attach_container(output)?;
    let mut prepared_subtitles: Vec<(&SubtitleTrack, Vec<TextSample>)> =
        Vec::with_capacity(subtitles.len());
    for subtitle in subtitles {
        let samples = cue_samples(&subtitle.cues)?;
        prepared_subtitles.push((subtitle, samples));
    }

    let tracks = read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The source file has no picture track")?;
    let audio: Vec<&Mp4Track> = tracks
        .iter()
        .filter(|track| &track.handler == b"soun")
        .collect();
    if video.timescale == 0 {
        return Err("The picture track of the source has no clock".into());
    }
    let duration_ms = video.duration_ticks.saturating_mul(1000) / u64::from(video.timescale);

    // Every chapter runs until the next one starts, and the last one runs to
    // the end of the picture.
    let mut markers: Vec<MarkerSpan> = Vec::with_capacity(chapters.len());
    for (index, chapter) in chapters.iter().enumerate() {
        let end = chapters
            .get(index + 1)
            .map(|next| next.start_ms)
            .unwrap_or(duration_ms);
        markers.push(MarkerSpan {
            start_ms: chapter.start_ms,
            end_ms: end.max(chapter.start_ms),
            kind: MarkerKind::Chapter,
            label: chapter.title.clone(),
        });
    }

    if container == AttachContainer::Mkv {
        return attach_mkv(
            source,
            output,
            video,
            &audio,
            subtitles,
            &markers,
            duration_ms,
        );
    }

    let brand = match container {
        AttachContainer::Mp4 => ContainerBrand::Mp4,
        AttachContainer::M4v => ContainerBrand::M4v,
        AttachContainer::Mov => ContainerBrand::Mov,
        AttachContainer::Mkv => unreachable!(),
    };

    let fps = if video.sample_delta == 0 {
        1
    } else {
        (u64::from(video.timescale) / u64::from(video.sample_delta)).max(1) as u32
    };
    let mut writer = Mp4Writer::create(
        output,
        video.width,
        video.height,
        fps,
        &MediaTags::default(),
        &markers,
    )?;
    writer.set_brand(brand);
    writer.set_video_config(video.avcc_record.clone());
    if video.sample_delta > 0 {
        writer.set_picture_rate(video.timescale, video.sample_delta)?;
    }

    let mut handle =
        std::fs::File::open(source).map_err(|e| format!("Cannot open the source file: {e}"))?;

    // The picture, sample by sample.
    for index in 0..video.sizes.len() {
        let sample = read_sample(&mut handle, video, index)?;
        let keyframe = video.sync_samples.is_empty()
            || video.sync_samples.contains(&((index + 1) as u32));
        writer.write_video_sample_at(&sample, keyframe, video.composition_offset_frames(index))?;
    }
    if !video.sample_durations.is_empty() {
        writer.set_video_durations(&video.sample_durations)?;
    }

    // The sound of every language the source had.
    for track in &audio {
        let codec = if track.is_ac3 {
            AudioCodec::Ac3
        } else {
            AudioCodec::Aac {
                audio_specific_config: track.audio_specific_config,
            }
        };
        let name = if track.name.is_empty() {
            language_name(&track.language).to_string()
        } else {
            track.name.clone()
        };
        let index = writer.add_audio(AudioTrackSpec {
            name,
            language_iso639_2: track.language,
            sample_rate: track.sample_rate,
            channels: track.channels,
            codec,
        });
        writer.set_audio_alternate_group(
            index,
            if track.alternate_group == 0 {
                1
            } else {
                track.alternate_group
            },
        );
        let durations = audio_durations(track);
        if durations.is_empty() {
            let frame = if track.is_ac3 { 1536 } else { 1024 };
            writer.set_audio_frame_samples(index, frame);
            for sample_index in 0..track.sizes.len() {
                let sample = read_sample(&mut handle, track, sample_index)?;
                writer.write_audio_sample(index, &sample)?;
            }
        } else {
            for (sample_index, duration) in durations.iter().enumerate() {
                let sample = read_sample(&mut handle, track, sample_index)?;
                writer.write_audio_sample_with_duration(index, &sample, *duration)?;
            }
        }
    }

    // The subtitles, one timed-text track for each language.
    let mut languages = Vec::new();
    let mut cue_count = 0usize;
    for (subtitle, samples) in prepared_subtitles {
        if samples.is_empty() {
            continue;
        }
        let name = if subtitle.name.is_empty() {
            language_name(&subtitle.language).to_string()
        } else {
            subtitle.name.clone()
        };
        let index = writer.add_text(TextTrackSpec {
            name,
            language_iso639_2: subtitle.language,
        });
        for sample in samples {
            writer.write_text_sample_at(index, sample.at_ms, &sample.payload)?;
        }
        cue_count += subtitle.cues.len();
        languages.push(String::from_utf8_lossy(&subtitle.language).to_string());
    }

    writer.finish()?;

    Ok(AttachReport {
        output: output.to_string_lossy().to_string(),
        video_tracks: 1,
        audio_tracks: audio.len(),
        subtitle_tracks: languages.len(),
        languages,
        cues: cue_count,
        chapters: markers.len(),
        duration_ms,
    })
}

fn ebml_write_id(out: &mut Vec<u8>, id: u32) {
    if id > 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0xFFFF {
        let b = id.to_be_bytes();
        out.extend_from_slice(&[b[1], b[2], b[3]]);
    } else if id > 0xFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else {
        out.push(id as u8);
    }
}

fn ebml_write_vint(out: &mut Vec<u8>, val: usize) {
    if val < 0x7F {
        out.push(0x80 | (val as u8));
    } else if val < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (val as u16)).to_be_bytes());
    } else if val < 0x1F_FFFF {
        let v = 0x20_0000u32 | (val as u32);
        let b = v.to_be_bytes();
        out.extend_from_slice(&[b[1], b[2], b[3]]);
    } else if val < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (val as u32)).to_be_bytes());
    } else {
        let v = 0x0100_0000_0000_0000u64 | (val as u64);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn ebml_elem(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_write_id(&mut out, id);
    ebml_write_vint(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn ebml_push_bytes(out: &mut Vec<u8>, id: u32, bytes: &[u8]) {
    ebml_write_id(out, id);
    ebml_write_vint(out, bytes.len());
    out.extend_from_slice(bytes);
}

fn ebml_push_uint(out: &mut Vec<u8>, id: u32, val: u64) {
    let b = val.to_be_bytes();
    let first_nz = b.iter().position(|&x| x != 0).unwrap_or(7);
    ebml_push_bytes(out, id, &b[first_nz..]);
}

fn ebml_push_f64(out: &mut Vec<u8>, id: u32, val: f64) {
    ebml_write_id(out, id);
    out.push(0x88);
    out.extend_from_slice(&val.to_be_bytes());
}

fn attach_mkv(
    source: &Path,
    output: &Path,
    video: &crate::media_pipeline::mp4::Mp4Track,
    audio: &[&crate::media_pipeline::mp4::Mp4Track],
    subtitles: &[SubtitleTrack],
    markers: &[crate::media_pipeline::types::MarkerSpan],
    duration_ms: u64,
) -> R<AttachReport> {
    use crate::media_pipeline::h264::{strip_non_playback_sei, verify_avcc_sample_clean};
    use crate::media_pipeline::metadata::verify_clean_metadata;
    use crate::media_pipeline::mp4::read_sample;
    use std::io::{Seek, SeekFrom, Write};

    let mut handle =
        std::fs::File::open(source).map_err(|e| format!("Cannot open the source file: {e}"))?;

    // Collect non-empty subtitle tracks.
    let active_subs: Vec<&SubtitleTrack> = subtitles
        .iter()
        .filter(|sub| !sub.cues.is_empty())
        .collect();

    // 1. EBML Header (0x1A45DFA3)
    let mut ebml_body = Vec::new();
    ebml_push_uint(&mut ebml_body, 0x4286, 1); // EBMLVersion
    ebml_push_uint(&mut ebml_body, 0x42F7, 1); // EBMLReadVersion
    ebml_push_uint(&mut ebml_body, 0x42F2, 4); // EBMLMaxIDLength
    ebml_push_uint(&mut ebml_body, 0x42F3, 8); // EBMLMaxSizeLength
    ebml_push_bytes(&mut ebml_body, 0x4282, b"matroska"); // DocType
    ebml_push_uint(&mut ebml_body, 0x4287, 4); // DocTypeVersion
    ebml_push_uint(&mut ebml_body, 0x4285, 2); // DocTypeReadVersion
    let ebml_hdr = ebml_elem(0x1A45_DFA3, &ebml_body);

    // 2. Segment Info (0x1549A966): playback-only fields (TimestampScale + Duration).
    let mut info_body = Vec::new();
    ebml_push_uint(&mut info_body, 0x2A_D7B1, 1_000_000); // TimestampScale = 1 ms
    ebml_push_f64(&mut info_body, 0x4489, (duration_ms.max(1)) as f64);
    let info_elem = ebml_elem(0x1549_A966, &info_body);

    // 3. Tracks (0x1654AE6B)
    let mut tracks_body = Vec::new();

    // Track 1: Video
    let mut v_track = Vec::new();
    ebml_push_uint(&mut v_track, 0xD7, 1);
    ebml_push_uint(&mut v_track, 0x73C5, 1);
    ebml_push_uint(&mut v_track, 0x83, 1); // TrackType = video
    let default_dur_ns = if video.sample_delta > 0 {
        (1_000_000_000u64.saturating_mul(u64::from(video.sample_delta)))
            / u64::from(video.timescale.max(1))
    } else {
        40_000_000
    };
    ebml_push_uint(&mut v_track, 0x23_E383, default_dur_ns.max(1));
    ebml_push_bytes(&mut v_track, 0x86, b"V_MPEG4/ISO/AVC");
    if !video.avcc_record.is_empty() {
        ebml_push_bytes(&mut v_track, 0x63A2, &video.avcc_record);
    }
    let mut v_settings = Vec::new();
    ebml_push_uint(&mut v_settings, 0xB0, u64::from(video.width));
    ebml_push_uint(&mut v_settings, 0xBA, u64::from(video.height));
    v_track.extend_from_slice(&ebml_elem(0xE0, &v_settings));
    tracks_body.extend_from_slice(&ebml_elem(0xAE, &v_track));

    // Audio tracks (TrackNumber = 2..)
    for (idx, track) in audio.iter().enumerate() {
        let track_num = (idx + 2) as u64;
        let name = if track.name.is_empty() {
            language_name(&track.language).to_string()
        } else {
            track.name.clone()
        };
        let mut a_track = Vec::new();
        ebml_push_uint(&mut a_track, 0xD7, track_num);
        ebml_push_uint(&mut a_track, 0x73C5, track_num);
        ebml_push_uint(&mut a_track, 0x83, 2); // TrackType = audio
        ebml_push_bytes(&mut a_track, 0x22_B59C, &track.language);
        ebml_push_bytes(&mut a_track, 0x536E, name.as_bytes());
        if track.is_ac3 {
            ebml_push_bytes(&mut a_track, 0x86, b"A_AC3");
        } else {
            ebml_push_bytes(&mut a_track, 0x86, b"A_AAC");
            ebml_push_bytes(&mut a_track, 0x63A2, &track.audio_specific_config);
        }
        let mut a_settings = Vec::new();
        ebml_push_f64(&mut a_settings, 0xB5, f64::from(track.sample_rate.max(1)));
        ebml_push_uint(&mut a_settings, 0x9F, u64::from(track.channels.max(1)));
        a_track.extend_from_slice(&ebml_elem(0xE1, &a_settings));
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &a_track));
    }

    // Subtitle tracks (TrackNumber = 2 + audio.len()..)
    let sub_track_base = 2 + audio.len();
    let mut languages = Vec::with_capacity(active_subs.len());
    let mut cue_count = 0usize;
    for (idx, subtitle) in active_subs.iter().enumerate() {
        let track_num = (sub_track_base + idx) as u64;
        let name = if subtitle.name.is_empty() {
            language_name(&subtitle.language).to_string()
        } else {
            subtitle.name.clone()
        };
        let mut s_track = Vec::new();
        ebml_push_uint(&mut s_track, 0xD7, track_num);
        ebml_push_uint(&mut s_track, 0x73C5, track_num);
        ebml_push_uint(&mut s_track, 0x83, 17); // TrackType = subtitle
        ebml_push_bytes(&mut s_track, 0x22_B59C, &subtitle.language);
        ebml_push_bytes(&mut s_track, 0x536E, name.as_bytes());
        ebml_push_bytes(&mut s_track, 0x86, b"S_TEXT/UTF8");
        tracks_body.extend_from_slice(&ebml_elem(0xAE, &s_track));
        cue_count += subtitle.cues.len();
        languages.push(String::from_utf8_lossy(&subtitle.language).to_string());
    }
    let tracks_elem = ebml_elem(0x1654_AE6B, &tracks_body);

    // 4. Chapters (0x1043A770)
    let chapters_elem = if markers.is_empty() {
        Vec::new()
    } else {
        let mut edition = Vec::new();
        ebml_push_uint(&mut edition, 0x45BC, 1); // EditionUID
        for (idx, marker) in markers.iter().enumerate() {
            let mut display = Vec::new();
            ebml_push_bytes(&mut display, 0x85, marker.label.as_bytes()); // ChapString
            ebml_push_bytes(&mut display, 0x437C, b"und"); // ChapLanguage
            let mut atom = Vec::new();
            ebml_push_uint(&mut atom, 0x73C4, (idx + 1) as u64); // ChapterUID
            ebml_push_uint(&mut atom, 0x91, marker.start_ms.saturating_mul(1_000_000));
            ebml_push_uint(&mut atom, 0x92, marker.end_ms.saturating_mul(1_000_000));
            atom.extend_from_slice(&ebml_elem(0x80, &display));
            edition.extend_from_slice(&ebml_elem(0xB6, &atom));
        }
        ebml_elem(0x1043_A770, &ebml_elem(0x45B9, &edition))
    };

    // Build interleaved timeline of video, audio, and subtitle packets.
    #[derive(Clone, Copy)]
    enum MkvPacketKind {
        Video { index: usize, keyframe: bool },
        Audio { track_idx: usize, sample_idx: usize },
        Subtitle { sub_idx: usize, cue_idx: usize, duration_ms: u64 },
    }
    struct MkvPacket {
        pts_ms: u64,
        priority: u8,
        track_num: usize,
        seq: usize,
        kind: MkvPacketKind,
    }

    let mut packets: Vec<MkvPacket> = Vec::new();

    // Video packet schedule.
    let v_scale = u64::from(video.timescale.max(1));
    let mut v_dts: u64 = 0;
    let mut v_pts_raw: Vec<i64> = Vec::with_capacity(video.sizes.len());
    for i in 0..video.sizes.len() {
        let cto = i64::from(video.composition_offsets.get(i).copied().unwrap_or(0));
        v_pts_raw.push(v_dts as i64 + cto);
        let dur = video
            .sample_durations
            .get(i)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        v_dts = v_dts.saturating_add(u64::from(dur));
    }
    let v_min_pts = v_pts_raw.iter().copied().min().unwrap_or(0).min(0);
    for (i, &pts_ticks) in v_pts_raw.iter().enumerate() {
        let shifted = (pts_ticks - v_min_pts).max(0) as u64;
        let pts_ms = shifted.saturating_mul(1000) / v_scale;
        let keyframe =
            video.sync_samples.is_empty() || video.sync_samples.contains(&((i + 1) as u32));
        packets.push(MkvPacket {
            pts_ms,
            priority: if keyframe { 0 } else { 1 },
            track_num: 1,
            seq: i,
            kind: MkvPacketKind::Video { index: i, keyframe },
        });
    }

    // Audio packet schedule.
    for (track_idx, track) in audio.iter().enumerate() {
        let durations = audio_durations(track);
        let sr = u64::from(track.sample_rate.max(1));
        let default_frame = if track.is_ac3 { 1536u64 } else { 1024u64 };
        let mut ticks = 0u64;
        for sample_idx in 0..track.sizes.len() {
            let pts_ms = ticks.saturating_mul(1000) / sr;
            packets.push(MkvPacket {
                pts_ms,
                priority: 2,
                track_num: 2 + track_idx,
                seq: sample_idx,
                kind: MkvPacketKind::Audio {
                    track_idx,
                    sample_idx,
                },
            });
            let dur = durations
                .get(sample_idx)
                .map(|&d| u64::from(d))
                .unwrap_or(default_frame);
            ticks = ticks.saturating_add(dur);
        }
    }

    // Subtitle cue schedule.
    for (sub_idx, subtitle) in active_subs.iter().enumerate() {
        for (cue_idx, cue) in subtitle.cues.iter().enumerate() {
            packets.push(MkvPacket {
                pts_ms: cue.start_ms,
                priority: 3,
                track_num: sub_track_base + sub_idx,
                seq: cue_idx,
                kind: MkvPacketKind::Subtitle {
                    sub_idx,
                    cue_idx,
                    duration_ms: cue.end_ms.saturating_sub(cue.start_ms).max(1),
                },
            });
        }
    }

    packets.sort_by_key(|p| (p.pts_ms, p.priority, p.track_num, p.seq));

    let write_result = (|| -> R<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(output)
            .map_err(|e| format!("Cannot create the output file: {e}"))?;

        file.write_all(&ebml_hdr)
            .map_err(|e| format!("Cannot write the EBML header: {e}"))?;

        // Segment (0x18538067) with 8-byte VINT size placeholder.
        file.write_all(&0x1853_8067u32.to_be_bytes())
            .map_err(|e| format!("Cannot write the segment header: {e}"))?;
        let segment_size_pos = ebml_hdr.len() as u64 + 4;
        file.write_all(&0x01FF_FFFF_FFFF_FFFFu64.to_be_bytes())
            .map_err(|e| format!("Cannot write the segment size: {e}"))?;
        let segment_data_start = segment_size_pos + 8;

        file.write_all(&info_elem)
            .map_err(|e| format!("Cannot write segment info: {e}"))?;
        file.write_all(&tracks_elem)
            .map_err(|e| format!("Cannot write track definitions: {e}"))?;
        if !chapters_elem.is_empty() {
            file.write_all(&chapters_elem)
                .map_err(|e| format!("Cannot write chapter definitions: {e}"))?;
        }

        let mut cluster_open = false;
        let mut cluster_start_ms = 0u64;
        let mut cluster_buf: Vec<u8> = Vec::new();
        let mut cues_index: Vec<(u64, u64)> = Vec::new();

        let flush_cluster =
            |file: &mut std::fs::File, open: &mut bool, buf: &mut Vec<u8>| -> R<()> {
                if !*open || buf.is_empty() {
                    return Ok(());
                }
                let elem = ebml_elem(0x1F43_B675, buf);
                file.write_all(&elem)
                    .map_err(|e| format!("Cannot write cluster: {e}"))?;
                buf.clear();
                *open = false;
                Ok(())
            };

        for pkt in &packets {
            let is_v_keyframe =
                matches!(pkt.kind, MkvPacketKind::Video { keyframe: true, .. });
            let rel = pkt.pts_ms as i64 - cluster_start_ms as i64;
            if cluster_open && (is_v_keyframe || !(-30_000..=30_000).contains(&rel)) {
                flush_cluster(&mut file, &mut cluster_open, &mut cluster_buf)?;
            }
            if !cluster_open {
                let pos = file
                    .stream_position()
                    .map_err(|e| format!("Cannot track output position: {e}"))?;
                cluster_start_ms = pkt.pts_ms;
                cluster_buf.clear();
                ebml_push_uint(&mut cluster_buf, 0xE7, pkt.pts_ms);
                cluster_open = true;
                if is_v_keyframe {
                    cues_index.push((pkt.pts_ms, pos.saturating_sub(segment_data_start)));
                }
            }

            let rel_i16 = (pkt.pts_ms as i64 - cluster_start_ms as i64)
                .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;

            match pkt.kind {
                MkvPacketKind::Video { index, keyframe } => {
                    let raw = read_sample(&mut handle, video, index)?;
                    let clean = strip_non_playback_sei(&raw);
                    verify_avcc_sample_clean(&clean)?;
                    let mut block = Vec::with_capacity(8 + clean.len());
                    ebml_write_vint(&mut block, pkt.track_num);
                    block.extend_from_slice(&rel_i16.to_be_bytes());
                    block.push(if keyframe { 0x80 } else { 0x00 });
                    block.extend_from_slice(&clean);
                    cluster_buf.extend_from_slice(&ebml_elem(0xA3, &block));
                }
                MkvPacketKind::Audio {
                    track_idx,
                    sample_idx,
                } => {
                    let raw = read_sample(&mut handle, audio[track_idx], sample_idx)?;
                    let mut block = Vec::with_capacity(8 + raw.len());
                    ebml_write_vint(&mut block, pkt.track_num);
                    block.extend_from_slice(&rel_i16.to_be_bytes());
                    block.push(0x80);
                    block.extend_from_slice(&raw);
                    cluster_buf.extend_from_slice(&ebml_elem(0xA3, &block));
                }
                MkvPacketKind::Subtitle {
                    sub_idx,
                    cue_idx,
                    duration_ms: cue_dur_ms,
                } => {
                    let text = active_subs[sub_idx].cues[cue_idx].text.as_bytes();
                    let mut block = Vec::with_capacity(8 + text.len());
                    ebml_write_vint(&mut block, pkt.track_num);
                    block.extend_from_slice(&rel_i16.to_be_bytes());
                    block.push(0x00);
                    block.extend_from_slice(text);
                    let mut group = Vec::new();
                    group.extend_from_slice(&ebml_elem(0xA1, &block));
                    ebml_push_uint(&mut group, 0x9B, cue_dur_ms);
                    cluster_buf.extend_from_slice(&ebml_elem(0xA0, &group));
                }
            }
        }
        flush_cluster(&mut file, &mut cluster_open, &mut cluster_buf)?;

        // Append Cues (0x1C53BB6B) seek table.
        if !cues_index.is_empty() {
            let mut cues_body = Vec::new();
            for (pts_ms, rel_pos) in &cues_index {
                let mut track_pos = Vec::new();
                ebml_push_uint(&mut track_pos, 0xF7, 1);
                ebml_push_uint(&mut track_pos, 0xF1, *rel_pos);
                let mut point = Vec::new();
                ebml_push_uint(&mut point, 0xB3, *pts_ms);
                point.extend_from_slice(&ebml_elem(0xB7, &track_pos));
                cues_body.extend_from_slice(&ebml_elem(0xBB, &point));
            }
            file.write_all(&ebml_elem(0x1C53_BB6B, &cues_body))
                .map_err(|e| format!("Cannot write seek cues: {e}"))?;
        }

        let end_pos = file
            .stream_position()
            .map_err(|e| format!("Cannot read end position: {e}"))?;
        let segment_len = end_pos.saturating_sub(segment_data_start);
        let vint8 = 0x0100_0000_0000_0000u64 | (segment_len & 0x00FF_FFFF_FFFF_FFFF);
        file.seek(SeekFrom::Start(segment_size_pos))
            .map_err(|e| format!("Cannot seek to segment size: {e}"))?;
        file.write_all(&vint8.to_be_bytes())
            .map_err(|e| format!("Cannot patch segment size: {e}"))?;
        file.flush()
            .map_err(|e| format!("Cannot flush the output file: {e}"))?;
        drop(file);

        let written =
            std::fs::read(output).map_err(|e| format!("Cannot read the finished file: {e}"))?;
        verify_clean_metadata(&written)?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = std::fs::remove_file(output);
        return Err(err);
    }

    Ok(AttachReport {
        output: output.to_string_lossy().to_string(),
        video_tracks: 1,
        audio_tracks: audio.len(),
        subtitle_tracks: languages.len(),
        languages,
        cues: cue_count,
        chapters: markers.len(),
        duration_ms,
    })
}

fn ebml_read_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &data[pos..pos + len] {
        id = (id << 8) | u32::from(b);
    }
    Some((id, pos + len))
}

fn ebml_read_vint(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { (1u8 << (8 - len)) - 1 };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &data[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    Some((if all_ones { None } else { Some(val) }, pos + len))
}

fn ebml_read_uint(bytes: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in bytes.iter().take(8) {
        val = (val << 8) | u64::from(b);
    }
    val
}

fn read_mkv_text_tracks(data: &[u8]) -> R<Vec<TextTrackReport>> {
    struct SubTrackMeta {
        track_num: u64,
        language: String,
        name: String,
        cues: Vec<Cue>,
    }

    let mut pos = 0usize;
    let mut segment_slice: Option<&[u8]> = None;
    while pos < data.len() {
        let Some((id, after_id)) = ebml_read_id(data, pos) else {
            break;
        };
        let Some((size, body_start)) = ebml_read_vint(data, after_id) else {
            break;
        };
        let body_end = match size {
            Some(s) => (body_start as u64).saturating_add(s).min(data.len() as u64) as usize,
            None => data.len(),
        };
        if id == 0x1853_8067 {
            segment_slice = Some(&data[body_start..body_end]);
            break;
        }
        if body_end <= pos {
            break;
        }
        pos = body_end;
    }

    let seg = segment_slice.ok_or("The Matroska file has no segment")?;
    let mut timestamp_scale = 1_000_000u64;
    let mut tracks: Vec<SubTrackMeta> = Vec::new();

    let mut cursor = 0usize;
    while cursor < seg.len() {
        let Some((id, after_id)) = ebml_read_id(seg, cursor) else {
            break;
        };
        let Some((size, body_start)) = ebml_read_vint(seg, after_id) else {
            break;
        };
        let body_end = match size {
            Some(s) => (body_start as u64).saturating_add(s).min(seg.len() as u64) as usize,
            None => seg.len(),
        };
        let body = &seg[body_start..body_end];
        match id {
            0x1549_A966 => {
                let mut p = 0usize;
                while p < body.len() {
                    let Some((cid, a)) = ebml_read_id(body, p) else { break };
                    let Some((csz, bs)) = ebml_read_vint(body, a) else { break };
                    let be = match csz {
                        Some(s) => (bs as u64).saturating_add(s).min(body.len() as u64) as usize,
                        None => body.len(),
                    };
                    if cid == 0x2A_D7B1 {
                        timestamp_scale = ebml_read_uint(&body[bs..be]).max(1);
                    }
                    if be <= p { break }
                    p = be;
                }
            }
            0x1654_AE6B => {
                let mut p = 0usize;
                while p < body.len() {
                    let Some((cid, a)) = ebml_read_id(body, p) else { break };
                    let Some((csz, bs)) = ebml_read_vint(body, a) else { break };
                    let be = match csz {
                        Some(s) => (bs as u64).saturating_add(s).min(body.len() as u64) as usize,
                        None => body.len(),
                    };
                    if cid == 0xAE {
                        let entry = &body[bs..be];
                        let mut ep = 0usize;
                        let mut track_num = 0u64;
                        let mut track_type = 0u64;
                        let mut lang = "und".to_string();
                        let mut name = String::new();
                        while ep < entry.len() {
                            let Some((eid, ea)) = ebml_read_id(entry, ep) else { break };
                            let Some((esz, ebs)) = ebml_read_vint(entry, ea) else { break };
                            let ebe = match esz {
                                Some(s) => (ebs as u64).saturating_add(s).min(entry.len() as u64) as usize,
                                None => entry.len(),
                            };
                            match eid {
                                0xD7 => track_num = ebml_read_uint(&entry[ebs..ebe]),
                                0x83 => track_type = ebml_read_uint(&entry[ebs..ebe]),
                                0x22_B59C => {
                                    lang = String::from_utf8_lossy(&entry[ebs..ebe])
                                        .trim_end_matches('\0')
                                        .to_string();
                                }
                                0x536E => {
                                    name = String::from_utf8_lossy(&entry[ebs..ebe])
                                        .trim_end_matches('\0')
                                        .to_string();
                                }
                                _ => {}
                            }
                            if ebe <= ep { break }
                            ep = ebe;
                        }
                        if track_type == 17 && track_num > 0 {
                            tracks.push(SubTrackMeta {
                                track_num,
                                language: lang,
                                name,
                                cues: Vec::new(),
                            });
                        }
                    }
                    if be <= p { break }
                    p = be;
                }
            }
            0x1F43_B675 => {
                let mut cluster_ts = 0u64;
                let mut p = 0usize;
                while p < body.len() {
                    let Some((cid, a)) = ebml_read_id(body, p) else { break };
                    let Some((csz, bs)) = ebml_read_vint(body, a) else { break };
                    let be = match csz {
                        Some(s) => (bs as u64).saturating_add(s).min(body.len() as u64) as usize,
                        None => body.len(),
                    };
                    if cid == 0xE7 {
                        cluster_ts = ebml_read_uint(&body[bs..be]);
                    } else if cid == 0xA0 {
                        let grp = &body[bs..be];
                        let mut gp = 0usize;
                        let mut block_bytes: Option<&[u8]> = None;
                        let mut block_dur = 0u64;
                        while gp < grp.len() {
                            let Some((gid, ga)) = ebml_read_id(grp, gp) else { break };
                            let Some((gsz, gbs)) = ebml_read_vint(grp, ga) else { break };
                            let gbe = match gsz {
                                Some(s) => (gbs as u64).saturating_add(s).min(grp.len() as u64) as usize,
                                None => grp.len(),
                            };
                            match gid {
                                0xA1 => block_bytes = Some(&grp[gbs..gbe]),
                                0x9B => block_dur = ebml_read_uint(&grp[gbs..gbe]),
                                _ => {}
                            }
                            if gbe <= gp { break }
                            gp = gbe;
                        }
                        if let Some(blk) = block_bytes {
                            if let Some((Some(tnum), after_tnum)) = ebml_read_vint(blk, 0) {
                                if after_tnum + 3 <= blk.len() {
                                    let rel = i16::from_be_bytes([blk[after_tnum], blk[after_tnum + 1]]);
                                    let text_bytes = &blk[after_tnum + 3..];
                                    if let Some(sub) = tracks.iter_mut().find(|t| t.track_num == tnum) {
                                        let ticks = (cluster_ts as i64 + i64::from(rel)).max(0) as u64;
                                        let start_ms = ticks.saturating_mul(timestamp_scale) / 1_000_000;
                                        let dur_ms = block_dur.saturating_mul(timestamp_scale) / 1_000_000;
                                        let text = String::from_utf8_lossy(text_bytes).to_string();
                                        if !text.is_empty() {
                                            sub.cues.push(Cue {
                                                start_ms,
                                                end_ms: start_ms.saturating_add(dur_ms),
                                                text,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if be <= p { break }
                    p = be;
                }
            }
            _ => {}
        }
        if body_end <= cursor {
            break;
        }
        cursor = body_end;
    }

    Ok(tracks
        .into_iter()
        .map(|t| TextTrackReport {
            language: t.language,
            name: t.name,
            cues: t.cues,
        })
        .collect())
}

/// The length of every audio sample of a track, in samples of one channel.
///
/// The times of the source are on the clock of its track, while the writer
/// keeps the clock of the sound at the rate the sound runs at, so the times
/// are carried over.
fn audio_durations(track: &crate::media_pipeline::mp4::Mp4Track) -> Vec<u32> {
    if track.sample_durations.len() != track.sizes.len() || track.sample_durations.is_empty() {
        return Vec::new();
    }
    if track.timescale == 0 || track.sample_rate == 0 {
        return Vec::new();
    }
    track
        .sample_durations
        .iter()
        .map(|ticks| {
            let samples =
                u64::from(*ticks) * u64::from(track.sample_rate) / u64::from(track.timescale);
            samples.clamp(1, u64::from(u32::MAX)) as u32
        })
        .collect()
}

/// The subtitle tracks of a media file, read back from the file itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextTrackReport {
    /// The language of the track.
    pub language: String,
    /// The name a player shows for the track.
    pub name: String,
    /// The cues of the track.
    pub cues: Vec<Cue>,
}

/// Read the subtitle tracks of a media file.
///
/// The cues are read from the timed-text samples of the file, so what is
/// reported is what the file really holds.
pub fn read_text_tracks(input: &Path) -> R<Vec<TextTrackReport>> {
    use crate::media_pipeline::mp4::{read_sample, read_tracks};

    let raw = std::fs::read(input).map_err(|e| format!("Cannot read the media file: {e}"))?;
    if raw.len() >= 4 && &raw[0..4] == &[0x1A, 0x45, 0xDF, 0xA3] {
        return read_mkv_text_tracks(&raw);
    }

    let tracks = read_tracks(input)?;
    let mut source =
        std::fs::File::open(input).map_err(|e| format!("Cannot open the media file: {e}"))?;
    let mut reports = Vec::new();
    for track in tracks.iter().filter(|track| &track.handler == b"text") {
        let mut cues = Vec::new();
        let mut at_ms = 0u64;
        for index in 0..track.sizes.len() {
            let sample = read_sample(&mut source, track, index)?;
            let duration = track.sample_durations.get(index).copied().unwrap_or(0) as u64;
            let end_ms = at_ms + duration * 1000 / u64::from(track.timescale.max(1));
            let records = tx3g_sample_text(&sample)?;
            let text = records
                .iter()
                .filter(|record| !record.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");
            if !text.is_empty() {
                cues.push(Cue {
                    start_ms: at_ms,
                    end_ms,
                    text,
                });
            }
            at_ms = end_ms;
        }
        reports.push(TextTrackReport {
            language: String::from_utf8_lossy(&track.language).to_string(),
            name: track.name.clone(),
            cues,
        });
    }
    Ok(reports)
}

/// Run one subtitle or chapter operation.
///
/// The actions are:
/// * `attach` — copy a media file into a new file that carries the given
///   subtitle tracks and chapter markers;
/// * `read` — report the subtitle tracks a media file carries.
pub fn operation(input: &serde_json::Value) -> R<serde_json::Value> {
    use serde_json::{json, Value};
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("attach");
    match action {
        "attach" => {
            let source = input
                .get("source")
                .and_then(Value::as_str)
                .ok_or("The subtitle and chapter attach needs the media file to read")?;
            let target = input
                .get("output")
                .and_then(Value::as_str)
                .ok_or("The subtitle and chapter attach needs the file to write")?;
            let mut subtitles = Vec::new();
            for entry in input
                .get("subtitles")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                let path = entry
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("A subtitle track needs the file that holds it")?;
                let language = entry
                    .get("language")
                    .and_then(Value::as_str)
                    .unwrap_or("und");
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let text = std::fs::read_to_string(path)
                    .map_err(|e| format!("Cannot read the subtitle file {path}: {e}"))?;
                subtitles.push(SubtitleTrack {
                    language: language_code(language)?,
                    name,
                    cues: parse_subtitle_text(&text)?,
                });
            }
            let mut chapters = Vec::new();
            for entry in input
                .get("chapters")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                chapters.push(ChapterMarker {
                    start_ms: entry
                        .get("start_ms")
                        .and_then(Value::as_u64)
                        .ok_or("A chapter needs the time it starts at")?,
                    title: entry
                        .get("label")
                        .and_then(Value::as_str)
                        .ok_or("A chapter needs its label")?
                        .to_string(),
                });
            }
            let report = attach(Path::new(source), Path::new(target), &subtitles, &chapters)?;
            Ok(json!({
                "output": report.output,
                "video_tracks": report.video_tracks,
                "audio_tracks": report.audio_tracks,
                "subtitle_tracks": report.subtitle_tracks,
                "languages": report.languages,
                "cues": report.cues,
                "chapters": report.chapters,
                "duration_ms": report.duration_ms,
            }))
        }
        "read" => {
            let source = input
                .get("source")
                .and_then(Value::as_str)
                .ok_or("The subtitle and chapter read needs the media file to read")?;
            let tracks = read_text_tracks(Path::new(source))?;
            let tracks: Vec<serde_json::Value> = tracks
                .iter()
                .map(|track| {
                    json!({
                        "language": track.language,
                        "name": track.name,
                        "cues": track.cues.iter().map(|cue| json!({
                            "start_ms": cue.start_ms,
                            "end_ms": cue.end_ms,
                            "text": cue.text,
                        })).collect::<Vec<_>>(),
                    })
                })
                .collect();
            Ok(json!({ "tracks": tracks }))
        }
        other => Err(format!("Unknown subtitle and chapter action: {other}")),
    }
}

/// The ISO 639-2 three-letter code of a language.
fn language_code(text: &str) -> R<[u8; 3]> {
    let bytes = text.trim().as_bytes();
    if bytes.len() != 3 || !bytes.iter().all(u8::is_ascii_alphabetic) {
        return Err(format!("The language code {text} is not three letters"));
    }
    Ok([
        bytes[0].to_ascii_lowercase(),
        bytes[1].to_ascii_lowercase(),
        bytes[2].to_ascii_lowercase(),
    ])
}

// ---------------------------------------------------------------------------
// Chapter and episode boundary timing verification.
// ---------------------------------------------------------------------------

/// One chapter or episode boundary: a labelled timing interval.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimingEntry {
    pub start_ms: u64,
    pub end_ms: u64,
    pub label: String,
}

/// One timing defect found by [`verify_boundaries`].
///
/// `kind` is one of `non-monotonic`, `overlap`, `empty`, `duration-tolerance`
/// or `episode-split`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimingIssue {
    pub kind: &'static str,
    pub index: usize,
    pub detail: String,
}

/// True when the text is a part counter: digits alone, or `N of M`.
fn is_part_counter(text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() {
        return false;
    }
    if text.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    let mut parts = text.split(" of ");
    let (Some(first), Some(second)) = (parts.next(), parts.next()) else {
        return false;
    };
    parts.next().is_none()
        && !first.is_empty()
        && !second.is_empty()
        && first.chars().all(|c| c.is_ascii_digit())
        && second.chars().all(|c| c.is_ascii_digit())
}

/// Reduce a label to its episode identity by stripping part, disc, CD and
/// volume counters and bracketed counters, so the labels of one episode split
/// across several boundaries compare equal.
fn normalize_label(label: &str) -> String {
    let mut out = label.to_ascii_lowercase();
    loop {
        let trimmed = out.trim_end().to_string();
        let mut changed = false;
        for word in ["part", "disc", "cd", "vol", "volume"] {
            if let Some(at) = trimmed.rfind(word) {
                let suffix = trimmed[at + word.len()..]
                    .trim_start_matches(['-', '_', ':', ',', ' ', '#']);
                if is_part_counter(suffix) {
                    out = trimmed[..at].to_string();
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            let closes = out.ends_with(')') || out.ends_with(']');
            if let (true, Some(open)) = (closes, out.rfind(['(', '['])) {
                let inner = out[open + 1..out.len() - 1].trim();
                if is_part_counter(inner) {
                    out = out[..open].trim_end().to_string();
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    out.trim().to_string()
}

/// Verify chapter or episode boundary timings.
///
/// Reports:
/// * `non-monotonic` when a start does not advance past the previous start;
/// * `overlap` when a start precedes the previous end;
/// * `empty` when a duration is not positive;
/// * `duration-tolerance` when a duration deviates from `expected_episode_ms`
///   by more than `tolerance_ms` (checked only when an expectation is given);
/// * `episode-split` when a label continues the previous boundary's label
///   after part, disc, CD and volume counters are stripped, marking one
///   episode split across two boundaries.
pub fn verify_boundaries(
    entries: &[TimingEntry],
    expected_episode_ms: Option<u64>,
    tolerance_ms: u64,
) -> Vec<TimingIssue> {
    let mut issues = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            let prev = &entries[i - 1];
            if entry.start_ms <= prev.start_ms {
                issues.push(TimingIssue {
                    kind: "non-monotonic",
                    index: i,
                    detail: format!(
                        "start {} ms does not advance past previous start {} ms",
                        entry.start_ms, prev.start_ms
                    ),
                });
            }
            if entry.start_ms < prev.end_ms {
                issues.push(TimingIssue {
                    kind: "overlap",
                    index: i,
                    detail: format!(
                        "start {} ms precedes previous end {} ms",
                        entry.start_ms, prev.end_ms
                    ),
                });
            }
            let prev_norm = normalize_label(&prev.label);
            let norm = normalize_label(&entry.label);
            if !prev_norm.is_empty() && prev_norm == norm {
                issues.push(TimingIssue {
                    kind: "episode-split",
                    index: i,
                    detail: format!(
                        "label {:?} continues previous boundary label {:?}",
                        entry.label, prev.label
                    ),
                });
            }
        }
        if entry.end_ms <= entry.start_ms {
            issues.push(TimingIssue {
                kind: "empty",
                index: i,
                detail: format!(
                    "duration {} ms is not positive",
                    entry.end_ms.saturating_sub(entry.start_ms)
                ),
            });
        } else if let Some(expected) = expected_episode_ms {
            let duration = entry.end_ms - entry.start_ms;
            let deviation = duration.abs_diff(expected);
            if deviation > tolerance_ms {
                issues.push(TimingIssue {
                    kind: "duration-tolerance",
                    index: i,
                    detail: format!(
                        "duration {} ms deviates {} ms from expected {} ms beyond tolerance {} ms",
                        duration, deviation, expected, tolerance_ms
                    ),
                });
            }
        }
    }
    issues
}

/// Parse a chapter timing list into boundary entries.
///
/// Accepted line forms (fields separated by whitespace, tabs or commas):
/// `HH:MM:SS:mmm HH:MM:SS:mmm label`, `HH:MM:SS:mmm HH:MM:SS:mmm` (the label
/// then defaults to `Chapter N`) or plain millisecond counts in place of the
/// timestamps. Lines starting with `#` and blank lines are skipped.
pub fn parse_timing_text(text: &str) -> R<Vec<TimingEntry>> {
    let mut entries = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line
            .split([' ', '\t', ','])
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() < 2 {
            return Err(format!("line {} needs two timing fields", n + 1));
        }
        let start = parse_time_field(fields[0]).map_err(|e| format!("line {}: {e}", n + 1))?;
        let end = parse_time_field(fields[1]).map_err(|e| format!("line {}: {e}", n + 1))?;
        let label = fields[2..].join(" ");
        let label = if label.is_empty() {
            format!("Chapter {}", n + 1)
        } else {
            label
        };
        entries.push(TimingEntry {
            start_ms: start,
            end_ms: end,
            label,
        });
    }
    Ok(entries)
}

/// Parse `HH:MM:SS:mmm`, `HH:MM:SS,mmm`, `HH:MM:SS` or a plain millisecond
/// count into milliseconds.
fn parse_time_field(field: &str) -> R<u64> {
    if let Ok(ms) = field.parse::<u64>() {
        return Ok(ms);
    }
    let parts: Vec<&str> = field.split([':', ',', '.']).collect();
    let nums: Vec<u64> = parts
        .iter()
        .map(|p| p.parse::<u64>().map_err(|_| format!("bad timing field {field:?}")))
        .collect::<R<Vec<_>>>()?;
    match nums.len() {
        4 => Ok(hms_ms(nums[0], nums[1], nums[2], nums[3].min(999))),
        3 => Ok(hms_ms(nums[0], nums[1], nums[2], 0)),
        _ => Err(format!("bad timing field {field:?}")),
    }
}

// ---------------------------------------------------------------------------
// Command-line entry point.
// ---------------------------------------------------------------------------

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02X}"));
    }
    out
}

fn hex_decode(text: &str) -> R<Vec<u8>> {
    if text.len() % 2 != 0 {
        return Err("hex data has an odd length".to_string());
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    for i in (0..text.len()).step_by(2) {
        out.push(
            u8::from_str_radix(&text[i..i + 2], 16)
                .map_err(|_| format!("bad hex byte at {i}"))?,
        );
    }
    Ok(out)
}

fn option_value(a: &[String], flag: &str) -> R<Option<String>> {
    for (i, v) in a.iter().enumerate() {
        if v == flag {
            return a
                .get(i + 1)
                .cloned()
                .map(Some)
                .ok_or_else(|| format!("{flag} needs a value"));
        }
    }
    Ok(None)
}

fn has_flag(a: &[String], flag: &str) -> bool {
    a.iter().skip(2).any(|v| v == flag)
}

fn render_format(a: &[String]) -> R<String> {
    let format = option_value(a, "--format")?
        .unwrap_or_else(|| "srt".to_string())
        .to_ascii_lowercase();
    match format.as_str() {
        "srt" | "vtt" | "tx3g" => Ok(format),
        _ => Err(format!("unknown format {format:?}, expected srt, vtt or tx3g")),
    }
}

fn tx3g_report(cues: &[Cue]) -> String {
    let style = Tx3gStyleRecord {
        style_flags: 0,
        text_color: 0x00FF_FFFF,
        font_size: 32,
    };
    let samples = tx3g_render_cues(cues, &style, &Tx3gBoxRecord::default());
    serde_json::json!({
        "format": "tx3g",
        "samples": samples.iter().enumerate().map(|(i, s)| {
            // Parse each sample back so the report carries readable text.
            let text = tx3g_parse(s)
                .ok()
                .and_then(|runs| runs.first().map(|r| r.text.clone()))
                .unwrap_or_default();
            serde_json::json!({
                "index": i + 1,
                "hex": hex_encode(s),
                "text": text,
            })
        }).collect::<Vec<_>>(),
    })
    .to_string()
}

fn cues_from_json(text: &str) -> R<Vec<Cue>> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("bad cue JSON: {e}"))?;
    let items = value.as_array().ok_or("cue JSON must be an array")?;
    let mut cues = Vec::new();
    for item in items {
        let num = |key: &str| -> R<u64> {
            item.get(key)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("cue is missing {key}"))
        };
        let text = item
            .get("text")
            .and_then(|v| v.as_str())
            .ok_or("cue is missing text")?;
        cues.push(Cue {
            start_ms: num("start_ms")?,
            end_ms: num("end_ms")?,
            text: text.to_string(),
        });
    }
    Ok(cues)
}

fn subpicture_json(pics: &[SpuSubPicture]) -> serde_json::Value {
    serde_json::json!(pics
        .iter()
        .map(|p| serde_json::json!({
            "start_ms": p.start_ms,
            "end_ms": p.end_ms,
            "forced": p.forced,
            "x": p.x,
            "y": p.y,
            "width": p.width,
            "height": p.height,
            "is_8bit": p.is_8bit,
        }))
        .collect::<Vec<_>>())
}

/// True when the text carries a parseable subtitle timestamp line near its
/// start.
fn looks_like_srt(text: &str) -> bool {
    text.lines()
        .take(12)
        .any(|line| split_timestamp_line(line).is_some())
}

fn cli_subtitles(a: &[String]) -> R<String> {
    let path = a.get(2).ok_or("Give the subtitle file")?;
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let text = String::from_utf8_lossy(&bytes).to_string();
    let format = render_format(a)?;
    let emit = |cues: &[Cue]| -> R<String> {
        Ok(match format.as_str() {
            "vtt" => vtt_render(cues),
            "tx3g" => tx3g_report(cues),
            _ => srt_render(cues),
        })
    };
    if text.trim_start().starts_with("WEBVTT") {
        let cues = vtt_parse(&text)?;
        return emit(&cues);
    }
    if looks_like_srt(&text) {
        let cues = srt_parse(&text)?;
        return emit(&cues);
    }
    let ext = path
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "idx" => {
            let idx = vobsub_idx_parse(&text)?;
            Ok(serde_json::json!({
                "kind": "vobsub-index",
                "entries": idx.entries.iter().map(|e| serde_json::json!({
                    "start_ms": e.start_ms,
                    "filepos": e.filepos,
                })).collect::<Vec<_>>(),
            })
            .to_string())
        }
        "sup" => {
            let pics = sup_parse(&bytes)?;
            Ok(serde_json::json!({
                "kind": "presentation-sequence",
                "subpictures": subpicture_json(&pics),
            })
            .to_string())
        }
        "sub" => {
            let packets = vobsub_raw_parse(&bytes)?;
            Ok(serde_json::json!({
                "kind": "vobsub-raw",
                "packets": packets.iter().map(|p| {
                    // Decode the run-length stream so the report carries the
                    // row count each packet paints.
                    let rows = vobsub_rle_decode(&p.rle).unwrap_or_default();
                    serde_json::json!({
                        "pts_ms": p.pts_ms,
                        "rle_len": p.rle.len(),
                        "rows": rows.len(),
                    })
                }).collect::<Vec<_>>(),
            })
            .to_string())
        }
        _ => {
            let packets = scan_subpicture_pes(&bytes);
            let mut items = Vec::new();
            for packet in &packets {
                let mut item = serde_json::json!({
                    "stream_id": packet.stream_id,
                    "pts_ms": packet.pts_ms,
                    "payload_len": packet.payload.len(),
                });
                match dvd_spu_parse(&packet.payload) {
                    Ok(pics) => {
                        item["subpictures"] = subpicture_json(&pics);
                    }
                    Err(e) => {
                        item["spu_error"] = serde_json::Value::String(e);
                    }
                }
                items.push(item);
            }
            Ok(serde_json::json!({ "kind": "mpeg-ps", "packets": items }).to_string())
        }
    }
}

fn cli_render(a: &[String]) -> R<String> {
    let path = a.get(2).ok_or("Give the cue JSON file")?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let cues = cues_from_json(&text)?;
    let format = render_format(a)?;
    Ok(match format.as_str() {
        "vtt" => vtt_render(&cues),
        "tx3g" => tx3g_report(&cues),
        _ => srt_render(&cues),
    })
}

fn cli_chapters(a: &[String]) -> R<String> {
    let path = a.get(2).ok_or("Give the chapter timing file")?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let entries = parse_timing_text(&text)?;
    let expected = option_value(a, "--expected")?
        .map(|v| v.parse::<u64>().map_err(|_| format!("bad --expected value {v:?}")))
        .transpose()?;
    let tolerance = option_value(a, "--tolerance")?
        .map(|v| v.parse::<u64>().map_err(|_| format!("bad --tolerance value {v:?}")))
        .transpose()?
        .unwrap_or(500);
    let issues = verify_boundaries(&entries, expected, tolerance);
    Ok(serde_json::json!({
        "entries": entries.len(),
        "issues": issues.iter().map(|i| serde_json::json!({
            "kind": i.kind,
            "index": i.index,
            "detail": i.detail,
        })).collect::<Vec<_>>(),
    })
    .to_string())
}

fn cli_cc(a: &[String]) -> R<String> {
    let path = a.get(2).ok_or("Give the caption data file")?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let dtv = has_flag(a, "--dtv");
    let channel = option_value(a, "--channel")?
        .map(|v| v.parse::<u8>().map_err(|_| format!("bad --channel value {v:?}")))
        .transpose()?
        .unwrap_or(1);
    let service = option_value(a, "--service")?
        .map(|v| v.parse::<u8>().map_err(|_| format!("bad --service value {v:?}")))
        .transpose()?
        .unwrap_or(1);
    let mut packets608: Vec<(Vec<u8>, u64)> = Vec::new();
    let mut packets708: Vec<(Vec<u8>, u64, u8)> = Vec::new();
    let mut last_ms = 0u64;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (hex_part, stamp) = match line.split_once('@') {
            Some((h, s)) => (h.trim(), Some(s.trim())),
            None => (line, None),
        };
        let ms = match stamp {
            Some(s) => s
                .parse::<u64>()
                .map_err(|_| format!("line {}: bad timestamp {s:?}", n + 1))?,
            None => last_ms,
        };
        last_ms = ms;
        let data = hex_decode(hex_part).map_err(|e| format!("line {}: {e}", n + 1))?;
        if dtv {
            packets708.push((data, ms, service));
        } else {
            packets608.push((data, ms));
        }
    }
    if dtv {
        let cues = cea708_decode(&packets708);
        Ok(serde_json::json!({
            "kind": "cea708",
            "service": service,
            "cues": cues.iter().map(|c| serde_json::json!({
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "service": c.service,
                "text": c.text,
                "color": format!("#{:06X}", c.color),
            })).collect::<Vec<_>>(),
        })
        .to_string())
    } else {
        let cues = cea608_decode_channel(&packets608, channel);
        Ok(serde_json::json!({
            "kind": "cea608",
            "channel": channel,
            "cues": cues.iter().map(|c| serde_json::json!({
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "channel": c.channel,
                "rows": c.rows,
                "colors": c.colors.iter().map(|&x| cea608_color_name(x)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
        .to_string())
    }
}

/// Command-line entry point for the subtitle and chapter surfaces.
///
/// * `--subtitles <file> [--format srt|vtt|tx3g]` parses an SRT, WebVTT,
///   VobSub index, presentation-sequence, raw VobSub or MPEG program stream
///   file and reports it, re-rendering text formats under `--format`;
/// * `--render <cues.json> [--format srt|vtt|tx3g]` renders a JSON cue array;
/// * `--chapters <file> [--expected <ms>] [--tolerance <ms>]` verifies
///   boundary timings;
/// * `--cc <file> [--channel <n> | --dtv --service <n>]` decodes caption data
///   lines of the form `HEX[@MILLISECONDS]`.
pub fn cli(a: &[String]) -> R<String> {
    match a.get(1).map(String::as_str).unwrap_or("") {
        "--subtitles" => cli_subtitles(a),
        "--render" => cli_render(a),
        "--chapters" => cli_chapters(a),
        "--cc" => cli_cc(a),
        _ => Err(
            "usage: --subtitles <file> [--format srt|vtt|tx3g] | \
             --render <cues.json> [--format srt|vtt|tx3g] | \
             --chapters <file> [--expected <ms>] [--tolerance <ms>] | \
             --cc <file> [--channel <n> | --dtv --service <n>]"
                .to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(start: u64, end: u64, text: &str) -> Cue {
        Cue {
            start_ms: start,
            end_ms: end,
            text: text.to_string(),
        }
    }

    fn args(pairs: &[&str]) -> Vec<String> {
        // The CLI reads the verb at index one, matching the env::args layout
        // where index zero holds the program name.
        let mut all = vec!["disc-library".to_string()];
        all.extend(pairs.iter().map(|s| s.to_string()));
        all
    }

    fn write_scratch(tag: &str, name: &str, content: &[u8]) -> String {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("subtitles-chapters-{tag}"));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        let path = dir.join(name);
        std::fs::write(&path, content).expect("write scratch file");
        path.to_string_lossy().to_string()
    }

    // -- MPEG program stream ------------------------------------------------

    #[test]
    fn pts_encode_decode_round_trip() {
        for value in [0u64, 1, 90_000, 123_456_789, 0x1_FFFF_FFFF] {
            let bytes = encode_pts(value);
            assert_eq!(decode_pts(&bytes), Some(value));
        }
    }

    #[test]
    fn pts_known_vector() {
        assert_eq!(encode_pts(90_000), [0x21, 0x00, 0x05, 0xBF, 0x21]);
        assert_eq!(decode_pts(&[0x21, 0x00, 0x05, 0xBF, 0x21]), Some(90_000));
        assert_eq!(decode_pts(&[0x21, 0x00, 0x05]), None);
    }

    #[test]
    fn pts_to_ms_converts_ninety_khz() {
        assert_eq!(pts_to_ms(0), 0);
        assert_eq!(pts_to_ms(89), 0);
        assert_eq!(pts_to_ms(90), 1);
        assert_eq!(pts_to_ms(90_000), 1_000);
    }

    #[test]
    fn scan_pes_finds_two_subpicture_packets() {
        let mut data = Vec::new();
        for pts_ms in [1_000u64, 2_000] {
            let pts = encode_pts(pts_ms * 90);
            data.extend_from_slice(&[0x00, 0x00, 0x01, 0xBD]);
            // Marker, flags, header length (the five-byte PTS), then payload:
            // 3 + 5 + 4 bytes follow the length field.
            data.extend_from_slice(&[0x00, 0x0C]);
            data.extend_from_slice(&[0x80, 0x80, 0x05]);
            data.extend_from_slice(&pts);
            data.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        }
        let packets = scan_subpicture_pes(&data);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].stream_id, 0xBD);
        assert_eq!(packets[0].pts_ms, Some(1_000));
        assert_eq!(packets[0].payload, vec![0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(packets[1].pts_ms, Some(2_000));
        assert_eq!(packets[1].payload, vec![0xAA, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn scan_pes_skips_other_streams() {
        let mut data = Vec::new();
        // A video packet (stream 0xE0) followed by a subpicture packet without
        // a timestamp.
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xE0, 0x00, 0x05, 0x80, 0x00, 0x00, 0xAA, 0xBB]);
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xBD, 0x00, 0x04, 0x80, 0x00, 0x00, 0xCC]);
        let packets = scan_subpicture_pes(&data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].stream_id, 0xBD);
        assert_eq!(packets[0].pts_ms, None);
        assert_eq!(packets[0].payload, vec![0xCC]);
    }

    // -- run-length decoding ------------------------------------------------

    #[test]
    fn decode_run_2bit_encodings() {
        // Run codes are packed nibble-first: a first nibble of four or more
        // is a complete code, so 0xE encodes three pixels of colour two.
        let mut gb = BitReader::new(&[0xE0], 8);
        let (len, color) = decode_run_2bit(&mut gb);
        assert_eq!((len, color), (3, 2));

        // Below the threshold the decoder accumulates further nibbles: 0x12
        // is two nibbles (one, two) forming eighteen, four pixels of colour two.
        let mut gb = BitReader::new(&[0x12], 8);
        let (len, color) = decode_run_2bit(&mut gb);
        assert_eq!((len, color), (4, 2));

        // A zero nibble accumulates below the threshold: the fill-rest code.
        let mut gb = BitReader::new(&[0x00, 0x00], 16);
        let (len, color) = decode_run_2bit(&mut gb);
        assert_eq!(len, i64::MAX);
        assert_eq!(color, 0);
    }

    #[test]
    fn decode_run_8bit_encodings() {
        // No run flag: a single pixel.
        let mut gb = BitReader::new(&[0x00], 8);
        let (len, color) = decode_run_8bit(&mut gb);
        assert_eq!((len, color), (1, 0));
        // Run flag, narrow colour, short length code: two pixels of colour 1.
        let mut gb = BitReader::new(&[0x90], 8);
        let (len, color) = decode_run_8bit(&mut gb);
        assert_eq!((len, color), (2, 1));
        // Run flag with a seven-bit zero length: fill the rest of the row.
        let mut gb = BitReader::new(&[0x98, 0x00], 16);
        let (len, color) = decode_run_8bit(&mut gb);
        assert_eq!(len, i64::MAX);
        assert_eq!(color, 1);
    }

    #[test]
    fn decode_rle_field_fills_interlaced_rows() {
        // Each field encodes one four-pixel row: a three-pixel run of colour
        // two (nibble 0xE) followed by the fill-rest-of-line code carrying
        // colour two (nibbles 0,0,0,2). The five-nibble stream packs into
        // the bytes 0xE0 0x00 0x20.
        let data = [0xE0, 0x00, 0x20, 0xE0, 0x00, 0x20];
        let mut bitmap = vec![0u8; 8];
        let mut used = [0u8; 256];
        decode_rle_field(&mut bitmap, 8, 0, 4, 1, &mut used, &data, 0, false).unwrap();
        assert_eq!(bitmap, vec![2, 2, 2, 2, 0, 0, 0, 0]);
        let mut bitmap = vec![0u8; 8];
        let mut used = [0u8; 256];
        decode_rle_field(&mut bitmap, 8, 4, 4, 1, &mut used, &data, 3, false).unwrap();
        assert_eq!(bitmap, vec![0, 0, 0, 0, 2, 2, 2, 2]);
    }

    // -- DVD subpicture -----------------------------------------------------

    fn spu_fixture() -> Vec<u8> {
        vec![
            0x00, 0x1D, // packet size
            0x00, 0x04, // first control record
            0x00, 0x5A, // record date: 90 -> 1024 ms
            0x00, 0x00, // chain end
            0x01, 0x02, // start and end date commands
            0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x01, // display area 4x2
            0x06, 0x00, 0x17, 0x00, 0x1A, // field offsets 23 and 26
            0xFF, // chain terminator
            0xE0, 0x00, 0x20, // field zero: four pixels of colour two
            0xE0, 0x00, 0x20, // field one: four pixels of colour two
        ]
    }

    #[test]
    fn dvd_spu_packet_fixture() {
        let pics = dvd_spu_parse(&spu_fixture()).unwrap();
        assert_eq!(pics.len(), 1);
        let pic = &pics[0];
        assert_eq!(pic.start_ms, 1_024);
        assert_eq!(pic.end_ms, 1_024);
        assert_eq!((pic.x, pic.y, pic.width, pic.height), (0, 0, 4, 2));
        assert_eq!(pic.bitmap, vec![2; 8]);
        assert!(!pic.is_8bit);
        assert!(!pic.forced);
    }

    #[test]
    fn dvd_spu_packet_too_short() {
        assert!(dvd_spu_parse(&[0x00; 5]).is_err());
    }

    #[test]
    fn dvd_spu_control_offset_out_of_range() {
        let mut packet = vec![0x00; 12];
        packet[0] = 0x01; // two-byte offsets
        packet[3] = 0x80; // control offset 128 past the packet
        assert!(dvd_spu_parse(&packet).is_err());
    }

    // -- VobSub -------------------------------------------------------------

    #[test]
    fn vobsub_index_fixture() {
        let text = "text: English\n00:01:23:456 filepos: 0000A000\n00:02:00:000 filepos: 0000B000\n";
        let idx = vobsub_idx_parse(text).unwrap();
        assert_eq!(idx.entries.len(), 2);
        assert_eq!(idx.entries[0].start_ms, 83_456);
        assert_eq!(idx.entries[0].filepos, 0xA000);
        assert_eq!(idx.entries[1].start_ms, 120_000);
        assert_eq!(idx.entries[1].filepos, 0xB000);
        assert_eq!(idx.lines.len(), 3);
    }

    #[test]
    fn vobsub_raw_fixture() {
        let data: Vec<u8> = vec![
            0x00, 0x01, 0x5F, 0x90, // pts 90000 -> 1000 ms
            0x00, 0x03, // rle length
            // Three pixels of colour two (nibble 0xE), then the fill-rest
            // code for the fourth pixel of the row (nibbles 0,0,0,2).
            0xE0, 0x00, 0x20,
        ];
        let packets = vobsub_raw_parse(&data).unwrap();
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].pts_ms, 1_000);
        let rows = vobsub_rle_decode(&packets[0].rle).unwrap();
        assert_eq!(rows, vec![vec![2u8, 2, 2]]);
    }

    // -- presentation sequence ----------------------------------------------

    fn sup_fixture() -> Vec<u8> {
        let mut data = b"SP".to_vec();
        data.extend_from_slice(&90_000u64.to_le_bytes());
        data.extend_from_slice(&[0x00, 0x00]);
        data.extend_from_slice(&31u32.to_be_bytes());
        data.extend_from_slice(&12u32.to_be_bytes());
        data.extend_from_slice(&90u16.to_be_bytes()); // delay: 1024 ms
        data.extend_from_slice(&[0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x01]);
        data.extend_from_slice(&[0x06, 0x00, 0x19, 0x00, 0x1C]);
        data.push(0x02); // stop display
        // Two fields of four pixels of colour two: a three-pixel run
        // (nibble 0xE) plus the fill-rest code (nibbles 0,0,0,2).
        data.extend_from_slice(&[0xE0, 0x00, 0x20, 0xE0, 0x00, 0x20]);
        data
    }

    #[test]
    fn sup_unit_fixture() {
        let pics = sup_parse(&sup_fixture()).unwrap();
        assert_eq!(pics.len(), 1);
        assert_eq!(pics[0].start_ms, 1_000);
        assert_eq!(pics[0].end_ms, 2_024);
        assert_eq!((pics[0].x, pics[0].y, pics[0].width, pics[0].height), (0, 0, 4, 2));
        assert_eq!(pics[0].bitmap, vec![2; 8]);
    }

    #[test]
    fn sup_skips_malformed_units() {
        let mut data = b"SP".to_vec();
        data.extend_from_slice(&[0xFF; 8]);
        // Unit size 3 is below the ten-byte minimum: the block is skipped.
        data.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00]);
        let pics = sup_parse(&data).unwrap();
        assert!(pics.is_empty());
    }

    // -- CEA-608 ------------------------------------------------------------

    #[test]
    fn cea608_popon_caption() {
        // PAC (row 15, white), the text "HI", then end of caption.
        let packets = vec![
            (vec![0x14, 0x40, 0x48, 0x49], 1_000),
            (vec![0x14, 0x2F], 2_000),
        ];
        let cues = cea608_decode_channel(&packets, 1);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].start_ms, 2_000);
        assert_eq!(cues[0].end_ms, 2_001);
        assert_eq!(cues[0].channel, 1);
        assert_eq!(cues[0].rows, vec!["HI".to_string()]);
    }

    #[test]
    fn cea608_rollup_lines() {
        let packets = vec![
            (vec![0x14, 0x25], 1_000), // roll up two rows, channel 1
            (vec![0x41, 0x42], 1_100), // "AB"
            (vec![0x14, 0x2D], 1_200), // carriage return
            (vec![0x43, 0x44], 1_300), // "CD"
            (vec![0x14, 0x2D], 1_400), // carriage return rolls the screen
        ];
        let cues = cea608_decode_channel(&packets, 1);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_ms, 1_200);
        assert_eq!(cues[0].end_ms, 1_400);
        assert_eq!(cues[0].rows, vec!["AB".to_string(), "CD".to_string()]);
        assert_eq!(cues[1].start_ms, 1_400);
        assert_eq!(cues[1].rows, vec!["CD".to_string()]);
    }

    #[test]
    fn cea608_ignores_other_channel() {
        let packets = vec![
            (vec![0x14, 0x40, 0x48, 0x49], 1_000),
            (vec![0x14, 0x2F], 2_000),
        ];
        let cues = cea608_decode_channel(&packets, 2);
        assert!(cues.is_empty());
    }

    #[test]
    fn cea608_color_names() {
        assert_eq!(cea608_color_name(0), "white");
        assert_eq!(cea608_color_name(5), "yellow");
        assert_eq!(cea608_color_name(9), "transparent");
        assert_eq!(cea608_color_name(200), "white");
    }

    // -- CEA-708 ------------------------------------------------------------

    #[test]
    fn cea708_window_text() {
        // Define window 0 (visible, one row, twenty columns), then "HI".
        let mut block = vec![0x98u8, 0x20, 0x00, 0x00, 0x00, 0x13, 0x00];
        block.extend_from_slice(b"HI");
        let mut packet1 = vec![0x20 | block.len() as u8];
        packet1.extend_from_slice(&block);
        let packet2 = vec![0x21u8, b'!'];
        let cues = cea708_decode(&[(packet1, 1_000, 1), (packet2, 3_000, 1)]);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_ms, 1_000);
        assert_eq!(cues[0].end_ms, 3_000);
        assert_eq!(cues[0].service, 1);
        assert_eq!(cues[0].text, "HI");
        assert_eq!(cues[1].start_ms, 3_000);
        assert_eq!(cues[1].text, "HI!");
    }

    #[test]
    fn cea708_pen_attributes_and_colour() {
        // Define window 0, consume a pen-attributes command, set the pen
        // colour to red, then write "HI": the cue carries the pen colour.
        let mut block = vec![0x98u8, 0x20, 0x00, 0x00, 0x00, 0x13, 0x00];
        block.extend_from_slice(&[0x90, 0x15, 0x00]);
        block.extend_from_slice(&[0x91, 0xFF, 0x00, 0x00]);
        block.extend_from_slice(b"HI");
        let mut packet = vec![0x20 | block.len() as u8];
        packet.extend_from_slice(&block);
        let cues = cea708_decode(&[(packet, 1_000, 1)]);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "HI");
        assert_eq!(cues[0].color, 0xFF_0000);
    }

    #[test]
    fn cea708_window_justification() {
        // Window 0: one visible row of twenty columns.
        let define = [0x98u8, 0x20, 0x00, 0x00, 0x00, 0x13, 0x00];
        let mut block = define.to_vec();
        block.extend_from_slice(&[0x97, 0x00, 0x00, 0x01, 0x00]); // right justify
        block.extend_from_slice(b"HI");
        let mut packet = vec![0x20 | block.len() as u8];
        packet.extend_from_slice(&block);
        let cues = cea708_decode(&[(packet, 1_000, 1)]);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "                  HI");

        let mut block = define.to_vec();
        block.extend_from_slice(&[0x97, 0x00, 0x00, 0x02, 0x00]); // centre justify
        block.extend_from_slice(b"HI");
        let mut packet = vec![0x20 | block.len() as u8];
        packet.extend_from_slice(&block);
        let cues = cea708_decode(&[(packet, 1_000, 1)]);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "         HI");

        let mut block = define.to_vec();
        block.extend_from_slice(&[0x97, 0x00, 0x00, 0x03, 0x00]); // full justify
        block.extend_from_slice(b"AA BB");
        let mut packet = vec![0x20 | block.len() as u8];
        packet.extend_from_slice(&block);
        let cues = cea708_decode(&[(packet, 1_000, 1)]);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "AA                BB");
    }

    // -- SRT and WebVTT -------------------------------------------------------

    #[test]
    fn srt_round_trip() {
        let cues = vec![
            cue(0, 1_500, "Hello there"),
            cue(2_000, 3_750, "Second line\nstill second"),
            cue(3_661_000, 3_662_000, "Late cue"),
        ];
        let text = srt_render(&cues);
        assert!(text.contains("00:00:00,000 --> 00:00:01,500"));
        assert!(text.contains("01:01:01,000 --> 01:01:02,000"));
        let parsed = srt_parse(&text).unwrap();
        assert_eq!(parsed, cues);
    }

    #[test]
    fn vtt_round_trip() {
        let cues = vec![
            cue(1_000, 4_000, "Web captions"),
            cue(5_000, 6_000, "More"),
        ];
        let text = vtt_render(&cues);
        assert!(text.starts_with("WEBVTT\n\n"));
        assert!(text.contains("00:00:01.000 --> 00:00:04.000"));
        let parsed = vtt_parse(&text).unwrap();
        assert_eq!(parsed, cues);
    }

    #[test]
    fn parse_subtitle_text_without_timestamps() {
        let parsed = parse_subtitle_text("just some text\n\nmore text").unwrap();
        assert!(parsed.is_empty());
    }

    #[test]
    fn parse_timestamp_field_forms() {
        assert_eq!(parse_timestamp_field("00:00:01,500"), Some(1_500));
        assert_eq!(parse_timestamp_field("00:00:01.500"), Some(1_500));
        assert_eq!(parse_timestamp_field("00:00:01:500"), Some(1_500));
        assert_eq!(parse_timestamp_field("00:00:01"), Some(1_000));
        assert_eq!(parse_timestamp_field("1"), None);
        assert_eq!(parse_timestamp_field("xx:yy"), None);
    }

    // -- tx3g ----------------------------------------------------------------

    #[test]
    fn tx3g_round_trip() {
        let runs = vec![
            Tx3gRun {
                style: Tx3gStyleRecord {
                    style_flags: 1,
                    text_color: 0x00FF_FFFF,
                    font_size: 32,
                },
                box_record: Tx3gBoxRecord::default(),
                text: "plain".to_string(),
            },
            Tx3gRun {
                style: Tx3gStyleRecord {
                    style_flags: 6,
                    text_color: 0xFF_CC_00,
                    font_size: 24,
                },
                box_record: Tx3gBoxRecord {
                    top: 1,
                    left: 2,
                    bottom: 3,
                    right: 4,
                },
                text: "styled ünicode".to_string(),
            },
        ];
        let sample = tx3g_render(&runs);
        let parsed = tx3g_parse(&sample).unwrap();
        assert_eq!(parsed, runs);
    }

    #[test]
    fn tx3g_truncated_sample_errors() {
        assert!(tx3g_parse(&[0x00; 10]).is_err());
        let mut sample = tx3g_render(&[Tx3gRun {
            style: Tx3gStyleRecord::default(),
            box_record: Tx3gBoxRecord::default(),
            text: "abc".to_string(),
        }]);
        sample.truncate(sample.len() - 1);
        assert!(tx3g_parse(&sample).is_err());
    }

    #[test]
    fn tx3g_render_cues_one_sample_per_cue() {
        let cues = vec![cue(0, 1_000, "one"), cue(1_000, 2_000, "two")];
        let style = Tx3gStyleRecord {
            style_flags: 0,
            text_color: 0x00FF_FFFF,
            font_size: 32,
        };
        let samples = tx3g_render_cues(&cues, &style, &Tx3gBoxRecord::default());
        assert_eq!(samples.len(), 2);
        for (sample, expected) in samples.iter().zip(["one", "two"]) {
            let runs = tx3g_parse(sample).unwrap();
            assert_eq!(runs.len(), 1);
            assert_eq!(runs[0].text, expected);
            assert_eq!(runs[0].style, style);
        }
    }

    // -- boundary verifier ---------------------------------------------------

    #[test]
    fn boundaries_clean_passes() {
        let entries = vec![
            TimingEntry {
                start_ms: 0,
                end_ms: 60_000,
                label: "Episode 1".to_string(),
            },
            TimingEntry {
                start_ms: 60_000,
                end_ms: 120_000,
                label: "Episode 2".to_string(),
            },
        ];
        assert!(verify_boundaries(&entries, Some(60_000), 500).is_empty());
    }

    #[test]
    fn boundaries_detect_defects() {
        let entries = vec![
            TimingEntry {
                start_ms: 0,
                end_ms: 60_000,
                label: "Episode 1 Part 1".to_string(),
            },
            TimingEntry {
                start_ms: 60_000,
                end_ms: 90_000,
                label: "Episode 1 Part 2".to_string(),
            },
            TimingEntry {
                start_ms: 80_000,
                end_ms: 140_000,
                label: "Episode 2".to_string(),
            },
            TimingEntry {
                start_ms: 140_000,
                end_ms: 140_000,
                label: "Episode 3".to_string(),
            },
            TimingEntry {
                start_ms: 100_000,
                end_ms: 200_000,
                label: "Episode 4".to_string(),
            },
        ];
        let issues = verify_boundaries(&entries, Some(60_000), 500);
        let kinds: Vec<&str> = issues.iter().map(|i| i.kind).collect();
        assert!(kinds.contains(&"episode-split"));
        assert!(kinds.contains(&"duration-tolerance"));
        assert!(kinds.contains(&"overlap"));
        assert!(kinds.contains(&"empty"));
        assert!(kinds.contains(&"non-monotonic"));
    }

    #[test]
    fn normalize_label_strips_part_counters() {
        assert_eq!(
            normalize_label("Episode 5 Part 1"),
            normalize_label("Episode 5 Part 2")
        );
        assert_eq!(normalize_label("Disc 1"), normalize_label("Disc 2"));
        assert_eq!(normalize_label("Show (2)"), normalize_label("Show (3)"));
        assert_eq!(
            normalize_label("Part 1 of 2"),
            normalize_label("Part 2 of 2")
        );
        assert_ne!(normalize_label("Episode 5"), normalize_label("Episode 6"));
        assert_eq!(normalize_label("Episode 5"), "episode 5");
    }

    #[test]
    fn parse_timing_text_both_forms() {
        let text = "# comment\n00:01:00:000 00:02:00:000 Episode 1\n60000 120000 Episode 2\n";
        let entries = parse_timing_text(text).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].start_ms, 60_000);
        assert_eq!(entries[0].end_ms, 120_000);
        assert_eq!(entries[0].label, "Episode 1");
        assert_eq!(entries[1].start_ms, 60_000);
        assert_eq!(entries[1].end_ms, 120_000);
        assert_eq!(entries[1].label, "Episode 2");
    }

    #[test]
    fn parse_timing_text_default_label_and_errors() {
        let entries = parse_timing_text("0 60000\n").unwrap();
        assert_eq!(entries[0].label, "Chapter 1");
        assert!(parse_timing_text("only-one-field\n").is_err());
        assert!(parse_timing_text("not-a-time 60000\n").is_err());
    }

    // -- command line ----------------------------------------------------------

    #[test]
    fn cli_renders_srt_vtt_and_tx3g() {
        let json = r#"[{"start_ms":0,"end_ms":1500,"text":"Hello"},{"start_ms":2000,"end_ms":3000,"text":"World"}]"#;
        let path = write_scratch("render", "cues.json", json.as_bytes());
        let out = cli(&args(&["--render", &path, "--format", "srt"])).unwrap();
        assert!(out.contains("00:00:00,000 --> 00:00:01,500"));
        assert!(out.contains("Hello"));
        let out = cli(&args(&["--render", &path, "--format", "vtt"])).unwrap();
        assert!(out.starts_with("WEBVTT"));
        let out = cli(&args(&["--render", &path, "--format", "tx3g"])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["format"], "tx3g");
        assert_eq!(value["samples"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn cli_chapters_reports_issues() {
        let text = "0 60000 Episode 1 Part 1\n60000 90000 Episode 1 Part 2\n";
        let path = write_scratch("chapters", "chapters.txt", text.as_bytes());
        let out = cli(&args(&[
            "--chapters",
            &path,
            "--expected",
            "60000",
            "--tolerance",
            "500",
        ]))
        .unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["entries"], 2);
        let kinds: Vec<String> = value["issues"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["kind"].as_str().unwrap().to_string())
            .collect();
        assert!(kinds.contains(&"duration-tolerance".to_string()));
        assert!(kinds.contains(&"episode-split".to_string()));
    }

    #[test]
    fn cli_decodes_cea608() {
        let text = "14404849@1000\n142F@2000\n";
        let path = write_scratch("cc", "cc.txt", text.as_bytes());
        let out = cli(&args(&["--cc", &path, "--channel", "1"])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "cea608");
        let cues = value["cues"].as_array().unwrap();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0]["rows"][0], "HI");
        assert_eq!(cues[0]["start_ms"], 2000);
    }

    #[test]
    fn cli_decodes_cea708() {
        let text = "29982000000013004849@1000\n2121@3000\n";
        let path = write_scratch("cc", "dtv.txt", text.as_bytes());
        let out = cli(&args(&["--cc", &path, "--dtv", "--service", "1"])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "cea708");
        let cues = value["cues"].as_array().unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0]["text"], "HI");
        assert_eq!(cues[1]["text"], "HI!");
    }

    #[test]
    fn cli_converts_srt_to_vtt() {
        let text = "1\n00:00:01,000 --> 00:00:02,000\nConverted\n";
        let path = write_scratch("subs", "sample.srt", text.as_bytes());
        let out = cli(&args(&["--subtitles", &path, "--format", "vtt"])).unwrap();
        assert!(out.starts_with("WEBVTT"));
        assert!(out.contains("00:00:01.000 --> 00:00:02.000"));
        assert!(out.contains("Converted"));
    }

    #[test]
    fn cli_parses_presentation_sequence() {
        let path = write_scratch("subs", "sample.sup", &sup_fixture());
        let out = cli(&args(&["--subtitles", &path])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "presentation-sequence");
        let pics = value["subpictures"].as_array().unwrap();
        assert_eq!(pics.len(), 1);
        assert_eq!(pics[0]["start_ms"], 1000);
        assert_eq!(pics[0]["end_ms"], 2024);
        assert_eq!(pics[0]["width"], 4);
        assert_eq!(pics[0]["height"], 2);
    }

    #[test]
    fn cli_parses_vobsub_index() {
        let text = "00:00:10:000 filepos: 0000A000\n";
        let path = write_scratch("subs", "sample.idx", text.as_bytes());
        let out = cli(&args(&["--subtitles", &path])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "vobsub-index");
        assert_eq!(value["entries"][0]["start_ms"], 10_000);
        assert_eq!(value["entries"][0]["filepos"], 0xA000);
    }

    #[test]
    fn cli_scans_mpeg_ps() {
        let mut data = Vec::new();
        // One private-stream PES packet carrying the subpicture fixture.
        let payload = spu_fixture();
        data.extend_from_slice(&[0x00, 0x00, 0x01, 0xBD]);
        let pes_len = (3 + 5 + payload.len()) as u16;
        data.extend_from_slice(&pes_len.to_be_bytes());
        data.extend_from_slice(&[0x80, 0x80, 0x05]);
        data.extend_from_slice(&encode_pts(90_000));
        data.extend_from_slice(&payload);
        let path = write_scratch("subs", "sample.mpg", &data);
        let out = cli(&args(&["--subtitles", &path])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "mpeg-ps");
        let packets = value["packets"].as_array().unwrap();
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0]["pts_ms"], 1000);
        let pics = packets[0]["subpictures"].as_array().unwrap();
        assert_eq!(pics.len(), 1);
        assert_eq!(pics[0]["width"], 4);
    }

    #[test]
    fn cli_unknown_verb_errors() {
        assert!(cli(&args(&["--nope"])).is_err());
        assert!(cli(&Vec::new()).is_err());
    }
}