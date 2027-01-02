//! DVD-Video VTS_IFO program-chain navigation and subpicture decoding.
//!
//! Owned, pure-Rust implementations of the disc-navigation surfaces this
//! library needs, with no external programs and no `unsafe`:
//!
//! * a VTS_IFO parser that walks the VTS_PGCIT into program-chain information
//!   tables: program chains (chapter-to-cell maps), cell playback information
//!   (durations and sector spans), multi-angle interleaved cell selection and
//!   seamless-branching chapter maps;
//! * a sixteen-entry color lookup table holding YCbCr entries that convert to
//!   8-bit RGB for compositing subpicture and menu graphics;
//! * a DVD subpicture unit (SPU) decoder: the display-control command chain
//!   with highlight and alpha controls, and the two-field interlaced
//!   run-length bitmap decoder for two-bit and eight-bit colour.
//!
//! The program-chain byte layout follows the published DVD-Video VTS IFO
//! structure: the VTS_PGCIT sector pointer sits at IFO offset 0xCC, the table
//! holds the program-chain count at its offset 0 and eight-byte search
//! pointers from offset 8 with the chain offset at pointer offset 4. Each
//! program chain carries the program count at offset 0x02, the cell count at
//! 0x03 and table offsets at 0xE6 (program map), 0xE8 (cell playback
//! information) and 0xEA (cell position information). Cell playback entries
//! are twenty-four bytes: a condition byte whose upper nibble marks normal
//! cells and angle-block first, middle and last cells, a BCD playback time
//! whose frame byte top bits carry the frame rate, and first/last sector
//! numbers. The subpicture run-length decoder, the display-control command
//! chain and the interlaced field layout follow the published DVD subpicture
//! format.

// ---------------------------------------------------------------------------
// Byte-level helpers.
// ---------------------------------------------------------------------------

fn be_u16(bytes: &[u8], off: usize) -> Result<u16, String> {
    if off + 2 > bytes.len() {
        return Err(format!("IFO read out of bounds at 0x{off:X}"));
    }
    Ok(u16::from_be_bytes([bytes[off], bytes[off + 1]]))
}

fn be_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > bytes.len() {
        return Err(format!("IFO read out of bounds at 0x{off:X}"));
    }
    Ok(u32::from_be_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ]))
}

/// Decode one BCD byte into its decimal value.
fn bcd(byte: u8) -> u8 {
    (byte >> 4) * 10 + (byte & 15)
}

// ---------------------------------------------------------------------------
// Color lookup table.
// ---------------------------------------------------------------------------

/// Convert one YCbCr triplet to 8-bit RGB using the standard digital-video
/// luma/chroma weights, clamped to the display range.
pub fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let y = y as f64;
    let cb = cb as f64 - 128.0;
    let cr = cr as f64 - 128.0;
    let r = y + 1.402 * cr;
    let g = y - 0.344136 * cb - 0.714136 * cr;
    let b = y + 1.772 * cb;
    [clamp8(r), clamp8(g), clamp8(b)]
}

fn clamp8(value: f64) -> u8 {
    let clamped = value.clamp(0.0, 255.0);
    (clamped + 0.5) as u8
}

/// A sixteen-entry color lookup table. Each entry holds a YCbCr triplet in
/// the digital-video color encoding; the table converts entries to 8-bit RGB
/// for compositing. Pixel color values select table entries through a
/// subpicture control-sequence colormap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clut {
    entries: [[u8; 3]; 16],
}

impl Clut {
    /// Build a table from sixteen `[Y, Cb, Cr]` entries.
    pub fn new(entries: [[u8; 3]; 16]) -> Self {
        Self { entries }
    }

    /// Build a table from forty-eight bytes of `[Y, Cb, Cr]` triplets.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 48 {
            return Err(format!(
                "color lookup table needs 48 bytes, got {}",
                data.len()
            ));
        }
        let mut entries = [[0u8; 3]; 16];
        for (slot, entry) in entries.iter_mut().enumerate() {
            *entry = [data[slot * 3], data[slot * 3 + 1], data[slot * 3 + 2]];
        }
        Ok(Self { entries })
    }

    /// The YCbCr entry at `index`, which must be below sixteen.
    pub fn ycbcr(&self, index: usize) -> Result<[u8; 3], String> {
        self.entries
            .get(index)
            .copied()
            .ok_or_else(|| format!("color lookup table index {index} out of range"))
    }

    /// The RGB conversion of the YCbCr entry at `index`.
    pub fn rgb(&self, index: usize) -> Result<[u8; 3], String> {
        let entry = self.ycbcr(index)?;
        Ok(ycbcr_to_rgb(entry[0], entry[1], entry[2]))
    }

    /// Every entry converted to RGB, in table order.
    pub fn to_rgb(&self) -> Vec<[u8; 3]> {
        self.entries
            .iter()
            .map(|e| ycbcr_to_rgb(e[0], e[1], e[2]))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Cell roles and cell playback information.
// ---------------------------------------------------------------------------

/// The role a cell plays in the program chain, read from the upper nibble of
/// its cell playback condition byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellRole {
    /// An ordinary cell played once in sequence.
    Normal,
    /// The first cell of an interleaved multi-angle block.
    AngleFirst,
    /// A middle cell of an interleaved multi-angle block.
    AngleMiddle,
    /// The last cell of an interleaved multi-angle block.
    AngleLast,
    /// A seamless-branching cell: any other marker value.
    Branch,
}

/// One cell playback information entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellInfo {
    /// Zero-based position of the cell in the program chain.
    pub index: usize,
    /// The raw condition byte; its upper nibble selects the cell role.
    pub condition: u8,
    /// The role derived from the condition byte's upper nibble.
    pub role: CellRole,
    /// Playback duration in frames at the cell's own frame rate.
    pub duration_frames: u64,
    /// Frame rate implied by the playback time's frame byte: 25 for the
    /// 25 Hz encoding, 30 otherwise.
    pub frame_rate: u8,
    /// First sector the cell occupies.
    pub first_sector: u32,
    /// Last sector the cell occupies.
    pub last_sector: u32,
    /// The full twenty-four-byte entry as stored.
    pub raw: [u8; 24],
}

fn cell_role(condition: u8) -> CellRole {
    match condition >> 4 {
        0x0 => CellRole::Normal,
        0x5 => CellRole::AngleFirst,
        0x9 => CellRole::AngleMiddle,
        0xd => CellRole::AngleLast,
        _ => CellRole::Branch,
    }
}

fn parse_cell(bytes: &[u8], base: usize, index: usize) -> Result<CellInfo, String> {
    let end = base + 24;
    if end > bytes.len() {
        return Err(format!("cell playback entry out of bounds at 0x{base:X}"));
    }
    let raw: [u8; 24] = bytes[base..end].try_into().expect("twenty-four byte slice");
    let condition = raw[0];
    let frame_byte = raw[7];
    let frame_rate = if frame_byte >> 6 == 1 { 25 } else { 30 };
    let duration_frames = u64::from(frame_rate)
        * (u64::from(bcd(raw[4])) * 3600
            + u64::from(bcd(raw[5])) * 60
            + u64::from(bcd(raw[6])))
        + u64::from(bcd(frame_byte & 0x3F));
    let first_sector = u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let last_sector = u32::from_be_bytes([raw[20], raw[21], raw[22], raw[23]]);
    if last_sector < first_sector {
        return Err(format!("cell {index} sector span runs backwards"));
    }
    Ok(CellInfo {
        index,
        condition,
        role: cell_role(condition),
        duration_frames,
        frame_rate,
        first_sector,
        last_sector,
        raw,
    })
}

// ---------------------------------------------------------------------------
// Program chains.
// ---------------------------------------------------------------------------

/// One entry of the seamless-branching chapter map: a program (chapter) and
/// the cell it starts on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chapter {
    /// Program number within the chain, one-based.
    pub number: u8,
    /// Zero-based index of the cell the chapter starts on.
    pub start_cell: usize,
    /// First sector of the starting cell.
    pub start_sector: u32,
    /// Playback frame offset of the chapter start on the feature path.
    pub start_frame: u64,
    /// Frames the chapter spans on the feature path.
    pub frame_count: u64,
}

/// One interleaved multi-angle block: the consecutive cells that carry the
/// same scene in each angle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AngleBlock {
    /// Zero-based index of the block's first cell.
    pub start_cell: usize,
    /// Zero-based indices of the block's cells, first through last.
    pub cells: Vec<usize>,
}

/// A parsed program chain (VTS_PGC).
#[derive(Clone, Debug)]
pub struct PgcInfo {
    program_count: usize,
    cells: Vec<CellInfo>,
    program_map: Vec<u8>,
}

impl PgcInfo {
    /// Number of programs (chapters) the chain describes.
    pub fn program_count(&self) -> usize {
        self.program_count
    }

    /// Number of cells in the chain.
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Every cell playback entry, in chain order.
    pub fn cells(&self) -> &[CellInfo] {
        &self.cells
    }

    /// One cell by zero-based index.
    pub fn cell(&self, index: usize) -> Result<&CellInfo, String> {
        self.cells
            .get(index)
            .ok_or_else(|| format!("cell {index} out of range"))
    }

    /// The program map: one-based starting cell number per program. An empty
    /// slice means the chain carries no program map.
    pub fn program_map(&self) -> &[u8] {
        &self.program_map
    }

    /// Cells whose condition marker is outside the normal and angle set; these
    /// are the seamless-branching cells of the chain.
    pub fn branch_cells(&self) -> Vec<usize> {
        self.cells
            .iter()
            .filter(|c| c.role == CellRole::Branch)
            .map(|c| c.index)
            .collect()
    }

    /// The interleaved multi-angle blocks, each a run of an angle-first cell
    /// followed by middle cells and an angle-last cell.
    pub fn angle_blocks(&self) -> Vec<AngleBlock> {
        let mut blocks = Vec::new();
        let mut i = 0;
        while i < self.cells.len() {
            if self.cells[i].role != CellRole::AngleFirst {
                i += 1;
                continue;
            }
            let start = i;
            let mut cells = vec![i];
            i += 1;
            while i < self.cells.len()
                && (self.cells[i].role == CellRole::AngleMiddle
                    || self.cells[i].role == CellRole::AngleLast)
            {
                cells.push(i);
                i += 1;
                if self.cells[i - 1].role == CellRole::AngleLast {
                    break;
                }
            }
            blocks.push(AngleBlock {
                start_cell: start,
                cells,
            });
        }
        blocks
    }

    /// The cells played for one angle, one-based angle number: ordinary and
    /// branching cells plus the selected cell of every angle block. A block
    /// shorter than the requested angle is an error.
    pub fn cells_for_angle(&self, angle: usize) -> Result<Vec<usize>, String> {
        if angle == 0 {
            return Err("angle numbers start at one".to_string());
        }
        let mut path = Vec::new();
        let mut i = 0;
        while i < self.cells.len() {
            match self.cells[i].role {
                CellRole::Normal | CellRole::Branch => {
                    path.push(i);
                    i += 1;
                }
                CellRole::AngleFirst => {
                    let block = self.collect_block(i)?;
                    let selected = block.get(angle - 1).ok_or_else(|| {
                        format!(
                            "angle {angle} exceeds the {}-cell block at cell {}",
                            block.len(),
                            i + 1
                        )
                    })?;
                    path.push(*selected);
                    i = block[block.len() - 1] + 1;
                }
                _ => return Err(format!("angle cell at {} lacks a block start", i + 1)),
            }
        }
        Ok(path)
    }

    /// The feature playback path: ordinary and branching cells plus the first
    /// cell of every angle block, since the angles share one movie-clock slot.
    pub fn playback_path(&self) -> Result<Vec<usize>, String> {
        self.cells_for_angle(1)
    }

    /// The seamless-branching chapter map: each program's starting cell, its
    /// first sector and its frame span along the feature path.
    pub fn chapters(&self) -> Result<Vec<Chapter>, String> {
        if self.program_map.is_empty() {
            return Err("program chain carries no program map".to_string());
        }
        if self.program_map.len() != self.program_count {
            return Err(format!(
                "program map holds {} entries for {} programs",
                self.program_map.len(),
                self.program_count
            ));
        }
        let path = self.playback_path()?;
        let mut frames = 0u64;
        let mut frame_at_cell = std::collections::HashMap::new();
        for &index in &path {
            frame_at_cell.insert(index, frames);
            frames += self.cells[index].duration_frames;
        }
        let mut starts: Vec<(u8, usize, u64)> = Vec::new();
        for (program, &start_cell) in self.program_map.iter().enumerate() {
            if start_cell == 0 {
                return Err(format!("program {} has no starting cell", program + 1));
            }
            let index = start_cell as usize - 1;
            let frame = *frame_at_cell.get(&index).ok_or_else(|| {
                format!("program {} starts off the feature path", program + 1)
            })?;
            starts.push((program as u8 + 1, index, frame));
        }
        if starts.first().map(|s| s.1) != Some(0) {
            return Err("chapter map does not start at the first cell".to_string());
        }
        let mut chapters = Vec::with_capacity(starts.len());
        for (n, (number, start, frame)) in starts.iter().enumerate() {
            let end = if n + 1 < starts.len() {
                starts[n + 1].2
            } else {
                frames
            };
            chapters.push(Chapter {
                number: *number,
                start_cell: *start,
                start_sector: self.cells[*start].first_sector,
                start_frame: *frame,
                frame_count: end - frame,
            });
        }
        Ok(chapters)
    }

    /// Gather one angle block starting at `first`, validating that the middle
    /// and last cells all carry the first cell's duration.
    fn collect_block(&self, first: usize) -> Result<Vec<usize>, String> {
        let duration = self.cells[first].duration_frames;
        let mut cells = vec![first];
        let mut i = first + 1;
        loop {
            if i >= self.cells.len() {
                return Err(format!("angle block at cell {} never closes", first + 1));
            }
            match self.cells[i].role {
                CellRole::AngleMiddle => {
                    if self.cells[i].duration_frames != duration {
                        return Err(format!(
                            "angle block at cell {} mixes durations",
                            first + 1
                        ));
                    }
                    cells.push(i);
                    i += 1;
                }
                CellRole::AngleLast => {
                    if self.cells[i].duration_frames != duration {
                        return Err(format!(
                            "angle block at cell {} mixes durations",
                            first + 1
                        ));
                    }
                    cells.push(i);
                    break;
                }
                _ => {
                    return Err(format!(
                        "angle block at cell {} closes with a non-angle cell",
                        first + 1
                    ));
                }
            }
        }
        Ok(cells)
    }
}

fn parse_pgc(bytes: &[u8], base: usize) -> Result<PgcInfo, String> {
    if base + 0xEC > bytes.len() {
        return Err(format!("program chain header out of bounds at 0x{base:X}"));
    }
    let program_count = usize::from(bytes[base + 2]);
    let cell_count = usize::from(bytes[base + 3]);
    let program_map_off = be_u16(bytes, base + 0xE6)? as usize;
    let cell_table_off = be_u16(bytes, base + 0xE8)? as usize;

    let mut program_map = Vec::new();
    if program_map_off != 0 {
        let map_base = base + program_map_off;
        if map_base + program_count > bytes.len() {
            return Err(format!("program map out of bounds at 0x{map_base:X}"));
        }
        program_map.extend_from_slice(&bytes[map_base..map_base + program_count]);
    }

    let mut cells = Vec::with_capacity(cell_count);
    if cell_count > 0 {
        if cell_table_off == 0 {
            return Err(format!(
                "program chain at 0x{base:X} has {cell_count} cells but no cell table"
            ));
        }
        let table_base = base + cell_table_off;
        for index in 0..cell_count {
            cells.push(parse_cell(bytes, table_base + 24 * index, index)?);
        }
    }

    Ok(PgcInfo {
        program_count,
        cells,
        program_map,
    })
}

// ---------------------------------------------------------------------------
// VTS_IFO.
// ---------------------------------------------------------------------------

/// A parsed VTS_IFO: the program chains of one video title set.
#[derive(Clone, Debug)]
pub struct VtsIfo {
    pgcs: Vec<PgcInfo>,
}

impl VtsIfo {
    /// Parse a VTS_XX_0.IFO image. The VTS_PGCIT sector pointer is read from
    /// IFO offset 0xCC; a zero pointer yields an image with no chains.
    pub fn parse(bytes: &[u8]) -> Result<VtsIfo, String> {
        if bytes.len() < 2048 || &bytes[0..12] != b"DVDVIDEO-VTS" {
            return Err("invalid VTS IFO magic".to_string());
        }
        let pgcit_sector = be_u32(bytes, 0xCC)? as usize;
        let mut pgcs = Vec::new();
        if pgcit_sector > 0 {
            let pgcit_base = pgcit_sector * 2048;
            if pgcit_base + 8 > bytes.len() {
                return Err(format!("VTS_PGCIT out of bounds at sector {pgcit_sector}"));
            }
            let count = be_u16(bytes, pgcit_base)? as usize;
            for i in 0..count {
                let srp = pgcit_base + 8 + i * 8;
                if srp + 8 > bytes.len() {
                    return Err(format!(
                        "VTS_PGCIT search pointer out of bounds at 0x{srp:X}"
                    ));
                }
                let pgc_rel = be_u32(bytes, srp + 4)? as usize;
                let pgc_base = pgcit_base + pgc_rel;
                if pgc_base >= bytes.len() {
                    return Err(format!("program chain {} points past end of image", i + 1));
                }
                pgcs.push(parse_pgc(bytes, pgc_base)?);
            }
        }
        Ok(VtsIfo { pgcs })
    }

    /// Number of program chains in the image.
    pub fn pgc_count(&self) -> usize {
        self.pgcs.len()
    }

    /// Every program chain, in table order.
    pub fn pgcs(&self) -> &[PgcInfo] {
        &self.pgcs
    }

    /// One program chain by zero-based index.
    pub fn pgc(&self, index: usize) -> Result<&PgcInfo, String> {
        self.pgcs
            .get(index)
            .ok_or_else(|| format!("program chain {index} out of range"))
    }
}

// ---------------------------------------------------------------------------
// Subpicture unit (SPU) decoding.
// ---------------------------------------------------------------------------

/// A big-endian, most-significant-bit-first bit reader for subpicture RLE.
struct BitReader<'a> {
    data: &'a [u8],
    bit_len: usize,
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], bit_len: usize) -> Self {
        Self {
            data,
            bit_len,
            pos: 0,
        }
    }

    fn get_bits1(&mut self) -> Result<u32, String> {
        if self.pos >= self.bit_len {
            return Err("Truncated subpicture run".into());
        }
        let byte = self.data[self.pos >> 3];
        let bit = ((byte >> (7 - (self.pos & 7))) & 1) as u32;
        self.pos += 1;
        Ok(bit)
    }

    fn get_bits(&mut self, n: usize) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bits1()?;
        }
        Ok(v)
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

/// Decode one two-bit-colour run.
///
/// Nibbles are consumed while the accumulated value stays below the growing
/// threshold; the low two bits are the color index and a value below four is
/// the "fill the rest of the line" code (reported as `i64::MAX`).
fn decode_run_2bit(gb: &mut BitReader) -> Result<(i64, u8), String> {
    let mut v: u32 = 0;
    let mut t: u32 = 1;
    while v < t && t <= 0x40 {
        v = (v << 4) | gb.get_bits(4)?;
        t <<= 2;
    }
    let color = (v & 3) as u8;
    if v < 4 {
        Ok((i64::MAX, color))
    } else {
        Ok(((v >> 2) as i64, color))
    }
}

/// Decode one eight-bit-colour run.
///
/// A run flag, a color-width selector and the color are read first; the run
/// length then follows one of three encodings, with a seven-bit zero meaning
/// "fill the rest of the line".
fn decode_run_8bit(gb: &mut BitReader) -> Result<(i64, u8), String> {
    let has_run = gb.get_bits1()?;
    let wide = gb.get_bits1()?;
    let color = gb.get_bits((2 + 6 * wide) as usize)? as u8;
    let len = if has_run == 1 {
        if gb.get_bits1()? == 1 {
            let l = gb.get_bits(7)?;
            if l == 0 {
                i64::MAX
            } else {
                l as i64 + 9
            }
        } else {
            gb.get_bits(3)? as i64 + 2
        }
    } else {
        1
    };
    Ok((len, color))
}

/// Decode one interlaced subpicture field into a color-index bitmap.
///
/// Rows fill left to right; when a row completes the reader byte-aligns and
/// advances to the next field row. `linesize` is the byte stride between field
/// rows in the deinterlaced destination (two bytes per pixel column here, so
/// the top field lands on even rows and the bottom field on odd rows).
fn decode_rle_field(
    bitmap: &mut [u8],
    linesize: usize,
    base: usize,
    w: usize,
    h: usize,
    data: &[u8],
    start: usize,
    is_8bit: bool,
) -> Result<(), String> {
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
        let (len, color) = if is_8bit {
            decode_run_8bit(&mut gb)?
        } else {
            decode_run_2bit(&mut gb)?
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

/// A decoded DVD subpicture unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpuSubPicture {
    /// Display start time in milliseconds, carried across control records.
    pub start_ms: u64,
    /// Display end time in milliseconds, carried across control records.
    pub end_ms: u64,
    /// The highlight control command marked this subpicture.
    pub highlighted: bool,
    /// Display area left edge in pixels.
    pub x: u32,
    /// Display area top edge in pixels.
    pub y: u32,
    /// Display area width in pixels.
    pub width: u32,
    /// Display area height in pixels.
    pub height: u32,
    /// Color-index bitmap, `width * height` bytes, row-major, deinterlaced.
    pub bitmap: Vec<u8>,
    /// The display area command signalled eight-bit color mode.
    pub is_8bit: bool,
    /// Color-table index per pixel color value, from the colormap command.
    pub colormap: [u8; 4],
    /// Alpha per pixel color value, from the alpha command.
    pub alpha: [u8; 4],
}

impl SpuSubPicture {
    /// Render DVD palette and four-bit opacity to straight RGBA pixels.
    pub fn paint_rgba(&self, clut: &Clut) -> Result<Vec<u8>, String> {
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("subpicture dimensions overflow")?;
        if self.bitmap.len() != expected {
            return Err("subpicture bitmap size does not match display area".into());
        }
        let mut pixels = Vec::with_capacity(expected.checked_mul(4).ok_or("subpicture image size overflow")?);
        for &value in &self.bitmap {
            let color = usize::from(value & 3);
            let opacity = self.alpha[color] * 17;
            let rgb = if opacity == 0 { [0, 0, 0] } else { clut.rgb(usize::from(self.colormap[color]))? };
            pixels.extend_from_slice(&[rgb[0], rgb[1], rgb[2], opacity]);
        }
        Ok(pixels)
    }

    /// Render the subpicture through a color table: each pixel's color value
    /// selects a table entry through the control-sequence colormap, the entry
    /// converts from YCbCr to RGB, and a pixel whose alpha is zero renders
    /// black.
    pub fn paint(&self, clut: &Clut) -> Vec<[u8; 3]> {
        let mut out = Vec::with_capacity(self.bitmap.len());
        for &value in &self.bitmap {
            let color = (value & 3) as usize;
            let entry = self.colormap[color] as usize;
            let rgb = clut.rgb(entry).unwrap_or([0, 0, 0]);
            if self.alpha[color] == 0 {
                out.push([0, 0, 0]);
            } else {
                out.push(rgb);
            }
        }
        out
    }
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
/// A packet whose first two bytes are zero uses four-byte offsets (high
/// density subpictures); otherwise two-byte offsets are used. The
/// display-control chain is walked record by record; each record that carries
/// a display area and pixel offsets yields one deinterlaced subpicture.
/// Timing comes from the record's two-byte date scaled to milliseconds, and
/// timing, highlight and display state carry forward to later records that do
/// not restate them.
pub fn parse_spu(data: &[u8]) -> Result<Vec<SpuSubPicture>, String> {
    if data.len() < 10 {
        return Err("subpicture packet too short".to_string());
    }
    let big = data[0] == 0 && data[1] == 0;
    let offset_size = if big { 4 } else { 2 };
    let size_at = if big { 2 } else { 0 };
    let size = read_offset(data, size_at, offset_size);
    if size > 0 && (size as usize) > data.len() {
        return Err("subpicture packet truncated".to_string());
    }
    let data = if size > 0 { &data[..size as usize] } else { data };
    let mut cmd_pos = read_offset(data, if big { 6 } else { 2 }, offset_size);
    let control_start = cmd_pos;
    let limit = data.len() as i64 - 2 - offset_size as i64;
    if cmd_pos < 0 || cmd_pos > limit {
        return Err("subpicture control offset out of range".to_string());
    }

    let mut colormap = [0u8; 4];
    let mut alpha = [0xFFu8; 4];
    let mut out: Vec<SpuSubPicture> = Vec::new();
    let mut carried_start: u64 = 0;
    let mut carried_end: u64 = 0;
    let mut carried_highlight = false;

    while cmd_pos > 0 && cmd_pos <= limit {
        let at = cmd_pos as usize;
        let date = ((data[at] as u32) << 8) | data[at + 1] as u32;
        let next = read_offset(data, at + 2, offset_size);
        let mut pos = at + 2 + offset_size;
        let mut start_ms: Option<u64> = None;
        let mut end_ms: Option<u64> = None;
        let mut highlighted = false;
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
                0x00 => highlighted = true,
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
                    pos += 256;
                }
                0xFF => break,
                _ => break,
            }
        }

        let start = start_ms.unwrap_or(carried_start);
        let end = end_ms.unwrap_or(carried_end);
        if end_ms.is_some() {
            if let Some(displayed) = out.last_mut() {
                if displayed.end_ms <= displayed.start_ms && end >= displayed.start_ms {
                    displayed.end_ms = end;
                }
            }
        }
        carried_start = start;
        carried_end = end;
        if highlighted {
            carried_highlight = true;
        }

        if offset1 >= 0 && offset2 >= 0 && x2 >= x1 && y2 >= y1 {
            let w = (x2 - x1 + 1) as usize;
            let h = (y2 - y1 + 1) as usize;
            if w > 0 && h > 1 {
                let mut bitmap = vec![0u8; w * h];
                // Field order varies. Stop at the next field or control area.
                let field = |start: i64, other: i64| {
                    let end = [other, control_start].into_iter().filter(|p| *p > start)
                        .min().map_or(data.len(), |p| p as usize);
                    &data[..end.min(data.len())]
                };
                decode_rle_field(
                    &mut bitmap,
                    w * 2,
                    0,
                    w,
                    (h + 1) / 2,
                    field(offset1, offset2),
                    offset1 as usize,
                    is_8bit,
                )?;
                decode_rle_field(
                    &mut bitmap,
                    w * 2,
                    w,
                    w,
                    h / 2,
                    field(offset2, offset1),
                    offset2 as usize,
                    is_8bit,
                )?;
                out.push(SpuSubPicture {
                    start_ms: start,
                    end_ms: end,
                    highlighted: carried_highlight,
                    x: x1.max(0) as u32,
                    y: y1.max(0) as u32,
                    width: w as u32,
                    height: h as u32,
                    bitmap,
                    is_8bit,
                    colormap,
                    alpha,
                });
            }
        }

        if next <= cmd_pos {
            break;
        }
        cmd_pos = next;
    }
    Ok(out)
}
