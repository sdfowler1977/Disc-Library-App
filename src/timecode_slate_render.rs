//! Drawing primitives for the timecode, slate and safe-area overlays.
//!
//! Everything here is drawn from the product's own code: a five-by-seven
//! bitmap face for words and a seven-segment face for the digits a timecode
//! is made of. Nothing is measured from a font file and nothing is read from
//! the host, so the same request always produces the same picture.
//!
//! Pictures hold full 16-bit samples (`0..=65535`) together with their source
//! bit depth and optional colour description so 8-, 10-, 12- and 16-bit
//! sources keep their precision end to end. Allocations use fallible
//! reservation and consult the active R16 memory budget outside YOLO mode.

use super::R;

/// The glyphs of the built-in five-by-seven face, from the space to the
/// underscore. Every glyph is five columns wide and seven rows tall, and the
/// lowest bit of a column is its top row.
const FONT: [[u8; 5]; 64] = [
    [0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x00, 0x00, 0x5F, 0x00, 0x00], // '!'
    [0x00, 0x07, 0x00, 0x07, 0x00], // '"'
    [0x14, 0x7F, 0x14, 0x7F, 0x14], // '#'
    [0x24, 0x2A, 0x7F, 0x2A, 0x12], // '$'
    [0x23, 0x13, 0x08, 0x64, 0x62], // '%'
    [0x36, 0x49, 0x55, 0x22, 0x50], // '&'
    [0x00, 0x05, 0x03, 0x00, 0x00], // '\''
    [0x00, 0x1C, 0x22, 0x41, 0x00], // '('
    [0x00, 0x41, 0x22, 0x1C, 0x00], // ')'
    [0x14, 0x08, 0x3E, 0x08, 0x14], // '*'
    [0x08, 0x08, 0x3E, 0x08, 0x08], // '+'
    [0x00, 0x50, 0x30, 0x00, 0x00], // ','
    [0x08, 0x08, 0x08, 0x08, 0x08], // '-'
    [0x00, 0x60, 0x60, 0x00, 0x00], // '.'
    [0x20, 0x10, 0x08, 0x04, 0x02], // '/'
    [0x3E, 0x51, 0x49, 0x45, 0x3E], // '0'
    [0x00, 0x42, 0x7F, 0x40, 0x00], // '1'
    [0x42, 0x61, 0x51, 0x49, 0x46], // '2'
    [0x21, 0x41, 0x45, 0x4B, 0x31], // '3'
    [0x18, 0x14, 0x12, 0x7F, 0x10], // '4'
    [0x27, 0x45, 0x45, 0x45, 0x39], // '5'
    [0x3C, 0x4A, 0x49, 0x49, 0x30], // '6'
    [0x01, 0x71, 0x09, 0x05, 0x03], // '7'
    [0x36, 0x49, 0x49, 0x49, 0x36], // '8'
    [0x06, 0x49, 0x49, 0x29, 0x1E], // '9'
    [0x00, 0x36, 0x36, 0x00, 0x00], // ':'
    [0x00, 0x56, 0x36, 0x00, 0x00], // ';'
    [0x08, 0x14, 0x22, 0x41, 0x00], // '<'
    [0x14, 0x14, 0x14, 0x14, 0x14], // '='
    [0x00, 0x41, 0x22, 0x14, 0x08], // '>'
    [0x02, 0x01, 0x51, 0x09, 0x06], // '?'
    [0x32, 0x49, 0x79, 0x41, 0x3E], // '@'
    [0x7E, 0x11, 0x11, 0x11, 0x7E], // 'A'
    [0x7F, 0x49, 0x49, 0x49, 0x36], // 'B'
    [0x3E, 0x41, 0x41, 0x41, 0x22], // 'C'
    [0x7F, 0x41, 0x41, 0x22, 0x1C], // 'D'
    [0x7F, 0x49, 0x49, 0x49, 0x41], // 'E'
    [0x7F, 0x09, 0x09, 0x09, 0x01], // 'F'
    [0x3E, 0x41, 0x49, 0x49, 0x7A], // 'G'
    [0x7F, 0x08, 0x08, 0x08, 0x7F], // 'H'
    [0x00, 0x41, 0x7F, 0x41, 0x00], // 'I'
    [0x20, 0x40, 0x41, 0x3F, 0x01], // 'J'
    [0x7F, 0x08, 0x14, 0x22, 0x41], // 'K'
    [0x7F, 0x40, 0x40, 0x40, 0x40], // 'L'
    [0x7F, 0x02, 0x0C, 0x02, 0x7F], // 'M'
    [0x7F, 0x04, 0x08, 0x10, 0x7F], // 'N'
    [0x3E, 0x41, 0x41, 0x41, 0x3E], // 'O'
    [0x7F, 0x09, 0x09, 0x09, 0x06], // 'P'
    [0x3E, 0x41, 0x51, 0x21, 0x5E], // 'Q'
    [0x7F, 0x09, 0x19, 0x29, 0x46], // 'R'
    [0x46, 0x49, 0x49, 0x49, 0x31], // 'S'
    [0x01, 0x01, 0x7F, 0x01, 0x01], // 'T'
    [0x3F, 0x40, 0x40, 0x40, 0x3F], // 'U'
    [0x1F, 0x20, 0x40, 0x20, 0x1F], // 'V'
    [0x3F, 0x40, 0x38, 0x40, 0x3F], // 'W'
    [0x63, 0x14, 0x08, 0x14, 0x63], // 'X'
    [0x07, 0x08, 0x70, 0x08, 0x07], // 'Y'
    [0x61, 0x51, 0x49, 0x45, 0x43], // 'Z'
    [0x00, 0x7F, 0x41, 0x41, 0x00], // '['
    [0x02, 0x04, 0x08, 0x10, 0x20], // '\\'
    [0x00, 0x41, 0x41, 0x7F, 0x00], // ']'
    [0x04, 0x02, 0x01, 0x02, 0x04], // '^'
    [0x40, 0x40, 0x40, 0x40, 0x40], // '_'
];

/// The width of one glyph cell in the five-by-seven face, counting the space
/// that separates two glyphs.
const CELL: u32 = 6;

/// The height of one glyph cell in the five-by-seven face.
const ROWS: u32 = 7;

/// The segments of a seven-segment digit, named the way the shape names them.
const SEGMENT_A: u8 = 0x01;
const SEGMENT_B: u8 = 0x02;
const SEGMENT_C: u8 = 0x04;
const SEGMENT_D: u8 = 0x08;
const SEGMENT_E: u8 = 0x10;
const SEGMENT_F: u8 = 0x20;
const SEGMENT_G: u8 = 0x40;

/// The segments each digit of the seven-segment face lights.
const DIGIT_SEGMENTS: [u8; 10] = [
    SEGMENT_A | SEGMENT_B | SEGMENT_C | SEGMENT_D | SEGMENT_E | SEGMENT_F,
    SEGMENT_B | SEGMENT_C,
    SEGMENT_A | SEGMENT_B | SEGMENT_G | SEGMENT_E | SEGMENT_D,
    SEGMENT_A | SEGMENT_B | SEGMENT_C | SEGMENT_D | SEGMENT_G,
    SEGMENT_F | SEGMENT_G | SEGMENT_B | SEGMENT_C,
    SEGMENT_A | SEGMENT_F | SEGMENT_G | SEGMENT_C | SEGMENT_D,
    SEGMENT_A | SEGMENT_F | SEGMENT_G | SEGMENT_E | SEGMENT_C | SEGMENT_D,
    SEGMENT_A | SEGMENT_B | SEGMENT_C,
    SEGMENT_A | SEGMENT_B | SEGMENT_C | SEGMENT_D | SEGMENT_E | SEGMENT_F | SEGMENT_G,
    SEGMENT_A | SEGMENT_B | SEGMENT_C | SEGMENT_D | SEGMENT_F | SEGMENT_G,
];

/// Full-scale 16-bit sample value.
pub const PEAK: u16 = u16::MAX;

/// A memory-budget reservation released automatically on drop.
pub use crate::memory_budget::BudgetLease as MemoryLease;

/// Reserves `bytes` against the active R16 memory budget when not in YOLO mode.
///
/// In YOLO mode (either global `ResourceMode::Yolo` or per-request `yolo`),
/// software budget caps are lifted so all available system memory may be used;
/// actual allocation failure is still caught truthfully by fallible
/// `try_reserve_exact`.
pub fn reserve_memory(bytes: u64, yolo: bool) -> R<MemoryLease> {
    MemoryLease::reserve("timecode_slate", bytes, yolo)
}

/// A heap vector paired with an R16 memory-budget reservation tracking its
/// actual live capacity (`vec.capacity() * size_of::<T>()`).
///
/// `vec` is declared before `lease` so the heap allocation is always freed
/// before its ledger reservation is released. In YOLO mode software budget
/// caps remain uncapped while fallible allocation still guards against OOM.
pub struct AccountedVec<T> {
    vec: Vec<T>,
    lease: MemoryLease,
    scope: &'static str,
    yolo: bool,
}

impl<T> AccountedVec<T> {
    /// Allocates an empty vector with exact initial capacity `cap`, reserving
    /// estimated bytes up front and syncing the lease to the allocator's
    /// actual live capacity immediately afterward.
    pub fn try_with_exact_capacity(
        cap: usize,
        scope: &'static str,
        what: &str,
        yolo: bool,
    ) -> R<Self> {
        let elem_bytes = std::mem::size_of::<T>() as u64;
        let requested_bytes = (cap as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Byte count for {what} overflows memory accounting"))?;
        let mut lease = MemoryLease::reserve(scope, requested_bytes, yolo)?;
        let mut vec = Vec::new();
        vec.try_reserve_exact(cap)
            .map_err(|error| format!("Could not allocate {what}: {error}"))?;
        let live_bytes = (vec.capacity() as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Live capacity for {what} overflows memory accounting"))?;
        lease.resize(scope, live_bytes, yolo)?;
        Ok(Self {
            vec,
            lease,
            scope,
            yolo,
        })
    }

    /// Pushes one element, reserving and syncing live capacity whenever the
    /// underlying buffer has to grow.
    pub fn push(&mut self, value: T) -> R<()> {
        if self.vec.len() == self.vec.capacity() {
            let elem_bytes = std::mem::size_of::<T>() as u64;
            let next_cap = self
                .vec
                .capacity()
                .checked_mul(2)
                .unwrap_or_else(|| self.vec.len().saturating_add(1))
                .max(self.vec.len().saturating_add(1));
            let est_bytes = (next_cap as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector growth overflows memory accounting")?;
            let prev_live_bytes = (self.vec.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector capacity overflows memory accounting")?;
            self.lease.resize(self.scope, est_bytes, self.yolo)?;
            if let Err(error) = self.vec.try_reserve(1) {
                let _ = self.lease.resize(self.scope, prev_live_bytes, self.yolo);
                return Err(format!("Could not grow accounted buffer: {error}"));
            }
            self.vec.push(value);
            let live_bytes = (self.vec.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector live capacity overflows memory accounting")?;
            self.lease.resize(self.scope, live_bytes, self.yolo)?;
        } else {
            self.vec.push(value);
        }
        Ok(())
    }

    /// Number of initialized elements.
    pub fn len(&self) -> usize {
        self.vec.len()
    }

    /// Live allocated element capacity.
    #[allow(dead_code)]
    pub fn capacity(&self) -> usize {
        self.vec.capacity()
    }

    /// Shared slice view of the elements.
    pub fn as_slice(&self) -> &[T] {
        &self.vec
    }

    /// Transfers ownership of the backing `Vec` and its active `MemoryLease`.
    pub fn into_parts(self) -> (Vec<T>, MemoryLease) {
        (self.vec, self.lease)
    }
}

impl<T: Ord> AccountedVec<T> {
    /// Sorts elements in place without extra heap allocation.
    pub fn sort_unstable(&mut self) {
        self.vec.sort_unstable();
    }
}

/// Allocates a vector of `len` copies of `zero` using fallible reservation.
pub fn try_zeroed_vec<T: Clone>(len: usize, zero: T, what: &str) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|error| format!("Could not allocate {len} entries for {what}: {error}"))?;
    out.resize(len, zero);
    Ok(out)
}

/// Expands an 8-bit RGB colour triple onto the full 16-bit `0..=65535` grid.
pub fn expand_colour(colour: [u8; 3]) -> [u16; 3] {
    [
        u16::from(colour[0]) * 257,
        u16::from(colour[1]) * 257,
        u16::from(colour[2]) * 257,
    ]
}

/// A picture in red, green and blue, held at full 16-bit sample precision
/// (`0..=65535`) with optional straight alpha and colourimetry metadata.
pub struct Picture {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// Significant bit depth of the picture (8, 10, 12, or 16).
    pub depth: u8,
    /// The channels of every pixel in red, green, blue order (`0..=65535`).
    pub rgb: Vec<u16>,
    /// Optional straight-alpha coverage plane (`0..=65535`).
    ///
    /// Opaque pictures leave this `None` to avoid allocating an unused plane;
    /// transparent guides and PNG sources carrying alpha populate it.
    pub alpha: Option<Vec<u16>>,
    /// Optional H.273 colour primaries preserved from the source.
    pub primaries: Option<u16>,
    /// Optional H.273 transfer characteristics preserved from the source.
    pub transfer: Option<u16>,
    /// Optional H.273 matrix coefficients preserved from the source.
    pub matrix: Option<u16>,
    /// Optional full-range flag preserved from the source.
    pub full_range: Option<bool>,
    /// Memory-budget reservation kept alive while the picture buffers live.
    _lease: Option<MemoryLease>,
}

impl Picture {
    /// Allocates an opaque picture of the given size and bit depth, filled
    /// with black, using checked geometry, the active memory budget, and
    /// fallible allocation.
    pub fn try_new(width: u32, height: u32, depth: u8, yolo: bool) -> R<Picture> {
        Self::allocate(width, height, depth, false, yolo)
    }

    /// Allocates a transparent picture of the given size and bit depth where
    /// nothing is covered yet, so only drawn overlays show.
    pub fn try_transparent(width: u32, height: u32, depth: u8, yolo: bool) -> R<Picture> {
        Self::allocate(width, height, depth, true, yolo)
    }

    /// Allocates a picture with or without an alpha plane.
    pub fn allocate(
        width: u32,
        height: u32,
        depth: u8,
        with_alpha: bool,
        yolo: bool,
    ) -> R<Picture> {
        if width == 0 || height == 0 {
            return Err("A picture needs a width and height above zero".into());
        }
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| format!("Picture geometry {width}x{height} overflows host memory"))?;
        let rgb_len = pixels
            .checked_mul(3)
            .ok_or_else(|| format!("Picture RGB buffer {width}x{height} overflows host memory"))?;
        let channels = if with_alpha { 4u64 } else { 3u64 };
        let bytes = (pixels as u64)
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>() as u64))
            .ok_or_else(|| format!("Picture byte count {width}x{height} overflows accounting"))?;
        let mut lease = reserve_memory(bytes, yolo)?;
        let rgb = try_zeroed_vec(rgb_len, 0u16, "picture RGB samples")?;
        let alpha = if with_alpha {
            Some(try_zeroed_vec(pixels, 0u16, "picture alpha samples")?)
        } else {
            None
        };
        let live_samples = (rgb.capacity() as u64)
            .checked_add(alpha.as_ref().map_or(0, |plane| plane.capacity() as u64))
            .ok_or_else(|| format!("Picture live capacity {width}x{height} overflows accounting"))?;
        let live_bytes = live_samples
            .checked_mul(std::mem::size_of::<u16>() as u64)
            .ok_or_else(|| format!("Picture live byte count {width}x{height} overflows accounting"))?;
        lease.resize("timecode_slate", live_bytes, yolo)?;
        Ok(Picture {
            width,
            height,
            depth: depth.clamp(8, 16),
            rgb,
            alpha,
            primaries: None,
            transfer: None,
            matrix: None,
            full_range: None,
            _lease: Some(lease),
        })
    }

    /// Mixes a colour into one pixel at full 16-bit precision. A coverage of
    /// zero changes nothing and a coverage of one replaces the pixel.
    pub fn blend(&mut self, x: i64, y: i64, colour: [u8; 3], coverage: f64) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let coverage = coverage.clamp(0.0, 1.0);
        if coverage <= 0.0 {
            return;
        }
        let source = expand_colour(colour);
        let index = (y as usize) * (self.width as usize) + (x as usize);
        let offset = index * 3;
        if let Some(alpha) = self.alpha.as_mut() {
            let a_src = coverage;
            let a_dst = f64::from(alpha[index]) / f64::from(PEAK);
            let a_out = a_src + a_dst * (1.0 - a_src);
            if a_out > 0.0 {
                for channel in 0..3 {
                    let behind = f64::from(self.rgb[offset + channel]);
                    let fg = f64::from(source[channel]);
                    let mixed = (fg * a_src + behind * a_dst * (1.0 - a_src)) / a_out;
                    self.rgb[offset + channel] =
                        mixed.round().clamp(0.0, f64::from(PEAK)) as u16;
                }
                alpha[index] = (a_out * f64::from(PEAK))
                    .round()
                    .clamp(0.0, f64::from(PEAK)) as u16;
            }
        } else {
            for channel in 0..3 {
                let behind = f64::from(self.rgb[offset + channel]);
                let fg = f64::from(source[channel]);
                let mixed = fg * coverage + behind * (1.0 - coverage);
                self.rgb[offset + channel] = mixed.round().clamp(0.0, f64::from(PEAK)) as u16;
            }
        }
    }

    /// Paints a filled rectangle, clipped to the picture.
    pub fn rectangle(
        &mut self,
        x: i64,
        y: i64,
        width: u32,
        height: u32,
        colour: [u8; 3],
        coverage: f64,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let left = x.max(0);
        let top = y.max(0);
        let right = (x + width as i64).min(self.width as i64);
        let bottom = (y + height as i64).min(self.height as i64);
        for row in top..bottom {
            for column in left..right {
                self.blend(column, row, colour, coverage);
            }
        }
    }

    /// Paints the four edges of a rectangle without double-blending corners.
    pub fn outline(
        &mut self,
        x: i64,
        y: i64,
        width: u32,
        height: u32,
        thickness: u32,
        colour: [u8; 3],
        coverage: f64,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let t = thickness.max(1).min(width).min(height);
        self.rectangle(x, y, width, t, colour, coverage);
        if height > t {
            self.rectangle(
                x,
                y + height as i64 - t as i64,
                width,
                t,
                colour,
                coverage,
            );
        }
        let inner_h = height.saturating_sub(t.saturating_mul(2));
        if inner_h > 0 {
            self.rectangle(x, y + t as i64, t, inner_h, colour, coverage);
            if width > t {
                self.rectangle(
                    x + width as i64 - t as i64,
                    y + t as i64,
                    t,
                    inner_h,
                    colour,
                    coverage,
                );
            }
        }
    }

    /// Draws a run of text with the five-by-seven face and returns the width
    /// it took.
    pub fn text(
        &mut self,
        x: i64,
        y: i64,
        text: &str,
        scale: u32,
        colour: [u8; 3],
        coverage: f64,
    ) -> u32 {
        let scale = scale.max(1);
        let mut pen = x;
        for character in text.chars() {
            let glyph = glyph_of(character);
            for (column, bits) in glyph.iter().enumerate() {
                for row in 0..ROWS {
                    if bits & (1 << row) == 0 {
                        continue;
                    }
                    self.rectangle(
                        pen + (column as i64) * (scale as i64),
                        y + (row as i64) * (scale as i64),
                        scale,
                        scale,
                        colour,
                        coverage,
                    );
                }
            }
            pen += (CELL * scale) as i64;
        }
        self.text_width(text, scale)
    }

    /// The width a run of text takes with the five-by-seven face.
    pub fn text_width(&self, text: &str, scale: u32) -> u32 {
        let count = text.chars().count() as u32;
        if count == 0 {
            return 0;
        }
        (count * CELL - 1) * scale.max(1)
    }

    /// Draws a timecode with the seven-segment face and returns the size it
    /// took.
    ///
    /// The text is eleven characters long: eight digits and the three
    /// separators (`:` for non-drop-frame, `;` before frames for drop-frame)
    /// that stand between the hours, the minutes, the seconds and the frames.
    pub fn timecode(
        &mut self,
        x: i64,
        y: i64,
        unit: u32,
        text: &str,
        colour: [u8; 3],
        coverage: f64,
    ) -> (u32, u32) {
        let unit = unit.max(1);
        let digit_width = 5 * unit;
        let digit_height = 9 * unit;
        let gap = unit;
        let colon_width = 3 * unit;
        let mut pen = x;
        let mut digits = 0;
        for character in text.chars() {
            match character {
                ':' => {
                    self.separator(pen, y, unit, colour, coverage);
                    pen += colon_width as i64;
                }
                ';' => {
                    self.drop_separator(pen, y, unit, colour, coverage);
                    pen += colon_width as i64;
                }
                character if character.is_ascii_digit() => {
                    let digit = character as u8 - b'0';
                    self.segment_digit(pen, y, unit, digit, colour, coverage);
                    pen += digit_width as i64 + gap as i64;
                    digits += 1;
                }
                _ => {}
            }
        }
        if digits > 0 {
            pen -= gap as i64;
        }
        let width = (pen - x).max(0) as u32;
        (width, digit_height)
    }

    /// The width a timecode takes with the seven-segment face.
    ///
    /// Eight digits of five units each, a unit of air after every digit but
    /// the last, and three units for each of the three separators.
    pub fn timecode_width(&self, unit: u32) -> u32 {
        let unit = unit.max(1);
        8 * (5 * unit + unit) + 3 * 3 * unit - unit
    }

    /// The height a timecode takes with the seven-segment face.
    pub fn timecode_height(&self, unit: u32) -> u32 {
        9 * unit.max(1)
    }

    /// Draws one digit of the seven-segment face.
    fn segment_digit(
        &mut self,
        x: i64,
        y: i64,
        unit: u32,
        digit: u8,
        colour: [u8; 3],
        coverage: f64,
    ) {
        let lit = DIGIT_SEGMENTS.get(digit as usize).copied().unwrap_or(0);
        let unit = unit as i64;
        let width = 5 * unit;
        let bar = |picture: &mut Picture, left: i64, top: i64, w: i64, h: i64| {
            picture.rectangle(left, top, w as u32, h as u32, colour, coverage);
        };
        if lit & SEGMENT_A != 0 {
            bar(self, x + unit, y, width - 2 * unit, unit);
        }
        if lit & SEGMENT_G != 0 {
            bar(self, x + unit, y + 4 * unit, width - 2 * unit, unit);
        }
        if lit & SEGMENT_D != 0 {
            bar(self, x + unit, y + 8 * unit, width - 2 * unit, unit);
        }
        if lit & SEGMENT_F != 0 {
            bar(self, x, y, unit, 4 * unit);
        }
        if lit & SEGMENT_B != 0 {
            bar(self, x + width - unit, y, unit, 4 * unit);
        }
        if lit & SEGMENT_E != 0 {
            bar(self, x, y + 5 * unit, unit, 4 * unit);
        }
        if lit & SEGMENT_C != 0 {
            bar(self, x + width - unit, y + 5 * unit, unit, 4 * unit);
        }
    }

    /// Draws the colon (`:`) separator for non-drop-frame timecode.
    fn separator(&mut self, x: i64, y: i64, unit: u32, colour: [u8; 3], coverage: f64) {
        let u = unit as i64;
        let left = x + u;
        self.rectangle(left, y + 2 * u, unit, unit, colour, coverage);
        self.rectangle(left, y + 6 * u, unit, unit, colour, coverage);
    }

    /// Draws the semicolon (`;`) separator for drop-frame timecode: an upper
    /// dot plus a lower dot with a descending comma tail inside the `3*unit`
    /// separator cell.
    fn drop_separator(&mut self, x: i64, y: i64, unit: u32, colour: [u8; 3], coverage: f64) {
        let u = unit as i64;
        let left = x + u;
        self.rectangle(left, y + 2 * u, unit, unit, colour, coverage);
        self.rectangle(left, y + 6 * u, unit, unit, colour, coverage);
        self.rectangle(left, y + 7 * u, unit, unit, colour, coverage);
        self.rectangle(x, y + 8 * u, unit, unit, colour, coverage);
    }
}

/// The glyph a character is drawn with. A letter that has no lower case form
/// in the face is drawn as its upper case letter, and a character the face
/// does not carry is drawn as a space.
fn glyph_of(character: char) -> [u8; 5] {
    let upper = character.to_ascii_uppercase();
    let code = upper as u32;
    if (32..96).contains(&code) {
        FONT[(code - 32) as usize]
    } else {
        FONT[0]
    }
}

/// A rectangle a safe area occupies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafeArea {
    /// The left edge of the rectangle.
    pub left: i64,
    /// The top edge of the rectangle.
    pub top: i64,
    /// The width of the rectangle.
    pub width: u32,
    /// The height of the rectangle.
    pub height: u32,
}

/// The way a safe area is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuideStyle {
    /// The whole rectangle is drawn.
    Outline,
    /// A bracket is drawn at each corner.
    Corners,
    /// The whole rectangle is drawn with a cross at its centre.
    Crosshair,
}

impl GuideStyle {
    /// The name a request uses for this style.
    pub fn name(&self) -> &'static str {
        match self {
            GuideStyle::Outline => "outline",
            GuideStyle::Corners => "corners",
            GuideStyle::Crosshair => "crosshair",
        }
    }
}

/// The rectangle a safe area of the given share of the picture occupies.
pub fn safe_area(width: u32, height: u32, width_pct: f64, height_pct: f64) -> SafeArea {
    let safe_width = ((width as f64) * width_pct / 100.0).round().max(1.0) as u32;
    let safe_height = ((height as f64) * height_pct / 100.0).round().max(1.0) as u32;
    SafeArea {
        left: (width as i64 - safe_width as i64) / 2,
        top: (height as i64 - safe_height as i64) / 2,
        width: safe_width.min(width),
        height: safe_height.min(height),
    }
}

/// Draws a safe area in the given style.
pub fn draw_safe_area(
    picture: &mut Picture,
    area: &SafeArea,
    style: GuideStyle,
    thickness: u32,
    colour: [u8; 3],
    coverage: f64,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let t = thickness.max(1).min(area.width).min(area.height);
    match style {
        GuideStyle::Outline => picture.outline(
            area.left,
            area.top,
            area.width,
            area.height,
            t,
            colour,
            coverage,
        ),
        GuideStyle::Corners => {
            let arm = (area.width.min(area.height) / 4)
                .max(t)
                .min(area.width)
                .min(area.height);
            let stem = arm.saturating_sub(t);
            let x = area.left;
            let y = area.top;
            let w = area.width as i64;
            let h = area.height as i64;
            let ti = t as i64;
            let armi = arm as i64;

            // Top-left corner bracket flush to (x, y).
            picture.rectangle(x, y, arm, t, colour, coverage);
            if stem > 0 {
                picture.rectangle(x, y + ti, t, stem, colour, coverage);
            }

            // Top-right corner bracket flush to (x + w, y).
            picture.rectangle(x + w - armi, y, arm, t, colour, coverage);
            if stem > 0 {
                picture.rectangle(x + w - ti, y + ti, t, stem, colour, coverage);
            }

            // Bottom-left corner bracket flush to (x, y + h).
            picture.rectangle(x, y + h - ti, arm, t, colour, coverage);
            if stem > 0 {
                picture.rectangle(x, y + h - armi, t, stem, colour, coverage);
            }

            // Bottom-right corner bracket flush to (x + w, y + h).
            picture.rectangle(x + w - armi, y + h - ti, arm, t, colour, coverage);
            if stem > 0 {
                picture.rectangle(x + w - ti, y + h - armi, t, stem, colour, coverage);
            }
        }
        GuideStyle::Crosshair => {
            picture.outline(
                area.left,
                area.top,
                area.width,
                area.height,
                t,
                colour,
                coverage,
            );
            let centre_x = area.left + area.width as i64 / 2;
            let centre_y = area.top + area.height as i64 / 2;
            let arm = (area.width.min(area.height) / 12).max(t);
            let h_top = centre_y - t as i64 / 2;
            let v_left = centre_x - t as i64 / 2;
            let v_top = centre_y - arm as i64 / 2;
            let v_bottom = v_top + arm as i64;
            let h_bottom = h_top + t as i64;
            // Draw the horizontal bar, then upper and lower vertical stems so
            // the intersection never double-blends when coverage < 1.0.
            picture.rectangle(
                centre_x - arm as i64 / 2,
                h_top,
                arm,
                t,
                colour,
                coverage,
            );
            if h_top > v_top {
                picture.rectangle(v_left, v_top, t, (h_top - v_top) as u32, colour, coverage);
            }
            if v_bottom > h_bottom {
                picture.rectangle(
                    v_left,
                    h_bottom,
                    t,
                    (v_bottom - h_bottom) as u32,
                    colour,
                    coverage,
                );
            }
        }
    }
}

/// The words a slate card carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlateCard {
    /// The headline of the card.
    pub title: String,
    /// The second line of the card.
    pub subtitle: String,
    /// The reel or scene the card names.
    pub reel: String,
    /// The date the card names.
    pub date: String,
    /// The operator the card names.
    pub operator: String,
    /// The free note the card carries.
    pub notes: String,
}

/// The scale of the words on a slate card, in the units of the five-by-seven
/// face.
pub struct SlateScale {
    /// The scale of the headline.
    pub title: u32,
    /// The scale of the second line.
    pub subtitle: u32,
    /// The scale of the detail lines.
    pub detail: u32,
}

impl SlateScale {
    /// The scale the card uses at the given picture height, where the title
    /// takes the given share of the height and the rest takes a third of it.
    pub fn for_height(height: u32, title_pct: f64, text_pct: f64) -> SlateScale {
        let title = ((height as f64) * title_pct / 100.0 / ROWS as f64).round();
        let detail = ((height as f64) * text_pct / 100.0 / ROWS as f64).round();
        let title = (title.max(1.0) as u32).max(1);
        let detail = (detail.max(1.0) as u32).max(1);
        SlateScale {
            title,
            subtitle: detail.max(1),
            detail: detail.max(1),
        }
    }
}

/// Draws a slate card over the whole picture at full 16-bit precision.
///
/// The card is a background, a headline, a second line, a rule and the
/// detail lines that name the reel, the date, the operator and the note. A
/// detail line that carries no text is left out.
pub fn draw_slate(
    picture: &mut Picture,
    card: &SlateCard,
    scale: &SlateScale,
    background: [u8; 3],
    ink: [u8; 3],
) {
    let bg16 = expand_colour(background);
    for pixel in picture.rgb.chunks_exact_mut(3) {
        pixel.copy_from_slice(&bg16);
    }
    if let Some(alpha) = picture.alpha.as_mut() {
        alpha.fill(PEAK);
    }
    let width = picture.width as i64;
    let height = picture.height as i64;
    let margin = width / 12;

    if !card.title.is_empty() {
        let text_width = picture.text_width(&card.title, scale.title);
        let left = (width - text_width as i64) / 2;
        let top = height * 28 / 100;
        picture.text(left, top, &card.title, scale.title, ink, 1.0);
    }
    if !card.subtitle.is_empty() {
        let text_width = picture.text_width(&card.subtitle, scale.subtitle);
        let left = (width - text_width as i64) / 2;
        let top = height * 28 / 100 + (ROWS * scale.title) as i64 + (scale.title * 4) as i64;
        picture.text(left, top, &card.subtitle, scale.subtitle, ink, 1.0);
    }

    // The rule sits below the words and above the detail lines.
    let rule_top = height * 50 / 100;
    let rule_thickness = scale.detail.max(1);
    picture.rectangle(
        margin,
        rule_top,
        (width - 2 * margin) as u32,
        rule_thickness,
        ink,
        0.75,
    );

    let details = [
        ("REEL", card.reel.as_str()),
        ("DATE", card.date.as_str()),
        ("OPERATOR", card.operator.as_str()),
        ("NOTES", card.notes.as_str()),
    ];
    let line_height = (ROWS * scale.detail + scale.detail * 4) as i64;
    let mut top = height * 58 / 100;
    for (label, value) in details {
        if value.is_empty() {
            continue;
        }
        let line = format!("{label}  {value}");
        picture.text(margin, top, &line, scale.detail, ink, 1.0);
        top += line_height;
        if top > height {
            break;
        }
    }
}

/// The colour a request names, given as six hexadecimal digits with or
/// without a leading number sign.
pub fn parse_colour(text: &str) -> R<[u8; 3]> {
    let trimmed = text.trim();
    let digits = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "{text:?} is not a colour written as six hexadecimal digits"
        ));
    }
    let value = u32::from_str_radix(digits, 16).map_err(|e| e.to_string())?;
    Ok([
        ((value >> 16) & 0xFF) as u8,
        ((value >> 8) & 0xFF) as u8,
        (value & 0xFF) as u8,
    ])
}

/// The colour a request names for a slate background.
pub fn slate_background(name: &str) -> R<[u8; 3]> {
    match name {
        "black" => Ok([0, 0, 0]),
        "white" => Ok([255, 255, 255]),
        "grey" | "gray" => Ok([128, 128, 128]),
        other => Err(format!(
            "The slate background {other:?} is not one of black, white or grey"
        )),
    }
}

/// The ink that goes with a slate background, so the words stay readable.
pub fn slate_ink(background: [u8; 3]) -> [u8; 3] {
    if background.iter().map(|value| u32::from(*value)).sum::<u32>() > 384 {
        [0, 0, 0]
    } else {
        [255, 255, 255]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white() -> [u8; 3] {
        [255, 255, 255]
    }

    fn green() -> [u8; 3] {
        [0, 255, 0]
    }

    fn pixel_at(picture: &Picture, x: u32, y: u32) -> [u16; 3] {
        let off = ((y as usize) * (picture.width as usize) + (x as usize)) * 3;
        [picture.rgb[off], picture.rgb[off + 1], picture.rgb[off + 2]]
    }

    #[test]
    fn text_takes_the_width_of_its_glyphs() {
        let picture = Picture::try_new(80, 20, 8, false).unwrap();
        assert_eq!(picture.text_width("", 2), 0);
        assert_eq!(picture.text_width("A", 2), 10);
        assert_eq!(picture.text_width("AB", 2), 22);
    }

    #[test]
    fn a_glyph_marks_the_pixels_it_covers() {
        let mut picture = Picture::try_new(8, 8, 8, false).unwrap();
        picture.text(0, 0, "I", 1, white(), 1.0);
        for row in 0..7 {
            assert_eq!(pixel_at(&picture, 2, row), [PEAK, PEAK, PEAK]);
        }
        assert_eq!(pixel_at(&picture, 0, 0), [0, 0, 0]);
    }

    #[test]
    fn a_timecode_lights_eight_digits_and_three_separators() {
        let mut picture = Picture::try_new(400, 80, 8, false).unwrap();
        let (width, height) = picture.timecode(0, 0, 4, "01:02:03:04", white(), 1.0);
        assert_eq!(width, picture.timecode_width(4));
        assert_eq!(height, picture.timecode_height(4));
        assert_eq!(width, 224);
        assert_eq!(height, 36);
    }

    #[test]
    fn drop_frame_semicolon_renders_distinct_from_colon() {
        let mut non_drop = Picture::try_new(400, 80, 8, false).unwrap();
        let mut drop = Picture::try_new(400, 80, 8, false).unwrap();
        let nd_size = non_drop.timecode(0, 0, 4, "00:01:00:02", white(), 1.0);
        let df_size = drop.timecode(0, 0, 4, "00:01:00;02", white(), 1.0);
        assert_eq!(nd_size, df_size, "semicolon occupies the same separator advance");
        assert_ne!(
            non_drop.rgb, drop.rgb,
            "drop-frame semicolon must visually differ from non-drop-frame colon"
        );
        // The third separator starts after 6 digits (each 6*unit) and 2 colons (each 3*unit):
        // x = (6*6 + 2*3) * 4 = 42 * 4 = 168. Its tail lights rows 7*4..9*4 = 28..36.
        let sep_x = (6 * 6 + 2 * 3) * 4;
        assert_eq!(pixel_at(&non_drop, sep_x, 8 * 4), [0, 0, 0]);
        assert_eq!(pixel_at(&drop, sep_x, 8 * 4), [PEAK, PEAK, PEAK]);
    }

    #[test]
    fn corners_guide_aligns_all_four_brackets_to_exact_safe_area_edges() {
        let mut picture = Picture::try_new(200, 100, 8, false).unwrap();
        let area = SafeArea {
            left: 20,
            top: 10,
            width: 160,
            height: 80,
        };
        let thickness = 2;
        let arm = 80 / 4; // 20
        draw_safe_area(&mut picture, &area, GuideStyle::Corners, thickness, green(), 1.0);

        let right_edge = (area.left + area.width as i64 - 1) as u32; // 179
        let bottom_edge = (area.top + area.height as i64 - 1) as u32; // 89
        let left_edge = area.left as u32; // 20
        let top_edge = area.top as u32; // 10

        // All four outer corner pixels must be lit.
        for (x, y) in [
            (left_edge, top_edge),
            (right_edge, top_edge),
            (left_edge, bottom_edge),
            (right_edge, bottom_edge),
        ] {
            assert_eq!(
                pixel_at(&picture, x, y),
                [0, PEAK, 0],
                "corner pixel ({x}, {y}) must be lit"
            );
        }

        // Right-side horizontal arms end flush at right_edge and start at right_edge + 1 - arm = 160.
        assert_eq!(pixel_at(&picture, right_edge + 1 - arm, top_edge), [0, PEAK, 0]);
        assert_eq!(pixel_at(&picture, right_edge - arm, top_edge), [0, 0, 0]);
        assert_eq!(pixel_at(&picture, right_edge + 1 - arm, bottom_edge), [0, PEAK, 0]);
        assert_eq!(pixel_at(&picture, right_edge - arm, bottom_edge), [0, 0, 0]);

        // Right-side vertical arms sit on the right edge (not shifted inward to right_edge + 1 - arm).
        assert_eq!(pixel_at(&picture, right_edge, top_edge + arm - 1), [0, PEAK, 0]);
        assert_eq!(pixel_at(&picture, right_edge, top_edge + arm), [0, 0, 0]);
        assert_eq!(
            pixel_at(&picture, right_edge + 1 - arm, top_edge + 5),
            [0, 0, 0],
            "no vertical arm may be shifted inward from the right boundary"
        );
        assert_eq!(pixel_at(&picture, right_edge, bottom_edge + 1 - arm), [0, PEAK, 0]);
        assert_eq!(pixel_at(&picture, right_edge, bottom_edge - arm), [0, 0, 0]);
        assert_eq!(
            pixel_at(&picture, right_edge + 1 - arm, bottom_edge - 5),
            [0, 0, 0],
            "no bottom-right vertical arm may be shifted inward from the right boundary"
        );

        // Nothing outside the safe-area rectangle is lit.
        assert_eq!(pixel_at(&picture, right_edge + 1, top_edge), [0, 0, 0]);
        assert_eq!(pixel_at(&picture, left_edge - 1, top_edge), [0, 0, 0]);
    }

    #[test]
    fn high_bit_depth_samples_survive_untouched_outside_overlay() {
        let mut picture = Picture::try_new(64, 64, 16, false).unwrap();
        // Fill with fine 16-bit values that cannot be represented in 8-bit.
        for (i, px) in picture.rgb.chunks_exact_mut(3).enumerate() {
            px[0] = (1000 + (i % 60_000)) as u16;
            px[1] = (2000 + (i % 60_000)) as u16;
            px[2] = (3000 + (i % 60_000)) as u16;
        }
        let untouched_before = pixel_at(&picture, 60, 60);
        picture.rectangle(0, 0, 8, 8, white(), 1.0);
        assert_eq!(pixel_at(&picture, 0, 0), [PEAK, PEAK, PEAK]);
        assert_eq!(pixel_at(&picture, 60, 60), untouched_before);
    }

    #[test]
    fn a_colour_is_read_from_six_hexadecimal_digits() {
        assert_eq!(parse_colour("#FFFFFF").unwrap(), [255, 255, 255]);
        assert_eq!(parse_colour("00ff80").unwrap(), [0, 255, 128]);
        assert!(parse_colour("#FFF").is_err());
        assert!(parse_colour("not a colour").is_err());
    }

    #[test]
    fn a_safe_area_is_centred_in_the_picture() {
        let area = safe_area(1920, 1080, 90.0, 80.0);
        assert_eq!(area.left, 96);
        assert_eq!(area.top, 108);
        assert_eq!(area.width, 1728);
        assert_eq!(area.height, 864);
    }

    #[test]
    fn semi_transparent_crosshair_does_not_double_blend_center_intersection() {
        let mut picture = Picture::try_new(120, 120, 16, false).unwrap();
        let area = SafeArea {
            left: 10,
            top: 10,
            width: 100,
            height: 100,
        };
        draw_safe_area(&mut picture, &area, GuideStyle::Crosshair, 2, green(), 0.5);
        // Center intersection (60, 60) must have the exact same single-blend green
        // channel as a non-overlapping horizontal arm pixel (57, 60) and vertical arm pixel (60, 57).
        let center = pixel_at(&picture, 60, 60);
        let horiz = pixel_at(&picture, 57, 60);
        let vert = pixel_at(&picture, 60, 57);
        assert_eq!(center, horiz, "crosshair center must not double-blend vs horizontal bar");
        assert_eq!(center, vert, "crosshair center must not double-blend vs vertical stem");
        assert!(center[1] > 30_000 && center[1] < 35_000, "expected ~50% blend, got {center:?}");
    }
}
