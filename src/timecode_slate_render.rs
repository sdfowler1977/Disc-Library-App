//! Drawing primitives for the timecode, slate and safe-area overlays.
//!
//! Everything here is drawn from the product's own code: a five-by-seven
//! bitmap face for words and a seven-segment face for the digits a timecode
//! is made of. Nothing is measured from a font file and nothing is read from
//! the host, so the same request always produces the same picture.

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

/// A picture in red, green and blue, with one byte per channel.
pub struct Picture {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The channels of every pixel, in red, green, blue order.
    pub rgb: Vec<u8>,
    /// How much of every pixel is covered, from nothing to all of it.
    ///
    /// A picture that is written without a transparency channel carries this
    /// at its full value everywhere. A picture that is written with one
    /// starts with nothing covered, so only what is drawn onto it shows.
    pub alpha: Vec<u8>,
}

impl Picture {
    /// A picture of the given size, filled with black and fully covered.
    pub fn new(width: u32, height: u32) -> Picture {
        let count = (width as usize) * (height as usize);
        Picture {
            width,
            height,
            rgb: vec![0; count * 3],
            alpha: vec![255; count],
        }
    }

    /// A picture of the given size with nothing covered, so what is drawn
    /// onto it shows against whatever it is laid over.
    pub fn transparent(width: u32, height: u32) -> Picture {
        let mut picture = Picture::new(width, height);
        picture.alpha.fill(0);
        picture
    }

    /// Mixes a colour into one pixel. A coverage of nothing changes nothing
    /// and a coverage of one replaces the pixel.
    pub fn blend(&mut self, x: i64, y: i64, colour: [u8; 3], coverage: f64) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let coverage = coverage.clamp(0.0, 1.0);
        if coverage <= 0.0 {
            return;
        }
        let index = (y as usize) * (self.width as usize) + (x as usize);
        let offset = index * 3;
        for channel in 0..3 {
            let behind = self.rgb[offset + channel] as f64;
            let source = colour[channel] as f64;
            let mixed = source * coverage + behind * (1.0 - coverage);
            self.rgb[offset + channel] = mixed.round().clamp(0.0, 255.0) as u8;
        }
        let covered = (coverage * 255.0).round() as u8;
        if covered > self.alpha[index] {
            self.alpha[index] = covered;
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

    /// Paints the four edges of a rectangle.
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
        let thickness = thickness.max(1);
        self.rectangle(x, y, width, thickness, colour, coverage);
        self.rectangle(x, y + height as i64 - thickness as i64, width, thickness, colour, coverage);
        self.rectangle(x, y, thickness, height, colour, coverage);
        self.rectangle(
            x + width as i64 - thickness as i64,
            y,
            thickness,
            height,
            colour,
            coverage,
        );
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
    /// separators that stand between the hours, the minutes, the seconds and
    /// the frames.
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

    /// Draws the two dots that stand between two groups of digits.
    fn separator(&mut self, x: i64, y: i64, unit: u32, colour: [u8; 3], coverage: f64) {
        let unit = unit as i64;
        let left = x + unit;
        self.rectangle(left, y + 2 * unit, unit as u32, unit as u32, colour, coverage);
        self.rectangle(left, y + 6 * unit, unit as u32, unit as u32, colour, coverage);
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
    let thickness = thickness.max(1);
    match style {
        GuideStyle::Outline => picture.outline(
            area.left,
            area.top,
            area.width,
            area.height,
            thickness,
            colour,
            coverage,
        ),
        GuideStyle::Corners => {
            let arm = (area.width.min(area.height) / 4).max(thickness);
            let (x, y) = (area.left, area.top);
            let (w, h) = (area.width as i64, area.height as i64);
            // The four corners: a horizontal arm and a vertical arm each.
            for (corner_x, corner_y, horizontal, vertical) in [
                (x, y, 1, 1),
                (x + w - arm as i64, y, -1, 1),
                (x, y + h - thickness as i64, 1, -1),
                (
                    x + w - arm as i64,
                    y + h - thickness as i64,
                    -1,
                    -1,
                ),
            ] {
                let horizontal_left = if horizontal > 0 {
                    corner_x
                } else {
                    corner_x + thickness as i64 - arm as i64
                };
                picture.rectangle(
                    horizontal_left,
                    corner_y,
                    arm,
                    thickness,
                    colour,
                    coverage,
                );
                let vertical_top = if vertical > 0 {
                    corner_y
                } else {
                    corner_y + thickness as i64 - arm as i64
                };
                picture.rectangle(
                    corner_x,
                    vertical_top,
                    thickness,
                    arm,
                    colour,
                    coverage,
                );
            }
        }
        GuideStyle::Crosshair => {
            picture.outline(
                area.left,
                area.top,
                area.width,
                area.height,
                thickness,
                colour,
                coverage,
            );
            let centre_x = area.left + area.width as i64 / 2;
            let centre_y = area.top + area.height as i64 / 2;
            let arm = (area.width.min(area.height) / 12).max(thickness);
            picture.rectangle(
                centre_x - arm as i64 / 2,
                centre_y - thickness as i64 / 2,
                arm,
                thickness,
                colour,
                coverage,
            );
            picture.rectangle(
                centre_x - thickness as i64 / 2,
                centre_y - arm as i64 / 2,
                thickness,
                arm,
                colour,
                coverage,
            );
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

/// Draws a slate card over the whole picture.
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
    for pixel in picture.rgb.chunks_exact_mut(3) {
        pixel.copy_from_slice(&background);
    }
    picture.alpha.fill(255);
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
    picture.rectangle(margin, rule_top, (width - 2 * margin) as u32, rule_thickness, ink, 0.75);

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
        return Err(format!("{text:?} is not a colour written as six hexadecimal digits"));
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

    #[test]
    fn text_takes_the_width_of_its_glyphs() {
        let picture = Picture::new(80, 20);
        assert_eq!(picture.text_width("", 2), 0);
        assert_eq!(picture.text_width("A", 2), 10);
        assert_eq!(picture.text_width("AB", 2), 22);
    }

    #[test]
    fn a_glyph_marks_the_pixels_it_covers() {
        let mut picture = Picture::new(8, 8);
        picture.text(0, 0, "I", 1, white(), 1.0);
        // The middle column of the letter is lit at every row.
        for row in 0..7 {
            assert_eq!(picture.rgb[(row * 8 + 2) * 3], 255);
        }
        // The first column carries nothing.
        assert_eq!(picture.rgb[0], 0);
    }

    #[test]
    fn a_timecode_lights_eight_digits_and_three_separators() {
        let mut picture = Picture::new(400, 80);
        let (width, height) = picture.timecode(0, 0, 4, "01:02:03:04", white(), 1.0);
        assert_eq!(width, picture.timecode_width(4));
        assert_eq!(height, picture.timecode_height(4));
        // Eight digits of five units, a unit of air after every digit but the
        // last, and three units for each of the three separators.
        assert_eq!(width, 224);
        assert_eq!(height, 36);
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
}
