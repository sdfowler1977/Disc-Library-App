//! Broadcast title, lower-third and crawl lettering.
//!
//! Lettering is drawn from built-in vector strokes, pictures are encoded to
//! PNG in-process, and burned titles travel through the same container writer
//! the recorder uses. No external program is started at any point.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

type R<T> = Result<T, String>;

/// The em square every built-in letter is drawn inside.
const EM: f64 = 1000.0;
/// Cap height as a share of the em square.
const CAP: f64 = 0.70;
/// Descender depth as a share of the em square.
const DESCENT: f64 = 0.20;
/// Stroke half-width as a share of the em square.
const STROKE: f64 = 0.055;
/// Actions this operation answers.
const ACTIONS: [&str; 5] = ["render_image", "burn_video", "preview", "presets", "status"];
/// Containers a burned title can land in.
const CONTAINERS: [&str; 3] = ["mp4", "mkv", "mov"];

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

/// One colour with full eight-bit precision per channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Color {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
}

impl Color {
    const fn new(r: u8, g: u8, b: u8, a: u8) -> Color {
        Color { r, g, b, a }
    }

    /// Read a colour from `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, `rgb(...)`,
    /// `rgba(...)` or a named colour.
    fn parse(text: &str) -> R<Color> {
        let raw = text.trim();
        if let Some(hex) = raw.strip_prefix('#') {
            return parse_hex(hex).ok_or_else(|| {
                format!("title_overlay: {text:?} is not a colour (use #rgb, #rgba, #rrggbb or #rrggbbaa)")
            });
        }
        for prefix in ["rgba(", "rgb("] {
            if let Some(inner) = raw
                .strip_prefix(prefix)
                .and_then(|s| s.strip_suffix(')'))
            {
                let pieces: Vec<&str> = inner.split(',').map(str::trim).collect();
                let want = if prefix == "rgba(" { 4 } else { 3 };
                if pieces.len() != want {
                    return Err(format!(
                        "title_overlay: {text:?} needs {want} comma separated channel values"
                    ));
                }
                let mut channels = [0u8; 4];
                for (index, piece) in pieces.iter().enumerate() {
                    let value: i64 = piece.parse().map_err(|_| {
                        format!("title_overlay: {piece:?} in {text:?} is not a channel value")
                    })?;
                    if !(0..=255).contains(&value) {
                        return Err(format!(
                            "title_overlay: channel {value} in {text:?} is outside 0..=255"
                        ));
                    }
                    channels[index] = value as u8;
                }
                if prefix == "rgb(" {
                    channels[3] = 255;
                }
                return Ok(Color::new(channels[0], channels[1], channels[2], channels[3]));
            }
        }
        named(raw).ok_or_else(|| {
            format!("title_overlay: {text:?} is not a colour name, hex string or rgb() form")
        })
    }

    fn to_rgba(self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }

    fn describe(self) -> String {
        format!("#{:02x}{:02x}{:02x}{:02x}", self.r, self.g, self.b, self.a)
    }
}

fn parse_hex(hex: &str) -> Option<Color> {
    let digits = hex.as_bytes();
    let nibble = |text: &[u8]| -> Option<u8> {
        let mut value = 0u8;
        for byte in text {
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => return None,
            };
            value = value * 16 + digit;
        }
        Some(value)
    };
    match digits.len() {
        3 => Some(Color::new(
            nibble(&digits[0..1])? * 17,
            nibble(&digits[1..2])? * 17,
            nibble(&digits[2..3])? * 17,
            255,
        )),
        4 => Some(Color::new(
            nibble(&digits[0..1])? * 17,
            nibble(&digits[1..2])? * 17,
            nibble(&digits[2..3])? * 17,
            nibble(&digits[3..4])? * 17,
        )),
        6 => Some(Color::new(
            nibble(&digits[0..2])?,
            nibble(&digits[2..4])?,
            nibble(&digits[4..6])?,
            255,
        )),
        8 => Some(Color::new(
            nibble(&digits[0..2])?,
            nibble(&digits[2..4])?,
            nibble(&digits[4..6])?,
            nibble(&digits[6..8])?,
        )),
        _ => None,
    }
}

fn named(name: &str) -> Option<Color> {
    Some(match name.to_ascii_lowercase().as_str() {
        "white" => Color::new(255, 255, 255, 255),
        "black" => Color::new(0, 0, 0, 255),
        "red" => Color::new(220, 40, 40, 255),
        "green" => Color::new(40, 180, 90, 255),
        "blue" => Color::new(40, 110, 220, 255),
        "yellow" => Color::new(240, 200, 40, 255),
        "cyan" => Color::new(40, 200, 220, 255),
        "magenta" => Color::new(220, 40, 200, 255),
        "orange" => Color::new(240, 140, 30, 255),
        "gray" | "grey" => Color::new(128, 128, 128, 255),
        "none" | "transparent" => Color::new(0, 0, 0, 0),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Surface
// ---------------------------------------------------------------------------

/// A top-down RGBA picture owned by the title engine.
struct Surface {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 4]>,
}

impl Surface {
    fn new(width: usize, height: usize, fill: Color) -> Surface {
        Surface {
            width,
            height,
            pixels: vec![fill.to_rgba(); width * height],
        }
    }

    fn from_rgb24(width: usize, height: usize, rgb: &[u8]) -> R<Surface> {
        let expected = width * height * 3;
        if rgb.len() != expected {
            return Err(format!(
                "title_overlay: picture is {} bytes, expected {expected} for {width}x{height}",
                rgb.len()
            ));
        }
        let mut pixels = Vec::with_capacity(width * height);
        for chunk in rgb.chunks_exact(3) {
            pixels.push([chunk[0], chunk[1], chunk[2], 255]);
        }
        Ok(Surface {
            width,
            height,
            pixels,
        })
    }

    fn to_bgra(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for pixel in &self.pixels {
            out.extend([pixel[2], pixel[1], pixel[0], pixel[3]]);
        }
        out
    }

    fn blend(&mut self, x: isize, y: isize, color: Color, alpha: f64) {
        if x < 0 || y < 0 || x >= self.width as isize || y >= self.height as isize {
            return;
        }
        let coverage = (f64::from(color.a) / 255.0) * alpha.clamp(0.0, 1.0);
        if coverage <= 0.0 {
            return;
        }
        let index = y as usize * self.width + x as usize;
        let pixel = &mut self.pixels[index];
        let rest = 1.0 - coverage;
        pixel[0] = over(pixel[0], color.r, coverage, rest);
        pixel[1] = over(pixel[1], color.g, coverage, rest);
        pixel[2] = over(pixel[2], color.b, coverage, rest);
        pixel[3] = (f64::from(pixel[3]) + 255.0 * coverage).round().clamp(0.0, 255.0) as u8;
    }

    /// Fill a rounded rectangle whose edges are antialiased by its own signed
    /// distance field, so corners stay crisp at every size.
    fn fill_rounded(
        &mut self,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        radius: f64,
        color: Color,
        opacity: f64,
    ) {
        if right <= left || bottom <= top {
            return;
        }
        let radius = radius.clamp(0.0, ((right - left).min(bottom - top)) / 2.0);
        let first_x = (left - 1.0).floor().max(0.0) as isize;
        let last_x = (right + 1.0).ceil().min(self.width as f64) as isize;
        let first_y = (top - 1.0).floor().max(0.0) as isize;
        let last_y = (bottom + 1.0).ceil().min(self.height as f64) as isize;
        let centre_x = (left + right) / 2.0;
        let centre_y = (top + bottom) / 2.0;
        let half_x = (right - left) / 2.0;
        let half_y = (bottom - top) / 2.0;
        for py in first_y..last_y {
            for px in first_x..last_x {
                let qx = (px as f64 + 0.5 - centre_x).abs() - (half_x - radius);
                let qy = (py as f64 + 0.5 - centre_y).abs() - (half_y - radius);
                let outside_x = qx.max(0.0);
                let outside_y = qy.max(0.0);
                let distance =
                    outside_x.hypot(outside_y) + qx.max(qy).min(0.0) - radius;
                let coverage = (0.5 - distance).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    self.blend(px, py, color, coverage * opacity);
                }
            }
        }
    }

    /// Count pixels that carry visible lettering, used to prove a render drew
    /// something rather than reporting an empty picture.
    fn covered_pixels(&self) -> usize {
        self.pixels.iter().filter(|p| p[3] > 0).count()
    }

    /// Mean absolute channel difference against another picture of the same
    /// shape, measured only inside the given rectangles.
    fn region_difference(&self, other: &Surface, rects: &[Rect]) -> f64 {
        let mut total = 0.0f64;
        let mut count = 0usize;
        for rect in rects {
            let first_x = rect.x.max(0.0).floor() as usize;
            let last_x = rect.right().min(self.width as f64).ceil() as usize;
            let first_y = rect.y.max(0.0).floor() as usize;
            let last_y = rect.bottom().min(self.height as f64).ceil() as usize;
            for py in first_y..last_y.min(self.height) {
                for px in first_x..last_x.min(self.width) {
                    let index = py * self.width + px;
                    for channel in 0..3 {
                        total += (f64::from(self.pixels[index][channel])
                            - f64::from(other.pixels[index][channel]))
                        .abs();
                        count += 1;
                    }
                }
            }
        }
        if count == 0 {
            0.0
        } else {
            total / count as f64
        }
    }
}

fn over(destination: u8, source: u8, coverage: f64, rest: f64) -> u8 {
    let value = f64::from(source) * coverage + f64::from(destination) * rest;
    value.round().clamp(0.0, 255.0) as u8
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// An axis aligned rectangle in picture pixels.
#[derive(Clone, Copy, Debug)]
struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

impl Rect {
    fn new(x: f64, y: f64, width: f64, height: f64) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    fn right(self) -> f64 {
        self.x + self.width
    }

    fn bottom(self) -> f64 {
        self.y + self.height
    }

    fn describe(self) -> Value {
        json!({
            "x": round(self.x),
            "y": round(self.y),
            "width": round(self.width),
            "height": round(self.height),
        })
    }
}

fn round(value: f64) -> Value {
    let scaled = (value * 1000.0).round() / 1000.0;
    if scaled.fract() == 0.0 {
        json!((scaled * 1000.0) as i64 / 1000)
    } else {
        json!(scaled)
    }
}

/// The broadcast safe areas, held as the fraction of the picture each one
/// insets on every side.
#[derive(Clone, Copy, Debug)]
struct SafeMargins {
    title: f64,
    action: f64,
}

impl SafeMargins {
    fn rect(&self, width: f64, height: f64, title: bool) -> Rect {
        let inset = if title { self.title } else { self.action };
        Rect::new(
            width * inset,
            height * inset,
            width * (1.0 - 2.0 * inset),
            height * (1.0 - 2.0 * inset),
        )
    }

    /// Pull a rectangle inside the safe area, shrinking it first when it is
    /// larger than the area can hold.
    fn clamp(&self, area: Rect, target: Rect) -> Rect {
        let mut width = target.width.min(area.width);
        let mut height = target.height.min(area.height);
        let mut x = target.x.clamp(area.x, (area.x + area.width - width).max(area.x));
        let mut y = target.y.clamp(area.y, (area.y + area.height - height).max(area.y));
        if width < 0.0 {
            width = 0.0;
        }
        if height < 0.0 {
            height = 0.0;
        }
        if x < area.x {
            x = area.x;
        }
        if y < area.y {
            y = area.y;
        }
        Rect::new(x, y, width, height)
    }

    fn holds(&self, area: Rect, target: Rect) -> bool {
        target.x >= area.x - 0.5
            && target.y >= area.y - 0.5
            && target.right() <= area.right() + 0.5
            && target.bottom() <= area.bottom() + 0.5
    }
}

// ---------------------------------------------------------------------------
// Lettering
// ---------------------------------------------------------------------------

/// One lettering shape: a horizontal advance plus the strokes that draw it.
struct Glyph {
    advance: u16,
    strokes: &'static [&'static [(i16, i16)]],
}

/// An accented letter drawn as its base letter plus one or more accent marks.
struct Accented {
    character: char,
    base: char,
    marks: &'static [&'static [(i16, i16)]],
}

/// A letter as it is actually drawn: either a plain glyph or a base glyph plus
/// an accent mark laid over it.
enum Lettering {
    Plain(&'static Glyph),
    Marked {
        base: &'static Glyph,
        marks: &'static [&'static [(i16, i16)]],
    },
}

impl Lettering {
    fn advance(&self) -> u16 {
        match self {
            Lettering::Plain(glyph) => glyph.advance,
            Lettering::Marked { base, .. } => base.advance,
        }
    }

    fn strokes(&self) -> Vec<&'static [(i16, i16)]> {
        let mut strokes: Vec<&'static [(i16, i16)]> = match self {
            Lettering::Plain(glyph) => glyph.strokes.to_vec(),
            Lettering::Marked { base, .. } => base.strokes.to_vec(),
        };
        if let Lettering::Marked { marks, .. } = self {
            strokes.extend_from_slice(marks);
        }
        strokes
    }
}

const ACUTE: &[(i16, i16)] = &[(300, 780), (420, 900)];
const GRAVE: &[(i16, i16)] = &[(420, 780), (300, 900)];
const CIRCUMFLEX: &[(i16, i16)] = &[(290, 790), (360, 900), (430, 790)];
const TILDE: &[(i16, i16)] = &[(270, 810), (340, 900), (430, 810), (500, 900)];
const DIAERESIS_LEFT: &[(i16, i16)] = &[(290, 820), (290, 845)];
const DIAERESIS_RIGHT: &[(i16, i16)] = &[(430, 820), (430, 845)];
const CEDILLA: &[(i16, i16)] = &[(330, 10), (290, -110), (390, -190)];

const ACCENTED: &[Accented] = &[
    Accented { character: 'Á', base: 'A', marks: &[ACUTE] },
    Accented { character: 'À', base: 'A', marks: &[GRAVE] },
    Accented { character: 'Â', base: 'A', marks: &[CIRCUMFLEX] },
    Accented { character: 'Ä', base: 'A', marks: &[DIAERESIS_LEFT, DIAERESIS_RIGHT] },
    Accented { character: 'É', base: 'E', marks: &[ACUTE] },
    Accented { character: 'È', base: 'E', marks: &[GRAVE] },
    Accented { character: 'Ê', base: 'E', marks: &[CIRCUMFLEX] },
    Accented { character: 'Í', base: 'I', marks: &[ACUTE] },
    Accented { character: 'Ì', base: 'I', marks: &[GRAVE] },
    Accented { character: 'Î', base: 'I', marks: &[CIRCUMFLEX] },
    Accented { character: 'Ñ', base: 'N', marks: &[TILDE] },
    Accented { character: 'Ó', base: 'O', marks: &[ACUTE] },
    Accented { character: 'Ò', base: 'O', marks: &[GRAVE] },
    Accented { character: 'Ô', base: 'O', marks: &[CIRCUMFLEX] },
    Accented { character: 'Ö', base: 'O', marks: &[DIAERESIS_LEFT, DIAERESIS_RIGHT] },
    Accented { character: 'Ú', base: 'U', marks: &[ACUTE] },
    Accented { character: 'Ù', base: 'U', marks: &[GRAVE] },
    Accented { character: 'Û', base: 'U', marks: &[CIRCUMFLEX] },
    Accented { character: 'Ç', base: 'C', marks: &[CEDILLA] },
    Accented { character: 'á', base: 'a', marks: &[ACUTE] },
    Accented { character: 'à', base: 'a', marks: &[GRAVE] },
    Accented { character: 'â', base: 'a', marks: &[CIRCUMFLEX] },
    Accented { character: 'ä', base: 'a', marks: &[DIAERESIS_LEFT, DIAERESIS_RIGHT] },
    Accented { character: 'é', base: 'e', marks: &[ACUTE] },
    Accented { character: 'è', base: 'e', marks: &[GRAVE] },
    Accented { character: 'ê', base: 'e', marks: &[CIRCUMFLEX] },
    Accented { character: 'í', base: 'i', marks: &[ACUTE] },
    Accented { character: 'ì', base: 'i', marks: &[GRAVE] },
    Accented { character: 'î', base: 'i', marks: &[CIRCUMFLEX] },
    Accented { character: 'ñ', base: 'n', marks: &[TILDE] },
    Accented { character: 'ó', base: 'o', marks: &[ACUTE] },
    Accented { character: 'ò', base: 'o', marks: &[GRAVE] },
    Accented { character: 'ô', base: 'o', marks: &[CIRCUMFLEX] },
    Accented { character: 'ö', base: 'o', marks: &[DIAERESIS_LEFT, DIAERESIS_RIGHT] },
    Accented { character: 'ú', base: 'u', marks: &[ACUTE] },
    Accented { character: 'ù', base: 'u', marks: &[GRAVE] },
    Accented { character: 'û', base: 'u', marks: &[CIRCUMFLEX] },
    Accented { character: 'ç', base: 'c', marks: &[CEDILLA] },
];

const STROKES: &[(&str, Glyph)] = &[
    (" ", Glyph { advance: 260, strokes: &[] }),
    ("!", Glyph {
        advance: 280,
        strokes: &[&[(140, 700), (140, 200)], &[(140, 10), (140, 35)]],
    }),
    ("\"", Glyph {
        advance: 380,
        strokes: &[&[(110, 700), (110, 520)], &[(270, 700), (270, 520)]],
    }),
    ("'", Glyph { advance: 240, strokes: &[&[(120, 700), (120, 520)]] }),
    ("(", Glyph { advance: 340, strokes: &[&[(260, 720), (120, 500), (80, 250), (120, 0), (260, -220)]] }),
    (")", Glyph { advance: 340, strokes: &[&[(80, 720), (220, 500), (260, 250), (220, 0), (80, -220)]] }),
    ("+", Glyph {
        advance: 560,
        strokes: &[&[(60, 300), (500, 300)], &[(280, 80), (280, 520)]],
    }),
    (",", Glyph {
        advance: 280,
        strokes: &[&[(140, 10), (140, 35)], &[(165, 15), (105, -135)]],
    }),
    ("-", Glyph { advance: 380, strokes: &[&[(60, 250), (320, 250)]] }),
    (".", Glyph { advance: 280, strokes: &[&[(140, 10), (140, 35)]] }),
    ("/", Glyph { advance: 420, strokes: &[&[(40, -60), (380, 760)]] }),
    ("0", Glyph {
        advance: 580,
        strokes: &[&[(290, 700), (450, 610), (520, 350), (450, 90), (290, 0), (130, 90), (60, 350), (130, 610), (290, 700)]],
    }),
    ("1", Glyph { advance: 380, strokes: &[&[(60, 530), (230, 700), (230, 0)]] }),
    ("2", Glyph {
        advance: 580,
        strokes: &[&[(60, 580), (170, 690), (370, 710), (510, 610), (520, 450), (60, 0), (530, 0)]],
    }),
    ("3", Glyph {
        advance: 580,
        strokes: &[
            &[(70, 610), (200, 700), (380, 700), (500, 610), (500, 470), (390, 390), (220, 390)],
            &[(390, 390), (510, 300), (510, 110), (390, 0), (200, 0), (70, 90)],
        ],
    }),
    ("4", Glyph {
        advance: 600,
        strokes: &[&[(420, 0), (420, 700), (40, 230), (540, 230)]],
    }),
    ("5", Glyph {
        advance: 580,
        strokes: &[&[(500, 700), (120, 700), (95, 410), (260, 480), (430, 440), (520, 300), (490, 110), (330, 0), (150, 0), (60, 100)]],
    }),
    ("6", Glyph {
        advance: 580,
        strokes: &[&[(450, 630), (290, 700), (140, 610), (70, 390), (90, 150), (230, 10), (400, 20), (510, 140), (495, 300), (360, 390), (190, 375), (80, 265)]],
    }),
    ("7", Glyph { advance: 550, strokes: &[&[(50, 700), (510, 700), (230, 0)]] }),
    ("8", Glyph {
        advance: 580,
        strokes: &[
            &[(290, 700), (150, 645), (130, 505), (290, 405), (450, 505), (430, 645), (290, 700)],
            &[(290, 405), (110, 305), (130, 110), (290, 0), (450, 110), (470, 305), (290, 405)],
        ],
    }),
    ("9", Glyph {
        advance: 580,
        strokes: &[&[(130, 70), (290, 0), (440, 90), (510, 310), (490, 550), (350, 690), (180, 680), (70, 570), (85, 410), (210, 320), (380, 335), (490, 435)]],
    }),
    (":", Glyph {
        advance: 280,
        strokes: &[&[(140, 300), (140, 325)], &[(140, 10), (140, 35)]],
    }),
    (";", Glyph {
        advance: 280,
        strokes: &[&[(140, 300), (140, 325)], &[(165, 15), (105, -135)]],
    }),
    ("<", Glyph { advance: 520, strokes: &[&[(440, 600), (80, 300), (440, 0)]] }),
    ("=", Glyph {
        advance: 560,
        strokes: &[&[(60, 400), (500, 400)], &[(60, 200), (500, 200)]],
    }),
    (">", Glyph { advance: 520, strokes: &[&[(80, 600), (440, 300), (80, 0)]] }),
    ("?", Glyph {
        advance: 520,
        strokes: &[&[(60, 580), (180, 690), (340, 710), (450, 620), (450, 480), (260, 380), (260, 250)], &[(260, 10), (260, 35)]],
    }),
    ("@", Glyph {
        advance: 780,
        strokes: &[&[(600, 120), (480, 20), (300, -10), (130, 90), (70, 330), (140, 560), (320, 680), (520, 660), (660, 540), (700, 330), (660, 180), (520, 120), (420, 200), (400, 380), (460, 470), (560, 450)]],
    }),
    ("A", Glyph {
        advance: 660,
        strokes: &[&[(20, 0), (330, 700), (640, 0)], &[(140, 245), (520, 245)]],
    }),
    ("B", Glyph {
        advance: 620,
        strokes: &[
            &[(30, 0), (30, 700)],
            &[(30, 700), (400, 700), (520, 615), (520, 485), (400, 400), (30, 400)],
            &[(30, 400), (430, 400), (560, 305), (560, 105), (430, 0), (30, 0)],
        ],
    }),
    ("C", Glyph {
        advance: 640,
        strokes: &[&[(580, 560), (450, 690), (250, 715), (95, 600), (50, 350), (95, 105), (250, -10), (450, 15), (580, 145)]],
    }),
    ("D", Glyph {
        advance: 640,
        strokes: &[
            &[(30, 0), (30, 700)],
            &[(30, 700), (330, 700), (530, 570), (590, 350), (530, 130), (330, 0), (30, 0)],
        ],
    }),
    ("E", Glyph {
        advance: 580,
        strokes: &[&[(520, 700), (30, 700), (30, 0), (520, 0)], &[(30, 360), (430, 360)]],
    }),
    ("F", Glyph {
        advance: 560,
        strokes: &[&[(520, 700), (30, 700), (30, 0)], &[(30, 360), (430, 360)]],
    }),
    ("G", Glyph {
        advance: 660,
        strokes: &[&[(590, 560), (460, 690), (250, 715), (95, 600), (50, 350), (95, 105), (250, -10), (460, 10), (600, 140), (600, 330), (380, 330)]],
    }),
    ("H", Glyph {
        advance: 640,
        strokes: &[&[(30, 0), (30, 700)], &[(610, 0), (610, 700)], &[(30, 355), (610, 355)]],
    }),
    ("I", Glyph { advance: 320, strokes: &[&[(160, 0), (160, 700)]] }),
    ("J", Glyph {
        advance: 560,
        strokes: &[&[(430, 700), (430, 190), (370, 40), (230, -10), (110, 60), (80, 190)]],
    }),
    ("K", Glyph {
        advance: 620,
        strokes: &[&[(30, 0), (30, 700)], &[(560, 700), (180, 330)], &[(300, 455), (580, 0)]],
    }),
    ("L", Glyph { advance: 560, strokes: &[&[(30, 700), (30, 0), (520, 0)]] }),
    ("M", Glyph {
        advance: 720,
        strokes: &[&[(30, 0), (30, 700), (360, 180), (690, 700), (690, 0)]],
    }),
    ("N", Glyph { advance: 680, strokes: &[&[(30, 0), (30, 700), (650, 0), (650, 700)]] }),
    ("O", Glyph {
        advance: 680,
        strokes: &[&[(340, 710), (150, 640), (70, 350), (150, 60), (340, -10), (530, 60), (610, 350), (530, 640), (340, 710)]],
    }),
    ("P", Glyph {
        advance: 600,
        strokes: &[&[(30, 0), (30, 700)], &[(30, 700), (400, 700), (530, 610), (530, 430), (400, 340), (30, 340)]],
    }),
    ("Q", Glyph {
        advance: 680,
        strokes: &[
            &[(340, 710), (150, 640), (70, 350), (150, 60), (340, -10), (530, 60), (610, 350), (530, 640), (340, 710)],
            &[(430, 180), (620, -40)],
        ],
    }),
    ("R", Glyph {
        advance: 620,
        strokes: &[
            &[(30, 0), (30, 700)],
            &[(30, 700), (400, 700), (530, 610), (530, 430), (400, 340), (30, 340)],
            &[(330, 340), (560, 0)],
        ],
    }),
    ("S", Glyph {
        advance: 600,
        strokes: &[&[(540, 580), (410, 690), (210, 710), (80, 620), (80, 470), (210, 390), (400, 360), (520, 280), (520, 120), (390, 10), (180, 10), (60, 110)]],
    }),
    ("T", Glyph { advance: 600, strokes: &[&[(30, 700), (570, 700)], &[(300, 700), (300, 0)]] }),
    ("U", Glyph {
        advance: 660,
        strokes: &[&[(30, 700), (30, 190), (110, 40), (330, -10), (550, 40), (630, 190), (630, 700)]],
    }),
    ("V", Glyph { advance: 660, strokes: &[&[(20, 700), (330, 0), (640, 700)]] }),
    ("W", Glyph {
        advance: 820,
        strokes: &[&[(20, 700), (210, 0), (410, 520), (610, 0), (800, 700)]],
    }),
    ("X", Glyph {
        advance: 640,
        strokes: &[&[(30, 700), (610, 0)], &[(610, 700), (30, 0)]],
    }),
    ("Y", Glyph {
        advance: 620,
        strokes: &[&[(20, 700), (310, 350), (600, 700)], &[(310, 350), (310, 0)]],
    }),
    ("Z", Glyph { advance: 600, strokes: &[&[(40, 700), (560, 700), (40, 0), (560, 0)]] }),
    ("[", Glyph {
        advance: 340,
        strokes: &[&[(260, 720), (100, 720), (100, -220), (260, -220)]],
    }),
    ("\\", Glyph { advance: 420, strokes: &[&[(380, -60), (40, 760)]] }),
    ("]", Glyph {
        advance: 340,
        strokes: &[&[(80, 720), (240, 720), (240, -220), (80, -220)]],
    }),
    ("^", Glyph { advance: 480, strokes: &[&[(60, 400), (240, 650), (420, 400)]] }),
    ("_", Glyph { advance: 560, strokes: &[&[(40, -40), (520, -40)]] }),
    ("`", Glyph { advance: 300, strokes: &[&[(100, 700), (200, 560)]] }),
    ("a", Glyph {
        advance: 560,
        strokes: &[
            &[(470, 440), (320, 500), (150, 450), (100, 300), (160, 140), (330, 100), (470, 170)],
            &[(470, 500), (470, 0)],
        ],
    }),
    ("b", Glyph {
        advance: 580,
        strokes: &[
            &[(30, 750), (30, 0)],
            &[(30, 300), (170, 470), (350, 500), (490, 400), (520, 230), (420, 70), (240, 40), (80, 140)],
        ],
    }),
    ("c", Glyph {
        advance: 540,
        strokes: &[&[(490, 420), (350, 500), (180, 480), (70, 350), (70, 170), (180, 40), (350, 20), (490, 100)]],
    }),
    ("d", Glyph {
        advance: 580,
        strokes: &[
            &[(520, 750), (520, 0)],
            &[(520, 300), (380, 470), (200, 500), (60, 400), (30, 230), (130, 70), (310, 40), (470, 140)],
        ],
    }),
    ("e", Glyph {
        advance: 560,
        strokes: &[&[(60, 270), (480, 270), (440, 110), (300, 30), (140, 60), (50, 200), (90, 390), (250, 490), (430, 470), (500, 400)]],
    }),
    ("f", Glyph {
        advance: 380,
        strokes: &[&[(500, 700), (380, 620), (330, 520), (330, 0)], &[(120, 470), (520, 470)]],
    }),
    ("g", Glyph {
        advance: 580,
        strokes: &[
            &[(490, 470), (340, 510), (170, 470), (100, 330), (150, 150), (320, 90), (480, 160)],
            &[(490, 490), (490, -40), (430, -170), (280, -210), (120, -170)],
        ],
    }),
    ("h", Glyph {
        advance: 580,
        strokes: &[
            &[(30, 750), (30, 0)],
            &[(30, 300), (170, 470), (340, 500), (480, 410), (520, 250), (520, 0)],
        ],
    }),
    ("i", Glyph {
        advance: 260,
        strokes: &[&[(130, 620), (130, 645)], &[(130, 0), (130, 470)]],
    }),
    ("j", Glyph {
        advance: 300,
        strokes: &[&[(190, 620), (190, 645)], &[(190, 470), (190, -40), (130, -170), (0, -210)]],
    }),
    ("k", Glyph {
        advance: 560,
        strokes: &[&[(30, 750), (30, 0)], &[(480, 470), (150, 220)], &[(260, 300), (500, 0)]],
    }),
    ("l", Glyph { advance: 280, strokes: &[&[(140, 750), (140, 0)]] }),
    ("m", Glyph {
        advance: 820,
        strokes: &[
            &[(30, 500), (30, 0)],
            &[(30, 300), (150, 470), (300, 490), (400, 400), (410, 250), (410, 0)],
            &[(410, 300), (530, 470), (680, 490), (780, 400), (790, 250), (790, 0)],
        ],
    }),
    ("n", Glyph {
        advance: 580,
        strokes: &[
            &[(30, 500), (30, 0)],
            &[(30, 300), (170, 470), (340, 500), (480, 410), (520, 250), (520, 0)],
        ],
    }),
    ("o", Glyph {
        advance: 580,
        strokes: &[&[(290, 500), (130, 430), (60, 260), (130, 90), (290, 20), (450, 90), (520, 260), (450, 430), (290, 500)]],
    }),
    ("p", Glyph {
        advance: 580,
        strokes: &[
            &[(30, 500), (30, -210)],
            &[(30, 300), (170, 470), (350, 500), (490, 400), (520, 230), (420, 70), (240, 40), (80, 140)],
        ],
    }),
    ("q", Glyph {
        advance: 580,
        strokes: &[
            &[(520, 500), (520, -210)],
            &[(520, 300), (380, 470), (200, 500), (60, 400), (30, 230), (130, 70), (310, 40), (470, 140)],
        ],
    }),
    ("r", Glyph {
        advance: 400,
        strokes: &[&[(30, 500), (30, 0)], &[(30, 300), (140, 450), (300, 490), (380, 470)]],
    }),
    ("s", Glyph {
        advance: 520,
        strokes: &[&[(460, 430), (330, 500), (170, 490), (70, 410), (90, 290), (230, 240), (370, 210), (450, 130), (420, 30), (260, 10), (110, 60)]],
    }),
    ("t", Glyph {
        advance: 400,
        strokes: &[&[(180, 700), (180, 140), (250, 30), (370, 20)], &[(40, 470), (360, 470)]],
    }),
    ("u", Glyph {
        advance: 580,
        strokes: &[
            &[(30, 500), (30, 220), (70, 80), (210, 20), (390, 40), (520, 180)],
            &[(520, 500), (520, 0)],
        ],
    }),
    ("v", Glyph { advance: 540, strokes: &[&[(20, 500), (270, 0), (520, 500)]] }),
    ("w", Glyph {
        advance: 760,
        strokes: &[&[(20, 500), (180, 0), (380, 420), (580, 0), (740, 500)]],
    }),
    ("x", Glyph {
        advance: 540,
        strokes: &[&[(30, 500), (510, 0)], &[(510, 500), (30, 0)]],
    }),
    ("y", Glyph {
        advance: 540,
        strokes: &[&[(20, 500), (270, 0)], &[(520, 500), (270, 0), (180, -160), (40, -210)]],
    }),
    ("z", Glyph { advance: 520, strokes: &[&[(40, 500), (480, 500), (40, 0), (480, 0)]] }),
    ("{", Glyph {
        advance: 380,
        strokes: &[&[(300, 720), (180, 660), (150, 520), (150, 400), (80, 250), (150, 100), (150, -20), (180, -160), (300, -220)]],
    }),
    ("|", Glyph { advance: 300, strokes: &[&[(150, -100), (150, 760)]] }),
    ("}", Glyph {
        advance: 380,
        strokes: &[&[(80, 720), (200, 660), (230, 520), (230, 400), (300, 250), (230, 100), (230, -20), (200, -160), (80, -220)]],
    }),
    ("~", Glyph { advance: 560, strokes: &[&[(60, 280), (180, 380), (340, 220), (460, 320)]] }),
    ("#", Glyph {
        advance: 600,
        strokes: &[&[(180, 0), (260, 700)], &[(400, 0), (480, 700)], &[(80, 230), (540, 230)], &[(60, 470), (520, 470)]],
    }),
    ("$", Glyph {
        advance: 580,
        strokes: &[&[(480, 580), (350, 660), (180, 650), (80, 570), (100, 450), (240, 400), (380, 370), (470, 290), (440, 170), (280, 120), (120, 180)], &[(280, 720), (280, -40)]],
    }),
    ("%", Glyph {
        advance: 760,
        strokes: &[
            &[(80, 0), (680, 700)],
            &[(180, 700), (80, 600), (180, 500), (280, 600), (180, 700)],
            &[(580, 200), (480, 100), (580, 0), (680, 100), (580, 200)],
        ],
    }),
    ("&", Glyph {
        advance: 660,
        strokes: &[&[(520, 0), (180, 420), (160, 580), (260, 690), (400, 680), (480, 570), (400, 430), (120, 240), (120, 80), (240, 0), (420, 20), (600, 220)]],
    }),
    ("*", Glyph {
        advance: 440,
        strokes: &[&[(220, 620), (220, 340)], &[(90, 560), (350, 400)], &[(350, 560), (90, 400)]],
    }),
];

/// The built-in lettering, keyed by the character it stands for.
fn font_table() -> &'static BTreeMap<char, Lettering> {
    static TABLE: OnceLock<BTreeMap<char, Lettering>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table: BTreeMap<char, Lettering> = BTreeMap::new();
        for (name, glyph) in STROKES {
            if let Some(character) = name.chars().next() {
                table.insert(character, Lettering::Plain(glyph));
            }
        }
        for accent in ACCENTED {
            if let Some((_, base)) = STROKES.iter().find(|(name, _)| name.chars().next() == Some(accent.base)) {
                table.insert(
                    accent.character,
                    Lettering::Marked {
                        base,
                        marks: accent.marks,
                    },
                );
            }
        }
        table
    })
}

/// The lettering for one character, or `None` when the font has no such letter.
fn lettering(character: char) -> Option<&'static Lettering> {
    font_table().get(&character)
}

/// Letter spacing applied on top of the caller's tracking so lettering stays
/// legible at small sizes.
fn spacing(tracking: f64, scale: f64) -> f64 {
    tracking + scale * 40.0
}

/// Width of a string in picture pixels at the given scale.
fn measure(text: &str, scale: f64, tracking: f64) -> f64 {
    let gap = spacing(tracking, scale);
    text.chars()
        .map(|character| match lettering(character) {
            Some(letter) => f64::from(letter.advance()) * scale + gap,
            None => scale * 350.0 + gap,
        })
        .sum()
}

/// Break `text` into lines no wider than `max_width`, honouring hard newlines
/// and cutting a single word that cannot fit.
fn wrap(text: &str, max_width: f64, scale: f64, tracking: f64) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for paragraph in text.split('\n') {
        let mut current = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if current.is_empty() {
                word.to_string()
            } else {
                format!("{current} {word}")
            };
            if current.is_empty() || measure(&candidate, scale, tracking) <= max_width {
                current = candidate;
            } else {
                lines.push(std::mem::take(&mut current));
                current = word.to_string();
            }
            while measure(&current, scale, tracking) > max_width && current.chars().count() > 1 {
                let mut taken = String::new();
                let mut cut = 0;
                for character in current.chars() {
                    let next = format!("{taken}{character}");
                    if !taken.is_empty() && measure(&next, scale, tracking) > max_width {
                        break;
                    }
                    taken = next;
                    cut += 1;
                }
                let rest: String = current.chars().skip(cut).collect();
                lines.push(taken);
                current = rest;
            }
        }
        lines.push(current);
    }
    lines
}

/// A block of wrapped lettering ready to be drawn.
struct Block {
    lines: Vec<String>,
    width: f64,
    height: f64,
    line_height: f64,
    cap: f64,
}

impl Block {
    fn new(text: &str, max_width: f64, size: f64, tracking: f64, line_spacing: f64) -> Block {
        let scale = size / EM;
        let lines = wrap(text, max_width, scale, tracking);
        let width = lines
            .iter()
            .map(|line| measure(line, scale, tracking))
            .fold(0.0f64, f64::max);
        let cap = size * CAP;
        let line_height = size * line_spacing;
        let height = if lines.is_empty() {
            0.0
        } else {
            cap + size * DESCENT + line_height * (lines.len() as f64 - 1.0)
        };
        Block {
            lines,
            width,
            height,
            line_height,
            cap,
        }
    }

    fn line_count(&self) -> usize {
        self.lines.len()
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

fn distance_to_segment(
    px: f64,
    py: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let length = dx * dx + dy * dy;
    if length <= f64::EPSILON {
        return (px - ax).hypot(py - ay);
    }
    let mut share = ((px - ax) * dx + (py - ay) * dy) / length;
    share = share.clamp(0.0, 1.0);
    let cx = ax + share * dx;
    let cy = ay + share * dy;
    (px - cx).hypot(py - cy)
}

/// Draw every stroke of one letter, antialiased by distance to the stroke
/// centre line so the result stays crisp at any size.
fn draw_strokes(
    surface: &mut Surface,
    strokes: &[&[(i16, i16)]],
    origin_x: f64,
    baseline_y: f64,
    scale: f64,
    half_width: f64,
    color: Color,
    opacity: f64,
) {
    if opacity <= 0.0 || half_width <= 0.0 {
        return;
    }
    let mut min_x = f64::MAX;
    let mut min_y = f64::MAX;
    let mut max_x = f64::MIN;
    let mut max_y = f64::MIN;
    for stroke in strokes {
        for point in *stroke {
            min_x = min_x.min(f64::from(point.0));
            min_y = min_y.min(f64::from(point.1));
            max_x = max_x.max(f64::from(point.0));
            max_y = max_y.max(f64::from(point.1));
        }
    }
    if min_x > max_x {
        return;
    }
    let to_x = |value: f64| origin_x + value * scale;
    let to_y = |value: f64| baseline_y - value * scale;
    let left = (to_x(min_x) - half_width - 1.0).floor().max(0.0) as isize;
    let right = (to_x(max_x) + half_width + 2.0).ceil().min(surface.width as f64) as isize;
    let top = (to_y(max_y) - half_width - 1.0).floor().max(0.0) as isize;
    let bottom = (to_y(min_y) + half_width + 2.0).ceil().min(surface.height as f64) as isize;
    for py in top..bottom {
        for px in left..right {
            let cx = px as f64 + 0.5;
            let cy = py as f64 + 0.5;
            let mut nearest = f64::MAX;
            for stroke in strokes {
                match *stroke {
                    [] => {}
                    [point] => {
                        let dx = cx - to_x(f64::from(point.0));
                        let dy = cy - to_y(f64::from(point.1));
                        nearest = nearest.min(dx.hypot(dy));
                    }
                    points => {
                        for pair in points.windows(2) {
                            nearest = nearest.min(distance_to_segment(
                                cx,
                                cy,
                                to_x(f64::from(pair[0].0)),
                                to_y(f64::from(pair[0].1)),
                                to_x(f64::from(pair[1].0)),
                                to_y(f64::from(pair[1].1)),
                            ));
                        }
                    }
                }
            }
            let coverage = (half_width + 0.5 - nearest).clamp(0.0, 1.0);
            if coverage > 0.0 {
                surface.blend(px, py, color, coverage * opacity);
            }
        }
    }
}

/// Where one line of lettering lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Horizontal {
    Left,
    Center,
    Right,
}

/// One run of lettering drawn as part of a title.
struct TextRun {
    block: Block,
    x: f64,
    top: f64,
    size: f64,
    tracking: f64,
    color: Color,
    outline: Option<(Color, f64)>,
    shadow: Option<(Color, f64)>,
}

impl TextRun {
    fn draw(&self, surface: &mut Surface, opacity: f64, shift_x: f64, shift_y: f64) {
        let scale = self.size / EM;
        let half_width = self.size * STROKE;
        let outline_half = self
            .outline
            .map(|(_, width)| half_width + width.max(0.0))
            .unwrap_or(half_width);
        if let Some((color, _)) = self.shadow {
            let offset = self.size * 0.06;
            for (index, line) in self.block.lines.iter().enumerate() {
                let baseline = self.top + self.block.cap + index as f64 * self.block.line_height;
                draw_line(
                    surface,
                    line,
                    self.x + shift_x + offset,
                    baseline + shift_y + offset,
                    scale,
                    self.tracking,
                    outline_half,
                    color,
                    opacity,
                );
            }
        }
        if let Some((color, _)) = self.outline {
            for (index, line) in self.block.lines.iter().enumerate() {
                let baseline = self.top + self.block.cap + index as f64 * self.block.line_height;
                draw_line(
                    surface,
                    line,
                    self.x + shift_x,
                    baseline + shift_y,
                    scale,
                    self.tracking,
                    outline_half,
                    color,
                    opacity,
                );
            }
        }
        for (index, line) in self.block.lines.iter().enumerate() {
            let baseline = self.top + self.block.cap + index as f64 * self.block.line_height;
            draw_line(
                surface,
                line,
                self.x + shift_x,
                baseline + shift_y,
                scale,
                self.tracking,
                half_width,
                self.color,
                opacity,
            );
        }
    }
}

fn draw_line(
    surface: &mut Surface,
    line: &str,
    left: f64,
    baseline: f64,
    scale: f64,
    tracking: f64,
    half_width: f64,
    color: Color,
    opacity: f64,
) {
    let gap = spacing(tracking, scale);
    let mut cursor = left;
    for character in line.chars() {
        if let Some(letter) = lettering(character) {
            let strokes = letter.strokes();
            draw_strokes(
                surface,
                &strokes,
                cursor,
                baseline,
                scale,
                half_width,
                color,
                opacity,
            );
            cursor += f64::from(letter.advance()) * scale + gap;
        } else {
            cursor += scale * 350.0 + gap;
        }
    }
}

/// A rectangle drawn behind lettering.
struct Panel {
    rect: Rect,
    fill: Option<Color>,
    radius: f64,
}

impl Panel {
    fn draw(&self, surface: &mut Surface, opacity: f64, shift_x: f64, shift_y: f64) {
        if let Some(color) = self.fill {
            surface.fill_rounded(
                self.rect.x + shift_x,
                self.rect.y + shift_y,
                self.rect.right() + shift_x,
                self.rect.bottom() + shift_y,
                self.radius,
                color,
                opacity,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Specification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    StaticTitle,
    LowerThird,
    Ticker,
}

impl Mode {
    fn parse(raw: &str) -> R<Mode> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "static_title" | "statictitle" | "title" => Mode::StaticTitle,
            "lower_third" | "lowerthird" | "chyron" => Mode::LowerThird,
            "ticker" | "crawl" => Mode::Ticker,
            other => {
                return Err(format!(
                    "title_overlay: {other:?} is not a mode (expected static_title, lower_third or ticker)"
                ))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Mode::StaticTitle => "static_title",
            Mode::LowerThird => "lower_third",
            Mode::Ticker => "ticker",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Crawl {
    Left,
    Right,
    Up,
    Down,
}

impl Crawl {
    fn parse(raw: &str) -> R<Crawl> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "left" => Crawl::Left,
            "right" => Crawl::Right,
            "up" => Crawl::Up,
            "down" => Crawl::Down,
            other => {
                return Err(format!(
                    "title_overlay: {other:?} is not a crawl direction (expected left, right, up or down)"
                ))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Crawl::Left => "left",
            Crawl::Right => "right",
            Crawl::Up => "up",
            Crawl::Down => "down",
        }
    }
}

/// Every knob a title carries, resolved from the request and the persisted
/// settings the request omitted.
struct Spec {
    mode: Mode,
    headline: String,
    subtitle: String,
    width: u32,
    height: u32,
    font_size: f64,
    subtitle_size: f64,
    tracking: f64,
    line_spacing: f64,
    text_color: Color,
    subtitle_color: Color,
    background_color: Color,
    background: bool,
    opaque: bool,
    corner_radius: f64,
    padding: f64,
    outline_color: Option<Color>,
    outline_width: f64,
    shadow: bool,
    shadow_color: Color,
    align_x: Horizontal,
    align_y: Vertical,
    start_seconds: f64,
    end_seconds: f64,
    fade_in: f64,
    fade_out: f64,
    slide: f64,
    accent_color: Color,
    accent_width: f64,
    crawl: Crawl,
    scroll_speed: f64,
    loop_crawl: bool,
    format: String,
    safe: SafeMargins,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vertical {
    Top,
    Middle,
    Bottom,
}

impl Vertical {
    fn parse(raw: &str) -> R<Vertical> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "top" => Vertical::Top,
            "middle" | "center" => Vertical::Middle,
            "bottom" => Vertical::Bottom,
            other => {
                return Err(format!(
                    "title_overlay: {other:?} is not a vertical anchor (expected top, middle or bottom)"
                ))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Vertical::Top => "top",
            Vertical::Middle => "middle",
            Vertical::Bottom => "bottom",
        }
    }
}

fn text_field(x: &Value, key: &str) -> Option<String> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn number_field(x: &Value, key: &str) -> Option<f64> {
    x.get(key).and_then(Value::as_f64).filter(|v| v.is_finite())
}

fn bool_field(x: &Value, key: &str) -> Option<bool> {
    x.get(key).and_then(Value::as_bool)
}

fn positive(value: f64, key: &str) -> R<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("title_overlay: {key} must be a positive number, got {value}"))
    }
}

fn within(value: f64, low: f64, high: f64, key: &str) -> R<f64> {
    if value.is_finite() && value >= low && value <= high {
        Ok(value)
    } else {
        Err(format!("title_overlay: {key} must be between {low} and {high}, got {value}"))
    }
}

impl Spec {
    /// Resolve a specification from a request, falling back to the persisted
    /// `title_overlay.*` settings for every field the request omits.
    fn read(x: &Value) -> R<Spec> {
        let settings = crate::engine_cli::runtime_settings()?;
        let persisted = |key: &str| -> Option<Value> {
            settings
                .get_with_origin(&format!("title_overlay.{key}"))
                .ok()
                .filter(|(_, origin)| {
                    !matches!(origin, crate::settings_registry::Origin::BuiltInDefault)
                })
                .map(|(value, _)| value.to_json())
        };
        let pick = |key: &str| -> Option<Value> {
            x.get(key)
                .filter(|value| !value.is_null())
                .cloned()
                .or_else(|| persisted(key))
        };
        let number = |key: &str, fallback: f64| -> R<f64> {
            match pick(key) {
                Some(Value::Number(value)) => Ok(value.as_f64().unwrap_or(fallback)),
                Some(other) => Err(format!(
                    "title_overlay: {key} must be a number, got {other}"
                )),
                None => Ok(fallback),
            }
        };
        let flag = |key: &str, fallback: bool| -> R<bool> {
            match pick(key) {
                Some(Value::Bool(value)) => Ok(value),
                Some(other) => Err(format!(
                    "title_overlay: {key} must be a boolean, got {other}"
                )),
                None => Ok(fallback),
            }
        };
        let colour = |key: &str, fallback: Color| -> R<Color> {
            let parsed = match pick(key) {
                Some(Value::String(value)) => Color::parse(&value),
                Some(other) => Color::parse(&other.to_string()),
                None => Ok(fallback),
            };
            parsed.map_err(|error| {
                format!(
                    "title_overlay: {key}: {}",
                    error.strip_prefix("title_overlay: ").unwrap_or(&error)
                )
            })
        };

        let mode = match pick("mode") {
            Some(Value::String(value)) => Mode::parse(&value)?,
            Some(other) => {
                return Err(format!("title_overlay: mode must be a string, got {other}"))
            }
            None => Mode::LowerThird,
        };
        let headline = match pick("headline") {
            Some(Value::String(value)) => value,
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let subtitle = match pick("subtitle") {
            Some(Value::String(value)) => value,
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let width = number("width", 1920.0)?;
        let height = number("height", 1080.0)?;
        if width < 16.0 || height < 16.0 {
            return Err(format!(
                "title_overlay: width and height must each be at least 16 pixels, got {width}x{height}"
            ));
        }
        if width > 7680.0 || height > 4320.0 {
            return Err(format!(
                "title_overlay: width and height must each stay inside 7680x4320, got {width}x{height}"
            ));
        }
        let width = width as u32;
        let height = height as u32;
        let font_size = positive(number("font_size", 64.0)?, "font_size")?;
        if font_size > 1024.0 {
            return Err(format!(
                "title_overlay: font_size must stay inside 1024, got {font_size}"
            ));
        }
        let subtitle_size = positive(
            number("subtitle_size", (font_size * 0.55).max(12.0))?,
            "subtitle_size",
        )?;
        let tracking = number("tracking", 0.0)?;
        let line_spacing = within(number("line_spacing", 1.25)?, 0.8, 3.0, "line_spacing")?;
        let text_color = colour("text_color", Color::new(255, 255, 255, 255))?;
        let subtitle_color = colour("subtitle_color", Color::new(226, 226, 226, 255))?;
        let background_color = colour("background_color", Color::new(0, 0, 0, 179))?;
        let background = flag("background", true)?;
        let opaque = flag("opaque", false)?;
        let corner_radius = number("corner_radius", 6.0)?;
        if corner_radius < 0.0 {
            return Err(format!(
                "title_overlay: corner_radius cannot be negative, got {corner_radius}"
            ));
        }
        let padding = number("padding", 18.0)?;
        if padding < 0.0 {
            return Err(format!(
                "title_overlay: padding cannot be negative, got {padding}"
            ));
        }
        let outline_color = match pick("outline_color") {
            Some(Value::Null) | None => None,
            Some(_) => Some(colour("outline_color", Color::new(0, 0, 0, 0))?),
        };
        let outline_width = number("outline_width", 0.0)?;
        if outline_width < 0.0 || outline_width > 64.0 {
            return Err(format!(
                "title_overlay: outline_width must be between 0 and 64, got {outline_width}"
            ));
        }
        let shadow = flag("shadow", true)?;
        let shadow_color = colour("shadow_color", Color::new(0, 0, 0, 200))?;
        let align_x = match pick("align_x") {
            Some(Value::String(value)) => Horizontal::parse(&value)?,
            Some(Value::Null) | None => Horizontal::Left,
            Some(other) => {
                return Err(format!("title_overlay: align_x must be a string, got {other}"))
            }
        };
        let align_y = match pick("align_y") {
            Some(Value::String(value)) => Vertical::parse(&value)?,
            Some(Value::Null) | None => Vertical::Bottom,
            Some(other) => {
                return Err(format!("title_overlay: align_y must be a string, got {other}"))
            }
        };
        let start_seconds = number("start_seconds", 0.0)?;
        let end_seconds = number("end_seconds", 5.0)?;
        if start_seconds < 0.0 {
            return Err(format!(
                "title_overlay: start_seconds cannot be negative, got {start_seconds}"
            ));
        }
        if end_seconds <= start_seconds {
            return Err(format!(
                "title_overlay: end_seconds must be after start_seconds ({start_seconds}), got {end_seconds}"
            ));
        }
        let fade_in = within(number("fade_in", 0.5)?, 0.0, 60.0, "fade_in")?;
        let fade_out = within(number("fade_out", 0.5)?, 0.0, 60.0, "fade_out")?;
        let slide = number("slide", 40.0)?;
        if slide < 0.0 {
            return Err(format!(
                "title_overlay: slide cannot be negative, got {slide}"
            ));
        }
        let accent_color = colour("accent_color", Color::new(220, 40, 40, 255))?;
        let accent_width = number("accent_width", 8.0)?;
        if accent_width < 0.0 || accent_width > 256.0 {
            return Err(format!(
                "title_overlay: accent_width must be between 0 and 256, got {accent_width}"
            ));
        }
        let crawl = match pick("crawl") {
            Some(Value::String(value)) => Crawl::parse(&value)?,
            Some(Value::Null) | None => Crawl::Left,
            Some(other) => {
                return Err(format!("title_overlay: crawl must be a string, got {other}"))
            }
        };
        let scroll_speed = positive(number("scroll_speed_px_per_sec", 120.0)?, "scroll_speed_px_per_sec")?;
        let loop_crawl = flag("loop", true)?;
        let format = match pick("format") {
            Some(Value::String(value)) => value.to_ascii_lowercase(),
            Some(Value::Null) | None => "mp4".to_string(),
            Some(other) => other.to_string(),
        };
        if !CONTAINERS.contains(&format.as_str()) {
            return Err(format!(
                "title_overlay: {format:?} is not a container (expected mp4, mkv or mov)"
            ));
        }
        let title_safe = within(number("title_safe", 0.05)?, 0.0, 0.45, "title_safe")?;
        let action_safe = within(number("action_safe", 0.035)?, 0.0, 0.45, "action_safe")?;
        if title_safe < action_safe {
            return Err(format!(
                "title_overlay: title_safe ({title_safe}) must be at least action_safe ({action_safe})"
            ));
        }
        if mode != Mode::Ticker && headline.trim().is_empty() {
            return Err(
                "title_overlay: headline is empty (a title needs lettering to draw)".to_string()
            );
        }
        if mode == Mode::Ticker && headline.trim().is_empty() && subtitle.trim().is_empty() {
            return Err(
                "title_overlay: a crawl needs text in headline or subtitle".to_string()
            );
        }
        Ok(Spec {
            mode,
            headline: headline.trim().to_string(),
            subtitle: subtitle.trim().to_string(),
            width,
            height,
            font_size,
            subtitle_size,
            tracking,
            line_spacing,
            text_color,
            subtitle_color,
            background_color,
            background,
            opaque,
            corner_radius,
            padding,
            outline_color,
            outline_width,
            shadow,
            shadow_color,
            align_x,
            align_y,
            start_seconds,
            end_seconds,
            fade_in,
            fade_out,
            slide,
            accent_color,
            accent_width,
            crawl,
            scroll_speed,
            loop_crawl,
            format,
            safe: SafeMargins {
                title: title_safe,
                action: action_safe,
            },
        })
    }

    /// Re-lay the title out for a picture of another size. A burn-in always
    /// composites onto the picture it reads, so the design canvas the request
    /// named is scaled onto that picture and every size the title carries
    /// moves with it. Time, colour and the safe-area fractions do not move.
    fn onto_picture(&mut self, width: u32, height: u32) {
        if width == self.width && height == self.height {
            return;
        }
        let scale = (f64::from(width) / f64::from(self.width.max(1)))
            .min(f64::from(height) / f64::from(self.height.max(1)))
            .max(0.0);
        self.width = width;
        self.height = height;
        self.font_size *= scale;
        self.subtitle_size *= scale;
        self.tracking *= scale;
        self.corner_radius *= scale;
        self.padding *= scale;
        self.outline_width *= scale;
        self.slide *= scale;
        self.accent_width *= scale;
        self.scroll_speed *= scale;
    }

    /// Opacity and the 0..1 slide magnitude at one moment of the window.
    fn envelope(&self, seconds: f64) -> (f64, f64) {
        if seconds < self.start_seconds || seconds > self.end_seconds {
            return (0.0, 0.0);
        }
        let into = if self.fade_in > 0.0 {
            ((seconds - self.start_seconds) / self.fade_in).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let out_of = if self.fade_out > 0.0 {
            ((self.end_seconds - seconds) / self.fade_out).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let opacity = into.min(out_of);
        let magnitude = (1.0 - into).max(1.0 - out_of);
        (opacity, magnitude)
    }
}

impl Horizontal {
    fn parse(raw: &str) -> R<Horizontal> {
        Ok(match raw.trim().to_ascii_lowercase().as_str() {
            "left" => Horizontal::Left,
            "center" | "centre" => Horizontal::Center,
            "right" => Horizontal::Right,
            other => {
                return Err(format!(
                    "title_overlay: {other:?} is not a horizontal anchor (expected left, center or right)"
                ))
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Horizontal::Left => "left",
            Horizontal::Center => "center",
            Horizontal::Right => "right",
        }
    }

    fn offset(self, block_width: f64, line_width: f64) -> f64 {
        match self {
            Horizontal::Left => 0.0,
            Horizontal::Center => (block_width - line_width) / 2.0,
            Horizontal::Right => block_width - line_width,
        }
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// One drawn rectangle, reported by role so a preview can name every box.
struct Boxed {
    role: &'static str,
    rect: Rect,
}

/// Everything a title draws at one moment, shared by the renderer and the
/// preview so the reported boxes are the boxes actually drawn.
struct Plan {
    opacity: f64,
    slide_x: f64,
    slide_y: f64,
    panels: Vec<Panel>,
    runs: Vec<TextRun>,
    boxes: Vec<Boxed>,
}

impl Plan {
    fn draw(&self, surface: &mut Surface) {
        for panel in &self.panels {
            panel.draw(surface, self.opacity, self.slide_x, self.slide_y);
        }
        for run in &self.runs {
            run.draw(surface, self.opacity, self.slide_x, self.slide_y);
        }
    }

    fn line_count(&self) -> usize {
        self.runs.iter().map(|run| run.block.line_count()).sum()
    }

    fn describe(&self) -> Value {
        json!({
            "opacity": round(self.opacity),
            "slide": {"x": round(self.slide_x), "y": round(self.slide_y)},
            "boxes": self.boxes.iter().map(|b| json!({
                "role": b.role,
                "box": b.rect.describe(),
            })).collect::<Vec<_>>(),
        })
    }
}

impl Spec {
    /// Build the full drawing plan for one moment of the title's window.
    fn plan(&self, seconds: f64) -> Plan {
        let (opacity, magnitude) = self.envelope(seconds);
        let width = self.width as f64;
        let height = self.height as f64;
        let title_area = self.safe.rect(width, height, true);
        let action_area = self.safe.rect(width, height, false);
        let mut panels: Vec<Panel> = Vec::new();
        let mut runs: Vec<TextRun> = Vec::new();
        let mut boxes: Vec<Boxed> = Vec::new();
        let add_panel =
            |panels: &mut Vec<Panel>,
             boxes: &mut Vec<Boxed>,
             role: &'static str,
             rect: Rect,
             fill: Option<Color>,
             radius: f64| {
                panels.push(Panel {
                    rect,
                    fill,
                    radius,
                });
                boxes.push(Boxed { role, rect });
            };
        let add_run =
            |runs: &mut Vec<TextRun>,
             boxes: &mut Vec<Boxed>,
             role: &'static str,
             block: Block,
             x: f64,
             top: f64,
             size: f64,
             color: Color,
             outline: Option<(Color, f64)>,
             shadow: Option<(Color, f64)>| {
                let rect = Rect::new(x, top, block.width, block.height);
                runs.push(TextRun {
                    block,
                    x,
                    top,
                    size,
                    tracking: self.tracking,
                    color,
                    outline,
                    shadow,
                });
                boxes.push(Boxed { role, rect });
            };

        match self.mode {
            Mode::StaticTitle => {
                let accent = if self.background && self.accent_width > 0.0 {
                    self.accent_width
                } else {
                    0.0
                };
                // Lettering is folded to the width the title safe area can
                // actually hold, so a long headline stays inside the margins
                // instead of running past them.
                let text_max = (title_area.width - 2.0 * self.padding - accent).max(0.0);
                let headline = Block::new(
                    &self.headline,
                    text_max,
                    self.font_size,
                    self.tracking,
                    self.line_spacing,
                );
                let subtitle = if self.subtitle.is_empty() {
                    None
                } else {
                    Some(Block::new(
                        &self.subtitle,
                        text_max,
                        self.subtitle_size,
                        self.tracking,
                        self.line_spacing,
                    ))
                };
                let gap = if subtitle.is_some() { self.subtitle_size * 0.6 } else { 0.0 };
                let content_width = headline
                    .width
                    .max(subtitle.as_ref().map_or(0.0, |block| block.width));
                let content_height = headline.height + gap
                    + subtitle.as_ref().map_or(0.0, |block| block.height);
                let mut box_width = content_width + 2.0 * self.padding;
                let mut box_height = content_height + 2.0 * self.padding;
                if self.background {
                    box_width = box_width.max(accent + 2.0 * self.padding);
                    box_height = box_height.max(self.font_size * 0.5);
                }
                box_width = box_width.min(title_area.width);
                let target = anchor_rect(
                    Rect::new(0.0, 0.0, box_width, box_height),
                    title_area,
                    self.align_x,
                    self.align_y,
                );
                let area = self.safe.clamp(title_area, target);
                if self.background {
                    add_panel(
                        &mut panels,
                        &mut boxes,
                        "background",
                        area,
                        Some(self.background_color),
                        self.corner_radius,
                    );
                    if accent > 0.0 {
                        add_panel(
                            &mut panels,
                            &mut boxes,
                            "accent_bar",
                            Rect::new(area.x, area.y, accent, area.height),
                            Some(self.accent_color),
                            0.0,
                        );
                    }
                }
                let text_width = (area.width - 2.0 * self.padding - accent).max(0.0);
                let text_left = area.x + self.padding + accent;
                let top = area.y + self.padding;
                let headline_width = headline.width;
                let headline_height = headline.height;
                let headline_x = text_left + self.align_x.offset(text_width, headline_width);
                add_run(
                    &mut runs,
                    &mut boxes,
                    "headline",
                    headline,
                    headline_x,
                    top,
                    self.font_size,
                    self.text_color,
                    self.outline_color
                        .map(|color| (color, self.outline_width.max(1.0))),
                    self.shadow
                        .then_some((self.shadow_color, self.font_size * 0.06)),
                );
                if let Some(block) = subtitle {
                    let subtitle_top = top + headline_height + gap;
                    let subtitle_x = text_left + self.align_x.offset(text_width, block.width);
                    add_run(
                        &mut runs,
                        &mut boxes,
                        "subtitle",
                        block,
                        subtitle_x,
                        subtitle_top,
                        self.subtitle_size,
                        self.subtitle_color,
                        None,
                        self.shadow
                            .then_some((self.shadow_color, self.subtitle_size * 0.06)),
                    );
                }
            }
            Mode::LowerThird => {
                let accent = if self.accent_width > 0.0 {
                    self.accent_width
                } else {
                    0.0
                };
                // A chyron folds to the width the action safe area can hold,
                // so the headline stays inside the broadcast margins.
                let text_max = (action_area.width - 2.0 * self.padding - accent).max(0.0);
                let headline = Block::new(
                    &self.headline,
                    text_max,
                    self.font_size,
                    self.tracking,
                    self.line_spacing,
                );
                let subtitle = if self.subtitle.is_empty() {
                    None
                } else {
                    Some(Block::new(
                        &self.subtitle,
                        text_max,
                        self.subtitle_size,
                        self.tracking,
                        self.line_spacing,
                    ))
                };
                let gap = if subtitle.is_some() { self.subtitle_size * 0.45 } else { 0.0 };
                let content_width = headline
                    .width
                    .max(subtitle.as_ref().map_or(0.0, |block| block.width));
                let content_height = headline.height + gap
                    + subtitle.as_ref().map_or(0.0, |block| block.height);
                let band_width = (content_width + 2.0 * self.padding + accent)
                    .min(action_area.width);
                let band_height = content_height + 2.0 * self.padding;
                let band = Rect::new(
                    action_area.x,
                    action_area.bottom() - band_height,
                    band_width,
                    band_height,
                );
                let area = self.safe.clamp(action_area, band);
                add_panel(
                    &mut panels,
                    &mut boxes,
                    "background",
                    area,
                    Some(self.background_color),
                    self.corner_radius,
                );
                if accent > 0.0 {
                    add_panel(
                        &mut panels,
                        &mut boxes,
                        "accent_bar",
                        Rect::new(area.x, area.y, accent, area.height),
                        Some(self.accent_color),
                        0.0,
                    );
                }
                let text_width = (area.width - 2.0 * self.padding - accent).max(0.0);
                let text_left = area.x + self.padding + accent;
                let top = area.y + self.padding;
                let headline_height = headline.height;
                let headline_x = text_left + self.align_x.offset(text_width, headline.width);
                add_run(
                    &mut runs,
                    &mut boxes,
                    "headline",
                    headline,
                    headline_x,
                    top,
                    self.font_size,
                    self.text_color,
                    self.outline_color
                        .map(|color| (color, self.outline_width.max(1.0))),
                    self.shadow
                        .then_some((self.shadow_color, self.font_size * 0.06)),
                );
                if let Some(block) = subtitle {
                    let subtitle_top = top + headline_height + gap;
                    let subtitle_x = text_left + self.align_x.offset(text_width, block.width);
                    add_run(
                        &mut runs,
                        &mut boxes,
                        "subtitle",
                        block,
                        subtitle_x,
                        subtitle_top,
                        self.subtitle_size,
                        self.subtitle_color,
                        None,
                        self.shadow
                            .then_some((self.shadow_color, self.subtitle_size * 0.06)),
                    );
                }
            }
            Mode::Ticker => {
                let text = if self.subtitle.is_empty() {
                    self.headline.clone()
                } else if self.headline.is_empty() {
                    self.subtitle.clone()
                } else {
                    format!("{}  |  {}", self.headline, self.subtitle)
                };
                let block = Block::new(
                    &text,
                    width * 4.0,
                    self.font_size,
                    self.tracking,
                    self.line_spacing,
                );
                let band_height = (block.height + 2.0 * self.padding).min(height * 0.5);
                let band_top = match self.align_y {
                    Vertical::Top => title_area.y,
                    Vertical::Middle => (height - band_height) / 2.0,
                    Vertical::Bottom => action_area.bottom() - band_height,
                };
                let band = Rect::new(title_area.x, band_top, width - 2.0 * title_area.x, band_height);
                let area = self.safe.clamp(action_area, band);
                if self.background {
                    add_panel(
                        &mut panels,
                        &mut boxes,
                        "background",
                        area,
                        Some(self.background_color),
                        self.corner_radius,
                    );
                }
                let travel = self.scroll_speed * (seconds - self.start_seconds).max(0.0);
                let cycle = area.width + block.width;
                let distance = if self.loop_crawl {
                    travel.rem_euclid(cycle)
                } else {
                    travel.min(cycle)
                };
                let (x, y) = match self.crawl {
                    Crawl::Left => (area.right() - distance, area.y + self.padding),
                    Crawl::Right => (area.x - block.width + distance, area.y + self.padding),
                    Crawl::Up => (area.x + self.padding, area.bottom() - distance),
                    Crawl::Down => (area.x + self.padding, area.y - block.height + distance),
                };
                add_run(
                    &mut runs,
                    &mut boxes,
                    "crawl",
                    block,
                    x,
                    y,
                    self.font_size,
                    self.text_color,
                    self.outline_color
                        .map(|color| (color, self.outline_width.max(1.0))),
                    self.shadow
                        .then_some((self.shadow_color, self.font_size * 0.06)),
                );
            }
        }

        Plan {
            opacity,
            slide_x: if self.mode == Mode::LowerThird {
                -self.slide * magnitude
            } else {
                0.0
            },
            slide_y: if self.mode == Mode::StaticTitle {
                self.slide * magnitude
            } else {
                0.0
            },
            panels,
            runs,
            boxes,
        }
    }

    fn render(&self, seconds: f64) -> Surface {
        let mut surface = Surface::new(
            self.width as usize,
            self.height as usize,
            if self.opaque {
                self.background_color
            } else {
                Color::new(0, 0, 0, 0)
            },
        );
        self.plan(seconds).draw(&mut surface);
        surface
    }

    /// Composite the title onto one frame and report how far the lettering
    /// moved the pixels it covers, so a receipt can prove the burn drew
    /// something rather than passing the frame through untouched.
    fn composite(&self, surface: &mut Surface, plan: &Plan) -> f64 {
        if plan.opacity <= 0.0 {
            return 0.0;
        }
        let original = Surface {
            width: surface.width,
            height: surface.height,
            pixels: surface.pixels.clone(),
        };
        plan.draw(surface);
        let rects: Vec<Rect> = plan.boxes.iter().map(|boxed| boxed.rect).collect();
        surface.region_difference(&original, &rects)
    }
}

fn anchor_rect(content: Rect, area: Rect, align_x: Horizontal, align_y: Vertical) -> Rect {
    let x = match align_x {
        Horizontal::Left => area.x,
        Horizontal::Center => area.x + (area.width - content.width) / 2.0,
        Horizontal::Right => area.right() - content.width,
    };
    let y = match align_y {
        Vertical::Top => area.y,
        Vertical::Middle => area.y + (area.height - content.height) / 2.0,
        Vertical::Bottom => area.bottom() - content.height,
    };
    Rect::new(x, y, content.width, content.height)
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + u32::from(*byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

/// Encode a surface as a real RGBA PNG. The DEFLATE stream uses stored
/// blocks, which keeps the encoder self-contained and lossless.
fn encode_png(surface: &Surface) -> R<Vec<u8>> {
    let expected = surface.width * surface.height;
    if surface.pixels.len() != expected {
        return Err("title_overlay: surface size does not match its stride".to_string());
    }
    let mut raw = Vec::with_capacity(expected + surface.height);
    for row in surface.pixels.chunks_exact(surface.width) {
        raw.push(0);
        for pixel in row {
            raw.extend_from_slice(pixel);
        }
    }
    let mut zlib = Vec::with_capacity(raw.len() + raw.len() / 65_535 * 5 + 16);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0;
    while offset < raw.len() {
        let count = (raw.len() - offset).min(65_535);
        zlib.push(if offset + count == raw.len() { 1 } else { 0 });
        let len = count as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + count]);
        offset += count;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = [0u8; 13];
    header[..4].copy_from_slice(&(surface.width as u32).to_be_bytes());
    header[4..8].copy_from_slice(&(surface.height as u32).to_be_bytes());
    header[8] = 8;
    header[9] = 6;
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"IDAT", &zlib);
    chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn write_png(path: &Path, surface: &Surface) -> R<()> {
    let bytes = encode_png(surface)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

fn path_field(x: &Value, key: &str) -> R<PathBuf> {
    text_field(x, key)
        .map(PathBuf::from)
        .ok_or_else(|| format!("title_overlay: {key} is required"))
}

fn render_image(x: &Value) -> R<Value> {
    let spec = Spec::read(x)?;
    let output = path_field(x, "output")?;
    let moment = number_field(x, "time")
        .unwrap_or_else(|| spec.start_seconds + spec.fade_in);
    let surface = spec.render(moment);
    write_png(&output, &surface)?;
    let plan = spec.plan(moment);
    Ok(json!({
        "action": "render_image",
        "output": output.display().to_string(),
        "mode": spec.mode.name(),
        "width": spec.width,
        "height": spec.height,
        "covered_pixels": surface.covered_pixels(),
        "line_count": plan.line_count(),
        "boxes": plan.describe()["boxes"],
    }))
}

fn preview(x: &Value) -> R<Value> {
    let spec = Spec::read(x)?;
    let moment = number_field(x, "time")
        .unwrap_or_else(|| spec.start_seconds + spec.fade_in);
    let plan = spec.plan(moment);
    let width = spec.width as f64;
    let height = spec.height as f64;
    let title_area = spec.safe.rect(width, height, true);
    let action_area = spec.safe.rect(width, height, false);
    let inside_title = plan
        .boxes
        .iter()
        .all(|b| spec.safe.holds(title_area, b.rect));
    let inside_action = plan
        .boxes
        .iter()
        .all(|b| spec.safe.holds(action_area, b.rect));
    let mut result = json!({
        "action": "preview",
        "mode": spec.mode.name(),
        "width": spec.width,
        "height": spec.height,
        "line_count": plan.line_count(),
        "text_color": spec.text_color.describe(),
        "background_color": spec.background_color.describe(),
        "align_x": spec.align_x.name(),
        "align_y": spec.align_y.name(),
        "title_safe": title_area.describe(),
        "action_safe": action_area.describe(),
        "inside_title_safe": inside_title,
        "inside_action_safe": inside_action,
        "plan": plan.describe(),
    });
    if spec.mode == Mode::Ticker {
        result["crawl"] = json!(spec.crawl.name());
        result["scroll_speed_px_per_sec"] = round(spec.scroll_speed);
        result["loop"] = json!(spec.loop_crawl);
    }
    if bool_field(x, "write").unwrap_or(false) {
        let output = path_field(x, "output")?;
        let surface = spec.render(moment);
        write_png(&output, &surface)?;
        result["preview"] = json!(output.display().to_string());
        result["covered_pixels"] = json!(surface.covered_pixels());
    }
    Ok(result)
}

fn burn_video(x: &Value) -> R<Value> {
    let spec = Spec::read(x)?;
    let source = path_field(x, "source")?;
    let requested = path_field(x, "output")?;
    let clip = crate::footage::read(&source)?;
    if clip.frames.is_empty() {
        return Err(format!(
            "title_overlay: {} holds no picture frames",
            source.display()
        ));
    }
    let mut spec = spec;
    spec.onto_picture(clip.width as u32, clip.height as u32);
    let container = crate::container_recording::RecordingContainer::parse(&spec.format)
        .ok_or_else(|| {
            format!(
                "title_overlay: {:?} is not a container (expected mp4, mkv or mov)",
                spec.format
            )
        })?;
    let output = crate::container_recording::with_container_extension(&requested, container);
    let (fps_num, fps_den) = clip.fps;
    let audio = clip.audio.first().filter(|track| !track.samples.is_empty());
    let mut options = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        clip.width,
        clip.height,
        (fps_num, fps_den),
        8_000,
        audio.map(|track| (track.sample_rate, track.channels)),
    );
    if let Some(track) = audio {
        options.target_sample_rate_hz = Some(track.sample_rate);
        options.target_audio_channels = Some(track.channels);
    }
    let mut sink = crate::container_recording::ContainerMediaSink::create(&output, options)
        .map_err(|e| format!("title_overlay: {}: {e}", output.display()))?;
    let mut composited = 0usize;
    let mut measured = 0.0f64;
    let mut brightest = f64::MIN;
    let mut overlay = Vec::new();
    for (index, frame) in clip.frames.iter().enumerate() {
        let seconds = index as f64 * f64::from(fps_den) / f64::from(fps_num.max(1));
        let mut surface = Surface::from_rgb24(clip.width, clip.height, frame)?;
        if seconds >= spec.start_seconds && seconds <= spec.end_seconds {
            let plan = spec.plan(seconds);
            measured = measured.max(spec.composite(&mut surface, &plan));
            if plan.opacity > brightest {
                brightest = plan.opacity;
                overlay = plan.boxes.iter().map(|boxed| boxed.rect.describe()).collect();
            }
            composited += 1;
        }
        sink.push_bgra(&surface.to_bgra())
            .map_err(|e| format!("title_overlay: {}: {e}", output.display()))?;
    }
    if let Some(track) = audio {
        sink.push_audio(&track.samples)
            .map_err(|e| format!("title_overlay: {}: {e}", output.display()))?;
    }
    sink.finish()
        .map_err(|e| format!("title_overlay: {}: {e}", output.display()))?;
    let bytes = std::fs::read(&output).map_err(|e| e.to_string())?;
    Ok(json!({
        "action": "burn_video",
        "output": output.display().to_string(),
        "container": container.key(),
        "frames": clip.frames.len(),
        "composited_frames": composited,
        "overlay_pixel_difference": round(measured),
        "overlay": overlay,
        "canvas": {"width": spec.width, "height": spec.height},
        "width": clip.width,
        "height": clip.height,
        "bytes": bytes.len(),
    }))
}

fn built_in(name: &str) -> Option<Value> {
    let spec = match name {
        "news_lower_third" => json!({
            "mode": "lower_third",
            "headline": "BREAKING NEWS",
            "subtitle": "Correspondent reporting live",
            "font_size": 58,
            "subtitle_size": 34,
            "accent_color": "#cc2828",
            "background_color": "#000000b3",
            "start_seconds": 1.0,
            "end_seconds": 6.0,
        }),
        "stream_ticker" => json!({
            "mode": "ticker",
            "headline": "Subscribe for weekly builds and teardowns",
            "font_size": 40,
            "scroll_speed_px_per_sec": 140.0,
            "loop": true,
            "align_y": "bottom",
            "background_color": "#101014d9",
        }),
        "chapter_title_card" => json!({
            "mode": "static_title",
            "headline": "CHAPTER ONE",
            "subtitle": "The beginning of the work",
            "font_size": 96,
            "subtitle_size": 44,
            "align_x": "center",
            "align_y": "middle",
            "background": false,
            "shadow": true,
            "start_seconds": 0.0,
            "end_seconds": 4.0,
        }),
        "end_slate" => json!({
            "mode": "static_title",
            "headline": "THANK YOU FOR WATCHING",
            "subtitle": "See you in the next one",
            "font_size": 84,
            "subtitle_size": 40,
            "align_x": "center",
            "align_y": "middle",
            "background": true,
            "opaque": true,
            "background_color": "#101014",
            "start_seconds": 0.0,
            "end_seconds": 5.0,
        }),
        _ => return None,
    };
    Some(spec)
}

fn presets(x: &Value) -> R<Value> {
    let names = ["news_lower_third", "stream_ticker", "chapter_title_card", "end_slate"];
    if let Some(custom) = x.get("spec").filter(|value| !value.is_null()) {
        let mut merged = custom.as_object().cloned().ok_or_else(|| {
            "title_overlay: spec must be a JSON object".to_string()
        })?;
        merged.insert("action".into(), json!("preview"));
        let value = Value::Object(merged);
        let spec = Spec::read(&value)?;
        let plan = spec.plan(spec.start_seconds + spec.fade_in);
        return Ok(json!({
            "action": "presets",
            "validated": true,
            "mode": spec.mode.name(),
            "line_count": plan.line_count(),
            "boxes": plan.describe()["boxes"],
        }));
    }
    if let Some(name) = text_field(x, "name") {
        let spec = built_in(&name)
            .ok_or_else(|| format!("title_overlay: {name:?} is not a built-in preset"))?;
        return Ok(json!({
            "action": "presets",
            "name": name,
            "spec": spec,
        }));
    }
    Ok(json!({
        "action": "presets",
        "presets": names.iter().filter_map(|name| {
            built_in(name).map(|spec| json!({"name": name, "spec": spec}))
        }).collect::<Vec<_>>(),
    }))
}

fn status(x: &Value) -> R<Value> {
    let settings = crate::engine_cli::runtime_settings()?;
    let persisted = |key: &str| -> Value {
        settings
            .get_with_origin(&format!("title_overlay.{key}"))
            .map(|(value, origin)| {
                json!({"value": value.to_json(), "origin": format!("{origin:?}")})
            })
            .unwrap_or(Value::Null)
    };
    let mut result = json!({
        "action": "status",
        "defaults": {
            "mode": persisted("mode"),
            "font_size": persisted("font_size"),
            "text_color": persisted("text_color"),
            "background_color": persisted("background_color"),
            "title_safe": persisted("title_safe"),
            "action_safe": persisted("action_safe"),
            "format": persisted("format"),
        },
        "capabilities": {
            "actions": ACTIONS,
            "modes": ["static_title", "lower_third", "ticker"],
            "containers": CONTAINERS,
            "crawl_directions": ["left", "right", "up", "down"],
            "glyph_count": font_table().len(),
            "external_programs": false,
        },
    });
    if let Some(name) = text_field(x, "name") {
        let spec = built_in(&name)
            .ok_or_else(|| format!("title_overlay: {name:?} is not a built-in preset"))?;
        result["preset"] = json!({"name": name, "spec": spec});
    }
    Ok(result)
}

/// Run one title overlay action.
pub fn operation(input: &Value) -> R<Value> {
    let action = match input.get("action").and_then(Value::as_str) {
        Some(action) => action,
        None => {
            return Err(format!(
                "title_overlay: expected an action (one of {})",
                ACTIONS.join(", ")
            ))
        }
    };
    match action {
        "render_image" => render_image(input),
        "burn_video" => burn_video(input),
        "preview" => preview(input),
        "presets" => presets(input),
        "status" => status(input),
        other => Err(format!(
            "title_overlay: {other:?} is not an action (one of {})",
            ACTIONS.join(", ")
        )),
    }
}