//! DVB data units arrive in transmission order. Decode the independent lines
//! in parallel, then apply them to the magazine memories in broadcast order.
use super::{
    charset, check_cancel, CharSize, Config, CueLine, FlashMode, Result, Rgba, SpanStyle, TextSpan,
};
use crate::memory_budget::{AccountedVec, BudgetLease};
use std::{collections::BTreeMap, sync::atomic::AtomicBool};

const HAMMING: [u8; 16] = [
    0x15, 0x02, 0x49, 0x5e, 0x64, 0x73, 0x38, 0x2f, 0xd0, 0xc7, 0x8c, 0x9b, 0xa1, 0xb6, 0xfd, 0xea,
];

/// Default Colour Map (ETSI EN 300 706, clause 12.4, table 30).
const DEFAULT_CLUT: [Rgba; 32] = [
    // CLUT 0
    Rgba::from_rgb4(0, 0, 0),
    Rgba::from_rgb4(15, 0, 0),
    Rgba::from_rgb4(0, 15, 0),
    Rgba::from_rgb4(15, 15, 0),
    Rgba::from_rgb4(0, 0, 15),
    Rgba::from_rgb4(15, 0, 15),
    Rgba::from_rgb4(0, 15, 15),
    Rgba::from_rgb4(15, 15, 15),
    // CLUT 1 (entry 0 is fixed transparent at Levels 2.5 and 3.5)
    Rgba::TRANSPARENT,
    Rgba::from_rgb4(7, 0, 0),
    Rgba::from_rgb4(0, 7, 0),
    Rgba::from_rgb4(7, 7, 0),
    Rgba::from_rgb4(0, 0, 7),
    Rgba::from_rgb4(7, 0, 7),
    Rgba::from_rgb4(0, 7, 7),
    Rgba::from_rgb4(7, 7, 7),
    // CLUT 2
    Rgba::from_rgb4(15, 0, 5),
    Rgba::from_rgb4(15, 7, 0),
    Rgba::from_rgb4(0, 15, 7),
    Rgba::from_rgb4(15, 15, 11),
    Rgba::from_rgb4(0, 12, 10),
    Rgba::from_rgb4(5, 0, 0),
    Rgba::from_rgb4(6, 5, 2),
    Rgba::from_rgb4(12, 7, 7),
    // CLUT 3
    Rgba::from_rgb4(3, 3, 3),
    Rgba::from_rgb4(15, 7, 7),
    Rgba::from_rgb4(7, 15, 7),
    Rgba::from_rgb4(15, 15, 7),
    Rgba::from_rgb4(7, 7, 15),
    Rgba::from_rgb4(15, 7, 15),
    Rgba::from_rgb4(7, 15, 15),
    Rgba::from_rgb4(13, 13, 13),
];

/// Colour Table Re-mapping for Level 1 spacing attributes (EN 300 706, table 4).
const CLUT_REMAP: [(u8, u8); 8] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (2, 3),
];

fn nibble(b: u8) -> Option<u8> {
    HAMMING
        .iter()
        .position(|&v| (v ^ b).count_ones() <= 1)
        .map(|v| v as u8)
}

fn triplet(bytes: &[u8]) -> Option<u32> {
    let mut word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
    // Each set bit in the syndrome selects one failed odd parity group.
    let syndrome = (1..24)
        .filter(|i| word & (1 << (i - 1)) != 0)
        .fold(31, |value, i| value ^ i);
    if syndrome != 0 {
        if syndrome > 23 || word.count_ones() % 2 == 1 {
            return None;
        }
        word ^= 1 << (syndrome - 1);
    }
    Some(((word >> 2) & 1) | ((word >> 3) & 14) | ((word >> 4) & 0x7f0) | ((word >> 5) & 0x3f800))
}

fn decode_clut_entries(triplets: &[Option<u32>; 13]) -> Option<[Rgba; 16]> {
    let mut words = [0u32; 12];
    for (slot, &opt) in words.iter_mut().zip(&triplets[1..]) {
        *slot = opt?;
    }
    let mut entries = [Rgba::BLACK; 16];
    let mut bit_buf = u64::from((words[0] >> 10) & 0xff);
    let mut bit_len = 8u32;
    let mut out = 0usize;
    for (idx, &t) in words[1..].iter().enumerate() {
        let take = if idx == 10 { 4 } else { 18 };
        bit_buf |= u64::from(t & ((1 << take) - 1)) << bit_len;
        bit_len += take;
        while bit_len >= 12 && out < 16 {
            entries[out] = Rgba::from_rgb12((bit_buf & 0xfff) as u16);
            bit_buf >>= 12;
            bit_len -= 12;
            out += 1;
        }
    }
    debug_assert_eq!(out, 16);
    debug_assert_eq!(bit_len, 0);
    Some(entries)
}

pub(super) struct Unit {
    pub pid: u16,
    pub pts: Option<i64>,
    pub subtitle: bool,
    pub bytes: [u8; 44],
}

#[derive(Clone, Copy, Debug)]
struct Packet28Defaults {
    default_screen_color: u8,
    default_row_color: u8,
    black_bg_sub: bool,
    remap: u8,
}

enum Data {
    Header([u8; 8]),
    Row(u8, [u8; 40]),
    Enhancement([Option<u32>; 13]),
    Packet28 {
        magazine: bool,
        designation: u8,
        primary: u8,
        second: Option<u8>,
        clut: Option<[Rgba; 16]>,
        defaults: Option<Packet28Defaults>,
    },
    Ignore,
}

struct Line {
    magazine: u8,
    data: Data,
    errors: usize,
}

fn decode(unit: &Unit) -> Option<Line> {
    let mut b = unit.bytes;
    match b[1] {
        0xe4 => b[2..].iter_mut().for_each(|v| *v = v.reverse_bits()),
        0x27 => (), // already bit-reversed by a recorder
        _ => return None,
    }
    let address = nibble(b[2])? | (nibble(b[3])? << 4);
    let magazine = address & 7;
    let row = address >> 3;
    let mut errors = 0;
    let data = match row {
        0 => {
            let mut header = [0; 8];
            for (n, &value) in header.iter_mut().zip(&b[4..]) {
                *n = nibble(value)?;
            }
            Data::Header(header)
        }
        1..=24 => {
            let mut text = [0; 40];
            for (c, &value) in text.iter_mut().zip(&b[4..]) {
                *c = if value.count_ones() % 2 == 1 {
                    value & 127
                } else {
                    errors += 1;
                    0xff
                };
            }
            Data::Row(row, text)
        }
        26 => {
            nibble(b[4])?;
            let values = std::array::from_fn(|i| triplet(&b[5 + 3 * i..]));
            errors = values.iter().filter(|v| v.is_none()).count();
            Data::Enhancement(values)
        }
        28 | 29 => {
            let Some(designation @ (0 | 4)) = nibble(b[4]) else {
                return Some(Line {
                    magazine,
                    data: Data::Ignore,
                    errors,
                });
            };
            let triplets = std::array::from_fn(|i| triplet(&b[5 + 3 * i..]));
            let t0 = triplets[0]?;
            if t0 & 0x7f != 0 {
                return None;
            }
            let second = triplets[1]
                .map(|next| ((t0 >> 14) | ((next & 7) << 4)) as u8)
                .filter(|&s| s != 127);
            let clut = decode_clut_entries(&triplets);
            let defaults = triplets[12].map(|t13| Packet28Defaults {
                default_screen_color: ((t13 >> 4) & 0x1f) as u8,
                default_row_color: ((t13 >> 9) & 0x1f) as u8,
                black_bg_sub: (t13 >> 14) & 1 != 0,
                remap: ((t13 >> 15) & 7) as u8,
            });
            Data::Packet28 {
                magazine: row == 29,
                designation,
                primary: ((t0 >> 7) & 127) as u8,
                second,
                clut,
                defaults,
            }
        }
        _ => Data::Ignore,
    };
    Some(Line {
        magazine,
        data,
        errors,
    })
}

#[derive(Default, Clone, Copy)]
struct Alphabet {
    primary: Option<u8>,
    second: Option<u8>,
    priority: bool,
}
impl Alphabet {
    fn set(&mut self, primary: u8, second: Option<u8>, priority: bool) {
        if priority || !self.priority {
            *self = Self {
                primary: Some(primary),
                second,
                priority,
            };
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Packet28State {
    alphabet: Alphabet,
    clut01: Option<[Rgba; 16]>,
    clut23: Option<[Rgba; 16]>,
    defaults: Option<Packet28Defaults>,
    defaults_priority: bool,
}

impl Packet28State {
    fn apply(
        &mut self,
        designation: u8,
        primary: u8,
        second: Option<u8>,
        clut: Option<[Rgba; 16]>,
        defaults: Option<Packet28Defaults>,
    ) {
        let priority = designation == 0;
        self.alphabet.set(primary, second, priority);
        if let Some(mut entries) = clut {
            if designation == 4 {
                // CLUT 1, entry 0 is permanently transparent (EN 300 706, table 30).
                entries[8] = Rgba::TRANSPARENT;
                self.clut01 = Some(entries);
            } else {
                self.clut23 = Some(entries);
            }
        }
        if let Some(defs) = defaults {
            if priority || !self.defaults_priority {
                self.defaults = Some(defs);
                self.defaults_priority = priority;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CharOverride {
    set: Option<u8>,
    mode: u8,
    data: u8,
}

#[derive(Clone, Copy)]
struct DisplayAttr {
    double_height: bool,
    box_win: bool,
    conceal: bool,
    invert: bool,
    underline: bool,
    double_width: bool,
}

#[derive(Clone, Copy)]
struct FontStyleAttr {
    proportional: bool,
    bold: bool,
    italic: bool,
}

#[derive(Default, Clone, Copy)]
struct CellEnhancement {
    character: Option<CharOverride>,
    fg: Option<u8>,
    bg: Option<u8>,
    flash: Option<FlashMode>,
    display: Option<DisplayAttr>,
    font: Option<FontStyleAttr>,
}

struct RenderedPage {
    text: String,
    lines: Vec<CueLine>,
    screen_background: Rgba,
}

#[derive(Default)]
struct Screen {
    rows: BTreeMap<u8, [u8; 40]>,
    overrides: BTreeMap<(u8, u8), CellEnhancement>,
    packet28: Packet28State,
    full_screen_color: Option<u8>,
    full_row_colors: BTreeMap<u8, u8>,
    active_row: u8,
    modified: Option<u8>,
}

impl Screen {
    fn enhance(&mut self, values: [Option<u32>; 13]) {
        for t in values.into_iter().flatten() {
            let address = (t & 63) as u8;
            let mode = ((t >> 6) & 31) as u8;
            let data = (t >> 11) as u8;
            if address >= 40 {
                match mode {
                    0 => {
                        // Full Screen Colour (EN 300 706, table 28). Does not alter Active Position.
                        if data >> 5 == 0 {
                            self.full_screen_color = Some(data & 0x1f);
                        }
                    }
                    1 => {
                        // Full Row Colour (EN 300 706, table 28).
                        let row = if address == 40 { 24 } else { address - 40 };
                        if row != self.active_row {
                            self.active_row = row;
                            self.modified = None;
                        }
                        match data >> 5 {
                            0 => {
                                self.full_row_colors.insert(row, data & 0x1f);
                            }
                            3 => {
                                for r in row..=24 {
                                    self.full_row_colors.insert(r, data & 0x1f);
                                }
                            }
                            _ => (),
                        }
                    }
                    4 => {
                        // Set Active Position (EN 300 706, table 28).
                        let row = if address == 40 { 24 } else { address - 40 };
                        if row != self.active_row {
                            self.active_row = row;
                            self.modified = None;
                        }
                    }
                    7 if address == 63 => {
                        // Address Display Row 0 (EN 300 706, table 28).
                        if self.active_row != 0 {
                            self.active_row = 0;
                            self.modified = None;
                        }
                        match data >> 5 {
                            0 => {
                                self.full_row_colors.insert(0, data & 0x1f);
                            }
                            3 => {
                                for r in 0..=24 {
                                    self.full_row_colors.insert(r, data & 0x1f);
                                }
                            }
                            _ => (),
                        }
                    }
                    31 => break,
                    _ => (),
                }
            } else {
                match mode {
                    0 if data >> 5 == 0 => {
                        // Foreground Colour (EN 300 706, table 29).
                        self.overrides
                            .entry((self.active_row, address))
                            .or_default()
                            .fg = Some(data & 0x1f);
                    }
                    3 if data >> 5 == 0 => {
                        // Background Colour (EN 300 706, table 29).
                        self.overrides
                            .entry((self.active_row, address))
                            .or_default()
                            .bg = Some(data & 0x1f);
                    }
                    7 if data >> 5 == 0 => {
                        // Additional Flash Functions (EN 300 706, table 29).
                        let flash = match data & 3 {
                            0 => FlashMode::Steady,
                            1 => FlashMode::Normal,
                            2 => FlashMode::Invert,
                            _ => FlashMode::AdjacentClut,
                        };
                        self.overrides
                            .entry((self.active_row, address))
                            .or_default()
                            .flash = Some(flash);
                    }
                    8 => {
                        // Table 34 designations apply only to subsequent X/26
                        // characters on this row, independently of the ESC state.
                        self.modified = Some(data);
                    }
                    12 => {
                        // Display Attributes (EN 300 706, table 29).
                        self.overrides
                            .entry((self.active_row, address))
                            .or_default()
                            .display = Some(DisplayAttr {
                            double_height: data & 0x01 != 0,
                            box_win: data & 0x02 != 0,
                            conceal: data & 0x04 != 0,
                            invert: data & 0x10 != 0,
                            underline: data & 0x20 != 0,
                            double_width: data & 0x40 != 0,
                        });
                    }
                    14 => {
                        // Font Style (Level 3.5, EN 300 706, table 29).
                        let font = FontStyleAttr {
                            proportional: data & 0x01 != 0,
                            bold: data & 0x02 != 0,
                            italic: data & 0x04 != 0,
                        };
                        let extra_rows = (data >> 4) & 7;
                        let end_row = self.active_row.saturating_add(extra_rows).min(24);
                        for r in self.active_row..=end_row {
                            self.overrides.entry((r, address)).or_default().font = Some(font);
                        }
                    }
                    9 | 15..=31 if data >= 32 => {
                        self.overrides
                            .entry((self.active_row, address))
                            .or_default()
                            .character = Some(CharOverride {
                            set: self.modified,
                            mode,
                            data,
                        });
                    }
                    _ => (),
                }
            }
        }
    }

    fn resolve_palette(&self, magazine: &Packet28State) -> [Rgba; 32] {
        let mut palette = DEFAULT_CLUT;
        if let Some(clut01) = magazine.clut01 {
            palette[..16].copy_from_slice(&clut01);
        }
        if let Some(clut23) = magazine.clut23 {
            palette[16..].copy_from_slice(&clut23);
        }
        if let Some(clut01) = self.packet28.clut01 {
            palette[..16].copy_from_slice(&clut01);
        }
        if let Some(clut23) = self.packet28.clut23 {
            palette[16..].copy_from_slice(&clut23);
        }
        palette[8] = Rgba::TRANSPARENT;
        palette
    }

    fn render(
        &self,
        set: u8,
        second: Option<u8>,
        boxes: &str,
        magazine: &Packet28State,
        subtitle_boxed: bool,
    ) -> RenderedPage {
        let palette = self.resolve_palette(magazine);
        let defs = self.packet28.defaults.or(magazine.defaults);
        let (fg_clut, bg_clut) = CLUT_REMAP[usize::from(defs.map_or(0, |d| d.remap & 7))];
        let black_bg_sub = defs.is_some_and(|d| d.black_bg_sub);
        // Screen colour precedence (EN 300 706, annex A.5).
        let screen_idx = self
            .full_screen_color
            .or_else(|| self.packet28.defaults.map(|d| d.default_screen_color))
            .or_else(|| magazine.defaults.map(|d| d.default_screen_color))
            .unwrap_or(0)
            & 0x1f;
        let screen_background = palette[usize::from(screen_idx)];

        let has_box_attr = self.rows.values().any(|row| row.contains(&11))
            || (subtitle_boxed
                && self
                    .overrides
                    .values()
                    .any(|e| e.display.is_some_and(|d| d.box_win)));
        let boxed = boxes == "boxed" || (boxes == "auto" && has_box_attr);

        let mut prev_spacing_dh = false;
        let mut prev_dh_cols = [false; 40];
        let mut lines = Vec::new();
        let mut plain_lines = Vec::new();

        for number in 1u8..=24 {
            let level1_row = self.rows.get(&number);
            let has_row_override = self
                .overrides
                .range((number, 0)..=(number, 39))
                .next()
                .is_some();
            if level1_row.is_none() && !has_row_override {
                prev_spacing_dh = false;
                prev_dh_cols = [false; 40];
                continue;
            }
            let row = level1_row.copied().unwrap_or([32; 40]);
            // Row colour precedence (EN 300 706, annex A.5).
            let row_color_idx = self
                .full_row_colors
                .get(&number)
                .copied()
                .or(self.full_screen_color)
                .or_else(|| self.packet28.defaults.map(|d| d.default_row_color))
                .or_else(|| magazine.defaults.map(|d| d.default_row_color))
                .unwrap_or(0)
                & 0x1f;
            let row_background = palette[usize::from(row_color_idx)];

            let mut fg_level1 = 7u8;
            let mut fg_idx = fg_clut * 8 + 7;
            let mut bg_idx = if black_bg_sub {
                row_color_idx
            } else {
                bg_clut * 8
            };
            let mut inside = false;
            let mut conceal = false;
            let mut mosaic = false;
            let mut alt = false;
            let mut size = CharSize::Normal;
            let mut flash = FlashMode::Steady;
            let mut invert = false;
            let mut underline = false;
            let mut bold = false;
            let mut italic = false;
            let mut proportional = false;
            let mut row_has_spacing_dh = false;
            let mut next_dh_cols = [false; 40];
            let mut skip_obscured_dw = false;

            // Per-column decoded cell: (col, col_span, text, style, visible_non_space)
            let mut cells: Vec<(u8, u8, String, SpanStyle, bool)> = Vec::with_capacity(40);

            for (col_usize, &code) in row.iter().enumerate() {
                let col = col_usize as u8;
                let enh = self.overrides.get(&(number, col)).copied();
                let level1_active = !prev_spacing_dh;

                // 1. Set-At Level 1 spacing attributes (EN 300 706, table 26).
                if level1_active && code < 32 {
                    match code {
                        9 => flash = FlashMode::Steady,
                        12 => size = CharSize::Normal,
                        24 => conceal = true,
                        28 => {
                            bg_idx = if black_bg_sub {
                                row_color_idx
                            } else {
                                bg_clut * 8
                            };
                        }
                        29 => {
                            bg_idx = bg_clut * 8 + fg_level1;
                        }
                        _ => (),
                    }
                }

                // 2. Non-spacing X/26 attributes (Set-At, EN 300 706, table 29).
                if let Some(e) = enh {
                    if let Some(fg) = e.fg {
                        fg_idx = fg & 0x1f;
                    }
                    if let Some(bg) = e.bg {
                        bg_idx = bg & 0x1f;
                    }
                    if let Some(fl) = e.flash {
                        flash = fl;
                    }
                    if let Some(d) = e.display {
                        size = match (d.double_height, d.double_width) {
                            (false, false) => CharSize::Normal,
                            (true, false) => CharSize::DoubleHeight,
                            (false, true) => CharSize::DoubleWidth,
                            (true, true) => CharSize::DoubleSize,
                        };
                        if subtitle_boxed || boxed {
                            inside = d.box_win;
                        }
                        conceal = d.conceal;
                        invert = d.invert;
                        underline = d.underline;
                    }
                    if let Some(f) = e.font {
                        proportional = f.proportional;
                        bold = f.bold;
                        italic = f.italic;
                    }
                }

                // 3. Resolve effective cell style and visible character.
                let effective_size = if col == 39 {
                    match size {
                        CharSize::DoubleWidth => CharSize::Normal,
                        CharSize::DoubleSize => CharSize::DoubleHeight,
                        other => other,
                    }
                } else {
                    size
                };
                let (foreground, background) = if invert {
                    (palette[usize::from(bg_idx)], palette[usize::from(fg_idx)])
                } else {
                    (palette[usize::from(fg_idx)], palette[usize::from(bg_idx)])
                };
                let style = SpanStyle {
                    foreground,
                    background,
                    size: effective_size,
                    underline,
                    bold,
                    italic,
                    proportional,
                    flash,
                };

                let char_override = enh.and_then(|e| e.character);
                let obscured_by_dw = skip_obscured_dw
                    && char_override.is_none()
                    && (!level1_active || code <= 32);
                skip_obscured_dw = false;

                if !obscured_by_dw {
                    let active = if alt { second.unwrap_or(set) } else { set };
                    let mut text = String::new();
                    let mut visible_non_space = false;

                    if prev_dh_cols[col_usize] {
                        text.push(' ');
                    } else if conceal || (boxed && !inside) {
                        text.push(' ');
                    } else if let Some(cell) = char_override {
                        let (base, mark) =
                            charset::replacement(cell.set.unwrap_or(set), cell.mode, cell.data);
                        text.push(base);
                        if let Some(mark) = mark {
                            text.push(mark);
                        }
                        visible_non_space = !base.is_whitespace();
                    } else if !level1_active
                        || code < 32
                        || code == 0xff
                        || (mosaic && code & 32 != 0)
                    {
                        text.push(' ');
                    } else {
                        let ch = charset::primary(active, code, true);
                        text.push(ch);
                        visible_non_space = !ch.is_whitespace();
                    }

                    let is_dw =
                        matches!(effective_size, CharSize::DoubleWidth | CharSize::DoubleSize);
                    let is_dh =
                        matches!(effective_size, CharSize::DoubleHeight | CharSize::DoubleSize);
                    let col_span = if is_dw && visible_non_space {
                        skip_obscured_dw = true;
                        2
                    } else {
                        1
                    };
                    if is_dh && visible_non_space {
                        next_dh_cols[col_usize] = true;
                        if col_span == 2 && col_usize + 1 < 40 {
                            next_dh_cols[col_usize + 1] = true;
                        }
                    }
                    cells.push((col, col_span, text, style, visible_non_space));
                }

                // 4. Set-After Level 1 spacing attributes (EN 300 706, table 26).
                if level1_active && code < 32 {
                    match code {
                        0..=7 => {
                            fg_level1 = code;
                            fg_idx = fg_clut * 8 + fg_level1;
                            conceal = false;
                            mosaic = false;
                        }
                        8 => flash = FlashMode::Normal,
                        10 => inside = false,
                        11 => inside = true,
                        13 => {
                            size = CharSize::DoubleHeight;
                            row_has_spacing_dh = true;
                        }
                        14 => size = CharSize::DoubleWidth,
                        15 => {
                            size = CharSize::DoubleSize;
                            row_has_spacing_dh = true;
                        }
                        16..=23 => {
                            fg_level1 = code & 7;
                            fg_idx = fg_clut * 8 + fg_level1;
                            conceal = false;
                            mosaic = true;
                        }
                        27 => alt = !alt,
                        _ => (),
                    }
                }
            }

            prev_spacing_dh = row_has_spacing_dh;
            prev_dh_cols = next_dh_cols;

            let Some(first_idx) = cells.iter().position(|c| c.4) else {
                continue;
            };
            let last_idx = cells.iter().rposition(|c| c.4).unwrap();
            let trimmed = &cells[first_idx..=last_idx];
            let column = trimmed[0].0;
            let last = &trimmed[trimmed.len() - 1];
            let end_col = last.0.saturating_add(last.1).min(40);
            let width = end_col.saturating_sub(column).max(1);
            let height = if trimmed
                .iter()
                .any(|c| matches!(c.3.size, CharSize::DoubleHeight | CharSize::DoubleSize))
            {
                2
            } else {
                1
            };

            let styled_cells: Vec<(String, SpanStyle)> = trimmed
                .iter()
                .map(|(_, _, text, style, _)| (text.clone(), *style))
                .collect();
            let (ordered, rtl) = charset::reorder_styled(&styled_cells);

            let mut spans: Vec<TextSpan> = Vec::new();
            let mut plain = String::new();
            for (text, style) in ordered {
                plain.push_str(&text);
                if let Some(prev) = spans.last_mut().filter(|s| s.style == style) {
                    prev.text.push_str(&text);
                } else {
                    spans.push(TextSpan { text, style });
                }
            }
            if !plain.is_empty() {
                plain_lines.push(plain);
                lines.push(CueLine {
                    row: number,
                    column,
                    width,
                    height,
                    row_background,
                    rtl,
                    spans,
                });
            }
        }

        RenderedPage {
            text: plain_lines.join("\n"),
            lines,
            screen_background,
        }
    }

}

pub(super) struct Display {
    pub start: i64,
    pub end: Option<i64>,
    pub text: String,
    pub lines: Vec<CueLine>,
    pub screen_background: Rgba,
}

fn display_heap_bytes(display: &Display) -> u64 {
    let lines_bytes = (display.lines.capacity() * std::mem::size_of::<CueLine>()) as u64;
    let spans_bytes: u64 = display
        .lines
        .iter()
        .map(|l| {
            (l.spans.capacity() * std::mem::size_of::<TextSpan>()) as u64
                + l.spans
                    .iter()
                    .map(|s| s.text.capacity() as u64)
                    .sum::<u64>()
        })
        .sum();
    display.text.capacity() as u64 + lines_bytes + spans_bytes
}

#[derive(Default)]
pub(super) struct Page {
    pub language: String,
    pub kind: u8,
    pub headers: u64,
    pub displays: Vec<Display>,
    pub set: u8,
    pub untimed: u64,
    pub clock_error: bool,
    cue_bytes: u64,
    storage: Option<BudgetLease>,
    screen: Screen,
    subcode: u16,
    pts: Option<i64>,
    national: u8,
    inhibit: bool,
    subtitle_boxed: bool,
    magazine: Packet28State,
    pub last_time: Option<i64>,
}

impl Page {
    fn begin(&mut self, h: [u8; 8], pts: Option<i64>, magazine: Packet28State, subtitle: bool) {
        let subcode = u16::from_le_bytes([h[2] | (h[3] & 7) << 4, h[4] | (h[5] & 3) << 4]);
        if h[3] & 8 != 0 || self.subcode != subcode {
            self.screen = Screen::default();
        }
        self.screen.active_row = 0;
        self.screen.modified = None;
        self.headers += 1;
        self.pts = pts;
        self.subcode = subcode;
        self.inhibit = h[6] & 8 != 0;
        self.subtitle_boxed = subtitle || (h[5] & 0x0c) != 0;
        self.national = h[7].reverse_bits() >> 4 & 7;
        self.magazine = magazine;
    }

    fn finish(&mut self, cfg: &Config) -> Result<()> {
        let Some(pts) = self.pts.take() else {
            self.untimed += 1;
            return Ok(());
        };
        if self.clock_error || self.last_time.is_some_and(|last| pts < last) {
            // One service can have a faulty clock while another page in
            // the same multiplex remains usable.
            self.clock_error = true;
            self.displays = Vec::new();
            self.cue_bytes = 0;
            self.storage = None;
            return Ok(());
        }
        self.last_time = Some(pts);
        self.set = charset::resolve(
            charset::designation(&cfg.charset),
            self.screen.packet28.alphabet.primary,
            self.magazine.alphabet.primary,
            self.national,
            if matches!(self.language.as_str(), "" | "und") {
                &cfg.language
            } else {
                &self.language
            },
        );
        let second = if self.screen.packet28.alphabet.primary.is_some() {
            self.screen.packet28.alphabet.second
        } else {
            self.magazine.alphabet.second
        };
        let rendered = if self.inhibit {
            RenderedPage {
                text: String::new(),
                lines: Vec::new(),
                screen_background: Rgba::BLACK,
            }
        } else {
            self.screen.render(
                self.set,
                second,
                &cfg.boxes,
                &self.magazine,
                self.subtitle_boxed,
            )
        };
        if let Some(last) = self.displays.last_mut().filter(|d| d.end.is_none()) {
            if last.text == rendered.text
                && last.lines == rendered.lines
                && last.screen_background == rendered.screen_background
            {
                return Ok(());
            }
            if last.start == pts {
                let removed = self.displays.pop().unwrap();
                self.cue_bytes = self.cue_bytes.saturating_sub(display_heap_bytes(&removed));
            } else {
                last.end = Some(pts);
            }
        }
        if !rendered.text.is_empty() {
            // Reserve cue data geometrically. Both the source display and
            // destination cue arrays are live while the timeline is rebased.
            let display = Display {
                start: pts,
                end: None,
                text: rendered.text,
                lines: rendered.lines,
                screen_background: rendered.screen_background,
            };
            self.cue_bytes += display_heap_bytes(&display);
            let bytes = self.cue_bytes
                + (self.displays.len() as u64 + 1)
                    * (std::mem::size_of::<Display>() + std::mem::size_of::<super::Cue>()) as u64;
            let lease = self.storage.get_or_insert_with(BudgetLease::empty);
            if bytes > lease.reserved_bytes() {
                lease.resize("teletext_subtitles", bytes.saturating_mul(2), false)?;
            }
            self.displays
                .try_reserve(1)
                .map_err(|e| format!("Subtitle cues: {e}"))?;
            self.displays.push(display);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Magazine {
    active: Option<u16>,
    serial: bool,
    packet28: Packet28State,
}

#[derive(Default)]
pub(super) struct Decoder {
    magazines: BTreeMap<(u16, u8), Magazine>,
    pub pages: BTreeMap<(u16, u16), Page>,
    pub damaged: usize,
    pub parallelism: usize,
}

pub(super) fn page_number(magazine: u8, number: u8) -> Option<u16> {
    if number >> 4 > 9 || number & 15 > 9 {
        return None;
    }
    Some(
        if magazine == 0 {
            800
        } else {
            100 * u16::from(magazine)
        } + u16::from((number >> 4) * 10 + (number & 15)),
    )
}

impl Decoder {
    pub fn batch(
        &mut self,
        units: &mut AccountedVec<Unit>,
        workers: usize,
        cfg: &Config,
        cancel: &AtomicBool,
    ) -> Result<()> {
        if units.is_empty() {
            return Ok(());
        }
        // Explicit worker counts are independent of topology and resource
        // mode. Automatic scheduling only needs workers for nonempty parts.
        let n = if cfg.workers == 0 {
            workers.min(units.len())
        } else {
            workers
        };
        self.parallelism = self.parallelism.max(n);
        let _decoded = BudgetLease::reserve(
            "teletext_subtitles",
            (units.len() * std::mem::size_of::<Option<Line>>()) as u64,
            false,
        )?;
        std::thread::scope(|scope| -> Result<()> {
            let mut jobs = Vec::new();
            jobs.try_reserve_exact(n)
                .map_err(|e| format!("Teletext workers: {e}"))?;
            let mut rest = &units[..];
            for left in (1..=n).rev() {
                check_cancel(cancel)?;
                let (part, tail) = rest.split_at(rest.len().div_ceil(left));
                rest = tail;
                let work = std::thread::Builder::new()
                    .spawn_scoped(scope, move || part.iter().map(decode).collect::<Vec<_>>())
                    .map_err(|e| format!("Teletext worker: {e}"))?;
                jobs.push((part, work));
            }
            for (part, work) in jobs {
                let lines = work.join().map_err(|_| "Teletext worker failed")?;
                for (unit, line) in part.iter().zip(lines) {
                    check_cancel(cancel)?;
                    if let Some(line) = line {
                        self.apply(unit, line, cfg)?;
                    } else {
                        self.damaged += 1;
                        // An unreadable address could be a new page header.
                        // Never attach its following rows to a different page.
                        self.close(unit.pid, None, cfg)?;
                    }
                }
            }
            Ok(())
        })?;
        units.clear_and_release();
        Ok(())
    }

    pub fn close(&mut self, pid: u16, magazine: Option<u8>, cfg: &Config) -> Result<()> {
        for (&(_, m), state) in self.magazines.range_mut((pid, 0)..=(pid, 7)) {
            if magazine.is_none_or(|which| which == m) || state.serial {
                if let Some(page) = state.active.take() {
                    self.pages.get_mut(&(pid, page)).unwrap().finish(cfg)?;
                }
            }
        }
        Ok(())
    }

    pub fn finish(&mut self, cfg: &Config) -> Result<()> {
        for (&(pid, _), m) in &mut self.magazines {
            if let Some(page) = m.active.take() {
                self.pages.get_mut(&(pid, page)).unwrap().finish(cfg)?;
            }
        }
        Ok(())
    }

    fn apply(&mut self, unit: &Unit, line: Line, cfg: &Config) -> Result<()> {
        self.damaged += line.errors;
        let pid = unit.pid;
        let key = (pid, line.magazine);
        if let Data::Header(h) = line.data {
            self.close(pid, Some(line.magazine), cfg)?;
            let Some(number) = page_number(line.magazine, h[0] | h[1] << 4) else {
                return Ok(());
            };
            let marked = unit.subtitle || h[5] & 8 != 0;
            if !marked && !self.pages.contains_key(&(pid, number)) && cfg.page != number {
                return Ok(());
            }
            let state = self.magazines.entry(key).or_default();
            state.active = Some(number);
            state.serial = h[7] & 1 != 0;
            self.pages
                .entry((pid, number))
                .or_default()
                .begin(h, unit.pts, state.packet28, unit.subtitle);
            return Ok(());
        }
        let state = self.magazines.entry(key).or_default();
        if let Data::Packet28 {
            magazine: true,
            designation,
            primary,
            second,
            clut,
            defaults,
        } = line.data
        {
            state
                .packet28
                .apply(designation, primary, second, clut, defaults);
        }
        let Some(page) = state.active else {
            return Ok(());
        };
        let page = self.pages.get_mut(&(pid, page)).unwrap();
        match line.data {
            Data::Row(number, mut row) => {
                if let Some(previous) = page.screen.rows.get(&number) {
                    for (cell, &old) in row.iter_mut().zip(previous) {
                        if *cell == 0xff {
                            *cell = old;
                        }
                    }
                }
                page.screen.rows.insert(number, row);
            }
            Data::Enhancement(values) => page.screen.enhance(values),
            Data::Packet28 {
                magazine: false,
                designation,
                primary,
                second,
                clut,
                defaults,
            } => page
                .screen
                .packet28
                .apply(designation, primary, second, clut, defaults),
            Data::Packet28 { magazine: true, .. } => page.magazine = state.packet28,
            _ => (),
        }
        Ok(())
    }
}

