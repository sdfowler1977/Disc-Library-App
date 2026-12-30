//! DVB data units arrive in transmission order. Decode the independent lines
//! in parallel, then apply them to the magazine memories in broadcast order.
use super::{charset, check_cancel, Config, Result};
use crate::memory_budget::{AccountedVec, BudgetLease};
use std::{collections::BTreeMap, sync::atomic::AtomicBool};

const HAMMING: [u8; 16] = [
    0x15, 0x02, 0x49, 0x5e, 0x64, 0x73, 0x38, 0x2f, 0xd0, 0xc7, 0x8c, 0x9b, 0xa1, 0xb6, 0xfd, 0xea,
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

pub(super) struct Unit {
    pub pid: u16,
    pub pts: Option<i64>,
    pub subtitle: bool,
    pub bytes: [u8; 44],
}

enum Data {
    Header([u8; 8]),
    Row(u8, [u8; 40]),
    Enhancement([Option<u32>; 13]),
    Alphabet {
        magazine: bool,
        primary: u8,
        second: Option<u8>,
        priority: bool,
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
        28 | 29 if matches!(nibble(b[4]), Some(0 | 4)) => {
            let t = triplet(&b[5..])?;
            if row == 28 && t & 0x7f != 0 {
                return None;
            }
            let second = triplet(&b[8..])
                .map(|next| ((t >> 14) | (next & 7) << 4) as u8)
                .filter(|&s| s != 127);
            Data::Alphabet {
                magazine: row == 29,
                primary: ((t >> 7) & 127) as u8,
                second,
                priority: nibble(b[4]) == Some(0),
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

struct Enhancement {
    set: Option<u8>,
    mode: u8,
    data: u8,
}

#[derive(Default)]
struct Screen {
    rows: BTreeMap<u8, [u8; 40]>,
    overrides: BTreeMap<(u8, u8), Enhancement>,
    alphabet: Alphabet,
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
                let row = match mode {
                    1 | 4 => {
                        if address == 40 {
                            24
                        } else {
                            address - 40
                        }
                    }
                    7 if address == 63 => 0,
                    31 => break,
                    _ => continue,
                };
                if row != self.active_row {
                    self.active_row = row;
                    self.modified = None;
                }
            } else if mode == 8 {
                // Table 34 designations apply only to subsequent X/26
                // characters on this row, independently of the ESC state.
                self.modified = Some(data);
            } else if matches!(mode, 9 | 15..=31) && data >= 32 {
                self.overrides.insert(
                    (self.active_row, address),
                    Enhancement {
                        set: self.modified,
                        mode,
                        data,
                    },
                );
            }
        }
    }

    fn text(&self, set: u8, second: Option<u8>, boxes: &str) -> String {
        let boxed = boxes == "boxed"
            || (boxes == "auto" && self.rows.values().any(|row| row.contains(&11)));
        let mut lines = vec![];
        for (&number, row) in &self.rows {
            let (mut inside, mut conceal, mut mosaic, mut alt) = (false, false, false, false);
            let mut line = String::new();
            for (col, &code) in row.iter().enumerate() {
                let active = if alt { second.unwrap_or(set) } else { set };
                let replacement = self.overrides.get(&(number, col as u8));
                if code < 32 && replacement.is_none() {
                    match code {
                        0..=7 => {
                            conceal = false;
                            mosaic = false;
                        }
                        10 => inside = false,
                        11 => inside = true,
                        16..=23 => {
                            conceal = false;
                            mosaic = true;
                        }
                        24 => conceal = true,
                        27 => alt = !alt,
                        _ => (),
                    }
                    line.push(' ');
                } else if conceal || (boxed && !inside) {
                    line.push(' ');
                } else if let Some(cell) = replacement {
                    let (base, mark) =
                        charset::replacement(cell.set.unwrap_or(set), cell.mode, cell.data);
                    line.push(base);
                    if let Some(mark) = mark {
                        line.push(mark);
                    }
                } else if code == 0xff || (mosaic && code & 32 != 0) {
                    line.push(' ');
                } else {
                    line.push(charset::primary(active, code, true));
                }
            }
            let line = line.trim();
            if !line.is_empty() {
                lines.push(charset::reading_order(line));
            }
        }
        lines.join("\n")
    }
}

pub(super) struct Display {
    pub start: i64,
    pub end: Option<i64>,
    pub text: String,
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
    text_bytes: u64,
    storage: Option<BudgetLease>,
    screen: Screen,
    subcode: u16,
    pts: Option<i64>,
    national: u8,
    inhibit: bool,
    magazine: Alphabet,
    pub last_time: Option<i64>,
}

impl Page {
    fn begin(&mut self, h: [u8; 8], pts: Option<i64>, magazine: Alphabet) {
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
            self.storage = None;
            return Ok(());
        }
        self.last_time = Some(pts);
        self.set = charset::resolve(
            charset::designation(&cfg.charset),
            self.screen.alphabet.primary,
            self.magazine.primary,
            self.national,
            if matches!(self.language.as_str(), "" | "und") {
                &cfg.language
            } else {
                &self.language
            },
        );
        let second = if self.screen.alphabet.primary.is_some() {
            self.screen.alphabet.second
        } else {
            self.magazine.second
        };
        let text = if self.inhibit {
            String::new()
        } else {
            self.screen.text(self.set, second, &cfg.boxes)
        };
        if let Some(last) = self.displays.last_mut().filter(|d| d.end.is_none()) {
            if last.text == text {
                return Ok(());
            }
            if last.start == pts {
                self.text_bytes -= self.displays.pop().unwrap().text.capacity() as u64;
            } else {
                last.end = Some(pts);
            }
        }
        if !text.is_empty() {
            // Reserve cue data geometrically. Both the source display and
            // destination cue arrays are live while the timeline is rebased.
            self.text_bytes += text.capacity() as u64;
            let bytes = self.text_bytes
                + (self.displays.len() as u64 + 1)
                    * (std::mem::size_of::<Display>() + std::mem::size_of::<super::Cue>()) as u64;
            let lease = self.storage.get_or_insert_with(BudgetLease::empty);
            if bytes > lease.reserved_bytes() {
                lease.resize("teletext_subtitles", bytes.saturating_mul(2), false)?;
            }
            self.displays
                .try_reserve(1)
                .map_err(|e| format!("Subtitle cues: {e}"))?;
            self.displays.push(Display {
                start: pts,
                end: None,
                text,
            });
        }
        Ok(())
    }
}

#[derive(Default)]
struct Magazine {
    active: Option<u16>,
    serial: bool,
    alphabet: Alphabet,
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
                .begin(h, unit.pts, state.alphabet);
            return Ok(());
        }
        let state = self.magazines.entry(key).or_default();
        if let Data::Alphabet {
            magazine: true,
            primary,
            second,
            priority,
        } = line.data
        {
            state.alphabet.set(primary, second, priority);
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
            Data::Alphabet {
                magazine: false,
                primary,
                second,
                priority,
            } => page.screen.alphabet.set(primary, second, priority),
            Data::Alphabet { magazine: true, .. } => page.magazine = state.alphabet,
            _ => (),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codeword(value: u32) -> [u8; 3] {
        let mut word = 0u32;
        let mut bit = 0;
        for i in 1u32..24 {
            if !i.is_power_of_two() {
                word |= ((value >> bit) & 1) << (i - 1);
                bit += 1;
            }
        }
        for mask in [1, 2, 4, 8, 16] {
            let count = (1..24)
                .filter(|i| i & mask != 0 && word & (1 << (i - 1)) != 0)
                .count();
            if count % 2 == 0 {
                word |= 1 << (mask - 1);
            }
        }
        if word.count_ones() % 2 == 0 {
            word |= 1 << 23;
        }
        word.to_le_bytes()[..3].try_into().unwrap()
    }

    #[test]
    fn hamming_correction_and_double_error_rejection() {
        for (n, &byte) in HAMMING.iter().enumerate() {
            for i in 0..8 {
                assert_eq!(nibble(byte ^ (1 << i)), Some(n as u8));
                assert_eq!(nibble(byte ^ (1 << i) ^ (1 << ((i + 1) % 8))), None);
            }
        }
        for value in [0, 1, 0x3ffff, 0x12345, 0x2aaaa] {
            for i in 0..24 {
                let mut word = codeword(value);
                assert_eq!(triplet(&word), Some(value));
                word[i / 8] ^= 1 << (i % 8);
                assert_eq!(triplet(&word), Some(value));
                word[(i + 1) % 24 / 8] ^= 1 << ((i + 1) % 8);
                assert_eq!(triplet(&word), None);
            }
        }
    }

    #[test]
    fn enhancement_triplets_overlay_later_rows_and_ignore_padding() {
        let mut b = [0u8; 44];
        b[1..5].copy_from_slice(&[0x27, HAMMING[0], HAMMING[13], HAMMING[0]]);
        for (i, value) in [
            60 | (4 << 6),
            5 | (18 << 6) | (101 << 11),
            7 | (15 << 6) | (85 << 11),
            0x3ffff,
        ]
        .into_iter()
        .enumerate()
        {
            b[5 + 3 * i..8 + 3 * i].copy_from_slice(&codeword(value));
        }
        let unit = Unit {
            pid: 32,
            pts: Some(90),
            subtitle: true,
            bytes: b,
        };
        let Data::Enhancement(values) = decode(&unit).unwrap().data else {
            panic!()
        };
        let mut screen = Screen::default();
        screen.enhance(values);
        let mut row = [32; 40];
        row[..9].copy_from_slice(b"\x0b\x0bCafe ?\x0a");
        screen.rows.insert(20, row);
        assert_eq!(screen.text(0, None, "boxed"), "Café ♪");
    }

    #[test]
    fn modified_x26_alphabet_only_changes_enhancements_on_the_current_row() {
        let mut screen = Screen::default();
        let mut triplets = [None; 13];
        triplets[..5].copy_from_slice(&[
            Some(60 | (4 << 6)),
            Some((8 << 6) | (36 << 11)),
            Some((9 << 6) | (64 << 11)),
            Some(61 | (4 << 6)),
            Some((9 << 6) | (64 << 11)),
        ]);
        let mut row = [32; 40];
        row[1] = b'@';
        screen.enhance(triplets);
        screen.rows.insert(20, row);
        screen.rows.insert(21, row);
        assert_eq!(screen.text(0, None, "all"), "Ю@\n@@");
    }

    #[test]
    fn untagged_page_uses_requested_language_when_region_is_ambiguous() {
        let mut page = Page {
            language: "und".into(),
            ..Page::default()
        };
        page.begin([0; 8], Some(90), Alphabet::default());
        let mut row = [32; 40];
        row[0] = b'@';
        page.screen.rows.insert(22, row);
        page.finish(&Config {
            language: "rus".into(),
            ..Config::default()
        })
        .unwrap();
        assert_eq!(page.displays[0].text, "Ю");
    }

    #[test]
    fn partial_refresh_erase_and_inhibited_display_follow_control_bits() {
        let mut page = Page::default();
        let config = Config::default();
        let mut header = [0; 8];
        header[7] = 8;
        page.begin(header, Some(9000), Alphabet::default());
        let mut row = [32; 40];
        row[..3].copy_from_slice(b"[bc");
        page.screen.rows.insert(22, row);
        page.finish(&config).unwrap();
        page.begin(header, Some(12000), Alphabet::default());
        page.screen.rows.insert(23, row);
        page.finish(&config).unwrap();
        header[6] = 8;
        page.begin(header, Some(18000), Alphabet::default());
        page.finish(&config).unwrap();
        header[6] = 0;
        header[3] = 8;
        page.begin(header, Some(22000), Alphabet::default());
        page.finish(&config).unwrap();
        assert_eq!(page.displays.len(), 2);
        assert_eq!(page.displays[0].text, "Äbc");
        assert_eq!(page.displays[1].text, "Äbc\nÄbc");
        assert_eq!(page.displays[1].end, Some(18000));
    }

    #[test]
    fn parity_conceal_mosaics_and_box_filter_keep_only_visible_text() {
        let mut bytes = [0x20; 44];
        bytes[1..4].copy_from_slice(&[0x27, HAMMING[8], HAMMING[0]]);
        bytes[4] = 0x41; // even parity
        let unit = Unit {
            pid: 32,
            pts: None,
            subtitle: true,
            bytes,
        };
        let line = decode(&unit).unwrap();
        assert_eq!(line.errors, 1);
        let Data::Row(1, mut row) = line.data else {
            panic!()
        };
        assert_eq!(row[0], 0xff);
        row[1..18].copy_from_slice(b"bad\x0b\x0bHi\x18hide\x11##\x0a ");
        let mut screen = Screen::default();
        screen.rows.insert(1, row);
        assert_eq!(screen.text(0, None, "auto"), "Hi");
        assert_eq!(screen.text(0, None, "all"), "bad  Hi");
    }

    #[test]
    fn rtl_cells_are_exported_in_reading_order_with_numbers_and_latin_words() {
        let mut screen = Screen::default();
        let mut row = [32; 40];
        // Left to right screen positions for a Hebrew greeting.
        row[..11].copy_from_slice(b"12 ABC \x6d\x65\x6c\x79");
        screen.rows.insert(1, row);
        assert_eq!(screen.text(85, None, "all"), "שלום 12 ABC");
        let mut row = [32; 40];
        row[..9].copy_from_slice(b"12:45 \x65\x7e\x53");
        screen.rows.insert(1, row);
        assert_eq!(screen.text(71, None, "all"), "سلام 12:45");
    }

    #[test]
    fn page_and_magazine_designations_and_secondary_escape() {
        let mut bytes = [0u8; 44];
        bytes[1..5].copy_from_slice(&[0x27, HAMMING[0], HAMMING[14], HAMMING[0]]);
        bytes[5..8].copy_from_slice(&codeword((36 << 7) | (7 << 14)));
        bytes[8..11].copy_from_slice(&codeword(3));
        let unit = Unit {
            pid: 44,
            pts: Some(1),
            subtitle: true,
            bytes,
        };
        let line = decode(&unit).unwrap();
        assert!(matches!(
            line.data,
            Data::Alphabet {
                magazine: false,
                primary: 36,
                second: Some(55),
                priority: true
            }
        ));
        assert_eq!(charset::resolve(None, None, Some(32), 4, "eng"), 36);
        assert_eq!(charset::resolve(None, Some(55), Some(32), 4, "eng"), 55);
        assert_eq!(charset::resolve(Some(5), Some(55), Some(32), 4, "eng"), 5);
        let mut screen = Screen::default();
        let mut row = [32; 40];
        row[..5].copy_from_slice(b"@\x1bA\x1b@");
        screen.rows.insert(1, row);
        assert_eq!(screen.text(36, Some(55), "auto"), "Ю Α Ю");
    }
}
