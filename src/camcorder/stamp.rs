//! Calendar and clock syntax plus bounded lattice decoding for ambiguous
//! timestamp glyphs. Never derive a recording date from the container's file
//! time. A two-digit year selects one year in a user window.
use super::glyphs::GlyphCandidates;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Date {
    Known(u32),
    Ambiguous { mdy: u32, dmy: u32 },
    Evidence { day: u32, day_first: bool },
}

impl Date {
    pub fn formatted(self, day_first: bool) -> String {
        let n = match self {
            Date::Known(day) | Date::Evidence { day, .. } => day,
            Date::Ambiguous { mdy, dmy } => {
                if day_first {
                    dmy
                } else {
                    mdy
                }
            }
        };
        format!("{:04}-{:02}-{:02}", n / 10000, n / 100 % 100, n % 100)
    }
}

fn calendar(year: u32, month: u32, day: u32) -> Option<u32> {
    let days = match month {
        4 | 6 | 9 | 11 => 30,
        2 => 28 + u32::from(year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)),
        1..=12 => 31,
        _ => return None,
    };
    (year > 0 && day > 0 && day <= days).then_some(year * 10000 + month * 100 + day)
}

fn number(raw: &str) -> Option<u32> {
    if raw.is_empty() || raw.len() > 4 {
        return None;
    }
    raw.bytes().try_fold(0, |n, ch| {
        let d = match ch {
            b'0'..=b'9' => ch - b'0',
            b'O' | b'D' | b'Q' => 0,
            b'I' | b'L' => 1,
            b'Z' => 2,
            b'S' => 5,
            b'B' => 8,
            _ => return None,
        };
        Some(n * 10 + d as u32)
    })
}

fn year(raw: &str, start: u32) -> Option<u32> {
    let value = number(raw)?;
    match raw.len() {
        4 => Some(value),
        2 => Some(start + (value + 100 - start % 100) % 100),
        _ => None,
    }
}

fn month(raw: &str) -> Option<u32> {
    let fixed = raw
        .replace('0', "O")
        .replace('8', "B")
        .replace('5', "S")
        .replace('1', "I");
    [
        "JANUARY",
        "FEBRUARY",
        "MARCH",
        "APRIL",
        "MAY",
        "JUNE",
        "JULY",
        "AUGUST",
        "SEPTEMBER",
        "OCTOBER",
        "NOVEMBER",
        "DECEMBER",
    ]
    .iter()
    .position(|name| {
        fixed == name[..3] || fixed == *name || (fixed == "SEPT" && *name == "SEPTEMBER")
    })
    .map(|m| m as u32 + 1)
}

fn is_status_token(tok: &str) -> bool {
    matches!(
        tok,
        "REC"
            | "PLAY"
            | "PAUSE"
            | "STBY"
            | "STOP"
            | "SP"
            | "LP"
            | "EP"
            | "SLP"
            | "XP"
            | "HQ"
            | "DATE"
            | "TIME"
            | "TAPE"
            | "CAM"
            | "CAM1"
            | "CAM2"
            | "CH"
            | "CH1"
            | "CH2"
            | "HD"
            | "SD"
            | "DV"
            | "AUTO"
            | "MAN"
    )
}

/// Split attached month-and-number tokens common on compact tape overlays
/// (e.g. `JAN18` -> `JAN`, `18` or `18JAN92` -> `18`, `JAN`, `92`).
fn expand_attached_tokens(raw: &str) -> Vec<(String, bool)> {
    let mut result = Vec::new();
    let mut cur = String::new();
    let mut apos = false;
    let mut prev_apos = false;

    let flush = |cur: &mut String, apos: &mut bool, out: &mut Vec<(String, bool)>| {
        if cur.is_empty() {
            return;
        }
        let token = std::mem::take(cur);
        let had_apos = std::mem::replace(apos, false);
        // Check for embedded 3-4 letter month attached to digits (e.g. JAN18, 18JAN92).
        if token.len() >= 4 && token.bytes().any(|b| b.is_ascii_digit()) {
            let bytes = token.as_bytes();
            let mut split_done = false;
            // Prefix month + trailing digits (JAN18, SEPT9)
            for mlen in [4usize, 3] {
                if token.len() > mlen
                    && month(&token[..mlen]).is_some()
                    && bytes[mlen..].iter().all(u8::is_ascii_digit)
                {
                    out.push((token[..mlen].to_owned(), had_apos));
                    out.push((token[mlen..].to_owned(), false));
                    split_done = true;
                    break;
                }
            }
            // Leading digits + month + optional trailing digits (18JAN, 18JAN92, 18JAN1992)
            if !split_done {
                for dlen in [1usize, 2] {
                    if token.len() >= dlen + 3 && bytes[..dlen].iter().all(u8::is_ascii_digit) {
                        let rest = &token[dlen..];
                        for mlen in [4usize, 3] {
                            if rest.len() >= mlen && month(&rest[..mlen]).is_some() {
                                let tail = &rest[mlen..];
                                if tail.is_empty() || tail.bytes().all(|b| b.is_ascii_digit()) {
                                    out.push((token[..dlen].to_owned(), had_apos));
                                    out.push((rest[..mlen].to_owned(), false));
                                    if !tail.is_empty() {
                                        out.push((tail.to_owned(), false));
                                    }
                                    split_done = true;
                                    break;
                                }
                            }
                        }
                        if split_done {
                            break;
                        }
                    }
                }
            }
            if !split_done {
                out.push((token, had_apos));
            }
        } else {
            out.push((token, had_apos));
        }
    };

    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            if cur.is_empty() {
                apos = prev_apos;
            }
            cur.push(ch);
            prev_apos = false;
        } else {
            flush(&mut cur, &mut apos, &mut result);
            prev_apos = ch == '\'';
        }
    }
    flush(&mut cur, &mut apos, &mut result);
    result
}

fn date_triplet(
    a: (&str, bool),
    b: (&str, bool),
    c: (&str, bool),
    order: &str,
    start: u32,
) -> Option<Date> {
    let digit_count = a.0.bytes().filter(u8::is_ascii_digit).count()
        + b.0.bytes().filter(u8::is_ascii_digit).count()
        + c.0.bytes().filter(u8::is_ascii_digit).count();
    let has_month = month(a.0).is_some() || month(b.0).is_some();
    if (!has_month && digit_count < 3) || digit_count < 2 {
        return None;
    }
    if let Some(m) = month(a.0) {
        return calendar(year(c.0, start)?, m, number(b.0)?).map(Date::Known);
    }
    let b_month = month(b.0);
    // Leading apostrophe (`'92 JAN 18` or `'98.03.14`), 4-digit leading year, or explicit YMD.
    if a.0.len() == 4 || (a.1 && a.0.len() == 2) || (order == "ymd" && c.0.len() != 4) {
        return calendar(year(a.0, start)?, b_month.or_else(|| number(b.0))?, number(c.0)?)
            .map(Date::Known);
    }
    let y = year(c.0, start)?;
    if let Some(m) = b_month {
        return calendar(y, m, number(a.0)?).map(Date::Known);
    }
    if a.0.len() > 2 || b.0.len() > 2 {
        return None;
    }
    let (av, bv) = (number(a.0)?, number(b.0)?);
    let (mdy, dmy) = (calendar(y, av, bv), calendar(y, bv, av));
    match order {
        "mdy" => mdy.map(Date::Known),
        "dmy" => dmy.map(Date::Known),
        "auto" => match (mdy, dmy) {
            (Some(mdy), Some(dmy)) if mdy == dmy => Some(Date::Known(mdy)),
            (Some(mdy), Some(dmy)) => Some(Date::Ambiguous { mdy, dmy }),
            (Some(day), None) => Some(Date::Evidence {
                day,
                day_first: false,
            }),
            (None, Some(day)) => Some(Date::Evidence {
                day,
                day_first: true,
            }),
            _ => None,
        },
        _ => None,
    }
}

fn date(raw: &str, order: &str, start: u32) -> Option<Date> {
    // Reject punctuation-soup noise containing non-date symbols or repeated
    // punctuation runs (e.g. `..`, `''`, `(-`).
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'/' | b'-' | b'.' | b',' | b'\''))
    {
        return None;
    }
    let punct_count = raw
        .bytes()
        .filter(|b| matches!(b, b'/' | b'-' | b'.' | b',' | b'\''))
        .count();
    if punct_count > 4 || raw.contains("''") || raw.contains("..") {
        return None;
    }
    // Require real digit evidence before applying character substitutions.
    if raw.bytes().filter(u8::is_ascii_digit).count() < 2 {
        return None;
    }
    let mut parts = expand_attached_tokens(raw);
    while parts.len() > 3 && is_status_token(&parts[0].0) {
        parts.remove(0);
    }
    while parts.len() > 3 && is_status_token(&parts[parts.len() - 1].0) {
        parts.pop();
    }
    let [a, b, c] = parts.as_slice() else {
        return None;
    };
    date_triplet(
        (a.0.as_str(), a.1),
        (b.0.as_str(), b.1),
        (c.0.as_str(), c.1),
        order,
        start,
    )
}

fn clock(token: &str, period: &str) -> Option<String> {
    // Allow `.` as a degraded second colon only when `:` or `;` already marks a clock.
    let mut normalized = token.replace(';', ":");
    if normalized.matches(':').count() == 1 && normalized.contains('.') {
        normalized = normalized.replace('.', ":");
    }
    let real_digits = normalized.bytes().filter(u8::is_ascii_digit).count();
    let non_sep = normalized.bytes().filter(|&b| b != b':').count();
    if real_digits < 2 || non_sep.saturating_sub(real_digits) > 1 {
        return None;
    }
    let mut parts = normalized.split(':');
    let hours = parts.next()?;
    if hours.len() > 2 {
        return None;
    }
    let mut h = number(hours)?;
    let minutes = parts.next()?;
    if minutes.len() != 2 {
        return None;
    }
    let m = number(minutes)?;
    if m > 59 {
        return None;
    }
    if !period.is_empty() {
        if !(1..=12).contains(&h) {
            return None;
        }
        h = h % 12 + if period == "PM" { 12 } else { 0 };
    }
    if h > 23 {
        return None;
    }
    let mut result = format!("{h:02}:{m:02}");
    if let Some(seconds) = parts.next() {
        let s = number(seconds)?;
        if s > 59 || seconds.len() != 2 || parts.next().is_some() {
            return None;
        }
        result.push_str(&format!(":{s:02}"));
    }
    Some(result)
}

/// A clock may precede or follow a date and its period may be on either side.
pub(super) fn parse(line: &str, order: &str, start: u32) -> (Option<Date>, Option<String>) {
    let line = line
        .to_ascii_uppercase()
        .replace("A.M.", "AM")
        .replace("P.M.", "PM")
        .replace(" :", ":")
        .replace(": ", ":");
    let mut fields = line.split_whitespace().collect::<Vec<_>>();
    let mut time = None;
    if let Some(i) = fields
        .iter()
        .position(|s| s.contains(':') || s.contains(';'))
    {
        let mut token = fields.remove(i);
        let mut period = "";
        for am_pm in ["AM", "PM"] {
            if let Some(t) = token
                .strip_prefix(am_pm)
                .or_else(|| token.strip_suffix(am_pm))
            {
                token = t;
                period = am_pm;
                break;
            }
            if let Some(at) = fields.iter().position(|s| *s == am_pm) {
                fields.remove(at);
                period = am_pm;
                break;
            }
        }
        time = clock(token, period);
    }
    (date(&fields.join(" "), order, start), time)
}

/// One position in a recognized line lattice: either a word space or a ranked
/// set of glyph candidates from the multi-feature classifier.
#[derive(Clone, Debug)]
pub(super) enum LatticeSlot {
    Space,
    Glyph(GlyphCandidates),
}

/// Search visually ambiguous glyph alternatives in a timestamp region to
/// recover a valid date or clock when the greedy top-1 character had a close
/// visual competitor (such as `0`/`O`, `8`/`B`, `5`/`S`, `1`/`I`/`7`, `2`/`Z`).
///
/// Crisp high-margin characters are locked so invalid dates (e.g. `02/29/1999`)
/// or unrelated text are never rewritten into fabricated dates.
pub(super) fn decode_timestamp_lattice(
    slots: &[LatticeSlot],
    order: &str,
    year_start: u32,
    min_confidence: usize,
) -> Option<(String, usize)> {
    let mut base = String::with_capacity(slots.len());
    let mut sum = 0usize;
    let mut count = 0usize;
    for slot in slots {
        match slot {
            LatticeSlot::Space => base.push(' '),
            LatticeSlot::Glyph(g) => {
                base.push(g.best.ch);
                sum += g.best.score;
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let (d, t) = parse(&base, order, year_start);
    if d.is_some() || t.is_some() {
        return Some((base, sum / count));
    }

    // Collect only genuinely ambiguous glyph indices, ordered by smallest
    // visual margin between top-1 and runner-up.
    let mut ambiguous: Vec<(usize, usize)> = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        let LatticeSlot::Glyph(g) = slot else { continue };
        if g.top.len() < 2 {
            continue;
        }
        let max_gap = if g.best.score >= 95 {
            2
        } else if g.best.score >= 88 {
            6
        } else {
            12
        };
        let min_alt = min_confidence.saturating_sub(16).max(52);
        let gap = g.best.score.saturating_sub(g.top[1].score);
        if gap <= max_gap && g.top[1].score >= min_alt {
            ambiguous.push((gap, idx));
        }
    }
    if ambiguous.is_empty() {
        return None;
    }
    ambiguous.sort_unstable();
    ambiguous.truncate(5);

    let base_chars: Vec<char> = base.chars().collect();
    let mut beam: Vec<(Vec<char>, usize, usize)> = vec![(base_chars, sum, 100)];
    let mut best_valid: Option<(String, usize)> = None;

    for &(_, pos) in &ambiguous {
        let LatticeSlot::Glyph(g) = &slots[pos] else {
            continue;
        };
        let max_gap = if g.best.score >= 95 {
            2
        } else if g.best.score >= 88 {
            6
        } else {
            12
        };
        let min_alt = min_confidence.saturating_sub(16).max(52);
        let alts: Vec<(char, usize)> = g
            .top
            .iter()
            .filter(|c| g.best.score.saturating_sub(c.score) <= max_gap && c.score >= min_alt)
            .take(4)
            .map(|c| (c.ch, c.score))
            .collect();
        let mut next_beam = Vec::with_capacity(beam.len() * alts.len());
        for (chars, cur_sum, cur_min) in beam {
            for &(ch, score) in &alts {
                let mut cand = chars.clone();
                cand[pos] = ch;
                let new_sum = cur_sum + score - g.best.score;
                let new_min = cur_min.min(score);
                let text: String = cand.iter().collect();
                let (d, t) = parse(&text, order, year_start);
                if d.is_some() || t.is_some() {
                    let conf = new_sum / count;
                    if conf >= min_confidence
                        && new_min * 4 >= min_confidence * 3
                        && best_valid.as_ref().is_none_or(|(_, s)| conf > *s)
                    {
                        best_valid = Some((text, conf));
                    }
                }
                next_beam.push((cand, new_sum, new_min));
            }
        }
        next_beam.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        next_beam.truncate(24);
        beam = next_beam;
    }

    best_valid
}

/// Resolve visually ambiguous digit/letter confusions (`0`/`O`, `1`/`I`/`l`,
/// `5`/`S`, `8`/`B`) inside alphabetic title words when the alphabetic
/// candidate is a close visual runner-up.
pub(super) fn refine_title_lattice(slots: &[LatticeSlot]) -> (String, usize, usize) {
    // Split into whitespace-delimited word spans.
    let mut chars: Vec<(char, usize)> = Vec::with_capacity(slots.len());
    for slot in slots {
        match slot {
            LatticeSlot::Space => chars.push((' ', 100)),
            LatticeSlot::Glyph(g) => chars.push((g.best.ch, g.best.score)),
        }
    }
    let mut start = 0;
    while start < slots.len() {
        while start < slots.len() && matches!(slots[start], LatticeSlot::Space) {
            start += 1;
        }
        let mut end = start;
        while end < slots.len() && !matches!(slots[end], LatticeSlot::Space) {
            end += 1;
        }
        let word_len = end - start;
        if word_len >= 3 {
            let alpha = (start..end)
                .filter(|&i| chars[i].0.is_ascii_alphabetic())
                .count();
            let upper = (start..end)
                .filter(|&i| chars[i].0.is_ascii_uppercase())
                .count();
            if alpha * 2 >= word_len {
                for i in start..end {
                    let LatticeSlot::Glyph(g) = &slots[i] else {
                        continue;
                    };
                    if g.best.ch.is_ascii_digit() {
                        if let Some(alt) = g.top.iter().find(|c| {
                            c.ch.is_ascii_alphabetic()
                                && g.best.score.saturating_sub(c.score) <= 8
                                && (upper * 2 < alpha || c.ch.is_ascii_uppercase())
                        }) {
                            chars[i] = (alt.ch, alt.score);
                        }
                    } else if upper * 2 >= alpha && g.best.ch.is_ascii_lowercase() {
                        // In an all-caps title card (e.g. `LAKE TRIP`), prefer an
                        // uppercase visual runner-up (e.g. `I` over `l`, `O` over `o`).
                        if let Some(alt) = g.top.iter().find(|c| {
                            c.ch.is_ascii_uppercase() && g.best.score.saturating_sub(c.score) <= 5
                        }) {
                            chars[i] = (alt.ch, alt.score);
                        }
                    }
                }
            }
        }
        start = end;
    }

    let mut text = String::with_capacity(chars.len());
    let mut sum = 0usize;
    let mut min_score = 100usize;
    let mut count = 0usize;
    for (idx, (ch, sc)) in chars.into_iter().enumerate() {
        text.push(ch);
        if matches!(slots[idx], LatticeSlot::Glyph(_)) {
            sum += sc;
            min_score = min_score.min(sc);
            count += 1;
        }
    }
    (text, if count > 0 { sum / count } else { 0 }, min_score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_cli::camcorder::glyphs::Candidate;

    #[test]
    fn clocks_and_calendar_syntax() {
        for (text, expected, clock) in [
            ("JAN. 18 '92", "1992-01-18", ""),
            ("'92 JAN 18", "1992-01-18", ""),
            ("'98.03.14", "1998-03-14", ""),
            ("JAN18 '92", "1992-01-18", ""),
            ("18JAN92", "1992-01-18", ""),
            ("REC 03/14/1998 12:30:05", "1998-03-14", "12:30:05"),
            ("SP JAN. 18 '92", "1992-01-18", ""),
            ("MAY 22 1993", "1993-05-22", ""),
            ("SEP 9.07 AM 11:44:55", "2007-09-09", "11:44:55"),
            ("03:45:51PM FEB 6 1994", "1994-02-06", "15:45:51"),
            ("5/22/93 12:01 AM", "1993-05-22", "00:01"),
            ("22-05-1993", "1993-05-22", ""),
            ("2000.02.29", "2000-02-29", ""),
            ("29 FE8 00", "2000-02-29", ""),
            ("0CT 12 69", "2069-10-12", ""),
            ("14.03.1998 23:59;58", "1998-03-14", "23:59:58"),
        ] {
            let (d, t) = parse(text, "auto", 1970);
            assert_eq!(d.unwrap().formatted(false), expected, "{text}");
            assert_eq!(t.as_deref().unwrap_or(""), clock, "{text}");
        }
        for bad in [
            "1900/02/29",
            "02/30/99",
            "31/04/09",
            "25:00",
            "12:01:60",
            "0:05 PM",
            "NO DATE",
        ] {
            assert_eq!(parse(bad, "auto", 1970), (None, None), "{bad}");
        }
        assert_eq!(
            parse("04/05/06", "ymd", 1970).0.unwrap().formatted(false),
            "2004-05-06"
        );
        assert_eq!(
            parse("04/05/06", "dmy", 1970).0.unwrap().formatted(false),
            "2006-05-04"
        );
        assert_eq!(
            parse("04/05/06", "mdy", 1900).0.unwrap().formatted(false),
            "1906-04-05"
        );
    }

    #[test]
    fn lattice_recovers_close_visual_ambiguity_without_rewriting_crisp_invalid_dates() {
        // Ambiguous blurred 'A' (84) vs '4' (81) in "03/1A/1998" -> recovers "03/14/1998"
        let make = |ch: char, score: usize, alt: Option<(char, usize)>| {
            let best = Candidate { ch, score };
            let mut top = vec![best];
            if let Some((ach, asc)) = alt {
                top.push(Candidate { ch: ach, score: asc });
            }
            LatticeSlot::Glyph(GlyphCandidates { best, top })
        };
        let slots = vec![
            make('0', 92, None),
            make('3', 91, None),
            make('/', 95, None),
            make('1', 90, None),
            make('A', 84, Some(('4', 81))),
            make('/', 95, None),
            make('1', 91, None),
            make('9', 90, None),
            make('9', 90, None),
            make('8', 92, None),
        ];
        let (decoded, _) = decode_timestamp_lattice(&slots, "auto", 1970, 78).unwrap();
        assert_eq!(decoded, "03/14/1998");

        // Crisp invalid date "02/29/1999" where '9' scores 98 and '8' scores 86 -> must NOT rewrite!
        let invalid = vec![
            make('0', 99, None),
            make('2', 99, None),
            make('/', 99, None),
            make('2', 99, None),
            make('9', 98, Some(('8', 86))),
            make('/', 99, None),
            make('1', 99, None),
            make('9', 99, None),
            make('9', 99, None),
            make('9', 99, None),
        ];
        assert!(decode_timestamp_lattice(&invalid, "auto", 1970, 78).is_none());
    }
}
