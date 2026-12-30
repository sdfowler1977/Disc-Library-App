//! Calendar and clock syntax. Never derive a recording date from the
//! container's file time. A two-digit year selects one year in a user window.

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
            b'O' => 0,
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
    let fixed = raw.replace('0', "O").replace('8', "B").replace('5', "S");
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

fn date(raw: &str, order: &str, start: u32) -> Option<Date> {
    // Require real digit evidence before applying character substitutions.
    if raw.bytes().filter(u8::is_ascii_digit).count() < 2 {
        return None;
    }
    let parts = raw
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    let &[a, b, c] = parts.as_slice() else {
        return None;
    };
    if let Some(m) = month(a) {
        return calendar(year(c, start)?, m, number(b)?).map(Date::Known);
    }
    let b_month = month(b);
    if a.len() == 4 || (order == "ymd" && c.len() != 4) {
        return calendar(year(a, start)?, b_month.or_else(|| number(b))?, number(c)?)
            .map(Date::Known);
    }
    let y = year(c, start)?;
    if let Some(m) = b_month {
        return calendar(y, m, number(a)?).map(Date::Known);
    }
    if a.len() > 2 || b.len() > 2 {
        return None;
    }
    let (a, b) = (number(a)?, number(b)?);
    let (mdy, dmy) = (calendar(y, a, b), calendar(y, b, a));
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

fn clock(token: &str, period: &str) -> Option<String> {
    let mut parts = token.split(':');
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
    if let Some(i) = fields.iter().position(|s| s.contains(':')) {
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clocks_and_calendar_syntax() {
        for (text, expected, clock) in [
            ("JAN. 18 '92", "1992-01-18", ""),
            ("MAY 22 1993", "1993-05-22", ""),
            ("SEP 9.07 AM 11:44:55", "2007-09-09", "11:44:55"),
            ("03:45:51PM FEB 6 1994", "1994-02-06", "15:45:51"),
            ("5/22/93 12:01 AM", "1993-05-22", "00:01"),
            ("22-05-1993", "1993-05-22", ""),
            ("2000.02.29", "2000-02-29", ""),
            ("29 FE8 00", "2000-02-29", ""),
            ("0CT 12 69", "2069-10-12", ""),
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
}
