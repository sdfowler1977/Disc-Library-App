//! # Captions engine
//!
//! Pure-Rust subtitles and captions engine for broadcast and sidecar caption workflows:
//!
//! * Bidirectional parsers and serializers for SRT, WebVTT, ASS/SSA
//!   (SubStation Alpha and Advanced SubStation Alpha), TTML timed text and
//!   the SCC and MCC broadcast caption interchange formats over a shared cue
//!   model, so any format converts to any other without loss of timing or
//!   text. Caption data lifted out of media embeds back into SCC and MCC, or
//!   writes as any sidecar caption format.
//! * A byte-pair decoder for CEA-608 analog closed captions covering pop-on,
//!   paint-on, roll-up and text modes, preamble address codes, special
//!   characters and channel multiplexing.
//! * A service-block decoder for CEA-708 digital closed captions covering
//!   window definition, selection, visibility, pen placement and the C0, C1,
//!   C2 and C3 control sets.
//! * Timing operations: whole-track shift and frame-rate conform across the
//!   23.976, 25 and 29.97 fps standards using exact rational arithmetic, and
//!   quantisation of a track onto a target frame grid.
//! * An overlap resolver with trim, merge and drop policies.
//! * A safe-area line-wrap layout calculator with configurable margins, font
//!   metrics and characters-per-second budget.
//!
//! Every track carries an unbounded number of cues: no track count, cue count,
//! line count or text length cap exists anywhere in this module. All layout
//! numbers flow from a [`LayoutSettings`] value supplied by the caller and all
//! frame rates from explicit [`FrameRate`] arguments — nothing is hardcoded.
//!
//! The CEA-608 and CEA-708 decoders follow the published caption standards;
//! character-set mappings that the standards leave open are documented at each
//! table. Colour and font attributes are decoded but the emitted captions are
//! text; per-cell colour is carried on [`Cea608Cue::colors`].

/// Result alias used across the module: `Err` carries a human-readable reason.
pub type R<T> = Result<T, String>;

#[path = "captions_engine/formats.rs"]
mod formats;
#[path = "captions_engine/timed_text.rs"]
mod timed_text;
pub use formats::{parse_mcc, parse_scc, try_write_mcc, try_write_scc, write_mcc, write_scc};
pub use timed_text::{parse_ttml, write_ttml};

/// Strip a byte-order mark and normalise every newline flavour to `\n`.
fn normalize_newlines(input: &str) -> String {
    let text = input.strip_prefix('\u{feff}').unwrap_or(input);
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Greatest common divisor of two non-zero values.
fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

// ---------------------------------------------------------------------------
// Frame rates and timing conform.
// ---------------------------------------------------------------------------

/// A frame rate expressed as an exact rational number of frames per second.
///
/// The pull-down standards are not integer rates: 23.976 fps is 24000/1001 and
/// 29.97 fps is 30000/1001. Keeping the rate as a rational pair lets every
/// conform computation stay exact instead of drifting through floating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRate {
    numerator: u32,
    denominator: u32,
}

impl FrameRate {
    /// The 23.976 fps standard (24000/1001 frames per second).
    pub const RATE_23976: FrameRate = FrameRate {
        numerator: 24000,
        denominator: 1001,
    };
    /// The 24 fps standard.
    pub const RATE_24: FrameRate = FrameRate {
        numerator: 24,
        denominator: 1,
    };
    /// The 25 fps standard.
    pub const RATE_25: FrameRate = FrameRate {
        numerator: 25,
        denominator: 1,
    };
    /// The 29.97 fps standard (30000/1001 frames per second).
    pub const RATE_2997: FrameRate = FrameRate {
        numerator: 30000,
        denominator: 1001,
    };
    /// The 30 fps standard.
    pub const RATE_30: FrameRate = FrameRate {
        numerator: 30,
        denominator: 1,
    };

    /// Build a rate from an exact numerator/denominator pair.
    pub fn new(numerator: u32, denominator: u32) -> R<FrameRate> {
        if numerator == 0 {
            return Err("captions_engine: frame rate numerator must be non-zero".to_string());
        }
        if denominator == 0 {
            return Err("captions_engine: frame rate denominator must be non-zero".to_string());
        }
        Ok(FrameRate {
            numerator,
            denominator,
        })
    }

    pub fn numerator(&self) -> u32 {
        self.numerator
    }
    pub fn denominator(&self) -> u32 {
        self.denominator
    }
    pub fn frames_per_second(&self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }
    pub fn seconds_per_frame(&self) -> f64 {
        self.denominator as f64 / self.numerator as f64
    }

    /// A short human-readable label such as `23.976`, `25` or `29.97`.
    ///
    /// The value is rounded to three decimal places and trailing zeros are
    /// trimmed, so the pull-down standards label as `23.976` and `29.97`.
    pub fn label(&self) -> String {
        let scaled = ((self.numerator as u64) * 1000 * 2 + self.denominator as u64)
            / (self.denominator as u64 * 2);
        let whole = scaled / 1000;
        let frac = scaled % 1000;
        if frac == 0 {
            format!("{}", whole)
        } else {
            format!("{}.{:03}", whole, frac)
                .trim_end_matches('0')
                .to_string()
        }
    }

    /// Parse a rate label: a decimal (`23.976`), a rational (`24000/1001`) or
    /// an integer (`25`), each optionally suffixed with `fps`.
    ///
    /// The two pull-down labels snap to their exact standards (24000/1001 and
    /// 30000/1001) rather than to their truncated decimal values; every other
    /// label parses to the exact rational it spells.
    pub fn from_label(label: &str) -> Option<FrameRate> {
        let label = label.trim();
        let label = label.strip_suffix("fps").unwrap_or(label).trim();
        if label.eq_ignore_ascii_case("23.976") || label.eq_ignore_ascii_case("23.976024") {
            return Some(FrameRate::RATE_23976);
        }
        if label.eq_ignore_ascii_case("29.97") || label.eq_ignore_ascii_case("29.970030") {
            return Some(FrameRate::RATE_2997);
        }
        if let Some((n, d)) = label.split_once('/') {
            let n: u32 = n.trim().parse().ok()?;
            let d: u32 = d.trim().parse().ok()?;
            return FrameRate::new(n, d).ok();
        }
        if let Some(dot) = label.find('.') {
            let frac_digits = label.len() - dot - 1;
            if frac_digits == 0 || frac_digits > 18 {
                return None;
            }
            let scale = 10u128.checked_pow(frac_digits as u32)?;
            let whole: u128 = label[..dot].parse().ok()?;
            let frac: u128 = label[dot + 1..].parse().ok()?;
            let n = whole.checked_mul(scale)?.checked_add(frac)?;
            let g = gcd(n, scale);
            return FrameRate::new(u32::try_from(n / g).ok()?, u32::try_from(scale / g).ok()?).ok();
        }
        let whole: u32 = label.parse().ok()?;
        FrameRate::new(whole, 1).ok()
    }
}

/// Conform one millisecond timestamp from a `from`-rate timeline onto the same
/// frame index of a `to`-rate timeline.
///
/// A caption frame k of the source stream occurs at source time
/// `k * denominator/numerator`; conformed onto the target rate the same frame
/// occurs at `k * to.denominator / to.numerator`. Wall-clock times therefore
/// scale by the ratio of the two frame durations
/// (`from.numerator * to.denominator / (to.numerator * from.denominator)`),
/// which is the standard frame-rate conform between 23.976, 25 and 29.97 fps
/// and every other rational pair. The rounding is to nearest millisecond and
/// the factor is exact, so conforming both ways returns within one
/// millisecond of the original for any input.
pub fn conform_ms(ms: u64, from: FrameRate, to: FrameRate) -> u64 {
    let p = (to.denominator as u128) * (from.numerator as u128);
    let q = (to.numerator as u128) * (from.denominator as u128);
    let value = (ms as u128) * p;
    let rounded = (value + q / 2) / q;
    if rounded > u64::MAX as u128 {
        u64::MAX
    } else {
        rounded as u64
    }
}

/// Conform a whole track from one frame rate to another.
///
/// Both endpoints of every cue are conformed; cue order, text and every
/// auxiliary field are preserved.
pub fn conform_track(cues: &[Cue], from: FrameRate, to: FrameRate) -> Vec<Cue> {
    cues.iter()
        .map(|cue| Cue {
            start_ms: conform_ms(cue.start_ms, from, to),
            end_ms: conform_ms(cue.end_ms, from, to),
            ..cue.clone()
        })
        .collect()
}

/// Snap one millisecond timestamp to the frame of a rate it is nearest to.
///
/// The frames of a rate begin at regular intervals of
/// `1000 * denominator / numerator` milliseconds. A timestamp that does not
/// fall on one of them is moved to the frame nearest it, so a track that is
/// conformed to a rate lands on that rate's frames. The frame that is
/// nearest is the one whose distance to the timestamp is the smaller, and a
/// timestamp exactly between two frames goes to the later of the two.
pub fn snap_ms(ms: u64, rate: FrameRate) -> u64 {
    let num = u128::from(rate.numerator);
    let den_ms = u128::from(rate.denominator) * 1_000;
    if num == 0 || den_ms == 0 {
        return ms;
    }
    // Nearest frame index to ms * num / den_ms using exact rational arithmetic;
    // den_ms is always even so den_ms / 2 breaks exact half-frame ties upward.
    let frames = (u128::from(ms) * num + den_ms / 2) / den_ms;
    let snapped = (frames * den_ms + num / 2) / num;
    if snapped > u128::from(u64::MAX) {
        u64::MAX
    } else {
        snapped as u64
    }
}

/// Snap a whole track to the frame grid of a rate.
///
/// Both endpoints of every cue are snapped; cue order, text and every
/// auxiliary field are preserved.
pub fn snap_track(cues: &[Cue], rate: FrameRate) -> Vec<Cue> {
    cues.iter()
        .map(|cue| Cue {
            start_ms: snap_ms(cue.start_ms, rate),
            end_ms: snap_ms(cue.end_ms, rate),
            ..cue.clone()
        })
        .collect()
}

/// Shift one millisecond timestamp by a signed offset, clamping at zero.
fn shift_ms(ms: u64, offset_ms: i64) -> u64 {
    let value = ms as i128 + offset_ms as i128;
    if value <= 0 {
        0
    } else if value > u64::MAX as i128 {
        u64::MAX
    } else {
        value as u64
    }
}

/// Shift a whole track by a signed millisecond offset.
///
/// Both endpoints move by the same amount; a timestamp that would fall before
/// zero clamps to zero. Text and auxiliary fields are preserved.
pub fn shift_track(cues: &[Cue], offset_ms: i64) -> Vec<Cue> {
    cues.iter()
        .map(|cue| Cue {
            start_ms: shift_ms(cue.start_ms, offset_ms),
            end_ms: shift_ms(cue.end_ms, offset_ms),
            ..cue.clone()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Timestamp formatting and parsing.
// ---------------------------------------------------------------------------

/// Format a millisecond count as an SRT timestamp `HH:MM:SS,mmm`.
pub fn format_srt_time(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let milli = ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, milli)
}

/// Format a millisecond count as a WebVTT timestamp `HH:MM:SS.mmm`.
pub fn format_vtt_time(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let milli = ms % 1_000;
    format!("{:02}:{:02}:{:02}.{:03}", h, m, s, milli)
}

/// Format a millisecond count as an ASS/SSA timestamp `H:MM:SS.cc` (the ASS
/// clock counts centiseconds and leaves the hour unpadded).
pub fn format_ass_time(ms: u64) -> String {
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1_000) % 60;
    let centis = (ms / 10) % 100;
    format!("{}:{:02}:{:02}.{:02}", h, m, s, centis)
}

/// Parse an SRT or WebVTT timecode into milliseconds.
///
/// Accepts `HH:MM:SS`, `HH:MM:SS,mmm`, `HH:MM:SS.mmm` and the two-part
/// `MM:SS[.mmm]` WebVTT form. The fractional part is scaled to milliseconds
/// by its digit count, so `,5` is five hundred milliseconds and `,50` is five
/// hundred milliseconds as well. Ranges are not enforced: a stream may carry
/// any hour, minute or second count without a cap.
pub fn parse_timecode(text: &str) -> Option<u64> {
    let text = text.trim();
    let mut parts = text.split(':');
    let first = parts.next()?;
    let second = parts.next()?;
    let third = parts.next();
    if parts.next().is_some() {
        return None;
    }
    let (hours_str, mins_str, seconds_part) = match third {
        Some(secs) => (Some(first), second, secs),
        None => (None, first, second),
    };
    let (seconds_part, milli) = match seconds_part.find([',', '.']) {
        Some(dot) => {
            let frac = &seconds_part[dot + 1..];
            if frac.is_empty() || frac.len() > 3 || !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut value: u64 = frac.parse().ok()?;
            for _ in frac.len()..3 {
                value *= 10;
            }
            (&seconds_part[..dot], value)
        }
        None => (seconds_part, 0),
    };
    if seconds_part.is_empty() || !seconds_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs: u64 = seconds_part.parse().ok()?;
    if mins_str.is_empty() || !mins_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mins: u64 = mins_str.parse().ok()?;
    let hours: u64 = match hours_str {
        Some(h) => {
            if h.is_empty() || !h.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            h.parse().ok()?
        }
        None => 0,
    };
    hours
        .checked_mul(3600)?
        .checked_add(mins.checked_mul(60)?)?
        .checked_add(secs)?
        .checked_mul(1000)?
        .checked_add(milli)
}

/// Parse an ASS/SSA timestamp (`H:MM:SS.cc` or `HH:MM:SS.cc`) into
/// milliseconds. The centisecond part is optional; a one-digit centisecond
/// part is scaled as if padded.
pub fn parse_ass_time(text: &str) -> Option<u64> {
    let text = text.trim();
    let mut parts = text.split(':');
    let hours: u64 = parts.next()?.parse().ok()?;
    let mins: u64 = parts.next()?.parse().ok()?;
    let seconds_part = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (seconds_part, centis) = match seconds_part.split_once('.') {
        Some((s, c)) => {
            if c.is_empty() || c.len() > 2 || !c.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            (s, c)
        }
        None => (seconds_part, ""),
    };
    if seconds_part.is_empty() || !seconds_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs: u64 = seconds_part.parse().ok()?;
    let mut ms = hours
        .checked_mul(3600)?
        .checked_add(mins.checked_mul(60)?)?
        .checked_add(secs)?
        .checked_mul(1000)?;
    if !centis.is_empty() {
        let mut value: u64 = centis.parse().ok()?;
        for _ in centis.len()..2 {
            value *= 10;
        }
        ms = ms.checked_add(value.checked_mul(10)?)?;
    }
    Some(ms)
}

// ---------------------------------------------------------------------------
// The shared cue model.
// ---------------------------------------------------------------------------

/// One caption cue: a timed span of text plus the format-specific fields that
/// survive a round trip through every supported format.
///
/// `identifier` carries the WebVTT cue identifier, `settings` the WebVTT cue
/// settings tokens, `style` and `actor` the ASS style name and name field.
/// Fields a cue never had stay `None`/empty, so an SRT cue converted to
/// WebVTT and back is bit-identical.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub identifier: Option<String>,
    pub settings: Vec<String>,
    pub style: Option<String>,
    pub actor: Option<String>,
}

impl Cue {
    /// Build a cue with empty auxiliary fields.
    pub fn new(start_ms: u64, end_ms: u64, text: impl Into<String>) -> Cue {
        Cue {
            start_ms,
            end_ms,
            text: text.into(),
            identifier: None,
            settings: Vec::new(),
            style: None,
            actor: None,
        }
    }

    /// The displayed duration in milliseconds, saturating at zero.
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    /// The cue text with ASS/SSA markup stripped (see [`strip_ass_markup`]).
    pub fn plain_text(&self) -> String {
        strip_ass_markup(&self.text)
    }
}

/// Stable-sort cues by start time so later processing sees document order.
pub fn sort_cues(cues: &mut [Cue]) {
    cues.sort_by(|a, b| a.start_ms.cmp(&b.start_ms));
}

/// Escape line breaks in cue text for single-line ASS/SSA `Dialogue:` records.
pub fn escape_ass_text(text: &str) -> String {
    text.replace("\r\n", "\\N")
        .replace('\r', "\\N")
        .replace('\n', "\\N")
}

/// Strip ASS/SSA markup from cue text.
///
/// Override blocks in braces are removed (brace nesting is honoured), `\N` and
/// `\n` become newlines, `\h` and `\H` become spaces and any other backslash
/// escape yields its escaped character. Plain SRT or WebVTT text without
/// braces or backslashes passes through unchanged.
pub fn strip_ass_markup(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => {
                let mut depth = 1usize;
                for inner in chars.by_ref() {
                    if inner == '{' {
                        depth += 1;
                    } else if inner == '}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
            }
            '\\' => match chars.next() {
                Some('N') | Some('n') => out.push('\n'),
                Some('h') | Some('H') => out.push(' '),
                Some(other) => out.push(other),
                None => {}
            },
            other => out.push(other),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SRT.
// ---------------------------------------------------------------------------

/// Parse an SRT document into cues.
///
/// Blocks are separated by blank lines. A leading all-digit index line is
/// optional and accepted; the timing line must carry a `-->` separator whose
/// two sides are SRT timecodes (`,` or `.` fractional separators, missing
/// milliseconds allowed). Cue text is preserved verbatim including markup and
/// line structure; a cue whose text contains a blank line cannot be represented
/// (the blank line ends the block). An empty or whitespace-only document
/// yields no cues.
pub fn parse_srt(input: &str) -> R<Vec<Cue>> {
    let text = normalize_newlines(input);
    let lines: Vec<&str> = text.lines().collect();
    let mut cues = Vec::new();
    let mut i = 0usize;
    let mut block_no = 0usize;
    while i < lines.len() {
        if lines[i].trim().is_empty() {
            i += 1;
            continue;
        }
        block_no += 1;
        let block_start = i;
        let mut block: Vec<&str> = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() {
            block.push(lines[i]);
            i += 1;
        }
        let first = block[0];
        let has_index = !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit());
        let ts_line_idx = if has_index && block.len() > 1 { 1 } else { 0 };
        if ts_line_idx >= block.len() {
            return Err(format!(
                "captions_engine: srt block {}: missing timing line",
                block_no
            ));
        }
        let ts_line = block[ts_line_idx];
        let (start_field, rest) = ts_line.split_once("-->").ok_or_else(|| {
            format!(
                "captions_engine: srt block {}: missing '-->' on line {}",
                block_no,
                block_start + ts_line_idx + 1
            )
        })?;
        let start_ms = parse_timecode(start_field).ok_or_else(|| {
            format!(
                "captions_engine: srt block {}: bad start timecode '{}'",
                block_no,
                start_field.trim()
            )
        })?;
        let mut rest_tokens = rest.split_whitespace();
        let end_field = rest_tokens.next().ok_or_else(|| {
            format!(
                "captions_engine: srt block {}: missing end timecode on line {}",
                block_no,
                block_start + ts_line_idx + 1
            )
        })?;
        let end_ms = parse_timecode(end_field).ok_or_else(|| {
            format!(
                "captions_engine: srt block {}: bad end timecode '{}'",
                block_no, end_field
            )
        })?;
        if end_ms < start_ms {
            return Err(format!(
                "captions_engine: srt block {}: end timecode precedes start timecode",
                block_no
            ));
        }
        let text = if ts_line_idx + 1 < block.len() {
            block[ts_line_idx + 1..].join("\n")
        } else {
            String::new()
        };
        cues.push(Cue {
            start_ms,
            end_ms,
            text,
            identifier: None,
            settings: Vec::new(),
            style: None,
            actor: None,
        });
    }
    Ok(cues)
}

/// Render cues as an SRT document.
///
/// Every block carries a one-based index, an `HH:MM:SS,mmm --> HH:MM:SS,mmm`
/// timing line and the cue text, and is followed by a blank line. Cue text is
/// written verbatim, so the output parses back to the same cues.
pub fn write_srt(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (index, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            index + 1,
            format_srt_time(cue.start_ms),
            format_srt_time(cue.end_ms),
            cue.text
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// WebVTT.
// ---------------------------------------------------------------------------

/// True when a WebVTT block opens with a `NOTE`, `STYLE` or `REGION` metadata header.
fn is_vtt_metadata_block(first_line: &str) -> bool {
    let trimmed = first_line.trim();
    for keyword in ["NOTE", "STYLE", "REGION"] {
        if trimmed == keyword
            || trimmed
                .strip_prefix(keyword)
                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_whitespace()))
        {
            return true;
        }
    }
    false
}

/// Parse a WebVTT document into cues.
///
/// The document must open with a `WEBVTT` header line; header metadata and
/// `NOTE`, `STYLE` and `REGION` blocks are skipped. Cue blocks carry an
/// optional cue identifier (every line before the timing line), a timing line
/// `start --> end` with optional cue settings after the end timestamp, and cue
/// text. Identifiers and settings are preserved on [`Cue`] so the document
/// survives a round trip; cue text is preserved verbatim including nested cue
/// markup.
pub fn parse_vtt(input: &str) -> R<Vec<Cue>> {
    let text = normalize_newlines(input);
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() && lines[i].trim().is_empty() {
        i += 1;
    }
    if i >= lines.len() || !lines[i].trim_start().starts_with("WEBVTT") {
        return Err("captions_engine: vtt: missing WEBVTT header".to_string());
    }
    i += 1;
    while i < lines.len() && !lines[i].trim().is_empty() {
        i += 1;
    }
    let mut cues = Vec::new();
    let mut block_no = 0usize;
    while i < lines.len() {
        if lines[i].trim().is_empty() {
            i += 1;
            continue;
        }
        block_no += 1;
        let block_start = i;
        let mut block: Vec<&str> = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() {
            block.push(lines[i]);
            i += 1;
        }
        if is_vtt_metadata_block(block[0]) {
            continue;
        }
        let ts_idx = block
            .iter()
            .position(|line| line.contains("-->"))
            .ok_or_else(|| {
                format!(
                    "captions_engine: vtt block {}: missing '-->' near line {}",
                    block_no,
                    block_start + 1
                )
            })?;
        let (start_field, rest) = block[ts_idx]
            .split_once("-->")
            .expect("timing line contains '-->'");
        let start_ms = parse_timecode(start_field).ok_or_else(|| {
            format!(
                "captions_engine: vtt block {}: bad start timecode '{}'",
                block_no,
                start_field.trim()
            )
        })?;
        let mut rest_tokens = rest.split_whitespace();
        let end_field = rest_tokens.next().ok_or_else(|| {
            format!(
                "captions_engine: vtt block {}: missing end timecode on line {}",
                block_no,
                block_start + ts_idx + 1
            )
        })?;
        let end_ms = parse_timecode(end_field).ok_or_else(|| {
            format!(
                "captions_engine: vtt block {}: bad end timecode '{}'",
                block_no, end_field
            )
        })?;
        if end_ms < start_ms {
            return Err(format!(
                "captions_engine: vtt block {}: end timecode precedes start timecode",
                block_no
            ));
        }
        let settings: Vec<String> = rest_tokens.map(|token| token.to_string()).collect();
        let identifier = if ts_idx > 0 {
            Some(block[..ts_idx].join("\n"))
        } else {
            None
        };
        let text = if ts_idx + 1 < block.len() {
            block[ts_idx + 1..].join("\n")
        } else {
            String::new()
        };
        cues.push(Cue {
            start_ms,
            end_ms,
            text,
            identifier,
            settings,
            style: None,
            actor: None,
        });
    }
    Ok(cues)
}

/// Render cues as a WebVTT document.
///
/// The document opens with a `WEBVTT` header, then one block per cue: the cue
/// identifier when present, the `HH:MM:SS.mmm --> HH:MM:SS.mmm` timing line
/// with the cue settings appended, and the cue text, each followed by a blank
/// line. The output parses back to the same cues including identifiers and
/// settings.
pub fn write_vtt(cues: &[Cue]) -> String {
    let mut out = String::new();
    out.push_str("WEBVTT\n\n");
    for cue in cues {
        if let Some(identifier) = &cue.identifier {
            out.push_str(identifier);
            out.push('\n');
        }
        out.push_str(&format!(
            "{} --> {}",
            format_vtt_time(cue.start_ms),
            format_vtt_time(cue.end_ms)
        ));
        for setting in &cue.settings {
            out.push(' ');
            out.push_str(setting);
        }
        out.push('\n');
        out.push_str(&cue.text);
        out.push_str("\n\n");
    }
    out
}

// ---------------------------------------------------------------------------
// ASS/SSA.
// ---------------------------------------------------------------------------

/// One header section of an ASS/SSA document (`[Script Info]` and any other
/// key/value section), preserved in document order.
///
/// Values keep every character after the section key's colon, so a document
/// round trips byte-exactly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssHeaderSection {
    pub name: String,
    pub entries: Vec<(String, String)>,
}

impl AssHeaderSection {
    /// Look up a key case-insensitively, returning the value trimmed.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.trim())
    }
}

/// One event record of the `[Events]` section: a `Dialogue`, a `Comment` or
/// any other record type, with its field values aligned to the section's
/// `Format` line.
///
/// The `Text` field keeps every comma it contains: records are split into at
/// most `format.len()` comma-separated fields and the last field carries the
/// remainder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssEvent {
    pub kind: String,
    pub format: Vec<String>,
    pub fields: Vec<String>,
}

impl AssEvent {
    /// Look up a field by its `Format` name, case-insensitively.
    pub fn field(&self, name: &str) -> Option<&str> {
        let idx = self
            .format
            .iter()
            .position(|f| f.eq_ignore_ascii_case(name))?;
        self.fields.get(idx).map(|s| s.as_str())
    }

    pub fn start_ms(&self) -> Option<u64> {
        parse_ass_time(self.field("Start")?)
    }
    pub fn end_ms(&self) -> Option<u64> {
        parse_ass_time(self.field("End")?)
    }
    pub fn text(&self) -> Option<&str> {
        self.field("Text")
    }
    pub fn style(&self) -> Option<&str> {
        self.field("Style")
    }
    pub fn actor(&self) -> Option<&str> {
        self.field("Name")
    }

    /// True when the record is a `Dialogue` record.
    pub fn is_dialogue(&self) -> bool {
        self.kind.eq_ignore_ascii_case("Dialogue")
    }

    /// Convert a `Dialogue` record with parseable start and end times into a
    /// [`Cue`]; `None` for any other record kind or a malformed timestamp.
    pub fn to_cue(&self) -> Option<Cue> {
        if !self.is_dialogue() {
            return None;
        }
        let start_ms = self.start_ms()?;
        let end_ms = self.end_ms()?;
        Some(Cue {
            start_ms,
            end_ms,
            text: self.text().unwrap_or("").to_string(),
            identifier: None,
            settings: Vec::new(),
            style: self.style().map(|s| s.to_string()),
            actor: self.actor().map(|s| s.to_string()),
        })
    }
}

/// A parsed ASS/SSA document.
///
/// Header sections keep their original names and key/value entries; the
/// `[V4+ Styles]` and `[Events]` sections are represented structurally by
/// their `Format` lines and records so the document round trips.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssDocument {
    pub header_sections: Vec<AssHeaderSection>,
    pub style_format: Vec<String>,
    pub styles: Vec<Vec<String>>,
    pub event_format: Vec<String>,
    pub events: Vec<AssEvent>,
}

/// Split a `Format` line into trimmed field names.
fn split_csv_fields(value: &str) -> Vec<String> {
    value.split(',').map(|f| f.trim().to_string()).collect()
}

/// Split one record body into trimmed field values.
///
/// When `field_count` is non-zero the record is split into at most that many
/// fields, so a `Text` field keeps every comma it contains; when it is zero
/// the record splits on every comma.
fn split_record_fields(value: &str, field_count: usize) -> Vec<String> {
    if field_count == 0 {
        return split_csv_fields(value);
    }
    value
        .splitn(field_count, ',')
        .map(|f| f.trim().to_string())
        .collect()
}

/// True for record kinds that belong to the `[Events]` section.
fn is_event_record_kind(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "dialogue" | "comment" | "event" | "picture" | "bitmap" | "command" | "movie" | "sound"
    )
}

/// Parse an ASS/SSA document.
///
/// Sections are introduced by `[Name]` lines. Inside a section whose name
/// contains `styles`, a `Format` line sets the style field names and `Style`
/// lines become style records; inside a section whose name contains `events`,
/// a `Format` line sets the event field names and `Dialogue`, `Comment` and
/// the other record kinds become event records. Every other key/value line is
/// preserved verbatim as a header entry, so an unknown section survives a
/// round trip. A record outside any section or a `Dialogue` with invalid
/// start/end timing is an error; other event records remain untouched.
pub fn parse_ass(input: &str) -> R<AssDocument> {
    let text = normalize_newlines(input);
    let mut doc = AssDocument::default();
    let mut current_section: Option<usize> = None;
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            let end = trimmed.find(']').unwrap_or(trimmed.len());
            let name = trimmed[1..end].to_string();
            doc.header_sections.push(AssHeaderSection {
                name,
                entries: Vec::new(),
            });
            current_section = Some(doc.header_sections.len() - 1);
            continue;
        }
        let (key, value) = match trimmed.split_once(':') {
            Some((k, v)) => (k.trim().to_string(), v.to_string()),
            None => continue,
        };
        let section_lower = current_section
            .map(|i| doc.header_sections[i].name.to_ascii_lowercase())
            .unwrap_or_default();
        let in_styles = section_lower.contains("styles");
        let in_events = section_lower.contains("events");
        if in_styles && key.eq_ignore_ascii_case("Format") {
            doc.style_format = split_csv_fields(&value);
        } else if in_styles && key.eq_ignore_ascii_case("Style") {
            doc.styles
                .push(split_record_fields(&value, doc.style_format.len()));
        } else if in_events && key.eq_ignore_ascii_case("Format") {
            doc.event_format = split_csv_fields(&value);
        } else if in_events && is_event_record_kind(&key) {
            let event = AssEvent {
                kind: key.clone(),
                format: doc.event_format.clone(),
                fields: split_record_fields(&value, doc.event_format.len()),
            };
            if event.is_dialogue() {
                let start = event.start_ms().ok_or_else(|| {
                    format!(
                        "captions_engine: ass line {}: invalid Dialogue Start timestamp",
                        line_no + 1
                    )
                })?;
                let end = event.end_ms().ok_or_else(|| {
                    format!(
                        "captions_engine: ass line {}: invalid Dialogue End timestamp",
                        line_no + 1
                    )
                })?;
                if end < start {
                    return Err(format!(
                        "captions_engine: ass line {}: Dialogue End precedes Start",
                        line_no + 1
                    ));
                }
            }
            doc.events.push(event);
        } else if let Some(idx) = current_section {
            doc.header_sections[idx].entries.push((key, value));
        } else {
            return Err(format!(
                "captions_engine: ass line {}: record outside any section",
                line_no + 1
            ));
        }
    }
    Ok(doc)
}

impl AssDocument {
    /// Render the document.
    ///
    /// Header sections are written as `[Name]` followed by their entries
    /// verbatim; the styles and events records are written under a section
    /// whose name matches theirs, or under `[V4+ Styles]` / `[Events]` when
    /// the document carries such records without a matching section. The
    /// output parses back to an equal document.
    pub fn write(&self) -> String {
        let mut out = String::new();
        for section in &self.header_sections {
            out.push_str(&format!("[{}]\n", section.name));
            for (key, value) in &section.entries {
                out.push_str(&format!("{}:{}\n", key, value));
            }
            let lower = section.name.to_ascii_lowercase();
            if lower.contains("styles") {
                write_style_records(&mut out, &self.style_format, &self.styles);
            } else if lower.contains("events") {
                write_event_records(&mut out, &self.event_format, &self.events);
            }
            out.push('\n');
        }
        let has_styles_section = self
            .header_sections
            .iter()
            .any(|s| s.name.to_ascii_lowercase().contains("styles"));
        if !self.styles.is_empty() && !has_styles_section {
            out.push_str("[V4+ Styles]\n");
            write_style_records(&mut out, &self.style_format, &self.styles);
            out.push('\n');
        }
        let has_events_section = self
            .header_sections
            .iter()
            .any(|s| s.name.to_ascii_lowercase().contains("events"));
        if !self.events.is_empty() && !has_events_section {
            out.push_str("[Events]\n");
            write_event_records(&mut out, &self.event_format, &self.events);
            out.push('\n');
        }
        out
    }

    /// Convert every `Dialogue` record with parseable times into a [`Cue`].
    pub fn to_cues(&self) -> Vec<Cue> {
        self.events
            .iter()
            .filter_map(|event| event.to_cue())
            .collect()
    }

    /// Build a minimal document whose `[Events]` section carries one
    /// `Dialogue` record per cue.
    ///
    /// The document carries a `[Script Info]` section, one style record named
    /// `style` with an empty font name, and the standard event `Format` line.
    /// Times are written in ASS centiseconds, so cues whose millisecond values
    /// are not centisecond-aligned are rounded down by the format. A cue's own
    /// style field takes precedence over the `style` argument.
    pub fn from_cues(cues: &[Cue], style: &str) -> AssDocument {
        let mut doc = AssDocument::default();
        let mut info = AssHeaderSection {
            name: "Script Info".to_string(),
            entries: Vec::new(),
        };
        info.entries
            .push(("ScriptType".to_string(), " v4.00+".to_string()));
        info.entries
            .push(("WrapStyle".to_string(), " 0".to_string()));
        doc.header_sections.push(info);
        doc.style_format = split_csv_fields(
            "Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, \
             BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, \
             Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, \
             Encoding",
        );
        doc.styles.push(
            [
                style.to_string(),
                String::new(),
                "20".to_string(),
                "&H00FFFFFF".to_string(),
                "&H000000FF".to_string(),
                "&H00000000".to_string(),
                "&H00000000".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "100".to_string(),
                "100".to_string(),
                "0".to_string(),
                "0".to_string(),
                "1".to_string(),
                "2".to_string(),
                "0".to_string(),
                "2".to_string(),
                "20".to_string(),
                "20".to_string(),
                "20".to_string(),
                "1".to_string(),
            ]
            .to_vec(),
        );
        doc.event_format = split_csv_fields(
            "Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        );
        for cue in cues {
            let style_name = cue.style.clone().unwrap_or_else(|| style.to_string());
            doc.events.push(AssEvent {
                kind: "Dialogue".to_string(),
                format: doc.event_format.clone(),
                fields: vec![
                    "0".to_string(),
                    format_ass_time(cue.start_ms),
                    format_ass_time(cue.end_ms),
                    style_name,
                    cue.actor.clone().unwrap_or_default(),
                    "0".to_string(),
                    "0".to_string(),
                    "0".to_string(),
                    String::new(),
                    escape_ass_text(&cue.text),
                ],
            });
        }
        doc
    }
}

fn write_style_records(out: &mut String, format: &[String], styles: &[Vec<String>]) {
    if !format.is_empty() {
        out.push_str(&format!("Format: {}\n", format.join(", ")));
    }
    for style in styles {
        out.push_str(&format!("Style: {}\n", style.join(", ")));
    }
}

fn write_event_records(out: &mut String, format: &[String], events: &[AssEvent]) {
    if !format.is_empty() {
        out.push_str(&format!("Format: {}\n", format.join(", ")));
    }
    for event in events {
        let joined = event
            .fields
            .iter()
            .map(|f| escape_ass_text(f))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("{}: {}\n", event.kind, joined));
    }
}

// ---------------------------------------------------------------------------
// CEA-608 analog closed-caption decoder.
// ---------------------------------------------------------------------------

/// The CEA-608 caption screen: fifteen rows of thirty-two cells.
pub const CEA608_ROWS: usize = 15;
pub const CEA608_COLUMNS: usize = 32;

/// Preamble-address row lookup, indexed by
/// `((c1 << 1) & 14) | ((c2 >> 5) & 1)`. `-1` marks the two reserved codes.
const CEA608_PAC_ROWS: [i32; 16] = [11, -1, 1, 2, 3, 4, 12, 13, 14, 15, 5, 6, 7, 8, 9, 10];

/// Preamble-address attribute table `{colour, font, indent}` for the
/// thirty-two codes 0x40..0x5F mirrored at 0x60..0x7F: the low half carries
/// the colour and font, the high half the indent.
const CEA608_PAC_ATTRIBUTES: [(u8, u8, u8); 32] = [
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

fn cea608_basic(byte: u8) -> char {
    match byte {
        0x2a => 'á',
        0x5c => 'é',
        0x5e => 'í',
        0x5f => 'ó',
        0x60 => 'ú',
        0x7b => 'ç',
        0x7c => '÷',
        0x7d => 'Ñ',
        0x7e => 'ñ',
        0x7f => '█',
        _ => byte as char,
    }
}

fn cea608_special(byte: u8) -> char {
    const CHARS: [char; 16] = [
        '®', '°', '½', '¿', '™', '¢', '£', '♪', 'à', ' ', 'è', 'â', 'ê', 'î', 'ô', 'û',
    ];
    CHARS[(byte - 0x30) as usize]
}

fn cea608_extended(family: u8, byte: u8) -> char {
    const SPANISH: [char; 32] = [
        'Á', 'É', 'Ó', 'Ú', 'Ü', 'ü', '‘', '¡', '*', '\'', '—', '©', '℠', '•', '“', '”', 'À', 'Â',
        'Ç', 'È', 'Ê', 'Ë', 'ë', 'Î', 'Ï', 'ï', 'Ô', 'Ù', 'ù', 'Û', '«', '»',
    ];
    const PORTUGUESE: [char; 32] = [
        'Ã', 'ã', 'Í', 'Ì', 'ì', 'Ò', 'ò', 'Õ', 'õ', '{', '}', '\\', '^', '_', '|', '~', 'Ä', 'ä',
        'Ö', 'ö', 'ß', '¥', '¤', '│', 'Å', 'å', 'Ø', 'ø', '┌', '┐', '└', '┘',
    ];
    if family == 0x12 {
        SPANISH[(byte - 0x20) as usize]
    } else {
        PORTUGUESE[(byte - 0x20) as usize]
    }
}

/// The CEA-608 caption mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Cea608Mode {
    PopOn,
    PaintOn,
    RollUp2,
    RollUp3,
    RollUp4,
    Text,
}

/// Lossless sparse snapshot of one non-empty CEA-608 screen row.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cea608RowSnapshot {
    pub row: u8,
    pub used: bool,
    pub chars: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<u8>,
}

/// Lossless sparse snapshot of one CEA-608 screen buffer.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cea608ScreenSnapshot {
    pub empty: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<Cea608RowSnapshot>,
}

/// Lossless snapshot of a stateful [`Cea608`] decoder for incremental
/// checkpoint persistence without replaying historical packet logs.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cea608Snapshot {
    pub mode: Cea608Mode,
    pub my_channel: u8,
    pub channel: u8,
    pub new_channel: u8,
    pub visible: usize,
    pub screens: [Cea608ScreenSnapshot; 2],
    pub cursor_row: i32,
    pub cursor_column: i32,
    pub have_position: bool,
    pub last_c1: i32,
    pub last_c2: i32,
    pub color: u8,
    pub rollup_origin: bool,
    pub visible_start_ms: u64,
}

/// One CEA-608 caption screen released when the visible buffer changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cea608Cue {
    pub start_ms: u64,
    pub end_ms: u64,
    /// The caption channel this decoder is bound to.
    pub channel: u8,
    /// Non-empty rows, trailing spaces trimmed, in screen order.
    pub rows: Vec<String>,
    /// Colour index of the last painted cell of each emitted row.
    pub colors: Vec<u8>,
}

#[derive(Clone)]
struct Cea608Screen {
    chars: Vec<char>,
    colors: Vec<u8>,
    row_used: Vec<bool>,
    empty: bool,
}

impl Cea608Screen {
    fn new() -> Self {
        Self {
            chars: vec![' '; CEA608_ROWS * CEA608_COLUMNS],
            colors: vec![0; CEA608_ROWS * CEA608_COLUMNS],
            row_used: vec![false; CEA608_ROWS],
            empty: true,
        }
    }
    fn clear(&mut self) {
        for i in self.chars.iter_mut() {
            *i = ' ';
        }
        for i in self.colors.iter_mut() {
            *i = 0;
        }
        for r in self.row_used.iter_mut() {
            *r = false;
        }
        self.empty = true;
    }
    fn snapshot(&self) -> Cea608ScreenSnapshot {
        let mut rows = Vec::new();
        for row in 0..CEA608_ROWS {
            let start = row * CEA608_COLUMNS;
            let end = start + CEA608_COLUMNS;
            let chars_slice = &self.chars[start..end];
            let colors_slice = &self.colors[start..end];
            let used = self.row_used[row];
            let has_text = chars_slice.iter().any(|&c| c != ' ');
            let has_color = colors_slice.iter().any(|&c| c != 0);
            if used || has_text || has_color {
                rows.push(Cea608RowSnapshot {
                    row: row as u8,
                    used,
                    chars: chars_slice.iter().collect(),
                    colors: if has_color {
                        colors_slice.to_vec()
                    } else {
                        Vec::new()
                    },
                });
            }
        }
        Cea608ScreenSnapshot {
            empty: self.empty,
            rows,
        }
    }
    fn from_snapshot(snap: &Cea608ScreenSnapshot) -> R<Self> {
        let mut screen = Self::new();
        screen.empty = snap.empty;
        for row_snap in &snap.rows {
            let row = usize::from(row_snap.row);
            if row >= CEA608_ROWS {
                return Err(format!("captions_engine: invalid CEA-608 row index {row}"));
            }
            screen.row_used[row] = row_snap.used;
            let start = row * CEA608_COLUMNS;
            for (col, ch) in row_snap.chars.chars().take(CEA608_COLUMNS).enumerate() {
                screen.chars[start + col] = ch;
            }
            for (col, &color) in row_snap.colors.iter().take(CEA608_COLUMNS).enumerate() {
                screen.colors[start + col] = color;
            }
        }
        Ok(screen)
    }
}

/// A stateful CEA-608 decoder bound to one caption channel.
///
/// Feed it caption data as `(control byte, second byte)` pairs; the parity bit
/// is masked off by the decoder. Captions are released when the visible buffer
/// is replaced or erased; call [`Cea608::flush`] once at end of stream to
/// release the caption that is still on screen.
pub struct Cea608 {
    mode: Cea608Mode,
    my_channel: u8,
    channel: u8,
    new_channel: u8,
    visible: usize,
    screens: [Cea608Screen; 2],
    cursor_row: i32,
    cursor_column: i32,
    have_position: bool,
    last_c1: i32,
    last_c2: i32,
    color: u8,
    rollup_origin: bool,
    visible_start_ms: u64,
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
            my_channel: channel,
            channel: 1,
            new_channel: 1,
            visible: 0,
            screens: [Cea608Screen::new(), Cea608Screen::new()],
            cursor_row: 0,
            cursor_column: 0,
            have_position: false,
            last_c1: -1,
            last_c2: -1,
            color: 0,
            rollup_origin: false,
            visible_start_ms: 0,
        }
    }

    /// Capture the exact decoder state as a compact, lossless snapshot.
    pub fn snapshot(&self) -> Cea608Snapshot {
        Cea608Snapshot {
            mode: self.mode,
            my_channel: self.my_channel,
            channel: self.channel,
            new_channel: self.new_channel,
            visible: self.visible,
            screens: [self.screens[0].snapshot(), self.screens[1].snapshot()],
            cursor_row: self.cursor_row,
            cursor_column: self.cursor_column,
            have_position: self.have_position,
            last_c1: self.last_c1,
            last_c2: self.last_c2,
            color: self.color,
            rollup_origin: self.rollup_origin,
            visible_start_ms: self.visible_start_ms,
        }
    }

    /// Restore a stateful CEA-608 decoder from a snapshot captured by [`Cea608::snapshot`].
    pub fn from_snapshot(snap: &Cea608Snapshot) -> R<Self> {
        if snap.visible >= 2 {
            return Err(format!(
                "captions_engine: invalid CEA-608 visible screen index {}",
                snap.visible
            ));
        }
        Ok(Self {
            mode: snap.mode,
            my_channel: snap.my_channel,
            channel: snap.channel,
            new_channel: snap.new_channel,
            visible: snap.visible,
            screens: [
                Cea608Screen::from_snapshot(&snap.screens[0])?,
                Cea608Screen::from_snapshot(&snap.screens[1])?,
            ],
            cursor_row: snap.cursor_row,
            cursor_column: snap.cursor_column,
            have_position: snap.have_position,
            last_c1: snap.last_c1,
            last_c2: snap.last_c2,
            color: snap.color,
            rollup_origin: snap.rollup_origin,
            visible_start_ms: snap.visible_start_ms,
        })
    }

    /// Pop-on writes the non-visible buffer; every other mode writes the
    /// visible one directly.
    fn writing_index(&self) -> usize {
        match self.mode {
            Cea608Mode::PopOn => 1 - self.visible,
            _ => self.visible,
        }
    }

    fn write_char(&mut self, c: char, at_ms: u64) {
        if self.mode == Cea608Mode::Text {
            return;
        }
        if self.cursor_row < 0 || self.cursor_row >= CEA608_ROWS as i32 {
            return;
        }
        if self.cursor_column < 0 || self.cursor_column >= CEA608_COLUMNS as i32 {
            return;
        }
        let row = self.cursor_row as usize;
        let col = self.cursor_column as usize;
        let screen = &mut self.screens[self.writing_index()];
        let at = row * CEA608_COLUMNS + col;
        let was_empty = screen.empty;
        screen.chars[at] = c;
        screen.colors[at] = self.color;
        screen.row_used[row] = true;
        screen.empty = false;
        if was_empty && self.mode != Cea608Mode::PopOn {
            // Paint-on and roll-up captions start when their first cell is
            // painted; a pop-on caption starts when it is flipped on screen.
            self.visible_start_ms = at_ms;
            self.rollup_origin = false;
        }
        if self.cursor_column < CEA608_COLUMNS as i32 - 1 {
            self.cursor_column += 1;
        }
    }

    fn blank_cell(&mut self, row: i32, col: i32) {
        if row < 0 || row >= CEA608_ROWS as i32 || col < 0 || col >= CEA608_COLUMNS as i32 {
            return;
        }
        let screen = &mut self.screens[self.writing_index()];
        let at = row as usize * CEA608_COLUMNS + col as usize;
        screen.chars[at] = ' ';
        screen.colors[at] = 0;
    }

    fn blank_to_end_of_row(&mut self) {
        if self.mode == Cea608Mode::Text {
            return;
        }
        if self.cursor_row < 0 || self.cursor_row >= CEA608_ROWS as i32 {
            return;
        }
        let row = self.cursor_row as usize;
        let from = self.cursor_column.max(0) as usize;
        let screen = &mut self.screens[self.writing_index()];
        for col in from..CEA608_COLUMNS {
            let at = row * CEA608_COLUMNS + col;
            screen.chars[at] = ' ';
            screen.colors[at] = 0;
        }
    }

    fn emit_visible(&self, at_ms: u64) -> Option<Cea608Cue> {
        let screen = &self.screens[self.visible];
        if screen.empty {
            return None;
        }
        let mut rows = Vec::new();
        let mut colors = Vec::new();
        for row in 0..CEA608_ROWS {
            let mut text = String::new();
            let mut row_color = 0u8;
            for col in 0..CEA608_COLUMNS {
                let at = row * CEA608_COLUMNS + col;
                text.push(screen.chars[at]);
                if screen.chars[at] != ' ' {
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
            start_ms: self.visible_start_ms,
            end_ms: at_ms.max(self.visible_start_ms.saturating_add(1)),
            channel: self.my_channel,
            rows,
            colors,
        })
    }

    fn rollup_keep(&self) -> i32 {
        match self.mode {
            Cea608Mode::RollUp2 => 2,
            Cea608Mode::RollUp3 => 3,
            Cea608Mode::RollUp4 => 4,
            _ => 1,
        }
    }

    /// True when the visible screen holds the roll-up window's worth of rows
    /// (or has scrolled against the top of the screen), so the next carriage
    /// return releases it.
    fn rollup_window_full(&self) -> bool {
        let keep = self.rollup_keep();
        let screen = &self.screens[self.visible];
        if screen.row_used[0] {
            return true;
        }
        let mut first = -1i32;
        let mut last = -1i32;
        for (i, used) in screen.row_used.iter().enumerate() {
            if *used {
                if first == -1 {
                    first = i as i32;
                }
                last = i as i32;
            }
        }
        if last == -1 {
            return false;
        }
        if last - first + 1 >= keep {
            return true;
        }
        (first - 1) <= self.cursor_row - keep
    }

    /// Shift the visible screen up one row and clear the bottom row.
    fn roll_up(&mut self) {
        let keep = self.rollup_keep() as usize;
        let screen = &mut self.screens[self.visible];
        let mut lastrow = -1i32;
        for (i, used) in screen.row_used.iter().enumerate() {
            if *used {
                lastrow = i as i32;
            }
        }
        if lastrow == -1 {
            return;
        }
        let lastrow = lastrow as usize;
        for j in (lastrow + 1 - keep).max(1)..lastrow {
            let from = j + 1;
            for col in 0..CEA608_COLUMNS {
                screen.chars[j * CEA608_COLUMNS + col] = screen.chars[from * CEA608_COLUMNS + col];
                screen.colors[j * CEA608_COLUMNS + col] =
                    screen.colors[from * CEA608_COLUMNS + col];
            }
            screen.row_used[j] = screen.row_used[from];
        }
        let clear_top = (1 + self.cursor_row - keep as i32).max(0) as usize;
        for j in 0..clear_top.min(CEA608_ROWS) {
            for col in 0..CEA608_COLUMNS {
                let at = j * CEA608_COLUMNS + col;
                screen.chars[at] = ' ';
                screen.colors[at] = 0;
            }
            screen.row_used[j] = false;
        }
        for col in 0..CEA608_COLUMNS {
            let at = lastrow * CEA608_COLUMNS + col;
            screen.chars[at] = ' ';
            screen.colors[at] = 0;
        }
        screen.row_used[lastrow] = false;
        let mut rows_now = 0;
        for used in screen.row_used.iter() {
            if *used {
                rows_now += 1;
            }
        }
        screen.empty = rows_now == 0;
    }

    fn enter_rollup(&mut self, mode: Cea608Mode, at_ms: u64, out: &mut Vec<Cea608Cue>) {
        if self.mode == Cea608Mode::PopOn || self.mode == Cea608Mode::PaintOn {
            if let Some(cue) = self.emit_visible(at_ms) {
                out.push(cue);
            }
            self.screens[self.visible].clear();
            self.rollup_origin = true;
        }
        self.screens[1 - self.visible].clear();
        if self.mode != Cea608Mode::Text && !self.have_position {
            self.cursor_row = CEA608_ROWS as i32 - 1;
            self.cursor_column = 0;
            self.have_position = true;
        }
        self.mode = mode;
    }

    fn carriage_return(&mut self, at_ms: u64, out: &mut Vec<Cea608Cue>) {
        match self.mode {
            Cea608Mode::PopOn => {
                self.cursor_column = 0;
                if self.cursor_row < CEA608_ROWS as i32 - 1 {
                    self.cursor_row += 1;
                }
            }
            Cea608Mode::PaintOn | Cea608Mode::Text => {}
            Cea608Mode::RollUp2 | Cea608Mode::RollUp3 | Cea608Mode::RollUp4 => {
                let full = self.rollup_window_full();
                if full {
                    if let Some(cue) = self.emit_visible(at_ms) {
                        out.push(cue);
                    }
                }
                self.roll_up();
                if full {
                    self.visible_start_ms = at_ms;
                }
                self.cursor_column = 0;
            }
        }
    }

    fn handle_command(&mut self, c2: u8, at_ms: u64, out: &mut Vec<Cea608Cue>) {
        match c2 {
            0x20 => self.mode = Cea608Mode::PopOn,
            0x21 => {
                if self.cursor_column > 0 {
                    self.cursor_column -= 1;
                    self.blank_cell(self.cursor_row, self.cursor_column);
                }
            }
            0x24 => self.blank_to_end_of_row(),
            0x25 => self.enter_rollup(Cea608Mode::RollUp2, at_ms, out),
            0x26 => self.enter_rollup(Cea608Mode::RollUp3, at_ms, out),
            0x27 => self.enter_rollup(Cea608Mode::RollUp4, at_ms, out),
            0x29 => self.mode = Cea608Mode::PaintOn,
            0x2B => self.mode = Cea608Mode::Text,
            0x2C => {
                if let Some(cue) = self.emit_visible(at_ms) {
                    out.push(cue);
                }
                self.screens[self.visible].clear();
                self.visible_start_ms = at_ms;
            }
            0x2D => self.carriage_return(at_ms, out),
            0x2E => self.screens[1 - self.visible].clear(),
            0x2F => {
                if let Some(cue) = self.emit_visible(at_ms) {
                    out.push(cue);
                }
                self.visible = 1 - self.visible;
                self.visible_start_ms = at_ms;
                self.cursor_row = 0;
                self.cursor_column = 0;
                self.color = 0;
                self.mode = Cea608Mode::PopOn;
            }
            _ => {}
        }
    }

    fn handle_pac(&mut self, c1: u8, c2: u8) {
        let idx = (((c1 as i32) << 1) & 14) | (((c2 as i32) >> 5) & 1);
        let row = CEA608_PAC_ROWS[idx as usize];
        if row < 0 {
            return;
        }
        let attrib = if c2 >= 0x60 {
            CEA608_PAC_ATTRIBUTES[(c2 - 0x60) as usize]
        } else {
            CEA608_PAC_ATTRIBUTES[(c2 - 0x40) as usize]
        };
        self.color = attrib.0;
        if self.mode != Cea608Mode::Text {
            self.cursor_row = row - 1;
        }
        self.cursor_column = attrib.2 as i32;
        self.have_position = true;
        if matches!(
            self.mode,
            Cea608Mode::RollUp2 | Cea608Mode::RollUp3 | Cea608Mode::RollUp4
        ) {
            let screen = &mut self.screens[self.writing_index()];
            for j in row as usize..CEA608_ROWS {
                if screen.row_used[j] {
                    for col in 0..CEA608_COLUMNS {
                        let at = j * CEA608_COLUMNS + col;
                        screen.chars[at] = ' ';
                        screen.colors[at] = 0;
                    }
                    screen.row_used[j] = false;
                }
            }
        }
    }

    /// The 0x12/0x13 special-character families: the code replaces the cell
    /// before the cursor. The 0x12 family maps to `code + 0x70` and the 0x13
    /// family to `code + 0x90` (documented reconstruction of the standard's
    /// special-character tables).
    fn handle_extended(&mut self, c1: u8, c2: u8, at_ms: u64) {
        let c = cea608_extended(c1, c2);
        if self.cursor_column > 0 {
            self.cursor_column -= 1;
        }
        self.write_char(c, at_ms);
    }

    fn handle_text_attribute(&mut self, c2: u8) {
        let i = (c2 - 0x20) as usize;
        if let Some(attrib) = CEA608_PAC_ATTRIBUTES.get(i) {
            self.color = attrib.0;
        }
    }

    fn handle_control(&mut self, c1: u8, c2: u8, at_ms: u64, out: &mut Vec<Cea608Cue>) {
        if self.last_c1 == c1 as i32 && self.last_c2 == c2 as i32 {
            self.last_c1 = -1;
            self.last_c2 = -1;
            return;
        }
        self.last_c1 = c1 as i32;
        self.last_c2 = c2 as i32;
        if (0x10..=0x17).contains(&c1) {
            self.new_channel = 1;
        } else if (0x18..=0x1F).contains(&c1) {
            self.new_channel = 2;
        }
        self.channel = self.new_channel;
        if self.channel != self.my_channel {
            return;
        }
        let mut base = if c1 >= 0x18 { c1 - 8 } else { c1 };
        if base == 0x15 && (0x20..=0x2f).contains(&c2) {
            base = 0x14;
        }
        match base {
            0x10 => {
                if (0x40..=0x5F).contains(&c2) {
                    self.handle_pac(base, c2);
                }
            }
            0x11 => {
                if (0x20..=0x2F).contains(&c2) {
                    self.handle_text_attribute(c2);
                }
                if (0x30..=0x3F).contains(&c2) {
                    self.write_char(cea608_special(c2), at_ms);
                }
                if (0x40..=0x7F).contains(&c2) {
                    self.handle_pac(base, c2);
                }
            }
            0x12 | 0x13 => {
                if (0x20..=0x3F).contains(&c2) {
                    self.handle_extended(base, c2, at_ms);
                }
                if (0x40..=0x7F).contains(&c2) {
                    self.handle_pac(base, c2);
                }
            }
            0x14 | 0x15 => {
                if (0x20..=0x2F).contains(&c2) {
                    self.handle_command(c2, at_ms, out);
                }
                if (0x40..=0x7F).contains(&c2) {
                    self.handle_pac(base, c2);
                }
            }
            0x16 => {
                if (0x40..=0x7F).contains(&c2) {
                    self.handle_pac(base, c2);
                }
            }
            0x17 => {
                if (0x21..=0x23).contains(&c2) {
                    self.cursor_column += (c2 - 0x20) as i32;
                    if self.cursor_column > CEA608_COLUMNS as i32 - 1 {
                        self.cursor_column = CEA608_COLUMNS as i32 - 1;
                    }
                }
                if (0x2E..=0x2F).contains(&c2) {
                    self.handle_text_attribute(c2);
                }
                if (0x40..=0x7F).contains(&c2) {
                    self.handle_pac(base, c2);
                }
            }
            _ => {}
        }
    }

    /// Feed one batch of `(control byte, second byte)` pairs received at
    /// `at_ms`. Returns any caption screens released by this batch.
    ///
    /// Parity bits are masked off by the decoder. Pairs whose first byte is a
    /// time-multiplexing marker (0x01..0x0E) suppress output until the next
    /// 0x0F restores the channel. Consecutive duplicate control pairs are
    /// dropped once, as the standard requires.
    pub fn feed(&mut self, pairs: &[(u8, u8)], at_ms: u64) -> Vec<Cea608Cue> {
        let mut out = Vec::new();
        for &(raw_c1, raw_c2) in pairs {
            let c1 = raw_c1 & 0x7F;
            let c2 = raw_c2 & 0x7F;
            if c1 == 0 && c2 == 0 {
                continue;
            }
            if (0x01..=0x0E).contains(&c1) {
                self.channel = 0;
                self.last_c1 = -1;
                self.last_c2 = -1;
                continue;
            }
            if c1 == 0x0F {
                self.channel = self.new_channel;
                self.last_c1 = -1;
                self.last_c2 = -1;
                continue;
            }
            if (0x10..=0x1F).contains(&c1) {
                self.handle_control(c1, c2, at_ms, &mut out);
                continue;
            }
            self.last_c1 = -1;
            self.last_c2 = -1;
            if c1 >= 0x20 && self.channel == self.my_channel {
                self.write_char(cea608_basic(c1), at_ms);
                if c2 >= 0x20 {
                    self.write_char(cea608_basic(c2), at_ms);
                }
            }
        }
        out
    }

    /// Inspect the caption currently visible on screen without mutating state.
    pub fn current_visible(&self, at_ms: u64) -> Option<Cea608Cue> {
        self.emit_visible(at_ms)
    }

    /// Release the caption still on screen (call once at end of stream).
    pub fn flush(&mut self, at_ms: u64) -> Vec<Cea608Cue> {
        let mut out = Vec::new();
        if let Some(cue) = self.emit_visible(at_ms) {
            out.push(cue);
        }
        out
    }
}

/// Decode a stream of CEA-608 caption packets into cues.
///
/// Each element pairs one batch of caption data bytes (two bytes per control
/// or character pair, parity bits stripped by the caller or by the decoder)
/// with its receive time in milliseconds. The decoder is stateful across
/// packets and releases any remaining caption at the final timestamp.
pub fn decode_cea608(packets: &[(Vec<u8>, u64)], channel: u8) -> Vec<Cea608Cue> {
    let mut decoder = Cea608::new(channel);
    let mut out = Vec::new();
    let mut last = 0u64;
    for (data, at_ms) in packets {
        last = *at_ms;
        let mut pairs = Vec::with_capacity(data.len() / 2);
        let mut i = 0usize;
        while i + 1 < data.len() {
            pairs.push((data[i], data[i + 1]));
            i += 2;
        }
        out.extend(decoder.feed(&pairs, *at_ms));
    }
    out.extend(decoder.flush(last.saturating_add(1)));
    out
}

// ---------------------------------------------------------------------------
// CEA-708 digital closed-caption decoder.
// ---------------------------------------------------------------------------

/// The CEA-708 geometry: eight windows of at most fifteen rows by sixty-four
/// columns.
pub const CEA708_MAX_WINDOWS: usize = 8;
const CEA708_WINDOW_ROWS: usize = 15;
const CEA708_WINDOW_COLUMNS: usize = 64;

/// The musical-note symbol that replaces the ASCII delete code in the G0 set.
const CEA708_MUSICAL_NOTE: u16 = 9836;

/// Private-use single-cell marker for the ANSI/CTA-708-E G3 `[CC]` icon (`0xA0`).
const CEA708_CC_ICON: u16 = 0xE000;

/// Decode a CEA-708 2-bit-per-channel colour byte (`oo_rr_gg_bb`) into `0x00RRGGBB`.
fn cea708_color_2bit_to_rgb(byte: u8) -> u32 {
    let r = u32::from((byte >> 4) & 0x03) * 0x55;
    let g = u32::from((byte >> 2) & 0x03) * 0x55;
    let b = u32::from(byte & 0x03) * 0x55;
    (r << 16) | (g << 8) | b
}

/// ANSI/CTA-708-E Table 11 (G2 Extended Control Code Set, `EXT1` + `0x20..=0x7F`).
fn cea708_g2(code: u8) -> u16 {
    match code {
        0x20 => ' ' as u16,
        0x21 => '\u{00A0}' as u16,
        0x25 => '…' as u16,
        0x2A => 'Š' as u16,
        0x2C => 'Œ' as u16,
        0x30 => '█' as u16,
        0x31 => '‘' as u16,
        0x32 => '’' as u16,
        0x33 => '“' as u16,
        0x34 => '”' as u16,
        0x35 => '•' as u16,
        0x39 => '™' as u16,
        0x3A => 'š' as u16,
        0x3C => 'œ' as u16,
        0x3D => '℠' as u16,
        0x3F => 'Ÿ' as u16,
        0x76 => '⅛' as u16,
        0x77 => '⅜' as u16,
        0x78 => '⅝' as u16,
        0x79 => '⅞' as u16,
        0x7A => '│' as u16,
        0x7B => '┐' as u16,
        0x7C => '└' as u16,
        0x7D => '─' as u16,
        0x7E => '┘' as u16,
        0x7F => '┌' as u16,
        _ => ' ' as u16,
    }
}

/// ANSI/CTA-708-E Table 12 (G3 Future Characters and Icons, `EXT1` + `0xA0..=0xFF`).
fn cea708_g3(code: u8) -> u16 {
    if code == 0xA0 {
        CEA708_CC_ICON
    } else {
        ' ' as u16
    }
}

/// Lossless sparse snapshot of one non-empty CEA-708 window cell.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cea708CellSnapshot {
    pub index: u16,
    pub sym: u16,
    pub init: bool,
}

/// Lossless sparse snapshot of one defined CEA-708 window.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cea708WindowSnapshot {
    pub id: u8,
    pub visible: bool,
    pub priority: u8,
    pub row_count: usize,
    pub col_count: usize,
    pub pen_row: usize,
    pub pen_column: usize,
    pub print_dir: u8,
    pub justify: u8,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cells: Vec<Cea708CellSnapshot>,
}

/// Lossless snapshot of a stateful [`Cea708`] decoder for incremental
/// checkpoint persistence without replaying historical packet logs.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cea708Snapshot {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<Cea708WindowSnapshot>,
    pub current_window: i32,
    pub pen_color: u32,
    pub prev_text: String,
    pub prev_start_ms: u64,
    pub started: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cea708PrintDir {
    LeftRight,
    RightLeft,
    TopBottom,
    BottomTop,
}

impl Cea708PrintDir {
    fn to_code(self) -> u8 {
        match self {
            Self::LeftRight => 0,
            Self::RightLeft => 1,
            Self::TopBottom => 2,
            Self::BottomTop => 3,
        }
    }

    fn from_code(code: u8) -> R<Self> {
        match code {
            0 => Ok(Self::LeftRight),
            1 => Ok(Self::RightLeft),
            2 => Ok(Self::TopBottom),
            3 => Ok(Self::BottomTop),
            other => Err(format!(
                "captions_engine: invalid CEA-708 print direction {other}"
            )),
        }
    }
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
    cells: Vec<u16>,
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
            cells: vec![0; CEA708_WINDOW_ROWS * CEA708_WINDOW_COLUMNS],
            init: vec![false; CEA708_WINDOW_ROWS * CEA708_WINDOW_COLUMNS],
        }
    }
    fn clear_text(&mut self) {
        for i in self.cells.iter_mut() {
            *i = 0;
        }
        for i in self.init.iter_mut() {
            *i = false;
        }
        self.pen_row = 0;
        self.pen_column = 0;
    }
    fn cell(&self, row: usize, col: usize) -> usize {
        row * CEA708_WINDOW_COLUMNS + col
    }
    fn clear_row(&mut self, row: usize) {
        for col in 0..CEA708_WINDOW_COLUMNS {
            let at = self.cell(row, col);
            self.cells[at] = 0;
            self.init[at] = false;
        }
    }
}

/// One CEA-708 caption composition released when the visible windows change.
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
/// Feed it CEA-708 packet payloads (service blocks, any leading sequence byte
/// already stripped by the caller). Windows, pens and the G0, G1, G2, G3, C0,
/// C1, C2 and C3 control sets are tracked; the composition of visible windows
/// is released whenever it changes, and [`Cea708::flush`] releases the final
/// composition.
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
            windows: (0..CEA708_MAX_WINDOWS)
                .map(|_| Cea708Window::new())
                .collect(),
            current_window: -1,
            pen_color: 0x00FFFFFF,
            prev_text: String::new(),
            prev_start_ms: 0,
            started: false,
        }
    }

    /// Capture the exact decoder state as a compact, lossless snapshot.
    pub fn snapshot(&self) -> Cea708Snapshot {
        let mut windows = Vec::new();
        for (id, win) in self.windows.iter().enumerate() {
            if !win.defined {
                continue;
            }
            let mut cells = Vec::new();
            for (idx, (&sym, &init)) in win.cells.iter().zip(win.init.iter()).enumerate() {
                if init || sym != 0 {
                    cells.push(Cea708CellSnapshot {
                        index: idx as u16,
                        sym,
                        init,
                    });
                }
            }
            windows.push(Cea708WindowSnapshot {
                id: id as u8,
                visible: win.visible,
                priority: win.priority,
                row_count: win.row_count,
                col_count: win.col_count,
                pen_row: win.pen_row,
                pen_column: win.pen_column,
                print_dir: win.print_dir.to_code(),
                justify: win.justify,
                cells,
            });
        }
        Cea708Snapshot {
            windows,
            current_window: self.current_window,
            pen_color: self.pen_color,
            prev_text: self.prev_text.clone(),
            prev_start_ms: self.prev_start_ms,
            started: self.started,
        }
    }

    /// Restore a stateful CEA-708 decoder from a snapshot captured by [`Cea708::snapshot`].
    pub fn from_snapshot(snap: &Cea708Snapshot) -> R<Self> {
        if snap.current_window < -1 || snap.current_window >= CEA708_MAX_WINDOWS as i32 {
            return Err(format!(
                "captions_engine: invalid CEA-708 current window {}",
                snap.current_window
            ));
        }
        let mut decoder = Self::new();
        decoder.current_window = snap.current_window;
        decoder.pen_color = snap.pen_color;
        decoder.prev_text = snap.prev_text.clone();
        decoder.prev_start_ms = snap.prev_start_ms;
        decoder.started = snap.started;
        let max_cells = CEA708_WINDOW_ROWS * CEA708_WINDOW_COLUMNS;
        for win_snap in &snap.windows {
            let id = usize::from(win_snap.id);
            if id >= CEA708_MAX_WINDOWS {
                return Err(format!("captions_engine: invalid CEA-708 window id {id}"));
            }
            if win_snap.row_count > CEA708_WINDOW_ROWS || win_snap.col_count > CEA708_WINDOW_COLUMNS
            {
                return Err(format!(
                    "captions_engine: invalid CEA-708 window geometry {}x{}",
                    win_snap.row_count, win_snap.col_count
                ));
            }
            let win = &mut decoder.windows[id];
            win.defined = true;
            win.visible = win_snap.visible;
            win.priority = win_snap.priority;
            win.row_count = win_snap.row_count;
            win.col_count = win_snap.col_count;
            win.pen_row = win_snap.pen_row;
            win.pen_column = win_snap.pen_column;
            win.print_dir = Cea708PrintDir::from_code(win_snap.print_dir)?;
            win.justify = win_snap.justify;
            for cell in &win_snap.cells {
                let idx = usize::from(cell.index);
                if idx >= max_cells {
                    return Err(format!("captions_engine: invalid CEA-708 cell index {idx}"));
                }
                win.cells[idx] = cell.sym;
                win.init[idx] = cell.init;
            }
        }
        Ok(decoder)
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
        if win.pen_row >= win.row_count || win.pen_column >= win.col_count {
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
            0x00 | 0x05 => 1,
            0x08 => {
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
                if self.current_window >= 0 {
                    let win = &mut self.windows[self.current_window as usize];
                    win.pen_row = 0;
                    win.pen_column = 0;
                }
                1
            }
            0x0D => {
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
            for col in 0..CEA708_WINDOW_COLUMNS {
                let src = win.cell(row + 1, col);
                let dst = win.cell(row, col);
                win.cells[dst] = win.cells[src];
                win.init[dst] = win.init[src];
            }
        }
        win.clear_row(keep - 1);
    }

    /// Length table for the C1 command set, indexed by `cmd - 0x80`.
    const C1_LENGTHS: [usize; 32] = [
        1, 1, 1, 1, 1, 1, 1, 1, // window select
        2, 2, 2, 2, 2, 2, 1,
        1, // clear, display, hide, toggle, delete, delay, delay cancel, reset
        3, 4, 3, 1, 1, 1, 1,
        5, // special character attributes, pen attributes, window attributes
        7, 7, 7, 7, 7, 7, 7, 7, // define window
    ];

    fn handle_c1(&mut self, data: &[u8]) -> usize {
        let cmd = data[0];
        let idx = (cmd - 0x80) as usize;
        let len = Self::C1_LENGTHS.get(idx).copied().unwrap_or(1);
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
            0x8D | 0x8E => {}
            0x8F => {
                for win in self.windows.iter_mut() {
                    *win = Cea708Window::new();
                }
                self.current_window = -1;
            }
            0x91 => {
                if data.len() >= 4 {
                    self.pen_color = cea708_color_2bit_to_rgb(data[1]);
                }
            }
            0x92 => {
                if data.len() >= 3 && self.current_window >= 0 {
                    let cw = self.current_window as usize;
                    let win = &mut self.windows[cw];
                    win.pen_row = (data[1] as usize).min(win.row_count.saturating_sub(1));
                    win.pen_column = (data[2] as usize).min(win.col_count.saturating_sub(1));
                }
            }
            0x97 => {
                if data.len() >= 5 && self.current_window >= 0 {
                    let cw = self.current_window as usize;
                    let win = &mut self.windows[cw];
                    win.justify = data[3] & 0x03;
                    win.print_dir = match (data[3] >> 4) & 0x03 {
                        1 => Cea708PrintDir::RightLeft,
                        2 => Cea708PrintDir::TopBottom,
                        3 => Cea708PrintDir::BottomTop,
                        _ => Cea708PrintDir::LeftRight,
                    };
                }
            }
            0x98..=0x9F => {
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
        let priority = d[0] & 0x07;
        let visible = (d[0] >> 5) & 0x01 != 0;
        let row_count = ((d[3] & 0x0F) as usize + 1).min(CEA708_WINDOW_ROWS);
        let col_count = ((d[4] & 0x3F) as usize + 1).min(CEA708_WINDOW_COLUMNS);
        let win_style = (d[5] >> 3) & 0x07;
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
            // The centred caption styles justify centre; every other style
            // left-justifies.
            win.justify = if win_style == 3 || win_style == 6 {
                2
            } else {
                0
            };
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
            self.write_symbol(cea708_g2(code));
            1
        } else if code <= 0x9F {
            if code <= 0x87 {
                5
            } else if code <= 0x8F {
                6
            } else {
                let extra = usize::from(data.get(1).copied().unwrap_or(0) & 0x3F);
                (2 + extra).min(data.len())
            }
        } else {
            self.write_symbol(cea708_g3(code));
            1
        }
    }

    fn process_service_block(&mut self, data: &[u8]) {
        let mut i = 0usize;
        while i < data.len() {
            let b = data[i];
            if b == 0x10 {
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
            for row in 0..win.row_count {
                let mut text = String::new();
                for col in 0..win.col_count {
                    let at = win.cell(row, col);
                    if !win.init[at] {
                        continue;
                    }
                    let sym = win.cells[at];
                    if sym == 0 {
                        continue;
                    }
                    if sym == CEA708_CC_ICON {
                        text.push_str("[CC]");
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
                    lines.push(trimmed);
                }
            }
        }
        lines.join("\n")
    }

    fn commit(&mut self, now_ms: u64, service: u8, out: &mut Vec<Cea708Cue>) {
        let current = self.render_visible();
        if current == self.prev_text {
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
        self.prev_text = current;
        self.prev_start_ms = now_ms;
        self.started = true;
    }

    /// Feed one CEA-708 packet payload (service blocks, any leading sequence
    /// byte already stripped) received at `at_ms` on service `service`.
    ///
    /// Returns any caption composition released by this packet.
    pub fn feed(&mut self, data: &[u8], at_ms: u64, service: u8) -> Vec<Cea708Cue> {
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
                break;
            }
            let Some(end) = pos.checked_add(len).filter(|end| *end <= data.len()) else {
                break;
            };
            if len != 0 && svc == service {
                self.process_service_block(&data[pos..end]);
            }
            pos = end;
        }
        self.commit(at_ms, service, &mut out);
        out
    }

    /// Inspect the caption composition currently visible on screen without mutating state.
    pub fn current_visible(&self, at_ms: u64, service: u8) -> Option<Cea708Cue> {
        if self.started && !self.prev_text.is_empty() {
            Some(Cea708Cue {
                start_ms: self.prev_start_ms,
                end_ms: at_ms.max(self.prev_start_ms.saturating_add(1)),
                service,
                text: self.prev_text.clone(),
                color: self.pen_color,
            })
        } else {
            None
        }
    }

    /// Release the composition still on screen (call once at end of stream).
    pub fn flush(&mut self, at_ms: u64, service: u8) -> Vec<Cea708Cue> {
        let mut out = Vec::new();
        if self.started && !self.prev_text.is_empty() {
            out.push(Cea708Cue {
                start_ms: self.prev_start_ms,
                end_ms: at_ms.max(self.prev_start_ms + 1),
                service,
                text: self.prev_text.clone(),
                color: self.pen_color,
            });
        }
        out
    }
}

/// Decode a stream of CEA-708 packet payloads into caption cues.
///
/// Each element pairs one packet payload (service blocks, any leading sequence
/// byte stripped) with its receive time and the service number it carries. The
/// decoder is stateful across packets and releases the final composition at
/// the last timestamp.
pub fn decode_cea708(packets: &[(Vec<u8>, u64, u8)]) -> Vec<Cea708Cue> {
    let mut decoders: std::collections::BTreeMap<u8, (Cea708, u64)> =
        std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for (data, at_ms, service) in packets {
        let entry = decoders
            .entry(*service)
            .or_insert_with(|| (Cea708::new(), *at_ms));
        entry.1 = entry.1.max(*at_ms);
        out.extend(entry.0.feed(data, *at_ms, *service));
    }
    for (service, (mut decoder, last)) in decoders {
        out.extend(decoder.flush(last.saturating_add(1), service));
    }
    out.sort_by_key(|cue| cue.start_ms);
    out
}

// ---------------------------------------------------------------------------
// Overlap resolution.
// ---------------------------------------------------------------------------

/// How overlapping cues are resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapPolicy {
    /// Trim the earlier cue's end to the later cue's start.
    Trim,
    /// Merge every overlapping run into one cue spanning the union, with the
    /// texts joined by a newline in start order.
    Merge,
    /// The later cue takes the screen: any earlier cue it overlaps is dropped.
    Drop,
}

/// One overlapping cue pair, by index into the input slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overlap {
    pub earlier: usize,
    pub later: usize,
}

/// Report every pair of cues whose display intervals overlap.
///
/// The pairs are reported in input-index order regardless of the input's
/// ordering; `earlier` is the cue that starts first.
pub fn find_overlaps(cues: &[Cue]) -> Vec<Overlap> {
    let mut order: Vec<usize> = (0..cues.len()).collect();
    order.sort_by(|&a, &b| cues[a].start_ms.cmp(&cues[b].start_ms).then(a.cmp(&b)));
    let mut out = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    for &idx in &order {
        active.retain(|&j| cues[j].end_ms > cues[idx].start_ms);
        for &j in &active {
            out.push(Overlap {
                earlier: j,
                later: idx,
            });
        }
        active.push(idx);
    }
    out.sort_by(|a, b| a.earlier.cmp(&b.earlier).then(a.later.cmp(&b.later)));
    out
}

/// Resolve overlapping cues under `policy`.
///
/// The cues are processed in start-time order (ties keep input order) and the
/// result carries no overlapping pair. Cue text, identifiers, settings, style
/// and actor fields are preserved; [`OverlapPolicy::Merge`] joins the texts of
/// the cues it merges.
pub fn resolve_overlaps(cues: &[Cue], policy: OverlapPolicy) -> Vec<Cue> {
    let mut sorted: Vec<Cue> = cues.to_vec();
    sorted.sort_by(|a, b| a.start_ms.cmp(&b.start_ms));
    match policy {
        OverlapPolicy::Trim => {
            let mut out: Vec<Cue> = Vec::with_capacity(sorted.len());
            for cue in sorted {
                if let Some(last) = out.last_mut() {
                    if last.end_ms > cue.start_ms {
                        last.end_ms = cue.start_ms.max(last.start_ms);
                    }
                }
                out.push(cue);
            }
            out
        }
        OverlapPolicy::Merge => {
            let mut out: Vec<Cue> = Vec::with_capacity(sorted.len());
            for cue in sorted {
                if let Some(last) = out.last_mut() {
                    if last.end_ms > cue.start_ms {
                        last.end_ms = last.end_ms.max(cue.end_ms);
                        last.text.push('\n');
                        last.text.push_str(&cue.text);
                        continue;
                    }
                }
                out.push(cue);
            }
            out
        }
        OverlapPolicy::Drop => {
            let mut keep = vec![true; sorted.len()];
            for i in 0..sorted.len() {
                if !keep[i] {
                    continue;
                }
                for j in (i + 1)..sorted.len() {
                    if !keep[j] {
                        continue;
                    }
                    if sorted[j].start_ms < sorted[i].end_ms {
                        keep[i] = false;
                        break;
                    }
                }
            }
            sorted
                .into_iter()
                .enumerate()
                .filter(|(i, _)| keep[*i])
                .map(|(_, cue)| cue)
                .collect()
        }
    }
}

// ---------------------------------------------------------------------------
// Safe-area layout.
// ---------------------------------------------------------------------------

/// An axis-aligned rectangle in frame pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The caller-supplied geometry and typography of a caption layout pass.
///
/// Every number the layout calculator uses comes from this value: the frame
/// size, the safe-area margins, the font size, the average glyph width as a
/// fraction of the font size, the line height as a multiple of the font size
/// and the characters-per-second budget. A `max_cps` of zero means unlimited.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutSettings {
    pub frame_width: u32,
    pub frame_height: u32,
    pub margin_x: u32,
    pub margin_y: u32,
    pub font_size: u32,
    pub char_width_ratio: f32,
    pub line_spacing: f32,
    pub max_cps: f32,
}

impl LayoutSettings {
    /// Build a settings value, validating that the geometry and the typography
    /// are usable.
    pub fn new(
        frame_width: u32,
        frame_height: u32,
        margin_x: u32,
        margin_y: u32,
        font_size: u32,
        char_width_ratio: f32,
        line_spacing: f32,
        max_cps: f32,
    ) -> R<LayoutSettings> {
        if font_size == 0 {
            return Err("captions_engine: layout font size must be non-zero".to_string());
        }
        if !(char_width_ratio > 0.0) {
            return Err(
                "captions_engine: layout character width ratio must be positive".to_string(),
            );
        }
        if !(line_spacing > 0.0) {
            return Err("captions_engine: layout line spacing must be positive".to_string());
        }
        if !(max_cps >= 0.0) {
            return Err(
                "captions_engine: layout characters-per-second budget must not be negative"
                    .to_string(),
            );
        }
        if margin_x.saturating_mul(2) >= frame_width || margin_y.saturating_mul(2) >= frame_height {
            return Err(
                "captions_engine: layout margins must leave a positive safe area".to_string(),
            );
        }
        Ok(LayoutSettings {
            frame_width,
            frame_height,
            margin_x,
            margin_y,
            font_size,
            char_width_ratio,
            line_spacing,
            max_cps,
        })
    }

    /// The safe area: the frame inset by the margins on every side.
    pub fn safe_area(&self) -> Rect {
        Rect {
            x: self.margin_x,
            y: self.margin_y,
            width: self.frame_width - self.margin_x * 2,
            height: self.frame_height - self.margin_y * 2,
        }
    }

    /// The average glyph width in pixels.
    pub fn char_width_px(&self) -> f32 {
        self.font_size as f32 * self.char_width_ratio
    }

    /// The line height in pixels.
    pub fn line_height_px(&self) -> f32 {
        self.font_size as f32 * self.line_spacing
    }

    /// How many characters fit on one line of the safe area.
    ///
    /// The safe-area width divided by the glyph width, rounded down; a line
    /// never holds fewer than one character.
    pub fn max_chars_per_line(&self) -> usize {
        let safe = self.safe_area();
        let width = safe.width as f32 / self.char_width_px();
        if width <= 0.0 {
            1
        } else {
            (width as usize).max(1)
        }
    }
}

/// The computed layout of one cue.
#[derive(Clone, Debug, PartialEq)]
pub struct CueLayout {
    /// The cue's index in the input slice.
    pub index: usize,
    /// The wrapped lines of the cue text.
    pub lines: Vec<String>,
    pub line_height_px: f32,
    /// The width of the widest line in pixels.
    pub block_width_px: f32,
    /// The height of the whole block in pixels.
    pub block_height_px: f32,
    /// The y coordinate of the block's first line when the block is anchored
    /// to the bottom of the safe area.
    pub top_y_px: f32,
    /// Non-whitespace characters per second of the cue; infinite for a
    /// zero-duration cue.
    pub cps: f32,
    /// True when the block fits inside the safe area.
    pub fits_safe_area: bool,
    /// True when the cue is within the characters-per-second budget (always
    /// true when the budget is zero).
    pub cps_within_limit: bool,
}

/// Byte index of the boundary after `count` characters of `text`.
fn char_boundary(text: &str, count: usize) -> usize {
    match text.char_indices().nth(count) {
        Some((i, _)) => i,
        None => text.len(),
    }
}

/// Wrap `text` into lines of at most `max_chars` characters.
///
/// Explicit newlines are preserved. Words are packed greedily; a word longer
/// than a line is split across lines at character boundaries. Whitespace-only
/// paragraphs become empty lines.
pub fn wrap_lines(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let mut out: Vec<String> = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        let mut line_len = 0usize;
        for word in paragraph.split(' ').filter(|w| !w.is_empty()) {
            let word_len = word.chars().count();
            if line_len == 0 {
                if word_len <= max_chars {
                    line.push_str(word);
                    line_len = word_len;
                } else {
                    let mut rest = word;
                    while rest.chars().count() > max_chars {
                        let cut = char_boundary(rest, max_chars);
                        out.push(rest[..cut].to_string());
                        rest = &rest[cut..];
                    }
                    line = rest.to_string();
                    line_len = line.chars().count();
                }
            } else if line_len + 1 + word_len <= max_chars {
                line.push(' ');
                line.push_str(word);
                line_len += 1 + word_len;
            } else if word_len <= max_chars {
                out.push(std::mem::take(&mut line));
                line.push_str(word);
                line_len = word_len;
            } else {
                out.push(std::mem::take(&mut line));
                let mut rest = word;
                while rest.chars().count() > max_chars {
                    let cut = char_boundary(rest, max_chars);
                    out.push(rest[..cut].to_string());
                    rest = &rest[cut..];
                }
                line = rest.to_string();
                line_len = line.chars().count();
            }
        }
        out.push(line);
    }
    out
}

/// Compute the safe-area layout of every cue.
///
/// Each cue's text is measured after [`strip_ass_markup`], wrapped to the
/// safe-area width and checked against the safe area and the characters-per-
/// second budget. The number of cues is unbounded.
pub fn layout_cues(cues: &[Cue], settings: &LayoutSettings) -> Vec<CueLayout> {
    let safe = settings.safe_area();
    let max_chars = settings.max_chars_per_line();
    let line_height = settings.line_height_px();
    let char_width = settings.char_width_px();
    cues.iter()
        .enumerate()
        .map(|(index, cue)| {
            let plain = cue.plain_text();
            let lines = wrap_lines(&plain, max_chars);
            let widest = lines
                .iter()
                .map(|line| line.chars().count())
                .max()
                .unwrap_or(0);
            let block_width = widest as f32 * char_width;
            let block_height = lines.len() as f32 * line_height;
            let chars = plain.chars().filter(|c| !c.is_whitespace()).count() as f32;
            let duration = cue.duration_ms();
            let cps = if duration == 0 {
                f32::INFINITY
            } else {
                chars * 1000.0 / duration as f32
            };
            CueLayout {
                index,
                lines,
                line_height_px: line_height,
                block_width_px: block_width,
                block_height_px: block_height,
                top_y_px: safe.y as f32 + safe.height as f32 - block_height,
                cps,
                fits_safe_area: block_width <= safe.width as f32
                    && block_height <= safe.height as f32,
                cps_within_limit: settings.max_cps == 0.0 || cps <= settings.max_cps,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_rate_snap_moves_a_timing_onto_the_frame_grid() {
        // The frames of 25 fps begin every 40 ms.
        assert_eq!(snap_ms(0, FrameRate::RATE_25), 0);
        assert_eq!(snap_ms(1_000, FrameRate::RATE_25), 1_000);
        assert_eq!(snap_ms(1_017, FrameRate::RATE_25), 1_000);
        assert_eq!(snap_ms(1_021, FrameRate::RATE_25), 1_040);
        // A timestamp exactly between two frames goes to the later of them.
        assert_eq!(snap_ms(1_020, FrameRate::RATE_25), 1_040);
        // The frames of 29.97 fps begin every 1001/30 ms.
        let snapped = snap_ms(1_000, FrameRate::RATE_2997);
        assert_eq!(snapped, 1_001);
        assert_eq!(snap_ms(snapped, FrameRate::RATE_2997), snapped);
        // A whole track snaps endpoint-wise and keeps its text and order.
        let cues = vec![Cue::new(1_017, 2_021, "a"), Cue::new(3_000, 4_000, "b")];
        let snapped = snap_track(&cues, FrameRate::RATE_25);
        assert_eq!(snapped[0].start_ms, 1_000);
        assert_eq!(snapped[0].end_ms, 2_040);
        assert_eq!(snapped[1].start_ms, 3_000);
        assert_eq!(snapped[1].end_ms, 4_000);
        assert_eq!(snapped[0].text, "a");
        assert_eq!(snapped[1].text, "b");
    }

    #[test]
    fn cea608_and_cea708_snapshots_preserve_mid_cue_state_losslessly() {
        // 1. CEA-608 pop-on cue split across a snapshot/restore boundary.
        let mut orig608 = Cea608::new(1);
        assert!(orig608
            .feed(&[(0x14, 0x20), (0x4C, 0x49)], 1_000)
            .is_empty());
        let snap608 = orig608.snapshot();
        let json608 = serde_json::to_vec(&snap608).expect("serialize Cea608Snapshot");
        let parsed608: Cea608Snapshot =
            serde_json::from_slice(&json608).expect("deserialize Cea608Snapshot");
        let mut restored608 =
            Cea608::from_snapshot(&parsed608).expect("restore Cea608 from snapshot");

        let tail608 = [(0x56, 0x45), (0x14, 0x2F)];
        let _ = orig608.feed(&tail608, 1_030);
        let _ = restored608.feed(&tail608, 1_030);
        assert_eq!(
            orig608.current_visible(1_100),
            restored608.current_visible(1_100)
        );
        let orig_flushed = orig608.flush(1_500);
        let restored_flushed = restored608.flush(1_500);
        assert_eq!(orig_flushed, restored_flushed);
        assert_eq!(restored_flushed.len(), 1);
        assert_eq!(restored_flushed[0].rows, vec!["LIVE".to_string()]);

        // 2. CEA-708 service-block cue split across a snapshot/restore boundary.
        // First packet defines window 0 (hidden) and writes "O".
        let part1_body = [0x98u8, 0x00, 0x00, 0x00, 0x01, 0x13, 0x00, 0x80, 0x4F];
        let mut part1 = vec![(1u8 << 5) | part1_body.len() as u8];
        part1.extend_from_slice(&part1_body);
        // Second packet writes "K" and displays window 0 (DSW 0x89 0x01).
        let part2_body = [0x4Bu8, 0x89, 0x01];
        let mut part2 = vec![(1u8 << 5) | part2_body.len() as u8];
        part2.extend_from_slice(&part2_body);

        let mut orig708 = Cea708::new();
        let _ = orig708.feed(&part1, 2_000, 1);
        let snap708 = orig708.snapshot();
        let json708 = serde_json::to_vec(&snap708).expect("serialize Cea708Snapshot");
        let parsed708: Cea708Snapshot =
            serde_json::from_slice(&json708).expect("deserialize Cea708Snapshot");
        let mut restored708 =
            Cea708::from_snapshot(&parsed708).expect("restore Cea708 from snapshot");

        let _ = orig708.feed(&part2, 2_050, 1);
        let _ = restored708.feed(&part2, 2_050, 1);
        assert_eq!(
            orig708.current_visible(2_100, 1),
            restored708.current_visible(2_100, 1)
        );
        let orig708_flushed = orig708.flush(2_500, 1);
        let restored708_flushed = restored708.flush(2_500, 1);
        assert_eq!(orig708_flushed, restored708_flushed);
        assert_eq!(restored708_flushed.len(), 1);
        assert_eq!(restored708_flushed[0].text, "OK");
    }
}
