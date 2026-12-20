//! # Captions engine
//!
//! Pure-Rust subtitles and captions engine for the Premiere track workflow:
//!
//! * Bidirectional parsers and serializers for SRT, WebVTT and ASS/SSA
//!   (SubStation Alpha and Advanced SubStation Alpha) over a shared cue model,
//!   so any format converts to any other without loss of timing or text.
//! * A byte-pair decoder for CEA-608 analog closed captions covering pop-on,
//!   paint-on, roll-up and text modes, preamble address codes, special
//!   characters and channel multiplexing.
//! * A service-block decoder for CEA-708 digital closed captions covering
//!   window definition, selection, visibility, pen placement and the C0, C1,
//!   C2 and C3 control sets.
//! * Timing operations: whole-track shift and frame-rate conform across the
//!   23.976, 25 and 29.97 fps standards using exact rational arithmetic.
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

/// Strip a byte-order mark and normalise every newline flavour to `\n`.
fn normalize_newlines(input: &str) -> String {
    let text = input.strip_prefix('\u{feff}').unwrap_or(input);
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Greatest common divisor of two non-zero values.
fn gcd(mut a: u64, mut b: u64) -> u64 {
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
    pub const RATE_23976: FrameRate = FrameRate { numerator: 24000, denominator: 1001 };
    /// The 24 fps standard.
    pub const RATE_24: FrameRate = FrameRate { numerator: 24, denominator: 1 };
    /// The 25 fps standard.
    pub const RATE_25: FrameRate = FrameRate { numerator: 25, denominator: 1 };
    /// The 29.97 fps standard (30000/1001 frames per second).
    pub const RATE_2997: FrameRate = FrameRate { numerator: 30000, denominator: 1001 };
    /// The 30 fps standard.
    pub const RATE_30: FrameRate = FrameRate { numerator: 30, denominator: 1 };

    /// Build a rate from an exact numerator/denominator pair.
    pub fn new(numerator: u32, denominator: u32) -> R<FrameRate> {
        if numerator == 0 {
            return Err("captions_engine: frame rate numerator must be non-zero".to_string());
        }
        if denominator == 0 {
            return Err("captions_engine: frame rate denominator must be non-zero".to_string());
        }
        Ok(FrameRate { numerator, denominator })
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
        let scaled =
            ((self.numerator as u64) * 1000 * 2 + self.denominator as u64) / (self.denominator as u64 * 2);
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
            let scale = 10u64.checked_pow(frac_digits as u32)?;
            let whole: u64 = label[..dot].parse().ok()?;
            let frac: u64 = label[dot + 1..].parse().ok()?;
            let n = whole.checked_mul(scale)?.checked_add(frac)?;
            let g = gcd(n, scale);
            return FrameRate::new((n / g) as u32, (scale / g) as u32).ok();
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
    let frame_ms = rate.seconds_per_frame() * 1000.0;
    if frame_ms <= 0.0 {
        return ms;
    }
    let frames = (ms as f64 / frame_ms).round();
    let snapped = (frames * frame_ms).round();
    if snapped < 0.0 {
        0
    } else if snapped > u64::MAX as f64 {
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
    let third = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let seconds_part = third;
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
    if second.is_empty() || !second.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mins: u64 = second.parse().ok()?;
    if first.is_empty() || !first.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let hours: u64 = first.parse().ok()?;
    Some(milli + (hours * 3600 + mins * 60 + secs) * 1000)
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
    let mut ms = (hours * 3600 + mins * 60 + secs) * 1000;
    if !centis.is_empty() {
        let mut value: u64 = centis.parse().ok()?;
        for _ in centis.len()..2 {
            value *= 10;
        }
        ms += value * 10;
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
                block_no,
                end_field
            )
        })?;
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

/// Parse a WebVTT document into cues.
///
/// The document must open with a `WEBVTT` header line; header metadata and
/// `NOTE` and `STYLE` blocks are skipped. Cue blocks carry an optional cue
/// identifier (every line before the timing line), a timing line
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
        let first_trimmed = block[0].trim_start();
        if first_trimmed.starts_with("NOTE") || first_trimmed.starts_with("STYLE") {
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
                block_no,
                end_field
            )
        })?;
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
/// round trip. A record outside any section is an error.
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
            doc.header_sections
                .push(AssHeaderSection { name, entries: Vec::new() });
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
            doc.styles.push(split_record_fields(&value, doc.style_format.len()));
        } else if in_events && key.eq_ignore_ascii_case("Format") {
            doc.event_format = split_csv_fields(&value);
        } else if in_events && is_event_record_kind(&key) {
            doc.events.push(AssEvent {
                kind: key.clone(),
                format: doc.event_format.clone(),
                fields: split_record_fields(&value, doc.event_format.len()),
            });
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
        self.events.iter().filter_map(|event| event.to_cue()).collect()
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
                    cue.text.clone(),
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
        out.push_str(&format!("{}: {}\n", event.kind, event.fields.join(", ")));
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
    chars: Vec<u8>,
    colors: Vec<u8>,
    row_used: Vec<bool>,
    empty: bool,
}

impl Cea608Screen {
    fn new() -> Self {
        Self {
            chars: vec![b' '; CEA608_ROWS * CEA608_COLUMNS],
            colors: vec![0; CEA608_ROWS * CEA608_COLUMNS],
            row_used: vec![false; CEA608_ROWS],
            empty: true,
        }
    }
    fn clear(&mut self) {
        for i in self.chars.iter_mut() {
            *i = b' ';
        }
        for i in self.colors.iter_mut() {
            *i = 0;
        }
        for r in self.row_used.iter_mut() {
            *r = false;
        }
        self.empty = true;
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

    /// Pop-on writes the non-visible buffer; every other mode writes the
    /// visible one directly.
    fn writing_index(&self) -> usize {
        match self.mode {
            Cea608Mode::PopOn => 1 - self.visible,
            _ => self.visible,
        }
    }

    fn write_char(&mut self, c: u8, at_ms: u64) {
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
        screen.chars[at] = b' ';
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
            screen.chars[at] = b' ';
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
                screen.colors[j * CEA608_COLUMNS + col] = screen.colors[from * CEA608_COLUMNS + col];
            }
            screen.row_used[j] = screen.row_used[from];
        }
        let clear_top = (1 + self.cursor_row - keep as i32).max(0) as usize;
        for j in 0..clear_top.min(CEA608_ROWS) {
            for col in 0..CEA608_COLUMNS {
                let at = j * CEA608_COLUMNS + col;
                screen.chars[at] = b' ';
                screen.colors[at] = 0;
            }
            screen.row_used[j] = false;
        }
        for col in 0..CEA608_COLUMNS {
            let at = lastrow * CEA608_COLUMNS + col;
            screen.chars[at] = b' ';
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
                        screen.chars[at] = b' ';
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
        let c = if c1 == 0x12 { c2 + 0x70 } else { c2 + 0x90 };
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
        } else if (0x18..=0x1E).contains(&c1) {
            self.new_channel = 2;
        }
        self.channel = self.new_channel;
        if self.channel != self.my_channel {
            return;
        }
        let mut base = if c1 >= 0x18 { c1 - 8 } else { c1 };
        if base == 0x15 {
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
                    self.write_char(c2 + 0x50, at_ms);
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
            0x14 => {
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
                self.channel = 3;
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
                self.write_char(c1, at_ms);
                if c2 >= 0x20 {
                    self.write_char(c2, at_ms);
                }
            }
        }
        out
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
            windows: (0..CEA708_MAX_WINDOWS).map(|_| Cea708Window::new()).collect(),
            current_window: -1,
            pen_color: 0x00FFFFFF,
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
        2, 2, 2, 2, 2, 2, 1, 1, // clear, display, hide, toggle, delete, delay, delay cancel, reset
        3, 4, 3, 1, 1, 1, 1, 5, // special character attributes, pen attributes, window attributes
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
                    self.pen_color =
                        ((data[1] as u32) << 16) | ((data[2] as u32) << 8) | data[3] as u32;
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
            if code <= 0x87 {
                5
            } else if code <= 0x8F {
                6
            } else {
                1
            }
        } else {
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
            let end = (pos + len).min(data.len());
            if len != 0 && svc > 0 {
                self.process_service_block(&data[pos..end]);
            }
            pos = end;
        }
        self.commit(at_ms, service, &mut out);
        out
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
    let mut decoder = Cea708::new();
    let mut out = Vec::new();
    let mut last = 0u64;
    for (data, at_ms, service) in packets {
        last = *at_ms;
        out.extend(decoder.feed(data, *at_ms, *service));
    }
    out.extend(decoder.flush(
        last.saturating_add(1),
        packets.last().map(|p| p.2).unwrap_or(1),
    ));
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
            return Err("captions_engine: layout character width ratio must be positive".to_string());
        }
        if !(line_spacing > 0.0) {
            return Err("captions_engine: layout line spacing must be positive".to_string());
        }
        if !(max_cps >= 0.0) {
            return Err("captions_engine: layout characters-per-second budget must not be negative".to_string());
        }
        if margin_x.saturating_mul(2) >= frame_width || margin_y.saturating_mul(2) >= frame_height {
            return Err("captions_engine: layout margins must leave a positive safe area".to_string());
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
            let widest = lines.iter().map(|line| line.chars().count()).max().unwrap_or(0);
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
                fits_safe_area: block_width <= safe.width as f32 && block_height <= safe.height as f32,
                cps_within_limit: settings.max_cps == 0.0 || cps <= settings.max_cps,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    // ---------------------------------------------------------------------------
    // SRT.
    // ---------------------------------------------------------------------------

    #[test]
    fn srt_round_trip_preserves_every_cue() {
        let srt = "1\n00:00:01,000 --> 00:00:04,000\nHello <i>world</i>\nSecond line\n\n\
                   2\n00:00:05,000 --> 00:00:06,500\nBye\n\n";
        let cues = parse_srt(srt).expect("sample SRT parses");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_ms, 1_000);
        assert_eq!(cues[0].end_ms, 4_000);
        assert_eq!(cues[0].text, "Hello <i>world</i>\nSecond line");
        assert_eq!(cues[1].start_ms, 5_000);
        assert_eq!(cues[1].end_ms, 6_500);
        assert_eq!(cues[1].text, "Bye");
        let written = write_srt(&cues);
        assert_eq!(written, srt, "canonical SRT output matches the sample");
        let reparsed = parse_srt(&written).expect("written SRT parses");
        assert_eq!(reparsed, cues, "SRT round trip is lossless");
    }

    #[test]
    fn srt_accepts_missing_index_lines_and_bom_and_crlf() {
        let srt = "\u{feff}00:00:01,000 --> 00:00:02,000\r\nNo index\r\n\r\n\
                   00:00:03,000 --> 00:00:04,000\r\nStill none\r\n\r\n";
        let cues = parse_srt(srt).expect("index-free SRT parses");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "No index");
        assert_eq!(cues[1].start_ms, 3_000);
    }

    #[test]
    fn srt_empty_document_yields_no_cues() {
        assert!(parse_srt("").expect("empty SRT parses").is_empty());
        assert!(parse_srt("\n\n  \n").expect("blank SRT parses").is_empty());
    }

    #[test]
    fn srt_rejects_malformed_timing_lines() {
        let err = parse_srt("1\nfoo --> bar\nx\n").expect_err("bad timecode fails");
        assert!(err.contains("bad start timecode"), "error names the fault: {}", err);
        let err = parse_srt("1\nno arrow here\n").expect_err("missing arrow fails");
        assert!(err.contains("missing '-->'"), "error names the fault: {}", err);
    }

    // ---------------------------------------------------------------------------
    // WebVTT.
    // ---------------------------------------------------------------------------

    #[test]
    fn vtt_round_trip_preserves_identifiers_and_settings() {
        let vtt = "WEBVTT\n\nNOTE\na note block\n\n\
                   intro\n00:00:01.000 --> 00:00:04.000 line:0 position:50%\nHello\n\n\
                   00:00:05.000 --> 00:00:06.500\nBye\n\n";
        let cues = parse_vtt(vtt).expect("sample VTT parses");
        assert_eq!(cues.len(), 2, "the NOTE block is not a cue");
        assert_eq!(cues[0].identifier.as_deref(), Some("intro"));
        assert_eq!(cues[0].settings, vec!["line:0".to_string(), "position:50%".to_string()]);
        assert_eq!(cues[0].start_ms, 1_000);
        assert_eq!(cues[0].end_ms, 4_000);
        assert_eq!(cues[0].text, "Hello");
        let written = write_vtt(&cues);
        assert!(written.starts_with("WEBVTT\n\n"), "output carries the header");
        let reparsed = parse_vtt(&written).expect("written VTT parses");
        assert_eq!(reparsed, cues, "VTT round trip is lossless");
    }

    #[test]
    fn vtt_requires_the_header_line() {
        let err = parse_vtt("00:00:01.000 --> 00:00:02.000\nx\n")
            .expect_err("header-less document fails");
        assert!(err.contains("WEBVTT"), "error names the fault: {}", err);
        let err = parse_vtt("WEBVTT\n\njust text\n").expect_err("cue without timing fails");
        assert!(err.contains("missing '-->'"), "error names the fault: {}", err);
    }

    // ---------------------------------------------------------------------------
    // ASS/SSA.
    // ---------------------------------------------------------------------------

    fn sample_ass() -> String {
        "[Script Info]\n\
         Title: Test\n\
         ScriptType: v4.00+\n\
         \n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,20,1\n\
         \n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
         Dialogue: 0,0:00:01.00,0:00:04.00,Default,,0,0,0,,Hello {\\i1}world{\\i0}\n\
         Comment: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,a note\n"
            .to_string()
    }

    #[test]
    fn ass_round_trip_is_structurally_lossless() {
        let doc = parse_ass(&sample_ass()).expect("sample ASS parses");
        assert_eq!(doc.header_sections.len(), 3);
        assert_eq!(doc.header_sections[0].name, "Script Info");
        assert_eq!(doc.header_sections[0].get("Title"), Some("Test"));
        assert_eq!(doc.styles.len(), 1);
        assert_eq!(doc.events.len(), 2);
        let written = doc.write();
        let reparsed = parse_ass(&written).expect("written ASS parses");
        assert_eq!(reparsed, doc, "ASS round trip is structurally lossless");
    }

    #[test]
    fn ass_dialogue_records_convert_to_cues() {
        let doc = parse_ass(&sample_ass()).expect("sample ASS parses");
        let cues = doc.to_cues();
        assert_eq!(cues.len(), 1, "the Comment record is not a cue");
        assert_eq!(cues[0].start_ms, 1_000);
        assert_eq!(cues[0].end_ms, 4_000);
        assert_eq!(cues[0].text, "Hello {\\i1}world{\\i0}");
        assert_eq!(cues[0].style.as_deref(), Some("Default"));
        assert_eq!(cues[0].plain_text(), "Hello world");
    }

    #[test]
    fn ass_from_cues_round_trips_through_the_serialiser() {
        let cues = vec![
            Cue::new(1_000, 4_000, "Hello world"),
            Cue::new(5_000, 6_500, "Bye"),
        ];
        let doc = AssDocument::from_cues(&cues, "Default");
        let written = doc.write();
        let reparsed = parse_ass(&written).expect("generated ASS parses");
        let back = reparsed.to_cues();
        assert_eq!(back.len(), cues.len());
        for (original, restored) in cues.iter().zip(back.iter()) {
            assert_eq!(restored.start_ms, original.start_ms);
            assert_eq!(restored.end_ms, original.end_ms);
            assert_eq!(restored.text, original.text);
            assert_eq!(restored.style.as_deref(), Some("Default"));
        }
    }

    #[test]
    fn ass_timecodes_use_centiseconds() {
        assert_eq!(format_ass_time(1_000), "0:00:01.00");
        assert_eq!(format_ass_time(3_723_450), "1:02:03.45");
        assert_eq!(parse_ass_time("0:00:01.00"), Some(1_000));
        assert_eq!(parse_ass_time("1:02:03.45"), Some(3_723_450));
        assert_eq!(parse_ass_time("0:00:01"), Some(1_000));
        assert_eq!(parse_ass_time("garbage"), None);
    }

    #[test]
    fn strip_ass_markup_removes_overrides_and_unescapes() {
        assert_eq!(strip_ass_markup("Hello {\\i1}world{\\i0}"), "Hello world");
        assert_eq!(strip_ass_markup("line one\\Nline two"), "line one\nline two");
        assert_eq!(strip_ass_markup("a\\hb"), "a b");
        assert_eq!(strip_ass_markup("{\\an8}centred"), "centred");
        assert_eq!(strip_ass_markup("plain text"), "plain text");
    }

    // ---------------------------------------------------------------------------
    // Cross-format conversion.
    // ---------------------------------------------------------------------------

    #[test]
    fn every_format_converts_to_every_other() {
        let srt = "1\n00:00:01,000 --> 00:00:04,000\nFirst cue\n\n\
                   2\n00:00:05,000 --> 00:00:06,000\nSecond cue\n\n";
        let from_srt = parse_srt(srt).expect("SRT parses");
        let vtt = write_vtt(&from_srt);
        let via_vtt = parse_vtt(&vtt).expect("VTT parses");
        assert_eq!(via_vtt, from_srt, "SRT survives conversion through VTT");
        let ass_doc = AssDocument::from_cues(&from_srt, "Default");
        let ass = ass_doc.write();
        let via_ass = parse_ass(&ass).expect("ASS parses").to_cues();
        assert_eq!(via_ass.len(), from_srt.len());
        for (original, restored) in from_srt.iter().zip(via_ass.iter()) {
            assert_eq!(restored.start_ms, original.start_ms);
            assert_eq!(restored.end_ms, original.end_ms);
            assert_eq!(restored.text, original.text);
        }
        let back_to_srt = write_srt(&via_vtt);
        assert_eq!(parse_srt(&back_to_srt).expect("VTT back to SRT parses"), from_srt);
    }

    // ---------------------------------------------------------------------------
    // CEA-608.
    // ---------------------------------------------------------------------------

    #[test]
    fn cea608_pop_on_decodes_a_caption() {
        let mut decoder = Cea608::new(1);
        // Preamble address code: row 14, no indent, white.
        let pac = decoder.feed(&[(0x14, 0x40)], 1_000);
        assert!(pac.is_empty(), "a preamble releases nothing on its own");
        decoder.feed(&[(0x48, 0x45)], 1_010); // "HE"
        decoder.feed(&[(0x4C, 0x4C)], 1_020); // "LL"
        decoder.feed(&[(0x4F, 0x20)], 1_030); // "O "
        let flip = decoder.feed(&[(0x14, 0x2F)], 1_040);
        assert!(flip.is_empty(), "the first flip shows an empty screen");
        let cues = decoder.flush(1_050);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].rows, vec!["HELLO".to_string()]);
        assert_eq!(cues[0].start_ms, 1_040, "a pop-on caption starts when it is flipped on screen");
        assert_eq!(cues[0].end_ms, 1_050);
        assert_eq!(cues[0].channel, 1);
    }

    #[test]
    fn cea608_roll_up_emits_when_the_window_is_full() {
        let mut decoder = Cea608::new(1);
        decoder.feed(&[(0x14, 0x25)], 1_000); // roll-up, two rows
        decoder.feed(&[(0x14, 0x40)], 1_010); // preamble: row 14
        decoder.feed(&[(0x41, 0x41)], 1_020); // "AA"
        decoder.feed(&[(0x14, 0x2D)], 1_030); // carriage return scrolls
        let after_first = decoder.feed(&[(0x42, 0x42)], 1_040); // "BB"
        assert!(after_first.is_empty(), "one row of content is not yet a cue");
        let cues = decoder.feed(&[(0x14, 0x2D)], 1_050); // carriage return fills the window
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].rows, vec!["AA".to_string(), "BB".to_string()]);
        assert_eq!(cues[0].start_ms, 1_020, "the roll-up caption starts at its first painted cell");
        assert_eq!(cues[0].end_ms, 1_050);
        let tail = decoder.flush(1_060);
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].rows, vec!["BB".to_string()]);
    }

    #[test]
    fn cea608_special_characters_replace_the_cell_before_the_cursor() {
        let mut decoder = Cea608::new(1);
        decoder.feed(&[(0x41, 0x42)], 1_000); // "AB"
        // 0x13 0x31 maps to 0xC1, the accented capital A.
        decoder.feed(&[(0x13, 0x31)], 1_010);
        decoder.feed(&[(0x14, 0x2F)], 1_020); // flip
        let cues = decoder.flush(1_030);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].rows, vec!["A\u{c1}".to_string()]);
    }

    #[test]
    fn cea608_ignores_pairs_from_the_other_channel() {
        let mut decoder = Cea608::new(1);
        // Channel-2 preamble: the decoder stays where it is.
        decoder.feed(&[(0x18, 0x40)], 1_000);
        decoder.feed(&[(0x41, 0x41)], 1_010);
        // Channel-1 preamble: row 11, then the caption text.
        decoder.feed(&[(0x10, 0x40)], 1_020);
        decoder.feed(&[(0x43, 0x43)], 1_030);
        decoder.feed(&[(0x14, 0x2F)], 1_040);
        let cues = decoder.flush(1_050);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].rows, vec!["CC".to_string()]);
    }

    #[test]
    fn cea608_packet_helper_decodes_a_stream() {
        let packets: Vec<(Vec<u8>, u64)> = vec![
            (vec![0x14, 0x40], 1_000),
            (vec![0x57, 0x48], 1_010), // "WH"
            (vec![0x41, 0x54], 1_020), // "AT"
            (vec![0x14, 0x2F], 1_030),
        ];
        let cues = decode_cea608(&packets, 1);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].rows, vec!["WHAT".to_string()]);
        assert_eq!(cues[0].start_ms, 1_030);
    }

    // ---------------------------------------------------------------------------
    // CEA-708.
    // ---------------------------------------------------------------------------

    #[test]
    fn cea708_window_text_decodes_to_a_cue() {
        // One service block: define window 0 (visible, two rows, twenty columns),
        // select it, display it and print "HI".
        let mut block = vec![
            0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, // define window 0
            0x80, // select window 0
            0x89, 0x01, // display window 0
            0x48, 0x49, // "HI"
        ];
        let mut payload = vec![(1u8 << 5) | block.len() as u8];
        payload.append(&mut block);
        let mut decoder = Cea708::new();
        let released = decoder.feed(&payload, 1_000, 1);
        assert!(released.is_empty(), "the first composition is not yet released");
        let cues = decoder.flush(1_050, 1);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "HI");
        assert_eq!(cues[0].start_ms, 1_000);
        assert_eq!(cues[0].end_ms, 1_050);
        assert_eq!(cues[0].service, 1);
    }

    #[test]
    fn cea708_helper_decodes_a_packet_stream() {
        let mut block = vec![
            0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00,
            0x80,
            0x89, 0x01,
            0x4F, 0x4B, // "OK"
        ];
        let mut payload = vec![(1u8 << 5) | block.len() as u8];
        payload.append(&mut block);
        let packets: Vec<(Vec<u8>, u64, u8)> = vec![(payload, 2_000, 1)];
        let cues = decode_cea708(&packets);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "OK");
        assert_eq!(cues[0].start_ms, 2_000);
        assert_eq!(cues[0].end_ms, 2_001);
    }

    // ---------------------------------------------------------------------------
    // Frame rates and timing.
    // ---------------------------------------------------------------------------

    #[test]
    fn frame_rate_labels_round_trip() {
        assert_eq!(FrameRate::RATE_23976.label(), "23.976");
        assert_eq!(FrameRate::RATE_25.label(), "25");
        assert_eq!(FrameRate::RATE_2997.label(), "29.97");
        assert_eq!(FrameRate::from_label("23.976"), Some(FrameRate::RATE_23976));
        assert_eq!(FrameRate::from_label("29.97fps"), Some(FrameRate::RATE_2997));
        assert_eq!(FrameRate::from_label("25"), Some(FrameRate::RATE_25));
        assert_eq!(FrameRate::from_label("24000/1001"), Some(FrameRate::RATE_23976));
        assert_eq!(FrameRate::from_label("nonsense"), None);
        assert_eq!(FrameRate::RATE_23976.numerator(), 24_000);
        assert_eq!(FrameRate::RATE_23976.denominator(), 1_001);
    }

    #[test]
    fn frame_rate_conform_is_exact_between_the_standards() {
        // 23.976 -> 29.97 scales by exactly 24000/30000 = 4/5.
        assert_eq!(conform_ms(1_000, FrameRate::RATE_23976, FrameRate::RATE_2997), 800);
        assert_eq!(conform_ms(800, FrameRate::RATE_2997, FrameRate::RATE_23976), 1_000);
        // 23.976 -> 25 scales by 24000/25025; one second conforms to 959 ms.
        assert_eq!(conform_ms(1_000, FrameRate::RATE_23976, FrameRate::RATE_25), 959);
        // A whole track conforms endpoint-wise and keeps its text and order.
        let cues = vec![Cue::new(1_000, 2_000, "a"), Cue::new(3_000, 4_000, "b")];
        let conformed = conform_track(&cues, FrameRate::RATE_23976, FrameRate::RATE_2997);
        assert_eq!(conformed[0].start_ms, 800);
        assert_eq!(conformed[0].end_ms, 1_600);
        assert_eq!(conformed[1].start_ms, 2_400);
        assert_eq!(conformed[1].end_ms, 3_200);
        assert_eq!(conformed[0].text, "a");
        assert_eq!(conformed[1].text, "b");
    }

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
    fn frame_rate_conform_round_trips_within_one_millisecond() {
        let samples = [0u64, 1, 999, 1_000, 12_345, 60_000, 3_600_000, 3_599_999];
        for ms in samples {
            let there = conform_ms(ms, FrameRate::RATE_23976, FrameRate::RATE_25);
            let back = conform_ms(there, FrameRate::RATE_25, FrameRate::RATE_23976);
            let drift = (back as i64 - ms as i64).abs();
            assert!(drift <= 1, "round trip drifted {} ms for {}", drift, ms);
            let there = conform_ms(ms, FrameRate::RATE_25, FrameRate::RATE_2997);
            let back = conform_ms(there, FrameRate::RATE_2997, FrameRate::RATE_25);
            let drift = (back as i64 - ms as i64).abs();
            assert!(drift <= 1, "round trip drifted {} ms for {}", drift, ms);
        }
    }

    #[test]
    fn timing_shift_moves_and_clamps_at_zero() {
        let cues = vec![Cue::new(1_000, 2_000, "a")];
        let shifted = shift_track(&cues, 500);
        assert_eq!(shifted[0].start_ms, 1_500);
        assert_eq!(shifted[0].end_ms, 2_500);
        let shifted = shift_track(&cues, -1_500);
        assert_eq!(shifted[0].start_ms, 0, "a negative shift clamps at zero");
        assert_eq!(shifted[0].end_ms, 500);
        let shifted = shift_track(&cues, -5_000);
        assert_eq!(shifted[0].start_ms, 0);
        assert_eq!(shifted[0].end_ms, 0);
    }

    // ---------------------------------------------------------------------------
    // Overlap resolution.
    // ---------------------------------------------------------------------------

    #[test]
    fn overlap_report_finds_every_pair() {
        let cues = vec![
            Cue::new(0, 1_000, "a"),
            Cue::new(500, 1_500, "b"),
            Cue::new(2_000, 3_000, "c"),
            Cue::new(1_200, 2_100, "d"),
        ];
        let overlaps = find_overlaps(&cues);
        assert!(overlaps.contains(&Overlap { earlier: 0, later: 1 }));
        assert!(overlaps.contains(&Overlap { earlier: 1, later: 3 }));
        assert!(overlaps.contains(&Overlap { earlier: 3, later: 2 }));
        assert_eq!(overlaps.len(), 3);
    }

    #[test]
    fn overlap_trim_policy_trims_the_earlier_cue() {
        let cues = vec![
            Cue::new(0, 1_000, "a"),
            Cue::new(500, 1_500, "b"),
            Cue::new(2_000, 3_000, "c"),
        ];
        let resolved = resolve_overlaps(&cues, OverlapPolicy::Trim);
        assert_eq!(resolved[0].end_ms, 500);
        assert_eq!(resolved[0].text, "a");
        assert_eq!(resolved[1].start_ms, 500);
        assert_eq!(resolved[2].end_ms, 3_000);
        assert!(find_overlaps(&resolved).is_empty(), "no overlap remains");
    }

    #[test]
    fn overlap_merge_policy_joins_the_texts() {
        let cues = vec![
            Cue::new(0, 1_000, "a"),
            Cue::new(500, 1_500, "b"),
            Cue::new(2_000, 3_000, "c"),
        ];
        let resolved = resolve_overlaps(&cues, OverlapPolicy::Merge);
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].start_ms, 0);
        assert_eq!(resolved[0].end_ms, 1_500);
        assert_eq!(resolved[0].text, "a\nb");
        assert_eq!(resolved[1].text, "c");
        assert!(find_overlaps(&resolved).is_empty(), "no overlap remains");
    }

    #[test]
    fn overlap_drop_policy_lets_the_later_cue_win() {
        let cues = vec![
            Cue::new(0, 1_000, "a"),
            Cue::new(500, 1_500, "b"),
            Cue::new(2_000, 3_000, "c"),
        ];
        let resolved = resolve_overlaps(&cues, OverlapPolicy::Drop);
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].text, "b");
        assert_eq!(resolved[1].text, "c");
        assert!(find_overlaps(&resolved).is_empty(), "no overlap remains");
    }

    // ---------------------------------------------------------------------------
    // Safe-area layout.
    // ---------------------------------------------------------------------------

    #[test]
    fn layout_wraps_to_the_safe_area_and_measures_cps() {
        // Safe area 176 px wide at a 16 px glyph width: eleven characters a line.
        let settings = LayoutSettings::new(640, 480, 232, 0, 32, 0.5, 1.2, 0.0)
            .expect("layout settings are valid");
        let safe = settings.safe_area();
        assert_eq!((safe.x, safe.y, safe.width, safe.height), (232, 0, 176, 480));
        assert_eq!(settings.max_chars_per_line(), 11);
        let cues = vec![Cue::new(0, 2_000, "alpha beta gamma")];
        let layouts = layout_cues(&cues, &settings);
        assert_eq!(layouts.len(), 1);
        assert_eq!(layouts[0].lines, vec!["alpha beta".to_string(), "gamma".to_string()]);
        assert_eq!(layouts[0].block_width_px, 160.0);
        assert_eq!(layouts[0].block_height_px, 76.8);
        assert!(layouts[0].fits_safe_area);
        assert_eq!(layouts[0].cps, 7.0, "fourteen non-whitespace characters in two seconds");
        assert!(layouts[0].cps_within_limit);
        assert_eq!(layouts[0].top_y_px, 480.0 - 76.8);
    }

    #[test]
    fn layout_flags_a_cue_over_the_cps_budget() {
        let settings = LayoutSettings::new(640, 480, 232, 0, 32, 0.5, 1.2, 5.0)
            .expect("layout settings are valid");
        let cues = vec![Cue::new(0, 2_000, "alpha beta gamma")];
        let layouts = layout_cues(&cues, &settings);
        assert!(!layouts[0].cps_within_limit, "seven characters per second over a five budget");
        let cues = vec![Cue::new(0, 0, "abc")];
        let layouts = layout_cues(&cues, &settings);
        assert!(layouts[0].cps.is_infinite(), "a zero-duration cue has an infinite rate");
    }

    #[test]
    fn layout_flags_a_block_taller_than_the_safe_area() {
        // Safe area only 32 px tall, one line is 38.4 px.
        let settings = LayoutSettings::new(640, 80, 0, 24, 32, 0.5, 1.2, 0.0)
            .expect("layout settings are valid");
        let cues = vec![Cue::new(0, 1_000, "one line")];
        let layouts = layout_cues(&cues, &settings);
        assert!(!layouts[0].fits_safe_area);
    }

    #[test]
    fn layout_settings_reject_unusable_geometry() {
        assert!(LayoutSettings::new(640, 480, 320, 0, 32, 0.5, 1.2, 0.0).is_err(),
            "margins that consume the whole width fail");
        assert!(LayoutSettings::new(640, 480, 0, 0, 0, 0.5, 1.2, 0.0).is_err(),
            "a zero font size fails");
        assert!(LayoutSettings::new(640, 480, 0, 0, 32, 0.0, 1.2, 0.0).is_err(),
            "a zero glyph width fails");
    }

    // ---------------------------------------------------------------------------
    // Unbounded tracks.
    // ---------------------------------------------------------------------------

    #[test]
    fn no_track_or_cue_count_cap_exists() {
        // A generated SRT with thousands of cues parses, serialises, conforms,
        // resolves and lays out without any count limit.
        let mut srt = String::new();
        let mut cues = Vec::new();
        for index in 0..4_096u64 {
            let start = index * 2_000;
            let end = start + 1_500;
            srt.push_str(&format!(
                "{}\n{} --> {}\ncue {}\n\n",
                index + 1,
                format_srt_time(start),
                format_srt_time(end),
                index
            ));
            cues.push(Cue::new(start, end, format!("cue {}", index)));
        }
        let parsed = parse_srt(&srt).expect("generated SRT parses");
        assert_eq!(parsed.len(), 4_096);
        assert_eq!(write_srt(&parsed), srt);
        let conformed = conform_track(&parsed, FrameRate::RATE_23976, FrameRate::RATE_2997);
        assert_eq!(conformed.len(), 4_096);
        let settings = LayoutSettings::new(1920, 1080, 96, 60, 24, 0.5, 1.2, 0.0)
            .expect("layout settings are valid");
        let layouts = layout_cues(&parsed, &settings);
        assert_eq!(layouts.len(), 4_096);
        // Overlapping copies of the whole track resolve under every policy.
        let doubled: Vec<Cue> = parsed.iter().map(|cue| Cue {
            start_ms: cue.start_ms + 100,
            ..cue.clone()
        }).collect();
        let mut all = parsed.clone();
        all.extend(doubled);
        assert!(!find_overlaps(&all).is_empty());
        let trimmed = resolve_overlaps(&all, OverlapPolicy::Trim);
        assert_eq!(trimmed.len(), 8_192, "trim shortens every cue but removes none");
        assert!(find_overlaps(&trimmed).is_empty(), "no overlap remains after trim");
        let merged = resolve_overlaps(&all, OverlapPolicy::Merge);
        assert_eq!(merged.len(), 4_096);
        assert!(find_overlaps(&merged).is_empty(), "no overlap remains after merge");
    }
}
