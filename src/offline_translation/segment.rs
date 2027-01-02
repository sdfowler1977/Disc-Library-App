//! Unicode-aware sentence segmentation, protected-span extraction, and tokenization.
//!
//! Preserves exact byte offsets, whitespace, paragraph breaks, URLs, emails,
//! inline code spans, and format placeholders so reassembly after translation
//! keeps document structure intact.

use serde::Serialize;

use super::language::{char_script, dominant_script, is_unspaced_script_char, Script};

/// A single Unicode-segmented sentence together with exact surrounding gaps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SentenceSpan {
    pub index: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub core_start_byte: usize,
    pub core_end_byte: usize,
    pub leading_gap: String,
    pub text: String,
    pub trailing_gap: String,
    pub char_count: usize,
    pub script: Script,
}

/// Abbreviations (lowercased without trailing dot) that normally do not terminate a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rev", "gen", "col", "lt", "sgt", "capt",
    "gov", "pres", "vs", "etc", "fig", "no", "nos", "vol", "ch", "sec", "art", "inc", "ltd", "co",
    "corp", "dept", "est", "approx", "min", "max", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun", "p", "pp",
    "eg", "ie", "al", "cf", "ed", "eds", "op", "cit", "sra", "srta", "ud", "uds", "mme", "mlle",
    "mgr", "hr", "fr", "bzw", "ca", "nr", "str", "tel", "dott", "ing", "avv", "sig", "nº", "e.g",
    "i.e", "u.s", "u.k", "u.n", "a.m", "p.m", "z.b", "d.h", "u.a", "o.ä", "т.д", "т.п", "г", "ул",
];

fn is_closing_wrapper(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\''
            | '”'
            | '’'
            | '»'
            | '›'
            | ')'
            | ']'
            | '}'
            | '」'
            | '』'
            | '】'
            | '》'
            | '〉'
            | '）'
            | '］'
            | '｝'
    )
}

fn is_cjk_or_strong_terminator(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '｡' | '؟' | '։' | '।' | '॥')
}

fn is_sentence_terminator(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '…') || is_cjk_or_strong_terminator(ch)
}

fn prev_char(s: &str, byte_idx: usize) -> Option<char> {
    s[..byte_idx].chars().next_back()
}

fn next_char_from(s: &str, byte_idx: usize) -> Option<(usize, char)> {
    s[byte_idx..]
        .char_indices()
        .next()
        .map(|(off, ch)| (byte_idx + off, ch))
}

/// Extract the word token immediately preceding `dot_byte` (may include internal dots like `e.g`).
fn preceding_word_before_dot(s: &str, dot_byte: usize) -> &str {
    let prefix = &s[..dot_byte];
    let mut start = dot_byte;
    for (idx, ch) in prefix.char_indices().rev() {
        if ch.is_alphabetic() || ch == '.' {
            start = idx;
        } else {
            break;
        }
    }
    &s[start..dot_byte]
}

fn looks_like_url_or_email_dot(s: &str, dot_byte: usize) -> bool {
    let before = prev_char(s, dot_byte);
    let after = s[dot_byte + 1..].chars().next();
    match (before, after) {
        (Some(b), Some(a)) if b.is_alphanumeric() && a.is_alphanumeric() => {
            // e.g. 3.14, example.com, file.txt, v2.1, user.name@host.org
            true
        }
        _ => false,
    }
}

fn is_abbreviation_dot(s: &str, dot_byte: usize) -> bool {
    let word = preceding_word_before_dot(s, dot_byte);
    if word.is_empty() {
        return false;
    }
    let lowered = word.to_lowercase();
    if ABBREVIATIONS.contains(&lowered.as_str()) {
        return true;
    }
    // Single uppercase initial followed by space + capitalized word (e.g. "J. K. Rowling" or "Dr. A. Smith")
    let mut chars = word.chars();
    if let (Some(first), None) = (chars.next(), chars.next()) {
        if first.is_uppercase() {
            return true;
        }
    }
    // Multi-initial acronyms like "U.S." / "Ph.D."
    if word.contains('.') && word.chars().all(|c| c.is_alphabetic() || c == '.') {
        return true;
    }
    false
}

/// Segment `text` into Unicode-aware sentences while preserving every byte of whitespace
/// and paragraph/line structure.
///
/// When `preserve_line_breaks` is true, line breaks (`\n`, `\r\n`) always separate segments
/// so structured text, lists, and multi-line documents retain exact line layout.
/// When false, only blank-line paragraph breaks (`\n\n`) force a boundary and single newlines
/// inside a paragraph are handled like whitespace.
pub fn segment_sentences(text: &str, preserve_line_breaks: bool) -> Vec<SentenceSpan> {
    if text.is_empty() {
        return Vec::new();
    }

    let mut cut_points: Vec<usize> = Vec::new();
    let bytes = text.as_bytes();
    let len = text.len();
    let mut i = 0usize;

    while i < len {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // Line break handling
        if ch == '\n' {
            if preserve_line_breaks {
                cut_points.push(i + ch_len);
                i += ch_len;
                continue;
            } else {
                // Paragraph break (\n\n or \n\r\n)
                let mut j = i + ch_len;
                while j < len && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                    j += 1;
                }
                if j < len && bytes[j] == b'\n' {
                    cut_points.push(j + 1);
                    i = j + 1;
                    continue;
                }
            }
        }

        if is_sentence_terminator(ch) {
            if ch == '.' && looks_like_url_or_email_dot(text, i) {
                i += ch_len;
                continue;
            }

            // Consume contiguous terminal punctuation (e.g. "...", "?!", "!!!")
            let mut end = i + ch_len;
            let mut is_ellipsis = ch == '…';
            let mut dot_count = usize::from(ch == '.');
            while end < len {
                let next_c = text[end..].chars().next().unwrap();
                if is_sentence_terminator(next_c) {
                    if next_c == '.' {
                        dot_count += 1;
                    }
                    if next_c == '…' {
                        is_ellipsis = true;
                    }
                    end += next_c.len_utf8();
                } else {
                    break;
                }
            }
            if dot_count >= 2 {
                is_ellipsis = true;
            }

            // Consume trailing closing quotes / brackets
            let before_wrappers = end;
            while end < len {
                let next_c = text[end..].chars().next().unwrap();
                if is_closing_wrapper(next_c) {
                    end += next_c.len_utf8();
                } else {
                    break;
                }
            }
            let had_closing_wrapper = end > before_wrappers;

            // Dialogue attribution: `"Really?" he asked!` stays one sentence when
            // a closing quote/bracket follows `?` or `!` and is followed by a lowercase word.
            if had_closing_wrapper && matches!(ch, '?' | '!') {
                if let Some((after_ws_idx, first_non_ws)) = next_non_ws(text, end) {
                    let has_newline = text[end..after_ws_idx].contains('\n');
                    if !has_newline && first_non_ws.is_lowercase() {
                        i = end;
                        continue;
                    }
                }
            }

            // Check abbreviation / ellipsis suppression for ASCII `.` or `...`
            let strong = is_cjk_or_strong_terminator(ch) || ch == '!' || ch == '?';
            if !strong && ch == '.' && dot_count == 1 && is_abbreviation_dot(text, i) {
                // Only suppress if followed by whitespace + non-paragraph content.
                // Multi-dot acronyms (e.g. `U.S.`) break when followed by an opening quote.
                let word = preceding_word_before_dot(text, i);
                if let Some((after_ws_idx, first_non_ws)) = next_non_ws(text, end) {
                    let has_newline = text[end..after_ws_idx].contains('\n');
                    let quote_starts_next = word.contains('.')
                        && matches!(first_non_ws, '"' | '“' | '‘' | '«' | '「');
                    if !has_newline && !first_non_ws.is_control() && !quote_starts_next {
                        i = end;
                        continue;
                    }
                }
            }

            if is_ellipsis {
                // If an ellipsis is followed by a lowercase word on the same line, keep same sentence.
                if let Some((after_ws_idx, first_non_ws)) = next_non_ws(text, end) {
                    let has_newline = text[end..after_ws_idx].contains('\n');
                    if !has_newline && first_non_ws.is_lowercase() {
                        i = end;
                        continue;
                    }
                }
            }

            // Decide if a boundary actually occurs here:
            // - Strong CJK/Arabic/Devanagari terminators can end a sentence without following space.
            // - ASCII `.`, `!`, `?` require end-of-text, whitespace, or CJK next char.
            let boundary = if end >= len {
                true
            } else {
                let next_c = text[end..].chars().next().unwrap();
                if is_cjk_or_strong_terminator(ch) {
                    true
                } else {
                    next_c.is_whitespace() || is_unspaced_script_char(next_c)
                }
            };

            if boundary {
                // Attach inline horizontal whitespace (spaces/tabs) to the end of the segment,
                // stopping before newlines if preserve_line_breaks is true.
                let mut split = end;
                while split < len {
                    let ws = text[split..].chars().next().unwrap();
                    if ws == ' ' || ws == '\t' || ws == '\u{00A0}' || ws == '\u{3000}' {
                        split += ws.len_utf8();
                    } else {
                        break;
                    }
                }
                cut_points.push(split);
                i = split;
                continue;
            }
            i = end;
            continue;
        }

        i += ch_len;
    }

    if cut_points.last().copied() != Some(len) {
        cut_points.push(len);
    }

    let mut spans = Vec::new();
    let mut start = 0usize;
    for end in cut_points {
        if end <= start {
            continue;
        }
        let slice = &text[start..end];
        let trimmed_start_off = slice
            .char_indices()
            .find(|&(_, c)| !c.is_whitespace())
            .map(|(off, _)| off)
            .unwrap_or(slice.len());
        let trimmed_end_off = slice
            .char_indices()
            .rev()
            .find(|&(_, c)| !c.is_whitespace())
            .map(|(off, c)| off + c.len_utf8())
            .unwrap_or(trimmed_start_off);

        let leading_gap = slice[..trimmed_start_off].to_owned();
        let core = slice[trimmed_start_off..trimmed_end_off].to_owned();
        let trailing_gap = slice[trimmed_end_off..].to_owned();

        // Merge pure-whitespace slices onto the previous span's trailing gap when possible,
        // or keep a single whitespace span if nothing precedes it.
        if core.is_empty() {
            if let Some(prev) = spans.last_mut() {
                let prev_span: &mut SentenceSpan = prev;
                prev_span.end_byte = end;
                prev_span.trailing_gap.push_str(slice);
                start = end;
                continue;
            }
        }

        let script = dominant_script(&core);
        let char_count = core.chars().count();
        spans.push(SentenceSpan {
            index: spans.len(),
            start_byte: start,
            end_byte: end,
            core_start_byte: start + trimmed_start_off,
            core_end_byte: start + trimmed_end_off,
            leading_gap,
            text: core,
            trailing_gap,
            char_count,
            script,
        });
        start = end;
    }
    spans
}

fn next_non_ws(s: &str, start: usize) -> Option<(usize, char)> {
    let mut idx = start;
    while let Some((pos, ch)) = next_char_from(s, idx) {
        if !ch.is_whitespace() {
            return Some((pos, ch));
        }
        idx = pos + ch.len_utf8();
    }
    None
}

/// Token stream emitted by Unicode-aware word/placeholder tokenization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Token {
    /// Protected span that must pass through untouched (URL, email, placeholder, inline code, tag).
    Protected(String),
    /// A translatable word or CJK run.
    Word(String),
    /// Whitespace or punctuation between tokens.
    Gap(String),
}

/// Tokenize a sentence into protected spans, words, and gaps.
pub fn tokenize(sentence: &str, protect_formatting: bool) -> Vec<Token> {
    let mut tokens = Vec::new();
    let len = sentence.len();
    let mut i = 0usize;

    while i < len {
        let rest = &sentence[i..];

        if protect_formatting {
            if let Some(span_len) = match_protected_span(rest) {
                tokens.push(Token::Protected(rest[..span_len].to_owned()));
                i += span_len;
                continue;
            }
        }

        let ch = rest.chars().next().unwrap();
        if is_unspaced_script_char(ch) {
            // Keep contiguous unspaced CJK/Thai characters as a single run; the phrase decoder
            // segments it using vocabulary/phrase longest-match.
            let mut end = ch.len_utf8();
            while end < rest.len() {
                let c = rest[end..].chars().next().unwrap();
                if is_unspaced_script_char(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(Token::Word(rest[..end].to_owned()));
            i += end;
            continue;
        }

        if ch.is_alphanumeric() {
            let mut end = ch.len_utf8();
            let mut has_alpha = ch.is_alphabetic();
            while end < rest.len() {
                let c = rest[end..].chars().next().unwrap();
                if is_unspaced_script_char(c) {
                    break;
                }
                if c.is_alphanumeric() {
                    if c.is_alphabetic() {
                        has_alpha = true;
                    }
                    end += c.len_utf8();
                } else if matches!(c, '\'' | '’' | '-') {
                    // Internal apostrophe or hyphen only if followed by alphanumeric.
                    let after = end + c.len_utf8();
                    if let Some(next_c) = rest[after..].chars().next() {
                        if next_c.is_alphanumeric() && !is_unspaced_script_char(next_c) {
                            end = after;
                            continue;
                        }
                    }
                    break;
                } else if c == '.' && !has_alpha {
                    // Numeric decimal like 3.14
                    let after = end + 1;
                    if rest[after..].chars().next().is_some_and(|n| n.is_ascii_digit()) {
                        end = after;
                        continue;
                    }
                    break;
                } else {
                    break;
                }
            }
            let slice = &rest[..end];
            if !has_alpha {
                // Pure number token — keep verbatim as protected so coverage stays truthful.
                tokens.push(Token::Protected(slice.to_owned()));
            } else {
                tokens.push(Token::Word(slice.to_owned()));
            }
            i += end;
            continue;
        }

        // Gap: collect contiguous whitespace / punctuation that does not start a protected span
        let mut end = ch.len_utf8();
        while end < rest.len() {
            if protect_formatting && match_protected_span(&rest[end..]).is_some() {
                break;
            }
            let c = rest[end..].chars().next().unwrap();
            if c.is_alphanumeric() || is_unspaced_script_char(c) {
                break;
            }
            end += c.len_utf8();
        }
        tokens.push(Token::Gap(rest[..end].to_owned()));
        i += end;
    }

    tokens
}

fn match_protected_span(rest: &str) -> Option<usize> {
    // 1. URLs: http://, https://, ftp://, file://
    if rest.starts_with("http://")
        || rest.starts_with("https://")
        || rest.starts_with("ftp://")
        || rest.starts_with("file://")
    {
        let mut end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '`' | ')' | ']' | '}') {
                break;
            }
            end = idx + ch.len_utf8();
        }
        // Trim trailing sentence punctuation off URL
        while end > 0 && matches!(rest.as_bytes()[end - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
            end -= 1;
        }
        if end > 7 {
            return Some(end);
        }
    }

    // 2. Inline code spans `...`
    if rest.starts_with('`') {
        if let Some(close) = rest[1..].find('`') {
            let end = 1 + close + 1;
            if end <= 256 {
                return Some(end);
            }
        }
    }

    // 3. Template placeholders: {{var}}, {0}, {name}
    if rest.starts_with("{{") {
        if let Some(close) = rest[2..].find("}}") {
            let inner = &rest[2..2 + close];
            if !inner.is_empty() && inner.len() <= 64 && !inner.contains('\n') {
                return Some(2 + close + 2);
            }
        }
    } else if rest.starts_with('{') {
        if let Some(close) = rest[1..].find('}') {
            let inner = &rest[1..1 + close];
            if !inner.is_empty()
                && inner.len() <= 48
                && inner
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
            {
                return Some(1 + close + 1);
            }
        }
    }

    // 4. Printf-style placeholders: %s, %d, %.2f, %1$s
    if rest.starts_with('%') && rest.len() >= 2 {
        let b = rest.as_bytes();
        let mut j = 1usize;
        while j < b.len() && (b[j].is_ascii_digit() || matches!(b[j], b'$' | b'.' | b'+' | b'-' | b'#')) {
            j += 1;
        }
        if j < b.len() && matches!(b[j], b's' | b'd' | b'i' | b'u' | b'f' | b'x' | b'X' | b'c' | b'%') {
            return Some(j + 1);
        }
    }

    // 5. HTML/XML inline tags: <tag ...> or </tag>
    if rest.starts_with('<') {
        if let Some(first) = rest[1..].chars().next() {
            if first.is_ascii_alphabetic() || first == '/' {
                if let Some(close) = rest[1..].find('>') {
                    if close < 128 && !rest[1..1 + close].contains('<') {
                        return Some(1 + close + 1);
                    }
                }
            }
        }
    }

    // 6. Email addresses: local@domain.tld
    let first_ch = rest.chars().next()?;
    if first_ch.is_ascii_alphanumeric() {
        let mut at_pos = None;
        let mut dot_after_at = false;
        let mut end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '+' | '-') {
                if at_pos.is_some() && ch == '.' {
                    dot_after_at = true;
                }
                end = idx + 1;
            } else if ch == '@' && at_pos.is_none() && idx > 0 {
                at_pos = Some(idx);
                end = idx + 1;
            } else {
                break;
            }
        }
        if let Some(at) = at_pos {
            if dot_after_at && end > at + 3 && !rest[..end].ends_with('.') {
                return Some(end);
            }
        }
    }

    // 7. Environment variable placeholders like $HOME or ${VAR}
    if rest.starts_with("${") {
        if let Some(close) = rest[2..].find('}') {
            let inner = &rest[2..2 + close];
            if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Some(2 + close + 1);
            }
        }
    } else if rest.starts_with('$') && rest.len() >= 2 {
        let b = rest.as_bytes();
        if b[1].is_ascii_alphabetic() || b[1] == b'_' {
            let mut j = 2usize;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            return Some(j);
        }
    }

    None
}

/// Helper to check whether a word is purely unspaced CJK/Thai characters.
pub fn is_unspaced_word(word: &str) -> bool {
    !word.is_empty() && word.chars().all(is_unspaced_script_char)
}

/// Return the primary script of a word token.
pub fn word_script(word: &str) -> Script {
    word.chars()
        .find(|c| c.is_alphabetic())
        .map(char_script)
        .unwrap_or(Script::Other)
}
