//! JavaScript lexer (tokenizer) for the in-house web page script engine.

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TokenKind {
    Number(f64),
    String(String),
    Template(Vec<TemplateChunk>),
    Regex(String, String),
    Ident(String),
    // Keywords
    Var,
    Let,
    Const,
    Function,
    Return,
    If,
    Else,
    For,
    While,
    Do,
    Break,
    Continue,
    Switch,
    Case,
    Default,
    Try,
    Catch,
    Finally,
    Throw,
    New,
    This,
    Typeof,
    Instanceof,
    In,
    Of,
    Delete,
    Void,
    True,
    False,
    Null,
    Class,
    Extends,
    Super,
    Static,
    Async,
    Await,
    // Punctuation & operators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Dot,
    Ellipsis,
    QuestionDot,
    Comma,
    Semi,
    Colon,
    Question,
    Arrow,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    StarStarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    UshrEq,
    AndAndEq,
    OrOrEq,
    NullishEq,
    EqEq,
    NotEq,
    EqEqEq,
    NotEqEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Nullish,
    Bang,
    Tilde,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    Ushr,
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TemplateChunk {
    Literal(String),
    Expr(String),
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub kind: TokenKind,
    pub line_before: bool,
    pub pos: usize,
}

pub(crate) fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens: Vec<Token> = Vec::new();
    let mut i = 0usize;
    let mut line_before = false;

    while i < chars.len() {
        let ch = chars[i];
        if ch == '\n' || ch == '\r' {
            line_before = true;
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        // Single-line comment
        if ch == '/' && chars.get(i + 1) == Some(&'/') {
            i += 2;
            while i < chars.len() && chars[i] != '\n' && chars[i] != '\r' {
                i += 1;
            }
            continue;
        }
        // HTML-style comment start inside script (<!--)
        if ch == '<'
            && chars.get(i + 1) == Some(&'!')
            && chars.get(i + 2) == Some(&'-')
            && chars.get(i + 3) == Some(&'-')
        {
            i += 4;
            while i < chars.len() && chars[i] != '\n' && chars[i] != '\r' {
                i += 1;
            }
            continue;
        }
        // Multi-line comment
        if ch == '/' && chars.get(i + 1) == Some(&'*') {
            i += 2;
            let mut closed = false;
            while i + 1 < chars.len() {
                if chars[i] == '\n' || chars[i] == '\r' {
                    line_before = true;
                }
                if chars[i] == '*' && chars[i + 1] == '/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err("Unterminated block comment in script".into());
            }
            continue;
        }

        let pos = i;

        // Regex literal detection based on previous token
        if ch == '/' && can_start_regex(tokens.last().map(|t| &t.kind)) {
            if let Some((pattern, flags, next_i)) = scan_regex(&chars, i) {
                tokens.push(Token {
                    kind: TokenKind::Regex(pattern, flags),
                    line_before,
                    pos,
                });
                line_before = false;
                i = next_i;
                continue;
            }
        }

        // String literal
        if ch == '"' || ch == '\'' {
            let (s, next_i) = scan_string(&chars, i, ch)?;
            tokens.push(Token {
                kind: TokenKind::String(s),
                line_before,
                pos,
            });
            line_before = false;
            i = next_i;
            continue;
        }

        // Template literal
        if ch == '`' {
            let (chunks, next_i) = scan_template(&chars, i)?;
            tokens.push(Token {
                kind: TokenKind::Template(chunks),
                line_before,
                pos,
            });
            line_before = false;
            i = next_i;
            continue;
        }

        // Number literal
        if ch.is_ascii_digit()
            || (ch == '.' && chars.get(i + 1).is_some_and(|c| c.is_ascii_digit()))
        {
            let (num, next_i) = scan_number(&chars, i)?;
            tokens.push(Token {
                kind: TokenKind::Number(num),
                line_before,
                pos,
            });
            line_before = false;
            i = next_i;
            continue;
        }

        // Identifier or keyword
        if is_ident_start(ch) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_part(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let kind = match word.as_str() {
                "var" => TokenKind::Var,
                "let" => TokenKind::Let,
                "const" => TokenKind::Const,
                "function" => TokenKind::Function,
                "return" => TokenKind::Return,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "for" => TokenKind::For,
                "while" => TokenKind::While,
                "do" => TokenKind::Do,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "switch" => TokenKind::Switch,
                "case" => TokenKind::Case,
                "default" => TokenKind::Default,
                "try" => TokenKind::Try,
                "catch" => TokenKind::Catch,
                "finally" => TokenKind::Finally,
                "throw" => TokenKind::Throw,
                "new" => TokenKind::New,
                "this" => TokenKind::This,
                "typeof" => TokenKind::Typeof,
                "instanceof" => TokenKind::Instanceof,
                "in" => TokenKind::In,
                "of" => TokenKind::Of,
                "delete" => TokenKind::Delete,
                "void" => TokenKind::Void,
                "true" => TokenKind::True,
                "false" => TokenKind::False,
                "null" => TokenKind::Null,
                "class" => TokenKind::Class,
                "extends" => TokenKind::Extends,
                "super" => TokenKind::Super,
                "static" => TokenKind::Static,
                "async" => TokenKind::Async,
                "await" => TokenKind::Await,
                _ => TokenKind::Ident(word),
            };
            tokens.push(Token {
                kind,
                line_before,
                pos,
            });
            line_before = false;
            continue;
        }

        // Operators and punctuation (longest match first)
        let c1 = chars.get(i + 1).copied();
        let c2 = chars.get(i + 2).copied();
        let c3 = chars.get(i + 3).copied();
        let (kind, len) = match (ch, c1, c2, c3) {
            ('>', Some('>'), Some('>'), Some('=')) => (TokenKind::UshrEq, 4),
            ('=', Some('='), Some('='), _) => (TokenKind::EqEqEq, 3),
            ('!', Some('='), Some('='), _) => (TokenKind::NotEqEq, 3),
            ('>', Some('>'), Some('>'), _) => (TokenKind::Ushr, 3),
            ('<', Some('<'), Some('='), _) => (TokenKind::ShlEq, 3),
            ('>', Some('>'), Some('='), _) => (TokenKind::ShrEq, 3),
            ('*', Some('*'), Some('='), _) => (TokenKind::StarStarEq, 3),
            ('&', Some('&'), Some('='), _) => (TokenKind::AndAndEq, 3),
            ('|', Some('|'), Some('='), _) => (TokenKind::OrOrEq, 3),
            ('?', Some('?'), Some('='), _) => (TokenKind::NullishEq, 3),
            ('.', Some('.'), Some('.'), _) => (TokenKind::Ellipsis, 3),
            ('=', Some('>'), _, _) => (TokenKind::Arrow, 2),
            ('=', Some('='), _, _) => (TokenKind::EqEq, 2),
            ('!', Some('='), _, _) => (TokenKind::NotEq, 2),
            ('<', Some('='), _, _) => (TokenKind::LtEq, 2),
            ('>', Some('='), _, _) => (TokenKind::GtEq, 2),
            ('<', Some('<'), _, _) => (TokenKind::Shl, 2),
            ('>', Some('>'), _, _) => (TokenKind::Shr, 2),
            ('&', Some('&'), _, _) => (TokenKind::AndAnd, 2),
            ('|', Some('|'), _, _) => (TokenKind::OrOr, 2),
            ('?', Some('?'), _, _) => (TokenKind::Nullish, 2),
            ('?', Some('.'), next, _) if !next.is_some_and(|c| c.is_ascii_digit()) => {
                (TokenKind::QuestionDot, 2)
            }
            ('+', Some('+'), _, _) => (TokenKind::PlusPlus, 2),
            ('-', Some('-'), _, _) => (TokenKind::MinusMinus, 2),
            ('*', Some('*'), _, _) => (TokenKind::StarStar, 2),
            ('+', Some('='), _, _) => (TokenKind::PlusEq, 2),
            ('-', Some('='), _, _) => (TokenKind::MinusEq, 2),
            ('*', Some('='), _, _) => (TokenKind::StarEq, 2),
            ('/', Some('='), _, _) => (TokenKind::SlashEq, 2),
            ('%', Some('='), _, _) => (TokenKind::PercentEq, 2),
            ('&', Some('='), _, _) => (TokenKind::AmpEq, 2),
            ('|', Some('='), _, _) => (TokenKind::PipeEq, 2),
            ('^', Some('='), _, _) => (TokenKind::CaretEq, 2),
            ('(', _, _, _) => (TokenKind::LParen, 1),
            (')', _, _, _) => (TokenKind::RParen, 1),
            ('{', _, _, _) => (TokenKind::LBrace, 1),
            ('}', _, _, _) => (TokenKind::RBrace, 1),
            ('[', _, _, _) => (TokenKind::LBracket, 1),
            (']', _, _, _) => (TokenKind::RBracket, 1),
            ('.', _, _, _) => (TokenKind::Dot, 1),
            (',', _, _, _) => (TokenKind::Comma, 1),
            (';', _, _, _) => (TokenKind::Semi, 1),
            (':', _, _, _) => (TokenKind::Colon, 1),
            ('?', _, _, _) => (TokenKind::Question, 1),
            ('+', _, _, _) => (TokenKind::Plus, 1),
            ('-', _, _, _) => (TokenKind::Minus, 1),
            ('*', _, _, _) => (TokenKind::Star, 1),
            ('/', _, _, _) => (TokenKind::Slash, 1),
            ('%', _, _, _) => (TokenKind::Percent, 1),
            ('=', _, _, _) => (TokenKind::Eq, 1),
            ('<', _, _, _) => (TokenKind::Lt, 1),
            ('>', _, _, _) => (TokenKind::Gt, 1),
            ('!', _, _, _) => (TokenKind::Bang, 1),
            ('~', _, _, _) => (TokenKind::Tilde, 1),
            ('&', _, _, _) => (TokenKind::Amp, 1),
            ('|', _, _, _) => (TokenKind::Pipe, 1),
            ('^', _, _, _) => (TokenKind::Caret, 1),
            _ => {
                return Err(format!(
                    "Unexpected character {:?} in script at offset {i}",
                    ch
                ))
            }
        };
        tokens.push(Token {
            kind,
            line_before,
            pos,
        });
        line_before = false;
        i += len;
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line_before,
        pos: chars.len(),
    });
    Ok(tokens)
}

fn is_ident_start(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphabetic()
}

fn is_ident_part(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphanumeric()
}

fn can_start_regex(prev: Option<&TokenKind>) -> bool {
    match prev {
        None => true,
        Some(
            TokenKind::LParen
            | TokenKind::LBrace
            | TokenKind::LBracket
            | TokenKind::Comma
            | TokenKind::Semi
            | TokenKind::Colon
            | TokenKind::Question
            | TokenKind::Arrow
            | TokenKind::Return
            | TokenKind::Throw
            | TokenKind::Case
            | TokenKind::Eq
            | TokenKind::PlusEq
            | TokenKind::MinusEq
            | TokenKind::StarEq
            | TokenKind::SlashEq
            | TokenKind::PercentEq
            | TokenKind::EqEq
            | TokenKind::NotEq
            | TokenKind::EqEqEq
            | TokenKind::NotEqEq
            | TokenKind::Lt
            | TokenKind::LtEq
            | TokenKind::Gt
            | TokenKind::GtEq
            | TokenKind::AndAnd
            | TokenKind::OrOr
            | TokenKind::Nullish
            | TokenKind::Bang
            | TokenKind::Tilde
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::Amp
            | TokenKind::Pipe
            | TokenKind::Caret
            | TokenKind::In
            | TokenKind::Of
            | TokenKind::Typeof
            | TokenKind::Void
            | TokenKind::Delete,
        ) => true,
        _ => false,
    }
}

fn scan_regex(chars: &[char], start: usize) -> Option<(String, String, usize)> {
    let mut i = start + 1;
    let mut pattern = String::new();
    let mut in_class = false;
    let mut closed = false;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\n' || ch == '\r' {
            return None;
        }
        if ch == '\\' && i + 1 < chars.len() {
            pattern.push(ch);
            pattern.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if ch == '[' {
            in_class = true;
            pattern.push(ch);
            i += 1;
            continue;
        }
        if ch == ']' {
            in_class = false;
            pattern.push(ch);
            i += 1;
            continue;
        }
        if ch == '/' && !in_class {
            i += 1;
            closed = true;
            break;
        }
        pattern.push(ch);
        i += 1;
    }
    if !closed {
        return None;
    }
    let mut flags = String::new();
    while i < chars.len() && chars[i].is_ascii_alphabetic() {
        flags.push(chars[i]);
        i += 1;
    }
    Some((pattern, flags, i))
}

fn scan_escape(chars: &[char], i: usize) -> (Option<char>, usize) {
    if i >= chars.len() {
        return (None, i);
    }
    match chars[i] {
        'n' => (Some('\n'), i + 1),
        'r' => (Some('\r'), i + 1),
        't' => (Some('\t'), i + 1),
        'b' => (Some('\u{0008}'), i + 1),
        'f' => (Some('\u{000C}'), i + 1),
        'v' => (Some('\u{000B}'), i + 1),
        '0' => (Some('\0'), i + 1),
        '\\' => (Some('\\'), i + 1),
        '\'' => (Some('\''), i + 1),
        '"' => (Some('"'), i + 1),
        '`' => (Some('`'), i + 1),
        '$' => (Some('$'), i + 1),
        '\n' => (None, i + 1),
        '\r' => {
            if chars.get(i + 1) == Some(&'\n') {
                (None, i + 2)
            } else {
                (None, i + 1)
            }
        }
        'x' if i + 2 < chars.len() => {
            let hex: String = chars[i + 1..i + 3].iter().collect();
            if let Ok(v) = u32::from_str_radix(&hex, 16) {
                (char::from_u32(v), i + 3)
            } else {
                (Some('x'), i + 1)
            }
        }
        'u' => {
            if chars.get(i + 1) == Some(&'{') {
                let mut end = i + 2;
                while end < chars.len() && chars[end] != '}' {
                    end += 1;
                }
                if end < chars.len() {
                    let hex: String = chars[i + 2..end].iter().collect();
                    if let Ok(v) = u32::from_str_radix(&hex, 16) {
                        return (char::from_u32(v), end + 1);
                    }
                }
                (Some('u'), i + 1)
            } else if i + 4 < chars.len() {
                let hex: String = chars[i + 1..i + 5].iter().collect();
                if let Ok(v) = u32::from_str_radix(&hex, 16) {
                    (char::from_u32(v), i + 5)
                } else {
                    (Some('u'), i + 1)
                }
            } else {
                (Some('u'), i + 1)
            }
        }
        other => (Some(other), i + 1),
    }
}

fn scan_string(chars: &[char], start: usize, quote: char) -> Result<(String, usize), String> {
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == quote {
            return Ok((out, i + 1));
        }
        if ch == '\\' {
            let (esc, next) = scan_escape(chars, i + 1);
            if let Some(c) = esc {
                out.push(c);
            }
            i = next;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    Err("Unterminated string literal in script".into())
}

fn scan_template(chars: &[char], start: usize) -> Result<(Vec<TemplateChunk>, usize), String> {
    let mut i = start + 1;
    let mut chunks = Vec::new();
    let mut current = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '`' {
            if !current.is_empty() {
                chunks.push(TemplateChunk::Literal(current));
            }
            return Ok((chunks, i + 1));
        }
        if ch == '\\' {
            let (esc, next) = scan_escape(chars, i + 1);
            if let Some(c) = esc {
                current.push(c);
            }
            i = next;
            continue;
        }
        if ch == '$' && chars.get(i + 1) == Some(&'{') {
            if !current.is_empty() {
                chunks.push(TemplateChunk::Literal(std::mem::take(&mut current)));
            }
            i += 2;
            let expr_start = i;
            let mut depth = 1usize;
            while i < chars.len() && depth > 0 {
                let c = chars[i];
                if c == '"' || c == '\'' {
                    let (_, next) = scan_string(chars, i, c)?;
                    i = next;
                    continue;
                }
                if c == '`' {
                    let (_, next) = scan_template(chars, i)?;
                    i = next;
                    continue;
                }
                if c == '{' {
                    depth += 1;
                } else if c == '}' {
                    depth -= 1;
                    if depth == 0 {
                        let expr_src: String = chars[expr_start..i].iter().collect();
                        chunks.push(TemplateChunk::Expr(expr_src));
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            if depth != 0 {
                return Err("Unterminated template expression in script".into());
            }
            continue;
        }
        current.push(ch);
        i += 1;
    }
    Err("Unterminated template literal in script".into())
}

fn scan_number(chars: &[char], start: usize) -> Result<(f64, usize), String> {
    let mut i = start;
    if chars[i] == '0' && i + 1 < chars.len() {
        let prefix = chars[i + 1];
        if matches!(prefix, 'x' | 'X' | 'b' | 'B' | 'o' | 'O') {
            let radix = match prefix {
                'x' | 'X' => 16,
                'b' | 'B' => 2,
                _ => 8,
            };
            i += 2;
            let mut digits = String::new();
            while i < chars.len() && (chars[i].is_digit(radix) || chars[i] == '_') {
                if chars[i] != '_' {
                    digits.push(chars[i]);
                }
                i += 1;
            }
            if digits.is_empty() {
                return Err("Invalid radix number literal in script".into());
            }
            let val = u64::from_str_radix(&digits, radix)
                .map(|n| n as f64)
                .unwrap_or(f64::NAN);
            return Ok((val, i));
        }
    }
    let mut text = String::new();
    while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '_') {
        if chars[i] != '_' {
            text.push(chars[i]);
        }
        i += 1;
    }
    if i < chars.len() && chars[i] == '.' {
        text.push('.');
        i += 1;
        while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '_') {
            if chars[i] != '_' {
                text.push(chars[i]);
            }
            i += 1;
        }
    }
    if i < chars.len() && matches!(chars[i], 'e' | 'E') {
        text.push(chars[i]);
        i += 1;
        if i < chars.len() && matches!(chars[i], '+' | '-') {
            text.push(chars[i]);
            i += 1;
        }
        while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '_') {
            if chars[i] != '_' {
                text.push(chars[i]);
            }
            i += 1;
        }
    }
    let num: f64 = text
        .parse()
        .map_err(|_| format!("Invalid number literal {text:?} in script"))?;
    Ok((num, i))
}
