//! Language tags, Unicode script classification, and offline language detection.

use serde::Serialize;
use std::collections::BTreeMap;

/// Primary Unicode script categories relevant to segmentation and language detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Script {
    Latin,
    Cyrillic,
    Greek,
    Arabic,
    Hebrew,
    Han,
    Hiragana,
    Katakana,
    Hangul,
    Devanagari,
    Thai,
    Other,
}

impl Script {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Latin => "latin",
            Self::Cyrillic => "cyrillic",
            Self::Greek => "greek",
            Self::Arabic => "arabic",
            Self::Hebrew => "hebrew",
            Self::Han => "han",
            Self::Hiragana => "hiragana",
            Self::Katakana => "katakana",
            Self::Hangul => "hangul",
            Self::Devanagari => "devanagari",
            Self::Thai => "thai",
            Self::Other => "other",
        }
    }

    pub const fn is_cjk(self) -> bool {
        matches!(self, Self::Han | Self::Hiragana | Self::Katakana)
    }

    pub const fn is_rtl(self) -> bool {
        matches!(self, Self::Arabic | Self::Hebrew)
    }
}

/// Classify a Unicode scalar value into its primary script family.
pub fn char_script(ch: char) -> Script {
    let cp = ch as u32;
    match cp {
        0x0041..=0x005A
        | 0x0061..=0x007A
        | 0x00C0..=0x00D6
        | 0x00D8..=0x00F6
        | 0x00F8..=0x024F
        | 0x1E00..=0x1EFF => Script::Latin,
        0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => Script::Cyrillic,
        0x0370..=0x03FF | 0x1F00..=0x1FFF => Script::Greek,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => {
            Script::Arabic
        }
        0x0590..=0x05FF | 0xFB1D..=0xFB4F => Script::Hebrew,
        0x3040..=0x309F => Script::Hiragana,
        0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF65..=0xFF9F => Script::Katakana,
        0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F => Script::Hangul,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF => Script::Han,
        0x0900..=0x097F => Script::Devanagari,
        0x0E00..=0x0E7F => Script::Thai,
        _ => Script::Other,
    }
}

/// Returns true when a character belongs to a script that does not separate words with ASCII spaces.
pub fn is_unspaced_script_char(ch: char) -> bool {
    matches!(
        char_script(ch),
        Script::Han | Script::Hiragana | Script::Katakana | Script::Thai
    )
}

/// Returns the dominant alphabetic script in `text`.
pub fn dominant_script(text: &str) -> Script {
    let mut counts: BTreeMap<Script, usize> = BTreeMap::new();
    for ch in text.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        let s = char_script(ch);
        if s != Script::Other {
            *counts.entry(s).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map(|(s, _)| s)
        .unwrap_or(Script::Latin)
}

/// Validate and canonicalize a BCP-47 language tag (or `"auto"` when `allow_auto` is true).
pub fn normalize_language_tag(raw: &str, allow_auto: bool) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Language tag must not be empty".into());
    }
    let replaced = trimmed.replace('_', "-");
    let lower = replaced.to_ascii_lowercase();
    if lower == "auto" {
        if allow_auto {
            return Ok("auto".into());
        }
        return Err("Target language cannot be \"auto\"; provide a BCP-47 code such as \"en\", \"es\", \"fr\", \"de\", or \"ja\"".into());
    }
    // Accept common full names and ISO 639-2/3 aliases.
    let mapped = match lower.as_str() {
        "english" | "eng" => "en",
        "spanish" | "espanol" | "español" | "spa" => "es",
        "french" | "francais" | "français" | "fra" | "fre" => "fr",
        "german" | "deutsch" | "deu" | "ger" => "de",
        "italian" | "italiano" | "ita" => "it",
        "portuguese" | "portugues" | "português" | "por" => "pt",
        "dutch" | "nederlands" | "nld" | "dut" => "nl",
        "russian" | "русский" | "rus" => "ru",
        "japanese" | "日本語" | "jpn" => "ja",
        "chinese" | "mandarin" | "中文" | "zho" | "chi" => "zh",
        "korean" | "한국어" | "kor" => "ko",
        "arabic" | "العربية" | "ara" => "ar",
        "polish" | "polski" | "pol" => "pl",
        "swedish" | "svenska" | "swe" => "sv",
        "turkish" | "türkçe" | "tur" => "tr",
        "ukrainian" | "українська" | "ukr" => "uk",
        "hindi" | "hin" => "hi",
        "greek" | "ell" | "gre" => "el",
        "hebrew" | "heb" => "he",
        "thai" | "tha" => "th",
        "vietnamese" | "vie" => "vi",
        "indonesian" | "ind" => "id",
        _ => lower.as_str(),
    };
    let parts: Vec<&str> = mapped.split('-').collect();
    if parts.is_empty() || parts.len() > 4 {
        return Err(format!("Invalid language tag {raw:?}"));
    }
    let primary = parts[0];
    if !(2..=3).contains(&primary.len()) || !primary.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(format!(
            "Invalid primary language subtag in {raw:?}; use a 2- or 3-letter BCP-47 code"
        ));
    }
    for subtag in &parts[1..] {
        if subtag.is_empty()
            || subtag.len() > 8
            || !subtag.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Err(format!("Invalid subtag {subtag:?} in language tag {raw:?}"));
        }
    }
    let mut out = String::from(primary);
    for (idx, subtag) in parts[1..].iter().enumerate() {
        out.push('-');
        if idx == 0 && subtag.len() == 4 && subtag.bytes().all(|b| b.is_ascii_alphabetic()) {
            // Script subtag (Title case per BCP-47, e.g. zh-Hans)
            let mut chars = subtag.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                for rest in chars {
                    out.push(rest.to_ascii_lowercase());
                }
            }
        } else if subtag.len() == 2 && subtag.bytes().all(|b| b.is_ascii_alphabetic()) {
            // Region subtag (UPPERCASE per BCP-47, e.g. pt-BR)
            out.push_str(&subtag.to_ascii_uppercase());
        } else {
            out.push_str(&subtag.to_ascii_lowercase());
        }
    }
    Ok(out)
}

/// Extract the lowercase primary language subtag (`pt-BR` -> `pt`, `zh-Hans` -> `zh`).
pub fn base_language(tag: &str) -> String {
    tag.split(['-', '_'])
        .next()
        .unwrap_or(tag)
        .trim()
        .to_ascii_lowercase()
}

pub fn is_rtl_language(tag: &str) -> bool {
    matches!(base_language(tag).as_str(), "ar" | "he" | "fa" | "ur")
}

pub fn is_cjk_language(tag: &str) -> bool {
    matches!(base_language(tag).as_str(), "ja" | "zh")
}

pub fn is_romance_language(tag: &str) -> bool {
    matches!(base_language(tag).as_str(), "es" | "fr" | "it" | "pt")
}

pub fn language_display_name(tag: &str) -> &'static str {
    match base_language(tag).as_str() {
        "en" => "English",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "it" => "Italian",
        "pt" => "Portuguese",
        "nl" => "Dutch",
        "ru" => "Russian",
        "ja" => "Japanese",
        "zh" => "Chinese",
        "ko" => "Korean",
        "ar" => "Arabic",
        "pl" => "Polish",
        "sv" => "Swedish",
        "tr" => "Turkish",
        "uk" => "Ukrainian",
        "hi" => "Hindi",
        "el" => "Greek",
        "he" => "Hebrew",
        "th" => "Thai",
        "vi" => "Vietnamese",
        "id" => "Indonesian",
        _ => "Custom",
    }
}

/// Candidate language score returned by offline language detection.
#[derive(Clone, Debug, Serialize)]
pub struct LanguageCandidate {
    pub language: String,
    pub name: String,
    pub score: f64,
}

/// Result of automatic offline language and script identification.
#[derive(Clone, Debug, Serialize)]
pub struct DetectionResult {
    pub language: String,
    pub name: String,
    pub confidence: f64,
    pub script: Script,
    pub is_rtl: bool,
    pub candidates: Vec<LanguageCandidate>,
}

struct LatinProfile {
    code: &'static str,
    stopwords: &'static [&'static str],
    diacritics: &'static [char],
    trigrams: &'static [&'static str],
}

const LATIN_PROFILES: &[LatinProfile] = &[
    LatinProfile {
        code: "en",
        stopwords: &[
            "the", "and", "of", "to", "in", "is", "you", "that", "it", "he", "was", "for", "on",
            "are", "with", "as", "this", "they", "have", "from", "not", "but", "what", "all",
            "were", "when", "we", "there", "can", "your", "which", "their", "will", "would",
            "about", "hello", "world", "please", "thank", "morning", "good", "how", "where",
        ],
        diacritics: &[],
        trigrams: &[
            "the", "and", "ing", "ion", "tio", "ent", "ati", "for", "her", "ter", "hat", "tha",
            "ere", "ate", "his", "con", "res", "ver", "all", "ons", "nce", "men", "ith", "ted",
        ],
    },
    LatinProfile {
        code: "es",
        stopwords: &[
            "el", "la", "de", "que", "y", "a", "en", "un", "ser", "se", "no", "haber", "por",
            "con", "su", "para", "como", "estar", "tener", "le", "lo", "todo", "pero", "más",
            "mas", "hacer", "puede", "este", "esta", "hola", "mundo", "buenos", "gracias", "donde",
            "dónde", "días", "dias", "favor", "los", "las", "una", "del", "muy", "también",
        ],
        diacritics: &['ñ', 'Ñ', '¿', '¡', 'á', 'é', 'í', 'ó', 'ú'],
        trigrams: &[
            "que", "ent", "ion", "los", "las", "est", "par", "con", "ado", "aci", "cio", "nte",
            "res", "ara", "del", "por", "una", "ido", "ien", "mos", "ero", "com", "tra", "sta",
        ],
    },
    LatinProfile {
        code: "fr",
        stopwords: &[
            "le", "la", "les", "de", "des", "du", "un", "une", "et", "est", "dans", "pour", "pas",
            "que", "qui", "sur", "avec", "plus", "tout", "mais", "nous", "vous", "ils", "elle",
            "sont", "cette", "bonjour", "merci", "monde", "bien", "très", "tres", "comment",
            "où", "avec", "être", "avoir", "faire", "aussi", "comme", "chez", "sous",
        ],
        diacritics: &['é', 'è', 'ê', 'ë', 'ç', 'à', 'ù', 'î', 'ô', 'œ', '«', '»'],
        trigrams: &[
            "ent", "les", "ede", "des", "que", "ait", "ion", "our", "ous", "par", "est", "men",
            "dan", "ans", "pou", "eur", "ant", "tre", "con", "pas", "tio", "sur", "eme", "une",
        ],
    },
    LatinProfile {
        code: "de",
        stopwords: &[
            "der", "die", "das", "und", "in", "den", "von", "zu", "mit", "sich", "des", "auf",
            "für", "ist", "im", "dem", "nicht", "ein", "eine", "als", "auch", "es", "an", "werden",
            "aus", "er", "hat", "dass", "sie", "nach", "wird", "bei", "einer", "um", "am", "sind",
            "hallo", "welt", "guten", "danke", "bitte", "wie", "wo", "morgen", "über", "oder",
        ],
        diacritics: &['ß', 'ä', 'ö', 'ü', 'Ä', 'Ö', 'Ü'],
        trigrams: &[
            "ein", "ich", "nde", "die", "und", "der", "che", "end", "gen", "sch", "cht", "den",
            "ine", "nge", "nun", "ung", "das", "ten", "ere", "ber", "ver", "ist", "auf", "eit",
        ],
    },
    LatinProfile {
        code: "it",
        stopwords: &[
            "il", "lo", "la", "i", "gli", "le", "di", "del", "della", "che", "e", "a", "in", "un",
            "una", "per", "con", "non", "sono", "come", "questo", "questa", "anche", "ma", "più",
            "ciao", "mondo", "grazie", "buongiorno", "dove", "quando", "molto", "tutto", "essere",
            "avere", "fare", "bene", "giorno", "sempre", "dopo", "prima",
        ],
        diacritics: &['à', 'è', 'é', 'ì', 'ò', 'ù'],
        trigrams: &[
            "che", "ell", "per", "ion", "ent", "ato", "del", "lla", "con", "zia", "ment", "ono",
            "non", "ita", "sta", "are", "ere", "ire", "gli", "una", "est", "tti", "zio", "nte",
        ],
    },
    LatinProfile {
        code: "pt",
        stopwords: &[
            "o", "a", "os", "as", "de", "do", "da", "dos", "das", "que", "e", "em", "um", "uma",
            "para", "com", "não", "nao", "por", "mais", "como", "mas", "foi", "ao", "ele", "ela",
            "seu", "sua", "ou", "quando", "muito", "nos", "já", "eu", "também", "só", "pelo",
            "olá", "ola", "mundo", "obrigado", "obrigada", "bom", "dia", "onde", "você", "voce",
        ],
        diacritics: &['ã', 'õ', 'ç', 'á', 'â', 'é', 'ê', 'í', 'ó', 'ô', 'ú'],
        trigrams: &[
            "que", "ent", "ção", "cao", "ado", "dos", "das", "par", "com", "est", "nte", "ara",
            "men", "por", "uma", "não", "nao", "oes", "ões", "mos", "ido", "cia", "con", "res",
        ],
    },
    LatinProfile {
        code: "nl",
        stopwords: &[
            "de", "het", "een", "en", "van", "in", "is", "op", "te", "dat", "die", "voor", "met",
            "zijn", "niet", "aan", "als", "maar", "om", "ook", "naar", "bij", "uit", "door", "over",
            "tot", "wat", "heeft", "werd", "kan", "geen", "wereld", "goedemorgen", "dank", "waar",
            "hoe", "wij", "jij", "zij", "dit", "deze", "veel",
        ],
        diacritics: &['ë', 'ï', 'é', 'ö', 'ü'],
        trigrams: &[
            "een", "van", "het", "aar", "ijk", "ing", "den", "oor", "ver", "iet", "nde", "aan",
            "sch", "met", "oor", "ere", "ter", "gen", "ten", "ije", "eid", "ijk", "ond", "est",
        ],
    },
    LatinProfile {
        code: "pl",
        stopwords: &[
            "w", "i", "z", "na", "do", "nie", "się", "sie", "to", "jest", "że", "ze", "jak", "ale",
            "po", "od", "za", "dla", "przez", "co", "czy", "ten", "ta", "te", "dzień", "dobry",
            "dziękuję", "proszę", "świat", "gdzie", "kiedy",
        ],
        diacritics: &['ł', 'ą', 'ę', 'ć', 'ń', 'ó', 'ś', 'ź', 'ż'],
        trigrams: &[
            "nie", "prz", "rze", "est", "sie", "się", "czy", "ego", "wie", "owi", "ani", "eni",
            "sta", "dzi", "ści", "owa", "ych", "nym", "mie", "kie", "ter", "pod", "jak", "roz",
        ],
    },
    LatinProfile {
        code: "sv",
        stopwords: &[
            "och", "i", "att", "det", "som", "en", "på", "är", "av", "för", "med", "till", "den",
            "har", "de", "inte", "om", "ett", "men", "var", "jag", "från", "vi", "kan", "hej",
            "tack", "god", "morgon", "världen",
        ],
        diacritics: &['å', 'ä', 'ö', 'Å', 'Ä', 'Ö'],
        trigrams: &[
            "och", "att", "för", "det", "som", "ing", "nde", "den", "ett", "har", "int", "nte",
            "med", "til", "ill", "var", "ter", "gen", "ska", "iga", "het", "lig", "ren", "kan",
        ],
    },
    LatinProfile {
        code: "tr",
        stopwords: &[
            "ve", "bir", "bu", "da", "de", "için", "ile", "ne", "var", "daha", "çok", "en", "gibi",
            "ama", "olan", "ben", "sen", "biz", "merhaba", "dünya", "teşekkür", "günaydın",
        ],
        diacritics: &['ğ', 'ş', 'ı', 'İ', 'ç', 'ö', 'ü'],
        trigrams: &[
            "lar", "ler", "bir", "ini", "ind", "eri", "ari", "dan", "den", "yor", "mak", "mek",
            "ile", "ici", "içi", "ara", "ere", "lik", "lık", "nda", "nde", "dir", "dır", "sun",
        ],
    },
];

/// Detect the language and script of `text` purely offline.
pub fn detect_language(text: &str) -> DetectionResult {
    let mut script_counts: BTreeMap<Script, usize> = BTreeMap::new();
    let mut alpha_total = 0usize;
    for ch in text.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        alpha_total += 1;
        let s = char_script(ch);
        *script_counts.entry(s).or_insert(0) += 1;
    }

    if alpha_total == 0 {
        return DetectionResult {
            language: "en".into(),
            name: "English".into(),
            confidence: 0.0,
            script: Script::Latin,
            is_rtl: false,
            candidates: vec![LanguageCandidate {
                language: "en".into(),
                name: "English".into(),
                score: 0.0,
            }],
        };
    }

    let hiragana = *script_counts.get(&Script::Hiragana).unwrap_or(&0);
    let katakana = *script_counts.get(&Script::Katakana).unwrap_or(&0);
    let han = *script_counts.get(&Script::Han).unwrap_or(&0);
    let hangul = *script_counts.get(&Script::Hangul).unwrap_or(&0);
    let cyrillic = *script_counts.get(&Script::Cyrillic).unwrap_or(&0);
    let arabic = *script_counts.get(&Script::Arabic).unwrap_or(&0);
    let hebrew = *script_counts.get(&Script::Hebrew).unwrap_or(&0);
    let greek = *script_counts.get(&Script::Greek).unwrap_or(&0);
    let devanagari = *script_counts.get(&Script::Devanagari).unwrap_or(&0);
    let thai = *script_counts.get(&Script::Thai).unwrap_or(&0);
    let latin = *script_counts.get(&Script::Latin).unwrap_or(&0);

    // Check non-Latin dominant scripts first.
    if hangul > 0 && hangul * 3 >= alpha_total {
        let conf = (hangul as f64 / alpha_total as f64).clamp(0.6, 0.99);
        return single_script_result("ko", conf, Script::Hangul);
    }
    if hiragana + katakana > 0 && (hiragana + katakana + han) * 3 >= alpha_total {
        let conf = ((hiragana + katakana + han) as f64 / alpha_total as f64).clamp(0.7, 0.99);
        return single_script_result("ja", conf, if hiragana >= katakana { Script::Hiragana } else { Script::Katakana });
    }
    if han > 0 && han * 3 >= alpha_total {
        let conf = (han as f64 / alpha_total as f64).clamp(0.65, 0.98);
        return single_script_result("zh", conf, Script::Han);
    }
    if cyrillic > 0 && cyrillic >= latin {
        let uk_markers = text
            .chars()
            .filter(|c| matches!(*c, 'і' | 'І' | 'ї' | 'Ї' | 'є' | 'Є' | 'ґ' | 'Ґ'))
            .count();
        let ru_markers = text
            .chars()
            .filter(|c| matches!(*c, 'ы' | 'Ы' | 'ъ' | 'Ъ' | 'э' | 'Э' | 'ё' | 'Ё'))
            .count();
        let (primary, secondary) = if uk_markers > ru_markers {
            ("uk", "ru")
        } else {
            ("ru", "uk")
        };
        let conf = (cyrillic as f64 / alpha_total as f64).clamp(0.65, 0.98);
        return DetectionResult {
            language: primary.into(),
            name: language_display_name(primary).into(),
            confidence: conf,
            script: Script::Cyrillic,
            is_rtl: false,
            candidates: vec![
                LanguageCandidate {
                    language: primary.into(),
                    name: language_display_name(primary).into(),
                    score: conf,
                },
                LanguageCandidate {
                    language: secondary.into(),
                    name: language_display_name(secondary).into(),
                    score: (conf * 0.25).min(0.4),
                },
            ],
        };
    }
    if arabic > 0 && arabic >= latin {
        let conf = (arabic as f64 / alpha_total as f64).clamp(0.65, 0.99);
        return single_script_result("ar", conf, Script::Arabic);
    }
    if hebrew > 0 && hebrew >= latin {
        let conf = (hebrew as f64 / alpha_total as f64).clamp(0.65, 0.99);
        return single_script_result("he", conf, Script::Hebrew);
    }
    if greek > 0 && greek >= latin {
        let conf = (greek as f64 / alpha_total as f64).clamp(0.65, 0.99);
        return single_script_result("el", conf, Script::Greek);
    }
    if devanagari > 0 && devanagari >= latin {
        let conf = (devanagari as f64 / alpha_total as f64).clamp(0.65, 0.99);
        return single_script_result("hi", conf, Script::Devanagari);
    }
    if thai > 0 && thai >= latin {
        let conf = (thai as f64 / alpha_total as f64).clamp(0.65, 0.99);
        return single_script_result("th", conf, Script::Thai);
    }

    // Latin-script language identification via stopwords + diacritics + character trigrams.
    let lowered = text.to_lowercase();
    let words: Vec<String> = lowered
        .split(|c: char| !c.is_alphabetic() && c != '\'')
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect();
    let chars: Vec<char> = lowered.chars().collect();
    let mut trigrams: Vec<String> = Vec::new();
    if chars.len() >= 3 {
        for w in chars.windows(3) {
            if w.iter().all(|c| c.is_alphabetic()) {
                trigrams.push(w.iter().collect());
            }
        }
    }

    let mut scored: Vec<(String, f64)> = Vec::with_capacity(LATIN_PROFILES.len());
    for profile in LATIN_PROFILES {
        let mut score = 0.0f64;
        for w in &words {
            if profile.stopwords.contains(&w.as_str()) {
                score += 3.5;
            }
        }
        for ch in text.chars() {
            if profile.diacritics.contains(&ch) {
                // Strong characteristic diacritics get higher weight
                let boost = match (profile.code, ch) {
                    ("es", 'ñ' | 'Ñ' | '¿' | '¡') => 5.0,
                    ("de", 'ß') => 6.0,
                    ("pt", 'ã' | 'õ') => 5.0,
                    ("fr", 'œ' | '«' | '»') => 5.0,
                    ("pl", 'ł' | 'ą' | 'ę' | 'ś' | 'ź' | 'ż') => 5.0,
                    ("sv", 'å' | 'Å') => 5.0,
                    ("tr", 'ğ' | 'ş' | 'ı' | 'İ') => 5.0,
                    _ => 1.8,
                };
                score += boost;
            }
        }
        for tri in &trigrams {
            if profile.trigrams.contains(&tri.as_str()) {
                score += 0.6;
            }
        }
        // Slight tie-breaker for English on pure ASCII without foreign stopwords
        if profile.code == "en" && score > 0.0 {
            score += 0.15;
        }
        scored.push((profile.code.to_owned(), score));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let total_score: f64 = scored.iter().map(|(_, s)| *s).sum();
    let best_score = scored.first().map(|(_, s)| *s).unwrap_or(0.0);
    let second_score = scored.get(1).map(|(_, s)| *s).unwrap_or(0.0);

    let (lang, confidence) = if best_score <= 0.0 {
        ("en".to_owned(), 0.25)
    } else {
        let share = best_score / total_score.max(1e-9);
        let margin = (best_score - second_score) / best_score.max(1e-9);
        let conf = (0.35 + 0.40 * share + 0.24 * margin).clamp(0.30, 0.99);
        (scored[0].0.clone(), (conf * 1000.0).round() / 1000.0)
    };

    let candidates = scored
        .into_iter()
        .take(4)
        .filter(|(_, s)| *s > 0.0)
        .map(|(code, s)| {
            let norm = if total_score > 0.0 {
                ((s / total_score) * 1000.0).round() / 1000.0
            } else {
                0.0
            };
            LanguageCandidate {
                name: language_display_name(&code).into(),
                language: code,
                score: norm,
            }
        })
        .collect();

    DetectionResult {
        name: language_display_name(&lang).into(),
        is_rtl: is_rtl_language(&lang),
        language: lang,
        confidence,
        script: Script::Latin,
        candidates,
    }
}

fn single_script_result(code: &str, confidence: f64, script: Script) -> DetectionResult {
    let rounded = (confidence * 1000.0).round() / 1000.0;
    DetectionResult {
        language: code.into(),
        name: language_display_name(code).into(),
        confidence: rounded,
        script,
        is_rtl: is_rtl_language(code),
        candidates: vec![LanguageCandidate {
            language: code.into(),
            name: language_display_name(code).into(),
            score: rounded,
        }],
    }
}
