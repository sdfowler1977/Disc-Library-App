use super::R;

/// Grandfathered tags defined verbatim by RFC 5646 (BCP 47) section 2.1
/// (`grandfathered = irregular / regular`), stored lowercase for ASCII
/// case-insensitive matching.
const GRANDFATHERED_TAGS: &[&str] = &[
    // irregular (17)
    "en-gb-oed",
    "i-ami",
    "i-bnn",
    "i-default",
    "i-enochian",
    "i-hak",
    "i-klingon",
    "i-lux",
    "i-mingo",
    "i-navajo",
    "i-pwn",
    "i-tao",
    "i-tay",
    "i-tsu",
    "sgn-be-fr",
    "sgn-be-nl",
    "sgn-ch-de",
    // regular (9)
    "art-lojban",
    "cel-gaulish",
    "no-bok",
    "no-nyn",
    "zh-guoyu",
    "zh-hakka",
    "zh-min",
    "zh-min-nan",
    "zh-xiang",
];

fn is_alpha(part: &str) -> bool {
    part.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_alphanum(part: &str) -> bool {
    part.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_digit(part: &str) -> bool {
    part.bytes().all(|b| b.is_ascii_digit())
}

/// RFC 5646 §2.1 `extlang = 3ALPHA *2("-" 3ALPHA)` (1 to 3 subtags).
fn is_extlang(part: &str) -> bool {
    part.len() == 3 && is_alpha(part)
}

/// RFC 5646 §2.1 `script = 4ALPHA`.
fn is_script(part: &str) -> bool {
    part.len() == 4 && is_alpha(part)
}

/// RFC 5646 §2.1 `region = 2ALPHA / 3DIGIT`.
fn is_region(part: &str) -> bool {
    (part.len() == 2 && is_alpha(part)) || (part.len() == 3 && is_digit(part))
}

/// RFC 5646 §2.1 `variant = 5*8alphanum / (DIGIT 3alphanum)`.
fn is_variant(part: &str) -> bool {
    ((5..=8).contains(&part.len()) && is_alphanum(part))
        || (part.len() == 4 && part.as_bytes()[0].is_ascii_digit() && is_alphanum(part))
}

/// RFC 5646 §2.1 `singleton = DIGIT / %x41-57 / %x59-5A / %x61-77 / %x79-7A`
/// (single ASCII alphanumeric other than `x`).
fn is_extension_singleton(part: &str) -> bool {
    part.len() == 1 && is_alphanum(part) && part != "x"
}

/// RFC 5646 §2.1 `privateuse = "x" 1*("-" (1*8alphanum))`.
fn is_privateuse_subtag(part: &str) -> bool {
    (1..=8).contains(&part.len()) && is_alphanum(part)
}

/// Validate a normalized lowercase tag against RFC 5646 (BCP 47) section 2.1
/// (`Language-Tag = langtag / privateuse / grandfathered`), enforcing
/// non-duplicate variant subtags (§2.2.5) and non-duplicate extension
/// singletons (§2.2.6 / §2.2.9).
fn is_valid_rfc5646(tag: &str) -> bool {
    if tag.is_empty() {
        return false;
    }
    if GRANDFATHERED_TAGS.contains(&tag) {
        return true;
    }
    let parts: Vec<&str> = tag.split('-').collect();
    if parts.iter().any(|p| p.is_empty()) {
        return false;
    }
    // Standalone `privateuse = "x" 1*("-" (1*8alphanum))`
    if parts[0] == "x" {
        return parts.len() >= 2 && parts[1..].iter().all(|p| is_privateuse_subtag(p));
    }
    // `language = 2*3ALPHA ["-" extlang] / 4ALPHA / 5*8ALPHA`
    let primary = parts[0];
    if !((2..=8).contains(&primary.len()) && is_alpha(primary)) {
        return false;
    }
    let mut i = 1;
    // `extlang` is permitted only after a 2- or 3-letter primary language,
    // with at most 3 subtags (`3ALPHA *2("-" 3ALPHA)`).
    if primary.len() <= 3 {
        let mut extlangs = 0usize;
        while i < parts.len() && extlangs < 3 && is_extlang(parts[i]) {
            extlangs += 1;
            i += 1;
        }
    }
    // Optional `script`
    if i < parts.len() && is_script(parts[i]) {
        i += 1;
    }
    // Optional `region`
    if i < parts.len() && is_region(parts[i]) {
        i += 1;
    }
    // Zero or more `variant` subtags (no duplicates per RFC 5646 §2.2.5)
    let mut variants: Vec<&str> = Vec::new();
    while i < parts.len() && is_variant(parts[i]) {
        if variants.contains(&parts[i]) {
            return false;
        }
        variants.push(parts[i]);
        i += 1;
    }
    // Zero or more `extension = singleton 1*("-" (2*8alphanum))`
    // (no duplicate singletons per RFC 5646 §2.2.6 / §2.2.9)
    let mut singletons: Vec<u8> = Vec::new();
    while i < parts.len() && is_extension_singleton(parts[i]) {
        let singleton = parts[i].as_bytes()[0];
        if singletons.contains(&singleton) {
            return false;
        }
        singletons.push(singleton);
        i += 1;
        let mut ext_parts = 0usize;
        while i < parts.len() && (2..=8).contains(&parts[i].len()) && is_alphanum(parts[i]) {
            ext_parts += 1;
            i += 1;
        }
        if ext_parts == 0 {
            return false;
        }
    }
    // Optional trailing `privateuse = "x" 1*("-" (1*8alphanum))`
    if i < parts.len() && parts[i] == "x" {
        i += 1;
        let mut priv_parts = 0usize;
        while i < parts.len() && is_privateuse_subtag(parts[i]) {
            priv_parts += 1;
            i += 1;
        }
        if priv_parts == 0 {
            return false;
        }
    }
    i == parts.len()
}

/// Normalize and validate a language tag per RFC 5646 (BCP 47) section 2.1.
///
/// RFC 5646 separates subtags with hyphens (`-`); underscores (`_`) are
/// accepted as a documented input convenience and normalized to hyphens
/// before validation.
pub fn language_tag(tag: &str) -> R<String> {
    let tag = tag.trim().to_ascii_lowercase().replace('_', "-");
    if !is_valid_rfc5646(&tag) {
        return Err("Use an RFC 5646 subtitle language tag such as en, spa or pt-BR".into());
    }
    Ok(tag)
}

pub(super) fn iso_code(tag: &str) -> R<[u8; 3]> {
    let base = tag.split('-').next().unwrap_or_default();
    // The movie stores an ISO 639-2 terminology code. Catalogs also use
    // two-letter and bibliographic forms. Keep regions in the track label.
    Ok(match base {
        "aa" => *b"aar",
        "ab" => *b"abk",
        "ae" => *b"ave",
        "af" => *b"afr",
        "ak" => *b"aka",
        "am" => *b"amh",
        "an" => *b"arg",
        "ar" => *b"ara",
        "as" => *b"asm",
        "av" => *b"ava",
        "ay" => *b"aym",
        "az" => *b"aze",
        "ba" => *b"bak",
        "be" => *b"bel",
        "bg" => *b"bul",
        "bh" => *b"bih",
        "bi" => *b"bis",
        "bm" => *b"bam",
        "bn" => *b"ben",
        "bo" | "tib" => *b"bod",
        "br" => *b"bre",
        "bs" => *b"bos",
        "ca" => *b"cat",
        "ce" => *b"che",
        "ch" => *b"cha",
        "co" => *b"cos",
        "cr" => *b"cre",
        "cs" | "cze" => *b"ces",
        "cu" => *b"chu",
        "cv" => *b"chv",
        "cy" | "wel" => *b"cym",
        "da" => *b"dan",
        "de" | "ger" => *b"deu",
        "dv" => *b"div",
        "dz" => *b"dzo",
        "ee" => *b"ewe",
        "el" | "gre" => *b"ell",
        "en" => *b"eng",
        "eo" => *b"epo",
        "es" => *b"spa",
        "et" => *b"est",
        "eu" | "baq" => *b"eus",
        "fa" | "per" => *b"fas",
        "ff" => *b"ful",
        "fi" => *b"fin",
        "fj" => *b"fij",
        "fo" => *b"fao",
        "fr" | "fre" => *b"fra",
        "fy" => *b"fry",
        "ga" => *b"gle",
        "gd" => *b"gla",
        "gl" => *b"glg",
        "gn" => *b"grn",
        "gu" => *b"guj",
        "gv" => *b"glv",
        "ha" => *b"hau",
        "he" => *b"heb",
        "hi" => *b"hin",
        "ho" => *b"hmo",
        "hr" => *b"hrv",
        "ht" => *b"hat",
        "hu" => *b"hun",
        "hy" | "arm" => *b"hye",
        "hz" => *b"her",
        "ia" => *b"ina",
        "id" => *b"ind",
        "ie" => *b"ile",
        "ig" => *b"ibo",
        "ii" => *b"iii",
        "ik" => *b"ipk",
        "io" => *b"ido",
        "is" | "ice" => *b"isl",
        "it" => *b"ita",
        "iu" => *b"iku",
        "ja" => *b"jpn",
        "jv" => *b"jav",
        "ka" | "geo" => *b"kat",
        "kg" => *b"kon",
        "ki" => *b"kik",
        "kj" => *b"kua",
        "kk" => *b"kaz",
        "kl" => *b"kal",
        "km" => *b"khm",
        "kn" => *b"kan",
        "ko" => *b"kor",
        "kr" => *b"kau",
        "ks" => *b"kas",
        "ku" => *b"kur",
        "kv" => *b"kom",
        "kw" => *b"cor",
        "ky" => *b"kir",
        "la" => *b"lat",
        "lb" => *b"ltz",
        "lg" => *b"lug",
        "li" => *b"lim",
        "ln" => *b"lin",
        "lo" => *b"lao",
        "lt" => *b"lit",
        "lu" => *b"lub",
        "lv" => *b"lav",
        "mg" => *b"mlg",
        "mh" => *b"mah",
        "mi" | "mao" => *b"mri",
        "mk" | "mac" => *b"mkd",
        "ml" => *b"mal",
        "mn" => *b"mon",
        "mr" => *b"mar",
        "ms" | "may" => *b"msa",
        "mt" => *b"mlt",
        "my" | "bur" => *b"mya",
        "na" => *b"nau",
        "nb" => *b"nob",
        "nd" => *b"nde",
        "ne" => *b"nep",
        "ng" => *b"ndo",
        "nl" | "dut" => *b"nld",
        "nn" => *b"nno",
        "no" => *b"nor",
        "nr" => *b"nbl",
        "nv" => *b"nav",
        "ny" => *b"nya",
        "oc" => *b"oci",
        "oj" => *b"oji",
        "om" => *b"orm",
        "or" => *b"ori",
        "os" => *b"oss",
        "pa" => *b"pan",
        "pi" => *b"pli",
        "pl" => *b"pol",
        "ps" => *b"pus",
        "pt" => *b"por",
        "qu" => *b"que",
        "rm" => *b"roh",
        "rn" => *b"run",
        "ro" | "rum" => *b"ron",
        "ru" => *b"rus",
        "rw" => *b"kin",
        "sa" => *b"san",
        "sc" => *b"srd",
        "sd" => *b"snd",
        "se" => *b"sme",
        "sg" => *b"sag",
        "si" => *b"sin",
        "sk" | "slo" => *b"slk",
        "sl" => *b"slv",
        "sm" => *b"smo",
        "sn" => *b"sna",
        "so" => *b"som",
        "sq" | "alb" => *b"sqi",
        "sr" => *b"srp",
        "ss" => *b"ssw",
        "st" => *b"sot",
        "su" => *b"sun",
        "sv" => *b"swe",
        "sw" => *b"swa",
        "ta" => *b"tam",
        "te" => *b"tel",
        "tg" => *b"tgk",
        "th" => *b"tha",
        "ti" => *b"tir",
        "tk" => *b"tuk",
        "tl" => *b"tgl",
        "tn" => *b"tsn",
        "to" => *b"ton",
        "tr" => *b"tur",
        "ts" => *b"tso",
        "tt" => *b"tat",
        "tw" => *b"twi",
        "ty" => *b"tah",
        "ug" => *b"uig",
        "uk" => *b"ukr",
        "ur" => *b"urd",
        "uz" => *b"uzb",
        "ve" => *b"ven",
        "vi" => *b"vie",
        "vo" => *b"vol",
        "wa" => *b"wln",
        "wo" => *b"wol",
        "xh" => *b"xho",
        "yi" => *b"yid",
        "yo" => *b"yor",
        "za" => *b"zha",
        "zh" | "chi" => *b"zho",
        "zu" => *b"zul",
        _ => base
            .as_bytes()
            .try_into()
            .map_err(|_| "Use a three-letter language code for this embedded track")?,
    })
}

pub(super) fn same_language(request: &str, candidate: &str) -> bool {
    let (base, variant) = request.split_once('-').unwrap_or((request, ""));
    let (other, other_variant) = candidate.split_once('-').unwrap_or((candidate, ""));
    (variant.is_empty() || variant == other_variant)
        && (base == other || iso_code(base).is_ok_and(|code| iso_code(other) == Ok(code)))
}
