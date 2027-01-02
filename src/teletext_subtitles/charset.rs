//! System B character positions (EN 300 706, tables 32–46).
//! The seven-bit designation combines the region and national option.

pub(super) fn designation(language: &str) -> Option<u8> {
    Some(match language {
        "eng" | "english" | "latin" => 0,
        "deu" | "ger" | "german" => 1,
        "swe" | "fin" | "hun" | "swedish" => 2,
        "ita" | "italian" => 3,
        "fra" | "fre" | "french" => 4,
        "por" | "spa" | "spanish" => 5,
        "ces" | "cze" | "slk" | "slo" | "czech" => 6,
        "pol" | "polish" => 8,
        "tur" | "turkish" => 22,
        "hrv" | "slv" | "croatian" => 29,
        "ron" | "rum" | "romanian" => 31,
        "srp" | "serbian" => 32,
        "est" | "estonian" => 34,
        "lav" | "lit" | "latvian" => 35,
        "rus" | "bul" | "russian" | "cyrillic" => 36,
        "ukr" | "ukrainian" => 37,
        "ell" | "gre" | "greek" => 55,
        "ara" | "arabic" => 71,
        "heb" | "hebrew" => 85,
        _ => return None,
    })
}

pub(super) fn resolve(
    override_set: Option<u8>,
    page: Option<u8>,
    magazine: Option<u8>,
    national: u8,
    language: &str,
) -> u8 {
    if let Some(set) = override_set.or(page) {
        return set;
    }
    if let Some(set) = magazine {
        return set & !7 | national;
    }
    // In the absence of enhancement packets use the language to resolve
    // ambiguous regions. Within Western Europe the header takes precedence.
    match designation(language) {
        Some(set) if set >= 8 => set,
        _ => national,
    }
}

fn slot(chars: &str, index: u8) -> char {
    chars.chars().nth(index as usize).unwrap_or('�')
}

fn national_set(set: u8) -> &'static str {
    match set {
        0 | 16 | 64 => "£$@←½→↑#—¼‖¾÷",
        1 | 9 | 17 | 33 => "#$§ÄÖÜ^_°äöüß",
        2 | 10 | 18 => "#¤ÉÄÖÅÜ_éäöåü",
        3 | 11 | 19 => "£$é°ç→↑#ùàòèì",
        4 | 12 | 20 | 68 => "éïàëêùî#èâôûç",
        5 | 21 => "ç$¡áéíóú¿üñèà",
        6 | 14 | 38 => "#ůčťžýířéáěúš",
        8 => "#ńąŻŚŁćóężśłź",
        22 | 54 => "₺ğİŞÖÇÜĞışöçü",
        29 => "#ËČĆŽĐŠëčćžđš",
        31 => "#¤ŢÂŞĂÎıţâşăî",
        34 => "#õŠÄÖŽÜÕšäöžü",
        35 => "#$ŠėęŽčūšąųžį",
        _ => "#¤@[\\]^_\u{60}{|}~",
    }
}

pub(super) fn primary(set: u8, code: u8, national: bool) -> char {
    let special = match set {
        32 if code >= 64 => slot(
            "ЧАБЦДЕФГХИЈКЛМНОПЌРСТУВЃЉЊЗЋЖЂШЏчабцдефгхијклмнопќрстувѓљњзћжђш■",
            code - 64,
        ),
        36 if code >= 64 => slot(
            "ЮАБЦДЕФГХИЙКЛМНОПЯРСТУЖВЬЪЗШЭЩЧЫюабцдефгхийклмнопярстужвьъзшэщч■",
            code - 64,
        ),
        37 if code >= 64 => slot(
            "ЮАБЦДЕФГХИЙКЛМНОПЯРСТУЖВЬІЗШЄЩЧЇюабцдефгхийклмнопярстужвьізшєщч■",
            code - 64,
        ),
        36 if code == 38 => 'ы',
        37 if code == 38 => 'ї',
        55 if code >= 64 => slot(
            "ΐΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡ΄ΣΤΥΦΧΨΩΪΫάέήίΰαβγδεζηθικλμνξοπρςστυφχψωϊϋόύώ■",
            code - 64,
        ),
        55 if code == 60 => '«',
        55 if code == 62 => '»',
        85 if code >= 96 => slot("אבגדהוזחטיךכלםמןנסעףפץצקרשת₪‖¾÷■", code - 96),
        85 if code >= 91 => slot("←½→↑#", code - 91),
        71 | 87 => match code {
            0x26 => 'ى',
            0x27 => 'ي',
            0x28 => ')',
            0x29 => '(',
            0x3c => '>',
            0x3e => '<',
            0x3f => '؟',
            64..=127 => slot(
                "ةءببتتاابتتثجحخدذرزسشصضطظعغثجحخ#ـفقكلمنهوىيثجحخيىعغففققكللممننﻻ■",
                code - 64,
            ),
            _ => code as char,
        },
        32 | 36 | 37 | 55 | 85 => code as char,
        _ => {
            if let Some(i) = b"#$@[\\]^_\x60{|}~".iter().position(|&c| c == code) {
                slot(national_set(if national { set } else { 127 }), i as u8)
            } else if code == 127 {
                '■'
            } else {
                code as char
            }
        }
    };
    special
}

fn supplementary(set: u8, code: u8) -> char {
    let table = match set {
        32 | 36 | 37 => " ¡¢£$¥ § ‘“«←↑→↓°±²³×µ¶·÷’”»¼½¾¿ \u{300}\u{301}\u{302}\u{303}\u{304}\u{306}\u{307}\u{308}\u{323}\u{30a}\u{327}\u{332}\u{30b}\u{328}\u{30c}—¹®©™♪€‰αŁłß⅛⅜⅝⅞D FGIJKLNQRSUVWZcefgijklnqrsuvwz",
        55 => " ab£ehi§:‘“k←↑→↓°±²³xmnp÷’”t¼½¾x \u{300}\u{301}\u{302}\u{303}\u{304}\u{306}\u{307}\u{308}\u{323}\u{30a}\u{327}\u{332}\u{30b}\u{328}\u{30c}?¹®©™♪€‰αΙΥΩ⅛⅜⅝⅞CDFGJLQRSUVWYZΆΉcdfgjlqrsuvwyzΈ■",
        64 | 68 | 71 | 85 | 87 => " ءآأؤإئئييجبيبتث٠١٢٣٤٥٦٧٨٩غعﻻهههàABCDEFGHIJKLMNOPQRSTUVWXYZëêùî#éabcdefghijklmnopqrstuvwxyzâôûç ",
        _ => " ¡¢£$¥#§¤‘“«←↑→↓°±²³×µ¶·÷’”»¼½¾¿ \u{300}\u{301}\u{302}\u{303}\u{304}\u{306}\u{307}\u{308}\u{323}\u{30a}\u{327}\u{332}\u{30b}\u{328}\u{30c}—¹®©™♪€‰α   ⅛⅜⅝⅞ΩÆĐªĦ ĲĿŁØŒºÞŦŊŉĸæđðħıĳŀłøœßþŧŋ■",
    };
    slot(table, code - 32)
}

// EN 300 706 sends cells in screen order. Unicode subtitle readers apply
// their own bidirectional layout, so store RTL lines in reading order while
// keeping numbers and embedded Latin names in their original order.
pub(super) fn is_rtl_char(c: char) -> bool {
    matches!(c, 'א'..='ת' | 'ء'..='ي' | 'ﻻ')
}

pub(super) fn reorder_styled<T: Copy>(cells: &[(String, T)]) -> (Vec<(String, T)>, bool) {
    if !cells.iter().any(|(s, _)| s.chars().any(is_rtl_char)) {
        return (cells.to_vec(), false);
    }
    let mut ordered: Vec<(String, T)> = cells.iter().rev().cloned().collect();
    for run in ordered.split_mut(|(s, _)| s.chars().any(is_rtl_char)) {
        let Some(first) = run
            .iter()
            .position(|(s, _)| s.chars().any(char::is_alphanumeric))
        else {
            continue;
        };
        let last = run
            .iter()
            .rposition(|(s, _)| s.chars().any(char::is_alphanumeric))
            .unwrap();
        run[first..=last].reverse();
    }
    for (text, _) in &mut ordered {
        let mut mapped = String::with_capacity(text.len());
        for c in text.chars() {
            match c {
                '(' => mapped.push(')'),
                ')' => mapped.push('('),
                '<' => mapped.push('>'),
                '>' => mapped.push('<'),
                'ﻻ' => mapped.push_str("لا"),
                _ => mapped.push(c),
            }
        }
        *text = mapped;
    }
    (ordered, true)
}

// Combine common pairs directly. Retain an unlisted accent as a Unicode
// combining mark rather than losing it when converting to plain text.
fn accent(base: char, mode: u8) -> (char, Option<char>) {
    let (letters, composed) = match mode {
        1 => ("AEIOUaeiou", "ÀÈÌÒÙàèìòù"),
        2 => ("ACEILNORSUYZaceilnorsuyz", "ÁĆÉÍĹŃÓŔŚÚÝŹáćéíĺńóŕśúýź"),
        3 => ("ACEGHIJOSUWYaceghijosuwy", "ÂĈÊĜĤÎĴÔŜÛŴŶâĉêĝĥîĵôŝûŵŷ"),
        4 => ("AINOUainou", "ÃĨÑÕŨãĩñõũ"),
        5 => ("AEIOUaeiou", "ĀĒĪŌŪāēīōū"),
        6 => ("AGUagu", "ĂĞŬăğŭ"),
        7 => ("CEGIZcegz", "ĊĖĠİŻċėġż"),
        8 => ("AEIOUYaeiouy", "ÄËÏÖÜŸäëïöüÿ"),
        10 => ("AUau", "ÅŮåů"),
        11 => ("CGKLNRSTcgklnrst", "ÇĢĶĻŅŖŞŢçģķļņŗşţ"),
        13 => ("OUou", "ŐŰőű"),
        14 => ("AEIUaeiu", "ĄĘĮŲąęįų"),
        15 => ("CDELNRSTZcdelnrstz", "ČĎĚĽŇŘŠŤŽčďěľňřšťž"),
        _ => ("", ""),
    };
    if let Some(i) = letters.chars().position(|c| c == base) {
        (slot(composed, i as u8), None)
    } else {
        (base, Some(supplementary(0, 64 + mode)))
    }
}

pub(super) fn replacement(set: u8, mode: u8, data: u8) -> (char, Option<char>) {
    if mode == 15 {
        return (supplementary(set, data), None);
    }
    if mode == 16 && data == 42 {
        return ('@', None);
    }
    let base = primary(set, data, false);
    if mode > 16 {
        accent(base, mode - 16)
    } else {
        (base, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn national_options_and_multilingual_tables_cover_transmitted_cells() {
        for (set, expected) in [
            (1, 'Ä'),
            (2, 'Ä'),
            (4, 'ë'),
            (5, 'á'),
            (8, 'Ż'),
            (22, 'Ş'),
            (34, 'Ä'),
        ] {
            assert_eq!(primary(set, 91, true), expected);
        }
        for set in [0, 32, 36, 37, 55, 71, 85] {
            assert_eq!(primary(set, 127, true), '■');
            for byte in 32..=127 {
                assert_ne!(supplementary(set, byte), '�', "{set} {byte}");
            }
        }
        assert_eq!(replacement(0, 18, 101), ('é', None));
        assert_eq!(replacement(0, 31, 83), ('Š', None));
        assert_eq!(replacement(0, 15, 0x7a), ('œ', None));
        assert_eq!(primary(32, 0x51, true), 'Ќ');
        assert_eq!(primary(32, 0x71, true), 'ќ');
        assert_eq!(replacement(71, 15, 0x2a), ('ج', None));
    }
}
