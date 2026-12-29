//! The language profiles the recognizer reads.
//!
//! A language chooses two things: the script the characters come from, and
//! the word list the repair step uses when a word is read with low confidence.
//! The word list of a language that has none of its own is the shared Latin
//! list, which is made of words that carry across the Latin languages.

use super::font::Script;

/// The common words of the Latin script, used by every Latin language that has
/// no list of its own.
const LATIN_WORDS: &[&str] = &[
    "a", "all", "am", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "come", "could",
    "did", "do", "does", "for", "from", "get", "go", "good", "had", "has", "have", "he", "her", "here",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "know", "like", "look",
    "make", "me", "more", "my", "no", "not", "now", "of", "on", "one", "only", "or", "other", "our",
    "out", "over", "people", "said", "say", "see", "she", "so", "some", "take", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "think", "this", "time", "to", "two", "up", "us",
    "was", "way", "we", "well", "were", "what", "when", "which", "who", "will", "with", "would", "you",
    "your",
];

/// The common words of the English language.
const ENGLISH_WORDS: &[&str] = &[
    "a", "about", "after", "again", "against", "all", "also", "always", "am", "an", "and",
    "another", "any", "anything", "are", "around", "as", "at", "audio", "away", "back", "be",
    "because", "been", "before", "being", "best", "better", "between", "big", "both", "bring",
    "but", "by", "call", "came", "can", "cannot", "chapter", "check", "clear", "close", "come",
    "could", "dark", "day", "did", "different", "do", "does", "done", "door", "down", "each",
    "end", "enough", "even", "evening", "ever", "every", "eyes", "face", "far", "fast", "feel",
    "find", "fine", "finish", "fire", "first", "follow", "for", "found", "frame", "friend",
    "from", "full", "get", "give", "go", "going", "good", "goodbye", "got", "great", "group",
    "had", "hand", "hard", "has", "have", "he", "head", "hear", "hello", "help", "her", "here",
    "high", "him", "his", "hold", "home", "hope", "house", "how", "i", "if", "in", "inside",
    "into", "is", "it", "its", "just", "keep", "kind", "knew", "know", "last", "late", "leave",
    "left", "let", "life", "light", "like", "line", "listen", "little", "live", "long", "look",
    "lost", "love", "made", "make", "man", "many", "may", "me", "mean", "men", "might", "mind",
    "minute", "moment", "money", "more", "morning", "most", "move", "movie", "much", "must",
    "my", "name", "near", "need", "never", "new", "next", "nice", "night", "no", "not",
    "nothing", "now", "number", "of", "off", "often", "okay", "old", "on", "once", "one", "only",
    "open", "or", "other", "our", "out", "outside", "over", "own", "part", "people", "place",
    "play", "please", "point", "quick", "quiet", "ready", "real", "really", "remember", "right",
    "room", "run", "said", "same", "saw", "say", "scene", "second", "see", "seem", "set", "she",
    "should", "show", "side", "since", "small", "so", "some", "something", "soon", "sorry",
    "sound", "speak", "start", "stay", "still", "stop", "story", "subtitle", "subtitles", "such",
    "sure", "take", "talk", "tell", "text", "than", "thank", "thanks", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "think", "third", "this", "those",
    "though", "thought", "three", "through", "time", "to", "today", "together", "told",
    "tomorrow", "tonight", "too", "took", "top", "toward", "track", "true", "try", "turn", "two",
    "under", "understand", "until", "up", "upon", "us", "use", "very", "video", "voice", "wait",
    "walk", "want", "was", "watch", "water", "way", "we", "welcome", "well", "went", "were",
    "what", "when", "where", "which", "while", "who", "whole", "why", "will", "with", "without",
    "woman", "word", "words", "work", "world", "would", "write", "wrong", "year", "yes", "yet",
    "you", "young", "your",
];

/// The common words of the French language.
const FRENCH_WORDS: &[&str] = &[
    "alors", "avec", "avoir", "bonjour", "comme", "comment", "dans", "depuis", "des", "dire", "elle",
    "elles", "encore", "est", "etre", "faire", "fois", "ici", "il", "ils", "je", "jour", "la", "le",
    "les", "leur", "lui", "mais", "me", "mes", "moi", "mon", "ne", "nos", "notre", "nous", "on", "ou",
    "par", "pas", "plus", "pour", "quand", "que", "qui", "sa", "se", "ses", "son", "sur", "ta", "te",
    "tes", "toi", "ton", "tu", "un", "une", "vos", "votre", "vous",
];

/// The common words of the German language.
const GERMAN_WORDS: &[&str] = &[
    "aber", "alle", "auch", "auf", "aus", "bei", "bin", "bis", "das", "dem", "den", "der", "des",
    "die", "doch", "ein", "eine", "einer", "es", "für", "hat", "ich", "ihr", "im", "in", "ist", "ja",
    "jetzt", "kann", "man", "mein", "mit", "nach", "nicht", "noch", "nur", "oder", "sein", "sich",
    "sie", "sind", "so", "über", "und", "uns", "von", "vor", "war", "was", "wenn", "werden", "wie",
    "wir", "wird", "zu", "zum", "zur",
];

/// The common words of the Spanish language.
const SPANISH_WORDS: &[&str] = &[
    "a", "al", "como", "con", "cuando", "de", "del", "desde", "el", "ella", "ellos", "en", "entre",
    "es", "esta", "este", "ha", "hasta", "la", "las", "le", "lo", "los", "más", "me", "mi", "mucho",
    "muy", "no", "nos", "o", "para", "pero", "por", "que", "se", "sin", "sobre", "su", "sus", "también",
    "te", "tiene", "todo", "tu", "un", "una", "y", "ya",
];

/// The common words of the Italian language.
const ITALIAN_WORDS: &[&str] = &[
    "a", "al", "anche", "che", "chi", "come", "con", "da", "dal", "dei", "del", "di", "e", "è", "gli",
    "ha", "hanno", "ho", "i", "il", "in", "io", "la", "le", "lei", "lo", "ma", "mi", "ne", "non",
    "o", "per", "perché", "più", "quando", "quella", "quello", "se", "si", "sono", "su", "sul", "tra",
    "tu", "un", "una", "voi",
];

/// The common words of the Portuguese language.
const PORTUGUESE_WORDS: &[&str] = &[
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e", "é", "ela", "ele",
    "em", "entre", "essa", "esse", "esta", "este", "eu", "foi", "há", "isso", "isto", "já", "lhe",
    "mais", "mas", "me", "mesmo", "meu", "muito", "na", "não", "nas", "no", "nos", "nós", "o", "os",
    "ou", "para", "pela", "pelo", "por", "que", "se", "sem", "ser", "seu", "sua", "são", "também",
    "te", "tem", "ter", "tu", "um", "uma", "você",
];

/// The common words of the Dutch language.
const DUTCH_WORDS: &[&str] = &[
    "aan", "al", "als", "bij", "dat", "de", "der", "die", "dit", "door", "een", "en", "er", "ge",
    "geen", "haar", "had", "heb", "het", "hij", "hoe", "ik", "in", "is", "je", "kan", "maar", "me",
    "meer", "met", "mij", "na", "naar", "niet", "nog", "nu", "of", "om", "ons", "ook", "op", "over",
    "te", "tot", "uit", "van", "voor", "waren", "was", "wat", "we", "wel", "werd", "wij", "worden",
    "zal", "ze", "zij", "zijn", "zo",
];

/// The common words of the Russian language.
const RUSSIAN_WORDS: &[&str] = &[
    "а", "без", "бы", "был", "была", "было", "были", "в", "вам", "вас", "ведь", "вдруг", "вот",
    "все", "всегда", "всего", "вы", "где", "да", "даже", "для", "до", "другой", "его", "ее", "если",
    "есть", "еще", "же", "за", "здесь", "и", "из", "или", "им", "иногда", "их", "к", "как", "какой",
    "когда", "конечно", "кто", "куда", "ли", "лучше", "между", "меня", "мне", "много", "может", "может",
    "быть", "мой", "моя", "мы", "на", "над", "надо", "наконец", "нас", "не", "него", "нее", "неё",
    "нет", "ни", "нибудь", "никогда", "ним", "ничего", "но", "ну", "о", "об", "однако", "он", "она",
    "они", "опять", "от", "перед", "по", "под", "после", "потом", "потому", "почти", "при", "про",
    "раз", "разве", "с", "сам", "свою", "себе", "себя", "сейчас", "со", "совсем", "так", "такой",
    "там", "тебя", "тем", "то", "тогда", "того", "тоже", "только", "том", "ты", "у", "уж", "уже",
    "хорошо", "хоть", "чего", "чей", "чем", "чему", "через", "что", "чтобы", "чуть", "эти", "это",
    "этого", "этой", "этом", "этот", "я",
];

/// One language the recognizer reads.
#[derive(Clone, Debug)]
pub struct Profile {
    /// The language tag, in the three-letter form the player shows.
    pub tag: String,
    /// The script the characters come from.
    pub script: Script,
    /// The word list the repair step uses.
    pub lexicon: &'static [&'static str],
}

/// One language the operation offers, before the tag is taken from the caller.
struct Entry {
    tag: &'static str,
    script: Script,
    lexicon: &'static [&'static str],
}

/// The language profiles the operation offers.
const PROFILES: &[Entry] = &[
    Entry {
        tag: "eng",
        script: Script::Latin,
        lexicon: ENGLISH_WORDS,
    },
    Entry {
        tag: "fra",
        script: Script::Latin,
        lexicon: FRENCH_WORDS,
    },
    Entry {
        tag: "deu",
        script: Script::Latin,
        lexicon: GERMAN_WORDS,
    },
    Entry {
        tag: "spa",
        script: Script::Latin,
        lexicon: SPANISH_WORDS,
    },
    Entry {
        tag: "ita",
        script: Script::Latin,
        lexicon: ITALIAN_WORDS,
    },
    Entry {
        tag: "por",
        script: Script::Latin,
        lexicon: PORTUGUESE_WORDS,
    },
    Entry {
        tag: "nld",
        script: Script::Latin,
        lexicon: DUTCH_WORDS,
    },
    Entry {
        tag: "rus",
        script: Script::Cyrillic,
        lexicon: RUSSIAN_WORDS,
    },
    Entry {
        tag: "ukr",
        script: Script::Cyrillic,
        lexicon: RUSSIAN_WORDS,
    },
    Entry {
        tag: "bul",
        script: Script::Cyrillic,
        lexicon: RUSSIAN_WORDS,
    },
];

/// The language profiles that share the Latin word list.
const LATIN_SHARED: &[&str] = &[
    "cat", "ces", "dan", "est", "fin", "hun", "isl", "lav", "lit", "nor", "pol", "ron", "slk", "swe",
    "tur",
];

/// The profile of a language tag.
///
/// A tag that names a language without a word list of its own keeps the script
/// it is written in and takes the shared Latin word list.
pub fn profile(tag: &str) -> Option<Profile> {
    let tag = tag.trim().to_ascii_lowercase();
    if let Some(found) = PROFILES.iter().find(|profile| profile.tag == tag) {
        return Some(Profile {
            tag: tag.clone(),
            script: found.script,
            lexicon: found.lexicon,
        });
    }
    if LATIN_SHARED.contains(&tag.as_str()) {
        return Some(Profile {
            tag,
            script: Script::Latin,
            lexicon: LATIN_WORDS,
        });
    }
    None
}

/// The language tags the operation accepts.
pub fn tags() -> Vec<&'static str> {
    let mut all: Vec<&'static str> = PROFILES.iter().map(|profile| profile.tag).collect();
    all.extend_from_slice(LATIN_SHARED);
    all.sort_unstable();
    all
}

/// Whether a word is one the language's word list holds.
pub fn in_lexicon(lexicon: &[&str], word: &str) -> bool {
    lexicon.iter().any(|held| *held == word)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_known_language_has_a_profile() {
        let english = profile("eng").expect("English has a profile");
        assert_eq!(english.tag, "eng");
        assert_eq!(english.script, Script::Latin);
        let russian = profile("rus").expect("Russian has a profile");
        assert_eq!(russian.script, Script::Cyrillic);
    }

    #[test]
    fn an_unknown_language_has_no_profile() {
        assert!(profile("zzz").is_none());
    }

    #[test]
    fn a_shared_language_keeps_its_script() {
        let polish = profile("pol").expect("Polish has a profile");
        assert_eq!(polish.script, Script::Latin);
    }

    #[test]
    fn the_word_list_finds_a_word() {
        let english = profile("eng").unwrap();
        assert!(in_lexicon(english.lexicon, "people"));
        assert!(!in_lexicon(english.lexicon, "xyzzy"));
    }
}
