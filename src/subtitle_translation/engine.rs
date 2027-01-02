//! The deterministic offline translation engine.
//!
//! Cue text is segmented into markup tags, words and gaps. Phrase entries
//! (up to `MAX_PHRASE_WORDS` consecutive words joined by single spaces)
//! match before single words, the glossary overrides the dictionary, and
//! the case pattern of the source is preserved. Anything the vocabulary
//! does not cover is kept verbatim and reported as untranslated so the
//! operation can flag it for review.

use std::collections::{HashMap, HashSet};

use crate::captions_engine::Cue;

use super::dictionary::Entry;
use super::MAX_PHRASE_WORDS;

/// The primary subtag of a language tag, lowercased. Dictionary matching
/// treats `pt` and `pt-BR` as the same language.
pub fn base_language(tag: &str) -> String {
    tag.split('-')
        .next()
        .unwrap_or(tag)
        .to_ascii_lowercase()
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Token {
    /// A `<...>` tag, kept byte-for-byte.
    Markup(String),
    /// An alphabetic run; internal apostrophes and hyphens belong to it.
    Word(String),
    /// Everything else: whitespace and punctuation.
    Gap(String),
}

/// Split text without markup into word and gap runs.
pub(super) fn split_words(tokens: &mut Vec<Token>, text: &str) {
    let mut word = String::new();
    let mut gap = String::new();
    for c in text.chars() {
        let continues_word = c.is_alphanumeric()
            || ((c == '\'' || c == '-') && word.chars().any(|c| c.is_alphanumeric()));
        if continues_word {
            if !gap.is_empty() {
                tokens.push(Token::Gap(std::mem::take(&mut gap)));
            }
            word.push(c);
        } else {
            if !word.is_empty() {
                // Trailing apostrophes and hyphens belong to the gap, not
                // the word, so "friends'" translates "friend" and keeps the
                // apostrophe.
                let trimmed = word.trim_end_matches(['\'', '-']);
                if trimmed.is_empty() {
                    gap.push_str(&word);
                } else {
                    tokens.push(Token::Word(trimmed.to_owned()));
                    if trimmed.len() != word.len() {
                        gap.push_str(&word[trimmed.len()..]);
                    }
                }
                word.clear();
            }
            gap.push(c);
        }
    }
    if !word.is_empty() {
        tokens.push(Token::Word(word));
    }
    if !gap.is_empty() {
        tokens.push(Token::Gap(gap));
    }
}

pub(super) fn tokenize(text: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut rest = text;
    loop {
        let cut = rest.find('<').unwrap_or(rest.len());
        if cut > 0 {
            split_words(&mut tokens, &rest[..cut]);
        }
        rest = &rest[cut..];
        if rest.is_empty() {
            break;
        }
        match rest.find('>') {
            Some(end) => {
                tokens.push(Token::Markup(rest[..=end].to_owned()));
                rest = &rest[end + 1..];
            }
            None => {
                split_words(&mut tokens, rest);
                break;
            }
        }
    }
    tokens
}

/// The vocabulary for one language pair.
pub struct Lexicon {
    /// Lowercased source text (one word or a phrase) mapped to its target.
    map: HashMap<String, String>,
}

impl Lexicon {
    /// Keep only the entries for the requested language pair. Glossary
    /// entries are applied after dictionary entries and override them.
    pub fn build(entries: &[Entry], glossary: &[Entry], source: &str, target: &str) -> Lexicon {
        let from = base_language(source);
        let to = base_language(target);
        let mut map = HashMap::new();
        for entry in entries.iter().chain(glossary.iter()) {
            if base_language(&entry.source_language) == from
                && base_language(&entry.target_language) == to
            {
                map.insert(entry.source.to_lowercase(), entry.target.clone());
            }
        }
        Lexicon { map }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Render the target keeping the source case pattern: ALL CAPS becomes
/// upper case, a capitalized word keeps its capital, everything else uses
/// the dictionary form as stored (German nouns stay capitalized).
fn apply_case(source: &str, target: &str) -> String {
    let letters: Vec<char> = source.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.is_empty() {
        return target.to_owned();
    }
    if letters.iter().all(|c| c.is_uppercase()) {
        return target.to_uppercase();
    }
    if source.chars().next().is_some_and(|c| c.is_uppercase()) {
        let mut chars = target.chars();
        return match chars.next() {
            Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            None => target.to_owned(),
        };
    }
    target.to_owned()
}

pub struct CueText {
    pub text: String,
    /// Words kept verbatim because the vocabulary does not cover them.
    pub untranslated: Vec<String>,
    /// Number of source words covered by dictionary or glossary matches.
    pub translated_words: usize,
    pub flagged: bool,
}

pub fn translate_cue(text: &str, lexicon: &Lexicon) -> CueText {
    let tokens = tokenize(text);
    let mut out = String::with_capacity(text.len());
    let mut untranslated = Vec::new();
    let mut translated_words = 0usize;
    let mut index = 0;
    while index < tokens.len() {
        match &tokens[index] {
            Token::Markup(tag) => {
                out.push_str(tag);
                index += 1;
            }
            Token::Gap(gap) => {
                out.push_str(gap);
                index += 1;
            }
            Token::Word(word) => {
                // Word positions reachable from this one through single
                // spaces; phrases match prefixes of this run, longest first.
                let mut run = vec![index];
                let mut next = index + 1;
                while next + 1 < tokens.len() {
                    match (&tokens[next], tokens.get(next + 1)) {
                        (Token::Gap(gap), Some(Token::Word(_))) if gap == " " => {
                            run.push(next + 1);
                            next += 2;
                        }
                        _ => break,
                    }
                }
                let longest = run.len().min(MAX_PHRASE_WORDS);
                let mut matched = false;
                for length in (1..=longest).rev() {
                    let key = run[..length]
                        .iter()
                        .map(|&position| match &tokens[position] {
                            Token::Word(word) => word.to_lowercase(),
                            _ => String::new(),
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    let Some(target) = lexicon.map.get(&key) else {
                        continue;
                    };
                    out.push_str(&apply_case(word, target));
                    translated_words += length;
                    index = run[length - 1] + 1;
                    matched = true;
                    break;
                }
                if !matched {
                    out.push_str(word);
                    if word.chars().any(|c| c.is_alphabetic()) {
                        untranslated.push(word.clone());
                    }
                    index += 1;
                }
            }
        }
    }
    let flagged = !untranslated.is_empty();
    CueText {
        text: out,
        untranslated,
        translated_words,
        flagged,
    }
}

/// Count vocabulary hits per language across the cues and return the best
/// matching language, or `und` when nothing is recognized.
pub fn guess_language(cues: &[Cue], entries: &[Entry]) -> String {
    let mut vocabulary: HashMap<String, HashSet<String>> = HashMap::new();
    for entry in entries {
        let language = base_language(&entry.source_language);
        vocabulary
            .entry(language)
            .or_default()
            .insert(entry.source.to_lowercase());
    }
    let mut hits: HashMap<String, usize> = HashMap::new();
    for cue in cues {
        for token in tokenize(&cue.text) {
            let Token::Word(word) = token else {
                continue;
            };
            if !word.chars().any(|c| c.is_alphabetic()) {
                continue;
            }
            let lower = word.to_lowercase();
            for (language, words) in &vocabulary {
                if words.contains(&lower) {
                    *hits.entry(language.clone()).or_default() += 1;
                }
            }
        }
    }
    hits.into_iter()
        .filter(|(_, count)| *count > 0)
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(language, _)| language)
        .unwrap_or_else(|| "und".to_owned())
}