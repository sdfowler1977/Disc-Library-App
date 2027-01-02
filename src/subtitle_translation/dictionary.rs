//! Bilingual dictionaries and glossaries for the deterministic engine.
//!
//! Both are plain JSON documents the user can edit with any tool:
//!
//! ```json
//! {
//!   "version": 1,
//!   "entries": [
//!     {
//!       "source_language": "en",
//!       "target_language": "fr",
//!       "source": "hello",
//!       "target": "bonjour"
//!     }
//!   ]
//! }
//! ```
//!
//! The default dictionary location is seeded with the small built-in
//! vocabulary below the first time the operation needs it, so a fresh
//! install translates offline without any setup. A user-specified path is
//! never seeded; it must already exist.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value as V};

use super::engine::base_language;
use super::language_tag;
use super::R;

/// One bilingual mapping. `source` and `target` may be single words or whole
/// phrases; phrase entries match before single words in the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub source_language: String,
    pub target_language: String,
    pub source: String,
    pub target: String,
}

/// The loaded dictionary and glossary for one operation.
#[derive(Debug)]
pub struct Dictionaries {
    pub entries: Vec<Entry>,
    pub glossary: Vec<Entry>,
    pub dictionary_path: PathBuf,
    pub glossary_path: PathBuf,
    /// True when a missing default dictionary file was created from the built-ins.
    pub dictionary_seeded: bool,
    /// True when a missing default glossary file was created as an empty document.
    pub glossary_seeded: bool,
}

impl Dictionaries {
    fn summary(&self, path: &Path, entries: &[Entry], seeded: bool) -> V {
        json!({
            "path": path.display().to_string(),
            "entries": entries.len(),
            "seeded": seeded,
        })
    }

    pub fn dictionary_summary(&self) -> V {
        self.summary(&self.dictionary_path, &self.entries, self.dictionary_seeded)
    }

    pub fn glossary_summary(&self) -> V {
        self.summary(&self.glossary_path, &self.glossary, self.glossary_seeded)
    }

    /// Distinct languages covered by the loaded dictionary and glossary.
    pub fn supported_languages(&self) -> Vec<String> {
        let mut languages = BTreeSet::new();
        for entry in self.entries.iter().chain(self.glossary.iter()) {
            languages.insert(base_language(&entry.source_language));
            languages.insert(base_language(&entry.target_language));
        }
        languages.into_iter().collect()
    }

    /// Distinct directed language pairs (`source->target`) covered by the
    /// loaded dictionary and glossary.
    pub fn supported_pairs(&self) -> Vec<String> {
        let mut pairs = BTreeSet::new();
        for entry in self.entries.iter().chain(self.glossary.iter()) {
            pairs.insert(format!(
                "{}->{}",
                base_language(&entry.source_language),
                base_language(&entry.target_language)
            ));
        }
        pairs.into_iter().collect()
    }

    /// Distinct languages the loaded dictionary and glossary cover.
    pub fn language_count(&self) -> usize {
        self.supported_languages().len()
    }
}

/// Load both documents. `seed_dictionary` and `seed_glossary` independently
/// allow missing default files to be seeded; the default dictionary seeds with
/// the built-in vocabulary and the default glossary seeds as an empty document.
/// User-specified paths pass `false` so missing custom files report an error.
pub fn load_all(
    dictionary_path: &Path,
    glossary_path: &Path,
    seed_dictionary: bool,
    seed_glossary: bool,
) -> R<Dictionaries> {
    let (entries, dictionary_seeded) = load_file(dictionary_path, seed_dictionary, seed_document())?;
    let (glossary, glossary_seeded) =
        load_glossary(glossary_path, seed_glossary)?;
    Ok(Dictionaries {
        entries,
        glossary,
        dictionary_path: dictionary_path.to_path_buf(),
        glossary_path: glossary_path.to_path_buf(),
        dictionary_seeded,
        glossary_seeded,
    })
}

fn empty_document() -> V {
    json!({"version": 1, "entries": []})
}

fn load_glossary(path: &Path, seed: bool) -> R<(Vec<Entry>, bool)> {
    match load_file(path, seed, empty_document()) {
        Ok(loaded) => Ok(loaded),
        Err(_) if seed && fs::symlink_metadata(path).is_err() => Ok((Vec::new(), false)),
        Err(error) => Err(error),
    }
}

fn load_file(path: &Path, seed: bool, fallback: V) -> R<(Vec<Entry>, bool)> {
    match fs::read_to_string(path) {
        Ok(text) => Ok((parse_document(&text, path)?, false)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && seed => {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
            }
            let text = fallback.to_string();
            fs::write(path, &text)
                .map_err(|e| format!("Cannot seed {}: {e}", path.display()))?;
            Ok((parse_document(&text, path)?, true))
        }
        Err(error) => Err(format!(
            "Cannot open the subtitle_translation file {}: {error}",
            path.display()
        )),
    }
}

fn parse_document(text: &str, path: &Path) -> R<Vec<Entry>> {
    let label = path.display().to_string();
    let document: V = serde_json::from_str(text)
        .map_err(|e| format!("The subtitle_translation file {label} is not valid JSON: {e}"))?;
    let rows = document["entries"]
        .as_array()
        .ok_or_else(|| format!("The subtitle_translation file {label} has no entries array"))?;
    let mut entries = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let field = |key: &str| -> R<String> {
            row[key]
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    format!(
                        "Entry {index} of the subtitle_translation file {label} has no {key}"
                    )
                })
        };
        let source_language = language_tag(&field("source_language")?)
            .map_err(|e| format!("Entry {index} of {label}: subtitle_translation: {e}"))?;
        let target_language = language_tag(&field("target_language")?)
            .map_err(|e| format!("Entry {index} of {label}: subtitle_translation: {e}"))?;
        let source = field("source")?;
        let target = field("target")?;
        if source.split_whitespace().count() == 0 || target.split_whitespace().count() == 0 {
            return Err(format!(
                "Entry {index} of the subtitle_translation file {label} has empty words"
            ));
        }
        entries.push(Entry {
            source_language,
            target_language,
            source,
            target,
        });
    }
    Ok(entries)
}

/// The built-in starter vocabulary: (source language, target language,
/// source text, target text). Every pair is mirrored so both directions
/// work from the first run.
const SEED: &[(&str, &str, &str, &str)] = &[
    // English -> French
    ("en", "fr", "hello", "bonjour"),
    ("en", "fr", "goodbye", "au revoir"),
    ("en", "fr", "friend", "ami"),
    ("en", "fr", "my", "mon"),
    ("en", "fr", "good", "bon"),
    ("en", "fr", "night", "nuit"),
    ("en", "fr", "morning", "matin"),
    ("en", "fr", "day", "jour"),
    ("en", "fr", "evening", "soir"),
    ("en", "fr", "thank", "merci"),
    ("en", "fr", "yes", "oui"),
    ("en", "fr", "no", "non"),
    ("en", "fr", "welcome", "bienvenue"),
    ("en", "fr", "love", "amour"),
    ("en", "fr", "house", "maison"),
    ("en", "fr", "water", "eau"),
    ("en", "fr", "food", "nourriture"),
    ("en", "fr", "man", "homme"),
    ("en", "fr", "woman", "femme"),
    ("en", "fr", "child", "enfant"),
    ("en", "fr", "name", "nom"),
    ("en", "fr", "world", "monde"),
    ("en", "fr", "life", "vie"),
    ("en", "fr", "time", "temps"),
    ("en", "fr", "work", "travail"),
    ("en", "fr", "here", "ici"),
    ("en", "fr", "now", "maintenant"),
    ("en", "fr", "soon", "bientôt"),
    ("en", "fr", "beautiful", "beau"),
    ("en", "fr", "big", "grand"),
    ("en", "fr", "small", "petit"),
    ("en", "fr", "good night", "bonne nuit"),
    ("en", "fr", "good morning", "bonjour"),
    ("en", "fr", "thank you", "merci"),
    ("en", "fr", "how are you", "comment ça va"),
    ("en", "fr", "my friend", "mon ami"),
    ("en", "fr", "see you soon", "à bientôt"),
    // English -> Spanish
    ("en", "es", "hello", "hola"),
    ("en", "es", "goodbye", "adiós"),
    ("en", "es", "friend", "amigo"),
    ("en", "es", "my", "mi"),
    ("en", "es", "good", "bueno"),
    ("en", "es", "night", "noche"),
    ("en", "es", "morning", "mañana"),
    ("en", "es", "day", "día"),
    ("en", "es", "evening", "tarde"),
    ("en", "es", "thank", "gracias"),
    ("en", "es", "yes", "sí"),
    ("en", "es", "no", "no"),
    ("en", "es", "welcome", "bienvenido"),
    ("en", "es", "love", "amor"),
    ("en", "es", "house", "casa"),
    ("en", "es", "water", "agua"),
    ("en", "es", "food", "comida"),
    ("en", "es", "man", "hombre"),
    ("en", "es", "woman", "mujer"),
    ("en", "es", "child", "niño"),
    ("en", "es", "name", "nombre"),
    ("en", "es", "world", "mundo"),
    ("en", "es", "life", "vida"),
    ("en", "es", "time", "tiempo"),
    ("en", "es", "work", "trabajo"),
    ("en", "es", "here", "aquí"),
    ("en", "es", "now", "ahora"),
    ("en", "es", "soon", "pronto"),
    ("en", "es", "beautiful", "hermoso"),
    ("en", "es", "big", "grande"),
    ("en", "es", "small", "pequeño"),
    ("en", "es", "good night", "buenas noches"),
    ("en", "es", "good morning", "buenos días"),
    ("en", "es", "thank you", "gracias"),
    ("en", "es", "how are you", "cómo estás"),
    ("en", "es", "my friend", "mi amigo"),
    ("en", "es", "see you soon", "hasta pronto"),
    // English -> German
    ("en", "de", "hello", "hallo"),
    ("en", "de", "goodbye", "tschüss"),
    ("en", "de", "friend", "Freund"),
    ("en", "de", "my", "mein"),
    ("en", "de", "good", "gut"),
    ("en", "de", "night", "Nacht"),
    ("en", "de", "morning", "Morgen"),
    ("en", "de", "day", "Tag"),
    ("en", "de", "evening", "Abend"),
    ("en", "de", "thank", "danke"),
    ("en", "de", "yes", "ja"),
    ("en", "de", "no", "nein"),
    ("en", "de", "welcome", "willkommen"),
    ("en", "de", "love", "Liebe"),
    ("en", "de", "house", "Haus"),
    ("en", "de", "water", "Wasser"),
    ("en", "de", "food", "Essen"),
    ("en", "de", "man", "Mann"),
    ("en", "de", "woman", "Frau"),
    ("en", "de", "child", "Kind"),
    ("en", "de", "name", "Name"),
    ("en", "de", "world", "Welt"),
    ("en", "de", "life", "Leben"),
    ("en", "de", "time", "Zeit"),
    ("en", "de", "work", "Arbeit"),
    ("en", "de", "here", "hier"),
    ("en", "de", "now", "jetzt"),
    ("en", "de", "soon", "bald"),
    ("en", "de", "beautiful", "schön"),
    ("en", "de", "big", "groß"),
    ("en", "de", "small", "klein"),
    ("en", "de", "good night", "gute nacht"),
    ("en", "de", "good morning", "guten morgen"),
    ("en", "de", "thank you", "danke"),
    ("en", "de", "how are you", "wie geht es"),
    ("en", "de", "my friend", "mein Freund"),
    ("en", "de", "see you soon", "bis bald"),
];

fn seed_document() -> V {
    let mut entries: Vec<V> = Vec::with_capacity(SEED.len() * 2);
    for (source_language, target_language, source, target) in SEED {
        entries.push(json!({
            "source_language": source_language,
            "target_language": target_language,
            "source": source,
            "target": target,
        }));
        entries.push(json!({
            "source_language": target_language,
            "target_language": source_language,
            "source": target,
            "target": source,
        }));
    }
    json!({"version": 1, "entries": entries})
}