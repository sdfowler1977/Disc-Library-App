//! Library search, sort and filters: one index over the media library that
//! the interface, the command line and the request surface all search
//! through. The index carries the title, the people, the year, the genre,
//! the collection, the audio and subtitle languages, the resolution, the
//! codecs, the duration and the file path of every catalogued file, so a
//! compound question ("the 2160p HEVC films with an English audio track in
//! the Blade Runner collection") is one request instead of a folder walk.
//!
//! The index is incremental: it persists as a cache beside the catalog and
//! only the files whose size, time, fingerprint or digest changed are
//! re-probed when the library changes. Every untouched file keeps its
//! indexed document across operations.
//!
//! The intake-folder search of the library grid is untouched: this module
//! adds the library-wide search on top of it, and both keep working.

use crate::disc::R;
use crate::library_catalog::{Catalog, CatalogEntry, Config, Title};
use crate::media_metadata::FieldSelection;
use crate::media_organizer::VideoCodec;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Every action the library search operation takes.
pub const ACTIONS: &[&str] = &[
    "search",
    "save",
    "list_saved",
    "delete_saved",
    "index",
    "reindex",
];

/// The sort fields a request may order the matches by.
pub const SORT_FIELDS: &[&str] = &[
    "title",
    "year",
    "size",
    "duration",
    "path",
    "modified",
    "format",
    "resolution",
    "genre",
    "collection",
    "artist",
    "album",
    "bitrate",
    "track",
];

/// The text fields a search reads, in the order the index reports them.
pub const INDEXED_FIELDS: &[&str] = &[
    "title",
    "people",
    "year",
    "genre",
    "collection",
    "audio_languages",
    "subtitle_languages",
    "resolution",
    "codecs",
    "duration_seconds",
    "path",
    "artist",
    "album_artist",
    "album",
    "composer",
    "track_number",
    "disc_number",
    "bitrate_bps",
    "has_chapters",
    "has_cover_art",
];

/// The cache file name beside the catalog index, holding the persisted
/// documents so the next operation re-probes only what changed.
pub const INDEX_CACHE_FILE: &str = "search-index.json";

/// The saved-search file name inside the saved-search folder.
pub const SAVED_SEARCHES_FILE: &str = "library-search.json";

/// The cache and saved-document format version.
const VERSION: u32 = 2;

/// One indexed library file: everything the search can match, filter or
/// sort on.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SearchDoc {
    /// The file path, as the catalog holds it.
    pub path: String,
    /// The title: the container title when the file states one, the
    /// catalogued title otherwise.
    pub title: String,
    /// The format kind: movie, episode, audio, photo or other.
    pub format: String,
    /// The year the file name or the container states, when either does.
    pub year: Option<i64>,
    /// The people the container tags name: directors, actors and the rest.
    pub people: Vec<String>,
    /// The actors credited by container tags, sidecars, or applied credit edits.
    #[serde(default)]
    pub actors: Vec<String>,
    /// The directors credited by container tags, sidecars, or applied credit edits.
    #[serde(default)]
    pub directors: Vec<String>,
    /// The genre the container tags state, when it states one.
    pub genre: Option<String>,
    /// The collection the file belongs to: the container's part-of-set tag,
    /// or the folder the library groups it in.
    pub collection: Option<String>,
    /// The three-letter codes of the audio track languages.
    pub audio_languages: Vec<String>,
    /// The three-letter codes of the subtitle track languages.
    pub subtitle_languages: Vec<String>,
    /// The picture size as "widthxheight", when the file states one.
    pub resolution: Option<String>,
    /// The codec identifiers of the file's tracks.
    pub codecs: Vec<String>,
    /// The duration in whole seconds, when the file states one.
    pub duration_seconds: Option<u64>,
    /// The size of the file in bytes.
    pub size_bytes: u64,
    /// The modification time, in nanoseconds since the epoch.
    pub modified_ns: i64,
    /// The full content digest, once it has been taken.
    pub digest: Option<String>,
    /// The structural fingerprint, once it has been taken.
    pub fingerprint: Option<String>,
    /// Whether another indexed file carries the same content.
    pub duplicate: bool,
    /// The artist the container tags name, when it names one.
    #[serde(default)]
    pub artist: Option<String>,
    /// The artist credited on the album, when it names one.
    #[serde(default)]
    pub album_artist: Option<String>,
    /// The album the container tags name, when it names one.
    #[serde(default)]
    pub album: Option<String>,
    /// The position of the track on its album, when the file states one.
    #[serde(default)]
    pub track_number: Option<u32>,
    /// How many tracks the album holds, when the file states one.
    #[serde(default)]
    pub track_total: Option<u32>,
    /// The disc the track sits on, when the file states one.
    #[serde(default)]
    pub disc_number: Option<u32>,
    /// How many discs the album holds, when the file states one.
    #[serde(default)]
    pub disc_total: Option<u32>,
    /// The composer the container tags name, when it names one.
    #[serde(default)]
    pub composer: Option<String>,
    /// The overall bitrate in bits per second, when the file states one.
    #[serde(default)]
    pub bitrate_bps: Option<u64>,
    /// Whether the file carries chapters.
    #[serde(default)]
    pub has_chapters: bool,
    /// Whether the file carries embedded cover art.
    #[serde(default)]
    pub has_cover_art: bool,
    /// Groups probed for this revision of the file. Older caches start empty.
    #[serde(default)]
    probed: BTreeSet<String>,
    /// When this document was indexed, in nanoseconds since the epoch.
    pub indexed_at_ns: u64,
}

impl SearchDoc {
    /// A partial probe can reuse other fields only from the same file revision.
    fn retain_metadata(&mut self, previous: &Self) {
        if self.size_bytes != previous.size_bytes
            || self.modified_ns != previous.modified_ns
            || self.digest != previous.digest
            || self.fingerprint != previous.fingerprint
        {
            return;
        }
        self.probed.extend(previous.probed.iter().cloned());
        if self.title.is_empty() || self.title == file_stem(Path::new(&self.path)) {
            self.title.clone_from(&previous.title);
        }
        for (field, prior) in [
            (&mut self.genre, &previous.genre),
            (&mut self.collection, &previous.collection),
            (&mut self.artist, &previous.artist),
            (&mut self.album_artist, &previous.album_artist),
            (&mut self.album, &previous.album),
            (&mut self.composer, &previous.composer),
            (&mut self.resolution, &previous.resolution),
        ] {
            if field.is_none() {
                field.clone_from(prior);
            }
        }
        self.year = self.year.or(previous.year);
        self.duration_seconds = self.duration_seconds.or(previous.duration_seconds);
        self.bitrate_bps = self.bitrate_bps.or(previous.bitrate_bps);
        self.track_number = self.track_number.or(previous.track_number);
        self.track_total = self.track_total.or(previous.track_total);
        self.disc_number = self.disc_number.or(previous.disc_number);
        self.disc_total = self.disc_total.or(previous.disc_total);
        self.has_chapters |= previous.has_chapters;
        self.has_cover_art |= previous.has_cover_art;
        for (values, prior) in [
            (&mut self.people, &previous.people),
            (&mut self.actors, &previous.actors),
            (&mut self.directors, &previous.directors),
            (&mut self.codecs, &previous.codecs),
            (&mut self.audio_languages, &previous.audio_languages),
            (&mut self.subtitle_languages, &previous.subtitle_languages),
        ] {
            for value in prior {
                if !values.contains(value) {
                    values.push(value.clone());
                }
            }
        }
    }

    /// The searchable text of the document: every indexed field, folded to
    /// lower case, so one query can match any of them.
    fn haystack(&self) -> String {
        let mut parts: Vec<String> = vec![
            self.title.clone(),
            self.path.clone(),
            self.format.clone(),
        ];
        if let Some(year) = self.year {
            parts.push(year.to_string());
        }
        parts.extend(self.people.iter().cloned());
        parts.extend(self.actors.iter().cloned());
        parts.extend(self.directors.iter().cloned());
        if let Some(genre) = &self.genre {
            parts.push(genre.clone());
        }
        if let Some(collection) = &self.collection {
            parts.push(collection.clone());
        }
        if let Some(artist) = &self.artist {
            parts.push(artist.clone());
        }
        if let Some(album_artist) = &self.album_artist {
            parts.push(album_artist.clone());
        }
        if let Some(album) = &self.album {
            parts.push(album.clone());
        }
        if let Some(composer) = &self.composer {
            parts.push(composer.clone());
        }
        parts.extend(self.audio_languages.iter().cloned());
        parts.extend(self.subtitle_languages.iter().cloned());
        if let Some(resolution) = &self.resolution {
            parts.push(resolution.clone());
        }
        parts.extend(self.codecs.iter().cloned());
        for number in [self.track_number, self.disc_number].into_iter().flatten() {
            parts.push(number.to_string());
        }
        if let Some(rate) = self.bitrate_bps {
            parts.push(format!("{rate} bps"));
        }
        if let Some(duration) = self.duration_seconds {
            parts.push(duration.to_string());
            parts.push(format!("{duration}s"));
        }
        parts.join(" ").to_lowercase()
    }
}

/// One sort instruction: the field to order by and its direction.
#[derive(Debug, Clone, PartialEq)]
pub struct SortSpec {
    /// The field to order by, one of [`SORT_FIELDS`].
    pub field: String,
    /// Whether the order is descending.
    pub desc: bool,
}

impl SortSpec {
    /// Reads one sort instruction from its JSON form: the object
    /// `{"field":"title","direction":"desc"}`, the string `"title"`,
    /// `"title:desc"` or `"title-desc"`.
    fn from_json(value: &Value) -> R<Self> {
        let (field, desc) = match value {
            Value::String(text) => {
                let (field, rest) = match text.split_once(':') {
                    Some((field, rest)) => (field.trim(), rest.trim()),
                    None => match text.split_once('-') {
                        Some((field, rest)) => (field.trim(), rest.trim()),
                        None => (text.trim(), ""),
                    },
                };
                let desc = match rest.to_ascii_lowercase().as_str() {
                    "" => false,
                    "asc" | "ascending" | "a" => false,
                    "desc" | "descending" | "d" => true,
                    other => {
                        return Err(format!(
                            "Unknown library search sort direction {other:?}; use asc or desc"
                        ))
                    }
                };
                (field.to_owned(), desc)
            }
            Value::Object(object) => {
                let field = object
                    .get("field")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .ok_or("Every library search sort needs a field")?
                    .to_owned();
                let desc = match object
                    .get("direction")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("asc")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "asc" | "ascending" | "a" => false,
                    "desc" | "descending" | "d" => true,
                    other => {
                        return Err(format!(
                            "Unknown library search sort direction {other:?}; use asc or desc"
                        ))
                    }
                };
                (field, desc)
            }
            other => {
                return Err(format!(
                    "A library search sort must be text or an object, not {}",
                    kind_name(other)
                ))
            }
        };
        if !SORT_FIELDS.contains(&field.as_str()) {
            return Err(format!(
                "Unknown library search sort field {field:?}; use one of {}",
                SORT_FIELDS.join(", ")
            ));
        }
        Ok(Self { field, desc })
    }

    /// The JSON form of the instruction, as the report carries it.
    fn to_json(&self) -> Value {
        json!({"field": self.field, "direction": if self.desc {"desc"} else {"asc"}})
    }
}

/// One compound search request: free text, every filter, the sort and the
/// page. Every filter that is set must match; the text matches any indexed
/// field.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SearchQuery {
    /// The free-text query: every word of it must match some indexed field.
    pub text: Option<String>,
    /// The format kind the matches must carry.
    pub format: Option<String>,
    /// The earliest year a match may carry.
    pub year_min: Option<i64>,
    /// The latest year a match may carry.
    pub year_max: Option<i64>,
    /// The resolution a match must carry, as "1080", "1080p" or "1920x1080".
    pub resolution: Option<String>,
    /// A codec substring every match must carry on one of its tracks.
    pub codec: Option<String>,
    /// The audio language code or name a match must carry.
    pub audio_language: Option<String>,
    /// The subtitle language code or name a match must carry.
    pub subtitle_language: Option<String>,
    /// A genre substring a match must carry.
    pub genre: Option<String>,
    /// A collection substring a match must carry.
    pub collection: Option<String>,
    /// A person substring a match must carry.
    pub person: Option<String>,
    /// An actor substring a match must carry.
    pub actor: Option<String>,
    /// A director substring a match must carry.
    pub director: Option<String>,
    /// An artist substring a match must carry.
    pub artist: Option<String>,
    /// An album-artist substring a match must carry.
    pub album_artist: Option<String>,
    /// An album substring a match must carry.
    pub album: Option<String>,
    /// A composer substring a match must carry.
    pub composer: Option<String>,
    /// The track number a match must carry, exactly.
    pub track_number: Option<u32>,
    /// The disc number a match must carry, exactly.
    pub disc_number: Option<u32>,
    /// The shortest bitrate, in bits per second, a match may carry.
    pub min_bitrate_bps: Option<u64>,
    /// The longest bitrate, in bits per second, a match may carry.
    pub max_bitrate_bps: Option<u64>,
    /// Whether the matches must (or must not) carry chapters.
    pub has_chapters: Option<bool>,
    /// Whether the matches must (or must not) carry embedded cover art.
    pub has_cover_art: Option<bool>,
    /// The shortest duration, in seconds, a match may carry.
    pub min_duration_seconds: Option<u64>,
    /// The longest duration, in seconds, a match may carry.
    pub max_duration_seconds: Option<u64>,
    /// Whether the matches must (or must not) be duplicates of another file.
    pub has_duplicate: Option<bool>,
    /// Whether sibling NFO sidecar actor and director credits are included
    /// when this query runs; `None` inherits `library.credits.include_nfo`.
    pub include_nfo: Option<bool>,
    /// The sort instructions, applied in order.
    pub sort: Vec<SortSpec>,
    /// The first match the report carries.
    pub offset: Option<usize>,
    /// How many matches the report carries; unset carries all of them.
    pub limit: Option<usize>,
}

impl SearchQuery {
    /// Reads the query from one request object. The text arrives as "query"
    /// or "text"; the filters arrive flat or inside a "filters" object; the
    /// sort arrives as "sort" (one instruction or a list of them).
    pub fn from_request(input: &Value) -> R<Self> {
        let mut query = Self::default();
        if let Some(text) = first_present(input, &["query", "text", "q"])? {
            let text = text.trim();
            if !text.is_empty() {
                query.text = Some(text.to_owned());
            }
        }
        let filters = match input.get("filters") {
            None | Some(Value::Null) => None,
            Some(Value::Object(object)) => Some(object.clone()),
            Some(other) => {
                return Err(format!(
                    "The library search filters must be an object, not {}",
                    kind_name(other)
                ))
            }
        };
        let pick = |key: &str| -> R<Option<Value>> {
            if let Some(filters) = &filters {
                if let Some(value) = filters.get(key) {
                    return Ok(Some(value.clone()));
                }
            }
            Ok(input.get(key).cloned().filter(|value| !value.is_null()))
        };
        for key in [
            "format",
            "resolution",
            "codec",
            "audio_language",
            "subtitle_language",
            "genre",
            "collection",
            "person",
            "actor",
            "director",
            "artist",
            "album_artist",
            "album",
            "composer",
        ] {
            if let Some(value) = pick(key)? {
                let text = value.as_str().map(str::trim).filter(|text| !text.is_empty()).map(|text| text.to_lowercase()).ok_or_else(|| format!("The library search {key} filter must be text"))?;
                match key {
                    "format" => query.format = Some(text),
                    "resolution" => query.resolution = Some(text),
                    "codec" => query.codec = Some(text),
                    "audio_language" => query.audio_language = Some(text),
                    "subtitle_language" => query.subtitle_language = Some(text),
                    "genre" => query.genre = Some(text),
                    "collection" => query.collection = Some(text),
                    "person" => query.person = Some(text),
                    "actor" => query.actor = Some(text),
                    "director" => query.director = Some(text),
                    "artist" => query.artist = Some(text),
                    "album_artist" => query.album_artist = Some(text),
                    "album" => query.album = Some(text),
                    _ => query.composer = Some(text),
                }
            }
        }
        for (key, target) in [
            ("year_min", &mut query.year_min),
            ("year_max", &mut query.year_max),
        ] {
            if let Some(value) = pick(key)? {
                *target = Some(integer_field(&value, key)? as i64);
            }
        }
        for (key, target) in [
            ("track_number", &mut query.track_number),
            ("disc_number", &mut query.disc_number),
        ] {
            if let Some(value) = pick(key)? {
                *target = Some(
                    u32::try_from(integer_field(&value, key)?)
                        .map_err(|_| format!("The library search {key} is too large"))?,
                );
            }
        }
        for (key, target) in [
            ("min_bitrate_bps", &mut query.min_bitrate_bps),
            ("max_bitrate_bps", &mut query.max_bitrate_bps),
        ] {
            if let Some(value) = pick(key)? {
                *target = Some(integer_field(&value, key)? as u64);
            }
        }
        for (key, target) in [
            ("min_duration_seconds", &mut query.min_duration_seconds),
            ("max_duration_seconds", &mut query.max_duration_seconds),
        ] {
            if let Some(value) = pick(key)? {
                *target = Some(integer_field(&value, key)? as u64);
            }
        }
        if let Some(value) = pick("has_duplicate")? {
            query.has_duplicate = Some(
                value
                    .as_bool()
                    .ok_or("The library search has_duplicate filter must be true or false")?,
            );
        }
        if let Some(value) = pick("has_chapters")? {
            query.has_chapters = Some(
                value
                    .as_bool()
                    .ok_or("The library search has_chapters filter must be true or false")?,
            );
        }
        if let Some(value) = pick("has_cover_art")? {
            query.has_cover_art = Some(
                value
                    .as_bool()
                    .ok_or("The library search has_cover_art filter must be true or false")?,
            );
        }
        if let Some(filters_obj) = &filters {
            if let Some(value) = filters_obj
                .get("include_nfo")
                .filter(|value| !value.is_null())
            {
                query.include_nfo = Some(
                    value
                        .as_bool()
                        .ok_or("The library search include_nfo must be true or false.")?,
                );
            }
        }
        if let Some(value) = input.get("include_nfo").filter(|value| !value.is_null()) {
            let parsed = value
                .as_bool()
                .ok_or("The library search include_nfo must be true or false.")?;
            if query.include_nfo.is_none() {
                query.include_nfo = Some(parsed);
            }
        }
        if let Some(sort) = input
            .get("sort")
            .filter(|value| !value.is_null())
            .or_else(|| filters.as_ref().and_then(|f| f.get("sort")))
        {
            query.sort = match sort {
                Value::Array(items) => items
                    .iter()
                    .map(SortSpec::from_json)
                    .collect::<R<Vec<_>>>()?,
                other => vec![SortSpec::from_json(other)?],
            };
        }
        if let Some(value) = pick("offset")? {
            query.offset = Some(integer_field(&value, "offset")? as usize);
        }
        if let Some(value) = pick("limit")? {
            query.limit = Some(integer_field(&value, "limit")? as usize);
        }
        if let (Some(low), Some(high)) = (query.year_min, query.year_max) {
            if low > high {
                return Err(format!(
                    "The library search year range is empty: {low} is after {high}"
                ));
            }
        }
        if let (Some(low), Some(high)) = (query.min_bitrate_bps, query.max_bitrate_bps) {
            if low > high {
                return Err(format!(
                    "The library search bitrate range is empty: {low} is after {high}"
                ));
            }
        }
        if let (Some(low), Some(high)) = (query.min_duration_seconds, query.max_duration_seconds) {
            if low > high {
                return Err(format!(
                    "The library search duration range is empty: {low}s is after {high}s"
                ));
            }
        }
        Ok(query)
    }

    /// The JSON form of the query, as the saved-search file carries it.
    fn to_json(&self) -> Value {
        let mut object = serde_json::Map::new();
        if let Some(text) = &self.text {
            object.insert("query".into(), json!(text));
        }
        for (key, value) in [
            ("format", self.format.as_deref()),
            ("resolution", self.resolution.as_deref()),
            ("codec", self.codec.as_deref()),
            ("audio_language", self.audio_language.as_deref()),
            ("subtitle_language", self.subtitle_language.as_deref()),
            ("genre", self.genre.as_deref()),
            ("collection", self.collection.as_deref()),
            ("person", self.person.as_deref()),
            ("actor", self.actor.as_deref()),
            ("director", self.director.as_deref()),
            ("artist", self.artist.as_deref()),
            ("album_artist", self.album_artist.as_deref()),
            ("album", self.album.as_deref()),
            ("composer", self.composer.as_deref()),
        ] {
            if let Some(value) = value {
                object.insert(key.into(), json!(value));
            }
        }
        if let Some(year) = self.year_min {
            object.insert("year_min".into(), json!(year));
        }
        if let Some(year) = self.year_max {
            object.insert("year_max".into(), json!(year));
        }
        if let Some(track) = self.track_number {
            object.insert("track_number".into(), json!(track));
        }
        if let Some(disc) = self.disc_number {
            object.insert("disc_number".into(), json!(disc));
        }
        if let Some(bitrate) = self.min_bitrate_bps {
            object.insert("min_bitrate_bps".into(), json!(bitrate));
        }
        if let Some(bitrate) = self.max_bitrate_bps {
            object.insert("max_bitrate_bps".into(), json!(bitrate));
        }
        if let Some(duration) = self.min_duration_seconds {
            object.insert("min_duration_seconds".into(), json!(duration));
        }
        if let Some(duration) = self.max_duration_seconds {
            object.insert("max_duration_seconds".into(), json!(duration));
        }
        if let Some(duplicate) = self.has_duplicate {
            object.insert("has_duplicate".into(), json!(duplicate));
        }
        if let Some(chapters) = self.has_chapters {
            object.insert("has_chapters".into(), json!(chapters));
        }
        if let Some(cover) = self.has_cover_art {
            object.insert("has_cover_art".into(), json!(cover));
        }
        if let Some(include_nfo) = self.include_nfo {
            object.insert("include_nfo".into(), json!(include_nfo));
        }
        if !self.sort.is_empty() {
            object.insert(
                "sort".into(),
                Value::Array(self.sort.iter().map(SortSpec::to_json).collect()),
            );
        }
        if let Some(offset) = self.offset {
            object.insert("offset".into(), json!(offset));
        }
        if let Some(limit) = self.limit {
            object.insert("limit".into(), json!(limit));
        }
        Value::Object(object)
    }

    /// The query with the named request's sort, page and NFO override applied
    /// over it, so a saved search can still be re-sorted, re-paged or have its
    /// NFO inclusion choice overridden per request.
    fn overridden_by(&self, input: &Value) -> R<Self> {
        let mut query = self.clone();
        if let Some(filters_val) = input.get("filters").filter(|value| !value.is_null()) {
            let filters_obj = filters_val.as_object().ok_or_else(|| {
                format!(
                    "The library search filters must be an object, not {}",
                    kind_name(filters_val)
                )
            })?;
            if let Some(value) = filters_obj
                .get("include_nfo")
                .filter(|value| !value.is_null())
            {
                query.include_nfo = Some(
                    value
                        .as_bool()
                        .ok_or("The library search include_nfo must be true or false.")?,
                );
            }
        }
        if let Some(value) = input.get("include_nfo").filter(|value| !value.is_null()) {
            query.include_nfo = Some(
                value
                    .as_bool()
                    .ok_or("The library search include_nfo must be true or false.")?,
            );
        }
        if let Some(sort) = input.get("sort").filter(|value| !value.is_null()) {
            query.sort = match sort {
                Value::Array(items) => items
                    .iter()
                    .map(SortSpec::from_json)
                    .collect::<R<Vec<_>>>()?,
                other => vec![SortSpec::from_json(other)?],
            };
        }
        if let Some(offset) = input.get("offset").filter(|value| !value.is_null()) {
            query.offset = Some(integer_field(offset, "offset")? as usize);
        }
        if let Some(limit) = input.get("limit").filter(|value| !value.is_null()) {
            query.limit = Some(integer_field(limit, "limit")? as usize);
        }
        Ok(query)
    }
}

/// One saved search: the name the interface and the command line call it by
/// and the query it runs.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedSearch {
    /// The name of the saved search.
    pub name: String,
    /// The query the saved search runs.
    pub query: SearchQuery,
}

impl SavedSearch {
    fn to_json(&self) -> Value {
        json!({"name": self.name, "query": self.query.to_json()})
    }

    fn from_json(value: &Value) -> R<Self> {
        let object = value
            .as_object()
            .ok_or("A saved library search must be an object")?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .ok_or("A saved library search needs a name")?
            .to_owned();
        let query = object
            .get("query")
            .cloned()
            .unwrap_or(Value::Object(serde_json::Map::new()));
        Ok(Self {
            name,
            query: SearchQuery::from_request(&query)?,
        })
    }
}

/// What one incremental sync re-probed, removed and kept.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SyncStats {
    /// Files the index had never seen before.
    pub added: usize,
    /// Files whose size, time, fingerprint or digest changed.
    pub updated: usize,
    /// Files the index dropped because the catalog no longer holds them.
    pub removed: usize,
    /// Files the index kept without re-probing them.
    pub kept: usize,
    /// Effective worker count configured for container metadata probing.
    pub workers: usize,
    /// The refresh mode the sync ran under, by [`RefreshMode::name`].
    pub refresh: &'static str,
}

/// How the index refreshes its documents on every sync: which files it
/// re-probes and therefore which fields stay current. The mode is a runtime
/// setting (`library.search.refresh`) and a request may override it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefreshMode {
    /// Re-probes only the files whose size, time, fingerprint or digest
    /// changed; every untouched file keeps its indexed document as it is.
    #[default]
    Incremental,
    /// Re-probes every indexed file on every sync, refreshing every field
    /// the configured field selection reads.
    Always,
}

impl RefreshMode {
    /// The name the setting, the request and the report carry for this mode.
    pub fn name(self) -> &'static str {
        match self {
            Self::Incremental => "incremental",
            Self::Always => "always",
        }
    }
}

/// Reads the configured refresh mode from the `library.search.refresh`
/// setting: "always" or "full" re-probes everything, anything else (and a
/// missing setting) re-probes only what changed.
pub fn refresh_mode() -> RefreshMode {
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text("library.search.refresh").ok())
        .map(|text| text.trim().to_ascii_lowercase());
    match configured.as_deref() {
        Some("always") | Some("full") => RefreshMode::Always,
        _ => RefreshMode::Incremental,
    }
}

/// The configured field selection: the `library.search.fields` setting,
/// where an empty setting selects every group.
pub fn field_selection() -> R<FieldSelection> {
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text("library.search.fields").ok())
        .unwrap_or_default();
    FieldSelection::parse(&configured)
}

/// Reads the field selection one request asks for, over the configured
/// default: the `library.search.fields` setting names the default and a
/// request's own `fields` field overrides it for that request only. An empty
/// text selects every group.
pub fn field_selection_for(input: &Value) -> R<FieldSelection> {
    match input.get("fields").filter(|value| !value.is_null()) {
        None => field_selection(),
        Some(Value::String(text)) => FieldSelection::parse(text),
        Some(_) => Err("The library search fields must be text".to_owned()),
    }
}

/// Concise description of `include_nfo` shared across CLI help, served RPC
/// tool schemas, settings metadata, and Operations UI.
pub const INCLUDE_NFO_DESCRIPTION: &str = "Read sibling and single-movie folder NFO sidecar credits. Setting false stops reading NFO files but keeps credits already applied via apply_credits or edit_credits.";

/// Short clarification shown in the Library search filters popup (fits cleanly at 640x480).
pub const INCLUDE_NFO_POPUP_NOTE_COMPACT: &str =
    "Skip NFO stops reading NFO files; credits already applied stay.";

/// Full clarification shown in the Library search filters popup on wide windows.
pub const INCLUDE_NFO_POPUP_NOTE_WIDE: &str =
    "Skip NFO stops reading NFO files; credits already applied via apply_credits or edit_credits stay.";

/// Usage text printed by `--library-search --help` and `--library-search -h`.
pub fn cli_help() -> String {
    format!(
        r#"usage: --library-search [search|save|list_saved|delete_saved|index|reindex] JSON

Search or index the local media library.

Actions:
  search        Search the library index (default when action is omitted)
  save          Save a named search
  list_saved    List saved searches
  delete_saved  Delete a saved search by name
  index         Incrementally index the library root
  reindex       Rebuild the library index from scratch

Key fields:
  root / directory     Library root folder (defaults to disc.movie_folder)
  query / text / q     Free-text search across indexed metadata
  actor / director     Role-specific credit filters (person matches any role)
  include_nfo          bool (default from library.credits.include_nfo, built-in true):
                       {INCLUDE_NFO_DESCRIPTION}
  workers              Worker count (0 = automatic multicore CPU; positive = explicit)
  digest               bool: compute content digests during catalog scan
  refresh              "auto" | "force" | "never"
  sort / limit / offset / fields / saved / name

Settings:
  library.credits.include_nfo    Default for include_nfo (true). Setting false stops
                                 reading NFO files but keeps credits already applied.

Examples:
  --library-search '{{"root":"/media","actor":"Greta Lee"}}'
  --library-search '{{"root":"/media","actor":"Greta Lee","include_nfo":false}}'
  --library-search reindex '{{"root":"/media","workers":4}}'
"#
    )
}

/// Reads whether sibling NFO sidecar actor and director credits are included
/// from the `library.credits.include_nfo` setting (defaulting to `true`).
pub fn include_nfo_setting() -> bool {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_bool("library.credits.include_nfo").ok())
        .unwrap_or(true)
}

/// Reads whether one request includes sibling NFO sidecar actor and director
/// credits: an explicit boolean `include_nfo` field overrides
/// `library.credits.include_nfo` for that request only.
pub fn include_nfo_for(input: &Value) -> R<bool> {
    match input.get("include_nfo").filter(|value| !value.is_null()) {
        None => Ok(include_nfo_setting()),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err("The library search include_nfo must be true or false.".to_owned()),
    }
}

/// Reads the refresh mode one request asks for, over the configured default:
/// the `library.search.refresh` setting names the default and a request's own
/// `refresh` field (its mode name, or a boolean) overrides it for that
/// request only.
pub fn refresh_mode_for(input: &Value) -> R<RefreshMode> {
    let configured = refresh_mode();
    match input.get("refresh").filter(|value| !value.is_null()) {
        None => Ok(configured),
        Some(Value::Bool(always)) => Ok(if *always {
            RefreshMode::Always
        } else {
            RefreshMode::Incremental
        }),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "" => Ok(configured),
            "incremental" => Ok(RefreshMode::Incremental),
            "always" | "full" => Ok(RefreshMode::Always),
            other => Err(format!(
                "Unknown library search refresh mode {other:?}; use incremental or always"
            )),
        },
        Some(_) => Err("The library search refresh must be text or true or false".to_owned()),
    }
}

/// Resolves the worker count for parallel container metadata probing:
/// - Explicit positive caller request (`Some(n)` with `n > 0`): honored
///   verbatim per R16 without clamping.
/// - Unset or `Some(0)`: honors a positive `library.search.workers` setting
///   verbatim; otherwise follows `compute.parallel_encodes` when set, or
///   mode-proportional host CPU cores (`Standard`: 50% with minimum 2 on
///   multi-core hosts; `Performance` / `YOLO`: all available host CPU cores).
pub fn resolve_workers(requested: Option<usize>) -> usize {
    if let Some(count) = requested.filter(|count| *count > 0) {
        return count;
    }
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_int("library.search.workers").ok())
        .and_then(|value| usize::try_from(value).ok())
        .filter(|count| *count > 0);
    if let Some(count) = configured {
        return count;
    }
    if let Some(count) = crate::memory_budget::shared_parallel_encodes().filter(|count| *count > 0)
    {
        return count;
    }
    crate::memory_budget::auto_parallel_encodes(
        crate::memory_budget::shared_mode(),
        crate::memory_budget::host_cpu_cores(),
    )
}

/// Probes independent catalog entries across a bounded worker pool and
/// returns the resulting documents in deterministic input order.
fn probe_entries_parallel(
    entries: &[&CatalogEntry],
    workers: usize,
    selection: &FieldSelection,
) -> Vec<SearchDoc> {
    if entries.is_empty() {
        return Vec::new();
    }
    let pool_size = workers.max(1).min(entries.len());
    if pool_size <= 1 {
        return entries
            .iter()
            .map(|entry| index_entry(entry, selection))
            .collect();
    }

    let cursor = AtomicUsize::new(0);
    let drain = || {
        let mut local: Vec<(usize, SearchDoc)> = Vec::new();
        loop {
            let idx = cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= entries.len() {
                break;
            }
            local.push((idx, index_entry(entries[idx], selection)));
        }
        local
    };

    let mut collected: Vec<(usize, SearchDoc)> = Vec::with_capacity(entries.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(pool_size - 1);
        for _ in 1..pool_size {
            match std::thread::Builder::new().spawn_scoped(scope, drain) {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        collected.extend(drain());
        for handle in handles {
            if let Ok(part) = handle.join() {
                collected.extend(part);
            }
        }
    });
    // Guarantee every entry is covered even if a worker panicked unexpectedly.
    if collected.len() < entries.len() {
        let mut present = vec![false; entries.len()];
        for (idx, _) in &collected {
            if let Some(slot) = present.get_mut(*idx) {
                *slot = true;
            }
        }
        for (idx, covered) in present.into_iter().enumerate() {
            if !covered {
                collected.push((idx, index_entry(entries[idx], selection)));
            }
        }
    }
    collected.sort_by_key(|(idx, _)| *idx);
    collected.into_iter().map(|(_, doc)| doc).collect()
}

/// The search index: one document per catalogued file, keyed by path so a
/// library change re-probes only what changed.
#[derive(Debug, Clone, Default)]
pub struct SearchIndex {
    docs: BTreeMap<String, SearchDoc>,
    generated_ns: u64,
}

impl SearchIndex {
    /// An empty index.
    pub fn new() -> Self {
        Self::default()
    }

    /// How many files the index carries.
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Whether the index carries no file.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// The document of one path, when the index carries it.
    #[allow(dead_code)]
    pub fn get(&self, path: &str) -> Option<&SearchDoc> {
        self.docs.get(path)
    }

    /// Every indexed document, in path order.
    #[allow(dead_code)]
    pub fn all(&self) -> impl Iterator<Item = &SearchDoc> {
        self.docs.values()
    }

    /// One document, replaced or inserted.
    pub fn put(&mut self, doc: SearchDoc) {
        self.docs.insert(doc.path.clone(), doc);
    }

    /// One document, dropped.
    pub fn remove(&mut self, path: &str) -> Option<SearchDoc> {
        self.docs.remove(path)
    }

    /// When the index was last written, in nanoseconds since the epoch.
    pub fn generated_ns(&self) -> u64 {
        self.generated_ns
    }

    /// Builds the whole index from a catalog, probing every file across the
    /// default bounded multicore worker pool.
    #[allow(dead_code)]
    pub fn build(catalog: &Catalog) -> R<Self> {
        Self::build_with_workers(catalog, None)
    }

    /// Builds the whole index from a catalog using the requested worker count
    /// (or automatic bounded multicore scheduling when `None` or `Some(0)`).
    #[allow(dead_code)]
    pub fn build_with_workers(catalog: &Catalog, workers: Option<usize>) -> R<Self> {
        let selection = field_selection()?;
        let mut index = Self::new();
        let entries: Vec<&CatalogEntry> = catalog.entries().values().collect();
        let effective_workers = resolve_workers(workers);
        for doc in probe_entries_parallel(&entries, effective_workers, &selection) {
            index.put(doc);
        }
        index.recompute_duplicates();
        index.generated_ns = now_ns();
        Ok(index)
    }

    /// Brings the index in line with a catalog using the default bounded
    /// multicore scheduler, re-probing only the files whose size, time,
    /// fingerprint or digest changed and dropping the files the catalog no
    /// longer holds.
    #[allow(dead_code)]
    pub fn sync_with(&mut self, catalog: &Catalog) -> R<SyncStats> {
        self.sync_with_options(catalog, None, refresh_mode(), &field_selection()?)
    }

    /// Brings the index in line with a catalog using the requested worker
    /// count (honored verbatim when positive; automatic bounded multicore
    /// topology when `None` or `Some(0)`).
    #[allow(dead_code)]
    pub fn sync_with_workers(
        &mut self,
        catalog: &Catalog,
        workers: Option<usize>,
    ) -> R<SyncStats> {
        self.sync_with_options(catalog, workers, refresh_mode(), &field_selection()?)
    }

    /// Brings the index in line with a catalog under one refresh mode and one
    /// field selection: [`RefreshMode::Always`] re-probes every file, the
    /// incremental mode re-probes only the files whose size, time, fingerprint
    /// or digest changed, and the selection decides which fields the probes
    /// read. Files the catalog no longer holds are dropped either way.
    pub fn sync_with_options(
        &mut self,
        catalog: &Catalog,
        workers: Option<usize>,
        refresh: RefreshMode,
        selection: &FieldSelection,
    ) -> R<SyncStats> {
        let effective_workers = resolve_workers(workers);
        let mut stats = SyncStats {
            workers: effective_workers,
            refresh: refresh.name(),
            ..SyncStats::default()
        };
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut to_probe: Vec<&CatalogEntry> = Vec::new();
        let requested = selection.names();
        for entry in catalog.entries().values() {
            seen.insert(entry.path.clone());
            let stale = match self.docs.get(&entry.path) {
                None => {
                    stats.added += 1;
                    true
                }
                Some(doc) => {
                    refresh == RefreshMode::Always
                        || requested.iter().any(|group| !doc.probed.contains(*group))
                        || doc.size_bytes != entry.size
                        || doc.modified_ns != entry.modified_ns
                        || doc.digest.as_deref() != entry.digest.as_deref()
                        || doc.fingerprint.as_deref() != entry.fingerprint.as_deref()
                }
            };
            if stale {
                if self.docs.contains_key(&entry.path) {
                    stats.updated += 1;
                }
                to_probe.push(entry);
            } else {
                stats.kept += 1;
            }
        }
        for mut doc in probe_entries_parallel(&to_probe, effective_workers, selection) {
            if let Some(previous) = self.docs.get(&doc.path) {
                doc.retain_metadata(previous);
            }
            self.put(doc);
        }
        let gone: Vec<String> = self
            .docs
            .keys()
            .filter(|path| !seen.contains(*path))
            .cloned()
            .collect();
        for path in gone {
            self.remove(&path);
            stats.removed += 1;
        }
        self.recompute_duplicates();
        self.generated_ns = now_ns();
        Ok(stats)
    }

    /// Overlays optional sibling NFO sidecar actor/director credits (across a
    /// bounded multicore worker pool in deterministic order) and persisted
    /// credit overrides (which preserve user edits over both container tags
    /// and NFO sidecars) onto the in-memory index documents.
    ///
    /// A malformed or unreadable NFO file is recorded as a scoped
    /// [`disc_library::actor_director_search_core::NfoSidecarError`] and never
    /// discards the item's container metadata or prevents other items from
    /// being enriched and found.
    pub fn apply_nfo_and_credit_overrides(
        &mut self,
        include_nfo: bool,
        credits: Option<&disc_library::actor_director_search_core::CreditsStore>,
        workers: usize,
    ) -> Vec<disc_library::actor_director_search_core::NfoSidecarError> {
        use disc_library::actor_director_search_core::{
            read_nfo_credits_sidecar, NfoCredits, NfoSidecarError,
        };

        let mut nfo_errors: Vec<NfoSidecarError> = Vec::new();
        if include_nfo && !self.docs.is_empty() {
            let mut folder_movie_counts: HashMap<PathBuf, usize> = HashMap::new();
            for doc in self.docs.values() {
                if doc.format == "movie" {
                    if let Some(parent) = Path::new(&doc.path).parent() {
                        *folder_movie_counts.entry(parent.to_path_buf()).or_insert(0) += 1;
                    }
                }
            }
            let targets: Vec<(String, bool)> = self
                .docs
                .values()
                .map(|doc| {
                    let allow_folder_movie = doc.format == "movie"
                        && Path::new(&doc.path)
                            .parent()
                            .and_then(|p| folder_movie_counts.get(p))
                            .is_some_and(|count| *count == 1);
                    (doc.path.clone(), allow_folder_movie)
                })
                .collect();

            let pool_size = workers.max(1).min(targets.len());
            let outcomes: Vec<(usize, Result<Option<(PathBuf, NfoCredits)>, NfoSidecarError>)> =
                if pool_size <= 1 {
                    targets
                        .iter()
                        .enumerate()
                        .map(|(idx, (path, allow_folder))| {
                            (idx, read_nfo_credits_sidecar(Path::new(path), *allow_folder))
                        })
                        .collect()
                } else {
                    let cursor = AtomicUsize::new(0);
                    let local_budget = crate::memory_budget::local_config();
                    let drain = || {
                        let _budget_guard =
                            local_budget.map(crate::memory_budget::enter_local_config);
                        let mut local = Vec::new();
                        loop {
                            let idx = cursor.fetch_add(1, Ordering::Relaxed);
                            if idx >= targets.len() {
                                break;
                            }
                            let (ref path, allow_folder) = targets[idx];
                            local.push((
                                idx,
                                read_nfo_credits_sidecar(Path::new(path), allow_folder),
                            ));
                        }
                        local
                    };
                    let mut collected = Vec::with_capacity(targets.len());
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(pool_size - 1);
                        for _ in 1..pool_size {
                            match std::thread::Builder::new().spawn_scoped(scope, drain) {
                                Ok(handle) => handles.push(handle),
                                Err(_) => break,
                            }
                        }
                        collected.extend(drain());
                        for handle in handles {
                            if let Ok(part) = handle.join() {
                                collected.extend(part);
                            }
                        }
                    });
                    if collected.len() < targets.len() {
                        let mut present = vec![false; targets.len()];
                        for (idx, _) in &collected {
                            if let Some(slot) = present.get_mut(*idx) {
                                *slot = true;
                            }
                        }
                        for (idx, covered) in present.into_iter().enumerate() {
                            if !covered {
                                let (ref path, allow_folder) = targets[idx];
                                collected.push((
                                    idx,
                                    read_nfo_credits_sidecar(Path::new(path), allow_folder),
                                ));
                            }
                        }
                    }
                    collected.sort_by_key(|(idx, _)| *idx);
                    collected
                };

            for (idx, result) in outcomes {
                let path = &targets[idx].0;
                match result {
                    Ok(Some((_nfo_path, nfo))) => {
                        if let Some(doc) = self.docs.get_mut(path) {
                            for actor in nfo.actors {
                                if !doc.actors.iter().any(|a| a.eq_ignore_ascii_case(&actor)) {
                                    doc.actors.push(actor);
                                }
                            }
                            for director in nfo.directors {
                                if !doc
                                    .directors
                                    .iter()
                                    .any(|d| d.eq_ignore_ascii_case(&director))
                                {
                                    doc.directors.push(director);
                                }
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(err) => nfo_errors.push(err),
                }
            }
        }

        if let Some(store) = credits {
            for (path, rec) in &store.items {
                if let Some(doc) = self.docs.get_mut(path) {
                    if !rec.actors.is_empty() || rec.user_edited_actors {
                        doc.actors = rec.actors.clone();
                    }
                    if !rec.directors.is_empty() || rec.user_edited_directors {
                        doc.directors = rec.directors.clone();
                    }
                }
            }
        }

        // Sync resolved actors and directors into `people` after user edits
        // take precedence so overridden NFO names never leak into `people`.
        for doc in self.docs.values_mut() {
            for person in doc.actors.iter().chain(doc.directors.iter()) {
                if !doc.people.iter().any(|p| p.eq_ignore_ascii_case(person)) {
                    doc.people.push(person.clone());
                }
            }
        }

        nfo_errors
    }

    /// Marks every file another indexed file carries the same content of.
    fn recompute_duplicates(&mut self) {
        for doc in self.docs.values_mut() {
            doc.duplicate = false;
        }
        let mut groups: HashMap<String, Vec<String>> = HashMap::new();
        for (path, doc) in self.docs.iter() {
            if let Some(key) = doc.digest.as_deref().or(doc.fingerprint.as_deref()) {
                groups.entry(key.to_owned()).or_default().push(path.clone());
            }
        }
        for group in groups.values() {
            if group.len() > 1 {
                for path in group {
                    if let Some(doc) = self.docs.get_mut(path) {
                        doc.duplicate = true;
                    }
                }
            }
        }
    }

    /// Runs one search against the index.
    pub fn search(&self, query: &SearchQuery) -> Vec<&SearchDoc> {
        let terms: Vec<String> = query
            .text
            .as_deref()
            .unwrap_or("")
            .split_whitespace()
            .map(|term| term.to_lowercase())
            .collect();
        let mut matches: Vec<&SearchDoc> = self
            .docs
            .values()
            .filter(|doc| {
                if !terms.is_empty() {
                    let haystack = doc.haystack();
                    if !terms.iter().all(|term| haystack.contains(term.as_str())) {
                        return false;
                    }
                }
                if let Some(format) = &query.format {
                    if &doc.format.to_lowercase() != format {
                        return false;
                    }
                }
                if let Some(year) = query.year_min {
                    if doc.year.is_none_or(|value| value < year) {
                        return false;
                    }
                }
                if let Some(year) = query.year_max {
                    if doc.year.is_none_or(|value| value > year) {
                        return false;
                    }
                }
                if let Some(resolution) = &query.resolution {
                    if !resolution_matches(doc.resolution.as_deref(), resolution) {
                        return false;
                    }
                }
                if let Some(codec) = &query.codec {
                    if !doc
                        .codecs
                        .iter()
                        .any(|candidate| candidate.to_lowercase().contains(codec.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(language) = &query.audio_language {
                    let wanted = normalize_language(language);
                    if !doc
                        .audio_languages
                        .iter()
                        .any(|candidate| normalize_language(candidate) == wanted)
                    {
                        return false;
                    }
                }
                if let Some(language) = &query.subtitle_language {
                    let wanted = normalize_language(language);
                    if !doc
                        .subtitle_languages
                        .iter()
                        .any(|candidate| normalize_language(candidate) == wanted)
                    {
                        return false;
                    }
                }
                if let Some(genre) = &query.genre {
                    if !doc
                        .genre
                        .as_deref()
                        .is_some_and(|value| value.to_lowercase().contains(genre.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(collection) = &query.collection {
                    if !doc
                        .collection
                        .as_deref()
                        .is_some_and(|value| value.to_lowercase().contains(collection.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(person) = &query.person {
                    if !doc
                        .people
                        .iter()
                        .chain(doc.actors.iter())
                        .chain(doc.directors.iter())
                        .any(|candidate| candidate.to_lowercase().contains(person.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(actor) = &query.actor {
                    if !doc
                        .actors
                        .iter()
                        .any(|candidate| candidate.to_lowercase().contains(actor.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(director) = &query.director {
                    if !doc
                        .directors
                        .iter()
                        .any(|candidate| candidate.to_lowercase().contains(director.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(artist) = &query.artist {
                    if !doc
                        .artist
                        .as_deref()
                        .is_some_and(|value| value.to_lowercase().contains(artist.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(album_artist) = &query.album_artist {
                    if !doc.album_artist.as_deref().is_some_and(|value| {
                        value.to_lowercase().contains(album_artist.as_str())
                    }) {
                        return false;
                    }
                }
                if let Some(album) = &query.album {
                    if !doc
                        .album
                        .as_deref()
                        .is_some_and(|value| value.to_lowercase().contains(album.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(composer) = &query.composer {
                    if !doc
                        .composer
                        .as_deref()
                        .is_some_and(|value| value.to_lowercase().contains(composer.as_str()))
                    {
                        return false;
                    }
                }
                if let Some(track) = query.track_number {
                    if doc.track_number != Some(track) {
                        return false;
                    }
                }
                if let Some(disc) = query.disc_number {
                    if doc.disc_number != Some(disc) {
                        return false;
                    }
                }
                if let Some(low) = query.min_bitrate_bps {
                    if doc.bitrate_bps.is_none_or(|value| value < low) {
                        return false;
                    }
                }
                if let Some(high) = query.max_bitrate_bps {
                    if doc.bitrate_bps.is_none_or(|value| value > high) {
                        return false;
                    }
                }
                if let Some(chapters) = query.has_chapters {
                    if doc.has_chapters != chapters {
                        return false;
                    }
                }
                if let Some(cover) = query.has_cover_art {
                    if doc.has_cover_art != cover {
                        return false;
                    }
                }
                if let Some(low) = query.min_duration_seconds {
                    if doc.duration_seconds.is_none_or(|value| value < low) {
                        return false;
                    }
                }
                if let Some(high) = query.max_duration_seconds {
                    if doc.duration_seconds.is_none_or(|value| value > high) {
                        return false;
                    }
                }
                if let Some(duplicate) = query.has_duplicate {
                    if doc.duplicate != duplicate {
                        return false;
                    }
                }
                true
            })
            .collect();
        if !query.sort.is_empty() {
            matches.sort_by(|left, right| {
                for spec in &query.sort {
                    let ordering = compare_docs(left, right, &spec.field);
                    let ordering = if spec.desc { ordering.reverse() } else { ordering };
                    if ordering != std::cmp::Ordering::Equal {
                        return ordering;
                    }
                }
                left.path.cmp(&right.path)
            });
        } else {
            // The default order is the catalog's own: title, then path.
            matches.sort_by(|left, right| {
                compare_docs(left, right, "title")
                    .then_with(|| compare_docs(left, right, "path"))
            });
        }
        matches
    }

    /// Loads the persisted index beside the catalog, when it exists and
    /// carries this version's documents.
    pub fn load_cache(path: &Path) -> R<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("library_search: reading {}: {e}", path.display()))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("library_search: parsing {}: {e}", path.display()))?;
        let version = value.get("version").and_then(Value::as_u64);
        if version != Some(1) && version != Some(u64::from(VERSION)) {
            return Ok(None);
        }
        let documents: Vec<SearchDoc> = serde_json::from_value(
            value
                .get("documents")
                .cloned()
                .unwrap_or_else(|| Value::Array(Vec::new())),
        )
        .map_err(|e| format!("library_search: decoding {}: {e}", path.display()))?;
        let mut index = Self::new();
        for doc in documents {
            index.put(doc);
        }
        index.generated_ns = value
            .get("generated_ns")
 .and_then(Value::as_u64)
            .unwrap_or(0);
        Ok(Some(index))
    }

    /// Writes the index beside the catalog so the next operation re-probes
    /// only what changed.
    pub fn save_cache(&self, path: &Path) -> R<()> {
        let documents: Vec<&SearchDoc> = self.docs.values().collect();
        let value = json!({
            "version": VERSION,
            "generated_ns": self.generated_ns,
            "documents": documents,
        });
        crate::queue::save(
            path,
            &serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?,
        )
    }
}

/// Orders two documents by one sort field.
fn compare_docs(left: &SearchDoc, right: &SearchDoc, field: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match field {
        "title" => left
            .title
            .to_lowercase()
            .cmp(&right.title.to_lowercase()),
        "year" => left.year.cmp(&right.year),
        "size" => left.size_bytes.cmp(&right.size_bytes),
        "duration" => left.duration_seconds.cmp(&right.duration_seconds),
        "path" => left.path.cmp(&right.path),
        "modified" => left.modified_ns.cmp(&right.modified_ns),
        "format" => left.format.cmp(&right.format),
        "resolution" => left.resolution.cmp(&right.resolution),
        "genre" => left.genre.cmp(&right.genre),
        "collection" => left.collection.cmp(&right.collection),
        "artist" => left
            .artist
            .as_deref()
            .unwrap_or("")
            .to_lowercase()
            .cmp(&right.artist.as_deref().unwrap_or("").to_lowercase()),
        "album" => left
            .album
            .as_deref()
            .unwrap_or("")
            .to_lowercase()
            .cmp(&right.album.as_deref().unwrap_or("").to_lowercase()),
        "bitrate" => left.bitrate_bps.cmp(&right.bitrate_bps),
        "track" => left.track_number.cmp(&right.track_number),
        _ => Ordering::Equal,
    }
}

/// Whether one resolution filter matches one indexed resolution. The filter
/// may be the full "1920x1080", a height with or without its "p" ("1080",
/// "1080p") or any substring of the indexed resolution.
fn resolution_matches(indexed: Option<&str>, filter: &str) -> bool {
    let Some(indexed) = indexed else {
        return false;
    };
    let filter = filter.trim().to_lowercase();
    if filter.is_empty() {
        return true;
    }
    if indexed.to_lowercase().contains(&filter) {
        return true;
    }
    let bare = filter.trim_end_matches('p');
    if !bare.is_empty() && bare.chars().all(|c| c.is_ascii_digit()) {
        if let Some(height) = indexed.rsplit_once('x').map(|(_, height)| height) {
            return height == bare;
        }
    }
    false
}

/// Normalizes one language to its three-letter code: a full name folds to
/// the code the containers carry, and an unknown text passes through folded.
pub fn normalize_language(language: &str) -> String {
    let text = language.trim().to_lowercase();
    match text.as_str() {
        "en" | "eng" | "english" => "eng".to_owned(),
        "es" | "spa" | "spanish" | "castilian" => "spa".to_owned(),
        "fr" | "fre" | "fra" | "french" => "fre".to_owned(),
        "de" | "ger" | "deu" | "german" => "ger".to_owned(),
        "it" | "ita" | "italian" => "ita".to_owned(),
        "ja" | "jpn" | "japanese" => "jpn".to_owned(),
        "ko" | "kor" | "korean" => "kor".to_owned(),
        "zh" | "chi" | "zho" | "chinese" | "mandarin" => "chi".to_owned(),
        "ru" | "rus" | "russian" => "rus".to_owned(),
        "pt" | "por" | "portuguese" => "por".to_owned(),
        "nl" | "nld" | "dut" | "dutch" => "dut".to_owned(),
        "sv" | "swe" | "swedish" => "swe".to_owned(),
        "no" | "nor" | "norwegian" => "nor".to_owned(),
        "pl" | "pol" | "polish" => "pol".to_owned(),
        "tr" | "tur" | "turkish" => "tur".to_owned(),
        "ar" | "ara" | "arabic" => "ara".to_owned(),
        "hi" | "hin" | "hindi" => "hin".to_owned(),
        "und" | "unknown" | "undetermined" => "und".to_owned(),
        other => other.to_owned(),
    }
}

/// The codec identifier one video codec enum variant carries, the same
/// identifiers the file names use.
fn video_codec_str(codec: &VideoCodec) -> &'static str {
    match codec {
        VideoCodec::Av1 => "av1",
        VideoCodec::Hevc => "hevc",
        VideoCodec::Vp9 => "vp9",
        VideoCodec::H264 => "h264",
        VideoCodec::Mpeg2 => "mpeg2",
        VideoCodec::Xvid => "xvid",
        VideoCodec::Divx => "divx",
    }
}

/// Builds one indexed document from one catalog entry: the catalogued title
/// and the file name's tags first, then the container's own metadata when
/// the file is a readable Matroska or ISO base media file, and finally the
/// wider in-house extraction under one field selection, folded in
/// additively so nothing an earlier step found is discarded.
fn index_entry(entry: &CatalogEntry, selection: &FieldSelection) -> SearchDoc {
    let path = Path::new(&entry.path);
    let tags = crate::media_organizer::auto_tag(path);
    let (title, format) = match &entry.title {
        Title::Movie { name } => (name.clone(), "movie".to_owned()),
        Title::Episode {
            show,
            season,
            episode,
        } => (
            format!("{show} S{season:02}E{episode:02}"),
            "episode".to_owned(),
        ),
    };
    let mut doc = SearchDoc {
        path: entry.path.clone(),
        title,
        format,
        year: tags.year.filter(|year| *year > 0).map(i64::from),
        people: Vec::new(),
        actors: Vec::new(),
        directors: Vec::new(),
        genre: None,
        collection: None,
        audio_languages: Vec::new(),
        subtitle_languages: Vec::new(),
        resolution: resolution_from_height(tags.resolution),
        codecs: tags
            .video_codec
            .as_ref()
            .map(|codec| vec![video_codec_str(codec).to_owned()])
            .unwrap_or_default(),
        duration_seconds: None,
        size_bytes: entry.size,
        modified_ns: entry.modified_ns,
        digest: entry.digest.clone(),
        fingerprint: entry.fingerprint.clone(),
        duplicate: false,
        artist: None,
        album_artist: None,
        album: None,
        track_number: None,
        track_total: None,
        disc_number: None,
        disc_total: None,
        composer: None,
        bitrate_bps: None,
        has_chapters: false,
        has_cover_art: false,
        probed: selection.names().into_iter().map(str::to_owned).collect(),
        indexed_at_ns: now_ns(),
    };
    match extension_of(path).to_ascii_lowercase().as_str() {
        "mkv" => probe_mkv(path, &mut doc),
        "mp4" | "m4v" | "mov" => probe_mp4(path, &mut doc),
        "m4a" | "m4b" | "alac" => {
            doc.format = "audio".to_owned();
            probe_mp4(path, &mut doc);
        }
        other => {
            if matches!(
                other,
                "mp3" | "mp2" | "flac" | "aac" | "ogg" | "oga" | "opus" | "wav" | "wave"
                | "wma" | "aif" | "aiff" | "aifc" | "mka" | "amr" | "au" | "snd" | "caf"
                | "ac3" | "eac3" | "dts" | "wv" | "ape" | "mpc" | "pcm" | "pvf" | "sf"
            ) {
                doc.format = "audio".to_owned();
            } else if crate::media_metadata::IMAGE_EXTENSIONS.contains(&other) {
                doc.format = "photo".to_owned();
            }
        }
    }
    fold_extraction(&mut doc, path, selection);
    if doc.title.trim().is_empty() {
        doc.title = file_stem(path);
    }
    doc
}

/// Folds one file's in-house extraction into its document additively: every
/// value the catalog and container readers already found stays exactly as it
/// is, and every wider field the extraction states joins the document. A
/// file whose container extraction cannot run keeps its document untouched.
fn fold_extraction(doc: &mut SearchDoc, path: &Path, selection: &FieldSelection) {
    let Ok(extracted) = crate::media_metadata::extract_file(path, selection) else {
        // Leave failed reads eligible for a retry on the next sync.
        doc.probed.clear();
        return;
    };
    let stem = file_stem(path);
    if let Some(descriptive) = &extracted.descriptive {
        // The container title outranks the file name, but never outranks a
        // title an earlier reader or the catalog already stated.
        if let Some(title) = foldable_text(descriptive.title.as_deref()) {
            let current = doc.title.trim();
            if current.is_empty() || current == stem {
                doc.title = title;
            }
        }
        if doc.artist.is_none() {
            doc.artist = foldable_text(descriptive.artist.as_deref());
        }
        if doc.album_artist.is_none() {
            doc.album_artist = foldable_text(descriptive.album_artist.as_deref());
        }
        if doc.album.is_none() {
            doc.album = foldable_text(descriptive.album.as_deref());
        }
        if doc.composer.is_none() {
            doc.composer = foldable_text(descriptive.composer.as_deref());
        }
        if doc.track_number.is_none() {
            doc.track_number = descriptive
                .track_number
                .filter(|number| *number > 0)
                .map(u32::from);
        }
        if doc.track_total.is_none() {
            doc.track_total = descriptive
                .track_total
                .filter(|number| *number > 0)
                .map(u32::from);
        }
        if doc.disc_number.is_none() {
            doc.disc_number = descriptive
                .disc_number
                .filter(|number| *number > 0)
                .map(u32::from);
        }
        if doc.disc_total.is_none() {
            doc.disc_total = descriptive
                .disc_total
                .filter(|number| *number > 0)
                .map(u32::from);
        }
        if doc.year.is_none() {
            if let Some(year) = descriptive.year.filter(|year| *year > 0) {
                doc.year = Some(i64::from(year));
            }
        }
        if let Some(genre) = foldable_text(descriptive.genre.as_deref()) {
            doc.genre.get_or_insert(genre);
        }
        if let Some(collection) = foldable_text(descriptive.collection.as_deref()) {
            doc.collection.get_or_insert(collection);
        }
        if let Some(language) = foldable_text(descriptive.language.as_deref()) {
            let code = normalize_language(&language);
            if !code.is_empty() && !doc.audio_languages.contains(&code) {
                doc.audio_languages.push(code);
            }
        }
        // Every credited name joins the people list without repeating one
        // an earlier reader already placed there.
        for credited in [
            descriptive.artist.as_deref().unwrap_or(""),
            descriptive.album_artist.as_deref().unwrap_or(""),
            descriptive.composer.as_deref().unwrap_or(""),
        ] {
            for person in split_people(credited) {
                if !doc.people.contains(&person) {
                    doc.people.push(person);
                }
            }
        }
        for person in &descriptive.people {
            if !doc.people.contains(person) {
                doc.people.push(person.clone());
            }
        }
        for actor in &descriptive.actors {
            if !doc.actors.contains(actor) {
                doc.actors.push(actor.clone());
            }
        }
        for director in &descriptive.directors {
            if !doc.directors.contains(director) {
                doc.directors.push(director.clone());
            }
        }
    }
    if let Some(technical) = &extracted.technical {
        if doc.duration_seconds.is_none() {
            if let Some(seconds) = technical.duration_seconds.filter(|seconds| *seconds > 0.0) {
                doc.duration_seconds = Some(seconds as u64);
            }
        }
        if doc.bitrate_bps.is_none() {
            doc.bitrate_bps = technical.bitrate_bps;
        }
        if doc.resolution.is_none() {
            if let (Some(width), Some(height)) = (technical.width, technical.height) {
                if width > 0 && height > 0 {
                    doc.resolution = Some(format!("{width}x{height}"));
                }
            }
        }
    }
    if let Some(streams) = &extracted.streams {
        for stream in streams {
            if !stream.codec.is_empty() && !doc.codecs.contains(&stream.codec) {
                doc.codecs.push(stream.codec.clone());
            }
            let Some(language) = stream
                .language
                .as_deref()
                .map(str::trim)
                .filter(|code| code.len() == 3)
                .map(str::to_lowercase)
            else {
                continue;
            };
            let bucket = match stream.kind.as_str() {
                "audio" => &mut doc.audio_languages,
                "subtitle" => &mut doc.subtitle_languages,
                _ => continue,
            };
            if !bucket.contains(&language) {
                bucket.push(language);
            }
        }
    }
    doc.has_chapters = extracted
        .chapters
        .as_ref()
        .is_some_and(|chapters| !chapters.is_empty());
    doc.has_cover_art = extracted
        .cover_art
        .as_ref()
        .is_some_and(|cover_art| !cover_art.is_empty());
}

/// The text one folded field carries: trimmed, and `None` when it is blank.
fn foldable_text(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

/// Reads the Matroska container's own metadata: its title, duration, track
/// languages and codecs, and its tags (genre, part-of-set, people).
fn probe_mkv(path: &Path, doc: &mut SearchDoc) {
    let Ok(meta) = crate::media_pipeline::mkv::read_mkv_metadata(path) else {
        return;
    };
    if let Some(title) = meta.title.as_deref().map(str::trim).filter(|text| !text.is_empty()) {
        doc.title = title.to_owned();
    }
    if meta.duration_ms > 0 {
        doc.duration_seconds = Some(meta.duration_ms / 1000);
    }
    for track in &meta.tracks {
        if !track.codec_id.is_empty() && !doc.codecs.contains(&track.codec_id) {
            doc.codecs.push(track.codec_id.clone());
        }
        match track.track_type {
            1 => {
                if track.width > 0 && track.height > 0 {
                    doc.resolution = Some(format!("{}x{}", track.width, track.height));
                }
            }
            2 => {
                let language = language_code(track.language);
                if !language.is_empty() && !doc.audio_languages.contains(&language) {
                    doc.audio_languages.push(language);
                }
            }
            17 | 0x20 => {
                let language = language_code(track.language);
                if !language.is_empty() && !doc.subtitle_languages.contains(&language) {
                    doc.subtitle_languages.push(language);
                }
            }
            _ => {}
        }
    }
    for (name, value) in &meta.tags {
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        let key = name.replace(['_', ' ', '-'], "").to_ascii_uppercase();
        match key.as_str() {
            "GENRE" => {
                doc.genre.get_or_insert_with(|| value.to_owned());
            }
            "PARTOFSET" | "COLLECTION" | "SET" => {
                doc.collection.get_or_insert_with(|| value.to_owned());
            }
            "TITLE" => {
                if doc.title.trim().is_empty() {
                    doc.title = value.to_owned();
                }
            }
            "DIRECTOR" | "DIRECTORS" => {
                for person in split_people(value) {
                    if !doc.directors.contains(&person) {
                        doc.directors.push(person.clone());
                    }
                    if !doc.people.contains(&person) {
                        doc.people.push(person);
                    }
                }
            }
            "ACTOR" | "ACTORS" | "CAST" => {
                for person in split_people(value) {
                    if !doc.actors.contains(&person) {
                        doc.actors.push(person.clone());
                    }
                    if !doc.people.contains(&person) {
                        doc.people.push(person);
                    }
                }
            }
            "PERFORMER" | "PERFORMERS" | "WRITER" | "WRITERS" | "SCREENPLAY" | "AUTHOR"
            | "COMPOSER" | "CREATEDBY" => {
                for person in split_people(value) {
                    if !doc.people.contains(&person) {
                        doc.people.push(person);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Reads the ISO base media file's own metadata: its container tags (title,
/// genre, collection, year, people) and its track codecs, languages, picture
/// sizes and durations.
fn probe_mp4(path: &Path, doc: &mut SearchDoc) {
    if let Ok(meta) = crate::media_pipeline::mp4::read_mp4_metadata(path) {
        if let Some(title) = meta
            .title
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            doc.title = title.to_owned();
        }
        if let Some(genre) = meta
            .genre
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            doc.genre.get_or_insert_with(|| genre.to_owned());
        }
        if let Some(collection) = meta
            .collection
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            doc.collection.get_or_insert_with(|| collection.to_owned());
        }
        if doc.year.is_none() {
            if let Some(year) = meta.year.filter(|year| *year > 0) {
                doc.year = Some(year);
            }
        }
        for raw_person in &meta.people {
            for person in split_people(raw_person) {
                if !doc.people.contains(&person) {
                    doc.people.push(person);
                }
            }
        }
        for raw_actor in &meta.actors {
            for actor in split_people(raw_actor) {
                if !doc.actors.contains(&actor) {
                    doc.actors.push(actor);
                }
            }
        }
        for raw_director in &meta.directors {
            for director in split_people(raw_director) {
                if !doc.directors.contains(&director) {
                    doc.directors.push(director);
                }
            }
        }
    }
    let Ok(tracks) = crate::media_pipeline::mp4::inspect_tracks_streaming(path) else {
        return;
    };
    let mut longest: Option<u64> = None;
    for track in &tracks {
        if !track.codec.is_empty() && !doc.codecs.contains(&track.codec) {
            doc.codecs.push(track.codec.clone());
        }
        if track.timescale > 0 && track.duration_ticks > 0 {
            let seconds = track.duration_ticks / u64::from(track.timescale);
            if longest.is_none_or(|best| seconds > best) {
                longest = Some(seconds);
            }
        }
        if track.is_video() && track.width > 0 && track.height > 0 {
            doc.resolution = Some(format!("{}x{}", track.width, track.height));
        } else if track.is_audio() {
            let language = language_code(track.language);
            if !language.is_empty() && !doc.audio_languages.contains(&language) {
                doc.audio_languages.push(language);
            }
        } else if track.is_subtitle() {
            let language = language_code(track.language);
            if !language.is_empty() && !doc.subtitle_languages.contains(&language) {
                doc.subtitle_languages.push(language);
            }
        }
    }
    doc.duration_seconds = longest.filter(|seconds| *seconds > 0);
}

/// Splits one tag value into individual people on the separators containers
/// and taggers use, preserving every entry and full name without truncation.
fn split_people(value: &str) -> Vec<String> {
    value
        .split([',', ';', '/'])
        .map(str::trim)
        .filter(|person| !person.is_empty())
        .map(|person| person.to_owned())
        .collect()
}

/// Reads one Matroska language element into its three-letter code.
fn language_code(language: [u8; 3]) -> String {
    let text = String::from_utf8_lossy(&language)
        .trim()
        .to_ascii_lowercase();
    if text.len() == 3 && text.chars().all(|c| c.is_ascii_lowercase()) {
        text
    } else {
        String::new()
    }
}

/// Turns a picture height into the indexed resolution text. The heights the
/// product's own tagger recognizes carry their standard picture size; any
/// other stated height is indexed with an unknown width so a height filter
/// still finds it.
fn resolution_from_height(height: Option<u32>) -> Option<String> {
    match height {
        None | Some(0) => None,
        Some(480) => Some("854x480".to_owned()),
        Some(576) => Some("1024x576".to_owned()),
        Some(720) => Some("1280x720".to_owned()),
        Some(1080) => Some("1920x1080".to_owned()),
        Some(1440) => Some("2560x1440".to_owned()),
        Some(2160) => Some("3840x2160".to_owned()),
        Some(4320) => Some("7680x4320".to_owned()),
        Some(other) => Some(format!("0x{other}")),
    }
}

fn extension_of(path: &Path) -> String {
    path.extension()
        .map(|extension| extension.to_string_lossy().to_string())
        .unwrap_or_default()
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_default()
}

fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

fn kind_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "a list",
        Value::Object(_) => "an object",
    }
}

fn integer_field(value: &Value, key: &str) -> R<i64> {
    match value {
        Value::Number(number) => number.as_i64().filter(|value| *value >= 0).ok_or_else(|| {
            format!("The library search {key} must be a whole number of 0 or more")
        }),
        other => Err(format!(
            "The library search {key} must be a whole number, not {}",
            kind_name(other)
        )),
    }
}

fn first_present(input: &Value, keys: &[&str]) -> R<Option<String>> {
    for key in keys {
        if let Some(value) = input.get(*key).filter(|value| !value.is_null()) {
            return Some(
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("The library search {key} must be text")),
            )
            .transpose();
        }
    }
    Ok(None)
}

/// The fields one action of the library search operation reads. A field the
/// operation reads but this list refuses would be unreachable from the
/// command line; one listed here but not read would pass the gate and then
/// be refused deeper in.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    let allowed: &[&str] = match action {
        "search" => &[
            "action",
            "root",
            "directory",
            "digest",
            "workers",
            "query",
            "text",
            "q",
            "filters",
            "format",
            "year_min",
            "year_max",
            "resolution",
            "codec",
            "audio_language",
            "subtitle_language",
            "genre",
            "collection",
            "person",
            "actor",
            "director",
            "artist",
            "album_artist",
            "album",
            "composer",
            "track_number",
            "disc_number",
            "min_bitrate_bps",
            "max_bitrate_bps",
            "has_chapters",
            "has_cover_art",
            "min_duration_seconds",
            "max_duration_seconds",
            "has_duplicate",
            "include_nfo",
            "refresh",
            "fields",
            "sort",
            "limit",
            "offset",
            "saved",
        ],
        "save" => &[
            "action",
            "name",
            "query",
            "text",
            "q",
            "filters",
            "format",
            "year_min",
            "year_max",
            "resolution",
            "codec",
            "audio_language",
            "subtitle_language",
            "genre",
            "collection",
            "person",
            "actor",
            "director",
            "artist",
            "album_artist",
            "album",
            "composer",
            "track_number",
            "disc_number",
            "min_bitrate_bps",
            "max_bitrate_bps",
            "has_chapters",
            "has_cover_art",
            "min_duration_seconds",
            "max_duration_seconds",
            "has_duplicate",
            "include_nfo",
            "sort",
            "limit",
            "offset",
        ],
        "list_saved" => &["action"],
        "delete_saved" => &["action", "name"],
        "index" | "reindex" => &[
            "action",
            "root",
            "directory",
            "digest",
            "workers",
            "include_nfo",
            "refresh",
            "fields",
        ],
        other => return Err(format!("Unknown library_search action {other}")),
    };
    Ok(allowed)
}

/// The catalog directory one operation reads: the request's directory, or
/// the configured catalog directory.
fn argument_dir(input: &Value, config: &Config) -> R<PathBuf> {
    match input.get("directory") {
        None => Ok(config.catalog_dir.clone()),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Err("The library search needs a catalog directory.".into())
            } else {
                Ok(PathBuf::from(trimmed))
            }
        }
        Some(_) => Err("The library search catalog directory must be a text path.".into()),
    }
}

/// The saved-search folder: the `library.search.saved_path` setting when it
/// names one, the product's data folder otherwise.
fn saved_searches_path() -> PathBuf {
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text("library.search.saved_path").ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty());
    match configured {
        Some(folder) => {
            let path = PathBuf::from(folder);
            if path.extension().is_some_and(|extension| extension == "json") {
                path
            } else {
                path.join(SAVED_SEARCHES_FILE)
            }
        }
        None => crate::queue::home().join(SAVED_SEARCHES_FILE),
    }
}

/// The default sort the `library.search.default_sort` setting carries, when
/// it names one and it parses.
fn default_sort() -> Vec<SortSpec> {
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text("library.search.default_sort").ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty());
    match configured {
        Some(text) => vec![SortSpec::from_json(&Value::String(text))
            .unwrap_or_else(|_| SortSpec {
                field: "title".to_owned(),
                desc: false,
            })],
        None => vec![SortSpec {
            field: "title".to_owned(),
            desc: false,
        }],
    }
}

/// Loads the saved searches, dropping the entries that no longer parse so
/// one corrupted document cannot lock the whole library out of its saved
/// searches.
fn load_saved_searches() -> R<Vec<SavedSearch>> {
    let path = saved_searches_path();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("library_search: reading {}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("library_search: parsing {}: {e}", path.display()))?;
    let searches = value
        .get("searches")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut loaded = Vec::new();
    for entry in searches {
        if let Ok(saved) = SavedSearch::from_json(&entry) {
            loaded.push(saved);
        }
    }
    Ok(loaded)
}

/// Writes the saved searches back, replacing the file's whole content.
fn save_saved_searches(searches: &[SavedSearch]) -> R<()> {
    let path = saved_searches_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("library_search: creating {}: {e}", parent.display()))?;
    }
    let value = json!({
        "version": VERSION,
        "searches": searches.iter().map(SavedSearch::to_json).collect::<Vec<_>>(),
    });
    crate::queue::save(
        &path,
        &serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?,
    )
}

/// Resolves the library root one operation reads: the request's root, or
/// the movie folder the settings name.
fn resolve_root(input: &Value) -> R<PathBuf> {
    if let Some(root) = input.get("root").filter(|value| !value.is_null()) {
        let root = root
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .ok_or("The library search root must be a folder path")?;
        let path = PathBuf::from(root);
        if !path.is_dir() {
            return Err(format!(
                "library_search: the root {} is not a folder",
                path.display()
            ));
        }
        return Ok(path);
    }
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text("disc.movie_folder").ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty());
    match configured {
        Some(folder) => {
            let path = PathBuf::from(folder);
            if path.is_dir() {
                Ok(path)
            } else {
                Err(format!(
                    "library_search: the configured movie folder {} is not a folder; name one with root",
                    path.display()
                ))
            }
        }
        None => Err(
            "library_search: Name a library root first with root or the movie folder setting"
                .to_owned(),
        ),
    }
}

/// Opens the catalog for one operation, scanning the root first when the
/// request names one so the index never trails the library, then brings the
/// persisted index in line with it incrementally and overlays dynamic sibling
/// NFO credits (when enabled) and persisted credit edits.
fn open_indexed_catalog(
    input: &Value,
    config: &Config,
    force_rebuild: bool,
    include_nfo: bool,
) -> R<(
    Catalog,
    SearchIndex,
    SyncStats,
    PathBuf,
    bool,
    Vec<disc_library::actor_director_search_core::NfoSidecarError>,
)> {
    let root = resolve_root(input)?;
    let catalog_dir = argument_dir(input, config)?;
    let digest = match input.get("digest") {
        None | Some(Value::Null) => config.digest_content,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("The library search digest must be true or false.".into()),
    };
    let workers = match input.get("workers") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let count = integer_field(value, "workers")?;
            usize::try_from(count)
                .map_err(|_| "The library search workers exceeds address space".to_owned())
                .map(|n| (n > 0).then_some(n))?
        }
    };
    let refresh = refresh_mode_for(input)?;
    let selection = field_selection_for(input)?;
    let mut catalog = Catalog::open(&catalog_dir)?;
    catalog
        .scan(&root, &config.scan)
        .map_err(|e| format!("library_search: scanning {}: {e}", root.display()))?;
    if digest {
        catalog
            .digest_missing()
            .map_err(|e| format!("library_search: digesting {}: {e}", root.display()))?;
    }
    catalog
        .persist()
        .map_err(|e| format!("library_search: persisting the catalog: {e}"))?;
    let cache_path = catalog_dir.join(INDEX_CACHE_FILE);
    let mut index = SearchIndex::load_cache(&cache_path)
        .or_else(|error| if force_rebuild { Ok(None) } else { Err(error) })?
        .unwrap_or_default();
    let previous = force_rebuild.then(|| std::mem::take(&mut index));
    let stats = index
        .sync_with_options(&catalog, workers, refresh, &selection)
        .map_err(|e| format!("library_search: indexing {}: {e}", root.display()))?;
    if let Some(previous) = previous {
        for doc in index.docs.values_mut() {
            if let Some(old) = previous.docs.get(&doc.path) {
                doc.retain_metadata(old);
            }
        }
    }
    // Persist container-probed documents before applying dynamic NFO sidecars
    // and user credit overrides so toggling `library.credits.include_nfo` or
    // editing/deleting NFO files or credit edits always takes effect immediately.
    index
        .save_cache(&cache_path)
        .map_err(|e| format!("library_search: writing the search index: {e}"))?;
    let credits = crate::actor_director_tag_search::load_credits_store(&catalog_dir).ok();
    let nfo_errors =
        index.apply_nfo_and_credit_overrides(include_nfo, credits.as_ref(), stats.workers);
    Ok((catalog, index, stats, catalog_dir, include_nfo, nfo_errors))
}

/// One search result row, as the report carries it.
fn result_json(doc: &SearchDoc) -> Value {
    json!({
        "path": doc.path,
        "title": doc.title,
        "format": doc.format,
        "year": doc.year,
        "people": doc.people,
        "actors": doc.actors,
        "directors": doc.directors,
        "genre": doc.genre,
        "collection": doc.collection,
        "audio_languages": doc.audio_languages,
        "subtitle_languages": doc.subtitle_languages,
        "resolution": doc.resolution,
        "codecs": doc.codecs,
        "duration_seconds": doc.duration_seconds,
        "size_bytes": doc.size_bytes,
        "modified_ns": doc.modified_ns,
        "digest": doc.digest,
        "fingerprint": doc.fingerprint,
        "duplicate": doc.duplicate,
        "artist": doc.artist,
        "album_artist": doc.album_artist,
        "album": doc.album,
        "track_number": doc.track_number,
        "track_total": doc.track_total,
        "disc_number": doc.disc_number,
        "disc_total": doc.disc_total,
        "composer": doc.composer,
        "bitrate_bps": doc.bitrate_bps,
        "has_chapters": doc.has_chapters,
        "has_cover_art": doc.has_cover_art,
    })
}

/// The library search operation: one compound question over the whole media
/// library, the same question the interface, the command line and the
/// request surface all ask.
///
/// # Errors
///
/// Returns [`String`] when the request names an unknown field or action, an
/// unreadable root or catalog, or a malformed query.
pub fn operation(input: &Value, config: &Config) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "search".to_owned());
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "Unknown library_search action {action:?}; use {}",
            ACTIONS.join(", ")
        ));
    }
    match action.as_str() {
        "search" => search_operation(input, config),
        "save" => save_operation(input),
        "list_saved" => Ok(json!({
            "action": "list_saved",
            "path": saved_searches_path().display().to_string(),
            "searches": load_saved_searches()?.iter().map(SavedSearch::to_json).collect::<Vec<_>>(),
        })),
        "delete_saved" => delete_saved_operation(input),
        "index" | "reindex" => index_operation(input, config, action == "reindex"),
        _ => unreachable!("the action membership check above covers every action"),
    }
}

/// Runs one search: the saved search when the request names one, the
/// request's own query otherwise, over a freshly synced index.
fn search_operation(input: &Value, config: &Config) -> R<Value> {
    let saved_name = input
        .get("saved")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let mut query = match saved_name {
        Some(name) => {
            let searches = load_saved_searches()?;
            let saved = searches
                .iter()
                .find(|saved| saved.name == name)
                .ok_or_else(|| format!("library_search: no saved search named {name:?}"))?;
            saved.query.overridden_by(input)?
        }
        None => SearchQuery::from_request(input)?,
    };
    let requested_include_nfo = query.include_nfo.unwrap_or_else(include_nfo_setting);
    let (catalog, index, stats, catalog_dir, include_nfo, nfo_errors) =
        open_indexed_catalog(input, config, false, requested_include_nfo)?;
    if query.sort.is_empty() {
        query.sort = default_sort();
    }
    let matches = index.search(&query);
    let offset = query.offset.unwrap_or(0).min(matches.len());
    let end = query
        .limit
        .map(|limit| (offset + limit).min(matches.len()))
        .unwrap_or(matches.len());
    let page: Vec<&SearchDoc> = matches[offset..end].iter().copied().collect();
    Ok(json!({
        "action": "search",
        "root": resolve_root(input)?.display().to_string(),
        "catalog_dir": catalog_dir.display().to_string(),
        "saved": saved_name,
        "query": query.to_json(),
        "sort": query.sort.iter().map(SortSpec::to_json).collect::<Vec<_>>(),
        "offset": offset,
        "limit": query.limit,
        "matched": matches.len(),
        "returned": page.len(),
        "total_indexed": index.len(),
        "indexed_files": catalog.entries().len(),
        "workers": stats.workers,
        "include_nfo": include_nfo,
        "nfo_errors": nfo_errors,
        "refresh": stats.refresh,
        "incremental": {
            "added": stats.added,
            "updated": stats.updated,
            "removed": stats.removed,
            "kept": stats.kept,
        },
        "indexed_fields": INDEXED_FIELDS,
        "results": page.iter().map(|doc| result_json(doc)).collect::<Vec<_>>(),
    }))
}

/// Saves one named search: the request's query, stored under the name the
/// interface and the command line call it by.
fn save_operation(input: &Value) -> R<Value> {
    let name = input
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("library_search: A saved search needs a name")?;
    let query = SearchQuery::from_request(input)?;
    let query_json = query.to_json();
    let mut searches = load_saved_searches()?;
    match searches.iter().position(|saved| saved.name == name) {
        Some(index) => searches[index] = SavedSearch {
            name: name.to_owned(),
            query,
        },
        None => searches.push(SavedSearch {
            name: name.to_owned(),
            query,
        }),
    }
    save_saved_searches(&searches)?;
    Ok(json!({
        "action": "save",
        "name": name,
        "path": saved_searches_path().display().to_string(),
        "query": query_json,
        "saved": searches.len(),
    }))
}

/// Drops one named saved search.
fn delete_saved_operation(input: &Value) -> R<Value> {
    let name = input
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("library_search: A saved search needs a name")?;
    let mut searches = load_saved_searches()?;
    let before = searches.len();
    searches.retain(|saved| saved.name != name);
    if searches.len() == before {
        return Err(format!("library_search: no saved search named {name:?}"));
    }
    save_saved_searches(&searches)?;
    Ok(json!({
        "action": "delete_saved",
        "name": name,
        "path": saved_searches_path().display().to_string(),
        "saved": searches.len(),
    }))
}

/// Reports or rebuilds the index: how many files it carries and what one
/// incremental sync re-probed.
fn index_operation(input: &Value, config: &Config, force_rebuild: bool) -> R<Value> {
    let requested_include_nfo = include_nfo_for(input)?;
    let (_, index, stats, catalog_dir, include_nfo, nfo_errors) =
        open_indexed_catalog(input, config, force_rebuild, requested_include_nfo)?;
    Ok(json!({
        "action": if force_rebuild {"reindex"} else {"index"},
        "root": resolve_root(input)?.display().to_string(),
        "catalog_dir": catalog_dir.display().to_string(),
        "documents": index.len(),
        "generated_ns": index.generated_ns(),
        "workers": stats.workers,
        "include_nfo": include_nfo,
        "nfo_errors": nfo_errors,
        "refresh": stats.refresh,
        "incremental": {
            "added": stats.added,
            "updated": stats.updated,
            "removed": stats.removed,
            "kept": stats.kept,
        },
        "indexed_fields": INDEXED_FIELDS,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library_catalog::ScanOptions;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("library-search-{tag}-{}", now_ns()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Writes real files into a fresh root and scans them into a catalog,
    /// the way the product's own scan does.
    fn scanned_catalog(root: &Path, files: &[(&str, &[u8])]) -> Catalog {
        std::fs::create_dir_all(root).unwrap();
        for (name, content) in files {
            let path = root.join(name);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&path, content).unwrap();
        }
        let mut catalog = Catalog::open(&root.join(".catalog")).unwrap();
        catalog
            .scan(root, &ScanOptions::default())
            .expect("the scan catalogs the written files");
        catalog.persist().unwrap();
        catalog
    }

    #[test]
    fn index_builds_one_document_per_catalog_entry() {
        let root = temp_dir("build");
        let catalog = scanned_catalog(
            &root,
            &[
                ("blade runner (2017).mkv", b"not really a mkv"),
                ("dune (2021).mp4", b"not really a mp4"),
            ],
        );
        let index = SearchIndex::build(&catalog).unwrap();
        assert_eq!(index.len(), 2);
        let doc = index
            .all()
            .find(|doc| doc.path.ends_with(".mkv"))
            .expect("the mkv is indexed");
        assert_eq!(doc.format, "movie");
        assert_eq!(doc.year, Some(2017));
        assert!(doc.size_bytes > 0);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn incremental_sync_reprobes_only_changed_files() {
        let root = temp_dir("sync");
        let catalog = scanned_catalog(
            &root,
            &[("a (2001).mkv", b"aaa"), ("b (2002).mkv", b"bb"), ("c.mkv", b"cc")],
        );
        let mut index = SearchIndex::build(&catalog).unwrap();
        // Grow the library: one file changes, one file appears.
        std::fs::write(root.join("b (2002).mkv"), b"bbbbbb").unwrap();
        std::fs::write(root.join("d.mkv"), b"dddd").unwrap();
        let mut grown = Catalog::open(&root.join(".catalog")).unwrap();
        grown.scan(&root, &ScanOptions::default()).unwrap();
        let stats = index.sync_with(&grown).unwrap();
        assert_eq!(stats.added, 1, "the new file is added");
        assert_eq!(stats.updated, 1, "the changed file is re-probed");
        assert_eq!(stats.kept, 2, "the untouched files are kept");
        assert_eq!(stats.removed, 0);
        assert_eq!(index.len(), 4);
        // An untouched library re-probes nothing.
        let stats = index.sync_with(&grown).unwrap();
        assert_eq!(stats.added, 0);
        assert_eq!(stats.updated, 0);
        assert_eq!(stats.removed, 0);
        assert_eq!(stats.kept, 4);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn metadata_is_not_retained_across_file_revisions() {
        let current = SearchDoc {
            path: "feature.mkv".into(),
            size_bytes: 1024,
            modified_ns: 100,
            digest: Some("first".into()),
            fingerprint: Some("original".into()),
            title: "feature".into(),
            codecs: vec!["av1".into()],
            probed: BTreeSet::from(["streams".into()]),
            ..SearchDoc::default()
        };
        let previous = SearchDoc {
            title: "Opening".into(),
            artist: Some("Ensemble".into()),
            track_number: Some(2),
            duration_seconds: Some(180),
            has_chapters: true,
            has_cover_art: true,
            people: vec!["Director".into()],
            codecs: vec!["h264".into()],
            audio_languages: vec!["eng".into()],
            subtitle_languages: vec!["fra".into()],
            probed: BTreeSet::from(["descriptive".into()]),
            ..current.clone()
        };
        for mut doc in [
            SearchDoc { size_bytes: 2048, ..current.clone() },
            SearchDoc { modified_ns: 101, ..current.clone() },
            SearchDoc { digest: Some("second".into()), ..current.clone() },
            SearchDoc { fingerprint: None, ..current },
        ] {
            let fresh = doc.clone();
            doc.retain_metadata(&previous);
            assert_eq!(doc, fresh);
        }
    }

    #[test]
    fn sync_drops_files_the_catalog_no_longer_holds() {
        let root = temp_dir("drop");
        let catalog = scanned_catalog(&root, &[("a.mkv", b"aaa")]);
        let mut index = SearchIndex::build(&catalog).unwrap();
        std::fs::remove_file(root.join("a.mkv")).unwrap();
        let mut shrunk = Catalog::open(&root.join(".catalog")).unwrap();
        shrunk.scan(&root, &ScanOptions::default()).unwrap();
        let stats = index.sync_with(&shrunk).unwrap();
        assert_eq!(stats.removed, 1);
        assert!(index.is_empty());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn index_cache_round_trips() {
        let root = temp_dir("cache");
        let catalog = scanned_catalog(&root, &[("a (2001).mkv", b"aaa")]);
        let index = SearchIndex::build(&catalog).unwrap();
        let path = root.join(INDEX_CACHE_FILE);
        index.save_cache(&path).unwrap();
        let loaded = SearchIndex::load_cache(&path).unwrap().unwrap();
        assert_eq!(loaded.len(), 1);
        let original = index.all().next().unwrap();
        let restored = loaded.all().next().unwrap();
        assert_eq!(original, restored);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn text_query_matches_every_term_across_fields() {
        let root = temp_dir("text");
        let catalog = scanned_catalog(
            &root,
            &[
                ("dune (2021) 2160.mkv", b"aaa"),
                ("dune (2021) 1080.mkv", b"bbb"),
            ],
        );
        let index = SearchIndex::build(&catalog).unwrap();
        let query = SearchQuery {
            text: Some("2160 dune".to_owned()),
            ..SearchQuery::default()
        };
        let matches = index.search(&query);
        assert_eq!(matches.len(), 1);
        assert!(matches[0].path.contains("2160"));
        // A term no file carries matches nothing.
        let query = SearchQuery {
            text: Some("dune zombie".to_owned()),
            ..SearchQuery::default()
        };
        assert!(index.search(&query).is_empty());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn compound_filters_are_all_required() {
        let root = temp_dir("compound");
        let catalog = scanned_catalog(
            &root,
            &[("a (2021).mkv", b"aaa"), ("b (1999).mkv", b"bbb")],
        );
        let index = SearchIndex::build(&catalog).unwrap();
        let query = SearchQuery {
            text: Some("mkv".to_owned()),
            year_min: Some(2000),
            year_max: Some(2030),
            ..SearchQuery::default()
        };
        let matches = index.search(&query);
        assert_eq!(matches.len(), 1);
        assert!(matches[0].path.contains("a (2021)"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn multi_field_sort_orders_the_matches() {
        let root = temp_dir("sort");
        let catalog = scanned_catalog(
            &root,
            &[
                ("zeta (2001).mkv", b"aaa"),
                ("alpha (2002).mkv", b"bbb"),
                ("middle (2001).mkv", b"ccc"),
            ],
        );
        let index = SearchIndex::build(&catalog).unwrap();
        let query = SearchQuery {
            sort: vec![
                SortSpec {
                    field: "year".to_owned(),
                    desc: false,
                },
                SortSpec {
                    field: "title".to_owned(),
                    desc: false,
                },
            ],
            ..SearchQuery::default()
        };
        let matches = index.search(&query);
        let titles: Vec<&str> = matches.iter().map(|doc| doc.title.as_str()).collect();
        assert_eq!(titles, vec!["middle (2001)", "zeta (2001)", "alpha (2002)"]);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn sort_parsing_accepts_objects_and_strings() {
        let object = SortSpec::from_json(&json!({"field": "year", "direction": "desc"})).unwrap();
        assert_eq!(object.field, "year");
        assert!(object.desc);
        let colon = SortSpec::from_json(&json!("title:desc")).unwrap();
        assert_eq!(colon.field, "title");
        assert!(colon.desc);
        let dash = SortSpec::from_json(&json!("size-asc")).unwrap();
        assert_eq!(dash.field, "size");
        assert!(!dash.desc);
        assert!(SortSpec::from_json(&json!("nope")).is_err());
        assert!(SortSpec::from_json(&json!("title:sideways")).is_err());
    }

    #[test]
    fn resolution_filter_matches_heights_and_full_sizes() {
        assert!(resolution_matches(Some("1920x1080"), "1080p"));
        assert!(resolution_matches(Some("1920x1080"), "1080"));
        assert!(resolution_matches(Some("3840x2160"), "2160"));
        assert!(resolution_matches(Some("1920x1080"), "1920x1080"));
        assert!(!resolution_matches(Some("1280x720"), "1080p"));
        assert!(!resolution_matches(None, "1080p"));
    }

    #[test]
    fn language_normalization_folds_names_to_codes() {
        assert_eq!(normalize_language("English"), "eng");
        assert_eq!(normalize_language("eng"), "eng");
        assert_eq!(normalize_language("Spanish"), "spa");
        assert_eq!(normalize_language("French"), "fre");
        assert_eq!(normalize_language("unknown text"), "unknown text");
    }

    #[test]
    fn duplicate_detection_groups_identical_content() {
        let root = temp_dir("dupes");
        let catalog = scanned_catalog(&root, &[("a.mkv", b"same"), ("b.mkv", b"same")]);
        let mut digest_catalog = catalog;
        // The scan fingerprints the identical files; take the digest step so
        // the duplicate proof is the content digest, the catalog's own.
        digest_catalog.digest_missing().unwrap();
        let index = SearchIndex::build(&digest_catalog).unwrap();
        assert!(index
            .all()
            .any(|doc| doc.path.ends_with("a.mkv") && doc.duplicate));
        assert!(index
            .all()
            .any(|doc| doc.path.ends_with("b.mkv") && doc.duplicate));
        let query = SearchQuery {
            has_duplicate: Some(true),
            ..SearchQuery::default()
        };
        assert_eq!(index.search(&query).len(), 2);
        let query = SearchQuery {
            has_duplicate: Some(false),
            ..SearchQuery::default()
        };
        assert_eq!(index.search(&query).len(), 0);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn saved_searches_round_trip_through_the_file() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("library-search-saved");
        let query = SearchQuery {
            text: Some("dune".to_owned()),
            format: Some("movie".to_owned()),
            ..SearchQuery::default()
        };
        save_saved_searches(&[SavedSearch {
            name: "Dune films".to_owned(),
            query,
        }])
        .unwrap();
        let loaded = load_saved_searches().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "Dune films");
        assert_eq!(loaded[0].query.text.as_deref(), Some("dune"));
    }

    #[test]
    fn saved_searches_env_lock_isolates_parallel_data_dirs() {
        let handles: Vec<_> = (0..4)
            .map(|idx| {
                std::thread::spawn(move || {
                    let _lock = crate::overrides::test_env_lock();
                    let _data = crate::overrides::TestDataDir::new(&format!(
                        "library-search-saved-parallel-{idx}"
                    ));
                    let name = format!("Parallel query {idx}");
                    let term = format!("film-{idx}");
                    let query = SearchQuery {
                        text: Some(term.clone()),
                        format: Some("movie".to_owned()),
                        include_nfo: Some(idx % 2 == 0),
                        ..SearchQuery::default()
                    };
                    save_saved_searches(&[SavedSearch {
                        name: name.clone(),
                        query,
                    }])
                    .unwrap();
                    let loaded = load_saved_searches().unwrap();
                    assert_eq!(loaded.len(), 1);
                    assert_eq!(loaded[0].name, name);
                    assert_eq!(loaded[0].query.text.as_deref(), Some(term.as_str()));
                    assert_eq!(loaded[0].query.include_nfo, Some(idx % 2 == 0));
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .expect("parallel saved-search worker panicked");
        }
    }

    #[test]
    fn allowed_fields_cover_every_action() {
        for action in ACTIONS {
            let allowed = allowed_fields_for_action(action).unwrap();
            assert!(allowed.contains(&"action"));
        }
        assert!(allowed_fields_for_action("nope").is_err());
    }

    #[test]
    fn query_parsing_reads_flat_and_nested_filters() {
        let flat = SearchQuery::from_request(&json!({
            "query": "dune",
            "format": "Movie",
            "year_min": 2020,
            "resolution": "2160p",
            "audio_language": "English",
            "sort": ["year:desc", {"field": "title", "direction": "asc"}],
            "limit": 10,
            "offset": 5
        }))
        .unwrap();
        assert_eq!(flat.text.as_deref(), Some("dune"));
        assert_eq!(flat.format.as_deref(), Some("movie"));
        assert_eq!(flat.year_min, Some(2020));
        assert_eq!(flat.audio_language.as_deref(), Some("english"));
        assert_eq!(flat.sort.len(), 2);
        assert!(flat.sort[0].desc);
        assert_eq!(flat.limit, Some(10));
        assert_eq!(flat.offset, Some(5));
        let nested = SearchQuery::from_request(&json!({
            "filters": {"codec": "hevc", "has_duplicate": true}
        }))
        .unwrap();
        assert_eq!(nested.codec.as_deref(), Some("hevc"));
        assert_eq!(nested.has_duplicate, Some(true));
        assert!(SearchQuery::from_request(&json!({"year_min": 10, "year_max": 5})).is_err());
        assert!(SearchQuery::from_request(&json!({"limit": -1})).is_err());
    }

    #[test]
    fn operation_reports_the_index_without_a_query() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("library-search-operation");
        let root = &data.path;
        let catalog_dir = root.join("catalog");
        let config = Config {
            catalog_dir: catalog_dir.clone(),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };
        let report = operation(
            &json!({"action": "index", "root": root.display().to_string()}),
            &config,
        )
        .unwrap();
        assert_eq!(report["action"], "index");
        assert_eq!(report["documents"], 0);
        // The empty root indexes nothing and still answers honestly.
        let empty = operation(
            &json!({"action": "search", "root": root.display().to_string()}),
            &config,
        )
        .unwrap();
        assert_eq!(empty["matched"], 0);
        assert_eq!(empty["total_indexed"], 0);
    }

    fn write_real_mp4(
        path: &Path,
        width: usize,
        height: usize,
        fps: u32,
        frames: usize,
        audio_lang: [u8; 3],
        sub_lang: Option<[u8; 3]>,
        ilst_body: Vec<u8>,
    ) {
        use crate::media_pipeline::aac::AacEncoder;
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
        use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer, SubtitleTrackSpec};
        use crate::media_pipeline::types::{MediaTags, MemoryPolicy};

        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width, height, fps, 600);
        cfg.rate_control = RateControlMode::Cqp { qp: 24 };
        cfg.keyframe_interval = 1;
        cfg.b_frames = 0;
        let mut encoder = RealH264Encoder::with_config(cfg);
        let frame_us = 1_000_000 / u64::from(fps);

        let mut writer =
            Mp4Writer::create(path, width as u32, height as u32, fps, &MediaTags::default(), &[])
                .expect("create real MP4 fixture");
        writer.set_video_config(encoder.avcc_record());
        if !ilst_body.is_empty() {
            writer.set_custom_ilst_body(ilst_body);
        }
        let aac = AacEncoder::new(48_000, 2, 128);
        let audio_id = writer.add_audio(AudioTrackSpec::aac(
            "Main",
            audio_lang,
            aac.sample_rate,
            aac.channels,
            aac.audio_specific_config(),
        ));
        let sub_id = sub_lang.map(|lang| {
            writer.add_text_subtitle(SubtitleTrackSpec {
                name: "Subtitles".to_owned(),
                language_iso639_2: lang,
                width: width as u32,
                height: height as u32,
                palette_yuv: [0u8; 64],
                enabled: true,
            })
        });

        let chroma = vec![128u8; (width / 2) * (height / 2)];
        for idx in 0..frames {
            let luma = vec![(24 + (idx * 7) % 200) as u8; width * height];
            let mut batch =
                encoder.encode_picture(&topology, &luma, &chroma, &chroma, idx as u64 * frame_us, true);
            batch.append(&mut encoder.flush_pictures(&topology));
            for (coded, _) in &batch {
                writer
                    .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                    .expect("write video frame");
            }
        }
        let total_samples = ((frames * 48_000) / fps as usize).div_ceil(1024) * 1024;
        let mut pcm = Vec::with_capacity(total_samples * 2);
        for n in 0..total_samples {
            let s = ((2.0 * std::f32::consts::PI * 440.0 * n as f32 / 48_000.0).sin() * 6000.0)
                as i16;
            pcm.push(s);
            pcm.push(s);
        }
        for coded in aac.encode_pcm(&pcm, 0) {
            writer
                .write_audio_sample(audio_id, &coded.data)
                .expect("write audio frame");
        }
        if let Some(track_id) = sub_id {
            let cue = b"\x00\x05Hello";
            writer
                .write_subtitle_sample(track_id, 100, 900, cue)
                .expect("write subtitle cue");
        }
        writer.finish().expect("finish real MP4 fixture");
    }

    #[test]
    fn mp4_probe_reads_languages_genre_people_collection_and_year() {
        use crate::media_pipeline::mp4::{encode_ilst_freeform, encode_ilst_text};

        let root = temp_dir("real-mp4-meta");
        let movie_path = root.join("audit_sample.mp4");
        let mut ilst = Vec::new();
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9nam", "Audit Geometry Sample"));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9gen", "Drama"));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9grp", "Criterion Vault"));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9day", "2024-05-01"));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9ART", "Jane Doe, John Roe"));
        ilst.extend_from_slice(&encode_ilst_freeform(
            "com.apple.iTunes",
            "DIRECTOR",
            "Akira Kurosawa",
        ));
        write_real_mp4(
            &movie_path,
            320,
            240,
            10,
            20,
            *b"eng",
            Some(*b"spa"),
            ilst,
        );

        let mut catalog = Catalog::open(&root.join(".catalog")).unwrap();
        catalog.scan(&root, &ScanOptions::default()).unwrap();
        let index = SearchIndex::build(&catalog).unwrap();
        assert_eq!(index.len(), 1);
        let doc = index.all().next().unwrap();
        assert_eq!(doc.title, "Audit Geometry Sample");
        assert_eq!(doc.genre.as_deref(), Some("Drama"));
        assert_eq!(doc.collection.as_deref(), Some("Criterion Vault"));
        assert_eq!(doc.year, Some(2024));
        assert_eq!(doc.resolution.as_deref(), Some("320x240"));
        assert_eq!(doc.duration_seconds, Some(2));
        assert_eq!(doc.audio_languages, vec!["eng"]);
        assert_eq!(doc.subtitle_languages, vec!["spa"]);
        assert!(doc.codecs.iter().any(|c| c == "avc1"));
        assert!(doc.codecs.iter().any(|c| c == "mp4a"));
        assert!(doc.people.contains(&"Jane Doe".to_owned()));
        assert!(doc.people.contains(&"John Roe".to_owned()));
        assert!(doc.people.contains(&"Akira Kurosawa".to_owned()));

        let query = SearchQuery {
            genre: Some("drama".to_owned()),
            audio_language: Some("English".to_owned()),
            subtitle_language: Some("Spanish".to_owned()),
            collection: Some("criterion".to_owned()),
            person: Some("kurosawa".to_owned()),
            resolution: Some("320x240".to_owned()),
            min_duration_seconds: Some(2),
            ..SearchQuery::default()
        };
        assert_eq!(index.search(&query).len(), 1);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn split_people_preserves_unbounded_counts_and_long_names() {
        let long_name = format!("Sir {}", "Maximilian-Bartholomew-".repeat(8));
        assert!(long_name.len() > 160);
        let mut names: Vec<String> = (1..=90).map(|i| format!("Performer {i:03}")).collect();
        names.push(long_name.clone());
        let joined = names.join(", ");
        let parsed = split_people(&joined);
        assert_eq!(parsed.len(), 91, "must not truncate at 64 entries");
        assert!(
            parsed.iter().any(|p| p == &long_name),
            "must not discard names longer than 120 bytes"
        );
        assert!(parsed.iter().any(|p| p == "Performer 085"));
    }

    #[test]
    fn parallel_index_probing_is_deterministic_and_honors_explicit_workers() {
        let cores = crate::memory_budget::host_cpu_cores();
        let explicit = cores + 7;
        assert_eq!(
            resolve_workers(Some(explicit)),
            explicit,
            "explicit positive worker count must be honored without clamping"
        );
        assert_eq!(resolve_workers(Some(1)), 1);
        if cores > 1 {
            let auto = resolve_workers(None);
            assert!(
                auto >= 2,
                "default multicore scheduler must use >= 2 workers when host exposes {cores} cores, got {auto}"
            );
        }

        let root = temp_dir("parallel-sync");
        let files: Vec<(String, Vec<u8>)> = (0..12)
            .map(|i| (format!("film_{i:02} (20{:02}).mkv", 10 + i), format!("payload-{i}").into_bytes()))
            .collect();
        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(name, body)| (name.as_str(), body.as_slice()))
            .collect();
        let catalog = scanned_catalog(&root, &refs);

        let mut serial = SearchIndex::new();
        let serial_stats = serial.sync_with_workers(&catalog, Some(1)).unwrap();
        assert_eq!(serial_stats.workers, 1);
        assert_eq!(serial_stats.added, 12);

        let mut parallel = SearchIndex::new();
        let parallel_stats = parallel.sync_with_workers(&catalog, Some(4)).unwrap();
        assert_eq!(parallel_stats.workers, 4);
        assert_eq!(parallel_stats.added, 12);

        let serial_paths: Vec<(&str, &str, Option<i64>)> = serial
            .all()
            .map(|d| (d.path.as_str(), d.title.as_str(), d.year))
            .collect();
        let parallel_paths: Vec<(&str, &str, Option<i64>)> = parallel
            .all()
            .map(|d| (d.path.as_str(), d.title.as_str(), d.year))
            .collect();
        assert_eq!(serial_paths, parallel_paths);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn operations_widget_declares_library_search_and_valid_digest() {
        use sha2::{Digest, Sha256};

        let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
        let doc: Value = serde_json::from_str(raw).expect("operations widget must parse as JSON");
        let declared = doc["content_digest"]
            .as_str()
            .expect("operations widget must declare content_digest");
        let mut canonical = doc.clone();
        canonical.as_object_mut().unwrap().remove("content_digest");
        let canonical_json = serde_json::to_string(&canonical).unwrap();
        let computed = format!("sha256:{:x}", Sha256::digest(canonical_json.as_bytes()));
        assert_eq!(declared, computed, "operations widget content_digest is stale");

        let control = &doc["controls"]["library_search"];
        let op_desc = control["description"]
            .as_str()
            .expect("library_search description");
        assert!(
            op_desc.contains("NFO") && op_desc.contains("applied"),
            "library_search description must clarify NFO vs applied credits: {op_desc}"
        );
        let include_nfo_desc = control["field_descriptions"]["include_nfo"]
            .as_str()
            .expect("library_search include_nfo field description");
        assert!(
            include_nfo_desc.contains("NFO")
                && include_nfo_desc.contains("apply_credits")
                && include_nfo_desc.contains("edit_credits"),
            "include_nfo field description must clarify applied credits precedence: {include_nfo_desc}"
        );
        let fields = control["fields"].as_array().expect("library_search fields");
        assert!(fields.iter().any(|f| f == "workers:uint"));
        assert!(fields.iter().any(|f| f == "genre:text"));
        assert!(fields.iter().any(|f| f == "audio_language:text"));
        for spec in [
            "fields:text",
            "refresh:text",
            "include_nfo:bool",
            "artist:text",
            "has_cover_art:bool",
            "has_chapters:bool",
        ] {
            assert!(fields.iter().any(|f| f == spec), "{spec}");
        }
        let extraction = doc["controls"]["media_metadata"]["fields"].as_array().unwrap();
        for spec in ["root:path", "path:path", "fields:text", "workers:uint"] {
            assert!(extraction.iter().any(|f| f == spec), "{spec}");
        }
    }

    #[test]
    fn nfo_only_credits_found_with_role_separation_user_edit_preservation_and_malformed_nfo_isolation() {
        use crate::media_pipeline::mp4::encode_ilst_freeform;
        use disc_library::actor_director_search_core::{CreditEditRecord, CreditsStore};

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("nfo-only-credits-unit");
        let root = data.path.join("library");
        std::fs::create_dir_all(&root).unwrap();

        // 1. Existing container-tagged MP4 (no NFO).
        let container_movie = root.join("Container Classic (2020).mp4");
        let mut ilst = Vec::new();
        ilst.extend_from_slice(&encode_ilst_freeform(
            "com.apple.iTunes",
            "ACTOR",
            "Container Actor",
        ));
        ilst.extend_from_slice(&encode_ilst_freeform(
            "com.apple.iTunes",
            "DIRECTOR",
            "Container Director",
        ));
        write_real_mp4(
            &container_movie,
            320,
            240,
            10,
            10,
            *b"eng",
            None,
            ilst,
        );

        // 2. NFO-only movie (media file has no container actor/director tags).
        let nfo_only = root.join("Portrait of a Lady on Fire (2019).mkv");
        std::fs::write(&nfo_only, b"nfo-only-placeholder").unwrap();
        std::fs::write(
            nfo_only.with_extension("nfo"),
            r#"<?xml version="1.0" encoding="UTF-8"?>
<movie>
  <title>Portrait of a Lady on Fire</title>
  <year>2019</year>
  <director>Céline Sciamma</director>
  <actor><name>Adèle Haenel</name><role>Héloïse</role></actor>
  <actor><name>Noémie Merlant</name><role>Marianne</role></actor>
</movie>"#,
        )
        .unwrap();

        // 3. Single-movie subfolder with Kodi movie.nfo sidecar.
        let folder_dir = root.join("Parasite (2019)");
        std::fs::create_dir_all(&folder_dir).unwrap();
        let folder_movie = folder_dir.join("Parasite (2019).mkv");
        std::fs::write(&folder_movie, b"folder-nfo-placeholder").unwrap();
        std::fs::write(
            folder_dir.join("movie.nfo"),
            "<movie><director>Bong Joon-ho</director><actor><name>Song Kang-ho</name></actor></movie>",
        )
        .unwrap();

        // 4. NFO-backed movie that also has a persisted user edit (must override NFO).
        let edited_movie = root.join("User Edited Film (2022).mkv");
        std::fs::write(&edited_movie, b"edited-placeholder").unwrap();
        std::fs::write(
            edited_movie.with_extension("nfo"),
            "<movie><director>Stale NFO Director</director><actor><name>Stale NFO Actor</name></actor></movie>",
        )
        .unwrap();

        // 5. Movie with a malformed NFO sidecar (scoped failure).
        let broken_movie = root.join("Corrupt Sidecar Film (2023).mkv");
        std::fs::write(&broken_movie, b"broken-nfo-placeholder").unwrap();
        std::fs::write(
            broken_movie.with_extension("nfo"),
            "<movie><director>Should Not Index</actor></movie>",
        )
        .unwrap();

        let catalog_dir = data.path.join("catalog");
        let config = Config {
            catalog_dir: catalog_dir.clone(),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };

        // Persist user edit for `edited_movie`.
        let mut store = CreditsStore::default();
        store.items.insert(
            edited_movie.display().to_string(),
            CreditEditRecord {
                path: edited_movie.display().to_string(),
                actors: vec!["Preferred User Actor".into()],
                directors: vec!["Preferred User Director".into()],
                actor_roles: BTreeMap::new(),
                user_edited_actors: true,
                user_edited_directors: true,
                actors_source: "user".into(),
                directors_source: "user".into(),
                updated_ns: 1,
            },
        );
        store
            .save_atomic(&catalog_dir.join(crate::actor_director_tag_search::CREDITS_STORE_FILE))
            .unwrap();

        // Ordinary success with library.credits.include_nfo default (true).
        let by_actor = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Adèle Haenel",
                "workers": 4
            }),
            &config,
        )
        .unwrap();
        assert_eq!(by_actor["include_nfo"], true);
        assert_eq!(by_actor["workers"], 4);
        assert_eq!(by_actor["matched"], 1);
        assert_eq!(by_actor["results"][0]["path"], nfo_only.display().to_string());
        assert_eq!(by_actor["results"][0]["directors"], json!(["Céline Sciamma"]));
        // Malformed NFO is reported as a scoped failure without blocking valid results.
        let nfo_errs = by_actor["nfo_errors"].as_array().unwrap();
        assert_eq!(nfo_errs.len(), 1, "{nfo_errs:?}");
        assert_eq!(nfo_errs[0]["path"], broken_movie.display().to_string());
        assert_eq!(
            nfo_errs[0]["nfo_path"],
            broken_movie.with_extension("nfo").display().to_string()
        );

        // NFO-only director search works too (including single-movie folder movie.nfo).
        let by_director = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "director": "Bong Joon-ho",
                "workers": 1
            }),
            &config,
        )
        .unwrap();
        assert_eq!(by_director["matched"], 1);
        assert_eq!(by_director["results"][0]["path"], folder_movie.display().to_string());

        // Strict actor/director role separation preserved.
        let wrong_actor = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Céline Sciamma"
            }),
            &config,
        )
        .unwrap();
        assert_eq!(wrong_actor["matched"], 0);
        let wrong_director = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "director": "Adèle Haenel"
            }),
            &config,
        )
        .unwrap();
        assert_eq!(wrong_director["matched"], 0);

        // Existing container actor/director tags remain searchable.
        let container_res = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Container Actor",
                "director": "Container Director"
            }),
            &config,
        )
        .unwrap();
        assert_eq!(container_res["matched"], 1);
        assert_eq!(
            container_res["results"][0]["path"],
            container_movie.display().to_string()
        );

        // User edits override NFO sidecars; stale NFO names are not matched.
        let stale_nfo = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Stale NFO Actor"
            }),
            &config,
        )
        .unwrap();
        assert_eq!(stale_nfo["matched"], 0);
        let user_edited = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Preferred User Actor",
                "director": "Preferred User Director"
            }),
            &config,
        )
        .unwrap();
        assert_eq!(user_edited["matched"], 1);
        assert_eq!(
            user_edited["results"][0]["path"],
            edited_movie.display().to_string()
        );

        // The item with a malformed NFO is still indexed and findable by title.
        let broken_by_title = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "query": "Corrupt Sidecar Film"
            }),
            &config,
        )
        .unwrap();
        assert_eq!(broken_by_title["matched"], 1);
        assert_eq!(broken_by_title["results"][0]["actors"], json!([]));
        assert_eq!(broken_by_title["results"][0]["directors"], json!([]));

        // Disabling include_nfo excludes NFO-only credits immediately without cache staleness,
        // preserves container + user-edited credits, and produces zero NFO errors.
        let disabled = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Adèle Haenel",
                "include_nfo": false
            }),
            &config,
        )
        .unwrap();
        assert_eq!(disabled["include_nfo"], false);
        assert_eq!(disabled["matched"], 0);
        assert_eq!(disabled["nfo_errors"], json!([]));

        let container_when_disabled = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "director": "Container Director",
                "include_nfo": false
            }),
            &config,
        )
        .unwrap();
        assert_eq!(container_when_disabled["matched"], 1);

        // Credits already applied/edited still take precedence when include_nfo is false.
        let edited_when_disabled = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Preferred User Actor",
                "director": "Preferred User Director",
                "include_nfo": false
            }),
            &config,
        )
        .unwrap();
        assert_eq!(edited_when_disabled["include_nfo"], false);
        assert_eq!(edited_when_disabled["matched"], 1);
        assert_eq!(
            edited_when_disabled["results"][0]["path"],
            edited_movie.display().to_string()
        );
        assert_eq!(edited_when_disabled["nfo_errors"], json!([]));

        let stale_nfo_when_disabled = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Stale NFO Actor",
                "include_nfo": false
            }),
            &config,
        )
        .unwrap();
        assert_eq!(stale_nfo_when_disabled["matched"], 0);
    }

    #[test]
    fn library_search_cli_help_explains_include_nfo_keeps_applied_credits() {
        let text = cli_help();
        assert!(text.contains("--library-search"), "{text}");
        assert!(text.contains("include_nfo"), "{text}");
        assert!(text.contains("stops reading NFO files"), "{text}");
        assert!(text.contains("apply_credits"), "{text}");
        assert!(text.contains("edit_credits"), "{text}");
        assert!(text.contains("library.credits.include_nfo"), "{text}");
    }

    #[test]
    fn saved_searches_persist_and_restore_include_nfo_legacy_and_invalid_values() {
        use crate::media_pipeline::mp4::encode_ilst_freeform;

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("nfo-saved-searches-unit");
        let root = data.path.join("library");
        std::fs::create_dir_all(&root).unwrap();

        // 1. Confirm `save` allows `include_nfo`.
        let save_allowed = allowed_fields_for_action("save").unwrap();
        assert!(
            save_allowed.contains(&"include_nfo"),
            "save action must allow include_nfo: {save_allowed:?}"
        );

        // Real container-tagged MP4 + NFO-only MKV + malformed NFO movie.
        let container_movie = root.join("Container Film (2021).mp4");
        let mut ilst = Vec::new();
        ilst.extend_from_slice(&encode_ilst_freeform(
            "com.apple.iTunes",
            "ACTOR",
            "Container Star",
        ));
        write_real_mp4(&container_movie, 320, 240, 10, 10, *b"eng", None, ilst);

        let nfo_only = root.join("Sidecar Drama (2022).mkv");
        std::fs::write(&nfo_only, b"untagged-sidecar-bytes").unwrap();
        std::fs::write(
            nfo_only.with_extension("nfo"),
            "<movie><director>Sidecar Director</director><actor><name>Sidecar Actor</name></actor></movie>",
        )
        .unwrap();

        let malformed = root.join("Malformed Sidecar (2023).mkv");
        std::fs::write(&malformed, b"malformed-sidecar-bytes").unwrap();
        std::fs::write(
            malformed.with_extension("nfo"),
            "<movie><actor><name>Broken</director></movie>",
        )
        .unwrap();

        let catalog_dir = data.path.join("catalog");
        let config = Config {
            catalog_dir,
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };

        // Save both explicit true and explicit false, plus nested filters form and omitted form.
        let saved_on = operation(
            &json!({
                "action": "save",
                "name": "NFO On",
                "actor": "Sidecar Actor",
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        assert_eq!(saved_on["query"]["include_nfo"], true);

        let saved_off = operation(
            &json!({
                "action": "save",
                "name": "NFO Off",
                "actor": "Sidecar Actor",
                "include_nfo": false
            }),
            &config,
        )
        .unwrap();
        assert_eq!(saved_off["query"]["include_nfo"], false);

        let saved_nested = operation(
            &json!({
                "action": "save",
                "name": "Nested NFO Off",
                "filters": { "actor": "Container Star", "include_nfo": false }
            }),
            &config,
        )
        .unwrap();
        assert_eq!(saved_nested["query"]["include_nfo"], false);

        let saved_inherit = operation(
            &json!({
                "action": "save",
                "name": "NFO Inherit",
                "actor": "Sidecar Actor",
                "include_nfo": null
            }),
            &config,
        )
        .unwrap();
        assert!(saved_inherit["query"].get("include_nfo").is_none());

        // Reload via list_saved and file loader; both true and false survive round-trip.
        let listed = operation(&json!({"action": "list_saved"}), &config).unwrap();
        let searches = listed["searches"].as_array().unwrap();
        assert_eq!(searches.len(), 4);
        assert_eq!(searches[0]["query"]["include_nfo"], true);
        assert_eq!(searches[1]["query"]["include_nfo"], false);
        assert_eq!(searches[2]["query"]["include_nfo"], false);
        assert!(searches[3]["query"].get("include_nfo").is_none());

        let reloaded = load_saved_searches().unwrap();
        assert_eq!(reloaded[0].query.include_nfo, Some(true));
        assert_eq!(reloaded[1].query.include_nfo, Some(false));
        assert_eq!(reloaded[2].query.include_nfo, Some(false));
        assert_eq!(reloaded[3].query.include_nfo, None);

        // With default runtime setting (library.credits.include_nfo = true):
        // - "NFO Off" excludes NFO-only credits and reports zero NFO errors.
        let run_off = operation(
            &json!({
                "action": "search",
                "saved": "NFO Off",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(run_off["include_nfo"], false);
        assert_eq!(run_off["query"]["include_nfo"], false);
        assert_eq!(run_off["matched"], 0);
        assert_eq!(run_off["nfo_errors"], json!([]));

        // - "Nested NFO Off" still finds container-tagged actor with include_nfo=false.
        let run_nested = operation(
            &json!({
                "action": "search",
                "saved": "Nested NFO Off",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(run_nested["include_nfo"], false);
        assert_eq!(run_nested["matched"], 1);
        assert_eq!(
            run_nested["results"][0]["path"],
            container_movie.display().to_string()
        );

        // - Per-request include_nfo override beats the saved search choice for that run only.
        let override_on = operation(
            &json!({
                "action": "search",
                "saved": "NFO Off",
                "root": root.display().to_string(),
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        assert_eq!(override_on["include_nfo"], true);
        assert_eq!(override_on["matched"], 1);
        assert_eq!(override_on["nfo_errors"].as_array().unwrap().len(), 1);

        // Now disable library.credits.include_nfo in settings:
        // - "NFO On" still restores include_nfo=true and finds the NFO-only movie.
        // - "NFO Inherit" follows the disabled runtime setting.
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "library.credits.include_nfo=false".to_owned(),
        ])
        .unwrap();

        let run_on_while_setting_off = operation(
            &json!({
                "action": "search",
                "saved": "NFO On",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(run_on_while_setting_off["include_nfo"], true);
        assert_eq!(run_on_while_setting_off["query"]["include_nfo"], true);
        assert_eq!(run_on_while_setting_off["matched"], 1);
        assert_eq!(
            run_on_while_setting_off["results"][0]["path"],
            nfo_only.display().to_string()
        );

        let run_inherit_setting_off = operation(
            &json!({
                "action": "search",
                "saved": "NFO Inherit",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(run_inherit_setting_off["include_nfo"], false);
        assert!(run_inherit_setting_off["query"].get("include_nfo").is_none());
        assert_eq!(run_inherit_setting_off["matched"], 0);

        // Invalid values are rejected without altering saved searches on disk.
        for bad in [
            json!({"action": "save", "name": "Bad1", "actor": "x", "include_nfo": "yes"}),
            json!({"action": "save", "name": "Bad2", "actor": "x", "include_nfo": 1}),
            json!({"action": "save", "name": "Bad3", "filters": {"include_nfo": "false"}}),
            json!({"action": "search", "saved": "NFO On", "root": root.display().to_string(), "include_nfo": "nope"}),
        ] {
            let err = operation(&bad, &config).unwrap_err();
            assert!(
                err.contains("include_nfo must be true or false"),
                "unexpected error for {bad}: {err}"
            );
        }
        assert_eq!(load_saved_searches().unwrap().len(), 4);

        // Legacy saved-search JSON omitting include_nfo (plus a corrupted entry beside it)
        // loads cleanly, isolates the bad entry, and follows runtime library.credits.include_nfo.
        let legacy_path = saved_searches_path();
        std::fs::write(
            &legacy_path,
            json!({
                "version": 1,
                "searches": [
                    { "name": "Legacy Search", "query": { "actor": "Sidecar Actor" } },
                    { "name": "Corrupt NFO", "query": { "actor": "Sidecar Actor", "include_nfo": "not-bool" } }
                ]
            })
            .to_string(),
        )
        .unwrap();
        let loaded_legacy = load_saved_searches().unwrap();
        assert_eq!(loaded_legacy.len(), 1);
        assert_eq!(loaded_legacy[0].name, "Legacy Search");
        assert_eq!(loaded_legacy[0].query.include_nfo, None);

        let legacy_when_off = operation(
            &json!({
                "action": "search",
                "saved": "Legacy Search",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(legacy_when_off["include_nfo"], false);
        assert_eq!(legacy_when_off["matched"], 0);

        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "library.credits.include_nfo=true".to_owned(),
        ])
        .unwrap();
        let legacy_when_on = operation(
            &json!({
                "action": "search",
                "saved": "Legacy Search",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(legacy_when_on["include_nfo"], true);
        assert_eq!(legacy_when_on["matched"], 1);
        assert_eq!(
            legacy_when_on["results"][0]["path"],
            nfo_only.display().to_string()
        );
    }

    #[test]
    fn cli_help_preserves_indentation_and_documents_include_nfo() {
        let help = cli_help();
        assert!(help.starts_with("usage: --library-search "), "{help}");
        for expected in [
            "\nActions:\n  search        ",
            "\n  save          ",
            "\n  list_saved    ",
            "\n  delete_saved  ",
            "\n  index         ",
            "\n  reindex       ",
            "\nKey fields:\n  root / directory     ",
            "\n  include_nfo          bool (default from library.credits.include_nfo, built-in true):\n                       ",
            INCLUDE_NFO_DESCRIPTION,
            "\nSettings:\n  library.credits.include_nfo    Default for include_nfo (true). Setting false stops\n                                 reading NFO files but keeps credits already applied.",
            "\nExamples:\n  --library-search '{\"root\":\"/media\",\"actor\":\"Greta Lee\"}'",
            "\n  --library-search '{\"root\":\"/media\",\"actor\":\"Greta Lee\",\"include_nfo\":false}'",
            "\n  --library-search reindex '{\"root\":\"/media\",\"workers\":4}'",
        ] {
            assert!(
                help.contains(expected),
                "cli_help missing expected indented section {expected:?}:\n{help}"
            );
        }
    }

    #[test]
    fn library_search_and_saved_searches_match_over_16_mib_nfo_sidecar_with_scoped_malformed_isolation() {
        use std::io::{BufWriter, Write};

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("nfo-over-16-mib-unit");
        let root = data.path.join("library");
        std::fs::create_dir_all(&root).unwrap();

        let large_movie = root.join("Dune Epic (2024).mkv");
        std::fs::write(&large_movie, b"untagged-large-nfo-movie").unwrap();
        let large_nfo = large_movie.with_extension("nfo");
        {
            let mut w = BufWriter::new(std::fs::File::create(&large_nfo).unwrap());
            w.write_all(b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<movie>\n<title>Dune Epic</title>\n<plot>")
                .unwrap();
            let chunk = vec![b'X'; 64 * 1024];
            for _ in 0..272 {
                w.write_all(&chunk).unwrap();
            }
            w.write_all(
                b"</plot>\n<director>Denis Villeneuve</director>\n<actor><name>Rebecca Ferguson</name><role>Lady Jessica</role></actor>\n</movie>\n",
            )
            .unwrap();
            w.flush().unwrap();
        }
        assert!(std::fs::metadata(&large_nfo).unwrap().len() > 16 * 1024 * 1024);

        let broken_movie = root.join("Broken Sibling (2024).mkv");
        std::fs::write(&broken_movie, b"untagged-broken-movie").unwrap();
        std::fs::write(
            broken_movie.with_extension("nfo"),
            "<movie><director>Unclosed</actor></movie>",
        )
        .unwrap();

        let config = Config {
            catalog_dir: data.path.join("catalog"),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };

        // Direct search finds >16 MiB NFO sidecar by actor and director while
        // isolating only the malformed sibling in nfo_errors.
        let by_actor = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Rebecca Ferguson",
                "include_nfo": true,
                "workers": 2
            }),
            &config,
        )
        .unwrap();
        assert_eq!(by_actor["include_nfo"], true);
        assert_eq!(by_actor["matched"], 1);
        assert_eq!(
            by_actor["results"][0]["path"],
            large_movie.display().to_string()
        );
        assert_eq!(
            by_actor["results"][0]["directors"],
            json!(["Denis Villeneuve"])
        );
        let errs = by_actor["nfo_errors"].as_array().unwrap();
        assert_eq!(errs.len(), 1);
        assert_eq!(errs[0]["path"], broken_movie.display().to_string());

        let by_director = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        assert_eq!(by_director["matched"], 1);
        assert_eq!(
            by_director["results"][0]["path"],
            large_movie.display().to_string()
        );

        // Role separation holds on streamed >16 MiB NFO credits.
        let wrong_role = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Denis Villeneuve",
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        assert_eq!(wrong_role["matched"], 0);

        // Saved search with include_nfo=true matches the >16 MiB NFO sidecar
        // even when global library.credits.include_nfo is false.
        operation(
            &json!({
                "action": "save",
                "name": "Large NFO Saved",
                "actor": "Rebecca Ferguson",
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "library.credits.include_nfo=false".to_owned(),
        ])
        .unwrap();
        let saved_run = operation(
            &json!({
                "action": "search",
                "saved": "Large NFO Saved",
                "root": root.display().to_string()
            }),
            &config,
        )
        .unwrap();
        assert_eq!(saved_run["include_nfo"], true);
        assert_eq!(saved_run["matched"], 1);
        assert_eq!(
            saved_run["results"][0]["path"],
            large_movie.display().to_string()
        );
        assert_eq!(saved_run["nfo_errors"].as_array().unwrap().len(), 1);
        assert_eq!(
            saved_run["nfo_errors"][0]["path"],
            broken_movie.display().to_string()
        );
    }

    #[test]
    fn library_search_reports_scoped_nfo_error_for_malformed_xml_name_while_matching_valid_sibling()
    {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("nfo-malformed-xml-name-unit");
        let root = data.path.join("library");
        std::fs::create_dir_all(&root).unwrap();

        let good_movie = root.join("Valid Cinema (2025).mkv");
        std::fs::write(&good_movie, b"untagged-valid-movie").unwrap();
        std::fs::write(
            good_movie.with_extension("nfo"),
            "<movie><director>C\u{00E9}line Sciamma</director><actor><name>Ad\u{00E8}le Haenel</name></actor></movie>",
        )
        .unwrap();

        let bad_name_movie = root.join("Malformed Name (2025).mkv");
        std::fs::write(&bad_name_movie, b"untagged-bad-name-movie").unwrap();
        std::fs::write(
            bad_name_movie.with_extension("nfo"),
            "<movie><\u{200B}actor><name>Ghost Person</name></\u{200B}actor></movie>",
        )
        .unwrap();

        let config = Config {
            catalog_dir: data.path.join("catalog"),
            scan: ScanOptions::default(),
            digest_content: false,
            auto_group_franchises: false,
        };

        let search_ghost = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Ghost Person",
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        assert_eq!(search_ghost["include_nfo"], true);
        assert_eq!(search_ghost["matched"], 0);
        let errs = search_ghost["nfo_errors"].as_array().unwrap();
        assert_eq!(errs.len(), 1);
        assert_eq!(errs[0]["path"], bad_name_movie.display().to_string());
        assert!(errs[0]["error"]
            .as_str()
            .unwrap_or("")
            .contains("Invalid XML name"));

        let search_valid = operation(
            &json!({
                "action": "search",
                "root": root.display().to_string(),
                "actor": "Ad\u{00E8}le Haenel",
                "include_nfo": true
            }),
            &config,
        )
        .unwrap();
        assert_eq!(search_valid["matched"], 1);
        assert_eq!(
            search_valid["results"][0]["path"],
            good_movie.display().to_string()
        );
        assert_eq!(search_valid["nfo_errors"].as_array().unwrap().len(), 1);
        assert_eq!(
            search_valid["nfo_errors"][0]["path"],
            bad_name_movie.display().to_string()
        );
    }
}
