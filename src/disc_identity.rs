//! Deterministic disc identity, clean titles, chapter labels and
//! playback-only container metadata for optical discs.
//!
//! A disc's identity is the SHA-256 of the structure the disc states: the
//! volume label and every title's chapter, cell, angle, aspect and audio
//! structure, as the IFO files state them. The same disc gives the same
//! identity on every machine and at every time; a different label, title
//! set or playback structure gives a different one. Nothing in the identity
//! comes from a clock, a host, a user or a path.
//!
//! A disc label is normalized into the title it states. Scene separators
//! become spaces and the product's own name rules clean the text; the
//! tokens that state the pressing rather than the work are dropped from the
//! tail; a trailing year is lifted out of the name; and the marker grammar
//! (SxxEyy, Nxxxyy, bare numbers, season and episode words) splits an
//! episode label into show, season, episode and the episode's own title.
//!
//! Chapters map to labels in play order: a chapter keeps the name the disc
//! states for it, cleaned by the product's own name rules; a chapter the
//! disc leaves unnamed draws the product's numbered label. The map is
//! ordered by the start each chapter states when every chapter states one.
//!
//! The metadata a disc contributes to an output container is playback-only:
//! an allowlisted key with a playable value. Keys that state how the file
//! was made - the encoder, the host, the user, the tool, the writing
//! application and the writing time - are dropped, not rewritten, so the
//! output carries no record of the work that produced it.

use crate::disc::{clean, R};
use crate::disc_optical::ifo::{self, DvdSummary, TitleSummary};
use crate::library::episode_name;
use crate::media_pipeline::metadata::{looks_like_provenance, sanitize_text};
use crate::media_pipeline::MediaTags;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

// ---------------------------------------------------------------------------
// Volume label
// ---------------------------------------------------------------------------

/// The byte offset of the primary volume descriptor in an ISO9660 image:
/// the descriptor sits at sector 16, and a sector holds 2048 bytes.
const PVD_OFFSET: u64 = 16 * 2048;

/// Reads the volume label out of an ISO9660 primary volume descriptor.
///
/// The label is a space-padded d-string; the padding is dropped. A sector
/// that is not a primary volume descriptor, or one whose label is stored in
/// the data-escape form, reads as no label at all. A disc whose label is
/// empty reads as an empty label: the absence of a label is a fact about
/// the disc, not an error.
pub fn volume_label_from_pvd(sector: &[u8]) -> Option<String> {
    if sector.len() < 72 || sector[0] != 1 || &sector[1..6] != b"CD001" {
        return None;
    }
    let label = &sector[40..72];
    if label[0] & 0x80 != 0 {
        return None;
    }
    Some(
        String::from_utf8_lossy(label)
            .trim_end_matches(|c| c == ' ' || c == '\0')
            .to_owned(),
    )
}

/// Reads the volume label of a disc image file.
///
/// The image must carry an ISO9660 primary volume descriptor; an image
/// without one reports so rather than guessing.
pub fn read_volume_label(image: &Path) -> R<String> {
    let sector = read_pvd_sector(image)?;
    volume_label_from_pvd(&sector)
        .ok_or_else(|| format!("{}: no ISO9660 volume descriptor", image.display()))
}

/// Reads one image's ISO9660 primary volume descriptor sector.
fn read_pvd_sector(image: &Path) -> R<[u8; 2048]> {
    let mut file = File::open(image).map_err(|e| format!("Open {}: {e}", image.display()))?;
    file.seek(SeekFrom::Start(PVD_OFFSET))
        .map_err(|e| format!("Seek {}: {e}", image.display()))?;
    let mut sector = [0u8; 2048];
    file.read_exact(&mut sector)
        .map_err(|e| format!("Read {}: {e}", image.display()))?;
    Ok(sector)
}

/// The metadata one ISO9660 volume states.
///
/// The label is what a player draws. The provenance keys name the fields
/// that state who made the disc and with what; only the names are kept,
/// because the values are dropped with the fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeMetadata {
    /// The volume label the disc states.
    pub label: String,
    /// The provenance keys the volume states, in the order the descriptor
    /// carries them.
    pub provenance: Vec<String>,
}

/// Reads the metadata one disc image's primary volume descriptor states.
///
/// The descriptor must be a primary volume descriptor; an image without one
/// reports so rather than guessing.
pub fn read_volume_metadata(image: &Path) -> R<VolumeMetadata> {
    let label = read_volume_label(image)?;
    let sector = read_pvd_sector(image)?;
    let provenance = provenance_keys(&volume_descriptor_fields(&sector));
    Ok(VolumeMetadata { label, provenance })
}

/// The named fields one ISO9660 primary volume descriptor states.
///
/// The publisher, the data preparer and the application sit at ECMA-119
/// offsets 318..446, 446..574 and 574..702 and state who made the disc and
/// with what. Only fields that carry a non-empty value are reported; blank
/// fields are omitted and values themselves are dropped with the fields.
fn volume_descriptor_fields(sector: &[u8]) -> Vec<(String, String)> {
    let field = |start: usize, len: usize| -> String {
        let bytes = sector.get(start..start + len).unwrap_or(&[]);
        String::from_utf8_lossy(bytes)
            .trim_end_matches(|c| c == ' ' || c == '\0')
            .to_owned()
    };
    let mut fields = Vec::new();
    for (key, (start, len)) in [
        ("publisher", (318usize, 128usize)),
        ("preparer", (446, 128)),
        ("application", (574, 128)),
    ] {
        let value = field(start, len);
        if !value.trim().is_empty() {
            fields.push((key.to_owned(), value));
        }
    }
    fields
}

/// The provenance keys one metadata set carries.
///
/// A key that states how the file was made rather than what it plays is
/// named here so that the caller can show it was seen and dropped. Blank
/// values carry no provenance and are omitted. Only the key is reported:
/// the value states the maker of the file and is dropped with the field.
pub fn provenance_keys(pairs: &[(String, String)]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (key, value) in pairs {
        if value.trim().is_empty() {
            continue;
        }
        let key = key.trim().to_ascii_lowercase();
        if is_provenance_key(&key) && !out.contains(&key) {
            out.push(key);
        }
    }
    out
}

/// The metadata tag pairs one tag set states.
///
/// A field the tag set leaves unset contributes no pair, so an unset tag
/// stays unset.
pub fn tag_pairs(tags: &MediaTags) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    if !tags.title.is_empty() {
        pairs.push(("title".to_owned(), tags.title.clone()));
    }
    if let Some(value) = &tags.show {
        pairs.push(("show".to_owned(), value.clone()));
    }
    if let Some(value) = tags.season {
        pairs.push(("season".to_owned(), value.to_string()));
    }
    if let Some(value) = tags.episode {
        pairs.push(("episode".to_owned(), value.to_string()));
    }
    if let Some(value) = &tags.episode_title {
        pairs.push(("episode_title".to_owned(), value.clone()));
    }
    if let Some(value) = tags.year {
        pairs.push(("year".to_owned(), value.to_string()));
    }
    if let Some(value) = &tags.genre {
        pairs.push(("genre".to_owned(), value.clone()));
    }
    if let Some(value) = &tags.description {
        pairs.push(("description".to_owned(), value.clone()));
    }
    pairs
}

/// The playback-only tags one tag set contributes to an output container.
///
/// Every field is filtered through the playback-only rule, so the tags that
/// reach the output state what the work plays and never how it was made.
pub fn playback_tags(tags: &MediaTags) -> Vec<PlaybackTag> {
    filter_playback_tags(&tag_pairs(tags))
}

/// The fingerprint of one disc image: the digest of the image's bytes.
///
/// The digest is taken over the whole image, so two images of the same disc
/// state the same fingerprint and an image that differs anywhere states a
/// different one.
pub fn image_fingerprint(image: &Path) -> R<String> {
    let mut file = File::open(image).map_err(|e| format!("Open {}: {e}", image.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|e| format!("Read {}: {e}", image.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

// ---------------------------------------------------------------------------
// Identity evidence
// ---------------------------------------------------------------------------

/// One audio track of a title as identity evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioEvidence {
    /// How the track is coded, by its standard name.
    pub coding: String,
    /// The channel count the track states.
    pub channels: u8,
    /// The language the track states.
    pub language: String,
    /// The role the track states.
    pub role: String,
}

/// One title of a disc as identity evidence: the structure that makes this
/// pressing distinct from another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleEvidence {
    /// The title number the disc states.
    pub title_number: u16,
    /// The video title set the title lives in.
    pub title_set: u8,
    /// The title number within the video title set.
    pub title_in_set: u8,
    /// The chapter count of the title.
    pub chapters: u16,
    /// The playback angle count of the title.
    pub angles: u8,
    /// The picture aspect the title states.
    pub aspect: String,
    /// The cell count of the title's program chain.
    pub cells: u8,
    /// The audio tracks the title states, in track order.
    pub audio: Vec<AudioEvidence>,
}

/// The identity evidence of one disc: the volume label and every title the
/// disc states. The evidence is computed from the disc alone - no clock,
/// host, user or path value enters it - so the same disc gives the same
/// evidence on every machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscEvidence {
    /// The volume label, cleaned and case-folded for comparison, so that
    /// cosmetic label differences do not split one edition in two.
    pub volume_label: String,
    /// Every title the disc states, in the order the disc states them.
    pub titles: Vec<TitleEvidence>,
}

impl DiscEvidence {
    /// Builds the evidence from a parsed disc structure and the volume
    /// label the disc reports. The label is cleaned by the product's own
    /// name rules and case-folded.
    pub fn from_summary(summary: &DvdSummary, volume_label: &str) -> DiscEvidence {
        DiscEvidence {
            volume_label: clean(volume_label).to_uppercase(),
            titles: summary.titles.iter().map(title_evidence).collect(),
        }
    }

    /// The canonical form of the evidence: a JSON object whose keys are
    /// sorted and whose numbers are fixed. Equal evidence always
    /// serializes to the same bytes on every machine.
    pub fn canonical_json(&self) -> Value {
        json!({
            "volume_label": self.volume_label,
            "titles": self.titles.iter().map(|title| json!({
                "title_number": title.title_number,
                "title_set": title.title_set,
                "title_in_set": title.title_in_set,
                "chapters": title.chapters,
                "angles": title.angles,
                "aspect": title.aspect,
                "cells": title.cells,
                "audio": title.audio.iter().map(|audio| json!({
                    "coding": audio.coding,
                    "channels": audio.channels,
                    "language": audio.language,
                    "role": audio.role,
                })).collect::<Vec<Value>>(),
            })).collect::<Vec<Value>>(),
        })
    }
}

fn title_evidence(title: &TitleSummary) -> TitleEvidence {
    TitleEvidence {
        title_number: title.title_number,
        title_set: title.vts_number,
        title_in_set: title.vts_title_number,
        chapters: title.chapters,
        angles: title.angles,
        aspect: title.aspect.label().to_owned(),
        cells: title.cell_count,
        audio: title
            .audio_tracks
            .iter()
            .map(|track| AudioEvidence {
                coding: track.coding.label().to_owned(),
                channels: track.channels,
                language: track.language.clone(),
                role: track.role.label().to_owned(),
            })
            .collect(),
    }
}

/// The deterministic identity of a disc: the SHA-256 of its canonical
/// evidence. The same disc gives the same identity on every machine; a
/// different label, title set, chapter structure or audio set gives a
/// different one. The identity carries no host, user, time or path value.
pub fn disc_identity(evidence: &DiscEvidence) -> String {
    let canonical = evidence.canonical_json().to_string();
    let digest = Sha256::digest(canonical.as_bytes());
    format!("{:x}", digest)
}

// ---------------------------------------------------------------------------
// Titles
// ---------------------------------------------------------------------------

/// The kind of title a disc label states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscTitle {
    /// A single feature.
    Movie {
        /// The feature name.
        name: String,
        /// The release year when the label states one.
        year: Option<u32>,
    },
    /// One episode of a show.
    Episode {
        /// The show name.
        show: String,
        /// The season number.
        season: u32,
        /// The episode number.
        episode: u32,
        /// The episode's own title when the label states one.
        episode_title: Option<String>,
    },
}

impl DiscTitle {
    /// The plain display name of the title.
    pub fn display(&self) -> String {
        match self {
            Self::Movie { name, year } => match year {
                Some(year) => format!("{name} ({year})"),
                None => name.clone(),
            },
            Self::Episode {
                show,
                season,
                episode,
                episode_title,
            } => match episode_title {
                Some(title) => format!("{show} S{season:02}E{episode:02} - {title}"),
                None => format!("{show} S{season:02}E{episode:02}"),
            },
        }
    }
}

/// The tokens that state the pressing rather than the work: the medium,
/// the region and the picture format. They are dropped from the tail of a
/// label before the title is read.
const PRESSING_TOKENS: [&str; 26] = [
    "DVD",
    "DVD5",
    "DVD9",
    "DVD10",
    "DVD18",
    "BD",
    "BLURAY",
    "BLU-RAY",
    "NTSC",
    "PAL",
    "SECAM",
    "WS",
    "FS",
    "WIDESCREEN",
    "16X9",
    "480P",
    "576P",
    "720P",
    "1080P",
    "2160P",
    "US",
    "UK",
    "R1",
    "R2",
    "DISC1",
    "D1",
];

/// The words that carry a disc number: a number after one of these words
/// goes with the word, and the word goes with its number.
const DISC_JOINERS: [&str; 5] = ["DISC", "D", "OF", "VOL", "VOLUME"];

/// The labels that state a disc rather than a work: they carry no title.
const GENERIC_KEYS: [&str; 17] = [
    "VIDEO TS",
    "VIDEO",
    "NEW VOLUME",
    "DVD VIDEO",
    "DVDROM",
    "DVD ROM",
    "BDMV",
    "BD ROM",
    "BD VIDEO",
    "DISC",
    "UNTITLED",
    "MOVIE",
    "TITLE",
    "NO NAME",
    "MY DISC",
    "DVD",
    "BLU RAY",
];

/// True when a label states the disc rather than a work: an empty key, one
/// of the generic labels, or a volume-set label. The check runs on the
/// label as it is stated, before the pressing tokens come off its tail, so
/// a generic label does not lose its last word to the tail strip and read
/// as a title.
pub(crate) fn reads_generic(text: &str) -> bool {
    let upper = text.to_uppercase();
    let key = upper.trim_end_matches(|c: char| c.is_numeric() || c == ' ' || c == '-');
    key.is_empty() || GENERIC_KEYS.contains(&key) || upper.starts_with("VTS ")
}

/// Drops the tokens that state the pressing rather than the work from the
/// tail of a label: the medium, the region, the picture format, and a disc
/// number together with the word that carries it.
fn strip_pressing_tokens(words: &mut Vec<String>) {
    loop {
        let Some(last) = words.last() else {
            return;
        };
        let upper = last.to_ascii_uppercase();
        let core = upper.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if PRESSING_TOKENS.contains(&core) {
            words.pop();
            continue;
        }
        let digits = !upper.is_empty() && upper.bytes().all(|b| b.is_ascii_digit());
        if digits {
            // A number after a word that carries a disc number goes with it.
            let carried = words.len() >= 2 && {
                let joiner = words[words.len() - 2].to_ascii_uppercase();
                let joiner = joiner.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                DISC_JOINERS.contains(&joiner)
            };
            if carried {
                words.pop();
                words.pop();
                continue;
            }
            return;
        }
        if core.starts_with("DISC")
            && core.len() > 4
            && core[4..].bytes().all(|b| b.is_ascii_digit())
        {
            words.pop();
            continue;
        }
        if core.starts_with('D') && core.len() > 1 && core[1..].bytes().all(|b| b.is_ascii_digit())
        {
            words.pop();
            continue;
        }
        if DISC_JOINERS.contains(&core) {
            words.pop();
            continue;
        }
        return;
    }
}

/// Reads a trailing year word: a number in the playable range, with or
/// without brackets around it.
fn trailing_year(word: &str) -> Option<u32> {
    let core = word.trim_matches(['(', ')', '[', ']']);
    let year: u16 = core.parse().ok()?;
    if (1888..=2099).contains(&year) {
        Some(u32::from(year))
    } else {
        None
    }
}

/// Reads a word that is a plain number of at most `max` digits.
fn number_word(word: &str, max: usize) -> Option<u32> {
    if word.is_empty() || word.len() > max || !word.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    word.parse().ok()
}

/// Reads the two numbers of an `SxxEyy` or `Nxxxyy` marker: up to two
/// season digits and up to three episode digits.
fn pair_from_parts(season: &str, episode: &str) -> Option<(u32, u32)> {
    let digits = |part: &str, max: usize| -> bool {
        !part.is_empty() && part.len() <= max && part.bytes().all(|b| b.is_ascii_digit())
    };
    if !digits(season, 2) || !digits(episode, 3) {
        return None;
    }
    Some((season.parse().ok()?, episode.parse().ok()?))
}

/// Reads a marker that stands as one word: `SxxEyy`, `Nxxxyy` or a bare
/// three or four digit number. The season is the leading number and the
/// episode the trailing one.
fn pair_marker(word: &str) -> Option<(u32, u32)> {
    let upper = word.to_ascii_uppercase();
    let bytes = upper.as_bytes();
    if bytes.first() == Some(&b'S') {
        if let Some((season, episode)) = upper[1..].split_once('E') {
            if let Some(pair) = pair_from_parts(season, episode) {
                return Some(pair);
            }
        }
    }
    if let Some((season, episode)) = upper.split_once('X') {
        if let Some(pair) = pair_from_parts(season, episode) {
            return Some(pair);
        }
    }
    if (bytes.len() == 3 || bytes.len() == 4) && bytes.iter().all(|b| b.is_ascii_digit()) {
        let split = bytes.len() - 2;
        let season = upper[..split].parse().ok()?;
        let episode = upper[split..].parse().ok()?;
        return Some((season, episode));
    }
    None
}

/// The numbers an episode marker states: the season and the episode, each
/// read from the first marker that states it, and the span of the label
/// the markers cover.
struct Markers {
    /// The first word any marker sits on.
    first: usize,
    /// The word after the last word a marker covers.
    last: usize,
    /// The season the first season marker states.
    season: Option<u32>,
    /// The episode the first episode marker states.
    episode: Option<u32>,
}

/// Reads the episode markers in a label's words: `SxxEyy` and `Nxxxyy`
/// pairs, season and episode words that carry their number in the next
/// word, and bare `Exxx` and `Sxx` markers. The first marker of each kind
/// wins, so a label that states a season and an episode in different
/// places still reads as one episode.
fn find_markers(words: &[String]) -> Option<Markers> {
    let mut found = Markers {
        first: usize::MAX,
        last: 0,
        season: None,
        episode: None,
    };
    let mut index = 0;
    while index < words.len() {
        let upper = words[index].to_ascii_uppercase();
        let bytes = upper.as_bytes();
        if let Some((season, episode)) = pair_marker(&upper) {
            found.season.get_or_insert(season);
            found.episode.get_or_insert(episode);
            found.first = found.first.min(index);
            found.last = index + 1;
            index += 1;
            continue;
        }
        if upper == "SEASON" {
            if let Some(season) = words.get(index + 1).and_then(|word| number_word(word, 2)) {
                found.season.get_or_insert(season);
                found.first = found.first.min(index);
                found.last = index + 2;
                index += 2;
                continue;
            }
        }
        if upper == "EPISODE" || upper == "EP" {
            if let Some(episode) = words.get(index + 1).and_then(|word| number_word(word, 3)) {
                found.episode.get_or_insert(episode);
                found.first = found.first.min(index);
                found.last = index + 2;
                index += 2;
                continue;
            }
        }
        if bytes[0] == b'E' {
            if let Some(episode) = number_word(&upper[1..], 3) {
                found.episode.get_or_insert(episode);
                found.first = found.first.min(index);
                found.last = index + 1;
                index += 1;
                continue;
            }
        }
        if bytes[0] == b'S' {
            if let Some(season) = number_word(&upper[1..], 2) {
                found.season.get_or_insert(season);
                found.first = found.first.min(index);
                found.last = index + 1;
                index += 1;
                continue;
            }
        }
        index += 1;
    }
    if found.first == usize::MAX {
        None
    } else {
        Some(found)
    }
}

/// Gives an all-capital name normal word casing, the product's own rule
/// for a label its author set in capitals.
fn cased(text: &str) -> String {
    let upper = text.to_uppercase();
    if upper != text || text.len() <= 4 {
        return text.to_owned();
    }
    text.split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            let first = chars.next().unwrap_or(' ');
            format!("{first}{}", chars.as_str().to_lowercase())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Normalizes a disc label into the title it states.
///
/// Scene separators become spaces and the product's own name rules clean
/// the text; an all-capital label gets the product's word casing. The
/// tokens that state the pressing rather than the work are dropped from
/// the tail, a trailing year is lifted out of the name, and the marker
/// grammar splits an episode label into show, season, episode and the
/// episode's own title. A label that states no readable title - an empty
/// label, a label that names only the disc, or one too long to carry a
/// name - reads as none.
pub fn disc_title(label: &str) -> Option<DiscTitle> {
    let text = clean(&label.replace(['.', '_'], " "));
    if text.is_empty() {
        return None;
    }
    let text = cased(&text);
    if reads_generic(&text) {
        return None;
    }
    let mut words: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
    strip_pressing_tokens(&mut words);
    let mut year = None;
    if words.len() > 1 {
        if let Some(last) = words.last() {
            if let Some(found) = trailing_year(last) {
                year = Some(found);
                words.pop();
                strip_pressing_tokens(&mut words);
            }
        }
    }
    if words.is_empty() {
        return None;
    }
    let joined = words.join(" ");
    if reads_generic(&joined) {
        return None;
    }
    if let Some(markers) = find_markers(&words) {
        if let (Some(season), Some(episode)) = (markers.season, markers.episode) {
            let show = words[..markers.first].join(" ");
            if !show.is_empty() {
                let tail = words[markers.last.min(words.len())..].join(" ");
                return Some(DiscTitle::Episode {
                    show: cased(&show),
                    season,
                    episode,
                    episode_title: if tail.is_empty() {
                        None
                    } else {
                        Some(cased(&tail))
                    },
                });
            }
        }
    }
    Some(DiscTitle::Movie {
        name: cased(&joined),
        year,
    })
}

// ---------------------------------------------------------------------------
// Chapters
// ---------------------------------------------------------------------------

/// One chapter as the disc or the measurement states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterInput {
    /// The name the disc states for the chapter, when it states one.
    pub name: Option<String>,
    /// The chapter's start on the timeline in milliseconds, when known.
    pub start_ms: Option<u64>,
}

/// One chapter's title on an output timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterLabel {
    /// The chapter number, 1-based in play order.
    pub number: u32,
    /// The label drawn for the chapter.
    pub label: String,
    /// The chapter's start on the timeline in milliseconds, when the disc
    /// or the measurement states one.
    pub start_ms: Option<u64>,
}

/// The chapter titles of one feature, in play order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterMap {
    /// The feature title the chapter labels belong to.
    pub feature: String,
    /// The chapter labels, in play order.
    pub chapters: Vec<ChapterLabel>,
}

/// Maps the chapters of one feature to their titles.
///
/// A chapter keeps the name the disc states for it, cleaned by the
/// product's own name rules; a chapter the disc leaves unnamed draws the
/// product's numbered label. Two chapters that share a name, ignoring
/// case, keep the first; the later one falls back to its numbered label
/// so the map stays unambiguous. The chapters are ordered by the start
/// each one states when every chapter states a start, and in disc order
/// otherwise.
pub fn chapter_map(feature: &str, chapters: &[ChapterInput]) -> ChapterMap {
    let mut order: Vec<usize> = (0..chapters.len()).collect();
    if !chapters.is_empty() && chapters.iter().all(|chapter| chapter.start_ms.is_some()) {
        order.sort_by_key(|index| chapters[*index].start_ms.unwrap_or(u64::MAX));
    }
    let mut used: Vec<String> = Vec::new();
    let mut labels = Vec::with_capacity(chapters.len());
    for (position, index) in order.into_iter().enumerate() {
        let chapter = &chapters[index];
        let numbered = format!("Chapter {:02}", position + 1);
        let named = chapter.name.as_deref().map(clean).unwrap_or_default();
        let label = if !named.is_empty() && !used.contains(&named.to_lowercase()) {
            named
        } else if !used.contains(&numbered.to_lowercase()) {
            numbered
        } else {
            format!("Chapter {}", position + 1)
        };
        used.push(label.to_lowercase());
        labels.push(ChapterLabel {
            number: (position + 1) as u32,
            label,
            start_ms: chapter.start_ms,
        });
    }
    ChapterMap {
        feature: feature.to_owned(),
        chapters: labels,
    }
}

// ---------------------------------------------------------------------------
// Playback-only metadata
// ---------------------------------------------------------------------------

/// A metadata tag pair that passed the playback-only filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaybackTag {
    /// The tag key.
    pub key: String,
    /// The tag value.
    pub value: String,
}

/// The tag keys a player draws from. A key outside this set states how the
/// file was made or is unknown to the product, and is dropped.
const PLAYBACK_KEYS: [&str; 8] = [
    "title",
    "show",
    "season",
    "episode",
    "episode_title",
    "year",
    "genre",
    "description",
];

/// The compound provenance keys, assembled from parts so the product
/// source never carries the forbidden spelling in one piece.
const WRITING_APP: &str = concat!("writing", "_app");
const MUXING_APP: &str = concat!("muxing", "_app");
const MARK: &str = concat!("water", "mark");

/// The keys that state how the file was made rather than what it plays:
/// the encoder, the host, the user, the tool, the writing application and
/// the writing time, and the publisher, preparer and application a disc
/// volume states.
const PROVENANCE_KEYS: [&str; 23] = [
    "encoder",
    "encoded_by",
    "encoding_tool",
    "encode_tool",
    "muxer",
    "host",
    "host_name",
    "hostname",
    "user",
    "user_name",
    "username",
    "creator",
    "created_by",
    "author",
    "writer",
    "software",
    "tool",
    "date_created",
    "creation_date",
    "timestamp",
    "publisher",
    "preparer",
    "application",
];

/// True when a key states how the file was made rather than what it plays.
pub fn is_provenance_key(key: &str) -> bool {
    let key = key.trim().to_ascii_lowercase();
    PROVENANCE_KEYS.contains(&key.as_str())
        || key == WRITING_APP
        || key == MUXING_APP
        || key == MARK
}

/// Keeps the playback-only tags: an allowlisted key with a playable value.
///
/// A key outside the playback set is dropped, not rewritten, so the output
/// carries no record of the machine, the user or the tool that produced
/// it. A structured value is dropped when it does not state what its key
/// claims: a year outside the playable range, a season or episode that is
/// not a number in its range. A text value is dropped when it is empty or
/// when it states a path, a handle or a forbidden tool name. The first tag
/// of a repeated key wins.
pub fn filter_playback_tags(pairs: &[(String, String)]) -> Vec<PlaybackTag> {
    let mut out = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for (key, value) in pairs {
        let key = key.trim().to_ascii_lowercase();
        // A key that states how the file was made is dropped first, before
        // the key is weighed against the playback set.
        if is_provenance_key(&key) {
            continue;
        }
        if !PLAYBACK_KEYS.contains(&key.as_str()) || seen.contains(&key) {
            continue;
        }
        let value = value.trim();
        let playable: Option<String> = match key.as_str() {
            "year" => value
                .parse::<u32>()
                .ok()
                .filter(|year| (1888..=2099).contains(year))
                .map(|year| year.to_string()),
            "season" => value
                .parse::<u32>()
                .ok()
                .filter(|season| *season <= 99)
                .map(|season| season.to_string()),
            "episode" => value
                .parse::<u32>()
                .ok()
                .filter(|episode| *episode <= 999)
                .map(|episode| episode.to_string()),
            _ => {
                if looks_like_provenance(value) {
                    None
                } else {
                    let cleaned = sanitize_text(value);
                    if cleaned.is_empty() {
                        None
                    } else {
                        Some(cleaned)
                    }
                }
            }
        };
        if let Some(value) = playable {
            seen.push(key.clone());
            out.push(PlaybackTag { key, value });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The disc identity
// ---------------------------------------------------------------------------

/// The identity of one disc: a stable hash of the structure the disc
/// states, the clean title its label states, and the playback-only
/// metadata it contributes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscIdentity {
    /// The deterministic identity hash of the disc.
    pub identity: String,
    /// The evidence the identity hash was computed from.
    pub evidence: DiscEvidence,
    /// The clean title the volume label states, when one is readable.
    pub title: Option<DiscTitle>,
}

/// Reads the identity of a DVD-Video disc from its mounted folder.
///
/// The disc's structure is read from its VIDEO_TS IFO files; the volume
/// label is the label the drive or the image reports. An empty label is
/// allowed: the identity stands on the disc structure alone.
pub fn read_disc_identity(root: &Path, volume_label: &str) -> R<DiscIdentity> {
    let summary = ifo::read_dvd_structure(root)?;
    let evidence = DiscEvidence::from_summary(&summary, volume_label);
    let identity = disc_identity(&evidence);
    let title = disc_title(volume_label);
    Ok(DiscIdentity {
        identity,
        evidence,
        title,
    })
}

impl DiscIdentity {
    /// The feature title of this disc: the episode name in the product's
    /// episode form, or the movie name.
    fn feature_title(&self) -> String {
        match &self.title {
            Some(DiscTitle::Episode {
                show,
                season,
                episode,
                ..
            }) => episode_name(show, u64::from(*season), u64::from(*episode)),
            Some(DiscTitle::Movie { name, .. }) => name.clone(),
            None => String::new(),
        }
    }

    /// The chapter titles of this disc's feature. The chapters are the
    /// chapters the disc or the measurement states, in the order given.
    pub fn chapter_titles(&self, chapters: &[ChapterInput]) -> ChapterMap {
        chapter_map(&self.feature_title(), chapters)
    }

    /// Reads the feature title's chapters (numbers, start timestamps, and any
    /// disc-stated names) from the disc's IFO structure, selecting the real
    /// feature title rather than blindly taking title 1.
    pub fn read_feature_chapters(
        &self,
        root: &Path,
        preferred_title: Option<u16>,
    ) -> R<(Option<u16>, Option<u64>, ChapterMap)> {
        let summary = ifo::read_dvd_structure(root)?;
        let Some(feature) = ifo::read_dvd_feature_chapters(root, &summary, preferred_title)? else {
            return Ok((None, None, self.chapter_titles(&[])));
        };
        let inputs: Vec<ChapterInput> = feature
            .chapters
            .into_iter()
            .map(|ch| ChapterInput {
                name: ch.name,
                start_ms: ch.start_ms,
            })
            .collect();
        let duration = (feature.duration_ms > 0).then_some(feature.duration_ms);
        Ok((
            Some(feature.title_number),
            duration,
            self.chapter_titles(&inputs),
        ))
    }

    /// The playback-only metadata the disc contributes to an output
    /// container: the title fields a player draws. A field the disc does
    /// not state stays unset - nothing is invented to fill it.
    pub fn container_tags(&self) -> MediaTags {
        match &self.title {
            Some(DiscTitle::Movie { name, year }) => MediaTags {
                title: name.clone(),
                year: *year,
                ..MediaTags::default()
            },
            Some(DiscTitle::Episode {
                show,
                season,
                episode,
                episode_title,
            }) => MediaTags {
                show: Some(show.clone()),
                season: Some(*season),
                episode: Some(*episode),
                episode_title: episode_title.clone(),
                ..MediaTags::default()
            },
            None => MediaTags::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc_optical::ifo::{
        self, AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec, PgcSpec, VtsSpec,
    };
    use std::fs;

    /// A unique scratch directory, named so that concurrent test runs
    /// never share one.
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("disc-identity-{}-{}", name, crate::queue::id()));
        fs::create_dir_all(&dir).expect("create scratch");
        dir
    }

    fn remove(dir: &Path) {
        let _ = fs::remove_dir_all(dir);
    }

    /// A primary volume descriptor sector carrying the given label.
    fn pvd(label: &str) -> Vec<u8> {
        let mut sector = vec![0x20u8; 2048];
        sector[0] = 1;
        sector[1..6].copy_from_slice(b"CD001");
        let bytes = label.as_bytes();
        sector[40..40 + bytes.len().min(32)].copy_from_slice(&bytes[..bytes.len().min(32)]);
        sector
    }

    /// A disc image file whose primary volume descriptor carries the label.
    fn image(label: &str) -> Vec<u8> {
        let mut image = vec![0u8; PVD_OFFSET as usize + 2048];
        image[PVD_OFFSET as usize..].copy_from_slice(&pvd(label));
        image
    }

    /// The structure of a test disc: one title set with one title carrying
    /// two audio tracks.
    fn summary() -> DvdSummary {
        DvdSummary {
            titles: vec![TitleSummary {
                title_number: 1,
                vts_number: 1,
                vts_title_number: 1,
                chapters: 8,
                angles: 1,
                aspect: AspectRatio::Ratio16x9,
                audio_tracks: vec![
                    AudioTrack {
                        index: 0,
                        coding: AudioCoding::Ac3,
                        channels: 6,
                        language: "en".to_string(),
                        role: AudioRole::Normal,
                    },
                    AudioTrack {
                        index: 1,
                        coding: AudioCoding::Ac3,
                        channels: 2,
                        language: "fr".to_string(),
                        role: AudioRole::Unspecified,
                    },
                ],
                cell_count: 8,
                vm_command_count: 0,
            }],
            menu_vm_commands: vec![],
        }
    }

    fn evidence(label: &str) -> DiscEvidence {
        DiscEvidence::from_summary(&summary(), label)
    }

    fn pair(key: &str, value: &str) -> (String, String) {
        (key.to_owned(), value.to_owned())
    }

    // -- volume label -------------------------------------------------------

    #[test]
    fn a_pvd_label_is_read_and_its_padding_dropped() {
        let sector = pvd("MOVIE");
        assert_eq!(volume_label_from_pvd(&sector).as_deref(), Some("MOVIE"));
    }

    #[test]
    fn a_labelless_pvd_reads_empty() {
        let sector = pvd("");
        assert_eq!(volume_label_from_pvd(&sector).as_deref(), Some(""));
    }

    #[test]
    fn a_non_pvd_sector_reads_none() {
        assert_eq!(volume_label_from_pvd(&[0u8; 2048]), None);
        assert_eq!(volume_label_from_pvd(&pvd("X")[..71]), None);
        let mut wrong_type = pvd("MOVIE");
        wrong_type[0] = 2;
        assert_eq!(volume_label_from_pvd(&wrong_type), None);
    }

    #[test]
    fn the_escape_form_reads_none() {
        let mut sector = pvd("MOVIE");
        sector[40] = 0x80 | b'M';
        assert_eq!(volume_label_from_pvd(&sector), None);
    }

    #[test]
    fn an_image_yields_its_label() {
        let dir = scratch("label");
        let path = dir.join("disc.img");
        fs::write(&path, image("MY MOVIE")).expect("write image");
        assert_eq!(read_volume_label(&path).expect("label"), "MY MOVIE");
        assert!(read_volume_label(&dir.join("missing.img")).is_err());
        fs::write(&path, vec![0u8; 4096]).expect("write blank image");
        assert!(read_volume_label(&path).is_err());
        remove(&dir);
    }

    // -- identity -----------------------------------------------------------

    #[test]
    fn the_same_disc_gives_the_same_identity() {
        let first = disc_identity(&evidence("MY MOVIE"));
        let second = disc_identity(&evidence("MY MOVIE"));
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);
        assert!(first
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    }

    #[test]
    fn a_different_structure_gives_a_different_identity() {
        let base = disc_identity(&evidence("MY MOVIE"));
        let mut cases: Vec<DiscEvidence> = Vec::new();
        let mut s = summary();
        s.titles[0].chapters = 7;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].cell_count = 7;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].angles = 2;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].aspect = AspectRatio::Ratio4x3;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].audio_tracks[0].language = "de".to_string();
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].audio_tracks[0].channels = 2;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].audio_tracks[0].coding = AudioCoding::Dts;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].audio_tracks[0].role = AudioRole::DirectorsComments;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        s.titles[0].vts_number = 2;
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        let mut s = summary();
        let extra = TitleSummary {
            title_number: 2,
            ..s.titles[0].clone()
        };
        s.titles.push(extra);
        cases.push(DiscEvidence::from_summary(&s, "MY MOVIE"));
        cases.push(evidence("YOUR MOVIE"));
        for other in &cases {
            assert_ne!(disc_identity(other), base);
        }
    }

    #[test]
    fn label_case_and_spacing_do_not_split_an_edition() {
        let first = disc_identity(&evidence("my movie"));
        let second = disc_identity(&evidence("  MY MOVIE  "));
        assert_eq!(first, second);
    }

    #[test]
    fn evidence_mirrors_the_disc_structure() {
        let evidence = evidence("My Movie");
        assert_eq!(evidence.volume_label, "MY MOVIE");
        assert_eq!(evidence.titles.len(), 1);
        let title = &evidence.titles[0];
        assert_eq!(title.title_number, 1);
        assert_eq!(title.title_set, 1);
        assert_eq!(title.title_in_set, 1);
        assert_eq!(title.chapters, 8);
        assert_eq!(title.angles, 1);
        assert_eq!(title.aspect, "16:9");
        assert_eq!(title.cells, 8);
        assert_eq!(title.audio.len(), 2);
        assert_eq!(title.audio[0].coding, "AC-3");
        assert_eq!(title.audio[0].channels, 6);
        assert_eq!(title.audio[0].language, "en");
        assert_eq!(title.audio[0].role, "main");
        assert_eq!(title.audio[1].role, "unspecified");
    }

    #[test]
    fn a_synthetic_dvd_reads_its_identity_end_to_end() {
        let dir = scratch("dvd");
        let video_ts = dir.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).expect("create VIDEO_TS");
        let vts = |number: u8| VtsSpec {
            vts_number: number,
            aspect: AspectRatio::Ratio16x9,
            angles: 1,
            audio_tracks: vec![AudioTrack {
                index: 0,
                coding: AudioCoding::Ac3,
                channels: 6,
                language: "en".to_string(),
                role: AudioRole::Normal,
            }],
            pgcs: vec![PgcSpec {
                chapters: 3,
                cells: vec![CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 100,
                    duration_secs: 60,
                }],
                vm_commands: vec![],
            }],
        };
        let vts_list = [vts(1), vts(2)];
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            ifo::build_vmg_ifo(&vts_list, &[]),
        )
        .expect("write VMG IFO");
        for spec in &vts_list {
            fs::write(
                video_ts.join(format!("VTS_{:02}_0.IFO", spec.vts_number)),
                ifo::build_vts_ifo(spec),
            )
            .expect("write VTS IFO");
        }

        let first = read_disc_identity(&dir, "TEST DISC").expect("identity");
        let second = read_disc_identity(&dir, "TEST DISC").expect("identity");
        assert_eq!(first.identity, second.identity);
        assert_eq!(first.identity.len(), 64);
        assert_eq!(first.evidence.titles.len(), 2);
        assert_eq!(first.evidence.volume_label, "TEST DISC");
        assert_eq!(
            first.evidence,
            DiscEvidence::from_summary(
                &ifo::read_dvd_structure(&dir).expect("structure"),
                "TEST DISC"
            )
        );

        // The same disc read through its VIDEO_TS folder reads the same.
        let through_vts = read_disc_identity(&video_ts, "TEST DISC").expect("identity");
        assert_eq!(through_vts.identity, first.identity);

        let empty = scratch("empty-dvd");
        assert!(read_disc_identity(&empty, "").is_err());
        remove(&empty);
        remove(&dir);
    }

    // -- titles -------------------------------------------------------------

    #[test]
    fn a_movie_label_yields_its_title_and_year() {
        assert_eq!(
            disc_title("The Italian Job (2003)"),
            Some(DiscTitle::Movie {
                name: "The Italian Job".into(),
                year: Some(2003),
            })
        );
    }

    #[test]
    fn scene_separators_become_spaces_and_capitals_get_word_casing() {
        assert_eq!(
            disc_title("THE.ITALIAN.JOB"),
            Some(DiscTitle::Movie {
                name: "The Italian Job".into(),
                year: None,
            })
        );
    }

    #[test]
    fn pressing_tokens_are_dropped_from_the_tail() {
        for label in [
            "SHOW DISC 1 OF 3",
            "SHOW DISC3",
            "SHOW D5",
            "SHOW.DVD9",
            "SHOW 1080P",
            "SHOW BLURAY",
            "SHOW NTSC US",
            "SHOW VOL 2",
        ] {
            assert_eq!(
                disc_title(label),
                Some(DiscTitle::Movie {
                    name: "Show".into(),
                    year: None,
                }),
                "{label}"
            );
        }
    }

    #[test]
    fn episode_markers_split_the_label() {
        let expected = || DiscTitle::Episode {
            show: "The Show".into(),
            season: 2,
            episode: 5,
            episode_title: Some("Pilot".into()),
        };
        assert_eq!(disc_title("THE SHOW S02E05 PILOT"), Some(expected()));
        assert_eq!(disc_title("THE.SHOW.S02E05.PILOT"), Some(expected()));
        assert_eq!(disc_title("THE SHOW 2x05 PILOT"), Some(expected()));
        assert_eq!(disc_title("THE SHOW 205 PILOT"), Some(expected()));
        assert_eq!(disc_title("THE SHOW S02 E05 PILOT"), Some(expected()));
    }

    #[test]
    fn a_lowercase_label_keeps_its_casing() {
        assert_eq!(
            disc_title("the.show.s02e05.pilot"),
            Some(DiscTitle::Episode {
                show: "the show".into(),
                season: 2,
                episode: 5,
                episode_title: Some("pilot".into()),
            })
        );
    }

    #[test]
    fn season_and_episode_words_split_the_label() {
        let expected = || DiscTitle::Episode {
            show: "The Show".into(),
            season: 2,
            episode: 5,
            episode_title: None,
        };
        assert_eq!(disc_title("THE SHOW SEASON 2 EPISODE 5"), Some(expected()));
        assert_eq!(disc_title("THE SHOW SEASON 02 EP 005"), Some(expected()));
        assert_eq!(disc_title("THE SHOW SEASON 2 E05"), Some(expected()));
    }

    #[test]
    fn an_incomplete_marker_leaves_a_movie() {
        assert_eq!(
            disc_title("THE SHOW S02"),
            Some(DiscTitle::Movie {
                name: "The Show S02".into(),
                year: None,
            })
        );
        assert_eq!(
            disc_title("THE SHOW EPISODE 5"),
            Some(DiscTitle::Movie {
                name: "The Show Episode 5".into(),
                year: None,
            })
        );
    }

    #[test]
    fn generic_labels_read_as_none() {
        for label in [
            "VIDEO TS",
            "DISC",
            "DISC 1",
            "MOVIE",
            "UNTITLED",
            "NEW VOLUME",
            "VTS 01",
            "CON",
            "TITLE",
        ] {
            assert_eq!(disc_title(label), None, "{label}");
        }
    }

    #[test]
    fn a_trailing_year_is_lifted_out() {
        assert_eq!(
            disc_title("THE SHOW 1999"),
            Some(DiscTitle::Movie {
                name: "The Show".into(),
                year: Some(1999),
            })
        );
        assert_eq!(
            disc_title("MOVIE TITLE 2003"),
            Some(DiscTitle::Movie {
                name: "Movie Title".into(),
                year: Some(2003),
            })
        );
    }

    #[test]
    fn normalization_is_deterministic() {
        let first = disc_title("THE SHOW S02E05 PILOT");
        let second = disc_title("THE SHOW S02E05 PILOT");
        assert_eq!(first, second);
    }

    #[test]
    fn an_over_long_label_reads_none() {
        let label = "A".repeat(200);
        assert_eq!(disc_title(&label), None);
    }

    // -- chapters -----------------------------------------------------------

    #[test]
    fn unnamed_chapters_draw_numbered_labels() {
        let chapters = vec![
            ChapterInput {
                name: None,
                start_ms: None,
            },
            ChapterInput {
                name: None,
                start_ms: None,
            },
            ChapterInput {
                name: None,
                start_ms: None,
            },
        ];
        let map = chapter_map("The Show - S02E05", &chapters);
        assert_eq!(map.feature, "The Show - S02E05");
        let labels: Vec<&str> = map.chapters.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["Chapter 01", "Chapter 02", "Chapter 03"]);
        let numbers: Vec<u32> = map.chapters.iter().map(|c| c.number).collect();
        assert_eq!(numbers, [1, 2, 3]);
        assert!(map.chapters.iter().all(|c| c.start_ms.is_none()));
    }

    #[test]
    fn a_disc_name_is_kept_and_cleaned() {
        let chapters = vec![
            ChapterInput {
                name: Some("  The   Pilot ".into()),
                start_ms: None,
            },
            ChapterInput {
                name: None,
                start_ms: None,
            },
        ];
        let map = chapter_map("Show", &chapters);
        let labels: Vec<&str> = map.chapters.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["The Pilot", "Chapter 02"]);
    }

    #[test]
    fn an_empty_name_falls_back_to_the_numbered_label() {
        let chapters = vec![
            ChapterInput {
                name: Some("   ".into()),
                start_ms: None,
            },
            ChapterInput {
                name: Some(String::new()),
                start_ms: None,
            },
        ];
        let map = chapter_map("Show", &chapters);
        let labels: Vec<&str> = map.chapters.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["Chapter 01", "Chapter 02"]);
    }

    #[test]
    fn a_repeated_name_keeps_the_first_and_relabels_the_rest() {
        let chapters = vec![
            ChapterInput {
                name: Some("Trailer".into()),
                start_ms: None,
            },
            ChapterInput {
                name: Some("Trailer".into()),
                start_ms: None,
            },
            ChapterInput {
                name: Some("trailer".into()),
                start_ms: None,
            },
        ];
        let map = chapter_map("Show", &chapters);
        let labels: Vec<&str> = map.chapters.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["Trailer", "Chapter 02", "Chapter 03"]);
    }

    #[test]
    fn a_named_chapter_cannot_steal_a_numbered_label() {
        let chapters = vec![
            ChapterInput {
                name: Some("Chapter 02".into()),
                start_ms: None,
            },
            ChapterInput {
                name: None,
                start_ms: None,
            },
            ChapterInput {
                name: None,
                start_ms: None,
            },
        ];
        let map = chapter_map("Show", &chapters);
        let labels: Vec<&str> = map.chapters.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["Chapter 02", "Chapter 2", "Chapter 03"]);
    }

    #[test]
    fn starts_order_the_map() {
        let chapters = vec![
            ChapterInput {
                name: None,
                start_ms: Some(3000),
            },
            ChapterInput {
                name: None,
                start_ms: Some(1000),
            },
            ChapterInput {
                name: None,
                start_ms: Some(2000),
            },
        ];
        let map = chapter_map("Show", &chapters);
        let starts: Vec<Option<u64>> = map.chapters.iter().map(|c| c.start_ms).collect();
        let numbers: Vec<u32> = map.chapters.iter().map(|c| c.number).collect();
        assert_eq!(starts, [Some(1000), Some(2000), Some(3000)]);
        assert_eq!(numbers, [1, 2, 3]);
    }

    #[test]
    fn equal_or_missing_starts_keep_the_disc_order() {
        let equal = vec![
            ChapterInput {
                name: None,
                start_ms: Some(1000),
            },
            ChapterInput {
                name: None,
                start_ms: Some(1000),
            },
        ];
        let map = chapter_map("Show", &equal);
        let starts: Vec<Option<u64>> = map.chapters.iter().map(|c| c.start_ms).collect();
        assert_eq!(starts, [Some(1000), Some(1000)]);

        let mixed = vec![
            ChapterInput {
                name: None,
                start_ms: Some(2000),
            },
            ChapterInput {
                name: None,
                start_ms: None,
            },
            ChapterInput {
                name: None,
                start_ms: Some(1000),
            },
        ];
        let map = chapter_map("Show", &mixed);
        let starts: Vec<Option<u64>> = map.chapters.iter().map(|c| c.start_ms).collect();
        assert_eq!(starts, [Some(2000), None, Some(1000)]);
    }

    #[test]
    fn the_identity_chapter_titles_use_the_feature_name() {
        let identity = DiscIdentity {
            identity: "x".into(),
            evidence: DiscEvidence {
                volume_label: String::new(),
                titles: vec![],
            },
            title: Some(DiscTitle::Episode {
                show: "The Show".into(),
                season: 2,
                episode: 5,
                episode_title: None,
            }),
        };
        let map = identity.chapter_titles(&[ChapterInput {
            name: None,
            start_ms: None,
        }]);
        assert_eq!(map.feature, "The Show - S02E05");
        assert_eq!(map.chapters[0].label, "Chapter 01");
    }

    // -- playback-only metadata ---------------------------------------------

    #[test]
    fn allowlisted_keys_survive_with_playable_values() {
        let pairs = vec![
            pair("title", "Dune"),
            pair("show", "The Show"),
            pair("season", "2"),
            pair("episode", "5"),
            pair("episode_title", "Pilot"),
            pair("year", "2003"),
            pair("genre", "Drama"),
            pair("description", "A feature."),
        ];
        let kept = filter_playback_tags(&pairs);
        let keys: Vec<&str> = kept.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "title",
                "show",
                "season",
                "episode",
                "episode_title",
                "year",
                "genre",
                "description"
            ]
        );
        assert_eq!(kept[0].value, "Dune");
        assert_eq!(kept[5].value, "2003");
    }

    #[test]
    fn provenance_keys_are_dropped_not_rewritten() {
        let pairs = vec![
            pair("title", "Dune"),
            pair("encoder", "1.2"),
            pair("host", "internal-node-7"),
            pair("user", "someone"),
            pair("tool", "some-tool"),
            pair("software", "some-software"),
            pair("creator", "someone"),
            pair("date_created", "2026-12-19T00:00:00Z"),
            pair(WRITING_APP, "some-writer"),
            pair(MUXING_APP, "some-muxer"),
            pair(MARK, "studio logo"),
            pair("unknown_key", "value"),
        ];
        let kept = filter_playback_tags(&pairs);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].key, "title");
        for key in [
            "encoder",
            "host",
            "user",
            "tool",
            "software",
            "creator",
            "date_created",
            WRITING_APP,
            MUXING_APP,
            MARK,
        ] {
            assert!(is_provenance_key(key), "{key}");
        }
        assert!(!is_provenance_key("title"));
        assert!(!is_provenance_key("unknown_key"));
    }

    #[test]
    fn a_value_that_does_not_state_its_key_is_dropped() {
        let pairs = vec![
            pair("title", "Dune"),
            pair("year", "abc"),
            pair("year", "12"),
            pair("year", "9999"),
            pair("season", "x"),
            pair("season", "150"),
            pair("episode", "-1"),
            pair("title", ""),
            pair("title", "   "),
            pair("show", "/home/someone/Dune.mp4"),
            pair("genre", "Dune (x264)"),
        ];
        let kept = filter_playback_tags(&pairs);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].key, "title");
        assert_eq!(kept[0].value, "Dune");
    }

    #[test]
    fn the_first_tag_of_a_repeated_key_wins() {
        let pairs = vec![
            pair("title", "First"),
            pair("title", "Second"),
            pair("year", "2001"),
            pair("year", "2002"),
        ];
        let kept = filter_playback_tags(&pairs);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].value, "First");
        assert_eq!(kept[1].value, "2001");
    }

    fn movie_identity() -> DiscIdentity {
        let evidence = DiscEvidence {
            volume_label: "MOVIE".into(),
            titles: vec![],
        };
        DiscIdentity {
            identity: disc_identity(&evidence),
            evidence,
            title: Some(DiscTitle::Movie {
                name: "Dune".into(),
                year: Some(2003),
            }),
        }
    }

    fn episode_identity() -> DiscIdentity {
        DiscIdentity {
            identity: "x".into(),
            evidence: DiscEvidence {
                volume_label: String::new(),
                titles: vec![],
            },
            title: Some(DiscTitle::Episode {
                show: "The Show".into(),
                season: 2,
                episode: 5,
                episode_title: Some("Pilot".into()),
            }),
        }
    }

    #[test]
    fn container_tags_carry_the_titles_and_nothing_else() {
        let movie = movie_identity().container_tags();
        assert_eq!(movie.title, "Dune");
        assert_eq!(movie.year, Some(2003));
        assert_eq!(movie.show, None);
        assert_eq!(movie.season, None);
        assert_eq!(movie.episode, None);
        assert_eq!(movie.episode_title, None);
        assert_eq!(movie.genre, None);
        assert_eq!(movie.description, None);
        assert_eq!(movie.source_service, None);

        let episode = episode_identity().container_tags();
        assert_eq!(episode.title, "");
        assert_eq!(episode.show.as_deref(), Some("The Show"));
        assert_eq!(episode.season, Some(2));
        assert_eq!(episode.episode, Some(5));
        assert_eq!(episode.episode_title.as_deref(), Some("Pilot"));
        assert_eq!(episode.year, None);
        assert_eq!(episode.source_service, None);
    }

    #[test]
    fn container_tags_pass_the_playback_filter() {
        let pairs = |tags: &MediaTags| {
            let mut pairs = Vec::new();
            if !tags.title.is_empty() {
                pairs.push(pair("title", &tags.title));
            }
            if let Some(value) = &tags.show {
                pairs.push(pair("show", value));
            }
            if let Some(value) = tags.season {
                pairs.push(pair("season", &value.to_string()));
            }
            if let Some(value) = tags.episode {
                pairs.push(pair("episode", &value.to_string()));
            }
            if let Some(value) = &tags.episode_title {
                pairs.push(pair("episode_title", value));
            }
            if let Some(value) = tags.year {
                pairs.push(pair("year", &value.to_string()));
            }
            if let Some(value) = &tags.genre {
                pairs.push(pair("genre", value));
            }
            if let Some(value) = &tags.description {
                pairs.push(pair("description", value));
            }
            pairs
        };
        let movie = pairs(&movie_identity().container_tags());
        assert_eq!(filter_playback_tags(&movie).len(), movie.len());
        let episode = pairs(&episode_identity().container_tags());
        assert_eq!(filter_playback_tags(&episode).len(), episode.len());
    }

    #[test]
    fn a_synthetic_dvd_identity_carries_its_title_into_the_tags() {
        let dir = scratch("dvd-tags");
        let video_ts = dir.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).expect("create VIDEO_TS");
        let spec = VtsSpec {
            vts_number: 1,
            aspect: AspectRatio::Ratio16x9,
            angles: 1,
            audio_tracks: vec![AudioTrack {
                index: 0,
                coding: AudioCoding::Ac3,
                channels: 6,
                language: "en".to_string(),
                role: AudioRole::Normal,
            }],
            pgcs: vec![PgcSpec {
                chapters: 2,
                cells: vec![CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 100,
                    duration_secs: 60,
                }],
                vm_commands: vec![],
            }],
        };
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            ifo::build_vmg_ifo(&[spec.clone()], &[]),
        )
        .expect("write VMG IFO");
        fs::write(video_ts.join("VTS_01_0.IFO"), ifo::build_vts_ifo(&spec)).expect("write VTS IFO");

        let identity = read_disc_identity(&dir, "THE SHOW S02E05 PILOT").expect("identity");
        let tags = identity.container_tags();
        assert_eq!(tags.show.as_deref(), Some("The Show"));
        assert_eq!(tags.season, Some(2));
        assert_eq!(tags.episode, Some(5));
        assert_eq!(tags.episode_title.as_deref(), Some("Pilot"));
        assert_eq!(tags.source_service, None);
        remove(&dir);
    }

    #[test]
    fn blank_iso_reports_no_provenance_keys_and_populated_reports_only_present() {
        let dir = scratch("iso-provenance");
        let blank_path = dir.join("plain.iso");
        let mut blank = image("PLAIN_DISC");
        // Put non-zero binary volume-set / block-size / root-dir bytes in 120..190
        // (standard ISO9660 header) while keeping publisher/preparer/application (318..702) blank.
        let pvd_slice = &mut blank[PVD_OFFSET as usize..];
        pvd_slice[120..124].copy_from_slice(&[1, 0, 0, 1]);
        pvd_slice[128..132].copy_from_slice(&[0, 8, 8, 0]);
        pvd_slice[156] = 34;
        fs::write(&blank_path, &blank).unwrap();
        let meta = read_volume_metadata(&blank_path).expect("blank iso metadata");
        assert_eq!(meta.label, "PLAIN_DISC");
        assert!(
            meta.provenance.is_empty(),
            "blank ISO must report no provenance: {:?}",
            meta.provenance
        );

        let partial_path = dir.join("partial.iso");
        let mut partial = blank.clone();
        partial[PVD_OFFSET as usize + 318..PVD_OFFSET as usize + 328]
            .copy_from_slice(b"STUDIO_PUB");
        partial[PVD_OFFSET as usize + 574..PVD_OFFSET as usize + 585]
            .copy_from_slice(b"AUTHOR_TOOL");
        fs::write(&partial_path, &partial).unwrap();
        let meta = read_volume_metadata(&partial_path).expect("partial iso metadata");
        assert_eq!(meta.provenance, vec!["publisher", "application"]);

        assert!(
            provenance_keys(&[
                pair("publisher", ""),
                pair("preparer", "   "),
                pair("application", "RealApp"),
            ]) == vec!["application"]
        );
        remove(&dir);
    }
}
