//! Library tag naming rules.
//!
//! The library names its files for its own taste. This module holds the
//! rules that name a media file from the tags its name states, the presets
//! that keep a chosen set of rules, the preview that shows what a rule would
//! do before it does it, and the retroactive rename that carries a rule out.
//!
//! Nothing here changes a library until an operator asks for it. The saved
//! rule set starts empty, so the library keeps the layout it already has
//! until a rule is chosen, previewed and applied.

use crate::media_organizer::{auto_tag, MediaKind, MediaTags};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

/// The operation name every surface answers to.
pub const NAME: &str = "library_tag_naming";

/// The actions the operation answers.
pub const ACTIONS: [&str; 9] = [
    "list",
    "configure",
    "preview",
    "apply",
    "presets",
    "save_preset",
    "load_preset",
    "delete_preset",
    "reset",
];

/// The fields a saved rule set may hold.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "rules",
    "folders",
    "collision",
    "case",
    "separator",
    "recursive",
    "workers",
    "template",
    "folder_template",
];

/// The ways a rule set may treat the folders of a library.
pub const FOLDERS: [&str; 2] = ["keep", "rule"];

/// The ways a rule set may treat a name that is already taken. There is no
/// overwrite: a name that is taken is renamed, skipped or refused.
pub const COLLISIONS: [&str; 3] = ["rename", "skip", "fail"];

/// The ways a rendered name may be cased.
pub const CASES: [&str; 4] = ["as_is", "lower", "upper", "title"];

/// The name of the file that keeps the saved rule set and the saved presets.
const STATE_FILE: &str = "tag-naming.json";

/// The marker an absent tag leaves behind while a name is being rendered.
const ABSENT: char = '\u{1}';

// ---------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------

/// Which media a rule applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Every kind of media.
    Any,
    /// One whole file that is one title.
    Movie,
    /// One episode of a show.
    Series,
    /// One track of an album.
    Music,
}

impl Scope {
    /// The name the interface shows.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Movie => "movie",
            Self::Series => "series",
            Self::Music => "music",
        }
    }

    /// Whether the rule applies to one kind of media.
    fn covers(self, kind: MediaKind) -> bool {
        match self {
            Self::Any => true,
            Self::Movie => kind == MediaKind::Movie,
            Self::Series => kind == MediaKind::Series,
            Self::Music => kind == MediaKind::Music,
        }
    }
}

/// One naming rule: a template over the tags a file name states.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// The stable name of the rule.
    pub id: &'static str,
    /// The name the interface shows.
    pub name: &'static str,
    /// What the rule states in one line.
    pub description: &'static str,
    /// Which media the rule applies to.
    pub scope: Scope,
    /// The file name the rule renders.
    pub file_template: &'static str,
    /// The folder the rule states, when it reorganizes as well as renames.
    pub folder_template: Option<&'static str>,
}

/// The folder a movie rule states.
const MOVIE_FOLDER: &str = "{title} ({year})";
/// The folder a series rule states.
const SERIES_FOLDER: &str = "{showtitle}/Season {season:02}";
/// The folder a music rule states.
const MUSIC_FOLDER: &str = "{artist}/{album}";

/// The naming rules the library ships with.
pub const CATALOG: &[Rule] = &[
    Rule {
        id: "title_only",
        name: "Title",
        description: "The title alone, for every kind of media.",
        scope: Scope::Any,
        file_template: "{title}",
        folder_template: None,
    },
    Rule {
        id: "title_year",
        name: "Title and year",
        description: "The title with the year in brackets, for every kind of media.",
        scope: Scope::Any,
        file_template: "{title} ({year})",
        folder_template: None,
    },
    Rule {
        id: "movie_title_year",
        name: "Movie title and year",
        description: "The title with the year in brackets.",
        scope: Scope::Movie,
        file_template: "{title} ({year})",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_dash",
        name: "Movie title and year, dash",
        description: "The title, a dash and the year.",
        scope: Scope::Movie,
        file_template: "{title} - {year}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_dot",
        name: "Movie title and year, dot",
        description: "The title, a dot and the year.",
        scope: Scope::Movie,
        file_template: "{title}.{year}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_bracket",
        name: "Movie title and year, square brackets",
        description: "The title with the year in square brackets.",
        scope: Scope::Movie,
        file_template: "{title} [{year}]",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_underscore",
        name: "Movie title and year, underscore",
        description: "The title and the year joined by an underscore.",
        scope: Scope::Movie,
        file_template: "{title}_{year}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_space",
        name: "Movie title and year, space",
        description: "The title and the year joined by a space.",
        scope: Scope::Movie,
        file_template: "{title} {year}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_only",
        name: "Movie title",
        description: "The title alone, with every other tag dropped.",
        scope: Scope::Movie,
        file_template: "{title}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_resolution",
        name: "Movie title, year and resolution",
        description: "The title, the year and the picture height.",
        scope: Scope::Movie,
        file_template: "{title} ({year}) {resolution_p}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_hdr",
        name: "Movie title, year and HDR format",
        description: "The title, the year and the high dynamic range format.",
        scope: Scope::Movie,
        file_template: "{title} ({year}) {hdr}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_codec",
        name: "Movie title, year and codec",
        description: "The title, the year and the video codec.",
        scope: Scope::Movie,
        file_template: "{title} ({year}) {codec}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_channels",
        name: "Movie title, year and audio channels",
        description: "The title, the year and the audio channel count.",
        scope: Scope::Movie,
        file_template: "{title} ({year}) {channels}ch",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_every_tag",
        name: "Movie title, year and every tag",
        description: "The title, the year and every delivery tag the name states.",
        scope: Scope::Movie,
        file_template: "{title} ({year}) {resolution_p} {hdr} {codec} {channels}ch",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_year_title",
        name: "Movie year and title",
        description: "The year, a dash and the title.",
        scope: Scope::Movie,
        file_template: "{year} - {title}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_year_resolution_hdr",
        name: "Movie title, year, resolution and HDR format",
        description: "The title, the year, the picture height and the HDR format.",
        scope: Scope::Movie,
        file_template: "{title} ({year}) {resolution_p} {hdr}",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "movie_title_bracket_year_resolution",
        name: "Movie title, bracketed year and resolution",
        description: "The title with the year and the picture height in brackets.",
        scope: Scope::Movie,
        file_template: "{title} [{year}] [{resolution_p}]",
        folder_template: Some(MOVIE_FOLDER),
    },
    Rule {
        id: "series_show_season_episode",
        name: "Show, season and episode",
        description: "The show name, a dash and the season and episode numbers.",
        scope: Scope::Series,
        file_template: "{showtitle} - S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_dot",
        name: "Show, season and episode, dot",
        description: "The show name and the season and episode numbers joined by a dot.",
        scope: Scope::Series,
        file_template: "{showtitle}.S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_underscore",
        name: "Show, season and episode, underscore",
        description: "The show name and the season and episode numbers joined by an underscore.",
        scope: Scope::Series,
        file_template: "{showtitle}_S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_space",
        name: "Show, season and episode, space",
        description: "The show name and the season and episode numbers joined by a space.",
        scope: Scope::Series,
        file_template: "{showtitle} S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_year",
        name: "Show, year, season and episode",
        description: "The show name, the year and the season and episode numbers.",
        scope: Scope::Series,
        file_template: "{showtitle} ({year}) - S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_season_episode",
        name: "Season and episode",
        description: "The season and episode numbers alone.",
        scope: Scope::Series,
        file_template: "S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_resolution",
        name: "Show, season, episode and resolution",
        description: "The show name, the season and episode numbers and the picture height.",
        scope: Scope::Series,
        file_template: "{showtitle} - S{season:02}E{episode:02} {resolution_p}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_hdr",
        name: "Show, season, episode and HDR format",
        description: "The show name, the season and episode numbers and the HDR format.",
        scope: Scope::Series,
        file_template: "{showtitle} - S{season:02}E{episode:02} {hdr}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_show_season_episode_codec",
        name: "Show, season, episode and codec",
        description: "The show name, the season and episode numbers and the video codec.",
        scope: Scope::Series,
        file_template: "{showtitle} - S{season:02}E{episode:02} {codec}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "series_year_show_season_episode",
        name: "Year, show, season and episode",
        description: "The year, a dash, the show name and the season and episode numbers.",
        scope: Scope::Series,
        file_template: "{year} - {showtitle} - S{season:02}E{episode:02}",
        folder_template: Some(SERIES_FOLDER),
    },
    Rule {
        id: "music_artist_album_track_title",
        name: "Artist, album, track and title",
        description: "The artist, the album, the track number and the track title.",
        scope: Scope::Music,
        file_template: "{artist} - {album} - {track:02} {title}",
        folder_template: Some(MUSIC_FOLDER),
    },
    Rule {
        id: "music_artist_album_track_title_underscore",
        name: "Artist, album, track and title, underscore",
        description:
            "The artist, the album, the track number and the track title joined by underscores.",
        scope: Scope::Music,
        file_template: "{artist}_{album}_{track:02}_{title}",
        folder_template: Some(MUSIC_FOLDER),
    },
    Rule {
        id: "music_artist_track_title",
        name: "Artist, track and title",
        description: "The artist, the track number and the track title.",
        scope: Scope::Music,
        file_template: "{artist} - {track:02} {title}",
        folder_template: Some(MUSIC_FOLDER),
    },
    Rule {
        id: "music_album_track_title",
        name: "Album, track and title",
        description: "The album, the track number and the track title.",
        scope: Scope::Music,
        file_template: "{album} - {track:02} {title}",
        folder_template: Some(MUSIC_FOLDER),
    },
    Rule {
        id: "music_artist_album_track_title_dot",
        name: "Artist, album, track and title, dot",
        description: "The artist, the album, the track number and the track title joined by dots.",
        scope: Scope::Music,
        file_template: "{artist}.{album}.{track:02}.{title}",
        folder_template: Some(MUSIC_FOLDER),
    },
];

/// Find one rule by its name.
pub fn rule_by_id(id: &str) -> Option<&'static Rule> {
    CATALOG.iter().find(|rule| rule.id == id)
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// The saved shape of a rule set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// The rules the set applies, in order. The first rule that covers a
    /// file names it.
    pub rules: Vec<String>,
    /// Whether the set keeps the folders of the library or states its own.
    pub folders: String,
    /// What the set does when a name is already taken.
    pub collision: String,
    /// The case the named words take.
    pub case: String,
    /// The joiner that takes the place of the dash in a rule.
    pub separator: String,
    /// Whether the set reads the subfolders of the library.
    pub recursive: bool,
    /// How many workers read the library. Zero asks for every core.
    pub workers: u64,
    /// A file name template that takes the place of the rule's own.
    pub template: String,
    /// A folder template that takes the place of the rule's own.
    pub folder_template: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            rules: Vec::new(),
            folders: "keep".into(),
            collision: "rename".into(),
            case: "as_is".into(),
            separator: " - ".into(),
            recursive: true,
            workers: 0,
            template: String::new(),
            folder_template: String::new(),
        }
    }
}

impl Config {
    /// Read a rule set from a request or a saved document.
    fn from_value(value: &Value) -> R<Self> {
        let mut config = Config::default();
        let object = value.as_object().ok_or("Expected a rule set object")?;
        for (key, entry) in object {
            match key.as_str() {
                "rules" => {
                    config.rules = rule_names(entry)?;
                }
                "folders" => {
                    config.folders = choice(entry, &FOLDERS, "folder")?;
                }
                "collision" => {
                    config.collision = choice(entry, &COLLISIONS, "collision")?;
                }
                "case" => {
                    config.case = choice(entry, &CASES, "case")?;
                }
                "separator" => {
                    config.separator = entry
                        .as_str()
                        .ok_or("The separator must be text")?
                        .to_owned();
                }
                "recursive" => {
                    config.recursive = entry
                        .as_bool()
                        .ok_or("The recursive switch must be true or false")?;
                }
                "workers" => {
                    let workers = entry
                        .as_u64()
                        .ok_or("The worker count must be a whole number")?;
                    config.workers = workers;
                }
                "template" => {
                    config.template = entry
                        .as_str()
                        .ok_or("The template must be text")?
                        .to_owned();
                }
                "folder_template" => {
                    config.folder_template = entry
                        .as_str()
                        .ok_or("The folder template must be text")?
                        .to_owned();
                }
                _ => {}
            }
        }
        config.check()?;
        Ok(config)
    }

    /// Refuse a rule set the module cannot carry out.
    fn check(&self) -> R<()> {
        if !FOLDERS.contains(&self.folders.as_str()) {
            return Err(format!(
                "The folder handling must be one of {}",
                FOLDERS.join(", ")
            ));
        }
        if !COLLISIONS.contains(&self.collision.as_str()) {
            return Err(format!(
                "The collision policy must be one of {}",
                COLLISIONS.join(", ")
            ));
        }
        if !CASES.contains(&self.case.as_str()) {
            return Err(format!("The case must be one of {}", CASES.join(", ")));
        }
        for id in &self.rules {
            if rule_by_id(id).is_none() {
                return Err(format!("There is no naming rule named {id:?}"));
            }
        }
        if !self.template.is_empty() {
            check_template(&self.template, false)?;
        }
        if !self.folder_template.is_empty() {
            check_template(&self.folder_template, true)?;
        }
        Ok(())
    }

    /// The rules the set applies, in order.
    fn chosen(&self) -> Vec<&'static Rule> {
        self.rules.iter().filter_map(|id| rule_by_id(id)).collect()
    }
}

/// Read one choice from a request, refusing any other name.
fn choice(value: &Value, allowed: &[&str], what: &str) -> R<String> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("The {what} must be text"))?
        .trim()
        .to_ascii_lowercase();
    if !allowed.contains(&text.as_str()) {
        return Err(format!("The {what} must be one of {}", allowed.join(", ")));
    }
    Ok(text)
}

/// Read the rule names of a request. The names may be an array or the text
/// a panel carries, where the names are separated by commas or spaces.
fn rule_names(value: &Value) -> R<Vec<String>> {
    if let Some(list) = value.as_array() {
        return list
            .iter()
            .map(|item| {
                item.as_str()
                    .map(|text| text.trim().to_owned())
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| "The rule list must hold rule names".to_owned())
            })
            .collect::<R<Vec<String>>>();
    }
    let text = value
        .as_str()
        .ok_or("The rule list must be an array of rule names or the text that carries them")?;
    Ok(text
        .split([',', ' ', '\n', '\t'])
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect())
}

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------

/// The tags a template may name.
const TAG_KEYS: [&str; 14] = [
    "kind",
    "title",
    "showtitle",
    "season",
    "episode",
    "artist",
    "album",
    "track",
    "year",
    "resolution",
    "resolution_p",
    "hdr",
    "codec",
    "channels",
];

/// The tag values one file offers to a template.
fn tag_values(tags: &MediaTags) -> BTreeMap<&'static str, String> {
    let title = tags.title.clone().unwrap_or_default();
    let mut values: BTreeMap<&'static str, String> = BTreeMap::new();
    values.insert("kind", tags.kind.as_str().to_owned());
    values.insert("title", title.clone());
    values.insert(
        "showtitle",
        if tags.kind == MediaKind::Series {
            title
        } else {
            String::new()
        },
    );
    values.insert("season", number(tags.season));
    values.insert("episode", number(tags.episode));
    values.insert("artist", tags.artist.clone().unwrap_or_default());
    values.insert("album", tags.album.clone().unwrap_or_default());
    values.insert("track", number(tags.track));
    values.insert("year", number(tags.year));
    values.insert("resolution", number(tags.resolution));
    values.insert(
        "resolution_p",
        tags.resolution
            .map(|height| format!("{height}p"))
            .unwrap_or_default(),
    );
    values.insert(
        "hdr",
        tags.hdr
            .map(|format| format.as_str().to_owned())
            .unwrap_or_default(),
    );
    values.insert(
        "codec",
        tags.video_codec
            .map(|codec| codec.as_str().to_owned())
            .unwrap_or_default(),
    );
    values.insert("channels", number(tags.audio_channels));
    values
}

/// The text of an optional number.
fn number(value: Option<u32>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

/// Capitalize each word and leave the rest of the word as it is.
fn title_case(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut start_of_word = true;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if start_of_word {
                out.extend(ch.to_uppercase());
                start_of_word = false;
            } else {
                out.extend(ch.to_lowercase());
            }
        } else {
            out.push(ch);
            start_of_word = true;
        }
    }
    out
}

/// Apply the case of a rule set to the words a name states.
fn apply_case(values: &mut BTreeMap<&'static str, String>, case: &str) {
    let keys = ["title", "showtitle", "artist", "album"];
    for key in keys {
        let Some(text) = values.get(key) else {
            continue;
        };
        let cased = match case {
            "lower" => text.to_lowercase(),
            "upper" => text.to_uppercase(),
            "title" => title_case(text),
            _ => text.clone(),
        };
        values.insert(key, cased);
    }
}

/// Render one template against the tags a file states.
fn render(template: &str, values: &BTreeMap<&'static str, String>, separator: &str) -> R<String> {
    let template = template.replace(" - ", separator);
    let mut out = String::new();
    let mut rest = template.as_str();
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after
            .find('}')
            .ok_or("The naming template has an unclosed placeholder")?;
        let token = &after[..close];
        rest = &after[close + 1..];
        let (key, width) = match token.split_once(':') {
            Some((key, width)) => {
                let width = width.parse::<usize>().map_err(|_| {
                    format!("The naming template has the unreadable width {width:?}")
                })?;
                (key, Some(width))
            }
            None => (token, None),
        };
        if !TAG_KEYS.contains(&key) {
            return Err(format!("The naming template names the unknown tag {key:?}"));
        }
        let value = values.get(key).map(String::as_str).unwrap_or("");
        if value.is_empty() {
            out.push(ABSENT);
        } else {
            match width {
                Some(width) => out.push_str(&format!("{value:0>width$}")),
                None => out.push_str(value),
            }
        }
    }
    out.push_str(rest);
    Ok(clean(&out))
}

/// The characters that join a name and may be dropped with an absent tag.
fn is_glue(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '-' | '_' | '.' | ',')
}

/// Drop the empty groups an absent tag leaves behind.
fn drop_empty_groups(text: &str) -> String {
    let mut out = text.to_owned();
    let mut search = 0usize;
    while search < out.len() {
        let Some(offset) = out[search..].find(['(', '[']) else {
            break;
        };
        let start = search + offset;
        let open = out[start..].chars().next().unwrap_or('(');
        let close = if open == '(' { ')' } else { ']' };
        let Some(offset) = out[start + 1..].find(close) else {
            break;
        };
        let end = start + 1 + offset;
        let inner = &out[start + 1..end];
        if inner.chars().all(|ch| ch == ABSENT || ch.is_whitespace()) {
            out.replace_range(start..end + 1, "");
            search = start;
        } else {
            search = end + 1;
        }
    }
    out
}

/// Drop the glue that joined an absent tag to its neighbours.
fn drop_absent(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut index = 0usize;
    while index < chars.len() {
        if chars[index] != ABSENT {
            out.push(chars[index]);
            index += 1;
            continue;
        }
        let mut spaces = false;
        while out.chars().next_back().is_some_and(is_glue) {
            if out.pop().is_some_and(char::is_whitespace) {
                spaces = true;
            }
        }
        index += 1;
        while index < chars.len() && is_glue(chars[index]) {
            if chars[index].is_whitespace() {
                spaces = true;
            }
            index += 1;
        }
        if spaces && !out.ends_with(' ') {
            out.push(' ');
        }
    }
    out
}

/// Tidy a rendered name: no empty groups, no loose glue, one space between
/// words.
fn clean(rendered: &str) -> String {
    let text = drop_empty_groups(rendered);
    let text = drop_absent(&text);
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            out.push(' ');
        }
        space = false;
        out.push(ch);
    }
    out.trim().to_owned()
}

/// Refuse a template that names an unknown tag or that would reach out of
/// the library folder.
fn check_template(template: &str, folders: bool) -> R<()> {
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let close = after
            .find('}')
            .ok_or("The naming template has an unclosed placeholder")?;
        let token = &after[..close];
        rest = &after[close + 1..];
        let key = token.split_once(':').map(|(key, _)| key).unwrap_or(token);
        if !TAG_KEYS.contains(&key) {
            return Err(format!("The naming template names the unknown tag {key:?}"));
        }
    }
    if !folders && template.contains(['/', '\\']) {
        return Err("A file name template may not carry a path separator".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The library
// ---------------------------------------------------------------------------

/// One media file the scan found.
struct Item {
    path: PathBuf,
    tags: MediaTags,
}

/// The extensions a scan reads.
fn media_extensions() -> Vec<String> {
    crate::media_organizer::DEFAULT_MEDIA_EXTENSIONS
        .iter()
        .map(|extension| (*extension).to_owned())
        .collect()
}

/// Read every media file under a library folder.
fn scan(root: &Path, recursive: bool, cancel: Option<&AtomicBool>) -> R<Vec<PathBuf>> {
    let extensions = media_extensions();
    let mut found = Vec::new();
    let mut queue = vec![root.to_path_buf()];
    while let Some(folder) = queue.pop() {
        if let Some(cancel) = cancel {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
        }
        let entries =
            fs::read_dir(&folder).map_err(|e| format!("Cannot read {}: {e}", folder.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("Cannot read {}: {e}", folder.display()))?;
            let path = entry.path();
            let kind = match entry.file_type() {
                Ok(kind) => kind,
                Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
            };
            if kind.is_dir() {
                if recursive {
                    queue.push(path);
                }
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
                continue;
            };
            if !extensions
                .iter()
                .any(|known| known.eq_ignore_ascii_case(extension))
            {
                continue;
            }
            found.push(path);
        }
    }
    found.sort();
    Ok(found)
}

/// Read the tags of every file, with the workers the request asks for.
fn tag_items(paths: &[PathBuf], workers: usize) -> Vec<Item> {
    let tagged = parallel_map(paths, workers, |_, path| {
        Ok(Item {
            tags: auto_tag(path),
            path: path.clone(),
        })
    });
    // The answers come back in the order the files were given, so a file that
    // a worker could not read keeps its place and its path.
    paths
        .iter()
        .zip(tagged)
        .map(|(path, item)| {
            item.unwrap_or_else(|_| Item {
                tags: MediaTags::default(),
                path: path.clone(),
            })
        })
        .collect()
}

/// How many workers read the library: every core by default, and the count
/// the caller names when it names one.
fn worker_count(requested: u64) -> usize {
    if requested == 0 {
        crate::memory_budget::host_cpu_cores().max(1)
    } else {
        usize::try_from(requested).unwrap_or(usize::MAX)
    }
}

/// Run one closure over every item with the workers the request asks for.
///
/// The items split into as many groups as there are workers, every group runs
/// at the same time, and the results come back in the order the items were
/// given. The answer therefore never depends on which worker finished first.
fn parallel_map<T: Sync, O: Send>(
    items: &[T],
    workers: usize,
    work: impl Fn(usize, &T) -> R<O> + Sync,
) -> Vec<R<O>> {
    if items.is_empty() {
        return Vec::new();
    }
    let workers = workers.max(1).min(items.len());
    let group_size = items.len().div_ceil(workers);
    let work = &work;
    let mut parts: Vec<Vec<R<O>>> = Vec::with_capacity(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (index, group) in items.chunks(group_size).enumerate() {
            let base = index * group_size;
            let count = group.len();
            let run = move || {
                group
                    .iter()
                    .enumerate()
                    .map(|(offset, item)| work(base + offset, item))
                    .collect::<Vec<R<O>>>()
            };
            // The group closure copies, so the group can also run here when
            // the system refuses another thread.
            let fallback = run;
            handles.push((
                count,
                std::thread::Builder::new().spawn_scoped(scope, run),
                fallback,
            ));
        }
        for (count, handle, fallback) in handles {
            match handle {
                Ok(joined) => match joined.join() {
                    Ok(part) => parts.push(part),
                    // A worker that stops early takes only its own items with
                    // it; the rest of the answer still stands.
                    Err(_) => parts.push(
                        (0..count)
                            .map(|_| Err("The naming worker failed".to_owned()))
                            .collect(),
                    ),
                },
                // If the system cannot start another thread, the group runs
                // here instead.
                Err(_) => parts.push(fallback()),
            }
        }
    });
    parts.into_iter().flatten().collect()
}

/// One planned rename.
struct Plan {
    source: PathBuf,
    destination: PathBuf,
    rule: String,
    kind: String,
    tags: Value,
    state: &'static str,
    note: String,
}

/// The name of the file a rule renders, without its extension.
fn rendered_name(
    rule: &Rule,
    item: &Item,
    config: &Config,
    values: &BTreeMap<&'static str, String>,
) -> R<String> {
    let template = if config.template.is_empty() {
        rule.file_template
    } else {
        config.template.as_str()
    };
    let name = render(template, values, &config.separator)?;
    if name.is_empty() {
        return Err(format!(
            "The rule {} renders an empty name for {}",
            rule.id,
            item.path.display()
        ));
    }
    Ok(name)
}

/// The folder a rule states for one file.
fn rendered_folder(
    rule: &Rule,
    config: &Config,
    values: &BTreeMap<&'static str, String>,
) -> R<Option<PathBuf>> {
    if config.folders != "rule" {
        return Ok(None);
    }
    let template = if config.folder_template.is_empty() {
        rule.folder_template
    } else {
        Some(config.folder_template.as_str())
    };
    let Some(template) = template else {
        return Ok(None);
    };
    let folder = render(template, values, &config.separator)?;
    if folder.is_empty() {
        return Ok(None);
    }
    Ok(Some(PathBuf::from(folder)))
}

/// Plan every rename the rule set asks for.
fn plan(root: &Path, items: &[Item], config: &Config, cancel: Option<&AtomicBool>) -> R<Vec<Plan>> {
    let rules = config.chosen();
    if rules.is_empty() {
        return Err("Choose at least one naming rule".into());
    }
    let workers = worker_count(config.workers);
    let planned = parallel_map(items, workers, |_, item| {
        let rule = rules
            .iter()
            .find(|rule| rule.scope.covers(item.tags.kind))
            .copied();
        let Some(rule) = rule else {
            return Ok(Plan {
                source: item.path.clone(),
                destination: item.path.clone(),
                rule: String::new(),
                kind: item.tags.kind.as_str().to_owned(),
                tags: tags_value(&item.tags),
                state: "unmatched",
                note: "No chosen rule covers this kind of media".to_owned(),
            });
        };
        let mut values = tag_values(&item.tags);
        apply_case(&mut values, &config.case);
        let name = rendered_name(rule, item, config, &values)?;
        let extension = item
            .path
            .extension()
            .map(|extension| format!(".{}", extension.to_string_lossy()))
            .unwrap_or_default();
        let file_name = format!("{name}{extension}");
        if file_name.contains(['/', '\\']) {
            return Err(format!(
                "The rule {} renders the path {file_name:?}",
                rule.id
            ));
        }
        let folder = rendered_folder(rule, config, &values)?;
        let relative = match folder {
            Some(folder) => folder.join(&file_name),
            // The set keeps the folders of the library, so a file stays in
            // the folder it was found in and only its name changes.
            None => {
                let parent = item
                    .path
                    .strip_prefix(root)
                    .ok()
                    .and_then(|relative| relative.parent())
                    .map(Path::to_path_buf)
                    .unwrap_or_default();
                parent.join(&file_name)
            }
        };
        // The library folder is the boundary: a name may never reach out of
        // it, and a folder the rule states may not either.
        let destination = crate::library_export::safe_child(root, &relative)?;
        let unchanged = destination == item.path;
        Ok(Plan {
            source: item.path.clone(),
            destination,
            rule: rule.id.to_owned(),
            kind: item.tags.kind.as_str().to_owned(),
            tags: tags_value(&item.tags),
            state: if unchanged { "unchanged" } else { "renamed" },
            note: String::new(),
        })
    });
    let mut plans = Vec::with_capacity(planned.len());
    for result in planned {
        let plan = result?;
        if let Some(cancel) = cancel {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
        }
        plans.push(plan);
    }
    Ok(plans)
}

/// The tags one file states, as the interface shows them.
fn tags_value(tags: &MediaTags) -> Value {
    let mut value = json!({"kind": tags.kind.as_str()});
    if let Some(title) = &tags.title {
        value["title"] = json!(title);
    }
    if let Some(season) = tags.season {
        value["season"] = json!(season);
    }
    if let Some(episode) = tags.episode {
        value["episode"] = json!(episode);
    }
    if let Some(artist) = &tags.artist {
        value["artist"] = json!(artist);
    }
    if let Some(album) = &tags.album {
        value["album"] = json!(album);
    }
    if let Some(track) = tags.track {
        value["track"] = json!(track);
    }
    if let Some(year) = tags.year {
        value["year"] = json!(year);
    }
    if let Some(resolution) = tags.resolution {
        value["resolution"] = json!(resolution);
    }
    if let Some(hdr) = tags.hdr {
        value["hdr"] = json!(hdr.as_str());
    }
    if let Some(codec) = tags.video_codec {
        value["codec"] = json!(codec.as_str());
    }
    if let Some(channels) = tags.audio_channels {
        value["channels"] = json!(channels);
    }
    value
}

// ---------------------------------------------------------------------------
// Carrying a plan out
// ---------------------------------------------------------------------------

/// The names a plan claims, so two files never take one name.
type Claims = std::collections::BTreeSet<PathBuf>;

/// The key a path is claimed under.
fn path_key(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        PathBuf::from(path.to_string_lossy().to_lowercase())
    }
    #[cfg(not(windows))]
    {
        path.to_owned()
    }
}

/// Resolve one planned destination against the names that are taken.
///
/// The policy never overwrites: a taken name is renamed, skipped or
/// refused, and the caller is told which.
fn resolve_destination(
    destination: &Path,
    policy: &str,
    claimed: &mut Claims,
) -> R<(PathBuf, &'static str)> {
    let key = path_key(destination);
    let exists = destination.symlink_metadata().is_ok();
    if !exists && claimed.insert(key.clone()) {
        return Ok((destination.to_owned(), "write"));
    }
    match policy {
        "skip" => {
            return Ok((destination.to_owned(), "skip"));
        }
        "fail" => {
            return Err(format!(
                "{} already exists and the collision policy is fail",
                destination.display()
            ));
        }
        _ => {}
    }
    let stem = destination
        .file_stem()
        .ok_or("Missing output name")?
        .to_string_lossy();
    let extension = destination
        .extension()
        .map(|extension| format!(".{}", extension.to_string_lossy()))
        .unwrap_or_default();
    let mut counter = 1u64;
    loop {
        let candidate = destination.with_file_name(format!("{stem} ({counter}){extension}"));
        let candidate_key = path_key(&candidate);
        if !candidate.symlink_metadata().is_ok() && claimed.insert(candidate_key) {
            return Ok((candidate, "rename"));
        }
        counter = counter
            .checked_add(1)
            .ok_or("Exhausted file name counter")?;
    }
}

/// Move every file the plan names.
///
/// The files move in two passes: each one first takes a temporary name, so a
/// file that takes the name of another file in the same plan never lands on
/// top of it.
fn carry_out(plans: &mut [Plan], policy: &str) -> R<(usize, usize, usize)> {
    let mut claimed: Claims = Claims::new();
    let mut resolved: Vec<Option<(PathBuf, &'static str)>> = Vec::with_capacity(plans.len());
    for plan in plans.iter() {
        if plan.state == "unmatched" || plan.state == "unchanged" {
            resolved.push(None);
            continue;
        }
        let (destination, state) = resolve_destination(&plan.destination, policy, &mut claimed)?;
        resolved.push(Some((destination, state)));
    }
    let mut renamed = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;
    // The first pass lifts every file out of the way.
    let mut staged: Vec<Option<PathBuf>> = Vec::with_capacity(plans.len());
    for (index, plan) in plans.iter_mut().enumerate() {
        if resolved[index].is_none() {
            staged.push(None);
            continue;
        }
        let extension = plan
            .source
            .extension()
            .map(|extension| extension.to_string_lossy().to_owned())
            .unwrap_or_default();
        let temporary = plan
            .source
            .with_extension(format!("{extension}.library-naming-tmp"));
        match fs::rename(&plan.source, &temporary) {
            Ok(()) => staged.push(Some(temporary)),
            Err(e) => {
                failed += 1;
                plan.state = "failed";
                plan.note = format!("Cannot lift {}: {e}", plan.source.display());
                staged.push(None);
            }
        }
    }
    // The second pass gives every file the name the plan states.
    for (index, plan) in plans.iter_mut().enumerate() {
        let Some(temporary) = staged[index].clone() else {
            continue;
        };
        let Some((destination, state)) = resolved[index].clone() else {
            let _ = fs::rename(&temporary, &plan.source);
            continue;
        };
        if state == "skip" {
            let _ = fs::rename(&temporary, &plan.source);
            skipped += 1;
            plan.state = "skipped";
            plan.note = "The name was already taken".to_owned();
            continue;
        }
        if let Some(parent) = destination.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                let _ = fs::rename(&temporary, &plan.source);
                failed += 1;
                plan.state = "failed";
                plan.note = format!("Cannot create {}: {e}", parent.display());
                continue;
            }
        }
        match fs::rename(&temporary, &destination) {
            Ok(()) => {
                renamed += 1;
                plan.destination = destination;
                if state == "rename" {
                    plan.state = "renamed";
                    plan.note = "The name was taken, so a numbered name was used".to_owned();
                }
            }
            Err(e) => {
                let _ = fs::rename(&temporary, &plan.source);
                failed += 1;
                plan.state = "failed";
                plan.note = format!("Cannot move to {}: {e}", destination.display());
            }
        }
    }
    Ok((renamed, skipped, failed))
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

/// The saved presets.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct State {
    /// The saved presets, by name.
    presets: BTreeMap<String, Config>,
}

/// Read the saved presets.
fn read_state(dir: &Path) -> R<State> {
    let file = dir.join(STATE_FILE);
    let Ok(bytes) = fs::read(&file) else {
        return Ok(State::default());
    };
    if bytes.is_empty() {
        return Ok(State::default());
    }
    serde_json::from_slice(&bytes).map_err(|e| format!("Cannot read {}: {e}", file.display()))
}

/// Write the saved presets.
fn write_state(dir: &Path, state: &State) -> R<()> {
    fs::create_dir_all(dir).map_err(|e| format!("Cannot create {}: {e}", dir.display()))?;
    let file = dir.join(STATE_FILE);
    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|e| format!("Cannot write {}: {e}", file.display()))?;
    fs::write(&file, bytes).map_err(|e| format!("Cannot write {}: {e}", file.display()))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Refuse a saved rule set the module cannot carry out.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    Config::from_value(&Value::Object(values.clone()))?;
    Ok(())
}

/// Refuse a request that names a field the action does not read.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    let action = action_of(fields)?;
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "The naming action {action} does not read the field {key:?}"
            ));
        }
    }
    Ok(())
}

/// The action a request names.
fn action_of(fields: &Map<String, Value>) -> R<String> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("list")
        .to_ascii_lowercase();
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!("The action must be one of {}", ACTIONS.join(", ")));
    }
    Ok(action)
}

/// The fields the actions that read nothing else read.
const LIST_FIELDS: &[&str] = &["action"];

/// The fields the actions that work on a library read.
const WORK_FIELDS: &[&str] = &[
    "action",
    "root",
    "rules",
    "folders",
    "collision",
    "case",
    "separator",
    "recursive",
    "workers",
    "template",
    "folder_template",
];

/// The fields the actions that name a preset read.
const PRESET_FIELDS: &[&str] = &[
    "action",
    "root",
    "rules",
    "folders",
    "collision",
    "case",
    "separator",
    "recursive",
    "workers",
    "template",
    "folder_template",
    "preset",
];

/// The fields each action reads.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "list" | "presets" | "reset" => Ok(LIST_FIELDS),
        "configure" | "preview" | "apply" => Ok(WORK_FIELDS),
        "save_preset" | "load_preset" | "delete_preset" => Ok(PRESET_FIELDS),
        _ => Err(format!("The action must be one of {}", ACTIONS.join(", "))),
    }
}

/// The catalog the interface shows.
fn rules_value() -> Value {
    Value::Array(
        CATALOG
            .iter()
            .map(|rule| {
                json!({
                    "id": rule.id,
                    "name": rule.name,
                    "description": rule.description,
                    "scope": rule.scope.as_str(),
                    "template": rule.file_template,
                    "folder_template": rule.folder_template,
                })
            })
            .collect(),
    )
}

/// The saved presets the interface shows.
fn presets_value(state: &State) -> Value {
    Value::Array(
        state
            .presets
            .iter()
            .map(|(name, config)| {
                json!({
                    "name": name,
                    "rules": config.rules,
                    "folders": config.folders,
                    "collision": config.collision,
                    "case": config.case,
                    "separator": config.separator,
                    "recursive": config.recursive,
                    "workers": config.workers,
                })
            })
            .collect(),
    )
}

/// The rule set in force, as the interface shows it.
fn config_value(config: &Config) -> Value {
    json!({
        "rules": config.rules,
        "folders": config.folders,
        "collision": config.collision,
        "case": config.case,
        "separator": config.separator,
        "recursive": config.recursive,
        "workers": config.workers,
        "template": config.template,
        "folder_template": config.folder_template,
    })
}

/// The library folder a request names.
fn library_root(request: &Value) -> R<PathBuf> {
    let requested = request["root"]
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("Choose a library folder")?;
    let root =
        fs::canonicalize(requested).map_err(|e| format!("Library folder {requested}: {e}"))?;
    if !root.is_dir() {
        return Err(format!("Expected a library folder at {requested}"));
    }
    Ok(root)
}

/// The rule set a request asks for. The request carries the saved defaults
/// and the values the caller named, so the request is the rule set.
fn effective_config(request: &Value) -> R<Config> {
    let mut object = Map::new();
    for key in SAVED_DEFAULT_FIELDS {
        if let Some(value) = request.get(*key) {
            object.insert((*key).to_owned(), value.clone());
        }
    }
    Config::from_value(&Value::Object(object))
}

/// Save a rule set as the standing setting of the operation.
fn save_config(config: &Config) -> R<()> {
    let mut settings = crate::engine_cli::runtime_settings()?;
    let document =
        serde_json::to_string(config).map_err(|e| format!("Cannot write the naming rules: {e}"))?;
    settings
        .set_user(NAME, crate::settings_registry::SettingValue::Text(document))
        .map_err(|e| e.to_string())?;
    crate::engine_cli::save_runtime_settings(&settings)
}

/// The name of a preset a request names.
fn preset_name(request: &Value) -> R<String> {
    let name = request["preset"]
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("Name the preset")?;
    if name.contains(['/', '\\']) {
        return Err("The preset name may not carry a path separator".into());
    }
    Ok(name.to_owned())
}

/// The plans the interface shows.
fn plans_value(plans: &[Plan]) -> Value {
    Value::Array(
        plans
            .iter()
            .map(|plan| {
                let mut value = json!({
                    "source": plan.source.display().to_string(),
                    "destination": plan.destination.display().to_string(),
                    "rule": plan.rule,
                    "kind": plan.kind,
                    "state": plan.state,
                    "tags": plan.tags,
                });
                if !plan.note.is_empty() {
                    value["note"] = json!(plan.note);
                }
                value
            })
            .collect(),
    )
}

/// The operation every surface answers to.
pub fn operation(request: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let action = action_of(
        request
            .as_object()
            .map(|object| object)
            .unwrap_or(&Map::new()),
    )?;
    let config = crate::engine_cli::library_catalog_config();
    let dir = config.catalog_dir.clone();
    let state = read_state(&dir)?;

    match action.as_str() {
        "list" => Ok(json!({
            "action": action,
            "rules": rules_value(),
            "count": CATALOG.len(),
            "presets": presets_value(&state),
        })),
        "presets" => Ok(json!({
            "action": action,
            "presets": presets_value(&state),
            "count": state.presets.len(),
        })),
        "configure" => {
            let asked = effective_config(request)?;
            save_config(&asked)?;
            Ok(json!({
                "action": action,
                "config": config_value(&asked),
                "presets": presets_value(&state),
            }))
        }
        "reset" => {
            let default = Config::default();
            save_config(&default)?;
            Ok(json!({
                "action": action,
                "config": config_value(&default),
                "presets": presets_value(&state),
            }))
        }
        "save_preset" => {
            let name = preset_name(request)?;
            let asked = effective_config(request)?;
            let mut saved = state;
            saved.presets.insert(name.clone(), asked.clone());
            write_state(&dir, &saved)?;
            Ok(json!({
                "action": action,
                "preset": name,
                "config": config_value(&asked),
                "presets": presets_value(&saved),
            }))
        }
        "load_preset" => {
            let name = preset_name(request)?;
            let preset = state
                .presets
                .get(&name)
                .cloned()
                .ok_or_else(|| format!("There is no saved preset named {name:?}"))?;
            save_config(&preset)?;
            Ok(json!({
                "action": action,
                "preset": name,
                "config": config_value(&preset),
                "presets": presets_value(&state),
            }))
        }
        "delete_preset" => {
            let name = preset_name(request)?;
            let mut saved = state;
            if saved.presets.remove(&name).is_none() {
                return Err(format!("There is no saved preset named {name:?}"));
            }
            write_state(&dir, &saved)?;
            Ok(json!({
                "action": action,
                "preset": name,
                "presets": presets_value(&saved),
            }))
        }
        "preview" | "apply" => {
            let root = library_root(request)?;
            let asked = effective_config(request)?;
            if asked.rules.is_empty() {
                return Err("Choose at least one naming rule".into());
            }
            let paths = scan(&root, asked.recursive, cancel)?;
            let items = tag_items(&paths, worker_count(asked.workers));
            let mut plans = plan(&root, &items, &asked, cancel)?;
            let mut renamed = 0usize;
            let mut skipped = 0usize;
            let mut failed = 0usize;
            if action == "apply" {
                let (moved, left, errors) = carry_out(&mut plans, &asked.collision)?;
                renamed = moved;
                skipped = left;
                failed = errors;
            } else {
                for plan in &plans {
                    match plan.state {
                        "renamed" => renamed += 1,
                        "unmatched" => skipped += 1,
                        _ => {}
                    }
                }
            }
            Ok(json!({
                "action": action,
                "root": root.display().to_string(),
                "files": items.len(),
                "renamed": renamed,
                "skipped": skipped,
                "failed": failed,
                "workers_used": worker_count(asked.workers),
                "config": config_value(&asked),
                "plans": plans_value(&plans),
            }))
        }
        _ => Err(format!("The action {action:?} is not known")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(pairs: &[(&'static str, &str)]) -> BTreeMap<&'static str, String> {
        pairs
            .iter()
            .map(|(key, value)| (*key, (*value).to_owned()))
            .collect()
    }

    #[test]
    fn the_catalog_holds_more_than_twenty_five_rules() {
        assert!(
            CATALOG.len() >= 25,
            "the catalog holds {} rules",
            CATALOG.len()
        );
        let mut ids: Vec<&str> = CATALOG.iter().map(|rule| rule.id).collect();
        ids.sort_unstable();
        let count = ids.len();
        ids.dedup();
        assert_eq!(count, ids.len(), "two rules share a name");
    }

    #[test]
    fn every_rule_renders_a_name_for_the_media_it_covers() {
        let cases = [
            (MediaKind::Movie, "{title} ({year})", "Alien (1979)"),
            (MediaKind::Movie, "{title} - {year}", "Alien - 1979"),
            (
                MediaKind::Series,
                "{showtitle} - S{season:02}E{episode:02}",
                "Show - S01E02",
            ),
            (
                MediaKind::Music,
                "{artist} - {track:02} {title}",
                "Artist - 03 Song",
            ),
        ];
        for (kind, template, expected) in cases {
            let mut tags = MediaTags::default();
            tags.kind = kind;
            tags.title = Some(match kind {
                MediaKind::Movie => "Alien".into(),
                MediaKind::Series => "Show".into(),
                MediaKind::Music => "Song".into(),
            });
            tags.year = Some(1979);
            tags.season = Some(1);
            tags.episode = Some(2);
            tags.artist = Some("Artist".into());
            tags.track = Some(3);
            let mut values = tag_values(&tags);
            apply_case(&mut values, "as_is");
            assert_eq!(render(template, &values, " - ").unwrap(), expected);
        }
    }

    #[test]
    fn an_absent_tag_drops_its_group_and_its_glue() {
        let tags = MediaTags {
            kind: MediaKind::Movie,
            title: Some("Alien".into()),
            ..MediaTags::default()
        };
        let mut values = tag_values(&tags);
        apply_case(&mut values, "as_is");
        assert_eq!(render("{title} ({year})", &values, " - ").unwrap(), "Alien");
        assert_eq!(render("{title} - {year}", &values, " - ").unwrap(), "Alien");
        assert_eq!(render("{year} - {title}", &values, " - ").unwrap(), "Alien");
        assert_eq!(
            render("{title} [{year}] [{resolution_p}]", &values, " - ").unwrap(),
            "Alien"
        );
    }

    #[test]
    fn a_name_that_ends_in_a_full_stop_keeps_it() {
        let tags = MediaTags {
            kind: MediaKind::Movie,
            title: Some("S.W.A.T.".into()),
            ..MediaTags::default()
        };
        let mut values = tag_values(&tags);
        apply_case(&mut values, "as_is");
        assert_eq!(render("{title}", &values, " - ").unwrap(), "S.W.A.T.");
    }

    #[test]
    fn the_separator_takes_the_place_of_the_dash() {
        let tags = MediaTags {
            kind: MediaKind::Movie,
            title: Some("Alien".into()),
            year: Some(1979),
            ..MediaTags::default()
        };
        let mut values = tag_values(&tags);
        apply_case(&mut values, "as_is");
        assert_eq!(
            render("{title} - {year}", &values, ".").unwrap(),
            "Alien.1979"
        );
    }

    #[test]
    fn the_case_reaches_the_words_the_name_states() {
        let tags = MediaTags {
            kind: MediaKind::Movie,
            title: Some("the matrix".into()),
            year: Some(1999),
            ..MediaTags::default()
        };
        let mut values = tag_values(&tags);
        apply_case(&mut values, "title");
        assert_eq!(
            render("{title} ({year})", &values, " - ").unwrap(),
            "The Matrix (1999)"
        );
        let mut values = tag_values(&tags);
        apply_case(&mut values, "upper");
        assert_eq!(render("{title}", &values, " - ").unwrap(), "THE MATRIX");
        let mut values = tag_values(&tags);
        apply_case(&mut values, "lower");
        assert_eq!(render("{title}", &values, " - ").unwrap(), "the matrix");
    }

    #[test]
    fn a_template_that_names_an_unknown_tag_is_refused() {
        let values = values(&[("title", "Alien")]);
        assert!(render("{studio}", &values, " - ").is_err());
        assert!(check_template("{studio}", false).is_err());
        assert!(check_template("a/b", false).is_err());
        assert!(check_template("a/b", true).is_ok());
    }

    #[test]
    fn a_rule_set_that_names_a_rule_that_does_not_exist_is_refused() {
        let mut config = Config::default();
        config.rules = vec!["no_such_rule".into()];
        assert!(config.check().is_err());
        config.rules = vec!["movie_title_year".into()];
        assert!(config.check().is_ok());
    }

    #[test]
    fn the_folders_and_the_collisions_are_the_documented_ones() {
        assert_eq!(FOLDERS, ["keep", "rule"]);
        assert_eq!(COLLISIONS, ["rename", "skip", "fail"]);
        assert!(!COLLISIONS.contains(&"overwrite"));
    }

    #[test]
    fn a_set_that_keeps_the_folders_leaves_a_file_in_its_own_folder() {
        let root = Path::new("/library");
        let mut tags = MediaTags::default();
        tags.kind = MediaKind::Movie;
        tags.title = Some("Alien".into());
        tags.year = Some(1979);
        let item = Item {
            path: Path::new("/library/Movies/Alien (1979).mkv").to_path_buf(),
            tags,
        };
        let mut config = Config::default();
        config.rules = vec!["movie_title_year".into()];
        let plans = plan(root, &[item], &config, None).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(
            plans[0].destination,
            Path::new("/library/Movies/Alien (1979).mkv")
        );
        assert_eq!(plans[0].state, "unchanged");
    }

    #[test]
    fn a_set_that_states_its_own_folders_moves_a_file_into_them() {
        let root = Path::new("/library");
        let mut tags = MediaTags::default();
        tags.kind = MediaKind::Movie;
        tags.title = Some("Alien".into());
        tags.year = Some(1979);
        let item = Item {
            path: Path::new("/library/Movies/Alien (1979).mkv").to_path_buf(),
            tags,
        };
        let mut config = Config::default();
        config.rules = vec!["movie_title_year".into()];
        config.folders = "rule".into();
        let plans = plan(root, &[item], &config, None).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(
            plans[0].destination,
            Path::new("/library/Alien (1979)/Alien (1979).mkv")
        );
    }

    #[test]
    fn preset_names_have_no_arbitrary_length_cap() {
        let long_name = "archival-movie-and-series-naming-preset-with-descriptive-label-exceeding-sixty-four-characters-for-full-library-organization";
        assert!(long_name.len() > 64);
        assert_eq!(
            preset_name(&json!({ "preset": long_name })).unwrap(),
            long_name
        );
        let longer_name = "a".repeat(512);
        assert_eq!(
            preset_name(&json!({ "preset": longer_name })).unwrap(),
            longer_name
        );
        assert!(preset_name(&json!({ "preset": "   " })).is_err());
        assert!(preset_name(&json!({ "preset": "movies/archive" })).is_err());
        assert!(preset_name(&json!({ "preset": r"movies\archive" })).is_err());
    }
}
