//! Additional naming fields that are specific to library organization.
use super::{audio, BTreeMap, MediaKind, MediaTags, Path, Value, R};
use crate::media_organizer::auto_tag_stem;

pub(super) type Fields = BTreeMap<&'static str, Value>;

pub(super) fn read(root: &Path, path: &Path) -> R<(MediaTags, Fields)> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("Cannot represent {} as text", path.display()))?;
    let mut tags = auto_tag_stem(stem);
    let mut fields = Fields::new();
    if let Some(track) = audio::overlay(path, &mut tags)? {
        if let Some(artist) = track.album_artist {
            fields.insert("album_artist", artist.into());
        }
        if let Some(disc) = track.disc_number {
            fields.insert("disc", disc.into());
        }
        if let Some(genre) = track.genre {
            fields.insert("genre", genre.into());
        }
    } else if tags.kind != MediaKind::Music || episode(stem).is_some() {
        video(root, path, stem, &mut tags, &mut fields);
    }
    Ok((tags, fields))
}

// Preserve the identifier as text, including leading zeroes. Accept both
// [providerid-value] and {provider-value}, with nearest scope taking priority.
fn providers(name: &str, scope: &'static str, fields: &mut Fields) -> String {
    let mut clean = String::new();
    let mut ids = Vec::new();
    let mut rest = name;
    while let Some(start) = rest.find(['[', '{']) {
        let close = if rest[start..].starts_with('[') {
            ']'
        } else {
            '}'
        };
        let Some(end) = rest[start..].find(close).map(|i| start + i) else {
            break;
        };
        let body = &rest[start + 1..end];
        let pair = body.split_once(['-', '=', ':']).filter(|(source, value)| {
            let source = source.to_ascii_lowercase();
            (source.ends_with("id")
                || matches!(
                    source.as_str(),
                    "imdb" | "tmdb" | "tvdb" | "tvmaze" | "anidb"
                ))
                && source.chars().all(|c| c.is_ascii_alphanumeric())
                && !value.is_empty()
                && value
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        });
        if let Some((source, value)) = pair {
            clean.push_str(&rest[..start]);
            let source = source.to_ascii_lowercase();
            fields
                .entry("provider")
                .or_insert_with(|| source.clone().into());
            fields.entry("provider_id").or_insert_with(|| value.into());
            let key = match source.strip_suffix("id").unwrap_or(&source) {
                "imdb" => Some("imdbid"),
                "tmdb" => Some("tmdbid"),
                "tvdb" => Some("tvdbid"),
                _ => None,
            };
            if let Some(key) = key {
                fields.entry(key).or_insert_with(|| value.into());
            }
            ids.push(&rest[start..=end]);
        } else {
            clean.push_str(&rest[..=end]);
        }
        rest = &rest[end + 1..];
    }
    clean.push_str(rest);
    if !ids.is_empty() {
        let list = ids.join(" ");
        fields
            .entry("provider_ids")
            .or_insert_with(|| list.clone().into());
        fields.entry(scope).or_insert_with(|| list.into());
    }
    clean
}

fn digits(text: &str) -> Option<(u32, &str)> {
    let count = text.bytes().take_while(u8::is_ascii_digit).count();
    Some((text[..count].parse().ok()?, &text[count..]))
}

fn season_episode(text: &str) -> Option<(u32, u32, &str)> {
    let (season, rest) = digits(text.strip_prefix('s').unwrap_or(text))?;
    let next = if text.starts_with('s') {
        rest.trim_start_matches(['.', '_', ' ', '-'])
            .strip_prefix('x')
            .unwrap_or(rest.trim_start_matches(['.', '_', ' ', '-']))
            .strip_prefix('e')?
    } else {
        rest.strip_prefix('x')?
    };
    let (first, rest) = digits(next)?;
    // Frame geometry is a picture attribute, not an episode.
    if !text.starts_with('s')
        && (text.starts_with("1920x1080")
            || text.starts_with("3840x2160")
            || text.starts_with("1280x720")
            || text.starts_with("7680x4320"))
    {
        return None;
    }
    Some((season, first, rest))
}

// The catalog uses two-place minimum padding, matching S01E02 in the
// episode naming reference. Longer numbers are never truncated.
fn numbered(text: &str) -> Option<(u32, u32, &str, String, Option<u32>)> {
    let (season, first, mut rest) = if let Some(after) = text.strip_prefix("ep") {
        let (first, rest) = digits(after.trim_start_matches(['.', '_', ' ']))?;
        // Episode naming reference, Multi-Episode Files: ep01-ep04 is Season 1.
        (1, first, rest)
    } else {
        season_episode(text)?
    };
    let mut label = format!("S{season:02}E{first:02}");
    let mut current = season;
    let mut last = None;
    loop {
        let suffix = rest.trim_start_matches([' ', '_', '.']);
        let range = suffix.starts_with('-');
        let marker = suffix.strip_prefix('-').unwrap_or(suffix).trim_start();
        let (next_season, next, tail) = if let Some(full) = season_episode(marker) {
            full
        } else {
            let number = marker
                .strip_prefix("ep")
                .or_else(|| marker.strip_prefix(['e', 'x']))
                .or_else(|| range.then_some(marker));
            let Some((n, tail)) = number.and_then(digits) else {
                break;
            };
            if tail.starts_with(|c: char| c.is_ascii_alphabetic() && !matches!(c, 'e' | 's' | 'x'))
            {
                break;
            }
            (current, n, tail)
        };
        if range {
            label.push('-');
        }
        if current != next_season {
            label.push_str(&format!("S{next_season:02}"));
            current = next_season;
        }
        label.push_str(&format!("E{next:02}"));
        last = Some(next);
        rest = tail;
    }
    if rest.starts_with(|c: char| c.is_alphanumeric()) {
        return None;
    }
    Some((season, first, rest, label, last))
}

// RFC 3339 §§5.6–5.7 and Appendix C: four-digit year, two-digit month
// and day, Gregorian month lengths and divisible-by-4/100/400 leap years.
// Also accept the episode guide's dotted day-first order.
fn date(text: &str) -> Option<(u32, String)> {
    let (a, rest) = text.split_once(['.', '-'])?;
    let (b, rest) = rest.split_once(['.', '-'])?;
    let c = rest.split(|ch: char| !ch.is_ascii_digit()).next()?;
    let (y, m, d) = match (a.len(), b.len(), c.len()) {
        (4, 2, 2) => (a, b, c),
        (2, 2, 4) => (c, b, a),
        _ => return None,
    };
    if ![y, m, d]
        .iter()
        .all(|part| part.bytes().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    let year: u32 = y.parse().ok()?;
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = match m {
        "02" if leap => 29,
        "02" => 28,
        "04" | "06" | "09" | "11" => 30,
        "01" | "03" | "05" | "07" | "08" | "10" | "12" => 31,
        _ => return None,
    };
    if !(1..=days).contains(&d.parse::<u32>().ok()?) {
        return None;
    }
    Some((year, format!("{y}-{m}-{d}")))
}

fn starts(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.char_indices().filter_map(move |(index, c)| {
        (c.is_ascii_alphanumeric() && !text[..index].ends_with(char::is_alphanumeric))
            .then_some((index, &text[index..]))
    })
}

fn episode(name: &str) -> Option<(usize, Option<u32>, Option<u32>, Fields)> {
    let lower = name.to_ascii_lowercase();
    for (index, text) in starts(&lower) {
        let mut fields = Fields::new();
        let (season, first, mut label) = if let Some((s, e, _, label, last)) = numbered(text) {
            if let Some(last) = last {
                fields.insert("episode_end", last.into());
            }
            (Some(s), Some(e), label)
        } else if let Some((year, date)) = date(text) {
            fields.insert("date", date.clone().into());
            fields.insert("year", year.into());
            (None, None, date)
        } else {
            continue;
        };
        for (_, suffix) in starts(text) {
            if let Some(part) = ["part", "pt", "cd", "disc", "disk", "dvd", "split"]
                .iter()
                .find_map(|p| suffix.strip_prefix(p))
                .and_then(|v| digits(v.trim_start_matches([' ', '.', '-', '_'])))
                .filter(|(_, tail)| !tail.starts_with(char::is_alphanumeric))
                .map(|(n, _)| n)
            {
                fields.insert("part", part.into());
                label.push_str(&format!(" Part {part}"));
                break;
            }
        }
        fields.insert("episode_label", label.into());
        return Some((index, season, first, fields));
    }
    None
}

fn video(root: &Path, path: &Path, stem: &str, tags: &mut MediaTags, fields: &mut Fields) {
    let file = providers(stem, "file_provider_ids", fields);
    if file != stem {
        *tags = auto_tag_stem(&file);
    }
    let parent = path.parent().filter(|dir| dir.starts_with(root));
    let folder_name = |dir: &Path| {
        dir.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    if let Some((index, season, first, mut extra)) = episode(&file) {
        if let Some(ids) = fields.get("file_provider_ids") {
            fields.insert("episode_provider_ids", ids.clone());
        }
        let show = parent.and_then(|folder| {
            let name = folder_name(folder);
            if name.to_ascii_lowercase().starts_with("season ") {
                providers(&name, "season_provider_ids", fields);
                folder.parent().filter(|dir| dir.starts_with(root))
            } else {
                Some(folder)
            }
        });
        let folder = show
            .map(|dir| auto_tag_stem(&providers(&folder_name(dir), "show_provider_ids", fields)))
            .unwrap_or_default();
        let prefix = auto_tag_stem(file[..index].trim_end_matches([' ', '.', '_', '-']));
        tags.kind = MediaKind::Series;
        tags.season = season;
        tags.episode = first;
        tags.title = prefix.title.or(folder.title);
        tags.year = prefix
            .year
            .or(folder.year)
            .or_else(|| extra.remove("year")?.as_u64()?.try_into().ok());
        extra.remove("year");
        fields.extend(extra);
    } else if tags.kind == MediaKind::Movie {
        if let Some(dir) = parent {
            providers(&folder_name(dir), "movie_provider_ids", fields);
        }
        if let Some(ids) = fields.get("file_provider_ids") {
            fields.insert("movie_provider_ids", ids.clone());
        }
    }
}
