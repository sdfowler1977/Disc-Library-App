//! Bonus extras export — the disc's bonus material, detected, reviewed, and
//! saved beside the movie it belongs to.
//!
//! A disc's bonus material — trailers, featurettes, behind-the-scenes
//! segments, deleted scenes, interviews, and the contents of whole bonus
//! discs — is detected during intake from the disc's own title structure and
//! DVD-Text names, classified into the extra kinds media libraries already
//! understand, and saved next to the movie under a configurable,
//! library-friendly name. The main feature's rip path is untouched: extras
//! are always an add-on to it, never a replacement.
//!
//! The handling policy is `disc.bonus_extras_policy`:
//! - `auto` — extras are saved automatically once the movie is saved, or
//!   straight away for a bonus disc.
//! - `review` — a bonus disc parks in the `Extras review` phase and a movie
//!   job offers its extras from the job card; nothing is saved without the
//!   owner's choice.
//! - `skip` — extras are ignored, exactly as before this feature existed.
//!
//! Naming is `disc.bonus_extras_name_template` (default `{movie} - {kind}`,
//! the standard media-library extra-suffix convention) and
//! `disc.bonus_extras_folder` (default empty — beside the movie; set it to
//! `Extras` for the folder convention). Duplicate extras inside one export
//! are recognised and skipped; a name that already exists on disk is never
//! overwritten unless the export was asked to replace.

use std::{
    fs,
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::{json, Value};

use crate::disc::{Io, R};
use crate::disc_optical::ifo;
use crate::delivery_profiles::PlaybackProfile;
use crate::unified_pipeline::Request;

/// The operation name, for the CLI flag and the bridge tool.
pub const OPERATION: &str = "bonus_extras";

/// The three ways a disc's extras can be handled.
pub const POLICY_CHOICES: [&str; 3] = ["auto", "review", "skip"];

/// The containers an extra can be delivered in.
pub const CONTAINER_CHOICES: [&str; 3] = ["auto", "mp4", "mkv"];

/// The default name template: the media-library extra-suffix convention.
pub const DEFAULT_NAME_TEMPLATE: &str = "{movie} - {kind}";

/// The extra kinds, as (stable id, media-library label) pairs. The order is
/// the classification order: the first matching kind wins, so the specific
/// kinds are listed before the generic ones.
pub const KINDS: [(&str, &str); 8] = [
    ("behind_the_scenes", "Behind the Scenes"),
    ("deleted_scenes", "Deleted Scenes"),
    ("interview", "Interview"),
    ("music_video", "Music Video"),
    ("scene_or_sample", "Scene or Sample"),
    ("trailer", "Trailer"),
    ("featurette", "Featurette"),
    ("bonus", "Bonus"),
];

/// The label a bonus volume carries, reused from the supplement detector.
fn bonus_volume(label: &str) -> bool {
    crate::playback::bonus_label(label)
}

/// One playable title of the disc, as classified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleInfo {
    /// The disc-wide title number.
    pub title: u16,
    /// The VTS (title set) number the title lives in.
    pub set: u8,
    /// The PGC (title program) number inside the VTS.
    pub pgc: usize,
    /// The DVD-Text name of the title, when the disc states one.
    pub label: String,
    /// The extra kind, when the title is an extra.
    pub kind: String,
    /// The title's runtime in seconds.
    pub secs: u64,
    /// Whether this title is a bonus extra.
    pub is_extra: bool,
}

/// One bonus extra, ready to be reviewed and exported.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Extra {
    /// The disc-wide title number.
    pub title: u16,
    /// The VTS (title set) number the title lives in.
    pub set: u8,
    /// The PGC (title program) number inside the VTS.
    pub pgc: usize,
    /// The DVD-Text name of the title, when the disc states one.
    pub label: String,
    /// The extra kind id.
    pub kind: String,
    /// The title's runtime in seconds.
    pub secs: u64,
    /// Where the extra came from: `bonus_disc` or `movie_disc`.
    pub source: String,
}

/// Everything the scanner found on one disc.
#[derive(Debug, Clone, Default)]
pub struct Scan {
    /// Whether the volume is a bonus (special-features) disc.
    pub bonus_disc: bool,
    /// The disc-wide title number of the main feature, when one is found.
    pub main_feature: Option<u16>,
    /// Every playable title, classified.
    pub titles: Vec<TitleInfo>,
    /// The titles that are bonus extras.
    pub extras: Vec<Extra>,
}

/// The words that mark a title as an extra, per kind. A vocabulary token
/// matches when its words appear as whole words of the title's name (or as a
/// consecutive phrase), so "BACKEND" is not an "interview".
const KIND_VOCABULARY: [(&str, &[&str]); 8] = [
    (
        "behind_the_scenes",
        &["behind the scenes", "bts", "backstage"],
    ),
    (
        "deleted_scenes",
        &["deleted scenes", "deleted scene", "scenes cut", "outtakes", "bloopers", "deleted"],
    ),
    (
        "interview",
        &["interviews", "interview", "conversation", "cast and crew", "talking"],
    ),
    (
        "music_video",
        &["music videos", "music video", "concert", "performances"],
    ),
    (
        "scene_or_sample",
        &["scenes or samples", "scene or sample", "opening scene", "samples"],
    ),
    (
        "trailer",
        &["trailers", "trailer", "teasers", "teaser", "previews", "preview", "promos", "promo"],
    ),
    (
        "featurette",
        &[
            "featurettes", "featurette", "making of", "making-of", "inside", "beyond",
            "documentary", "documentaries", "produced by", "production", "feature",
        ],
    ),
    ("bonus", &["bonus", "special features", "special feature", "extras", "extra"]),
];

/// The words a bonus volume's label ends with; they carry no movie name.
const BONUS_LABEL_TOKENS: [&str; 11] = [
    "bonus", "extras", "extra", "features", "feature", "special", "supplements",
    "material", "dvd", "disc", "and",
];

/// The kind a title name states, or `None` when the name states none.
///
/// The name is normalised to lowercase words and matched against the
/// vocabulary above; the first kind whose token appears as whole words (or as
/// a consecutive phrase) wins.
pub fn classify_name(name: &str) -> Option<String> {
    let words: Vec<String> = name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    if words.is_empty() {
        return None;
    }
    // "MAIN FEATURE" and "MAIN PICTURE" name the movie itself, never an extra.
    if words.first().is_some_and(|w| w == "main") {
        return None;
    }
    for (kind, tokens) in KIND_VOCABULARY {
        for token in tokens {
            let phrase: Vec<&str> = token.split_whitespace().collect();
            let found = if phrase.len() == 1 {
                words.iter().any(|w| w == phrase[0])
            } else {
                words
                    .windows(phrase.len())
                    .any(|window| window == phrase)
            };
            if found {
                return Some(kind.to_owned());
            }
        }
    }
    None
}

/// The media-library label of a kind id.
pub fn kind_label(kind: &str) -> &'static str {
    KINDS
        .iter()
        .find(|(id, _)| *id == kind)
        .map(|(_, label)| *label)
        .unwrap_or("Bonus")
}

/// The movie name a bonus volume's label stands for: the label with its
/// trailing bonus words removed. `SAMPLE_BONUS` stands for `SAMPLE`; a label
/// that is nothing but bonus words stands for itself.
pub fn movie_name_from_label(label: &str) -> String {
    let mut words: Vec<String> = label
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    while let Some(last) = words.last() {
        if BONUS_LABEL_TOKENS.contains(&last.as_str()) && words.len() > 1 {
            words.pop();
        } else {
            break;
        }
    }
    // A label made only of bonus tokens names no movie: the label itself
    // stands in for it, exactly as the disc stated it.
    if words.is_empty() || words.iter().all(|w| BONUS_LABEL_TOKENS.contains(&w.as_str())) {
        return label.trim().to_owned();
    }
    // Title-case the surviving words: disc labels are shouts, libraries are not.
    words
        .iter()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Scan one disc's structure for bonus extras.
///
/// `label` is the volume label when one is known (the drive's label, or the
/// `label` field of an operation request); it decides whether the volume is a
/// bonus disc. The main feature is never an extra: on a movie disc only
/// titles whose DVD-Text name states an extra kind are extras, while on a
/// bonus disc every playable title is an extra (classified by name when it
/// states a kind, `bonus` when it does not).
pub fn scan_disc(root: &Path, label: Option<&str>) -> R<Scan> {
    let (inventory, _unknown) = crate::playback::title_inventory(root)
        .map_err(|e| format!("The disc carries no readable DVD title structure: {e}"))?;
    if inventory.is_empty() {
        return Err("The disc carries no playable DVD titles".into());
    }
    let structure = ifo::read_dvd_structure(root).ok();
    let text_names = ifo::read_dvd_text_names(root).unwrap_or_default();
    let bonus_disc = label.is_some_and(bonus_volume);
    // The feature heuristics need a plausible movie; a disc too small for
    // them still has a longest title, and on a movie disc that is the movie.
    let main_feature = crate::playback::feature_title_number(root).or_else(|| {
        inventory
            .iter()
            .max_by_key(|t| t["expected_ms"].as_u64().unwrap_or(0))
            .and_then(|t| t["title"].as_u64())
            .map(|n| n as u16)
    });

    let mut scan = Scan {
        bonus_disc,
        main_feature,
        ..Default::default()
    };
    for (index, entry) in inventory.iter().enumerate() {
        let title = entry["title"].as_u64().unwrap_or(index as u64 + 1) as u16;
        let set = entry["set"].as_u64().unwrap_or(1) as u8;
        let secs = entry["expected_ms"].as_u64().unwrap_or(0) / 1000;
        let stated = structure.as_ref().and_then(|summary| {
            summary
                .titles
                .iter()
                .find(|t| t.title_number == title)
                .map(|t| (t.vts_number, usize::from(t.vts_title_number)))
        });
        let (set, pgc) = stated.unwrap_or((set, entry["pgc"].as_u64().unwrap_or(1) as usize));
        let name = text_names
            .titles
            .get(index)
            .and_then(|name| name.clone())
            .unwrap_or_default();
        let kind = if bonus_disc {
            // A bonus volume carries no movie: every title is an extra.
            Some(classify_name(&name).unwrap_or_else(|| "bonus".to_owned()))
        } else if title == main_feature.unwrap_or(u16::MAX) {
            None
        } else {
            classify_name(&name)
        };
        let is_extra = kind.is_some();
        let info = TitleInfo {
            title,
            set,
            pgc,
            label: name.clone(),
            kind: kind.clone().unwrap_or_default(),
            secs,
            is_extra,
        };
        if is_extra {
            scan.extras.push(Extra {
                title,
                set,
                pgc,
                label: name,
                kind: kind.unwrap_or_default(),
                secs,
                source: if bonus_disc { "bonus_disc" } else { "movie_disc" }.to_owned(),
            });
        }
        scan.titles.push(info);
    }
    Ok(scan)
}

/// Check a name template: it must name the movie, may only place the movie,
/// the extra kind, and the title number, and must stay strictly inside the
/// chosen output folder (no absolute paths, drive/UNC prefixes, `..`, or
/// unsafe path segments).
pub fn validate_name_template(template: &str) -> R<()> {
    if template.trim().is_empty() {
        return Err("The name template must not be empty".into());
    }
    if template.chars().any(|c| c == '\0' || c.is_control()) {
        return Err(format!(
            "The name template contains unsafe control characters: {template}"
        ));
    }
    if !template.contains("{movie}") {
        return Err(format!(
            "The name template must contain {{movie}}: {template}"
        ));
    }
    let mut rest = template.to_owned();
    for placeholder in ["{movie}", "{kind}", "{title}"] {
        rest = rest.replace(placeholder, "");
    }
    if let Some((start, _)) = rest.match_indices('{').next() {
        return Err(format!(
            "Unknown placeholder at byte {start} of the name template: {template}"
        ));
    }
    if let Some((start, _)) = rest.match_indices('}').next() {
        return Err(format!(
            "Unmatched '}}' at byte {start} of the name template: {template}"
        ));
    }
    validate_relative_segments(template, "name template")
}

/// Check an extras folder: a relative path of safe components, never a drive
/// root, an absolute path, or a `..` escape.
pub fn validate_folder(folder: &str) -> R<()> {
    if folder.is_empty() {
        return Ok(());
    }
    if folder.chars().any(|c| c == '\0' || c.is_control()) {
        return Err(format!(
            "Unsafe extras folder contains control characters: {folder}"
        ));
    }
    validate_relative_segments(folder, "extras folder")
}

fn validate_relative_segments(raw: &str, label: &str) -> R<()> {
    if raw.starts_with('/') || raw.starts_with('\\') || Path::new(raw).is_absolute() {
        return Err(format!(
            "The {label} must be relative to the chosen output folder: {raw}"
        ));
    }
    if raw.contains(':') {
        return Err(format!(
            "Unsafe {label} must stay inside the chosen output folder (drive or colon prefix not allowed): {raw}"
        ));
    }
    for component in Path::new(raw).components() {
        if !matches!(component, std::path::Component::Normal(_)) {
            return Err(format!(
                "Unsafe {label} must stay inside the chosen output folder: {raw}"
            ));
        }
    }
    for segment in raw.split(['/', '\\']) {
        let trimmed = segment.trim();
        if segment.is_empty()
            || trimmed.is_empty()
            || trimmed == "."
            || trimmed == ".."
            || trimmed.chars().all(|c| c == '.')
        {
            return Err(format!(
                "Unsafe {label} must stay inside the chosen output folder: {raw}"
            ));
        }
    }
    Ok(())
}

/// Strip the characters a file name cannot carry.
pub fn sanitize_component(component: &str) -> String {
    let cleaned: String = component
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => ' ',
            _ => c,
        })
        .collect();
    let cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        "Bonus".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Render one extra's relative subdirectories and file stem from the template,
/// validating that every path component stays strictly inside the output
/// folder.
fn render_target_path(
    template: &str,
    movie: &str,
    kind: &str,
    title: u16,
) -> R<(PathBuf, String)> {
    validate_name_template(template)?;
    let movie = sanitize_component(movie);
    let kind = sanitize_component(kind_label(kind));
    let title_str = title.to_string();
    let mut rendered_segments: Vec<String> = Vec::new();
    for raw_seg in template.split(['/', '\\']) {
        let replaced = raw_seg
            .replace("{movie}", &movie)
            .replace("{kind}", &kind)
            .replace("{title}", &title_str);
        let safe = sanitize_component(&replaced);
        if safe.is_empty()
            || safe == "."
            || safe == ".."
            || safe.contains(['/', '\\', ':', '\0'])
        {
            return Err(format!(
                "Rendered name template segment `{safe}` is not a safe path component"
            ));
        }
        rendered_segments.push(safe);
    }
    let file_stem = rendered_segments
        .pop()
        .ok_or_else(|| format!("The name template produced no file name: {template}"))?;
    let mut rel_dir = PathBuf::new();
    for seg in rendered_segments {
        rel_dir.push(seg);
    }
    Ok((rel_dir, file_stem))
}

/// Render one extra's file name from the template.
#[allow(dead_code)]
pub fn render_name(template: &str, movie: &str, kind: &str, title: u16) -> String {
    let movie = sanitize_component(movie);
    let kind = sanitize_component(kind_label(kind));
    let title_str = title.to_string();
    let parts: Vec<String> = template
        .split(['/', '\\'])
        .filter_map(|seg| {
            let trimmed = seg.trim();
            if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
                return None;
            }
            let replaced = seg
                .replace("{movie}", &movie)
                .replace("{kind}", &kind)
                .replace("{title}", &title_str);
            Some(sanitize_component(&replaced))
        })
        .collect();
    if parts.is_empty() {
        "Bonus".to_owned()
    } else {
        parts.join("/")
    }
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

fn ensure_not_symlink(path: &Path) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(format!(
                    "Refusing to publish through symlink inside output folder: {}",
                    path.display()
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.to_string()),
    }
}

/// Walk `rel` component by component beneath `output_dir`, refusing path
/// traversal, absolute components, symlinks/reparse points, or any directory
/// whose canonical location escapes `canonical_output`.
fn resolve_contained_dir(
    canonical_output: &Path,
    output_dir: &Path,
    rel: &Path,
    create: bool,
) -> R<PathBuf> {
    let canon_root = fs::canonicalize(output_dir).msg()?;
    if !canon_root.starts_with(canonical_output) {
        return Err(format!(
            "Target directory escapes the chosen output folder: {}",
            output_dir.display()
        ));
    }
    let mut current = output_dir.to_path_buf();
    let mut missing_ancestor = false;
    for component in rel.components() {
        let part = match component {
            std::path::Component::Normal(p) => p,
            _ => {
                return Err(format!(
                    "Output path escapes the chosen output folder: {}",
                    rel.display()
                ))
            }
        };
        let part_str = part.to_string_lossy();
        if part_str.is_empty()
            || part_str == "."
            || part_str == ".."
            || part_str.contains(['/', '\\', ':', '\0'])
        {
            return Err(format!(
                "Unsafe output directory component `{part_str}` in {}",
                rel.display()
            ));
        }
        current.push(part);
        if missing_ancestor {
            continue;
        }
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(format!(
                        "Refusing to write through symlink inside output folder: {}",
                        current.display()
                    ));
                }
                if !meta.is_dir() {
                    return Err(format!(
                        "Expected directory inside output folder, found file: {}",
                        current.display()
                    ));
                }
                let canon = fs::canonicalize(&current).msg()?;
                if !canon.starts_with(canonical_output) {
                    return Err(format!(
                        "Resolved output path escapes the chosen output folder: {}",
                        current.display()
                    ));
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                if create {
                    match fs::create_dir(&current) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                        Err(e) => return Err(e.to_string()),
                    }
                    let meta = fs::symlink_metadata(&current).msg()?;
                    if is_symlink_or_reparse(&meta) {
                        return Err(format!(
                            "Refusing to write through symlink inside output folder: {}",
                            current.display()
                        ));
                    }
                    if !meta.is_dir() {
                        return Err(format!(
                            "Expected directory inside output folder, found file: {}",
                            current.display()
                        ));
                    }
                    let canon = fs::canonicalize(&current).msg()?;
                    if !canon.starts_with(canonical_output) {
                        return Err(format!(
                            "Resolved output path escapes the chosen output folder: {}",
                            current.display()
                        ));
                    }
                } else {
                    missing_ancestor = true;
                }
            }
            Err(err) => return Err(err.to_string()),
        }
    }
    Ok(current)
}

static NEXT_OP_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_op_seq() -> u64 {
    NEXT_OP_SEQ.fetch_add(1, Ordering::Relaxed)
}

fn candidate_path(dir: &Path, base: &str, ext: &str, copy_number: u64) -> R<PathBuf> {
    if base.is_empty()
        || base == "."
        || base == ".."
        || base.contains(['/', '\\', ':', '\0'])
    {
        return Err(format!("Unsafe extra file name `{base}`"));
    }
    let mut base_components = Path::new(base).components();
    if !matches!(
        (base_components.next(), base_components.next()),
        (Some(std::path::Component::Normal(_)), None)
    ) {
        return Err(format!("Unsafe extra file name `{base}`"));
    }
    if ext.is_empty() || !ext.chars().all(|c| c.is_ascii_alphanumeric()) {
        return Err(format!("Unsafe extra file extension `{ext}`"));
    }
    let name = if copy_number <= 1 {
        format!("{base}.{ext}")
    } else {
        format!("{base} ({copy_number}).{ext}")
    };
    let path = dir.join(&name);
    if path.parent() != Some(dir) {
        return Err(format!(
            "Output file path `{}` escapes target directory `{}`",
            path.display(),
            dir.display()
        ));
    }
    Ok(path)
}

struct StagingGuard(PathBuf);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn create_unique_staging(target_dir: &Path, title: u16) -> R<(PathBuf, fs::File)> {
    let pid = std::process::id();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    for attempt in 0..1024u32 {
        let seq = next_op_seq();
        let candidate = target_dir.join(format!(
            ".extras-{title}-{pid}-{stamp}-{seq}-{attempt}.part"
        ));
        match fs::File::create_new(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.to_string()),
        }
    }
    Err(format!(
        "Could not allocate a unique staging file for title {title} in {}",
        target_dir.display()
    ))
}

fn publish_via_reservation(
    target_dir: &Path,
    staged: &Path,
    base: &str,
    ext: &str,
    start: u64,
) -> R<PathBuf> {
    let mut n = start;
    loop {
        let candidate = candidate_path(target_dir, base, ext, n)?;
        ensure_not_symlink(&candidate)?;
        match fs::File::create_new(&candidate) {
            Ok(reserved) => {
                drop(reserved);
                if let Err(err) = fs::rename(staged, &candidate) {
                    let _ = fs::remove_file(&candidate);
                    return Err(err.to_string());
                }
                return Ok(candidate);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                ensure_not_symlink(&candidate)?;
                n = n.checked_add(1).ok_or_else(|| {
                    format!(
                        "No unused copy number remains for `{base}.{ext}` in {}",
                        target_dir.display()
                    )
                })?;
            }
            Err(err) => return Err(err.to_string()),
        }
    }
}

fn publish_staged_file(
    canonical_output: &Path,
    output_dir: &Path,
    rel_dir: &Path,
    staged: &Path,
    base: &str,
    ext: &str,
    replace: bool,
) -> R<PathBuf> {
    let target_dir = resolve_contained_dir(canonical_output, output_dir, rel_dir, false)?;
    let canon_target = fs::canonicalize(&target_dir).msg()?;
    if !canon_target.starts_with(canonical_output) {
        return Err(format!(
            "Target directory escapes the chosen output folder: {}",
            target_dir.display()
        ));
    }
    let base = sanitize_component(base);
    if replace {
        let dest = candidate_path(&target_dir, &base, ext, 1)?;
        ensure_not_symlink(&dest)?;
        static REPLACE_LOCK: Mutex<()> = Mutex::new(());
        let _guard = REPLACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut last_err = None;
        for attempt in 0..8u32 {
            ensure_not_symlink(&dest)?;
            match fs::rename(staged, &dest) {
                Ok(()) => return Ok(dest),
                Err(err) if cfg!(windows) && attempt < 7 => {
                    last_err = Some(err);
                    std::thread::sleep(Duration::from_millis(10 * u64::from(attempt + 1)));
                }
                Err(err) => return Err(err.to_string()),
            }
        }
        return Err(last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| format!("Could not replace {}", dest.display())));
    }

    let mut n: u64 = 1;
    loop {
        let candidate = candidate_path(&target_dir, &base, ext, n)?;
        ensure_not_symlink(&candidate)?;
        match fs::hard_link(staged, &candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                ensure_not_symlink(&candidate)?;
                n = n.checked_add(1).ok_or_else(|| {
                    format!(
                        "No unused copy number remains for `{base}.{ext}` in {}",
                        target_dir.display()
                    )
                })?;
                continue;
            }
            Err(_) => {
                return publish_via_reservation(&target_dir, staged, &base, ext, n);
            }
        }
    }
}

/// The studio's configured extras handling policy, or `review` when unset or
/// when a stored value is no longer one of the supported choices.
pub fn configured_policy() -> String {
    let policy = read_setting("disc.bonus_extras_policy", "review");
    if POLICY_CHOICES.contains(&policy.as_str()) {
        policy
    } else {
        "review".to_owned()
    }
}

/// The studio's configured extras folder, or the empty (beside the movie).
pub fn configured_folder() -> String {
    read_setting("disc.bonus_extras_folder", "")
}

/// The studio's configured extras name template.
pub fn configured_name_template() -> String {
    read_setting("disc.bonus_extras_name_template", DEFAULT_NAME_TEMPLATE)
}

/// The studio's configured output container, used for the extras delivery.
pub fn configured_container() -> String {
    read_setting("disc.output_container", "auto")
}

fn read_setting(key: &str, fallback: &str) -> String {
    fs::read_to_string(crate::queue::home().join("studio.json"))
        .ok()
        .and_then(|raw| crate::settings_registry::SettingsRegistry::from_json(&raw).ok())
        .and_then(|registry| registry.get_text(key).ok())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| fallback.to_owned())
}

/// How the extras of one disc are exported.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// The movie the extras belong to; fills `{movie}`.
    pub movie: String,
    /// The subfolder under the output directory; empty puts them beside it.
    pub folder: String,
    /// The name template; see [`DEFAULT_NAME_TEMPLATE`].
    pub name_template: String,
    /// `mp4`, `mkv`, or `auto` (the configured output container).
    pub container: String,
    /// The delivered picture height; `0` keeps the source picture.
    pub height: u32,
    /// Replace an existing file of the same name instead of stepping aside.
    pub replace: bool,
    /// The title numbers to export; empty exports every planned extra.
    pub titles: Vec<u16>,
}

/// One saved extra.
#[derive(Debug, Clone)]
pub struct SavedExtra {
    /// The disc-wide title number the extra was exported from.
    pub title: u16,
    /// The extra kind id.
    pub kind: String,
    /// The delivered file.
    pub path: PathBuf,
    /// The delivered file's size in bytes.
    pub bytes: u64,
}

/// One extra that could not be exported; the others still are.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FailedExtra {
    /// The disc-wide title number.
    pub title: u16,
    /// The extra kind id.
    pub kind: String,
    /// Why the export failed.
    pub error: String,
}

/// Retain only the extras whose titles failed during an export attempt so the
/// user can retry just those titles.
pub fn retain_failed_extras(extras: &[Extra], failed: &[FailedExtra]) -> Vec<Extra> {
    let failed_titles: std::collections::HashSet<u16> =
        failed.iter().map(|f| f.title).collect();
    extras
        .iter()
        .filter(|e| failed_titles.contains(&e.title))
        .cloned()
        .collect()
}

/// Format per-title failure details into a compact single-line summary for UI
/// status notes and copied details.
pub fn format_failed_extras(failed: &[FailedExtra]) -> String {
    failed
        .iter()
        .map(|f| {
            format!(
                "Title {} ({}): {}",
                f.title,
                kind_label(&f.kind),
                f.error.replace(['\r', '\n'], " ")
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// What one export did.
#[derive(Debug, Clone, Default)]
pub struct ExportReport {
    /// The extras that were saved.
    pub saved: Vec<SavedExtra>,
    /// The extras that failed, with their reason.
    pub failed: Vec<FailedExtra>,
    /// How many duplicate extras were recognised and skipped.
    pub duplicates_skipped: u32,
}

/// The delivery profile an extra is encoded with for a target height.
fn profile_for_height(height: u32) -> PlaybackProfile {
    match height {
        0 => PlaybackProfile::ArchivalMaster,
        h if h >= 2160 => PlaybackProfile::HomeTheater4kHdr,
        h if h <= 720 => PlaybackProfile::Portable,
        _ => PlaybackProfile::LivingRoom1080p,
    }
}

/// Export the planned extras of one disc beside `output_dir`.
///
/// Every selected extra is read from the disc, encoded, and published under
/// its collision-safe name. One bad title fails only itself: it lands in
/// `failed` and the remaining extras still export. When two planned extras
/// are the same extra (the same kind, name, and runtime), the second is
/// recognised as a duplicate and skipped. When nothing at all could be
/// exported, the whole call fails.
pub fn export_disc(
    root: &Path,
    output_dir: &Path,
    scratch_root: &Path,
    scan: &Scan,
    options: &ExportOptions,
    mut on_progress: impl FnMut(f32, &str) -> R<()>,
) -> R<ExportReport> {
    validate_name_template(&options.name_template)?;
    validate_folder(&options.folder)?;
    let container = match options.container.as_str() {
        "mp4" | "mkv" => options.container.clone(),
        "auto" => configured_container(),
        other => {
            return Err(format!(
                "Unknown container `{other}`; expected auto, mp4 or mkv"
            ))
        }
    };
    let selected: Vec<&Extra> = if options.titles.is_empty() {
        scan.extras.iter().collect()
    } else {
        let unknown: Vec<u16> = options
            .titles
            .iter()
            .copied()
            .filter(|t| !scan.extras.iter().any(|e| e.title == *t))
            .collect();
        if !unknown.is_empty() {
            return Err(format!(
                "Titles {} are not bonus extras of this disc",
                unknown
                    .iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        scan.extras
            .iter()
            .filter(|e| options.titles.contains(&e.title))
            .collect()
    };
    if selected.is_empty() {
        return Err("No bonus extras are selected to export".into());
    }

    let (inventory, _unknown) = crate::playback::title_inventory(root)
        .map_err(|e| format!("The disc carries no readable DVD title structure: {e}"))?;
    fs::create_dir_all(output_dir).msg()?;
    let canonical_output = fs::canonicalize(output_dir).msg()?;
    let folder_rel = if options.folder.is_empty() {
        PathBuf::new()
    } else {
        PathBuf::from(&options.folder)
    };
    let ext = if container == "mkv" { "mkv" } else { "mp4" };

    // Pre-flight containment and symlink verification for the configured folder
    // and every planned extra destination before any media work or publication.
    resolve_contained_dir(&canonical_output, output_dir, &folder_rel, false)?;
    for extra in &selected {
        let (template_rel, file_stem) =
            render_target_path(&options.name_template, &options.movie, &extra.kind, extra.title)?;
        let full_rel = folder_rel.join(&template_rel);
        let publish_dir = resolve_contained_dir(&canonical_output, output_dir, &full_rel, false)?;
        if publish_dir.exists() {
            let dest = candidate_path(&publish_dir, &file_stem, ext, 1)?;
            ensure_not_symlink(&dest)?;
        }
    }

    let mut report = ExportReport::default();
    let mut seen: Vec<(String, String, u64)> = Vec::new();
    let total = selected.len();
    for (index, extra) in selected.iter().enumerate() {
        let stage = format!("Exporting extra {} of {total} (title {})", index + 1, extra.title);
        on_progress(index as f32 / total as f32, &stage)?;
        if seen.contains(&(extra.kind.clone(), extra.label.clone(), extra.secs)) {
            report.duplicates_skipped += 1;
            continue;
        }
        seen.push((extra.kind.clone(), extra.label.clone(), extra.secs));

        let result = export_one(
            root,
            &canonical_output,
            output_dir,
            &folder_rel,
            scratch_root,
            &inventory,
            extra,
            options,
            &container,
            &mut on_progress,
            index,
            total,
        );
        match result {
            Ok(saved) => report.saved.push(saved),
            Err(error) => report.failed.push(FailedExtra {
                title: extra.title,
                kind: extra.kind.clone(),
                error,
            }),
        }
    }
    if report.saved.is_empty() {
        if let Some(first_failure) = report.failed.first() {
            return Err(format!(
                "No bonus extra could be exported: {}",
                first_failure.error
            ));
        }
        return Err("No bonus extras were exported".into());
    }
    let _ = on_progress(1.0, "Bonus extras saved");
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn export_one(
    root: &Path,
    canonical_output: &Path,
    output_dir: &Path,
    folder_rel: &Path,
    scratch_root: &Path,
    inventory: &[Value],
    extra: &Extra,
    options: &ExportOptions,
    container: &str,
    on_progress: &mut impl FnMut(f32, &str) -> R<()>,
    index: usize,
    total: usize,
) -> R<SavedExtra> {
    let entry = inventory
        .iter()
        .find(|v| v["title"].as_u64() == Some(u64::from(extra.title)))
        .cloned()
        .ok_or_else(|| format!("Title {} is no longer on the disc", extra.title))?;
    let mut idx = entry;
    idx["set"] = json!(extra.set);
    idx["pgc"] = json!(extra.pgc);
    let chapters = idx["chapter_count"].as_u64().unwrap_or(1).max(1) as usize;

    let title_dir = scratch_root.join(format!("title-{}-{}", extra.title, next_op_seq()));
    fs::create_dir_all(&title_dir).msg()?;
    let result = (|| -> R<SavedExtra> {
        let base_fraction = index as f32 / total as f32;
        let span = 1.0 / total as f32;
        crate::playback::dvd_extract_segment(
            root,
            &title_dir,
            &idx,
            1,
            chapters as u64,
            None,
            None,
            |done, total_bytes| {
                let fraction = if total_bytes == 0 {
                    0.0
                } else {
                    done as f32 / total_bytes as f32
                };
                on_progress(
                    base_fraction + span * fraction * 0.5,
                    &format!("Reading extra title {} (title {})", extra.title, extra.title),
                )
            },
        )?;
        let mpg = title_dir.join("feature.mpg");
        if !mpg.is_file() {
            return Err(format!("Title {} produced no video", extra.title));
        }

        let (template_rel, file_stem) =
            render_target_path(&options.name_template, &options.movie, &extra.kind, extra.title)?;
        let full_rel = folder_rel.join(&template_rel);

        let mp4 = title_dir.join("extra.mp4");
        let profile = profile_for_height(options.height);
        let request = Request::new(&mpg, &mp4, profile);
        crate::unified_pipeline::run(&request, &mut |progress: &crate::unified_pipeline::Progress| {
            let fraction = if progress.total == 0 {
                0.0
            } else {
                progress.done as f32 / progress.total as f32
            };
            let _ = on_progress(
                base_fraction + span * (0.5 + fraction * 0.5),
                &format!("Encoding extra title {}", extra.title),
            );
        })?;

        let (delivered, ext) = if container == "mkv" {
            let mkv = title_dir.join("extra.mkv");
            remux_to_mkv(&mp4, &mkv, &options.movie)?;
            (mkv, "mkv")
        } else {
            (mp4, "mp4")
        };

        let publish_dir = resolve_contained_dir(canonical_output, output_dir, &full_rel, true)?;
        let (staged, mut staged_file) = create_unique_staging(&publish_dir, extra.title)?;
        let _staging_guard = StagingGuard(staged.clone());
        {
            let mut src = fs::File::open(&delivered).msg()?;
            io::copy(&mut src, &mut staged_file).msg()?;
            staged_file.sync_all().msg()?;
        }
        drop(staged_file);
        let dest = publish_staged_file(
            canonical_output,
            output_dir,
            &full_rel,
            &staged,
            &file_stem,
            ext,
            options.replace,
        )?;
        drop(_staging_guard);
        let bytes = fs::metadata(&dest).msg()?.len();
        let _ = on_progress(
            base_fraction + span,
            &format!("Saved {}", dest.display()),
        );
        Ok(SavedExtra {
            title: extra.title,
            kind: extra.kind.clone(),
            path: dest,
            bytes,
        })
    })();
    let _ = fs::remove_dir_all(&title_dir);
    result
}

/// Package a delivered MP4 as Matroska without re-encoding it.
fn remux_to_mkv(source: &Path, output: &Path, title: &str) -> R<()> {
    let mut progress = |_: f32| -> R<()> { Ok(()) };
    let mut request = crate::media_pipeline::EncodeRequest {
        source,
        output,
        height: 0,
        bitrate_kbps: 0,
        tags: crate::media_pipeline::MediaTags {
            title: title.to_owned(),
            ..Default::default()
        },
        chapters: Vec::new(),
        cleanup: Default::default(),
        deinterlace: None,
        resampler: crate::media_pipeline::scale::Resampler::Lanczos,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: None,
        picture_hook: None,
        progress: &mut progress,
    };
    crate::media_pipeline::remux(&mut request)?;
    Ok(())
}

fn path_field(x: &Value, name: &str, required: bool) -> R<Option<PathBuf>> {
    match x.get(name) {
        None | Some(Value::Null) => {
            if required {
                Err(format!("The `{name}` field is required"))
            } else {
                Ok(None)
            }
        }
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(PathBuf::from(value))),
        Some(Value::String(_)) => Err(format!("The `{name}` field must not be empty")),
        Some(other) => Err(format!("The `{name}` field must be a string path, got {other}")),
    }
}

fn text_field(x: &Value, name: &str) -> R<Option<String>> {
    match x.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(other) => Err(format!("The `{name}` field must be a string, got {other}")),
    }
}

fn bool_field(x: &Value, name: &str) -> R<Option<bool>> {
    match x.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(Value::String(value)) if value == "true" => Ok(Some(true)),
        Some(Value::String(value)) if value == "false" => Ok(Some(false)),
        Some(other) => Err(format!("The `{name}` field must be a boolean, got {other}")),
    }
}

fn uint_field(x: &Value, name: &str) -> R<Option<u64>> {
    match x.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(value)) => value.as_u64().map(Some).ok_or_else(|| {
            format!("The `{name}` field must be a positive whole number, got {value}")
        }),
        Some(other) => Err(format!("The `{name}` field must be a number, got {other}")),
    }
}

fn titles_field(x: &Value) -> R<Vec<u16>> {
    match x.get("titles") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(values)) => values
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u16::try_from(n).ok())
                    .filter(|n| (1..=99).contains(n))
                    .ok_or_else(|| format!("Each selected title must be 1..=99, got {v}"))
            })
            .collect(),
        Some(other) => Err(format!("The `titles` field must be an array of title numbers, got {other}")),
    }
}

fn scan_receipt(source: &Path, scan: &Scan) -> Value {
    json!({
        "action": "scan",
        "source": source.display().to_string(),
        "bonus_disc": scan.bonus_disc,
        "main_feature": scan.main_feature,
        "titles": scan.titles.iter().map(|t| json!({
            "title": t.title,
            "set": t.set,
            "pgc": t.pgc,
            "label": t.label,
            "kind": t.kind,
            "secs": t.secs,
            "is_extra": t.is_extra,
        })).collect::<Vec<_>>(),
        "extras": scan.extras.iter().map(|e| json!({
            "title": e.title,
            "set": e.set,
            "pgc": e.pgc,
            "label": e.label,
            "kind": e.kind,
            "secs": e.secs,
            "source": e.source,
        })).collect::<Vec<_>>(),
    })
}

/// The `bonus_extras` operation: scan a disc's bonus material, or export it.
///
/// ```json
/// {"action": "scan", "source": "/media/dvd", "label": "SAMPLE_BONUS"}
/// {"action": "export", "source": "/media/dvd", "output": "/library/movies",
///  "movie": "Sample", "titles": [2, 3], "folder": "Extras",
///  "name_template": "{movie} - {kind}", "container": "mp4", "height": 0,
///  "replace": false}
/// ```
pub fn operation(x: &Value) -> R<Value> {
    let action = match x.get("action") {
        None | Some(Value::Null) => "scan",
        Some(Value::String(value)) => value.as_str(),
        Some(other) => return Err(format!("The `action` field must be a string, got {other}")),
    };
    let source = path_field(x, "source", true)?.ok_or("The `source` field is required")?;
    let label = text_field(x, "label")?;
    match action {
        "scan" => {
            let scan = scan_disc(&source, label.as_deref())?;
            Ok(scan_receipt(&source, &scan))
        }
        "export" => {
            let output = path_field(x, "output", true)?.ok_or("The `output` field is required")?;
            let scan = scan_disc(&source, label.as_deref())?;
            let movie = text_field(x, "movie")?
                .map(|m| m.trim().to_owned())
                .filter(|m| !m.is_empty())
                .or_else(|| label.as_deref().map(movie_name_from_label))
                .unwrap_or_else(|| "Bonus".to_owned());
            let folder = text_field(x, "folder")?
                .unwrap_or_else(configured_folder);
            let name_template = text_field(x, "name_template")?
                .unwrap_or_else(configured_name_template);
            let container = text_field(x, "container")?
                .unwrap_or_else(|| "auto".to_owned());
            if !CONTAINER_CHOICES.contains(&container.as_str()) {
                return Err(format!(
                    "Unknown container `{container}`; expected auto, mp4 or mkv"
                ));
            }
            let height = match uint_field(x, "height")? {
                None => 0,
                Some(raw) => u32::try_from(raw).map_err(|_| {
                    format!(
                        "The `height` field must be between 0 and {}, got {raw}",
                        u32::MAX
                    )
                })?,
            };
            let replace = bool_field(x, "replace")?.unwrap_or(false);
            let titles = titles_field(x)?;
            let options = ExportOptions {
                movie,
                folder,
                name_template,
                container,
                height,
                replace,
                titles,
            };
            let scratch = std::env::temp_dir().join(format!(
                "bonus-extras-{}-{}",
                crate::queue::id(),
                next_op_seq()
            ));
            fs::create_dir_all(&scratch).msg()?;
            let result = export_disc(&source, &output, &scratch, &scan, &options, |_, _| Ok(()));
            let _ = fs::remove_dir_all(&scratch);
            let report = result?;
            Ok(json!({
                "action": "export",
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "movie": options.movie,
                "saved": report.saved.iter().map(|s| json!({
                    "title": s.title,
                    "kind": s.kind,
                    "path": s.path.display().to_string(),
                    "bytes": s.bytes,
                })).collect::<Vec<_>>(),
                "failed": report.failed.iter().map(|f| json!({
                    "title": f.title,
                    "kind": f.kind,
                    "error": f.error,
                })).collect::<Vec<_>>(),
                "duplicates_skipped": report.duplicates_skipped,
            }))
        }
        other => Err(format!(
            "Unknown action `{other}`; the bonus extras operation scans or exports"
        )),
    }
}


