//! Multi-disc TV series planning: the episode detector, the season ordering,
//! the intro and recap boundary hints, and the clean library naming plan.
//!
//! A series arrives as one or more discs, each carrying a product title
//! inventory. The planner clusters the titles of every disc into episodes by
//! runtime, orders the discs, assigns every episode its season and number,
//! reads the chapter clocks for intro, recap and credits boundary hints, and
//! names every episode for a NAS media library: a show folder, a season folder
//! per season, and one playback-ready file per episode in the shape a media
//! library scanner expects.
//!
//! Everything here is a pure function of its inputs. Titles are ordered by
//! their numbers, bands are chosen by count and by total runtime, and every
//! tie is broken by a fixed rule, so the same request plans to the same
//! library twice and shuffling the input changes nothing. Nothing here starts
//! a program, nothing here holds unsafe code, and no third-party runtime is
//! involved: the clustering is integer arithmetic over the title inventory and
//! the naming follows the filesystem rules the product already applies to disc
//! labels.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::disc::{clean, R};
use crate::library::episode_name;
use crate::series::label_info;
use serde_json::{json, Value as V};

/// The byte cap one path component may reach. A file system component holds
/// 255 bytes; a component that reaches further is truncated.
const COMPONENT_CAP: usize = 255;

/// The longest opening segment a boundary hint may describe. An opening runs
/// a few minutes at most; a longer constant first segment is the first act,
/// not the opening.
const OPENING_MAX_MS: u64 = 300_000;

/// The longest recap segment a boundary hint may describe. A recap is short;
/// a longer varying segment is content, not a recap.
const RECAP_MAX_MS: u64 = 180_000;

/// The shortest credits segment a boundary hint may describe.
const CREDITS_MIN_MS: u64 = 30_000;

/// The longest credits segment a boundary hint may describe.
const CREDITS_MAX_MS: u64 = 600_000;

/// The tolerance a compilation match allows, in percent of the summed
/// runtime, with a floor below which a short sum is still matched.
const COMPILATION_TOLERANCE_PCT: u64 = 2;
const COMPILATION_TOLERANCE_FLOOR_MS: u64 = 2_000;

/// The characters a path component may not carry. The set is the one the
/// product's disc label cleaner already applies.
const ILLEGAL: &str = "_<>:\"/\\|?*";

/// The words that mark a volume label as a special-features disc. A label is
/// read as a specials label when it carries one of them.
const SPECIAL_LABEL_WORDS: [&str; 12] = [
    "special", "behind", "making", "bonus", "extra", "featurette", "interview", "promo", "trailer",
    "outtake", "deleted", "music video",
];

/// The tuning knobs of the planner. The defaults carry a product season: an
/// episode floor of one minute, an episode band of one sixth around an anchor
/// title, and agreement tolerances that hold a constant segment across the
/// frame differences a disc authoring leaves behind.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The lowest runtime a title can carry and still be an episode candidate.
    pub min_title_ms: u64,
    /// The episode band around an anchor title runs from
    /// `anchor * band_low / band_high` to `anchor * band_high / band_low`.
    pub band_low: u64,
    pub band_high: u64,
    /// The agreement tolerance for constant segments, in milliseconds.
    pub tolerance_ms: u64,
    /// The agreement tolerance for constant segments, in percent of the
    /// larger of the two lengths.
    pub tolerance_pct: u64,
    /// The shortest segment a boundary hint may describe.
    pub segment_min_ms: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            min_title_ms: 60_000,
            band_low: 5,
            band_high: 6,
            tolerance_ms: 1_500,
            tolerance_pct: 2,
            segment_min_ms: 5_000,
        }
    }
}

/// One disc's worth of product data the planner consumes.
#[derive(Debug, Clone)]
pub struct DiscSource {
    /// The volume label of the disc. An empty label carries no season, no
    /// disc number and no specials marking.
    pub label: String,
    /// The disc number when the disc carries one. It leads the disc order.
    pub disc: Option<i32>,
    /// The first episode number on the disc when it is known. It orders the
    /// disc when no disc number leads and continues the season numbering.
    pub first: Option<i32>,
    /// The title inventory of the disc in product form: every entry carries a
    /// `title` number, an `expected_ms` runtime and, when the disc maps them,
    /// a `start_ms` list of chapter clocks.
    pub titles: Vec<V>,
}

/// A request to plan one series library.
#[derive(Debug, Clone)]
pub struct PlannerRequest {
    /// The name of the series. It anchors the show folder and every file name.
    pub show: String,
    /// The year of the series, when known. It joins the show folder.
    pub year: Option<u16>,
    /// The season the discs carry when their labels do not name one.
    pub season: Option<i32>,
    /// The library root the plan is written for. An empty destination plans
    /// relative paths.
    pub destination: String,
    /// The file extension planned episode files carry. An empty extension
    /// plans the product's own delivery container.
    pub extension: String,
    /// Episode titles keyed by episode number. A title that is given is
    /// appended to the episode file name.
    pub episode_titles: BTreeMap<i32, String>,
    /// The discs of the series, in the order they were read.
    pub discs: Vec<DiscSource>,
}

/// The role a title plays on its disc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleRole {
    /// The title sits inside the episode band and is planned as an episode.
    Episode,
    /// The title sums the other titles on the disc and plays them as one.
    Compilation,
    /// The title sits far below the episode band: a trailer or a promo.
    Promo,
    /// The title sits below the episode band: a featurette or an interview.
    Featurette,
    /// The title sits far above the episode band: a movie special or two
    /// episodes joined.
    Extended,
    /// The title sits below the episode floor and carries no episode at all.
    Short,
}

impl TitleRole {
    /// The stable identifier of the role, for persistence and interchange.
    pub fn id(self) -> &'static str {
        match self {
            Self::Episode => "episode",
            Self::Compilation => "compilation",
            Self::Promo => "promo",
            Self::Featurette => "featurette",
            Self::Extended => "extended",
            Self::Short => "short",
        }
    }
}

/// A title the planner set aside, with the reason it was set aside.
#[derive(Debug, Clone)]
pub struct ExcludedTitle {
    /// The title number on the disc.
    pub title: i32,
    /// The runtime the title carries.
    pub duration_ms: u64,
    /// The role the title was read as.
    pub role: TitleRole,
    /// The reason the title was set aside, with the measured numbers.
    pub reason: String,
}

impl ExcludedTitle {
    pub fn json(&self) -> V {
        json!({
            "title": self.title,
            "duration_ms": self.duration_ms,
            "role": self.role.id(),
            "reason": self.reason,
        })
    }
}

/// An episode candidate with the chapter data the boundary hints read.
#[derive(Debug, Clone)]
pub struct EpisodeSource {
    /// The title number on the disc.
    pub title: i32,
    /// The runtime the title carries.
    pub duration_ms: u64,
    /// The chapter clocks of the title, in milliseconds.
    pub starts_ms: Vec<u64>,
}

/// One disc after clustering: the episodes it carries and the titles it set
/// aside, each with its reason.
#[derive(Debug, Clone)]
pub struct DiscCluster {
    /// The volume label of the disc.
    pub label: String,
    /// The disc number when the disc carries one.
    pub disc: Option<i32>,
    /// The first episode number on the disc when it is known.
    pub first: Option<i32>,
    /// Whether the label marks the disc as a special-features disc.
    pub specials: bool,
    /// The episode candidates, in title order.
    pub episodes: Vec<EpisodeSource>,
    /// The titles set aside, in title order.
    pub excluded: Vec<ExcludedTitle>,
}

/// How the order of the discs was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderingEvidence {
    /// Every disc carries a disc number and the order follows them.
    DiscNumbers,
    /// No disc carries a number, every disc declares a first episode and the
    /// order follows those.
    EpisodeStarts,
    /// The order could not be established and follows the read order.
    ReadOrder,
}

impl OrderingEvidence {
    /// The stable identifier of the evidence, for persistence and
    /// interchange.
    pub fn id(self) -> &'static str {
        match self {
            Self::DiscNumbers => "disc-numbers",
            Self::EpisodeStarts => "episode-starts",
            Self::ReadOrder => "read-order",
        }
    }
}

/// One planned episode with its library placement.
#[derive(Debug, Clone)]
pub struct PlannedEpisode {
    /// The season the episode belongs to. Season zero carries the specials.
    pub season: i32,
    /// The episode number inside its season.
    pub episode: i32,
    /// The title number the episode was read from.
    pub title: i32,
    /// The disc number the episode was read from, when the disc carries one.
    pub disc: Option<i32>,
    /// The volume label of the disc the episode was read from.
    pub disc_label: String,
    /// The runtime the source title carries.
    pub duration_ms: u64,
    /// The chapter clocks of the source title, in milliseconds.
    pub start_ms: Vec<u64>,
    /// The season folder the episode is planned into.
    pub folder: String,
    /// The file name the episode is planned under.
    pub file: String,
    /// The full planned path of the episode.
    pub path: String,
}

impl PlannedEpisode {
    pub fn json(&self) -> V {
        json!({
            "season": self.season,
            "episode": self.episode,
            "title": self.title,
            "disc": self.disc,
            "disc_label": self.disc_label,
            "duration_ms": self.duration_ms,
            "start_ms": self.start_ms,
            "folder": self.folder,
            "file": self.file,
            "path": self.path,
        })
    }
}

/// One disc of the plan: its episodes, the titles it set aside and the
/// episodes it repeated.
#[derive(Debug, Clone)]
pub struct DiscPlan {
    /// The volume label of the disc.
    pub label: String,
    /// The disc number when the disc carries one.
    pub disc: Option<i32>,
    /// Whether the disc is planned as a special-features disc.
    pub specials: bool,
    /// The planned episodes, in episode order.
    pub episodes: Vec<PlannedEpisode>,
    /// The titles set aside, with their reasons.
    pub excluded: Vec<ExcludedTitle>,
    /// The episodes the disc repeats from an earlier disc, set aside.
    pub duplicates: Vec<ExcludedTitle>,
}

impl DiscPlan {
    pub fn json(&self) -> V {
        json!({
            "label": self.label,
            "disc": self.disc,
            "specials": self.specials,
            "episodes": self.episodes.iter().map(|ep| json!({
                "season": ep.season,
                "episode": ep.episode,
                "title": ep.title,
            })).collect::<Vec<_>>(),
            "excluded": self.excluded.iter().map(|x| x.json()).collect::<Vec<_>>(),
            "duplicates": self.duplicates.iter().map(|x| x.json()).collect::<Vec<_>>(),
        })
    }
}

/// The kind of boundary a hint describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HintKind {
    /// A constant opening segment at the head of the episodes.
    Opening,
    /// A varying short segment the episodes carry after the opening, or
    /// before it.
    Recap,
    /// A constant credits segment at the tail of the episodes.
    Credits,
}

impl HintKind {
    /// The stable identifier of the kind, for persistence and interchange.
    pub fn id(self) -> &'static str {
        match self {
            Self::Opening => "opening",
            Self::Recap => "recap",
            Self::Credits => "credits",
        }
    }
}

/// One boundary hint, read from the chapter clocks the episodes carry.
#[derive(Debug, Clone)]
pub struct Hint {
    /// The boundary the hint describes.
    pub kind: HintKind,
    /// The segment position the hint describes, counted over the segments
    /// the chapter clocks leave. The position of a credits hint is the last
    /// segment of the first episode listed.
    pub segment: usize,
    /// The representative length of the segment, the lower median of the
    /// agreeing episodes.
    pub length_ms: u64,
    /// The shortest length an agreeing episode carries.
    pub min_ms: u64,
    /// The longest length an agreeing episode carries.
    pub max_ms: u64,
    /// The title numbers of the episodes the hint was read from.
    pub episodes: Vec<i32>,
    /// How many episodes agree on the segment.
    pub agreement: usize,
}

impl Hint {
    pub fn json(&self) -> V {
        json!({
            "kind": self.kind.id(),
            "segment": self.segment,
            "length_ms": self.length_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "episodes": self.episodes,
            "agreement": self.agreement,
        })
    }
}

/// The validation receipt of a plan: whether every planned path passed the
/// filesystem rules, how many entries were checked, and the failures found.
#[derive(Debug, Clone)]
pub struct Validation {
    /// Whether every check passed.
    pub ok: bool,
    /// How many planned entries were checked.
    pub entries: usize,
    /// The failures found, empty when the plan passed.
    pub notes: Vec<String>,
}

impl Validation {
    pub fn json(&self) -> V {
        json!({
            "ok": self.ok,
            "entries": self.entries,
            "notes": self.notes,
        })
    }
}

/// The finished plan for one series: the library layout, the disc reports,
/// the boundary hints, the notes and the validation receipt.
#[derive(Debug, Clone)]
pub struct Plan {
    /// The cleaned name of the series.
    pub show: String,
    /// The show folder the plan is written into.
    pub show_folder: String,
    /// The library root the plan is written for.
    pub destination: String,
    /// The file extension planned episode files carry.
    pub extension: String,
    /// How the order of the discs was established.
    pub ordering: OrderingEvidence,
    /// The planned episodes, in season and episode order.
    pub episodes: Vec<PlannedEpisode>,
    /// The disc reports, in planned order.
    pub discs: Vec<DiscPlan>,
    /// The boundary hints read from the chapter clocks.
    pub hints: Vec<Hint>,
    /// The notes the plan carries: ordering gaps, repeats and caveats.
    pub notes: Vec<String>,
    /// The validation receipt of the plan.
    pub validation: Validation,
}

impl Plan {
    pub fn json(&self) -> V {
        json!({
            "show": self.show,
            "show_folder": self.show_folder,
            "destination": self.destination,
            "extension": self.extension,
            "ordering": self.ordering.id(),
            "episodes": self.episodes.iter().map(|ep| ep.json()).collect::<Vec<_>>(),
            "discs": self.discs.iter().map(|d| d.json()).collect::<Vec<_>>(),
            "hints": self.hints.iter().map(|h| h.json()).collect::<Vec<_>>(),
            "notes": self.notes,
            "validation": self.validation.json(),
        })
    }
}

/// True when a volume label carries one of the specials words.
fn is_specials_label(label: &str) -> bool {
    let low = label.to_ascii_lowercase();
    SPECIAL_LABEL_WORDS.iter().any(|word| low.contains(word))
}

/// The name a disc is called in a note: its label when it carries one, its
/// position when it does not.
fn disc_name(label: &str, index: usize) -> String {
    let label = label.trim();
    if label.is_empty() {
        format!("input disc {}", index + 1)
    } else {
        label.to_owned()
    }
}

/// Cluster the titles of one disc into episode candidates and set-aside
/// titles.
///
/// The episodes of a disc cluster around one runtime. Every title is tested
/// as a band anchor, the band runs one sixth below and above the anchor, and
/// the band that holds the most titles wins; a band that holds a single title
/// yields to a band that holds several when one exists. A title that sums the
/// shorter titles on the disc is read as the disc's compilation and is set
/// aside before the band is chosen. Every title left outside the band is set
/// aside with its measured ratio: far below for a promo, below for a
/// featurette, far above for an extended title.
pub fn cluster_disc(source: &DiscSource, settings: &Settings) -> R<DiscCluster> {
    if settings.band_low == 0 || settings.band_high == 0 {
        return Err("Check the episode band window".into());
    }
    let specials = is_specials_label(&source.label);
    let mut candidates: Vec<EpisodeSource> = Vec::new();
    let mut excluded: Vec<ExcludedTitle> = Vec::new();
    for (index, v) in source.titles.iter().enumerate() {
        let title = v["title"]
            .as_i64()
            .and_then(|x| i32::try_from(x).ok())
            .unwrap_or(index as i32 + 1);
        let duration = v["expected_ms"].as_u64().unwrap_or(0);
        if duration < settings.min_title_ms {
            excluded.push(ExcludedTitle {
                title,
                duration_ms: duration,
                role: TitleRole::Short,
                reason: format!("Too short to be an episode: {duration} ms"),
            });
            continue;
        }
        let starts_ms: Vec<u64> = v["start_ms"]
            .as_array()
            .map(|a| a.iter().filter_map(V::as_u64).collect())
            .unwrap_or_default();
        candidates.push(EpisodeSource {
            title,
            duration_ms: duration,
            starts_ms,
        });
    }
    if candidates.is_empty() {
        return Err(format!(
            "{} carries no episode-length title",
            disc_name(&source.label, 0)
        ));
    }

    // A title that sums the shorter titles on the disc is the disc's
    // compilation: it plays the episodes as one and is not an episode itself.
    let mut compilations: Vec<usize> = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        let shorter: Vec<u64> = candidates
            .iter()
            .filter(|other| other.duration_ms < candidate.duration_ms)
            .map(|other| other.duration_ms)
            .collect();
        if shorter.len() < 2 {
            continue;
        }
        let sum: u64 = shorter.iter().sum();
        let tolerance = (sum * COMPILATION_TOLERANCE_PCT / 100).max(COMPILATION_TOLERANCE_FLOOR_MS);
        if candidate.duration_ms.abs_diff(sum) <= tolerance {
            excluded.push(ExcludedTitle {
                title: candidate.title,
                duration_ms: candidate.duration_ms,
                role: TitleRole::Compilation,
                reason: format!(
                    "Sums the other titles on the disc: {} ms against {sum} ms",
                    candidate.duration_ms
                ),
            });
            compilations.push(index);
        }
    }
    let mut pool: Vec<&EpisodeSource> = candidates
        .iter()
        .enumerate()
        .filter(|(index, _)| !compilations.contains(index))
        .map(|(_, candidate)| candidate)
        .collect();
    if pool.is_empty() {
        pool = candidates.iter().collect();
    }

    // Choose the band: the anchor whose window holds the most titles wins,
    // broken by total runtime, then by the earliest clock, then by the
    // smallest title number. A single-title band yields to a multi-title
    // band when one exists.
    let band_of = |anchor: &EpisodeSource| -> (u64, u64) {
        (
            anchor.duration_ms * settings.band_low / settings.band_high,
            anchor.duration_ms * settings.band_high / settings.band_low,
        )
    };
    let key_of = |index: usize| -> (usize, u64, std::cmp::Reverse<u64>, std::cmp::Reverse<i32>) {
        let (low, high) = band_of(pool[index]);
        let members: Vec<&&EpisodeSource> = pool
            .iter()
            .filter(|c| c.duration_ms >= low && c.duration_ms <= high)
            .collect();
        let total: u64 = members.iter().map(|c| c.duration_ms).sum();
        let first_clock = members
            .iter()
            .filter_map(|c| c.starts_ms.first().copied())
            .min()
            .unwrap_or(u64::MAX);
        let min_title = members.iter().map(|c| c.title).min().unwrap_or(i32::MAX);
        (
            members.len(),
            total,
            std::cmp::Reverse(first_clock),
            std::cmp::Reverse(min_title),
        )
    };
    let mut best = 0usize;
    let mut best_key = key_of(0);
    for index in 1..pool.len() {
        let key = key_of(index);
        if key > best_key {
            best_key = key;
            best = index;
        }
    }
    if best_key.0 == 1 {
        let mut multi: Option<(usize, usize)> = None;
        for index in 0..pool.len() {
            let key = key_of(index);
            if key.0 >= 2 && multi.as_ref().is_none_or(|(mk, _)| key.0 > *mk) {
                multi = Some((key.0, index));
            }
        }
        if let Some((_, index)) = multi {
            best = index;
        }
    }
    let (low, high) = band_of(pool[best]);
    let center = pool[best].duration_ms;

    let mut episodes: Vec<EpisodeSource> = Vec::new();
    for candidate in pool {
        if candidate.duration_ms >= low && candidate.duration_ms <= high {
            episodes.push(candidate.clone());
            continue;
        }
        let (role, reason) = if candidate.duration_ms * 4 < center {
            (
                TitleRole::Promo,
                format!(
                    "Well below the episode length: {} ms against a {center} ms episode",
                    candidate.duration_ms
                ),
            )
        } else if candidate.duration_ms * 3 < center * 2 {
            (
                TitleRole::Featurette,
                format!(
                    "Below the episode band: {} ms against a {center} ms episode",
                    candidate.duration_ms
                ),
            )
        } else if candidate.duration_ms * 2 > center * 3 {
            (
                TitleRole::Extended,
                format!(
                    "Above the episode band: {} ms against a {center} ms episode",
                    candidate.duration_ms
                ),
            )
        } else if candidate.duration_ms < center {
            (
                TitleRole::Featurette,
                format!(
                    "Below the episode band: {} ms against a {center} ms episode",
                    candidate.duration_ms
                ),
            )
        } else {
            (
                TitleRole::Extended,
                format!(
                    "Above the episode band: {} ms against a {center} ms episode",
                    candidate.duration_ms
                ),
            )
        };
        excluded.push(ExcludedTitle {
            title: candidate.title,
            duration_ms: candidate.duration_ms,
            role,
            reason,
        });
    }
    episodes.sort_by_key(|candidate| candidate.title);
    excluded.sort_by_key(|x| x.title);
    Ok(DiscCluster {
        label: source.label.trim().to_owned(),
        disc: source.disc,
        first: source.first,
        specials,
        episodes,
        excluded,
    })
}

/// The season a disc belongs to: the season its label names, the season the
/// request defaults to, or season one. A special-features disc always belongs
/// to season zero.
fn season_of(cluster: &DiscCluster, request: &PlannerRequest) -> i32 {
    if cluster.specials {
        return 0;
    }
    label_info(&cluster.label)
        .1
        .and_then(|season| i32::try_from(season).ok())
        .or(request.season)
        .unwrap_or(1)
}

/// Order the discs, assign every episode its season and number, and report
/// the gaps and repeats the numbering finds.
///
/// The order follows the disc numbers when every disc carries one, the
/// declared first episodes when every disc declares one, and the read order
/// otherwise, with the numbered discs leading. Episode numbering continues
/// across the discs of a season unless a disc declares a first episode, and a
/// declared first episode is honoured even when it overlaps or gaps the
/// earlier discs: the overlap is reported and the repeated episodes are set
/// aside, the gap is reported.
fn order_discs(
    clusters: &[DiscCluster],
    request: &PlannerRequest,
) -> (OrderingEvidence, Vec<DiscPlan>, Vec<String>) {
    let numbered = clusters.iter().filter(|c| c.disc.is_some()).count();
    let evidence = if numbered == clusters.len() {
        OrderingEvidence::DiscNumbers
    } else if clusters
        .iter()
        .all(|c| c.first.is_some() && c.disc.is_none())
    {
        OrderingEvidence::EpisodeStarts
    } else {
        OrderingEvidence::ReadOrder
    };
    let mut order: Vec<usize> = (0..clusters.len()).collect();
    match evidence {
        OrderingEvidence::DiscNumbers => order.sort_by_key(|&i| (clusters[i].disc.unwrap(), i)),
        OrderingEvidence::EpisodeStarts => order.sort_by_key(|&i| (clusters[i].first.unwrap(), i)),
        OrderingEvidence::ReadOrder => order.sort_by_key(|&i| {
            (
                clusters[i].disc.is_none(),
                clusters[i].disc.unwrap_or(0),
                i,
            )
        }),
    }

    let mut notes: Vec<String> = Vec::new();
    match evidence {
        OrderingEvidence::DiscNumbers => {
            for window in order.windows(2) {
                let (a, b) = (&clusters[window[0]], &clusters[window[1]]);
                if a.disc == b.disc {
                    notes.push(format!(
                        "{} and {} carry the same disc number; the read order breaks the tie",
                        disc_name(&a.label, window[0]),
                        disc_name(&b.label, window[1])
                    ));
                }
            }
        }
        OrderingEvidence::EpisodeStarts => {
            for window in order.windows(2) {
                let (a, b) = (&clusters[window[0]], &clusters[window[1]]);
                if a.first == b.first {
                    notes.push(format!(
                        "{} and {} declare the same first episode; the read order breaks the tie",
                        disc_name(&a.label, window[0]),
                        disc_name(&b.label, window[1])
                    ));
                }
            }
        }
        OrderingEvidence::ReadOrder => {
            if numbered > 0 {
                notes.push(format!(
                    "{numbered} of {} discs carry no disc number",
                    clusters.len()
                ));
            }
            notes.push(
                "The disc order could not be established; the episodes are numbered in the order \
                 the discs were read"
                    .into(),
            );
        }
    }

    let mut counters: BTreeMap<i32, i32> = BTreeMap::new();
    let mut discs: Vec<DiscPlan> = Vec::new();
    for &index in &order {
        let cluster = &clusters[index];
        let season = season_of(cluster, request);
        let mut episodes: Vec<PlannedEpisode> = Vec::new();
        let mut duplicates: Vec<ExcludedTitle> = Vec::new();
        if !cluster.episodes.is_empty() {
            let last = counters.get(&season).copied();
            let base = cluster.first.unwrap_or_else(|| last.map(|x| x + 1).unwrap_or(1));
            if let Some(prev) = last {
                if base <= prev {
                    notes.push(format!(
                        "{} repeats episodes already planned",
                        disc_name(&cluster.label, index)
                    ));
                } else if base > prev + 1 {
                    notes.push(format!(
                        "Episodes {}..{} are missing between discs",
                        prev + 1,
                        base - 1
                    ));
                }
            } else if base > 1 {
                notes.push(format!(
                    "Episodes 1..{} are missing before the first planned disc",
                    base - 1
                ));
            }
            let prev = last.unwrap_or(0);
            for (offset, candidate) in cluster.episodes.iter().enumerate() {
                let number = base + offset as i32;
                let planned = PlannedEpisode {
                    season,
                    episode: number,
                    title: candidate.title,
                    disc: cluster.disc,
                    disc_label: cluster.label.clone(),
                    duration_ms: candidate.duration_ms,
                    start_ms: candidate.starts_ms.clone(),
                    folder: String::new(),
                    file: String::new(),
                    path: String::new(),
                };
                if number <= prev {
                    duplicates.push(ExcludedTitle {
                        title: candidate.title,
                        duration_ms: candidate.duration_ms,
                        role: TitleRole::Episode,
                        reason: format!("Episode {number} repeats an earlier disc"),
                    });
                } else {
                    episodes.push(planned);
                }
            }
            let last_number = base + cluster.episodes.len() as i32 - 1;
            counters.insert(season, prev.max(last_number));
        }
        discs.push(DiscPlan {
            label: cluster.label.clone(),
            disc: cluster.disc,
            specials: cluster.specials,
            episodes,
            excluded: cluster.excluded.clone(),
            duplicates,
        });
    }
    (evidence, discs, notes)
}

/// The segments one episode's chapter clocks leave: the runs between the
/// chapter clocks and the ends of the title, with the zero-length and
/// sub-threshold runs dropped because they carry no boundary.
fn segments_of(episode: &PlannedEpisode, settings: &Settings) -> Vec<u64> {
    let mut bounds: Vec<u64> = Vec::with_capacity(episode.start_ms.len() + 2);
    bounds.push(0);
    for &start in &episode.start_ms {
        if start > 0 && start < episode.duration_ms {
            bounds.push(start);
        }
    }
    bounds.push(episode.duration_ms);
    bounds.sort_unstable();
    bounds.dedup();
    let mut segments = Vec::new();
    for window in bounds.windows(2) {
        let length = window[1] - window[0];
        if length >= settings.segment_min_ms {
            segments.push(length);
        }
    }
    segments
}

/// True when two lengths agree: they differ by no more than the tolerance,
/// which is the configured milliseconds or the configured percent of the
/// larger of the two, whichever is greater.
fn agrees(a: u64, b: u64, settings: &Settings) -> bool {
    let tolerance = settings.tolerance_ms.max(a.max(b) * settings.tolerance_pct / 100);
    a.abs_diff(b) <= tolerance
}

/// The largest agreement class among the lengths: the value that the most
/// other values agree with, together with the titles and lengths of the class.
/// Ties break toward the smaller length, then toward the first value.
fn largest_agreement_class(
    values: &[(i32, u64)],
    settings: &Settings,
) -> Option<(u64, Vec<i32>, Vec<u64>)> {
    let mut best: Option<(usize, u64, Vec<i32>, Vec<u64>)> = None;
    for (_, value) in values {
        let mut titles = Vec::new();
        let mut lengths = Vec::new();
        for (other, other_value) in values {
            if agrees(*value, *other_value, settings) {
                titles.push(*other);
                lengths.push(*other_value);
            }
        }
        if titles.len() >= 2 {
            let better = match &best {
                Some((count, best_value, _, _)) => {
                    titles.len() > *count || (titles.len() == *count && *value < *best_value)
                }
                None => true,
            };
            if better {
                best = Some((titles.len(), *value, titles, lengths));
            }
        }
    }
    best.map(|(_, value, titles, lengths)| (value, titles, lengths))
}

/// True when every length in the set is short enough to be a recap and the
/// set spreads wider than the agreement tolerance: the segment varies the
/// way a recap varies from episode to episode.
fn short_varying(values: &[(i32, u64)], settings: &Settings) -> bool {
    if values.len() < 2 {
        return false;
    }
    let all_short = values
        .iter()
        .all(|(_, value)| *value >= settings.segment_min_ms && *value <= RECAP_MAX_MS);
    if !all_short {
        return false;
    }
    let max = values.iter().map(|(_, value)| *value).max().unwrap_or(0);
    let min = values.iter().map(|(_, value)| *value).min().unwrap_or(0);
    let tolerance = settings.tolerance_ms.max(max * settings.tolerance_pct / 100);
    max - min > tolerance
}

/// Build one hint from an agreement class.
fn hint_of(
    kind: HintKind,
    segment: usize,
    titles: &[i32],
    lengths: &[u64],
) -> Hint {
    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();
    let length = sorted[(sorted.len() - 1) / 2];
    Hint {
        kind,
        segment,
        length_ms: length,
        min_ms: sorted[0],
        max_ms: sorted[sorted.len() - 1],
        episodes: titles.to_vec(),
        agreement: titles.len(),
    }
}

/// Read the intro, recap and credits boundary hints from the chapter clocks
/// the episodes carry.
///
/// An episode whose chapter clocks leave at least two segments can carry a
/// constant opening at its head and a constant credits run at its tail: the
/// same authoring ships the same theme and the same credit block on every
/// episode, so the lengths agree across the episodes within the tolerance. A
/// recap is the short segment that varies the way an episode summary varies:
/// it sits after a constant opening, or before a constant opening when the
/// authoring puts the summary first. At least two episodes with chapter data
/// are needed for any hint; a single episode or a disc without chapter clocks
/// yields none.
pub fn boundary_hints(episodes: &[PlannedEpisode], settings: &Settings) -> Vec<Hint> {
    let mut lists: Vec<(i32, Vec<u64>)> = episodes
        .iter()
        .map(|episode| (episode.title, segments_of(episode, settings)))
        .filter(|(_, segments)| segments.len() >= 2)
        .collect();
    lists.sort_by_key(|(title, _)| *title);
    if lists.len() < 2 {
        return Vec::new();
    }

    // The first segment of every eligible episode, and the second of the
    // episodes whose first segment is followed by another one.
    let firsts: Vec<(i32, u64)> = lists
        .iter()
        .map(|(title, segments)| (*title, segments[0]))
        .collect();
    let deep: Vec<i32> = lists
        .iter()
        .filter(|(_, segments)| segments.len() >= 3)
        .map(|(title, _)| *title)
        .collect();
    let seconds: Vec<(i32, u64)> = deep
        .iter()
        .filter_map(|title| {
            lists
                .iter()
                .find(|(t, _)| t == title)
                .map(|(_, segments)| (*title, segments[1]))
        })
        .collect();
    let lasts: Vec<(i32, u64)> = lists
        .iter()
        .map(|(title, segments)| (*title, *segments.last().unwrap_or(&0)))
        .collect();

    let opening0 = largest_agreement_class(&firsts, settings)
        .filter(|(value, titles, _)| *value <= OPENING_MAX_MS && titles.len() >= 2);
    let opening1 = largest_agreement_class(&seconds, settings)
        .filter(|(value, titles, _)| *value <= OPENING_MAX_MS && titles.len() >= 2);
    let recap: Option<(HintKind, usize, Vec<i32>, Vec<u64>)> = if deep.len() >= 2 {
        let seconds_short_varying = short_varying(&seconds, settings);
        let firsts_short_varying = short_varying(&firsts, settings);
        if opening0.is_some() && seconds_short_varying {
            // The recap sits after a constant opening.
            Some((HintKind::Recap, 1, seconds_titles(&seconds), seconds_lengths(&seconds)))
        } else if firsts_short_varying && opening1.is_some() {
            // The authoring puts the recap before the opening.
            Some((HintKind::Recap, 0, firsts_titles(&firsts), firsts_lengths(&firsts)))
        } else {
            None
        }
    } else {
        None
    };

    let mut hints: Vec<Hint> = Vec::new();
    if let Some((kind, segment, titles, lengths)) = recap {
        // The opening sits on the side of the recap that is constant.
        if segment == 1 {
            if let Some((_, titles, lengths)) = &opening0 {
                hints.push(hint_of(HintKind::Opening, 0, titles, lengths));
            }
        } else if let Some((_, titles, lengths)) = &opening1 {
            hints.push(hint_of(HintKind::Opening, 1, titles, lengths));
        }
        hints.push(hint_of(kind, segment, &titles, &lengths));
    } else if let Some((_, titles, lengths)) = &opening0 {
        hints.push(hint_of(HintKind::Opening, 0, titles, lengths));
    } else if let Some((_, titles, lengths)) = &opening1 {
        hints.push(hint_of(HintKind::Opening, 1, titles, lengths));
    }
    if let Some((_, titles, lengths)) = largest_agreement_class(&lasts, settings)
        .filter(|(value, titles, _)| {
            *value >= CREDITS_MIN_MS && *value <= CREDITS_MAX_MS && titles.len() >= 2
        })
    {
        // The credits segment sits at the tail of the first listed episode.
        let segment = lists
            .iter()
            .find(|(title, _)| *title == titles[0])
            .map(|(_, segments)| segments.len() - 1)
            .unwrap_or(0);
        hints.push(hint_of(HintKind::Credits, segment, &titles, &lengths));
    }
    hints
}

fn seconds_titles(seconds: &[(i32, u64)]) -> Vec<i32> {
    seconds.iter().map(|(title, _)| *title).collect()
}

fn seconds_lengths(seconds: &[(i32, u64)]) -> Vec<u64> {
    seconds.iter().map(|(_, value)| *value).collect()
}

fn firsts_titles(firsts: &[(i32, u64)]) -> Vec<i32> {
    firsts.iter().map(|(title, _)| *title).collect()
}

fn firsts_lengths(firsts: &[(i32, u64)]) -> Vec<u64> {
    firsts.iter().map(|(_, value)| *value).collect()
}

/// True when a component carries a name a file system reserves for its
/// devices. The rule is the one the product's disc label cleaner applies.
fn is_reserved(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&upper.as_str())
        || ((upper.starts_with("COM") || upper.starts_with("LPT")) && upper.len() == 4)
}

/// Truncate a component to the file system cap on a character boundary.
fn cap_component(s: &str) -> String {
    if s.len() <= COMPONENT_CAP {
        return s.to_owned();
    }
    s[..s.ceil_char_boundary(COMPONENT_CAP)].to_owned()
}

/// Clean one path component for the planned library: the illegal characters
/// and the control characters give way to spaces, runs of spaces collapse,
/// trailing spaces and dots are trimmed, and the component never reaches
/// past the file system cap.
///
/// The product's disc label cleaner leads. A name it rejects for length falls
/// back to the same character rules with the file system cap deciding the
/// length, because a library path still needs a component.
pub fn clean_component(raw: &str) -> String {
    let cleaned = clean(raw);
    if !cleaned.is_empty() {
        return cap_component(&cleaned);
    }
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c.is_control() || ILLEGAL.contains(c) {
                ' '
            } else {
                c
            }
        })
        .collect();
    while s.contains("  ") {
        s = s.replace("  ", " ");
    }
    cap_component(s.trim_matches([' ', '.']))
}

/// The season folder an episode is planned into. Season zero carries the
/// specials.
fn season_folder(season: i32) -> String {
    format!("Season {:02}", season)
}

/// The file name stem of one episode: the product's episode name, an episode
/// title when one is given, and the episode suffix that survives a show name
/// too long to carry both.
fn episode_stem(show: &str, season: i32, episode: i32, title: Option<&str>, extension: &str) -> String {
    let suffix = episode_name(show, season.max(0) as u64, episode.max(0) as u64);
    // The stem plus its dot and extension must stay inside the file system cap.
    let cap = COMPONENT_CAP.saturating_sub(1 + extension.len());
    let title_part = title
        .map(clean_component)
        .filter(|t| !t.is_empty())
        .map(|t| format!(" - {t}"));
    if let Some(part) = &title_part {
        let full = format!("{suffix}{part}");
        if full.len() <= cap {
            return full;
        }
    }
    if suffix.len() <= cap {
        return suffix;
    }
    // The episode suffix is what a media library matches on; the show portion
    // gives way to keep it whole.
    let fixed = suffix.len() - show.len();
    let budget = cap.saturating_sub(fixed).min(show.len());
    format!(
        "{}{}",
        &show[..show.ceil_char_boundary(budget)],
        &suffix[show.len()..]
    )
}

/// The full planned path of one episode.
fn join_path(destination: &str, show_folder: &str, folder: &str, file: &str) -> String {
    if destination.is_empty() {
        format!("{show_folder}/{folder}/{file}")
    } else {
        format!("{destination}/{show_folder}/{folder}/{file}")
    }
}

/// Clean a planned file extension: the dots and the surrounding space give
/// way, an empty extension falls back to the product's delivery container,
/// and anything else must be short and plain.
fn clean_extension(raw: &str) -> R<String> {
    let trimmed = raw.trim().trim_matches('.').trim();
    if trimmed.is_empty() {
        return Ok("mp4".into());
    }
    if trimmed.len() > 8 || !trimmed.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(format!("Check the file extension {raw:?}"));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Validate every planned path against the file system rules: every component
/// is present, plain, within the cap and free of trailing dots and spaces, no
/// folder carries a reserved name, no two episodes plan the same path, and no
/// episode is planned twice.
fn validate(plan: &Plan) -> Validation {
    let mut notes: Vec<String> = Vec::new();
    let mut paths: Vec<&str> = Vec::new();
    let mut keys: Vec<(i32, i32)> = Vec::new();
    for episode in &plan.episodes {
        for (what, component) in [
            ("folder", episode.folder.as_str()),
            ("file", episode.file.as_str()),
        ] {
            if component.is_empty() {
                notes.push(format!("{what} is empty for episode {}", episode.episode));
            }
            if component.len() > COMPONENT_CAP {
                notes.push(format!(
                    "{what} reaches past the file system cap for episode {}",
                    episode.episode
                ));
            }
            if component.ends_with('.') || component.ends_with(' ') {
                notes.push(format!(
                    "{what} carries a trailing space or dot for episode {}",
                    episode.episode
                ));
            }
            if component
                .chars()
                .any(|c| c.is_control() || ILLEGAL.contains(c))
            {
                notes.push(format!(
                    "{what} carries an illegal character for episode {}",
                    episode.episode
                ));
            }
        }
        if is_reserved(&episode.folder) {
            notes.push(format!(
                "folder carries a reserved name for episode {}",
                episode.episode
            ));
        }
        if !episodes_path_unique(&mut paths, &episode.path) {
            notes.push(format!("two episodes plan the same path: {}", episode.path));
        }
        if !keys.contains(&(episode.season, episode.episode)) {
            keys.push((episode.season, episode.episode));
        } else {
            notes.push(format!(
                "episode {} {} is planned twice",
                episode.season, episode.episode
            ));
        }
        if !episode.file.ends_with(&format!(".{}", plan.extension)) {
            notes.push(format!(
                "file does not carry the planned extension for episode {}",
                episode.episode
            ));
        }
    }
    Validation {
        ok: notes.is_empty(),
        entries: plan.episodes.len(),
        notes,
    }
}

fn episodes_path_unique<'a>(paths: &mut Vec<&'a str>, path: &'a str) -> bool {
    if paths.contains(&path) {
        false
    } else {
        paths.push(path);
        true
    }
}

/// Plan one series library: cluster every disc, order the discs, number the
/// episodes, read the boundary hints, name every episode and validate the
/// result.
pub fn plan(request: &PlannerRequest) -> R<Plan> {
    let settings = Settings::default();
    let show = clean_component(request.show.trim());
    if show.is_empty() {
        return Err("Name the series".into());
    }
    if request.discs.is_empty() {
        return Err("Name the discs of the series".into());
    }
    if let Some(season) = request.season {
        if !(0..=999).contains(&season) {
            return Err("Check the season number".into());
        }
    }
    for (index, source) in request.discs.iter().enumerate() {
        if source.titles.is_empty() {
            return Err(format!(
                "{} carries no titles",
                disc_name(&source.label, index)
            ));
        }
        if source.disc.is_some_and(|disc| disc < 0) {
            return Err("Check the disc number".into());
        }
        if source.first.is_some_and(|first| first < 0) {
            return Err("Check the first episode number".into());
        }
    }
    let extension = clean_extension(&request.extension)?;
    let destination = request.destination.trim().trim_end_matches('/').to_owned();

    let mut clusters = Vec::new();
    for source in &request.discs {
        clusters.push(cluster_disc(source, &settings)?);
    }
    let (ordering, mut discs, mut notes) = order_discs(&clusters, request);

    // Name every planned episode for the library.
    let show_folder = match request.year {
        Some(year) => format!("{show} ({year})"),
        None if is_reserved(&show) => format!("{show} Series"),
        None => show.clone(),
    };
    for disc in &mut discs {
        for episode in &mut disc.episodes {
            episode.folder = season_folder(episode.season);
            let stem = episode_stem(
                &show,
                episode.season,
                episode.episode,
                request
                    .episode_titles
                    .get(&episode.episode)
                    .map(String::as_str),
                &extension,
            );
            episode.file = format!("{stem}.{extension}");
            episode.path = join_path(&destination, &show_folder, &episode.folder, &episode.file);
        }
    }
    let mut episodes: Vec<PlannedEpisode> = discs
        .iter()
        .flat_map(|disc| disc.episodes.iter().cloned())
        .collect();
    episodes.sort_by_key(|episode| (episode.season, episode.episode));

    let hints = boundary_hints(&episodes, &settings);
    let eligible = episodes
        .iter()
        .filter(|episode| segments_of(episode, &settings).len() >= 2)
        .count();
    if eligible < 2 {
        notes.push(
            "Boundary hints need chapter data on at least two episodes".into(),
        );
    }

    let mut plan = Plan {
        show,
        show_folder,
        destination,
        extension,
        ordering,
        episodes,
        discs,
        hints,
        notes,
        validation: Validation {
            ok: true,
            entries: 0,
            notes: Vec::new(),
        },
    };
    plan.validation = validate(&plan);
    Ok(plan)
}

/// Resolve an optional `request_file` path on a JSON request object.
///
/// When `request_file` names a JSON file on disk, its object provides the base
/// request (including the disc inventory) and any non-empty or non-null fields
/// supplied alongside `request_file` override the corresponding entries from
/// the file. That lets the Operations panel, `--series-planner`, the served
/// RPC surface and the Series Planner page all resolve a request file through
/// one code path.
fn resolve_request_value(value: &V) -> R<V> {
    let Some(raw_file) = value.get("request_file") else {
        return Ok(value.clone());
    };
    if raw_file.is_null() {
        return Ok(value.clone());
    }
    let path = raw_file
        .as_str()
        .ok_or_else(|| "request_file must be a path".to_owned())?
        .trim();
    if path.is_empty() {
        return Ok(value.clone());
    }
    let text = std::fs::read_to_string(path).map_err(|fault| format!("Read {path}: {fault}"))?;
    let file_value: V =
        serde_json::from_str(&text).map_err(|fault| format!("Parse {path}: {fault}"))?;
    let mut merged = match file_value {
        V::Object(map) => map,
        _ => return Err(format!("The request file {path} must carry a JSON object.")),
    };
    if let Some(overrides) = value.as_object() {
        for (key, item) in overrides {
            if key == "request_file" || item.is_null() {
                continue;
            }
            if matches!(key.as_str(), "show" | "destination" | "extension") {
                if item.as_str().is_some_and(|s| s.trim().is_empty()) {
                    continue;
                }
            }
            merged.insert(key.clone(), item.clone());
        }
    }
    Ok(V::Object(merged))
}

/// Read a request from its JSON form.
///
/// The request carries the series name, the optional year, season,
/// destination and extension, the optional episode titles keyed by episode
/// number, and the discs — either inline or loaded from `request_file` with
/// any supplied fields overriding the file. Every disc carries its label, its
/// optional disc number and first episode, and its titles: every title carries
/// a `title` number, an `expected_ms` runtime and, when the disc maps them, a
/// `start_ms` list of chapter clocks.
pub(crate) fn request_of(value: &V) -> R<PlannerRequest> {
    let resolved = resolve_request_value(value)?;
    let value = &resolved;
    let show = value["show"].as_str().unwrap_or("").trim().to_owned();
    if show.is_empty() {
        return Err("Name the series".into());
    }
    let year = value["year"]
        .as_u64()
        .and_then(|year| u16::try_from(year).ok());
    let season = value["season"]
        .as_i64()
        .and_then(|season| i32::try_from(season).ok());
    let destination = value["destination"].as_str().unwrap_or("").trim().to_owned();
    let extension = value["extension"].as_str().unwrap_or("").to_owned();
    let mut episode_titles = BTreeMap::new();
    if let Some(map) = value["episode_titles"].as_object() {
        for (key, title) in map {
            if let (Ok(number), Some(title)) = (key.parse::<i32>(), title.as_str()) {
                episode_titles.insert(number, title.to_owned());
            }
        }
    }
    let discs_value = value["discs"]
        .as_array()
        .ok_or("Name the discs of the series")?;
    let mut discs = Vec::new();
    for (index, disc) in discs_value.iter().enumerate() {
        let label = disc["label"].as_str().unwrap_or("").trim().to_owned();
        let number = disc["disc"]
            .as_i64()
            .and_then(|x| i32::try_from(x).ok());
        let first = disc["first"]
            .as_i64()
            .and_then(|x| i32::try_from(x).ok());
        let titles_value = disc["titles"]
            .as_array()
            .ok_or_else(|| format!("{} carries no titles", disc_name(&label, index)))?;
        let mut titles = Vec::new();
        for (position, title) in titles_value.iter().enumerate() {
            let number = title["title"]
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .unwrap_or(position as i32 + 1);
            let duration = title["expected_ms"].as_u64().unwrap_or(0);
            let starts: Vec<u64> = title["start_ms"]
                .as_array()
                .map(|a| a.iter().filter_map(V::as_u64).collect())
                .unwrap_or_default();
            titles.push(json!({
                "title": number,
                "expected_ms": duration,
                "start_ms": starts,
            }));
        }
        discs.push(DiscSource {
            label,
            disc: number,
            first,
            titles,
        });
    }
    Ok(PlannerRequest {
        show,
        year,
        season,
        destination,
        extension,
        episode_titles,
        discs,
    })
}

/// The command line entry for the series plan.
///
/// `--series-plan <file>` plans one series library from a JSON request file.
/// The answer is one JSON object: the planned library, the disc reports, the
/// boundary hints, the notes and the validation receipt. A request the engine
/// cannot read or cannot plan is an error the caller reports, so a refused
/// request never looks like a plan.
pub fn cli(a: &[String]) -> R<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--series-plan") {
        return Err("Another flag belongs to another module".to_owned());
    }
    let path = match a.get(2) {
        Some(path) => PathBuf::from(path),
        None => return Err("--series-plan needs a request file".to_owned()),
    };
    if path.extension().and_then(|e| e.to_str()) != Some("json") {
        return Err(format!(
            "The series plan needs a JSON request file, not {}",
            path.display()
        ));
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|fault| format!("Read {}: {fault}", path.display()))?;
    let value: V = serde_json::from_str(&text)
        .map_err(|fault| format!("Parse {}: {fault}", path.display()))?;
    let request = request_of(&value)?;
    Ok(plan(&request)?.json().to_string())
}

/// The operation entry point shared by the command line, the RPC bridge and
/// the Operations panel.
///
/// The request carries the series name and its discs, exactly as the request
/// file of the command line entry point does; the answer is the planned
/// library in the plan's JSON form: the planned episodes, the disc reports,
/// the boundary hints, the notes and the validation receipt.
pub fn operation(input: &V) -> R<V> {
    let request = request_of(input)?;
    Ok(plan(&request)?.json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const EPISODE_MS: u64 = 2_640_000;

    fn title(number: i32, duration_ms: u64, start_ms: &[u64]) -> V {
        json!({"title": number, "expected_ms": duration_ms, "start_ms": start_ms})
    }

    fn disc(label: &str, disc: Option<i32>, first: Option<i32>, titles: Vec<V>) -> DiscSource {
        DiscSource {
            label: label.into(),
            disc,
            first,
            titles,
        }
    }

    fn request(discs: Vec<DiscSource>) -> PlannerRequest {
        PlannerRequest {
            show: "Example Show".into(),
            year: None,
            season: None,
            destination: String::new(),
            extension: String::new(),
            episode_titles: BTreeMap::new(),
            discs,
        }
    }

    fn titles_map(pairs: &[(i32, &str)]) -> BTreeMap<i32, String> {
        pairs
            .iter()
            .map(|&(number, title)| (number, title.to_string()))
            .collect()
    }

    /// A scratch directory inside the project work tree, removed when the
    /// guard drops.
    struct ScratchDir {
        path: PathBuf,
    }

    static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

    impl ScratchDir {
        fn new(label: &str) -> Self {
            let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join("series-planner-scratch")
                .join(format!(
                    "{label}-{}-{seq}",
                    std::process::id()
                ));
            std::fs::create_dir_all(&path).unwrap();
            ScratchDir { path }
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    // ---- clustering ----

    #[test]
    fn episodes_cluster_together_and_the_promos_are_set_aside() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(1, EPISODE_MS, &[0, 45_000]),
                title(2, EPISODE_MS, &[0, 45_000]),
                title(3, 120_000, &[]),
                title(4, EPISODE_MS, &[0, 45_000]),
                title(5, 90_000, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(
            cluster.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2, 4]
        );
        let promos: Vec<_> = cluster
            .excluded
            .iter()
            .filter(|x| x.role == TitleRole::Promo)
            .collect();
        assert_eq!(promos.len(), 2);
        assert!(promos.iter().all(|x| x.reason.contains("ms")));
    }

    #[test]
    fn a_single_episode_disc_clusters_to_one_episode() {
        let source = disc("EXAMPLE SHOW S01 D1", Some(1), Some(3), vec![title(7, EPISODE_MS, &[])]);
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(cluster.episodes.len(), 1);
        assert_eq!(cluster.episodes[0].title, 7);
        assert!(cluster.excluded.is_empty());
    }

    #[test]
    fn a_play_all_title_is_read_as_a_compilation() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
                title(3, EPISODE_MS, &[]),
                title(4, EPISODE_MS * 3, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(
            cluster.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        let compilations: Vec<_> = cluster
            .excluded
            .iter()
            .filter(|x| x.role == TitleRole::Compilation)
            .collect();
        assert_eq!(compilations.len(), 1);
        assert_eq!(compilations[0].title, 4);
        assert!(compilations[0].reason.contains("Sums the other titles"));
    }

    #[test]
    fn a_featurette_is_set_aside_below_the_band() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
                title(3, EPISODE_MS / 2, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(
            cluster.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2]
        );
        let featurettes: Vec<_> = cluster
            .excluded
            .iter()
            .filter(|x| x.role == TitleRole::Featurette)
            .collect();
        assert_eq!(featurettes.len(), 1);
        assert_eq!(featurettes[0].title, 3);
    }

    #[test]
    fn an_extended_title_is_set_aside_above_the_band() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
                title(3, 6_000_000, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(
            cluster.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2]
        );
        let extended: Vec<_> = cluster
            .excluded
            .iter()
            .filter(|x| x.role == TitleRole::Extended)
            .collect();
        assert_eq!(extended.len(), 1);
        assert_eq!(extended[0].title, 3);
    }

    #[test]
    fn short_titles_are_set_aside_below_the_floor() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
                title(3, 30_000, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(cluster.episodes.len(), 2);
        let shorts: Vec<_> = cluster
            .excluded
            .iter()
            .filter(|x| x.role == TitleRole::Short)
            .collect();
        assert_eq!(shorts.len(), 1);
        assert_eq!(shorts[0].title, 3);
    }

    #[test]
    fn the_band_window_is_inclusive_at_its_edges() {
        // The band around 2_640_000 ms runs from 2_200_000 to 3_168_000 ms;
        // a title at either edge is still an episode.
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(1, 2_200_000, &[]),
                title(2, EPISODE_MS, &[]),
                title(3, 3_168_000, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(
            cluster.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn clustering_ignores_the_order_the_titles_arrive_in() {
        let build = |order: Vec<V>| {
            disc("EXAMPLE SHOW S01 D1", Some(1), Some(1), order)
        };
        let forward = vec![
            title(1, EPISODE_MS, &[]),
            title(2, EPISODE_MS, &[]),
            title(3, 120_000, &[]),
        ];
        let mut reversed = forward.clone();
        reversed.reverse();
        let a = cluster_disc(&build(forward), &Settings::default()).unwrap();
        let b = cluster_disc(&build(reversed), &Settings::default()).unwrap();
        assert_eq!(
            a.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(a.episodes.len(), b.episodes.len());
        assert_eq!(a.excluded.len(), b.excluded.len());
    }

    #[test]
    fn a_disc_with_no_usable_titles_is_refused() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, 30_000, &[]), title(2, 10_000, &[])],
        );
        let fault = cluster_disc(&source, &Settings::default()).unwrap_err();
        assert!(fault.contains("no episode-length title"), "{fault}");
    }

    #[test]
    fn the_episodes_follow_the_title_numbers() {
        let source = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![
                title(3, EPISODE_MS, &[]),
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
            ],
        );
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert_eq!(
            cluster.episodes.iter().map(|e| e.title).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn a_specials_label_marks_the_disc() {
        let source = disc("EXAMPLE SHOW SPECIAL FEATURES", None, None, vec![title(1, EPISODE_MS, &[])]);
        let cluster = cluster_disc(&source, &Settings::default()).unwrap();
        assert!(cluster.specials);
        let episode_disc = disc("EXAMPLE SHOW S01 D1", Some(1), Some(1), vec![title(1, EPISODE_MS, &[])]);
        assert!(!cluster_disc(&episode_disc, &Settings::default()).unwrap().specials);
    }

    // ---- ordering ----

    #[test]
    fn discs_are_ordered_by_their_disc_numbers() {
        let episodes = || {
            vec![
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
            ]
        };
        let request = request(vec![
            disc("EXAMPLE SHOW S01 D3", Some(3), Some(5), episodes()),
            disc("EXAMPLE SHOW S01 D1", Some(1), Some(1), episodes()),
            disc("EXAMPLE SHOW S01 D2", Some(2), Some(3), episodes()),
        ]);
        let plan = plan(&request).unwrap();
        assert_eq!(plan.ordering, OrderingEvidence::DiscNumbers);
        assert_eq!(
            plan.episodes
                .iter()
                .map(|e| (e.episode, e.title, e.disc))
                .collect::<Vec<_>>(),
            vec![(1, 1, Some(1)), (2, 2, Some(1)), (3, 1, Some(2)), (4, 2, Some(2)), (5, 1, Some(3)), (6, 2, Some(3))]
        );
        // Only the chapter-data caveat may appear: no gap or repeat notes.
        assert!(
            plan.notes
                .iter()
                .all(|n| n.contains("Boundary hints need chapter data")),
            "{:?}",
            plan.notes
        );
    }

    #[test]
    fn discs_without_numbers_are_ordered_by_their_first_episodes() {
        let request = request(vec![
            disc("", None, Some(3), vec![title(1, EPISODE_MS, &[])]),
            disc("", None, Some(1), vec![title(2, EPISODE_MS, &[])]),
        ]);
        let plan = plan(&request).unwrap();
        assert_eq!(plan.ordering, OrderingEvidence::EpisodeStarts);
        assert_eq!(
            plan.episodes.iter().map(|e| e.episode).collect::<Vec<_>>(),
            vec![1, 3]
        );
    }

    #[test]
    fn discs_without_numbers_or_starts_fall_back_to_the_read_order() {
        let request = request(vec![
            disc("", None, None, vec![title(1, EPISODE_MS, &[])]),
            disc("", None, None, vec![title(2, EPISODE_MS, &[])]),
        ]);
        let plan = plan(&request).unwrap();
        assert_eq!(plan.ordering, OrderingEvidence::ReadOrder);
        assert_eq!(
            plan.episodes.iter().map(|e| e.episode).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("could not be established")),
            "{:?}",
            plan.notes
        );
    }

    #[test]
    fn a_gap_between_discs_is_reported() {
        let request = request(vec![
            disc(
                "EXAMPLE SHOW S01 D1",
                Some(1),
                Some(1),
                vec![title(1, EPISODE_MS, &[]); 6],
            ),
            disc(
                "EXAMPLE SHOW S01 D2",
                Some(2),
                Some(10),
                vec![title(1, EPISODE_MS, &[]), title(2, EPISODE_MS, &[])],
            ),
        ]);
        let plan = plan(&request).unwrap();
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("Episodes 7..9 are missing")),
            "{:?}",
            plan.notes
        );
        assert_eq!(
            plan.episodes.iter().map(|e| e.episode).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5, 6, 10, 11]
        );
    }

    #[test]
    fn an_overlapping_disc_repeats_an_earlier_episode() {
        let request = request(vec![
            disc(
                "EXAMPLE SHOW S01 D1",
                Some(1),
                Some(1),
                vec![title(1, EPISODE_MS, &[]); 6],
            ),
            disc(
                "EXAMPLE SHOW S01 D2",
                Some(2),
                Some(4),
                vec![
                    title(1, EPISODE_MS, &[]),
                    title(2, EPISODE_MS, &[]),
                    title(3, EPISODE_MS, &[]),
                    title(4, EPISODE_MS, &[]),
                ],
            ),
        ]);
        let plan = plan(&request).unwrap();
        // Episodes 4, 5 and 6 repeat; episode 7 is new.
        assert_eq!(
            plan.episodes.iter().map(|e| e.episode).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5, 6, 7]
        );
        let repeats: Vec<_> = plan.discs[1].duplicates.iter().collect();
        assert_eq!(repeats.len(), 3);
        assert!(repeats[0].reason.contains("repeats an earlier disc"));
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("repeats episodes already planned")),
            "{:?}",
            plan.notes
        );
    }

    #[test]
    fn specials_discs_are_planned_into_season_zero() {
        let request = request(vec![disc(
            "EXAMPLE SHOW SPECIAL FEATURES",
            Some(3),
            None,
            vec![title(1, EPISODE_MS, &[]), title(2, EPISODE_MS, &[])],
        )]);
        let plan = plan(&request).unwrap();
        assert_eq!(plan.discs[0].specials, true);
        assert_eq!(
            plan.episodes
                .iter()
                .map(|e| (e.season, e.episode, e.folder.as_str(), e.file.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (0, 1, "Season 00", "Example Show - S00E01.mp4"),
                (0, 2, "Season 00", "Example Show - S00E02.mp4"),
            ]
        );
    }

    #[test]
    fn the_label_season_orders_discs_into_their_seasons() {
        let request = request(vec![
            disc(
                "EXAMPLE SHOW S02 D1",
                Some(1),
                Some(1),
                vec![title(1, EPISODE_MS, &[])],
            ),
            disc(
                "EXAMPLE SHOW S01 D1",
                Some(2),
                Some(1),
                vec![title(2, EPISODE_MS, &[])],
            ),
        ]);
        let plan = plan(&request).unwrap();
        let seasons: Vec<(i32, i32)> = plan
            .episodes
            .iter()
            .map(|e| (e.season, e.episode))
            .collect();
        assert_eq!(seasons, vec![(1, 1), (2, 1)]);
        assert_eq!(plan.episodes[0].folder, "Season 01");
        assert_eq!(plan.episodes[1].folder, "Season 02");
    }

    #[test]
    fn duplicate_disc_numbers_are_reported() {
        let request = request(vec![
            disc("", Some(1), None, vec![title(1, EPISODE_MS, &[])]),
            disc("", Some(1), None, vec![title(2, EPISODE_MS, &[])]),
        ]);
        let plan = plan(&request).unwrap();
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("same disc number")),
            "{:?}",
            plan.notes
        );
    }

    #[test]
    fn the_first_episode_of_a_season_head_gap_is_reported() {
        let request = request(vec![disc(
            "",
            Some(1),
            Some(5),
            vec![title(1, EPISODE_MS, &[])],
        )]);
        let plan = plan(&request).unwrap();
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("missing before the first planned disc")),
            "{:?}",
            plan.notes
        );
        assert_eq!(plan.episodes[0].episode, 5);
    }

    // ---- boundary hints ----

    fn hint_episode(title_number: i32, start_ms: &[u64], duration_ms: u64) -> PlannedEpisode {
        PlannedEpisode {
            season: 1,
            episode: title_number,
            title: title_number,
            disc: Some(1),
            disc_label: String::new(),
            duration_ms,
            start_ms: start_ms.to_vec(),
            folder: String::new(),
            file: String::new(),
            path: String::new(),
        }
    }

    #[test]
    fn a_constant_opening_is_reported_as_a_hint() {
        let episodes = vec![
            hint_episode(1, &[0, 45_000, 2_500_000], EPISODE_MS),
            hint_episode(2, &[0, 45_000, 2_500_000], EPISODE_MS),
            hint_episode(3, &[0, 45_000, 2_500_000], EPISODE_MS),
        ];
        let hints = boundary_hints(&episodes, &Settings::default());
        let opening = hints
            .iter()
            .find(|h| h.kind == HintKind::Opening)
            .expect("an opening hint");
        assert_eq!(opening.segment, 0);
        assert_eq!(opening.length_ms, 45_000);
        assert_eq!(opening.agreement, 3);
        assert_eq!(opening.episodes, vec![1, 2, 3]);
    }

    #[test]
    fn a_varying_second_segment_is_reported_as_a_recap() {
        let episodes = vec![
            hint_episode(1, &[0, 45_000, 135_000, 2_500_000], EPISODE_MS),
            hint_episode(2, &[0, 45_000, 165_000, 2_500_000], EPISODE_MS),
            hint_episode(3, &[0, 45_000, 105_000, 2_500_000], EPISODE_MS),
        ];
        let hints = boundary_hints(&episodes, &Settings::default());
        let recap = hints
            .iter()
            .find(|h| h.kind == HintKind::Recap)
            .expect("a recap hint");
        assert_eq!(recap.segment, 1);
        assert_eq!(recap.min_ms, 60_000);
        assert_eq!(recap.max_ms, 120_000);
        assert_eq!(recap.agreement, 3);
        // The constant opening is still reported.
        assert!(hints.iter().any(|h| h.kind == HintKind::Opening));
    }

    #[test]
    fn a_recap_before_a_constant_opening_is_reported() {
        let episodes = vec![
            hint_episode(1, &[0, 105_000, 150_000, 2_500_000], EPISODE_MS),
            hint_episode(2, &[0, 120_000, 165_000, 2_500_000], EPISODE_MS),
            hint_episode(3, &[0, 90_000, 135_000, 2_500_000], EPISODE_MS),
        ];
        let hints = boundary_hints(&episodes, &Settings::default());
        let recap = hints
            .iter()
            .find(|h| h.kind == HintKind::Recap)
            .expect("a recap hint");
        assert_eq!(recap.segment, 0);
        let opening = hints
            .iter()
            .find(|h| h.kind == HintKind::Opening)
            .expect("an opening hint");
        assert_eq!(opening.segment, 1);
        assert_eq!(opening.length_ms, 45_000);
    }

    #[test]
    fn a_constant_closing_segment_is_reported_as_credits() {
        let episodes = vec![
            hint_episode(1, &[0, 45_000, 2_460_000], EPISODE_MS),
            hint_episode(2, &[0, 45_000, 2_460_000], EPISODE_MS),
        ];
        let hints = boundary_hints(&episodes, &Settings::default());
        let credits = hints
            .iter()
            .find(|h| h.kind == HintKind::Credits)
            .expect("a credits hint");
        assert_eq!(credits.length_ms, 180_000);
        assert_eq!(credits.agreement, 2);
    }

    #[test]
    fn two_episodes_are_enough_for_a_hint() {
        let episodes = vec![
            hint_episode(1, &[0, 45_000, 2_500_000], EPISODE_MS),
            hint_episode(2, &[0, 45_000, 2_500_000], EPISODE_MS),
        ];
        let hints = boundary_hints(&episodes, &Settings::default());
        assert_eq!(
            hints.iter().filter(|h| h.kind == HintKind::Opening).count(),
            1
        );
    }

    #[test]
    fn a_single_episode_yields_no_hints() {
        let episodes = vec![hint_episode(1, &[0, 45_000, 2_500_000], EPISODE_MS)];
        assert!(boundary_hints(&episodes, &Settings::default()).is_empty());
    }

    #[test]
    fn titles_without_chapters_yield_no_hints() {
        let episodes = vec![hint_episode(1, &[], EPISODE_MS), hint_episode(2, &[], EPISODE_MS)];
        assert!(boundary_hints(&episodes, &Settings::default()).is_empty());
    }

    #[test]
    fn a_long_constant_first_segment_is_not_an_opening() {
        // A ten-minute constant first segment is the first act, not the
        // opening, and the tail is too short to be credits.
        let episodes = vec![
            hint_episode(1, &[0, 600_000, 2_620_000], EPISODE_MS),
            hint_episode(2, &[0, 600_000, 2_620_000], EPISODE_MS),
        ];
        assert!(boundary_hints(&episodes, &Settings::default()).is_empty());
    }

    #[test]
    fn a_plan_without_enough_chapter_data_carries_the_note() {
        let request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[]), title(2, EPISODE_MS, &[])],
        )]);
        let plan = plan(&request).unwrap();
        assert!(plan.hints.is_empty());
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("Boundary hints need chapter data")),
            "{:?}",
            plan.notes
        );
    }

    // ---- naming ----

    #[test]
    fn the_library_plan_names_every_episode_for_a_media_library() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[]), title(2, EPISODE_MS, &[])],
        )]);
        request.year = Some(2009);
        request.destination = "/media/tv".into();
        request.extension = "mkv".into();
        let plan = plan(&request).unwrap();
        assert_eq!(plan.show_folder, "Example Show (2009)");
        assert_eq!(
            plan.episodes
                .iter()
                .map(|e| e.path.as_str())
                .collect::<Vec<_>>(),
            vec![
                "/media/tv/Example Show (2009)/Season 01/Example Show - S01E01.mkv",
                "/media/tv/Example Show (2009)/Season 01/Example Show - S01E02.mkv",
            ]
        );
        assert!(plan.validation.ok);
        assert_eq!(plan.validation.entries, 2);
    }

    #[test]
    fn episode_titles_are_appended_when_given() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[]), title(2, EPISODE_MS, &[])],
        )]);
        request.episode_titles = titles_map(&[(1, "The Pilot"), (2, "The Second")]);
        let plan = plan(&request).unwrap();
        assert_eq!(
            plan.episodes
                .iter()
                .map(|e| e.file.as_str())
                .collect::<Vec<_>>(),
            vec![
                "Example Show - S01E01 - The Pilot.mp4",
                "Example Show - S01E02 - The Second.mp4",
            ]
        );
    }

    #[test]
    fn invalid_characters_are_cleaned_from_names() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[])],
        )]);
        request.show = "Example: \"Show\"/A".into();
        let plan = plan(&request).unwrap();
        assert_eq!(plan.show, "Example Show A");
        assert_eq!(plan.episodes[0].file, "Example Show A - S01E01.mp4");
    }

    #[test]
    fn a_long_show_name_is_capped_and_the_episode_suffix_survives() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[])],
        )]);
        request.show = "A".repeat(300);
        let plan = plan(&request).unwrap();
        assert!(plan.show.len() <= COMPONENT_CAP);
        let file = &plan.episodes[0].file;
        assert!(file.len() <= COMPONENT_CAP, "{file}");
        assert!(file.ends_with(" - S01E01.mp4"), "{file}");
    }

    #[test]
    fn a_reserved_show_name_is_made_usable() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[])],
        )]);
        request.show = "CON".into();
        let without_year = plan(&request).unwrap();
        assert_eq!(without_year.show_folder, "CON Series");
        request.year = Some(2009);
        let plan = plan(&request).unwrap();
        assert_eq!(plan.show_folder, "CON (2009)");
    }

    #[test]
    fn episode_numbers_past_ninety_nine_widen_their_digits() {
        let request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(98),
            vec![
                title(1, EPISODE_MS, &[]),
                title(2, EPISODE_MS, &[]),
                title(3, EPISODE_MS, &[]),
                title(4, EPISODE_MS, &[]),
            ],
        )]);
        let plan = plan(&request).unwrap();
        assert_eq!(
            plan.episodes
                .iter()
                .map(|e| e.file.contains("S01E100"))
                .collect::<Vec<_>>(),
            vec![false, false, true, false]
        );
        assert!(plan.episodes[2].file.contains("S01E100"));
        assert!(plan.episodes[3].file.contains("S01E101"));
    }

    #[test]
    fn a_missing_series_name_is_refused() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[])],
        )]);
        request.show = "   ".into();
        assert_eq!(plan(&request).unwrap_err(), "Name the series");
    }

    #[test]
    fn a_missing_disc_list_is_refused() {
        let request = request(vec![]);
        assert_eq!(plan(&request).unwrap_err(), "Name the discs of the series");
    }

    #[test]
    fn a_disc_without_titles_is_refused() {
        let request = request(vec![disc("EXAMPLE SHOW S01 D1", Some(1), Some(1), vec![])]);
        let fault = plan(&request).unwrap_err();
        assert!(fault.contains("carries no titles"), "{fault}");
    }

    #[test]
    fn a_bad_extension_is_refused() {
        let mut request = request(vec![disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[])],
        )]);
        request.extension = "not an extension".into();
        assert!(plan(&request).unwrap_err().contains("file extension"));
        request.extension = ".mkv".into();
        let plan = plan(&request).unwrap();
        assert_eq!(plan.extension, "mkv");
    }

    #[test]
    fn clean_component_applies_the_filesystem_rules() {
        assert_eq!(clean_component("Show."), "Show");
        assert_eq!(clean_component("Show   A"), "Show A");
        assert_eq!(clean_component("Show<|>?"), "Show");
        assert_eq!(clean_component("***"), "");
        assert_eq!(clean_component("CON"), "CON");
        let long = clean_component(&"B".repeat(400));
        assert_eq!(long.len(), COMPONENT_CAP);
        assert!(clean_component(&"C".repeat(200)).len() == 200);
    }

    // ---- determinism ----

    #[test]
    fn the_same_request_plans_twice_to_the_same_json() {
        let request = request(vec![
            disc(
                "EXAMPLE SHOW S01 D1",
                Some(1),
                Some(1),
                vec![
                    title(1, EPISODE_MS, &[0, 45_000, 2_500_000]),
                    title(2, 120_000, &[]),
                ],
            ),
            disc(
                "EXAMPLE SHOW S01 D2",
                Some(2),
                Some(3),
                vec![title(1, EPISODE_MS, &[0, 45_000, 2_500_000])],
            ),
        ]);
        let a = plan(&request).unwrap().json().to_string();
        let b = plan(&request).unwrap().json().to_string();
        assert_eq!(a, b);
    }

    #[test]
    fn shuffling_the_discs_keeps_the_plan() {
        let d1 = disc(
            "EXAMPLE SHOW S01 D1",
            Some(1),
            Some(1),
            vec![title(1, EPISODE_MS, &[0, 45_000, 2_500_000])],
        );
        let d2 = disc(
            "EXAMPLE SHOW S01 D2",
            Some(2),
            Some(2),
            vec![title(1, EPISODE_MS, &[0, 45_000, 2_500_000])],
        );
        let forward = plan(&request(vec![d1.clone(), d2.clone()])).unwrap();
        let backward = plan(&request(vec![d2, d1])).unwrap();
        assert_eq!(forward.json().to_string(), backward.json().to_string());
    }

    #[test]
    fn shuffling_the_titles_keeps_the_plan() {
        let build = |titles: Vec<V>| {
            plan(&request(vec![disc(
                "EXAMPLE SHOW S01 D1",
                Some(1),
                Some(1),
                titles,
            )]))
            .unwrap()
        };
        let titles = vec![
            title(1, EPISODE_MS, &[0, 45_000, 2_500_000]),
            title(2, 120_000, &[]),
            title(3, EPISODE_MS, &[0, 45_000, 2_500_000]),
        ];
        let mut reversed = titles.clone();
        reversed.reverse();
        assert_eq!(
            build(titles).json().to_string(),
            build(reversed).json().to_string()
        );
    }

    // ---- the command line entry ----

    #[test]
    fn the_cli_plans_a_request_file() {
        let scratch = ScratchDir::new("cli");
        let path = scratch.path.join("request.json");
        std::fs::write(
            &path,
            r#"{
  "show": "Example Show",
  "year": 2009,
  "destination": "/media/tv",
  "extension": "mkv",
  "episode_titles": {"1": "The Pilot"},
  "discs": [
    {"label": "EXAMPLE SHOW S01 D1", "disc": 1, "first": 1,
     "titles": [
       {"title": 1, "expected_ms": 2640000, "start_ms": [0, 45000, 2500000]},
       {"title": 2, "expected_ms": 2640000, "start_ms": [0, 45000, 2500000]}
     ]}
  ]
}"#,
        )
        .unwrap();
        let output = cli(&[
            "disc-library".into(),
            "--series-plan".into(),
            path.to_string_lossy().into_owned(),
        ])
        .expect("the cli answers its own flag");
        let value: V = serde_json::from_str(&output).expect("the cli answers JSON");
        assert_eq!(value["show"], "Example Show");
        assert_eq!(value["show_folder"], "Example Show (2009)");
        assert_eq!(value["ordering"], "disc-numbers");
        assert_eq!(value["validation"]["ok"], true);
        assert_eq!(value["episodes"].as_array().unwrap().len(), 2);
        assert_eq!(
            value["episodes"][0]["file"],
            "Example Show - S01E01 - The Pilot.mkv"
        );
        assert!(value["hints"].as_array().unwrap().len() >= 1);
    }

    #[test]
    fn the_cli_reports_what_it_cannot_plan() {
        assert_eq!(
            cli(&["disc-library".into(), "--series-plan".into()]),
            Err("--series-plan needs a request file".to_owned())
        );
        assert!(
            cli(&["disc-library".into()]).is_err(),
            "another flag belongs to another module"
        );
        let scratch = ScratchDir::new("cli-faults");
        let missing = scratch.path.join("missing.json");
        let fault = cli(&[
            "disc-library".into(),
            "--series-plan".into(),
            missing.to_string_lossy().into_owned(),
        ])
        .expect_err("an absent request file is a refusal");
        assert!(fault.contains("missing.json"), "{fault}");
        let text = scratch.path.join("request.txt");
        std::fs::write(&text, "{}").unwrap();
        let fault = cli(&[
            "disc-library".into(),
            "--series-plan".into(),
            text.to_string_lossy().into_owned(),
        ])
        .expect_err("a fault is a refusal");
        assert!(fault.contains("JSON request file"), "{fault}");
        let unnamed = scratch.path.join("unnamed.json");
        std::fs::write(&unnamed, r#"{"discs": []}"#).unwrap();
        let fault = cli(&[
            "disc-library".into(),
            "--series-plan".into(),
            unnamed.to_string_lossy().into_owned(),
        ])
        .expect_err("a fault is a refusal");
        assert!(fault.contains("Name the series"), "{fault}");
    }

    #[test]
    fn operation_reads_request_file_and_applies_field_overrides() {
        let scratch = ScratchDir::new("op-request-file");
        let file = scratch.path.join("series.json");
        let payload = json!({
            "show": "Base Show",
            "year": 2018,
            "destination": "/library/base",
            "extension": "mp4",
            "discs": [{
                "label": "BASE SHOW S01 D1",
                "disc": 1,
                "titles": [
                    {"title": 1, "expected_ms": EPISODE_MS, "start_ms": [0, 60_000]},
                    {"title": 2, "expected_ms": EPISODE_MS, "start_ms": [0, 58_000]}
                ]
            }]
        });
        std::fs::write(&file, payload.to_string()).unwrap();

        // Operations-panel-shaped input carrying only request_file (plus blank
        // optional fields) must plan the same library as the inline payload.
        let inline_plan = operation(&payload).expect("inline payload plans");
        let panel_plan = operation(&json!({
            "request_file": file.to_string_lossy(),
            "show": "",
            "destination": "",
            "extension": "   "
        }))
        .expect("request_file plans without inline discs");
        assert_eq!(panel_plan, inline_plan);

        // Explicit field values alongside request_file override the file.
        let overridden = operation(&json!({
            "request_file": file.to_string_lossy(),
            "show": "Override Show",
            "year": 2024,
            "destination": "/library/override",
            "extension": "mkv"
        }))
        .expect("overrides on top of request_file plan");
        assert_eq!(overridden["show_folder"], "Override Show (2024)");
        assert_eq!(overridden["destination"], "/library/override");
        assert_eq!(
            overridden["episodes"][0]["file"],
            "Override Show - S01E01.mkv"
        );

        // Season override applies when the disc label does not name a season.
        let seasonless = scratch.path.join("seasonless.json");
        std::fs::write(
            &seasonless,
            json!({
                "show": "Base Show",
                "discs": [{
                    "label": "BASE SHOW DISC 1",
                    "disc": 1,
                    "titles": [
                        {"title": 1, "expected_ms": EPISODE_MS, "start_ms": [0, 60_000]}
                    ]
                }]
            })
            .to_string(),
        )
        .unwrap();
        let season_two = operation(&json!({
            "request_file": seasonless.to_string_lossy(),
            "season": 2
        }))
        .expect("season override plans");
        assert_eq!(season_two["episodes"][0]["file"], "Base Show - S02E01.mp4");

        // Missing or malformed request_file returns a scoped refusal naming it.
        let missing = scratch.path.join("absent.json");
        let err = operation(&json!({"request_file": missing.to_string_lossy()}))
            .expect_err("missing request_file must be refused");
        assert!(err.contains("absent.json"), "{err}");

        let not_object = scratch.path.join("array.json");
        std::fs::write(&not_object, "[1, 2, 3]").unwrap();
        let err = operation(&json!({"request_file": not_object.to_string_lossy()}))
            .expect_err("non-object request_file must be refused");
        assert!(err.contains("JSON object"), "{err}");

        let err = operation(&json!({"request_file": 42}))
            .expect_err("non-string request_file must be refused");
        assert!(err.contains("request_file"), "{err}");
    }
}