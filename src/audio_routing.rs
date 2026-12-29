//! Studio audio output routing: the output audio tracks a source is carried on.
//!
//! OBS Studio assigns every audio source to one or more of its output audio
//! tracks. Each track is recorded and streamed on its own, and a source that
//! is not assigned to track 1 never reaches the program mix. The studio mixer
//! here works the same way: a mixer track is a source, and this module holds
//! the route that says which output audio tracks that source is carried on.
//!
//! The output audio tracks are the ones the capture pipeline already mixes
//! and publishes:
//!
//! | track | bus |
//! |-------|-----|
//! | 1 | the program mix: the recording and stream main audio |
//! | 2 | the microphone / Aux 1 isolated bus |
//! | 3 | the VOD clean / stream override bus |
//! | 4 | the desktop / loopback isolated bus |
//! | 5 and up | one isolated bus per scene source |
//!
//! A source with no route of its own keeps the route it is given by default:
//! the program mix plus the one isolated bus that belongs to it. A route that
//! names only isolated buses takes the source off the program mix, which is
//! how OBS keeps a source out of the recording and the stream while still
//! giving it a track of its own.
//!
//! The module owns no device and no file: it holds the route table, reads it
//! from a request, and writes it back as a receipt.

use std::collections::BTreeSet;

use serde_json::{json, Value};

/// The result type this module reports in, matching the crate-wide convention.
type R<T> = Result<T, String>;

/// The program mix: the recording and the stream main audio.
pub const PROGRAM_TRACK: u64 = 1;

/// The microphone / Aux 1 isolated bus.
pub const MIC_TRACK: u64 = 2;

/// The VOD clean / stream override bus.
pub const VOD_TRACK: u64 = 3;

/// The desktop / loopback isolated bus.
pub const DESKTOP_TRACK: u64 = 4;

/// The first isolated bus a scene source can be carried on.
pub const FIRST_SOURCE_TRACK: u64 = 5;

/// The highest output audio track a route may name.
pub const MAX_AUDIO_TRACK: u64 = 8;

/// The highest mixer track a route may name.
pub const MAX_MIXER_TRACK: u64 = 64;

/// One source's assignment to output audio tracks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRoute {
    /// The mixer track that carries the source.
    pub track: u64,
    /// The output audio tracks the source is carried on.
    pub tracks: BTreeSet<u64>,
}

impl SourceRoute {
    /// The route a mixer track keeps when the caller names none: the program
    /// mix plus the isolated bus that belongs to that source.
    pub fn default_for(track: u64, natural_bus: u64) -> Self {
        let mut tracks = BTreeSet::new();
        tracks.insert(PROGRAM_TRACK);
        tracks.insert(natural_bus);
        Self { track, tracks }
    }
}

/// The route a mixer track is carried on, or the default route when the
/// caller named none for it.
pub fn route_for(
    routes: &std::collections::BTreeMap<u64, BTreeSet<u64>>,
    track: u64,
    natural_bus: u64,
) -> BTreeSet<u64> {
    routes
        .get(&track)
        .cloned()
        .unwrap_or_else(|| SourceRoute::default_for(track, natural_bus).tracks)
}

/// The plain name an output audio track is written as, for a receipt.
pub fn track_label(track: u64) -> String {
    match track {
        PROGRAM_TRACK => "program".to_owned(),
        MIC_TRACK => "mic".to_owned(),
        VOD_TRACK => "vod".to_owned(),
        DESKTOP_TRACK => "desktop".to_owned(),
        other => format!("source_{}", other.saturating_sub(FIRST_SOURCE_TRACK - 1)),
    }
}

/// Read the routes a request carries. A missing field reads as no route at
/// all; a field that is present must be an array of route objects, and an
/// unknown key, an empty track list, a duplicate, or an out-of-range track
/// is refused rather than quietly dropped.
pub fn parse_routes(value: Option<&Value>) -> R<Vec<SourceRoute>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(list) = value.as_array() else {
        return Err("The audio routes must be an array of route objects".into());
    };
    let mut routes: Vec<SourceRoute> = Vec::new();
    for entry in list {
        let Some(object) = entry.as_object() else {
            return Err("Every audio route must be an object".into());
        };
        for key in object.keys() {
            if key != "track" && key != "tracks" {
                return Err(format!("Unknown audio route field {key:?}"));
            }
        }
        let track = object
            .get("track")
            .and_then(Value::as_u64)
            .ok_or("The audio route track must be a whole number")?;
        if track == 0 || track > MAX_MIXER_TRACK {
            return Err(format!(
                "The audio route track must sit between 1 and {MAX_MIXER_TRACK}"
            ));
        }
        let Some(tracks) = object.get("tracks").and_then(Value::as_array) else {
            return Err(format!("The audio route for track {track} must name its tracks"));
        };
        if tracks.is_empty() {
            return Err(format!(
                "The audio route for track {track} must name at least one output audio track"
            ));
        }
        let mut selected = BTreeSet::new();
        for value in tracks {
            let audio_track = value
                .as_u64()
                .ok_or_else(|| format!("The audio route for track {track} must name whole numbers"))?;
            if audio_track == 0 || audio_track > MAX_AUDIO_TRACK {
                return Err(format!(
                    "The audio route for track {track} must name output audio tracks between 1 and {MAX_AUDIO_TRACK}"
                ));
            }
            if !selected.insert(audio_track) {
                return Err(format!(
                    "The audio route for track {track} names output audio track {audio_track} twice"
                ));
            }
        }
        routes.push(SourceRoute {
            track,
            tracks: selected,
        });
    }
    routes.sort_by_key(|route| route.track);
    Ok(routes)
}

/// The routes as a receipt, one object per route.
pub fn routes_json(routes: &[SourceRoute]) -> Vec<Value> {
    routes
        .iter()
        .map(|route| {
            json!({
                "track": route.track,
                "tracks": route.tracks.iter().copied().collect::<Vec<u64>>(),
                "labels": route
                    .tracks
                    .iter()
                    .map(|track| track_label(*track))
                    .collect::<Vec<String>>(),
            })
        })
        .collect()
}

/// The routes as the live routing table the capture pipeline reads.
pub fn routes_table(routes: &[SourceRoute]) -> std::collections::BTreeMap<u64, BTreeSet<u64>> {
    routes
        .iter()
        .map(|route| (route.track, route.tracks.clone()))
        .collect()
}
