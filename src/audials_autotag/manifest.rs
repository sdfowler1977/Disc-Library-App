//! The capture manifest: what a capture recorded about the songs it holds.
//!
//! A radio capture knows the artist and the title of every song it played,
//! but a container that carries no tags - a WAV capture, for one - loses
//! that knowledge the moment the audio reaches disk. The manifest is the
//! sidecar that keeps it: a small JSON document written beside the audio
//! that names every segment, where it starts and how long it runs.
//!
//! The manifest is also the metadata boundary source for a long capture. A
//! segment that states where it starts names a cut, and the cut lands there
//! rather than wherever the silence detector happened to find one.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::audio_track_splitter::stream::R;

/// The version of the manifest format this build reads and writes.
pub const MANIFEST_VERSION: u32 = 1;

/// The file name a capture manifest carries when it is written beside audio.
pub const MANIFEST_NAME: &str = "capture-manifest.json";

/// What a capture recorded about the songs it holds.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CaptureManifest {
    /// The version of the manifest format.
    #[serde(default)]
    pub version: u32,
    /// The station the capture came from.
    #[serde(default)]
    pub station: Option<String>,
    /// The genre the station plays.
    #[serde(default)]
    pub genre: Option<String>,
    /// The album the capture belongs to.
    #[serde(default)]
    pub album: Option<String>,
    /// The songs the capture holds, in the order they were played.
    #[serde(default)]
    pub segments: Vec<ManifestSegment>,
}

/// One song inside a capture.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ManifestSegment {
    /// The file the song was written to, when it was written to its own file.
    #[serde(default)]
    pub path: Option<String>,
    /// The artist of the song.
    #[serde(default)]
    pub artist: Option<String>,
    /// The title of the song.
    #[serde(default)]
    pub title: Option<String>,
    /// The album the song belongs to.
    #[serde(default)]
    pub album: Option<String>,
    /// The position of the song on its album.
    #[serde(default)]
    pub track_number: Option<u16>,
    /// The genre of the song.
    #[serde(default)]
    pub genre: Option<String>,
    /// Where the song starts, in seconds from the start of the capture.
    #[serde(default)]
    pub start_seconds: Option<f64>,
    /// How long the song runs, in seconds.
    #[serde(default)]
    pub duration_seconds: Option<f64>,
}

impl CaptureManifest {
    /// Read a manifest from a file.
    pub fn read(path: &Path) -> R<CaptureManifest> {
        let text = std::fs::read_to_string(path).map_err(|error| {
            format!(
                "Cannot read the capture manifest {}: {error}",
                path.display()
            )
        })?;
        let manifest: CaptureManifest = serde_json::from_str(&text).map_err(|error| {
            format!(
                "The capture manifest {} is not a capture manifest: {error}",
                path.display()
            )
        })?;
        Ok(manifest)
    }

    /// Write a manifest to a file.
    pub fn write(path: &Path, manifest: &CaptureManifest) -> R<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "Cannot create the manifest folder {}: {error}",
                    parent.display()
                )
            })?;
        }
        let text = serde_json::to_string_pretty(manifest)
            .map_err(|error| format!("Cannot write the capture manifest: {error}"))?;
        std::fs::write(path, text).map_err(|error| {
            format!(
                "Cannot write the capture manifest {}: {error}",
                path.display()
            )
        })
    }

    /// The manifest segment that names a file, matched on the file name.
    ///
    /// The match is on the name alone, so a manifest written beside one
    /// capture names the files of that capture whatever folder it was moved
    /// to.
    pub fn segment_for_file(&self, file_name: &str) -> Option<&ManifestSegment> {
        self.segments.iter().find(|segment| {
            segment
                .path
                .as_deref()
                .and_then(|path| path.rsplit(['/', '\\']).next())
                .map(|name| name.eq_ignore_ascii_case(file_name))
                .unwrap_or(false)
        })
    }

    /// The effective end timestamp of a timed segment in seconds.
    ///
    /// When `duration_seconds` is positive and finite, the segment ends at
    /// `start + duration_seconds`. When `duration_seconds` is omitted (as in
    /// live stream metadata logs that record only song start times), the
    /// segment runs until the start of the next timed segment, or infinity
    /// for the final segment.
    fn effective_segment_end(&self, segment: &ManifestSegment, start: f64) -> f64 {
        if let Some(duration) = segment.duration_seconds {
            if duration.is_finite() && duration > 0.0 {
                return start + duration;
            }
        }
        self.segments
            .iter()
            .filter_map(|other| other.start_seconds)
            .filter(|&other_start| other_start.is_finite() && other_start > start)
            .fold(f64::INFINITY, f64::min)
    }

    /// The manifest segment that covers a moment in the capture.
    ///
    /// The segment that covers the moment wins. When no segment covers it,
    /// the one that started last before it does, so a segment that runs long
    /// still names the song that was playing.
    pub fn segment_at(&self, seconds: f64) -> Option<&ManifestSegment> {
        let mut best_covering: Option<(&ManifestSegment, f64)> = None;
        let mut best_prior: Option<(&ManifestSegment, f64)> = None;
        for segment in &self.segments {
            let Some(start) = segment.start_seconds else {
                continue;
            };
            if !start.is_finite() || start > seconds {
                continue;
            }
            let ends = self.effective_segment_end(segment, start);
            if seconds < ends || (ends.is_infinite() && seconds >= start) {
                if best_covering.is_none_or(|(_, best_start)| start >= best_start) {
                    best_covering = Some((segment, start));
                }
            } else if best_prior.is_none_or(|(_, best_start)| start >= best_start) {
                best_prior = Some((segment, start));
            }
        }
        best_covering.or(best_prior).map(|(segment, _)| segment)
    }

    /// The manifest segment that shares the most time with a span of the
    /// capture.
    ///
    /// The cuts the detector found land inside the silences between songs,
    /// so the song a track belongs to is the one it overlaps the most, not
    /// the one whose middle it happens to fall in.
    pub fn segment_over_span(&self, start: f64, end: f64) -> Option<&ManifestSegment> {
        let mut best: Option<(&ManifestSegment, f64)> = None;
        for segment in &self.segments {
            let Some(segment_start) = segment.start_seconds else {
                continue;
            };
            if !segment_start.is_finite() {
                continue;
            }
            let segment_end = self.effective_segment_end(segment, segment_start);
            let overlap = end.min(segment_end) - start.max(segment_start);
            if overlap <= 0.0 {
                continue;
            }
            if best.is_none_or(|(_, best_overlap)| overlap > best_overlap) {
                best = Some((segment, overlap));
            }
        }
        best.map(|(segment, _)| segment)
    }

    /// The moments the manifest names as the start of a song, in seconds.
    ///
    /// These are the metadata boundaries of a capture: the cuts the capture
    /// itself reported, which land where the station changed the song.
    pub fn boundary_seconds(&self) -> Vec<f64> {
        let mut points: Vec<f64> = self
            .segments
            .iter()
            .filter_map(|segment| segment.start_seconds)
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .collect();
        points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        points.dedup_by(|a, b| (*a - *b).abs() < f64::EPSILON);
        points
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_names_the_file_it_beside() {
        let manifest = CaptureManifest {
            version: MANIFEST_VERSION,
            segments: vec![ManifestSegment {
                path: Some("01 - Artist - Title.mp3".into()),
                title: Some("Title".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(
            manifest
                .segment_for_file("01 - Artist - Title.mp3")
                .and_then(|segment| segment.title.clone()),
            Some("Title".to_owned())
        );
        assert!(manifest.segment_for_file("02 - Other.mp3").is_none());
    }

    #[test]
    fn a_manifest_names_the_song_playing_at_a_moment() {
        let manifest = CaptureManifest {
            segments: vec![
                ManifestSegment {
                    title: Some("First".into()),
                    start_seconds: Some(0.0),
                    duration_seconds: Some(10.0),
                    ..Default::default()
                },
                ManifestSegment {
                    title: Some("Second".into()),
                    start_seconds: Some(10.0),
                    duration_seconds: Some(10.0),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(
            manifest
                .segment_at(5.0)
                .and_then(|segment| segment.title.clone()),
            Some("First".to_owned())
        );
        assert_eq!(
            manifest
                .segment_at(12.0)
                .and_then(|segment| segment.title.clone()),
            Some("Second".to_owned())
        );
        assert_eq!(
            manifest
                .segment_at(10.0)
                .and_then(|segment| segment.title.clone()),
            Some("Second".to_owned())
        );
    }

    #[test]
    fn timed_segments_without_durations_partition_by_next_start() {
        let manifest = CaptureManifest {
            segments: vec![
                ManifestSegment {
                    title: Some("Opening".into()),
                    start_seconds: Some(0.0),
                    duration_seconds: None,
                    ..Default::default()
                },
                ManifestSegment {
                    title: Some("Middle".into()),
                    start_seconds: Some(10.0),
                    duration_seconds: None,
                    ..Default::default()
                },
                ManifestSegment {
                    title: Some("Finale".into()),
                    start_seconds: Some(25.0),
                    duration_seconds: None,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(
            manifest
                .segment_over_span(0.0, 9.5)
                .and_then(|s| s.title.as_deref()),
            Some("Opening")
        );
        assert_eq!(
            manifest
                .segment_over_span(10.0, 24.0)
                .and_then(|s| s.title.as_deref()),
            Some("Middle")
        );
        assert_eq!(
            manifest
                .segment_over_span(25.0, 40.0)
                .and_then(|s| s.title.as_deref()),
            Some("Finale")
        );
        assert_eq!(
            manifest.segment_at(15.0).and_then(|s| s.title.as_deref()),
            Some("Middle")
        );
        assert_eq!(
            manifest.segment_at(30.0).and_then(|s| s.title.as_deref()),
            Some("Finale")
        );
    }
}
