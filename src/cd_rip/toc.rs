//! The table of contents of an audio CD.
//!
//! A CD-DA disc is a spiral of 2352-byte audio frames. The table of contents
//! says where every track starts and where the lead-out is; the rip turns
//! those addresses into frame ranges it can read.

use crate::disc_mastering::cdda::frames_to_msf;

/// The number of audio frames in one second of playback.
pub const FRAMES_PER_SECOND: u64 = 75;

/// A frame number counted from the very first frame of the disc, with the
/// two-second lead-in included. `00:02:00` is frame 150.
pub fn msf_to_frame(minute: u8, second: u8, frame: u8) -> u64 {
    (minute as u64) * 60 * FRAMES_PER_SECOND + (second as u64) * FRAMES_PER_SECOND + frame as u64
}

/// One track on the disc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Track {
    /// The Red Book track number, counting from one.
    pub number: u8,
    /// The frame the track's audio starts at (`INDEX 01`).
    pub start_frame: u64,
    /// The frame the track's audio ends at, inclusive.
    pub end_frame: u64,
    /// The frame the track's stored pregap starts at (`INDEX 00`), when the
    /// disc image stores pregap frames before `INDEX 01`.
    pub pregap_start_frame: Option<u64>,
    /// Synthetic silence pregap frames declared by a CUE `PREGAP` directive
    /// that are not stored in the image file.
    pub synthetic_pregap_frames: u64,
    /// The index the track's audio starts at.
    pub index: u8,
}

impl Track {
    /// The number of audio frames the track holds (from `INDEX 01` through
    /// `end_frame`, inclusive).
    pub fn frames(&self) -> u64 {
        self.end_frame.saturating_sub(self.start_frame) + 1
    }

    /// The playing time of the track in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.frames() * 1000 / FRAMES_PER_SECOND
    }

    /// The track's start address as `MM:SS:FF`.
    pub fn start_msf(&self) -> String {
        frames_to_msf(self.start_frame)
    }

    /// The track's end address as `MM:SS:FF`.
    pub fn end_msf(&self) -> String {
        frames_to_msf(self.end_frame)
    }

    /// The number of stored pregap frames (`INDEX 00` to `INDEX 01`).
    pub fn stored_pregap_frames(&self) -> u64 {
        match self.pregap_start_frame {
            Some(start) => self.start_frame.saturating_sub(start),
            None => 0,
        }
    }

    /// The total number of pregap frames (stored `INDEX 00` plus synthetic
    /// `PREGAP` silence).
    pub fn pregap_frames(&self) -> u64 {
        self.stored_pregap_frames()
            .saturating_add(self.synthetic_pregap_frames)
    }
}

/// The disc's table of contents.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Toc {
    /// The audio tracks, in the order the disc holds them.
    pub tracks: Vec<Track>,
    /// The frame the lead-out starts at.
    pub lead_out_frame: u64,
}

impl Toc {
    /// The track with the given Red Book number.
    pub fn track(&self, number: u8) -> Option<&Track> {
        self.tracks.iter().find(|t| t.number == number)
    }

    /// The number of frames the disc holds, lead-out included.
    pub fn total_frames(&self) -> u64 {
        self.lead_out_frame
    }

    /// The playing time of the disc in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.total_frames() * 1000 / FRAMES_PER_SECOND
    }

    /// Build the table of contents from the start frames of the tracks and
    /// the lead-out frame.
    ///
    /// Every track runs until the frame before the next track starts, and
    /// the last track runs until the frame before the lead-out. A track
    /// that carries a stored `INDEX 00` pregap owns those stored frames, so
    /// the track before it stops at the frame the stored pregap starts at.
    pub fn from_starts(starts: &[(u8, u64, Option<u64>, u8)], lead_out_frame: u64) -> Self {
        let descriptors: Vec<(u8, u64, Option<u64>, u64, u8)> = starts
            .iter()
            .map(|&(number, start, pregap_start, index)| (number, start, pregap_start, 0, index))
            .collect();
        Self::from_descriptors(&descriptors, lead_out_frame)
    }

    /// Build the table of contents from full track descriptors including
    /// separate stored (`INDEX 00`) and synthetic (`PREGAP`) pregaps.
    ///
    /// Synthetic `PREGAP` silence is not stored in the image stream, so it
    /// never truncates the preceding track.
    pub fn from_descriptors(
        descriptors: &[(u8, u64, Option<u64>, u64, u8)],
        lead_out_frame: u64,
    ) -> Self {
        let mut tracks = Vec::with_capacity(descriptors.len());
        for (index, &(number, start_frame, pregap_start_frame, synthetic_pregap_frames, index_point)) in
            descriptors.iter().enumerate()
        {
            let end_frame = match descriptors.get(index + 1) {
                Some(&(_, next_start, next_pregap, _, _)) => next_pregap
                    .unwrap_or(next_start)
                    .saturating_sub(1),
                None => lead_out_frame.saturating_sub(1),
            };
            tracks.push(Track {
                number,
                start_frame,
                end_frame: end_frame.max(start_frame),
                pregap_start_frame,
                synthetic_pregap_frames,
                index: index_point,
            });
        }
        Toc {
            tracks,
            lead_out_frame,
        }
    }

    /// Build an audio-only TOC from raw drive TOC entries `(track, start_frame, is_audio)`.
    ///
    /// Track end boundaries are computed against the full disc track table
    /// *before* skipping non-audio tracks, so an audio track immediately
    /// preceding a data track (such as a CD-Extra session) stops before the
    /// data track begins rather than reading data sectors as audio.
    pub fn from_drive_entries(
        entries: &[(u8, u64, bool)],
        lead_out_frame: u64,
    ) -> Result<Self, String> {
        let mut tracks = Vec::new();
        for (idx, &(number, start_frame, is_audio)) in entries.iter().enumerate() {
            if !is_audio {
                continue;
            }
            let next_boundary = entries
                .get(idx + 1)
                .map(|&(_, next_start, _)| next_start)
                .unwrap_or(lead_out_frame);
            if next_boundary <= start_frame {
                continue;
            }
            tracks.push(Track {
                number,
                start_frame,
                end_frame: next_boundary - 1,
                pregap_start_frame: None,
                synthetic_pregap_frames: 0,
                index: 1,
            });
        }
        if tracks.is_empty() {
            return Err("the disc contains no audio tracks".to_owned());
        }
        Ok(Toc {
            tracks,
            lead_out_frame,
        })
    }
}

