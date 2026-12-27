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
    /// The frame the track's audio starts at.
    pub start_frame: u64,
    /// The frame the track's audio ends at, inclusive.
    pub end_frame: u64,
    /// The frame the track's pregap starts at, when the disc gives one.
    pub pregap_start_frame: Option<u64>,
    /// The index the track's audio starts at.
    pub index: u8,
}

impl Track {
    /// The number of audio frames the track holds.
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

    /// The number of frames the pregap holds, when the disc gives one.
    pub fn pregap_frames(&self) -> u64 {
        match self.pregap_start_frame {
            Some(start) => self.start_frame.saturating_sub(start),
            None => 0,
        }
    }
}

/// The disc's table of contents.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Toc {
    /// The tracks, in the order the disc holds them.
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
    /// that carries a pregap owns it, so the track before it stops at the
    /// frame the pregap starts at.
    pub fn from_starts(starts: &[(u8, u64, Option<u64>, u8)], lead_out_frame: u64) -> Self {
        let mut tracks = Vec::with_capacity(starts.len());
        for (index, (number, start_frame, pregap_start_frame, index_point)) in starts.iter().enumerate() {
            let end_frame = match starts.get(index + 1) {
                Some((_, next_start, next_pregap, _)) => next_pregap
                    .unwrap_or(*next_start)
                    .saturating_sub(1),
                None => lead_out_frame.saturating_sub(1),
            };
            tracks.push(Track {
                number: *number,
                start_frame: *start_frame,
                end_frame: end_frame.max(*start_frame),
                pregap_start_frame: *pregap_start_frame,
                index: *index_point,
            });
        }
        Toc {
            tracks,
            lead_out_frame,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minute_second_frame_becomes_a_frame_number() {
        assert_eq!(msf_to_frame(0, 0, 0), 0);
        assert_eq!(msf_to_frame(0, 2, 0), 150);
        assert_eq!(msf_to_frame(1, 0, 0), 4500);
    }

    #[test]
    fn every_track_runs_until_the_next_one_starts() {
        let toc = Toc::from_starts(
            &[(1, 150, None, 1), (2, 150 + 75 * 10, None, 1)],
            150 + 75 * 20,
        );
        assert_eq!(toc.track(1).unwrap().frames(), 75 * 10);
        assert_eq!(toc.track(2).unwrap().frames(), 75 * 10);
        assert_eq!(toc.track(1).unwrap().duration_ms(), 10_000);
        assert_eq!(toc.total_frames(), 150 + 75 * 20);
    }

    #[test]
    fn the_last_track_runs_until_the_lead_out() {
        let toc = Toc::from_starts(&[(1, 150, None, 1)], 150 + 75 * 5);
        assert_eq!(toc.track(1).unwrap().end_frame, 150 + 75 * 5 - 1);
        assert_eq!(toc.track(1).unwrap().frames(), 75 * 5);
    }

    #[test]
    fn a_pregap_is_counted_from_its_own_start() {
        let toc = Toc::from_starts(&[(1, 150 + 75 * 2, Some(150), 1)], 150 + 75 * 10);
        assert_eq!(toc.track(1).unwrap().pregap_frames(), 75 * 2);
    }

    #[test]
    fn a_track_stops_where_the_next_tracks_pregap_starts() {
        let toc = Toc::from_starts(&[(1, 0, None, 1), (2, 300, Some(150), 1)], 450);
        assert_eq!(toc.track(1).unwrap().end_frame, 149);
        assert_eq!(toc.track(1).unwrap().frames(), 150);
        assert_eq!(toc.track(2).unwrap().pregap_frames(), 150);
        assert_eq!(toc.track(2).unwrap().frames(), 150);
    }
}
