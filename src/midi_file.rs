//! The standard MIDI file, read into the events it carries.
//!
//! A recorded control-surface session is kept as a standard MIDI file. The
//! reader validates the file header and format, decodes channel messages
//! including running status, and preserves chronological timing across tracks
//! so a recorded session replays against the mapping in the exact order the
//! surface sent it.

use std::path::Path;

/// One event of a standard MIDI file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiFileEvent {
    /// The ticks the event falls on in the file's merged timeline.
    pub ticks: u32,
    /// The bytes the event carries on the wire.
    pub bytes: Vec<u8>,
}

/// A standard MIDI file read from disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiFile {
    /// The standard MIDI file format: 0 (single track), 1 (simultaneous
    /// tracks), or 2 (sequential tracks).
    pub format: u16,
    /// The division the file's tracks are measured in.
    pub division: u16,
    /// The events the file carries, in chronological order for its format.
    pub events: Vec<MidiFileEvent>,
}

impl MidiFile {
    /// Reads a standard MIDI file from a file on disk.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("The MIDI file could not be read: {error}"))?;
        Self::parse(&bytes)
    }

    /// Reads a standard MIDI file from the bytes it is stored in.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = Reader { bytes, at: 0 };
        let header = reader.chunk(4).ok_or("The MIDI file has no header chunk")?;
        if header != b"MThd" {
            return Err("The MIDI file does not start with a standard header".into());
        }
        let header_length = reader
            .u32()
            .ok_or("The MIDI file's header is cut short")? as usize;
        if header_length < 6 {
            return Err("The MIDI file's header is too short".into());
        }
        let format = reader.u16().ok_or("The MIDI file's header is cut short")?;
        let tracks = reader.u16().ok_or("The MIDI file's header is cut short")?;
        let division = reader.u16().ok_or("The MIDI file's header is cut short")?;
        if tracks == 0 {
            return Err("The MIDI file carries no tracks".into());
        }
        if division == 0 {
            return Err("The MIDI file's timing division is zero".into());
        }
        match format {
            0 => {
                if tracks != 1 {
                    return Err(format!(
                        "A format 0 MIDI file must carry exactly one track, found {tracks}"
                    ));
                }
            }
            1 | 2 => {}
            other => {
                return Err(format!("Unsupported MIDI file format {other}"));
            }
        }
        if reader.chunk(header_length - 6).is_none() {
            return Err("The MIDI file's header is cut short".into());
        }

        let mut indexed: Vec<(u32, u16, usize, MidiFileEvent)> = Vec::new();
        let mut tracks_read: u16 = 0;
        let mut track_base_ticks: u32 = 0;
        while tracks_read < tracks {
            let kind = reader.chunk(4).ok_or("The MIDI file has no track chunk")?;
            let length = reader
                .u32()
                .ok_or("The MIDI file's chunk length is cut short")? as usize;
            let track_bytes = reader
                .chunk(length)
                .ok_or("The MIDI file's track is cut short")?;
            if kind != b"MTrk" {
                continue;
            }
            let track_index = tracks_read;
            tracks_read += 1;

            let mut track_reader = Reader {
                bytes: track_bytes,
                at: 0,
            };
            let mut local_ticks: u32 = 0;
            let mut running_status: Option<u8> = None;
            let mut event_seq: usize = 0;
            while track_reader.at < track_reader.bytes.len() {
                let delta = track_reader
                    .varint()
                    .ok_or("The MIDI file's timing is cut short")?;
                local_ticks = local_ticks
                    .checked_add(delta)
                    .ok_or("The MIDI file's timing runs past its track")?;
                let first = track_reader
                    .byte()
                    .ok_or("The MIDI file's track is cut short")?;
                match first {
                    0xFF => {
                        // A meta event carries the file's own bookkeeping,
                        // cancels running status per SMF 1.0, and never
                        // reaches the surface.
                        running_status = None;
                        let _meta_type = track_reader
                            .byte()
                            .ok_or("The MIDI file's meta event is cut short")?;
                        let len = track_reader
                            .varint()
                            .ok_or("The MIDI file's meta event length is cut short")?
                            as usize;
                        if track_reader.chunk(len).is_none() {
                            return Err("The MIDI file's meta event is cut short".into());
                        }
                    }
                    0xF0 | 0xF7 => {
                        // Exclusive / escape events cancel running status.
                        running_status = None;
                        let len = track_reader
                            .varint()
                            .ok_or("The MIDI file's exclusive event length is cut short")?
                            as usize;
                        if track_reader.chunk(len).is_none() {
                            return Err("The MIDI file's exclusive event is cut short".into());
                        }
                    }
                    status if (0x80..=0xEF).contains(&status) => {
                        running_status = Some(status);
                        let count = channel_data_len(status);
                        let data = track_reader
                            .chunk(count)
                            .ok_or("The MIDI file's track is cut short")?;
                        if data.iter().any(|byte| *byte >= 0x80) {
                            return Err("The MIDI file carries an invalid data byte".into());
                        }
                        let mut message = Vec::with_capacity(1 + count);
                        message.push(status);
                        message.extend_from_slice(data);
                        let ticks = if format == 2 {
                            track_base_ticks
                                .checked_add(local_ticks)
                                .ok_or("The MIDI file's timing runs past its track")?
                        } else {
                            local_ticks
                        };
                        indexed.push((
                            ticks,
                            track_index,
                            event_seq,
                            MidiFileEvent {
                                ticks,
                                bytes: message,
                            },
                        ));
                        event_seq += 1;
                    }
                    data_byte if data_byte < 0x80 => {
                        let status = running_status
                            .ok_or("The MIDI file carries a message without a status")?;
                        let count = channel_data_len(status);
                        let mut message = Vec::with_capacity(1 + count);
                        message.push(status);
                        message.push(data_byte);
                        if count == 2 {
                            let second = track_reader
                                .byte()
                                .ok_or("The MIDI file's track is cut short")?;
                            if second >= 0x80 {
                                return Err("The MIDI file carries an invalid data byte".into());
                            }
                            message.push(second);
                        }
                        let ticks = if format == 2 {
                            track_base_ticks
                                .checked_add(local_ticks)
                                .ok_or("The MIDI file's timing runs past its track")?
                        } else {
                            local_ticks
                        };
                        indexed.push((
                            ticks,
                            track_index,
                            event_seq,
                            MidiFileEvent {
                                ticks,
                                bytes: message,
                            },
                        ));
                        event_seq += 1;
                    }
                    other => {
                        return Err(format!("Unsupported MIDI file status byte 0x{other:02X}"));
                    }
                }
            }
            if format == 2 {
                track_base_ticks = track_base_ticks
                    .checked_add(local_ticks)
                    .ok_or("The MIDI file's timing runs past its track")?;
            }
        }

        if format == 1 {
            indexed.sort_by_key(|(ticks, track_index, event_seq, _)| {
                (*ticks, *track_index, *event_seq)
            });
        }
        let events = indexed.into_iter().map(|(_, _, _, event)| event).collect();
        Ok(Self {
            format,
            division,
            events,
        })
    }

    /// The bytes every event carries, in chronological order.
    pub fn stream(&self) -> Vec<u8> {
        let total: usize = self.events.iter().map(|event| event.bytes.len()).sum();
        let mut bytes = Vec::with_capacity(total);
        for event in &self.events {
            bytes.extend_from_slice(&event.bytes);
        }
        bytes
    }
}

/// Number of data bytes carried by a channel voice status byte.
fn channel_data_len(status: u8) -> usize {
    match status & 0xF0 {
        0xC0 | 0xD0 => 1,
        _ => 2,
    }
}

/// A reader that walks the bytes of a standard MIDI file.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    /// The next bytes of the file, when there are that many left.
    fn chunk(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(count)?;
        if end > self.bytes.len() {
            return None;
        }
        let chunk = &self.bytes[self.at..end];
        self.at = end;
        Some(chunk)
    }

    /// The next byte of the file.
    fn byte(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    /// The next whole number of the file, most significant byte first.
    fn u16(&mut self) -> Option<u16> {
        let bytes = self.chunk(2)?;
        Some(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    /// The next length of the file, most significant byte first.
    fn u32(&mut self) -> Option<u32> {
        let bytes = self.chunk(4)?;
        Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// The next variable-length number of the file.
    fn varint(&mut self) -> Option<u32> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let byte = self.byte()?;
            value = (value << 7) | u32::from(byte & 0x7F);
            if byte & 0x80 == 0 {
                return Some(value);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::MidiFile;

    fn build_smf(format: u16, division: u16, tracks: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MThd");
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&format.to_be_bytes());
        bytes.extend_from_slice(&(tracks.len() as u16).to_be_bytes());
        bytes.extend_from_slice(&division.to_be_bytes());
        for track in tracks {
            bytes.extend_from_slice(b"MTrk");
            bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
            bytes.extend_from_slice(track);
        }
        bytes
    }

    /// A standard MIDI file with one track carrying three channel messages.
    fn recorded() -> Vec<u8> {
        let mut track = Vec::new();
        track.push(0x00);
        track.extend_from_slice(&[0x90, 36, 100]);
        track.push(0x60);
        track.extend_from_slice(&[0x80, 36, 0]);
        track.push(0x00);
        track.extend_from_slice(&[0xB0, 74, 127]);
        track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
        build_smf(0, 96, &[track])
    }

    #[test]
    fn a_recorded_file_carries_its_channel_messages_in_order() {
        let file = MidiFile::parse(&recorded()).expect("the recorded file reads");
        assert_eq!(file.format, 0);
        assert_eq!(file.division, 96);
        assert_eq!(file.events.len(), 3);
        assert_eq!(file.events[0].bytes, vec![0x90, 36, 100]);
        assert_eq!(file.events[1].ticks, 96);
        assert_eq!(file.events[1].bytes, vec![0x80, 36, 0]);
        assert_eq!(file.events[2].bytes, vec![0xB0, 74, 127]);
        assert_eq!(
            file.stream(),
            vec![0x90, 36, 100, 0x80, 36, 0, 0xB0, 74, 127]
        );
    }

    #[test]
    fn running_status_is_decoded_for_one_and_two_data_byte_messages() {
        let track = vec![
            0x00, 0x90, 36, 100, // Note On ch1
            0x10, 38, 90,        // Running status Note On ch1
            0x10, 0xC1, 5,       // Program Change ch2 (1 data byte)
            0x10, 6,             // Running status Program Change ch2
            0x00, 0xFF, 0x2F, 0x00,
        ];
        let file = MidiFile::parse(&build_smf(0, 96, &[track])).expect("running status parses");
        assert_eq!(file.events.len(), 4);
        assert_eq!(file.events[0].bytes, vec![0x90, 36, 100]);
        assert_eq!(file.events[1].ticks, 16);
        assert_eq!(file.events[1].bytes, vec![0x90, 38, 90]);
        assert_eq!(file.events[2].ticks, 32);
        assert_eq!(file.events[2].bytes, vec![0xC1, 5]);
        assert_eq!(file.events[3].ticks, 48);
        assert_eq!(file.events[3].bytes, vec![0xC1, 6]);
    }

    #[test]
    fn format_zero_with_multiple_tracks_and_unsupported_formats_are_refused() {
        let t0 = vec![0x00, 0xFF, 0x2F, 0x00];
        let t1 = vec![0x00, 0x90, 36, 100, 0x00, 0xFF, 0x2F, 0x00];
        let err = MidiFile::parse(&build_smf(0, 96, &[t0.clone(), t1.clone()])).unwrap_err();
        assert!(err.contains("format 0"), "{err}");

        let bad_fmt = MidiFile::parse(&build_smf(3, 96, &[t1])).unwrap_err();
        assert!(bad_fmt.contains("format 3"), "{bad_fmt}");
    }

    #[test]
    fn format_one_merges_simultaneous_tracks_in_chronological_tick_order() {
        let track0 = vec![
            0x30, 0x90, 36, 100, // tick 48
            0x30, 0x80, 36, 0,   // tick 96
            0x00, 0xFF, 0x2F, 0x00,
        ];
        let track1 = vec![
            0x18, 0xB0, 74, 127, // tick 24
            0x30, 0xC0, 5,       // tick 72
            0x00, 0xFF, 0x2F, 0x00,
        ];
        let file = MidiFile::parse(&build_smf(1, 96, &[track0, track1])).expect("format 1 parses");
        assert_eq!(file.format, 1);
        let ticks: Vec<u32> = file.events.iter().map(|e| e.ticks).collect();
        assert_eq!(ticks, vec![24, 48, 72, 96]);
        assert_eq!(file.events[0].bytes, vec![0xB0, 74, 127]);
        assert_eq!(file.events[1].bytes, vec![0x90, 36, 100]);
        assert_eq!(file.events[2].bytes, vec![0xC0, 5]);
        assert_eq!(file.events[3].bytes, vec![0x80, 36, 0]);
    }

    #[test]
    fn format_two_preserves_sequential_track_timing() {
        let track0 = vec![
            0x00, 0x90, 36, 100, // tick 0
            0x60, 0xFF, 0x2F, 0x00, // end of track at tick 96
        ];
        let track1 = vec![
            0x10, 0xB0, 74, 64, // tick 96 + 16 = 112
            0x00, 0xFF, 0x2F, 0x00,
        ];
        let file = MidiFile::parse(&build_smf(2, 96, &[track0, track1])).expect("format 2 parses");
        assert_eq!(file.format, 2);
        assert_eq!(file.events[0].ticks, 0);
        assert_eq!(file.events[1].ticks, 112);
    }

    #[test]
    fn meta_event_cancels_running_status_per_smf_spec() {
        let track = vec![
            0x00, 0x90, 36, 100,
            0x00, 0xFF, 0x01, 0x01, b'x', // meta text cancels running status
            0x00, 38, 90,                 // invalid without new status
            0x00, 0xFF, 0x2F, 0x00,
        ];
        assert!(MidiFile::parse(&build_smf(0, 96, &[track])).is_err());
    }

    #[test]
    fn a_file_that_is_not_a_standard_midi_file_is_refused() {
        let error = MidiFile::parse(b"not a midi file").unwrap_err();
        assert!(error.contains("standard header"), "{error}");
    }

    #[test]
    fn a_file_whose_track_is_cut_short_is_refused() {
        let mut bytes = recorded();
        bytes.truncate(bytes.len() - 2);
        let error = MidiFile::parse(&bytes).unwrap_err();
        assert!(!error.is_empty());
    }
}
