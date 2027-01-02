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

