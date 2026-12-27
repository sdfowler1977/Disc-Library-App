//! The standard MIDI file, read into the events it carries.
//!
//! A recorded control-surface session is kept as a standard MIDI file. The
//! reader takes the file apart into the channel messages the surface sent,
//! in the order the tracks carry them, so a recorded session can be replayed
//! against the mapping and fire the same actions the live surface fires.

use std::path::Path;

/// One event of a standard MIDI file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiFileEvent {
    /// The ticks the event falls on, measured from the start of its track.
    pub ticks: u32,
    /// The bytes the event carries on the wire.
    pub bytes: Vec<u8>,
}

/// A standard MIDI file read from disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiFile {
    /// The division the file's tracks are measured in.
    pub division: u16,
    /// The events the file carries, in the order the tracks carry them.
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
        let _format = reader.u16().ok_or("The MIDI file's header is cut short")?;
        let tracks = reader.u16().ok_or("The MIDI file's header is cut short")?;
        let division = reader.u16().ok_or("The MIDI file's header is cut short")?;
        reader.skip(header_length - 6);

        let mut events = Vec::new();
        for _ in 0..tracks {
            let kind = reader.chunk(4).ok_or("The MIDI file has no track chunk")?;
            if kind != b"MTrk" {
                let length = reader
                    .u32()
                    .ok_or("The MIDI file's chunk length is cut short")? as usize;
                reader.skip(length);
                continue;
            }
            let length = reader
                .u32()
                .ok_or("The MIDI file's track length is cut short")? as usize;
            let end = reader.at + length;
            if end > reader.bytes.len() {
                return Err("The MIDI file's track is cut short".into());
            }
            let mut ticks: u32 = 0;
            while reader.at < end {
                ticks = ticks
                    .checked_add(reader.varint().ok_or("The MIDI file's timing is cut short")?)
                    .ok_or("The MIDI file's timing runs past its track")?;
                let status = reader
                    .byte()
                    .ok_or("The MIDI file's track is cut short")?;
                match status {
                    0xFF => {
                        // A meta event carries the file's own bookkeeping
                        // and never reaches the surface.
                        reader.byte();
                        let length = reader.varint().ok_or("The MIDI file's track is cut short")?;
                        reader.skip(length as usize);
                    }
                    0xF0 | 0xF7 => {
                        let length = reader.varint().ok_or("The MIDI file's track is cut short")?;
                        reader.skip(length as usize);
                    }
                    status if status & 0x80 == 0 => {
                        // A running status: the status byte was carried by
                        // the message before this one.
                        return Err("The MIDI file carries a message without a status".into());
                    }
                    status => {
                        let kind = status & 0xF0;
                        let count = match kind {
                            0xC0 | 0xD0 => 1,
                            _ => 2,
                        };
                        let mut message = vec![status];
                        for _ in 0..count {
                            message.push(reader.byte().ok_or("The MIDI file's track is cut short")?);
                        }
                        events.push(MidiFileEvent { ticks, bytes: message });
                    }
                }
            }
            reader.at = end;
        }
        Ok(Self { division, events })
    }

    /// The bytes every event carries, in order.
    pub fn stream(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for event in &self.events {
            bytes.extend_from_slice(&event.bytes);
        }
        bytes
    }
}

/// A reader that walks the bytes of a standard MIDI file.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    /// The next bytes of the file, when there are that many left.
    fn chunk(&mut self, count: usize) -> Option<&[u8]> {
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

    /// Passes over the next bytes of the file.
    fn skip(&mut self, count: usize) {
        self.at = self.at.saturating_add(count);
    }
}

#[cfg(test)]
mod tests {
    use super::MidiFile;

    /// A standard MIDI file with one track carrying three channel messages.
    fn recorded() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MThd");
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&1u16.to_be_bytes());
        bytes.extend_from_slice(&96u16.to_be_bytes());
        bytes.extend_from_slice(b"MTrk");
        let mut track = Vec::new();
        track.push(0x00);
        track.extend_from_slice(&[0x90, 36, 100]);
        track.push(0x60);
        track.extend_from_slice(&[0x80, 36, 0]);
        track.push(0x00);
        track.extend_from_slice(&[0xB0, 74, 127]);
        bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&track);
        bytes
    }

    #[test]
    fn a_recorded_file_carries_its_channel_messages_in_order() {
        let file = MidiFile::parse(&recorded()).expect("the recorded file reads");
        assert_eq!(file.division, 96);
        assert_eq!(file.events.len(), 3);
        assert_eq!(file.events[0].bytes, vec![0x90, 36, 100]);
        assert_eq!(file.events[1].ticks, 96);
        assert_eq!(file.events[1].bytes, vec![0x80, 36, 0]);
        assert_eq!(file.events[2].bytes, vec![0xB0, 74, 127]);
        assert_eq!(file.stream(), vec![0x90, 36, 100, 0x80, 36, 0, 0xB0, 74, 127]);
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
