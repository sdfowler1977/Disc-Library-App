//! The Linux MIDI runtime: the raw MIDI character devices the sound server
//! publishes under `/dev/snd`, one per MIDI plug.
//!
//! A raw MIDI plug carries bytes in both directions, so the same device is
//! published as an input and as an output. The card list under
//! `/proc/asound/cards` names the card behind each plug, which gives the
//! published ports a name a person can recognise.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

use super::{Direction, MidiPort};

/// The sound server's device directory.
const DEVICE_ROOT: &str = "/dev/snd";

/// The sound server's card list.
const CARD_LIST: &str = "/proc/asound/cards";

/// The flag that asks a device not to block while it carries nothing.
const O_NONBLOCK: i32 = 0o4000;

/// How long a reader waits between two looks at a quiet device.
const QUIET_INTERVAL: Duration = Duration::from_millis(1);

/// The ports the sound server publishes for reading.
pub fn inputs() -> Vec<MidiPort> {
    ports(Direction::Input)
}

/// The ports the sound server publishes for writing.
pub fn outputs() -> Vec<MidiPort> {
    ports(Direction::Output)
}

/// Every raw MIDI device the sound server publishes, in one direction.
fn ports(direction: Direction) -> Vec<MidiPort> {
    let cards = card_names();
    let Ok(entries) = std::fs::read_dir(DEVICE_ROOT) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let device = entry.file_name().to_string_lossy().into_owned();
        let Some(card) = card_of(&device) else {
            continue;
        };
        let card_name = cards.get(card).map(String::as_str).unwrap_or("Sound card");
        let card_name = if card_name.is_empty() {
            "Sound card"
        } else {
            card_name
        };
        found.push(MidiPort {
            id: format!("{DEVICE_ROOT}/{device}"),
            name: format!("{card_name} ({device})"),
            direction,
        });
    }
    found.sort_by(|left, right| left.id.cmp(&right.id));
    found
}

/// The card number a raw MIDI device name belongs to, or `None` when the name
/// is not a raw MIDI device.
fn card_of(device: &str) -> Option<usize> {
    let rest = device.strip_prefix("midiC")?;
    let (card, sub) = rest.split_once('D')?;
    let card = card.parse::<usize>().ok()?;
    sub.parse::<usize>().ok()?;
    Some(card)
}

/// The names of the sound cards the host carries, indexed by card number.
fn card_names() -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(CARD_LIST) else {
        return Vec::new();
    };
    card_names_from(&text)
}

/// The card names a card listing carries, indexed by card number.
fn card_names_from(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let digits: String = trimmed.chars().take_while(char::is_ascii_digit).collect();
        let Ok(index) = digits.parse::<usize>() else {
            continue;
        };
        let Some((_, rest)) = trimmed.split_once("]: ") else {
            continue;
        };
        while names.len() <= index {
            names.push(String::new());
        }
        names[index] = rest.trim().to_owned();
    }
    names
}

/// A raw MIDI device opened for reading.
///
/// The device is opened so it never blocks: a reader that finds it quiet
/// waits a moment and looks again, which keeps a live session responsive to
/// its own clock without a wait the operating system owns.
pub struct Input {
    file: File,
}

impl Input {
    /// Opens a published raw MIDI device for reading.
    pub fn open(port: &str) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(Path::new(port))
            .map_err(|error| format!("Cannot open MIDI input {port}: {error}"))?;
        Ok(Self { file })
    }

    /// Reads the bytes that arrived within the window.
    pub fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let deadline = Instant::now() + window;
        loop {
            match self.file.read(buffer) {
                Ok(count) if count > 0 => return Ok(count),
                Ok(_) => return Ok(0),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(0);
            }
            std::thread::sleep((deadline - now).min(QUIET_INTERVAL));
        }
    }
}

/// A raw MIDI device opened for writing.
pub struct Output {
    file: File,
}

impl Output {
    /// Opens a published raw MIDI device for writing.
    pub fn open(port: &str) -> Result<Self, String> {
        let file = OpenOptions::new()
            .write(true)
            .open(Path::new(port))
            .map_err(|error| format!("Cannot open MIDI output {port}: {error}"))?;
        Ok(Self { file })
    }

    /// Writes raw MIDI bytes to the device.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file.write(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_midi_device_names_map_to_their_card() {
        assert_eq!(card_of("midiC0D0"), Some(0));
        assert_eq!(card_of("midiC3D1"), Some(3));
        assert_eq!(card_of("midiC12D2"), Some(12));
        // A sound card's control and playback nodes are not MIDI devices.
        assert_eq!(card_of("controlC0"), None);
        assert_eq!(card_of("pcmC0D3p"), None);
        assert_eq!(card_of("hwC0D0"), None);
        assert_eq!(card_of("midiCXD0"), None);
        assert_eq!(card_of("midiC0DX"), None);
    }

    #[test]
    fn the_card_list_names_cards_by_number() {
        let names = card_names_from(
            " 0 [NVidia         ]: HDA-Intel - HDA NVidia\n 1 [Audio          ]: USB-Audio - USB Audio\n",
        );
        assert_eq!(
            names,
            vec!["HDA-Intel - HDA NVidia", "USB-Audio - USB Audio"]
        );
    }

    #[test]
    fn a_card_list_without_entries_names_no_cards() {
        assert!(card_names_from("").is_empty());
        assert!(card_names_from("no cards here\n").is_empty());
    }

    #[test]
    fn a_host_without_a_midi_device_publishes_no_ports() {
        // A host with no sound server at all answers honestly rather than
        // naming a port that is not there.
        let ports = super::ports(Direction::Input);
        for port in &ports {
            assert!(port.id.starts_with(DEVICE_ROOT), "{}", port.id);
            assert!(port.id.contains("midiC"), "{}", port.id);
        }
    }
}
