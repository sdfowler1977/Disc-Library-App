//! MIDI control-surface mapping for the studio and the library.
//!
//! A control surface is a MIDI device with pads, knobs and wheels. This
//! module turns the bytes such a device sends into studio and library
//! actions: it parses the incoming MIDI stream, matches every message against
//! the bindings of the active profile, learns a binding from the message a
//! person presses, and sends live feedback back to the device where the
//! device understands it.
//!
//! Everything here is product logic and sits above the operating system's
//! MIDI runtime, so a mapping behaves the same whether the messages arrive
//! from a device or from a recorded byte stream.
//!
//! Channels are numbered 1 to 16, the way a person counts them. A trigger
//! that names no channel matches every channel.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::hotkey_macros::Operation;

/// The marker the saved mapping carries.
pub const FORMAT_MARKER: &str = "midi-control";

/// The name of the saved mapping inside the product's data folder.
pub const STATE_FILE: &str = "midi-control.json";

/// Default duration a note echo stays lit before sending Note Off, in milliseconds.
pub const DEFAULT_NOTE_HOLD_MS: u64 = 120;

/// Default window MIDI learn listens for an incoming control message, in milliseconds.
pub const DEFAULT_LEARN_TIMEOUT_MS: u64 = 30_000;

/// A message a control surface sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidiMessage {
    /// A key or pad pressed.
    NoteOn {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The key or pad, 0 to 127.
        note: u8,
        /// The force of the press, 0 to 127.
        velocity: u8,
    },
    /// A key or pad released.
    NoteOff {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The key or pad, 0 to 127.
        note: u8,
        /// The force of the release, 0 to 127.
        velocity: u8,
    },
    /// A knob, fader or wheel moved.
    ControlChange {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The controller the message belongs to, 0 to 127.
        controller: u8,
        /// The position, 0 to 127.
        value: u8,
    },
    /// A program selected on the device.
    ProgramChange {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The program, 0 to 127.
        program: u8,
    },
    /// The pitch wheel moved.
    PitchBend {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The position, 0 to 16383 with the centre at 8192.
        value: u16,
    },
    /// Pressure applied to the whole channel.
    ChannelPressure {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The pressure, 0 to 127.
        value: u8,
    },
    /// Pressure applied to one key.
    PolyPressure {
        /// The channel the message belongs to, 1 to 16.
        channel: u8,
        /// The key, 0 to 127.
        note: u8,
        /// The pressure, 0 to 127.
        value: u8,
    },
    /// A message that belongs to the device rather than to a channel.
    System(SystemEvent),
}

/// A message that belongs to the device rather than to a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemEvent {
    /// The transport started.
    Start,
    /// The transport stopped.
    Stop,
    /// The transport resumed.
    Continue,
    /// The clock ticked.
    Clock,
    /// The device asked to restart.
    Reset,
    /// The device reported that it is alive.
    ActiveSensing,
    /// The playhead moved, counted in beats.
    SongPosition(u16),
    /// A song was selected.
    SongSelect(u8),
}

impl SystemEvent {
    /// The name the event carries in a trigger and in the saved mapping.
    pub fn name(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Continue => "continue",
            Self::Clock => "clock",
            Self::Reset => "reset",
            Self::ActiveSensing => "active_sensing",
            Self::SongPosition(_) => "song_position",
            Self::SongSelect(_) => "song_select",
        }
    }

    /// The event a name carries.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "start" => Some(Self::Start),
            "stop" => Some(Self::Stop),
            "continue" => Some(Self::Continue),
            "clock" => Some(Self::Clock),
            "reset" => Some(Self::Reset),
            "active_sensing" => Some(Self::ActiveSensing),
            "song_position" => Some(Self::SongPosition(0)),
            "song_select" => Some(Self::SongSelect(0)),
            _ => None,
        }
    }
}

/// Turns the bytes a port carries into messages.
///
/// The reader keeps the running status a device established, so a stream that
/// omits repeated status bytes is read the way the device meant it, and it
/// carries real-time messages that travel between the bytes of another
/// message.
#[derive(Default)]
pub struct MidiStream {
    pending: Vec<u8>,
    cursor: usize,
    running_status: Option<u8>,
    in_sysex: bool,
}

impl MidiStream {
    /// A reader with nothing buffered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes and returns the messages they carry.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<MidiMessage> {
        self.pending.extend_from_slice(bytes);
        let mut messages = Vec::new();
        loop {
            if self.in_sysex {
                // Emit any interleaved real-time messages inside the exclusive
                // block, then consume through 0xF7 (or up to a new status byte).
                while self.cursor < self.pending.len() {
                    let byte = self.pending[self.cursor];
                    if byte >= 0xF8 {
                        if let Some(event) = real_time_event(byte) {
                            messages.push(MidiMessage::System(event));
                        }
                        self.cursor += 1;
                    } else if byte == 0xF7 {
                        self.in_sysex = false;
                        self.cursor += 1;
                        break;
                    } else if byte >= 0x80 {
                        // A new non-realtime status terminates an unclosed SysEx.
                        self.in_sysex = false;
                        break;
                    } else {
                        self.cursor += 1;
                    }
                }
                if self.in_sysex {
                    break;
                }
            }
            while self.cursor < self.pending.len() {
                let byte = self.pending[self.cursor];
                if byte < 0xF8 {
                    break;
                }
                if let Some(event) = real_time_event(byte) {
                    messages.push(MidiMessage::System(event));
                }
                self.cursor += 1;
            }
            if self.cursor >= self.pending.len() {
                break;
            }
            let status = self.pending[self.cursor];
            if status >= 0xF0 {
                // System-common messages (0xF0..=0xF7) cancel running status per MIDI 1.0.
                self.running_status = None;
                match status {
                    0xF0 => {
                        self.in_sysex = true;
                        self.cursor += 1;
                    }
                    0xF1 | 0xF2 | 0xF3 => {
                        let count = system_common_data(status);
                        match self.take_data_after(self.cursor + 1, count, &mut messages) {
                            DataTake::Ready {
                                data, next_cursor, ..
                            } => {
                                self.cursor = next_cursor;
                                if status == 0xF2 {
                                    let position = ((data[1] as u16) << 7) | data[0] as u16;
                                    messages.push(MidiMessage::System(SystemEvent::SongPosition(
                                        position,
                                    )));
                                } else if status == 0xF3 {
                                    messages.push(MidiMessage::System(SystemEvent::SongSelect(
                                        data[0],
                                    )));
                                }
                            }
                            DataTake::Interrupted(next_status_at) => {
                                self.cursor = next_status_at;
                            }
                            DataTake::NeedMore => break,
                        }
                    }
                    // Zero-data system-common / undefined status bytes (0xF4, 0xF5,
                    // 0xF6 Tune Request, stray 0xF7) consume the status byte without
                    // stalling subsequent parsing.
                    _ => {
                        self.cursor += 1;
                    }
                }
                continue;
            }
            if status < 0x80 {
                // A data byte with no status of its own: apply the active running status.
                let Some(running) = self.running_status else {
                    self.cursor += 1;
                    continue;
                };
                let count = channel_data_len(running);
                match self.take_data_after(self.cursor, count, &mut messages) {
                    DataTake::Ready {
                        data,
                        len,
                        next_cursor,
                    } => {
                        self.cursor = next_cursor;
                        decode(running, &data[..len], &mut messages);
                    }
                    DataTake::Interrupted(next_status_at) => {
                        self.cursor = next_status_at;
                    }
                    DataTake::NeedMore => break,
                }
                continue;
            }
            let count = channel_data_len(status);
            self.running_status = Some(status);
            match self.take_data_after(self.cursor + 1, count, &mut messages) {
                DataTake::Ready {
                    data,
                    len,
                    next_cursor,
                } => {
                    self.cursor = next_cursor;
                    decode(status, &data[..len], &mut messages);
                }
                DataTake::Interrupted(next_status_at) => {
                    self.cursor = next_status_at;
                }
                DataTake::NeedMore => break,
            }
        }
        // Compact once per push: clear when fully consumed, or keep only the
        // unconsumed non-realtime tail bytes (interleaved real-time bytes in an
        // incomplete message were already emitted above).
        if self.cursor >= self.pending.len() {
            self.pending.clear();
            self.cursor = 0;
        } else {
            let mut write = 0usize;
            for read in self.cursor..self.pending.len() {
                let byte = self.pending[read];
                if byte < 0xF8 {
                    self.pending[write] = byte;
                    write += 1;
                }
            }
            self.pending.truncate(write);
            self.cursor = 0;
        }
        messages
    }

    /// Scans `count` 7-bit data bytes starting at `start`, emitting any
    /// interleaved real-time bytes (`>= 0xF8`). Leaves the status byte intact
    /// if more bytes are needed, or reports the index of an interrupting status
    /// byte (`0x80..=0xF7`).
    fn take_data_after(
        &self,
        start: usize,
        count: usize,
        messages: &mut Vec<MidiMessage>,
    ) -> DataTake {
        let mut data = [0u8; 2];
        let mut len = 0usize;
        let mut index = start;
        while index < self.pending.len() {
            let byte = self.pending[index];
            if byte >= 0xF8 {
                if let Some(event) = real_time_event(byte) {
                    messages.push(MidiMessage::System(event));
                }
                index += 1;
                continue;
            }
            if byte >= 0x80 {
                return DataTake::Interrupted(index);
            }
            data[len] = byte;
            len += 1;
            index += 1;
            if len == count {
                return DataTake::Ready {
                    data,
                    len,
                    next_cursor: index,
                };
            }
        }
        DataTake::NeedMore
    }
}

/// Result of attempting to read the data bytes of a pending MIDI message.
enum DataTake {
    Ready {
        data: [u8; 2],
        len: usize,
        next_cursor: usize,
    },
    Interrupted(usize),
    NeedMore,
}

/// The number of data bytes a channel-voice status carries.
fn channel_data_len(status: u8) -> usize {
    match status & 0xF0 {
        0xC0 | 0xD0 => 1,
        _ => 2,
    }
}

/// The real-time event a byte carries.
fn real_time_event(byte: u8) -> Option<SystemEvent> {
    match byte {
        0xF8 => Some(SystemEvent::Clock),
        0xFA => Some(SystemEvent::Start),
        0xFB => Some(SystemEvent::Continue),
        0xFC => Some(SystemEvent::Stop),
        0xFE => Some(SystemEvent::ActiveSensing),
        0xFF => Some(SystemEvent::Reset),
        _ => None,
    }
}

/// The number of data bytes a system-common message carries.
fn system_common_data(status: u8) -> usize {
    match status {
        0xF1 => 1,
        0xF2 => 2,
        0xF3 => 1,
        _ => 0,
    }
}

/// Turns a status byte and its data bytes into a message.
fn decode(status: u8, data: &[u8], messages: &mut Vec<MidiMessage>) {
    let channel = (status & 0x0F) + 1;
    let first = data.first().copied().unwrap_or(0);
    let second = data.get(1).copied().unwrap_or(0);
    let message = match status & 0xF0 {
        0x80 => MidiMessage::NoteOff {
            channel,
            note: first,
            velocity: second,
        },
        0x90 => {
            // A note-on that carries no force is a release.
            if second == 0 {
                MidiMessage::NoteOff {
                    channel,
                    note: first,
                    velocity: 0,
                }
            } else {
                MidiMessage::NoteOn {
                    channel,
                    note: first,
                    velocity: second,
                }
            }
        }
        0xA0 => MidiMessage::PolyPressure {
            channel,
            note: first,
            value: second,
        },
        0xB0 => MidiMessage::ControlChange {
            channel,
            controller: first,
            value: second,
        },
        0xC0 => MidiMessage::ProgramChange {
            channel,
            program: first,
        },
        0xD0 => MidiMessage::ChannelPressure {
            channel,
            value: first,
        },
        0xE0 => MidiMessage::PitchBend {
            channel,
            value: ((second as u16) << 7) | first as u16,
        },
        _ => return,
    };
    messages.push(message);
}

/// What fires an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidiTrigger {
    /// A pad pressed. The velocity is the lowest force that fires.
    Note {
        /// The channel the press belongs to, or any channel.
        channel: Option<u8>,
        /// The key or pad, 0 to 127.
        note: u8,
        /// The lowest force that fires, or any force.
        velocity: Option<u8>,
    },
    /// A knob moved, optionally pinned to one position.
    Control {
        /// The channel the message belongs to, or any channel.
        channel: Option<u8>,
        /// The controller, 0 to 127.
        controller: u8,
        /// The position that fires, or any position.
        value: Option<u8>,
    },
    /// A program selected, optionally pinned to one program.
    Program {
        /// The channel the message belongs to, or any channel.
        channel: Option<u8>,
        /// The program that fires, or any program.
        program: Option<u8>,
    },
    /// The pitch wheel moved, optionally pinned to one position.
    PitchBend {
        /// The channel the message belongs to, or any channel.
        channel: Option<u8>,
        /// The position that fires, or any position.
        value: Option<u16>,
    },
    /// Pressure applied, optionally pinned to one value.
    Pressure {
        /// The channel the message belongs to, or any channel.
        channel: Option<u8>,
        /// The pressure that fires, or any pressure.
        value: Option<u8>,
    },
    /// A device-level event.
    System(SystemEvent),
}

impl MidiTrigger {
    /// Whether the message fires this trigger.
    pub fn matches(&self, message: &MidiMessage) -> bool {
        match (self, message) {
            (
                Self::Note {
                    channel,
                    note,
                    velocity,
                },
                MidiMessage::NoteOn {
                    channel: sent,
                    note: sent_note,
                    velocity: sent_velocity,
                },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && *note == *sent_note
                    && velocity.is_none_or(|wanted| *sent_velocity >= wanted)
            }
            (
                Self::Control {
                    channel,
                    controller,
                    value,
                },
                MidiMessage::ControlChange {
                    channel: sent,
                    controller: sent_controller,
                    value: sent_value,
                },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && *controller == *sent_controller
                    && value.is_none_or(|wanted| wanted == *sent_value)
            }
            (
                Self::Program { channel, program },
                MidiMessage::ProgramChange {
                    channel: sent,
                    program: sent_program,
                },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && program.is_none_or(|wanted| wanted == *sent_program)
            }
            (
                Self::PitchBend { channel, value },
                MidiMessage::PitchBend {
                    channel: sent,
                    value: sent_value,
                },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && value.is_none_or(|wanted| wanted == *sent_value)
            }
            (
                Self::Pressure { channel, value },
                MidiMessage::ChannelPressure {
                    channel: sent,
                    value: sent_value,
                },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && value.is_none_or(|wanted| wanted == *sent_value)
            }
            (Self::System(wanted), MidiMessage::System(sent)) => wanted == sent,
            _ => false,
        }
    }

    /// The trigger the message itself carries, used when a binding is learned.
    ///
    /// A release carries the same trigger as the press it ends, so a binding
    /// learned from either fires on the press.
    pub fn of(message: &MidiMessage) -> Self {
        match message {
            MidiMessage::NoteOn { channel, note, .. } => Self::Note {
                channel: Some(*channel),
                note: *note,
                velocity: None,
            },
            MidiMessage::NoteOff { channel, note, .. } => Self::Note {
                channel: Some(*channel),
                note: *note,
                velocity: None,
            },
            MidiMessage::ControlChange {
                channel,
                controller,
                ..
            } => Self::Control {
                channel: Some(*channel),
                controller: *controller,
                value: None,
            },
            MidiMessage::ProgramChange { channel, program } => Self::Program {
                channel: Some(*channel),
                program: Some(*program),
            },
            MidiMessage::PitchBend { channel, .. } => Self::PitchBend {
                channel: Some(*channel),
                value: None,
            },
            MidiMessage::ChannelPressure { channel, .. } => Self::Pressure {
                channel: Some(*channel),
                value: None,
            },
            MidiMessage::PolyPressure { channel, note, .. } => Self::Note {
                channel: Some(*channel),
                note: *note,
                velocity: None,
            },
            MidiMessage::System(event) => Self::System(*event),
        }
    }

    /// The name the trigger carries in the saved mapping.
    pub fn text(&self) -> String {
        match self {
            Self::Note {
                channel,
                note,
                velocity,
            } => {
                let mut text = format!("note:{note}");
                if let Some(channel) = channel {
                    text.push('@');
                    text.push_str(&channel.to_string());
                }
                if let Some(velocity) = velocity {
                    text.push('/');
                    text.push_str(&velocity.to_string());
                }
                text
            }
            Self::Control {
                channel,
                controller,
                value,
            } => {
                let mut text = format!("cc:{controller}");
                if let Some(channel) = channel {
                    text.push('@');
                    text.push_str(&channel.to_string());
                }
                if let Some(value) = value {
                    text.push('=');
                    text.push_str(&value.to_string());
                }
                text
            }
            Self::Program { channel, program } => {
                let mut text = match program {
                    Some(program) => format!("prog:{program}"),
                    None => "prog:*".to_owned(),
                };
                if let Some(channel) = channel {
                    text.push('@');
                    text.push_str(&channel.to_string());
                }
                text
            }
            Self::PitchBend { channel, value } => {
                let mut text = match value {
                    Some(value) => format!("bend:{value}"),
                    None => "bend:*".to_owned(),
                };
                if let Some(channel) = channel {
                    text.push('@');
                    text.push_str(&channel.to_string());
                }
                text
            }
            Self::Pressure { channel, value } => {
                let mut text = match value {
                    Some(value) => format!("press:{value}"),
                    None => "press:*".to_owned(),
                };
                if let Some(channel) = channel {
                    text.push('@');
                    text.push_str(&channel.to_string());
                }
                text
            }
            Self::System(SystemEvent::SongPosition(position)) => {
                format!("sys:song_position={position}")
            }
            Self::System(SystemEvent::SongSelect(song)) => {
                format!("sys:song_select={song}")
            }
            Self::System(event) => format!("sys:{}", event.name()),
        }
    }

    /// The trigger a name carries.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        let (head, rest) = text.split_once(':')?;
        let (selector, tail) = match rest.split_once('@') {
            Some((selector, tail)) => (selector, Some(tail)),
            None => (rest, None),
        };
        let channel = match tail {
            Some(tail) => {
                let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
                let channel = digits.parse::<u8>().ok()?;
                if channel == 0 || channel > 16 {
                    return None;
                }
                Some(channel)
            }
            None => None,
        };
        // The value the trigger carries may sit behind the channel.
        let (selector, extra) = match tail
            .and_then(|tail| tail.split_once(|character| character == '/' || character == '='))
        {
            Some((_, extra)) => (selector, Some(extra)),
            None => match selector.split_once('=') {
                Some((selector, extra)) => (selector, Some(extra)),
                None => match selector.split_once('/') {
                    Some((selector, extra)) => (selector, Some(extra)),
                    None => (selector, None),
                },
            },
        };
        match head {
            "note" => {
                let note = selector.parse::<u8>().ok()?;
                if note > 127 {
                    return None;
                }
                let velocity = match extra {
                    Some(extra) => {
                        let velocity = extra.parse::<u8>().ok()?;
                        if velocity > 127 {
                            return None;
                        }
                        Some(velocity)
                    }
                    None => None,
                };
                Some(Self::Note {
                    channel,
                    note,
                    velocity,
                })
            }
            "cc" => {
                let controller = selector.parse::<u8>().ok()?;
                if controller > 127 {
                    return None;
                }
                let value = match extra {
                    Some(extra) => {
                        let value = extra.parse::<u8>().ok()?;
                        if value > 127 {
                            return None;
                        }
                        Some(value)
                    }
                    None => None,
                };
                Some(Self::Control {
                    channel,
                    controller,
                    value,
                })
            }
            "prog" => {
                let program = if selector == "*" {
                    None
                } else {
                    let program = selector.parse::<u8>().ok()?;
                    if program > 127 {
                        return None;
                    }
                    Some(program)
                };
                Some(Self::Program { channel, program })
            }
            "bend" => {
                let value = if selector == "*" {
                    None
                } else {
                    let value = selector.parse::<u16>().ok()?;
                    if value > 16383 {
                        return None;
                    }
                    Some(value)
                };
                Some(Self::PitchBend { channel, value })
            }
            "press" => {
                let value = if selector == "*" {
                    None
                } else {
                    let value = selector.parse::<u8>().ok()?;
                    if value > 127 {
                        return None;
                    }
                    Some(value)
                };
                Some(Self::Pressure { channel, value })
            }
            "sys" => {
                if channel.is_some() {
                    return None;
                }
                match selector {
                    "song_position" => {
                        let position = match extra {
                            Some(extra) => {
                                let position = extra.parse::<u16>().ok()?;
                                if position > 16383 {
                                    return None;
                                }
                                position
                            }
                            None => 0,
                        };
                        Some(Self::System(SystemEvent::SongPosition(position)))
                    }
                    "song_select" => {
                        let song = match extra {
                            Some(extra) => {
                                let song = extra.parse::<u8>().ok()?;
                                if song > 127 {
                                    return None;
                                }
                                song
                            }
                            None => 0,
                        };
                        Some(Self::System(SystemEvent::SongSelect(song)))
                    }
                    other => {
                        if extra.is_some() {
                            return None;
                        }
                        SystemEvent::from_name(other).map(Self::System)
                    }
                }
            }
            _ => None,
        }
    }
}

impl fmt::Display for MidiTrigger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text())
    }
}

/// A studio or library action a control surface can fire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MidiAction {
    /// An action the studio runs. The vocabulary is the one the hotkey
    /// bindings and the macro steps share, so a pad and a keystroke drive the
    /// studio the same way and the two cannot drift apart.
    Studio(Operation),
    /// An action the library runs.
    Library(LibraryAction),
    /// An action the mapping itself runs.
    Surface(SurfaceAction),
}

/// An action the library runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryAction {
    /// Rescan the library and reconcile the catalog with it.
    Scan {
        /// The folder the scan reads. An empty folder reads the folder the
        /// host is configured with.
        root: String,
    },
    /// Report on the catalog the library holds.
    Report,
    /// Report the catalog's state.
    Status,
    /// Save a file into the library.
    Save {
        /// The file that is copied into the library.
        source: String,
        /// The folder the copy lands in. An empty folder lands the copy in
        /// the folder the host is configured with.
        destination: String,
    },
    /// Recover the catalog from its journal.
    Recover,
}

/// An action the mapping itself runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfaceAction {
    /// Make a profile the active one.
    ActivateProfile {
        /// The profile that becomes active.
        name: String,
    },
    /// Make the profile after the active one the active one.
    NextProfile,
    /// Make the profile before the active one the active one.
    PreviousProfile,
}

impl LibraryAction {
    /// The name the action carries in the saved mapping.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Scan { .. } => "library_scan",
            Self::Report => "library_report",
            Self::Status => "library_status",
            Self::Save { .. } => "library_save",
            Self::Recover => "library_recover",
        }
    }

    /// Every action the library offers.
    pub fn catalog() -> Vec<LibraryAction> {
        vec![
            Self::Scan {
                root: String::new(),
            },
            Self::Report,
            Self::Status,
            Self::Save {
                source: String::new(),
                destination: String::new(),
            },
            Self::Recover,
        ]
    }

    /// The action a saved document carries.
    ///
    /// A document that names no library action carries none, and the caller
    /// reads it as another kind of action.
    pub fn from_json(value: &Value) -> Result<Option<Self>, String> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let text = |name: &str| {
            value
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        Ok(match kind {
            "library_scan" => Some(Self::Scan { root: text("root") }),
            "library_report" => Some(Self::Report),
            "library_status" => Some(Self::Status),
            "library_save" => Some(Self::Save {
                source: text("source"),
                destination: text("destination"),
            }),
            "library_recover" => Some(Self::Recover),
            _ => None,
        })
    }

    /// The document the action carries in the saved mapping.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Scan { root } => json!({ "kind": self.name(), "root": root }),
            Self::Report | Self::Status | Self::Recover => json!({ "kind": self.name() }),
            Self::Save {
                source,
                destination,
            } => json!({
                "kind": self.name(),
                "source": source,
                "destination": destination,
            }),
        }
    }
}

impl SurfaceAction {
    /// The name the action carries in the saved mapping.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ActivateProfile { .. } => "activate_profile",
            Self::NextProfile => "next_profile",
            Self::PreviousProfile => "previous_profile",
        }
    }

    /// Every action the mapping itself offers.
    pub fn catalog() -> Vec<SurfaceAction> {
        vec![
            Self::ActivateProfile {
                name: String::new(),
            },
            Self::NextProfile,
            Self::PreviousProfile,
        ]
    }
}

impl MidiAction {
    /// The name the action carries in the saved mapping.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Studio(operation) => operation.name(),
            Self::Library(action) => action.name(),
            Self::Surface(action) => action.name(),
        }
    }

    /// Whether the mapping itself runs this action rather than the studio or
    /// the library.
    pub fn is_surface(&self) -> bool {
        matches!(self, Self::Surface(_))
    }

    /// Every action the mapping offers, with the arguments each one carries.
    pub fn catalog() -> Vec<MidiAction> {
        let mut actions: Vec<MidiAction> = Operation::catalog()
            .into_iter()
            .map(MidiAction::Studio)
            .collect();
        actions.extend(
            LibraryAction::catalog()
                .into_iter()
                .map(MidiAction::Library),
        );
        actions.extend(
            SurfaceAction::catalog()
                .into_iter()
                .map(MidiAction::Surface),
        );
        actions
    }

    /// The action a saved document carries.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or("The action needs a kind")?;
        if let Some(action) = LibraryAction::from_json(value)? {
            return Ok(Self::Library(action));
        }
        if let Some(action) = SurfaceAction::catalog()
            .into_iter()
            .find(|action| action.name() == kind)
        {
            return Ok(Self::Surface(match action {
                SurfaceAction::ActivateProfile { .. } => SurfaceAction::ActivateProfile {
                    name: value
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("The action needs a name")?
                        .to_owned(),
                },
                other => other,
            }));
        }
        Ok(Self::Studio(Operation::from_json(value)?))
    }

    /// The action a text form names.
    ///
    /// The text is the action's name followed by the arguments it carries,
    /// separated by colons: `switch_scene:Studio One`, `library_scan:/media`,
    /// `activate_profile:Live`. An action that takes no argument is named
    /// on its own.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("The action needs a name".to_owned());
        }
        let (name, rest) = match text.split_once(':') {
            Some((name, rest)) => (name.trim(), rest.trim()),
            None => (text, ""),
        };
        Ok(match name {
            "switch_scene" => Self::Studio(Operation::SwitchScene {
                scene: rest.to_owned(),
            }),
            "toggle_source_mute" => Self::Studio(Operation::ToggleSourceMute),
            "flush_replay_buffer" => Self::Studio(Operation::FlushReplayBuffer),
            "toggle_recording" => Self::Studio(Operation::ToggleRecording),
            "toggle_streaming" => Self::Studio(Operation::ToggleStreaming),
            "add_chapter_marker" => Self::Studio(Operation::AddChapterMarker {
                label: rest.to_owned(),
            }),
            "split_recording" => Self::Studio(Operation::SplitRecording),
            "run_macro" => Self::Studio(Operation::RunMacro {
                name: rest.to_owned(),
            }),
            "library_scan" => Self::Library(LibraryAction::Scan {
                root: rest.to_owned(),
            }),
            "library_report" => Self::Library(LibraryAction::Report),
            "library_status" => Self::Library(LibraryAction::Status),
            "library_save" => {
                let (source, destination) = match rest.split_once(':') {
                    Some((source, destination)) => (source.trim(), destination.trim()),
                    None => (rest, ""),
                };
                Self::Library(LibraryAction::Save {
                    source: source.to_owned(),
                    destination: destination.to_owned(),
                })
            }
            "library_recover" => Self::Library(LibraryAction::Recover),
            "activate_profile" => Self::Surface(SurfaceAction::ActivateProfile {
                name: rest.to_owned(),
            }),
            "next_profile" => Self::Surface(SurfaceAction::NextProfile),
            "previous_profile" => Self::Surface(SurfaceAction::PreviousProfile),
            other => return Err(format!("Unknown action {other}")),
        })
    }

    /// The document the action carries in the saved mapping.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Studio(operation) => operation.to_json(),
            Self::Library(action) => action.to_json(),
            Self::Surface(action) => {
                let mut document = json!({ "kind": action.name() });
                if let SurfaceAction::ActivateProfile { name } = action {
                    document
                        .as_object_mut()
                        .expect("the action document is an object")
                        .insert("name".to_owned(), json!(name));
                }
                document
            }
        }
    }
}

/// One trigger and the action it fires.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiBinding {
    /// What fires the action.
    pub trigger: MidiTrigger,
    /// The action that fires.
    pub action: MidiAction,
}

impl MidiBinding {
    /// The binding a saved document carries.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let trigger = value
            .get("trigger")
            .and_then(Value::as_str)
            .ok_or("The binding needs a trigger")?;
        let trigger =
            MidiTrigger::parse(trigger).ok_or_else(|| format!("Unknown trigger {trigger}"))?;
        let action = value.get("action").ok_or("The binding needs an action")?;
        Ok(Self {
            trigger,
            action: MidiAction::from_json(action)?,
        })
    }

    /// The document the binding carries in the saved mapping.
    pub fn to_json(&self) -> Value {
        json!({ "trigger": self.trigger.text(), "action": self.action.to_json() })
    }
}

/// A named set of bindings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiProfile {
    /// The profile's name.
    pub name: String,
    /// The bindings the profile carries.
    pub bindings: Vec<MidiBinding>,
}

impl MidiProfile {
    /// A profile with no bindings.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            bindings: Vec::new(),
        }
    }

    /// The profile a saved document carries.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .ok_or("The profile needs a name")?;
        let mut bindings = Vec::new();
        if let Some(list) = value.get("bindings").and_then(Value::as_array) {
            for entry in list {
                bindings.push(MidiBinding::from_json(entry)?);
            }
        }
        Ok(Self {
            name: name.to_owned(),
            bindings,
        })
    }

    /// The document the profile carries in the saved mapping.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "bindings": self.bindings.iter().map(MidiBinding::to_json).collect::<Vec<_>>(),
        })
    }
}

/// The colours a device shows for each state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedbackColors {
    /// The colour shown while the surface waits.
    pub idle: [u8; 3],
    /// The colour shown when an action fires.
    pub fired: [u8; 3],
    /// The colour shown while a binding is being learned.
    pub learning: [u8; 3],
}

impl Default for FeedbackColors {
    fn default() -> Self {
        Self {
            idle: [0, 0, 0],
            fired: [0, 127, 0],
            learning: [127, 127, 0],
        }
    }
}

/// How the device is told what happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedbackSettings {
    /// Whether the device is told at all.
    pub enabled: bool,
    /// Whether the device's lights carry the state colour.
    pub lights: bool,
    /// How long a note echo stays lit before sending Note Off, in milliseconds.
    pub note_hold_ms: u64,
    /// The colours each state uses.
    pub colors: FeedbackColors,
}

impl Default for FeedbackSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            lights: true,
            note_hold_ms: DEFAULT_NOTE_HOLD_MS,
            colors: FeedbackColors::default(),
        }
    }
}

/// A message the surface sends back to the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackEvent {
    /// A pad lit for a moment.
    Note {
        /// The channel the pad belongs to, 1 to 16.
        channel: u8,
        /// The pad, 0 to 127.
        note: u8,
        /// The force of the light, 0 to 127.
        velocity: u8,
        /// How long the pad stays lit, in milliseconds.
        hold_ms: u64,
    },
    /// A knob or fader moved to a position.
    Control {
        /// The channel the controller belongs to, 1 to 16.
        channel: u8,
        /// The controller, 0 to 127.
        controller: u8,
        /// The position, 0 to 127.
        value: u8,
    },
    /// A program selected on the device.
    Program {
        /// The channel the program belongs to, 1 to 16.
        channel: u8,
        /// The program, 0 to 127.
        program: u8,
    },
}

impl FeedbackEvent {
    /// The bytes the event carries on the wire.
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Note {
                channel,
                note,
                velocity,
                ..
            } => {
                let channel = (*channel).clamp(1, 16);
                vec![0x90 | (channel - 1), *note, *velocity]
            }
            Self::Control {
                channel,
                controller,
                value,
            } => {
                let channel = (*channel).clamp(1, 16);
                vec![0xB0 | (channel - 1), *controller, *value]
            }
            Self::Program { channel, program } => {
                let channel = (*channel).clamp(1, 16);
                vec![0xC0 | (channel - 1), *program]
            }
        }
    }

    /// The Note Off bytes that end a lit pad after `hold_ms`, if this event is a note.
    pub fn note_off_bytes(&self) -> Option<Vec<u8>> {
        match self {
            Self::Note { channel, note, .. } => {
                let channel = (*channel).clamp(1, 16);
                Some(vec![0x80 | (channel - 1), *note, 0])
            }
            _ => None,
        }
    }
}

/// The controller a device reads the red part of its light from.
pub const LIGHT_RED: u8 = 16;
/// The controller a device reads the green part of its light from.
pub const LIGHT_GREEN: u8 = 17;
/// The controller a device reads the blue part of its light from.
pub const LIGHT_BLUE: u8 = 18;

/// The colour events a state colour produces.
fn light_events(channel: u8, color: [u8; 3]) -> Vec<FeedbackEvent> {
    vec![
        FeedbackEvent::Control {
            channel,
            controller: LIGHT_RED,
            value: color[0],
        },
        FeedbackEvent::Control {
            channel,
            controller: LIGHT_GREEN,
            value: color[1],
        },
        FeedbackEvent::Control {
            channel,
            controller: LIGHT_BLUE,
            value: color[2],
        },
    ]
}

/// A binding waiting for the message that creates it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnRequest {
    /// The profile the learned binding joins.
    pub profile: String,
    /// The action the learned binding fires.
    pub action: MidiAction,
}

impl LearnRequest {
    /// The request the saved document carries.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let profile = value
            .get("profile")
            .and_then(Value::as_str)
            .ok_or("The learn request needs a profile")?;
        let action = value
            .get("action")
            .ok_or("The learn request needs an action")?;
        Ok(Self {
            profile: profile.to_owned(),
            action: MidiAction::from_json(action)?,
        })
    }

    /// The document the request carries in the saved mapping.
    pub fn to_json(&self) -> Value {
        json!({
            "profile": self.profile,
            "action": self.action.to_json(),
        })
    }
}

/// A binding that fired.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FiredAction {
    /// The profile the binding belongs to.
    pub profile: String,
    /// The trigger that fired.
    pub trigger: MidiTrigger,
    /// The action it fired.
    pub action: MidiAction,
}

/// What one message produced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// The actions the message fired.
    pub fired: Vec<FiredAction>,
    /// The bindings the message learned.
    pub learned: Vec<MidiBinding>,
    /// The feedback the device should show.
    pub feedback: Vec<FeedbackEvent>,
}

/// The mapping a control surface drives.
#[derive(Clone, Debug, Default)]
pub struct MidiEngine {
    profiles: Vec<MidiProfile>,
    active: Option<String>,
    learn: Option<LearnRequest>,
    feedback: FeedbackSettings,
}

impl MidiEngine {
    /// An engine with no profiles.
    pub fn new() -> Self {
        Self::default()
    }

    /// The profiles the engine carries.
    pub fn profiles(&self) -> &[MidiProfile] {
        &self.profiles
    }

    /// The name of the active profile.
    pub fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// The profile the active name names.
    pub fn active_profile(&self) -> Option<&MidiProfile> {
        let name = self.active.as_deref()?;
        self.profiles.iter().find(|profile| profile.name == name)
    }

    /// The profile the name names.
    pub fn profile(&self, name: &str) -> Option<&MidiProfile> {
        self.profiles.iter().find(|profile| profile.name == name)
    }

    /// The profile the name names, ready to be changed.
    pub fn profile_mut(&mut self, name: &str) -> Option<&mut MidiProfile> {
        self.profiles
            .iter_mut()
            .find(|profile| profile.name == name)
    }

    /// Makes the named profile the active one.
    pub fn activate(&mut self, name: &str) -> Result<(), String> {
        if !self.profiles.iter().any(|profile| profile.name == name) {
            return Err(format!("Unknown profile {name}"));
        }
        self.active = Some(name.to_owned());
        Ok(())
    }

    /// Adds a profile, replacing one that already carries the name.
    pub fn put_profile(&mut self, profile: MidiProfile) {
        match self
            .profiles
            .iter_mut()
            .find(|held| held.name == profile.name)
        {
            Some(held) => *held = profile,
            None => self.profiles.push(profile),
        }
        if self.active.is_none() {
            self.active = self.profiles.first().map(|profile| profile.name.clone());
        }
    }

    /// Removes the named profile.
    pub fn remove_profile(&mut self, name: &str) -> Result<(), String> {
        let index = self
            .profiles
            .iter()
            .position(|profile| profile.name == name)
            .ok_or_else(|| format!("Unknown profile {name}"))?;
        self.profiles.remove(index);
        if self.active.as_deref() == Some(name) {
            self.active = self.profiles.first().map(|profile| profile.name.clone());
        }
        Ok(())
    }

    /// Makes the profile after the active one the active one.
    pub fn next_profile(&mut self) {
        self.step_profile(1);
    }

    /// Makes the profile before the active one the active one.
    pub fn previous_profile(&mut self) {
        self.step_profile(-1);
    }

    /// Moves the active profile by the given number of places.
    fn step_profile(&mut self, step: isize) {
        if self.profiles.is_empty() {
            return;
        }
        let current = self
            .active
            .as_deref()
            .and_then(|name| {
                self.profiles
                    .iter()
                    .position(|profile| profile.name == name)
            })
            .unwrap_or(0) as isize;
        let count = self.profiles.len() as isize;
        let next = ((current + step) % count + count) % count;
        self.active = Some(self.profiles[next as usize].name.clone());
    }

    /// The binding waiting for a message.
    pub fn learning(&self) -> Option<&LearnRequest> {
        self.learn.as_ref()
    }

    /// Arms the engine to learn a binding for the action.
    pub fn learn(&mut self, profile: &str, action: MidiAction) -> Result<(), String> {
        if !self.profiles.iter().any(|held| held.name == profile) {
            return Err(format!("Unknown profile {profile}"));
        }
        self.learn = Some(LearnRequest {
            profile: profile.to_owned(),
            action,
        });
        Ok(())
    }

    /// Gives up the binding that was waiting for a message.
    pub fn cancel_learn(&mut self) -> bool {
        self.learn.take().is_some()
    }

    /// How the device is told what happened.
    pub fn feedback(&self) -> FeedbackSettings {
        self.feedback
    }

    /// Sets how the device is told what happened.
    pub fn set_feedback(&mut self, feedback: FeedbackSettings) {
        self.feedback = feedback;
    }

    /// Reads one message and reports what it produced.
    ///
    /// A message that arrives while a binding is being learned becomes that
    /// binding instead of firing an action.
    pub fn handle(&mut self, message: &MidiMessage) -> Outcome {
        let mut outcome = Outcome::default();
        if let Some(request) = self.learn.clone() {
            let trigger = MidiTrigger::of(message);
            self.learn = None;
            let binding = MidiBinding {
                trigger,
                action: request.action.clone(),
            };
            let Some(profile) = self.profile_mut(&request.profile) else {
                return outcome;
            };
            profile
                .bindings
                .retain(|held| held.trigger != binding.trigger);
            profile.bindings.push(binding.clone());
            outcome.learned.push(binding);
            outcome
                .feedback
                .extend(self.light_feedback(FeedbackState::Idle));
            return outcome;
        }
        let Some(profile) = self.active_profile() else {
            return outcome;
        };
        let name = profile.name.clone();
        let hits: Vec<MidiBinding> = profile
            .bindings
            .iter()
            .filter(|binding| binding.trigger.matches(message))
            .cloned()
            .collect();
        for binding in hits {
            if let MidiAction::Surface(action) = &binding.action {
                self.apply_surface(action);
            }
            outcome.fired.push(FiredAction {
                profile: name.clone(),
                trigger: binding.trigger,
                action: binding.action.clone(),
            });
            outcome
                .feedback
                .extend(self.echo_feedback(&binding.trigger, message));
        }
        if !outcome.fired.is_empty() {
            outcome
                .feedback
                .extend(self.light_feedback(FeedbackState::Fired));
        }
        outcome
    }

    /// Runs an action the mapping itself owns.
    fn apply_surface(&mut self, action: &SurfaceAction) {
        match action {
            SurfaceAction::ActivateProfile { name } => {
                let _ = self.activate(name);
            }
            SurfaceAction::NextProfile => self.next_profile(),
            SurfaceAction::PreviousProfile => self.previous_profile(),
        }
    }

    /// The feedback that echoes the message back to the device.
    fn echo_feedback(&self, trigger: &MidiTrigger, message: &MidiMessage) -> Vec<FeedbackEvent> {
        if !self.feedback.enabled {
            return Vec::new();
        }
        match (trigger, message) {
            (MidiTrigger::Note { channel, .. }, MidiMessage::NoteOn { note, velocity, .. }) => {
                let channel = channel.unwrap_or(1).clamp(1, 16);
                vec![FeedbackEvent::Note {
                    channel,
                    note: *note,
                    velocity: *velocity,
                    hold_ms: self.feedback.note_hold_ms,
                }]
            }
            (
                MidiTrigger::Control {
                    channel,
                    controller,
                    ..
                },
                MidiMessage::ControlChange { value, .. },
            ) => {
                let channel = channel.unwrap_or(1).clamp(1, 16);
                vec![FeedbackEvent::Control {
                    channel,
                    controller: *controller,
                    value: *value,
                }]
            }
            (MidiTrigger::Program { channel, .. }, MidiMessage::ProgramChange { program, .. }) => {
                let channel = channel.unwrap_or(1).clamp(1, 16);
                vec![FeedbackEvent::Program {
                    channel,
                    program: *program,
                }]
            }
            _ => Vec::new(),
        }
    }

    /// The feedback that shows a state on the device's lights.
    fn light_feedback(&self, state: FeedbackState) -> Vec<FeedbackEvent> {
        if !self.feedback.enabled || !self.feedback.lights {
            return Vec::new();
        }
        let color = match state {
            FeedbackState::Idle => self.feedback.colors.idle,
            FeedbackState::Fired => self.feedback.colors.fired,
            FeedbackState::Learning => self.feedback.colors.learning,
        };
        light_events(1, color)
    }

    /// The feedback that shows the armed learning state.
    pub fn learning_feedback(&self) -> Vec<FeedbackEvent> {
        self.light_feedback(FeedbackState::Learning)
    }

    /// The feedback that returns the device's lights to the idle state.
    pub fn idle_feedback(&self) -> Vec<FeedbackEvent> {
        self.light_feedback(FeedbackState::Idle)
    }
}

/// The state a device's lights show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeedbackState {
    /// The surface waits.
    Idle,
    /// An action fired.
    Fired,
    /// A binding is being learned.
    Learning,
}

/// The saved mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiControl {
    /// The profiles the user has.
    pub profiles: Vec<MidiProfile>,
    /// The name of the active profile.
    pub active: String,
    /// How the device is told what happened.
    pub feedback: FeedbackSettings,
    /// The binding waiting for the message that creates it.
    ///
    /// The request is saved with the mapping so a learn that starts in one
    /// command is answered by the next one the surface sends.
    pub learning: Option<LearnRequest>,
}

impl Default for MidiControl {
    fn default() -> Self {
        Self {
            profiles: Vec::new(),
            active: String::new(),
            feedback: FeedbackSettings::default(),
            learning: None,
        }
    }
}

impl MidiControl {
    /// The saved mapping as the engine that runs it.
    pub fn engine(&self) -> MidiEngine {
        let mut engine = MidiEngine::new();
        engine.set_feedback(self.feedback);
        for profile in &self.profiles {
            engine.put_profile(profile.clone());
        }
        if !self.active.is_empty() && engine.profile(&self.active).is_some() {
            let _ = engine.activate(&self.active);
        }
        if let Some(request) = &self.learning {
            let _ = engine.learn(&request.profile, request.action.clone());
        }
        engine
    }

    /// The saved mapping as the document that carries it.
    pub fn to_json(&self) -> Value {
        json!({
            "format": FORMAT_MARKER,
            "active": self.active,
            "feedback": {
                "enabled": self.feedback.enabled,
                "lights": self.feedback.lights,
                "note_hold_ms": self.feedback.note_hold_ms,
                "colors": {
                    "idle": self.feedback.colors.idle,
                    "fired": self.feedback.colors.fired,
                    "learning": self.feedback.colors.learning,
                },
            },
            "learning": self.learning.as_ref().map(LearnRequest::to_json),
            "profiles": self.profiles.iter().map(MidiProfile::to_json).collect::<Vec<_>>(),
        })
    }

    /// The saved mapping a document carries.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let mut profiles = Vec::new();
        if let Some(list) = value.get("profiles").and_then(Value::as_array) {
            for entry in list {
                profiles.push(MidiProfile::from_json(entry)?);
            }
        }
        let feedback = value.get("feedback");
        let color = |name: &str, fallback: [u8; 3]| -> [u8; 3] {
            let Some(list) = feedback
                .and_then(|held| held.get("colors"))
                .and_then(|held| held.get(name))
                .and_then(Value::as_array)
            else {
                return fallback;
            };
            let mut parts = [0u8; 3];
            for (index, slot) in parts.iter_mut().enumerate() {
                *slot = list
                    .get(index)
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .min(127) as u8;
            }
            parts
        };
        let fallback = FeedbackColors::default();
        let feedback = FeedbackSettings {
            enabled: feedback
                .and_then(|held| held.get("enabled"))
                .and_then(Value::as_bool)
                .unwrap_or(true),
            lights: feedback
                .and_then(|held| held.get("lights"))
                .and_then(Value::as_bool)
                .unwrap_or(true),
            note_hold_ms: feedback
                .and_then(|held| held.get("note_hold_ms"))
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_NOTE_HOLD_MS),
            colors: FeedbackColors {
                idle: color("idle", fallback.idle),
                fired: color("fired", fallback.fired),
                learning: color("learning", fallback.learning),
            },
        };
        let active = value
            .get("active")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let learning = match value.get("learning").filter(|held| !held.is_null()) {
            Some(held) => Some(LearnRequest::from_json(held)?),
            None => None,
        };
        Ok(Self {
            profiles,
            active,
            feedback,
            learning,
        })
    }

    /// Reads the saved mapping, reporting an empty mapping when the file is
    /// not there yet.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(format!("Cannot read the saved mapping: {error}")),
        };
        let value: Value = serde_json::from_str(&text)
            .map_err(|error| format!("The saved mapping is not readable: {error}"))?;
        Self::from_json(&value)
    }

    /// Writes the saved mapping, replacing the previous file only once the
    /// new one is complete.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|error| format!("The saved mapping cannot be written: {error}"))?;
        let parent = path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(parent)
            .map_err(|error| format!("Cannot create the data folder: {error}"))?;
        let part = part_path(path);
        fs::write(&part, text.as_bytes())
            .map_err(|error| format!("Cannot write the saved mapping: {error}"))?;
        fs::rename(&part, path)
            .map_err(|error| format!("Cannot replace the saved mapping: {error}"))?;
        Ok(())
    }
}

/// The part file a save writes before it replaces the saved mapping.
fn part_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "midi-control.json".to_owned());
    path.with_file_name(format!("{name}.{}.part", std::process::id()))
}

/// Applies the actions a control surface fires.
pub trait ActionSink {
    /// Applies one action and reports what it did.
    fn apply(&mut self, action: &MidiAction) -> Result<Value, String>;
}

/// The live studio a control surface drives.
///
/// The bridge implements this for the studio running in its process, so a
/// pad reaches the same scene switch, mute and recording controls a
/// keystroke reaches.
pub trait StudioActions {
    /// Runs one studio action against the request context and reports what
    /// it did.
    fn run(
        &self,
        operation: &crate::hotkey_macros::Operation,
        context: &Value,
    ) -> Result<Value, String>;
}

/// The settings one control-surface operation runs under.
pub struct OperationContext<'a> {
    /// Where the saved mapping lives.
    pub path: &'a Path,
    /// The port the surface sends from.
    pub input: Option<&'a str>,
    /// The port the surface receives on.
    pub output: Option<&'a str>,
    /// Whether the host tells the surface what happened. The saved mapping
    /// carries the same switch; the host's own switch wins over it.
    pub feedback: Option<bool>,
    /// Optional runtime override for note echo hold duration in milliseconds.
    pub note_hold_ms: Option<u64>,
    /// Optional runtime override for MIDI learn listen timeout in milliseconds.
    pub learn_timeout_ms: Option<u64>,
    /// The profile the surface starts on. The host names it; the mapping
    /// carries the profile that was active last time.
    pub profile: Option<&'a str>,
    /// Applies the actions a message fires.
    pub sink: &'a mut dyn ActionSink,
}

/// Runs one control-surface operation.
///
/// The operation reaches every surface of the mapping: the ports the host
/// publishes, the profiles the user has, the bindings inside them, the
/// binding that is being learned, the live feedback the device shows, and the
/// actions a message fires.
pub fn operation(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let action = request
        .get("action")
        .and_then(Value::as_str)
        .ok_or("The request needs an action")?;
    match action {
        "devices" => Ok(devices()),
        "state" => Ok(MidiControl::load(context.path)?.to_json()),
        "profiles" => Ok(profiles(&MidiControl::load(context.path)?)),
        "actions" => Ok(actions()),
        "profile_save" => profile_save(request, context),
        "profile_delete" => profile_delete(request, context),
        "profile_activate" => profile_activate(request, context),
        "profile_export" => profile_export(request, context),
        "profile_import" => profile_import(request, context),
        "bind" => bind(request, context),
        "unbind" => unbind(request, context),
        "learn_start" => learn_start(request, context),
        "learn_cancel" => learn_cancel(context),
        "feedback" => feedback(request, context),
        "run" => run(request, context),
        "listen" => listen(request, context),
        other => Err(format!("Unknown action {other}")),
    }
}

/// The actions and triggers the mapping offers.
fn actions() -> Value {
    json!({
        "actions": action_catalog(),
        "triggers": trigger_catalog(),
    })
}

/// The ports the host publishes.
fn devices() -> Value {
    let inputs = disc_os_ffi::midi::ports(disc_os_ffi::midi::Direction::Input);
    let outputs = disc_os_ffi::midi::ports(disc_os_ffi::midi::Direction::Output);
    json!({
        "inputs": inputs
            .iter()
            .map(|port| json!({ "id": port.id, "name": port.name }))
            .collect::<Vec<_>>(),
        "outputs": outputs
            .iter()
            .map(|port| json!({ "id": port.id, "name": port.name }))
            .collect::<Vec<_>>(),
    })
}

/// The profiles the saved mapping carries.
fn profiles(saved: &MidiControl) -> Value {
    json!({
        "active": saved.active,
        "profiles": saved.profiles.iter().map(MidiProfile::to_json).collect::<Vec<_>>(),
    })
}

/// The name of the profile a request works on.
///
/// The request names one first, then the profile the host starts the
/// surface on, then the profile the mapping made active, then the first
/// profile there is.
fn profile_name(
    request: &Value,
    saved: &MidiControl,
    preferred: Option<&str>,
) -> Result<String, String> {
    if let Some(name) = request.get("profile").and_then(Value::as_str) {
        return Ok(name.to_owned());
    }
    if let Some(name) = preferred.map(str::trim).filter(|name| !name.is_empty()) {
        return Ok(name.to_owned());
    }
    if !saved.active.is_empty() {
        return Ok(saved.active.clone());
    }
    saved
        .profiles
        .first()
        .map(|profile| profile.name.clone())
        .ok_or_else(|| "No profile exists yet".to_owned())
}

/// The engine that runs the saved mapping under the host's choice of
/// profile.
///
/// The host names the profile the surface starts on; the mapping's own
/// active profile answers when the host names none.
fn engine_for(saved: &MidiControl, preferred: Option<&str>) -> MidiEngine {
    let mut engine = saved.engine();
    if let Some(name) = preferred.map(str::trim).filter(|name| !name.is_empty()) {
        if engine.profile(name).is_some() {
            let _ = engine.activate(name);
        }
    }
    engine
}

/// Creates or updates a profile.
///
/// When called with only a profile `name` (neither a full `profile` document
/// nor an explicit `bindings` list), an existing profile keeps all of its
/// saved bindings intact rather than being overwritten with an empty list.
fn profile_save(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or("The request needs a profile name")?;
    let mut saved = MidiControl::load(context.path)?;
    let profile = match request.get("profile") {
        Some(document) if document.is_object() => MidiProfile::from_json(document)?,
        Some(_) => return Err("The profile document must be an object".into()),
        None => {
            if let Some(list) = request.get("bindings").and_then(Value::as_array) {
                let mut profile = MidiProfile::new(name);
                for entry in list {
                    profile.bindings.push(MidiBinding::from_json(entry)?);
                }
                profile
            } else if let Some(existing) = saved.profiles.iter().find(|held| held.name == name) {
                existing.clone()
            } else {
                MidiProfile::new(name)
            }
        }
    };
    let mut engine = engine_for(&saved, context.profile);
    engine.put_profile(profile.clone());
    saved.profiles = engine.profiles().to_vec();
    if saved.active.is_empty() {
        saved.active = profile.name.clone();
    }
    saved.save(context.path)?;
    Ok(json!({ "profile": profile.to_json(), "active": saved.active }))
}

/// Removes a profile.
fn profile_delete(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .ok_or("The request needs a profile name")?;
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    engine.remove_profile(name)?;
    saved.profiles = engine.profiles().to_vec();
    saved.active = engine.active().unwrap_or_default().to_owned();
    saved.save(context.path)?;
    Ok(json!({ "removed": name, "active": saved.active }))
}

/// Makes a profile the active one.
fn profile_activate(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .ok_or("The request needs a profile name")?;
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    engine.activate(name)?;
    saved.active = name.to_owned();
    saved.save(context.path)?;
    Ok(json!({ "active": saved.active }))
}

/// Writes one profile to a file.
fn profile_export(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .ok_or("The request needs a profile name")?;
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .ok_or("The request needs a path")?;
    let saved = MidiControl::load(context.path)?;
    let profile = saved
        .profiles
        .iter()
        .find(|profile| profile.name == name)
        .ok_or_else(|| format!("Unknown profile {name}"))?;
    let document = json!({
        "format": FORMAT_MARKER,
        "profile": profile.to_json(),
    });
    let text = serde_json::to_string_pretty(&document)
        .map_err(|error| format!("The profile cannot be written: {error}"))?;
    let path = PathBuf::from(path);
    if path.exists() {
        return Err("The export path already exists".into());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Cannot create the export folder: {error}"))?;
    }
    fs::write(&path, text.as_bytes())
        .map_err(|error| format!("Cannot write the exported profile: {error}"))?;
    Ok(json!({ "exported": name, "path": path.display().to_string() }))
}

/// Reads a profile from a file and keeps it.
fn profile_import(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let path = request
        .get("path")
        .and_then(Value::as_str)
        .ok_or("The request needs a path")?;
    let text = fs::read_to_string(path)
        .map_err(|error| format!("Cannot read the imported profile: {error}"))?;
    let document: Value = serde_json::from_str(&text)
        .map_err(|error| format!("The imported profile is not readable: {error}"))?;
    let profile = match document.get("profile") {
        Some(profile) => MidiProfile::from_json(profile)?,
        None => MidiProfile::from_json(&document)?,
    };
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    engine.put_profile(profile.clone());
    saved.profiles = engine.profiles().to_vec();
    if saved.active.is_empty() {
        saved.active = profile.name.clone();
    }
    saved.save(context.path)?;
    Ok(json!({ "profile": profile.to_json(), "active": saved.active }))
}

/// Adds a binding to a profile.
fn bind(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let trigger = request
        .get("trigger")
        .and_then(Value::as_str)
        .ok_or("The request needs a trigger")?;
    let trigger =
        MidiTrigger::parse(trigger).ok_or_else(|| format!("Unknown trigger {trigger}"))?;
    let action = target_action(request)?;
    let mut saved = MidiControl::load(context.path)?;
    let name = profile_name(request, &saved, context.profile)?;
    let mut engine = engine_for(&saved, context.profile);
    if engine.profile(&name).is_none() {
        engine.put_profile(MidiProfile::new(&name));
    }
    let profile = engine
        .profile_mut(&name)
        .ok_or_else(|| format!("Unknown profile {name}"))?;
    profile.bindings.retain(|held| held.trigger != trigger);
    profile.bindings.push(MidiBinding {
        trigger,
        action: action.clone(),
    });
    saved.profiles = engine.profiles().to_vec();
    saved.save(context.path)?;
    Ok(json!({ "profile": name, "binding": MidiBinding { trigger, action }.to_json() }))
}

/// The action a request binds a trigger to.
///
/// The request names the action as a document or as the text form the
/// surface's field carries.
fn target_action(request: &Value) -> Result<MidiAction, String> {
    match request.get("target") {
        Some(Value::String(text)) => MidiAction::from_text(text),
        Some(document) => MidiAction::from_json(document),
        None => Err("The request needs a target action".to_owned()),
    }
}

/// Removes a binding from a profile.
fn unbind(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let trigger = request
        .get("trigger")
        .and_then(Value::as_str)
        .ok_or("The request needs a trigger")?;
    let trigger =
        MidiTrigger::parse(trigger).ok_or_else(|| format!("Unknown trigger {trigger}"))?;
    let mut saved = MidiControl::load(context.path)?;
    let name = profile_name(request, &saved, context.profile)?;
    let mut engine = engine_for(&saved, context.profile);
    let profile = engine
        .profile_mut(&name)
        .ok_or_else(|| format!("Unknown profile {name}"))?;
    let before = profile.bindings.len();
    profile.bindings.retain(|held| held.trigger != trigger);
    if profile.bindings.len() == before {
        return Err(format!(
            "The profile {name} carries no binding for {trigger}"
        ));
    }
    saved.profiles = engine.profiles().to_vec();
    saved.save(context.path)?;
    Ok(json!({ "profile": name, "removed": trigger.text() }))
}

/// Reads an optional non-negative millisecond value from a JSON request field.
fn optional_non_negative_ms(request: &Value, key: &str) -> Result<Option<u64>, String> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a non-negative whole number")),
    }
}

/// Reads an optional positive millisecond value from a JSON request field.
fn optional_positive_ms(request: &Value, key: &str) -> Result<Option<u64>, String> {
    let Some(ms) = optional_non_negative_ms(request, key)? else {
        return Ok(None);
    };
    if ms == 0 {
        return Err(format!("{key} must be greater than zero"));
    }
    Ok(Some(ms))
}

/// Arms the mapping to learn a binding and emits learning feedback.
fn learn_start(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let action = target_action(request)?;
    let requested_timeout = optional_positive_ms(request, "learn_timeout_ms")?;
    if let Some(0) = context.learn_timeout_ms {
        return Err("learn_timeout_ms must be greater than zero".into());
    }
    let learn_timeout_ms = requested_timeout
        .or(context.learn_timeout_ms)
        .unwrap_or(DEFAULT_LEARN_TIMEOUT_MS);
    let mut saved = MidiControl::load(context.path)?;
    let name = profile_name(request, &saved, context.profile)?;
    let mut engine = engine_for(&saved, context.profile);
    if let Some(enabled) = context.feedback {
        let mut settings = engine.feedback();
        settings.enabled = settings.enabled && enabled;
        engine.set_feedback(settings);
    }
    if engine.profile(&name).is_none() {
        engine.put_profile(MidiProfile::new(&name));
        saved.profiles = engine.profiles().to_vec();
        saved.save(context.path)?;
    }
    engine.learn(&name, action.clone())?;
    saved.learning = Some(LearnRequest {
        profile: name.clone(),
        action: action.clone(),
    });
    saved.save(context.path)?;
    let events = engine.learning_feedback();
    let mut queue = FeedbackQueue::default();
    let mut output = open_feedback_output(context.output, !events.is_empty())?;
    let mut out_ref = output.as_mut().map(|port| port as &mut dyn FeedbackOut);
    queue.emit(&events, &mut out_ref, Instant::now())?;
    Ok(json!({
        "profile": name,
        "learning": action.to_json(),
        "learn_timeout_ms": learn_timeout_ms,
        "feedback": queue.transmitted,
    }))
}

/// Gives up the binding that was waiting for a message and restores idle lights.
fn learn_cancel(context: &mut OperationContext<'_>) -> Result<Value, String> {
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    if let Some(enabled) = context.feedback {
        let mut settings = engine.feedback();
        settings.enabled = settings.enabled && enabled;
        engine.set_feedback(settings);
    }
    let cancelled = engine.cancel_learn() || saved.learning.is_some();
    saved.learning = None;
    saved.save(context.path)?;
    let mut queue = FeedbackQueue::default();
    if cancelled {
        let events = engine.idle_feedback();
        let mut output = open_feedback_output(context.output, !events.is_empty())?;
        let mut out_ref = output.as_mut().map(|port| port as &mut dyn FeedbackOut);
        queue.emit(&events, &mut out_ref, Instant::now())?;
    }
    Ok(json!({
        "cancelled": cancelled,
        "feedback": queue.transmitted,
    }))
}

/// Sets how the device is told what happened.
fn feedback(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let mut saved = MidiControl::load(context.path)?;
    if let Some(enabled) = request.get("enabled").and_then(Value::as_bool) {
        saved.feedback.enabled = enabled;
    }
    if let Some(lights) = request.get("lights").and_then(Value::as_bool) {
        saved.feedback.lights = lights;
    }
    if let Some(note_hold_ms) = optional_non_negative_ms(request, "note_hold_ms")? {
        saved.feedback.note_hold_ms = note_hold_ms;
    }
    if let Some(colors) = request.get("colors").and_then(Value::as_object) {
        let read = |name: &str, fallback: [u8; 3]| -> [u8; 3] {
            let Some(list) = colors.get(name).and_then(Value::as_array) else {
                return fallback;
            };
            let mut parts = [0u8; 3];
            for (index, slot) in parts.iter_mut().enumerate() {
                *slot = list
                    .get(index)
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .min(127) as u8;
            }
            parts
        };
        saved.feedback.colors = FeedbackColors {
            idle: read("idle", saved.feedback.colors.idle),
            fired: read("fired", saved.feedback.colors.fired),
            learning: read("learning", saved.feedback.colors.learning),
        };
    }
    saved.save(context.path)?;
    Ok(json!({
        "enabled": saved.feedback.enabled,
        "lights": saved.feedback.lights,
        "note_hold_ms": saved.feedback.note_hold_ms,
        "colors": {
            "idle": saved.feedback.colors.idle,
            "fired": saved.feedback.colors.fired,
            "learning": saved.feedback.colors.learning,
        },
    }))
}

/// Reads one message through the mapping and reports what it produced.
fn run(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    let requested_hold = optional_non_negative_ms(request, "note_hold_ms")?;
    let mut settings = engine.feedback();
    if let Some(enabled) = context.feedback {
        settings.enabled = settings.enabled && enabled;
    }
    if let Some(hold_ms) = requested_hold.or(context.note_hold_ms) {
        settings.note_hold_ms = hold_ms;
    }
    engine.set_feedback(settings);
    let bytes = message_bytes(request)?;
    let mut stream = MidiStream::new();
    let messages = stream.push(&bytes);
    let mut fired = Vec::new();
    let mut learned = Vec::new();
    let mut output = open_feedback_output(context.output, engine.feedback().enabled)?;
    let has_live_output = output.is_some();
    let mut out_ref = output.as_mut().map(|port| port as &mut dyn FeedbackOut);
    let mut queue = FeedbackQueue::default();
    for message in &messages {
        let outcome = engine.handle(message);
        for action in &outcome.fired {
            let result = apply_action(context, action)?;
            fired.push(json!({
                "profile": action.profile,
                "trigger": action.trigger.text(),
                "action": action.action.to_json(),
                "result": result,
            }));
        }
        for binding in &outcome.learned {
            learned.push(binding.to_json());
        }
        queue.emit(&outcome.feedback, &mut out_ref, Instant::now())?;
    }
    if !learned.is_empty() {
        saved.profiles = engine.profiles().to_vec();
        // The message that answered the learn consumed it, so the next
        // message the surface sends fires the binding it produced.
        saved.learning = None;
        saved.save(context.path)?;
    }
    queue.flush_all(&mut out_ref, has_live_output)?;
    Ok(json!({
        "messages": messages.len(),
        "fired": fired,
        "learned": learned,
        "note_hold_ms": engine.feedback().note_hold_ms,
        "feedback": queue.transmitted,
    }))
}

/// The bytes a request carries.
///
/// A request names a recorded session, a list of bytes or a described
/// message. A recorded session is a standard MIDI file; its messages are
/// read in the order the file carries them.
fn message_bytes(request: &Value) -> Result<Vec<u8>, String> {
    if let Some(path) = request.get("path").and_then(Value::as_str) {
        let path = path.trim();
        if !path.is_empty() {
            let file = crate::midi_file::MidiFile::from_path(Path::new(path))?;
            return Ok(file.stream());
        }
    }
    if let Some(list) = request.get("bytes").and_then(Value::as_array) {
        let mut bytes = Vec::with_capacity(list.len());
        for entry in list {
            let byte = entry.as_u64().ok_or("Every byte must be a whole number")?;
            // The array is the wire stream, so it carries the status bytes
            // a message starts with.
            if byte > 255 {
                return Err("A MIDI byte must be between 0 and 255".into());
            }
            bytes.push(byte as u8);
        }
        return Ok(bytes);
    }
    if let Some(text) = request.get("bytes").and_then(Value::as_str) {
        let mut bytes = Vec::new();
        for part in text.split(|character: char| {
            character == ',' || character == ' ' || character == '\t' || character == '\n'
        }) {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let byte = part
                .parse::<u8>()
                .map_err(|_| format!("{part:?} is not a MIDI byte"))?;
            bytes.push(byte);
        }
        if bytes.is_empty() {
            return Err("The request carries no MIDI bytes".into());
        }
        return Ok(bytes);
    }
    if let Some(message) = request.get("message") {
        return Ok(message_to_bytes(message)?);
    }
    Err("The request needs bytes or a message".into())
}

/// The bytes a described message carries on the wire.
fn message_to_bytes(message: &Value) -> Result<Vec<u8>, String> {
    let kind = message
        .get("kind")
        .and_then(Value::as_str)
        .ok_or("The message needs a kind")?;
    let channel = message
        .get("channel")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .clamp(1, 16) as u8;
    let number = |name: &str| -> Result<u8, String> {
        let value = message
            .get(name)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("The message needs a {name}"))?;
        if value > 127 {
            return Err(format!("The {name} must be between 0 and 127"));
        }
        Ok(value as u8)
    };
    let status = |kind: u8| kind | (channel - 1);
    match kind {
        "note_on" => Ok(vec![status(0x90), number("note")?, number("velocity")?]),
        "note_off" => Ok(vec![status(0x80), number("note")?, number("velocity")?]),
        "control_change" => Ok(vec![status(0xB0), number("controller")?, number("value")?]),
        "program_change" => Ok(vec![status(0xC0), number("program")?]),
        "channel_pressure" => Ok(vec![status(0xD0), number("value")?]),
        "pitch_bend" => {
            let value = message
                .get("value")
                .and_then(Value::as_u64)
                .ok_or("The message needs a value")?;
            if value > 16383 {
                return Err("The pitch bend value must be between 0 and 16383".into());
            }
            let value = value as u16;
            Ok(vec![
                status(0xE0),
                (value & 0x7F) as u8,
                ((value >> 7) & 0x7F) as u8,
            ])
        }
        "system" => {
            let name = message
                .get("event")
                .and_then(Value::as_str)
                .ok_or("The message needs an event")?;
            match name {
                "start" => Ok(vec![0xFA]),
                "continue" => Ok(vec![0xFB]),
                "stop" => Ok(vec![0xFC]),
                "clock" => Ok(vec![0xF8]),
                "reset" => Ok(vec![0xFF]),
                "active_sensing" => Ok(vec![0xFE]),
                "tune_request" => Ok(vec![0xF6]),
                "song_position" => {
                    let value = message
                        .get("value")
                        .and_then(Value::as_u64)
                        .ok_or("The message needs a value")?;
                    if value > 16383 {
                        return Err("The song position value must be between 0 and 16383".into());
                    }
                    let value = value as u16;
                    Ok(vec![
                        0xF2,
                        (value & 0x7F) as u8,
                        ((value >> 7) & 0x7F) as u8,
                    ])
                }
                "song_select" => {
                    let value = message
                        .get("value")
                        .and_then(Value::as_u64)
                        .ok_or("The message needs a value")?;
                    if value > 127 {
                        return Err("The song select value must be between 0 and 127".into());
                    }
                    Ok(vec![0xF3, value as u8])
                }
                _ => Err(format!("Unknown system event {name}")),
            }
        }
        other => Err(format!("Unknown message kind {other}")),
    }
}

/// Applies one action the mapping fired.
///
/// An action the mapping itself owns has already been applied by the engine,
/// so it is reported rather than sent to the studio or the library.
fn apply_action(context: &mut OperationContext<'_>, action: &FiredAction) -> Result<Value, String> {
    if action.action.is_surface() {
        return Ok(json!({ "applied": "mapping" }));
    }
    context.sink.apply(&action.action)
}

/// Source of incoming MIDI bytes, implemented by the OS port and test doubles.
pub trait MidiInputSource {
    /// Reads arriving MIDI bytes within `window`, returning 0 on timeout.
    fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize>;
}

impl MidiInputSource for disc_os_ffi::midi::MidiInput {
    fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
        disc_os_ffi::midi::MidiInput::read_within(self, buffer, window)
    }
}

/// Sink for outgoing MIDI feedback bytes, implemented by the OS port and test doubles.
pub trait FeedbackOut {
    /// Writes raw MIDI bytes to the feedback device.
    fn write_midi(&mut self, bytes: &[u8]) -> io::Result<usize>;
}

impl FeedbackOut for disc_os_ffi::midi::MidiOutput {
    fn write_midi(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.write(bytes)
    }
}

/// Opens the configured MIDI output port when feedback is enabled.
fn open_feedback_output(
    port: Option<&str>,
    needed: bool,
) -> Result<Option<disc_os_ffi::midi::MidiOutput>, String> {
    if !needed {
        return Ok(None);
    }
    match port.map(str::trim).filter(|name| !name.is_empty()) {
        Some(name) => Ok(Some(disc_os_ffi::midi::MidiOutput::open(name)?)),
        None => Ok(None),
    }
}

/// Dispatches immediate MIDI feedback events and schedules Note Off messages
/// after each `FeedbackEvent::Note`'s `hold_ms` duration, coalescing repeated
/// echoes for the same `(channel, note)` to the latest deadline and propagating
/// every output write error.
#[derive(Default)]
struct FeedbackQueue {
    pending_note_offs: BTreeMap<(u8, u8), (Instant, Vec<u8>)>,
    transmitted: Vec<u8>,
}

impl FeedbackQueue {
    fn write_bytes(
        &mut self,
        bytes: &[u8],
        writer: &mut Option<&mut dyn FeedbackOut>,
    ) -> Result<(), String> {
        if let Some(out) = writer.as_deref_mut() {
            let mut remaining = bytes;
            while !remaining.is_empty() {
                match out.write_midi(remaining) {
                    Ok(0) => {
                        return Err(
                            "The MIDI output stopped carrying bytes: wrote zero bytes before completing the message"
                                .into(),
                        );
                    }
                    Ok(written) => {
                        if written > remaining.len() {
                            return Err(format!(
                                "The MIDI output reported writing {written} bytes for a {}-byte slice",
                                remaining.len()
                            ));
                        }
                        self.transmitted.extend_from_slice(&remaining[..written]);
                        remaining = &remaining[written..];
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        return Err(format!("The MIDI output stopped carrying bytes: {error}"));
                    }
                }
            }
        } else {
            self.transmitted.extend_from_slice(bytes);
        }
        Ok(())
    }

    fn emit(
        &mut self,
        events: &[FeedbackEvent],
        writer: &mut Option<&mut dyn FeedbackOut>,
        now: Instant,
    ) -> Result<(), String> {
        for event in events {
            let bytes = event.to_bytes();
            self.write_bytes(&bytes, writer)?;
            if let FeedbackEvent::Note {
                channel,
                note,
                hold_ms,
                ..
            } = event
            {
                if let Some(off) = event.note_off_bytes() {
                    let key = ((*channel).clamp(1, 16), *note);
                    let due = now + Duration::from_millis(*hold_ms);
                    self.pending_note_offs
                        .entry(key)
                        .and_modify(|(existing_due, existing_off)| {
                            if due > *existing_due {
                                *existing_due = due;
                            }
                            *existing_off = off.clone();
                        })
                        .or_insert((due, off));
                }
            }
        }
        Ok(())
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.pending_note_offs.values().map(|(due, _)| *due).min()
    }

    fn flush_due(
        &mut self,
        writer: &mut Option<&mut dyn FeedbackOut>,
        now: Instant,
    ) -> Result<(), String> {
        let mut remaining = BTreeMap::new();
        let pending = std::mem::take(&mut self.pending_note_offs);
        let mut due_now = Vec::new();
        for (key, (due, bytes)) in pending {
            if due <= now {
                due_now.push((due, key, bytes));
            } else {
                remaining.insert(key, (due, bytes));
            }
        }
        self.pending_note_offs = remaining;
        due_now.sort_by_key(|(due, key, _)| (*due, *key));
        for (_, _, bytes) in due_now {
            self.write_bytes(&bytes, writer)?;
        }
        Ok(())
    }

    fn flush_all(
        &mut self,
        writer: &mut Option<&mut dyn FeedbackOut>,
        wait_for_hold: bool,
    ) -> Result<(), String> {
        let mut pending: Vec<(Instant, (u8, u8), Vec<u8>)> =
            std::mem::take(&mut self.pending_note_offs)
                .into_iter()
                .map(|(key, (due, bytes))| (due, key, bytes))
                .collect();
        pending.sort_by_key(|(due, key, _)| (*due, *key));
        for (due, _, bytes) in pending {
            if wait_for_hold {
                if let Some(remaining) = due.checked_duration_since(Instant::now()) {
                    std::thread::sleep(remaining);
                }
            }
            self.write_bytes(&bytes, writer)?;
        }
        Ok(())
    }
}

/// Reads a port until the window closes and reports what the messages did.
fn listen(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let duration_ms = optional_non_negative_ms(request, "duration_ms")?;
    let requested_learn_timeout = optional_positive_ms(request, "learn_timeout_ms")?;
    let requested_hold = optional_non_negative_ms(request, "note_hold_ms")?;
    if let Some(0) = context.learn_timeout_ms {
        return Err("learn_timeout_ms must be greater than zero".into());
    }
    let window_ms = match duration_ms {
        Some(ms) => ms,
        None => {
            if let Some(ms) = requested_learn_timeout {
                ms
            } else {
                let learning_armed = MidiControl::load(context.path)
                    .map(|saved| saved.learning.is_some())
                    .unwrap_or(false);
                if learning_armed {
                    context.learn_timeout_ms.unwrap_or(DEFAULT_LEARN_TIMEOUT_MS)
                } else {
                    5_000
                }
            }
        }
    };
    let previous_hold = context.note_hold_ms;
    if requested_hold.is_some() {
        context.note_hold_ms = requested_hold;
    }
    let result = listen_with_stop(Duration::from_millis(window_ms), context, None, false);
    context.note_hold_ms = previous_hold;
    result
}

/// Listens on the configured OS MIDI input port until `window` elapses,
/// `stop` is signalled, or (when `stop_on_learn` is true) a pending learn
/// captures its trigger.
pub fn listen_with_stop(
    window: Duration,
    context: &mut OperationContext<'_>,
    stop: Option<&AtomicBool>,
    stop_on_learn: bool,
) -> Result<Value, String> {
    let port = context
        .input
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or("No MIDI input port is configured")?
        .to_owned();
    let saved = MidiControl::load(context.path)?;
    let feedback_enabled = match context.feedback {
        Some(enabled) => saved.feedback.enabled && enabled,
        None => saved.feedback.enabled,
    };
    let mut input = disc_os_ffi::midi::MidiInput::open(&port)?;
    let mut output = open_feedback_output(context.output, feedback_enabled)?;
    listen_ports(
        window,
        context,
        &mut input,
        output.as_mut().map(|out| out as &mut dyn FeedbackOut),
        stop,
        stop_on_learn,
    )
}

/// Core MIDI listening loop shared by hardware ports and deterministic tests.
pub fn listen_ports(
    window: Duration,
    context: &mut OperationContext<'_>,
    input: &mut dyn MidiInputSource,
    mut output: Option<&mut dyn FeedbackOut>,
    stop: Option<&AtomicBool>,
    stop_on_learn: bool,
) -> Result<Value, String> {
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    let mut settings = engine.feedback();
    if let Some(enabled) = context.feedback {
        settings.enabled = settings.enabled && enabled;
    }
    if let Some(hold_ms) = context.note_hold_ms {
        settings.note_hold_ms = hold_ms;
    }
    engine.set_feedback(settings);
    let mut queue = FeedbackQueue::default();
    if engine.learning().is_some() {
        let events = engine.learning_feedback();
        queue.emit(&events, &mut output, Instant::now())?;
    }
    let mut stream = MidiStream::new();
    let mut buffer = [0u8; 256];
    let mut fired = Vec::new();
    let mut learned = Vec::new();
    let mut pending = Vec::new();
    let deadline = Instant::now() + window;
    while Instant::now() < deadline {
        if stop.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            break;
        }
        let now = Instant::now();
        queue.flush_due(&mut output, now)?;
        let mut wait = deadline
            .saturating_duration_since(now)
            .min(Duration::from_millis(50));
        if let Some(next_off) = queue.next_deadline() {
            wait = wait.min(next_off.saturating_duration_since(now));
        }
        let count = input
            .read_within(&mut buffer, wait.max(Duration::from_millis(1)))
            .map_err(|error| format!("The MIDI input stopped carrying bytes: {error}"))?;
        let now = Instant::now();
        queue.flush_due(&mut output, now)?;
        if count == 0 {
            continue;
        }
        for message in stream.push(&buffer[..count]) {
            let outcome = engine.handle(&message);
            for action in &outcome.fired {
                let result = apply_action(context, action)?;
                fired.push(json!({
                    "profile": action.profile,
                    "trigger": action.trigger.text(),
                    "action": action.action.to_json(),
                    "result": result,
                }));
            }
            for binding in &outcome.learned {
                pending.push(binding.to_json());
                learned.push(binding.to_json());
            }
            queue.emit(&outcome.feedback, &mut output, Instant::now())?;
        }
        if !pending.is_empty() {
            saved.profiles = engine.profiles().to_vec();
            saved.learning = None;
            saved.save(context.path)?;
            pending.clear();
            if stop_on_learn {
                break;
            }
        }
    }
    let wait_for_hold = output.is_some();
    queue.flush_all(&mut output, wait_for_hold)?;
    Ok(json!({
        "fired": fired,
        "learned": learned,
        "window_ms": window.as_millis() as u64,
        "note_hold_ms": engine.feedback().note_hold_ms,
        "feedback": queue.transmitted,
    }))
}

/// The names of the actions the mapping offers, with the arguments each one
/// carries.
pub fn action_catalog() -> Value {
    json!(MidiAction::catalog()
        .iter()
        .map(|action| action.to_json())
        .collect::<Vec<_>>())
}

/// The names of the triggers the mapping offers.
pub fn trigger_catalog() -> Value {
    let mut kinds = BTreeMap::new();
    kinds.insert(
        "note",
        json!({ "kind": "note", "note": "0-127", "channel": "1-16" }),
    );
    kinds.insert(
        "cc",
        json!({ "kind": "cc", "controller": "0-127", "channel": "1-16" }),
    );
    kinds.insert(
        "prog",
        json!({ "kind": "prog", "program": "0-127", "channel": "1-16" }),
    );
    kinds.insert(
        "bend",
        json!({ "kind": "bend", "value": "0-16383", "channel": "1-16" }),
    );
    kinds.insert(
        "press",
        json!({ "kind": "press", "value": "0-127", "channel": "1-16" }),
    );
    kinds.insert(
        "sys",
        json!({
            "kind": "sys",
            "events": [
                "start", "stop", "continue", "clock", "reset", "active_sensing",
                "song_position", "song_select",
            ],
        }),
    );
    json!(kinds)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sink that records the actions it is given.
    struct Recorder {
        actions: Vec<MidiAction>,
    }

    impl ActionSink for Recorder {
        fn apply(&mut self, action: &MidiAction) -> Result<Value, String> {
            self.actions.push(action.clone());
            Ok(json!({ "applied": action.name() }))
        }
    }

    #[test]
    fn a_note_on_carries_its_channel_and_force() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0x90, 36, 100]);
        assert_eq!(
            messages,
            vec![MidiMessage::NoteOn {
                channel: 1,
                note: 36,
                velocity: 100
            }]
        );
    }

    #[test]
    fn a_note_on_without_force_is_a_release() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0x91, 36, 0]);
        assert_eq!(
            messages,
            vec![MidiMessage::NoteOff {
                channel: 2,
                note: 36,
                velocity: 0
            }]
        );
    }

    #[test]
    fn a_repeated_status_travels_as_the_running_status() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0xB0, 74, 100, 75, 20]);
        assert_eq!(
            messages,
            vec![
                MidiMessage::ControlChange {
                    channel: 1,
                    controller: 74,
                    value: 100
                },
                MidiMessage::ControlChange {
                    channel: 1,
                    controller: 75,
                    value: 20
                },
            ]
        );
    }

    #[test]
    fn a_message_split_across_reads_is_read_once_it_arrives() {
        let mut stream = MidiStream::new();
        assert!(stream.push(&[0x90, 36]).is_empty());
        let messages = stream.push(&[100]);
        assert_eq!(
            messages,
            vec![MidiMessage::NoteOn {
                channel: 1,
                note: 36,
                velocity: 100
            }]
        );
    }

    #[test]
    fn a_real_time_message_travels_between_the_bytes_of_another() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0x90, 36, 0xF8, 100]);
        assert_eq!(
            messages,
            vec![
                MidiMessage::System(SystemEvent::Clock),
                MidiMessage::NoteOn {
                    channel: 1,
                    note: 36,
                    velocity: 100
                },
            ]
        );
    }

    #[test]
    fn an_exclusive_block_is_skipped_and_carries_no_action() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0xF0, 0x7E, 0x00, 0xF7, 0x90, 36, 100]);
        assert_eq!(
            messages,
            vec![MidiMessage::NoteOn {
                channel: 1,
                note: 36,
                velocity: 100
            }]
        );
    }

    #[test]
    fn the_pitch_wheel_reads_as_a_centre_value() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0xE0, 0x00, 0x40]);
        assert_eq!(
            messages,
            vec![MidiMessage::PitchBend {
                channel: 1,
                value: 8192
            }]
        );
    }

    #[test]
    fn a_trigger_reads_back_from_its_name() {
        for trigger in [
            MidiTrigger::Note {
                channel: None,
                note: 36,
                velocity: None,
            },
            MidiTrigger::Note {
                channel: Some(3),
                note: 36,
                velocity: Some(64),
            },
            MidiTrigger::Control {
                channel: None,
                controller: 74,
                value: None,
            },
            MidiTrigger::Control {
                channel: Some(2),
                controller: 74,
                value: Some(127),
            },
            MidiTrigger::Program {
                channel: None,
                program: Some(5),
            },
            MidiTrigger::Program {
                channel: Some(1),
                program: None,
            },
            MidiTrigger::PitchBend {
                channel: None,
                value: Some(8192),
            },
            MidiTrigger::PitchBend {
                channel: None,
                value: None,
            },
            MidiTrigger::Pressure {
                channel: None,
                value: Some(64),
            },
            MidiTrigger::System(SystemEvent::Start),
        ] {
            let text = trigger.text();
            assert_eq!(MidiTrigger::parse(&text), Some(trigger), "{text}");
        }
    }

    #[test]
    fn a_trigger_matches_the_message_it_names() {
        let trigger = MidiTrigger::Note {
            channel: Some(1),
            note: 36,
            velocity: None,
        };
        assert!(trigger.matches(&MidiMessage::NoteOn {
            channel: 1,
            note: 36,
            velocity: 10
        }));
        assert!(!trigger.matches(&MidiMessage::NoteOn {
            channel: 2,
            note: 36,
            velocity: 10
        }));
        assert!(!trigger.matches(&MidiMessage::NoteOn {
            channel: 1,
            note: 37,
            velocity: 10
        }));
        assert!(!trigger.matches(&MidiMessage::NoteOff {
            channel: 1,
            note: 36,
            velocity: 0
        }));
    }

    #[test]
    fn a_force_floor_keeps_a_light_press_from_firing() {
        let trigger = MidiTrigger::Note {
            channel: None,
            note: 36,
            velocity: Some(100),
        };
        assert!(!trigger.matches(&MidiMessage::NoteOn {
            channel: 1,
            note: 36,
            velocity: 99
        }));
        assert!(trigger.matches(&MidiMessage::NoteOn {
            channel: 1,
            note: 36,
            velocity: 100
        }));
    }

    #[test]
    fn a_pinned_control_only_fires_at_its_position() {
        let trigger = MidiTrigger::Control {
            channel: None,
            controller: 74,
            value: Some(127),
        };
        assert!(trigger.matches(&MidiMessage::ControlChange {
            channel: 1,
            controller: 74,
            value: 127
        }));
        assert!(!trigger.matches(&MidiMessage::ControlChange {
            channel: 1,
            controller: 74,
            value: 0
        }));
        assert!(!trigger.matches(&MidiMessage::ControlChange {
            channel: 1,
            controller: 75,
            value: 127
        }));
    }

    #[test]
    fn a_bound_pad_fires_its_action() {
        let mut engine = MidiEngine::new();
        engine.put_profile(MidiProfile {
            name: "Studio".into(),
            bindings: vec![MidiBinding {
                trigger: MidiTrigger::Note {
                    channel: None,
                    note: 36,
                    velocity: None,
                },
                action: MidiAction::Studio(Operation::ToggleRecording),
            }],
        });
        engine.activate("Studio").expect("the profile exists");
        let outcome = engine.handle(&MidiMessage::NoteOn {
            channel: 1,
            note: 36,
            velocity: 100,
        });
        assert_eq!(outcome.fired.len(), 1);
        assert_eq!(
            outcome.fired[0].action,
            MidiAction::Studio(Operation::ToggleRecording)
        );
    }

    #[test]
    fn a_learned_pad_becomes_the_binding_and_does_not_fire() {
        let mut engine = MidiEngine::new();
        engine.put_profile(MidiProfile::new("Studio"));
        engine.activate("Studio").expect("the profile exists");
        engine
            .learn("Studio", MidiAction::Studio(Operation::ToggleRecording))
            .expect("the profile exists");
        let outcome = engine.handle(&MidiMessage::NoteOn {
            channel: 1,
            note: 36,
            velocity: 100,
        });
        assert!(outcome.fired.is_empty());
        assert_eq!(outcome.learned.len(), 1);
        let profile = engine.profile("Studio").expect("the profile exists");
        assert_eq!(profile.bindings.len(), 1);
        assert_eq!(
            profile.bindings[0].action,
            MidiAction::Studio(Operation::ToggleRecording)
        );
    }

    #[test]
    fn a_program_change_moves_between_profiles() {
        let mut engine = MidiEngine::new();
        engine.put_profile(MidiProfile::new("Studio"));
        engine.put_profile(MidiProfile::new("Library"));
        engine.activate("Studio").expect("the profile exists");
        engine.next_profile();
        assert_eq!(engine.active(), Some("Library"));
        engine.previous_profile();
        assert_eq!(engine.active(), Some("Studio"));
    }

    #[test]
    fn the_saved_mapping_reads_back_as_it_was_written() {
        let saved = MidiControl {
            profiles: vec![MidiProfile {
                name: "Studio".into(),
                bindings: vec![MidiBinding {
                    trigger: MidiTrigger::Note {
                        channel: Some(1),
                        note: 36,
                        velocity: None,
                    },
                    action: MidiAction::Studio(Operation::SwitchScene {
                        scene: "Intro".into(),
                    }),
                }],
            }],
            active: "Studio".into(),
            feedback: FeedbackSettings::default(),
            learning: None,
        };
        let document = saved.to_json();
        assert_eq!(
            MidiControl::from_json(&document).expect("the document reads back"),
            saved
        );
    }

    #[test]
    fn an_operation_reads_a_message_and_applies_what_it_fires() {
        let directory =
            std::env::temp_dir().join(format!("disc-library-midi-control-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("the scratch folder");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: None,
            note_hold_ms: None,
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        let request = json!({
            "action": "profile_save",
            "name": "Studio",
            "bindings": [{
                "trigger": "note:36",
                "action": { "kind": "toggle_recording" },
            }],
        });
        operation(&request, &mut context).expect("the profile is saved");
        let request = json!({
            "action": "run",
            "bytes": [144, 36, 100],
        });
        let result = operation(&request, &mut context).expect("the message is read");
        assert_eq!(
            result["fired"].as_array().expect("the fired actions").len(),
            1
        );
        assert_eq!(
            recorder.actions,
            vec![MidiAction::Studio(Operation::ToggleRecording)]
        );
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn profile_save_by_name_preserves_existing_bindings_and_explicit_bindings_replaces_them() {
        let directory = std::env::temp_dir().join(format!(
            "disc-library-midi-profile-save-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: None,
            note_hold_ms: None,
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        operation(
            &json!({"action": "profile_save", "name": "Live"}),
            &mut context,
        )
        .expect("create profile");
        operation(
            &json!({
                "action": "bind",
                "profile": "Live",
                "trigger": "note:36",
                "target": "toggle_recording",
            }),
            &mut context,
        )
        .expect("bind trigger");
        // Re-saving by name alone (as the GUI Save profile button sends) must keep bindings.
        let saved = operation(
            &json!({"action": "profile_save", "name": "Live"}),
            &mut context,
        )
        .expect("re-save profile");
        assert_eq!(
            saved["profile"]["bindings"]
                .as_array()
                .expect("bindings array")
                .len(),
            1
        );
        // Explicitly supplying bindings replaces them.
        let replaced = operation(
            &json!({"action": "profile_save", "name": "Live", "bindings": []}),
            &mut context,
        )
        .expect("replace bindings");
        assert!(replaced["profile"]["bindings"]
            .as_array()
            .expect("bindings array")
            .is_empty());
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn zero_data_system_status_and_channel_running_status_do_not_stall_parsing() {
        let mut stream = MidiStream::new();
        // 0xF6 (Tune Request, 0 data bytes) followed by Note On, Song Position Pointer,
        // Song Select, and 1-byte Program Change on channel 2 with running status.
        let messages = stream.push(&[
            0xF6, 0x90, 36, 100, 0xF2, 0x05, 0x02, // (2 << 7) | 5 = 261
            0xF3, 7, 0xF4, 0xF5, 0xF7, // undefined/stray zero-data system bytes
            0xC1, 5, 6, // Program Change ch2 + running status
        ]);
        assert_eq!(
            messages,
            vec![
                MidiMessage::NoteOn {
                    channel: 1,
                    note: 36,
                    velocity: 100
                },
                MidiMessage::System(SystemEvent::SongPosition(261)),
                MidiMessage::System(SystemEvent::SongSelect(7)),
                MidiMessage::ProgramChange {
                    channel: 2,
                    program: 5
                },
                MidiMessage::ProgramChange {
                    channel: 2,
                    program: 6
                },
            ]
        );

        // Split Song Position across two reads must not lose its status byte.
        let mut split = MidiStream::new();
        assert!(split.push(&[0xF2, 0x05]).is_empty());
        assert_eq!(
            split.push(&[0x02]),
            vec![MidiMessage::System(SystemEvent::SongPosition(261))]
        );
    }

    #[test]
    fn song_position_and_song_select_triggers_preserve_values_across_text_parse_and_match() {
        let sp = MidiTrigger::System(SystemEvent::SongPosition(261));
        assert_eq!(sp.text(), "sys:song_position=261");
        assert_eq!(MidiTrigger::parse("sys:song_position=261"), Some(sp));
        assert!(sp.matches(&MidiMessage::System(SystemEvent::SongPosition(261))));
        assert!(!sp.matches(&MidiMessage::System(SystemEvent::SongPosition(0))));
        assert_eq!(MidiTrigger::parse("sys:song_position=16384"), None);

        let ss = MidiTrigger::System(SystemEvent::SongSelect(7));
        assert_eq!(ss.text(), "sys:song_select=7");
        assert_eq!(MidiTrigger::parse("sys:song_select=7"), Some(ss));
        assert!(ss.matches(&MidiMessage::System(SystemEvent::SongSelect(7))));
        assert!(!ss.matches(&MidiMessage::System(SystemEvent::SongSelect(0))));
        assert_eq!(MidiTrigger::parse("sys:song_select=128"), None);
    }

    /// Scripted input source delivering chunks in sequence.
    struct ScriptedInput {
        chunks: std::collections::VecDeque<Vec<u8>>,
    }

    impl MidiInputSource for ScriptedInput {
        fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
            if let Some(chunk) = self.chunks.pop_front() {
                let n = chunk.len().min(buffer.len());
                buffer[..n].copy_from_slice(&chunk[..n]);
                return Ok(n);
            }
            std::thread::sleep(window.min(Duration::from_millis(5)));
            Ok(0)
        }
    }

    /// Output sink that records every transmitted MIDI frame with its timestamp.
    struct RecordingOutput {
        frames: Vec<(Instant, Vec<u8>)>,
        fail_after: Option<usize>,
    }

    impl FeedbackOut for RecordingOutput {
        fn write_midi(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self
                .fail_after
                .is_some_and(|limit| self.frames.len() >= limit)
            {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "output disconnected",
                ));
            }
            self.frames.push((Instant::now(), bytes.to_vec()));
            Ok(bytes.len())
        }
    }

    #[test]
    fn feedback_sends_note_off_after_hold_ms_and_wires_learning_feedback() {
        let directory = std::env::temp_dir().join(format!(
            "disc-library-midi-feedback-hold-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: Some(true),
            note_hold_ms: None,
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        operation(
            &json!({
                "action": "profile_save",
                "name": "Live",
                "bindings": [{
                    "trigger": "note:36",
                    "action": { "kind": "toggle_recording" },
                }],
            }),
            &mut context,
        )
        .expect("profile saved");

        // 1. Firing a bound Note On during listen must send Note On immediately and
        //    send Note Off after hold_ms (120ms).
        let mut input = ScriptedInput {
            chunks: std::collections::VecDeque::from([vec![0x90, 36, 100]]),
        };
        let mut out = RecordingOutput {
            frames: Vec::new(),
            fail_after: None,
        };
        let result = listen_ports(
            Duration::from_millis(220),
            &mut context,
            &mut input,
            Some(&mut out),
            None,
            false,
        )
        .expect("listen succeeds");
        assert_eq!(result["fired"].as_array().unwrap().len(), 1);
        let note_on = out
            .frames
            .iter()
            .find(|(_, b)| b.as_slice() == [0x90, 36, 100])
            .expect("Note On feedback sent");
        let note_off = out
            .frames
            .iter()
            .find(|(_, b)| b.as_slice() == [0x80, 36, 0])
            .expect("Note Off feedback sent after hold_ms");
        assert!(
            note_off.0 >= note_on.0 + Duration::from_millis(100),
            "Note Off fired too early: {:?}",
            note_off.0.saturating_duration_since(note_on.0)
        );

        // 2. learn_start emits learning_feedback (yellow [127, 127, 0]) and listen_ports
        //    emits learning_feedback when armed, then captures trigger and stops on learn.
        let armed = operation(
            &json!({"action": "learn_start", "profile": "Live", "target": "toggle_streaming"}),
            &mut context,
        )
        .expect("learn_start");
        assert_eq!(
            armed["feedback"],
            json!([
                0xB0,
                LIGHT_RED,
                127,
                0xB0,
                LIGHT_GREEN,
                127,
                0xB0,
                LIGHT_BLUE,
                0
            ])
        );

        let mut learn_in = ScriptedInput {
            chunks: std::collections::VecDeque::from([vec![0x90, 48, 90]]),
        };
        let mut learn_out = RecordingOutput {
            frames: Vec::new(),
            fail_after: None,
        };
        let learned = listen_ports(
            Duration::from_millis(500),
            &mut context,
            &mut learn_in,
            Some(&mut learn_out),
            None,
            true,
        )
        .expect("learn listen succeeds");
        assert_eq!(learned["learned"].as_array().unwrap().len(), 1);
        assert_eq!(learned["learned"][0]["trigger"], "note:48@1");
        // First 3 frames must be learning light RGB [127, 127, 0].
        assert_eq!(learn_out.frames[0].1, vec![0xB0, LIGHT_RED, 127]);
        assert_eq!(learn_out.frames[1].1, vec![0xB0, LIGHT_GREEN, 127]);
        assert_eq!(learn_out.frames[2].1, vec![0xB0, LIGHT_BLUE, 0]);
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn listen_ports_propagates_output_write_errors_instead_of_discarding_them() {
        let directory = std::env::temp_dir().join(format!(
            "disc-library-midi-feedback-err-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: Some(true),
            note_hold_ms: None,
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        operation(
            &json!({
                "action": "profile_save",
                "name": "Live",
                "bindings": [{
                    "trigger": "note:36",
                    "action": { "kind": "toggle_recording" },
                }],
            }),
            &mut context,
        )
        .expect("profile saved");

        let mut input = ScriptedInput {
            chunks: std::collections::VecDeque::from([vec![0x90, 36, 100]]),
        };
        let mut failing_out = RecordingOutput {
            frames: Vec::new(),
            fail_after: Some(0),
        };
        let err = listen_ports(
            Duration::from_millis(100),
            &mut context,
            &mut input,
            Some(&mut failing_out),
            None,
            false,
        )
        .expect_err("output write errors must be surfaced, not discarded");
        assert!(err.contains("output disconnected"), "{err}");
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn actions_operation_returns_wired_action_and_trigger_catalogs() {
        let directory = std::env::temp_dir().join(format!(
            "disc-library-midi-actions-catalog-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: Some(true),
            note_hold_ms: None,
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        let result = operation(&json!({ "action": "actions" }), &mut context)
            .expect("actions operation succeeds");
        assert_eq!(result["actions"], action_catalog());
        assert_eq!(result["triggers"], trigger_catalog());
        let actions = result["actions"].as_array().expect("actions array");
        assert_eq!(actions.len(), MidiAction::catalog().len());
        for entry in actions {
            let kind = entry["kind"].as_str().expect("action kind");
            assert!(
                MidiAction::from_text(kind).is_ok(),
                "catalog action {kind} must parse through MidiAction::from_text"
            );
            assert!(
                MidiAction::from_json(entry).is_ok(),
                "catalog action {entry} must round-trip through MidiAction::from_json"
            );
        }
        let triggers = result["triggers"].as_object().expect("triggers object");
        for kind in ["note", "cc", "prog", "bend", "press", "sys"] {
            assert!(triggers.contains_key(kind), "missing trigger kind {kind}");
        }
        let events = triggers["sys"]["events"].as_array().expect("system events");
        assert!(!events.is_empty());
        for event in events {
            let name = event.as_str().expect("system event name");
            assert!(
                SystemEvent::from_name(name).is_some(),
                "catalog system event {name} must parse through SystemEvent::from_name"
            );
        }
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn note_hold_ms_and_learn_timeout_ms_are_runtime_configurable() {
        // Legacy JSON without note_hold_ms loads cleanly with DEFAULT_NOTE_HOLD_MS.
        let legacy = json!({
            "format": FORMAT_MARKER,
            "active": "Live",
            "feedback": {
                "enabled": true,
                "lights": true,
                "colors": { "idle": [0, 0, 0], "fired": [0, 127, 0], "learning": [127, 127, 0] }
            },
            "profiles": []
        });
        let loaded = MidiControl::from_json(&legacy).expect("legacy json loads");
        assert_eq!(loaded.feedback.note_hold_ms, DEFAULT_NOTE_HOLD_MS);

        let directory =
            std::env::temp_dir().join(format!("disc-library-midi-timings-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: Some(true),
            note_hold_ms: None,
            learn_timeout_ms: Some(9_500),
            profile: None,
            sink: &mut recorder,
        };
        operation(
            &json!({
                "action": "profile_save",
                "name": "Live",
                "bindings": [{
                    "trigger": "note:36",
                    "action": { "kind": "toggle_recording" },
                }],
            }),
            &mut context,
        )
        .expect("profile saved");

        // Configure custom short note_hold_ms via feedback action.
        let fb = operation(
            &json!({ "action": "feedback", "note_hold_ms": 20 }),
            &mut context,
        )
        .expect("feedback note_hold_ms set");
        assert_eq!(fb["note_hold_ms"], 20);
        let state = operation(&json!({ "action": "state" }), &mut context).expect("state");
        assert_eq!(state["feedback"]["note_hold_ms"], 20);

        // Engine echo_feedback uses the configured note_hold_ms rather than hardcoded 120.
        let saved = MidiControl::load(&path).expect("load saved");
        let mut engine = saved.engine();
        let outcome = engine.handle(&MidiMessage::NoteOn {
            channel: 1,
            note: 36,
            velocity: 100,
        });
        assert!(
            outcome.feedback.contains(&FeedbackEvent::Note {
                channel: 1,
                note: 36,
                velocity: 100,
                hold_ms: 20,
            }),
            "expected hold_ms=20 in echo feedback: {:?}",
            outcome.feedback
        );

        // listen_ports honors a short note_hold_ms (20ms) and a longer context override (150ms).
        let mut input_short = ScriptedInput {
            chunks: std::collections::VecDeque::from([vec![0x90, 36, 100]]),
        };
        let mut out_short = RecordingOutput {
            frames: Vec::new(),
            fail_after: None,
        };
        let res_short = listen_ports(
            Duration::from_millis(80),
            &mut context,
            &mut input_short,
            Some(&mut out_short),
            None,
            false,
        )
        .expect("short listen succeeds");
        assert_eq!(res_short["note_hold_ms"], 20);
        let on_short = out_short
            .frames
            .iter()
            .find(|(_, b)| b.as_slice() == [0x90, 36, 100])
            .unwrap();
        let off_short = out_short
            .frames
            .iter()
            .find(|(_, b)| b.as_slice() == [0x80, 36, 0])
            .unwrap();
        let short_elapsed = off_short.0.saturating_duration_since(on_short.0);
        assert!(
            short_elapsed < Duration::from_millis(90),
            "20ms note_hold_ms should fire Note Off well before 120ms, got {:?}",
            short_elapsed
        );

        context.note_hold_ms = Some(150);
        let mut input_long = ScriptedInput {
            chunks: std::collections::VecDeque::from([vec![0x90, 36, 100]]),
        };
        let mut out_long = RecordingOutput {
            frames: Vec::new(),
            fail_after: None,
        };
        let res_long = listen_ports(
            Duration::from_millis(220),
            &mut context,
            &mut input_long,
            Some(&mut out_long),
            None,
            false,
        )
        .expect("long listen succeeds");
        assert_eq!(res_long["note_hold_ms"], 150);
        let on_long = out_long
            .frames
            .iter()
            .find(|(_, b)| b.as_slice() == [0x90, 36, 100])
            .unwrap();
        let off_long = out_long
            .frames
            .iter()
            .find(|(_, b)| b.as_slice() == [0x80, 36, 0])
            .unwrap();
        let long_elapsed = off_long.0.saturating_duration_since(on_long.0);
        assert!(
            long_elapsed >= Duration::from_millis(130),
            "150ms note_hold_ms should wait ~150ms before Note Off, got {:?}",
            long_elapsed
        );

        // Explicit run override beats context and saved note_hold_ms (including 0ms).
        let run_zero = operation(
            &json!({ "action": "run", "bytes": [0x90, 36, 100], "note_hold_ms": 0 }),
            &mut context,
        )
        .expect("run with note_hold_ms=0");
        assert_eq!(run_zero["note_hold_ms"], 0);

        // learn_start uses context.learn_timeout_ms, allows explicit override, and rejects 0.
        let armed_ctx = operation(
            &json!({ "action": "learn_start", "profile": "Live", "target": "toggle_streaming" }),
            &mut context,
        )
        .expect("learn_start with context timeout");
        assert_eq!(armed_ctx["learn_timeout_ms"], 9_500);

        let armed_explicit = operation(
            &json!({
                "action": "learn_start",
                "profile": "Live",
                "target": "toggle_streaming",
                "learn_timeout_ms": 4_200,
            }),
            &mut context,
        )
        .expect("learn_start with explicit timeout");
        assert_eq!(armed_explicit["learn_timeout_ms"], 4_200);

        let zero_err = operation(
            &json!({
                "action": "learn_start",
                "profile": "Live",
                "target": "toggle_streaming",
                "learn_timeout_ms": 0,
            }),
            &mut context,
        )
        .expect_err("learn_timeout_ms=0 must be refused");
        assert!(zero_err.contains("greater than zero"), "{zero_err}");

        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn feedback_queue_honors_short_writes_and_fails_on_write_zero_or_overflow() {
        /// Output double that writes at most `max_chunk` bytes per call, optionally
        /// injecting `Interrupted`, returning `Ok(0)` after `zero_after` calls, or
        /// returning an out-of-range byte count.
        struct ShortWriteOutput {
            written: Vec<u8>,
            calls: usize,
            max_chunk: usize,
            interrupt_on_call: Option<usize>,
            zero_after_calls: Option<usize>,
            bogus_count: Option<usize>,
        }

        impl FeedbackOut for ShortWriteOutput {
            fn write_midi(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let call = self.calls;
                self.calls += 1;
                if self.interrupt_on_call == Some(call) {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "interrupted"));
                }
                if let Some(bogus) = self.bogus_count {
                    return Ok(bogus);
                }
                if self.zero_after_calls.is_some_and(|limit| call >= limit) {
                    return Ok(0);
                }
                let count = bytes.len().min(self.max_chunk);
                self.written.extend_from_slice(&bytes[..count]);
                Ok(count)
            }
        }

        // 1. 1-byte short writes + Interrupted must retry until every byte is written in order.
        let mut queue = FeedbackQueue::default();
        let mut short_out = ShortWriteOutput {
            written: Vec::new(),
            calls: 0,
            max_chunk: 1,
            interrupt_on_call: Some(1),
            zero_after_calls: None,
            bogus_count: None,
        };
        let mut writer: Option<&mut dyn FeedbackOut> = Some(&mut short_out);
        queue
            .write_bytes(&[0x90, 36, 100], &mut writer)
            .expect("1-byte short writes must complete");
        assert_eq!(short_out.written, vec![0x90, 36, 100]);
        assert_eq!(queue.transmitted, vec![0x90, 36, 100]);
        assert_eq!(
            short_out.calls, 4,
            "3 bytes + 1 Interrupted retry = 4 calls"
        );

        // 2. Partial write followed by Ok(0) (WriteZero) must fail and NEVER report unwritten bytes.
        let mut queue_zero = FeedbackQueue::default();
        let mut zero_out = ShortWriteOutput {
            written: Vec::new(),
            calls: 0,
            max_chunk: 1,
            interrupt_on_call: None,
            zero_after_calls: Some(1),
            bogus_count: None,
        };
        let mut zero_writer: Option<&mut dyn FeedbackOut> = Some(&mut zero_out);
        let err = queue_zero
            .write_bytes(&[0x90, 36, 100], &mut zero_writer)
            .expect_err("WriteZero after partial write must fail");
        assert!(err.contains("wrote zero bytes"), "{err}");
        assert_eq!(zero_out.written, vec![0x90]);
        assert_eq!(
            queue_zero.transmitted,
            vec![0x90],
            "transmitted must record only bytes actually accepted by the output"
        );

        // 3. Out-of-range write count must fail cleanly rather than panicking or claiming success.
        let mut queue_bogus = FeedbackQueue::default();
        let mut bogus_out = ShortWriteOutput {
            written: Vec::new(),
            calls: 0,
            max_chunk: 1,
            interrupt_on_call: None,
            zero_after_calls: None,
            bogus_count: Some(9),
        };
        let mut bogus_writer: Option<&mut dyn FeedbackOut> = Some(&mut bogus_out);
        let bogus_err = queue_bogus
            .write_bytes(&[0x90, 36, 100], &mut bogus_writer)
            .expect_err("oversized byte count must fail");
        assert!(bogus_err.contains("9 bytes"), "{bogus_err}");

        // 4. End-to-end through listen_ports with 1-byte short writes delivers complete Note On + Note Off.
        let directory = std::env::temp_dir().join(format!(
            "disc-library-midi-short-write-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: Some(true),
            note_hold_ms: Some(10),
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        operation(
            &json!({
                "action": "profile_save",
                "name": "Live",
                "bindings": [{
                    "trigger": "note:36",
                    "action": { "kind": "toggle_recording" },
                }],
            }),
            &mut context,
        )
        .expect("profile saved");
        let mut input = ScriptedInput {
            chunks: std::collections::VecDeque::from([vec![0x90, 36, 100]]),
        };
        let mut live_short = ShortWriteOutput {
            written: Vec::new(),
            calls: 0,
            max_chunk: 1,
            interrupt_on_call: Some(2),
            zero_after_calls: None,
            bogus_count: None,
        };
        let res = listen_ports(
            Duration::from_millis(60),
            &mut context,
            &mut input,
            Some(&mut live_short),
            None,
            false,
        )
        .expect("listen_ports succeeds with 1-byte short writes");
        assert_eq!(res["fired"].as_array().unwrap().len(), 1);
        assert!(live_short.written.windows(3).any(|w| w == [0x90, 36, 100]));
        assert!(live_short.written.windows(3).any(|w| w == [0x80, 36, 0]));
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn midi_stream_replays_large_recorded_session_linearly_and_preserves_chunked_realtime() {
        // 1. Build a real Format 0 Standard MIDI File with 20,000 events (60,000 wire bytes).
        const EVENT_COUNT: usize = 20_000;
        let mut track = Vec::with_capacity(EVENT_COUNT * 4 + 4);
        for index in 0..EVENT_COUNT {
            let note = (index % 120) as u8;
            let velocity = 40 + (index % 80) as u8;
            // Delta time 1 tick + Note On on channel 1.
            track.push(0x01);
            track.push(0x90);
            track.push(note);
            track.push(velocity);
        }
        // End of Track meta event.
        track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
        let mut smf = Vec::with_capacity(22 + track.len());
        smf.extend_from_slice(b"MThd");
        smf.extend_from_slice(&6u32.to_be_bytes());
        smf.extend_from_slice(&0u16.to_be_bytes()); // format 0
        smf.extend_from_slice(&1u16.to_be_bytes()); // 1 track
        smf.extend_from_slice(&480u16.to_be_bytes()); // division
        smf.extend_from_slice(b"MTrk");
        smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
        smf.extend_from_slice(&track);

        let parsed = crate::midi_file::MidiFile::parse(&smf).expect("large SMF parses");
        assert_eq!(parsed.events.len(), EVENT_COUNT);
        let wire = parsed.stream();
        assert_eq!(wire.len(), EVENT_COUNT * 3);

        let started = Instant::now();
        let mut stream = MidiStream::new();
        let decoded = stream.push(&wire);
        let elapsed = started.elapsed();
        assert_eq!(decoded.len(), EVENT_COUNT);
        assert_eq!(
            decoded[0],
            MidiMessage::NoteOn {
                channel: 1,
                note: 0,
                velocity: 40
            }
        );
        assert_eq!(
            decoded[EVENT_COUNT - 1],
            MidiMessage::NoteOn {
                channel: 1,
                note: ((EVENT_COUNT - 1) % 120) as u8,
                velocity: (40 + (EVENT_COUNT - 1) % 80) as u8,
            }
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "20,000-event replay should parse in linear time, took {:?}",
            elapsed
        );

        // 2. Chunked parsing with interleaved real-time bytes across incomplete messages
        //    and chunked SysEx must emit each real-time message exactly once, in order.
        let mut chunked = MidiStream::new();
        // Incomplete Note On with interleaved Clock (0xF8): Clock emits now; Note On waits.
        assert_eq!(
            chunked.push(&[0x90, 0xF8, 60]),
            vec![MidiMessage::System(SystemEvent::Clock)]
        );
        // Completing the Note On must NOT re-emit Clock; running status follows with Start (0xFA).
        assert_eq!(
            chunked.push(&[100, 61, 0xFA, 90]),
            vec![
                MidiMessage::NoteOn {
                    channel: 1,
                    note: 60,
                    velocity: 100
                },
                MidiMessage::System(SystemEvent::Start),
                MidiMessage::NoteOn {
                    channel: 1,
                    note: 61,
                    velocity: 90
                },
            ]
        );
        // Chunked SysEx with interleaved Clock in chunk 1 and termination + CC in chunk 2.
        assert_eq!(
            chunked.push(&[0xF0, 0x7E, 0xF8, 0x06]),
            vec![MidiMessage::System(SystemEvent::Clock)]
        );
        assert_eq!(
            chunked.push(&[0x01, 0xF7, 0xB1, 7, 120]),
            vec![MidiMessage::ControlChange {
                channel: 2,
                controller: 7,
                value: 120
            }]
        );
    }

    #[test]
    fn feedback_queue_coalesces_repeated_note_offs_to_latest_deadline() {
        // 1. Deterministic unit test on FeedbackQueue with exact timestamps.
        let mut queue = FeedbackQueue::default();
        let mut out = RecordingOutput {
            frames: Vec::new(),
            fail_after: None,
        };
        let t0 = Instant::now();

        // Press pad (ch 1, note 36), pad (ch 1, note 37), and (ch 2, note 36) at t0 with 100ms hold.
        queue
            .emit(
                &[
                    FeedbackEvent::Note {
                        channel: 1,
                        note: 36,
                        velocity: 100,
                        hold_ms: 100,
                    },
                    FeedbackEvent::Note {
                        channel: 1,
                        note: 37,
                        velocity: 100,
                        hold_ms: 100,
                    },
                    FeedbackEvent::Note {
                        channel: 2,
                        note: 36,
                        velocity: 100,
                        hold_ms: 100,
                    },
                ],
                &mut Some(&mut out as &mut dyn FeedbackOut),
                t0,
            )
            .expect("initial emits succeed");

        // Re-press (ch 1, note 36) at t0 + 60ms with 100ms hold -> extends deadline to t0 + 160ms.
        queue
            .emit(
                &[FeedbackEvent::Note {
                    channel: 1,
                    note: 36,
                    velocity: 110,
                    hold_ms: 100,
                }],
                &mut Some(&mut out as &mut dyn FeedbackOut),
                t0 + Duration::from_millis(60),
            )
            .expect("repeat emit succeeds");

        // At t0 + 110ms (past first press's 100ms deadline, before second press's 160ms deadline):
        // (1, 37) and (2, 36) must turn off, while (1, 36) must stay lit.
        queue
            .flush_due(
                &mut Some(&mut out as &mut dyn FeedbackOut),
                t0 + Duration::from_millis(110),
            )
            .expect("flush at 110ms");
        let sent_at_110: Vec<&[u8]> = out.frames.iter().map(|(_, b)| b.as_slice()).collect();
        assert!(sent_at_110.contains(&[0x80, 37, 0].as_slice()));
        assert!(sent_at_110.contains(&[0x81, 36, 0].as_slice()));
        assert!(
            !sent_at_110.contains(&[0x80, 36, 0].as_slice()),
            "repeated note echo must not send an early Note Off before the newer hold expires: {:?}",
            sent_at_110
        );

        // At t0 + 160ms: (1, 36) turns off exactly once.
        queue
            .flush_due(
                &mut Some(&mut out as &mut dyn FeedbackOut),
                t0 + Duration::from_millis(160),
            )
            .expect("flush at 160ms");
        let ch1_n36_offs = out
            .frames
            .iter()
            .filter(|(_, b)| b.as_slice() == [0x80, 36, 0])
            .count();
        assert_eq!(
            ch1_n36_offs, 1,
            "coalesced pending Note Offs must emit exactly one Note Off for (ch 1, note 36)"
        );
        assert!(queue.next_deadline().is_none());

        // 2. End-to-end through listen_ports with two delayed presses of the same pad.
        struct TimedInput {
            events: std::collections::VecDeque<(Instant, Vec<u8>)>,
        }
        impl MidiInputSource for TimedInput {
            fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
                let Some((at, _)) = self.events.front() else {
                    std::thread::sleep(window.min(Duration::from_millis(5)));
                    return Ok(0);
                };
                let now = Instant::now();
                if now < *at {
                    let wait = at.saturating_duration_since(now).min(window);
                    std::thread::sleep(wait);
                    if Instant::now() < *at {
                        return Ok(0);
                    }
                }
                let (_, bytes) = self.events.pop_front().unwrap();
                let count = bytes.len().min(buffer.len());
                buffer[..count].copy_from_slice(&bytes[..count]);
                Ok(count)
            }
        }

        let directory =
            std::env::temp_dir().join(format!("disc-library-midi-coalesce-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("scratch dir");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder {
            actions: Vec::new(),
        };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: Some(true),
            note_hold_ms: Some(120),
            learn_timeout_ms: None,
            profile: None,
            sink: &mut recorder,
        };
        operation(
            &json!({
                "action": "profile_save",
                "name": "Live",
                "bindings": [{
                    "trigger": "note:36",
                    "action": { "kind": "toggle_recording" },
                }],
            }),
            &mut context,
        )
        .expect("profile saved");

        let start = Instant::now();
        let mut input = TimedInput {
            events: std::collections::VecDeque::from([
                (start, vec![0x90, 36, 100]),
                (start + Duration::from_millis(55), vec![0x90, 36, 100]),
            ]),
        };
        let mut live_out = RecordingOutput {
            frames: Vec::new(),
            fail_after: None,
        };
        let res = listen_ports(
            Duration::from_millis(260),
            &mut context,
            &mut input,
            Some(&mut live_out),
            None,
            false,
        )
        .expect("listen_ports succeeds");
        assert_eq!(res["fired"].as_array().unwrap().len(), 2);
        let note_ons: Vec<&(Instant, Vec<u8>)> = live_out
            .frames
            .iter()
            .filter(|(_, b)| b.as_slice() == [0x90, 36, 100])
            .collect();
        let note_offs: Vec<&(Instant, Vec<u8>)> = live_out
            .frames
            .iter()
            .filter(|(_, b)| b.as_slice() == [0x80, 36, 0])
            .collect();
        assert_eq!(note_ons.len(), 2, "expected two Note On echoes");
        assert_eq!(note_offs.len(), 1, "expected one coalesced Note Off");
        let hold_after_second = note_offs[0].0.saturating_duration_since(note_ons[1].0);
        assert!(
            hold_after_second >= Duration::from_millis(90),
            "coalesced Note Off must wait for the second press's hold (~120ms), fired after {:?}",
            hold_after_second
        );
        let _ = fs::remove_dir_all(&directory);
    }
}
