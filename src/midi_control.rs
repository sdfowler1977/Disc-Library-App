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
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::hotkey_macros::Operation;

/// The marker the saved mapping carries.
pub const FORMAT_MARKER: &str = "midi-control";

/// The name of the saved mapping inside the product's data folder.
pub const STATE_FILE: &str = "midi-control.json";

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
    running_status: Option<u8>,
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
            while let Some(&byte) = self.pending.first() {
                if byte < 0xF8 {
                    break;
                }
                if let Some(event) = real_time_event(byte) {
                    messages.push(MidiMessage::System(event));
                }
                self.pending.remove(0);
            }
            if self.pending.is_empty() {
                break;
            }
            let status = self.pending[0];
            if status >= 0xF0 {
                match status {
                    0xF0 => {
                        // An exclusive block runs to its terminator and
                        // carries no action of its own.
                        match self.pending.iter().position(|byte| *byte == 0xF7) {
                            Some(end) => {
                                self.pending.drain(..=end);
                            }
                            None => break,
                        }
                    }
                    0xF2 => {
                        let Some(data) = self.take_data(2, &mut messages) else {
                            break;
                        };
                        let position = ((data[1] as u16) << 7) | data[0] as u16;
                        messages.push(MidiMessage::System(SystemEvent::SongPosition(position)));
                    }
                    0xF3 => {
                        let Some(data) = self.take_data(1, &mut messages) else {
                            break;
                        };
                        messages.push(MidiMessage::System(SystemEvent::SongSelect(data[0])));
                    }
                    _ => {
                        let count = system_common_data(status);
                        if self.take_data(count, &mut messages).is_none() {
                            break;
                        }
                    }
                }
                continue;
            }
            if status < 0x80 {
                // A data byte with no status of its own: the running status
                // the device established applies.
                let Some(running) = self.running_status else {
                    self.pending.remove(0);
                    continue;
                };
                let Some(data) = self.take_data(2, &mut messages) else {
                    break;
                };
                decode(running, &data, &mut messages);
                continue;
            }
            let count = if status == 0xC0 || status == 0xD0 { 1 } else { 2 };
            self.pending.remove(0);
            self.running_status = Some(status);
            let Some(data) = self.take_data(count, &mut messages) else {
                break;
            };
            decode(status, &data, &mut messages);
        }
        messages
    }

    /// Takes the data bytes a message needs, reporting any real-time message
    /// that travels among them.
    fn take_data(&mut self, count: usize, messages: &mut Vec<MidiMessage>) -> Option<Vec<u8>> {
        let mut data = Vec::with_capacity(count);
        let mut reported: Vec<usize> = Vec::new();
        for (index, byte) in self.pending.iter().copied().enumerate() {
            if byte >= 0xF8 {
                if let Some(event) = real_time_event(byte) {
                    messages.push(MidiMessage::System(event));
                }
                reported.push(index);
                continue;
            }
            data.push(byte);
            if data.len() == count {
                for position in reported.iter().rev() {
                    self.pending.remove(*position);
                }
                self.pending.drain(..count);
                return Some(data);
            }
        }
        for position in reported.iter().rev() {
            self.pending.remove(*position);
        }
        None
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
        0x80 => MidiMessage::NoteOff { channel, note: first, velocity: second },
        0x90 => {
            // A note-on that carries no force is a release.
            if second == 0 {
                MidiMessage::NoteOff { channel, note: first, velocity: 0 }
            } else {
                MidiMessage::NoteOn { channel, note: first, velocity: second }
            }
        }
        0xA0 => MidiMessage::PolyPressure { channel, note: first, value: second },
        0xB0 => MidiMessage::ControlChange { channel, controller: first, value: second },
        0xC0 => MidiMessage::ProgramChange { channel, program: first },
        0xD0 => MidiMessage::ChannelPressure { channel, value: first },
        0xE0 => MidiMessage::PitchBend { channel, value: ((second as u16) << 7) | first as u16 },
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
                Self::Note { channel, note, velocity },
                MidiMessage::NoteOn { channel: sent, note: sent_note, velocity: sent_velocity },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && *note == *sent_note
                    && velocity.is_none_or(|wanted| *sent_velocity >= wanted)
            }
            (
                Self::Control { channel, controller, value },
                MidiMessage::ControlChange { channel: sent, controller: sent_controller, value: sent_value },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && *controller == *sent_controller
                    && value.is_none_or(|wanted| wanted == *sent_value)
            }
            (
                Self::Program { channel, program },
                MidiMessage::ProgramChange { channel: sent, program: sent_program },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && program.is_none_or(|wanted| wanted == *sent_program)
            }
            (
                Self::PitchBend { channel, value },
                MidiMessage::PitchBend { channel: sent, value: sent_value },
            ) => {
                channel.is_none_or(|wanted| wanted == *sent)
                    && value.is_none_or(|wanted| wanted == *sent_value)
            }
            (
                Self::Pressure { channel, value },
                MidiMessage::ChannelPressure { channel: sent, value: sent_value },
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
            MidiMessage::NoteOn { channel, note, .. } => {
                Self::Note { channel: Some(*channel), note: *note, velocity: None }
            }
            MidiMessage::NoteOff { channel, note, .. } => {
                Self::Note { channel: Some(*channel), note: *note, velocity: None }
            }
            MidiMessage::ControlChange { channel, controller, .. } => {
                Self::Control { channel: Some(*channel), controller: *controller, value: None }
            }
            MidiMessage::ProgramChange { channel, program } => {
                Self::Program { channel: Some(*channel), program: Some(*program) }
            }
            MidiMessage::PitchBend { channel, .. } => {
                Self::PitchBend { channel: Some(*channel), value: None }
            }
            MidiMessage::ChannelPressure { channel, .. } => {
                Self::Pressure { channel: Some(*channel), value: None }
            }
            MidiMessage::PolyPressure { channel, note, .. } => {
                Self::Note { channel: Some(*channel), note: *note, velocity: None }
            }
            MidiMessage::System(event) => Self::System(*event),
        }
    }

    /// The name the trigger carries in the saved mapping.
    pub fn text(&self) -> String {
        match self {
            Self::Note { channel, note, velocity } => {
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
            Self::Control { channel, controller, value } => {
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
        let (selector, extra) = match tail.and_then(|tail| {
            tail.split_once(|character| character == '/' || character == '=')
        }) {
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
                    Some(extra) => Some(extra.parse::<u8>().ok()?),
                    None => None,
                };
                Some(Self::Note { channel, note, velocity })
            }
            "cc" => {
                let controller = selector.parse::<u8>().ok()?;
                if controller > 127 {
                    return None;
                }
                let value = match extra {
                    Some(extra) => Some(extra.parse::<u8>().ok()?),
                    None => None,
                };
                Some(Self::Control { channel, controller, value })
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
            "sys" => SystemEvent::from_name(selector).map(Self::System),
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
            Self::Scan { root: String::new() },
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
            Self::ActivateProfile { name: String::new() },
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
        actions.extend(LibraryAction::catalog().into_iter().map(MidiAction::Library));
        actions.extend(SurfaceAction::catalog().into_iter().map(MidiAction::Surface));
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
            "switch_scene" => Self::Studio(Operation::SwitchScene { scene: rest.to_owned() }),
            "toggle_source_mute" => Self::Studio(Operation::ToggleSourceMute),
            "flush_replay_buffer" => Self::Studio(Operation::FlushReplayBuffer),
            "toggle_recording" => Self::Studio(Operation::ToggleRecording),
            "toggle_streaming" => Self::Studio(Operation::ToggleStreaming),
            "add_chapter_marker" => {
                Self::Studio(Operation::AddChapterMarker { label: rest.to_owned() })
            }
            "split_recording" => Self::Studio(Operation::SplitRecording),
            "run_macro" => Self::Studio(Operation::RunMacro { name: rest.to_owned() }),
            "library_scan" => Self::Library(LibraryAction::Scan { root: rest.to_owned() }),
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
            "activate_profile" => Self::Surface(SurfaceAction::ActivateProfile { name: rest.to_owned() }),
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
        let trigger = MidiTrigger::parse(trigger)
            .ok_or_else(|| format!("Unknown trigger {trigger}"))?;
        let action = value
            .get("action")
            .ok_or("The binding needs an action")?;
        Ok(Self { trigger, action: MidiAction::from_json(action)? })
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
        Self { name: name.to_owned(), bindings: Vec::new() }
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
        Ok(Self { name: name.to_owned(), bindings })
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
    /// The colours each state uses.
    pub colors: FeedbackColors,
}

impl Default for FeedbackSettings {
    fn default() -> Self {
        Self { enabled: true, lights: true, colors: FeedbackColors::default() }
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
            Self::Note { channel, note, velocity, .. } => {
                let channel = (*channel).clamp(1, 16);
                vec![0x90 | (channel - 1), *note, *velocity]
            }
            Self::Control { channel, controller, value } => {
                let channel = (*channel).clamp(1, 16);
                vec![0xB0 | (channel - 1), *controller, *value]
            }
            Self::Program { channel, program } => {
                let channel = (*channel).clamp(1, 16);
                vec![0xC0 | (channel - 1), *program]
            }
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
        FeedbackEvent::Control { channel, controller: LIGHT_RED, value: color[0] },
        FeedbackEvent::Control { channel, controller: LIGHT_GREEN, value: color[1] },
        FeedbackEvent::Control { channel, controller: LIGHT_BLUE, value: color[2] },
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
        self.profiles.iter_mut().find(|profile| profile.name == name)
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
        match self.profiles.iter_mut().find(|held| held.name == profile.name) {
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
            .and_then(|name| self.profiles.iter().position(|profile| profile.name == name))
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
        self.learn = Some(LearnRequest { profile: profile.to_owned(), action });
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
            let binding = MidiBinding { trigger, action: request.action.clone() };
            let Some(profile) = self.profile_mut(&request.profile) else {
                return outcome;
            };
            profile.bindings.retain(|held| held.trigger != binding.trigger);
            profile.bindings.push(binding.clone());
            outcome.learned.push(binding);
            outcome.feedback.extend(self.light_feedback(FeedbackState::Idle));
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
            outcome.feedback.extend(self.echo_feedback(&binding.trigger, message));
        }
        if !outcome.fired.is_empty() {
            outcome.feedback.extend(self.light_feedback(FeedbackState::Fired));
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
            (
                MidiTrigger::Note { channel, .. },
                MidiMessage::NoteOn { note, velocity, .. },
            ) => {
                let channel = channel.unwrap_or(1).clamp(1, 16);
                vec![FeedbackEvent::Note { channel, note: *note, velocity: *velocity, hold_ms: 120 }]
            }
            (
                MidiTrigger::Control { channel, controller, .. },
                MidiMessage::ControlChange { value, .. },
            ) => {
                let channel = channel.unwrap_or(1).clamp(1, 16);
                vec![FeedbackEvent::Control { channel, controller: *controller, value: *value }]
            }
            (
                MidiTrigger::Program { channel, .. },
                MidiMessage::ProgramChange { program, .. },
            ) => {
                let channel = channel.unwrap_or(1).clamp(1, 16);
                vec![FeedbackEvent::Program { channel, program: *program }]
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
                *slot = list.get(index).and_then(Value::as_u64).unwrap_or(0).min(127) as u8;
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

/// Creates or replaces a profile.
fn profile_save(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .ok_or("The request needs a profile name")?;
    let mut saved = MidiControl::load(context.path)?;
    let profile = match request.get("profile") {
        Some(document) => MidiProfile::from_json(document)?,
        None => {
            let mut profile = MidiProfile::new(name);
            if let Some(list) = request.get("bindings").and_then(Value::as_array) {
                for entry in list {
                    profile.bindings.push(MidiBinding::from_json(entry)?);
                }
            }
            profile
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
    let trigger = MidiTrigger::parse(trigger).ok_or_else(|| format!("Unknown trigger {trigger}"))?;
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
    profile.bindings.push(MidiBinding { trigger, action: action.clone() });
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
    let trigger = MidiTrigger::parse(trigger).ok_or_else(|| format!("Unknown trigger {trigger}"))?;
    let mut saved = MidiControl::load(context.path)?;
    let name = profile_name(request, &saved, context.profile)?;
    let mut engine = engine_for(&saved, context.profile);
    let profile = engine
        .profile_mut(&name)
        .ok_or_else(|| format!("Unknown profile {name}"))?;
    let before = profile.bindings.len();
    profile.bindings.retain(|held| held.trigger != trigger);
    if profile.bindings.len() == before {
        return Err(format!("The profile {name} carries no binding for {trigger}"));
    }
    saved.profiles = engine.profiles().to_vec();
    saved.save(context.path)?;
    Ok(json!({ "profile": name, "removed": trigger.text() }))
}

/// Arms the mapping to learn a binding.
fn learn_start(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let action = target_action(request)?;
    let mut saved = MidiControl::load(context.path)?;
    let name = profile_name(request, &saved, context.profile)?;
    let mut engine = engine_for(&saved, context.profile);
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
    Ok(json!({ "profile": name, "learning": action.to_json() }))
}

/// Gives up the binding that was waiting for a message.
fn learn_cancel(context: &mut OperationContext<'_>) -> Result<Value, String> {
    let mut saved = MidiControl::load(context.path)?;
    let mut engine = engine_for(&saved, context.profile);
    let cancelled = engine.cancel_learn() || saved.learning.is_some();
    saved.learning = None;
    saved.save(context.path)?;
    Ok(json!({ "cancelled": cancelled }))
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
    if let Some(colors) = request.get("colors").and_then(Value::as_object) {
        let read = |name: &str, fallback: [u8; 3]| -> [u8; 3] {
            let Some(list) = colors.get(name).and_then(Value::as_array) else {
                return fallback;
            };
            let mut parts = [0u8; 3];
            for (index, slot) in parts.iter_mut().enumerate() {
                *slot = list.get(index).and_then(Value::as_u64).unwrap_or(0).min(127) as u8;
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
    if let Some(enabled) = context.feedback {
        saved.feedback.enabled = saved.feedback.enabled && enabled;
    }
    let mut engine = engine_for(&saved, context.profile);
    let bytes = message_bytes(request)?;
    let mut stream = MidiStream::new();
    let messages = stream.push(&bytes);
    let mut fired = Vec::new();
    let mut learned = Vec::new();
    let mut feedback_bytes = Vec::new();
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
        for event in &outcome.feedback {
            feedback_bytes.extend(event.to_bytes());
        }
    }
    if !learned.is_empty() {
        saved.profiles = engine.profiles().to_vec();
        // The message that answered the learn consumed it, so the next
        // message the surface sends fires the binding it produced.
        saved.learning = None;
        saved.save(context.path)?;
    }
    if !feedback_bytes.is_empty() {
        if let Some(port) = context.output {
            let mut output = disc_os_ffi::midi::MidiOutput::open(port)?;
            output
                .write(&feedback_bytes)
                .map_err(|error| format!("The MIDI output stopped carrying bytes: {error}"))?;
        }
    }
    Ok(json!({
        "messages": messages.len(),
        "fired": fired,
        "learned": learned,
        "feedback": feedback_bytes,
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
            let byte = entry
                .as_u64()
                .ok_or("Every byte must be a whole number")?;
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
            Ok(vec![status(0xE0), (value & 0x7F) as u8, ((value >> 7) & 0x7F) as u8])
        }
        "system" => {
            let name = message
                .get("event")
                .and_then(Value::as_str)
                .ok_or("The message needs an event")?;
            let byte = match name {
                "start" => 0xFA,
                "continue" => 0xFB,
                "stop" => 0xFC,
                "clock" => 0xF8,
                "reset" => 0xFF,
                "active_sensing" => 0xFE,
                _ => return Err(format!("Unknown system event {name}")),
            };
            Ok(vec![byte])
        }
        other => Err(format!("Unknown message kind {other}")),
    }
}

/// Applies one action the mapping fired.
///
/// An action the mapping itself owns has already been applied by the engine,
/// so it is reported rather than sent to the studio or the library.
fn apply_action(
    context: &mut OperationContext<'_>,
    action: &FiredAction,
) -> Result<Value, String> {
    if action.action.is_surface() {
        return Ok(json!({ "applied": "mapping" }));
    }
    context.sink.apply(&action.action)
}

/// Reads a port until the window closes and reports what the messages did.
fn listen(request: &Value, context: &mut OperationContext<'_>) -> Result<Value, String> {
    let port = context
        .input
        .ok_or("No MIDI input port is configured")?
        .to_owned();
    let window = request
        .get("duration_ms")
        .and_then(Value::as_u64)
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(5));
    let mut saved = MidiControl::load(context.path)?;
    if let Some(enabled) = context.feedback {
        saved.feedback.enabled = saved.feedback.enabled && enabled;
    }
    let mut engine = engine_for(&saved, context.profile);
    let mut input = disc_os_ffi::midi::MidiInput::open(&port)?;
    let mut output = match context.output {
        Some(port) => disc_os_ffi::midi::MidiOutput::open(port).ok(),
        None => None,
    };
    let mut stream = MidiStream::new();
    let mut buffer = [0u8; 256];
    let mut fired = Vec::new();
    let mut learned = Vec::new();
    let mut pending = Vec::new();
    let deadline = std::time::Instant::now() + window;
    while std::time::Instant::now() < deadline {
        let count = input
            .read_within(&mut buffer, Duration::from_millis(100))
            .map_err(|error| format!("The MIDI input stopped carrying bytes: {error}"))?;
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
            if let Some(port) = output.as_mut() {
                for event in &outcome.feedback {
                    let _ = port.write(&event.to_bytes());
                }
            }
        }
        if !pending.is_empty() {
            saved.profiles = engine.profiles().to_vec();
            saved.learning = None;
            saved.save(context.path)?;
            pending.clear();
        }
    }
    Ok(json!({ "fired": fired, "learned": learned }))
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
    kinds.insert("note", json!({ "kind": "note", "note": "0-127", "channel": "1-16" }));
    kinds.insert("cc", json!({ "kind": "cc", "controller": "0-127", "channel": "1-16" }));
    kinds.insert("prog", json!({ "kind": "prog", "program": "0-127", "channel": "1-16" }));
    kinds.insert("bend", json!({ "kind": "bend", "value": "0-16383", "channel": "1-16" }));
    kinds.insert("press", json!({ "kind": "press", "value": "0-127", "channel": "1-16" }));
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
            vec![MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 }]
        );
    }

    #[test]
    fn a_note_on_without_force_is_a_release() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0x91, 36, 0]);
        assert_eq!(
            messages,
            vec![MidiMessage::NoteOff { channel: 2, note: 36, velocity: 0 }]
        );
    }

    #[test]
    fn a_repeated_status_travels_as_the_running_status() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0xB0, 74, 100, 75, 20]);
        assert_eq!(
            messages,
            vec![
                MidiMessage::ControlChange { channel: 1, controller: 74, value: 100 },
                MidiMessage::ControlChange { channel: 1, controller: 75, value: 20 },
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
            vec![MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 }]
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
                MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 },
            ]
        );
    }

    #[test]
    fn an_exclusive_block_is_skipped_and_carries_no_action() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0xF0, 0x7E, 0x00, 0xF7, 0x90, 36, 100]);
        assert_eq!(
            messages,
            vec![MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 }]
        );
    }

    #[test]
    fn the_pitch_wheel_reads_as_a_centre_value() {
        let mut stream = MidiStream::new();
        let messages = stream.push(&[0xE0, 0x00, 0x40]);
        assert_eq!(
            messages,
            vec![MidiMessage::PitchBend { channel: 1, value: 8192 }]
        );
    }

    #[test]
    fn a_trigger_reads_back_from_its_name() {
        for trigger in [
            MidiTrigger::Note { channel: None, note: 36, velocity: None },
            MidiTrigger::Note { channel: Some(3), note: 36, velocity: Some(64) },
            MidiTrigger::Control { channel: None, controller: 74, value: None },
            MidiTrigger::Control { channel: Some(2), controller: 74, value: Some(127) },
            MidiTrigger::Program { channel: None, program: Some(5) },
            MidiTrigger::Program { channel: Some(1), program: None },
            MidiTrigger::PitchBend { channel: None, value: Some(8192) },
            MidiTrigger::PitchBend { channel: None, value: None },
            MidiTrigger::Pressure { channel: None, value: Some(64) },
            MidiTrigger::System(SystemEvent::Start),
        ] {
            let text = trigger.text();
            assert_eq!(MidiTrigger::parse(&text), Some(trigger), "{text}");
        }
    }

    #[test]
    fn a_trigger_matches_the_message_it_names() {
        let trigger = MidiTrigger::Note { channel: Some(1), note: 36, velocity: None };
        assert!(trigger.matches(&MidiMessage::NoteOn { channel: 1, note: 36, velocity: 10 }));
        assert!(!trigger.matches(&MidiMessage::NoteOn { channel: 2, note: 36, velocity: 10 }));
        assert!(!trigger.matches(&MidiMessage::NoteOn { channel: 1, note: 37, velocity: 10 }));
        assert!(!trigger.matches(&MidiMessage::NoteOff { channel: 1, note: 36, velocity: 0 }));
    }

    #[test]
    fn a_force_floor_keeps_a_light_press_from_firing() {
        let trigger = MidiTrigger::Note { channel: None, note: 36, velocity: Some(100) };
        assert!(!trigger.matches(&MidiMessage::NoteOn { channel: 1, note: 36, velocity: 99 }));
        assert!(trigger.matches(&MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 }));
    }

    #[test]
    fn a_pinned_control_only_fires_at_its_position() {
        let trigger = MidiTrigger::Control { channel: None, controller: 74, value: Some(127) };
        assert!(trigger.matches(&MidiMessage::ControlChange { channel: 1, controller: 74, value: 127 }));
        assert!(!trigger.matches(&MidiMessage::ControlChange { channel: 1, controller: 74, value: 0 }));
        assert!(!trigger.matches(&MidiMessage::ControlChange { channel: 1, controller: 75, value: 127 }));
    }

    #[test]
    fn a_bound_pad_fires_its_action() {
        let mut engine = MidiEngine::new();
        engine.put_profile(MidiProfile {
            name: "Studio".into(),
            bindings: vec![MidiBinding {
                trigger: MidiTrigger::Note { channel: None, note: 36, velocity: None },
                action: MidiAction::Studio(Operation::ToggleRecording),
            }],
        });
        engine.activate("Studio").expect("the profile exists");
        let outcome = engine.handle(&MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 });
        assert_eq!(outcome.fired.len(), 1);
        assert_eq!(outcome.fired[0].action, MidiAction::Studio(Operation::ToggleRecording));
    }

    #[test]
    fn a_learned_pad_becomes_the_binding_and_does_not_fire() {
        let mut engine = MidiEngine::new();
        engine.put_profile(MidiProfile::new("Studio"));
        engine.activate("Studio").expect("the profile exists");
        engine.learn("Studio", MidiAction::Studio(Operation::ToggleRecording)).expect("the profile exists");
        let outcome = engine.handle(&MidiMessage::NoteOn { channel: 1, note: 36, velocity: 100 });
        assert!(outcome.fired.is_empty());
        assert_eq!(outcome.learned.len(), 1);
        let profile = engine.profile("Studio").expect("the profile exists");
        assert_eq!(profile.bindings.len(), 1);
        assert_eq!(profile.bindings[0].action, MidiAction::Studio(Operation::ToggleRecording));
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
                    trigger: MidiTrigger::Note { channel: Some(1), note: 36, velocity: None },
                    action: MidiAction::Studio(Operation::SwitchScene { scene: "Intro".into() }),
                }],
            }],
            active: "Studio".into(),
            feedback: FeedbackSettings::default(),
            learning: None,
        };
        let document = saved.to_json();
        assert_eq!(MidiControl::from_json(&document).expect("the document reads back"), saved);
    }

    #[test]
    fn an_operation_reads_a_message_and_applies_what_it_fires() {
        let directory = std::env::temp_dir().join(format!(
            "disc-library-midi-control-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("the scratch folder");
        let path = directory.join(STATE_FILE);
        let mut recorder = Recorder { actions: Vec::new() };
        let mut context = OperationContext {
            path: &path,
            input: None,
            output: None,
            feedback: None,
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
        assert_eq!(result["fired"].as_array().expect("the fired actions").len(), 1);
        assert_eq!(recorder.actions, vec![MidiAction::Studio(Operation::ToggleRecording)]);
        let _ = fs::remove_dir_all(&directory);
    }
}
