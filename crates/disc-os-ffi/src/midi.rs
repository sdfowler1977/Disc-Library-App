//! The operating system's MIDI runtime: the ports a host publishes, and the
//! bytes that travel over one port.
//!
//! The runtime stays thin on purpose. It enumerates the MIDI ports the host
//! publishes, opens one for reading or writing, and moves raw MIDI bytes
//! across it. Message parsing, bindings, profiles, learn and live feedback
//! are product logic and sit above this layer, so the same behaviour is
//! reachable with or without a control surface attached.
//!
//! A raw MIDI port carries bytes in both directions, so a host that publishes
//! one plug publishes it as an input and as an output.

use std::io;
use std::time::Duration;

/// Which way a port carries bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Bytes flow from a device into the program.
    Input,
    /// Bytes flow from the program out to a device.
    Output,
}

/// One MIDI port the host publishes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MidiPort {
    /// The port's handle: the device path on Linux, the device index on
    /// Windows.
    pub id: String,
    /// The port's name as the host reports it.
    pub name: String,
    /// The direction the port carries bytes.
    pub direction: Direction,
}

/// The MIDI ports the host publishes in one direction.
pub fn ports(direction: Direction) -> Vec<MidiPort> {
    match direction {
        Direction::Input => platform::inputs(),
        Direction::Output => platform::outputs(),
    }
}

/// A port opened for reading.
pub struct MidiInput {
    inner: platform::Input,
}

impl MidiInput {
    /// Opens a published input port for reading.
    pub fn open(port: &str) -> Result<Self, String> {
        Ok(Self {
            inner: platform::Input::open(port)?,
        })
    }

    /// Reads the bytes that arrived within the window.
    ///
    /// Returns the byte count; zero means the port had nothing to say before
    /// the window closed.
    pub fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
        self.inner.read_within(buffer, window)
    }
}

/// A port opened for writing.
pub struct MidiOutput {
    inner: platform::Output,
}

impl MidiOutput {
    /// Opens a published output port for writing.
    pub fn open(port: &str) -> Result<Self, String> {
        Ok(Self {
            inner: platform::Output::open(port)?,
        })
    }

    /// Writes raw MIDI bytes to the port.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.inner.write(bytes)
    }
}

#[cfg(target_os = "linux")]
#[path = "midi_linux.rs"]
mod midi_linux;
#[cfg(windows)]
#[path = "midi_win.rs"]
mod midi_win;

#[cfg(target_os = "linux")]
mod platform {
    pub use super::midi_linux::{inputs, outputs, Input, Output};
}

#[cfg(windows)]
mod platform {
    pub use super::midi_win::{inputs, outputs, Input, Output};
}

#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use std::io;
    use std::time::Duration;

    use super::MidiPort;

    /// A host without a MIDI runtime publishes no ports.
    pub fn inputs() -> Vec<MidiPort> {
        Vec::new()
    }

    /// A host without a MIDI runtime publishes no ports.
    pub fn outputs() -> Vec<MidiPort> {
        Vec::new()
    }

    /// A port that carries nothing.
    pub struct Input;

    impl Input {
        /// Reports that this host publishes no MIDI runtime.
        pub fn open(_port: &str) -> Result<Self, String> {
            Err("This host publishes no MIDI runtime".into())
        }

        /// Reports that no bytes arrived.
        pub fn read_within(&mut self, _buffer: &mut [u8], _window: Duration) -> io::Result<usize> {
            Ok(0)
        }
    }

    /// A port that carries nothing.
    pub struct Output;

    impl Output {
        /// Reports that this host publishes no MIDI runtime.
        pub fn open(_port: &str) -> Result<Self, String> {
            Err("This host publishes no MIDI runtime".into())
        }

        /// Reports that no bytes were written.
        pub fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
            Ok(0)
        }
    }
}
