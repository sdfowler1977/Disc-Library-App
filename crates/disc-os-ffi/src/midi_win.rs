//! The Windows MIDI runtime: the multimedia MIDI ports the system publishes
//! through the Windows multimedia MIDI interface.
//!
//! An input port registers a callback the system invokes for every incoming
//! message, so arriving bytes are collected without a poll of the driver's
//! own buffers. An output port writes short messages for channel-voice and
//! real-time traffic, and buffered messages for system-common traffic.

use std::ffi::c_void;
use std::io;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Direction, MidiPort};

/// An opaque input port handle.
type HmidiIn = *mut c_void;
/// An opaque output port handle.
type HmidiOut = *mut c_void;
/// The system's result code for a multimedia call.
type ResultCode = u32;
/// The system's unsigned integer type.
type SystemUint = u32;
/// The system's pointer-sized integer type.
type PointerSized = usize;

#[link(name = "winmm")]
extern "system" {
    /// The number of input ports the system publishes.
    fn midiInGetNumDevs() -> SystemUint;
    /// The capabilities of one input port.
    fn midiInGetDevCapsA(
        device: SystemUint,
        caps: *mut MidiCaps,
        size: SystemUint,
    ) -> ResultCode;
    /// Opens one input port.
    fn midiInOpen(
        port: *mut HmidiIn,
        device: SystemUint,
        callback: PointerSized,
        instance: PointerSized,
        flags: u32,
    ) -> ResultCode;
    /// Starts an open input port.
    fn midiInStart(port: HmidiIn) -> ResultCode;
    /// Stops an open input port.
    fn midiInStop(port: HmidiIn) -> ResultCode;
    /// Closes an open input port.
    fn midiInClose(port: HmidiIn) -> ResultCode;
    /// The number of output ports the system publishes.
    fn midiOutGetNumDevs() -> SystemUint;
    /// The capabilities of one output port.
    fn midiOutGetDevCapsA(
        device: SystemUint,
        caps: *mut MidiCaps,
        size: SystemUint,
    ) -> ResultCode;
    /// Opens one output port.
    fn midiOutOpen(
        port: *mut HmidiOut,
        device: SystemUint,
        callback: PointerSized,
        instance: PointerSized,
        flags: u32,
    ) -> ResultCode;
    /// Writes one short message to an open output port.
    fn midiOutShortMsg(port: HmidiOut, message: u32) -> ResultCode;
    /// Writes one buffered message to an open output port.
    fn midiOutLongMsg(port: HmidiOut, header: *mut MidiHeader, size: SystemUint) -> ResultCode;
    /// Prepares a buffer for a buffered message.
    fn midiOutPrepareHeader(port: HmidiOut, header: *mut MidiHeader, size: SystemUint) -> ResultCode;
    /// Releases a prepared buffer.
    fn midiOutUnprepareHeader(port: HmidiOut, header: *mut MidiHeader, size: SystemUint) -> ResultCode;
    /// Closes an open output port.
    fn midiOutClose(port: HmidiOut) -> ResultCode;
}

/// The flag that asks the system to call back for every incoming message.
const CALLBACK_FUNCTION: u32 = 0x00030000;
/// The flag that asks the system not to call back at all.
const CALLBACK_NONE: u32 = 0x00000000;
/// The callback message that carries one incoming MIDI message.
const MESSAGE_DATA: SystemUint = 0x3C;

/// The capabilities of one MIDI port.
#[allow(dead_code)]
#[repr(C)]
struct MidiCaps {
    manufacturer: u16,
    product: u16,
    name: [u8; 32],
    flags: u32,
    support: u32,
}

/// The header that describes one buffered MIDI message.
#[allow(dead_code)]
#[repr(C)]
struct MidiHeader {
    data: *mut u8,
    buffer_length: u32,
    bytes_recorded: u32,
    user: PointerSized,
    flags: u32,
    next: PointerSized,
    reserved: PointerSized,
    port: *mut c_void,
}

/// The bytes an open input port has collected.
struct Collected {
    bytes: Arc<Mutex<Vec<u8>>>,
}

/// The ports the system publishes for reading.
pub fn inputs() -> Vec<MidiPort> {
    ports(Direction::Input)
}

/// The ports the system publishes for writing.
pub fn outputs() -> Vec<MidiPort> {
    ports(Direction::Output)
}

/// Every MIDI port the system publishes, in one direction.
fn ports(direction: Direction) -> Vec<MidiPort> {
    // SAFETY: the count call takes no arguments and touches no memory.
    let count = unsafe {
        match direction {
            Direction::Input => midiInGetNumDevs(),
            Direction::Output => midiOutGetNumDevs(),
        }
    };
    let mut found = Vec::new();
    for index in 0..count {
        let mut caps = MaybeUninit::<MidiCaps>::zeroed();
        let size = std::mem::size_of::<MidiCaps>() as SystemUint;
        // SAFETY: `caps` is a live, correctly sized allocation the call fills in.
        let result = unsafe {
            match direction {
                Direction::Input => midiInGetDevCapsA(index, caps.as_mut_ptr(), size),
                Direction::Output => midiOutGetDevCapsA(index, caps.as_mut_ptr(), size),
            }
        };
        if result != 0 {
            continue;
        }
        // SAFETY: the call reported success, so the capabilities are written.
        let caps = unsafe { caps.assume_init() };
        found.push(MidiPort {
            id: index.to_string(),
            name: format!("{} ({index})", port_name(&caps.name)),
            direction,
        });
    }
    found
}

/// The name a port reports, with the padding the system stores trimmed off.
fn port_name(raw: &[u8; 32]) -> String {
    let end = raw.iter().position(|byte| *byte == 0).unwrap_or(raw.len());
    let text = String::from_utf8_lossy(&raw[..end]).trim().to_owned();
    if text.is_empty() {
        "MIDI port".to_owned()
    } else {
        text
    }
}

/// A system MIDI port opened for reading.
pub struct Input {
    handle: HmidiIn,
    collected: Arc<Mutex<Vec<u8>>>,
    state: *mut Collected,
}

impl Input {
    /// Opens a published MIDI port for reading.
    pub fn open(port: &str) -> Result<Self, String> {
        let device: SystemUint = port
            .parse()
            .map_err(|_| format!("Unknown MIDI input {port}"))?;
        let collected = Arc::new(Mutex::new(Vec::new()));
        let state = Box::into_raw(Box::new(Collected {
            bytes: Arc::clone(&collected),
        }));
        let mut handle: HmidiIn = ptr::null_mut();
        // SAFETY: `handle` and `state` are live allocations the call stores into.
        let result = unsafe {
            midiInOpen(
                &mut handle,
                device,
                midi_in_proc as *const () as PointerSized,
                state as PointerSized,
                CALLBACK_FUNCTION,
            )
        };
        if result != 0 {
            // SAFETY: `state` came from `Box::into_raw` and is used nowhere else.
            unsafe { drop(Box::from_raw(state)) };
            return Err(format!("Cannot open MIDI input {port} ({result})"));
        }
        // SAFETY: the handle is open and belongs to this value.
        unsafe { midiInStart(handle) };
        Ok(Self { handle, collected, state })
    }

    /// Reads the bytes that arrived within the window.
    pub fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
        let deadline = Instant::now() + window;
        loop {
            {
                let mut collected = self.collected.lock().unwrap_or_else(|error| error.into_inner());
                if !collected.is_empty() {
                    let count = collected.len().min(buffer.len());
                    for slot in buffer.iter_mut().take(count) {
                        *slot = collected.remove(0);
                    }
                    return Ok(count);
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(0);
            }
            std::thread::sleep((deadline - now).min(Duration::from_millis(2)));
        }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: the handle was opened by this value and is closed exactly once.
        unsafe {
            midiInStop(self.handle);
            midiInClose(self.handle);
            drop(Box::from_raw(self.state));
        }
    }
}

/// The callback the system invokes for every incoming MIDI message.
unsafe extern "system" fn midi_in_proc(
    _handle: HmidiIn,
    message: SystemUint,
    instance: PointerSized,
    parameter: PointerSized,
    _timestamp: PointerSized,
) {
    if message != MESSAGE_DATA || instance == 0 {
        return;
    }
    let packed = parameter as u32;
    let bytes = [
        (packed & 0xff) as u8,
        ((packed >> 8) & 0xff) as u8,
        ((packed >> 16) & 0xff) as u8,
    ];
    // SAFETY: `instance` is the pointer this library handed to the open call,
    // and it stays live until the port closes.
    let state = unsafe { &*(instance as *const Collected) };
    let mut collected = state.bytes.lock().unwrap_or_else(|error| error.into_inner());
    collected.extend_from_slice(&bytes);
}

/// A system MIDI port opened for writing.
pub struct Output {
    handle: HmidiOut,
}

impl Output {
    /// Opens a published MIDI port for writing.
    pub fn open(port: &str) -> Result<Self, String> {
        let device: SystemUint = port
            .parse()
            .map_err(|_| format!("Unknown MIDI output {port}"))?;
        let mut handle: HmidiOut = ptr::null_mut();
        // SAFETY: `handle` is a live allocation the call stores into.
        let result = unsafe {
            midiOutOpen(
                &mut handle,
                device,
                0,
                0,
                CALLBACK_NONE,
            )
        };
        if result != 0 {
            return Err(format!("Cannot open MIDI output {port} ({result})"));
        }
        Ok(Self { handle })
    }

    /// Writes raw MIDI bytes to the port.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let status = bytes[0];
        if status >= 0xF0 {
            return self.write_buffered(bytes);
        }
        let packed = (status as u32)
            | ((bytes.get(1).copied().unwrap_or(0) as u32) << 8)
            | ((bytes.get(2).copied().unwrap_or(0) as u32) << 16);
        // SAFETY: the handle is open and the message is a channel-voice frame.
        let result = unsafe { midiOutShortMsg(self.handle, packed) };
        if result != 0 {
            return Err(io::Error::other(format!(
                "The MIDI output refused a message ({result})"
            )));
        }
        Ok(bytes.len())
    }

    /// Writes one buffered message to the port.
    fn write_buffered(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut buffer = bytes.to_vec();
        let mut header = MidiHeader {
            data: buffer.as_mut_ptr(),
            buffer_length: bytes.len() as u32,
            bytes_recorded: 0,
            user: 0,
            flags: 0,
            next: 0,
            reserved: 0,
            port: ptr::null_mut(),
        };
        let size = std::mem::size_of::<MidiHeader>() as SystemUint;
        // SAFETY: `header` and `buffer` stay live until the buffer is released.
        let result = unsafe {
            midiOutPrepareHeader(self.handle, &mut header, size);
            let written = midiOutLongMsg(self.handle, &mut header, size);
            midiOutUnprepareHeader(self.handle, &mut header, size);
            written
        };
        if result != 0 {
            return Err(io::Error::other(format!(
                "The MIDI output refused a buffered message ({result})"
            )));
        }
        Ok(bytes.len())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        // SAFETY: the handle was opened by this value and is closed exactly once.
        unsafe { midiOutClose(self.handle) };
    }
}
