//! The Windows MIDI runtime: the multimedia MIDI ports the system publishes
//! through the Windows multimedia MIDI interface.
//!
//! An input port registers a callback the system invokes for every incoming
//! message, so arriving bytes are collected without a poll of the driver's
//! own buffers. An output port writes short messages for channel-voice and
//! short system traffic, and prepared buffered messages for system-exclusive
//! traffic while keeping each buffer live until the driver marks it done and
//! unprepares it.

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
    /// The capabilities of one input port (`MIDIINCAPSA`).
    fn midiInGetDevCapsA(
        device: PointerSized,
        caps: *mut MidiInCaps,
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
    /// Resets an open input port and returns pending buffers.
    fn midiInReset(port: HmidiIn) -> ResultCode;
    /// Closes an open input port.
    fn midiInClose(port: HmidiIn) -> ResultCode;
    /// The number of output ports the system publishes.
    fn midiOutGetNumDevs() -> SystemUint;
    /// The capabilities of one output port (`MIDIOUTCAPSA`).
    fn midiOutGetDevCapsA(
        device: PointerSized,
        caps: *mut MidiOutCaps,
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
    fn midiOutPrepareHeader(
        port: HmidiOut,
        header: *mut MidiHeader,
        size: SystemUint,
    ) -> ResultCode;
    /// Releases a prepared buffer.
    fn midiOutUnprepareHeader(
        port: HmidiOut,
        header: *mut MidiHeader,
        size: SystemUint,
    ) -> ResultCode;
    /// Resets an open output port and releases any queued buffers.
    fn midiOutReset(port: HmidiOut) -> ResultCode;
    /// Closes an open output port.
    fn midiOutClose(port: HmidiOut) -> ResultCode;
}

/// The flag that asks the system to call back for every incoming message.
const CALLBACK_FUNCTION: u32 = 0x00030000;
/// The flag that asks the system not to call back at all.
const CALLBACK_NONE: u32 = 0x00000000;
/// The callback message (`MIM_DATA` / `MM_MIM_DATA`) that carries one incoming
/// short MIDI message.
const MESSAGE_DATA: SystemUint = 0x03C3;
/// The `MIDIHDR.dwFlags` bit the driver sets once it finishes with a buffer.
const MHDR_DONE: u32 = 0x00000001;
/// The multimedia error code returned when a buffer is still in use by the driver.
const MIDIERR_STILLPLAYING: ResultCode = 65;
/// Upper bound to wait for a buffered driver transfer before resetting the port.
const BUFFER_COMPLETION_TIMEOUT: Duration = Duration::from_secs(5);

/// The capabilities of one MIDI input port (`MIDIINCAPSA`, 1-byte packed per `mmeapi.h`).
#[allow(dead_code)]
#[repr(C, packed(1))]
struct MidiInCaps {
    manufacturer: u16,
    product: u16,
    driver_version: u32,
    name: [u8; 32],
    support: u32,
}

/// The capabilities of one MIDI output port (`MIDIOUTCAPSA`, 1-byte packed per `mmeapi.h`).
#[allow(dead_code)]
#[repr(C, packed(1))]
struct MidiOutCaps {
    manufacturer: u16,
    product: u16,
    driver_version: u32,
    name: [u8; 32],
    technology: u16,
    voices: u16,
    notes: u16,
    channel_mask: u16,
    support: u32,
}

/// The header that describes one buffered MIDI message (`MIDIHDR` in `mmeapi.h`).
///
/// Windows `mmeapi.h` wraps `MIDIHDR` in `#ifdef _WIN32` / `#include <pshpack1.h>`
/// (and `_WIN32` is defined on both 32-bit and 64-bit Windows), so `winmm.dll`
/// uses 1-byte packing on 64-bit Windows as well (`size = 112`, `lpNext` at 28,
/// `reserved` at 36, `dwOffset` at 44, `dwReserved` at 48; 64 bytes on 32-bit).
#[allow(dead_code)]
#[repr(C, packed(1))]
struct MidiHeader {
    data: *mut u8,
    buffer_length: u32,
    bytes_recorded: u32,
    user: PointerSized,
    flags: u32,
    next: *mut MidiHeader,
    reserved: PointerSized,
    offset: u32,
    dw_reserved: [PointerSized; 8],
}

/// Keeps `MidiHeader` on an 8-byte boundary so volatile reads of `flags`
/// (which sits at a 4-byte-aligned offset on both 32-bit and 64-bit Windows)
/// are always naturally aligned while `MidiHeader` itself keeps its exact
/// 1-byte-packed `mmeapi.h` ABI layout with no uninitialized padding bytes.
#[repr(C, align(8))]
struct AlignedMidiHeader(MidiHeader);

impl AlignedMidiHeader {
    fn flags_volatile(&self) -> u32 {
        // SAFETY: `self` is 8-byte aligned and `flags` is at offset 24 (64-bit)
        // or 16 (32-bit), both 4-byte aligned, and the allocation stays live
        // until unprepared.
        unsafe { ptr::read_volatile(ptr::addr_of!(self.0.flags)) }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<MidiHeader>() == 112);
    assert!(std::mem::align_of::<MidiHeader>() == 1);
    assert!(std::mem::align_of::<AlignedMidiHeader>() == 8);
    assert!(std::mem::offset_of!(MidiHeader, data) == 0);
    assert!(std::mem::offset_of!(MidiHeader, buffer_length) == 8);
    assert!(std::mem::offset_of!(MidiHeader, bytes_recorded) == 12);
    assert!(std::mem::offset_of!(MidiHeader, user) == 16);
    assert!(std::mem::offset_of!(MidiHeader, flags) == 24);
    assert!(std::mem::offset_of!(MidiHeader, next) == 28);
    assert!(std::mem::offset_of!(MidiHeader, reserved) == 36);
    assert!(std::mem::offset_of!(MidiHeader, offset) == 44);
    assert!(std::mem::offset_of!(MidiHeader, dw_reserved) == 48);
};

#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(std::mem::size_of::<MidiHeader>() == 64);
    assert!(std::mem::align_of::<MidiHeader>() == 1);
    assert!(std::mem::align_of::<AlignedMidiHeader>() == 8);
    assert!(std::mem::offset_of!(MidiHeader, data) == 0);
    assert!(std::mem::offset_of!(MidiHeader, buffer_length) == 4);
    assert!(std::mem::offset_of!(MidiHeader, bytes_recorded) == 8);
    assert!(std::mem::offset_of!(MidiHeader, user) == 12);
    assert!(std::mem::offset_of!(MidiHeader, flags) == 16);
    assert!(std::mem::offset_of!(MidiHeader, next) == 20);
    assert!(std::mem::offset_of!(MidiHeader, reserved) == 24);
    assert!(std::mem::offset_of!(MidiHeader, offset) == 28);
    assert!(std::mem::offset_of!(MidiHeader, dw_reserved) == 32);
};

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
        let name = match direction {
            Direction::Input => {
                let mut caps = MaybeUninit::<MidiInCaps>::zeroed();
                let size = std::mem::size_of::<MidiInCaps>() as SystemUint;
                // SAFETY: `caps` is a live, correctly sized `MIDIINCAPSA` allocation.
                let result =
                    unsafe { midiInGetDevCapsA(index as PointerSized, caps.as_mut_ptr(), size) };
                if result != 0 {
                    continue;
                }
                // SAFETY: the call reported success, so the capabilities are initialized.
                let caps = unsafe { caps.assume_init() };
                port_name(&caps.name)
            }
            Direction::Output => {
                let mut caps = MaybeUninit::<MidiOutCaps>::zeroed();
                let size = std::mem::size_of::<MidiOutCaps>() as SystemUint;
                // SAFETY: `caps` is a live, correctly sized `MIDIOUTCAPSA` allocation.
                let result =
                    unsafe { midiOutGetDevCapsA(index as PointerSized, caps.as_mut_ptr(), size) };
                if result != 0 {
                    continue;
                }
                // SAFETY: the call reported success, so the capabilities are initialized.
                let caps = unsafe { caps.assume_init() };
                port_name(&caps.name)
            }
        };
        found.push(MidiPort {
            id: index.to_string(),
            name: format!("{name} ({index})"),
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

/// Byte length of a single short MIDI message from its status byte.
fn short_message_len(status: u8) -> usize {
    match status {
        0xF8..=0xFF | 0xF6 => 1,
        0xC0..=0xDF | 0xF1 | 0xF3 => 2,
        0x80..=0xBF | 0xE0..=0xEF | 0xF2 => 3,
        _ => 1,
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
        let start = unsafe { midiInStart(handle) };
        if start != 0 {
            // SAFETY: `handle` was opened above and `state` is exclusively owned here.
            unsafe {
                midiInReset(handle);
                midiInClose(handle);
                drop(Box::from_raw(state));
            }
            return Err(format!("Cannot start MIDI input {port} ({start})"));
        }
        Ok(Self {
            handle,
            collected,
            state,
        })
    }

    /// Reads the bytes that arrived within the window.
    pub fn read_within(&mut self, buffer: &mut [u8], window: Duration) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let deadline = Instant::now() + window;
        loop {
            {
                let mut collected = self
                    .collected
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                if !collected.is_empty() {
                    let count = collected.len().min(buffer.len());
                    for (slot, byte) in buffer.iter_mut().take(count).zip(collected.drain(..count))
                    {
                        *slot = byte;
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
        // SAFETY: the handle was opened by this value; stopping, resetting, and
        // closing it ensures no driver callback can touch `self.state` before it
        // is freed.
        unsafe {
            midiInStop(self.handle);
            midiInReset(self.handle);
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
    let status = (packed & 0xff) as u8;
    let bytes = [
        status,
        ((packed >> 8) & 0xff) as u8,
        ((packed >> 16) & 0xff) as u8,
    ];
    let len = short_message_len(status);
    // SAFETY: `instance` is the pointer this library handed to the open call,
    // and it stays live until the port closes.
    let state = unsafe { &*(instance as *const Collected) };
    let mut collected = state
        .bytes
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    collected.extend_from_slice(&bytes[..len]);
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
        let result = unsafe { midiOutOpen(&mut handle, device, 0, 0, CALLBACK_NONE) };
        if result != 0 {
            return Err(format!("Cannot open MIDI output {port} ({result})"));
        }
        Ok(Self { handle })
    }

    /// Writes raw MIDI bytes to the port.
    ///
    /// A slice may carry one message or several concatenated messages. System
    /// exclusive frames (`0xF0..=0xF7`) travel through prepared long buffers;
    /// channel-voice, short system-common, and real-time frames travel through
    /// `midiOutShortMsg`.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let mut at = 0usize;
        while at < bytes.len() {
            let status = bytes[at];
            if status == 0xF0 {
                let end = bytes[at..]
                    .iter()
                    .position(|byte| *byte == 0xF7)
                    .map(|offset| at + offset + 1)
                    .unwrap_or(bytes.len());
                self.write_buffered(&bytes[at..end])?;
                at = end;
                continue;
            }
            if status < 0x80 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("MIDI output frame at offset {at} carries no status byte"),
                ));
            }
            let len = short_message_len(status);
            let available = (bytes.len() - at).min(len);
            let b0 = bytes[at] as u32;
            let b1 = if available >= 2 {
                bytes[at + 1] as u32
            } else {
                0
            };
            let b2 = if available >= 3 {
                bytes[at + 2] as u32
            } else {
                0
            };
            let packed = b0 | (b1 << 8) | (b2 << 16);
            // SAFETY: the handle is open and `packed` encodes a valid short MIDI frame.
            let result = unsafe { midiOutShortMsg(self.handle, packed) };
            if result != 0 {
                return Err(io::Error::other(format!(
                    "The MIDI output refused a message ({result})"
                )));
            }
            at += available;
        }
        Ok(bytes.len())
    }

    /// Writes one buffered system-exclusive message to the port, waiting until
    /// the driver finishes with the buffer and unpreparing it before releasing
    /// the memory.
    fn write_buffered(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let length = u32::try_from(bytes.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Buffered MIDI message exceeds 32-bit driver length",
            )
        })?;
        let mut buffer: Box<[u8]> = bytes.to_vec().into_boxed_slice();
        let mut header = Box::new(AlignedMidiHeader(MidiHeader {
            data: buffer.as_mut_ptr(),
            buffer_length: length,
            bytes_recorded: 0,
            user: 0,
            flags: 0,
            next: ptr::null_mut(),
            reserved: 0,
            offset: 0,
            dw_reserved: [0; 8],
        }));
        let size = std::mem::size_of::<MidiHeader>() as SystemUint;
        // SAFETY: `header` and `buffer` are heap-allocated and remain live and
        // unmoved until `midiOutUnprepareHeader` succeeds (or leaked on fatal
        // driver stall so the driver never observes freed memory).
        let prepare = unsafe { midiOutPrepareHeader(self.handle, &mut header.0, size) };
        if prepare != 0 {
            return Err(io::Error::other(format!(
                "The MIDI output could not prepare a buffer ({prepare})"
            )));
        }

        let written = unsafe { midiOutLongMsg(self.handle, &mut header.0, size) };
        let mut timed_out = false;
        if written == 0 {
            let deadline = Instant::now() + BUFFER_COMPLETION_TIMEOUT;
            while (header.flags_volatile() & MHDR_DONE) == 0 {
                if Instant::now() >= deadline {
                    timed_out = true;
                    unsafe {
                        midiOutReset(self.handle);
                    }
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        // Unprepare only after the driver is done (or reset), retrying if the
        // driver momentarily reports `MIDIERR_STILLPLAYING`.
        let unprepare_deadline = Instant::now() + BUFFER_COMPLETION_TIMEOUT;
        let mut unprepare = unsafe { midiOutUnprepareHeader(self.handle, &mut header.0, size) };
        let mut reset_sent = timed_out;
        while unprepare == MIDIERR_STILLPLAYING && Instant::now() < unprepare_deadline {
            if !reset_sent && (header.flags_volatile() & MHDR_DONE) == 0 {
                std::thread::sleep(Duration::from_millis(1));
            } else {
                if !reset_sent {
                    unsafe {
                        midiOutReset(self.handle);
                    }
                    reset_sent = true;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            unprepare = unsafe { midiOutUnprepareHeader(self.handle, &mut header.0, size) };
        }
        if unprepare == MIDIERR_STILLPLAYING {
            // The driver still claims ownership of the header/data pointers;
            // leaking them avoids a use-after-free while surfacing the error.
            std::mem::forget(header);
            std::mem::forget(buffer);
            return Err(io::Error::other(format!(
                "The MIDI output driver did not release its buffer ({unprepare})"
            )));
        }

        if written != 0 {
            return Err(io::Error::other(format!(
                "The MIDI output refused a buffered message ({written})"
            )));
        }
        if unprepare != 0 {
            return Err(io::Error::other(format!(
                "The MIDI output could not unprepare a buffer ({unprepare})"
            )));
        }
        if timed_out {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "The MIDI output timed out waiting for a buffered message to finish",
            ));
        }
        Ok(bytes.len())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        // SAFETY: the handle was opened by this value and is closed exactly once.
        unsafe {
            midiOutReset(self.handle);
            midiOutClose(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn win32_midi_caps_layouts_match_mmeapi_abi() {
        assert_eq!(size_of::<MidiInCaps>(), 44);
        assert_eq!(offset_of!(MidiInCaps, manufacturer), 0);
        assert_eq!(offset_of!(MidiInCaps, product), 2);
        assert_eq!(offset_of!(MidiInCaps, driver_version), 4);
        assert_eq!(offset_of!(MidiInCaps, name), 8);
        assert_eq!(offset_of!(MidiInCaps, support), 40);

        assert_eq!(size_of::<MidiOutCaps>(), 52);
        assert_eq!(offset_of!(MidiOutCaps, manufacturer), 0);
        assert_eq!(offset_of!(MidiOutCaps, product), 2);
        assert_eq!(offset_of!(MidiOutCaps, driver_version), 4);
        assert_eq!(offset_of!(MidiOutCaps, name), 8);
        assert_eq!(offset_of!(MidiOutCaps, technology), 40);
        assert_eq!(offset_of!(MidiOutCaps, voices), 42);
        assert_eq!(offset_of!(MidiOutCaps, notes), 44);
        assert_eq!(offset_of!(MidiOutCaps, channel_mask), 46);
        assert_eq!(offset_of!(MidiOutCaps, support), 48);
    }

    #[test]
    fn win32_midi_header_layout_matches_mmeapi_abi() {
        let ptr_size = size_of::<PointerSized>();
        assert_eq!(std::mem::align_of::<MidiHeader>(), 1);
        assert_eq!(std::mem::align_of::<AlignedMidiHeader>(), 8);
        if ptr_size == 8 {
            assert_eq!(size_of::<MidiHeader>(), 112);
            assert_eq!(offset_of!(MidiHeader, data), 0);
            assert_eq!(offset_of!(MidiHeader, buffer_length), 8);
            assert_eq!(offset_of!(MidiHeader, bytes_recorded), 12);
            assert_eq!(offset_of!(MidiHeader, user), 16);
            assert_eq!(offset_of!(MidiHeader, flags), 24);
            assert_eq!(offset_of!(MidiHeader, next), 28);
            assert_eq!(offset_of!(MidiHeader, reserved), 36);
            assert_eq!(offset_of!(MidiHeader, offset), 44);
            assert_eq!(offset_of!(MidiHeader, dw_reserved), 48);
        } else {
            assert_eq!(size_of::<MidiHeader>(), 64);
            assert_eq!(offset_of!(MidiHeader, data), 0);
            assert_eq!(offset_of!(MidiHeader, buffer_length), 4);
            assert_eq!(offset_of!(MidiHeader, bytes_recorded), 8);
            assert_eq!(offset_of!(MidiHeader, user), 12);
            assert_eq!(offset_of!(MidiHeader, flags), 16);
            assert_eq!(offset_of!(MidiHeader, next), 20);
            assert_eq!(offset_of!(MidiHeader, reserved), 24);
            assert_eq!(offset_of!(MidiHeader, offset), 28);
            assert_eq!(offset_of!(MidiHeader, dw_reserved), 32);
        }
        assert_eq!(offset_of!(MidiHeader, flags) % 4, 0);
    }

    #[test]
    fn win32_callback_message_and_short_lengths_are_exact() {
        assert_eq!(MESSAGE_DATA, 0x03C3);
        assert_eq!(short_message_len(0x90), 3);
        assert_eq!(short_message_len(0x80), 3);
        assert_eq!(short_message_len(0xB2), 3);
        assert_eq!(short_message_len(0xE0), 3);
        assert_eq!(short_message_len(0xF2), 3);
        assert_eq!(short_message_len(0xC0), 2);
        assert_eq!(short_message_len(0xD5), 2);
        assert_eq!(short_message_len(0xF1), 2);
        assert_eq!(short_message_len(0xF3), 2);
        assert_eq!(short_message_len(0xF6), 1);
        assert_eq!(short_message_len(0xF8), 1);
        assert_eq!(short_message_len(0xFA), 1);
    }

    #[test]
    fn windows_output_port_names_are_not_corrupted_and_buffered_sysex_succeeds() {
        let outputs = outputs();
        for port in &outputs {
            assert!(
                !port.name.starts_with("MIDI port ("),
                "port name should carry the real WinMM driver name, got {:?}",
                port.name
            );
        }
        if let Some(first) = outputs.first() {
            let mut out = Output::open(&first.id).expect("open real Windows MIDI output");
            // Verify live winmm.dll enforces the 1-byte-packed MIDIHDR ABI:
            // `midiOutPrepareHeader` rejects sizes below `offset_of!(MidiHeader, offset)`
            // (44 on 64-bit, 28 on 32-bit) with MMSYSERR_INVALPARAM (11) and accepts
            // the packed Win3.1 minimum and full 112/64-byte packed header.
            let mut probe_buf = [0xF0u8, 0x7E, 0x7F, 0x06, 0x01, 0xF7];
            let mut probe_hdr = Box::new(AlignedMidiHeader(MidiHeader {
                data: probe_buf.as_mut_ptr(),
                buffer_length: probe_buf.len() as u32,
                bytes_recorded: 0,
                user: 0,
                flags: 0,
                next: ptr::null_mut(),
                reserved: 0,
                offset: 0,
                dw_reserved: [0; 8],
            }));
            let min_packed = offset_of!(MidiHeader, offset) as SystemUint;
            let reject =
                unsafe { midiOutPrepareHeader(out.handle, &mut probe_hdr.0, min_packed - 1) };
            assert_eq!(
                reject, 11,
                "expected MMSYSERR_INVALPARAM below packed offsetof(dwOffset)"
            );
            let accept_min =
                unsafe { midiOutPrepareHeader(out.handle, &mut probe_hdr.0, min_packed) };
            assert_eq!(
                accept_min, 0,
                "expected packed offsetof(dwOffset) to prepare cleanly"
            );
            assert_eq!(
                unsafe { midiOutUnprepareHeader(out.handle, &mut probe_hdr.0, min_packed) },
                0
            );
            // Concatenated short messages (All Notes Off + Note Off) and a harmless
            // Universal Non-Realtime Identity Request SysEx frame.
            assert_eq!(
                out.write(&[0xB0, 123, 0, 0x80, 60, 0])
                    .expect("short write"),
                6
            );
            assert_eq!(
                out.write(&[0xF0, 0x7E, 0x7F, 0x06, 0x01, 0xF7])
                    .expect("buffered sysex write"),
                6
            );
        }
    }
}
