//! Native Linux live desktop loopback and microphone audio capture.
//!
//! 100% self-contained pure-Rust OS protocol & kernel-interface implementation
//! (zero external binaries, zero `dlopen`, zero runtime shared libraries, R1 compliant):
//!
//! 1. **PipeWire / PulseAudio Native Unix Socket Protocol** — speaks the standard
//!    PulseAudio Native Protocol (`pstream` + `tagstruct`) directly over
//!    `$PULSE_SERVER` / `$XDG_RUNTIME_DIR/pulse/native` / `/run/user/<uid>/pulse/native`,
//!    working transparently with both modern PipeWire (`pipewire-pulse`) and
//!    PulseAudio daemons to capture 48 kHz stereo S16LE desktop loopback
//!    (`@DEFAULT_MONITOR@`), microphone (`@DEFAULT_SOURCE@`), and strict
//!    per-application streams.
//! 2. **Direct Linux Kernel ALSA PCM Interface (`/dev/snd/pcmC*D*c`)** — opens
//!    ALSA kernel PCM capture device nodes directly and configures 48 kHz S16LE
//!    interleaved capture via standard Linux `<sound/asound.h>` `ioctl` calls
//!    (`SNDRV_PCM_IOCTL_HW_PARAMS`, `SW_PARAMS`, `PREPARE`, `READI_FRAMES`) with
//!    `poll`-driven bounded waits and automatic XRUN recovery.
//!
//! Captured samples flow through a bounded ring buffer (`AudioRingBuffer`,
//! capped at ~250 ms) so live studio/basic capture loops pull audio with zero
//! blocking and bounded latency.

use std::collections::VecDeque;

/// Maximum buffered audio in stereo 48 kHz i16 samples (~250 ms = 12,000 stereo frames = 24,000 samples).
pub const MAX_RING_SAMPLES: usize = 48_000 / 4 * 2;

/// Which Linux OS audio backend is actively delivering samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxAudioBackend {
    /// PipeWire daemon detected (`pipewire-0` runtime socket) accessed over its
    /// native `pipewire-pulse` Unix domain socket protocol.
    PipeWirePulse,
    /// PulseAudio server accessed over its native Unix domain socket protocol.
    PulseAudio,
    /// Direct Linux kernel ALSA PCM capture device (`/dev/snd/pcmC*D*c`).
    Alsa,
}

impl LinuxAudioBackend {
    pub const fn label(self) -> &'static str {
        match self {
            Self::PipeWirePulse => "PipeWire",
            Self::PulseAudio => "PulseAudio",
            Self::Alsa => "ALSA",
        }
    }
}

/// Summary of the Linux host's live audio capabilities and discovered ALSA cards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinuxAudioProbe {
    pub pipewire_runtime: bool,
    pub pulse_simple_available: bool,
    pub alsa_available: bool,
    pub alsa_cards: Vec<String>,
}

/// Active Linux audio application candidate discovered for per-application capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinuxAudioAppInfo {
    pub pid: u32,
    pub name: String,
    pub stream_device: String,
}

/// Bounded PCM16 interleaved ring buffer shared between the Linux
/// audio capture worker thread and the real-time video/studio loop.
#[derive(Debug)]
pub struct AudioRingBuffer {
    samples: VecDeque<i16>,
    capacity: usize,
    channels: usize,
    dropped_samples: u64,
}

impl AudioRingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self::new_channels(capacity, 2)
    }

    pub fn new_channels(capacity: usize, channels: usize) -> Self {
        let channels = channels.clamp(1, 8);
        let cap = (capacity.max(channels * 2) / channels) * channels;
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            channels,
            dropped_samples: 0,
        }
    }

    pub fn channels(&self) -> usize { self.channels }

    /// Append stereo-interleaved i16 samples, evicting the oldest stereo pairs
    /// if the ring exceeds its latency cap so live capture never builds lag.
    pub fn push_stereo(&mut self, incoming: &[i16]) {
        self.push_interleaved(incoming);
    }

    pub fn push_interleaved(&mut self, incoming: &[i16]) {
        let ch = self.channels;
        let aligned_len = incoming.len() / ch * ch;
        if aligned_len == 0 {
            return;
        }
        let slice = &incoming[..aligned_len];
        if slice.len() >= self.capacity {
            let skip = slice.len() - self.capacity;
            self.dropped_samples = self
                .dropped_samples
                .saturating_add(self.samples.len() as u64 + skip as u64);
            self.samples.clear();
            self.samples.extend(&slice[skip..]);
            return;
        }
        let overflow = (self.samples.len() + slice.len()).saturating_sub(self.capacity);
        if overflow > 0 {
            let drop_count = overflow.div_ceil(ch) * ch;
            let actual = drop_count.min(self.samples.len());
            self.samples.drain(..actual);
            self.dropped_samples = self.dropped_samples.saturating_add(actual as u64);
        }
        self.samples.extend(slice.iter().copied());
    }

    /// Append mono i16 samples, promoting each sample cleanly to both L & R channels.
    pub fn push_mono(&mut self, incoming: &[i16]) {
        if incoming.is_empty() {
            return;
        }
        if self.channels == 1 { self.push_interleaved(incoming); return; }
        let mut stereo = Vec::with_capacity(incoming.len() * self.channels);
        for &s in incoming {
            for _ in 0..self.channels { stereo.push(s); }
        }
        self.push_interleaved(&stereo);
    }

    /// Drain all currently buffered stereo 48 kHz samples as little-endian PCM16 bytes.
    pub fn drain_le_bytes(&mut self) -> Vec<u8> {
        let aligned_len = self.samples.len() / self.channels * self.channels;
        if aligned_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(aligned_len * 2);
        for _ in 0..aligned_len {
            if let Some(s) = self.samples.pop_front() {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out
    }

    /// Number of stereo-interleaved samples currently queued.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }
}

/// Convert raw little-endian S16LE bytes into i16 samples.
pub fn decode_s16le_bytes(bytes: &[u8], into: &mut Vec<i16>) {
    into.clear();
    into.reserve(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        into.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

/// Build candidate PipeWire/PulseAudio per-application monitor device names for
/// a specific process ID and/or application name.
///
/// Strictly excludes desktop-wide monitors (`@DEFAULT_MONITOR@`, `@DEFAULT_SOURCE@`,
/// `default`) so a per-application track can never silently publish the desktop mix
/// under an application's label.
pub fn application_capture_device_candidates(pid: u32, app_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    if pid > 0 {
        out.push(format!("app.{pid}.monitor"));
        out.push(format!("application.process.id={pid}"));
        out.push(format!("pipewire.node.target.pid={pid}"));
    }
    let trimmed = app_name.trim();
    if !trimmed.is_empty() {
        let slug: String = trimmed
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        if !slug.is_empty() {
            out.push(format!("app.{slug}.monitor"));
        }
        out.push(format!("application.name={trimmed}"));
    }
    out
}

/// Parse `/proc/asound/cards` text into human-readable card labels.
pub fn parse_proc_asound_cards(text: &str) -> Vec<String> {
    let mut cards = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_digit())
            && trimmed.contains('[')
            && trimmed.contains("]:")
        {
            if let Some((_, rest)) = trimmed.split_once("]:") {
                let desc = rest.trim();
                if !desc.is_empty() {
                    cards.push(desc.to_owned());
                }
            }
        }
    }
    cards
}

/// Parse `/proc/asound/cards` into `(card_index, short_id, description)` entries
/// so ALSA device specs like `hw:Loopback,1,0` or `plughw:0,0` resolve directly
/// to `/dev/snd/pcmC<card>D<dev>c` kernel device nodes without `libasound`.
pub fn parse_proc_asound_card_entries(text: &str) -> Vec<(u32, String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let Some((idx_part, rest)) = trimmed.split_once('[') else {
            continue;
        };
        let Ok(card_idx) = idx_part.trim().parse::<u32>() else {
            continue;
        };
        let Some((short_id, desc)) = rest.split_once("]:") else {
            continue;
        };
        out.push((
            card_idx,
            short_id.trim().to_owned(),
            desc.trim().to_owned(),
        ));
    }
    out
}

/// Resolve an ALSA capture device specification (`hw:Loopback,1,0`, `plughw:0,0`,
/// `/dev/snd/pcmC0D0c`, `default`, etc.) against parsed `/proc/asound/cards`
/// entries into concrete `/dev/snd/pcmC<card>D<dev>c` candidate paths.
pub fn resolve_alsa_capture_dev_nodes(
    spec: &str,
    cards: &[(u32, String, String)],
) -> Vec<String> {
    let trimmed = spec.trim();
    if trimmed.starts_with("/dev/snd/pcmC") && trimmed.ends_with('c') {
        return vec![trimmed.to_owned()];
    }
    let body = trimmed
        .strip_prefix("plughw:")
        .or_else(|| trimmed.strip_prefix("hw:"))
        .or_else(|| trimmed.strip_prefix("dsnoop:"));
    if let Some(params) = body {
        let parts: Vec<&str> = params.split(',').collect();
        if let Some(&card_tok) = parts.first() {
            let dev_idx = parts
                .get(1)
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(0);
            if let Ok(card_idx) = card_tok.trim().parse::<u32>() {
                return vec![format!("/dev/snd/pcmC{card_idx}D{dev_idx}c")];
            }
            for (idx, short_id, desc) in cards {
                if short_id.eq_ignore_ascii_case(card_tok.trim())
                    || desc
                        .to_ascii_lowercase()
                        .contains(&card_tok.trim().to_ascii_lowercase())
                {
                    return vec![format!("/dev/snd/pcmC{idx}D{dev_idx}c")];
                }
            }
        }
        return Vec::new();
    }
    if matches!(trimmed, "default" | "pipewire" | "pulse" | "") {
        let mut nodes = Vec::new();
        for (idx, _, _) in cards {
            nodes.push(format!("/dev/snd/pcmC{idx}D0c"));
        }
        if nodes.is_empty() {
            nodes.push("/dev/snd/pcmC0D0c".to_owned());
        }
        return nodes;
    }
    Vec::new()
}

// ===========================================================================
// Pure-Rust PulseAudio / PipeWire-Pulse Native Protocol Codec (Wire Framing)
// ===========================================================================

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) mod pa_proto {
    /// PulseAudio `pstream` packet descriptor size (20 bytes, big-endian).
    pub const PSTREAM_HEADER_LEN: usize = 20;
    /// Control channel sentinel (`PA_INVALID_INDEX` = `0xFFFF_FFFF`).
    pub const CHANNEL_CONTROL: u32 = u32::MAX;
    /// PulseAudio protocol commands.
    pub const PA_COMMAND_ERROR: u32 = 0;
    pub const PA_COMMAND_REPLY: u32 = 2;
    pub const PA_COMMAND_CREATE_RECORD_STREAM: u32 = 6;
    pub const PA_COMMAND_DELETE_RECORD_STREAM: u32 = 7;
    pub const PA_COMMAND_AUTH: u32 = 8;
    pub const PA_COMMAND_SET_CLIENT_NAME: u32 = 9;
    /// Negotiated protocol version (30 = standard desktop PulseAudio / PipeWire-Pulse,
    /// SHM bits cleared so recorded PCM arrives inline over the Unix socket).
    pub const PA_PROTOCOL_VERSION: u32 = 30;
    /// `PA_SAMPLE_S16LE` sample format identifier.
    pub const PA_SAMPLE_S16LE: u8 = 3;
    /// `PA_VOLUME_NORM` (0 dB = 65536).
    pub const PA_VOLUME_NORM: u32 = 0x0001_0000;

    // Tagstruct type markers.
    const TAG_STRING: u8 = b't';
    const TAG_STRING_NULL: u8 = b'N';
    const TAG_U32: u8 = b'L';
    const TAG_U8: u8 = b'B';
    const TAG_BOOLEAN_TRUE: u8 = b'1';
    const TAG_BOOLEAN_FALSE: u8 = b'0';
    const TAG_ARBITRARY: u8 = b'x';
    const TAG_SAMPLE_SPEC: u8 = b'a';
    const TAG_CHANNEL_MAP: u8 = b'm';
    const TAG_PROPLIST: u8 = b'P';
    const TAG_CVOLUME: u8 = b'v';

    #[derive(Clone, Debug, Default)]
    pub struct TagWriter {
        buf: Vec<u8>,
    }

    impl TagWriter {
        pub fn new() -> Self {
            Self {
                buf: Vec::with_capacity(256),
            }
        }

        pub fn put_u32(&mut self, v: u32) {
            self.buf.push(TAG_U32);
            self.buf.extend_from_slice(&v.to_be_bytes());
        }

        pub fn put_u8(&mut self, v: u8) {
            self.buf.push(TAG_U8);
            self.buf.push(v);
        }

        pub fn put_bool(&mut self, v: bool) {
            self.buf
                .push(if v { TAG_BOOLEAN_TRUE } else { TAG_BOOLEAN_FALSE });
        }

        pub fn put_string(&mut self, s: Option<&str>) {
            match s {
                Some(text) => {
                    self.buf.push(TAG_STRING);
                    for b in text.bytes() {
                        if b != 0 {
                            self.buf.push(b);
                        }
                    }
                    self.buf.push(0);
                }
                None => self.buf.push(TAG_STRING_NULL),
            }
        }

        pub fn put_arbitrary(&mut self, data: &[u8]) {
            self.buf.push(TAG_ARBITRARY);
            self.buf.extend_from_slice(&(data.len() as u32).to_be_bytes());
            self.buf.extend_from_slice(data);
        }

        pub fn put_sample_spec(&mut self, format: u8, channels: u8, rate: u32) {
            self.buf.push(TAG_SAMPLE_SPEC);
            self.buf.push(format);
            self.buf.push(channels);
            self.buf.extend_from_slice(&rate.to_be_bytes());
        }

        pub fn put_channel_map(&mut self, positions: &[u8]) {
            self.buf.push(TAG_CHANNEL_MAP);
            self.buf.push(positions.len() as u8);
            self.buf.extend_from_slice(positions);
        }

        pub fn put_cvolume(&mut self, vols: &[u32]) {
            self.buf.push(TAG_CVOLUME);
            self.buf.push(vols.len() as u8);
            for &v in vols {
                self.buf.extend_from_slice(&v.to_be_bytes());
            }
        }

        pub fn put_proplist(&mut self, pairs: &[(&str, &str)]) {
            self.buf.push(TAG_PROPLIST);
            for &(k, v) in pairs {
                self.put_string(Some(k));
                let mut val = v.as_bytes().to_vec();
                val.push(0);
                self.put_u32(val.len() as u32);
                self.put_arbitrary(&val);
            }
            self.buf.push(TAG_STRING_NULL);
        }

        pub fn into_bytes(self) -> Vec<u8> {
            self.buf
        }
    }

    pub struct TagReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> TagReader<'a> {
        pub fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }

        pub fn read_u32(&mut self) -> Option<u32> {
            if self.pos + 5 > self.data.len() || self.data[self.pos] != TAG_U32 {
                return None;
            }
            let v = u32::from_be_bytes([
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
                self.data[self.pos + 4],
            ]);
            self.pos += 5;
            Some(v)
        }
    }

    /// Encode one 20-byte `pstream` header + payload.
    pub fn encode_pstream_packet(channel: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(PSTREAM_HEADER_LEN + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&channel.to_be_bytes());
        out.extend_from_slice(&0i64.to_be_bytes()); // offset
        out.extend_from_slice(&0u32.to_be_bytes()); // flags
        out.extend_from_slice(payload);
        out
    }

    /// Decode a 20-byte `pstream` header returning `(payload_len, channel, flags)`.
    pub fn decode_pstream_header(hdr: &[u8; PSTREAM_HEADER_LEN]) -> (usize, u32, u32) {
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let chan = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let flags = u32::from_be_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        (len, chan, flags)
    }

    /// Build a `PA_COMMAND_AUTH` tagstruct (protocol v30, inline socket PCM).
    pub fn build_auth_packet(tag: u32, cookie: &[u8; 256]) -> Vec<u8> {
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_AUTH);
        w.put_u32(tag);
        w.put_u32(PA_PROTOCOL_VERSION);
        w.put_arbitrary(cookie);
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Build a `PA_COMMAND_SET_CLIENT_NAME` tagstruct.
    pub fn build_set_client_name_packet(tag: u32, app_name: &str) -> Vec<u8> {
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_SET_CLIENT_NAME);
        w.put_u32(tag);
        w.put_proplist(&[("application.name", app_name)]);
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Build a `PA_COMMAND_CREATE_RECORD_STREAM` tagstruct for 48 kHz stereo S16LE capture.
    pub fn build_create_record_stream_packet(
        tag: u32,
        source_name: Option<&str>,
        stream_label: &str,
        fragsize: u32,
    ) -> Vec<u8> {
        build_create_record_stream_packet_channels(tag, source_name, stream_label, fragsize, 2)
    }

    pub fn build_create_record_stream_packet_channels(
        tag: u32,
        source_name: Option<&str>,
        stream_label: &str,
        fragsize: u32,
        channels: u8,
    ) -> Vec<u8> {
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_CREATE_RECORD_STREAM);
        w.put_u32(tag);
        w.put_sample_spec(PA_SAMPLE_S16LE, channels, 48_000);
        let positions: &[u8] = match channels {
            1 => &[0], // mono
            2 => &[1, 2], // front left, front right
            3 => &[1, 2, 3],
            4 => &[1, 2, 4, 5],
            5 => &[1, 2, 3, 4, 5],
            6 => &[1, 2, 3, 4, 5, 7],
            7 => &[1, 2, 3, 4, 5, 7, 8],
            _ => &[1, 2, 3, 4, 5, 7, 8, 9],
        };
        w.put_channel_map(positions);
        w.put_u32(u32::MAX); // source_index = PA_INVALID_INDEX
        w.put_string(source_name);
        w.put_u32(u32::MAX); // maxlength
        w.put_bool(false); // corked = false
        w.put_u32(fragsize); // fragsize (~20 ms)
        // Flags: no_remap, no_remix, fix_format, fix_rate, fix_channels, no_move, variable_rate
        for _ in 0..7 {
            w.put_bool(false);
        }
        w.put_bool(false); // peak_detect
        w.put_bool(true); // adjust_latency
        w.put_proplist(&[("media.name", stream_label)]);
        w.put_u32(u32::MAX); // direct_on_input = PA_INVALID_INDEX
        w.put_bool(false); // early_requests
        w.put_bool(false); // no_inhibit_auto_suspend
        w.put_bool(false); // fail_on_suspend
        w.put_u8(0); // n_formats = 0 (protocol >= 21)
        w.put_cvolume(&vec![PA_VOLUME_NORM; channels as usize]); // volume (protocol >= 22)
        w.put_bool(false); // muted
        w.put_bool(false); // volume_set
        w.put_bool(false); // muted_set
        w.put_bool(false); // relative_volume
        w.put_bool(false); // passthrough
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Build a `PA_COMMAND_DELETE_RECORD_STREAM` tagstruct.
    pub fn build_delete_record_stream_packet(tag: u32, channel: u32) -> Vec<u8> {
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_DELETE_RECORD_STREAM);
        w.put_u32(tag);
        w.put_u32(channel);
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Parse a PulseAudio control reply header `(cmd, tag, first_u32)`.
    pub fn parse_reply_first_u32(payload: &[u8]) -> Option<(u32, u32, Option<u32>)> {
        let mut r = TagReader::new(payload);
        let cmd = r.read_u32()?;
        let tag = r.read_u32()?;
        let first = r.read_u32();
        Some((cmd, tag, first))
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::ffi::c_void;
    use std::fs::{File, OpenOptions};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    fn current_uid() -> Option<u32> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:") {
                return rest.split_whitespace().next()?.parse::<u32>().ok();
            }
        }
        None
    }

    fn runtime_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            if !xdg.is_empty() {
                dirs.push(PathBuf::from(xdg));
            }
        }
        if let Some(uid) = current_uid() {
            let fallback = PathBuf::from(format!("/run/user/{uid}"));
            if !dirs.iter().any(|d| d == &fallback) {
                dirs.push(fallback);
            }
        }
        dirs
    }

    /// Detect whether PipeWire's native runtime socket is active on the host.
    pub fn pipewire_daemon_active() -> bool {
        runtime_dirs()
            .into_iter()
            .any(|dir| dir.join("pipewire-0").exists())
    }

    /// Locate the active PulseAudio / `pipewire-pulse` native Unix domain socket.
    fn pulse_native_socket_path() -> Option<PathBuf> {
        if let Ok(server) = std::env::var("PULSE_SERVER") {
            let trimmed = server.trim();
            let raw = trimmed.strip_prefix("unix:").unwrap_or(trimmed);
            if raw.starts_with('/') && Path::new(raw).exists() {
                return Some(PathBuf::from(raw));
            }
        }
        for dir in runtime_dirs() {
            let sock = dir.join("pulse").join("native");
            if sock.exists() {
                return Some(sock);
            }
        }
        let sys_sock = PathBuf::from("/var/run/pulse/native");
        if sys_sock.exists() {
            return Some(sys_sock);
        }
        None
    }

    fn load_pulse_cookie() -> [u8; 256] {
        let mut candidates = Vec::new();
        if let Ok(p) = std::env::var("PULSE_COOKIE") {
            if !p.is_empty() {
                candidates.push(PathBuf::from(p));
            }
        }
        if let Ok(cfg) = std::env::var("XDG_CONFIG_HOME") {
            if !cfg.is_empty() {
                candidates.push(PathBuf::from(cfg).join("pulse").join("cookie"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                let h = PathBuf::from(home);
                candidates.push(h.join(".config").join("pulse").join("cookie"));
                candidates.push(h.join(".pulse-cookie"));
            }
        }
        for path in candidates {
            if let Ok(bytes) = std::fs::read(&path) {
                if bytes.len() == 256 {
                    let mut cookie = [0u8; 256];
                    cookie.copy_from_slice(&bytes);
                    return cookie;
                }
            }
        }
        [0u8; 256]
    }

    fn has_alsa_capture_nodes() -> bool {
        let Ok(entries) = std::fs::read_dir("/dev/snd") else {
            return false;
        };
        entries.flatten().any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("pcmC") && n.ends_with('c'))
        })
    }

    pub fn probe_linux_audio_stack() -> LinuxAudioProbe {
        let alsa_cards = std::fs::read_to_string("/proc/asound/cards")
            .map(|t| parse_proc_asound_cards(&t))
            .unwrap_or_default();
        LinuxAudioProbe {
            pipewire_runtime: pipewire_daemon_active(),
            pulse_simple_available: pulse_native_socket_path().is_some(),
            alsa_available: has_alsa_capture_nodes(),
            alsa_cards,
        }
    }

    // ---- Pure-Rust PulseAudio / PipeWire-Pulse Unix Socket Client ----

    fn read_pstream_frame(stream: &mut UnixStream) -> std::io::Result<(u32, Vec<u8>)> {
        let mut hdr = [0u8; pa_proto::PSTREAM_HEADER_LEN];
        stream.read_exact(&mut hdr)?;
        let (len, chan, _flags) = pa_proto::decode_pstream_header(&hdr);
        if len > 4 * 1024 * 1024 {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "PulseAudio pstream frame exceeds 4 MiB safety limit",
            ));
        }
        let mut payload = vec![0u8; len];
        if len > 0 {
            stream.read_exact(&mut payload)?;
        }
        Ok((chan, payload))
    }

    fn pulse_wait_reply(stream: &mut UnixStream, expected_tag: u32) -> Option<Option<u32>> {
        for _ in 0..32 {
            let (chan, payload) = read_pstream_frame(stream).ok()?;
            if chan != pa_proto::CHANNEL_CONTROL {
                continue;
            }
            let (cmd, tag, first) = pa_proto::parse_reply_first_u32(&payload)?;
            if tag != expected_tag {
                continue;
            }
            if cmd == pa_proto::PA_COMMAND_REPLY {
                return Some(first);
            }
            if cmd == pa_proto::PA_COMMAND_ERROR {
                return None;
            }
        }
        None
    }

    fn connect_pulse_record_stream(
        stream_label: &str,
        device: Option<&str>,
        channels: u8,
    ) -> Option<(UnixStream, u32)> {
        let sock_path = pulse_native_socket_path()?;
        let mut stream = UnixStream::connect(&sock_path).ok()?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

        let cookie = load_pulse_cookie();
        let auth_pkt = pa_proto::build_auth_packet(1, &cookie);
        stream.write_all(&auth_pkt).ok()?;
        pulse_wait_reply(&mut stream, 1)?;

        let name_pkt = pa_proto::build_set_client_name_packet(2, "Disc Library");
        stream.write_all(&name_pkt).ok()?;
        pulse_wait_reply(&mut stream, 2)?;

        // A 20 ms fragment contains 960 frames at 48 kHz.
        let rec_pkt = pa_proto::build_create_record_stream_packet_channels(
            3, device, stream_label, 960 * u32::from(channels) * 2, channels,
        );
        stream.write_all(&rec_pkt).ok()?;
        let stream_channel = pulse_wait_reply(&mut stream, 3)??;

        let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
        Some((stream, stream_channel))
    }

    // ---- Direct Linux Kernel ALSA PCM Interface (`/dev/snd/pcmC*D*c`) ----

    const SNDRV_PCM_ACCESS_RW_INTERLEAVED: usize = 3;
    const SNDRV_PCM_FORMAT_S16_LE: usize = 2;

    const SNDRV_PCM_HW_PARAM_ACCESS: usize = 0;
    const SNDRV_PCM_HW_PARAM_FORMAT: usize = 1;
    const SNDRV_PCM_HW_PARAM_SUBFORMAT: usize = 2;
    // Interval indices relative to SNDRV_PCM_HW_PARAM_FIRST_INTERVAL (8):
    // 0=SAMPLE_BITS, 1=FRAME_BITS, 2=CHANNELS, 3=RATE, 4=PERIOD_TIME,
    // 5=PERIOD_SIZE, 6=PERIOD_BYTES, 7=PERIODS, 8=BUFFER_TIME, 9=BUFFER_SIZE.
    const SNDRV_PCM_HW_PARAM_CHANNELS: usize = 2;
    const SNDRV_PCM_HW_PARAM_RATE: usize = 3;
    const SNDRV_PCM_HW_PARAM_PERIOD_SIZE: usize = 5;
    const SNDRV_PCM_HW_PARAM_BUFFER_SIZE: usize = 9;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndMask {
        bits: [u32; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndInterval {
        min: u32,
        max: u32,
        flags: u32,
    }

    #[repr(C)]
    struct SndPcmHwParams {
        flags: u32,
        masks: [SndMask; 3],
        mres: [SndMask; 5],
        intervals: [SndInterval; 12],
        ires: [SndInterval; 9],
        rmask: u32,
        cmask: u32,
        info: u32,
        msbits: u32,
        rate_num: u32,
        rate_den: u32,
        fifo_size: usize,
        reserved: [u8; 64],
    }

    #[repr(C)]
    struct SndPcmSwParams {
        tstamp_mode: i32,
        period_step: u32,
        sleep_min: u32,
        avail_min: usize,
        xfer_align: usize,
        start_threshold: usize,
        stop_threshold: usize,
        silence_threshold: usize,
        silence_size: usize,
        boundary: usize,
        proto: u32,
        tstamp_type: u32,
        reserved: [u8; 56],
    }

    #[repr(C)]
    struct SndXferi {
        result: isize,
        buf: *mut c_void,
        frames: usize,
    }

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    const POLLIN: i16 = 0x0001;
    const EPIPE: i32 = 32;
    const EAGAIN: i32 = 11;
    const EINTR: i32 = 4;

    const fn ioc(dir: std::ffi::c_ulong, ty: u8, nr: u8, size: usize) -> std::ffi::c_ulong {
        (dir << 30) | ((size as std::ffi::c_ulong) << 16) | ((ty as std::ffi::c_ulong) << 8) | (nr as std::ffi::c_ulong)
    }

    const SNDRV_PCM_IOCTL_HW_PARAMS: std::ffi::c_ulong =
        ioc(3, b'A', 0x11, std::mem::size_of::<SndPcmHwParams>());
    const SNDRV_PCM_IOCTL_SW_PARAMS: std::ffi::c_ulong =
        ioc(3, b'A', 0x13, std::mem::size_of::<SndPcmSwParams>());
    const SNDRV_PCM_IOCTL_PREPARE: std::ffi::c_ulong = ioc(0, b'A', 0x40, 0);
    const SNDRV_PCM_IOCTL_DROP: std::ffi::c_ulong = ioc(0, b'A', 0x43, 0);
    const SNDRV_PCM_IOCTL_READI_FRAMES: std::ffi::c_ulong =
        ioc(2, b'A', 0x51, std::mem::size_of::<SndXferi>());

    extern "C" {
        fn ioctl(fd: i32, request: std::ffi::c_ulong, ...) -> i32;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    }

    fn init_alsa_hw_params(channels: u32) -> SndPcmHwParams {
        let mut p = SndPcmHwParams {
            flags: 0,
            masks: [SndMask { bits: [0xFFFF_FFFF; 8] }; 3],
            mres: [SndMask { bits: [0; 8] }; 5],
            intervals: [SndInterval {
                min: 0,
                max: u32::MAX,
                flags: 0,
            }; 12],
            ires: [SndInterval {
                min: 0,
                max: 0,
                flags: 0,
            }; 9],
            rmask: 0xFFFF_FFFF,
            cmask: 0,
            info: 0,
            msbits: 0,
            rate_num: 0,
            rate_den: 0,
            fifo_size: 0,
            reserved: [0; 64],
        };
        // Constrain access = RW_INTERLEAVED, format = S16_LE, subformat = STD (0).
        p.masks[SNDRV_PCM_HW_PARAM_ACCESS].bits = [0; 8];
        p.masks[SNDRV_PCM_HW_PARAM_ACCESS].bits[0] = 1u32 << SNDRV_PCM_ACCESS_RW_INTERLEAVED;
        p.masks[SNDRV_PCM_HW_PARAM_FORMAT].bits = [0; 8];
        p.masks[SNDRV_PCM_HW_PARAM_FORMAT].bits[0] = 1u32 << SNDRV_PCM_FORMAT_S16_LE;
        p.masks[SNDRV_PCM_HW_PARAM_SUBFORMAT].bits = [0; 8];
        p.masks[SNDRV_PCM_HW_PARAM_SUBFORMAT].bits[0] = 1u32;

        // Constrain channels, 48 kHz rate, 20 ms period (960 frames), 80 ms buffer (3840 frames).
        p.intervals[SNDRV_PCM_HW_PARAM_CHANNELS] = SndInterval {
            min: channels,
            max: channels,
            flags: 0x04, // INTEGER
        };
        p.intervals[SNDRV_PCM_HW_PARAM_RATE] = SndInterval {
            min: 48_000,
            max: 48_000,
            flags: 0x04,
        };
        p.intervals[SNDRV_PCM_HW_PARAM_PERIOD_SIZE] = SndInterval {
            min: 480,
            max: 1920,
            flags: 0x04,
        };
        p.intervals[SNDRV_PCM_HW_PARAM_BUFFER_SIZE] = SndInterval {
            min: 1920,
            max: 9600,
            flags: 0x04,
        };
        p
    }

    fn open_alsa_kernel_device(node_path: &str, channels: u32) -> Option<File> {
        let file = OpenOptions::new().read(true).write(true).open(node_path).ok()?;
        let fd = file.as_raw_fd();
        let mut hw = init_alsa_hw_params(channels);
        // SAFETY: `fd` is a valid kernel `/dev/snd/pcmC*D*c` descriptor and `hw`
        // matches Linux `<sound/asound.h>` `struct snd_pcm_hw_params`.
        let rc = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &mut hw) };
        if rc < 0 {
            return None;
        }
        let mut sw = SndPcmSwParams {
            tstamp_mode: 0,
            period_step: 1,
            sleep_min: 0,
            avail_min: 480,
            xfer_align: 1,
            start_threshold: 1,
            stop_threshold: usize::MAX / 2,
            silence_threshold: 0,
            silence_size: 0,
            boundary: 0,
            proto: 0,
            tstamp_type: 0,
            reserved: [0; 56],
        };
        // SAFETY: `sw` matches Linux `<sound/asound.h>` `struct snd_pcm_sw_params`.
        let _ = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_SW_PARAMS, &mut sw) };
        // SAFETY: prepare the configured kernel PCM capture stream.
        if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
            return None;
        }
        Some(file)
    }

    /// Stereo interleaved output through a kernel playback node. Nonblocking
    /// open skips busy devices and lets a cancelled preview release promptly.
    pub(crate) struct PcmOutput(File);

    impl PcmOutput {
        pub(crate) fn open(rate: u32) -> Option<Self> {
            use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
            let mut nodes = std::fs::read_dir("/dev/snd")
                .ok()?
                .flatten()
                .filter(|entry| {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    name.starts_with("pcmC")
                        && name.ends_with('p')
                        && entry.file_type().is_ok_and(|t| t.is_char_device())
                })
                .map(|entry| entry.path())
                .collect::<Vec<_>>();
            nodes.sort();
            for path in nodes {
                const NONBLOCK: i32 = 0o4000;
                let Ok(file) = OpenOptions::new().write(true).custom_flags(NONBLOCK).open(path) else {
                    continue;
                };
                let mut hw = init_alsa_hw_params(2);
                hw.intervals[SNDRV_PCM_HW_PARAM_RATE].min = rate;
                hw.intervals[SNDRV_PCM_HW_PARAM_RATE].max = rate;
                let fd = file.as_raw_fd();
                // SAFETY: the descriptor is live and hw is the kernel PCM parameter layout.
                if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &mut hw) } == 0
                    && unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } == 0
                {
                    return Some(Self(file));
                }
            }
            None
        }

        pub(crate) fn reset(&self) -> bool {
            let fd = self.0.as_raw_fd();
            // SAFETY: these commands take no pointer and the descriptor remains live.
            unsafe {
                ioctl(fd, SNDRV_PCM_IOCTL_DROP);
                ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) == 0
            }
        }

        pub(crate) fn play(&mut self, samples: &[i16]) -> bool {
            let bytes: Vec<_> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            let mut pending = bytes.as_slice();
            let mut recovered = false;
            while !pending.is_empty() {
                match self.0.write(pending) {
                    Ok(0) => return false,
                    Ok(n) => pending = &pending[n..],
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        let mut p = PollFd {
                            fd: self.0.as_raw_fd(),
                            events: 4,
                            revents: 0,
                        };
                        // SAFETY: p is writable for the single descriptor being polled.
                        if unsafe { poll(&mut p, 1, 100) } <= 0 || p.revents & 4 == 0 {
                            return false;
                        }
                    }
                    Err(e) if e.raw_os_error() == Some(EPIPE) && !recovered => {
                        recovered = true;
                        if !self.reset() {
                            return false;
                        }
                    }
                    Err(_) => return false,
                }
            }
            true
        }
    }

    #[test]
    fn playback_device_writes_interleaved_little_endian_pcm_and_reports_disconnect() {
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;
        let (writer, mut receiver) = UnixStream::pair().unwrap();
        let mut output = PcmOutput(File::from(OwnedFd::from(writer)));
        assert!(output.play(&[1, -1, 1024, i16::MIN]));
        let mut actual = [0; 8];
        receiver.read_exact(&mut actual).unwrap();
        assert_eq!(actual, [1, 0, 255, 255, 0, 4, 0, 128]);
        drop(receiver);
        assert!(!output.play(&[1, -1]));
    }

    /// Live non-blocking 48 kHz PCM16 Linux audio capture handle
    /// (pure-Rust PipeWire/PulseAudio native socket protocol with direct kernel ALSA fallback).
    pub struct LinuxAudioCapture {
        ring: Arc<Mutex<AudioRingBuffer>>,
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        backend: LinuxAudioBackend,
        device_label: String,
        channels: u16,
    }

    fn channel_attempt_order(requested: u8) -> Vec<u8> {
        let mut out = vec![requested.clamp(1, 8)];
        for ch in [6, 2, 1] {
            if ch <= requested && !out.contains(&ch) {
                out.push(ch);
            }
        }
        if !out.contains(&2) { out.push(2); }
        if !out.contains(&1) { out.push(1); }
        out
    }

    impl LinuxAudioCapture {
        /// Open system desktop loopback capture (Track 1) on Linux.
        ///
        /// Tries PipeWire/PulseAudio `@DEFAULT_MONITOR@` over the native Unix
        /// socket first, then direct kernel ALSA loopback (`/dev/snd/pcmC*D*c`).
        pub fn open_loopback() -> Option<Self> {
            Self::open_loopback_channels(2)
        }

        pub fn open_loopback_channels(requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(requested_channels);
            if let Some(cap) =
                Self::open_pulse("Desktop Loopback", &[Some("@DEFAULT_MONITOR@")], &order)
            {
                return Some(cap);
            }
            Self::open_alsa(&["hw:Loopback,1,0", "plughw:Loopback,1,0"], &order)
        }

        /// Open live microphone capture (Track 2) on Linux.
        ///
        /// Tries PipeWire/PulseAudio `@DEFAULT_SOURCE@` / default source first,
        /// then direct kernel ALSA capture nodes.
        pub fn open_microphone() -> Option<Self> {
            Self::open_microphone_channels(2)
        }

        pub fn open_microphone_channels(requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(requested_channels);
            if let Some(cap) = Self::open_pulse("Microphone", &[Some("@DEFAULT_SOURCE@"), None], &order) {
                return Some(cap);
            }
            Self::open_alsa(&["default", "hw:0,0"], &order)
        }

        /// Open a specific named PulseAudio/PipeWire capture device or ALSA node.
        pub fn open_device(label: &str, device: &str) -> Option<Self> {
            if let Some(cap) = Self::open_pulse(label, &[Some(device)], &[2, 1]) {
                return Some(cap);
            }
            Self::open_alsa(&[device], &[2, 1])
        }

        /// Open per-application audio capture on Linux using ONLY per-application
        /// PipeWire/PulseAudio isolation targets.
        ///
        /// Never falls back to `@DEFAULT_MONITOR@` or desktop mix: if per-process
        /// isolation is unavailable on the host, returns an explicit scoped error
        /// naming the target application so only that track reports unavailability.
        pub fn open_for_application(pid: u32, app_name: &str) -> Result<Self, String> {
            let label = if app_name.trim().is_empty() {
                if pid > 0 {
                    format!("App PID {pid}")
                } else {
                    "App Audio".to_owned()
                }
            } else if pid > 0 {
                format!("App {} ({pid})", app_name.trim())
            } else {
                format!("App {}", app_name.trim())
            };
            let owned_candidates = application_capture_device_candidates(pid, app_name);
            if owned_candidates.is_empty() {
                return Err(
                    "Per-application audio capture requires a target process ID or application name"
                        .to_owned(),
                );
            }
            let candidates: Vec<Option<&str>> = owned_candidates
                .iter()
                .map(|s| Some(s.as_str()))
                .collect();
            Self::open_pulse(&label, &candidates, &[2, 1]).ok_or_else(|| {
                format!(
                    "Per-application audio isolation unavailable for {label}: refusing to substitute desktop monitor mix"
                )
            })
        }

        /// A named microphone is an explicit choice. Never substitute the
        /// default device if the requested source is absent or invalid.
        pub fn open_named_microphone(name: &str) -> Option<Self> {
            Self::open_named_microphone_channels(name, 2)
        }

        /// Open a named microphone / capture source requesting `1..=8` channels
        /// without falling back to the default source.
        pub fn open_named_microphone_channels(name: &str, requested_channels: u8) -> Option<Self> {
            let name = name.trim();
            if name.is_empty() || name.contains('\0') {
                return None;
            }
            let order = channel_attempt_order(requested_channels);
            Self::open_pulse("Microphone", &[Some(name)], &order)
        }

        fn open_pulse(stream_label: &str, devices: &[Option<&str>], channel_order: &[u8]) -> Option<Self> {
            for &dev_opt in devices {
                for &ch in channel_order {
                let Some((mut stream, channel)) =
                    connect_pulse_record_stream(stream_label, dev_opt, ch)
                else {
                    continue;
                };
                let backend = if pipewire_daemon_active() {
                    LinuxAudioBackend::PipeWirePulse
                } else {
                    LinuxAudioBackend::PulseAudio
                };
                let ring = Arc::new(Mutex::new(AudioRingBuffer::new_channels(12_000 * usize::from(ch), usize::from(ch))));
                let stop = Arc::new(AtomicBool::new(false));
                let ring_c = ring.clone();
                let stop_c = stop.clone();
                let worker = thread::spawn(move || {
                    let mut pcm = Vec::with_capacity(960 * usize::from(ch));
                    while !stop_c.load(Ordering::Relaxed) {
                        match read_pstream_frame(&mut stream) {
                            Ok((pkt_chan, payload)) => {
                                if pkt_chan == channel && !payload.is_empty() {
                                    decode_s16le_bytes(&payload, &mut pcm);
                                    if let Ok(mut guard) = ring_c.lock() {
                                        guard.push_interleaved(&pcm);
                                    }
                                }
                            }
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                                ) =>
                            {
                                continue;
                            }
                            Err(_) => break,
                        }
                    }
                    let del = pa_proto::build_delete_record_stream_packet(4, channel);
                    let _ = stream.write_all(&del);
                });
                return Some(Self {
                    ring,
                    stop,
                    worker: Some(worker),
                    backend,
                    device_label: dev_opt.unwrap_or("default").to_owned(),
                    channels: u16::from(ch),
                });
                }
            }
            None
        }

        fn open_alsa(devices: &[&str], channel_order: &[u8]) -> Option<Self> {
            let cards = std::fs::read_to_string("/proc/asound/cards")
                .map(|t| parse_proc_asound_card_entries(&t))
                .unwrap_or_default();
            for &spec in devices {
                let nodes = resolve_alsa_capture_dev_nodes(spec, &cards);
                for node in nodes {
                    if !Path::new(&node).exists() {
                        continue;
                    }
                    for &ch in channel_order {
                        let channels = u32::from(ch);
                        let Some(file) = open_alsa_kernel_device(&node, channels) else {
                            continue;
                        };
                        let ring = Arc::new(Mutex::new(AudioRingBuffer::new_channels(12_000 * usize::from(ch), usize::from(ch))));
                        let stop = Arc::new(AtomicBool::new(false));
                        let ring_c = ring.clone();
                        let stop_c = stop.clone();
                        let worker = thread::spawn(move || {
                            let fd = file.as_raw_fd();
                            let frames_per_read = 960usize;
                            let mut buf = vec![0i16; frames_per_read * channels as usize];
                            while !stop_c.load(Ordering::Relaxed) {
                                let mut pfd = PollFd {
                                    fd,
                                    events: POLLIN,
                                    revents: 0,
                                };
                                // SAFETY: valid single-element PollFd array; bounded 25 ms wait.
                                let ready = unsafe { poll(&mut pfd, 1, 25) };
                                if ready <= 0 {
                                    continue;
                                }
                                let mut xfer = SndXferi {
                                    result: 0,
                                    buf: buf.as_mut_ptr().cast(),
                                    frames: frames_per_read,
                                };
                                // SAFETY: `buf` holds `frames_per_read * channels` S16_LE samples.
                                let rc = unsafe {
                                    ioctl(fd, SNDRV_PCM_IOCTL_READI_FRAMES, &mut xfer)
                                };
                                if rc == 0 && xfer.result > 0 {
                                    let sample_count =
                                        (xfer.result as usize) * (channels as usize);
                                    if let Ok(mut guard) = ring_c.lock() {
                                        guard.push_interleaved(&buf[..sample_count]);
                                    }
                                } else if rc < 0 {
                                    let err = std::io::Error::last_os_error()
                                        .raw_os_error()
                                        .unwrap_or(0);
                                    if err == EAGAIN || err == EINTR {
                                        continue;
                                    }
                                    if err == EPIPE {
                                        // Recover from ALSA overrun via SNDRV_PCM_IOCTL_PREPARE.
                                        // SAFETY: `fd` is an open ALSA capture stream.
                                        if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
                                            break;
                                        }
                                        continue;
                                    }
                                    break;
                                }
                            }
                            // SAFETY: stop stream cleanly before dropping the kernel fd.
                            let _ = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_DROP) };
                            drop(file);
                        });
                        return Some(Self {
                            ring,
                            stop,
                            worker: Some(worker),
                            backend: LinuxAudioBackend::Alsa,
                            device_label: node,
                            channels: u16::from(ch),
                        });
                    }
                }
            }
            None
        }

        /// Active Linux audio backend (`PipeWire`, `PulseAudio`, or `ALSA`).
        pub fn backend(&self) -> LinuxAudioBackend {
            self.backend
        }

        /// Active device name opened on the host.
        pub fn device_label(&self) -> &str {
            &self.device_label
        }

        pub fn channels(&self) -> u16 {
            self.channels
        }

        pub fn read_multichannel_48k_pcm(&self) -> (u16, Vec<u8>) {
            let bytes = self.ring.lock().map(|mut guard| guard.drain_le_bytes()).unwrap_or_default();
            (self.channels, bytes)
        }

        /// Drain all captured 48 kHz stereo PCM16 bytes since the last call
        /// without blocking the video capture thread.
        pub fn read_stereo_48k_pcm(&self) -> Vec<u8> {
            let bytes = self.ring
                .lock()
                .map(|mut guard| guard.drain_le_bytes())
                .unwrap_or_default();
            let ch = usize::from(self.channels.max(1));
            if ch == 2 || bytes.is_empty() { return bytes; }
            let mut decoded = Vec::new();
            decode_s16le_bytes(&bytes, &mut decoded);
            let mut out = Vec::with_capacity((decoded.len() / ch) * 4);
            for frame in decoded.chunks_exact(ch) {
                out.extend_from_slice(&frame[0].to_le_bytes());
                out.extend_from_slice(&frame[1.min(ch - 1)].to_le_bytes());
            }
            out
        }
    }

    impl Drop for LinuxAudioCapture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            // Both socket reads and ALSA poll use <= 25 ms bounded timeouts,
            // so worker shutdown always completes cleanly without deadlock.
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }

    /// Enumerate running Linux desktop processes holding audio sockets or
    /// PulseAudio/PipeWire connections directly from `/proc` (zero subprocesses).
    pub fn enumerate_audio_applications() -> Vec<LinuxAudioAppInfo> {
        let mut apps = Vec::new();
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return apps;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(pid) = fname.to_str().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            if pid <= 2 {
                continue;
            }
            let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) else {
                continue;
            };
            let name = comm.trim().to_owned();
            if name.is_empty() {
                continue;
            }
            let has_audio_fd = std::fs::read_dir(entry.path().join("fd"))
                .ok()
                .map(|fds| {
                    fds.flatten().any(|fd| {
                        std::fs::read_link(fd.path())
                            .ok()
                            .and_then(|t| {
                                t.to_str().map(|s| {
                                    s.contains("pipewire")
                                        || s.contains("pulse")
                                        || s.contains("/dev/snd/")
                                })
                            })
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            if has_audio_fd {
                apps.push(LinuxAudioAppInfo {
                    pid,
                    name,
                    stream_device: format!("app.{pid}.monitor"),
                });
            }
        }
        apps.sort_by_key(|a| a.pid);
        apps
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux_impl::PcmOutput;
#[cfg(target_os = "linux")]
pub use linux_impl::{
    enumerate_audio_applications, pipewire_daemon_active, probe_linux_audio_stack,
    LinuxAudioCapture,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_preserves_stereo_alignment_and_bounds_latency() {
        let mut ring = AudioRingBuffer::new(8);
        ring.push_stereo(&[10, -10, 20, -20, 30, -30]);
        assert_eq!(ring.len(), 6);
        assert_eq!(ring.dropped_samples(), 0);
        // Pushing 6 more samples overflows cap=8 by 4 samples (2 oldest stereo pairs).
        ring.push_stereo(&[40, -40, 50, -50, 60, -60]);
        assert_eq!(ring.len(), 8);
        assert_eq!(ring.dropped_samples(), 4);
        let bytes = ring.drain_le_bytes();
        assert_eq!(bytes.len(), 16);
        let mut decoded = Vec::new();
        decode_s16le_bytes(&bytes, &mut decoded);
        assert_eq!(decoded, vec![30, -30, 40, -40, 50, -50, 60, -60]);
        assert!(ring.is_empty());
    }

    #[test]
    fn ring_buffer_promotes_mono_to_stereo_and_drops_oversized_prefix() {
        let mut ring = AudioRingBuffer::new(6);
        ring.push_mono(&[100, 200, 300, 400]);
        assert_eq!(ring.len(), 6);
        assert_eq!(ring.dropped_samples(), 2);
        let bytes = ring.drain_le_bytes();
        assert_eq!(bytes.len(), 12);
        let mut decoded = Vec::new();
        decode_s16le_bytes(&bytes, &mut decoded);
        assert_eq!(decoded, vec![200, 200, 300, 300, 400, 400]);
    }

    #[test]
    fn proc_asound_cards_parser_extracts_linux_hardware_labels() {
        let sample = "\
 0 [PCH            ]: HDA-Intel - HDA Intel PCH
                      HDA Intel PCH at 0xdf220000 irq 142
 1 [NVidia         ]: HDA-Intel - HDA NVidia
                      HDA NVidia at 0xdf080000 irq 17
 2 [Loopback       ]: Loopback - Loopback
                      Loopback 1
";
        let cards = parse_proc_asound_cards(sample);
        assert_eq!(
            cards,
            vec![
                "HDA-Intel - HDA Intel PCH",
                "HDA-Intel - HDA NVidia",
                "Loopback - Loopback",
            ]
        );
        let entries = parse_proc_asound_card_entries(sample);
        assert_eq!(
            resolve_alsa_capture_dev_nodes("hw:Loopback,1,0", &entries),
            vec!["/dev/snd/pcmC2D1c"]
        );
        assert_eq!(
            resolve_alsa_capture_dev_nodes("plughw:0,0", &entries),
            vec!["/dev/snd/pcmC0D0c"]
        );
        assert_eq!(
            resolve_alsa_capture_dev_nodes("default", &entries),
            vec![
                "/dev/snd/pcmC0D0c",
                "/dev/snd/pcmC1D0c",
                "/dev/snd/pcmC2D0c",
            ]
        );
    }

    #[test]
    fn application_capture_candidates_never_fall_back_to_desktop_monitor() {
        let with_pid = application_capture_device_candidates(4242, "Music Player");
        assert!(!with_pid.is_empty());
        assert!(with_pid.iter().any(|c| c == "app.4242.monitor"));
        assert!(with_pid.iter().any(|c| c == "application.process.id=4242"));
        assert!(with_pid.iter().any(|c| c == "application.name=Music Player"));
        for candidate in &with_pid {
            assert!(
                !candidate.contains("@DEFAULT_MONITOR@")
                    && !candidate.contains("@DEFAULT_SOURCE@")
                    && candidate != "default",
                "per-application capture must never substitute desktop mix: {candidate}"
            );
        }
        assert!(application_capture_device_candidates(0, "   ").is_empty());
    }

    #[test]
    fn pulse_native_protocol_wire_framing_and_replies_round_trip() {
        let cookie = [0xA5u8; 256];
        let auth = pa_proto::build_auth_packet(1, &cookie);
        let hdr: [u8; pa_proto::PSTREAM_HEADER_LEN] =
            auth[..pa_proto::PSTREAM_HEADER_LEN].try_into().unwrap();
        let (len, chan, flags) = pa_proto::decode_pstream_header(&hdr);
        assert_eq!(chan, pa_proto::CHANNEL_CONTROL);
        assert_eq!(flags, 0);
        assert_eq!(len + pa_proto::PSTREAM_HEADER_LEN, auth.len());
        let (cmd, tag, ver) =
            pa_proto::parse_reply_first_u32(&auth[pa_proto::PSTREAM_HEADER_LEN..]).unwrap();
        assert_eq!(cmd, pa_proto::PA_COMMAND_AUTH);
        assert_eq!(tag, 1);
        assert_eq!(ver, Some(pa_proto::PA_PROTOCOL_VERSION));

        let rec = pa_proto::build_create_record_stream_packet(
            3,
            Some("@DEFAULT_MONITOR@"),
            "Desktop Loopback",
            3840,
        );
        let rec_hdr: [u8; pa_proto::PSTREAM_HEADER_LEN] =
            rec[..pa_proto::PSTREAM_HEADER_LEN].try_into().unwrap();
        let (rlen, rchan, _) = pa_proto::decode_pstream_header(&rec_hdr);
        assert_eq!(rchan, pa_proto::CHANNEL_CONTROL);
        assert_eq!(rlen + pa_proto::PSTREAM_HEADER_LEN, rec.len());

        // Simulated server reply returning stream channel 7 for tag 3.
        let mut reply = pa_proto::TagWriter::new();
        reply.put_u32(pa_proto::PA_COMMAND_REPLY);
        reply.put_u32(3);
        reply.put_u32(7);
        let parsed = pa_proto::parse_reply_first_u32(&reply.into_bytes()).unwrap();
        assert_eq!(parsed, (pa_proto::PA_COMMAND_REPLY, 3, Some(7)));
    }
}
