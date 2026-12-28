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
        let channels = channels.max(1);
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

/// Lossless bounded `f64` interleaved ring buffer shared between the Linux
/// audio capture worker thread and callers requesting 16-bit, 24-bit, 32-bit,
/// or float32 capture without premature quantization.
#[derive(Debug)]
pub struct SampleRingBuffer {
    samples: VecDeque<f64>,
    capacity: usize,
    channels: usize,
    dropped_samples: u64,
}

impl SampleRingBuffer {
    pub fn new_channels(capacity: usize, channels: usize) -> Self {
        let channels = channels.max(1);
        let cap = (capacity.max(channels * 2) / channels) * channels;
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            channels,
            dropped_samples: 0,
        }
    }

    pub fn push_interleaved(&mut self, incoming: &[f64]) {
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

    pub fn drain_f64(&mut self) -> Vec<f64> {
        let aligned_len = self.samples.len() / self.channels * self.channels;
        if aligned_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(aligned_len);
        for _ in 0..aligned_len {
            if let Some(s) = self.samples.pop_front() {
                out.push(s);
            }
        }
        out
    }

    pub fn drain_s16le_bytes(&mut self) -> Vec<u8> {
        let samples = self.drain_f64();
        let mut out = Vec::with_capacity(samples.len() * 2);
        crate::audio_input::encode_samples_f64(
            crate::audio_input::SampleFormat::S16Le,
            &samples,
            &mut out,
        );
        out
    }
}

/// One PulseAudio/PipeWire input source discovered over the native Unix socket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativePulseSource {
    pub name: String,
    pub description: String,
    pub rate: u32,
    pub channels: u16,
    pub sample_format: crate::audio_input::SampleFormat,
    pub is_default: bool,
}

/// True when `name` matches an enumerated PulseAudio/PipeWire source exactly.
///
/// PipeWire's PulseAudio compatibility server can accept an unknown
/// `source_name` on `PA_COMMAND_CREATE_RECORD_STREAM` and silently attach it
/// to the default source; explicit device opens therefore require an exact
/// match in the live source list first.
pub fn pulse_source_exists(sources: &[NativePulseSource], name: &str) -> bool {
    let target = name.trim();
    !target.is_empty() && sources.iter().any(|source| source.name == target)
}

/// Decode raw ALSA kernel PCM bytes (`SNDRV_PCM_FORMAT_*`) into lossless
/// normalized `f64` samples in `[-1.0, 1.0)`.
///
/// Handles `S16_LE` (2), `S24_LE` (6, 24-bit signed in low 3 bytes of 32-bit
/// container), `S32_LE` (10), `FLOAT_LE` (14), and `S24_3LE` (32, packed 3-byte).
pub fn decode_alsa_sample_bytes(alsa_fmt: usize, bytes: &[u8], out: &mut Vec<f64>) {
    out.clear();
    match alsa_fmt {
        2 => {
            crate::audio_input::decode_samples_f64(
                crate::audio_input::SampleFormat::S16Le,
                bytes,
                out,
            );
        }
        32 => {
            crate::audio_input::decode_samples_f64(
                crate::audio_input::SampleFormat::S24Le,
                bytes,
                out,
            );
        }
        6 => {
            // ALSA SNDRV_PCM_FORMAT_S24_LE stores 24-bit signed audio in the
            // lower 3 bytes of a 4-byte little-endian container.
            out.reserve(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                let raw = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let s24 = (raw << 8) >> 8;
                out.push(f64::from(s24) / 8_388_608.0);
            }
        }
        10 => {
            crate::audio_input::decode_samples_f64(
                crate::audio_input::SampleFormat::S32Le,
                bytes,
                out,
            );
        }
        14 => {
            crate::audio_input::decode_samples_f64(
                crate::audio_input::SampleFormat::F32Le,
                bytes,
                out,
            );
        }
        _ => {}
    }
}

/// Decode raw PulseAudio wire bytes (`PA_SAMPLE_*`) into lossless normalized
/// `f64` samples in `[-1.0, 1.0)`.
pub fn decode_pulse_sample_bytes(pa_format: u8, bytes: &[u8], out: &mut Vec<f64>) {
    out.clear();
    match pa_format {
        3 => crate::audio_input::decode_samples_f64(
            crate::audio_input::SampleFormat::S16Le,
            bytes,
            out,
        ),
        5 => crate::audio_input::decode_samples_f64(
            crate::audio_input::SampleFormat::F32Le,
            bytes,
            out,
        ),
        7 => crate::audio_input::decode_samples_f64(
            crate::audio_input::SampleFormat::S32Le,
            bytes,
            out,
        ),
        9 => crate::audio_input::decode_samples_f64(
            crate::audio_input::SampleFormat::S24Le,
            bytes,
            out,
        ),
        11 => {
            // PA_SAMPLE_S24_32LE: 24-bit signed audio in low 3 bytes of 32-bit LE word.
            out.reserve(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                let raw = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let s24 = (raw << 8) >> 8;
                out.push(f64::from(s24) / 8_388_608.0);
            }
        }
        _ => {}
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

/// Convert a Linux ALSA kernel PCM capture device node path like
/// `"/dev/snd/pcmC1D0c"` into its canonical ALSA device identifier `"hw:1,0"`.
pub fn alsa_node_to_hw_name(node: &str) -> Option<String> {
    let body = node.trim().strip_prefix("/dev/snd/pcmC")?.strip_suffix('c')?;
    let (card_str, dev_str) = body.split_once('D')?;
    let card = card_str.parse::<u32>().ok()?;
    let dev = dev_str.parse::<u32>().ok()?;
    Some(format!("hw:{card},{dev}"))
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
    /// PulseAudio protocol commands (`pulsecore/native-common.h`).
    pub const PA_COMMAND_ERROR: u32 = 0;
    pub const PA_COMMAND_REPLY: u32 = 2;
    pub const PA_COMMAND_CREATE_RECORD_STREAM: u32 = 5;
    pub const PA_COMMAND_DELETE_RECORD_STREAM: u32 = 6;
    pub const PA_COMMAND_AUTH: u32 = 8;
    pub const PA_COMMAND_SET_CLIENT_NAME: u32 = 9;
    pub const PA_COMMAND_GET_SERVER_INFO: u32 = 20;
    pub const PA_COMMAND_GET_SOURCE_INFO_LIST: u32 = 24;
    /// Negotiated protocol version (30 = standard desktop PulseAudio / PipeWire-Pulse,
    /// SHM bits cleared so recorded PCM arrives inline over the Unix socket).
    pub const PA_PROTOCOL_VERSION: u32 = 30;
    /// PulseAudio sample format identifiers (`pa_sample_format_t`).
    pub const PA_SAMPLE_S16LE: u8 = 3;
    pub const PA_SAMPLE_FLOAT32LE: u8 = 5;
    pub const PA_SAMPLE_S32LE: u8 = 7;
    pub const PA_SAMPLE_S24LE: u8 = 9;
    pub const PA_SAMPLE_S24_32LE: u8 = 11;
    /// `PA_VOLUME_NORM` (0 dB = 65536).
    pub const PA_VOLUME_NORM: u32 = 0x0001_0000;

    /// Map a [`SampleFormat`] to its PulseAudio wire format identifier.
    pub const fn sample_format_to_pa(fmt: crate::audio_input::SampleFormat) -> u8 {
        match fmt {
            crate::audio_input::SampleFormat::S16Le => PA_SAMPLE_S16LE,
            crate::audio_input::SampleFormat::S24Le => PA_SAMPLE_S24LE,
            crate::audio_input::SampleFormat::S32Le => PA_SAMPLE_S32LE,
            crate::audio_input::SampleFormat::F32Le => PA_SAMPLE_FLOAT32LE,
        }
    }

    /// Map a PulseAudio wire format identifier back to [`SampleFormat`].
    pub const fn pa_to_sample_format(pa_fmt: u8) -> crate::audio_input::SampleFormat {
        match pa_fmt {
            PA_SAMPLE_S24LE | PA_SAMPLE_S24_32LE => crate::audio_input::SampleFormat::S24Le,
            PA_SAMPLE_S32LE => crate::audio_input::SampleFormat::S32Le,
            PA_SAMPLE_FLOAT32LE => crate::audio_input::SampleFormat::F32Le,
            _ => crate::audio_input::SampleFormat::S16Le,
        }
    }

    /// Bytes per sample for a PulseAudio sample format.
    pub const fn pa_sample_bytes(pa_fmt: u8) -> usize {
        match pa_fmt {
            PA_SAMPLE_S16LE => 2,
            PA_SAMPLE_S24LE => 3,
            PA_SAMPLE_FLOAT32LE | PA_SAMPLE_S32LE | PA_SAMPLE_S24_32LE => 4,
            _ => 2,
        }
    }

    // Tagstruct type markers.
    const TAG_STRING: u8 = b't';
    const TAG_STRING_NULL: u8 = b'N';
    const TAG_U32: u8 = b'L';
    const TAG_U8: u8 = b'B';
    const TAG_U64: u8 = b'R';
    const TAG_S64: u8 = b'r';
    const TAG_USEC: u8 = b'U';
    const TAG_TIMEVAL: u8 = b'T';
    const TAG_BOOLEAN_TRUE: u8 = b'1';
    const TAG_BOOLEAN_FALSE: u8 = b'0';
    const TAG_ARBITRARY: u8 = b'x';
    const TAG_SAMPLE_SPEC: u8 = b'a';
    const TAG_CHANNEL_MAP: u8 = b'm';
    const TAG_PROPLIST: u8 = b'P';
    const TAG_CVOLUME: u8 = b'v';
    const TAG_VOLUME: u8 = b'V';
    const TAG_FORMAT_INFO: u8 = b'f';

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

        pub fn read_u8(&mut self) -> Option<u8> {
            if self.pos + 2 > self.data.len() || self.data[self.pos] != TAG_U8 {
                return None;
            }
            let v = self.data[self.pos + 1];
            self.pos += 2;
            Some(v)
        }

        pub fn read_bool(&mut self) -> Option<bool> {
            if self.pos >= self.data.len() {
                return None;
            }
            match self.data[self.pos] {
                TAG_BOOLEAN_TRUE => {
                    self.pos += 1;
                    Some(true)
                }
                TAG_BOOLEAN_FALSE => {
                    self.pos += 1;
                    Some(false)
                }
                _ => None,
            }
        }

        pub fn read_string(&mut self) -> Option<Option<String>> {
            if self.pos >= self.data.len() {
                return None;
            }
            match self.data[self.pos] {
                TAG_STRING_NULL => {
                    self.pos += 1;
                    Some(None)
                }
                TAG_STRING => {
                    self.pos += 1;
                    let start = self.pos;
                    let nul = self.data[start..].iter().position(|&b| b == 0)?;
                    let s = String::from_utf8_lossy(&self.data[start..start + nul]).into_owned();
                    self.pos = start + nul + 1;
                    Some(Some(s))
                }
                _ => None,
            }
        }

        pub fn read_sample_spec(&mut self) -> Option<(u8, u8, u32)> {
            if self.pos + 7 > self.data.len() || self.data[self.pos] != TAG_SAMPLE_SPEC {
                return None;
            }
            let fmt = self.data[self.pos + 1];
            let ch = self.data[self.pos + 2];
            let rate = u32::from_be_bytes([
                self.data[self.pos + 3],
                self.data[self.pos + 4],
                self.data[self.pos + 5],
                self.data[self.pos + 6],
            ]);
            self.pos += 7;
            Some((fmt, ch, rate))
        }

        pub fn skip_channel_map(&mut self) -> Option<()> {
            if self.pos + 2 > self.data.len() || self.data[self.pos] != TAG_CHANNEL_MAP {
                return None;
            }
            let n = usize::from(self.data[self.pos + 1]);
            if self.pos + 2 + n > self.data.len() {
                return None;
            }
            self.pos += 2 + n;
            Some(())
        }

        pub fn skip_cvolume(&mut self) -> Option<()> {
            if self.pos + 2 > self.data.len() || self.data[self.pos] != TAG_CVOLUME {
                return None;
            }
            let n = usize::from(self.data[self.pos + 1]);
            let end = self.pos.checked_add(2)?.checked_add(n.checked_mul(4)?)?;
            if end > self.data.len() {
                return None;
            }
            self.pos = end;
            Some(())
        }

        pub fn skip_usec(&mut self) -> Option<()> {
            if self.pos + 9 > self.data.len() || self.data[self.pos] != TAG_USEC {
                return None;
            }
            self.pos += 9;
            Some(())
        }

        pub fn skip_volume(&mut self) -> Option<()> {
            if self.pos + 5 > self.data.len() || self.data[self.pos] != TAG_VOLUME {
                return None;
            }
            self.pos += 5;
            Some(())
        }

        pub fn skip_arbitrary(&mut self) -> Option<()> {
            if self.pos + 5 > self.data.len() || self.data[self.pos] != TAG_ARBITRARY {
                return None;
            }
            let n = u32::from_be_bytes([
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
                self.data[self.pos + 4],
            ]) as usize;
            let end = self.pos.checked_add(5)?.checked_add(n)?;
            if end > self.data.len() {
                return None;
            }
            self.pos = end;
            Some(())
        }

        pub fn skip_proplist(&mut self) -> Option<()> {
            if self.pos >= self.data.len() || self.data[self.pos] != TAG_PROPLIST {
                return None;
            }
            self.pos += 1;
            loop {
                match self.read_string()? {
                    None => return Some(()),
                    Some(_) => {
                        let _len = self.read_u32()?;
                        self.skip_arbitrary()?;
                    }
                }
            }
        }

        pub fn skip_format_info(&mut self) -> Option<()> {
            if self.pos >= self.data.len() || self.data[self.pos] != TAG_FORMAT_INFO {
                return None;
            }
            self.pos += 1;
            let _encoding = self.read_u8()?;
            self.skip_proplist()?;
            Some(())
        }

        pub fn remaining(&self) -> usize {
            self.data.len().saturating_sub(self.pos)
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
        build_create_record_stream_packet_spec(
            tag,
            source_name,
            stream_label,
            fragsize,
            channels,
            48_000,
            PA_SAMPLE_S16LE,
        )
    }

    /// Build a `PA_COMMAND_CREATE_RECORD_STREAM` tagstruct with explicit
    /// channel count (1..=32), sample rate, and PulseAudio sample format.
    pub fn build_create_record_stream_packet_spec(
        tag: u32,
        source_name: Option<&str>,
        stream_label: &str,
        fragsize: u32,
        channels: u8,
        sample_rate: u32,
        pa_format: u8,
    ) -> Vec<u8> {
        let ch = channels.clamp(1, 32);
        let rate = sample_rate.max(1);
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_CREATE_RECORD_STREAM);
        w.put_u32(tag);
        w.put_sample_spec(pa_format, ch, rate);
        let positions: Vec<u8> = match ch {
            1 => vec![0], // mono
            2 => vec![1, 2], // front left, front right
            3 => vec![1, 2, 3],
            4 => vec![1, 2, 4, 5],
            5 => vec![1, 2, 3, 4, 5],
            6 => vec![1, 2, 3, 4, 5, 7],
            7 => vec![1, 2, 3, 4, 5, 7, 8],
            8 => vec![1, 2, 3, 4, 5, 7, 8, 9],
            n => (0..n).map(|i| 12 + (i % 32)).collect(), // PA_CHANNEL_POSITION_AUX0..AUX31
        };
        w.put_channel_map(&positions);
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
        w.put_cvolume(&vec![PA_VOLUME_NORM; usize::from(ch)]); // volume (protocol >= 22)
        w.put_bool(false); // muted
        w.put_bool(false); // volume_set
        w.put_bool(false); // muted_set
        w.put_bool(false); // relative_volume
        w.put_bool(false); // passthrough
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Build a `PA_COMMAND_GET_SERVER_INFO` request packet.
    pub fn build_get_server_info_packet(tag: u32) -> Vec<u8> {
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_GET_SERVER_INFO);
        w.put_u32(tag);
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Build a `PA_COMMAND_GET_SOURCE_INFO_LIST` request packet.
    pub fn build_get_source_info_list_packet(tag: u32) -> Vec<u8> {
        let mut w = TagWriter::new();
        w.put_u32(PA_COMMAND_GET_SOURCE_INFO_LIST);
        w.put_u32(tag);
        encode_pstream_packet(CHANNEL_CONTROL, &w.into_bytes())
    }

    /// Parse the `default_source_name` from a `PA_COMMAND_GET_SERVER_INFO` reply payload.
    pub fn parse_server_info_default_source(payload: &[u8]) -> Option<String> {
        let mut r = TagReader::new(payload);
        let cmd = r.read_u32()?;
        let _tag = r.read_u32()?;
        if cmd != PA_COMMAND_REPLY {
            return None;
        }
        let _pkg = r.read_string()?;
        let _ver = r.read_string()?;
        let _user = r.read_string()?;
        let _host = r.read_string()?;
        let _spec = r.read_sample_spec()?;
        let _default_sink = r.read_string()?;
        let default_source = r.read_string()??;
        if default_source.is_empty() {
            None
        } else {
            Some(default_source)
        }
    }

    /// Parse all source records from a `PA_COMMAND_GET_SOURCE_INFO_LIST` reply payload
    /// (negotiated at `PA_PROTOCOL_VERSION = 30`).
    pub fn parse_source_info_list(
        payload: &[u8],
        default_source: Option<&str>,
    ) -> Vec<super::NativePulseSource> {
        let mut out = Vec::new();
        let mut r = TagReader::new(payload);
        let Some(cmd) = r.read_u32() else { return out };
        let Some(_tag) = r.read_u32() else { return out };
        if cmd != PA_COMMAND_REPLY {
            return out;
        }
        while r.remaining() > 0 {
            let Some(_index) = r.read_u32() else { break };
            let Some(name_opt) = r.read_string() else { break };
            let Some(desc_opt) = r.read_string() else { break };
            let Some((pa_fmt, channels, rate)) = r.read_sample_spec() else { break };
            if r.skip_channel_map().is_none() {
                break;
            }
            if r.read_u32().is_none() {
                break;
            } // owner_module
            if r.skip_cvolume().is_none() {
                break;
            }
            if r.read_bool().is_none() {
                break;
            } // mute
            if r.read_u32().is_none() {
                break;
            } // monitor_of_sink
            if r.read_string().is_none() {
                break;
            } // monitor_of_sink_name
            if r.skip_usec().is_none() {
                break;
            } // latency
            if r.read_string().is_none() {
                break;
            } // driver
            if r.read_u32().is_none() {
                break;
            } // flags
            if r.skip_proplist().is_none() {
                break;
            }
            if r.skip_usec().is_none() {
                break;
            } // configured_latency
            if r.skip_volume().is_none() {
                break;
            } // base_volume
            if r.read_u32().is_none() {
                break;
            } // state
            if r.read_u32().is_none() {
                break;
            } // n_volume_steps
            if r.read_u32().is_none() {
                break;
            } // card
            let Some(n_ports) = r.read_u32() else { break };
            let mut ports_ok = true;
            for _ in 0..n_ports {
                if r.read_string().is_none()
                    || r.read_string().is_none()
                    || r.read_u32().is_none()
                    || r.read_u32().is_none()
                {
                    ports_ok = false;
                    break;
                }
            }
            if !ports_ok {
                break;
            }
            if r.read_string().is_none() {
                break;
            } // active_port
            let Some(n_formats) = r.read_u8() else { break };
            let mut formats_ok = true;
            for _ in 0..n_formats {
                if r.skip_format_info().is_none() {
                    formats_ok = false;
                    break;
                }
            }
            if !formats_ok {
                break;
            }
            if let Some(name) = name_opt {
                if !name.is_empty() {
                    let is_default = default_source == Some(name.as_str());
                    out.push(super::NativePulseSource {
                        name,
                        description: desc_opt.unwrap_or_default(),
                        rate,
                        channels: u16::from(channels),
                        sample_format: pa_to_sample_format(pa_fmt),
                        is_default,
                    });
                }
            }
        }
        out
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

    /// Parse a `PA_COMMAND_CREATE_RECORD_STREAM` reply payload, returning
    /// `(stream_channel, negotiated_sample_spec)`.
    pub fn parse_create_record_stream_reply(
        payload: &[u8],
    ) -> Option<(u32, Option<(u8, u8, u32)>)> {
        let mut r = TagReader::new(payload);
        let cmd = r.read_u32()?;
        let _tag = r.read_u32()?;
        if cmd != PA_COMMAND_REPLY {
            return None;
        }
        let channel = r.read_u32()?;
        let _stream_index = r.read_u32();
        let _maxlength = r.read_u32();
        let _fragsize = r.read_u32();
        let spec = r.read_sample_spec();
        Some((channel, spec))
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

    fn pulse_wait_reply_payload(stream: &mut UnixStream, expected_tag: u32) -> Option<Vec<u8>> {
        for _ in 0..64 {
            let (chan, payload) = read_pstream_frame(stream).ok()?;
            if chan != pa_proto::CHANNEL_CONTROL {
                continue;
            }
            let (cmd, tag, _) = pa_proto::parse_reply_first_u32(&payload)?;
            if tag != expected_tag {
                continue;
            }
            if cmd == pa_proto::PA_COMMAND_REPLY {
                return Some(payload);
            }
            if cmd == pa_proto::PA_COMMAND_ERROR {
                return None;
            }
        }
        None
    }

    fn pulse_wait_reply(stream: &mut UnixStream, expected_tag: u32) -> Option<Option<u32>> {
        let payload = pulse_wait_reply_payload(stream, expected_tag)?;
        let (_, _, first) = pa_proto::parse_reply_first_u32(&payload)?;
        Some(first)
    }

    /// Enumerate PipeWire/PulseAudio sources over the native Unix domain socket
    /// protocol (zero `dlopen`, zero external binaries).
    pub fn list_pulse_sources_native() -> Vec<NativePulseSource> {
        let Some(sock_path) = pulse_native_socket_path() else {
            return Vec::new();
        };
        let Ok(mut stream) = UnixStream::connect(&sock_path) else {
            return Vec::new();
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

        let cookie = load_pulse_cookie();
        if stream
            .write_all(&pa_proto::build_auth_packet(1, &cookie))
            .is_err()
            || pulse_wait_reply(&mut stream, 1).is_none()
        {
            return Vec::new();
        }
        if stream
            .write_all(&pa_proto::build_set_client_name_packet(2, "Disc Library"))
            .is_err()
            || pulse_wait_reply(&mut stream, 2).is_none()
        {
            return Vec::new();
        }
        let default_source = if stream
            .write_all(&pa_proto::build_get_server_info_packet(3))
            .is_ok()
        {
            pulse_wait_reply_payload(&mut stream, 3)
                .and_then(|payload| pa_proto::parse_server_info_default_source(&payload))
        } else {
            None
        };
        if stream
            .write_all(&pa_proto::build_get_source_info_list_packet(4))
            .is_err()
        {
            return Vec::new();
        }
        let Some(list_payload) = pulse_wait_reply_payload(&mut stream, 4) else {
            return Vec::new();
        };
        pa_proto::parse_source_info_list(&list_payload, default_source.as_deref())
    }

    fn connect_pulse_record_stream_spec(
        stream_label: &str,
        device: Option<&str>,
        channels: u8,
        sample_rate: u32,
        pa_format: u8,
    ) -> Option<(UnixStream, u32, u8, u8, u32)> {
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

        let rate = sample_rate.max(1);
        let ch = channels.clamp(1, 32);
        let frames_20ms = (rate / 50).max(64);
        let fragsize = frames_20ms
            .saturating_mul(u32::from(ch))
            .saturating_mul(pa_proto::pa_sample_bytes(pa_format) as u32);
        let rec_pkt = pa_proto::build_create_record_stream_packet_spec(
            3,
            device,
            stream_label,
            fragsize,
            ch,
            rate,
            pa_format,
        );
        stream.write_all(&rec_pkt).ok()?;
        let reply_payload = pulse_wait_reply_payload(&mut stream, 3)?;
        let (stream_channel, spec) = pa_proto::parse_create_record_stream_reply(&reply_payload)?;
        let (actual_fmt, actual_ch, actual_rate) = match spec {
            Some((f, c, r)) if c > 0 && r > 0 => (f, c, r),
            _ => (pa_format, ch, rate),
        };

        let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
        Some((stream, stream_channel, actual_fmt, actual_ch, actual_rate))
    }

    // ---- Direct Linux Kernel ALSA PCM Interface (`/dev/snd/pcmC*D*c`) ----

    const SNDRV_PCM_ACCESS_RW_INTERLEAVED: usize = 3;
    const SNDRV_PCM_FORMAT_S16_LE: usize = 2;
    const SNDRV_PCM_FORMAT_S24_LE: usize = 6;
    const SNDRV_PCM_FORMAT_S32_LE: usize = 10;
    const SNDRV_PCM_FORMAT_FLOAT_LE: usize = 14;
    const SNDRV_PCM_FORMAT_S24_3LE: usize = 32;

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
    const O_NONBLOCK: i32 = 0x800;

    const fn ioc(dir: std::ffi::c_ulong, ty: u8, nr: u8, size: usize) -> std::ffi::c_ulong {
        (dir << 30)
            | ((size as std::ffi::c_ulong) << 16)
            | ((ty as std::ffi::c_ulong) << 8)
            | (nr as std::ffi::c_ulong)
    }

    const SNDRV_PCM_IOCTL_HW_REFINE: std::ffi::c_ulong =
        ioc(3, b'A', 0x10, std::mem::size_of::<SndPcmHwParams>());
    const SNDRV_PCM_IOCTL_HW_PARAMS: std::ffi::c_ulong =
        ioc(3, b'A', 0x11, std::mem::size_of::<SndPcmHwParams>());
    const SNDRV_PCM_IOCTL_SW_PARAMS: std::ffi::c_ulong =
        ioc(3, b'A', 0x13, std::mem::size_of::<SndPcmSwParams>());
    const SNDRV_PCM_IOCTL_PREPARE: std::ffi::c_ulong = ioc(0, b'A', 0x40, 0);
    pub(crate) const SNDRV_PCM_IOCTL_START: std::ffi::c_ulong = ioc(0, b'A', 0x42, 0);
    const SNDRV_PCM_IOCTL_DROP: std::ffi::c_ulong = ioc(0, b'A', 0x43, 0);
    const SNDRV_PCM_IOCTL_READI_FRAMES: std::ffi::c_ulong =
        ioc(2, b'A', 0x51, std::mem::size_of::<SndXferi>());

    extern "C" {
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    }

    fn unconstrained_alsa_hw_params() -> SndPcmHwParams {
        SndPcmHwParams {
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
        }
    }

    fn set_mask_bit(mask: &mut SndMask, id: usize) {
        mask.bits = [0; 8];
        let word = id / 32;
        let bit = id % 32;
        if word < mask.bits.len() {
            mask.bits[word] = 1u32 << bit;
        }
    }

    fn alsa_fmt_bytes(alsa_fmt: usize) -> usize {
        match alsa_fmt {
            SNDRV_PCM_FORMAT_S16_LE => 2,
            SNDRV_PCM_FORMAT_S24_3LE => 3,
            SNDRV_PCM_FORMAT_S24_LE | SNDRV_PCM_FORMAT_S32_LE | SNDRV_PCM_FORMAT_FLOAT_LE => 4,
            _ => 2,
        }
    }

    fn alsa_fmt_to_sample_format(alsa_fmt: usize) -> crate::audio_input::SampleFormat {
        match alsa_fmt {
            SNDRV_PCM_FORMAT_S24_3LE | SNDRV_PCM_FORMAT_S24_LE => {
                crate::audio_input::SampleFormat::S24Le
            }
            SNDRV_PCM_FORMAT_S32_LE => crate::audio_input::SampleFormat::S32Le,
            SNDRV_PCM_FORMAT_FLOAT_LE => crate::audio_input::SampleFormat::F32Le,
            _ => crate::audio_input::SampleFormat::S16Le,
        }
    }

    fn alsa_format_candidates(fmt: crate::audio_input::SampleFormat) -> &'static [usize] {
        match fmt {
            crate::audio_input::SampleFormat::S24Le => &[
                SNDRV_PCM_FORMAT_S24_3LE,
                SNDRV_PCM_FORMAT_S24_LE,
                SNDRV_PCM_FORMAT_S32_LE,
                SNDRV_PCM_FORMAT_FLOAT_LE,
                SNDRV_PCM_FORMAT_S16_LE,
            ],
            crate::audio_input::SampleFormat::S32Le => &[
                SNDRV_PCM_FORMAT_S32_LE,
                SNDRV_PCM_FORMAT_FLOAT_LE,
                SNDRV_PCM_FORMAT_S24_LE,
                SNDRV_PCM_FORMAT_S24_3LE,
                SNDRV_PCM_FORMAT_S16_LE,
            ],
            crate::audio_input::SampleFormat::F32Le => &[
                SNDRV_PCM_FORMAT_FLOAT_LE,
                SNDRV_PCM_FORMAT_S32_LE,
                SNDRV_PCM_FORMAT_S24_LE,
                SNDRV_PCM_FORMAT_S24_3LE,
                SNDRV_PCM_FORMAT_S16_LE,
            ],
            crate::audio_input::SampleFormat::S16Le => &[
                SNDRV_PCM_FORMAT_S16_LE,
                SNDRV_PCM_FORMAT_S24_3LE,
                SNDRV_PCM_FORMAT_S24_LE,
                SNDRV_PCM_FORMAT_S32_LE,
                SNDRV_PCM_FORMAT_FLOAT_LE,
            ],
        }
    }

    /// Discover the real hardware capture capabilities of ALSA `card,device`
    /// via `SNDRV_PCM_IOCTL_HW_REFINE`, falling back to `/proc/asound` tables
    /// when the device node is held open by another process.
    pub fn probe_alsa_device_capabilities(
        card: u32,
        device: u32,
    ) -> Option<crate::audio_input::AlsaCapabilities> {
        use std::os::unix::fs::OpenOptionsExt;
        let node = format!("/dev/snd/pcmC{card}D{device}c");
        if let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(&node)
            .or_else(|_| {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(O_NONBLOCK)
                    .open(&node)
            })
        {
            let mut hw = unconstrained_alsa_hw_params();
            // SAFETY: `file.as_raw_fd()` is a live `/dev/snd/pcmC*D*c` descriptor and
            // `hw` matches Linux `<sound/asound.h>` `struct snd_pcm_hw_params`.
            if unsafe { ioctl(file.as_raw_fd(), SNDRV_PCM_IOCTL_HW_REFINE, &mut hw) } >= 0 {
                let ch = hw.intervals[SNDRV_PCM_HW_PARAM_CHANNELS];
                let rate = hw.intervals[SNDRV_PCM_HW_PARAM_RATE];
                if let Some(caps) = crate::audio_input::alsa_capabilities_from_hw_refine(
                    ch.min,
                    ch.max,
                    rate.min,
                    rate.max,
                    &hw.masks[SNDRV_PCM_HW_PARAM_FORMAT].bits,
                ) {
                    return Some(caps);
                }
            }
        }
        let stream_path = format!("/proc/asound/card{card}/stream{device}");
        if let Ok(text) = std::fs::read_to_string(&stream_path) {
            if let Some(caps) = crate::audio_input::parse_proc_asound_stream_capture(&text) {
                return Some(caps);
            }
        }
        let hw_params_path = format!("/proc/asound/card{card}/pcm{device}c/sub0/hw_params");
        if let Ok(text) = std::fs::read_to_string(&hw_params_path) {
            if let Some(caps) = crate::audio_input::parse_proc_asound_hw_params(&text) {
                return Some(caps);
            }
        }
        None
    }

    fn init_alsa_hw_params_spec(
        channels: u32,
        sample_rate: Option<u32>,
        alsa_fmt: usize,
    ) -> SndPcmHwParams {
        let mut p = unconstrained_alsa_hw_params();
        set_mask_bit(
            &mut p.masks[SNDRV_PCM_HW_PARAM_ACCESS],
            SNDRV_PCM_ACCESS_RW_INTERLEAVED,
        );
        set_mask_bit(&mut p.masks[SNDRV_PCM_HW_PARAM_FORMAT], alsa_fmt);
        set_mask_bit(&mut p.masks[SNDRV_PCM_HW_PARAM_SUBFORMAT], 0);

        p.intervals[SNDRV_PCM_HW_PARAM_CHANNELS] = SndInterval {
            min: channels,
            max: channels,
            flags: 0x04, // INTEGER
        };
        if let Some(rate) = sample_rate {
            let rate = rate.max(1);
            p.intervals[SNDRV_PCM_HW_PARAM_RATE] = SndInterval {
                min: rate,
                max: rate,
                flags: 0x04,
            };
            let period_min = (rate / 100).max(16);
            let period_max = (rate / 10).max(period_min);
            p.intervals[SNDRV_PCM_HW_PARAM_PERIOD_SIZE] = SndInterval {
                min: period_min,
                max: period_max,
                flags: 0x04,
            };
            p.intervals[SNDRV_PCM_HW_PARAM_BUFFER_SIZE] = SndInterval {
                min: period_min.saturating_mul(2),
                max: period_max.saturating_mul(4),
                flags: 0x04,
            };
        }
        p
    }

    fn open_alsa_kernel_device_spec(
        node_path: &str,
        channels: u32,
        sample_rate: u32,
        requested_format: crate::audio_input::SampleFormat,
    ) -> Option<(File, u32, u16, usize)> {
        for &alsa_fmt in alsa_format_candidates(requested_format) {
            for rate_opt in [Some(sample_rate.max(1)), None] {
                let Ok(file) = OpenOptions::new().read(true).write(true).open(node_path) else {
                    return None;
                };
                let fd = file.as_raw_fd();
                let mut hw = init_alsa_hw_params_spec(channels, rate_opt, alsa_fmt);
                // SAFETY: `fd` is a valid kernel `/dev/snd/pcmC*D*c` descriptor and `hw`
                // matches Linux `<sound/asound.h>` `struct snd_pcm_hw_params`.
                let rc = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &mut hw) };
                if rc < 0 {
                    continue;
                }
                let actual_rate = hw.intervals[SNDRV_PCM_HW_PARAM_RATE]
                    .min
                    .max(1);
                let actual_ch = hw.intervals[SNDRV_PCM_HW_PARAM_CHANNELS]
                    .min
                    .clamp(1, u32::from(u16::MAX)) as u16;
                let period_frames = hw.intervals[SNDRV_PCM_HW_PARAM_PERIOD_SIZE].min as usize;
                let buffer_frames = hw.intervals[SNDRV_PCM_HW_PARAM_BUFFER_SIZE].min as usize;
                let avail_min = if period_frames > 0 {
                    period_frames
                } else {
                    (actual_rate as usize / 100).max(16)
                };
                let stop_threshold = if buffer_frames > 0 {
                    buffer_frames
                } else {
                    usize::MAX / 2
                };
                let mut sw = SndPcmSwParams {
                    tstamp_mode: 0,
                    period_step: 1,
                    sleep_min: 0,
                    avail_min,
                    xfer_align: 1,
                    start_threshold: 1,
                    stop_threshold,
                    silence_threshold: 0,
                    silence_size: 0,
                    boundary: 0,
                    proto: 0,
                    tstamp_type: 0,
                    reserved: [0; 56],
                };
                // SAFETY: `sw` matches Linux `<sound/asound.h>` `struct snd_pcm_sw_params`.
                let _ = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_SW_PARAMS, &mut sw) };
                // SAFETY: prepare and explicitly start the configured kernel PCM
                // capture stream so DMA runs and `poll(POLLIN)` wakes with frames.
                if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
                    continue;
                }
                if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_START) } < 0 {
                    continue;
                }
                return Some((file, actual_rate, actual_ch, alsa_fmt));
            }
        }
        None
    }

    /// Live non-blocking Linux audio capture handle
    /// (pure-Rust PipeWire/PulseAudio native socket protocol with direct kernel ALSA fallback).
    pub struct LinuxAudioCapture {
        ring: Arc<Mutex<SampleRingBuffer>>,
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        backend: LinuxAudioBackend,
        device_label: String,
        channels: u16,
        sample_rate: u32,
        sample_format: crate::audio_input::SampleFormat,
    }

    fn channel_attempt_order(requested: u16) -> Vec<u16> {
        let req = requested.max(1);
        let mut out = vec![req];
        for ch in [6u16, 2u16, 1u16] {
            if ch <= req && !out.contains(&ch) {
                out.push(ch);
            }
        }
        if !out.contains(&2) {
            out.push(2);
        }
        if !out.contains(&1) {
            out.push(1);
        }
        out
    }

    /// True when the name addresses an ALSA PCM device rather than a
    /// PipeWire/PulseAudio source name.
    pub fn is_alsa_device_name(name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() {
            return false;
        }
        if let Some(rest) = name.strip_prefix("plughw:") {
            return !rest.is_empty();
        }
        if let Some(rest) = name.strip_prefix("hw:") {
            return !rest.is_empty();
        }
        if name.starts_with("/dev/snd/pcmC") && name.ends_with('c') {
            return true;
        }
        matches!(name, "default" | "pipewire" | "pulse")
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
            let order = channel_attempt_order(u16::from(requested_channels));
            if let Some(cap) = Self::open_pulse(
                "Desktop Loopback",
                &[Some("@DEFAULT_MONITOR@")],
                &order,
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            ) {
                return Some(cap);
            }
            Self::open_alsa(
                &["hw:Loopback,1,0", "plughw:Loopback,1,0"],
                &order,
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            )
        }

        /// Open live microphone capture (Track 2) on Linux.
        ///
        /// Tries PipeWire/PulseAudio `@DEFAULT_SOURCE@` / default source first,
        /// then direct kernel ALSA capture nodes.
        pub fn open_microphone() -> Option<Self> {
            Self::open_microphone_channels(2)
        }

        pub fn open_microphone_channels(requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(u16::from(requested_channels));
            if let Some(cap) = Self::open_pulse(
                "Microphone",
                &[Some("@DEFAULT_SOURCE@"), None],
                &order,
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            ) {
                return Some(cap);
            }
            Self::open_alsa(
                &["default", "pipewire", "pulse", "hw:0,0"],
                &order,
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            )
        }

        /// Open a specific named PulseAudio/PipeWire capture device or ALSA node.
        pub fn open_device(label: &str, device: &str) -> Option<Self> {
            if let Some(cap) = Self::open_pulse(
                label,
                &[Some(device)],
                &[2, 1],
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            ) {
                return Some(cap);
            }
            Self::open_alsa(
                &[device],
                &[2, 1],
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            )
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
            Self::open_pulse(
                &label,
                &candidates,
                &[2, 1],
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            )
            .ok_or_else(|| {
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

        /// Open a named microphone / capture source without falling back to
        /// the default source.
        pub fn open_named_microphone_channels(name: &str, requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(u16::from(requested_channels));
            Self::open_pulse(
                "Microphone",
                &[Some(name)],
                &order,
                48_000,
                crate::audio_input::SampleFormat::S16Le,
            )
        }

        /// Open the host's default input capture device at an explicit sample
        /// rate, channel count, and sample format.
        pub fn open_default_capture_device_with_format(
            sample_rate: u32,
            channels: u16,
            sample_format: crate::audio_input::SampleFormat,
        ) -> Option<Self> {
            let order = channel_attempt_order(channels);
            let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
            // Prefer an actual non-monitor sound-server input source when
            // PipeWire/PulseAudio is active, then fall back to the server's
            // default source, and finally direct ALSA capture nodes.
            let pulse_sources = list_pulse_sources_native();
            let preferred_input: Option<String> = pulse_sources
                .iter()
                .find(|s| s.is_default && !s.name.ends_with(".monitor"))
                .or_else(|| pulse_sources.iter().find(|s| !s.name.ends_with(".monitor")))
                .map(|s| s.name.clone());
            if let Some(ref src_name) = preferred_input {
                if let Some(cap) = Self::open_pulse(
                    "Audio Input",
                    &[Some(src_name.as_str())],
                    &order,
                    rate,
                    sample_format,
                ) {
                    return Some(cap);
                }
            }
            if let Some(cap) = Self::open_pulse(
                "Audio Input",
                &[Some("@DEFAULT_SOURCE@"), None],
                &order,
                rate,
                sample_format,
            ) {
                return Some(cap);
            }
            Self::open_alsa(&["default", "hw:0,0"], &order, rate, sample_format)
        }

        /// Open one named capture device at an explicit sample rate and channel count.
        pub fn open_capture_device(device: &str, sample_rate: u32, channels: u8) -> Option<Self> {
            Self::open_capture_device_with_format(
                device,
                sample_rate,
                u16::from(channels),
                crate::audio_input::SampleFormat::S16Le,
            )
        }

        /// Open one named capture device at an explicit sample rate, channel
        /// count, and sample format. Empty or `"default"` opens the host default.
        pub fn open_capture_device_with_format(
            device: &str,
            sample_rate: u32,
            channels: u16,
            sample_format: crate::audio_input::SampleFormat,
        ) -> Option<Self> {
            let name = device.trim();
            if name.contains('\0') {
                return None;
            }
            if name.is_empty() || name.eq_ignore_ascii_case("default") {
                return Self::open_default_capture_device_with_format(
                    sample_rate,
                    channels,
                    sample_format,
                );
            }
            let order = channel_attempt_order(channels);
            let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
            if is_alsa_device_name(name) {
                let alsa_name = name.to_owned();
                let plughw = if let Some(rest) = alsa_name.strip_prefix("hw:") {
                    format!("plughw:{rest}")
                } else {
                    String::new()
                };
                if plughw.is_empty() {
                    return Self::open_alsa(&[&alsa_name], &order, rate, sample_format);
                }
                return Self::open_alsa(&[&alsa_name, &plughw], &order, rate, sample_format);
            }
            let pulse_sources = list_pulse_sources_native();
            if !super::pulse_source_exists(&pulse_sources, name) {
                return None;
            }
            Self::open_pulse("Audio Input", &[Some(name)], &order, rate, sample_format)
        }

        fn open_pulse(
            stream_label: &str,
            devices: &[Option<&str>],
            channel_order: &[u16],
            sample_rate: u32,
            sample_format: crate::audio_input::SampleFormat,
        ) -> Option<Self> {
            let pa_candidates: Vec<u8> = match sample_format {
                crate::audio_input::SampleFormat::S24Le => vec![
                    pa_proto::PA_SAMPLE_S24LE,
                    pa_proto::PA_SAMPLE_S24_32LE,
                    pa_proto::PA_SAMPLE_FLOAT32LE,
                    pa_proto::PA_SAMPLE_S16LE,
                ],
                crate::audio_input::SampleFormat::S32Le => vec![
                    pa_proto::PA_SAMPLE_S32LE,
                    pa_proto::PA_SAMPLE_FLOAT32LE,
                    pa_proto::PA_SAMPLE_S16LE,
                ],
                crate::audio_input::SampleFormat::F32Le => {
                    vec![pa_proto::PA_SAMPLE_FLOAT32LE, pa_proto::PA_SAMPLE_S16LE]
                }
                crate::audio_input::SampleFormat::S16Le => vec![pa_proto::PA_SAMPLE_S16LE],
            };
            for &dev_opt in devices {
                for &ch_u16 in channel_order {
                    if ch_u16 > 32 {
                        continue;
                    }
                    let ch = ch_u16 as u8;
                    for &pa_fmt in &pa_candidates {
                        let Some((mut stream, channel, actual_fmt, actual_ch, actual_rate)) =
                            connect_pulse_record_stream_spec(
                                stream_label,
                                dev_opt,
                                ch,
                                sample_rate,
                                pa_fmt,
                            )
                        else {
                            continue;
                        };
                        let backend = if pipewire_daemon_active() {
                            LinuxAudioBackend::PipeWirePulse
                        } else {
                            LinuxAudioBackend::PulseAudio
                        };
                        let ring = Arc::new(Mutex::new(SampleRingBuffer::new_channels(
                            (actual_rate as usize / 4).max(480) * usize::from(actual_ch),
                            usize::from(actual_ch),
                        )));
                        let stop = Arc::new(AtomicBool::new(false));
                        let ring_c = ring.clone();
                        let stop_c = stop.clone();
                        let worker = thread::spawn(move || {
                            let mut pcm = Vec::with_capacity(960 * usize::from(actual_ch));
                            while !stop_c.load(Ordering::Relaxed) {
                                match read_pstream_frame(&mut stream) {
                                    Ok((pkt_chan, payload)) => {
                                        if pkt_chan == channel && !payload.is_empty() {
                                            decode_pulse_sample_bytes(
                                                actual_fmt,
                                                &payload,
                                                &mut pcm,
                                            );
                                            if let Ok(mut guard) = ring_c.lock() {
                                                guard.push_interleaved(&pcm);
                                            }
                                        }
                                    }
                                    Err(e)
                                        if matches!(
                                            e.kind(),
                                            ErrorKind::WouldBlock
                                                | ErrorKind::TimedOut
                                                | ErrorKind::Interrupted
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
                            channels: u16::from(actual_ch),
                            sample_rate: actual_rate,
                            sample_format: pa_proto::pa_to_sample_format(actual_fmt),
                        });
                    }
                }
            }
            None
        }

        fn open_alsa(
            devices: &[&str],
            channel_order: &[u16],
            sample_rate: u32,
            sample_format: crate::audio_input::SampleFormat,
        ) -> Option<Self> {
            let cards = std::fs::read_to_string("/proc/asound/cards")
                .map(|t| parse_proc_asound_card_entries(&t))
                .unwrap_or_default();
            let proc_capture_nodes: Vec<String> = std::fs::read_to_string("/proc/asound/pcm")
                .map(|t| {
                    crate::audio_input::parse_proc_asound_pcm(&t)
                        .into_iter()
                        .filter(|row| row.capture)
                        .map(|row| format!("/dev/snd/pcmC{}D{}c", row.card, row.device))
                        .collect()
                })
                .unwrap_or_default();
            for &spec in devices {
                let mut nodes = resolve_alsa_capture_dev_nodes(spec, &cards);
                if matches!(spec.trim(), "default" | "pipewire" | "pulse" | "") {
                    for cap_node in &proc_capture_nodes {
                        if !nodes.contains(cap_node) {
                            nodes.push(cap_node.clone());
                        }
                    }
                }
                for node in nodes {
                    if !Path::new(&node).exists() {
                        continue;
                    }
                    for &ch in channel_order {
                        let channels = u32::from(ch);
                        let Some((file, actual_rate, actual_ch, alsa_fmt)) =
                            open_alsa_kernel_device_spec(&node, channels, sample_rate, sample_format)
                        else {
                            continue;
                        };
                        let ring = Arc::new(Mutex::new(SampleRingBuffer::new_channels(
                            (actual_rate as usize / 4).max(480) * usize::from(actual_ch),
                            usize::from(actual_ch),
                        )));
                        let stop = Arc::new(AtomicBool::new(false));
                        let ring_c = ring.clone();
                        let stop_c = stop.clone();
                        let bytes_per_sample = alsa_fmt_bytes(alsa_fmt);
                        let ch_usize = usize::from(actual_ch);
                        let worker = thread::spawn(move || {
                            let fd = file.as_raw_fd();
                            let frames_per_read = (actual_rate as usize / 50).max(64);
                            let mut buf =
                                vec![0u8; frames_per_read * ch_usize * bytes_per_sample];
                            let mut pcm = Vec::with_capacity(frames_per_read * ch_usize);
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
                                // SAFETY: `buf` holds `frames_per_read * ch_usize * bytes_per_sample` bytes.
                                let rc = unsafe {
                                    ioctl(fd, SNDRV_PCM_IOCTL_READI_FRAMES, &mut xfer)
                                };
                                if rc == 0 && xfer.result > 0 {
                                    let byte_count = (xfer.result as usize)
                                        .saturating_mul(ch_usize)
                                        .saturating_mul(bytes_per_sample);
                                    if byte_count <= buf.len() {
                                        decode_alsa_sample_bytes(
                                            alsa_fmt,
                                            &buf[..byte_count],
                                            &mut pcm,
                                        );
                                        if let Ok(mut guard) = ring_c.lock() {
                                            guard.push_interleaved(&pcm);
                                        }
                                    }
                                } else if rc < 0 {
                                    let err = std::io::Error::last_os_error()
                                        .raw_os_error()
                                        .unwrap_or(0);
                                    if err == EAGAIN || err == EINTR {
                                        continue;
                                    }
                                    if err == EPIPE {
                                        // Recover from ALSA overrun via PREPARE + START.
                                        // SAFETY: `fd` is an open ALSA capture stream.
                                        if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0
                                            || unsafe { ioctl(fd, SNDRV_PCM_IOCTL_START) } < 0
                                        {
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
                        let device_label =
                            if matches!(spec.trim(), "default" | "pipewire" | "pulse" | "") {
                                alsa_node_to_hw_name(&node).unwrap_or_else(|| node.clone())
                            } else {
                                spec.trim().to_owned()
                            };
                        return Some(Self {
                            ring,
                            stop,
                            worker: Some(worker),
                            backend: LinuxAudioBackend::Alsa,
                            device_label,
                            channels: actual_ch,
                            sample_rate: actual_rate,
                            sample_format: alsa_fmt_to_sample_format(alsa_fmt),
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

        /// Native capture rate in Hz the backend was opened at.
        pub fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        /// Sample format the backend is delivering.
        pub fn sample_format(&self) -> crate::audio_input::SampleFormat {
            self.sample_format
        }

        /// Drain captured audio as lossless normalized interleaved `f64` samples.
        pub fn read_f64(&self) -> Vec<f64> {
            self.ring
                .lock()
                .map(|mut guard| guard.drain_f64())
                .unwrap_or_default()
        }

        /// Drain every captured multichannel PCM16 byte since the last call at the
        /// backend's native rate. Returns `(channels, pcm_le_bytes)`.
        pub fn read_multichannel_pcm(&self) -> (u16, Vec<u8>) {
            let bytes = self
                .ring
                .lock()
                .map(|mut guard| guard.drain_s16le_bytes())
                .unwrap_or_default();
            (self.channels, bytes)
        }

        /// Drain all captured 48 kHz multichannel PCM16 bytes since the last call.
        pub fn read_multichannel_48k_pcm(&self) -> (u16, Vec<u8>) {
            self.read_multichannel_pcm()
        }

        /// Drain all captured 48 kHz stereo PCM16 bytes since the last call
        /// without blocking the video capture thread.
        pub fn read_stereo_48k_pcm(&self) -> Vec<u8> {
            let bytes = self
                .ring
                .lock()
                .map(|mut guard| guard.drain_s16le_bytes())
                .unwrap_or_default();
            let ch = usize::from(self.channels.max(1));
            if ch == 2 || bytes.is_empty() {
                return bytes;
            }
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
pub use linux_impl::{
    enumerate_audio_applications, is_alsa_device_name, list_pulse_sources_native,
    pipewire_daemon_active, probe_alsa_device_capabilities, probe_linux_audio_stack,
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

    #[test]
    fn alsa_and_pulse_24bit_decoders_preserve_low_bits_and_multichannel_ring_is_uncapped() {
        // S24_3LE (3-byte packed) and PA_SAMPLE_S24LE: LSB = +1 and -1 survive lossless decode.
        let s24_3le = [0x01u8, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F];
        let mut out = Vec::new();
        decode_alsa_sample_bytes(32, &s24_3le, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!((out[0] * 8_388_608.0).round() as i32, 1);
        assert_eq!((out[1] * 8_388_608.0).round() as i32, -1);
        assert_eq!((out[2] * 8_388_608.0).round() as i32, 8_388_607);

        // S24_LE (4-byte container, 24-bit signed in lower 3 bytes) & PA_SAMPLE_S24_32LE.
        let s24_in_32 = [0x01u8, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00];
        decode_alsa_sample_bytes(6, &s24_in_32, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!((out[0] * 8_388_608.0).round() as i32, 1);
        assert_eq!((out[1] * 8_388_608.0).round() as i32, -1);

        decode_pulse_sample_bytes(pa_proto::PA_SAMPLE_S24_32LE, &s24_in_32, &mut out);
        assert_eq!((out[0] * 8_388_608.0).round() as i32, 1);
        assert_eq!((out[1] * 8_388_608.0).round() as i32, -1);

        // Uncapped >8-channel ring buffer preserves 16-channel frames cleanly.
        let mut ring = SampleRingBuffer::new_channels(32, 16);
        let frame16: Vec<f64> = (0..16).map(|i| i as f64 / 32.0).collect();
        ring.push_interleaved(&frame16);
        assert_eq!(ring.drain_f64(), frame16);
    }

    #[test]
    fn pulse_server_info_default_source_and_24bit_record_packet_encode_decode() {
        let mut server_reply = pa_proto::TagWriter::new();
        server_reply.put_u32(pa_proto::PA_COMMAND_REPLY);
        server_reply.put_u32(3);
        server_reply.put_string(Some("pulseaudio"));
        server_reply.put_string(Some("16.1"));
        server_reply.put_string(Some("user"));
        server_reply.put_string(Some("host"));
        server_reply.put_sample_spec(pa_proto::PA_SAMPLE_S24LE, 2, 96_000);
        server_reply.put_string(Some("alsa_output.pci.analog-stereo"));
        server_reply.put_string(Some("alsa_input.usb-mic.mono"));
        let default_src =
            pa_proto::parse_server_info_default_source(&server_reply.into_bytes());
        assert_eq!(default_src.as_deref(), Some("alsa_input.usb-mic.mono"));

        let rec = pa_proto::build_create_record_stream_packet_spec(
            5,
            Some("alsa_input.usb-mic.mono"),
            "Audio Input",
            5760,
            16,
            96_000,
            pa_proto::PA_SAMPLE_S24LE,
        );
        assert!(rec.len() > pa_proto::PSTREAM_HEADER_LEN);
        // Verify wire command IDs match PulseAudio native-common.h.
        assert_eq!(pa_proto::PA_COMMAND_CREATE_RECORD_STREAM, 5);
        assert_eq!(pa_proto::PA_COMMAND_DELETE_RECORD_STREAM, 6);
        assert_eq!(pa_proto::PA_COMMAND_GET_SOURCE_INFO_LIST, 24);
        let (rec_cmd, rec_tag, _) =
            pa_proto::parse_reply_first_u32(&rec[pa_proto::PSTREAM_HEADER_LEN..]).unwrap();
        assert_eq!(rec_cmd, 5);
        assert_eq!(rec_tag, 5);

        let src_list_req = pa_proto::build_get_source_info_list_packet(9);
        let (list_cmd, list_tag, _) =
            pa_proto::parse_reply_first_u32(&src_list_req[pa_proto::PSTREAM_HEADER_LEN..]).unwrap();
        assert_eq!(list_cmd, 24);
        assert_eq!(list_tag, 9);

        // Verify CREATE_RECORD_STREAM reply extracts both channel and negotiated sample_spec.
        let mut create_reply = pa_proto::TagWriter::new();
        create_reply.put_u32(pa_proto::PA_COMMAND_REPLY);
        create_reply.put_u32(3);
        create_reply.put_u32(0); // channel
        create_reply.put_u32(42); // stream_index
        create_reply.put_u32(4_194_300); // maxlength
        create_reply.put_u32(5760); // fragsize
        create_reply.put_sample_spec(pa_proto::PA_SAMPLE_S24LE, 2, 48_000);
        let parsed = pa_proto::parse_create_record_stream_reply(&create_reply.into_bytes()).unwrap();
        assert_eq!(parsed, (0, Some((pa_proto::PA_SAMPLE_S24LE, 2, 48_000))));
    }

    #[test]
    fn alsa_node_to_hw_name_and_start_ioctl_are_valid() {
        assert_eq!(
            alsa_node_to_hw_name("/dev/snd/pcmC1D0c").as_deref(),
            Some("hw:1,0")
        );
        assert_eq!(
            alsa_node_to_hw_name("/dev/snd/pcmC12D3c").as_deref(),
            Some("hw:12,3")
        );
        assert_eq!(alsa_node_to_hw_name("/dev/snd/pcmC1D0p"), None);
        assert_eq!(alsa_node_to_hw_name("hw:1,0"), None);
        #[cfg(target_os = "linux")]
        assert_eq!(linux_impl::SNDRV_PCM_IOCTL_START, 0x4142);
    }

    #[test]
    fn explicit_pulse_source_validation_rejects_missing_devices() {
        let sources = vec![NativePulseSource {
            name: "disc-library-selected-mic-42".to_owned(),
            description: "Selected Virtual Mic".to_owned(),
            rate: 48_000,
            channels: 2,
            sample_format: crate::audio_input::SampleFormat::S16Le,
            is_default: false,
        }];
        assert!(pulse_source_exists(&sources, "disc-library-selected-mic-42"));
        assert!(!pulse_source_exists(&sources, "definitely-missing-studio-input"));
        assert!(!pulse_source_exists(&sources, ""));
        assert!(!pulse_source_exists(&[], "disc-library-selected-mic-42"));
    }
}
