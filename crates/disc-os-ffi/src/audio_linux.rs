//! Self-contained direct Linux kernel ALSA PCM audio capture (zero `dlopen`,
//! zero external shared libraries, zero external helper binaries).
//!
//! Opens Linux kernel ALSA capture character devices (`/dev/snd/pcmC*D*c`)
//! directly through the kernel UAPI `SNDRV_PCM_IOCTL_*` ioctl interface,
//! discovers hardware capture and kernel loopback endpoints via
//! `/proc/asound/pcm` and `/proc/asound/cards`, negotiates S16LE / S32LE /
//! Float32LE interleaved PCM directly with the kernel driver, converts and
//! resamples captured frames to 48 kHz stereo PCM16, and feeds a bounded
//! lock-free-style ring buffer (`AudioRingBuffer`, capped at ~250 ms) so
//! live recording loops read audio without blocking.

use std::collections::VecDeque;

/// Maximum buffered audio in stereo 48 kHz i16 samples (~250 ms = 12,000 stereo frames = 24,000 samples).
pub const MAX_RING_SAMPLES: usize = 48_000 / 4 * 2;

/// Which Linux OS audio capture backend is actively delivering samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxAudioBackend {
    /// Direct Linux kernel ALSA PCM character device (`/dev/snd/pcmC*D*c`).
    KernelAlsa,
}

impl LinuxAudioBackend {
    pub const fn label(self) -> &'static str {
        match self {
            Self::KernelAlsa => "Kernel ALSA PCM",
        }
    }
}

/// Hardware PCM sample format negotiated directly with Linux kernel ALSA capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelCaptureFormat {
    S16Le,
    S32Le,
    Float32Le,
}

impl KernelCaptureFormat {
    /// Linux `<sound/asound.h>` `SNDRV_PCM_FORMAT_*` enum code.
    pub const fn alsa_format_id(self) -> u32 {
        match self {
            Self::S16Le => 2,
            Self::S32Le => 10,
            Self::Float32Le => 14,
        }
    }

    /// Bytes per single interleaved channel sample.
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::S16Le => 2,
            Self::S32Le | Self::Float32Le => 4,
        }
    }
}

/// Discovered Linux kernel ALSA PCM capture endpoint (`/dev/snd/pcmC*D*c`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinuxCaptureDevice {
    /// Stable hardware identifier, e.g. `hw:0,0`.
    pub id: String,
    /// Human-readable device label from `/proc/asound/pcm`.
    pub name: String,
    /// Kernel character device path, e.g. `/dev/snd/pcmC0D0c`.
    pub device_node: String,
    /// ALSA card index.
    pub card: u32,
    /// ALSA PCM device index.
    pub device: u32,
    /// True when the endpoint is an ALSA kernel loopback capture device (`snd-aloop`).
    pub is_loopback: bool,
    /// True when this endpoint is the default choice for its class.
    pub default: bool,
}

/// Summary of the Linux host's direct kernel ALSA capture capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinuxAudioProbe {
    pub kernel_pcm_available: bool,
    pub loopback_available: bool,
    pub capture_devices: Vec<LinuxCaptureDevice>,
    pub alsa_cards: Vec<String>,
}

/// Bounded PCM16 interleaved-stereo ring buffer shared between the Linux
/// audio capture worker thread and the real-time video/studio loop.
#[derive(Debug)]
pub struct AudioRingBuffer {
    samples: VecDeque<i16>,
    capacity: usize,
    dropped_samples: u64,
}

impl AudioRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(4) & !1;
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            dropped_samples: 0,
        }
    }

    /// Append stereo-interleaved i16 samples, evicting the oldest stereo pairs
    /// if the ring exceeds its latency cap so live capture never builds lag.
    pub fn push_stereo(&mut self, incoming: &[i16]) {
        let even_len = incoming.len() & !1;
        if even_len == 0 {
            return;
        }
        let slice = &incoming[..even_len];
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
            let drop_count = (overflow + 1) & !1;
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
        let mut stereo = Vec::with_capacity(incoming.len() * 2);
        for &s in incoming {
            stereo.push(s);
            stereo.push(s);
        }
        self.push_stereo(&stereo);
    }

    /// Drain all currently buffered stereo 48 kHz samples as little-endian PCM16 bytes.
    pub fn drain_le_bytes(&mut self) -> Vec<u8> {
        let even_len = self.samples.len() & !1;
        if even_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(even_len * 2);
        for _ in 0..even_len {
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

/// Convert raw kernel ALSA interleaved PCM bytes of `format`, `channels`, and
/// `src_rate` Hz into stereo interleaved 48 kHz `i16` samples.
pub fn unpack_kernel_pcm_to_stereo_48k(
    bytes: &[u8],
    format: KernelCaptureFormat,
    channels: usize,
    src_rate: u32,
) -> Vec<i16> {
    let ch = channels.max(1);
    let bps = format.bytes_per_sample();
    let frame_bytes = ch * bps;
    if frame_bytes == 0 || bytes.len() < frame_bytes {
        return Vec::new();
    }
    let src_frames = bytes.len() / frame_bytes;
    let mut stereo_src = Vec::with_capacity(src_frames * 2);

    let read_i16 = |slice: &[u8]| -> i16 {
        match format {
            KernelCaptureFormat::S16Le => i16::from_le_bytes([slice[0], slice[1]]),
            KernelCaptureFormat::S32Le => {
                let s = i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                (s >> 16) as i16
            }
            KernelCaptureFormat::Float32Le => {
                let f = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                let clamped = if f.is_finite() { f.clamp(-1.0, 1.0) } else { 0.0 };
                (clamped * 32_767.0).round() as i16
            }
        }
    };

    for f in 0..src_frames {
        let base = f * frame_bytes;
        let l = read_i16(&bytes[base..base + bps]);
        let r = if ch >= 2 {
            read_i16(&bytes[base + bps..base + 2 * bps])
        } else {
            l
        };
        stereo_src.push(l);
        stereo_src.push(r);
    }

    if src_rate == 48_000 || src_rate == 0 || src_frames <= 1 {
        return stereo_src;
    }

    let dst_frames = (((src_frames as u64) * 48_000) / u64::from(src_rate)).max(1) as usize;
    let mut out = Vec::with_capacity(dst_frames * 2);
    let ratio = f64::from(src_rate) / 48_000.0;
    for i in 0..dst_frames {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = pos - idx0 as f64;
        let l0 = f64::from(stereo_src[idx0 * 2]);
        let r0 = f64::from(stereo_src[idx0 * 2 + 1]);
        let l1 = f64::from(stereo_src[idx1 * 2]);
        let r1 = f64::from(stereo_src[idx1 * 2 + 1]);
        let l = (l0 + (l1 - l0) * frac).round().clamp(-32_768.0, 32_767.0) as i16;
        let r = (r0 + (r1 - r0) * frac).round().clamp(-32_768.0, 32_767.0) as i16;
        out.push(l);
        out.push(r);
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

/// Parse `/proc/asound/pcm` text into capture-capable ALSA hardware endpoints.
///
/// Format of each line in `/proc/asound/pcm`:
/// `00-00: ALC897 Analog : ALC897 Analog : playback 1 : capture 1`
pub fn parse_proc_asound_pcm_capture(text: &str) -> Vec<LinuxCaptureDevice> {
    let mut out = Vec::new();
    let mut seen_default_mic = false;
    let mut seen_default_loop = false;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((prefix, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let Some((card_s, dev_s)) = prefix.trim().split_once('-') else {
            continue;
        };
        let (Ok(card), Ok(device)) = (card_s.trim().parse::<u32>(), dev_s.trim().parse::<u32>()) else {
            continue;
        };
        let segments: Vec<&str> = rest.split(':').map(str::trim).collect();
        let has_capture = segments
            .iter()
            .any(|seg| seg.to_ascii_lowercase().starts_with("capture "));
        if !has_capture {
            continue;
        }
        let label = segments
            .get(1)
            .filter(|s| {
                !s.is_empty()
                    && !s.to_ascii_lowercase().starts_with("playback ")
                    && !s.to_ascii_lowercase().starts_with("capture ")
            })
            .or_else(|| segments.first().filter(|s| !s.is_empty()))
            .copied()
            .unwrap_or("ALSA PCM Capture");
        let is_loopback = label.to_ascii_lowercase().contains("loopback")
            || rest.to_ascii_lowercase().contains("loopback");
        let default = if is_loopback {
            let d = !seen_default_loop;
            seen_default_loop = true;
            d
        } else {
            let d = !seen_default_mic;
            seen_default_mic = true;
            d
        };
        out.push(LinuxCaptureDevice {
            id: format!("hw:{card},{device}"),
            name: format!("ALSA {label} (hw:{card},{device})"),
            device_node: format!("/dev/snd/pcmC{card}D{device}c"),
            card,
            device,
            is_loopback,
            default,
        });
    }
    out
}

/// Resolve a Linux capture specifier (`hw:C,D`, `plughw:C,D`,
/// `/dev/snd/pcmC{C}D{D}c`, or a friendly device name substring from
/// `available`) to its kernel ALSA capture character device path.
pub fn resolve_alsa_capture_node(
    spec: &str,
    available: &[LinuxCaptureDevice],
) -> Result<String, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("Empty ALSA capture device identifier".into());
    }
    if let Some(rest) = trimmed.strip_prefix("/dev/snd/pcmC") {
        if let Some((card_s, tail)) = rest.split_once('D') {
            if let Some(dev_s) = tail.strip_suffix('c') {
                if let (Ok(card), Ok(dev)) = (card_s.parse::<u32>(), dev_s.parse::<u32>()) {
                    return Ok(format!("/dev/snd/pcmC{card}D{dev}c"));
                }
            }
        }
        return Err(format!("Invalid ALSA capture device node {spec:?}"));
    }
    if let Some(pair) = trimmed
        .strip_prefix("hw:")
        .or_else(|| trimmed.strip_prefix("plughw:"))
    {
        let mut parts = pair.split(',');
        let card_s = parts
            .next()
            .ok_or_else(|| format!("Invalid ALSA card,device pair in {spec:?}"))?;
        let dev_s = parts
            .next()
            .ok_or_else(|| format!("Invalid ALSA card,device pair in {spec:?}"))?;
        if let (Ok(card), Ok(dev)) = (card_s.trim().parse::<u32>(), dev_s.trim().parse::<u32>()) {
            return Ok(format!("/dev/snd/pcmC{card}D{dev}c"));
        }
        // Named card syntax such as `hw:Loopback,1,0`: match card name against discovered list.
        let card_low = card_s.trim().to_ascii_lowercase();
        let dev_idx = dev_s.trim().parse::<u32>().ok();
        if let Some(found) = available.iter().find(|d| {
            d.name.to_ascii_lowercase().contains(&card_low)
                && dev_idx.is_none_or(|idx| d.device == idx)
        }) {
            return Ok(found.device_node.clone());
        }
    }
    let query = trimmed.to_ascii_lowercase();
    if let Some(found) = available.iter().find(|d| {
        d.id.eq_ignore_ascii_case(trimmed)
            || d.device_node == trimmed
            || d.name.to_ascii_lowercase().contains(&query)
    }) {
        return Ok(found.device_node.clone());
    }
    Err(format!(
        "No Linux kernel ALSA capture endpoint matched {spec:?}"
    ))
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::ffi::{c_int, c_ulong, c_void};
    use std::fs::OpenOptions;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: i16,
        revents: i16,
    }

    const POLLIN: i16 = 0x0001;

    #[allow(clashing_extern_declarations)]
    extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    }

    const IOC_NONE: c_ulong = 0;
    const IOC_WRITE: c_ulong = 1;
    const IOC_READ: c_ulong = 2;

    const fn ioc(dir: c_ulong, ty: u8, nr: u8, size: usize) -> c_ulong {
        (dir << 30) | ((size as c_ulong) << 16) | ((ty as c_ulong) << 8) | (nr as c_ulong)
    }

    const SNDRV_PCM_ACCESS_RW_INTERLEAVED: u32 = 3;
    const SNDRV_PCM_SUBFORMAT_STD: u32 = 0;

    const IV_CHANNELS: usize = 2; // SNDRV_PCM_HW_PARAM_CHANNELS (10)
    const IV_RATE: usize = 3; // SNDRV_PCM_HW_PARAM_RATE (11)
    const IV_PERIOD_SIZE: usize = 5; // SNDRV_PCM_HW_PARAM_PERIOD_SIZE (13)
    const IV_PERIODS: usize = 7; // SNDRV_PCM_HW_PARAM_PERIODS (15)
    const IV_BUFFER_SIZE: usize = 9; // SNDRV_PCM_HW_PARAM_BUFFER_SIZE (17)

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndMask {
        bits: [u32; 8],
    }

    impl SndMask {
        const fn all() -> Self {
            Self {
                bits: [u32::MAX; 8],
            }
        }

        const fn single(bit: u32) -> Self {
            let mut bits = [0u32; 8];
            let idx = (bit / 32) as usize;
            if idx < 8 {
                bits[idx] = 1u32 << (bit % 32);
            }
            Self { bits }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndInterval {
        min: u32,
        max: u32,
        flags: u32,
    }

    impl SndInterval {
        const fn any() -> Self {
            Self {
                min: 0,
                max: u32::MAX,
                flags: 0,
            }
        }

        const fn exact(val: u32) -> Self {
            Self {
                min: val,
                max: val,
                flags: 0x04, // SNDRV_INTERVAL_INTEGER
            }
        }

        const fn range(min: u32, max: u32) -> Self {
            Self {
                min,
                max,
                flags: 0x04,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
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
    #[derive(Clone, Copy)]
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

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<SndPcmHwParams>() == 608);
        assert!(std::mem::size_of::<SndPcmSwParams>() == 136);
        assert!(std::mem::size_of::<SndXferi>() == 24);
    };

    const SNDRV_PCM_IOCTL_HW_PARAMS: c_ulong = ioc(
        IOC_READ | IOC_WRITE,
        b'A',
        0x11,
        std::mem::size_of::<SndPcmHwParams>(),
    );
    const SNDRV_PCM_IOCTL_SW_PARAMS: c_ulong = ioc(
        IOC_READ | IOC_WRITE,
        b'A',
        0x13,
        std::mem::size_of::<SndPcmSwParams>(),
    );
    const SNDRV_PCM_IOCTL_PREPARE: c_ulong = ioc(IOC_NONE, b'A', 0x40, 0);
    const SNDRV_PCM_IOCTL_START: c_ulong = ioc(IOC_NONE, b'A', 0x42, 0);
    const SNDRV_PCM_IOCTL_DROP: c_ulong = ioc(IOC_NONE, b'A', 0x43, 0);
    const SNDRV_PCM_IOCTL_READI_FRAMES: c_ulong = ioc(
        IOC_READ,
        b'A',
        0x51,
        std::mem::size_of::<SndXferi>(),
    );

    const EAGAIN: i32 = 11;
    const EINTR: i32 = 4;
    const EPIPE: i32 = 32;
    const ESTRPIPE: i32 = 86;

    impl SndPcmHwParams {
        fn new(format: KernelCaptureFormat, channels: u32, rate: u32, period_frames: u32) -> Self {
            let mut hw = Self {
                flags: 0,
                masks: [
                    SndMask::single(SNDRV_PCM_ACCESS_RW_INTERLEAVED),
                    SndMask::single(format.alsa_format_id()),
                    SndMask::single(SNDRV_PCM_SUBFORMAT_STD),
                ],
                mres: [SndMask::all(); 5],
                intervals: [SndInterval::any(); 12],
                ires: [SndInterval::any(); 9],
                rmask: u32::MAX,
                cmask: 0,
                info: 0,
                msbits: 0,
                rate_num: 0,
                rate_den: 0,
                fifo_size: 0,
                reserved: [0u8; 64],
            };
            hw.intervals[IV_CHANNELS] = SndInterval::exact(channels);
            hw.intervals[IV_RATE] = SndInterval::exact(rate);
            hw.intervals[IV_PERIOD_SIZE] = SndInterval::range(
                period_frames.max(64),
                (period_frames * 4).max(256),
            );
            hw.intervals[IV_PERIODS] = SndInterval::range(2, 8);
            hw.intervals[IV_BUFFER_SIZE] = SndInterval::range(
                period_frames.saturating_mul(2).max(128),
                period_frames.saturating_mul(16).max(2048),
            );
            hw
        }
    }

    /// Enumerate every existing Linux kernel ALSA PCM capture device (`/dev/snd/pcmC*D*c`).
    pub fn enumerate_capture_devices() -> Vec<LinuxCaptureDevice> {
        let mut out = Vec::new();
        if let Ok(pcm_text) = std::fs::read_to_string("/proc/asound/pcm") {
            for dev in parse_proc_asound_pcm_capture(&pcm_text) {
                if Path::new(&dev.device_node).exists() {
                    out.push(dev);
                }
            }
        }
        if out.is_empty() {
            if let Ok(cards_text) = std::fs::read_to_string("/proc/asound/cards") {
                for (idx, card) in parse_proc_asound_cards(&cards_text).into_iter().enumerate() {
                    let node = format!("/dev/snd/pcmC{idx}D0c");
                    if Path::new(&node).exists() {
                        let is_loopback = card.to_ascii_lowercase().contains("loopback");
                        out.push(LinuxCaptureDevice {
                            id: format!("hw:{idx},0"),
                            name: format!("ALSA {card} (hw:{idx},0)"),
                            device_node: node,
                            card: idx as u32,
                            device: 0,
                            is_loopback,
                            default: out.is_empty(),
                        });
                    }
                }
            }
        }
        out
    }

    /// Probe the host's direct kernel ALSA PCM capture devices and sound cards.
    pub fn probe_linux_audio_stack() -> LinuxAudioProbe {
        let alsa_cards = std::fs::read_to_string("/proc/asound/cards")
            .map(|t| parse_proc_asound_cards(&t))
            .unwrap_or_default();
        let capture_devices = enumerate_capture_devices();
        let loopback_available = capture_devices.iter().any(|d| d.is_loopback);
        LinuxAudioProbe {
            kernel_pcm_available: !capture_devices.is_empty(),
            loopback_available,
            capture_devices,
            alsa_cards,
        }
    }

    /// Live non-blocking 48 kHz stereo PCM16 Linux audio capture handle backed
    /// directly by Linux kernel ALSA PCM character devices (`/dev/snd/pcmC*D*c`).
    pub struct LinuxAudioCapture {
        ring: Arc<Mutex<AudioRingBuffer>>,
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        backend: LinuxAudioBackend,
        device_label: String,
    }

    impl LinuxAudioCapture {
        /// Open the default Linux kernel ALSA loopback capture endpoint (`snd-aloop`).
        pub fn open_loopback() -> Option<Self> {
            Self::open_loopback_device(None)
        }

        /// Open a specific Linux desktop loopback capture endpoint (or default kernel loopback).
        pub fn open_loopback_device(spec: Option<&str>) -> Option<Self> {
            Self::open_device(spec, true)
        }

        /// Open the default Linux hardware microphone/line-in kernel ALSA capture endpoint.
        pub fn open_microphone() -> Option<Self> {
            Self::open_microphone_device(None)
        }

        /// Open a specific Linux microphone/line-in capture endpoint (or default hardware capture).
        pub fn open_microphone_device(spec: Option<&str>) -> Option<Self> {
            Self::open_device(spec, false)
        }

        /// Open a specific Linux kernel ALSA capture endpoint by ID, device node, or name.
        pub fn open_device(spec: Option<&str>, loopback: bool) -> Option<Self> {
            let devices = enumerate_capture_devices();
            let mut candidates: Vec<(String, String)> = Vec::new();
            if let Some(raw) = spec.map(str::trim).filter(|s| {
                !s.is_empty()
                    && !s.eq_ignore_ascii_case("default")
                    && !s.eq_ignore_ascii_case("auto")
            }) {
                if raw.eq_ignore_ascii_case("disabled")
                    || raw.eq_ignore_ascii_case("none")
                    || raw.eq_ignore_ascii_case("off")
                {
                    return None;
                }
                if let Ok(node) = resolve_alsa_capture_node(raw, &devices) {
                    let label = devices
                        .iter()
                        .find(|d| d.device_node == node)
                        .map(|d| d.name.clone())
                        .unwrap_or_else(|| node.clone());
                    candidates.push((node, label));
                }
            }
            if candidates.is_empty() {
                for dev in devices.iter().filter(|d| d.is_loopback == loopback) {
                    candidates.push((dev.device_node.clone(), dev.name.clone()));
                }
                if !loopback && candidates.is_empty() {
                    for dev in &devices {
                        candidates.push((dev.device_node.clone(), dev.name.clone()));
                    }
                }
            }

            for (node, label) in candidates {
                if let Some(cap) = Self::open_kernel_node(&node, &label) {
                    return Some(cap);
                }
            }
            None
        }

        fn open_kernel_node(dev_path: &str, label: &str) -> Option<Self> {
            let file = OpenOptions::new().read(true).write(true).open(dev_path).ok()?;
            let fd = file.as_raw_fd();

            let formats = [
                KernelCaptureFormat::S16Le,
                KernelCaptureFormat::S32Le,
                KernelCaptureFormat::Float32Le,
            ];
            let rates = [48_000u32, 44_100, 96_000, 32_000, 16_000];
            let channels_list = [2u32, 1];

            let mut negotiated: Option<(KernelCaptureFormat, SndPcmHwParams)> = None;
            'outer: for &fmt in &formats {
                for &rate in &rates {
                    for &ch in &channels_list {
                        let period = (rate / 50).clamp(128, 2048);
                        let mut hw = SndPcmHwParams::new(fmt, ch, rate, period);
                        // SAFETY: `fd` is a valid open ALSA PCM capture device; `hw` matches kernel UAPI.
                        if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &mut hw) } == 0 {
                            negotiated = Some((fmt, hw));
                            break 'outer;
                        }
                    }
                }
            }
            let (format, hw) = negotiated?;

            let channels = hw.intervals[IV_CHANNELS].min.clamp(1, 8) as usize;
            let sample_rate = hw.intervals[IV_RATE].min.max(1);
            let period_frames = (hw.intervals[IV_PERIOD_SIZE].min as usize).max(64);
            let buffer_frames = (hw.intervals[IV_BUFFER_SIZE].min as usize).max(period_frames * 2);

            let mut sw = SndPcmSwParams {
                tstamp_mode: 0,
                period_step: 1,
                sleep_min: 0,
                avail_min: period_frames,
                xfer_align: 1,
                start_threshold: 1,
                stop_threshold: buffer_frames,
                silence_threshold: 0,
                silence_size: 0,
                boundary: buffer_frames,
                proto: 0,
                tstamp_type: 0,
                reserved: [0u8; 56],
            };
            // SAFETY: `fd` is a configured ALSA PCM capture stream; `sw` matches kernel UAPI.
            if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_SW_PARAMS, &mut sw) } < 0 {
                return None;
            }
            // SAFETY: Prepares the kernel ALSA capture stream.
            if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
                return None;
            }
            // SAFETY: Starts kernel ALSA PCM capture immediately so `poll()` receives POLLIN.
            let _ = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_START) };

            let ring = Arc::new(Mutex::new(AudioRingBuffer::new(MAX_RING_SAMPLES)));
            let stop = Arc::new(AtomicBool::new(false));
            let ring_c = ring.clone();
            let stop_c = stop.clone();

            let worker = thread::spawn(move || {
                let fd = file.as_raw_fd();
                let frame_bytes = channels * format.bytes_per_sample();
                let read_frames = period_frames.clamp(128, 2048);
                let mut raw = vec![0u8; read_frames * frame_bytes];
                while !stop_c.load(Ordering::Relaxed) {
                    let mut pfd = PollFd {
                        fd,
                        events: POLLIN,
                        revents: 0,
                    };
                    // SAFETY: `pfd` points to a single valid `PollFd` with an open ALSA fd.
                    let prc = unsafe { poll(&mut pfd, 1, 25) };
                    if prc == 0 {
                        continue;
                    }
                    if prc < 0 {
                        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                        if err == EINTR || err == EAGAIN {
                            continue;
                        }
                        break;
                    }
                    let mut xfer = SndXferi {
                        result: 0,
                        buf: raw.as_mut_ptr().cast(),
                        frames: read_frames,
                    };
                    // SAFETY: `raw` holds `read_frames * frame_bytes` writable bytes for the kernel ioctl.
                    let rc = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_READI_FRAMES, &mut xfer) };
                    if rc == 0 {
                        if xfer.result > 0 {
                            let valid_bytes = (xfer.result as usize).min(read_frames) * frame_bytes;
                            let stereo_48k = unpack_kernel_pcm_to_stereo_48k(
                                &raw[..valid_bytes],
                                format,
                                channels,
                                sample_rate,
                            );
                            if !stereo_48k.is_empty() {
                                if let Ok(mut guard) = ring_c.lock() {
                                    guard.push_stereo(&stereo_48k);
                                }
                            }
                        }
                        continue;
                    }
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if err == EAGAIN || err == EINTR {
                        continue;
                    }
                    if err == EPIPE || err == ESTRPIPE {
                        // Recover from capture overrun or system suspend directly in kernel.
                        // SAFETY: `fd` is an open configured ALSA PCM capture descriptor.
                        if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
                            break;
                        }
                        let _ = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_START) };
                        continue;
                    }
                    break;
                }
                // SAFETY: Stop capture cleanly before closing the file descriptor.
                unsafe {
                    let _ = ioctl(fd, SNDRV_PCM_IOCTL_DROP);
                }
                drop(file);
            });

            Some(Self {
                ring,
                stop,
                worker: Some(worker),
                backend: LinuxAudioBackend::KernelAlsa,
                device_label: label.to_owned(),
            })
        }

        /// Active Linux audio capture backend (`Kernel ALSA PCM`).
        pub fn backend(&self) -> LinuxAudioBackend {
            self.backend
        }

        /// Active device name opened on the host.
        pub fn device_label(&self) -> &str {
            &self.device_label
        }

        /// Drain all captured 48 kHz stereo PCM16 bytes since the last call
        /// without blocking the video capture thread.
        pub fn read_stereo_48k_pcm(&self) -> Vec<u8> {
            self.ring
                .lock()
                .map(|mut guard| guard.drain_le_bytes())
                .unwrap_or_default()
        }
    }

    impl Drop for LinuxAudioCapture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{enumerate_capture_devices, probe_linux_audio_stack, LinuxAudioCapture};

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
    }

    #[test]
    fn proc_asound_pcm_capture_parser_and_resolver_handle_devices_and_loopback() {
        let sample = "\
00-00: ALC897 Analog : ALC897 Analog : playback 1 : capture 1
00-01: ALC897 Digital : ALC897 Digital : playback 1
01-00: USB Audio : USB Microphone : capture 1
02-01: Loopback PCM : Loopback PCM : playback 8 : capture 8
";
        let devs = parse_proc_asound_pcm_capture(sample);
        assert_eq!(devs.len(), 3);
        assert_eq!(devs[0].id, "hw:0,0");
        assert_eq!(devs[0].device_node, "/dev/snd/pcmC0D0c");
        assert!(!devs[0].is_loopback);
        assert!(devs[0].default);
        assert_eq!(devs[1].id, "hw:1,0");
        assert!(!devs[1].is_loopback);
        assert!(!devs[1].default);
        assert_eq!(devs[2].id, "hw:2,1");
        assert!(devs[2].is_loopback);
        assert!(devs[2].default);

        assert_eq!(
            resolve_alsa_capture_node("hw:1,0", &devs).unwrap(),
            "/dev/snd/pcmC1D0c"
        );
        assert_eq!(
            resolve_alsa_capture_node("plughw:2,1", &devs).unwrap(),
            "/dev/snd/pcmC2D1c"
        );
        assert_eq!(
            resolve_alsa_capture_node("USB Microphone", &devs).unwrap(),
            "/dev/snd/pcmC1D0c"
        );
        assert_eq!(
            resolve_alsa_capture_node("/dev/snd/pcmC0D0c", &devs).unwrap(),
            "/dev/snd/pcmC0D0c"
        );
        assert!(resolve_alsa_capture_node("/dev/snd/pcmC0D0p", &devs).is_err());
    }

    #[test]
    fn unpack_kernel_pcm_handles_s16_s32_f32_mono_and_resampling() {
        // Mono S32LE -> stereo 48 kHz i16.
        let mut s32 = Vec::new();
        s32.extend_from_slice(&((12_345i32) << 16).to_le_bytes());
        s32.extend_from_slice(&((-20_000i32) << 16).to_le_bytes());
        let out_s32 = unpack_kernel_pcm_to_stereo_48k(&s32, KernelCaptureFormat::S32Le, 1, 48_000);
        assert_eq!(out_s32, vec![12_345, 12_345, -20_000, -20_000]);

        // Stereo Float32LE -> stereo 48 kHz i16.
        let mut f32_bytes = Vec::new();
        for v in [0.5f32, -0.5f32, 1.0f32, -1.0f32] {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let out_f32 =
            unpack_kernel_pcm_to_stereo_48k(&f32_bytes, KernelCaptureFormat::Float32Le, 2, 48_000);
        assert_eq!(out_f32, vec![16_384, -16_384, 32_767, -32_767]);

        // Stereo S16LE at 24 kHz -> resampled 2x to 48 kHz.
        let mut s16 = Vec::new();
        for s in [1000i16, -1000, 2000, -2000, 3000, -3000] {
            s16.extend_from_slice(&s.to_le_bytes());
        }
        let resampled =
            unpack_kernel_pcm_to_stereo_48k(&s16, KernelCaptureFormat::S16Le, 2, 24_000);
        assert_eq!(resampled.len(), 12); // 6 stereo frames = 12 samples
        assert_eq!((resampled[0], resampled[1]), (1000, -1000));
        assert_eq!((resampled[2], resampled[3]), (1500, -1500));
    }

    #[test]
    fn linux_audio_capture_contains_zero_dlopen_dependencies() {
        let src = include_str!("audio_linux.rs");
        let production = src
            .split("#[cfg(test)]")
            .next()
            .expect("audio_linux.rs contains test module");
        for line in production.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            assert!(!trimmed.contains("dlopen"), "forbidden dlopen in: {trimmed}");
            assert!(!trimmed.contains("dlsym"), "forbidden dlsym in: {trimmed}");
            assert!(!trimmed.contains("libpulse-simple"), "forbidden libpulse in: {trimmed}");
            assert!(!trimmed.contains("libasound"), "forbidden libasound in: {trimmed}");
            assert!(!trimmed.contains("libpipewire"), "forbidden libpipewire in: {trimmed}");
        }
    }
}
