//! Linux PCM audio output through the system's ALSA library.
//!
//! The library is resolved at run time with `dlopen`, the way every other
//! platform bridge here does it, so the product links against no third-party
//! program and still drives the real sound card. Real playback devices are
//! enumerated from the device nodes the kernel publishes under `/dev/snd` and
//! the card names in `/proc/asound/cards`; a stream is opened through the
//! ALSA plug-in layer (`plughw:`) so the sample rate and channel count the
//! monitor mix arrives at are negotiated and resampled to whatever the
//! hardware actually runs.
use std::ffi::{c_char, c_void, CString};

type P = *mut c_void;
type R<T> = Result<T, String>;

#[link(name = "dl")]
extern "C" {
    fn dlopen(n: *const c_char, f: i32) -> P;
    fn dlsym(lib: P, n: *const u8) -> P;
}

/// Open a shared library, or nothing when the machine does not have it.
fn open(name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the name is a NUL-terminated C string and RTLD_NOW (2) is valid.
    let handle = unsafe { dlopen(name.as_ptr(), 2) };
    if handle.is_null() {
        None
    } else {
        Some(handle)
    }
}

/// Look a name up in an open library.
fn lookup(handle: P, name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the handle came from dlopen and the name is NUL-terminated.
    let symbol = unsafe { dlsym(handle, name.as_ptr() as *const u8) };
    if symbol.is_null() {
        None
    } else {
        Some(symbol)
    }
}

/// The ALSA stream direction a PCM stream is opened for.
const STREAM_PLAYBACK: i32 = 0;
/// The sample format a monitor stream carries: signed sixteen bit little
/// endian, the format the mixer and the container recording both use.
const FORMAT_S16_LE: i32 = 2;
/// Interleaved read/write access, one frame per channel group.
const ACCESS_RW_INTERLEAVED: i32 = 3;
/// Allow ALSA's plug layer to resample/adapt sample rate and channel counts
/// cleanly across mono, stereo, and multichannel streams.
const SOFT_RESAMPLE_ALLOW: i32 = 1;
/// Maximum consecutive error-recovery attempts on one write before failing.
const MAX_RECOVER_RETRIES: u32 = 4;
/// The PCM states a stream reports, in the order the library numbers them.
const STATE_NAMES: [&str; 9] = [
    "closed",
    "opened",
    "setup",
    "prepared",
    "suspended",
    "running",
    "xrun",
    "disconnected",
    "draining",
];

type SndPcmOpen = unsafe extern "C" fn(*mut P, *const c_char, i32, i32) -> i32;
type SndPcmSetParams = unsafe extern "C" fn(P, i32, i32, u32, u32, i32, u32) -> i32;
type SndPcmWritei = unsafe extern "C" fn(P, *const c_void, u64) -> i64;
type SndPcmPrepare = unsafe extern "C" fn(P) -> i32;
type SndPcmDrain = unsafe extern "C" fn(P) -> i32;
type SndPcmDrop = unsafe extern "C" fn(P) -> i32;
type SndPcmClose = unsafe extern "C" fn(P) -> i32;
type SndPcmRecover = unsafe extern "C" fn(P, i32, i32) -> i32;
type SndPcmState = unsafe extern "C" fn(P) -> i32;
type SndStrerror = unsafe extern "C" fn(i32) -> *const c_char;

/// The entry points the ALSA library exposes, resolved once per stream.
struct Alsa {
    open: SndPcmOpen,
    set_params: SndPcmSetParams,
    writei: SndPcmWritei,
    prepare: SndPcmPrepare,
    drain: SndPcmDrain,
    drop: SndPcmDrop,
    close: SndPcmClose,
    recover: SndPcmRecover,
    state: SndPcmState,
    strerror: SndStrerror,
    _handle: P,
}

impl Alsa {
    fn load() -> R<Self> {
        let handle = open("libasound.so.2").ok_or("The ALSA library is not installed")?;
        let symbol = |name: &str| lookup(handle, name).ok_or_else(|| format!("ALSA is missing {name}"));
        // SAFETY: every entry point was found in the library that was opened,
        // and each is called with the arguments its interface takes.
        Ok(Self {
            open: unsafe { std::mem::transmute::<P, SndPcmOpen>(symbol("snd_pcm_open")?) },
            set_params: unsafe { std::mem::transmute::<P, SndPcmSetParams>(symbol("snd_pcm_set_params")?) },
            writei: unsafe { std::mem::transmute::<P, SndPcmWritei>(symbol("snd_pcm_writei")?) },
            prepare: unsafe { std::mem::transmute::<P, SndPcmPrepare>(symbol("snd_pcm_prepare")?) },
            drain: unsafe { std::mem::transmute::<P, SndPcmDrain>(symbol("snd_pcm_drain")?) },
            drop: unsafe { std::mem::transmute::<P, SndPcmDrop>(symbol("snd_pcm_drop")?) },
            close: unsafe { std::mem::transmute::<P, SndPcmClose>(symbol("snd_pcm_close")?) },
            recover: unsafe { std::mem::transmute::<P, SndPcmRecover>(symbol("snd_pcm_recover")?) },
            state: unsafe { std::mem::transmute::<P, SndPcmState>(symbol("snd_pcm_state")?) },
            strerror: unsafe { std::mem::transmute::<P, SndStrerror>(symbol("snd_strerror")?) },
            _handle: handle,
        })
    }

    fn message(&self, err: i32) -> String {
        // SAFETY: the library is open and err is a code the library returned.
        let pointer = unsafe { (self.strerror)(err) };
        if pointer.is_null() {
            return format!("ALSA error {err}");
        }
        // SAFETY: snd_strerror returns a NUL-terminated static string.
        let text = unsafe { std::ffi::CStr::from_ptr(pointer) }.to_string_lossy().into_owned();
        if text.is_empty() {
            format!("ALSA error {err}")
        } else {
            text
        }
    }
}

/// One real PCM output device the machine publishes.
#[derive(Clone, Debug)]
pub struct Device {
    /// The ALSA device name a stream is opened with, for example `plughw:1,0`.
    pub id: String,
    /// A human readable name built from the card's own label.
    pub name: String,
    /// Whether this is the machine's default output device.
    pub is_default: bool,
}

/// The card labels the kernel publishes, keyed by card number.
fn card_names() -> std::collections::BTreeMap<u32, String> {
    let mut names = std::collections::BTreeMap::new();
    let Ok(text) = std::fs::read_to_string("/proc/asound/cards") else {
        return names;
    };
    for line in text.lines() {
        // Lines look like " 0 [NVidia         ]: HDA-Intel - HDA NVidia".
        let Some(open) = line.find('[') else { continue };
        let Some(close) = line.find(']') else { continue };
        let Some(colon) = line.find(':') else { continue };
        let Ok(number) = line[..open].trim().parse::<u32>() else { continue };
        let short = line[open + 1..close].trim().to_string();
        let long = line[colon + 1..]
            .split(" - ")
            .last()
            .unwrap_or("")
            .trim()
            .to_string();
        let name = if long.is_empty() { short } else { long };
        names.insert(number, name);
    }
    names
}

/// Every PCM playback device node the kernel publishes, as `(card, device)`.
fn playback_nodes() -> Vec<(u32, u32)> {
    let Ok(entries) = std::fs::read_dir("/dev/snd") else {
        return Vec::new();
    };
    let mut nodes = Vec::new();
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        // Playback nodes are named pcmC<card>D<device>p.
        let Some(rest) = name.strip_prefix("pcmC") else { continue };
        if !rest.ends_with('p') {
            continue;
        }
        let rest = &rest[..rest.len() - 1];
        let Some(d_index) = rest.find('D') else { continue };
        let Ok(card) = rest[..d_index].parse::<u32>() else { continue };
        let Ok(device) = rest[d_index + 1..].parse::<u32>() else { continue };
        nodes.push((card, device));
    }
    nodes.sort();
    nodes
}

/// Enumerate the real PCM playback devices the machine publishes.
///
/// The default device is the ALSA `default` PCM, reported first so a caller
/// that wants "whatever the machine plays by default" has it by name. Every
/// hardware playback node the kernel publishes follows, named from its card.
pub fn enumerate() -> Vec<Device> {
    let names = card_names();
    let mut devices = Vec::new();
    devices.push(Device {
        id: "default".into(),
        name: "Default output device".into(),
        is_default: true,
    });
    for (card, device) in playback_nodes() {
        let label = names
            .get(&card)
            .cloned()
            .unwrap_or_else(|| format!("Card {card}"));
        devices.push(Device {
            id: format!("plughw:{card},{device}"),
            name: format!("{label} (hw:{card},{device})"),
            is_default: false,
        });
    }
    devices
}

/// Compute the exact interleaved frame count for `sample_len` samples across
/// `channels` channels, refusing partial trailing frames so `snd_pcm_writei`
/// can never read past the slice bounds.
pub fn frame_count_for_channels(sample_len: usize, channels: u32) -> R<usize> {
    let channels = channels as usize;
    if channels == 0 {
        return Err("The monitoring stream channel count must be at least 1".into());
    }
    if sample_len % channels != 0 {
        return Err(format!(
            "Interleaved sample count {sample_len} is not a multiple of channel count {channels}"
        ));
    }
    Ok(sample_len / channels)
}

/// A live PCM output stream on one real device.
pub struct PcmStream {
    alsa: Alsa,
    handle: P,
    frames_written: u64,
    underruns: u64,
    sample_rate: u32,
    channels: u32,
    closed: bool,
}

// SAFETY: the handle is an ALSA device resource, not thread-affine state, and
// ownership of the whole stream transfers with it; the engine only touches it
// while its exclusive owner holds it, so a move never aliases a write.
unsafe impl Send for PcmStream {}

impl PcmStream {
    /// Open `device` (an ALSA name such as `default` or `plughw:1,0`) for
    /// playback at `rate` Hz over `channels` channels with the given buffer
    /// latency in milliseconds. The plug-in layer negotiates the sample rate
    /// and channel count to the hardware and resamples as needed.
    pub fn open(device: &str, rate: u32, channels: u32, latency_ms: u32) -> R<Self> {
        if rate == 0 || channels == 0 {
            return Err("The monitoring stream needs a sample rate and a channel count".into());
        }
        let alsa = Alsa::load()?;
        let name =
            CString::new(device).map_err(|_| format!("The device name {device:?} is not valid"))?;
        let mut handle: P = std::ptr::null_mut();
        // SAFETY: name is NUL-terminated, the stream constant is valid, and
        // blocking mode (0) is what a monitoring stream wants.
        let err = unsafe { (alsa.open)(&mut handle, name.as_ptr(), STREAM_PLAYBACK, 0) };
        if err < 0 {
            return Err(format!("Opening {device}: {}", alsa.message(err)));
        }
        let latency_us = latency_ms.max(1).saturating_mul(1_000);
        // SAFETY: the handle is open, the format and access constants are the
        // library's, and the rate, channel count and latency are the caller's.
        let err = unsafe {
            (alsa.set_params)(
                handle,
                FORMAT_S16_LE,
                ACCESS_RW_INTERLEAVED,
                channels,
                rate,
                SOFT_RESAMPLE_ALLOW,
                latency_us,
            )
        };
        if err < 0 {
            // SAFETY: the handle is open and about to be closed.
            unsafe { (alsa.close)(handle) };
            return Err(format!("Configuring {device}: {}", alsa.message(err)));
        }
        // SAFETY: the stream is configured and ready to run.
        let err = unsafe { (alsa.prepare)(handle) };
        if err < 0 {
            // SAFETY: the handle is open and about to be closed.
            unsafe { (alsa.close)(handle) };
            return Err(format!("Preparing {device}: {}", alsa.message(err)));
        }
        Ok(Self {
            alsa,
            handle,
            frames_written: 0,
            underruns: 0,
            sample_rate: rate,
            channels,
            closed: false,
        })
    }

    /// The sample rate the stream was opened at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The channel count the stream was opened with.
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// The number of times the stream recovered from an underrun or suspend.
    pub fn underruns(&self) -> u64 {
        self.underruns
    }

    /// Write interleaved signed sixteen bit samples across `self.channels`
    /// channels and report the total frames accepted, looping over partial
    /// writes and recovering from underruns cleanly.
    pub fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64> {
        if self.closed {
            return Err("The monitoring stream is closed".into());
        }
        let channels = self.channels as usize;
        let total_frames = frame_count_for_channels(samples.len(), self.channels)?;
        if total_frames == 0 {
            return Ok(0);
        }
        let mut written_frames = 0usize;
        let mut consecutive_recoveries = 0u32;
        while written_frames < total_frames {
            let remaining_frames = total_frames - written_frames;
            let slice = &samples[written_frames * channels..];
            debug_assert!(slice.len() >= remaining_frames * channels);
            let written = self.write_once(slice, remaining_frames as u64);
            if written < 0 {
                let err = written as i32;
                if err == -EPIPE || err == -ESTRPIPE {
                    self.underruns += 1;
                }
                consecutive_recoveries += 1;
                if consecutive_recoveries > MAX_RECOVER_RETRIES {
                    return Err(format!(
                        "Writing the monitoring stream: {}",
                        self.alsa.message(err)
                    ));
                }
                // SAFETY: the handle is open; snd_pcm_recover prepares or
                // resumes the stream in place for EPIPE/EINTR/ESTRPIPE.
                let recovered = unsafe { (self.alsa.recover)(self.handle, err, 1) };
                if recovered < 0 {
                    return Err(format!(
                        "Writing the monitoring stream: {}",
                        self.alsa.message(recovered)
                    ));
                }
                continue;
            }
            if written == 0 {
                consecutive_recoveries += 1;
                if consecutive_recoveries > MAX_RECOVER_RETRIES {
                    return Err(
                        "Writing the monitoring stream: ALSA accepted zero frames repeatedly"
                            .into(),
                    );
                }
                continue;
            }
            consecutive_recoveries = 0;
            let accepted = (written as usize).min(remaining_frames);
            written_frames += accepted;
            self.frames_written += accepted as u64;
        }
        Ok(written_frames as u64)
    }

    fn write_once(&self, samples: &[i16], frames: u64) -> i64 {
        debug_assert!(samples.len() >= (frames as usize) * (self.channels as usize));
        // SAFETY: the handle is open, `samples` holds at least `frames * self.channels`
        // interleaved signed 16-bit samples matching the configured channel count,
        // and ALSA reads at most `frames` frames.
        unsafe { (self.alsa.writei)(self.handle, samples.as_ptr() as *const c_void, frames) }
    }

    /// Wait until every queued frame has been played.
    pub fn drain(&mut self) -> R<()> {
        if self.closed {
            return Ok(());
        }
        // SAFETY: the handle is open.
        let err = unsafe { (self.alsa.drain)(self.handle) };
        if err < 0 && err != -EPIPE {
            return Err(format!(
                "Draining the monitoring stream: {}",
                self.alsa.message(err)
            ));
        }
        Ok(())
    }

    /// Whether the stream carries floating-point samples. This backend always
    /// carries signed sixteen bit integer samples, so it is always false; the
    /// method exists so both platform backends expose one API surface.
    pub fn is_float(&self) -> bool {
        false
    }

    /// Stop playback without waiting for the queued frames to finish, leaving
    /// the stream ready to be written to again. This is the monitoring stop
    /// the shared engine calls; it mirrors the Windows client's stop.
    pub fn stop(&mut self) -> R<()> {
        if self.closed {
            return Ok(());
        }
        // SAFETY: the handle is open; drop discards the pending frames.
        let err = unsafe { (self.alsa.drop)(self.handle) };
        if err < 0 && err != -EPIPE {
            return Err(format!(
                "Stopping the monitoring stream: {}",
                self.alsa.message(err)
            ));
        }
        Ok(())
    }

    /// The state the PCM reports, as a plain word.
    pub fn state(&self) -> &'static str {
        if self.closed {
            return "closed";
        }
        // SAFETY: the handle is open.
        let value = unsafe { (self.alsa.state)(self.handle) };
        STATE_NAMES.get(value as usize).copied().unwrap_or("unknown")
    }

    /// The number of frames this stream has played since it was opened.
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }
}

/// The underrun errno the ALSA library reports, recovered in place.
const EPIPE: i32 = 32;
/// The stream-suspended errno ALSA reports, recovered in place.
const ESTRPIPE: i32 = 86;

impl Drop for PcmStream {
    fn drop(&mut self) {
        if !self.closed {
            self.closed = true;
            // SAFETY: the handle came from snd_pcm_open and is closed once.
            unsafe { (self.alsa.close)(self.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::frame_count_for_channels;

    #[test]
    fn frame_count_accounts_for_mono_stereo_and_multichannel() {
        assert_eq!(frame_count_for_channels(4800, 1).unwrap(), 4800);
        assert_eq!(frame_count_for_channels(9600, 2).unwrap(), 4800);
        assert_eq!(frame_count_for_channels(19200, 4).unwrap(), 4800);
        assert_eq!(frame_count_for_channels(28800, 6).unwrap(), 4800);
        assert_eq!(frame_count_for_channels(38400, 8).unwrap(), 4800);
        assert_eq!(frame_count_for_channels(0, 6).unwrap(), 0);
        assert!(frame_count_for_channels(5, 2).is_err());
        assert!(frame_count_for_channels(10, 6).is_err());
        assert!(frame_count_for_channels(8, 0).is_err());
    }
}
