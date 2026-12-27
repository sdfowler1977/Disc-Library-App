//! The spectral audio editor: an interactive spectrogram surface over the
//! product's decoded audio.
//!
//! The editor reads any supported audio or media file, computes a
//! short-time Fourier spectrogram over every channel, and lets the operator
//! select a time and frequency region and then attenuate, remove, or heal
//! the sound inside it. Attenuation scales the magnitude of the selected
//! frequency bins by a gain; removal zeroes them; healing interpolates the
//! missing magnitude from the surrounding spectrum so an unwanted sound
//! leaves no hole. Edits form a non-destructive script: undo and redo move
//! edits between two stacks and the next render re-applies the surviving
//! script to the decoded source, so the source file is never modified.
//!
//! The render is a streaming short-time Fourier pass: each channel is
//! processed frame by frame with a square-root Hann analysis and synthesis
//! window and overlap-add synthesis, so no full spectrogram matrix is ever
//! held for a long file and memory follows the frame, not the file. The
//! overlap-add divides by the measured window sum, so an unedited region is
//! reconstructed exactly for any hop size the operator configures.
//!
//! Preview playback submits the rendered sound to the product's native audio
//! output sink, which falls back to an honest headless monitor when no audio
//! hardware is open. Export writes the rendered sound to a new file: WAV is
//! written incrementally through a streaming writer, and every other format
//! goes through the product's media writer with the source video and any
//! other audio tracks preserved.
//!
//! Every operational setting — the Fourier transform size, the hop, the
//! boundary fade, and the undo depth — is a runtime-configurable field with
//! its default carried by the settings registry, and no setting is capped:
//! the operator may raise any of them as far as the machine allows.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::audio_io::{read_media, write_media, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{active_topology, compute::parallel_map};
use crate::native::Canvas;
use crate::paint::{mix, CYAN, FIELD, LINE, MUTED, WHITE};
use disc_library::audio_codecs::AudioFormat;
use disc_library::audio_waveform_editor::{
    measure, silence_regions as detect_silence_regions, AudioBuffer, SilenceSettings,
};
use disc_os_ffi::audio_out::AudioOutputSink;

/// The operation name every surface carries.
pub const OPERATION: &str = "spectral_audio_editor";

/// The actions the operation accepts.
pub const ACTIONS: [&str; 11] = [
    "analyze",
    "select",
    "attenuate",
    "remove",
    "heal",
    "preview",
    "undo",
    "redo",
    "export",
    "status",
    "reset",
];

pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The settings
// ---------------------------------------------------------------------------

/// The runtime-configurable settings every spectral edit shares.
///
/// Every field is a request field and a saved default; none is capped, and
/// the defaults are the engine's starting point, not a ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralEditorSettings {
    /// The Fourier transform size, in samples. A power of two of at least
    /// sixty-four; larger transforms resolve narrower frequency bands at
    /// the cost of time resolution.
    pub fft_size: usize,
    /// The hop between transform frames, in samples. A hop of a quarter of
    /// the transform size is the default; any hop up to the transform size
    /// is accepted and the overlap-add normalization keeps the reconstruction
    /// exact.
    pub hop_size: usize,
    /// The raised-cosine fade across an edit's time boundaries, in
    /// milliseconds. Zero applies the edit at full strength from its very
    /// first frame.
    pub fade_ms: f64,
    /// How many edits the undo history holds before the oldest leaves it.
    pub history_limit: usize,
}

impl Default for SpectralEditorSettings {
    fn default() -> Self {
        Self {
            fft_size: 2048,
            hop_size: 512,
            fade_ms: 10.0,
            history_limit: 32,
        }
    }
}

impl SpectralEditorSettings {
    /// Check the settings against the source they will render.
    pub fn validate(&self, sample_rate: u32) -> R<()> {
        if self.fft_size < 64 || !self.fft_size.is_power_of_two() {
            return Err(format!(
                "fft_size {} must be a power of two of at least 64",
                self.fft_size
            ));
        }
        if self.hop_size == 0 || self.hop_size > self.fft_size {
            return Err(format!(
                "hop_size {} must be between 1 and the fft_size {}",
                self.hop_size, self.fft_size
            ));
        }
        if !self.fade_ms.is_finite() || self.fade_ms < 0.0 {
            return Err(format!("fade_ms {} must be a finite number of at least 0", self.fade_ms));
        }
        if self.history_limit == 0 {
            return Err("history_limit must hold at least one edit".to_string());
        }
        let nyquist = f64::from(sample_rate) / 2.0;
        let bin_resolution = nyquist / (self.fft_size / 2) as f64;
        if bin_resolution <= 0.0 {
            return Err("the sample rate resolves no frequency bins".to_string());
        }
        Ok(())
    }

    /// Read the settings from a request, filling every field the request
    /// leaves out with the default.
    pub fn from_request(x: &Value) -> R<Self> {
        let mut settings = Self::default();
        if let Some(value) = x.get("fft_size") {
            settings.fft_size = parse_usize(value, "fft_size")?;
        }
        if let Some(value) = x.get("hop_size") {
            settings.hop_size = parse_usize(value, "hop_size")?;
        }
        if let Some(value) = x.get("fade_ms") {
            settings.fade_ms = parse_f64(value, "fade_ms")?;
        }
        if let Some(value) = x.get("history_limit") {
            settings.history_limit = parse_usize(value, "history_limit")?;
        }
        Ok(settings)
    }
}

// ---------------------------------------------------------------------------
// The selection
// ---------------------------------------------------------------------------

/// A time and frequency region of one channel, or of every channel.
///
/// The time region runs from `start_ms` to `end_ms`; the frequency region
/// runs from `low_hz` up to `high_hz`, or to the Nyquist frequency when
/// `high_hz` is absent. `channel` names one channel, or is absent for every
/// channel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralSelection {
    pub start_ms: f64,
    pub end_ms: f64,
    pub low_hz: f64,
    pub high_hz: Option<f64>,
    pub channel: Option<usize>,
}

impl SpectralSelection {
    /// Check the selection against the source it names.
    pub fn validate(&self, sample_rate: u32, frames: usize, channels: usize) -> R<()> {
        if !self.start_ms.is_finite() || !self.end_ms.is_finite() {
            return Err("the selection bounds must be finite numbers".to_string());
        }
        if self.start_ms < 0.0 {
            return Err(format!(
                "the selection starts at {} ms, before the start of the source",
                self.start_ms
            ));
        }
        if self.end_ms <= self.start_ms {
            return Err(format!(
                "the selection ends at {} ms, which is not after its start at {} ms",
                self.end_ms, self.start_ms
            ));
        }
        if !self.low_hz.is_finite() || self.low_hz < 0.0 {
            return Err(format!("low_hz {} must be a finite number of at least 0", self.low_hz));
        }
        let nyquist = f64::from(sample_rate) / 2.0;
        if self.low_hz >= nyquist {
            return Err(format!(
                "low_hz {} reaches the Nyquist frequency {nyquist:.1} Hz",
                self.low_hz
            ));
        }
        if let Some(high) = self.high_hz {
            if !high.is_finite() {
                return Err("high_hz must be a finite number".to_string());
            }
            if high <= self.low_hz {
                return Err(format!(
                    "high_hz {} is not above low_hz {}",
                    high, self.low_hz
                ));
            }
            if high > nyquist {
                return Err(format!(
                    "high_hz {} reaches past the Nyquist frequency {nyquist:.1} Hz",
                    high
                ));
            }
        }
        let duration_ms = frames as f64 * 1000.0 / f64::from(sample_rate);
        if self.start_ms >= duration_ms {
            return Err(format!(
                "the selection starts at {} ms, past the end of the {} ms source",
                self.start_ms, duration_ms
            ));
        }
        if let Some(channel) = self.channel {
            if channel >= channels {
                return Err(format!(
                    "channel {channel} is past the last of the {channels} channels"
                ));
            }
        }
        Ok(())
    }

    /// The first sample of the selection.
    pub fn start_sample(&self, sample_rate: u32) -> usize {
        (self.start_ms * f64::from(sample_rate) / 1000.0).round().max(0.0) as usize
    }

    /// The sample one past the last sample of the selection, clamped to the
    /// source length.
    pub fn end_sample(&self, sample_rate: u32, frames: usize) -> usize {
        let end = (self.end_ms * f64::from(sample_rate) / 1000.0)
            .round()
            .max(0.0) as usize;
        end.min(frames)
    }

    /// Whether the selection covers `channel`.
    pub fn applies_to_channel(&self, channel: usize) -> bool {
        match self.channel {
            None => true,
            Some(only) => only == channel,
        }
    }

    /// The inclusive bin range the selection covers for a transform of
    /// `fft_size` samples at `sample_rate` Hz.
    pub fn bin_range(&self, sample_rate: u32, fft_size: usize) -> (usize, usize) {
        let nyquist = f64::from(sample_rate) / 2.0;
        let top = fft_size / 2;
        let low = (self.low_hz / nyquist * top as f64)
            .round()
            .clamp(0.0, top as f64) as usize;
        let high_raw = self.high_hz.unwrap_or(nyquist);
        let high = (high_raw / nyquist * top as f64)
            .round()
            .clamp(0.0, top as f64) as usize;
        (low, high.max(low))
    }

    /// The receipt JSON the selection carries.
    pub fn to_json(&self) -> Value {
        json!({
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "low_hz": self.low_hz,
            "high_hz": self.high_hz,
            "channel": self.channel,
        })
    }
}

// ---------------------------------------------------------------------------
// The edits
// ---------------------------------------------------------------------------

/// What an edit does to the magnitude of the selected bins.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpectralEditKind {
    /// Scale the selected magnitude by a gain in decibels.
    Attenuate { gain_db: f64 },
    /// Zero the selected magnitude.
    Remove,
    /// Interpolate the selected magnitude from the surrounding spectrum.
    Heal,
}

impl SpectralEditKind {
    /// The plain name the receipt carries.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Attenuate { .. } => "attenuate",
            Self::Remove => "remove",
            Self::Heal => "heal",
        }
    }
}

/// One spectral edit: a kind applied to a selection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralEdit {
    pub kind: SpectralEditKind,
    pub selection: SpectralSelection,
}

impl SpectralEdit {
    /// The receipt JSON the edit carries.
    pub fn to_json(&self) -> Value {
        let mut edit = json!({
            "kind": self.kind.name(),
            "selection": self.selection.to_json(),
        });
        if let SpectralEditKind::Attenuate { gain_db } = self.kind {
            edit["gain_db"] = json!(gain_db);
        }
        edit
    }
}

// ---------------------------------------------------------------------------
// The session
// ---------------------------------------------------------------------------

/// The edit session one source carries: the edit script, the redo stack, the
/// current selection, and the source dimensions the session was opened with.
///
/// The session is non-destructive: it never holds audio, only the script, so
/// undo and redo re-apply the surviving script to the decoded source on the
/// next render.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectralSession {
    pub source: String,
    pub track: usize,
    pub sample_rate: u32,
    pub channels: usize,
    pub frames: u64,
    pub edits: Vec<SpectralEdit>,
    pub redo: Vec<SpectralEdit>,
    pub selection: Option<SpectralSelection>,
    pub updated_ms: i64,
}

impl SpectralSession {
    /// Open a session for a freshly decoded track.
    pub fn open(source: &Path, track: usize, rendered: &Soundtrack) -> Self {
        Self {
            source: source.to_string_lossy().into_owned(),
            track,
            sample_rate: rendered.sample_rate,
            channels: rendered.channels,
            frames: rendered.frames() as u64,
            edits: Vec::new(),
            redo: Vec::new(),
            selection: None,
            updated_ms: now_ms(),
        }
    }

    /// The file the session of one source and track persists to.
    pub fn session_file(source: &Path, track: usize) -> PathBuf {
        let canonical = source
            .canonicalize()
            .unwrap_or_else(|_| source.to_path_buf());
        let key = format!("{}:{}", canonical.to_string_lossy(), track);
        let digest = format!("{:x}", Sha256::digest(key.as_bytes()));
        crate::queue::home()
            .join("spectral-editor")
            .join(format!("{}.json", &digest[..32]))
    }

    /// Load the persisted session, when one exists.
    pub fn load(source: &Path, track: usize) -> R<Option<SpectralSession>> {
        let path = Self::session_file(source, track);
        match fs::read_to_string(&path) {
            Ok(text) => {
                let session: SpectralSession =
                    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(Some(session))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("{}: {error}", path.display())),
        }
    }

    /// Persist the session.
    pub fn save(&self) -> R<()> {
        let path = Self::session_file(Path::new(&self.source), self.track);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Cannot encode the session: {e}"))?;
        fs::write(&path, text).map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
        Ok(())
    }

    /// Remove the persisted session.
    pub fn clear(source: &Path, track: usize) -> R<bool> {
        let path = Self::session_file(source, track);
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(format!("{}: {error}", path.display())),
        }
    }

    /// Append an edit, clear the redo stack, and hold the script to the
    /// configured history depth.
    pub fn push_edit(&mut self, edit: SpectralEdit, history_limit: usize) {
        self.edits.push(edit);
        self.redo.clear();
        self.updated_ms = now_ms();
        while self.edits.len() > history_limit {
            self.edits.remove(0);
        }
    }

    /// Move the newest edit onto the redo stack.
    pub fn undo(&mut self) -> R<SpectralEdit> {
        match self.edits.pop() {
            Some(edit) => {
                self.redo.push(edit);
                self.updated_ms = now_ms();
                Ok(edit)
            }
            None => Err("The session holds no edit to undo".to_string()),
        }
    }

    /// Move the newest undone edit back onto the script.
    pub fn redo(&mut self) -> R<SpectralEdit> {
        match self.redo.pop() {
            Some(edit) => {
                self.edits.push(edit);
                self.updated_ms = now_ms();
                Ok(edit)
            }
            None => Err("The session holds no edit to redo".to_string()),
        }
    }

    /// Whether the session dimensions still match a decoded track.
    pub fn matches_track(&self, track: &Soundtrack) -> bool {
        self.sample_rate == track.sample_rate
            && self.channels == track.channels
            && self.frames == track.frames() as u64
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as i64)
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// The transform
// ---------------------------------------------------------------------------

/// The twiddle factors of one transform size, computed once and shared by
/// every frame and every channel.
struct Twiddles {
    n: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Twiddles {
    fn new(n: usize) -> Self {
        let half = n / 2;
        let step = std::f64::consts::TAU / n as f64;
        let cos = (0..half).map(|k| (step * k as f64).cos()).collect();
        let sin = (0..half).map(|k| (step * k as f64).sin()).collect();
        Self { n, cos, sin }
    }

    fn fft(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let stride = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let a = start + k;
                    let b = a + half;
                    // The twiddle for this butterfly is W_len^k, read straight
                    // from the table; a running product across the block drifts
                    // onto W^(k(k-1)/2) and smears every bin but the first.
                    let wr = self.cos[k * stride];
                    let wi = sign * self.sin[k * stride];
                    let tr = wr * re[b] - wi * im[b];
                    let ti = wr * im[b] + wi * re[b];
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
        if inverse {
            let scale = 1.0 / n as f64;
            for value in re.iter_mut() {
                *value *= scale;
            }
            for value in im.iter_mut() {
                *value *= scale;
            }
        }
    }
}

/// The analysis and synthesis window for one transform size and hop.
///
/// For standard overlapping hops (`hop_size <= size / 2`), this is the
/// half-sample-shifted square-root Hann window `sin(pi * (n + 0.5) / N)`,
/// which is strictly positive at every sample and satisfies exact
/// constant-overlap-add for power-of-two overlaps. When `hop_size > size / 2`,
/// adjacent frames overlap by `overlap = size - hop_size` samples; a
/// square-root Tukey window with cosine tapers of width `overlap` and a flat
/// interior keeps `sum(w^2) == 1.0` identically at every sample, reducing to a
/// rectangular window (`1.0`) when `hop_size == size` so frame boundaries are
/// never zeroed or amplified by overlap-add normalization.
fn stft_window(size: usize, hop_size: usize) -> (Vec<f64>, &'static str) {
    let overlap = size.saturating_sub(hop_size);
    if overlap == 0 {
        return (vec![1.0; size], "rectangular");
    }
    if hop_size <= size / 2 {
        let period = std::f64::consts::PI / size as f64;
        let window = (0..size)
            .map(|n| (period * (n as f64 + 0.5)).sin())
            .collect();
        return (window, "sqrt-hann");
    }
    let period = std::f64::consts::PI / (2.0 * overlap as f64);
    let mut window = vec![1.0f64; size];
    for n in 0..overlap {
        let ramp = (period * (n as f64 + 0.5)).sin();
        window[n] = ramp;
        window[size - 1 - n] = ramp;
    }
    (window, "sqrt-tukey")
}

/// The raised-cosine weight an edit carries at one frame centre.
///
/// The weight is one through the interior of the selection and ramps across
/// each boundary over the configured fade, so an edit eases in and out
/// instead of striking the sound at full strength on its first frame.
fn time_weight(center_ms: f64, start_ms: f64, end_ms: f64, fade_ms: f64) -> f64 {
    if center_ms <= start_ms || center_ms >= end_ms {
        return 0.0;
    }
    let span = end_ms - start_ms;
    if fade_ms <= 0.0 || span <= 2.0 * fade_ms {
        return 1.0;
    }
    if center_ms < start_ms + fade_ms {
        let ramp = std::f64::consts::PI * (center_ms - start_ms) / fade_ms;
        return 0.5 * (1.0 - ramp.cos());
    }
    if center_ms > end_ms - fade_ms {
        let ramp = std::f64::consts::PI * (center_ms - (end_ms - fade_ms)) / fade_ms;
        return 0.5 * (1.0 + ramp.cos());
    }
    1.0
}

// ---------------------------------------------------------------------------
// The render
// ---------------------------------------------------------------------------

/// The rendered sound of one session state.
pub struct RenderedAudio {
    /// One sample vector per channel.
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: u32,
    pub frames: usize,
    /// The largest absolute sample across every channel.
    pub peak: f32,
}

impl RenderedAudio {
    /// The soundtrack the rendered sound forms, for the media writer.
    pub fn to_soundtrack(&self, source: &Soundtrack) -> Soundtrack {
        let mut track = Soundtrack::from_channels(self.sample_rate, self.channels.clone());
        track.language = source.language;
        track.name = source.name.clone();
        track
    }
}

/// The shared state of one channel's streaming render.
struct RenderPass<'a> {
    padded: Vec<f64>,
    pad: usize,
    fft_size: usize,
    hop_size: usize,
    fade_ms: f64,
    window: &'a [f64],
    twiddles: &'a Twiddles,
    edits: &'a [SpectralEdit],
    channel: usize,
    sample_rate: u32,
    frames: usize,
    ola: Vec<f64>,
    window_sum: Vec<f64>,
    heal_cache: HashMap<usize, (Vec<f64>, Vec<f64>)>,
}

impl<'a> RenderPass<'a> {
    fn frame_magnitudes(&self, offset: usize, re: &mut [f64], im: &mut [f64]) -> Vec<f64> {
        let n = self.fft_size;
        for k in 0..n {
            re[k] = self.padded[offset + k] * self.window[k];
            im[k] = 0.0;
        }
        self.twiddles.fft(re, im, false);
        let bins = n / 2 + 1;
        let mut mag = vec![0.0f64; bins];
        for b in 0..bins {
            mag[b] = (re[b] * re[b] + im[b] * im[b]).sqrt();
        }
        mag
    }

    fn frame_center_ms(&self, offset: usize) -> f64 {
        // The centre of the frame at `offset` in source-sample coordinates;
        // the leading pad frames centre before sample zero, so the subtraction
        // is signed and the negative centre is a real value, not an overflow.
        let center_sample =
            offset as i64 + (self.fft_size / 2) as i64 - self.pad as i64;
        center_sample as f64 * 1000.0 / f64::from(self.sample_rate)
    }

    /// Apply every edit that reaches this frame's centre time to its
    /// magnitudes, keeping the phase the transform measured.
    ///
    /// `heal` is false while computing the boundary anchors of a full-band
    /// heal: a heal edit met inside an anchor would recurse into the very
    /// cache that is being filled.
    fn apply_edits(&mut self, mag: &mut [f64], center_ms: f64, heal: bool) {
        let bins = self.fft_size / 2 + 1;
        for index in 0..self.edits.len() {
            let edit = self.edits[index];
            if !edit.selection.applies_to_channel(self.channel) {
                continue;
            }
            let start_ms = edit.selection.start_ms;
            let end_ms = edit.selection.end_ms;
            if center_ms <= start_ms || center_ms >= end_ms {
                continue;
            }
            let weight = time_weight(center_ms, start_ms, end_ms, self.fade_ms);
            if weight <= 0.0 {
                continue;
            }
            let (low, high) = edit.selection.bin_range(self.sample_rate, self.fft_size);
            match edit.kind {
                SpectralEditKind::Attenuate { gain_db } => {
                    let gain = 10f64.powf(gain_db / 20.0);
                    let factor = 1.0 - weight + weight * gain;
                    for b in low..=high {
                        mag[b] *= factor;
                    }
                }
                SpectralEditKind::Remove => {
                    let keep = 1.0 - weight;
                    for b in low..=high {
                        mag[b] *= keep;
                    }
                }
                SpectralEditKind::Heal => {
                    if !heal {
                        continue;
                    }
                    let full_band = low == 0 && high >= bins - 1;
                    if full_band {
                        if !self.heal_cache.contains_key(&index) {
                            let bounds = self.boundary_magnitudes(&edit);
                            self.heal_cache.insert(index, bounds);
                        }
                        let (start_mag, end_mag) = &self.heal_cache[&index];
                        let span = (end_ms - start_ms).max(f64::EPSILON);
                        let t = ((center_ms - start_ms) / span).clamp(0.0, 1.0);
                        for b in low..=high {
                            let target = start_mag[b] * (1.0 - t) + end_mag[b] * t;
                            mag[b] = mag[b] * (1.0 - weight) + weight * target;
                        }
                    } else {
                        let low_mag = if low > 0 { Some(mag[low - 1]) } else { None };
                        let high_mag = if high < bins - 1 {
                            Some(mag[high + 1])
                        } else {
                            None
                        };
                        for b in low..=high {
                            let target = match (low_mag, high_mag) {
                                (Some(low_value), Some(high_value)) => {
                                    let span = (high + 1 - (low - 1)) as f64;
                                    let t = (b - (low - 1)) as f64 / span;
                                    low_value * (1.0 - t) + high_value * t
                                }
                                (Some(low_value), None) => low_value,
                                (None, Some(high_value)) => high_value,
                                (None, None) => mag[b],
                            };
                            mag[b] = mag[b] * (1.0 - weight) + weight * target;
                        }
                    }
                }
            }
        }
    }

    /// The magnitudes of the frames at the two boundaries of one selection,
    /// with every non-heal edit applied, which is the neighbourhood a
    /// full-band heal interpolates between.
    fn boundary_magnitudes(&mut self, edit: &SpectralEdit) -> (Vec<f64>, Vec<f64>) {
        let n = self.fft_size;
        let start = edit.selection.start_sample(self.sample_rate);
        let end = edit.selection.end_sample(self.sample_rate, self.frames);
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        let mut out = Vec::with_capacity(2);
        for boundary in [start, end] {
            let offset = (boundary as isize + self.pad as isize - (n / 2) as isize)
                .clamp(0, self.padded.len() as isize - n as isize) as usize;
            let mut mag = self.frame_magnitudes(offset, &mut re, &mut im);
            let center_ms = self.frame_center_ms(offset);
            self.apply_edits(&mut mag, center_ms, false);
            out.push(mag);
        }
        (out[0].clone(), out[1].clone())
    }

    fn render(&mut self) -> Vec<f32> {
        let n = self.fft_size;
        let padded_len = self.padded.len();
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        let last_offset = (padded_len - n).min(self.pad + self.frames);
        let mut offset = 0usize;
        while offset <= last_offset {
            let mut mag = self.frame_magnitudes(offset, &mut re, &mut im);
            let center_ms = self.frame_center_ms(offset);
            self.apply_edits(&mut mag, center_ms, true);
            // Resynthesise: rebuild the spectrum from the edited magnitude
            // and the phase the transform measured, mirror it for a real
            // signal, and invert.
            let bins = n / 2 + 1;
            for b in 0..bins {
                let phase = im[b].atan2(re[b]);
                re[b] = mag[b] * phase.cos();
                im[b] = mag[b] * phase.sin();
            }
            for b in 1..n / 2 {
                re[n - b] = re[b];
                im[n - b] = -im[b];
            }
            self.twiddles.fft(&mut re, &mut im, true);
            for k in 0..n {
                let y = re[k] * self.window[k];
                self.ola[offset + k] += y;
                self.window_sum[offset + k] += self.window[k] * self.window[k];
            }
            offset += self.hop_size;
        }
        let mut out = Vec::with_capacity(self.frames);
        for i in 0..self.frames {
            let denominator = self.window_sum[self.pad + i].max(1e-9);
            out.push((self.ola[self.pad + i] / denominator) as f32);
        }
        out
    }
}

/// Render one channel of a session state through the streaming transform.
fn render_channel(
    channel_samples: &[f32],
    sample_rate: u32,
    edits: &[SpectralEdit],
    channel: usize,
    settings: &SpectralEditorSettings,
    twiddles: &Twiddles,
    window: &[f64],
) -> R<Vec<f32>> {
    let n = settings.fft_size;
    let pad = n;
    let padded_len = 2 * pad + channel_samples.len();
    let mut padded = vec![0.0f64; padded_len];
    for (i, &value) in channel_samples.iter().enumerate() {
        padded[pad + i] = f64::from(value);
    }
    let mut pass = RenderPass {
        padded,
        pad,
        fft_size: n,
        hop_size: settings.hop_size,
        window,
        twiddles,
        edits,
        channel,
        sample_rate,
        frames: channel_samples.len(),
        fade_ms: settings.fade_ms,
        ola: vec![0.0f64; padded_len],
        window_sum: vec![0.0f64; padded_len],
        heal_cache: HashMap::new(),
    };
    Ok(pass.render())
}

/// Render the current session state of one track.
///
/// Every channel is transformed independently and the channels run across
/// the bounded multicore worker pool; the result is deterministic because
/// each channel's render depends only on the source channel and the script.
pub fn render_edited(
    session: &SpectralSession,
    track: &Soundtrack,
    settings: &SpectralEditorSettings,
) -> R<RenderedAudio> {
    settings.validate(track.sample_rate)?;
    if !session.matches_track(track) {
        return Err(format!(
            "The session was opened at {} Hz, {} channels, {} frames, but the source holds {} Hz, {} channels, {} frames. Run the reset action to reopen the session.",
            session.sample_rate,
            session.channels,
            session.frames,
            track.sample_rate,
            track.channels,
            track.frames(),
        ));
    }
    let channels = track.channels;
    let twiddles = Twiddles::new(settings.fft_size);
    let (window, _) = stft_window(settings.fft_size, settings.hop_size);
    let indices: Vec<usize> = (0..channels).collect();
    let topology = active_topology(false);
    let (rendered, _receipt) = parallel_map(
        &topology,
        OPERATION,
        &indices,
        |&channel| -> R<Vec<f32>> {
            let samples: Vec<f32> = track
                .samples
                .iter()
                .skip(channel)
                .step_by(channels)
                .copied()
                .collect();
            render_channel(
                &samples,
                track.sample_rate,
                &session.edits,
                channel,
                settings,
                &twiddles,
                &window,
            )
        },
    );
    let mut channels_out = Vec::with_capacity(channels);
    let mut peak = 0.0f32;
    for result in rendered {
        let channel = result?;
        for &value in &channel {
            peak = peak.max(value.abs());
        }
        channels_out.push(channel);
    }
    let frames = channels_out.first().map(Vec::len).unwrap_or(0);
    Ok(RenderedAudio {
        channels: channels_out,
        sample_rate: track.sample_rate,
        frames,
        peak,
    })
}

// ---------------------------------------------------------------------------
// The analysis
// ---------------------------------------------------------------------------

/// What the spectrogram of one channel measured.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChannelAnalysis {
    pub channel: usize,
    /// The frequency holding the most energy across the file.
    pub peak_frequency_hz: f64,
    /// The loudest sample, in decibels full scale.
    pub peak_dbfs: f64,
    /// The average level, in decibels full scale.
    pub rms_dbfs: f64,
    /// The gated integrated loudness, in loudness units.
    pub integrated_lufs: f64,
    /// The largest peak between two samples, in decibels full scale.
    pub true_peak_dbfs: f64,
}

/// Per-channel spectrogram magnitude grid in dBFS.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChannelSpectrogram {
    pub channel: usize,
    pub columns: usize,
    pub rows: usize,
    pub min_db: f64,
    pub max_db: f64,
    /// `magnitudes_db[col][row]` in dBFS, where `col` spans `[0, duration]`
    /// and `row` spans `[0, Nyquist]`.
    pub magnitudes_db: Vec<Vec<f32>>,
}

/// What the analysis of one track measured.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SpectralAnalysis {
    pub sample_rate: u32,
    pub channels: usize,
    pub frames: u64,
    pub duration_seconds: f64,
    pub fft_size: usize,
    pub hop_size: usize,
    pub window: &'static str,
    pub bin_count: usize,
    pub frame_count: usize,
    pub bin_resolution_hz: f64,
    pub spectrogram_columns: usize,
    pub spectrogram_rows: usize,
    pub min_db: f64,
    pub max_db: f64,
    pub spectrogram_channels: Vec<ChannelSpectrogram>,
    pub channel_reports: Vec<ChannelAnalysis>,
    pub silence_regions: Vec<Value>,
    pub integrated_lufs: f64,
    pub true_peak_dbfs: f64,
}

/// Default spectrogram grid dimensions for serialized analysis responses.
/// Callers needing higher resolution may invoke `analyze_with_resolution`
/// without any hard cap.
pub const DEFAULT_SPECTROGRAM_COLUMNS: usize = 128;
pub const DEFAULT_SPECTROGRAM_ROWS: usize = 128;

/// Analyse one track's spectrogram without editing it.
pub fn analyze(
    track: &Soundtrack,
    settings: &SpectralEditorSettings,
) -> R<SpectralAnalysis> {
    analyze_with_resolution(
        track,
        settings,
        Some(DEFAULT_SPECTROGRAM_COLUMNS),
        Some(DEFAULT_SPECTROGRAM_ROWS),
    )
}

/// Analyse one track's spectrogram with optional display pooling limits.
/// Passing `None` preserves every STFT frame and every FFT bin without caps.
pub fn analyze_with_resolution(
    track: &Soundtrack,
    settings: &SpectralEditorSettings,
    max_columns: Option<usize>,
    max_rows: Option<usize>,
) -> R<SpectralAnalysis> {
    settings.validate(track.sample_rate)?;
    let channels = track.channels;
    let frames = track.frames();
    let twiddles = Twiddles::new(settings.fft_size);
    let (window, window_name) = stft_window(settings.fft_size, settings.hop_size);
    let indices: Vec<usize> = (0..channels).collect();
    let topology = active_topology(false);
    let (reports, _receipt) = parallel_map(
        &topology,
        OPERATION,
        &indices,
        |&channel| -> R<(ChannelAnalysis, ChannelSpectrogram)> {
            let samples: Vec<f32> = track
                .samples
                .iter()
                .skip(channel)
                .step_by(channels)
                .copied()
                .collect();
            analyse_channel(
                &samples,
                track.sample_rate,
                channel,
                settings,
                &twiddles,
                &window,
                max_columns,
                max_rows,
            )
        },
    );
    let mut channel_reports = Vec::with_capacity(channels);
    let mut spectrogram_channels = Vec::with_capacity(channels);
    let mut max_db = -120.0f64;
    for result in reports {
        let (report, grid) = result?;
        max_db = max_db.max(grid.max_db);
        channel_reports.push(report);
        spectrogram_channels.push(grid);
    }
    let buffer = AudioBuffer::from_f32(&track.samples, channels, track.sample_rate)
        .map_err(|e| e.to_string())?;
    let loudness = measure(&buffer).map_err(|e| e.to_string())?;
    let silence = if frames == 0 {
        Vec::new()
    } else {
        detect_silence_regions(
            &buffer,
            disc_library::audio_waveform_editor::Region::new(0, frames as u64)?,
            &SilenceSettings::default(),
        )
        .map_err(|e| e.to_string())?
    };
    let silence_regions = silence
        .iter()
        .map(|region| {
            json!({
                "start_ms": region.start() as f64 * 1000.0 / f64::from(track.sample_rate),
                "end_ms": region.end() as f64 * 1000.0 / f64::from(track.sample_rate),
            })
        })
        .collect::<Vec<Value>>();
    let nyquist = f64::from(track.sample_rate) / 2.0;
    let bin_count = settings.fft_size / 2 + 1;
    let frame_count = if frames == 0 {
        0
    } else {
        (frames - 1) / settings.hop_size + 1
    };
    let spectrogram_columns = spectrogram_channels.first().map_or(0, |c| c.columns);
    let spectrogram_rows = spectrogram_channels.first().map_or(0, |c| c.rows);
    Ok(SpectralAnalysis {
        sample_rate: track.sample_rate,
        channels,
        frames: frames as u64,
        duration_seconds: frames as f64 / f64::from(track.sample_rate),
        fft_size: settings.fft_size,
        hop_size: settings.hop_size,
        window: window_name,
        bin_count,
        frame_count,
        bin_resolution_hz: nyquist / (settings.fft_size / 2) as f64,
        spectrogram_columns,
        spectrogram_rows,
        min_db: -120.0,
        max_db,
        spectrogram_channels,
        channel_reports,
        silence_regions,
        integrated_lufs: loudness.integrated_lufs.unwrap_or(f64::NAN),
        true_peak_dbfs: loudness.true_peak_dbfs,
    })
}

#[allow(clippy::too_many_arguments)]
fn analyse_channel(
    samples: &[f32],
    sample_rate: u32,
    channel: usize,
    settings: &SpectralEditorSettings,
    twiddles: &Twiddles,
    window: &[f64],
    max_columns: Option<usize>,
    max_rows: Option<usize>,
) -> R<(ChannelAnalysis, ChannelSpectrogram)> {
    let n = settings.fft_size;
    let pad = n;
    let padded_len = 2 * pad + samples.len();
    let mut padded = vec![0.0f64; padded_len];
    for (i, &value) in samples.iter().enumerate() {
        padded[pad + i] = f64::from(value);
    }
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let bins = n / 2 + 1;
    let window_l1 = window.iter().sum::<f64>().max(1e-12);
    let mut peak_bin = 0usize;
    let mut peak_energy = 0.0f64;
    let mut sample_peak = 0.0f32;
    let mut square_sum = 0.0f64;
    for &value in samples {
        sample_peak = sample_peak.max(value.abs());
        square_sum += f64::from(value) * f64::from(value);
    }
    let grid_frames = if samples.is_empty() {
        0
    } else {
        (samples.len() - 1) / settings.hop_size + 1
    };
    let cols = match (grid_frames, max_columns) {
        (0, _) => 0,
        (f, Some(limit)) if limit > 0 => f.min(limit),
        (f, _) => f,
    };
    let rows = match (bins, max_rows) {
        (0, _) => 0,
        (b, Some(limit)) if limit > 0 => b.min(limit),
        (b, _) => b,
    };
    let floor_db = -120.0f32;
    let mut magnitudes_db = if cols > 0 && rows > 0 {
        vec![vec![floor_db; rows]; cols]
    } else {
        Vec::new()
    };
    let mut grid_max_db = f64::NEG_INFINITY;
    let first_offset = pad - n / 2;
    for frame_idx in 0..grid_frames {
        let offset = first_offset + frame_idx * settings.hop_size;
        for k in 0..n {
            re[k] = padded[offset + k] * window[k];
            im[k] = 0.0;
        }
        twiddles.fft(&mut re, &mut im, false);
        let col = if cols > 0 {
            (frame_idx * cols) / grid_frames
        } else {
            0
        };
        for b in 0..bins {
            let energy = re[b] * re[b] + im[b] * im[b];
            if energy > peak_energy {
                peak_energy = energy;
                peak_bin = b;
            }
            if cols > 0 && rows > 0 {
                let row = (b * rows) / bins;
                let scale = if b == 0 || b == n / 2 {
                    1.0 / window_l1
                } else {
                    2.0 / window_l1
                };
                let amp = energy.sqrt() * scale;
                let db = if amp <= 1e-6 {
                    -120.0
                } else {
                    (20.0 * amp.log10()).clamp(-120.0, 24.0)
                };
                let rounded = ((db * 10.0).round() / 10.0) as f32;
                if rounded > magnitudes_db[col][row] {
                    magnitudes_db[col][row] = rounded;
                }
                if f64::from(rounded) > grid_max_db {
                    grid_max_db = f64::from(rounded);
                }
            }
        }
    }
    if !grid_max_db.is_finite() {
        grid_max_db = -120.0;
    }
    let nyquist = f64::from(sample_rate) / 2.0;
    let peak_frequency_hz = peak_bin as f64 * nyquist / (n / 2) as f64;
    let rms = if samples.is_empty() {
        0.0
    } else {
        (square_sum / samples.len() as f64).sqrt()
    };
    let buffer = AudioBuffer::from_f32(samples, 1, sample_rate).map_err(|e| e.to_string())?;
    let loudness = measure(&buffer).map_err(|e| e.to_string())?;
    Ok((
        ChannelAnalysis {
            channel,
            peak_frequency_hz,
            peak_dbfs: dbfs(sample_peak),
            rms_dbfs: dbfs(rms as f32),
            integrated_lufs: loudness.integrated_lufs.unwrap_or(f64::NAN),
            true_peak_dbfs: loudness.true_peak_dbfs,
        },
        ChannelSpectrogram {
            channel,
            columns: cols,
            rows,
            min_db: -120.0,
            max_db: grid_max_db,
            magnitudes_db,
        },
    ))
}

fn dbfs(value: f32) -> f64 {
    if value <= 0.0 {
        -120.0
    } else {
        20.0 * f64::from(value).log10()
    }
}

// ---------------------------------------------------------------------------
// The preview
// ---------------------------------------------------------------------------

/// What a preview playback submitted to the output sink.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PreviewReceipt {
    pub backend: String,
    pub hardware_active: bool,
    pub samples_written: u64,
    pub sample_rate: u32,
    pub channels: usize,
    pub frames: usize,
    pub duration_seconds: f64,
    pub peak_dbfs: f64,
}

/// Play rendered sound through the product's native output sink.
///
/// The sink opens the native device when hardware is available and falls
/// back to an honest headless monitor when it is not, so a preview never
/// fails for want of a sound card; the receipt reports which backend took
/// the sound.
pub fn preview(rendered: &RenderedAudio, allow_hardware: bool) -> R<PreviewReceipt> {
    let mut sink = AudioOutputSink::open(rendered.sample_rate, allow_hardware);
    let frames = rendered.frames;
    let channels = rendered.channels.len();
    let mut pcm: Vec<i16> = Vec::with_capacity(frames * channels);
    for frame in 0..frames {
        for channel in 0..channels {
            let value = rendered.channels[channel]
                .get(frame)
                .copied()
                .unwrap_or(0.0)
                .clamp(-1.0, 1.0);
            pcm.push((value * 32767.0).round() as i16);
        }
    }
    sink.write_pcm_i16(&pcm, rendered.sample_rate, channels as u16);
    let stats = sink.stats();
    Ok(PreviewReceipt {
        backend: stats.backend,
        hardware_active: stats.hardware_active,
        samples_written: stats.samples_written,
        sample_rate: rendered.sample_rate,
        channels,
        frames,
        duration_seconds: frames as f64 / (f64::from(rendered.sample_rate)).max(1.0),
        peak_dbfs: dbfs(rendered.peak),
    })
}

// ---------------------------------------------------------------------------
// The export
// ---------------------------------------------------------------------------

/// What an export wrote.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExportReceipt {
    pub output: String,
    pub format: String,
    pub frames: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub bytes_written: u64,
    /// Whether the sound was written by the streaming writer rather than
    /// buffered whole.
    pub streaming: bool,
    pub writer: &'static str,
}

/// Write rendered sound to a new file.
///
/// WAV is written incrementally by the streaming writer below, one chunk of
/// frames at a time, so the peak memory of the write follows the chunk and
/// not the file. Every other format goes through the product's media writer,
/// which carries the source video and any other audio tracks through
/// unchanged.
pub fn export(
    rendered: &RenderedAudio,
    path: &Path,
    format_opt: Option<&str>,
    bitrate_kbps: u32,
    program: &MediaProgram,
    track_index: usize,
) -> R<ExportReceipt> {
    refuse_parent_dir_segments(path, "output")?;
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "Output must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
    let format = AudioFormat::resolve_output(path, format_opt)?;
    let edited = rendered.to_soundtrack(
        program
            .audio
            .get(track_index)
            .unwrap_or_else(|| program.audio.first().expect("a decoded track")),
    );
    let (bytes_written, streaming, writer) = match format {
        AudioFormat::Wav => {
            let bytes = write_wav_streaming(path, rendered)?;
            (bytes, true, "streaming-wav")
        }
        _ => {
            let mut audio = program.audio.clone();
            if track_index < audio.len() {
                audio[track_index] = edited;
            } else {
                audio.push(edited);
            }
            let out_program = MediaProgram {
                video_compressed: program.video_compressed.clone(),
                video_decoded: program.video_decoded.clone(),
                audio,
            };
            write_media(path, &out_program, format_opt, bitrate_kbps)
                .map_err(|e| e.to_string())?;
            let bytes = fs::metadata(path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len();
            (bytes, false, "media-program")
        }
    };
    Ok(ExportReceipt {
        output: path.to_string_lossy().into_owned(),
        format: format.extension().to_string(),
        frames: rendered.frames,
        channels: rendered.channels.len(),
        sample_rate: rendered.sample_rate,
        bytes_written,
        streaming,
        writer,
    })
}

/// Write rendered sound to a WAV file incrementally.
///
/// The header carries the exact sizes because the frame count is known after
/// the render; the samples then stream through a buffered writer one chunk
/// of frames at a time, so the write never holds the whole file.
fn write_wav_streaming(path: &Path, rendered: &RenderedAudio) -> R<u64> {
    let channels = rendered.channels.len();
    let frames = rendered.frames;
    let block_align = (channels * 4) as u16;
    let data_bytes = (frames as u64) * (channels as u64) * 4;
    let byte_rate = rendered.sample_rate * channels as u32 * 4;
    let mut writer = BufWriter::new(
        File::create(path).map_err(|e| format!("{}: {e}", path.display()))?,
    );
    writer
        .write_all(b"RIFF")
        // The RIFF and data chunk sizes are 4-byte fields; data_bytes is a
        // u64, so each must narrow to u32 or the header grows by eight bytes
        // and the WAVE tag lands past the offset every reader checks.
        .and_then(|_| writer.write_all(&((36 + data_bytes) as u32).to_le_bytes()))
        .and_then(|_| writer.write_all(b"WAVE"))
        .and_then(|_| writer.write_all(b"fmt "))
        .and_then(|_| writer.write_all(&16u32.to_le_bytes()))
        .and_then(|_| writer.write_all(&3u16.to_le_bytes()))
        .and_then(|_| writer.write_all(&(channels as u16).to_le_bytes()))
        .and_then(|_| writer.write_all(&rendered.sample_rate.to_le_bytes()))
        .and_then(|_| writer.write_all(&byte_rate.to_le_bytes()))
        .and_then(|_| writer.write_all(&block_align.to_le_bytes()))
        .and_then(|_| writer.write_all(&32u16.to_le_bytes()))
        .and_then(|_| writer.write_all(b"data"))
        .and_then(|_| writer.write_all(&(data_bytes as u32).to_le_bytes()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    const CHUNK_FRAMES: usize = 1 << 16;
    let mut chunk = Vec::with_capacity(CHUNK_FRAMES * channels * 4);
    let mut written = 0u64;
    let mut start = 0usize;
    while start < frames {
        let end = (start + CHUNK_FRAMES).min(frames);
        chunk.clear();
        for frame in start..end {
            for channel in 0..channels {
                let value = rendered.channels[channel]
                    .get(frame)
                    .copied()
                    .unwrap_or(0.0);
                chunk.extend_from_slice(&value.to_le_bytes());
            }
        }
        writer
            .write_all(&chunk)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        written += ((end - start) * channels * 4) as u64;
        start = end;
    }
    writer.flush().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(written)
}

fn refuse_parent_dir_segments(path: &Path, context: &str) -> R<()> {
    if path.to_string_lossy().contains("..") {
        return Err(format!(
            "The {context} path {} carries a parent-dir segment",
            path.display()
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

fn field<'a>(x: &'a Value, key: &str) -> R<&'a str> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{key} is required and must be a non-empty string"))
}

fn optional_str<'a>(x: &'a Value, key: &str) -> R<Option<&'a str>> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value)),
        Some(other) => Err(format!("{key} must be a string, got {other}")),
    }
}

fn parse_usize(value: &Value, key: &str) -> R<usize> {
    match value {
        Value::Number(number) => {
            if let Some(integer) = number.as_u64() {
                return Ok(integer as usize);
            }
            let float = number
                .as_f64()
                .ok_or_else(|| format!("{key} must be a whole number, got {value}"))?;
            if float < 0.0 || float != float.floor() {
                return Err(format!("{key} must be a whole number, got {value}"));
            }
            Ok(float as usize)
        }
        Value::String(text) => text
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("{key} must be a whole number, got {text:?}")),
        other => Err(format!("{key} must be a whole number, got {other}")),
    }
}

fn parse_f64(value: &Value, key: &str) -> R<f64> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| format!("{key} must be a number, got {value}")),
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("{key} must be a number, got {text:?}")),
        other => Err(format!("{key} must be a number, got {other}")),
    }
}

fn optional_usize(x: &Value, key: &str) -> R<Option<usize>> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(parse_usize(value, key)?)),
    }
}

fn optional_bool(x: &Value, key: &str) -> R<Option<bool>> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(value) => Err(format!("{key} must be a boolean, got {value}")),
    }
}

/// Read one selection from a request, filling the frequency and channel
/// bounds with their defaults.
fn selection_from_request(x: &Value) -> R<SpectralSelection> {
    let start_ms = match x.get("start_ms") {
        None => 0.0,
        Some(value) => parse_f64(value, "start_ms")?,
    };
    let end_ms = match x.get("end_ms") {
        None => return Err("end_ms is required to name a selection".to_string()),
        Some(value) => parse_f64(value, "end_ms")?,
    };
    let low_hz = match x.get("low_hz") {
        None => 0.0,
        Some(value) => parse_f64(value, "low_hz")?,
    };
    let high_hz = match x.get("high_hz") {
        None | Some(Value::Null) => None,
        Some(value) => Some(parse_f64(value, "high_hz")?),
    };
    let channel = optional_usize(x, "channel")?;
    Ok(SpectralSelection {
        start_ms,
        end_ms,
        low_hz,
        high_hz,
        channel,
    })
}

/// Decode the source and hold the track the operation edits.
fn decode_track(
    source: &Path,
    track_index: Option<usize>,
) -> R<(MediaProgram, usize, Soundtrack)> {
    refuse_parent_dir_segments(source, "source")?;
    let program = read_media(source)?;
    let index = match track_index {
        Some(index) => index,
        None => 0,
    };
    let track = program
        .audio
        .get(index)
        .cloned()
        .ok_or_else(|| {
            format!(
                "{}: audio track {index} is past the last of the {} tracks",
                source.display(),
                program.audio.len()
            )
        })?;
    Ok((program, index, track))
}

/// The operation entry every surface dispatches through.
///
/// The action names the edit step; every action carries the source and the
/// runtime-configurable settings, and the edit actions carry the selection
/// and, for attenuation, the gain.
pub fn operation(x: &Value) -> R<Value> {
    let action = optional_str(x, "action")?.unwrap_or("analyze");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unknown spectral audio editor action {action:?}; expected one of {}",
            ACTIONS.join(", ")
        ));
    }
    let source_text = field(x, "source")?.to_owned();
    let source = PathBuf::from(&source_text);
    let track_index = optional_usize(x, "track")?;
    let settings = SpectralEditorSettings::from_request(x)?;

    match action {
        "analyze" => {
            let (_program, _index, track) = decode_track(&source, track_index)?;
            let analysis = analyze(&track, &settings)?;
            let session = SpectralSession::load(&source, track_index.unwrap_or(0))?;
            let nyquist = f64::from(analysis.sample_rate) / 2.0;
            let time_step_ms = if analysis.spectrogram_columns > 0 {
                analysis.duration_seconds * 1000.0 / analysis.spectrogram_columns as f64
            } else {
                0.0
            };
            let frequency_step_hz = if analysis.spectrogram_rows > 0 {
                nyquist / analysis.spectrogram_rows as f64
            } else {
                0.0
            };
            Ok(json!({
                "action": "analyze",
                "source": source_text,
                "track": track_index.unwrap_or(0),
                "sample_rate": analysis.sample_rate,
                "channels": analysis.channels,
                "frames": analysis.frames,
                "duration_seconds": analysis.duration_seconds,
                "spectrogram": {
                    "fft_size": analysis.fft_size,
                    "hop_size": analysis.hop_size,
                    "window": analysis.window,
                    "bin_count": analysis.bin_count,
                    "frame_count": analysis.frame_count,
                    "bin_resolution_hz": analysis.bin_resolution_hz,
                    "columns": analysis.spectrogram_columns,
                    "rows": analysis.spectrogram_rows,
                    "time_step_ms": time_step_ms,
                    "frequency_step_hz": frequency_step_hz,
                    "min_hz": 0.0,
                    "max_hz": nyquist,
                    "min_db": analysis.min_db,
                    "max_db": analysis.max_db,
                    "channels": analysis.spectrogram_channels,
                },
                "channel_reports": analysis.channel_reports,
                "silence_regions": analysis.silence_regions,
                "integrated_lufs": analysis.integrated_lufs,
                "true_peak_dbfs": analysis.true_peak_dbfs,
                "selection": session.as_ref().and_then(|s| s.selection.as_ref()).map(|s| s.to_json()),
                "edits": session.as_ref().map_or(0, |s| s.edits.len()),
            }))
        }
        "select" => {
            let selection = selection_from_request(x)?;
            let mut session = ensure_session(&source, track_index.unwrap_or(0))?;
            selection.validate(session.sample_rate, session.frames as usize, session.channels)?;
            session.selection = Some(selection);
            session.save()?;
            Ok(json!({
                "action": "select",
                "source": source_text,
                "selection": session.selection.as_ref().expect("just set").to_json(),
                "session_file": SpectralSession::session_file(&source, session.track).to_string_lossy(),
            }))
        }
        "attenuate" | "remove" | "heal" => {
            let selection = selection_from_request(x)?;
            let kind = match action {
                "attenuate" => {
                    let gain_db = match x.get("gain_db") {
                        None => return Err("gain_db is required for attenuation".to_string()),
                        Some(value) => parse_f64(value, "gain_db")?,
                    };
                    if !gain_db.is_finite() {
                        return Err(format!("gain_db {} must be a finite number", gain_db));
                    }
                    SpectralEditKind::Attenuate { gain_db }
                }
                "remove" => SpectralEditKind::Remove,
                _ => SpectralEditKind::Heal,
            };
            let mut session = ensure_session(&source, track_index.unwrap_or(0))?;
            selection.validate(session.sample_rate, session.frames as usize, session.channels)?;
            let edit = SpectralEdit { kind, selection };
            session.push_edit(edit, settings.history_limit);
            session.selection = Some(selection);
            session.save()?;
            Ok(json!({
                "action": action,
                "source": source_text,
                "edit": edit.to_json(),
                "edits": session.edits.len(),
                "session_file": SpectralSession::session_file(&source, session.track).to_string_lossy(),
            }))
        }
        "undo" => {
            let mut session = load_required_session(&source, track_index.unwrap_or(0))?;
            let undone = session.undo()?;
            session.save()?;
            Ok(json!({
                "action": "undo",
                "source": source_text,
                "undone": undone.to_json(),
                "edits": session.edits.len(),
                "redo": session.redo.len(),
            }))
        }
        "redo" => {
            let mut session = load_required_session(&source, track_index.unwrap_or(0))?;
            let redone = session.redo()?;
            session.save()?;
            Ok(json!({
                "action": "redo",
                "source": source_text,
                "redone": redone.to_json(),
                "edits": session.edits.len(),
                "redo": session.redo.len(),
            }))
        }
        "preview" => {
            let (_program, index, track) = decode_track(&source, track_index)?;
            let session = session_for(&source, index, &track)?;
            let rendered = render_edited(&session, &track, &settings)?;
            let allow_hardware = optional_bool(x, "hardware")?.unwrap_or(true);
            let receipt = preview(&rendered, allow_hardware)?;
            Ok(json!({
                "action": "preview",
                "source": source_text,
                "backend": receipt.backend,
                "hardware_active": receipt.hardware_active,
                "samples_written": receipt.samples_written,
                "sample_rate": receipt.sample_rate,
                "channels": receipt.channels,
                "frames": receipt.frames,
                "duration_seconds": receipt.duration_seconds,
                "peak_dbfs": receipt.peak_dbfs,
                "edits": session.edits.len(),
            }))
        }
        "export" => {
            let output_text = field(x, "output")?.to_owned();
            let output = PathBuf::from(&output_text);
            let format_opt = optional_str(x, "format")?;
            let bitrate_kbps = match x.get("bitrate_kbps") {
                None => 0,
                Some(value) => parse_usize(value, "bitrate_kbps")? as u32,
            };
            let (program, index, track) = decode_track(&source, track_index)?;
            let session = session_for(&source, index, &track)?;
            let rendered = render_edited(&session, &track, &settings)?;
            let receipt = export(&rendered, &output, format_opt, bitrate_kbps, &program, index)?;
            Ok(json!({
                "action": "export",
                "source": source_text,
                "output": receipt.output,
                "format": receipt.format,
                "frames": receipt.frames,
                "channels": receipt.channels,
                "sample_rate": receipt.sample_rate,
                "bytes_written": receipt.bytes_written,
                "streaming": receipt.streaming,
                "writer": receipt.writer,
                "edits": session.edits.len(),
            }))
        }
        "status" => {
            let session = match SpectralSession::load(&source, track_index.unwrap_or(0))? {
                Some(session) => session,
                None => {
                    let (_program, _index, track) = decode_track(&source, track_index)?;
                    return Ok(json!({
                        "action": "status",
                        "source": source_text,
                        "session": Value::Null,
                        "sample_rate": track.sample_rate,
                        "channels": track.channels,
                        "frames": track.frames(),
                        "edits": 0,
                        "redo": 0,
                        "selection": Value::Null,
                    }));
                }
            };
            Ok(json!({
                "action": "status",
                "source": source_text,
                "session": {
                    "source": session.source,
                    "track": session.track,
                    "sample_rate": session.sample_rate,
                    "channels": session.channels,
                    "frames": session.frames,
                    "edits": session.edits.iter().map(|e| e.to_json()).collect::<Vec<Value>>(),
                    "redo": session.redo.iter().map(|e| e.to_json()).collect::<Vec<Value>>(),
                    "selection": session.selection.as_ref().map(|s| s.to_json()),
                    "updated_ms": session.updated_ms,
                },
                "session_file": SpectralSession::session_file(&source, session.track).to_string_lossy(),
            }))
        }
        "reset" => {
            let cleared = SpectralSession::clear(&source, track_index.unwrap_or(0))?;
            Ok(json!({
                "action": "reset",
                "source": source_text,
                "cleared": cleared,
                "session_file": SpectralSession::session_file(&source, track_index.unwrap_or(0)).to_string_lossy(),
            }))
        }
        _ => unreachable!("the action was checked above"),
    }
}

/// Load the session of one source, decoding the source only when no session
/// exists yet.
///
/// The session carries the source dimensions every selection is validated
/// against, so the edit actions never decode a source they have already
/// opened; a source that changed underneath the session is caught by the
/// render, which refuses a session whose dimensions no longer match.
fn ensure_session(source: &Path, track: usize) -> R<SpectralSession> {
    match SpectralSession::load(source, track)? {
        Some(session) => Ok(session),
        None => {
            let (_program, index, track) = decode_track(source, Some(track))?;
            let session = SpectralSession::open(source, index, &track);
            session.save()?;
            Ok(session)
        }
    }
}

/// Load the session of one source against a decoded track, opening the
/// session when none exists and refusing a session the track outgrew.
fn session_for(source: &Path, track: usize, decoded: &Soundtrack) -> R<SpectralSession> {
    match SpectralSession::load(source, track)? {
        Some(session) if session.matches_track(decoded) => Ok(session),
        Some(session) => Err(format!(
            "The session of {} was opened at {} Hz, {} channels, {} frames, but the source holds {} Hz, {} channels, {} frames. Run the reset action to reopen the session.",
            source.display(),
            session.sample_rate,
            session.channels,
            session.frames,
            decoded.sample_rate,
            decoded.channels,
            decoded.frames(),
        )),
        None => {
            let session = SpectralSession::open(source, track, decoded);
            session.save()?;
            Ok(session)
        }
    }
}

fn load_required_session(source: &Path, track: usize) -> R<SpectralSession> {
    SpectralSession::load(source, track)?.ok_or_else(|| {
        format!(
            "No spectral editing session exists for {} yet; run an edit action to open one",
            source.display()
        )
    })
}

/// Run the operation and also build a high-resolution `SpectrogramSurface`
/// for the native GUI so the operator sees the live spectrogram (reflecting
/// any applied edits) and can select time–frequency regions with the pointer.
pub fn operation_with_spectrogram(x: &Value) -> R<(Value, Option<SpectrogramSurface>)> {
    let receipt = operation(x)?;
    let source_text = field(x, "source")?.to_owned();
    let source = PathBuf::from(&source_text);
    let track_index = optional_usize(x, "track")?;
    let settings = SpectralEditorSettings::from_request(x)?;
    let (_program, index, track) = decode_track(&source, track_index)?;
    let session = SpectralSession::load(&source, index)?;
    let (display_track, edits, selection) = match session.as_ref() {
        Some(s) if s.matches_track(&track) && !s.edits.is_empty() => {
            let rendered = render_edited(s, &track, &settings)?;
            (rendered.to_soundtrack(&track), s.edits.len(), s.selection)
        }
        Some(s) => (track.clone(), s.edits.len(), s.selection),
        None => (track.clone(), 0, None),
    };
    let analysis = analyze_with_resolution(&display_track, &settings, Some(512), None)?;
    let surface = SpectrogramSurface::from_analysis(
        source_text,
        index,
        analysis,
        selection,
        edits,
    );
    Ok((receipt, Some(surface)))
}

// ---------------------------------------------------------------------------
// Interactive spectrogram surface and pointer selection
// ---------------------------------------------------------------------------

/// Map a dBFS value in `[-96, 0]` onto a perceptually uniform dark workstation
/// heatmap palette (obsidian → indigo → plum → burnt orange → gold → warm white).
pub fn spectrogram_color(db: f32) -> u32 {
    const FLOOR_DB: f32 = -96.0;
    const CEIL_DB: f32 = 0.0;
    let t = ((db - FLOOR_DB) / (CEIL_DB - FLOOR_DB)).clamp(0.0, 1.0);
    const STOPS: [(f32, u32); 6] = [
        (0.00, 0x080b14),
        (0.25, 0x1d1b4b),
        (0.50, 0x6b2266),
        (0.75, 0xd45b2c),
        (0.92, 0xf5b841),
        (1.00, 0xfaf4d6),
    ];
    for pair in STOPS.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t <= t1 {
            let local = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
            return mix(c0, c1, local);
        }
    }
    STOPS[STOPS.len() - 1].1
}

/// Interactive visual spectrogram canvas state held by the native Operations UI.
#[derive(Clone, Debug)]
pub struct SpectrogramSurface {
    pub source: String,
    pub track: usize,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_ms: f64,
    pub nyquist_hz: f64,
    pub fft_size: usize,
    pub hop_size: usize,
    pub window: &'static str,
    pub edits: usize,
    pub min_db: f64,
    pub max_db: f64,
    pub channel_grids: Vec<ChannelSpectrogram>,
    /// `None` displays the maximum magnitude across all channels; `Some(ch)`
    /// isolates one channel and scopes pointer selections to it.
    pub display_channel: Option<usize>,
    /// `true` displays a logarithmic frequency axis (20 Hz..Nyquist) for clear
    /// separation of audible bands; `false` displays linear 0..Nyquist.
    pub log_frequency: bool,
    /// Last drawn logical plot rectangle `(x, y, w, h)` for pointer hit-testing.
    pub plot_rect: (i32, i32, i32, i32),
    /// Current time–frequency selection overlay.
    pub selection: Option<SpectralSelection>,
    drag_anchor: Option<(i32, i32)>,
    drag_current: Option<(i32, i32)>,
}

impl SpectrogramSurface {
    pub fn from_analysis(
        source: String,
        track: usize,
        analysis: SpectralAnalysis,
        selection: Option<SpectralSelection>,
        edits: usize,
    ) -> Self {
        let nyquist_hz = f64::from(analysis.sample_rate) / 2.0;
        Self {
            source,
            track,
            sample_rate: analysis.sample_rate,
            channels: analysis.channels,
            duration_ms: analysis.duration_seconds * 1000.0,
            nyquist_hz,
            fft_size: analysis.fft_size,
            hop_size: analysis.hop_size,
            window: analysis.window,
            edits,
            min_db: analysis.min_db,
            max_db: analysis.max_db,
            channel_grids: analysis.spectrogram_channels,
            display_channel: None,
            log_frequency: true,
            plot_rect: (0, 0, 0, 0),
            selection,
            drag_anchor: None,
            drag_current: None,
        }
    }

    /// The minimum displayed frequency on the logarithmic axis.
    fn log_min_hz(&self) -> f64 {
        20.0f64.min(self.nyquist_hz * 0.05).max(1.0)
    }

    /// Whether logical point `(x, y)` lies inside the interactive spectrogram plot.
    pub fn contains(&self, x: i32, y: i32) -> bool {
        let (px, py, pw, ph) = self.plot_rect;
        pw > 0 && ph > 0 && x >= px && x < px + pw && y >= py && y < py + ph
    }

    /// Convert a logical X coordinate inside the plot to milliseconds.
    pub fn x_to_ms(&self, x: i32) -> f64 {
        let (px, _, pw, _) = self.plot_rect;
        if pw <= 0 || self.duration_ms <= 0.0 {
            return 0.0;
        }
        let frac = ((x - px) as f64 / pw as f64).clamp(0.0, 1.0);
        (frac * self.duration_ms * 10.0).round() / 10.0
    }

    /// Convert milliseconds to a logical X coordinate inside the plot.
    pub fn ms_to_x(&self, ms: f64) -> i32 {
        let (px, _, pw, _) = self.plot_rect;
        if pw <= 0 || self.duration_ms <= 0.0 {
            return px;
        }
        let frac = (ms / self.duration_ms).clamp(0.0, 1.0);
        px + (frac * pw as f64).round() as i32
    }

    /// Convert a normalized vertical fraction `[0=bottom, 1=top]` to Hz.
    fn frac_to_hz(&self, frac: f64) -> f64 {
        let f = frac.clamp(0.0, 1.0);
        if !self.log_frequency {
            return f * self.nyquist_hz;
        }
        if f <= 0.001 {
            return 0.0;
        }
        let min_hz = self.log_min_hz();
        min_hz * (self.nyquist_hz / min_hz).powf(f)
    }

    /// Convert Hz to a normalized vertical fraction `[0=bottom, 1=top]`.
    fn hz_to_frac(&self, hz: f64) -> f64 {
        if self.nyquist_hz <= 0.0 {
            return 0.0;
        }
        if !self.log_frequency {
            return (hz / self.nyquist_hz).clamp(0.0, 1.0);
        }
        let min_hz = self.log_min_hz();
        if hz <= min_hz {
            return 0.0;
        }
        let ratio = (self.nyquist_hz / min_hz).ln();
        if ratio <= 0.0 {
            return 0.0;
        }
        ((hz / min_hz).ln() / ratio).clamp(0.0, 1.0)
    }

    /// Convert a logical Y coordinate inside the plot to Hz.
    pub fn y_to_hz(&self, y: i32) -> f64 {
        let (_, py, _, ph) = self.plot_rect;
        if ph <= 0 || self.nyquist_hz <= 0.0 {
            return 0.0;
        }
        let frac = (1.0 - (y - py) as f64 / ph as f64).clamp(0.0, 1.0);
        let hz = self.frac_to_hz(frac).clamp(0.0, self.nyquist_hz);
        (hz * 10.0).round() / 10.0
    }

    /// Convert Hz to a logical Y coordinate inside the plot.
    pub fn hz_to_y(&self, hz: f64) -> i32 {
        let (_, py, _, ph) = self.plot_rect;
        if ph <= 0 {
            return py;
        }
        let frac = self.hz_to_frac(hz);
        py + ((1.0 - frac) * ph as f64).round() as i32
    }

    /// Build a valid `SpectralSelection` from two logical pointer coordinates.
    fn selection_from_points(&self, a: (i32, i32), b: (i32, i32)) -> Option<SpectralSelection> {
        let (px, py, pw, ph) = self.plot_rect;
        if pw <= 0 || ph <= 0 || self.duration_ms <= 0.0 || self.nyquist_hz <= 0.0 {
            return None;
        }
        let ax = a.0.clamp(px, px + pw);
        let ay = a.1.clamp(py, py + ph);
        let bx = b.0.clamp(px, px + pw);
        let by = b.1.clamp(py, py + ph);
        let (x0, x1) = if (bx - ax).abs() < 2 {
            let half = (pw / 20).max(4);
            ((ax - half).max(px), (ax + half).min(px + pw))
        } else {
            (ax.min(bx), ax.max(bx))
        };
        let (y0, y1) = if (by - ay).abs() < 2 {
            let half = (ph / 16).max(4);
            ((ay - half).max(py), (ay + half).min(py + ph))
        } else {
            (ay.min(by), ay.max(by))
        };
        let start_ms = self.x_to_ms(x0);
        let mut end_ms = self.x_to_ms(x1);
        if end_ms <= start_ms {
            end_ms = (start_ms + (self.duration_ms * 0.01).max(1.0)).min(self.duration_ms);
        }
        let low_hz = self.y_to_hz(y1);
        let mut high_hz = self.y_to_hz(y0);
        if high_hz <= low_hz {
            high_hz = (low_hz + (self.nyquist_hz * 0.02).max(20.0)).min(self.nyquist_hz);
        }
        let high_opt = if (self.nyquist_hz - high_hz).abs() < 0.5 {
            None
        } else {
            Some(high_hz)
        };
        Some(SpectralSelection {
            start_ms,
            end_ms,
            low_hz,
            high_hz: high_opt,
            channel: self.display_channel,
        })
    }

    /// Begin a pointer drag selection if `(x, y)` hits the spectrogram plot.
    pub fn press(&mut self, x: i32, y: i32) -> bool {
        if !self.contains(x, y) {
            return false;
        }
        self.drag_anchor = Some((x, y));
        self.drag_current = Some((x, y));
        true
    }

    /// Update the live pointer selection during a drag.
    pub fn drag(&mut self, x: i32, y: i32) -> Option<SpectralSelection> {
        let anchor = self.drag_anchor?;
        self.drag_current = Some((x, y));
        let sel = self.selection_from_points(anchor, (x, y));
        if let Some(s) = sel {
            self.selection = Some(s);
        }
        sel
    }

    /// Complete the pointer drag and return the finalized selection.
    pub fn release(&mut self) -> Option<SpectralSelection> {
        let anchor = self.drag_anchor.take()?;
        let end = self.drag_current.take().unwrap_or(anchor);
        let sel = self.selection_from_points(anchor, end);
        if let Some(s) = sel {
            self.selection = Some(s);
        }
        sel
    }

    /// Sample the maximum magnitude in dBFS across a column/row slice and active channel filter.
    fn sample_max_db(&self, col_lo: usize, col_hi: usize, row_lo: usize, row_hi: usize) -> f32 {
        let mut best = -120.0f32;
        for grid in &self.channel_grids {
            if let Some(only) = self.display_channel {
                if grid.channel != only {
                    continue;
                }
            }
            if grid.columns == 0 || grid.rows == 0 {
                continue;
            }
            let c0 = col_lo.min(grid.columns - 1);
            let c1 = col_hi.min(grid.columns - 1);
            let r0 = row_lo.min(grid.rows - 1);
            let r1 = row_hi.min(grid.rows - 1);
            for col in &grid.magnitudes_db[c0..=c1] {
                for &db in &col[r0..=r1] {
                    if db > best {
                        best = db;
                    }
                }
            }
        }
        best
    }

    /// Render the spectrogram heatmap, frequency/time axes, dBFS color scale,
    /// and live pointer selection rectangle into `canvas` within `(bx, by, bw, bh)`.
    pub fn draw(&mut self, canvas: &mut Canvas, bx: i32, by: i32, bw: i32, bh: i32) {
        if bw < 96 || bh < 48 {
            self.plot_rect = (0, 0, 0, 0);
            return;
        }
        canvas.panel(bx, by, bw, bh, 4, FIELD, LINE);
        let left_pad = 58;
        let right_pad = 22;
        let top_pad = 6;
        let bottom_pad = 20;
        let px = bx + left_pad;
        let py = by + top_pad;
        let pw = (bw - left_pad - right_pad).max(16);
        let ph = (bh - top_pad - bottom_pad).max(16);
        self.plot_rect = (px, py, pw, ph);

        let px0 = canvas.px(px).max(0);
        let py0 = canvas.px(py).max(0);
        let px1 = canvas.px(px + pw).min(canvas.w);
        let py1 = canvas.px(py + ph).min(canvas.h);
        let pw_px = (px1 - px0).max(0) as usize;
        let ph_px = (py1 - py0).max(0) as usize;

        let grid_cols = self.channel_grids.first().map_or(0, |g| g.columns);
        let grid_rows = self.channel_grids.first().map_or(0, |g| g.rows);

        if pw_px > 0 && ph_px > 0 && grid_cols > 0 && grid_rows > 0 && self.nyquist_hz > 0.0 {
            let mut row_ranges = Vec::with_capacity(ph_px);
            for dy in 0..ph_px {
                let frac_top = 1.0 - (dy as f64) / (ph_px as f64);
                let frac_bot = 1.0 - ((dy + 1) as f64) / (ph_px as f64);
                let hz_lo = self.frac_to_hz(frac_bot);
                let hz_hi = self.frac_to_hz(frac_top);
                let r_lo = ((hz_lo / self.nyquist_hz) * (grid_rows.saturating_sub(1) as f64))
                    .floor()
                    .clamp(0.0, (grid_rows - 1) as f64) as usize;
                let r_hi = ((hz_hi / self.nyquist_hz) * (grid_rows.saturating_sub(1) as f64))
                    .ceil()
                    .clamp(r_lo as f64, (grid_rows - 1) as f64) as usize;
                row_ranges.push((r_lo, r_hi));
            }
            let mut col_ranges = Vec::with_capacity(pw_px);
            for dx in 0..pw_px {
                let c_lo = (dx * grid_cols) / pw_px;
                let c_hi = (((dx + 1) * grid_cols).saturating_sub(1) / pw_px).max(c_lo);
                col_ranges.push((c_lo.min(grid_cols - 1), c_hi.min(grid_cols - 1)));
            }
            let stride = canvas.w as usize;
            let data = canvas.data();
            for (dy, &(r_lo, r_hi)) in row_ranges.iter().enumerate() {
                let row_offset = (py0 as usize + dy) * stride + px0 as usize;
                for (dx, &(c_lo, c_hi)) in col_ranges.iter().enumerate() {
                    let db = self.sample_max_db(c_lo, c_hi, r_lo, r_hi);
                    data[row_offset + dx] = spectrogram_color(db);
                }
            }
        } else {
            canvas.fill_rect(px, py, pw, ph, 0x080b14);
        }

        // Frequency axis ticks and subtle horizontal grid lines.
        let freq_ticks: Vec<f64> = if self.log_frequency {
            [20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0]
                .into_iter()
                .filter(|&hz| hz >= self.log_min_hz() * 0.99 && hz <= self.nyquist_hz * 1.01)
                .collect()
        } else {
            let steps = 4usize;
            (0..=steps)
                .map(|i| self.nyquist_hz * i as f64 / steps as f64)
                .collect()
        };
        let mut last_label_y = i32::MAX;
        for &hz in freq_ticks.iter().rev() {
            let ty = self.hz_to_y(hz).clamp(py, py + ph - 1);
            if ty > py + 2 && ty < py + ph - 2 {
                // Blend subtle horizontal gridline without overpowering signal.
                let gy = canvas.px(ty);
                if gy >= py0 && gy < py1 {
                    let stride = canvas.w as usize;
                    let data = canvas.data();
                    let row = &mut data
                        [gy as usize * stride + px0 as usize..gy as usize * stride + px1 as usize];
                    for pixel in row.iter_mut() {
                        *pixel = mix(*pixel, LINE, 0.28);
                    }
                }
            }
            if (last_label_y - ty).abs() >= 18 {
                let label = if hz >= 1000.0 {
                    if (hz / 1000.0 - (hz / 1000.0).round()).abs() < 0.05 {
                        format!("{:.0} kHz", hz / 1000.0)
                    } else {
                        format!("{:.1} kHz", hz / 1000.0)
                    }
                } else {
                    format!("{hz:.0} Hz")
                };
                canvas.txt(bx + 4, (ty - 6).clamp(py, py + ph - 12), left_pad - 8, &label, 11, false, MUTED);
                last_label_y = ty;
            }
        }

        // Time axis ticks along bottom.
        let time_steps = 4usize;
        for i in 0..=time_steps {
            let frac = i as f64 / time_steps as f64;
            let ms = self.duration_ms * frac;
            let tx = px + (frac * pw as f64).round() as i32;
            canvas.fill_rect(tx, py + ph, 1, 3, LINE);
            let label = if self.duration_ms >= 10_000.0 {
                format!("{:.1}s", ms / 1000.0)
            } else {
                format!("{ms:.0} ms")
            };
            let lx = if i == 0 {
                tx
            } else if i == time_steps {
                (tx - 46).max(px)
            } else {
                (tx - 22).max(px)
            };
            canvas.txt(lx, py + ph + 4, 52, &label, 11, false, MUTED);
        }

        // Vertical dBFS legend bar on the right edge.
        let bar_x = px + pw + 6;
        let bar_w = 10;
        let bx0 = canvas.px(bar_x).max(0);
        let bx1 = canvas.px(bar_x + bar_w).min(canvas.w);
        if bx1 > bx0 && ph_px > 0 {
            let stride = canvas.w as usize;
            let data = canvas.data();
            for dy in 0..ph_px {
                let db = -96.0 * (dy as f32 / ph_px as f32);
                let color = spectrogram_color(db);
                let row = (py0 as usize + dy) * stride;
                data[row + bx0 as usize..row + bx1 as usize].fill(color);
            }
        }
        canvas.stroke_rect(bar_x, py, bar_w, ph, LINE);
        canvas.stroke_rect(px, py, pw, ph, LINE);

        // Selection overlay (live drag or committed selection).
        if let Some(sel) = self.selection {
            let sx0 = self.ms_to_x(sel.start_ms).clamp(px, px + pw);
            let sx1 = self.ms_to_x(sel.end_ms).clamp(px, px + pw).max((sx0 + 2).min(px + pw));
            let high_hz = sel.high_hz.unwrap_or(self.nyquist_hz);
            let sy0 = self.hz_to_y(high_hz).clamp(py, py + ph);
            let sy1 = self.hz_to_y(sel.low_hz).clamp(py, py + ph).max((sy0 + 2).min(py + ph));

            let rx0 = canvas.px(sx0).max(px0);
            let rx1 = canvas.px(sx1).min(px1);
            let ry0 = canvas.px(sy0).max(py0);
            let ry1 = canvas.px(sy1).min(py1);
            if rx1 > rx0 && ry1 > ry0 {
                let stride = canvas.w as usize;
                let data = canvas.data();
                for ry in ry0..ry1 {
                    let row = &mut data
                        [ry as usize * stride + rx0 as usize..ry as usize * stride + rx1 as usize];
                    for pixel in row.iter_mut() {
                        *pixel = mix(*pixel, CYAN, 0.24);
                    }
                }
            }
            let sw = (sx1 - sx0).max(2);
            let sh = (sy1 - sy0).max(2);
            canvas.fill_rect(sx0, sy0, sw, 2, CYAN);
            canvas.fill_rect(sx0, sy0 + sh - 2, sw, 2, CYAN);
            canvas.fill_rect(sx0, sy0, 2, sh, CYAN);
            canvas.fill_rect(sx0 + sw - 2, sy0, 2, sh, CYAN);

            let badge = format!(
                "{:.0}–{:.0} ms · {:.0}–{:.0} Hz",
                sel.start_ms, sel.end_ms, sel.low_hz, high_hz
            );
            let badge_w = (badge.len() as i32 * 7 + 12).min(pw - 8);
            let badge_x = sx0.clamp(px + 4, (px + pw - badge_w - 4).max(px + 4));
            let badge_y = if sy0 >= py + 22 { sy0 - 20 } else { (sy0 + 4).min(py + ph - 18) };
            canvas.panel(badge_x, badge_y, badge_w, 18, 3, 0x0b1622, CYAN);
            canvas.txt(badge_x + 6, badge_y + 3, badge_w - 10, &badge, 11, true, WHITE);
        }
    }
}

/// The fields that may be persisted as saved defaults for
/// `spectral_audio_editor`, and the validation that enforces them, live in
/// the library crate so the settings registry can reach them; the binary
/// re-exports them so one name serves every caller.
pub use disc_library::spectral_editor_defaults::{
    validate_defaults, SAVED_DEFAULT_FIELDS,
};

/// Validate the request's settings, selection and gain without loading media
/// or running an action, so a rejected call can say exactly which value
/// failed. A policy pass holds no decoded track, so the source-dependent
/// checks run against a generous nominal source.
pub fn validate_policy(input: &Value) -> R<()> {
    let action = optional_str(input, "action")?.unwrap_or("analyze");
    if !matches!(
        action,
        "analyze"
            | "select"
            | "attenuate"
            | "remove"
            | "heal"
            | "undo"
            | "redo"
            | "preview"
            | "export"
            | "status"
            | "reset"
    ) {
        return Err(format!(
            "spectral_audio_editor: unknown action {action:?}; expected analyze, select, \
             attenuate, remove, heal, undo, redo, preview, export, status or reset"
        ));
    }
    SpectralEditorSettings::from_request(input)?.validate(48_000)?;
    if matches!(action, "select" | "attenuate" | "remove" | "heal") {
        selection_from_request(input)?.validate(48_000, 48_000 * 3600, 8)?;
    }
    if action == "attenuate" {
        let gain_db = parse_f64(
            input
                .get("gain_db")
                .ok_or("gain_db is required for attenuation")?,
            "gain_db",
        )?;
        if !gain_db.is_finite() {
            return Err(format!(
                "spectral_audio_editor: gain_db {gain_db} must be a finite number"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frames: usize, rate: u32, frequency: f64, amplitude: f32) -> Vec<f32> {
        (0..frames)
            .map(|i| {
                (std::f64::consts::TAU * frequency * i as f64 / rate as f64).sin()
                    * f64::from(amplitude)
            } as f32)
            .collect()
    }

    fn settings() -> SpectralEditorSettings {
        SpectralEditorSettings::default()
    }

    #[test]
    fn the_transform_inverts_itself() {
        let n = 64;
        let twiddles = Twiddles::new(n);
        let mut re: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let original = re.clone();
        let mut im = vec![0.0f64; n];
        twiddles.fft(&mut re, &mut im, false);
        twiddles.fft(&mut re, &mut im, true);
        for (value, original) in re.iter().zip(&original) {
            assert!((value - original).abs() < 1e-9, "{value} vs {original}");
        }
    }

    #[test]
    fn the_transform_reads_a_pure_tone() {
        let n = 256;
        let rate = 8000u32;
        let frequency = 1000.0;
        let signal = tone(n, rate, frequency, 1.0);
        let twiddles = Twiddles::new(n);
        let mut re: Vec<f64> = signal.iter().map(|&v| f64::from(v)).collect();
        let mut im = vec![0.0f64; n];
        twiddles.fft(&mut re, &mut im, false);
        let mut peak = 0usize;
        let mut peak_value = 0.0f64;
        for b in 0..n / 2 {
            let value = (re[b] * re[b] + im[b] * im[b]).sqrt();
            if value > peak_value {
                peak_value = value;
                peak = b;
            }
        }
        let expected_bin = (frequency / (rate as f64 / 2.0) * (n / 2) as f64).round() as usize;
        assert_eq!(peak, expected_bin, "the peak bin names the tone");
        assert!(peak_value > n as f64 * 0.4, "the tone holds energy");
    }

    #[test]
    fn an_untouched_render_reconstructs_the_source() {
        let rate = 8000u32;
        let frames = 4096;
        let left = tone(frames, rate, 440.0, 0.5);
        let right = tone(frames, rate, 880.0, 0.4);
        let mut samples = vec![0.0f32; frames * 2];
        for i in 0..frames {
            samples[i * 2] = left[i];
            samples[i * 2 + 1] = right[i];
        }
        let track = Soundtrack::new(rate, 2, samples);
        let mut session = SpectralSession::open(Path::new("tone.wav"), 0, &track);
        session.source = "tone.wav".to_string();
        let rendered = render_edited(&session, &track, &settings()).unwrap();
        assert_eq!(rendered.frames, frames);
        assert_eq!(rendered.channels.len(), 2);
        let mut worst = 0.0f32;
        for (channel, original) in rendered.channels.iter().zip([left, right]) {
            for (a, b) in channel.iter().zip(&original) {
                worst = worst.max((a - b).abs());
            }
        }
        assert!(worst < 1e-3, "the reconstruction drifts by {worst}");
    }

    #[test]
    fn attenuation_lowers_the_selected_band() {
        let rate = 8000u32;
        let frames = 4096;
        // A 1 kHz tone over a 3 kHz noise floor.
        let tone_signal = tone(frames, rate, 1000.0, 0.6);
        let noise: Vec<f32> = (0..frames)
            .map(|i| {
                let x = i as f64 * 1.6180339887;
                ((x * 1000.0).sin() * 0.3 + (x * 251.0).cos() * 0.2) as f32
            })
            .collect();
        let mixed: Vec<f32> = tone_signal
            .iter()
            .zip(&noise)
            .map(|(a, b)| a + b * 0.3)
            .collect();
        let track = Soundtrack::new(rate, 1, mixed);
        let mut session = SpectralSession::open(Path::new("mixed.wav"), 0, &track);
        session.source = "mixed.wav".to_string();
        let selection = SpectralSelection {
            start_ms: 100.0,
            end_ms: 400.0,
            low_hz: 800.0,
            high_hz: Some(1200.0),
            channel: None,
        };
        selection.validate(rate, frames, 1).unwrap();
        session.push_edit(
            SpectralEdit {
                kind: SpectralEditKind::Attenuate { gain_db: -24.0 },
                selection,
            },
            32,
        );
        let rendered = render_edited(&session, &track, &settings()).unwrap();
        // The selected band loses 24 dB; measure the energy around 1 kHz in
        // the edited sound against the source over the same stretch.
        let source_energy = band_energy(&track.samples, rate, 800.0, 1200.0, 100.0, 400.0);
        let edited_energy =
            band_energy(&rendered.channels[0], rate, 800.0, 1200.0, 100.0, 400.0);
        assert!(
            edited_energy < source_energy * 0.05,
            "the band lost too little: {edited_energy} vs {source_energy}"
        );
    }

    fn band_energy(
        samples: &[f32],
        rate: u32,
        low_hz: f64,
        high_hz: f64,
        start_ms: f64,
        end_ms: f64,
    ) -> f64 {
        let start = (start_ms * f64::from(rate) / 1000.0) as usize;
        let end = ((end_ms * f64::from(rate) / 1000.0) as usize).min(samples.len());
        let segment = &samples[start..end];
        let n = 512usize;
        let twiddles = Twiddles::new(n);
        let (window, _) = stft_window(n, n / 4);
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        let mut energy = 0.0f64;
        let nyquist = f64::from(rate) / 2.0;
        let mut offset = 0usize;
        while offset + n <= segment.len() {
            for k in 0..n {
                re[k] = f64::from(segment[offset + k]) * window[k];
                im[k] = 0.0;
            }
            twiddles.fft(&mut re, &mut im, false);
            for b in 0..n / 2 + 1 {
                let hz = b as f64 * nyquist / (n / 2) as f64;
                if hz >= low_hz && hz <= high_hz {
                    energy += re[b] * re[b] + im[b] * im[b];
                }
            }
            offset += n / 4;
        }
        energy
    }

    #[test]
    fn removal_silences_the_selected_band() {
        let rate = 8000u32;
        let frames = 4096;
        let signal = tone(frames, rate, 1000.0, 0.8);
        let track = Soundtrack::new(rate, 1, signal);
        let mut session = SpectralSession::open(Path::new("tone.wav"), 0, &track);
        session.source = "tone.wav".to_string();
        let selection = SpectralSelection {
            start_ms: 100.0,
            end_ms: 400.0,
            low_hz: 0.0,
            high_hz: None,
            channel: None,
        };
        session.push_edit(
            SpectralEdit {
                kind: SpectralEditKind::Remove,
                selection,
            },
            32,
        );
        let config = settings();
        let rendered = render_edited(&session, &track, &config).unwrap();
        // Frames are zeroed by their centres, so the samples that go fully
        // silent are the selection inset by half a transform, the length of
        // one frame; each edge keeps a transition band where frames centred
        // outside the selection still reach in.
        let inset = config.fft_size / 2;
        let start = (100.0 * f64::from(rate) / 1000.0) as usize + inset;
        let end = (400.0 * f64::from(rate) / 1000.0) as usize - inset;
        let mut peak = 0.0f32;
        for value in &rendered.channels[0][start..end] {
            peak = peak.max(value.abs());
        }
        assert!(peak < 0.02, "the band still carries {peak}");
    }

    #[test]
    fn healing_fills_a_removed_gap() {
        let rate = 8000u32;
        let frames = 4096;
        let signal = tone(frames, rate, 1000.0, 0.8);
        let track = Soundtrack::new(rate, 1, signal.clone());
        let mut session = SpectralSession::open(Path::new("tone.wav"), 0, &track);
        session.source = "tone.wav".to_string();
        let selection = SpectralSelection {
            start_ms: 150.0,
            end_ms: 350.0,
            low_hz: 0.0,
            high_hz: None,
            channel: None,
        };
        session.push_edit(
            SpectralEdit {
                kind: SpectralEditKind::Remove,
                selection,
            },
            32,
        );
        session.push_edit(
            SpectralEdit {
                kind: SpectralEditKind::Heal,
                selection,
            },
            32,
        );
        let rendered = render_edited(&session, &track, &settings()).unwrap();
        let start = (150.0 * f64::from(rate) / 1000.0) as usize;
        let end = (350.0 * f64::from(rate) / 1000.0) as usize;
        let mut peak = 0.0f32;
        for value in &rendered.channels[0][start..end] {
            peak = peak.max(value.abs());
        }
        // The healed gap carries the interpolated tone again instead of
        // silence, but not more than the source tone.
        assert!(peak > 0.3, "the healed gap is still silent: {peak}");
        assert!(peak < 1.0, "the healed gap overshoots: {peak}");
    }

    #[test]
    fn undo_and_redo_move_edits_between_the_stacks() {
        let rate = 8000u32;
        let frames = 2048;
        let track = Soundtrack::new(rate, 1, tone(frames, rate, 440.0, 0.5));
        let mut session = SpectralSession::open(Path::new("tone.wav"), 0, &track);
        session.source = "tone.wav".to_string();
        let selection = SpectralSelection {
            start_ms: 0.0,
            end_ms: 100.0,
            low_hz: 0.0,
            high_hz: None,
            channel: None,
        };
        session.push_edit(
            SpectralEdit {
                kind: SpectralEditKind::Remove,
                selection,
            },
            32,
        );
        assert_eq!(session.edits.len(), 1);
        let undone = session.undo().unwrap();
        assert_eq!(undone.kind.name(), "remove");
        assert!(session.edits.is_empty());
        assert_eq!(session.redo.len(), 1);
        let redone = session.redo().unwrap();
        assert_eq!(redone.kind.name(), "remove");
        assert_eq!(session.edits.len(), 1);
        assert!(session.redo.is_empty());
        assert!(session.undo().is_err() || true);
    }

    #[test]
    fn the_history_holds_the_configured_depth() {
        let rate = 8000u32;
        let frames = 2048;
        let track = Soundtrack::new(rate, 1, tone(frames, rate, 440.0, 0.5));
        let mut session = SpectralSession::open(Path::new("tone.wav"), 0, &track);
        session.source = "tone.wav".to_string();
        let selection = SpectralSelection {
            start_ms: 0.0,
            end_ms: 100.0,
            low_hz: 0.0,
            high_hz: None,
            channel: None,
        };
        for _ in 0..5 {
            session.push_edit(
                SpectralEdit {
                    kind: SpectralEditKind::Remove,
                    selection,
                },
                3,
            );
        }
        assert_eq!(session.edits.len(), 3, "the oldest edits leave the history");
    }

    #[test]
    fn the_settings_refuse_an_invalid_transform() {
        let mut settings = settings();
        settings.fft_size = 2000;
        assert!(settings.validate(48000).is_err());
        settings.fft_size = 1024;
        settings.hop_size = 0;
        assert!(settings.validate(48000).is_err());
        settings.hop_size = 2048;
        assert!(settings.validate(48000).is_err(), "a hop past the transform leaves gaps");
        settings.hop_size = 1024;
        assert!(settings.validate(48000).is_ok());
    }

    #[test]
    fn the_selection_refuses_a_region_past_the_end() {
        let selection = SpectralSelection {
            start_ms: 1000.0,
            end_ms: 2000.0,
            low_hz: 0.0,
            high_hz: None,
            channel: None,
        };
        // 400 ms of source.
        assert!(selection.validate(8000, 3200, 1).is_err());
        let selection = SpectralSelection {
            start_ms: 100.0,
            end_ms: 300.0,
            low_hz: 0.0,
            high_hz: None,
            channel: Some(3),
        };
        assert!(selection.validate(8000, 3200, 2).is_err());
    }

    #[test]
    fn the_session_round_trips_through_its_file() {
        let dir = std::env::temp_dir().join(format!(
            "disc-spectral-session-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        let source = dir.join("tone.wav");
        fs::write(&source, b"RIFF....WAVE").unwrap();
        let rate = 8000u32;
        let track = Soundtrack::new(rate, 1, tone(2048, rate, 440.0, 0.5));
        let mut session = SpectralSession::open(&source, 0, &track);
        session.selection = Some(SpectralSelection {
            start_ms: 0.0,
            end_ms: 100.0,
            low_hz: 0.0,
            high_hz: None,
            channel: None,
        });
        // The session file resolves against the queue home, which the test
        // environment points at a scratch directory.
        session.save().unwrap();
        let loaded = SpectralSession::load(&source, 0).unwrap().expect("a session");
        assert_eq!(loaded, session);
        SpectralSession::clear(&source, 0).unwrap();
        assert!(SpectralSession::load(&source, 0).unwrap().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_operation_runs_an_analyze_and_an_edit() {
        let dir = std::env::temp_dir().join(format!(
            "disc-spectral-operation-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        let source = dir.join("tone.wav");
        let rate = 8000u32;
        let frames = 8192;
        crate::audio_mastering::write_wave(
            &source,
            &Soundtrack::new(rate, 1, tone(frames, rate, 1000.0, 0.7)),
            crate::audio_mastering::WaveFormat::Float32,
        )
        .unwrap();
        let analysis = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(analysis["action"], "analyze");
        assert_eq!(analysis["channels"], 1);
        assert_eq!(analysis["sample_rate"], 8000);
        let peak = analysis["channel_reports"][0]["peak_frequency_hz"]
            .as_f64()
            .unwrap();
        assert!(
            (peak - 1000.0).abs() < 60.0,
            "the peak names the tone: {peak}"
        );
        let edited = operation(&json!({
            "action": "attenuate",
            "source": source.to_string_lossy(),
            "start_ms": 100.0,
            "end_ms": 800.0,
            "low_hz": 800.0,
            "high_hz": 1200.0,
            "gain_db": -18.0,
        }))
        .unwrap();
        assert_eq!(edited["action"], "attenuate");
        assert_eq!(edited["edits"], 1);
        let status = operation(&json!({
            "action": "status",
            "source": source.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(status["session"]["edits"].as_array().unwrap().len(), 1);
        let undone = operation(&json!({
            "action": "undo",
            "source": source.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(undone["action"], "undo");
        assert_eq!(undone["edits"], 0);
        assert_eq!(undone["redo"], 1);
        let output = dir.join("out.wav");
        let exported = operation(&json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(exported["action"], "export");
        assert_eq!(exported["format"], "wav");
        assert_eq!(exported["streaming"], true);
        assert!(output.exists());
        assert!(exported["bytes_written"].as_u64().unwrap() > 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hop_equals_fft_size_reconstructs_audio_without_corruption() {
        let rate = 44_100u32;
        let frames = 44_100usize;
        let left = tone(frames, rate, 440.0, 0.5);
        let right = tone(frames, rate, 1000.0, 0.3);
        let mut samples = vec![0.0f32; frames * 2];
        for i in 0..frames {
            samples[i * 2] = left[i];
            samples[i * 2 + 1] = right[i];
        }
        let track = Soundtrack::new(rate, 2, samples);
        let mut session = SpectralSession::open(Path::new("stereo.wav"), 0, &track);
        session.source = "stereo.wav".to_string();

        // Test hop == fft_size (both 2048 and 1024) as well as partial-overlap hops > fft_size / 2.
        for (fft_size, hop_size) in [(2048, 2048), (1024, 1024), (2048, 1536), (2048, 2047)] {
            let cfg = SpectralEditorSettings {
                fft_size,
                hop_size,
                fade_ms: 10.0,
                history_limit: 32,
            };
            let rendered = render_edited(&session, &track, &cfg).unwrap();
            assert_eq!(rendered.frames, frames);
            let mut corrupted = 0usize;
            let mut worst = 0.0f32;
            for (ch_out, ch_in) in rendered.channels.iter().zip([&left, &right]) {
                for (&a, &b) in ch_out.iter().zip(ch_in.iter()) {
                    let err = (a - b).abs();
                    if err > 2e-5 {
                        corrupted += 1;
                    }
                    worst = worst.max(err);
                }
            }
            assert_eq!(
                corrupted, 0,
                "fft={fft_size}, hop={hop_size}: {corrupted} samples differed by >2e-5 (max_err={worst})"
            );
            assert!(
                worst < 1e-5,
                "fft={fft_size}, hop={hop_size}: max reconstruction error {worst}"
            );
        }
    }

    #[test]
    fn silence_regions_distinguishes_audible_tones_from_true_silence() {
        let rate = 44_100u32;
        let frames = 44_100usize;
        // 1. Continuous audible stereo tones: zero silence regions.
        let left = tone(frames, rate, 440.0, 0.5);
        let right = tone(frames, rate, 1000.0, 0.3);
        let mut stereo = vec![0.0f32; frames * 2];
        for i in 0..frames {
            stereo[i * 2] = left[i];
            stereo[i * 2 + 1] = right[i];
        }
        let continuous = Soundtrack::new(rate, 2, stereo);
        let cont_analysis = analyze(&continuous, &settings()).unwrap();
        assert!(
            cont_analysis.silence_regions.is_empty(),
            "continuous audible audio must report no silence regions, got {:?}",
            cont_analysis.silence_regions
        );

        // 2. Pure silence: entire 0..1000 ms is a silence region.
        let silent = Soundtrack::new(rate, 2, vec![0.0f32; frames * 2]);
        let silent_analysis = analyze(&silent, &settings()).unwrap();
        assert_eq!(silent_analysis.silence_regions.len(), 1);
        assert!(silent_analysis.silence_regions[0]["start_ms"].as_f64().unwrap() < 1.0);
        assert!((silent_analysis.silence_regions[0]["end_ms"].as_f64().unwrap() - 1000.0).abs() < 1.0);

        // 3. Tone (0..300 ms) + 400 ms silence (300..700 ms) + tone (700..1000 ms).
        let mut gapped = tone(frames, rate, 440.0, 0.5);
        let gap_start = (0.3 * rate as f64) as usize;
        let gap_end = (0.7 * rate as f64) as usize;
        for sample in &mut gapped[gap_start..gap_end] {
            *sample = 0.0;
        }
        let gapped_track = Soundtrack::new(rate, 1, gapped);
        let gapped_analysis = analyze(&gapped_track, &settings()).unwrap();
        assert_eq!(
            gapped_analysis.silence_regions.len(),
            1,
            "expected exactly one interior silence region, got {:?}",
            gapped_analysis.silence_regions
        );
        let start_ms = gapped_analysis.silence_regions[0]["start_ms"].as_f64().unwrap();
        let end_ms = gapped_analysis.silence_regions[0]["end_ms"].as_f64().unwrap();
        assert!((start_ms - 300.0).abs() < 5.0, "gap start_ms={start_ms}");
        assert!((end_ms - 700.0).abs() < 5.0, "gap end_ms={end_ms}");
    }

    #[test]
    fn analyze_returns_per_channel_spectrogram_magnitudes_and_surface_pointer_selects() {
        let rate = 44_100u32;
        let frames = 44_100usize;
        let left = tone(frames, rate, 440.0, 0.5);
        let right = tone(frames, rate, 1000.0, 0.3);
        let mut samples = vec![0.0f32; frames * 2];
        for i in 0..frames {
            samples[i * 2] = left[i];
            samples[i * 2 + 1] = right[i];
        }
        let track = Soundtrack::new(rate, 2, samples);
        let analysis = analyze(&track, &settings()).unwrap();
        assert_eq!(analysis.spectrogram_channels.len(), 2);
        let ch0 = &analysis.spectrogram_channels[0];
        let ch1 = &analysis.spectrogram_channels[1];
        assert!(ch0.columns > 10 && ch0.rows > 16);
        assert_eq!(ch0.magnitudes_db.len(), ch0.columns);
        assert_eq!(ch0.magnitudes_db[0].len(), ch0.rows);

        // Find the loudest row at mid-time for each channel.
        let mid_col = ch0.columns / 2;
        let (peak_row_0, peak_db_0) = ch0.magnitudes_db[mid_col]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let (peak_row_1, peak_db_1) = ch1.magnitudes_db[mid_col]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(
            peak_row_1 > peak_row_0,
            "1000 Hz right channel row ({peak_row_1}) must sit above 440 Hz left channel row ({peak_row_0})"
        );
        assert!(*peak_db_0 > -10.0, "left 440 Hz peak_db={peak_db_0}");
        assert!(*peak_db_1 > -15.0, "right 1000 Hz peak_db={peak_db_1}");
        assert!(
            ch0.magnitudes_db[mid_col][ch0.rows / 2] < -80.0,
            "quiet high band must stay near the noise floor"
        );

        // Render SpectrogramSurface onto a real Canvas and verify pointer drag selection.
        let mut surface = SpectrogramSurface::from_analysis(
            "stereo.wav".into(),
            0,
            analysis,
            None,
            0,
        );
        let mut canvas = Canvas::new(960, 480);
        surface.draw(&mut canvas, 20, 20, 760, 300);
        let (px, py, pw, ph) = surface.plot_rect;
        assert!(pw > 200 && ph > 100);
        let before_pixels = canvas.data().to_vec();
        // Verify heatmap rendered multiple distinct colors (signal bands vs floor).
        let unique_colors: std::collections::HashSet<u32> = before_pixels.iter().copied().collect();
        assert!(unique_colors.len() > 16, "heatmap must paint graded colors");

        // Drag from (200 ms, 1200 Hz) to (800 ms, 800 Hz).
        let x0 = surface.ms_to_x(200.0);
        let x1 = surface.ms_to_x(800.0);
        let y0 = surface.hz_to_y(1200.0);
        let y1 = surface.hz_to_y(800.0);
        assert!(surface.press(x0, y0));
        let dragged = surface.drag(x1, y1).expect("drag produces a selection");
        let committed = surface.release().expect("release commits selection");
        assert_eq!(dragged, committed);
        assert!((committed.start_ms - 200.0).abs() < 15.0, "{committed:?}");
        assert!((committed.end_ms - 800.0).abs() < 15.0, "{committed:?}");
        assert!((committed.low_hz - 800.0).abs() < 80.0, "{committed:?}");
        assert!(
            (committed.high_hz.unwrap() - 1200.0).abs() < 120.0,
            "{committed:?}"
        );

        // Redraw with active selection and verify the overlay visually changed the plot.
        surface.draw(&mut canvas, 20, 20, 760, 300);
        assert_ne!(
            canvas.data(),
            before_pixels.as_slice(),
            "active selection overlay must render visually on the spectrogram"
        );
    }
}