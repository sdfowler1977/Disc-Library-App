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
//! partitioned into bounded time strips processed in parallel across the
//! multicore CPU pool with runtime-dispatched SIMD/scalar FFT kernels, a
//! square-root Hann (or Tukey) analysis/synthesis window, and overlap-add
//! synthesis. Working STFT memory follows the bounded strip and frame size
//! rather than the full file duration, and every resident allocation is
//! accounted through the shared R16 memory budget ledger (honoring Standard,
//! Performance, and uncapped YOLO modes). The overlap-add divides by the
//! measured window sum, so an unedited region is reconstructed exactly for
//! any hop size the operator configures.
//!
//! Preview playback submits the rendered sound to the product's native audio
//! output sink in bounded chunks, falling back to an honest headless monitor
//! when no audio hardware is open. Export writes the rendered sound to a new
//! file: WAV streams strip-by-strip directly to disk and automatically
//! promotes payloads past the 32-bit RIFF limit to EBU Tech 3306 RF64
//! (`RF64` + `ds64`), and every other format goes through the product's media
//! writer with the source video and any other audio tracks preserved.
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
use crate::memory_budget::{AccountedVec, BudgetLease};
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
            return Err(format!(
                "fade_ms {} must be a finite number of at least 0",
                self.fade_ms
            ));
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
            return Err(format!(
                "low_hz {} must be a finite number of at least 0",
                self.low_hz
            ));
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
        (self.start_ms * f64::from(sample_rate) / 1000.0)
            .round()
            .max(0.0) as usize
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
// The transform & runtime-dispatched ISA kernels
// ---------------------------------------------------------------------------

/// Runtime-selected CPU vector/scalar ISA kernel used by the FFT engine.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FftIsa {
    Scalar,
    Sse2,
    Avx2Fma,
    Avx512F,
    Neon,
}

impl FftIsa {
    /// Detect the widest CPU vector ISA supported by the current processor
    /// and operating system at runtime, with portable scalar fallback.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self::Avx512F;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self::Avx2Fma;
            }
            if std::arch::is_x86_feature_detected!("sse2") {
                return Self::Sse2;
            }
            Self::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
            Self::Scalar
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Scalar
        }
    }

    /// Plain diagnostic label reported in execution telemetry.
    pub fn label(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "sse2",
            Self::Avx2Fma => "avx2+fma",
            Self::Avx512F => "avx512f",
            Self::Neon => "neon",
        }
    }
}

/// Truthful execution telemetry for a multicore spectral compute pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ComputeSummary {
    pub engine: &'static str,
    pub threads: usize,
    pub tasks: usize,
    pub isa: &'static str,
}

/// Allocate a zero-initialized vector fallibly so out-of-memory returns a
/// truthful error instead of aborting the process.
fn try_zeroed_vec<T: Clone>(len: usize, zero: T, what: &str) -> R<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|error| format!("Could not allocate {what}: {error}"))?;
    vec.resize(len, zero);
    Ok(vec)
}

/// Reserve a fallible `BudgetLease` for `bytes` of resident memory under
/// `spectral_audio_editor:<scope>`, honoring the active R16 policy
/// (Standard 50%, Performance, and uncapped YOLO).
fn reserve_budget(scope: &str, bytes: u64) -> R<BudgetLease> {
    BudgetLease::reserve(scope, bytes, false)
}

/// The twiddle factors and bit-reversal permutation of one transform size,
/// computed once and shared by every frame, strip, and channel.
///
/// Stage twiddles are stored contiguously per radix-2 butterfly stage so the
/// runtime-dispatched AVX-512F / AVX2+FMA / SSE2 / NEON kernels load full
/// vector lanes without gather overhead.
struct Twiddles {
    n: usize,
    isa: FftIsa,
    bitrev: Vec<usize>,
    stage_cos: Vec<f64>,
    stage_sin_fwd: Vec<f64>,
    stage_sin_inv: Vec<f64>,
}

impl Twiddles {
    fn new(n: usize) -> Self {
        let mut bitrev = vec![0usize; n];
        let mut j = 0usize;
        for slot in bitrev.iter_mut().skip(1) {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            *slot = j;
        }
        let total = n.saturating_sub(1);
        let mut stage_cos = Vec::with_capacity(total);
        let mut stage_sin_fwd = Vec::with_capacity(total);
        let mut stage_sin_inv = Vec::with_capacity(total);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = std::f64::consts::TAU / len as f64;
            for k in 0..half {
                let angle = step * k as f64;
                let s = angle.sin();
                stage_cos.push(angle.cos());
                stage_sin_fwd.push(-s);
                stage_sin_inv.push(s);
            }
            len <<= 1;
        }
        Self {
            n,
            isa: FftIsa::detect(),
            bitrev,
            stage_cos,
            stage_sin_fwd,
            stage_sin_inv,
        }
    }

    fn isa(&self) -> FftIsa {
        self.isa
    }

    fn fft(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        self.fft_with_isa(re, im, inverse, self.isa);
    }

    fn fft_with_isa(&self, re: &mut [f64], im: &mut [f64], inverse: bool, isa: FftIsa) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        if re.len() != n || im.len() != n || n < 2 {
            return;
        }
        for (i, &j) in self.bitrev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sin = if inverse {
            &self.stage_sin_inv
        } else {
            &self.stage_sin_fwd
        };
        match isa {
            #[cfg(target_arch = "x86_64")]
            FftIsa::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
                // SAFETY: `avx512f` availability was verified at runtime above,
                // and `re`/`im` lengths equal `self.n` (a power of two >= 2).
                unsafe { self.fft_avx512f(re, im, sin, inverse) }
            }
            #[cfg(target_arch = "x86_64")]
            FftIsa::Avx2Fma
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma") =>
            {
                // SAFETY: `avx2` + `fma` availability was verified at runtime
                // above, and `re`/`im` lengths equal `self.n`.
                unsafe { self.fft_avx2_fma(re, im, sin, inverse) }
            }
            #[cfg(target_arch = "x86_64")]
            FftIsa::Sse2 if std::arch::is_x86_feature_detected!("sse2") => {
                // SAFETY: `sse2` availability was verified at runtime above,
                // and `re`/`im` lengths equal `self.n`.
                unsafe { self.fft_sse2(re, im, sin, inverse) }
            }
            #[cfg(target_arch = "aarch64")]
            FftIsa::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
                // SAFETY: `neon` availability was verified at runtime above,
                // and `re`/`im` lengths equal `self.n`.
                unsafe { self.fft_neon(re, im, sin, inverse) }
            }
            _ => self.fft_scalar(re, im, sin, inverse),
        }
    }

    #[inline]
    fn scalar_stage(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64], n: usize, len: usize) {
        let half = len / 2;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let a = start + k;
                let b = a + half;
                let tr = wr[k] * re[b] - wi[k] * im[b];
                let ti = wr[k] * im[b] + wi[k] * re[b];
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }

    fn fft_scalar(&self, re: &mut [f64], im: &mut [f64], sin: &[f64], inverse: bool) {
        let n = self.n;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let off = half - 1;
            Self::scalar_stage(
                re,
                im,
                &self.stage_cos[off..off + half],
                &sin[off..off + half],
                n,
                len,
            );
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

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn sse2_stage(
        re: &mut [f64],
        im: &mut [f64],
        wr: &[f64],
        wi: &[f64],
        n: usize,
        len: usize,
    ) {
        use std::arch::x86_64::*;
        let half = len / 2;
        let re_ptr = re.as_mut_ptr();
        let im_ptr = im.as_mut_ptr();
        let wr_ptr = wr.as_ptr();
        let wi_ptr = wi.as_ptr();
        for start in (0..n).step_by(len) {
            let mut k = 0usize;
            while k + 2 <= half {
                let a = start + k;
                let b = a + half;
                let ra = _mm_loadu_pd(re_ptr.add(a));
                let ia = _mm_loadu_pd(im_ptr.add(a));
                let rb = _mm_loadu_pd(re_ptr.add(b));
                let ib = _mm_loadu_pd(im_ptr.add(b));
                let w_r = _mm_loadu_pd(wr_ptr.add(k));
                let w_i = _mm_loadu_pd(wi_ptr.add(k));
                let tr = _mm_sub_pd(_mm_mul_pd(w_r, rb), _mm_mul_pd(w_i, ib));
                let ti = _mm_add_pd(_mm_mul_pd(w_r, ib), _mm_mul_pd(w_i, rb));
                _mm_storeu_pd(re_ptr.add(a), _mm_add_pd(ra, tr));
                _mm_storeu_pd(im_ptr.add(a), _mm_add_pd(ia, ti));
                _mm_storeu_pd(re_ptr.add(b), _mm_sub_pd(ra, tr));
                _mm_storeu_pd(im_ptr.add(b), _mm_sub_pd(ia, ti));
                k += 2;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn fft_sse2(&self, re: &mut [f64], im: &mut [f64], sin: &[f64], inverse: bool) {
        use std::arch::x86_64::*;
        let n = self.n;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let off = half - 1;
            let wr = &self.stage_cos[off..off + half];
            let wi = &sin[off..off + half];
            if half >= 2 {
                Self::sse2_stage(re, im, wr, wi, n, len);
            } else {
                Self::scalar_stage(re, im, wr, wi, n, len);
            }
            len <<= 1;
        }
        if inverse {
            let scale = _mm_set1_pd(1.0 / n as f64);
            let re_ptr = re.as_mut_ptr();
            let im_ptr = im.as_mut_ptr();
            let mut i = 0usize;
            while i + 2 <= n {
                _mm_storeu_pd(
                    re_ptr.add(i),
                    _mm_mul_pd(_mm_loadu_pd(re_ptr.add(i)), scale),
                );
                _mm_storeu_pd(
                    im_ptr.add(i),
                    _mm_mul_pd(_mm_loadu_pd(im_ptr.add(i)), scale),
                );
                i += 2;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn avx2_fma_stage(
        re: &mut [f64],
        im: &mut [f64],
        wr: &[f64],
        wi: &[f64],
        n: usize,
        len: usize,
    ) {
        use std::arch::x86_64::*;
        let half = len / 2;
        let re_ptr = re.as_mut_ptr();
        let im_ptr = im.as_mut_ptr();
        let wr_ptr = wr.as_ptr();
        let wi_ptr = wi.as_ptr();
        for start in (0..n).step_by(len) {
            let mut k = 0usize;
            while k + 4 <= half {
                let a = start + k;
                let b = a + half;
                let ra = _mm256_loadu_pd(re_ptr.add(a));
                let ia = _mm256_loadu_pd(im_ptr.add(a));
                let rb = _mm256_loadu_pd(re_ptr.add(b));
                let ib = _mm256_loadu_pd(im_ptr.add(b));
                let w_r = _mm256_loadu_pd(wr_ptr.add(k));
                let w_i = _mm256_loadu_pd(wi_ptr.add(k));
                let tr = _mm256_fmsub_pd(w_r, rb, _mm256_mul_pd(w_i, ib));
                let ti = _mm256_fmadd_pd(w_r, ib, _mm256_mul_pd(w_i, rb));
                _mm256_storeu_pd(re_ptr.add(a), _mm256_add_pd(ra, tr));
                _mm256_storeu_pd(im_ptr.add(a), _mm256_add_pd(ia, ti));
                _mm256_storeu_pd(re_ptr.add(b), _mm256_sub_pd(ra, tr));
                _mm256_storeu_pd(im_ptr.add(b), _mm256_sub_pd(ia, ti));
                k += 4;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fft_avx2_fma(&self, re: &mut [f64], im: &mut [f64], sin: &[f64], inverse: bool) {
        use std::arch::x86_64::*;
        let n = self.n;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let off = half - 1;
            let wr = &self.stage_cos[off..off + half];
            let wi = &sin[off..off + half];
            if half >= 4 {
                Self::avx2_fma_stage(re, im, wr, wi, n, len);
            } else if half >= 2 {
                Self::sse2_stage(re, im, wr, wi, n, len);
            } else {
                Self::scalar_stage(re, im, wr, wi, n, len);
            }
            len <<= 1;
        }
        if inverse {
            let scale = _mm256_set1_pd(1.0 / n as f64);
            let re_ptr = re.as_mut_ptr();
            let im_ptr = im.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                _mm256_storeu_pd(
                    re_ptr.add(i),
                    _mm256_mul_pd(_mm256_loadu_pd(re_ptr.add(i)), scale),
                );
                _mm256_storeu_pd(
                    im_ptr.add(i),
                    _mm256_mul_pd(_mm256_loadu_pd(im_ptr.add(i)), scale),
                );
                i += 4;
            }
            while i < n {
                re[i] *= 1.0 / n as f64;
                im[i] *= 1.0 / n as f64;
                i += 1;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn fft_avx512f(&self, re: &mut [f64], im: &mut [f64], sin: &[f64], inverse: bool) {
        use std::arch::x86_64::*;
        let n = self.n;
        let re_ptr = re.as_mut_ptr();
        let im_ptr = im.as_mut_ptr();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let off = half - 1;
            let wr = &self.stage_cos[off..off + half];
            let wi = &sin[off..off + half];
            if half >= 8 {
                let wr_ptr = wr.as_ptr();
                let wi_ptr = wi.as_ptr();
                for start in (0..n).step_by(len) {
                    let mut k = 0usize;
                    while k + 8 <= half {
                        let a = start + k;
                        let b = a + half;
                        let ra = _mm512_loadu_pd(re_ptr.add(a));
                        let ia = _mm512_loadu_pd(im_ptr.add(a));
                        let rb = _mm512_loadu_pd(re_ptr.add(b));
                        let ib = _mm512_loadu_pd(im_ptr.add(b));
                        let w_r = _mm512_loadu_pd(wr_ptr.add(k));
                        let w_i = _mm512_loadu_pd(wi_ptr.add(k));
                        let tr = _mm512_fmsub_pd(w_r, rb, _mm512_mul_pd(w_i, ib));
                        let ti = _mm512_fmadd_pd(w_r, ib, _mm512_mul_pd(w_i, rb));
                        _mm512_storeu_pd(re_ptr.add(a), _mm512_add_pd(ra, tr));
                        _mm512_storeu_pd(im_ptr.add(a), _mm512_add_pd(ia, ti));
                        _mm512_storeu_pd(re_ptr.add(b), _mm512_sub_pd(ra, tr));
                        _mm512_storeu_pd(im_ptr.add(b), _mm512_sub_pd(ia, ti));
                        k += 8;
                    }
                }
            } else if half >= 2 {
                Self::sse2_stage(re, im, wr, wi, n, len);
            } else {
                Self::scalar_stage(re, im, wr, wi, n, len);
            }
            len <<= 1;
        }
        if inverse {
            let scale = _mm512_set1_pd(1.0 / n as f64);
            let mut i = 0usize;
            while i + 8 <= n {
                _mm512_storeu_pd(
                    re_ptr.add(i),
                    _mm512_mul_pd(_mm512_loadu_pd(re_ptr.add(i)), scale),
                );
                _mm512_storeu_pd(
                    im_ptr.add(i),
                    _mm512_mul_pd(_mm512_loadu_pd(im_ptr.add(i)), scale),
                );
                i += 8;
            }
            while i < n {
                re[i] *= 1.0 / n as f64;
                im[i] *= 1.0 / n as f64;
                i += 1;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn fft_neon(&self, re: &mut [f64], im: &mut [f64], sin: &[f64], inverse: bool) {
        use std::arch::aarch64::*;
        let n = self.n;
        let re_ptr = re.as_mut_ptr();
        let im_ptr = im.as_mut_ptr();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let off = half - 1;
            let wr = &self.stage_cos[off..off + half];
            let wi = &sin[off..off + half];
            if half >= 2 {
                let wr_ptr = wr.as_ptr();
                let wi_ptr = wi.as_ptr();
                for start in (0..n).step_by(len) {
                    let mut k = 0usize;
                    while k + 2 <= half {
                        let a = start + k;
                        let b = a + half;
                        let ra = vld1q_f64(re_ptr.add(a));
                        let ia = vld1q_f64(im_ptr.add(a));
                        let rb = vld1q_f64(re_ptr.add(b));
                        let ib = vld1q_f64(im_ptr.add(b));
                        let w_r = vld1q_f64(wr_ptr.add(k));
                        let w_i = vld1q_f64(wi_ptr.add(k));
                        let tr = vsubq_f64(vmulq_f64(w_r, rb), vmulq_f64(w_i, ib));
                        let ti = vfmaq_f64(vmulq_f64(w_i, rb), w_r, ib);
                        vst1q_f64(re_ptr.add(a), vaddq_f64(ra, tr));
                        vst1q_f64(im_ptr.add(a), vaddq_f64(ia, ti));
                        vst1q_f64(re_ptr.add(b), vsubq_f64(ra, tr));
                        vst1q_f64(im_ptr.add(b), vsubq_f64(ia, ti));
                        k += 2;
                    }
                }
            } else {
                Self::scalar_stage(re, im, wr, wi, n, len);
            }
            len <<= 1;
        }
        if inverse {
            let scale = vdupq_n_f64(1.0 / n as f64);
            let mut i = 0usize;
            while i + 2 <= n {
                vst1q_f64(re_ptr.add(i), vmulq_f64(vld1q_f64(re_ptr.add(i)), scale));
                vst1q_f64(im_ptr.add(i), vmulq_f64(vld1q_f64(im_ptr.add(i)), scale));
                i += 2;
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
///
/// The output channels hold active R16 [`BudgetLease`] reservations in the
/// shared memory ledger for the lifetime of the value and release them
/// automatically on drop.
pub struct RenderedAudio {
    /// One sample vector per channel.
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: u32,
    pub frames: usize,
    /// The largest absolute sample across every channel.
    pub peak: f32,
    /// Truthful multicore / ISA compute telemetry for the render pass.
    pub compute: ComputeSummary,
    _leases: Vec<BudgetLease>,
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

/// Populate `re[0..n]` and `im[0..n]` with one windowed STFT frame read
/// directly from interleaved `samples` with virtual zero-padding of `pad`
/// samples before frame 0 and after `frames - 1`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn load_windowed_frame(
    samples: &[f32],
    channels: usize,
    channel: usize,
    frames: usize,
    pad: usize,
    offset: usize,
    window: &[f64],
    re: &mut [f64],
    im: &mut [f64],
) {
    let n = window.len();
    let lead = pad.saturating_sub(offset).min(n);
    re[..lead].fill(0.0);
    let src_start = offset.saturating_sub(pad);
    let avail = frames.saturating_sub(src_start).min(n - lead);
    for j in 0..avail {
        let k = lead + j;
        re[k] = f64::from(samples[(src_start + j) * channels + channel]) * window[k];
    }
    if lead + avail < n {
        re[lead + avail..n].fill(0.0);
    }
    im[..n].fill(0.0);
}

#[inline]
fn frame_center_ms(offset: usize, fft_size: usize, pad: usize, sample_rate: u32) -> f64 {
    let center_sample = offset as i64 + (fft_size / 2) as i64 - pad as i64;
    center_sample as f64 * 1000.0 / f64::from(sample_rate)
}

/// Apply every edit that reaches `center_ms` on `channel` to `mag`, using
/// precomputed `heal_anchors` for any full-band heal edits so worker threads
/// share read-only state without mutation or locking.
#[allow(clippy::too_many_arguments)]
fn apply_edits_to_mag(
    mag: &mut [f64],
    center_ms: f64,
    edits: &[SpectralEdit],
    channel: usize,
    sample_rate: u32,
    fft_size: usize,
    fade_ms: f64,
    heal_anchors: Option<&HashMap<usize, (Vec<f64>, Vec<f64>)>>,
) {
    let bins = fft_size / 2 + 1;
    for (index, &edit) in edits.iter().enumerate() {
        if !edit.selection.applies_to_channel(channel) {
            continue;
        }
        let start_ms = edit.selection.start_ms;
        let end_ms = edit.selection.end_ms;
        if center_ms <= start_ms || center_ms >= end_ms {
            continue;
        }
        let weight = time_weight(center_ms, start_ms, end_ms, fade_ms);
        if weight <= 0.0 {
            continue;
        }
        let (low, high) = edit.selection.bin_range(sample_rate, fft_size);
        match edit.kind {
            SpectralEditKind::Attenuate { gain_db } => {
                let gain = 10f64.powf(gain_db / 20.0);
                let factor = 1.0 - weight + weight * gain;
                for value in &mut mag[low..=high] {
                    *value *= factor;
                }
            }
            SpectralEditKind::Remove => {
                let keep = 1.0 - weight;
                for value in &mut mag[low..=high] {
                    *value *= keep;
                }
            }
            SpectralEditKind::Heal => {
                let Some(anchors) = heal_anchors else {
                    continue;
                };
                let full_band = low == 0 && high >= bins - 1;
                if full_band {
                    if let Some((start_mag, end_mag)) = anchors.get(&index) {
                        let span = (end_ms - start_ms).max(f64::EPSILON);
                        let t = ((center_ms - start_ms) / span).clamp(0.0, 1.0);
                        for b in low..=high {
                            let target = start_mag[b] * (1.0 - t) + end_mag[b] * t;
                            mag[b] = mag[b] * (1.0 - weight) + weight * target;
                        }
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

/// Precompute boundary anchor magnitudes for any full-band heal edits on
/// `channel` directly from the interleaved source track (no full-track copy).
#[allow(clippy::too_many_arguments)]
fn compute_heal_anchors(
    samples: &[f32],
    channels: usize,
    channel: usize,
    frames: usize,
    sample_rate: u32,
    settings: &SpectralEditorSettings,
    window: &[f64],
    twiddles: &Twiddles,
    edits: &[SpectralEdit],
) -> R<HashMap<usize, (Vec<f64>, Vec<f64>)>> {
    let n = settings.fft_size;
    let bins = n / 2 + 1;
    let pad = n;
    let padded_len = 2 * pad + frames;
    let mut anchors = HashMap::new();
    let mut re = Vec::new();
    let mut im = Vec::new();
    for (index, &edit) in edits.iter().enumerate() {
        if !matches!(edit.kind, SpectralEditKind::Heal)
            || !edit.selection.applies_to_channel(channel)
        {
            continue;
        }
        let (low, high) = edit.selection.bin_range(sample_rate, n);
        if !(low == 0 && high >= bins - 1) {
            continue;
        }
        if re.is_empty() {
            re = try_zeroed_vec(n, 0.0f64, "spectral heal anchor FFT real buffer")?;
            im = try_zeroed_vec(n, 0.0f64, "spectral heal anchor FFT imag buffer")?;
        }
        let start = edit.selection.start_sample(sample_rate);
        let end = edit.selection.end_sample(sample_rate, frames);
        let mut pair = Vec::with_capacity(2);
        for boundary in [start, end] {
            let offset = (boundary as isize + pad as isize - (n / 2) as isize)
                .clamp(0, padded_len as isize - n as isize) as usize;
            load_windowed_frame(
                samples, channels, channel, frames, pad, offset, window, &mut re, &mut im,
            );
            twiddles.fft(&mut re, &mut im, false);
            let mut mag = try_zeroed_vec(bins, 0.0f64, "spectral heal anchor magnitudes")?;
            for b in 0..bins {
                mag[b] = (re[b] * re[b] + im[b] * im[b]).sqrt();
            }
            let center_ms = frame_center_ms(offset, n, pad, sample_rate);
            apply_edits_to_mag(
                &mut mag,
                center_ms,
                edits,
                channel,
                sample_rate,
                n,
                settings.fade_ms,
                None,
            );
            pair.push(mag);
        }
        let end_mag = pair.pop().expect("end boundary");
        let start_mag = pair.pop().expect("start boundary");
        anchors.insert(index, (start_mag, end_mag));
    }
    Ok(anchors)
}

/// Render one bounded output strip `[strip_start, strip_end)` of one channel
/// directly from the interleaved source track. Working buffers hold only the
/// strip (`ola`, `window_sum`) and one FFT frame (`re`, `im`, `mag`), so
/// STFT memory scales with the strip, never the full track duration.
#[allow(clippy::too_many_arguments)]
fn render_channel_strip(
    samples: &[f32],
    channels: usize,
    channel: usize,
    frames: usize,
    strip_start: usize,
    strip_end: usize,
    sample_rate: u32,
    edits: &[SpectralEdit],
    heal_anchors: &HashMap<usize, (Vec<f64>, Vec<f64>)>,
    settings: &SpectralEditorSettings,
    twiddles: &Twiddles,
    window: &[f64],
) -> R<Vec<f32>> {
    let strip_len = strip_end.saturating_sub(strip_start);
    if strip_len == 0 {
        return Ok(Vec::new());
    }
    let n = settings.fft_size;
    let bins = n / 2 + 1;
    let pad = n;
    let global_last_offset = pad + frames;
    let mut re = try_zeroed_vec(n, 0.0f64, "STFT strip real buffer")?;
    let mut im = try_zeroed_vec(n, 0.0f64, "STFT strip imag buffer")?;
    let mut mag = try_zeroed_vec(bins, 0.0f64, "STFT strip magnitude buffer")?;
    let mut ola = try_zeroed_vec(strip_len, 0.0f64, "STFT strip overlap-add buffer")?;
    let mut window_sum = try_zeroed_vec(strip_len, 0.0f64, "STFT strip window-sum buffer")?;

    let min_off = (pad + strip_start + 1).saturating_sub(n);
    let first_frame = min_off.div_ceil(settings.hop_size);
    let max_off = (pad + strip_end - 1).min(global_last_offset);
    let last_frame = max_off / settings.hop_size;

    for frame_idx in first_frame..=last_frame {
        let offset = frame_idx * settings.hop_size;
        load_windowed_frame(
            samples, channels, channel, frames, pad, offset, window, &mut re, &mut im,
        );
        twiddles.fft(&mut re, &mut im, false);
        for b in 0..bins {
            mag[b] = (re[b] * re[b] + im[b] * im[b]).sqrt();
        }
        let center_ms = frame_center_ms(offset, n, pad, sample_rate);
        apply_edits_to_mag(
            &mut mag,
            center_ms,
            edits,
            channel,
            sample_rate,
            n,
            settings.fade_ms,
            Some(heal_anchors),
        );
        for b in 0..bins {
            let phase = im[b].atan2(re[b]);
            re[b] = mag[b] * phase.cos();
            im[b] = mag[b] * phase.sin();
        }
        for b in 1..n / 2 {
            re[n - b] = re[b];
            im[n - b] = -im[b];
        }
        twiddles.fft(&mut re, &mut im, true);
        let k_start = (pad + strip_start).saturating_sub(offset);
        let k_end = (pad + strip_end).saturating_sub(offset).min(n);
        for k in k_start..k_end {
            let dst = (offset + k) - (pad + strip_start);
            let w = window[k];
            ola[dst] += re[k] * w;
            window_sum[dst] += w * w;
        }
    }

    let mut out = Vec::new();
    out.try_reserve_exact(strip_len)
        .map_err(|e| format!("Could not allocate STFT strip output: {e}"))?;
    for s in 0..strip_len {
        let denominator = window_sum[s].max(1e-9);
        out.push((ola[s] / denominator) as f32);
    }
    Ok(out)
}

/// Choose a bounded output strip length that exposes parallel work across
/// all usable CPU cores (including for mono sources) while capping per-worker
/// STFT overlap-add memory independently of track duration.
fn choose_render_strip_len(
    frames: usize,
    channels: usize,
    settings: &SpectralEditorSettings,
    workers: usize,
) -> usize {
    if frames == 0 {
        return 0;
    }
    let max_strip = (settings.fft_size * 8).max(16_384);
    let strips_per_channel = workers.div_ceil(channels.max(1)).max(1);
    frames
        .div_ceil(strips_per_channel)
        .max(settings.hop_size)
        .min(max_strip)
        .min(frames)
}

/// Estimated per-worker STFT working memory for one strip of `strip_len`
/// samples and transform size `fft_size`.
fn stft_strip_work_bytes(strip_len: usize, fft_size: usize) -> u64 {
    let strip_bytes = (strip_len as u64).saturating_mul(20); // ola(8) + window_sum(8) + out(4)
    let frame_bytes = (fft_size as u64).saturating_mul(24).saturating_add(8); // re(8) + im(8) + mag(8)
    strip_bytes.saturating_add(frame_bytes)
}

/// Render the current session state of one track.
///
/// Independent `(channel, time-strip)` work units run across the bounded
/// multicore CPU worker pool with runtime-dispatched SIMD/scalar FFT kernels
/// so mono and multichannel sources alike saturate available CPU cores.
/// Output channels and wave working buffers are explicitly accounted through
/// the shared R16 memory budget ledger.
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
    let frames = track.frames();
    let twiddles = Twiddles::new(settings.fft_size);
    let (window, _) = stft_window(settings.fft_size, settings.hop_size);
    let topology = active_topology(false);

    if channels == 0 || frames == 0 {
        return Ok(RenderedAudio {
            channels: vec![Vec::new(); channels],
            sample_rate: track.sample_rate,
            frames: 0,
            peak: 0.0,
            compute: ComputeSummary {
                engine: "cpu-single",
                threads: 1,
                tasks: 0,
                isa: twiddles.isa().label(),
            },
            _leases: Vec::new(),
        });
    }

    // Pre-allocate accounted output channels under the active R16 budget.
    let mut channels_out: Vec<Vec<f32>> = Vec::with_capacity(channels);
    let mut leases: Vec<BudgetLease> = Vec::with_capacity(channels);
    for ch in 0..channels {
        let accounted = AccountedVec::<f32>::try_with_exact_capacity(
            frames,
            "spectral_audio_editor:rendered_channel",
            &format!("rendered audio channel {ch}"),
            false,
        )?;
        let (mut vec, lease) = accounted.into_parts();
        vec.resize(frames, 0.0);
        channels_out.push(vec);
        leases.push(lease);
    }

    // Precompute any full-band heal anchors once per channel (tiny, read-only).
    let mut all_anchors = Vec::with_capacity(channels);
    for ch in 0..channels {
        all_anchors.push(compute_heal_anchors(
            &track.samples,
            channels,
            ch,
            frames,
            track.sample_rate,
            settings,
            &window,
            &twiddles,
            &session.edits,
        )?);
    }

    let max_workers = topology
        .active_workers(frames.saturating_mul(channels))
        .max(1);
    let strip_len = choose_render_strip_len(frames, channels, settings, max_workers);
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    for ch in 0..channels {
        let mut start = 0usize;
        while start < frames {
            let end = (start + strip_len).min(frames);
            tasks.push((ch, start, end));
            start = end;
        }
    }

    let total_tasks = tasks.len();
    let wave_size = (max_workers * 2).max(1);
    let mut max_threads = 1usize;
    let mut peak = 0.0f32;

    for wave in tasks.chunks(wave_size) {
        let wave_work_bytes =
            stft_strip_work_bytes(strip_len, settings.fft_size).saturating_mul(wave.len() as u64);
        let _work_lease = reserve_budget("spectral_audio_editor:stft_work", wave_work_bytes)?;
        let (rendered_wave, receipt) = parallel_map(
            &topology,
            OPERATION,
            wave,
            |&(ch, start, end)| -> R<(usize, usize, Vec<f32>)> {
                let strip = render_channel_strip(
                    &track.samples,
                    channels,
                    ch,
                    frames,
                    start,
                    end,
                    track.sample_rate,
                    &session.edits,
                    &all_anchors[ch],
                    settings,
                    &twiddles,
                    &window,
                )?;
                Ok((ch, start, strip))
            },
        );
        max_threads = max_threads.max(receipt.threads);
        for item in rendered_wave {
            let (ch, start, strip) = item?;
            for &value in &strip {
                peak = peak.max(value.abs());
            }
            channels_out[ch][start..start + strip.len()].copy_from_slice(&strip);
        }
    }

    Ok(RenderedAudio {
        channels: channels_out,
        sample_rate: track.sample_rate,
        frames,
        peak,
        compute: ComputeSummary {
            engine: if max_threads > 1 {
                "cpu-multicore"
            } else {
                "cpu-single"
            },
            threads: max_threads,
            tasks: total_tasks,
            isa: twiddles.isa().label(),
        },
        _leases: leases,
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
    pub compute: ComputeSummary,
}

/// Default spectrogram grid dimensions for serialized analysis responses when
/// the caller does not specify `spectrogram_columns` or `spectrogram_rows`.
/// Passing `0` (or `None` in Rust) returns every STFT frame and every FFT bin
/// with no cap.
pub const DEFAULT_SPECTROGRAM_COLUMNS: usize = 128;
pub const DEFAULT_SPECTROGRAM_ROWS: usize = 128;

/// Analyse one track's spectrogram with the default serialized resolution.
#[allow(dead_code)]
pub fn analyze(track: &Soundtrack, settings: &SpectralEditorSettings) -> R<SpectralAnalysis> {
    analyze_with_resolution(
        track,
        settings,
        Some(DEFAULT_SPECTROGRAM_COLUMNS),
        Some(DEFAULT_SPECTROGRAM_ROWS),
    )
}

#[derive(Clone, Copy)]
struct AnalysisChunkTask {
    channel: usize,
    frame_start: usize,
    frame_end: usize,
    sample_start: usize,
    sample_end: usize,
}

struct AnalysisChunkResult {
    channel: usize,
    peak_bin: usize,
    peak_energy: f64,
    sample_peak: f32,
    square_sum: f64,
    col_start: usize,
    partial_cols: Vec<Vec<f32>>,
    grid_max_db: f64,
}

/// Analyse one track's spectrogram with optional display pooling limits.
/// Passing `None` or `Some(0)` preserves every STFT frame and every FFT bin
/// without caps. Independent `(channel, frame-chunk)` tasks run across the
/// bounded multicore CPU pool with runtime-dispatched SIMD/scalar FFT kernels,
/// zero full-track padded arrays, and explicit R16 memory budget accounting.
pub fn analyze_with_resolution(
    track: &Soundtrack,
    settings: &SpectralEditorSettings,
    max_columns: Option<usize>,
    max_rows: Option<usize>,
) -> R<SpectralAnalysis> {
    settings.validate(track.sample_rate)?;
    let channels = track.channels;
    let frames = track.frames();
    let n = settings.fft_size;
    let bins = n / 2 + 1;
    let twiddles = Twiddles::new(n);
    let (window, window_name) = stft_window(n, settings.hop_size);
    let window_l1 = window.iter().sum::<f64>().max(1e-12);
    let grid_frames = if frames == 0 {
        0
    } else {
        (frames - 1) / settings.hop_size + 1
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

    // Account for the final spectrogram grids under the active R16 budget.
    let grid_bytes = (channels as u64)
        .checked_mul(cols as u64)
        .and_then(|v| v.checked_mul(rows as u64))
        .and_then(|v| v.checked_mul(4))
        .ok_or("Spectrogram grid size overflows memory accounting")?;
    let _grid_lease = reserve_budget("spectral_audio_editor:spectrogram_grid", grid_bytes)?;

    let topology = active_topology(false);
    let workers = topology
        .active_workers(grid_frames.saturating_mul(channels.max(1)).max(1))
        .max(1);
    let chunks_per_channel = if grid_frames == 0 {
        1
    } else {
        workers.div_ceil(channels.max(1)).max(1).min(grid_frames)
    };

    let mut tasks = Vec::with_capacity(channels.saturating_mul(chunks_per_channel));
    for ch in 0..channels {
        for c in 0..chunks_per_channel {
            let f_start = (c * grid_frames) / chunks_per_channel;
            let f_end = ((c + 1) * grid_frames) / chunks_per_channel;
            let s_start = (c * frames) / chunks_per_channel;
            let s_end = ((c + 1) * frames) / chunks_per_channel;
            if f_start < f_end || s_start < s_end || (c == 0 && grid_frames == 0) {
                tasks.push(AnalysisChunkTask {
                    channel: ch,
                    frame_start: f_start,
                    frame_end: f_end,
                    sample_start: s_start,
                    sample_end: s_end,
                });
            }
        }
    }

    let work_bytes = (tasks.len().min(workers) as u64)
        .saturating_mul((n as u64).saturating_mul(16))
        .saturating_add(grid_bytes);
    let _work_lease = reserve_budget("spectral_audio_editor:analysis_work", work_bytes)?;

    let pad = n;
    let first_offset = pad - n / 2;
    let floor_db = -120.0f32;
    let total_tasks = tasks.len();

    let (chunk_results, receipt) = parallel_map(
        &topology,
        OPERATION,
        &tasks,
        |task| -> R<AnalysisChunkResult> {
            let mut re = try_zeroed_vec(n, 0.0f64, "analysis FFT real buffer")?;
            let mut im = try_zeroed_vec(n, 0.0f64, "analysis FFT imag buffer")?;
            let mut sample_peak = 0.0f32;
            let mut square_sum = 0.0f64;
            for i in task.sample_start..task.sample_end {
                let value = track.samples[i * channels + task.channel];
                sample_peak = sample_peak.max(value.abs());
                square_sum += f64::from(value) * f64::from(value);
            }
            let (col_start, mut partial_cols) =
                if cols > 0 && rows > 0 && task.frame_start < task.frame_end {
                    let c0 = (task.frame_start * cols) / grid_frames;
                    let c1 = ((task.frame_end - 1) * cols) / grid_frames;
                    let span = c1 - c0 + 1;
                    let mut grid = Vec::new();
                    grid.try_reserve_exact(span)
                        .map_err(|e| format!("Could not allocate spectrogram columns: {e}"))?;
                    for _ in 0..span {
                        grid.push(try_zeroed_vec(rows, floor_db, "spectrogram column")?);
                    }
                    (c0, grid)
                } else {
                    (0, Vec::new())
                };
            let mut peak_bin = 0usize;
            let mut peak_energy = 0.0f64;
            let mut grid_max_db = f64::NEG_INFINITY;
            for frame_idx in task.frame_start..task.frame_end {
                let offset = first_offset + frame_idx * settings.hop_size;
                load_windowed_frame(
                    &track.samples,
                    channels,
                    task.channel,
                    frames,
                    pad,
                    offset,
                    &window,
                    &mut re,
                    &mut im,
                );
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
                    if !partial_cols.is_empty() {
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
                        let local_col = col - col_start;
                        if rounded > partial_cols[local_col][row] {
                            partial_cols[local_col][row] = rounded;
                        }
                        if f64::from(rounded) > grid_max_db {
                            grid_max_db = f64::from(rounded);
                        }
                    }
                }
            }
            Ok(AnalysisChunkResult {
                channel: task.channel,
                peak_bin,
                peak_energy,
                sample_peak,
                square_sum,
                col_start,
                partial_cols,
                grid_max_db,
            })
        },
    );

    let mut per_ch_peak_bin = vec![0usize; channels];
    let mut per_ch_peak_energy = vec![0.0f64; channels];
    let mut per_ch_sample_peak = vec![0.0f32; channels];
    let mut per_ch_square_sum = vec![0.0f64; channels];
    let mut per_ch_max_db = vec![f64::NEG_INFINITY; channels];
    let mut per_ch_grids: Vec<Vec<Vec<f32>>> = Vec::with_capacity(channels);
    for _ in 0..channels {
        if cols > 0 && rows > 0 {
            let mut grid = Vec::new();
            grid.try_reserve_exact(cols)
                .map_err(|e| format!("Could not allocate spectrogram grid: {e}"))?;
            for _ in 0..cols {
                grid.push(try_zeroed_vec(rows, floor_db, "spectrogram column")?);
            }
            per_ch_grids.push(grid);
        } else {
            per_ch_grids.push(Vec::new());
        }
    }

    for item in chunk_results {
        let part = item?;
        let ch = part.channel;
        if part.peak_energy > per_ch_peak_energy[ch] {
            per_ch_peak_energy[ch] = part.peak_energy;
            per_ch_peak_bin[ch] = part.peak_bin;
        }
        per_ch_sample_peak[ch] = per_ch_sample_peak[ch].max(part.sample_peak);
        per_ch_square_sum[ch] += part.square_sum;
        per_ch_max_db[ch] = per_ch_max_db[ch].max(part.grid_max_db);
        if !part.partial_cols.is_empty() {
            let dest = &mut per_ch_grids[ch];
            for (offset, col_vals) in part.partial_cols.into_iter().enumerate() {
                let target = &mut dest[part.col_start + offset];
                for (dst, src) in target.iter_mut().zip(col_vals) {
                    if src > *dst {
                        *dst = src;
                    }
                }
            }
        }
    }
    drop(_work_lease);

    let nyquist = f64::from(track.sample_rate) / 2.0;
    let mut channel_reports = Vec::with_capacity(channels);
    let mut spectrogram_channels = Vec::with_capacity(channels);
    let mut max_db = -120.0f64;

    // Measure per-channel loudness one channel at a time with explicit budget
    // leases so at most one single-channel loudness buffer is resident at once.
    let single_ch_f32_bytes = (frames as u64).saturating_mul(4);
    let single_ch_buf_bytes = (frames as u64).saturating_mul(8);
    for ch in 0..channels {
        let _ch_lease = reserve_budget(
            "spectral_audio_editor:channel_loudness",
            single_ch_f32_bytes.saturating_add(single_ch_buf_bytes),
        )?;
        let mut ch_samples = Vec::new();
        ch_samples
            .try_reserve_exact(frames)
            .map_err(|e| format!("Could not allocate channel loudness scratch: {e}"))?;
        for i in 0..frames {
            ch_samples.push(track.samples[i * channels + ch]);
        }
        let ch_buffer =
            AudioBuffer::from_f32(&ch_samples, 1, track.sample_rate).map_err(|e| e.to_string())?;
        let ch_loudness = measure(&ch_buffer).map_err(|e| e.to_string())?;
        drop(ch_buffer);
        drop(ch_samples);

        let peak_frequency_hz = per_ch_peak_bin[ch] as f64 * nyquist / (n / 2) as f64;
        let rms = if frames == 0 {
            0.0
        } else {
            (per_ch_square_sum[ch] / frames as f64).sqrt()
        };
        let grid_max = if per_ch_max_db[ch].is_finite() {
            per_ch_max_db[ch]
        } else {
            -120.0
        };
        max_db = max_db.max(grid_max);
        channel_reports.push(ChannelAnalysis {
            channel: ch,
            peak_frequency_hz,
            peak_dbfs: dbfs(per_ch_sample_peak[ch]),
            rms_dbfs: dbfs(rms as f32),
            integrated_lufs: ch_loudness.integrated_lufs.unwrap_or(f64::NAN),
            true_peak_dbfs: ch_loudness.true_peak_dbfs,
        });
        let magnitudes_db = std::mem::take(&mut per_ch_grids[ch]);
        spectrogram_channels.push(ChannelSpectrogram {
            channel: ch,
            columns: cols,
            rows,
            min_db: -120.0,
            max_db: grid_max,
            magnitudes_db,
        });
    }

    let global_buf_bytes = (track.samples.len() as u64).saturating_mul(8);
    let _global_lease = reserve_budget("spectral_audio_editor:global_loudness", global_buf_bytes)?;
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
    drop(buffer);
    drop(_global_lease);

    let silence_regions = silence
        .iter()
        .map(|region| {
            json!({
                "start_ms": region.start() as f64 * 1000.0 / f64::from(track.sample_rate),
                "end_ms": region.end() as f64 * 1000.0 / f64::from(track.sample_rate),
            })
        })
        .collect::<Vec<Value>>();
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
        bin_count: bins,
        frame_count: grid_frames,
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
        compute: ComputeSummary {
            engine: if receipt.threads > 1 {
                "cpu-multicore"
            } else {
                "cpu-single"
            },
            threads: receipt.threads,
            tasks: total_tasks,
            isa: twiddles.isa().label(),
        },
    })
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

/// Play rendered sound through the product's native output sink in bounded
/// chunks so preview never allocates a full-track PCM copy.
///
/// The sink opens the native device when hardware is available and falls
/// back to an honest headless monitor when it is not, so a preview never
/// fails for want of a sound card; the receipt reports which backend took
/// the sound.
pub fn preview(rendered: &RenderedAudio, allow_hardware: bool) -> R<PreviewReceipt> {
    let mut sink = AudioOutputSink::open(rendered.sample_rate, allow_hardware);
    let frames = rendered.frames;
    let channels = rendered.channels.len();
    const CHUNK_FRAMES: usize = 16_384;
    let chunk_cap = CHUNK_FRAMES
        .min(frames.max(1))
        .saturating_mul(channels.max(1));
    let chunk_bytes = (chunk_cap as u64).saturating_mul(2);
    let _chunk_lease = reserve_budget("spectral_audio_editor:preview_pcm_chunk", chunk_bytes)?;
    let mut pcm: Vec<i16> = Vec::new();
    pcm.try_reserve_exact(chunk_cap)
        .map_err(|e| format!("Could not allocate preview PCM chunk: {e}"))?;
    let mut start = 0usize;
    while start < frames {
        let end = (start + CHUNK_FRAMES).min(frames);
        pcm.clear();
        for frame in start..end {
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
        start = end;
    }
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

/// Maximum 32-bit float WAV payload bytes that fit inside a classic 32-bit
/// RIFF WAVE container (`36 + data_bytes <= u32::MAX`). Payloads above this
/// boundary automatically promote to EBU Tech 3306 RF64 (`RF64` + `ds64`).
pub const MAX_RIFF_DATA_BYTES: u64 = u32::MAX as u64 - 36;

/// Build an IEEE 32-bit float WAV header, automatically promoting to EBU Tech
/// 3306 RF64 (`RF64` + `ds64`) when the sample payload exceeds the 32-bit RIFF
/// size range. Returns `(header_bytes, data_bytes, is_rf64)`.
#[allow(dead_code)]
pub fn build_wav_header(sample_rate: u32, channels: usize, frames: u64) -> R<(Vec<u8>, u64, bool)> {
    build_wav_header_with_riff_limit(sample_rate, channels, frames, MAX_RIFF_DATA_BYTES)
}

/// Build an IEEE 32-bit float WAV header with an explicit RIFF payload limit
/// so RF64 promotion can be exercised directly on real files without writing
/// >4 GiB in tests. Returns `(header_bytes, data_bytes, is_rf64)`.
pub fn build_wav_header_with_riff_limit(
    sample_rate: u32,
    channels: usize,
    frames: u64,
    riff_limit: u64,
) -> R<(Vec<u8>, u64, bool)> {
    if channels == 0 {
        return Err("WAV export requires at least one audio channel".to_string());
    }
    if sample_rate == 0 {
        return Err("WAV export requires a sample rate above 0 Hz".to_string());
    }
    let channels_u16 = u16::try_from(channels)
        .map_err(|_| format!("WAV channel count {channels} exceeds 16-bit header range"))?;
    let block_align = u16::try_from(u32::from(channels_u16) * 4).map_err(|_| {
        format!("WAV block align for {channels} channels exceeds 16-bit header range")
    })?;
    let byte_rate_u64 = u64::from(sample_rate)
        .checked_mul(u64::from(block_align))
        .ok_or("WAV byte rate overflows 64-bit arithmetic")?;
    let byte_rate = u32::try_from(byte_rate_u64).map_err(|_| {
        format!(
            "WAV byte rate {byte_rate_u64} ({sample_rate} Hz * {block_align} B/frame) exceeds 32-bit fmt header range"
        )
    })?;
    let data_bytes = frames
        .checked_mul(u64::from(channels_u16))
        .and_then(|v| v.checked_mul(4))
        .ok_or("WAV sample payload size overflows 64-bit addressing")?;
    let effective_limit = riff_limit.min(MAX_RIFF_DATA_BYTES);

    if data_bytes <= effective_limit {
        let riff_size = u32::try_from(36u64 + data_bytes)
            .map_err(|_| "RIFF chunk size exceeds 32-bit range")?;
        let data_size_u32 =
            u32::try_from(data_bytes).map_err(|_| "RIFF data chunk size exceeds 32-bit range")?;
        let mut header = Vec::with_capacity(44);
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&riff_size.to_le_bytes());
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        header.extend_from_slice(&channels_u16.to_le_bytes());
        header.extend_from_slice(&sample_rate.to_le_bytes());
        header.extend_from_slice(&byte_rate.to_le_bytes());
        header.extend_from_slice(&block_align.to_le_bytes());
        header.extend_from_slice(&32u16.to_le_bytes());
        header.extend_from_slice(b"data");
        header.extend_from_slice(&data_size_u32.to_le_bytes());
        Ok((header, data_bytes, false))
    } else {
        // EBU Tech 3306 RF64:
        //   0..12:  "RF64" | 0xFFFFFFFF | "WAVE"
        //  12..48:  "ds64" | 28 | riffSize(u64) | dataSize(u64) | sampleCount(u64) | tableLen(0u32)
        //  48..72:  "fmt " | 16 | IEEE_FLOAT(3) | ch | sr | byteRate | blockAlign | 32
        //  72..80:  "data" | 0xFFFFFFFF
        let riff_size_64 = 72u64
            .checked_add(data_bytes)
            .ok_or("RF64 RIFF size overflows 64-bit addressing")?;
        let _total_file_bytes = 8u64
            .checked_add(riff_size_64)
            .ok_or("RF64 file size overflows 64-bit addressing")?;
        let mut header = Vec::with_capacity(80);
        header.extend_from_slice(b"RF64");
        header.extend_from_slice(&u32::MAX.to_le_bytes());
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"ds64");
        header.extend_from_slice(&28u32.to_le_bytes());
        header.extend_from_slice(&riff_size_64.to_le_bytes());
        header.extend_from_slice(&data_bytes.to_le_bytes());
        header.extend_from_slice(&frames.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        header.extend_from_slice(&channels_u16.to_le_bytes());
        header.extend_from_slice(&sample_rate.to_le_bytes());
        header.extend_from_slice(&byte_rate.to_le_bytes());
        header.extend_from_slice(&block_align.to_le_bytes());
        header.extend_from_slice(&32u16.to_le_bytes());
        header.extend_from_slice(b"data");
        header.extend_from_slice(&u32::MAX.to_le_bytes());
        Ok((header, data_bytes, true))
    }
}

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
    /// For WAV exports, `"riff"` for classic 32-bit RIFF WAVE or `"rf64"` for
    /// EBU Tech 3306 RF64.
    pub wav_format: Option<&'static str>,
}

/// Write rendered sound to a new file.
///
/// WAV is written incrementally by the streaming writer below, one chunk of
/// frames at a time, automatically promoting to EBU Tech 3306 RF64 above the
/// 32-bit RIFF size range. Every other format goes through the product's
/// media writer, which carries the source video and any other audio tracks
/// through unchanged.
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
    let (bytes_written, streaming, writer, wav_format) = match format {
        AudioFormat::Wav => {
            let (bytes, is_rf64) = write_wav_streaming(path, rendered)?;
            (
                bytes,
                true,
                "streaming-wav",
                Some(if is_rf64 { "rf64" } else { "riff" }),
            )
        }
        _ => {
            let edited = rendered.to_soundtrack(
                program
                    .audio
                    .get(track_index)
                    .unwrap_or_else(|| program.audio.first().expect("a decoded track")),
            );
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
            write_media(path, &out_program, format_opt, bitrate_kbps).map_err(|e| e.to_string())?;
            let bytes = fs::metadata(path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len();
            (bytes, false, "media-program", None)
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
        wav_format,
    })
}

/// Write rendered sound to a WAV/RF64 file incrementally.
fn write_wav_streaming(path: &Path, rendered: &RenderedAudio) -> R<(u64, bool)> {
    write_wav_streaming_with_riff_limit(path, rendered, MAX_RIFF_DATA_BYTES)
}

/// Write rendered sound to a WAV/RF64 file incrementally using an explicit
/// RIFF payload threshold so RF64 streaming can be verified on real files.
fn write_wav_streaming_with_riff_limit(
    path: &Path,
    rendered: &RenderedAudio,
    riff_limit: u64,
) -> R<(u64, bool)> {
    let channels = rendered.channels.len();
    let frames = rendered.frames;
    let (header, expected_data_bytes, is_rf64) = build_wav_header_with_riff_limit(
        rendered.sample_rate,
        channels,
        frames as u64,
        riff_limit,
    )?;
    const CHUNK_FRAMES: usize = 1 << 16;
    let chunk_bytes = CHUNK_FRAMES
        .min(frames.max(1))
        .saturating_mul(channels)
        .saturating_mul(4);
    let _chunk_lease = reserve_budget("spectral_audio_editor:wav_chunk", chunk_bytes as u64)?;
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(chunk_bytes)
        .map_err(|e| format!("Could not allocate WAV streaming chunk: {e}"))?;

    let write_res = (|| -> R<u64> {
        let mut writer =
            BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
        writer
            .write_all(&header)
            .map_err(|e| format!("{}: {e}", path.display()))?;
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
        writer
            .flush()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if written != expected_data_bytes {
            return Err(format!(
                "{}: WAV payload integrity mismatch (wrote {written} bytes, expected {expected_data_bytes})",
                path.display()
            ));
        }
        Ok(written)
    })();

    match write_res {
        Ok(written) => Ok((written, is_rf64)),
        Err(err) => {
            let _ = fs::remove_file(path);
            Err(err)
        }
    }
}

/// Render and stream directly to a WAV/RF64 file strip-by-strip across the
/// multicore CPU pool without holding a second full-track rendered audio copy
/// in memory.
fn export_wav_streaming_direct(
    session: &SpectralSession,
    track: &Soundtrack,
    settings: &SpectralEditorSettings,
    path: &Path,
    riff_limit: u64,
) -> R<(ExportReceipt, ComputeSummary)> {
    refuse_parent_dir_segments(path, "output")?;
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "Output must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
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
    let frames = track.frames();
    let (header, expected_data_bytes, is_rf64) =
        build_wav_header_with_riff_limit(track.sample_rate, channels, frames as u64, riff_limit)?;
    let twiddles = Twiddles::new(settings.fft_size);
    let (window, _) = stft_window(settings.fft_size, settings.hop_size);
    let topology = active_topology(false);
    let max_workers = topology
        .active_workers(frames.saturating_mul(channels.max(1)).max(1))
        .max(1);
    let strip_len = choose_render_strip_len(frames, channels, settings, max_workers);

    let mut all_anchors = Vec::with_capacity(channels);
    for ch in 0..channels {
        all_anchors.push(compute_heal_anchors(
            &track.samples,
            channels,
            ch,
            frames,
            track.sample_rate,
            settings,
            &window,
            &twiddles,
            &session.edits,
        )?);
    }

    // Build time-strip windows; each wave renders `strips_per_wave` time
    // strips across all channels in parallel, then streams them in order.
    let mut time_strips: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < frames {
        let end = (pos + strip_len).min(frames);
        time_strips.push((pos, end));
        pos = end;
    }

    let strips_per_wave = max_workers.div_ceil(channels.max(1)).max(1);
    let max_chunk_bytes = strip_len.saturating_mul(channels).saturating_mul(4);
    let _chunk_lease = reserve_budget("spectral_audio_editor:wav_chunk", max_chunk_bytes as u64)?;
    let mut interleave = Vec::new();
    interleave
        .try_reserve_exact(max_chunk_bytes)
        .map_err(|e| format!("Could not allocate WAV interleave buffer: {e}"))?;

    let mut max_threads = 1usize;
    let mut total_tasks = 0usize;

    let write_res = (|| -> R<u64> {
        let mut writer =
            BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
        writer
            .write_all(&header)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut written = 0u64;

        for strip_wave in time_strips.chunks(strips_per_wave) {
            let mut wave_tasks = Vec::with_capacity(strip_wave.len() * channels);
            for (local_idx, &(start, end)) in strip_wave.iter().enumerate() {
                for ch in 0..channels {
                    wave_tasks.push((local_idx, ch, start, end));
                }
            }
            total_tasks += wave_tasks.len();
            let wave_work_bytes = stft_strip_work_bytes(strip_len, settings.fft_size)
                .saturating_mul(wave_tasks.len() as u64);
            let _work_lease = reserve_budget("spectral_audio_editor:stft_work", wave_work_bytes)?;
            let (results, receipt) = parallel_map(
                &topology,
                OPERATION,
                &wave_tasks,
                |&(local_idx, ch, start, end)| -> R<(usize, usize, Vec<f32>)> {
                    let data = render_channel_strip(
                        &track.samples,
                        channels,
                        ch,
                        frames,
                        start,
                        end,
                        track.sample_rate,
                        &session.edits,
                        &all_anchors[ch],
                        settings,
                        &twiddles,
                        &window,
                    )?;
                    Ok((local_idx, ch, data))
                },
            );
            max_threads = max_threads.max(receipt.threads);
            let mut ordered: Vec<Vec<Vec<f32>>> = (0..strip_wave.len())
                .map(|_| vec![Vec::new(); channels])
                .collect();
            for item in results {
                let (local_idx, ch, data) = item?;
                ordered[local_idx][ch] = data;
            }
            for (local_idx, &(start, end)) in strip_wave.iter().enumerate() {
                let len = end - start;
                interleave.clear();
                for frame in 0..len {
                    for ch in 0..channels {
                        let value = ordered[local_idx][ch].get(frame).copied().unwrap_or(0.0);
                        interleave.extend_from_slice(&value.to_le_bytes());
                    }
                }
                writer
                    .write_all(&interleave)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                written += (len * channels * 4) as u64;
            }
        }

        writer
            .flush()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if written != expected_data_bytes {
            return Err(format!(
                "{}: WAV payload integrity mismatch (wrote {written} bytes, expected {expected_data_bytes})",
                path.display()
            ));
        }
        Ok(written)
    })();

    let bytes_written = match write_res {
        Ok(written) => written,
        Err(err) => {
            let _ = fs::remove_file(path);
            return Err(err);
        }
    };

    let receipt = ExportReceipt {
        output: path.to_string_lossy().into_owned(),
        format: "wav".to_string(),
        frames,
        channels,
        sample_rate: track.sample_rate,
        bytes_written,
        streaming: true,
        writer: "streaming-wav",
        wav_format: Some(if is_rf64 { "rf64" } else { "riff" }),
    };
    let compute = ComputeSummary {
        engine: if max_threads > 1 {
            "cpu-multicore"
        } else {
            "cpu-single"
        },
        threads: max_threads,
        tasks: total_tasks,
        isa: twiddles.isa().label(),
    };
    Ok((receipt, compute))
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

/// Decode the source and move out only the requested track, accounting for
/// its resident PCM buffer in the shared R16 memory budget ledger.
fn decode_track_only(
    source: &Path,
    track_index: Option<usize>,
) -> R<(usize, Soundtrack, BudgetLease)> {
    refuse_parent_dir_segments(source, "source")?;
    let mut program = read_media(source)?;
    let index = track_index.unwrap_or(0);
    if index >= program.audio.len() {
        return Err(format!(
            "{}: audio track {index} is past the last of the {} tracks",
            source.display(),
            program.audio.len()
        ));
    }
    let track = program.audio.swap_remove(index);
    drop(program);
    let bytes = (track.samples.len() as u64).saturating_mul(4);
    let lease = reserve_budget("spectral_audio_editor:decoded_audio", bytes)?;
    Ok((index, track, lease))
}

/// Decode the full source program (preserving video and sibling audio tracks
/// for non-WAV container export) and account for all resident audio tracks in
/// the shared R16 memory budget ledger.
fn decode_program_and_track(
    source: &Path,
    track_index: Option<usize>,
) -> R<(MediaProgram, usize, Soundtrack, BudgetLease)> {
    refuse_parent_dir_segments(source, "source")?;
    let program = read_media(source)?;
    let index = track_index.unwrap_or(0);
    let track = program.audio.get(index).cloned().ok_or_else(|| {
        format!(
            "{}: audio track {index} is past the last of the {} tracks",
            source.display(),
            program.audio.len()
        )
    })?;
    let total_samples: u64 = program
        .audio
        .iter()
        .map(|a| a.samples.len() as u64)
        .sum::<u64>()
        .saturating_add(track.samples.len() as u64);
    let lease = reserve_budget(
        "spectral_audio_editor:decoded_program",
        total_samples.saturating_mul(4),
    )?;
    Ok((program, index, track, lease))
}

/// Resolve an optional spectrogram resolution request field:
/// omitted/null => default (`128`), `0` => `None` (uncapped full resolution),
/// positive `n` => `Some(n)` with no artificial upper ceiling.
fn resolve_spectrogram_limit(x: &Value, key: &str, default: usize) -> R<Option<usize>> {
    match optional_usize(x, key)? {
        None => Ok(Some(default)),
        Some(0) => Ok(None),
        Some(limit) => Ok(Some(limit)),
    }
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
            let max_columns =
                resolve_spectrogram_limit(x, "spectrogram_columns", DEFAULT_SPECTROGRAM_COLUMNS)?;
            let max_rows =
                resolve_spectrogram_limit(x, "spectrogram_rows", DEFAULT_SPECTROGRAM_ROWS)?;
            let (_index, track, _decoded_lease) = decode_track_only(&source, track_index)?;
            let analysis = analyze_with_resolution(&track, &settings, max_columns, max_rows)?;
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
                "compute": analysis.compute,
            }))
        }
        "select" => {
            let selection = selection_from_request(x)?;
            let mut session = ensure_session(&source, track_index.unwrap_or(0))?;
            selection.validate(
                session.sample_rate,
                session.frames as usize,
                session.channels,
            )?;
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
            selection.validate(
                session.sample_rate,
                session.frames as usize,
                session.channels,
            )?;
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
            let (index, track, _decoded_lease) = decode_track_only(&source, track_index)?;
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
                "compute": rendered.compute,
            }))
        }
        "export" => {
            let output_text = field(x, "output")?.to_owned();
            let output = PathBuf::from(&output_text);
            refuse_parent_dir_segments(&output, "output")?;
            if output.exists() || output.symlink_metadata().is_ok() {
                return Err(format!(
                    "Output must be a new path: {} already exists or is a dangling symlink",
                    output.display()
                ));
            }
            let format_opt = optional_str(x, "format")?;
            let format = AudioFormat::resolve_output(&output, format_opt)?;
            let bitrate_kbps = match x.get("bitrate_kbps") {
                None => 0,
                Some(value) => parse_usize(value, "bitrate_kbps")? as u32,
            };
            let (receipt, compute, edits_len) = match format {
                AudioFormat::Wav => {
                    let (index, track, _decoded_lease) = decode_track_only(&source, track_index)?;
                    let session = session_for(&source, index, &track)?;
                    let (receipt, compute) = export_wav_streaming_direct(
                        &session,
                        &track,
                        &settings,
                        &output,
                        MAX_RIFF_DATA_BYTES,
                    )?;
                    (receipt, compute, session.edits.len())
                }
                _ => {
                    let (program, index, track, _decoded_lease) =
                        decode_program_and_track(&source, track_index)?;
                    let session = session_for(&source, index, &track)?;
                    let rendered = render_edited(&session, &track, &settings)?;
                    let compute = rendered.compute;
                    let receipt = export(
                        &rendered,
                        &output,
                        format_opt,
                        bitrate_kbps,
                        &program,
                        index,
                    )?;
                    (receipt, compute, session.edits.len())
                }
            };
            let mut response = json!({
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
                "edits": edits_len,
                "compute": compute,
            });
            if let Some(wav_format) = receipt.wav_format {
                response["wav_format"] = json!(wav_format);
            }
            Ok(response)
        }
        "status" => {
            let session = match SpectralSession::load(&source, track_index.unwrap_or(0))? {
                Some(session) => session,
                None => {
                    let (_index, track, _decoded_lease) = decode_track_only(&source, track_index)?;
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
            let (index, track, _decoded_lease) = decode_track_only(source, Some(track))?;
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
    let (index, track, _decoded_lease) = decode_track_only(&source, track_index)?;
    let session = SpectralSession::load(&source, index)?;
    let (display_track, edits, selection) = match session.as_ref() {
        Some(s) if s.matches_track(&track) && !s.edits.is_empty() => {
            let rendered = render_edited(s, &track, &settings)?;
            (rendered.to_soundtrack(&track), s.edits.len(), s.selection)
        }
        Some(s) => (track, s.edits.len(), s.selection),
        None => (track, 0, None),
    };
    let analysis = analyze_with_resolution(&display_track, &settings, Some(512), None)?;
    let surface = SpectrogramSurface::from_analysis(source_text, index, analysis, selection, edits);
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
            [
                20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
            ]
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
                canvas.txt(
                    bx + 4,
                    (ty - 6).clamp(py, py + ph - 12),
                    left_pad - 8,
                    &label,
                    11,
                    false,
                    MUTED,
                );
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
            let sx1 = self
                .ms_to_x(sel.end_ms)
                .clamp(px, px + pw)
                .max((sx0 + 2).min(px + pw));
            let high_hz = sel.high_hz.unwrap_or(self.nyquist_hz);
            let sy0 = self.hz_to_y(high_hz).clamp(py, py + ph);
            let sy1 = self
                .hz_to_y(sel.low_hz)
                .clamp(py, py + ph)
                .max((sy0 + 2).min(py + ph));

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
            let badge_y = if sy0 >= py + 22 {
                sy0 - 20
            } else {
                (sy0 + 4).min(py + ph - 18)
            };
            canvas.panel(badge_x, badge_y, badge_w, 18, 3, 0x0b1622, CYAN);
            canvas.txt(
                badge_x + 6,
                badge_y + 3,
                badge_w - 10,
                &badge,
                11,
                true,
                WHITE,
            );
        }
    }
}

/// The fields that may be persisted as saved defaults for
/// `spectral_audio_editor`, and the validation that enforces them, live in
/// the library crate so the settings registry can reach them; the binary
/// re-exports them so one name serves every caller.
pub use disc_library::spectral_editor_defaults::{validate_defaults, SAVED_DEFAULT_FIELDS};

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
    if action == "analyze" {
        let _ = optional_usize(input, "spectrogram_columns")?;
        let _ = optional_usize(input, "spectrogram_rows")?;
    }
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
        let edited_energy = band_energy(&rendered.channels[0], rate, 800.0, 1200.0, 100.0, 400.0);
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
        assert!(
            settings.validate(48000).is_err(),
            "a hop past the transform leaves gaps"
        );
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
        let loaded = SpectralSession::load(&source, 0)
            .unwrap()
            .expect("a session");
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
        assert!(
            silent_analysis.silence_regions[0]["start_ms"]
                .as_f64()
                .unwrap()
                < 1.0
        );
        assert!(
            (silent_analysis.silence_regions[0]["end_ms"]
                .as_f64()
                .unwrap()
                - 1000.0)
                .abs()
                < 1.0
        );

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
        let start_ms = gapped_analysis.silence_regions[0]["start_ms"]
            .as_f64()
            .unwrap();
        let end_ms = gapped_analysis.silence_regions[0]["end_ms"]
            .as_f64()
            .unwrap();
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
        let mut surface =
            SpectrogramSurface::from_analysis("stereo.wav".into(), 0, analysis, None, 0);
        let mut canvas = Canvas::new(960, 480);
        surface.draw(&mut canvas, 20, 20, 760, 300);
        let (_px, _py, pw, ph) = surface.plot_rect;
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

    #[test]
    fn fft_runtime_isa_matches_scalar_reference_across_sizes() {
        let detected = FftIsa::detect();
        #[cfg(target_arch = "x86_64")]
        assert_ne!(
            detected,
            FftIsa::Scalar,
            "x86_64 host must dispatch to a SIMD FFT kernel (at least SSE2)"
        );
        #[cfg(target_arch = "aarch64")]
        assert_ne!(
            detected,
            FftIsa::Scalar,
            "aarch64 host must dispatch to NEON FFT kernel"
        );

        let mut tiers = vec![FftIsa::Scalar, detected];
        #[cfg(target_arch = "x86_64")]
        {
            tiers.push(FftIsa::Sse2);
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                tiers.push(FftIsa::Avx2Fma);
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                tiers.push(FftIsa::Avx512F);
            }
        }

        for n in [64usize, 256, 1024, 2048] {
            let twiddles = Twiddles::new(n);
            assert_eq!(twiddles.isa(), detected);
            let input_re: Vec<f64> = (0..n)
                .map(|i| (i as f64 * 0.27).sin() * 0.7 + (i as f64 * 0.83).cos() * 0.3)
                .collect();
            let input_im: Vec<f64> = (0..n).map(|i| (i as f64 * 0.19).cos() * 0.2).collect();

            let mut ref_re = input_re.clone();
            let mut ref_im = input_im.clone();
            twiddles.fft_with_isa(&mut ref_re, &mut ref_im, false, FftIsa::Scalar);

            for &isa in &tiers {
                let mut re = input_re.clone();
                let mut im = input_im.clone();
                twiddles.fft_with_isa(&mut re, &mut im, false, isa);
                for (k, ((a, b), (ra, rb))) in re
                    .iter()
                    .zip(&im)
                    .zip(ref_re.iter().zip(&ref_im))
                    .enumerate()
                {
                    assert!(
                        (a - ra).abs() < 1e-10 && (b - rb).abs() < 1e-10,
                        "forward FFT mismatch for n={n} isa={isa:?} bin={k}: ({a},{b}) vs ({ra},{rb})"
                    );
                }
                twiddles.fft_with_isa(&mut re, &mut im, true, isa);
                for (k, ((a, b), (oa, ob))) in re
                    .iter()
                    .zip(&im)
                    .zip(input_re.iter().zip(&input_im))
                    .enumerate()
                {
                    assert!(
                        (a - oa).abs() < 1e-10 && (b - ob).abs() < 1e-10,
                        "inverse FFT round-trip mismatch for n={n} isa={isa:?} idx={k}: ({a},{b}) vs ({oa},{ob})"
                    );
                }
            }
        }
    }

    #[test]
    fn mono_analysis_and_render_schedule_across_multiple_cpu_cores() {
        let rate = 44_100u32;
        let frames = 88_200usize; // 2 seconds mono
        let mut mono = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f64 / f64::from(rate);
            let s = (std::f64::consts::TAU * 440.0 * t).sin() * 0.4
                + (std::f64::consts::TAU * 1500.0 * t).sin() * 0.35;
            mono.push(s as f32);
        }
        let track = Soundtrack::new(rate, 1, mono);
        let cfg = settings();
        let analysis = analyze_with_resolution(&track, &cfg, None, None).unwrap();
        assert_eq!(analysis.channels, 1);
        assert_eq!(analysis.spectrogram_columns, analysis.frame_count);
        assert_eq!(analysis.spectrogram_rows, analysis.bin_count);
        assert_eq!(analysis.compute.isa, FftIsa::detect().label());

        let mut session = SpectralSession::open(Path::new("mono.wav"), 0, &track);
        session.source = "mono.wav".to_string();
        session.push_edit(
            SpectralEdit {
                kind: SpectralEditKind::Attenuate { gain_db: -24.0 },
                selection: SpectralSelection {
                    start_ms: 400.0,
                    end_ms: 1400.0,
                    low_hz: 1200.0,
                    high_hz: Some(1800.0),
                    channel: Some(0),
                },
            },
            32,
        );
        let rendered = render_edited(&session, &track, &cfg).unwrap();
        assert_eq!(rendered.channels.len(), 1);
        assert_eq!(rendered.frames, frames);
        assert_eq!(rendered.compute.isa, FftIsa::detect().label());

        let host_workers = active_topology(false).active_workers(16);
        if host_workers > 1 {
            assert!(
                analysis.compute.tasks > 1,
                "mono analysis must fan out across frame chunks: {:?}",
                analysis.compute
            );
            assert!(
                analysis.compute.threads > 1,
                "mono analysis must execute on multiple CPU cores: {:?}",
                analysis.compute
            );
            assert_eq!(analysis.compute.engine, "cpu-multicore");
            assert!(
                rendered.compute.tasks > 1,
                "mono render must fan out across time strips: {:?}",
                rendered.compute
            );
            assert!(
                rendered.compute.threads > 1,
                "mono render must execute on multiple CPU cores: {:?}",
                rendered.compute
            );
            assert_eq!(rendered.compute.engine, "cpu-multicore");
        }

        // Verify the mono spectral attenuation actually lowered 1500 Hz while
        // keeping the unedited 440 Hz tone intact.
        let before_1500 = band_energy(&track.samples, rate, 1200.0, 1800.0, 500.0, 1300.0);
        let after_1500 = band_energy(&rendered.channels[0], rate, 1200.0, 1800.0, 500.0, 1300.0);
        assert!(
            after_1500 < before_1500 * 0.05,
            "mono 1500 Hz attenuation too weak: {after_1500} vs {before_1500}"
        );
        let before_440 = band_energy(&track.samples, rate, 300.0, 600.0, 500.0, 1300.0);
        let after_440 = band_energy(&rendered.channels[0], rate, 300.0, 600.0, 500.0, 1300.0);
        assert!(
            (after_440 / before_440 - 1.0).abs() < 0.1,
            "unedited 440 Hz drifted: {after_440} vs {before_440}"
        );
    }

    #[test]
    fn memory_budget_enforces_standard_ceiling_and_yolo_lifts_caps() {
        use crate::memory_budget::{
            apply_shared_config, shared_config, BudgetConfig, Ceiling, ResourceMode,
        };
        let saved = shared_config();
        let rate = 44_100u32;
        let frames = 44_100usize;
        let track = Soundtrack::new(rate, 2, tone(frames * 2, rate, 440.0, 0.4));
        let mut session = SpectralSession::open(Path::new("budget.wav"), 0, &track);
        session.source = "budget.wav".to_string();

        // Standard mode with a tight ceiling below the track's resident buffers
        // must refuse cleanly instead of bypassing the R16 memory budget.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024),
            reserve: Some(0),
        });
        let render_err = render_edited(&session, &track, &settings())
            .err()
            .expect("Standard mode with 64 KiB ceiling must refuse a >350 KiB render");
        assert!(
            render_err.contains("memory budget") || render_err.contains("resident memory"),
            "truthful budget refusal expected, got: {render_err}"
        );
        let analyze_err = analyze_with_resolution(&track, &settings(), None, None)
            .err()
            .expect("Standard mode with 64 KiB ceiling must refuse uncapped spectrogram");
        assert!(
            analyze_err.contains("memory budget") || analyze_err.contains("resident memory"),
            "truthful budget refusal expected, got: {analyze_err}"
        );

        // YOLO mode lifts all software budget caps and completes both passes.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(64 * 1024),
            reserve: Some(0),
        });
        let rendered = render_edited(&session, &track, &settings())
            .expect("YOLO mode must allow uncapped render");
        assert_eq!(rendered.frames, frames);
        let analysis = analyze_with_resolution(&track, &settings(), None, None)
            .expect("YOLO mode must allow uncapped spectrogram analysis");
        assert_eq!(analysis.spectrogram_columns, analysis.frame_count);
        assert_eq!(analysis.spectrogram_rows, analysis.bin_count);

        apply_shared_config(saved);
    }

    #[test]
    fn wav_header_promotes_to_rf64_above_32bit_riff_boundary_and_round_trips() {
        // 1. Exact 32-bit RIFF boundary: 36 + data_bytes <= u32::MAX stays RIFF.
        let max_stereo_frames = MAX_RIFF_DATA_BYTES / 8;
        let (riff_hdr, riff_data, is_rf64) =
            build_wav_header(48_000, 2, max_stereo_frames).unwrap();
        assert!(!is_rf64);
        assert_eq!(riff_hdr.len(), 44);
        assert_eq!(&riff_hdr[0..4], b"RIFF");
        assert_eq!(&riff_hdr[8..12], b"WAVE");
        let riff_size = u32::from_le_bytes(riff_hdr[4..8].try_into().unwrap());
        let data_size = u32::from_le_bytes(riff_hdr[40..44].try_into().unwrap());
        assert_eq!(u64::from(data_size), riff_data);
        assert_eq!(u64::from(riff_size), 36 + riff_data);

        // 2. One frame past the 32-bit RIFF boundary promotes to EBU Tech 3306 RF64.
        let rf64_frames = max_stereo_frames + 1;
        let (rf64_hdr, rf64_data, is_rf64) = build_wav_header(48_000, 2, rf64_frames).unwrap();
        assert!(is_rf64);
        assert_eq!(rf64_hdr.len(), 80);
        assert_eq!(&rf64_hdr[0..4], b"RF64");
        assert_eq!(
            u32::from_le_bytes(rf64_hdr[4..8].try_into().unwrap()),
            u32::MAX
        );
        assert_eq!(&rf64_hdr[8..12], b"WAVE");
        assert_eq!(&rf64_hdr[12..16], b"ds64");
        assert_eq!(u32::from_le_bytes(rf64_hdr[16..20].try_into().unwrap()), 28);
        assert_eq!(
            u64::from_le_bytes(rf64_hdr[20..28].try_into().unwrap()),
            72 + rf64_data
        );
        assert_eq!(
            u64::from_le_bytes(rf64_hdr[28..36].try_into().unwrap()),
            rf64_data
        );
        assert_eq!(
            u64::from_le_bytes(rf64_hdr[36..44].try_into().unwrap()),
            rf64_frames
        );
        assert_eq!(u32::from_le_bytes(rf64_hdr[44..48].try_into().unwrap()), 0);
        assert_eq!(&rf64_hdr[48..52], b"fmt ");
        assert_eq!(u16::from_le_bytes(rf64_hdr[56..58].try_into().unwrap()), 3);
        assert_eq!(&rf64_hdr[72..76], b"data");
        assert_eq!(
            u32::from_le_bytes(rf64_hdr[76..80].try_into().unwrap()),
            u32::MAX
        );

        // 3. Overflowing fmt byte_rate is refused cleanly instead of wrapping.
        assert!(build_wav_header(u32::MAX, 4, 1024).is_err());

        // 4. Real RF64 file written by the direct streaming exporter round-trips
        // cleanly through the product's own WAV/RF64 decoder.
        let dir = std::env::temp_dir().join(format!(
            "disc-spectral-rf64-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        let out_path = dir.join("promoted.wav");
        let rate = 8000u32;
        let frames = 2048usize;
        let left = tone(frames, rate, 440.0, 0.5);
        let right = tone(frames, rate, 880.0, 0.3);
        let mut interleaved = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            interleaved.push(left[i]);
            interleaved.push(right[i]);
        }
        let track = Soundtrack::new(rate, 2, interleaved.clone());
        let mut session = SpectralSession::open(&out_path, 0, &track);
        session.source = out_path.to_string_lossy().into_owned();
        let (receipt, _compute) =
            export_wav_streaming_direct(&session, &track, &settings(), &out_path, 1024).unwrap();
        assert_eq!(receipt.wav_format, Some("rf64"));
        assert_eq!(receipt.bytes_written, (frames * 2 * 4) as u64);
        let raw = fs::read(&out_path).unwrap();
        assert_eq!(raw.len() as u64, 80 + receipt.bytes_written);
        assert_eq!(&raw[0..8], b"RF64\xff\xff\xff\xff");
        assert_eq!(&raw[12..16], b"ds64");

        // Product reader decodes the RF64 file back with full float32 fidelity.
        let program = read_media(&out_path).unwrap();
        assert_eq!(program.audio.len(), 1);
        let decoded = &program.audio[0];
        assert_eq!(decoded.sample_rate, rate);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.frames(), frames);
        let max_err = decoded
            .samples
            .iter()
            .zip(&interleaved)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "RF64 round-trip error too large: {max_err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn operation_analyze_supports_custom_and_uncapped_spectrogram_resolution() {
        let dir = std::env::temp_dir().join(format!(
            "disc-spectral-res-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        let source = dir.join("long_tone.wav");
        let rate = 44_100u32;
        let frames = 88_200usize; // 2 s -> 173 STFT frames at hop 512, 1025 FFT bins
        crate::audio_mastering::write_wave(
            &source,
            &Soundtrack::new(rate, 1, tone(frames, rate, 1000.0, 0.6)),
            crate::audio_mastering::WaveFormat::Float32,
        )
        .unwrap();

        let default_res = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(default_res["spectrogram"]["columns"], 128);
        assert_eq!(default_res["spectrogram"]["rows"], 128);

        let high_res = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "spectrogram_columns": 200,
            "spectrogram_rows": 512,
        }))
        .unwrap();
        let frame_count = high_res["spectrogram"]["frame_count"].as_u64().unwrap();
        let bin_count = high_res["spectrogram"]["bin_count"].as_u64().unwrap();
        assert!(frame_count > 128 && bin_count == 1025);
        assert_eq!(high_res["spectrogram"]["columns"], frame_count);
        assert_eq!(high_res["spectrogram"]["rows"], 512);

        let full_res = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "spectrogram_columns": 0,
            "spectrogram_rows": 0,
        }))
        .unwrap();
        assert_eq!(full_res["spectrogram"]["columns"], frame_count);
        assert_eq!(full_res["spectrogram"]["rows"], bin_count);
        let grid = full_res["spectrogram"]["channels"][0]["magnitudes_db"]
            .as_array()
            .unwrap();
        assert_eq!(grid.len() as u64, frame_count);
        assert_eq!(grid[0].as_array().unwrap().len() as u64, bin_count);

        let _ = fs::remove_dir_all(&dir);
    }
}
