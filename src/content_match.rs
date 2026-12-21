//! Pure-Rust offline content matching for library copies of one recording:
//! scene-cut DCT perceptual hashes for pictures, spectral-peak hashes for
//! sound, and series grouping by opening audio and chapter hints.
//!
//! A recording is matched by what it shows and what it says, never by where
//! it came from. The pictures are reduced to scene-cut anchors: the pictures
//! whose luma moves the most against their neighbours are the scene
//! boundaries every capture states for itself, and each anchor picture is
//! reduced to a 63-bit DCT perceptual hash - a low-frequency picture
//! signature that survives re-encoding, tape noise and level change. The
//! sound is reduced to spectral-peak frames: each frame's strongest spectral
//! peaks are quantized onto a fixed frequency alphabet, a sound signature
//! that survives lossy re-encoding, hiss and level change. Chapter hints -
//! still title cards in the pictures and silent runs in the sound - give
//! every recording a structural fingerprint of its own, and the opening
//! audio groups the episodes of one series.
//!
//! Matching lists and never acts (R2): a grouping names the recordings it
//! placed together and how many copies each holds; the product deletes
//! nothing and merges nothing on its own. Stored records carry the readable
//! format marker of the hash family they hold (R21) and carry no user,
//! host, path or clock (R16). No name or label authored here carries a
//! version or a sequence number (R22).
//!
//! The module is self-contained: it reaches no `crate::` path, so it builds
//! standalone as well as wired into the product, and it runs on the CPU
//! baseline alone.

use serde_json::{json, Value};
use std::cmp::Ordering;

/// The readable format marker a stored scene-hash record carries (R21). A
/// reader that does not know the marker rejects the record rather than
/// guessing at it.
pub const SCENE_HASH_FORMAT: &str = "content-match.scene-dct";

/// The readable format marker a stored spectral record carries (R21).
pub const SPECTRAL_PEAK_FORMAT: &str = "content-match.spectral-peaks";

/// The number of quantized frequency bins a spectral frame is drawn from.
const PEAK_ALPHABET: usize = 64;

/// One decoded picture as the matcher sees it: a luma plane and its size.
/// The plane must hold `width * height` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The luma plane, one byte per picture element.
    pub luma: Vec<u8>,
    /// The picture width in elements.
    pub width: u32,
    /// The picture height in elements.
    pub height: u32,
}

/// One decoded sound track as the matcher sees it: mono samples at a known
/// rate. The matcher works on the samples alone; it never opens a file.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    /// The mono samples, in the range -1.0 to 1.0.
    pub samples: Vec<f32>,
    /// The samples per second the track was measured at.
    pub sample_rate: u32,
}

/// Every bound the matcher runs on. Each one is a whole number the product
/// owns; none of them names a peer, a model or a company.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchSettings {
    /// The picture grid each picture is reduced to before it is hashed.
    pub hash_width: u32,
    /// The picture grid height.
    pub hash_height: u32,
    /// The DCT coefficient block kept for the hash. The DC term is dropped,
    /// so the hash carries the block's area minus one bits.
    pub hash_block: u32,
    /// The mean luma movement at or above which one picture is a scene cut
    /// against the next.
    pub cut_difference: u32,
    /// The pictures two kept cuts must stand apart.
    pub cut_gap_frames: u32,
    /// The Hamming distance at or below which two scene hashes are one
    /// scene.
    pub scene_match_distance: u32,
    /// The share of scene hashes that must find a partner, in percent.
    pub scene_match_fraction: u32,
    /// The FFT size of the spectral analysis.
    pub fft_size: u32,
    /// The samples one spectral frame stands ahead of the next.
    pub frame_hop: u32,
    /// The spectral peak floor as a share of the frame's loudest peak, in
    /// percent.
    pub peak_floor_percent: u32,
    /// The spectral peaks one frame contributes.
    pub peaks_per_frame: u32,
    /// The quantized-bin slack two peaks may carry and still count as one
    /// peak.
    pub peak_tolerance: u32,
    /// The peak agreement at or above which two spectral frames are one
    /// frame, in percent.
    pub frame_match_fraction: u32,
    /// The share of spectral frames that must find a matching frame, in
    /// percent.
    pub audio_match_fraction: u32,
    /// The opening-audio window in seconds.
    pub opening_seconds: u32,
    /// The frame movement at or below which a picture may be a title card.
    pub card_motion: u32,
    /// The luma at or below which a pixel counts as dark.
    pub card_dark_level: u32,
    /// The luma at or above which a pixel counts as bright.
    pub card_bright_level: u32,
    /// The share of extreme pixels at or above which a still picture is a
    /// title card, in percent.
    pub card_extreme_percent: u32,
    /// The still extreme pictures in a row that separate a title card.
    pub card_min_frames: u32,
    /// The audio rms at or below which one block counts as silent, in
    /// thousandths.
    pub silence_level: u32,
    /// The samples one silence block holds.
    pub silence_block_samples: u32,
    /// The silent blocks in a row that separate a silence run.
    pub silence_min_blocks: u32,
    /// The opening-audio agreement at which two recordings are one series,
    /// in percent.
    pub series_opening_fraction: u32,
    /// The chapter-hint agreement at or above which two recordings share a
    /// series layout, in percent.
    pub series_hint_fraction: u32,
    /// The chapter-hint position slack, in percent of the runtime.
    pub hint_tolerance_percent: u32,
}

impl Default for MatchSettings {
    fn default() -> Self {
        Self {
            hash_width: 32,
            hash_height: 32,
            hash_block: 8,
            cut_difference: 16,
            cut_gap_frames: 4,
            scene_match_distance: 16,
            scene_match_fraction: 60,
            fft_size: 1024,
            frame_hop: 512,
            peak_floor_percent: 18,
            peaks_per_frame: 10,
            peak_tolerance: 1,
            frame_match_fraction: 55,
            audio_match_fraction: 85,
            opening_seconds: 4,
            card_motion: 10,
            card_dark_level: 48,
            card_bright_level: 208,
            card_extreme_percent: 55,
            card_min_frames: 12,
            silence_level: 30,
            silence_block_samples: 200,
            silence_min_blocks: 24,
            series_opening_fraction: 60,
            series_hint_fraction: 60,
            hint_tolerance_percent: 4,
        }
    }
}

/// The setting names the product exposes for the matcher, each paired with
/// the [`MatchSettings`] field it configures. The setting names are stable
/// across the settings registry and operation payloads; a payload may also
/// address any field by its own name.
pub const MATCH_SETTING_FIELDS: &[(&str, &str)] = &[
    ("hash_width", "hash_width"),
    ("hash_height", "hash_height"),
    ("hash_block", "hash_block"),
    ("scene_cut_threshold", "cut_difference"),
    ("cut_gap_frames", "cut_gap_frames"),
    ("scene_match_distance", "scene_match_distance"),
    ("visual_threshold", "scene_match_fraction"),
    ("fft_size", "fft_size"),
    ("frame_hop", "frame_hop"),
    ("peak_floor_percent", "peak_floor_percent"),
    ("peaks_per_frame", "peaks_per_frame"),
    ("peak_tolerance", "peak_tolerance"),
    ("frame_match_threshold", "frame_match_fraction"),
    ("audio_threshold", "audio_match_fraction"),
    ("opening_seconds", "opening_seconds"),
    ("card_motion", "card_motion"),
    ("card_dark_level", "card_dark_level"),
    ("card_bright_level", "card_bright_level"),
    ("card_extreme_percent", "card_extreme_percent"),
    ("card_min_frames", "card_min_frames"),
    ("silence_level", "silence_level"),
    ("silence_block_samples", "silence_block_samples"),
    ("silence_min_blocks", "silence_min_blocks"),
    ("series_opening_threshold", "series_opening_fraction"),
    ("series_hint_threshold", "series_hint_fraction"),
    ("hint_tolerance_percent", "hint_tolerance_percent"),
];

/// The [`MatchSettings`] field a setting name addresses, whether the name is
/// the registry spelling or the field's own name.
pub fn setting_canonical_field(name: &str) -> Option<&'static str> {
    MATCH_SETTING_FIELDS
        .iter()
        .find_map(|&(key, field)| (key == name || field == name).then_some(field))
}

impl MatchSettings {
    /// Reads one setting from a JSON request value into the matcher. A value
    /// that is not a whole number in the field's range is refused; a name the
    /// matcher does not own answers `false`.
    pub fn apply_field(&mut self, name: &str, value: &serde_json::Value) -> Result<bool, String> {
        let Some(field) = setting_canonical_field(name) else {
            return Ok(false);
        };
        let raw = value.as_u64().ok_or_else(|| {
            format!("{name}: the value must be a whole number")
        })?;
        let number = u32::try_from(raw)
            .map_err(|_| format!("{name}: the value is above the range of a setting"))?;
        match field {
            "hash_width" => self.hash_width = number,
            "hash_height" => self.hash_height = number,
            "hash_block" => self.hash_block = number,
            "cut_difference" => self.cut_difference = number,
            "cut_gap_frames" => self.cut_gap_frames = number,
            "scene_match_distance" => self.scene_match_distance = number,
            "scene_match_fraction" => self.scene_match_fraction = number,
            "fft_size" => self.fft_size = number,
            "frame_hop" => self.frame_hop = number,
            "peak_floor_percent" => self.peak_floor_percent = number,
            "peaks_per_frame" => self.peaks_per_frame = number,
            "peak_tolerance" => self.peak_tolerance = number,
            "frame_match_fraction" => self.frame_match_fraction = number,
            "audio_match_fraction" => self.audio_match_fraction = number,
            "opening_seconds" => self.opening_seconds = number,
            "card_motion" => self.card_motion = number,
            "card_dark_level" => self.card_dark_level = number,
            "card_bright_level" => self.card_bright_level = number,
            "card_extreme_percent" => self.card_extreme_percent = number,
            "card_min_frames" => self.card_min_frames = number,
            "silence_level" => self.silence_level = number,
            "silence_block_samples" => self.silence_block_samples = number,
            "silence_min_blocks" => self.silence_min_blocks = number,
            "series_opening_fraction" => self.series_opening_fraction = number,
            "series_hint_fraction" => self.series_hint_fraction = number,
            "hint_tolerance_percent" => self.hint_tolerance_percent = number,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The value of one field, addressed by setting name or field name.
    pub fn setting_value(&self, name: &str) -> Option<u32> {
        Some(match setting_canonical_field(name)? {
            "hash_width" => self.hash_width,
            "hash_height" => self.hash_height,
            "hash_block" => self.hash_block,
            "cut_difference" => self.cut_difference,
            "cut_gap_frames" => self.cut_gap_frames,
            "scene_match_distance" => self.scene_match_distance,
            "scene_match_fraction" => self.scene_match_fraction,
            "fft_size" => self.fft_size,
            "frame_hop" => self.frame_hop,
            "peak_floor_percent" => self.peak_floor_percent,
            "peaks_per_frame" => self.peaks_per_frame,
            "peak_tolerance" => self.peak_tolerance,
            "frame_match_fraction" => self.frame_match_fraction,
            "audio_match_fraction" => self.audio_match_fraction,
            "opening_seconds" => self.opening_seconds,
            "card_motion" => self.card_motion,
            "card_dark_level" => self.card_dark_level,
            "card_bright_level" => self.card_bright_level,
            "card_extreme_percent" => self.card_extreme_percent,
            "card_min_frames" => self.card_min_frames,
            "silence_level" => self.silence_level,
            "silence_block_samples" => self.silence_block_samples,
            "silence_min_blocks" => self.silence_min_blocks,
            "series_opening_fraction" => self.series_opening_fraction,
            "series_hint_fraction" => self.series_hint_fraction,
            "hint_tolerance_percent" => self.hint_tolerance_percent,
            _ => return None,
        })
    }

    /// Refuses settings that break the matcher's own span or cannot produce a
    /// measurement at all. The limits here are the ranges the algorithms
    /// operate in: a 64-bit scene hash holds at most an 8 by 8 block, the
    /// spectral window must be a power of two of at least two samples, and
    /// percentages stay within a whole span.
    pub fn validate(&self) -> Result<(), String> {
        const MAX_GRID: u32 = 4096;
        const MAX_FFT_SIZE: u32 = 1 << 20;
        if self.hash_width == 0 || self.hash_width > MAX_GRID {
            return Err(format!("hash_width must be between 1 and {MAX_GRID}"));
        }
        if self.hash_height == 0 || self.hash_height > MAX_GRID {
            return Err(format!("hash_height must be between 1 and {MAX_GRID}"));
        }
        if self.hash_block == 0 || self.hash_block > 8 {
            return Err("hash_block must be between 1 and 8".into());
        }
        if self.hash_block > self.hash_width || self.hash_block > self.hash_height {
            return Err("hash_block must not exceed hash_width or hash_height".into());
        }
        if self.cut_gap_frames == 0 {
            return Err("cut_gap_frames must be larger than zero".into());
        }
        let hash_bits = self.hash_block * self.hash_block - 1;
        if self.scene_match_distance > hash_bits {
            return Err(format!(
                "scene_match_distance must not exceed the {hash_bits} bits of one scene hash"
            ));
        }
        if self.scene_match_fraction > 100 {
            return Err("scene_match_fraction (visual_threshold) must be between 0 and 100".into());
        }
        if self.fft_size < 2 || self.fft_size > MAX_FFT_SIZE || !self.fft_size.is_power_of_two() {
            return Err(format!(
                "fft_size must be a power of two between 2 and {MAX_FFT_SIZE}"
            ));
        }
        if self.frame_hop == 0 {
            return Err("frame_hop must be larger than zero".into());
        }
        if self.peak_floor_percent > 100 {
            return Err("peak_floor_percent must be between 0 and 100".into());
        }
        if self.peaks_per_frame == 0 {
            return Err("peaks_per_frame must be larger than zero".into());
        }
        if self.frame_match_fraction > 100 {
            return Err("frame_match_fraction must be between 0 and 100".into());
        }
        if self.audio_match_fraction > 100 {
            return Err("audio_match_fraction (audio_threshold) must be between 0 and 100".into());
        }
        if self.opening_seconds == 0 {
            return Err("opening_seconds must be larger than zero".into());
        }
        if self.card_dark_level > 255 {
            return Err("card_dark_level must be between 0 and 255".into());
        }
        if self.card_bright_level > 255 {
            return Err("card_bright_level must be between 0 and 255".into());
        }
        if self.card_dark_level >= self.card_bright_level {
            return Err("card_dark_level must be below card_bright_level".into());
        }
        if self.card_extreme_percent > 100 {
            return Err("card_extreme_percent must be between 0 and 100".into());
        }
        if self.card_min_frames == 0 {
            return Err("card_min_frames must be larger than zero".into());
        }
        if self.silence_level > 1000 {
            return Err("silence_level must be between 0 and 1000 thousandths".into());
        }
        if self.silence_block_samples == 0 {
            return Err("silence_block_samples must be larger than zero".into());
        }
        if self.silence_min_blocks == 0 {
            return Err("silence_min_blocks must be larger than zero".into());
        }
        if self.series_opening_fraction > 100 {
            return Err("series_opening_fraction must be between 0 and 100".into());
        }
        if self.series_hint_fraction > 100 {
            return Err("series_hint_fraction must be between 0 and 100".into());
        }
        if self.hint_tolerance_percent > 100 {
            return Err("hint_tolerance_percent must be between 0 and 100".into());
        }
        Ok(())
    }
}

/// The kind of chapter hint a recording carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintKind {
    /// A run of still, extreme-contrast pictures: a title or credit card.
    TitleCard,
    /// A run of silent sound.
    Silence,
}

impl HintKind {
    /// The readable name the stored record carries.
    pub fn label(&self) -> &'static str {
        match self {
            HintKind::TitleCard => "title-card",
            HintKind::Silence => "silence",
        }
    }

    fn from_label(label: &str) -> Option<HintKind> {
        match label {
            "title-card" => Some(HintKind::TitleCard),
            "silence" => Some(HintKind::Silence),
            _ => None,
        }
    }
}

/// One chapter hint: a structural position in the recording. `at` and `span`
/// are fractions of the runtime the hint was measured over, so hints from
/// two copies of one recording can be compared without a clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChapterHint {
    /// What the hint marks.
    pub kind: HintKind,
    /// Where the hint starts, as a fraction of the runtime.
    pub at: f64,
    /// How long the hinted run is, as a fraction of the runtime.
    pub span: f64,
}

/// One recording as the matcher holds it: scene hashes, spectral frames and
/// chapter hints. Nothing here names a user, a host, a path or a clock
/// (R16); every field is measured from the content alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Recording {
    /// The scene-cut DCT hashes, one per anchor picture, in play order.
    pub scene_hashes: Vec<u64>,
    /// The spectral-peak frames: quantized peak bins, ascending, per frame.
    pub audio_frames: Vec<Vec<u8>>,
    /// The chapter hints the recording carries, in play order.
    pub chapter_hints: Vec<ChapterHint>,
    /// The sample rate the spectral frames were measured at.
    pub audio_sample_rate: u32,
    /// The samples one spectral frame stands ahead of the next.
    pub audio_frame_hop: u32,
    /// The pictures the recording was measured over.
    pub frame_count: u32,
}

/// One grouping: the recordings placed together, as indices into the
/// caller's recording list. A grouping is a list; it acts on nothing (R2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// The member indices, ascending.
    pub members: Vec<usize>,
}

impl Group {
    /// How many copies the group holds.
    pub fn copies(&self) -> usize {
        self.members.len()
    }
}

/// A listing of a grouping: the groups that hold more than one recording
/// and the recordings that stand alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grouping {
    /// The groups holding more than one recording, ordered by first member.
    pub groups: Vec<Group>,
    /// The recordings that stand alone, ascending.
    pub singles: Vec<usize>,
}

/// A stored fingerprint: a caller-owned library key and the recording the
/// matcher measured. The key is whatever key the library already holds the
/// recording under; the record itself carries no path, host, user or clock
/// (R16).
#[derive(Clone, Debug, PartialEq)]
pub struct StoredRecord {
    /// The caller-owned library key.
    pub record_id: String,
    /// The measured recording.
    pub recording: Recording,
}

impl StoredRecord {
    /// Stores a recording under a library key.
    pub fn new(record_id: &str, recording: &Recording) -> Self {
        Self {
            record_id: record_id.to_owned(),
            recording: recording.clone(),
        }
    }

    /// The record as JSON. The scene and audio format markers (R21) travel
    /// with the fingerprints they name.
    pub fn to_json(&self) -> String {
        let record = json!({
            "record_id": self.record_id,
            "scene_format": SCENE_HASH_FORMAT,
            "scene_hashes": self.recording.scene_hashes.iter()
                .map(|hash| format!("{:016x}", hash))
                .collect::<Vec<String>>(),
            "audio_format": SPECTRAL_PEAK_FORMAT,
            "audio_frames": self.recording.audio_frames,
            "audio_sample_rate": self.recording.audio_sample_rate,
            "audio_frame_hop": self.recording.audio_frame_hop,
            "frame_count": self.recording.frame_count,
            "chapter_hints": self.recording.chapter_hints.iter().map(|hint| json!({
                "kind": hint.kind.label(),
                "at": hint.at,
                "span": hint.span,
            })).collect::<Vec<Value>>(),
        });
        record.to_string()
    }

    /// Reads a stored record. A record whose format marker is unknown is
    /// rejected rather than guessed at (R21).
    pub fn from_json(text: &str) -> Result<StoredRecord, String> {
        let value: Value =
            serde_json::from_str(text).map_err(|e| format!("Parse record: {e}"))?;
        let record_id = value
            .get("record_id")
            .and_then(Value::as_str)
            .ok_or("Record carries no record_id")?
            .to_owned();
        let scene_format = value
            .get("scene_format")
            .and_then(Value::as_str)
            .ok_or("Record carries no scene format marker")?;
        if scene_format != SCENE_HASH_FORMAT {
            return Err(format!("Unknown scene format marker {scene_format:?}"));
        }
        let audio_format = value
            .get("audio_format")
            .and_then(Value::as_str)
            .ok_or("Record carries no audio format marker")?;
        if audio_format != SPECTRAL_PEAK_FORMAT {
            return Err(format!("Unknown audio format marker {audio_format:?}"));
        }
        let scene_hashes = value
            .get("scene_hashes")
            .and_then(Value::as_array)
            .ok_or("Record carries no scene hashes")?
            .iter()
            .map(|item| match item.as_str() {
                Some(text) => {
                    u64::from_str_radix(text, 16).map_err(|e| format!("A scene hash: {e}"))
                }
                None => Err("A scene hash is not a string".to_owned()),
            })
            .collect::<Result<Vec<u64>, String>>()?;
        let audio_frames = value
            .get("audio_frames")
            .and_then(Value::as_array)
            .ok_or("Record carries no audio frames")?
            .iter()
            .map(|frame| match frame.as_array() {
                Some(bins) => bins
                    .iter()
                    .map(|bin| {
                        bin.as_u64()
                            .and_then(|b| u8::try_from(b).ok())
                            .ok_or_else(|| "An audio bin is out of range".to_owned())
                    })
                    .collect::<Result<Vec<u8>, String>>(),
                None => Err("An audio frame is not a list".to_owned()),
            })
            .collect::<Result<Vec<Vec<u8>>, String>>()?;
        let chapter_hints = value
            .get("chapter_hints")
            .and_then(Value::as_array)
            .ok_or("Record carries no chapter hints")?
            .iter()
            .map(|hint| {
                let kind = hint
                    .get("kind")
                    .and_then(Value::as_str)
                    .and_then(HintKind::from_label)
                    .ok_or("A chapter hint carries an unknown kind")?;
                let at = hint
                    .get("at")
                    .and_then(Value::as_f64)
                    .ok_or("A chapter hint carries no position")?;
                let span = hint
                    .get("span")
                    .and_then(Value::as_f64)
                    .ok_or("A chapter hint carries no span")?;
                Ok(ChapterHint { kind, at, span })
            })
            .collect::<Result<Vec<ChapterHint>, String>>()?;
        // The measurement metadata defaults to zero when a record omits it;
        // a zero frame hop widens the opening-audio window to every frame.
        let audio_sample_rate = value
            .get("audio_sample_rate")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(0);
        let audio_frame_hop = value
            .get("audio_frame_hop")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(0);
        let frame_count = value
            .get("frame_count")
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(0);
        Ok(StoredRecord {
            record_id,
            recording: Recording {
                scene_hashes,
                audio_frames,
                chapter_hints,
                audio_sample_rate,
                audio_frame_hop,
                frame_count,
            },
        })
    }
}

// ---------------------------------------------------------------------------
// The picture side: scene cuts and DCT perceptual hashes
// ---------------------------------------------------------------------------

/// The cosine table of a discrete cosine transform of one size:
/// `table[k][x] = cos(pi * (2x + 1) * k / (2n))`.
fn dct_table(size: usize) -> Vec<Vec<f64>> {
    let n = size as f64;
    (0..size)
        .map(|k| {
            (0..size)
                .map(|x| {
                    ((2.0 * x as f64 + 1.0) * k as f64 * std::f64::consts::PI / (2.0 * n))
                        .cos()
                })
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// Reduces a picture to a grid by area-weighted box averaging. A source
/// smaller than the grid is nearest-sampled instead.
fn downscale(frame: &Frame, tw: usize, th: usize) -> Vec<u8> {
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let mut out = vec![0u8; tw * th];
    if tw == 0 || th == 0 {
        return out;
    }
    if sw == 0 || sh == 0 || sw < tw || sh < th {
        for y in 0..th {
            for x in 0..tw {
                let sx = (x * sw / tw).min(sw.saturating_sub(1));
                let sy = (y * sh / th).min(sh.saturating_sub(1));
                out[y * tw + x] = frame.luma.get(sy * sw + sx).copied().unwrap_or(0);
            }
        }
        return out;
    }
    for y in 0..th {
        let y0 = y * sh / th;
        let y1 = (((y + 1) * sh + th - 1) / th).max(y0 + 1);
        for x in 0..tw {
            let x0 = x * sw / tw;
            let x1 = (((x + 1) * sw + tw - 1) / tw).max(x0 + 1);
            let mut sum = 0u64;
            let mut count = 0u64;
            for yy in y0..y1.min(sh) {
                for xx in x0..x1.min(sw) {
                    sum += u64::from(frame.luma.get(yy * sw + xx).copied().unwrap_or(0));
                    count += 1;
                }
            }
            out[y * tw + x] = if count == 0 { 0 } else { (sum / count) as u8 };
        }
    }
    out
}

/// The mean absolute luma movement between two grids, as a whole number.
fn mean_absolute_movement(a: &[u8], b: &[u8]) -> u32 {
    if a.is_empty() || a.len() != b.len() {
        return 0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| u64::from(i64::from(*x).abs_diff(i64::from(*y))))
        .sum();
    (sum / a.len() as u64) as u32
}

/// The reduced grids of every picture, one per picture, in play order.
fn grids(frames: &[Frame], settings: &MatchSettings) -> Vec<Vec<u8>> {
    let tw = settings.hash_width as usize;
    let th = settings.hash_height as usize;
    frames
        .iter()
        .map(|frame| downscale(frame, tw, th))
        .collect()
}

/// The mean luma movement between every picture pair of consecutive
/// pictures: entry `i` is the movement between picture `i` and picture
/// `i + 1`.
pub fn frame_differences(frames: &[Frame], settings: &MatchSettings) -> Vec<u32> {
    let grid = grids(frames, settings);
    if grid.len() < 2 {
        return Vec::new();
    }
    (1..grid.len())
        .map(|i| mean_absolute_movement(&grid[i - 1], &grid[i]))
        .collect()
}

/// The anchor pictures of a recording: the scene cuts, plus the first
/// picture. A recording with no cut is anchored at an even grid of pictures
/// instead, so every recording carries hashes.
pub fn scene_anchors(cuts: &[usize], frame_count: usize) -> Vec<usize> {
    let mut anchors: Vec<usize> = Vec::with_capacity(cuts.len() + 1);
    if frame_count > 0 {
        anchors.push(0);
    }
    for &cut in cuts {
        if cut < frame_count && !anchors.contains(&cut) {
            anchors.push(cut);
        }
    }
    anchors.sort_unstable();
    anchors.dedup();
    if anchors.len() <= 1 && frame_count > 1 {
        // No cut at all: anchor an even grid of pictures instead.
        let step = (frame_count as u64).div_ceil(8).max(1) as usize;
        anchors = (0..frame_count).step_by(step).collect();
    }
    anchors
}

/// The scene-cut pictures of a stream of picture movements. A picture is a
/// cut when its movement stands above the cut level, stands as a local
/// maximum against both neighbours, and stands apart from the cut before it;
/// the larger movement wins a contested gap. The returned indices are anchor
/// picture indices, not movement indices.
pub fn scene_cuts(differences: &[u32], settings: &MatchSettings) -> Vec<usize> {
    let gap = settings.cut_gap_frames.max(1) as usize;
    let mut kept: Vec<usize> = Vec::new();
    // The last movement has no right neighbour, so it is never a candidate.
    if differences.len() < 3 {
        return Vec::new();
    }
    for i in 1..differences.len() - 1 {
        let here = differences[i];
        if here < settings.cut_difference {
            continue;
        }
        let left = differences[i - 1];
        let right = differences[i + 1];
        if here < left || here < right {
            continue;
        }
        let last = kept.last().copied();
        match last {
            None => kept.push(i),
            Some(last) if i.saturating_sub(last) >= gap => kept.push(i),
            Some(last) if here > differences[last] => {
                let len = kept.len();
                kept[len - 1] = i;
            }
            Some(_) => {}
        }
    }
    kept.into_iter().map(|i| i + 1).collect()
}

/// The DCT perceptual hash of one picture: the picture is reduced to the
/// settings grid, transformed, and the low-frequency coefficients of the
/// settings block are thresholded against their own mean. The DC term is
/// dropped, so the hash carries the block's area minus one bits and is
/// stable under level and contrast change.
pub fn scene_hash(frame: &Frame, settings: &MatchSettings) -> u64 {
    let table = dct_table(settings.hash_width as usize);
    scene_hash_with(frame, &table, settings)
}

fn scene_hash_with(frame: &Frame, table: &[Vec<f64>], settings: &MatchSettings) -> u64 {
    let tw = settings.hash_width as usize;
    let th = settings.hash_height as usize;
    let block = settings.hash_block as usize;
    if tw == 0 || th == 0 || block == 0 || block > tw || block > th {
        return 0;
    }
    let grid = downscale(frame, tw, th);
    // The transform is separable: only the columns of the row transform
    // that feed the kept block are computed.
    let mut rows = vec![0f64; th * block];
    for y in 0..th {
        for l in 0..block {
            let mut acc = 0.0;
            for x in 0..tw {
                acc += f64::from(grid[y * tw + x]) * table[l][x];
            }
            rows[y * block + l] = acc;
        }
    }
    let mut coeffs = vec![0f64; block * block];
    for l in 0..block {
        for k in 0..block {
            let mut acc = 0.0;
            for y in 0..th {
                acc += rows[y * block + l] * table[k][y];
            }
            coeffs[k * block + l] = acc;
        }
    }
    // Threshold every coefficient but the DC term against their own mean.
    let kept = &coeffs[1..];
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    let mut hash = 0u64;
    for (i, coefficient) in kept.iter().enumerate() {
        if *coefficient > mean {
            hash |= 1u64 << i;
        }
    }
    hash
}

// ---------------------------------------------------------------------------
// The sound side: spectral-peak frames
// ---------------------------------------------------------------------------

/// An in-place radix-2 fast Fourier transform over precomputed twiddle
/// tables, one table per stage.
fn fft(re: &mut [f64], im: &mut [f64], twiddles: &[Vec<(f64, f64)>]) {
    let n = re.len();
    if n < 2 {
        return;
    }
    // The bit-reversal permutation.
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
    let mut len = 2usize;
    let mut stage = 0usize;
    while len <= n {
        let tw = &twiddles[stage];
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let (wr, wi) = tw[k];
                let a = start + k;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
            start += len;
        }
        len <<= 1;
        stage += 1;
    }
}

/// The twiddle tables of one FFT size: the table of stage `s` holds
/// `exp(-2 pi i k / 2^s)` for `k < 2^(s-1)`, one table per butterfly stage.
fn twiddle_tables(size: usize) -> Vec<Vec<(f64, f64)>> {
    let stages = usize::BITS - size.leading_zeros() - 1;
    (1..=stages)
        .map(|stage| {
            let len = 1usize << stage;
            let angle = -2.0 * std::f64::consts::PI / len as f64;
            (0..len / 2)
                .map(|k| ((k as f64 * angle).cos(), (k as f64 * angle).sin()))
                .collect::<Vec<(f64, f64)>>()
        })
        .collect()
}

/// Maps one FFT bin onto the quantized frequency alphabet.
fn quantize_bin(bin: usize, spectrum_len: usize) -> u8 {
    if spectrum_len == 0 {
        return 0;
    }
    ((bin as u64 * PEAK_ALPHABET as u64) / spectrum_len as u64) as u8
}

/// The quantized peak bins of one magnitude frame: the local maxima above
/// the frame's peak floor, the loudest of them taken first, the bins
/// ascending.
fn frame_peaks(mag: &[f64], settings: &MatchSettings) -> Vec<u8> {
    let max = mag.iter().copied().fold(0.0f64, f64::max);
    if max <= 0.0 {
        return Vec::new();
    }
    let floor = max * f64::from(settings.peak_floor_percent) / 100.0;
    let mut peaks: Vec<(f64, usize)> = Vec::new();
    if mag.len() >= 3 {
        for i in 1..mag.len() - 1 {
            if mag[i] > mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] >= floor {
                peaks.push((mag[i], i));
            }
        }
    }
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    peaks.truncate(settings.peaks_per_frame as usize);
    let mut bins: Vec<u8> = peaks
        .iter()
        .map(|(_, bin)| quantize_bin(*bin, mag.len()))
        .collect();
    bins.sort_unstable();
    bins.dedup();
    bins
}

/// The spectral-peak frames of one sound track: one frame per whole window
/// of the settings FFT size, stepped by the settings hop. Each frame holds
/// its quantized peak bins, ascending. A track shorter than one window
/// carries no frames.
pub fn spectral_peaks(sound: &Sound, settings: &MatchSettings) -> Vec<Vec<u8>> {
    let n = settings.fft_size as usize;
    let hop = settings.frame_hop as usize;
    if n == 0 || hop == 0 || n & (n - 1) != 0 || sound.samples.len() < n {
        return Vec::new();
    }
    let window: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect();
    let twiddles = twiddle_tables(n);
    let mut out = Vec::new();
    let mut start = 0usize;
    while start + n <= sound.samples.len() {
        let mut re = vec![0f64; n];
        let mut im = vec![0f64; n];
        for i in 0..n {
            re[i] = f64::from(sound.samples[start + i]) * window[i];
        }
        fft(&mut re, &mut im, &twiddles);
        let mut mag = vec![0f64; n / 2 + 1];
        for i in 0..=n / 2 {
            mag[i] = (re[i] * re[i] + im[i] * im[i]).sqrt();
        }
        out.push(frame_peaks(&mag, settings));
        start += hop;
    }
    out
}

// ---------------------------------------------------------------------------
// Chapter hints: title cards and silence
// ---------------------------------------------------------------------------

/// The runs of still, extreme-contrast pictures that separate a title card:
/// `(start, length)` pairs of picture indices.
fn title_card_runs(frames: &[Frame], settings: &MatchSettings) -> Vec<(usize, usize)> {
    let grid = grids(frames, settings);
    if grid.is_empty() {
        return Vec::new();
    }
    let pixel_count = grid[0].len();
    if pixel_count == 0 {
        return Vec::new();
    }
    let dark = settings.card_dark_level;
    let bright = settings.card_bright_level;
    let extreme = |luma: &u8| *luma <= dark as u8 || *luma >= bright as u8;
    let extreme_share = |frame_grid: &Vec<u8>| -> u32 {
        let count = frame_grid.iter().filter(|l| extreme(l)).count() as u64;
        (count * 100 / frame_grid.len() as u64) as u32
    };
    // A picture is a card candidate when it is extreme enough to be a card
    // and still enough to be one. The first picture has no predecessor; it
    // stands still by definition.
    let mut candidates = Vec::with_capacity(grid.len());
    for i in 0..grid.len() {
        let movement = if i == 0 {
            0
        } else {
            mean_absolute_movement(&grid[i - 1], &grid[i])
        };
        if movement <= settings.card_motion && extreme_share(&grid[i]) >= settings.card_extreme_percent
        {
            candidates.push(i);
        }
    }
    let mut runs = Vec::new();
    let mut start = 0usize;
    while start < candidates.len() {
        let mut end = start;
        while end + 1 < candidates.len() && candidates[end + 1] == candidates[end] + 1 {
            end += 1;
        }
        let length = end - start + 1;
        if length >= settings.card_min_frames as usize {
            runs.push((candidates[start], length));
        }
        start = end + 1;
    }
    runs
}

/// The runs of silent sound: `(start, length)` pairs of sample indices.
fn silence_runs(sound: &Sound, settings: &MatchSettings) -> Vec<(usize, usize)> {
    let block = settings.silence_block_samples as usize;
    if block == 0 {
        return Vec::new();
    }
    let level = f64::from(settings.silence_level) / 1000.0;
    let mut silent = Vec::with_capacity(sound.samples.len() / block + 1);
    let mut start = 0usize;
    while start + block <= sound.samples.len() {
        let mut sum = 0.0f64;
        for &s in &sound.samples[start..start + block] {
            sum += f64::from(s) * f64::from(s);
        }
        let rms = (sum / block as f64).sqrt();
        silent.push(rms <= level);
        start += block;
    }
    let mut runs = Vec::new();
    let mut run_start = 0usize;
    while run_start < silent.len() {
        if !silent[run_start] {
            run_start += 1;
            continue;
        }
        let mut end = run_start;
        while end + 1 < silent.len() && silent[end + 1] {
            end += 1;
        }
        let length = end - run_start + 1;
        if length >= settings.silence_min_blocks as usize {
            runs.push((run_start * block, length * block));
        }
        run_start = end + 1;
    }
    runs
}

/// The chapter hints of one recording: every title-card run and every
/// silent run, each normalized to a fraction of the runtime it was measured
/// over, in play order.
pub fn chapter_hints(frames: &[Frame], sound: &Sound, settings: &MatchSettings) -> Vec<ChapterHint> {
    let frame_total = frames.len() as f64;
    let sample_total = sound.samples.len() as f64;
    let mut hints = Vec::new();
    for (start, length) in title_card_runs(frames, settings) {
        if frame_total > 0.0 {
            hints.push(ChapterHint {
                kind: HintKind::TitleCard,
                at: start as f64 / frame_total,
                span: length as f64 / frame_total,
            });
        }
    }
    for (start, length) in silence_runs(sound, settings) {
        if sample_total > 0.0 {
            hints.push(ChapterHint {
                kind: HintKind::Silence,
                at: start as f64 / sample_total,
                span: length as f64 / sample_total,
            });
        }
    }
    hints.sort_by(|a, b| {
        a.at
            .partial_cmp(&b.at)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.kind.label().cmp(b.kind.label()))
    });
    hints
}

// ---------------------------------------------------------------------------
// Building a recording
// ---------------------------------------------------------------------------

/// Measures one recording from its pictures and its sound: the scene-cut DCT
/// hashes, the spectral-peak frames and the chapter hints. The measurement
/// reads the samples handed to it; it never opens a file.
pub fn build_recording(frames: &[Frame], sound: &Sound, settings: &MatchSettings) -> Recording {
    let differences = frame_differences(frames, settings);
    let cuts = scene_cuts(&differences, settings);
    let anchors = scene_anchors(&cuts, frames.len());
    let table = dct_table(settings.hash_width as usize);
    let scene_hashes = anchors
        .iter()
        .filter_map(|&anchor| frames.get(anchor).map(|frame| scene_hash_with(frame, &table, settings)))
        .collect();
    let audio_frames = spectral_peaks(sound, settings);
    let chapter_hints = chapter_hints(frames, sound, settings);
    Recording {
        scene_hashes,
        audio_frames,
        chapter_hints,
        audio_sample_rate: sound.sample_rate,
        audio_frame_hop: settings.frame_hop,
        frame_count: frames.len() as u32,
    }
}

// ---------------------------------------------------------------------------
// Similarity
// ---------------------------------------------------------------------------

/// The share of one side's scene hashes that find a partner on the other
/// side within the match distance.
fn directed_scene_share(a: &[u64], b: &[u64], max_distance: u32) -> f64 {
    if a.is_empty() {
        return if b.is_empty() { 1.0 } else { 0.0 };
    }
    let matched = a
        .iter()
        .filter(|&&x| b.iter().any(|&y| (x ^ y).count_ones() <= max_distance))
        .count();
    matched as f64 / a.len() as f64
}

/// The visual agreement of two recordings: the mean of both directions of
/// the scene-hash share. Two recordings that carry no pictures at all agree
/// vacuously; a recording with pictures against one without does not.
pub fn visual_similarity(a: &Recording, b: &Recording, settings: &MatchSettings) -> f64 {
    let one = directed_scene_share(&a.scene_hashes, &b.scene_hashes, settings.scene_match_distance);
    let other = directed_scene_share(&b.scene_hashes, &a.scene_hashes, settings.scene_match_distance);
    (one + other) / 2.0
}

/// The agreement of two spectral frames: the mean of both directions of the
/// peak share, where a peak counts as shared when the other side carries a
/// peak within the tolerance. Two empty frames agree; an empty frame against
/// a full one does not.
fn frame_peak_similarity(a: &[u8], b: &[u8], tolerance: u32) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let tol = i64::from(tolerance);
    let one = a
        .iter()
        .filter(|&&x| b.iter().any(|&y| (i64::from(x) - i64::from(y)).abs() <= tol))
        .count() as f64
        / a.len() as f64;
    let other = b
        .iter()
        .filter(|&&y| a.iter().any(|&x| (i64::from(x) - i64::from(y)).abs() <= tol))
        .count() as f64
        / b.len() as f64;
    (one + other) / 2.0
}

/// The share of one side's spectral frames that find a matching frame on
/// the other side: a frame matches when its best agreement stands at or
/// above the frame match level.
fn directed_audio_similarity(a: &[Vec<u8>], b: &[Vec<u8>], settings: &MatchSettings) -> f64 {
    if a.is_empty() {
        return if b.is_empty() { 1.0 } else { 0.0 };
    }
    let frame_level = f64::from(settings.frame_match_fraction) / 100.0;
    let matched = a
        .iter()
        .filter(|frame| {
            b.iter().any(|other| {
                frame_peak_similarity(frame, other, settings.peak_tolerance) >= frame_level
            })
        })
        .count();
    matched as f64 / a.len() as f64
}

/// The audio agreement of two recordings: the mean of both directions of
/// the spectral-frame agreement. As with the pictures, two recordings that
/// carry no sound at all agree vacuously.
pub fn audio_similarity(a: &Recording, b: &Recording, settings: &MatchSettings) -> f64 {
    let one = directed_audio_similarity(&a.audio_frames, &b.audio_frames, settings);
    let other = directed_audio_similarity(&b.audio_frames, &a.audio_frames, settings);
    (one + other) / 2.0
}

/// The opening-audio window of one recording, as a frame count.
fn opening_frame_limit(recording: &Recording, settings: &MatchSettings) -> usize {
    if recording.audio_frame_hop == 0 || recording.audio_sample_rate == 0 {
        return recording.audio_frames.len();
    }
    let window = settings.opening_seconds as u64
        * u64::from(recording.audio_sample_rate)
        / u64::from(recording.audio_frame_hop);
    (window as usize).min(recording.audio_frames.len())
}

/// The opening-audio agreement of two recordings: the audio agreement over
/// the opening window of both. This is the signal the episodes of one series
/// share.
pub fn opening_audio_similarity(a: &Recording, b: &Recording, settings: &MatchSettings) -> f64 {
    let limit = opening_frame_limit(a, settings).min(opening_frame_limit(b, settings));
    let one = directed_audio_similarity(&a.audio_frames[..limit], &b.audio_frames[..limit], settings);
    let other = directed_audio_similarity(&b.audio_frames[..limit], &a.audio_frames[..limit], settings);
    (one + other) / 2.0
}

/// The share of one side's chapter hints that find a partner of the same
/// kind within the position tolerance on the other side. Spans are not
/// compared; positions are what two copies of one recording share.
fn directed_hint_share(a: &[ChapterHint], b: &[ChapterHint], tolerance: f64) -> f64 {
    if a.is_empty() {
        return if b.is_empty() { 1.0 } else { 0.0 };
    }
    let matched = a
        .iter()
        .filter(|hint| {
            b.iter().any(|other| {
                other.kind == hint.kind && (other.at - hint.at).abs() <= tolerance
            })
        })
        .count();
    matched as f64 / a.len() as f64
}

/// The chapter-hint agreement of two recordings: the mean of both directions
/// of the hint share. As with the other modalities, two recordings that
/// carry no hints agree vacuously; one against none does not.
pub fn chapter_hint_similarity(a: &Recording, b: &Recording, settings: &MatchSettings) -> f64 {
    let tolerance = f64::from(settings.hint_tolerance_percent) / 100.0;
    let one = directed_hint_share(&a.chapter_hints, &b.chapter_hints, tolerance);
    let other = directed_hint_share(&b.chapter_hints, &a.chapter_hints, tolerance);
    (one + other) / 2.0
}

/// True when two recordings are copies of one recording: the pictures agree
/// and the sound agrees, each against its own share. The two sides are both
/// required, so a shared title card or a shared theme alone never matches.
pub fn same_recording(a: &Recording, b: &Recording, settings: &MatchSettings) -> bool {
    visual_similarity(a, b, settings) * 100.0 >= f64::from(settings.scene_match_fraction)
        && audio_similarity(a, b, settings) * 100.0 >= f64::from(settings.audio_match_fraction)
}

// ---------------------------------------------------------------------------
// Grouping: listings that act on nothing
// ---------------------------------------------------------------------------

/// The disjoint-set parents of a union-find over `count` members.
fn union_find(count: usize) -> Vec<usize> {
    (0..count).collect()
}

fn find(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn unite(parents: &mut [usize], a: usize, b: usize) {
    let ra = find(parents, a);
    let rb = find(parents, b);
    if ra != rb {
        let (low, high) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parents[high] = low;
    }
}

/// Assembles the disjoint set into a listing: groups of two or more, ordered
/// by first member, and the singles.
fn assemble(parents: &[usize], count: usize) -> Grouping {
    let mut roots: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for i in 0..count {
        let root = find_parent(parents, i);
        roots.entry(root).or_default().push(i);
    }
    let mut groups = Vec::new();
    let mut singles = Vec::new();
    for members in roots.values() {
        if members.len() >= 2 {
            groups.push(Group {
                members: members.clone(),
            });
        } else {
            singles.extend(members.iter().copied());
        }
    }
    Grouping { groups, singles }
}

fn find_parent(parents: &[usize], i: usize) -> usize {
    let mut i = i;
    while parents[i] != i {
        i = parents[i];
    }
    i
}

/// Groups the copies of one recording: two recordings join when they are
/// copies of the same recording. The result is a listing - member indices,
/// group order and copy counts - and the product deletes and merges nothing
/// on its own (R2).
pub fn copy_grouping(recordings: &[Recording], settings: &MatchSettings) -> Grouping {
    let count = recordings.len();
    let mut parents = union_find(count);
    for i in 0..count {
        for j in (i + 1)..count {
            if same_recording(&recordings[i], &recordings[j], settings) {
                unite(&mut parents, i, j);
            }
        }
    }
    assemble(&parents, count)
}

/// True when two recordings belong to one series: the opening audio agrees
/// and the chapter hints are compatible. A recording that carries no hints
/// cannot contradict a layout, so it never blocks a series on that side.
fn same_series(a: &Recording, b: &Recording, settings: &MatchSettings) -> bool {
    let opening =
        opening_audio_similarity(a, b, settings) * 100.0 >= f64::from(settings.series_opening_fraction);
    let hints = chapter_hint_similarity(a, b, settings) * 100.0
        >= f64::from(settings.series_hint_fraction)
        || a.chapter_hints.is_empty()
        || b.chapter_hints.is_empty();
    opening && hints
}

/// Groups the episodes of one series: two recordings join when the opening
/// audio of one matches the other and their chapter hints do not contradict.
/// As with the copies, the result is a listing that acts on nothing (R2).
pub fn series_grouping(recordings: &[Recording], settings: &MatchSettings) -> Grouping {
    let count = recordings.len();
    let mut parents = union_find(count);
    for i in 0..count {
        for j in (i + 1)..count {
            if same_series(&recordings[i], &recordings[j], settings) {
                unite(&mut parents, i, j);
            }
        }
    }
    assemble(&parents, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn every_setting_field_is_addressable_by_registry_name_and_field_name() {
        let defaults = MatchSettings::default();
        for &(name, field) in MATCH_SETTING_FIELDS {
            assert_eq!(setting_canonical_field(name), Some(field));
            assert_eq!(setting_canonical_field(field), Some(field));
            assert_eq!(defaults.setting_value(name), defaults.setting_value(field));
        }
    }

    #[test]
    fn settings_overrides_reach_the_matcher_and_validate() {
        let mut settings = MatchSettings::default();
        assert!(settings.apply_field("visual_threshold", &json!(72)).unwrap());
        assert!(settings.apply_field("scene_match_fraction", &json!(73)).unwrap());
        assert_eq!(settings.scene_match_fraction, 73);
        assert_eq!(settings.setting_value("visual_threshold"), Some(73));
        assert!(!settings.apply_field("not_a_setting", &json!(1)).unwrap());
        assert!(settings.apply_field("visual_threshold", &json!(-1)).is_err());
        assert!(settings.apply_field("visual_threshold", &json!("60")).is_err());
        assert!(settings.validate().is_ok());
    }

    #[test]
    fn invalid_settings_are_refused() {
        let mut settings = MatchSettings::default();
        settings.hash_block = 9;
        assert!(settings.validate().is_err());
        settings = MatchSettings::default();
        settings.scene_match_distance = 64;
        assert!(settings.validate().is_err());
        settings = MatchSettings::default();
        settings.fft_size = 1000;
        assert!(settings.validate().is_err());
        settings = MatchSettings::default();
        settings.scene_match_fraction = 101;
        assert!(settings.validate().is_err());
        settings = MatchSettings::default();
        settings.card_dark_level = 220;
        assert!(settings.validate().is_err());
        settings = MatchSettings::default();
        settings.opening_seconds = 0;
        assert!(settings.validate().is_err());
        settings = MatchSettings::default();
        settings.silence_level = 1001;
        assert!(settings.validate().is_err());
    }
}