//! The audio editing surface: the command line, the served tools and the
//! window that drive the waveform editor.
//!
//! One request describes the edit and one function carries it out. The
//! command line, the served tools and the window all build the same request
//! and hand it to the same function, so the window shows what the command
//! line does and the served tool reports what the window wrote.
//!
//! Nothing here reaches outside the process. The source is read with the
//! product's own wave reader, the edits are the editor's own, and the result
//! is written back as a file that can be read again.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine;
use serde_json::{Value, json};

use crate::audio_mastering::{Soundtrack, WaveFormat, read_wave, write_wave, write_wave_to};
use crate::audio_waveform_editor::{
    AacConfig, AudioBuffer, FadeCurve, FadeDirection, Mp3Cut, Mp3Frame, Mp4AudioTrack, Region,
    RingtoneSettings, RingtoneWindow, SilenceSettings, WaveformEditor, choose_ringtone_window,
    measure, measure_region, walk_mp3_frames,
};
use crate::disc::R;
#[path = "mpeg_audio.rs"]
mod mpeg_audio;
#[path = "mpeg_reservoir.rs"]
mod mpeg_reservoir;

/// How the source file is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    /// A wave file, read with the product's own reader.
    Wave,
    Mp3,
    Container,
    /// Raw interleaved sixteen-bit samples.
    Pcm16,
    /// Raw interleaved twenty-four-bit samples, three bytes each.
    Pcm24,
    /// Raw interleaved thirty-two-bit floating point samples.
    PcmFloat,
}

impl InputFormat {
    /// The name the command line and the served tool use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Wave => "wave",
            Self::Mp3 => "mp3",
            Self::Container => "container",
            Self::Pcm16 => "pcm16",
            Self::Pcm24 => "pcm24",
            Self::PcmFloat => "pcmfloat",
        }
    }

    /// The name the command line and the served tool use.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "wave" | "wav" => Ok(Self::Wave),
            "mp3" | "mpeg" => Ok(Self::Mp3),
            "container" | "m4a" | "m4r" | "mp4" => Ok(Self::Container),
            "pcm16" | "s16" => Ok(Self::Pcm16),
            "pcm24" | "s24" => Ok(Self::Pcm24),
            "pcmfloat" | "float" | "f32" => Ok(Self::PcmFloat),
            other => Err(format!(
                "unknown input format {other:?}, expected wave, mp3, container, pcm16, pcm24 or pcmfloat"
            )),
        }
    }
}

/// How the finished sound is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    /// A wave file holding sixteen-bit samples.
    Wave16,
    Mp3,
    /// A wave file holding twenty-four-bit samples.
    Wave24,
    /// A wave file holding thirty-two-bit samples.
    Wave32,
    /// A wave file holding thirty-two-bit floating point samples.
    WaveFloat,
    /// Raw samples in the buffer's own format.
    Raw,
    /// Raw sixteen-bit samples.
    Raw16,
    /// Raw twenty-four-bit samples.
    Raw24,
    /// Raw thirty-two-bit floating point samples.
    RawFloat,
    /// An MP4 container holding the sound.
    Container,
    /// An MP4 container holding advanced audio frames.
    ContainerAac,
}

impl OutputFormat {
    /// The name the command line and the served tool use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Wave16 => "wave16",
            Self::Mp3 => "mp3",
            Self::Wave24 => "wave24",
            Self::Wave32 => "wave32",
            Self::WaveFloat => "wavefloat",
            Self::Raw => "raw",
            Self::Raw16 => "raw16",
            Self::Raw24 => "raw24",
            Self::RawFloat => "rawfloat",
            Self::Container => "container",
            Self::ContainerAac => "containeraac",
        }
    }

    /// The name the command line and the served tool use.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "wave16" | "wav16" | "wav" | "wave" => Ok(Self::Wave16),
            "mp3" | "mpeg" => Ok(Self::Mp3),
            "wave24" | "wav24" => Ok(Self::Wave24),
            "wave32" | "wav32" => Ok(Self::Wave32),
            "wavefloat" | "wavfloat" | "wavef32" => Ok(Self::WaveFloat),
            "raw" => Ok(Self::Raw),
            "raw16" => Ok(Self::Raw16),
            "raw24" => Ok(Self::Raw24),
            "rawfloat" | "rawf32" => Ok(Self::RawFloat),
            "container" | "m4a" | "m4r" | "mp4" => Ok(Self::Container),
            "containeraac" | "aac" => Ok(Self::ContainerAac),
            other => Err(format!(
                "unknown output format {other:?}, expected wav, wave16, wave24, wave32, wavefloat, \
                 mp3, raw, raw16, raw24, rawfloat, m4a, m4r, mp4, container or containeraac"
            )),
        }
    }

    /// The format a file name asks for, when the name says one.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_string_lossy().to_ascii_lowercase();
        match ext.as_str() {
            "wav" | "wave" => Some(Self::Wave16),
            "m4a" | "m4r" | "mp4" => Some(Self::Container),
            "mp3" => Some(Self::Mp3),
            "aac" => Some(Self::ContainerAac),
            "pcm" => Some(Self::Raw),
            _ => None,
        }
    }
}

/// The fade shape the surface applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveName {
    /// The gain rises in a straight line.
    Linear,
    /// The gain follows the sum of the squares of two quarter-turn curves.
    EqualPower,
    /// The gain follows an exponential curve.
    Exponential,
    /// The gain follows a smooth step.
    SCurve,
}

impl CurveName {
    /// The name the command line and the served tool use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::EqualPower => "equal-power",
            Self::Exponential => "exponential",
            Self::SCurve => "s-curve",
        }
    }

    /// The name the command line and the served tool use.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "equal-power" | "equalpower" => Ok(Self::EqualPower),
            "exponential" => Ok(Self::Exponential),
            "s-curve" | "scurve" => Ok(Self::SCurve),
            other => Err(format!(
                "unknown fade curve {other:?}, expected linear, equal-power, exponential or s-curve"
            )),
        }
    }

    /// The shape the editor draws the fade with.
    pub fn curve(self) -> FadeCurve {
        match self {
            Self::Linear => FadeCurve::Linear,
            Self::EqualPower => FadeCurve::EqualPower,
            Self::Exponential => FadeCurve::Exponential,
            Self::SCurve => FadeCurve::SCurve,
        }
    }
}

/// The edit the surface carries out.
#[derive(Clone, Debug)]
pub struct EditRequest {
    /// The file the sound is read from.
    pub input: PathBuf,
    /// The file the sound is written to.
    pub output: Option<PathBuf>,
    /// How the source is read.
    pub input_format: InputFormat,
    /// The rate a raw source is read at.
    pub input_rate: u32,
    /// How many channels a raw source carries.
    pub input_channels: usize,
    /// How the result is written.
    pub output_format: Option<OutputFormat>,
    /// Where the programme is cut to, in milliseconds.
    pub trim_start_ms: Option<u64>,
    /// Where the programme is cut to, in milliseconds.
    pub trim_end_ms: Option<u64>,
    /// Where the programme is split, in milliseconds.
    pub split_ms: Option<u64>,
    /// Whether the segments are joined again.
    pub join: bool,
    /// The region the selection covers: the segment, the start and the end.
    pub select: Option<(usize, u64, u64)>,
    /// Whether the whole of a segment is selected.
    pub select_all: Option<usize>,
    /// Whether the selection is dropped.
    pub clear_selection: bool,
    /// Whether the selection becomes the programme.
    pub extract_selection: bool,
    /// Whether the selection is cut out of the programme.
    pub remove_selection: bool,
    /// A block of sound pasted into the programme.
    pub paste: Option<PathBuf>,
    /// Where a block of sound is inserted, in milliseconds.
    pub insert_at_ms: Option<u64>,
    /// How long the fade in runs, in milliseconds.
    pub fade_in_ms: Option<u64>,
    /// How long the fade out runs, in milliseconds.
    pub fade_out_ms: Option<u64>,
    /// The shape both fades follow.
    pub fade_curve: Option<CurveName>,
    /// The gain the whole programme takes, in decibels.
    pub gain_db: Option<f64>,
    /// Whether the direct-current offset is removed.
    pub remove_dc: bool,
    /// The level the sample peak is brought to, in decibels full scale.
    pub normalize_peak_dbfs: Option<f64>,
    /// The level the true peak is brought to, in decibels full scale.
    pub normalize_true_peak_dbfs: Option<f64>,
    /// The loudness the programme is brought to, in loudness units.
    pub normalize_loudness_lufs: Option<f64>,
    /// Whether the programme is brought to the loudness the settings hold.
    pub normalize_loudness: bool,
    /// The level the average is brought to, in decibels full scale.
    pub normalize_rms_dbfs: Option<f64>,
    /// Whether the silences are cut out.
    pub remove_silence: bool,
    /// The levels the silences are found at.
    pub silence: SilenceSettings,
    /// Whether the last edit is taken back.
    pub undo: bool,
    /// Whether the last edit is put back.
    pub redo: bool,
    /// Whether the levels of the programme are measured.
    pub measure: bool,
    /// The region the levels are measured over.
    pub measure_region: Option<(u64, u64)>,
    /// The region the parts that carry sound are found in.
    pub sound_regions: Option<(u64, u64)>,
    /// The region the parts that are kept are found in.
    pub kept_regions: Option<(u64, u64)>,
    /// The file the peak envelope is written to.
    pub peaks: Option<PathBuf>,
    /// How many buckets the peak envelope holds.
    pub peak_buckets: usize,
    /// How long the ringtone runs, in milliseconds.
    pub ringtone_ms: Option<u64>,
    /// Where the ringtone starts, in milliseconds.
    pub ringtone_start_ms: Option<u64>,
    /// Whether the frames of an MPEG source are listed.
    pub mp3_frames: bool,
    /// The file the advanced audio frames are read from.
    pub aac_frames: Option<PathBuf>,
    /// The rate the advanced audio frames carry.
    pub aac_rate: u32,
    /// How many channels the advanced audio frames carry.
    pub aac_channels: usize,
    /// Whether the container is returned instead of written.
    pub container_bytes: bool,
}

impl Default for EditRequest {
    fn default() -> Self {
        Self {
            input: PathBuf::new(),
            output: None,
            input_format: InputFormat::Wave,
            input_rate: 48_000,
            input_channels: 1,
            output_format: None,
            trim_start_ms: None,
            trim_end_ms: None,
            split_ms: None,
            join: false,
            select: None,
            select_all: None,
            clear_selection: false,
            extract_selection: false,
            remove_selection: false,
            paste: None,
            insert_at_ms: None,
            fade_in_ms: None,
            fade_out_ms: None,
            fade_curve: None,
            gain_db: None,
            remove_dc: false,
            normalize_peak_dbfs: None,
            normalize_true_peak_dbfs: None,
            normalize_loudness_lufs: None,
            normalize_loudness: false,
            normalize_rms_dbfs: None,
            remove_silence: false,
            silence: SilenceSettings::default(),
            undo: false,
            redo: false,
            measure: false,
            measure_region: None,
            sound_regions: None,
            kept_regions: None,
            peaks: None,
            peak_buckets: 1_024,
            ringtone_ms: None,
            ringtone_start_ms: None,
            mp3_frames: false,
            aac_frames: None,
            aac_rate: 48_000,
            aac_channels: 1,
            container_bytes: false,
        }
    }
}

/// The peak of one bucket of the programme, in decibels full scale.
#[derive(Clone, Copy, Debug)]
pub struct Peak {
    /// The start of the bucket, in milliseconds.
    pub start_ms: u64,
    /// The length of the bucket, in milliseconds.
    pub length_ms: u64,
    /// The largest sample in the bucket, in decibels full scale.
    pub peak_dbfs: f64,
    /// The average level of the bucket, in decibels full scale.
    pub rms_dbfs: f64,
    /// Whether the bucket falls inside the selection.
    pub selected: bool,
}

/// The sound of a file with the peak envelope the window draws.
///
/// The file is read with the product's own reader and the envelope is
/// measured with the same code the command line and the served tool use, so
/// the window draws the sound the program hears.
pub fn sound_peaks(path: &Path, buckets: usize) -> R<(AudioBuffer, Vec<Peak>)> {
    let request = EditRequest {
        input: path.to_path_buf(),
        ..EditRequest::default()
    };
    let buffer = read_source(&request)?;
    let peaks = peak_envelope(&buffer, buckets.max(1), None);
    Ok((buffer, peaks))
}

/// The number of frames a span of milliseconds holds at a rate.
fn frames_for(milliseconds: u64, rate: u32) -> u64 {
    u64::from(rate).saturating_mul(milliseconds) / 1_000
}

/// The region a span of milliseconds covers.
fn region_for(buffer: &AudioBuffer, start_ms: u64, end_ms: u64) -> R<Region> {
    let frames = buffer.frames();
    let start = frames_for(start_ms, buffer.sample_rate()).min(frames);
    let end = frames_for(end_ms, buffer.sample_rate()).min(frames);
    Region::new(start, end)
}

/// The decibels full scale a level of full scale reads.
fn dbfs(level: f64) -> f64 {
    if level <= 0.0 {
        -96.0
    } else {
        20.0 * level.log10()
    }
}

/// Read the source into a block of sound.
pub fn read_source(request: &EditRequest) -> R<AudioBuffer> {
    match request.input_format {
        InputFormat::Wave => {
            let track = read_wave(&request.input)?;
            AudioBuffer::from_f32(&track.samples, track.channels, track.sample_rate)
        }
        InputFormat::Mp3 | InputFormat::Container => {
            Err("compressed source decoding is unavailable for sample-domain edits".to_string())
        }
        InputFormat::Pcm16 => {
            let bytes = fs::read(&request.input)
                .map_err(|error| format!("{}: {error}", request.input.display()))?;
            if !bytes.len().is_multiple_of(2) {
                return Err("PCM16 input ends with an incomplete sample".to_string());
            }
            let mut samples = Vec::with_capacity(bytes.len() / 2);
            for pair in bytes.chunks_exact(2) {
                samples.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
            AudioBuffer::from_i16(&samples, request.input_channels, request.input_rate)
        }
        InputFormat::Pcm24 => {
            let bytes = fs::read(&request.input)
                .map_err(|error| format!("{}: {error}", request.input.display()))?;
            if !bytes.len().is_multiple_of(3) {
                return Err("PCM24 input ends with an incomplete sample".to_string());
            }
            let mut samples = Vec::with_capacity(bytes.len() / 3);
            for triple in bytes.chunks_exact(3) {
                let value = i32::from(triple[0])
                    | (i32::from(triple[1]) << 8)
                    | (i32::from(triple[2]) << 16);
                let value = (value << 8) >> 8;
                samples.push(value);
            }
            AudioBuffer::from_i24(&samples, request.input_channels, request.input_rate)
        }
        InputFormat::PcmFloat => {
            let bytes = fs::read(&request.input)
                .map_err(|error| format!("{}: {error}", request.input.display()))?;
            if !bytes.len().is_multiple_of(4) {
                return Err("floating PCM input ends with an incomplete sample".to_string());
            }
            let mut samples = Vec::with_capacity(bytes.len() / 4);
            for quad in bytes.chunks_exact(4) {
                samples.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
            }
            AudioBuffer::from_f32(&samples, request.input_channels, request.input_rate)
        }
    }
}

/// The name an output carries for its source: the file name, not the
/// private absolute path of the machine the output was made on.
fn source_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// The peak envelope of a block of sound, one pair of levels per bucket.
///
/// A selection marks the buckets it covers, so the window can show where the
/// region that will be kept lies.
pub fn peak_envelope(buffer: &AudioBuffer, buckets: usize, selection: Option<Region>) -> Vec<Peak> {
    let buckets = buckets.max(1);
    let frames = buffer.frames();
    let channels = buffer.channels();
    let full_scale = buffer.format().full_scale_units();
    let mut peaks = Vec::with_capacity(buckets.min(usize::try_from(frames).unwrap_or(usize::MAX)));
    if frames == 0 {
        return peaks;
    }
    let per_bucket = frames.div_ceil(buckets as u64).max(1);
    let rate = f64::from(buffer.sample_rate());
    let mut start = 0u64;
    while start < frames {
        let end = (start + per_bucket).min(frames);
        let peak = match Region::new(start, end) {
            Ok(region) => buffer.peak(region).unwrap_or(0.0) / full_scale,
            Err(_) => 0.0,
        };
        let mut sum = 0.0f64;
        let mut count = 0u64;
        for frame in start..end {
            for channel in 0..channels {
                let value = buffer.normalized_sample(frame, channel).unwrap_or(0.0);
                sum += value * value;
                count += 1;
            }
        }
        let rms = if count == 0 {
            0.0
        } else {
            (sum / count as f64).sqrt()
        };
        peaks.push(Peak {
            start_ms: (start as f64 * 1000.0 / rate).round() as u64,
            length_ms: ((end - start) as f64 * 1000.0 / rate).round() as u64,
            peak_dbfs: dbfs(peak),
            rms_dbfs: dbfs(rms),
            selected: selection
                .map(|region| region.contains(start))
                .unwrap_or(false),
        });
        start = end;
    }
    peaks
}

/// The levels of a region, as the report carries them.
///
/// A measurement that fails is the failure of the request, so it propagates
/// and the process exits non-zero rather than carrying an error inside an
/// otherwise successful report.
fn report_of(buffer: &AudioBuffer) -> R<Value> {
    let report = measure(buffer)?;
    Ok(json!({
        "integrated_lufs": report.integrated_lufs,
        "max_momentary_lufs": report.max_momentary_lufs,
        "max_short_term_lufs": report.max_short_term_lufs,
        "true_peak_dbfs": report.true_peak_dbfs,
        "sample_peak_dbfs": report.sample_peak_dbfs,
        "rms_dbfs": report.rms_dbfs,
        "frames": report.frames,
        "seconds": report.seconds,
    }))
}

/// The regions of a span, as the report carries them.
fn regions_json(regions: &[Region]) -> Value {
    json!(
        regions
            .iter()
            .map(|region| json!({ "start": region.start(), "end": region.end() }))
            .collect::<Vec<_>>()
    )
}

/// The frames of an MPEG source, as the report carries them.
fn frames_json(frames: &[Mp3Frame]) -> Value {
    json!(
        frames
            .iter()
            .map(|frame| json!({
                "offset": frame.offset,
                "length": frame.length,
                "bitrate_bps": frame.bitrate_bps,
                "sample_rate": frame.sample_rate,
                "channels": frame.channels,
                "samples": frame.samples,
                "padding": frame.padding,
            }))
            .collect::<Vec<_>>()
    )
}

/// The cut of an MPEG source, as the report carries it.
fn cut_json(cut: &Mp3Cut) -> Value {
    json!({
        "bytes": cut.bytes.len(),
        "frames": cut.frames,
        "start_ms": cut.start.as_millis() as u64,
        "duration_ms": cut.duration.as_millis() as u64,
    })
}

/// Write the finished sound to the named destination.
fn write_output(
    request: &EditRequest,
    buffer: &AudioBuffer,
    format: OutputFormat,
    path: &Path,
) -> R<Value> {
    match format {
        OutputFormat::Mp3 => {
            let bytes = mpeg_audio::encode(
                &buffer.to_f32(),
                buffer.sample_rate(),
                u16::try_from(buffer.channels())
                    .map_err(|_| "MP3 channel count exceeds the supported range")?,
            )?;
            fs::write(path, &bytes).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(json!({ "path": path.display().to_string(), "bytes": bytes.len() }))
        }
        OutputFormat::Wave16
        | OutputFormat::Wave24
        | OutputFormat::Wave32
        | OutputFormat::WaveFloat => {
            let track = Soundtrack::new(buffer.sample_rate(), buffer.channels(), buffer.to_f32());
            let wave = match format {
                OutputFormat::Wave16 => WaveFormat::Pcm16,
                OutputFormat::Wave24 => WaveFormat::Pcm24,
                OutputFormat::Wave32 => WaveFormat::Pcm32,
                _ => WaveFormat::Float32,
            };
            // A format the caller named by alias chooses the destination; a
            // format read from the file name still has to read as a wave.
            if request.output_format.is_some() {
                write_wave_to(path, &track, wave)?;
            } else {
                write_wave(path, &track, wave)?;
            }
            Ok(
                json!({ "path": path.display().to_string(), "bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0) }),
            )
        }
        OutputFormat::Raw => {
            let bytes = buffer.to_pcm_bytes();
            fs::write(path, &bytes).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(json!({ "path": path.display().to_string(), "bytes": bytes.len() }))
        }
        OutputFormat::Raw16 => {
            let bytes = buffer.to_i16();
            let mut out = Vec::with_capacity(bytes.len() * 2);
            for value in bytes {
                out.extend_from_slice(&value.to_le_bytes());
            }
            fs::write(path, &out).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(json!({ "path": path.display().to_string(), "bytes": out.len() }))
        }
        OutputFormat::Raw24 => {
            let bytes = buffer.to_i24();
            let mut out = Vec::with_capacity(bytes.len() * 3);
            for value in bytes {
                let value = value.to_le_bytes();
                out.extend_from_slice(&value[..3]);
            }
            fs::write(path, &out).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(json!({ "path": path.display().to_string(), "bytes": out.len() }))
        }
        OutputFormat::RawFloat => {
            let bytes = buffer.to_f32();
            let mut out = Vec::with_capacity(bytes.len() * 4);
            for value in bytes {
                out.extend_from_slice(&value.to_le_bytes());
            }
            fs::write(path, &out).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(json!({ "path": path.display().to_string(), "bytes": out.len() }))
        }
        OutputFormat::Container | OutputFormat::ContainerAac => {
            let track = if let Some(source) = request.aac_frames.as_ref() {
                Mp4AudioTrack::Aac {
                    frames: read_aac_frames(source)?,
                    config: AacConfig::low_complexity(request.aac_rate, request.aac_channels)?,
                }
            } else {
                if !matches!(buffer.channels(), 1 | 2 | 6) {
                    return Err(format!(
                        "AAC encoding supports 1, 2 or 6 channels, received {}",
                        buffer.channels()
                    ));
                }
                let config = AacConfig::low_complexity(buffer.sample_rate(), buffer.channels())?;
                let encoder = crate::media_pipeline::aac::AacEncoder::new(
                    buffer.sample_rate(),
                    buffer.channels() as u16,
                    192,
                )?;
                let mut pcm = buffer.to_i16();
                let stride = 1024 * buffer.channels();
                let remainder = pcm.len() % stride;
                if remainder != 0 {
                    pcm.resize(pcm.len() + stride - remainder, 0);
                }
                let frames = encoder
                    .encode_pcm(&pcm, 0)
                    .into_iter()
                    .map(|f| f.data)
                    .collect();
                Mp4AudioTrack::AacTimed {
                    frames,
                    config,
                    source_frames: buffer.frames(),
                }
            };
            if request.container_bytes {
                let mut bytes = crate::audio_waveform_editor::build_mp4(&track)?;
                if path
                    .extension()
                    .is_some_and(|ext| ext.to_string_lossy().eq_ignore_ascii_case("m4r"))
                {
                    bytes[8..12].copy_from_slice(b"M4R ");
                    bytes[16..20].copy_from_slice(b"M4R ");
                }
                return Ok(json!({
                    "bytes": bytes.len(),
                    "container_base64": base64::engine::general_purpose::STANDARD.encode(&bytes),
                }));
            }
            crate::audio_waveform_editor::write_mp4(path, &track)?;
            Ok(json!({
                "path": path.display().to_string(),
                "bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
            }))
        }
    }
}

/// Read a file of advanced audio frames: each frame is preceded by its length
/// as four bytes in the order the network uses.
fn read_aac_frames(path: &Path) -> R<Vec<Vec<u8>>> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut frames = Vec::new();
    let mut offset = 0usize;
    while offset + 4 <= bytes.len() {
        let length = u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        offset += 4;
        if length == 0 {
            return Err("a frame of advanced audio carries no bytes".to_string());
        }
        if offset + length > bytes.len() {
            return Err("a frame of advanced audio runs past the end of the file".to_string());
        }
        frames.push(bytes[offset..offset + length].to_vec());
        offset += length;
    }
    if frames.is_empty() {
        return Err("the file holds no frames of advanced audio".to_string());
    }
    if offset != bytes.len() {
        return Err("the file ends with an incomplete advanced audio frame length".to_string());
    }
    Ok(frames)
}

/// The fade shape the editor draws, sampled at the start, the middle and the
/// end of the fade.
fn curve_report(name: CurveName, curve: FadeCurve) -> Value {
    let at = |position: f64, direction: FadeDirection| {
        json!({
            "position": position,
            "gain": curve.gain(position, direction),
        })
    };
    json!({
        "name": name.name(),
        "fade_in": [at(0.0, FadeDirection::In), at(0.5, FadeDirection::In), at(1.0, FadeDirection::In)],
        "fade_out": [at(0.0, FadeDirection::Out), at(0.5, FadeDirection::Out), at(1.0, FadeDirection::Out)],
    })
}

/// Carry out the edit and report what happened.
///
/// Every position the request carries is a position in the source timeline:
/// the trim, the split, the selection and the insertion all name a moment
/// in the file that was read. The parts the editor keeps are trimmed and
/// split, so each of them starts at a known moment, and the positions are
/// read against that start. The shaping - the gain, the fades, the levels
/// and the silence - is applied to the whole of the programme that is left.
pub fn run(request: &EditRequest) -> R<Value> {
    guard_audio_paths(request)?;
    let extension = request
        .input
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension == "mp3" || request.input_format == InputFormat::Mp3 {
        return run_mp3(request);
    }
    if matches!(extension.as_str(), "m4a" | "m4r" | "mp4")
        || request.input_format == InputFormat::Container
    {
        return run_container(request);
    }
    let mut report = json!({
        "input": request.input.display().to_string(),
        "input_format": request.input_format.name(),
    });

    // The settings the caller did not name are read from the layers: the
    // command line, the environment, the settings file and the window.
    let sources = crate::feature_settings::Sources::load()?;
    let mut settings = json!({});
    let mut fade_curve = request.fade_curve;
    if fade_curve.is_none() && (request.fade_in_ms.is_some() || request.fade_out_ms.is_some()) {
        let setting = sources.text_checked(
            crate::settings_registry::AUDIO_FADE_CURVE_KEY,
            None,
            &|name| {
                matches!(
                    name.trim().to_ascii_lowercase().as_str(),
                    "linear" | "equal-power" | "exponential" | "s-curve"
                )
            },
        )?;
        if let Ok(curve) = CurveName::parse(&setting.value) {
            settings["fade_curve"] = json!({
                "value": curve.name(),
                "layer": setting.layer.name(),
            });
            fade_curve = Some(curve);
        }
    }
    // A request that asks for a fade and names no length of its own takes
    // both lengths from the settings, the way a request that asks for a
    // normalisation and names no level takes the level from them. A request
    // that names a length uses that length and leaves the other end alone.
    let mut fade_in_ms = request.fade_in_ms;
    let mut fade_out_ms = request.fade_out_ms;
    let asks_for_a_fade =
        fade_curve.is_some() || request.fade_in_ms.is_some() || request.fade_out_ms.is_some();
    if asks_for_a_fade && fade_in_ms.is_none() && fade_out_ms.is_none() {
        for (key, slot) in [
            (crate::settings_registry::AUDIO_FADE_IN_KEY, "fade_in_ms"),
            (crate::settings_registry::AUDIO_FADE_OUT_KEY, "fade_out_ms"),
        ] {
            let Some(setting) = sources.number(key, None)? else {
                continue;
            };
            let Some(milliseconds) = setting.number() else {
                continue;
            };
            if milliseconds <= 0. {
                continue;
            }
            settings[slot] = json!({
                "value": milliseconds,
                "layer": setting.layer.name(),
            });
            if slot == "fade_in_ms" {
                fade_in_ms = Some(milliseconds as u64);
            } else {
                fade_out_ms = Some(milliseconds as u64);
            }
        }
    }

    let mut loudness_target = request.normalize_loudness_lufs;
    if loudness_target.is_none() && request.normalize_loudness {
        if let Some(setting) =
            sources.number(crate::settings_registry::AUDIO_LOUDNESS_TARGET_KEY, None)?
        {
            if let Some(target) = setting.number() {
                settings["loudness_target_lufs"] = json!({
                    "value": target,
                    "layer": setting.layer.name(),
                });
                loudness_target = Some(target);
            }
        }
    }
    let mut silence = request.silence;
    if request.remove_silence {
        if let Some(setting) =
            sources.number(crate::settings_registry::AUDIO_SILENCE_THRESHOLD_KEY, None)?
        {
            if let Some(threshold) = setting.number() {
                silence.threshold_dbfs = threshold;
                settings["silence_threshold_dbfs"] = json!({
                    "value": threshold,
                    "layer": setting.layer.name(),
                });
            }
        }
        if let Some(setting) =
            sources.number(crate::settings_registry::AUDIO_SILENCE_MINIMUM_KEY, None)?
        {
            if let Some(minimum) = setting.number() {
                silence.minimum_silence_ms = minimum;
                settings["silence_minimum_ms"] = json!({
                    "value": minimum,
                    "layer": setting.layer.name(),
                });
            }
        }
    }
    if !settings.as_object().is_some_and(|map| map.is_empty()) {
        report["settings"] = settings;
    }

    // The frame paths read the source as bytes; the editing paths read it as
    // sound. A request that asks for both does both.
    if request.mp3_frames {
        let bytes = fs::read(&request.input)
            .map_err(|error| format!("{}: {error}", request.input.display()))?;
        let frames = walk_mp3_frames(&bytes)?;
        report["mpeg_frames"] = frames_json(&frames);
    }

    let buffer = read_source(request)?;
    report["sample_rate"] = json!(buffer.sample_rate());
    report["channels"] = json!(buffer.channels());
    report["sample_format"] = json!(buffer.format().name());
    report["input_frames"] = json!(buffer.frames());
    report["input_duration_ms"] = json!(buffer.duration().as_millis() as u64);

    if request.mp3_frames {
        // The frame report is the whole of the request when it asks for frames.
        return Ok(report);
    }

    let mut editor = WaveformEditor::new(buffer.clone())?;
    // The moment in the source each part of the programme starts at.
    let mut starts: Vec<u64> = vec![0];

    if let Some(start_ms) = request.trim_start_ms {
        let end = request
            .trim_end_ms
            .unwrap_or_else(|| buffer.duration().as_millis() as u64);
        let region = region_for(&buffer, start_ms, end)?;
        editor.trim(0, region)?;
        starts[0] = start_ms;
    } else if let Some(end_ms) = request.trim_end_ms {
        let region = region_for(&buffer, 0, end_ms)?;
        editor.trim(0, region)?;
    }

    if let Some(split_ms) = request.split_ms {
        let part = editor.segments()[0].clone();
        let frame =
            frames_for(split_ms.saturating_sub(starts[0]), part.sample_rate()).min(part.frames());
        editor.split(0, frame)?;
        starts.push(split_ms);
    }

    if request.join {
        let every: Vec<usize> = (0..editor.segment_count()).collect();
        if every.len() > 1 {
            editor.join(&every)?;
            starts = vec![starts[0]];
        }
    }

    if let Some((segment, start_ms, end_ms)) = request.select {
        let part = editor.segment(segment)?.clone();
        let region = region_for(
            &part,
            start_ms.saturating_sub(starts[segment]),
            end_ms.saturating_sub(starts[segment]),
        )?;
        editor.select(segment, region)?;
    }
    if let Some(segment) = request.select_all {
        editor.select_all(segment)?;
    }
    if request.clear_selection {
        editor.clear_selection();
    }

    if request.remove_selection {
        editor.remove_selection()?;
    }

    if let Some(path) = request.paste.as_ref() {
        let block = read_block(path)?;
        if let Some(milliseconds) = request.insert_at_ms {
            let part = editor.segments()[0].clone();
            let frame = frames_for(milliseconds.saturating_sub(starts[0]), part.sample_rate())
                .min(part.frames());
            editor.insert_at(0, frame, &block)?;
        } else {
            editor.paste(&block)?;
        }
    }

    // The shaping that follows is applied to the whole of the programme that
    // is left, so the region it covers is read from the part itself.
    let part = editor.segments()[0].clone();
    let whole = Region::new(0, part.frames())?;

    if let Some(decibels) = request.gain_db {
        editor.apply_gain(0, whole, decibels)?;
    }
    if request.remove_dc {
        editor.remove_dc_offset(0, whole)?;
    }

    let curve = fade_curve.unwrap_or(CurveName::Linear).curve();
    if let Some(milliseconds) = fade_in_ms {
        editor.fade_in(0, whole, milliseconds as f64, curve)?;
    }
    if let Some(milliseconds) = fade_out_ms {
        editor.fade_out(0, whole, milliseconds as f64, curve)?;
    }
    if fade_in_ms.is_some() || fade_out_ms.is_some() {
        report["fade_curve"] = curve_report(fade_curve.unwrap_or(CurveName::Linear), curve);
    }

    if let Some(target) = request.normalize_peak_dbfs {
        editor.normalize_peak(0, whole, target)?;
    }
    if let Some(target) = request.normalize_true_peak_dbfs {
        editor.normalize_true_peak(0, whole, target)?;
    }
    if let Some(target) = request.normalize_rms_dbfs {
        editor.normalize_rms(0, whole, target)?;
    }
    if let Some(target) = loudness_target {
        editor.normalize_loudness(0, whole, target)?;
    }

    if request.remove_silence {
        editor.trim_silence(0, &silence)?;
    }

    if request.undo {
        report["undone"] = json!(editor.undo());
    }
    if request.redo {
        report["redone"] = json!(editor.redo());
    }

    let programme = if request.extract_selection {
        editor.extract_selection()?
    } else {
        editor.program()?
    };

    report["segments"] = json!(editor.segment_count());
    report["frames"] = json!(programme.frames());
    report["duration_ms"] = json!(programme.duration().as_millis() as u64);
    report["source_frames"] = json!(editor.source().frames());
    report["source_duration_ms"] = json!(editor.source().duration().as_millis() as u64);
    report["segment_frames"] = json!(
        editor
            .segments()
            .iter()
            .map(|segment| segment.frames())
            .collect::<Vec<_>>()
    );
    report["can_undo"] = json!(editor.can_undo());
    report["can_redo"] = json!(editor.can_redo());
    report["history_depth"] = json!(editor.history_depth());
    if let Some(selection) = editor.selection() {
        report["selection"] = json!({
            "segment": selection.segment(),
            "start": selection.region().start(),
            "end": selection.region().end(),
        });
    }

    if request.measure {
        report["measure"] = measure_report(&programme, request.measure_region)?;
    }

    if let Some((start_ms, end_ms)) = request.sound_regions {
        let region = region_for(&programme, start_ms, end_ms)?;
        let regions =
            crate::audio_waveform_editor::sound_regions(&programme, region, &request.silence)?;
        report["sound_regions"] = regions_json(&regions);
    }
    if let Some((start_ms, end_ms)) = request.kept_regions {
        let region = region_for(&programme, start_ms, end_ms)?;
        let regions =
            crate::audio_waveform_editor::kept_regions(&programme, region, &request.silence)?;
        report["kept_regions"] = regions_json(&regions);
    }

    if request.peaks.is_some() {
        let selection = editor.selection().map(|selection| selection.region());
        report["peaks"] = peaks_to_file(request, &programme, selection)?;
    }

    let format = request
        .output_format
        .or_else(|| {
            request
                .output
                .as_ref()
                .and_then(|p| OutputFormat::from_path(p))
        })
        .unwrap_or(OutputFormat::Wave16);

    if request.output.is_some() && request.ringtone_ms.is_none() {
        let base = request.output.as_ref().expect("the request named an output");
        if editor.segment_count() > 1 {
            // A split timeline writes every part to its own file; the report
            // names them all, and the first keeps the plain output slot.
            let mut outputs = Vec::with_capacity(editor.segment_count());
            for (index, segment) in editor.segments().iter().enumerate() {
                let path = segment_output_path(base, index);
                let written = write_output(request, segment, format, &path)?;
                if index == 0 {
                    report["output"] = written.clone();
                }
                outputs.push(written);
            }
            report["outputs"] = json!(outputs);
        } else {
            let written = write_output(request, &programme, format, base)?;
            report["output"] = written;
        }
        report["output_format"] = json!(format.name());
    }

    if request.ringtone_ms.is_some() {
        // The window the ringtone would take from a decoded source is
        // reported alongside the cut, so the caller can see where it came from.
        let settings = RingtoneSettings {
            target_duration: Duration::from_millis(request.ringtone_ms.unwrap_or_default()),
            start: request.ringtone_start_ms.map(Duration::from_millis),
        };
        let window = choose_ringtone_window(&programme, &settings)?;
        report["ringtone_window"] = ringtone_json(&window);
        report["ringtone"] = ringtone_json(&window);
        if let Some(path) = request.output.as_ref() {
            let region = Region::new(window.start_frame, window.start_frame + window.frames)?;
            let cut = programme.slice(region)?;
            let written = write_output(request, &cut, format, path)?;
            report["output"] = written;
            report["output_format"] = json!(format.name());
        }
    }

    Ok(report)
}

/// The destination one part of a split timeline is written to.
fn segment_output_path(base: &Path, index: usize) -> PathBuf {
    let stem = base
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("output");
    let extension = base
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| format!(".{ext}"))
        .unwrap_or_default();
    base.with_file_name(format!("{stem}-{}{extension}", index + 1))
}

/// Check all named destinations before any side effect, including peak export.
/// A split timeline writes one file per part, each named from the destination
/// the request carries.
fn guard_audio_paths(request: &EditRequest) -> R<()> {
    let mut sources: Vec<&Path> = vec![&request.input];
    if let Some(path) = request.paste.as_deref() {
        sources.push(path);
    }
    if let Some(path) = request.aac_frames.as_deref() {
        sources.push(path);
    }
    let destinations: Vec<&Path> = [request.output.as_deref(), request.peaks.as_deref()]
        .into_iter()
        .flatten()
        .collect();
    for destination in &destinations {
        for source in &sources {
            if same_audio_file(destination, source)? {
                return Err(format!(
                    "output {} aliases source {}",
                    destination.display(),
                    source.display()
                ));
            }
        }
    }
    for (index, destination) in destinations.iter().enumerate() {
        for other in destinations.iter().skip(index + 1) {
            if same_audio_file(destination, other)? {
                return Err(format!(
                    "outputs {} and {} alias one another",
                    destination.display(),
                    other.display()
                ));
            }
        }
    }
    Ok(())
}

fn same_audio_file(left: &Path, right: &Path) -> R<bool> {
    let resolved = |path: &Path| -> R<PathBuf> {
        if let Ok(canonical) = fs::canonicalize(path) {
            return Ok(canonical);
        }
        if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
            if let Ok(canonical) = fs::canonicalize(parent) {
                return Ok(canonical.join(name));
            }
        }
        if path.is_absolute() {
            Ok(path.to_path_buf())
        } else {
            Ok(std::env::current_dir()
                .map_err(|e| e.to_string())?
                .join(path))
        }
    };
    if resolved(left)? == resolved(right)? {
        return Ok(true);
    }
    if let (Ok(a), Ok(b)) = (fs::metadata(left), fs::metadata(right)) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if a.dev() == b.dev() && a.ino() == b.ino() {
                return Ok(true);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (a, b);
        }
    }
    Ok(false)
}

/// The flags that ask for the sound reports: the measurement, the peak
/// envelope and the region maps. These are the only sample-domain requests
/// a decoded container sound can answer.
fn sample_reports_requested(request: &EditRequest) -> bool {
    request.measure
        || request.measure_region.is_some()
        || request.sound_regions.is_some()
        || request.kept_regions.is_some()
        || request.peaks.is_some()
}

/// The flags that reshape the sound itself.
fn sample_shape_requested(request: &EditRequest) -> bool {
    request.split_ms.is_some()
        || request.join
        || request.select.is_some()
        || request.select_all.is_some()
        || request.clear_selection
        || request.extract_selection
        || request.remove_selection
        || request.paste.is_some()
        || request.insert_at_ms.is_some()
        || request.fade_in_ms.is_some()
        || request.fade_out_ms.is_some()
        || request.fade_curve.is_some()
        || request.gain_db.is_some()
        || request.remove_dc
        || request.normalize_peak_dbfs.is_some()
        || request.normalize_true_peak_dbfs.is_some()
        || request.normalize_loudness_lufs.is_some()
        || request.normalize_loudness
        || request.normalize_rms_dbfs.is_some()
        || request.remove_silence
        || request.undo
        || request.redo
}

fn sample_edit_requested(request: &EditRequest) -> bool {
    sample_reports_requested(request) || sample_shape_requested(request)
}

/// Whether a container request carries only the reports the decoded sound
/// can answer, with no reshaping that needs the editor.
fn container_reports_only(request: &EditRequest) -> bool {
    sample_reports_requested(request)
        && !sample_shape_requested(request)
        && request.ringtone_ms.is_none()
}

/// Decode the first audio track of a container into sound, so the reports
/// the sample-domain path answers can run on compressed media.
///
/// The decode follows the delivery pipeline: an AAC track is decoded with
/// the product's own decoder, an AC-3 track with the Dolby decoder, and any
/// other codec is refused by name.
fn decode_container_audio(request: &EditRequest) -> R<AudioBuffer> {
    use crate::media_pipeline::mp4;
    let mut file = fs::File::open(&request.input)
        .map_err(|error| format!("{}: {error}", request.input.display()))?;
    let tracks = mp4::read_tracks(&request.input)?;
    let track = tracks
        .iter()
        .find(|track| track.handler == *b"soun")
        .ok_or("the container has no audio tracks")?;
    let mut samples = Vec::with_capacity(track.sizes.len());
    for index in 0..track.sizes.len() {
        samples.push(mp4::read_sample(&mut file, track, index)?);
    }
    let (pcm, channels) = if track.codec == "mp4a" {
        let channels = usize::from(track.channels);
        let pcm = crate::media_pipeline::decode_audio(&samples, channels)?;
        (pcm, channels)
    } else if track.is_ac3 {
        let decoded = crate::media_pipeline::ac3::decode_pcm(&samples.concat())?;
        let planes = decoded.planes.len();
        let frames = decoded
            .planes
            .iter()
            .map(|plane| plane.len())
            .min()
            .unwrap_or(0);
        let mut interleaved = Vec::with_capacity(frames * planes);
        for frame in 0..frames {
            for plane in &decoded.planes {
                interleaved.push(f32::from(plane[frame]) / 32768.0);
            }
        }
        (interleaved, planes)
    } else {
        return Err(format!(
            "the container's audio track carries the codec {}, which the reports do not decode",
            track.codec
        ));
    };
    AudioBuffer::from_f32(&pcm, channels, track.sample_rate)
}

/// The measurement the report carries, over the whole programme or a region.
///
/// A measurement that fails is the failure of the request: the error
/// propagates and the process exits non-zero, rather than an error sitting
/// inside an otherwise successful report.
fn measure_report(programme: &AudioBuffer, region_request: Option<(u64, u64)>) -> R<Value> {
    match region_request {
        Some((start_ms, end_ms)) => {
            let region = region_for(programme, start_ms, end_ms)?;
            let r = measure_region(programme, region)?;
            Ok(json!({
                "integrated_lufs": r.integrated_lufs,
                "max_momentary_lufs": r.max_momentary_lufs,
                "max_short_term_lufs": r.max_short_term_lufs,
                "true_peak_dbfs": r.true_peak_dbfs,
                "sample_peak_dbfs": r.sample_peak_dbfs,
                "rms_dbfs": r.rms_dbfs,
                "frames": r.frames,
                "seconds": r.seconds,
            }))
        }
        None => report_of(programme),
    }
}

/// Write the peak envelope of a block of sound to the named file, and the
/// report entry that names it.
fn peaks_to_file(
    request: &EditRequest,
    programme: &AudioBuffer,
    selection: Option<Region>,
) -> R<Value> {
    let path = request
        .peaks
        .as_ref()
        .ok_or("the request names no peak file")?;
    let peaks = peak_envelope(programme, request.peak_buckets, selection);
    let body = json!({
        "source": source_name(&request.input),
        "buckets": peaks.len(),
        "peaks": peaks
            .iter()
            .map(|peak| json!({
                "start_ms": peak.start_ms,
                "length_ms": peak.length_ms,
                "peak_dbfs": peak.peak_dbfs,
                "rms_dbfs": peak.rms_dbfs,
                "selected": peak.selected,
            }))
            .collect::<Vec<_>>(),
    });
    fs::write(path, serde_json::to_vec_pretty(&body).unwrap_or_default())
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(json!({ "path": path.display().to_string(), "buckets": peaks.len() }))
}

/// The reports a decoded container sound answers: the measurement, the peak
/// envelope and the region maps, over the whole track or a trimmed window.
fn container_reports(request: &EditRequest, decoded: &AudioBuffer) -> R<Value> {
    let programme = if request.trim_start_ms.is_some() || request.trim_end_ms.is_some() {
        let start = request.trim_start_ms.unwrap_or(0);
        let end = request
            .trim_end_ms
            .unwrap_or_else(|| decoded.duration().as_millis() as u64);
        let region = region_for(decoded, start, end)?;
        decoded.slice(region)?
    } else {
        decoded.clone()
    };
    let mut report = json!({
        "input": request.input.display().to_string(),
        "input_format": "container",
        "sample_rate": json!(decoded.sample_rate()),
        "channels": json!(decoded.channels()),
        "sample_format": json!(decoded.format().name()),
        "input_frames": json!(decoded.frames()),
        "input_duration_ms": json!(decoded.duration().as_millis() as u64),
        "segments": json!(1),
        "frames": json!(programme.frames()),
        "duration_ms": json!(programme.duration().as_millis() as u64),
        "source_frames": json!(decoded.frames()),
        "source_duration_ms": json!(decoded.duration().as_millis() as u64),
        "segment_frames": json!([programme.frames()]),
    });
    if request.measure {
        report["measure"] = measure_report(&programme, request.measure_region)?;
    }
    if let Some((start_ms, end_ms)) = request.sound_regions {
        let region = region_for(&programme, start_ms, end_ms)?;
        let regions =
            crate::audio_waveform_editor::sound_regions(&programme, region, &request.silence)?;
        report["sound_regions"] = regions_json(&regions);
    }
    if let Some((start_ms, end_ms)) = request.kept_regions {
        let region = region_for(&programme, start_ms, end_ms)?;
        let regions =
            crate::audio_waveform_editor::kept_regions(&programme, region, &request.silence)?;
        report["kept_regions"] = regions_json(&regions);
    }
    if request.peaks.is_some() {
        report["peaks"] = peaks_to_file(request, &programme, None)?;
    }
    if let Some(path) = request.output.as_ref() {
        let format = request
            .output_format
            .or_else(|| OutputFormat::from_path(path))
            .unwrap_or(OutputFormat::Wave16);
        let written = write_output(request, &programme, format, path)?;
        report["output"] = written;
        report["output_format"] = json!(format.name());
    }
    Ok(report)
}

fn compressed_span(request: &EditRequest, total_ms: u64) -> R<(u64, u64)> {
    let start = request
        .ringtone_start_ms
        .or(request.trim_start_ms)
        .unwrap_or(0);
    let end = if let Some(duration) = request.ringtone_ms {
        if duration == 0 {
            return Err("ringtone length must exceed zero".to_string());
        }
        start
            .checked_add(duration)
            .ok_or("ringtone length exceeds the source timeline")?
    } else {
        request.trim_end_ms.unwrap_or(total_ms)
    };
    if start >= end || start >= total_ms {
        return Err("the requested cut is outside the source timeline".to_string());
    }
    Ok((start, end.min(total_ms)))
}

fn run_mp3(request: &EditRequest) -> R<Value> {
    if sample_edit_requested(request) {
        return Err("sample-domain editing of MP3 requires a decoder".to_string());
    }
    let bytes = fs::read(&request.input)
        .map_err(|error| format!("{}: {error}", request.input.display()))?;
    let frames = walk_mp3_frames(&bytes)?;
    let total_ms = frames
        .iter()
        .map(|f| f.duration().as_micros() as u64)
        .sum::<u64>()
        / 1000;
    let mut report = json!({"input":request.input.display().to_string(),"input_format":"mp3", "input_duration_ms":total_ms});
    if request.mp3_frames {
        report["mpeg_frames"] = frames_json(&frames);
    }
    if request.ringtone_ms.is_some()
        || request.trim_start_ms.is_some()
        || request.trim_end_ms.is_some()
    {
        let (start, end) = compressed_span(request, total_ms)?;
        let mut cut = crate::audio_waveform_editor::slice_mp3_frames(
            &bytes,
            Duration::from_millis(start),
            Duration::from_millis(end),
        )?;
        cut.bytes = mpeg_reservoir::cut(&bytes, start as f64 / 1000.0, end as f64 / 1000.0)?;
        let output_frames = walk_mp3_frames(&cut.bytes)?;
        cut.frames = output_frames.len();
        cut.duration = output_frames.iter().map(|frame| frame.duration()).sum();
        report["ringtone"] = cut_json(&cut);
        if let Some(path) = &request.output {
            let format = request
                .output_format
                .or_else(|| OutputFormat::from_path(path))
                .unwrap_or(OutputFormat::Mp3);
            if format != OutputFormat::Mp3 {
                return Err("MP3 frame copy requires an MP3 output".to_string());
            }
            fs::write(path, &cut.bytes).map_err(|error| format!("{}: {error}", path.display()))?;
            report["output"] = json!({"path":path.display().to_string(),"bytes":cut.bytes.len()});
            report["output_format"] = json!("mp3");
        }
    } else if request.output.is_some() {
        return Err("MP3 output requires a cut or ringtone window".to_string());
    }
    Ok(report)
}

fn run_container(request: &EditRequest) -> R<Value> {
    if container_reports_only(request) {
        // The measurement, the peak envelope and the region maps are the
        // reports the decoded sound answers; a request that also reshapes
        // the sound still needs the decoder this path does not have.
        let decoded = decode_container_audio(request)?;
        return container_reports(request, &decoded);
    }
    if sample_edit_requested(request) {
        return Err("sample-domain editing of MP4 audio requires a decoder".to_string());
    }
    let source = crate::media_pipeline::mp4::read_tracks(&request.input)?;
    let audio: Vec<_> = source.iter().filter(|t| &t.handler == b"soun").collect();
    if audio.is_empty() {
        return Err("the container has no audio tracks".to_string());
    }
    let total_ms = audio
        .iter()
        .map(|t| t.presented_duration_ms())
        .max()
        .unwrap_or(0);
    let (start, end) = compressed_span(request, total_ms)?;
    let mut report = json!({"input":request.input.display().to_string(),"input_format":"container", "input_duration_ms":total_ms,"audio_tracks":audio.len(),"cut_start_ms":start,"cut_end_ms":end});
    report["ringtone"] = json!({"start_ms":start,"duration_ms":end-start,"tracks":audio.len()});
    let Some(path) = &request.output else {
        return Ok(report);
    };
    let format = request
        .output_format
        .or_else(|| OutputFormat::from_path(path))
        .unwrap_or(OutputFormat::Container);
    if format != OutputFormat::Container {
        return Err("container frame copy requires M4A, M4R or MP4 output".to_string());
    }
    crate::media_pipeline::copy_mp4_audio_window(&request.input, path, start, end)?;
    let output_tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let output_audio: Vec<_> = output_tracks
        .iter()
        .filter(|t| &t.handler == b"soun")
        .collect();
    if output_audio.len() != audio.len() {
        return Err("the copy did not retain every audio track".to_string());
    }
    let actual_duration_ms = output_audio
        .iter()
        .map(|t| t.presented_duration_ms())
        .max()
        .unwrap_or(0);
    report["ringtone"]["duration_ms"] = json!(actual_duration_ms);
    report["output"] = json!({"path":path.display().to_string(),"bytes":fs::metadata(path).map_err(|e|e.to_string())?.len()});
    report["output_format"] = json!("container");
    Ok(report)
}

/// The window the ringtone was taken from, as the report carries it.
fn ringtone_json(window: &RingtoneWindow) -> Value {
    json!({
        "start_ms": window.start.as_millis() as u64,
        "duration_ms": window.duration.as_millis() as u64,
        "start_frame": window.start_frame,
        "frames": window.frames,
    })
}

/// Read a block of sound from a wave file, for pasting into a programme.
fn read_block(path: &Path) -> R<AudioBuffer> {
    let track = read_wave(path)?;
    AudioBuffer::from_f32(&track.samples, track.channels, track.sample_rate)
}

/// The value of a flag, when it is there.
fn option_value(a: &[String], flag: &str) -> R<Option<String>> {
    for (index, value) in a.iter().enumerate() {
        if value == flag {
            return match a.get(index + 1) {
                Some(next) if !next.starts_with("--") => Ok(Some(next.clone())),
                _ => Err(format!("{flag} needs a value")),
            };
        }
    }
    Ok(None)
}

/// The value of a flag, when the flag is there and the value is there.
///
/// A flag that carries no value of its own is not an error here: the value
/// may come from the settings.
fn optional_value(a: &[String], flag: &str) -> Option<String> {
    for (index, value) in a.iter().enumerate() {
        if value == flag {
            return a
                .get(index + 1)
                .filter(|next| !next.starts_with("--"))
                .cloned();
        }
    }
    None
}

/// The number a flag carries.
fn option_number(a: &[String], flag: &str) -> R<Option<f64>> {
    match option_value(a, flag)? {
        Some(text) => text
            .trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("{flag} needs a number, not {text:?}")),
        None => Ok(None),
    }
}

/// The whole number a flag carries.
fn option_integer(a: &[String], flag: &str) -> R<Option<u64>> {
    match option_value(a, flag)? {
        Some(text) => text
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("{flag} needs a whole number, not {text:?}")),
        None => Ok(None),
    }
}

fn positive_u32(value: u64, field: &str) -> R<u32> {
    let value =
        u32::try_from(value).map_err(|_| format!("{field} exceeds the supported integer range"))?;
    if value == 0 {
        return Err(format!("{field} must exceed zero"));
    }
    Ok(value)
}

fn positive_usize(value: u64, field: &str) -> R<usize> {
    let value = usize::try_from(value)
        .map_err(|_| format!("{field} exceeds the supported integer range"))?;
    if value == 0 {
        return Err(format!("{field} must exceed zero"));
    }
    Ok(value)
}

/// Whether a flag is there.
fn flag_present(a: &[String], flag: &str) -> bool {
    a.iter().any(|value| value == flag)
}

/// The span a flag carries: two millisecond marks separated by a colon.
fn option_span(a: &[String], flag: &str) -> R<Option<(u64, u64)>> {
    match option_value(a, flag)? {
        Some(text) => {
            let (start, end) = text.split_once(':').ok_or_else(|| {
                format!("{flag} needs two millisecond marks separated by a colon")
            })?;
            let start = start
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{flag} needs a whole number of milliseconds"))?;
            let end = end
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{flag} needs a whole number of milliseconds"))?;
            Ok(Some((start, end)))
        }
        None => Ok(None),
    }
}

/// The three numbers a flag carries: a segment and two millisecond marks.
fn option_selection(a: &[String], flag: &str) -> R<Option<(usize, u64, u64)>> {
    match option_value(a, flag)? {
        Some(text) => {
            let parts: Vec<&str> = text.split(':').collect();
            if parts.len() != 3 {
                return Err(format!(
                    "{flag} needs a segment and two millisecond marks separated by colons"
                ));
            }
            let segment = parts[0]
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("{flag} needs a segment number"))?;
            let start = parts[1]
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{flag} needs a whole number of milliseconds"))?;
            let end = parts[2]
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{flag} needs a whole number of milliseconds"))?;
            Ok(Some((segment, start, end)))
        }
        None => Ok(None),
    }
}

/// The flags the audio surface reads. A flag outside this list is refused
/// rather than carried past in silence.
const KNOWN_FLAGS: &[&str] = &[
    "--out",
    "--input-format",
    "--input-rate",
    "--input-channels",
    "--output-format",
    "--trim-start",
    "--trim-end",
    "--split",
    "--join",
    "--select",
    "--select-all",
    "--clear-selection",
    "--extract-selection",
    "--remove-selection",
    "--paste",
    "--insert-at",
    "--fade-in",
    "--fade-out",
    "--fade-curve",
    "--gain",
    "--remove-dc",
    "--normalize-peak",
    "--normalize-true-peak",
    "--normalize-loudness",
    "--normalize-rms",
    "--remove-silence",
    "--silence-threshold",
    "--silence-min",
    "--silence-margin",
    "--undo",
    "--redo",
    "--measure",
    "--measure-region",
    "--sound-regions",
    "--kept-regions",
    "--peaks",
    "--peak-buckets",
    "--ringtone",
    "--ringtone-start",
    "--mpeg-frames",
    "--audio-frames",
    "--audio-rate",
    "--audio-channels",
];

fn reject_unknown_flags(a: &[String]) -> R<()> {
    for value in a.iter().skip(2) {
        if value.starts_with("--") && !KNOWN_FLAGS.contains(&value.as_str()) {
            return Err(format!(
                "unknown audio-edit flag {value:?}, expected one of --out, --input-format, --input-rate, --input-channels, --output-format, --trim-start, --trim-end, --split, --join, --select, --select-all, --clear-selection, --extract-selection, --remove-selection, --paste, --insert-at, --fade-in, --fade-out, --fade-curve, --gain, --remove-dc, --normalize-peak, --normalize-true-peak, --normalize-loudness, --normalize-rms, --remove-silence, --silence-threshold, --silence-min, --silence-margin, --undo, --redo, --measure, --measure-region, --sound-regions, --kept-regions, --peaks, --peak-buckets, --ringtone, --ringtone-start, --mpeg-frames, --audio-frames, --audio-rate or --audio-channels"
            ));
        }
    }
    Ok(())
}

/// Build the request the command line describes.
pub fn request_from_cli(a: &[String]) -> R<EditRequest> {
    reject_unknown_flags(a)?;
    let input = a.get(2).ok_or("Give the file to edit")?.to_string();
    let mut request = EditRequest {
        input: PathBuf::from(&input),
        output: option_value(a, "--out")?.map(PathBuf::from),
        ..EditRequest::default()
    };
    if let Some(text) = option_value(a, "--input-format")? {
        request.input_format = InputFormat::parse(&text)?;
    }
    if let Some(rate) = option_integer(a, "--input-rate")? {
        request.input_rate = positive_u32(rate, "--input-rate")?;
    }
    if let Some(channels) = option_integer(a, "--input-channels")? {
        request.input_channels = positive_usize(channels, "--input-channels")?;
    }
    if let Some(text) = option_value(a, "--output-format")? {
        request.output_format = Some(OutputFormat::parse(&text)?);
    }
    request.trim_start_ms = option_integer(a, "--trim-start")?;
    request.trim_end_ms = option_integer(a, "--trim-end")?;
    request.split_ms = option_integer(a, "--split")?;
    request.join = flag_present(a, "--join");
    request.select = option_selection(a, "--select")?;
    request.select_all = option_integer(a, "--select-all")?
        .map(|n| {
            usize::try_from(n)
                .map_err(|_| "--select-all exceeds the supported integer range".to_string())
        })
        .transpose()?;
    request.clear_selection = flag_present(a, "--clear-selection");
    request.extract_selection = flag_present(a, "--extract-selection");
    request.remove_selection = flag_present(a, "--remove-selection");
    request.paste = option_value(a, "--paste")?.map(PathBuf::from);
    request.insert_at_ms = option_integer(a, "--insert-at")?;
    request.fade_in_ms = option_integer(a, "--fade-in")?;
    request.fade_out_ms = option_integer(a, "--fade-out")?;
    if let Some(text) = option_value(a, "--fade-curve")? {
        request.fade_curve = Some(CurveName::parse(&text)?);
    }
    request.gain_db = option_number(a, "--gain")?;
    request.remove_dc = flag_present(a, "--remove-dc");
    request.normalize_peak_dbfs = option_number(a, "--normalize-peak")?;
    request.normalize_true_peak_dbfs = option_number(a, "--normalize-true-peak")?;
    request.normalize_loudness_lufs = match optional_value(a, "--normalize-loudness") {
        Some(text) => Some(
            text.trim()
                .parse::<f64>()
                .map_err(|_| format!("--normalize-loudness needs a number, not {text:?}"))?,
        ),
        None => None,
    };
    // The flag on its own takes the loudness the settings hold.
    request.normalize_loudness =
        request.normalize_loudness_lufs.is_none() && flag_present(a, "--normalize-loudness");
    request.normalize_rms_dbfs = option_number(a, "--normalize-rms")?;
    request.remove_silence = flag_present(a, "--remove-silence");
    if let Some(text) = option_value(a, "--silence-threshold")? {
        request.silence.threshold_dbfs = text
            .trim()
            .parse::<f64>()
            .map_err(|_| "--silence-threshold needs a number of decibels full scale".to_string())?;
    }
    if let Some(text) = option_value(a, "--silence-min")? {
        request.silence.minimum_silence_ms = text
            .trim()
            .parse::<f64>()
            .map_err(|_| "--silence-min needs a number of milliseconds".to_string())?;
    }
    if let Some(text) = option_value(a, "--silence-margin")? {
        request.silence.keep_margin_ms = text
            .trim()
            .parse::<f64>()
            .map_err(|_| "--silence-margin needs a number of milliseconds".to_string())?;
    }
    request.undo = flag_present(a, "--undo");
    request.redo = flag_present(a, "--redo");
    request.measure = flag_present(a, "--measure");
    request.measure_region = option_span(a, "--measure-region")?;
    request.sound_regions = option_span(a, "--sound-regions")?;
    request.kept_regions = option_span(a, "--kept-regions")?;
    request.peaks = option_value(a, "--peaks")?.map(PathBuf::from);
    if let Some(buckets) = option_integer(a, "--peak-buckets")? {
        request.peak_buckets = positive_usize(buckets, "--peak-buckets")?;
    }
    request.ringtone_ms = option_integer(a, "--ringtone")?;
    request.ringtone_start_ms = option_integer(a, "--ringtone-start")?;
    request.mp3_frames = flag_present(a, "--mpeg-frames");
    request.aac_frames = option_value(a, "--audio-frames")?.map(PathBuf::from);
    if let Some(rate) = option_integer(a, "--audio-rate")? {
        request.aac_rate = positive_u32(rate, "--audio-rate")?;
    }
    if let Some(channels) = option_integer(a, "--audio-channels")? {
        request.aac_channels = positive_usize(channels, "--audio-channels")?;
    }
    Ok(request)
}

/// The command line of the audio editor.
pub fn cli(a: &[String]) -> R<String> {
    let request = request_from_cli(a)?;
    let report = run(&request)?;
    Ok(report.to_string())
}

/// Build the request the served tool describes.
pub fn request_from_rpc(args: &BTreeMap<String, Value>) -> R<EditRequest> {
    let mut request = EditRequest::default();
    if let Some(input) = args.get("input").and_then(Value::as_str) {
        request.input = PathBuf::from(input);
    }
    if request.input.as_os_str().is_empty() {
        return Err("the request names no file to edit".to_string());
    }
    if let Some(output) = args.get("output").and_then(Value::as_str) {
        request.output = Some(PathBuf::from(output));
    }
    if let Some(text) = args.get("input_format").and_then(Value::as_str) {
        request.input_format = InputFormat::parse(text)?;
    }
    if let Some(rate) = args.get("input_rate").and_then(Value::as_u64) {
        request.input_rate = positive_u32(rate, "input_rate")?;
    }
    if let Some(channels) = args.get("input_channels").and_then(Value::as_u64) {
        request.input_channels = positive_usize(channels, "input_channels")?;
    }
    if let Some(text) = args.get("output_format").and_then(Value::as_str) {
        request.output_format = Some(OutputFormat::parse(text)?);
    }
    request.trim_start_ms = args.get("trim_start_ms").and_then(Value::as_u64);
    request.trim_end_ms = args.get("trim_end_ms").and_then(Value::as_u64);
    request.split_ms = args.get("split_ms").and_then(Value::as_u64);
    request.join = args.get("join").and_then(Value::as_bool).unwrap_or(false);
    request.select = selection_of(args, "select")?;
    if let Some(segment) = args.get("select_all").and_then(Value::as_u64) {
        request.select_all = Some(
            usize::try_from(segment)
                .map_err(|_| "select_all exceeds the supported integer range".to_string())?,
        );
    }
    request.clear_selection = args
        .get("clear_selection")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    request.extract_selection = args
        .get("extract_selection")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    request.remove_selection = args
        .get("remove_selection")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(paste) = args.get("paste").and_then(Value::as_str) {
        request.paste = Some(PathBuf::from(paste));
    }
    request.insert_at_ms = args.get("insert_at_ms").and_then(Value::as_u64);
    request.fade_in_ms = args.get("fade_in_ms").and_then(Value::as_u64);
    request.fade_out_ms = args.get("fade_out_ms").and_then(Value::as_u64);
    if let Some(text) = args.get("fade_curve").and_then(Value::as_str) {
        request.fade_curve = Some(CurveName::parse(text)?);
    }
    request.gain_db = args.get("gain_db").and_then(Value::as_f64);
    request.remove_dc = args
        .get("remove_dc")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    request.normalize_peak_dbfs = args.get("normalize_peak_dbfs").and_then(Value::as_f64);
    request.normalize_true_peak_dbfs = args.get("normalize_true_peak_dbfs").and_then(Value::as_f64);
    request.normalize_loudness_lufs = args.get("normalize_loudness_lufs").and_then(Value::as_f64);
    request.normalize_rms_dbfs = args.get("normalize_rms_dbfs").and_then(Value::as_f64);
    request.normalize_loudness = args
        .get("normalize_loudness")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    request.remove_silence = args
        .get("remove_silence")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(value) = args.get("silence_threshold_dbfs").and_then(Value::as_f64) {
        request.silence.threshold_dbfs = value;
    }
    if let Some(value) = args.get("silence_minimum_ms").and_then(Value::as_f64) {
        request.silence.minimum_silence_ms = value;
    }
    if let Some(value) = args.get("silence_margin_ms").and_then(Value::as_f64) {
        request.silence.keep_margin_ms = value;
    }
    request.undo = args.get("undo").and_then(Value::as_bool).unwrap_or(false);
    request.redo = args.get("redo").and_then(Value::as_bool).unwrap_or(false);
    request.measure = args
        .get("measure")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    request.measure_region = span_of(args, "measure_region")?;
    request.sound_regions = span_of(args, "sound_regions")?;
    request.kept_regions = span_of(args, "kept_regions")?;
    if let Some(path) = args.get("peaks").and_then(Value::as_str) {
        request.peaks = Some(PathBuf::from(path));
    }
    if let Some(buckets) = args.get("peak_buckets").and_then(Value::as_u64) {
        request.peak_buckets = positive_usize(buckets, "peak_buckets")?;
    }
    request.ringtone_ms = args.get("ringtone_ms").and_then(Value::as_u64);
    request.ringtone_start_ms = args.get("ringtone_start_ms").and_then(Value::as_u64);
    request.mp3_frames = args
        .get("mpeg_frames")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(path) = args.get("audio_frames").and_then(Value::as_str) {
        request.aac_frames = Some(PathBuf::from(path));
    }
    if let Some(rate) = args.get("audio_rate").and_then(Value::as_u64) {
        request.aac_rate = positive_u32(rate, "audio_rate")?;
    }
    if let Some(channels) = args.get("audio_channels").and_then(Value::as_u64) {
        request.aac_channels = positive_usize(channels, "audio_channels")?;
    }
    request.container_bytes = args
        .get("container_bytes")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(request)
}

/// The span the served request carries, written as two marks separated by a
/// colon or given as a pair.
fn span_of(args: &BTreeMap<String, Value>, key: &str) -> R<Option<(u64, u64)>> {
    match args.get(key) {
        Some(Value::Array(span)) if span.len() == 2 => Ok(Some((
            span[0].as_u64().unwrap_or_default(),
            span[1].as_u64().unwrap_or_default(),
        ))),
        Some(Value::Array(_)) => Err(format!("{key} needs a start and an end in milliseconds")),
        Some(Value::String(text)) => {
            let (start, end) = text
                .split_once(':')
                .ok_or_else(|| format!("{key} needs two millisecond marks separated by a colon"))?;
            let start = start
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{key} needs a whole number of milliseconds"))?;
            let end = end
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{key} needs a whole number of milliseconds"))?;
            Ok(Some((start, end)))
        }
        Some(_) => Err(format!("{key} needs a start and an end in milliseconds")),
        None => Ok(None),
    }
}

/// The selection the served request carries.
fn selection_of(args: &BTreeMap<String, Value>, key: &str) -> R<Option<(usize, u64, u64)>> {
    match args.get(key) {
        Some(Value::Array(span)) if span.len() == 3 => Ok(Some((
            span[0].as_u64().unwrap_or_default() as usize,
            span[1].as_u64().unwrap_or_default(),
            span[2].as_u64().unwrap_or_default(),
        ))),
        Some(Value::Array(_)) => Err(format!("{key} needs a segment and two millisecond marks")),
        Some(Value::String(text)) => {
            let parts: Vec<&str> = text.split(':').collect();
            if parts.len() != 3 {
                return Err(format!(
                    "{key} needs a segment and two millisecond marks separated by colons"
                ));
            }
            let segment = parts[0]
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("{key} needs a segment number"))?;
            let start = parts[1]
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{key} needs a whole number of milliseconds"))?;
            let end = parts[2]
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{key} needs a whole number of milliseconds"))?;
            Ok(Some((segment, start, end)))
        }
        Some(_) => Err(format!("{key} needs a segment and two millisecond marks")),
        None => Ok(None),
    }
}

/// The served tool that carries out an edit.
pub fn rpc(args: &Value) -> R<Value> {
    let request = request_from_rpc(&crate::net::arguments(args))?;
    run(&request)
}

/// The served tool that measures a file.
pub fn rpc_measure(args: &Value) -> R<Value> {
    let map = crate::net::arguments(args);
    let mut request = request_from_rpc(&map)?;
    request.measure = true;
    request.output = None;
    run(&request)
}

/// The served tool that exports the peak envelope of a file.
pub fn rpc_peaks(args: &Value) -> R<Value> {
    let map = crate::net::arguments(args);
    let mut request = request_from_rpc(&map)?;
    request.output = None;
    request.peaks = Some(PathBuf::from(
        map.get("peaks")
            .and_then(Value::as_str)
            .unwrap_or("peaks.json"),
    ));
    run(&request)
}

/// The usage of the audio editor, as the help shows it.
pub const USAGE: &str = "--audio-edit <file> [--out <file>] [--input-format wave|mp3|m4a|m4r|mp4|pcm16|pcm24|pcmfloat] \
     [--input-rate <hz>] [--input-channels <n>] [--output-format wav|wave16|wave24|wave32|wavefloat|mp3|raw|raw16|raw24|rawfloat|m4a|m4r|mp4|container|containeraac] \
     [--trim-start <ms> --trim-end <ms>] [--split <ms>] [--join] [--select <segment>:<start>:<end>] \
     [--select-all <segment>] [--clear-selection] [--extract-selection] [--remove-selection] \
     [--paste <file> [--insert-at <ms>]] [--fade-in <ms>] [--fade-out <ms>] \
     [--fade-curve linear|equal-power|exponential|s-curve] [--gain <db>] [--remove-dc] \
     [--normalize-peak <dbfs>] [--normalize-true-peak <dbfs>] [--normalize-loudness [<lufs>]] \
     [--normalize-rms <dbfs>] [--remove-silence] [--silence-threshold <dbfs>] [--silence-min <ms>] \
     [--silence-margin <ms>] [--undo] [--redo] [--measure] [--measure-region <start>:<end>] \
     [--sound-regions <start>:<end>] [--kept-regions <start>:<end>] [--peaks <file>] \
     [--peak-buckets <n>] [--ringtone <ms> [--ringtone-start <ms>]] [--mpeg-frames] \
     [--audio-frames <file> --audio-rate <hz> --audio-channels <n>]. \
     The fade curve, the lengths of the fades, the loudness target, the silence threshold and \
     the shortest silence come from the settings when the command line does not name them: the \
     command line first, then the environment, then the settings file, then the window. A fade \
     that names only a curve takes both of its lengths from the settings.";
