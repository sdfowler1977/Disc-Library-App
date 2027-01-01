//! The detection engine: it reads real audio and video with the product's
//! own decoders and finds the intro, recap, preview, and end-credits spans
//! without any external tool.
//!
//! Audio side: every file is downmixed to mono and turned into a sequence of
//! short spectral fingerprints (16 log-spaced bands, L2-normalised) plus a
//! per-block level. Repeated spans across episodes are found by sliding a
//! normalised cross-correlation over candidate offsets, which is what an
//! opening theme, a recap sting, or a credits song looks like to a machine.
//!
//! Video side: frames are sampled at a configurable rate and measured for
//! mean and peak luma (black fades and dip-to-black boundaries) and for a
//! per-block sparkle metric (peak minus mean luma inside small blocks), which
//! separates calm pictures from credit text: rolling credits are nothing but
//! bright glyphs on a calm background.
//!
//! Every finding carries the measurements behind it: the confidence is a
//! weighted sum of named evidence items, and the report prints each one so a
//! human can judge the detector instead of trusting it.

use crate::intro_credits_markers::store::Marker;
use crate::intro_credits_markers::Settings;
use serde_json::{json, Value};
use std::path::Path;

type R<T> = Result<T, String>;

/// The number of spectral bands in one audio fingerprint block.
pub const FINGERPRINT_BANDS: usize = 16;

/// The rate audio is resampled to before fingerprinting, in hertz.
pub const FINGERPRINT_RATE: u32 = 8000;

/// One continuous span of time in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub start_ms: u64,
    pub end_ms: u64,
}

impl Run {
    pub fn to_json(&self) -> Value {
        json!({"start_ms": self.start_ms, "end_ms": self.end_ms})
    }
}

/// The audio measurements of one file.
#[derive(Debug, Clone)]
pub struct AudioAnalysis {
    /// The rate the fingerprints were computed at, in hertz.
    pub rate: u32,
    /// The fingerprint block length in milliseconds.
    pub block_ms: u64,
    /// One L2-normalised spectrum per block.
    pub fingerprints: Vec<Vec<f32>>,
    /// The level of each block in decibels relative to full scale.
    pub rms_db: Vec<f64>,
    /// Continuous quiet spans at or above the configured minimum.
    pub silence_runs: Vec<Run>,
    /// True when the file carried no decodable audio.
    pub absent: bool,
}

/// The measurement of one sampled video frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameStat {
    /// Presentation time of the frame in milliseconds.
    pub t_ms: u64,
    /// The mean luma of the frame.
    pub mean_luma: f64,
    /// The peak luma of the frame.
    pub max_luma: u8,
    /// The mean per-block (peak luma minus mean luma), scaled to 0..=255.
    /// Credit text sits high on this metric; calm picture and black sit low.
    pub edge_density: f64,
}

/// The video measurements of one file.
#[derive(Debug, Clone, Default)]
pub struct VideoAnalysis {
    /// How many frames were sampled.
    pub frames_sampled: usize,
    /// The per-frame measurements, in presentation order.
    pub frame_stats: Vec<FrameStat>,
    /// Continuous dark spans at or above the configured minimum.
    pub black_runs: Vec<Run>,
    /// Continuous edge-dense (credit-text-like) spans at or above the minimum.
    pub credit_runs: Vec<Run>,
    /// True when the file carried video the detector could not decode.
    pub absent: bool,
    /// The codec name behind `absent`, for the honest note.
    pub note: Option<String>,
}

/// Everything one file's analysis produced.
#[derive(Debug, Clone)]
pub struct FileAnalysis {
    /// The media path as the caller named it.
    pub path: String,
    /// The probed duration in milliseconds; zero when the container hides it.
    pub duration_ms: u64,
    /// The probed picture width.
    pub width: u32,
    /// The probed picture height.
    pub height: u32,
    /// The probed frame rate.
    pub fps: f64,
    /// The audio measurements, when audio was present.
    pub audio: Option<AudioAnalysis>,
    /// The video measurements, when video was present.
    pub video: Option<VideoAnalysis>,
    /// Honest notes about what could not be read.
    pub notes: Vec<String>,
}

impl FileAnalysis {
    pub fn to_json(&self) -> Value {
        json!({
            "source": self.path,
            "duration_ms": self.duration_ms,
            "width": self.width,
            "height": self.height,
            "fps": (self.fps * 1000.0).round() / 1000.0,
            "audio": self.audio.as_ref().map(|audio| json!({
                "rate": audio.rate,
                "block_ms": audio.block_ms,
                "blocks": audio.fingerprints.len(),
                "silence_runs": audio.silence_runs.iter().map(Run::to_json).collect::<Vec<_>>(),
            })),
            "video": self.video.as_ref().map(|video| json!({
                "frames_sampled": video.frames_sampled,
                "black_runs": video.black_runs.iter().map(Run::to_json).collect::<Vec<_>>(),
                "credit_runs": video.credit_runs.iter().map(Run::to_json).collect::<Vec<_>>(),
            })),
            "notes": self.notes,
        })
    }
}

/// One repeated audio span shared by two episodes.
#[derive(Debug, Clone)]
struct RepeatMatch {
    /// The first sequence's start block.
    a_start: usize,
    /// The second sequence's start block.
    b_start: usize,
    /// How many blocks the match covers.
    blocks: usize,
    /// The mean normalised cross-correlation, 0..=1.
    score: f64,
}

/// Reads, downmixes, and resamples one file's audio into the mono signal the
/// fingerprint works on. `None` when the file carries no audio at all.
fn read_mono_audio(path: &Path) -> R<Option<(u32, Vec<f32>)>> {
    let bytes = std::fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    let format = crate::audio_track_splitter::stream::detect_format(&bytes).ok_or_else(|| {
        format!(
            "{} carries no audio the marker detector reads",
            path.display()
        )
    })?;
    let track = crate::audio_track_splitter::stream::decode_input(format, &bytes, path)?;
    if track.samples.is_empty() {
        return Ok(None);
    }
    let channels = track.channels.max(1);
    let mono: Vec<f32> = track
        .samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    Ok(Some((track.sample_rate.max(1), mono)))
}

/// Box-filters the mono signal down to `target` hertz. A rate already at or
/// below the target passes through untouched.
fn resample(mono: &[f32], source_rate: u32, target: u32) -> (u32, Vec<f32>) {
    if source_rate <= target {
        return (source_rate, mono.to_vec());
    }
    let factor = (source_rate / target).max(1) as usize;
    let mut out = Vec::with_capacity(mono.len() / factor + 1);
    for block in mono.chunks(factor) {
        out.push(block.iter().sum::<f32>() / block.len() as f32);
    }
    (target, out)
}

/// One Goertzel magnitude at `frequency` hertz over `samples`.
fn goertzel(samples: &[f32], sample_rate: u32, frequency: f64) -> f64 {
    let coefficient = 2.0 * (2.0 * std::f64::consts::PI * frequency / sample_rate as f64).cos();
    let mut q1 = 0.0f64;
    let mut q2 = 0.0f64;
    for &sample in samples {
        let current = sample as f64 + coefficient * q1 - q2;
        q2 = q1;
        q1 = current;
    }
    let power = q1 * q1 + q2 * q2 - coefficient * q1 * q2;
    power.max(0.0).sqrt()
}

/// The log-spaced fingerprint band frequencies, in hertz.
fn band_frequencies() -> Vec<f64> {
    let low = 120.0f64;
    let high = 3800.0f64;
    (0..FINGERPRINT_BANDS)
        .map(|band| low * (high / low).powf(band as f64 / (FINGERPRINT_BANDS - 1) as f64))
        .collect()
}

/// Computes the spectral fingerprints and block levels of one mono signal.
fn fingerprint(
    mono: &[f32],
    rate: u32,
    block_ms: u64,
    frequencies: &[f64],
) -> (Vec<Vec<f32>>, Vec<f64>) {
    let block_samples = ((rate as u64) * block_ms / 1000).max(1) as usize;
    let mut fingerprints = Vec::new();
    let mut rms_db = Vec::new();
    let mut start = 0usize;
    while start + block_samples <= mono.len() {
        let block = &mono[start..start + block_samples];
        let energy: f64 = block.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        let rms = (energy / block.len() as f64).sqrt();
        rms_db.push(20.0 * (rms + 1.0e-9).log10());
        let normalise = 1.0 / (block_samples as f64).powi(2);
        let mut vector: Vec<f32> = frequencies
            .iter()
            .map(|&frequency| {
                let magnitude = goertzel(block, rate, frequency);
                (1.0 + magnitude * magnitude * normalise).ln() as f32
            })
            .collect();
        let norm = (vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() + 1.0e-12)
            .sqrt() as f32;
        for value in vector.iter_mut() {
            *value /= norm;
        }
        fingerprints.push(vector);
        start += block_samples;
    }
    (fingerprints, rms_db)
}

/// The continuous spans of one per-block boolean mask at or above `min_ms`.
fn runs_from_mask(mask: &[bool], block_ms: u64, min_ms: u64) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (index, &flag) in mask.iter().enumerate() {
        if flag {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            let span_ms = (index - begin) as u64 * block_ms;
            if span_ms >= min_ms {
                runs.push(Run {
                    start_ms: begin as u64 * block_ms,
                    end_ms: index as u64 * block_ms,
                });
            }
        }
    }
    if let Some(begin) = start {
        let span_ms = (mask.len() - begin) as u64 * block_ms;
        if span_ms >= min_ms {
            runs.push(Run {
                start_ms: begin as u64 * block_ms,
                end_ms: mask.len() as u64 * block_ms,
            });
        }
    }
    runs
}

/// The audio analysis of one file: fingerprints, levels, and silence runs.
fn analyse_audio(path: &Path, settings: &Settings) -> R<Option<AudioAnalysis>> {
    let Some((source_rate, mono)) = read_mono_audio(path)? else {
        return Ok(None);
    };
    let (rate, resampled) = resample(&mono, source_rate, FINGERPRINT_RATE);
    let frequencies = band_frequencies();
    let (fingerprints, rms_db) =
        fingerprint(&resampled, rate, settings.audio_block_ms, &frequencies);
    let silence_threshold = 10.0f64.powf(settings.silence_threshold_db / 20.0);
    let quiet: Vec<bool> = rms_db
        .iter()
        .map(|&db| 10.0f64.powf(db / 20.0) <= silence_threshold)
        .collect();
    let silence_runs = runs_from_mask(&quiet, settings.audio_block_ms, settings.silence_min_ms);
    let absent = fingerprints.is_empty();
    Ok(Some(AudioAnalysis {
        rate,
        block_ms: settings.audio_block_ms,
        fingerprints,
        rms_db,
        silence_runs,
        absent,
    }))
}

/// The luma statistics of one 8-bit luma plane. The edge metric averages,
/// over 4x4 blocks, the gap between a block's peak and mean luma: bright
/// glyphs on a calm background open that gap, calm picture and black do not.
fn frame_statistics(luma: &[u8], width: usize, height: usize) -> FrameStat {
    let pixels = (width * height).max(1);
    let mut sum = 0u64;
    let mut max = 0u8;
    for &value in luma {
        sum += u64::from(value);
        if value > max {
            max = value;
        }
    }
    let mut sparkle_sum = 0u64;
    let mut sparkle_count = 0u64;
    let mut block_row = 0usize;
    while block_row + 4 <= height {
        let mut block_column = 0usize;
        while block_column + 4 <= width {
            let mut block_sum = 0u32;
            let mut block_max = 0u8;
            for row in block_row..block_row + 4 {
                for column in block_column..block_column + 4 {
                    let value = luma[row * width + column];
                    block_sum += u32::from(value);
                    if value > block_max {
                        block_max = value;
                    }
                }
            }
            let block_mean = block_sum / 16;
            sparkle_sum += u64::from(block_max) - u64::from(block_mean);
            sparkle_count += 1;
            block_column += 4;
        }
        block_row += 4;
    }
    FrameStat {
        t_ms: 0,
        mean_luma: sum as f64 / pixels as f64,
        max_luma: max,
        edge_density: if sparkle_count == 0 {
            0.0
        } else {
            sparkle_sum as f64 / sparkle_count as f64
        },
    }
}

/// The frame stride that samples at `target_fps` from a source at `fps`.
fn sample_stride(fps: f64, target_fps: f64) -> usize {
    if fps <= 0.0 || target_fps <= 0.0 {
        return 1;
    }
    (fps / target_fps).round().clamp(1.0, u64::MAX as f64) as usize
}

/// Decodes every sampled frame of an MP4-family source and measures it.
fn analyse_mp4_video(path: &Path, settings: &Settings, fps: f64) -> R<Option<VideoAnalysis>> {
    use crate::media_pipeline::mp4;
    let tracks = mp4::read_tracks(path)?;
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Ok(None);
    };
    if video.width == 0 || video.height == 0 {
        return Ok(None);
    }
    let stride = sample_stride(fps, settings.sample_fps);
    let mut analysis = VideoAnalysis::default();
    let mut time_ms = 0u64;
    let mut pending: Vec<FrameStat> = Vec::new();
    let mut next_sample = 0usize;
    let mut emitted = 0u64;
    let cap = if settings.max_frames == 0 {
        u64::MAX
    } else {
        settings.max_frames
    };
    let sample_duration = |index: usize| -> u64 {
        video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta) as u64
            * 1000
            / video.timescale.max(1) as u64
    };
    match video.codec.as_str() {
        "avc1" | "avc3" => {
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let mut decoder = if video.avcc_record.is_empty() {
                let first = mp4::read_sample(&mut file, video, 0)?;
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&first)?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?
            };
            for index in 0..video.sizes.len() {
                if emitted >= cap {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                let (luma, luma_width, luma_height) = decoder.decode_avcc_sample_luma(&sample)?;
                time_ms += sample_duration(index);
                if index >= next_sample {
                    let mut stat = frame_statistics(&luma, luma_width, luma_height);
                    stat.t_ms = time_ms;
                    pending.push(stat);
                    next_sample += stride;
                }
                emitted += 1;
            }
        }
        "hvc1" | "hev1" => {
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let mut decoder =
                crate::media_pipeline::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?;
            for index in 0..video.sizes.len() {
                if emitted >= cap {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                for frame in decoder.push_sample(&sample)? {
                    if pending.len() >= next_sample {
                        let mut stat = frame_statistics(&frame.y, frame.width, frame.height);
                        stat.t_ms = time_ms;
                        pending.push(stat);
                        next_sample += stride;
                    }
                    emitted += 1;
                    if emitted >= cap {
                        break;
                    }
                }
                time_ms += sample_duration(index);
            }
        }
        other => {
            analysis.absent = true;
            analysis.note = Some(other.to_owned());
            return Ok(Some(analysis));
        }
    }
    analysis.frame_stats = pending;
    analysis.frames_sampled = analysis.frame_stats.len();
    finish_video_analysis(&mut analysis, settings);
    Ok(Some(analysis))
}

/// One EBML variable-size integer: its value and the offset just past it. An
/// ID keeps every bit of the first byte; a size drops the marker bit.
fn ebml_vint(data: &[u8], at: usize, id: bool) -> R<(u64, usize)> {
    let first = *data.get(at).ok_or("Truncated Matroska element")?;
    let width = first.leading_zeros() as usize + 1;
    if width > 8 || at + width > data.len() {
        return Err("Invalid Matroska variable integer".into());
    }
    let mut value = if id { u64::from(first) } else { u64::from(first) & (0xff >> width) };
    for &byte in &data[at + 1..at + width] {
        value = (value << 8) | u64::from(byte);
    }
    Ok((value, at + width))
}

/// One EBML element size: `None` marks the unknown-size sentinel.
fn ebml_vint_size(data: &[u8], at: usize) -> R<(Option<u64>, usize)> {
    let first = *data.get(at).ok_or("Truncated Matroska element")?;
    let width = first.leading_zeros() as usize + 1;
    if width > 8 || at + width > data.len() {
        return Err("Invalid Matroska variable integer".into());
    }
    let mask = 0xffu64 >> width;
    let mut value = u64::from(first) & mask;
    let mut unknown = value == mask;
    for &byte in &data[at + 1..at + width] {
        unknown &= byte == 0xff;
        value = (value << 8) | u64::from(byte);
    }
    Ok((if unknown { None } else { Some(value) }, at + width))
}

/// A big-endian EBML unsigned integer payload.
fn ebml_uint(data: &[u8]) -> R<u64> {
    if data.len() > 8 {
        return Err("Matroska integer too large".into());
    }
    Ok(data.iter().fold(0u64, |value, byte| (value << 8) | u64::from(*byte)))
}

/// Reads the element at `at`: its ID, its body span, and whether its size was
/// the unknown-size sentinel. An unknown size ends the scan at `end`.
fn ebml_element(data: &[u8], at: usize, end: usize) -> R<(u64, usize, usize, bool)> {
    let (id, body) = ebml_vint(data, at, true)?;
    let (size, start) = ebml_vint_size(data, body)?;
    let (finish, unknown) = match size {
        Some(size) => {
            let size = usize::try_from(size).map_err(|_| "Matroska element too large")?;
            (
                start
                    .checked_add(size)
                    .filter(|&finish| finish <= end)
                    .ok_or("Matroska element exceeds parent")?,
                false,
            )
        }
        None => (end, true),
    };
    Ok((id, start, finish, unknown))
}

/// Visits every child element of `data[start..end]`, skipping EBML padding.
fn ebml_visit(
    data: &[u8],
    start: usize,
    end: usize,
    mut visit: impl FnMut(u64, usize, usize) -> R<()>,
) -> R<()> {
    let mut at = start;
    while at < end {
        if data[at] == 0 {
            while at < end && data[at] == 0 {
                at += 1;
            }
            if at >= end {
                break;
            }
        }
        let (id, body, finish, _) = ebml_element(data, at, end)?;
        visit(id, body, finish)?;
        at = finish;
    }
    Ok(())
}

/// The element IDs that terminate an unknown-size cluster.
fn cluster_sibling(id: u64) -> bool {
    matches!(
        id,
        0x1853_8067
            | 0x1F43_B675
            | 0x1654_AE6B
            | 0x1549_A966
            | 0x114D_9B74
            | 0x1C53_BB6B
            | 0x1A45_DFA3
            | 0x1941_A469
            | 0x1043_A770
            | 0x1254_C367
    )
}

/// An unknown-size cluster ends at the next sibling element, never at a byte
/// pattern inside the compressed payload.
fn cluster_extent(data: &[u8], start: usize, end: usize) -> usize {
    let mut at = start;
    while at < end {
        let Ok((id, _, finish, _)) = ebml_element(data, at, end) else {
            break;
        };
        if cluster_sibling(id) {
            return at;
        }
        at = finish;
    }
    end
}

/// One block's track, relative timecode, and the payload span of each lace.
fn block_layout(data: &[u8], start: usize, end: usize) -> R<(u64, i16, Vec<(usize, usize)>)> {
    let (track, mut at) = ebml_vint(data, start, false)?;
    if track == 0 {
        return Err("Invalid Matroska block track".into());
    }
    if at + 3 > end {
        return Err("Truncated Matroska block".into());
    }
    let relative = i16::from_be_bytes([data[at], data[at + 1]]);
    let flags = data[at + 2];
    at += 3;
    let mode = flags & 6;
    let count = if mode == 0 {
        1
    } else {
        if at >= end {
            return Err("Truncated Matroska lace count".into());
        }
        let laces = data[at];
        at += 1;
        if laces == 0 {
            return Err("Invalid single-frame Matroska lace".into());
        }
        usize::from(laces) + 1
    };
    let mut lengths = Vec::with_capacity(count);
    match mode {
        2 => {
            for _ in 1..count {
                let mut len = 0usize;
                loop {
                    if at >= end {
                        return Err("Truncated Xiph lace size".into());
                    }
                    let byte = data[at];
                    at += 1;
                    len += usize::from(byte);
                    if len > end - at {
                        return Err("Xiph lace exceeds block".into());
                    }
                    if byte != 255 {
                        break;
                    }
                }
                lengths.push(len);
            }
        }
        4 => {
            let even = (end - at) / count;
            lengths.extend(std::iter::repeat_n(even, count - 1));
        }
        6 => {
            let (first, next) = ebml_vint(data, at, false)?;
            at = next;
            lengths.push(usize::try_from(first).map_err(|_| "Invalid first EBML lace size")?);
            while lengths.len() < count - 1 {
                let (encoded, next) = ebml_vint(data, at, false)?;
                let vint_width = next - at;
                at = next;
                let delta = i128::from(encoded) - ((1i128 << (vint_width * 7 - 1)) - 1);
                let previous = *lengths.last().ok_or("Invalid EBML lace size")? as i128;
                lengths.push(usize::try_from(previous + delta).map_err(|_| "Invalid EBML lace size")?);
            }
        }
        _ => {}
    }
    let taken: usize = lengths.iter().sum();
    if taken > end - at {
        return Err("Matroska lace exceeds block".into());
    }
    lengths.push(end - at - taken);
    let cursor = at;
    let spans = lengths
        .iter()
        .map(|&len| {
            if len == 0 {
                Err("Empty Matroska packet".to_string())
            } else {
                Ok((cursor, cursor + len))
            }
        })
        .collect::<R<Vec<(usize, usize)>>>();
    Ok((track, relative, spans?))
}

/// The video track of one Matroska source plus every access unit in decode
/// order, with presentation times relative to the first displayed picture.
struct MkvVideoPackets {
    codec: String,
    config: Vec<u8>,
    width: usize,
    height: usize,
    /// Access units in container/decode order.
    packets: Vec<Vec<u8>>,
    /// Presentation time of each packet in decode order, in nanoseconds.
    pts_ns: Vec<i64>,
}

/// Reads one TrackEntry and keeps it when it is the video track.
fn mkv_video_track(
    data: &[u8],
    start: usize,
    end: usize,
) -> R<Option<(u64, String, Vec<u8>, usize, usize)>> {
    let mut number = 0u64;
    let mut kind = 0u64;
    let mut codec = String::new();
    let mut private = Vec::new();
    let mut width = 0usize;
    let mut height = 0usize;
    ebml_visit(data, start, end, |id, body, finish| {
        let value = &data[body..finish];
        match id {
            0xD7 => number = ebml_uint(value)?,
            0x83 => kind = ebml_uint(value)?,
            0x86 => {
                codec = std::str::from_utf8(value)
                    .map_err(|_| "Invalid Matroska codec name")?
                    .trim_end_matches('\0')
                    .to_owned();
            }
            0x63A2 => private = value.to_vec(),
            0xE0 => {
                ebml_visit(data, body, finish, |vid, vbody, vfinish| {
                    match vid {
                        0xB0 => width = ebml_uint(&data[vbody..vfinish])? as usize,
                        0xBA => height = ebml_uint(&data[vbody..vfinish])? as usize,
                        _ => {}
                    }
                    Ok(())
                })?;
            }
            _ => {}
        }
        Ok(())
    })?;
    if kind != 1 {
        return Ok(None);
    }
    Ok(Some((number, codec, private, width, height)))
}

/// Demuxes the video track of one Matroska source without any external tool.
fn matroska_video_packets(path: &Path) -> R<MkvVideoPackets> {
    let data = std::fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    let file_len = data.len();
    let mut scale = 1_000_000u64;
    let mut video: Option<(u64, String, Vec<u8>, usize, usize)> = None;
    let mut found: Vec<(i128, Vec<u8>)> = Vec::new();

    let mut segment: Option<(usize, usize)> = None;
    let mut at = 0;
    while at < file_len {
        if data[at] == 0 {
            while at < file_len && data[at] == 0 {
                at += 1;
            }
            if at >= file_len {
                break;
            }
        }
        let (id, body, finish, unknown) = ebml_element(&data, at, file_len)?;
        at = finish;
        if id == 0x1853_8067 {
            segment = Some((body, if unknown { file_len } else { finish }));
            break;
        }
    }
    let (seg_start, seg_end) = segment.ok_or("Matroska has no Segment")?;

    let mut pos = seg_start;
    while pos < seg_end {
        if data[pos] == 0 {
            while pos < seg_end && data[pos] == 0 {
                pos += 1;
            }
            if pos >= seg_end {
                break;
            }
        }
        let (id, body, finish, unknown) = ebml_element(&data, pos, seg_end)?;
        let finish = if unknown {
            match id {
                0x1F43_B675 => cluster_extent(&data, body, finish),
                _ => return Err("Matroska non-streaming element has unknown size".into()),
            }
        } else {
            finish
        };
        match id {
            0x1549_A966 => {
                ebml_visit(&data, body, finish, |kid, kbody, kfinish| {
                    if kid == 0x2AD7_B1 {
                        scale = ebml_uint(&data[kbody..kfinish])?;
                    }
                    Ok(())
                })?;
            }
            0x1654_AE6B => {
                ebml_visit(&data, body, finish, |tid, tbody, tfinish| {
                    if tid == 0xAE {
                        if let Some(track) = mkv_video_track(&data, tbody, tfinish)? {
                            if video.is_some() {
                                return Err("Invalid or duplicate Matroska track number".into());
                            }
                            video = Some(track);
                        }
                    }
                    Ok(())
                })?;
            }
            0x1F43_B675 => {
                let video_number = video.as_ref().map(|video| video.0);
                let mut base = 0i128;
                let mut at = body;
                while at < finish {
                    if data[at] == 0 {
                        while at < finish && data[at] == 0 {
                            at += 1;
                        }
                        if at >= finish {
                            break;
                        }
                    }
                    let (cid, cbody, cfinish, _) = ebml_element(&data, at, finish)?;
                    at = cfinish;
                    match cid {
                        0xE7 => base = i128::from(ebml_uint(&data[cbody..cfinish])?),
                        0xA3 | 0xA0 => {
                            let block = if cid == 0xA3 {
                                Some((cbody, cfinish))
                            } else {
                                let mut block = None;
                                ebml_visit(&data, cbody, cfinish, |bid, bbody, bfinish| {
                                    if bid == 0xA1 && block.is_none() {
                                        block = Some((bbody, bfinish));
                                    }
                                    Ok(())
                                })?;
                                block
                            };
                            let Some((bstart, bend)) = block else {
                                continue;
                            };
                            let (track, relative, spans) = block_layout(&data, bstart, bend)?;
                            if video_number.is_some_and(|number| number == track) {
                                let start =
                                    (base + i128::from(relative)) * i128::from(scale.max(1));
                                for (start_byte, end_byte) in spans {
                                    found.push((start, data[start_byte..end_byte].to_vec()));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        pos = finish;
    }

    let (_number, codec, config, width, height) =
        video.ok_or("Matroska has no video track")?;
    if !matches!(
        codec.as_str(),
        "V_MPEG4/ISO/AVC" | "V_MPEGH/ISO/HEVC" | "V_VP8"
    ) {
        return Err(format!("Unsupported Matroska video codec {codec}"));
    }
    if found.is_empty() {
        return Err("Matroska contains no video frames".into());
    }
    if scale == 0 {
        return Err("Invalid Matroska timestamp scale".into());
    }
    let first = found.iter().map(|&(start, _)| start).min().unwrap_or(0);
    let pts_ns = found
        .iter()
        .map(|&(start, _)| {
            i64::try_from((start - first).checked_mul(i128::from(scale)).ok_or(
                "Matroska timestamp overflow",
            )?)
            .map_err(|_| "Matroska timestamp overflow".to_string())
        })
        .collect::<R<Vec<i64>>>()?;
    Ok(MkvVideoPackets {
        codec,
        config,
        width,
        height,
        packets: found.into_iter().map(|(_, packet)| packet).collect(),
        pts_ns,
    })
}

/// Decodes every sampled frame of a Matroska source and measures it.
fn analyse_mkv_video(path: &Path, settings: &Settings, fps: f64) -> R<Option<VideoAnalysis>> {
    let packets = matroska_video_packets(path)?;
    if packets.width == 0 || packets.height == 0 {
        return Ok(None);
    }
    let stride = sample_stride(fps, settings.sample_fps);
    let mut analysis = VideoAnalysis::default();
    let mut pending: Vec<FrameStat> = Vec::new();
    let mut next_sample = 0usize;
    let mut emitted = 0u64;
    let cap = if settings.max_frames == 0 {
        u64::MAX
    } else {
        settings.max_frames
    };
    let packet_time = |index: usize| -> u64 {
        packets
            .pts_ns
            .get(index)
            .map(|&ns| (ns.max(0) as u64) / 1_000_000)
            .unwrap_or(0)
    };
    match packets.codec.as_str() {
        "V_MPEG4/ISO/AVC" => {
            let mut decoder = if packets.config.is_empty() {
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&packets.packets[0])?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&packets.config)?
            };
            for index in 0..packets.packets.len() {
                if emitted >= cap {
                    break;
                }
                let (luma, luma_width, luma_height) =
                    decoder.decode_avcc_sample_luma(&packets.packets[index])?;
                let t_ms = packet_time(index);
                if pending.len() >= next_sample {
                    let mut stat = frame_statistics(&luma, luma_width, luma_height);
                    stat.t_ms = t_ms;
                    pending.push(stat);
                    next_sample += stride;
                }
                emitted += 1;
            }
        }
        "V_MPEGH/ISO/HEVC" => {
            let mut decoder =
                crate::media_pipeline::hevc::dec::HvccStreamDecoder::from_hvcc(&packets.config)?;
            for index in 0..packets.packets.len() {
                if emitted >= cap {
                    break;
                }
                for frame in decoder.push_sample(&packets.packets[index])? {
                    if pending.len() >= next_sample {
                        let mut stat = frame_statistics(&frame.y, frame.width, frame.height);
                        stat.t_ms = packet_time(index);
                        pending.push(stat);
                        next_sample += stride;
                    }
                    emitted += 1;
                    if emitted >= cap {
                        break;
                    }
                }
            }
        }
        "V_VP8" => {
            for index in 0..packets.packets.len() {
                if emitted >= cap {
                    break;
                }
                let (luma_width, luma_height, luma, _u, _v) =
                    crate::media_pipeline::vp8::decode_vp8_keyframe(&packets.packets[index])?;
                let t_ms = packet_time(index);
                if pending.len() >= next_sample {
                    let mut stat = frame_statistics(&luma, luma_width, luma_height);
                    stat.t_ms = t_ms;
                    pending.push(stat);
                    next_sample += stride;
                }
                emitted += 1;
            }
        }
        other => {
            analysis.absent = true;
            analysis.note = Some(other.to_owned());
            return Ok(Some(analysis));
        }
    }
    analysis.frame_stats = pending;
    analysis.frames_sampled = analysis.frame_stats.len();
    finish_video_analysis(&mut analysis, settings);
    Ok(Some(analysis))
}

/// Turns the sampled frame measurements into black runs and credit runs.
fn finish_video_analysis(analysis: &mut VideoAnalysis, settings: &Settings) {
    let black: Vec<bool> = analysis
        .frame_stats
        .iter()
        .map(|stat| {
            stat.mean_luma <= settings.black_threshold as f64
                && stat.max_luma as u64
                    <= settings.black_threshold as u64 + settings.black_spread as u64
        })
        .collect();
    let mut black_runs = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for (index, &flag) in black.iter().enumerate() {
        if flag {
            run.get_or_insert((index, index)).1 = index;
        } else if let Some((begin, end)) = run.take() {
            push_run(&mut black_runs, analysis, begin, end, settings.black_min_ms);
        }
    }
    if let Some((begin, end)) = run {
        push_run(&mut black_runs, analysis, begin, end, settings.black_min_ms);
    }
    let credits: Vec<bool> = analysis
        .frame_stats
        .iter()
        .map(|stat| stat.edge_density >= settings.credits_edge_density)
        .collect();
    let mut credit_runs = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for (index, &flag) in credits.iter().enumerate() {
        if flag {
            run.get_or_insert((index, index)).1 = index;
        } else if let Some((begin, end)) = run.take() {
            push_run(&mut credit_runs, analysis, begin, end, settings.credits_min_ms);
        }
    }
    if let Some((begin, end)) = run {
        push_run(&mut credit_runs, analysis, begin, end, settings.credits_min_ms);
    }
    analysis.black_runs = black_runs;
    analysis.credit_runs = credit_runs;
}

/// Appends one run when it lasts at least `min_ms` of sampled-frame time.
fn push_run(runs: &mut Vec<Run>, analysis: &VideoAnalysis, begin: usize, end: usize, min_ms: u64) {
    let Some(first) = analysis.frame_stats.get(begin) else {
        return;
    };
    let start_ms = first.t_ms;
    let end_ms = analysis
        .frame_stats
        .get(end)
        .map(|stat| stat.t_ms)
        .unwrap_or(start_ms);
    if end_ms.saturating_sub(start_ms) >= min_ms {
        runs.push(Run {
            start_ms,
            end_ms: end_ms.max(start_ms.saturating_add(1)),
        });
    }
}

/// Probes and analyses one media file end to end.
pub fn analyse_file(path: &Path, settings: &Settings) -> R<FileAnalysis> {
    let profile = crate::media_pipeline::profile::profile(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let duration_ms = profile
        .duration
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .map(|seconds| (seconds * 1000.0).round() as u64)
        .unwrap_or(0);
    let fps = profile
        .frame_rate
        .filter(|(_, denominator)| *denominator != 0)
        .map(|(numerator, denominator)| numerator as f64 / denominator as f64)
        .unwrap_or(0.0);
    let mut notes = Vec::new();
    let audio = match analyse_audio(path, settings) {
        Ok(audio) => audio,
        Err(error) => {
            notes.push(format!("audio: {error}"));
            None
        }
    };
    let kind = crate::media_pipeline::source::detect(path)?;
    let video = match kind {
        crate::media_pipeline::source::SourceKind::Mp4 => analyse_mp4_video(path, settings, fps)?,
        crate::media_pipeline::source::SourceKind::Matroska => {
            analyse_mkv_video(path, settings, fps)?
        }
        _ => {
            notes.push(format!(
                "video: the {} container is not decoded by the marker detector",
                path.display()
            ));
            None
        }
    };
    if let Some(video) = video.as_ref().filter(|video| video.absent) {
        notes.push(format!(
            "video: codec {} is not decodable by the marker detector",
            video.note.as_deref().unwrap_or("unknown")
        ));
    }
    Ok(FileAnalysis {
        path: path.to_string_lossy().into_owned(),
        duration_ms,
        width: profile.width,
        height: profile.height,
        fps,
        audio,
        video,
        notes,
    })
}

/// The mean normalised cross-correlation of two fingerprint windows.
fn window_score(
    a: &[Vec<f32>],
    a_start: usize,
    b: &[Vec<f32>],
    b_start: usize,
    blocks: usize,
) -> f64 {
    let mut total = 0.0f64;
    for offset in 0..blocks {
        let (Some(left), Some(right)) = (a.get(a_start + offset), b.get(b_start + offset)) else {
            return 0.0;
        };
        total += left
            .iter()
            .zip(right.iter())
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum::<f64>();
    }
    total / blocks as f64
}

/// Finds the best repeated span between two fingerprint sequences inside the
/// given block ranges, sliding in `step`-block increments.
fn best_repeat(
    a: &[Vec<f32>],
    a_range: std::ops::Range<usize>,
    b: &[Vec<f32>],
    b_range: std::ops::Range<usize>,
    min_blocks: usize,
    step: usize,
) -> Option<RepeatMatch> {
    let step = step.max(1);
    let mut best: Option<RepeatMatch> = None;
    let mut a_start = a_range.start;
    while a_start + min_blocks <= a_range.end.min(a.len()) {
        let mut b_start = b_range.start;
        while b_start + min_blocks <= b_range.end.min(b.len()) {
            let score = window_score(a, a_start, b, b_start, min_blocks);
            if best.as_ref().is_none_or(|found| score > found.score) {
                best = Some(RepeatMatch {
                    a_start,
                    b_start,
                    blocks: min_blocks,
                    score,
                });
            }
            b_start += step;
        }
        a_start += step;
    }
    best
}

/// One episode's contribution to the batch decision.
#[derive(Clone)]
struct EpisodeSignals {
    /// The head fingerprint range searched for a shared opening theme.
    head: std::ops::Range<usize>,
    /// The tail fingerprint range searched for a shared credits span.
    tail: std::ops::Range<usize>,
    /// The body range outside head and tail, searched for recaps and previews.
    body: std::ops::Range<usize>,
}

/// Computes the searchable block ranges of one episode.
fn episode_signals(audio: &AudioAnalysis, settings: &Settings, duration_ms: u64) -> EpisodeSignals {
    let blocks = audio.fingerprints.len();
    let search_blocks =
        ((settings.repeat_search_seconds * 1000 / settings.audio_block_ms) as usize).min(blocks);
    let tail_blocks = ((settings.credits_tail_share
        * duration_ms as f64
        / settings.audio_block_ms as f64)
        .round() as usize)
        .min(blocks);
    let head = 0..search_blocks.max(1);
    let tail = if tail_blocks > 0 && blocks > tail_blocks {
        (blocks - tail_blocks)..blocks
    } else if blocks > 0 {
        0..blocks
    } else {
        0..1
    };
    let body_start = head.end.min(blocks.saturating_sub(1));
    let body_end = tail.start.max(body_start + 1);
    EpisodeSignals {
        head,
        tail,
        body: body_start..body_end,
    }
}

/// The batch decision: which episodes share an opening, which share a closing,
/// and which episode recaps or previews another.
pub struct BatchResult {
    /// Per-episode intro and recap markers produced by cross-episode matching.
    pub head_markers: Vec<Vec<Marker>>,
    /// Per-episode end-credits markers produced by cross-episode matching.
    pub credits: Vec<Vec<Marker>>,
    /// The human-readable batch summary for the report.
    pub summary: Value,
}

/// Matches repeated audio spans across a batch of episodes.
pub fn match_batch(analyses: &[FileAnalysis], settings: &Settings) -> BatchResult {
    let count = analyses.len();
    let mut head_markers = vec![Vec::new(); count];
    let mut credits = vec![Vec::new(); count];
    let signals: Vec<Option<EpisodeSignals>> = analyses
        .iter()
        .map(|analysis| {
            analysis
                .audio
                .as_ref()
                .map(|audio| episode_signals(audio, settings, analysis.duration_ms))
        })
        .collect();
    let min_blocks = ((settings.match_min_ms / settings.audio_block_ms).max(1)) as usize;
    let step = ((settings.match_step_ms / settings.audio_block_ms).max(1)) as usize;

    // Opening theme: every pair of episodes is compared inside its head range.
    let mut partners: Vec<Vec<(usize, f64)>> = vec![Vec::new(); count];
    for i in 0..count {
        for j in (i + 1)..count {
            let (Some(a), Some(b)) = (
                analyses[i].audio.as_ref(),
                analyses[j].audio.as_ref(),
            ) else {
                continue;
            };
            let (Some(si), Some(sj)) = (signals[i].clone(), signals[j].clone()) else {
                continue;
            };
            let Some(found) = best_repeat(
                &a.fingerprints,
                si.head.clone(),
                &b.fingerprints,
                sj.head.clone(),
                min_blocks,
                step,
            )
            .filter(|found| found.score >= settings.match_threshold) else {
                continue;
            };
            partners[i].push((j, found.score));
            partners[j].push((i, found.score));
        }
    }
    let needed_partners = ((count + 1) / 2).max(1);
    let mut group_size = 0usize;
    for (index, analysis) in analyses.iter().enumerate() {
        let Some(audio) = analysis.audio.as_ref() else {
            continue;
        };
        let Some(own) = signals[index].clone() else {
            continue;
        };
        let strong: Vec<(usize, f64)> = partners[index]
            .iter()
            .copied()
            .filter(|(_, score)| *score >= settings.match_threshold)
            .collect();
        if strong.len() < needed_partners.max(1) {
            continue;
        }
        group_size += 1;
        let (best_partner, best_score) = *strong
            .iter()
            .max_by(|left, right| {
                left.1
                    .partial_cmp(&right.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(&(0, 0.0));
        let Some(best_audio) = analyses[best_partner].audio.as_ref() else {
            continue;
        };
        let Some(best_signals) = signals[best_partner].clone() else {
            continue;
        };
        let Some(found) = best_repeat(
            &audio.fingerprints,
            own.head.clone(),
            &best_audio.fingerprints,
            best_signals.head.clone(),
            min_blocks,
            step,
        )
        .filter(|found| found.score >= settings.match_threshold) else {
            continue;
        };
        let start_ms = found.a_start as u64 * audio.block_ms;
        let end_ms = start_ms + found.blocks as u64 * audio.block_ms;
        let consensus = strong.len() as f64 / (count.max(2) - 1) as f64;
        let confidence = (found.score * (0.7 + 0.3 * consensus)).clamp(0.0, 0.98);
        let mut evidence = vec![format!("audio_repeat:{}:{best_score:.3}", best_partner)];
        if strong.len() > 1 {
            evidence.push(format!("intro_group:{}/{}", strong.len() + 1, count));
        }
        head_markers[index].push(Marker {
            kind: "intro".to_owned(),
            start_ms,
            end_ms,
            confidence,
            source: "detected".to_owned(),
            evidence,
            note: String::new(),
        });
    }

    // Credits: the tail ranges are compared the same way, and each episode's
    // own head is compared against its own tail for the shared theme song.
    for (index, analysis) in analyses.iter().enumerate() {
        let Some(audio) = analysis.audio.as_ref() else {
            continue;
        };
        let Some(own) = signals[index].clone() else {
            continue;
        };
        let mut evidence: Vec<String> = Vec::new();
        let mut score = 0.0f64;
        let mut start_ms = u64::MAX;
        for &(partner, _) in partners[index]
            .iter()
            .filter(|(_, value)| *value >= settings.match_threshold)
        {
            let (Some(partner_audio), Some(partner_signals)) = (
                analyses[partner].audio.as_ref(),
                signals[partner].clone(),
            ) else {
                continue;
            };
            let Some(found) = best_repeat(
                &audio.fingerprints,
                own.tail.clone(),
                &partner_audio.fingerprints,
                partner_signals.tail.clone(),
                min_blocks,
                step,
            )
            .filter(|found| found.score >= settings.match_threshold) else {
                continue;
            };
            evidence.push(format!("credits_repeat:{partner}:{:.3}", found.score));
            if found.score > score {
                score = found.score;
                start_ms = found.a_start as u64 * audio.block_ms;
            }
        }
        if let Some(head) = best_repeat(
            &audio.fingerprints,
            own.head.clone(),
            &audio.fingerprints,
            own.tail.clone(),
            min_blocks,
            step,
        )
        .filter(|found| found.score >= settings.match_threshold)
        {
            evidence.push(format!("theme_self_match:{:.3}", head.score));
            if head.score > score {
                score = head.score;
                start_ms = head.b_start as u64 * audio.block_ms;
            }
        }
        if evidence.is_empty() {
            continue;
        }
        let end_ms = analysis
            .duration_ms
            .max(start_ms + min_blocks as u64 * audio.block_ms);
        let confidence = (0.45 + 0.35 * score + 0.1 * f64::from(evidence.len() > 1))
            .clamp(0.0, 0.95);
        credits[index].push(Marker {
            kind: "end_credits".to_owned(),
            start_ms: start_ms.min(end_ms.saturating_sub(1)),
            end_ms,
            confidence,
            source: "detected".to_owned(),
            evidence,
            note: String::new(),
        });
    }

    // Recap and preview: consecutive episodes in file-name order.
    let mut recap_preview: Vec<Value> = Vec::new();
    if count >= 2 {
        for pair in 0..(count - 1) {
            let next = pair + 1;
            let (Some(a), Some(b)) = (
                analyses[pair].audio.as_ref(),
                analyses[next].audio.as_ref(),
            ) else {
                continue;
            };
            let (Some(sa), Some(sb)) = (signals[pair].clone(), signals[next].clone()) else {
                continue;
            };
            // A recap in the later episode reuses the earlier episode's body.
            if let Some(found) = best_repeat(
                &a.fingerprints,
                sa.body.clone(),
                &b.fingerprints,
                sb.head.clone(),
                min_blocks,
                step,
            )
            .filter(|found| found.score >= settings.match_threshold)
            {
                let start_ms = found.b_start as u64 * b.block_ms;
                let end_ms = start_ms + found.blocks as u64 * b.block_ms;
                let confidence = (found.score * 0.85).clamp(0.0, 0.9);
                head_markers[next].push(Marker {
                    kind: "recap".to_owned(),
                    start_ms,
                    end_ms,
                    confidence,
                    source: "detected".to_owned(),
                    evidence: vec![format!(
                        "audio_recap_of_episode_{}:{:.3}",
                        pair, found.score
                    )],
                    note: String::new(),
                });
                recap_preview.push(json!({
                    "episode": next,
                    "kind": "recap",
                    "matches_episode": pair,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "score": (found.score * 1000.0).round() / 1000.0,
                }));
            }
            // A preview in the earlier episode shows the later episode's body.
            if let Some(found) = best_repeat(
                &b.fingerprints,
                sb.body.clone(),
                &a.fingerprints,
                sa.tail.clone(),
                min_blocks,
                step,
            )
            .filter(|found| found.score >= settings.match_threshold)
            {
                let start_ms = found.a_start as u64 * a.block_ms;
                let end_ms = start_ms + found.blocks as u64 * a.block_ms;
                let confidence = (found.score * 0.8).clamp(0.0, 0.9);
                head_markers[pair].push(Marker {
                    kind: "preview".to_owned(),
                    start_ms,
                    end_ms,
                    confidence,
                    source: "detected".to_owned(),
                    evidence: vec![format!(
                        "audio_preview_of_episode_{}:{:.3}",
                        next, found.score
                    )],
                    note: String::new(),
                });
                recap_preview.push(json!({
                    "episode": pair,
                    "kind": "preview",
                    "matches_episode": next,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "score": (found.score * 1000.0).round() / 1000.0,
                }));
            }
        }
    }

    let summary = json!({
        "episodes": count,
        "intro_group_size": group_size,
        "recap_preview_matches": recap_preview.len(),
        "matches": recap_preview,
    });
    BatchResult {
        head_markers,
        credits,
        summary,
    }
}

/// The single-file fallback markers: an opening bounded by the first quiet
/// span, and an ending backed by credit-like visuals.
pub fn single_file_markers(analysis: &FileAnalysis, settings: &Settings) -> Vec<Marker> {
    let mut markers = Vec::new();
    let duration = analysis.duration_ms;
    let search_ms = settings.repeat_search_seconds * 1000;

    // Opening: the first silence boundary inside the search window.
    if let Some(audio) = analysis.audio.as_ref().filter(|audio| !audio.absent) {
        let boundary = audio
            .silence_runs
            .iter()
            .find(|run| run.start_ms >= settings.intro_min_ms && run.start_ms <= search_ms)
            .map(|run| run.start_ms);
        if let Some(boundary_ms) = boundary {
            let mut evidence = vec![format!("silence_boundary:{boundary_ms}")];
            let mut confidence = 0.55f64;
            if let Some(video) = analysis.video.as_ref() {
                if video
                    .black_runs
                    .iter()
                    .any(|run| run.start_ms <= boundary_ms && boundary_ms <= run.end_ms + 1000)
                {
                    evidence.push("dark_boundary".to_owned());
                    confidence += 0.1;
                }
            }
            if let Some(theme) = theme_match(analysis, settings) {
                if theme >= settings.match_threshold {
                    evidence.push(format!("theme_self_match:{theme:.3}"));
                    confidence += 0.2;
                }
            }
            markers.push(Marker {
                kind: "intro".to_owned(),
                start_ms: 0,
                end_ms: boundary_ms.max(1),
                confidence: confidence.clamp(0.0, 0.95),
                source: "detected".to_owned(),
                evidence,
                note: String::new(),
            });
        }
    }

    // Ending: the latest credit-like visual run that reaches the file's end.
    if let Some(video) = analysis.video.as_ref().filter(|video| !video.absent) {
        let run = video
            .credit_runs
            .iter()
            .filter(|run| run.end_ms + settings.credits_min_ms >= duration)
            .max_by_key(|run| run.end_ms);
        if let Some(run) = run {
            let mut evidence = vec![format!("credit_visual_run:{}-{}", run.start_ms, run.end_ms)];
            let mut confidence = 0.7f64;
            if let Some(theme) = theme_match(analysis, settings) {
                if theme >= settings.match_threshold {
                    evidence.push(format!("theme_self_match:{theme:.3}"));
                    confidence += 0.15;
                }
            }
            let preceded_by_quiet = analysis
                .audio
                .as_ref()
                .map(|audio| {
                    audio.silence_runs.iter().any(|quiet| {
                        quiet.end_ms <= run.start_ms && run.start_ms - quiet.end_ms <= 5000
                    }) || audio
                        .silence_runs
                        .iter()
                        .any(|quiet| quiet.start_ms + settings.silence_min_ms >= run.end_ms)
                })
                .unwrap_or(false);
            if preceded_by_quiet {
                evidence.push("quiet_boundary".to_owned());
                confidence += 0.1;
            }
            markers.push(Marker {
                kind: "end_credits".to_owned(),
                start_ms: run.start_ms,
                end_ms: duration.max(run.end_ms),
                confidence: confidence.clamp(0.0, 0.95),
                source: "detected".to_owned(),
                evidence,
                note: String::new(),
            });
        }
    }
    markers
}

/// The best self-match between a file's head and tail fingerprints, used as
/// the "opening theme returns at the credits" evidence. `None` when the file
/// carries too little audio to compare.
pub fn theme_match(analysis: &FileAnalysis, settings: &Settings) -> Option<f64> {
    let audio = analysis.audio.as_ref()?;
    if audio.absent {
        return None;
    }
    let signals = episode_signals(audio, settings, analysis.duration_ms);
    let min_blocks = ((settings.match_min_ms / settings.audio_block_ms).max(1)) as usize;
    let step = ((settings.match_step_ms / settings.audio_block_ms).max(1)) as usize;
    best_repeat(
        &audio.fingerprints,
        signals.head,
        &audio.fingerprints,
        signals.tail,
        min_blocks,
        step,
    )
    .map(|found| found.score)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_preserves_duration() {
        let mono: Vec<f32> = (0..48000).map(|i| (i % 100) as f32 / 100.0).collect();
        let (rate, out) = resample(&mono, 48000, 8000);
        assert_eq!(rate, 8000);
        assert_eq!(out.len(), 8000);
        let (rate, passthrough) = resample(&mono, 8000, 8000);
        assert_eq!(rate, 8000);
        assert_eq!(passthrough, mono);
    }

    #[test]
    fn fingerprints_are_normalised_and_counted() {
        let rate = 8000u32;
        let block_ms = 100u64;
        let mono: Vec<f32> = (0..(rate as usize))
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let frequencies = band_frequencies();
        let (fingerprints, rms_db) = fingerprint(&mono, rate, block_ms, &frequencies);
        assert_eq!(fingerprints.len(), 10);
        assert_eq!(rms_db.len(), 10);
        for vector in &fingerprints {
            assert_eq!(vector.len(), FINGERPRINT_BANDS);
            let norm: f64 = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            assert!((norm - 1.0).abs() < 0.01, "norm was {norm}");
        }
    }

    #[test]
    fn identical_signals_match_at_the_right_offset() {
        let rate = 8000u32;
        let block_ms = 100u64;
        let make = |length: usize| -> Vec<f32> {
            (0..length).map(|i| ((i as f32) * 0.03).sin()).collect()
        };
        let a = make(8000);
        let b = make(12000);
        let frequencies = band_frequencies();
        let (fa, _) = fingerprint(&a, rate, block_ms, &frequencies);
        let (fb, _) = fingerprint(&b, rate, block_ms, &frequencies);
        let found = best_repeat(&fa, 0..fa.len(), &fb, 0..fb.len(), 10, 2).unwrap();
        assert!(found.score > 0.99, "score was {}", found.score);
        assert_eq!(found.a_start, 0);
        assert_eq!(found.b_start, 0);
    }

    #[test]
    fn a_shifted_repeat_is_found_at_its_offset() {
        let rate = 8000u32;
        let block_ms = 100u64;
        let tone = |from: usize, to: usize| -> Vec<f32> {
            (from..to).map(|i| ((i as f32) * 0.03).sin()).collect()
        };
        let a = tone(0, 12000);
        // The same tone starts 2 seconds (20 blocks) later in b.
        let mut b = vec![0.0f32; 20 * (rate as usize) / 10];
        b.extend(tone(0, 10000));
        let frequencies = band_frequencies();
        let (fa, _) = fingerprint(&a, rate, block_ms, &frequencies);
        let (fb, _) = fingerprint(&b, rate, block_ms, &frequencies);
        let found = best_repeat(&fa, 0..fa.len(), &fb, 0..fb.len(), 10, 2).unwrap();
        assert!(found.score > 0.99, "score was {}", found.score);
        assert_eq!(found.b_start, found.a_start + 20);
    }

    #[test]
    fn unrelated_signals_do_not_match() {
        let rate = 8000u32;
        let block_ms = 100u64;
        let a: Vec<f32> = (0..8000).map(|i| ((i as f32) * 0.01).sin()).collect();
        let b: Vec<f32> = (0..8000)
            .map(|i| ((i as f32) * 0.13 + 1.7).sin() * ((i as f32) * 0.007).cos())
            .collect();
        let frequencies = band_frequencies();
        let (fa, _) = fingerprint(&a, rate, block_ms, &frequencies);
        let (fb, _) = fingerprint(&b, rate, block_ms, &frequencies);
        let found = best_repeat(&fa, 0..fa.len(), &fb, 0..fb.len(), 10, 2);
        assert!(
            found.map(|found| found.score).unwrap_or(0.0) < 0.9,
            "unrelated signals scored too high"
        );
    }

    #[test]
    fn runs_need_the_minimum_length() {
        let mask = vec![false, true, true, true, true, false, true, true];
        let runs = runs_from_mask(&mask, 100, 300);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].start_ms, 100);
        assert_eq!(runs[0].end_ms, 500);
        let short = runs_from_mask(&mask, 100, 500);
        assert!(short.is_empty());
    }

    #[test]
    fn frame_statistics_separate_black_from_text() {
        let width = 64;
        let height = 32;
        let black = vec![8u8; width * height];
        let stat = frame_statistics(&black, width, height);
        assert!(stat.mean_luma < 9.0);
        assert!(stat.edge_density < 1.0);
        let mut text = vec![10u8; width * height];
        for row in (0..height).step_by(4) {
            for column in (0..width).step_by(2) {
                text[row * width + column] = 240;
            }
        }
        let stat = frame_statistics(&text, width, height);
        assert!(
            stat.edge_density > 20.0,
            "edge density was {}",
            stat.edge_density
        );
        assert_eq!(stat.max_luma, 240);
    }

    #[test]
    fn sample_stride_rounds_to_the_nearest_frame() {
        assert_eq!(sample_stride(24.0, 2.0), 12);
        assert_eq!(sample_stride(30.0, 2.0), 15);
        assert_eq!(sample_stride(2.0, 30.0), 1);
        assert_eq!(sample_stride(0.0, 2.0), 1);
    }
}