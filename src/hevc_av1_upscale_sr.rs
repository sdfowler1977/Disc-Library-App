//! The native HEVC/AV1 encoding profile and super-resolution upscaler operation.
//!
//! The operation reads a genuine container through the shared footage reader,
//! super-resolves every decoded picture with the native picture engine, codes
//! the result with the crate's native HEVC or AV1 intra coder, keeps every
//! decoded soundtrack as an AAC track, and writes a playback-only MP4 or
//! Matroska file matching the requested output extension.

use crate::crash_safe_mp4::{Recorder, Sample, Track};
use crate::footage;
use crate::hevc_av1::{self, Av1IntraKnobs, DecodedPicture, HevcIntraKnobs};
use crate::media_pipeline::{aac, color, mp4};
use crate::upscale_rust::{Engine, Plan, Route, MAX_DIM};
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// The sample rates the AAC encoder names in its AudioSpecificConfig. A
/// soundtrack at any other rate is resampled to 48 kHz rather than coded
/// under a level index that would misname it.
const AAC_SAMPLE_RATES: [u32; 6] = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000];

/// The quantiser an operation codes with when the request names none.
const DEFAULT_QP: i32 = 16;

/// The audio bitrate an operation codes with when the request names none.
const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 128;

/// Every field accepted by `hevc_av1_upscale_sr`.
pub(crate) const ALLOWED_FIELDS: &[&str] = &[
    "source",
    "output",
    "scale",
    "width",
    "height",
    "codec",
    "denoise",
    "sharpen",
    "qp",
    "bitrate_kbps",
    "backend",
    "weights",
    "overwrite",
];

/// Non-path option fields permitted as saved defaults in `studio.json`.
pub(crate) const ALLOWED_DEFAULT_FIELDS: &[&str] = &[
    "scale",
    "width",
    "height",
    "codec",
    "denoise",
    "sharpen",
    "qp",
    "bitrate_kbps",
    "backend",
    "overwrite",
];

/// Request-specific path fields refused as saved defaults.
const PATH_FIELDS: &[&str] = &["source", "output", "weights"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputContainer {
    Mp4,
    Matroska,
}

impl OutputContainer {
    fn as_str(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Matroska => "mkv",
        }
    }
}

struct ParsedRequest {
    source: String,
    output: String,
    container: OutputContainer,
    scale: f64,
    width: Option<usize>,
    height: Option<usize>,
    av1: bool,
    denoise: bool,
    sharpen: bool,
    overwrite: bool,
    backend: String,
    weights: Option<String>,
    qp: i32,
    bitrate_kbps: u32,
}

fn output_container_for_path(path: &Path) -> Result<OutputContainer, String> {
    let ext = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "mp4" => Ok(OutputContainer::Mp4),
        "mkv" => Ok(OutputContainer::Matroska),
        "" => Err("output path must end with .mp4 or .mkv".to_owned()),
        other => Err(format!(
            "output container '.{other}' is not supported; use .mp4 or .mkv"
        )),
    }
}

/// Validate an output path when the request explicitly asks to overwrite: no
/// `..` traversal, no control characters, no `source == output` aliasing, a
/// directory is refused, and the parent must be a real non-symlink directory.
/// An existing regular file, hardlink, or symbolic link target is allowed to
/// be replaced, which is the only difference from
/// `crate::tape_media::validate_new_output_path`.
fn validate_overwrite_target(output: &Path, source: &Path) -> Result<(), String> {
    crate::tape_media::validate_no_parent_or_control(output, "output")?;
    if output.file_name().is_none() {
        return Err(format!(
            "Output path must name a file: {}",
            output.display()
        ));
    }
    if source == output {
        return Err(format!(
            "Refusing to overwrite source path with output: {}",
            output.display()
        ));
    }
    if let (Ok(abs_src), Ok(abs_out)) =
        (std::path::absolute(source), std::path::absolute(output))
    {
        if abs_src == abs_out {
            return Err(format!(
                "Refusing to overwrite source path with output: {}",
                output.display()
            ));
        }
    }
    match std::fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_dir() {
                return Err(format!(
                    "Output path must not be a directory: {}",
                    output.display()
                ));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(format!(
                "Cannot inspect output path {}: {e}",
                output.display()
            ));
        }
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pmeta = std::fs::symlink_metadata(parent).map_err(|e| {
        format!(
            "Output parent directory {} is not accessible: {e}",
            parent.display()
        )
    })?;
    if pmeta.file_type().is_symlink() {
        return Err(format!(
            "Refusing symbolic link output parent directory: {}",
            parent.display()
        ));
    }
    if !pmeta.is_dir() {
        return Err(format!(
            "Output parent {} is not a directory",
            parent.display()
        ));
    }
    Ok(())
}

fn parse_non_empty_path(value: &Value, field: &str, missing: &str) -> Result<String, String> {
    let Some(text) = value.as_str() else {
        return Err(format!("{field} must be text"));
    };
    if text.chars().any(char::is_control) {
        return Err(format!("{field} contains control characters"));
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(missing.to_owned());
    }
    Ok(trimmed.to_owned())
}

fn parse_scale(value: &Value) -> Result<f64, String> {
    let number = value
        .as_f64()
        .filter(|number| number.is_finite() && *number > 0.0)
        .ok_or_else(|| "scale must be a positive number".to_owned())?;
    Ok(number)
}

fn parse_even_dimension(value: &Value, field: &str) -> Result<usize, String> {
    let Some(raw) = value.as_i64() else {
        if value.as_u64().is_some() {
            return Err(format!("{field} exceeds the {MAX_DIM}-pixel limit"));
        }
        return Err(format!("{field} must be an integer"));
    };
    if raw <= 0 {
        return Err(format!("{field} must be positive"));
    }
    if raw > MAX_DIM as i64 {
        return Err(format!("{field} exceeds the {MAX_DIM}-pixel limit"));
    }
    let dim = raw as usize;
    if dim % 2 != 0 {
        return Err(format!(
            "{field} must be an even integer (got {dim}); 4:2:0 video requires even dimensions"
        ));
    }
    Ok(dim)
}

fn parse_codec(value: &Value) -> Result<bool, String> {
    let Some(text) = value.as_str() else {
        return Err("codec must be text ('hevc' or 'av1')".to_owned());
    };
    match text {
        "hevc" => Ok(false),
        "av1" => Ok(true),
        other => Err(format!(
            "'{other}' is not an encoding profile; the profiles are hevc and av1"
        )),
    }
}

fn parse_bool_field(value: &Value, field: &str) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| format!("{field} must be a boolean"))
}

fn parse_qp(value: &Value) -> Result<i32, String> {
    let qp = value
        .as_i64()
        .ok_or_else(|| "qp must be an integer".to_owned())?;
    if !(0..=51).contains(&qp) {
        return Err("qp must be between 0 and 51".to_owned());
    }
    Ok(qp as i32)
}

fn parse_bitrate_kbps(value: &Value) -> Result<u32, String> {
    let Some(bits) = value.as_i64() else {
        if let Some(u) = value.as_u64() {
            return u32::try_from(u)
                .map_err(|_| "bitrate_kbps is beyond the encoder".to_owned());
        }
        return Err("bitrate_kbps must be a positive integer".to_owned());
    };
    if bits <= 0 {
        return Err("bitrate_kbps must be positive".to_owned());
    }
    u32::try_from(bits).map_err(|_| "bitrate_kbps is beyond the encoder".to_owned())
}

fn parse_backend(value: &Value) -> Result<String, String> {
    let Some(text) = value.as_str() else {
        return Err("backend must be text".to_owned());
    };
    if text.chars().any(char::is_control) {
        return Err("backend contains control characters".to_owned());
    }
    if !text.trim().is_empty() {
        crate::upscale_rust::split_command_line(text)?;
    }
    Ok(text.to_owned())
}

/// Validate saved default fields for `hevc_av1_upscale_sr` across CLI
/// `--settings-set`, MCP `settings_set`, and JSON-RPC `settings.set`.
pub(crate) fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for &field in PATH_FIELDS {
        if values.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    for (key, value) in values {
        if !ALLOWED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown hevc_av1_upscale_sr field {key:?}"));
        }
        validate_option_field(key, value)?;
    }
    Ok(())
}

/// Validate every key and value present in an explicit request object before
/// defaults are merged.
pub(crate) fn validate_request_map(values: &Map<String, Value>) -> Result<(), String> {
    for (key, value) in values {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown hevc_av1_upscale_sr field {key:?}"));
        }
        match key.as_str() {
            "source" => {
                let _ = parse_non_empty_path(
                    value,
                    "source",
                    "The operation needs a source picture",
                )?;
            }
            "output" => {
                let out = parse_non_empty_path(
                    value,
                    "output",
                    "The operation needs an output path",
                )?;
                let _ = output_container_for_path(Path::new(&out))?;
            }
            "weights" => {
                let _ = parse_non_empty_path(
                    value,
                    "weights",
                    "weights must be a non-empty path",
                )?;
            }
            _ => validate_option_field(key, value)?,
        }
    }
    Ok(())
}

fn validate_option_field(key: &str, value: &Value) -> Result<(), String> {
    match key {
        "scale" => {
            let _ = parse_scale(value)?;
        }
        "width" => {
            let _ = parse_even_dimension(value, "width")?;
        }
        "height" => {
            let _ = parse_even_dimension(value, "height")?;
        }
        "codec" => {
            let _ = parse_codec(value)?;
        }
        "denoise" => {
            let _ = parse_bool_field(value, "denoise")?;
        }
        "sharpen" => {
            let _ = parse_bool_field(value, "sharpen")?;
        }
        "overwrite" => {
            let _ = parse_bool_field(value, "overwrite")?;
        }
        "qp" => {
            let _ = parse_qp(value)?;
        }
        "bitrate_kbps" => {
            let _ = parse_bitrate_kbps(value)?;
        }
        "backend" => {
            let _ = parse_backend(value)?;
        }
        _ => return Err(format!("Unknown hevc_av1_upscale_sr field {key:?}")),
    }
    Ok(())
}

fn parse_request(x: &Value) -> Result<ParsedRequest, String> {
    let map = x
        .as_object()
        .ok_or_else(|| "hevc_av1_upscale_sr expects a JSON object".to_owned())?;
    for key in map.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown hevc_av1_upscale_sr field {key:?}"));
        }
    }
    let source = match map.get("source") {
        None => return Err("The operation needs a source picture".to_owned()),
        Some(value) => parse_non_empty_path(
            value,
            "source",
            "The operation needs a source picture",
        )?,
    };
    let output = match map.get("output") {
        None => return Err("The operation needs an output path".to_owned()),
        Some(value) => parse_non_empty_path(
            value,
            "output",
            "The operation needs an output path",
        )?,
    };
    let container = output_container_for_path(Path::new(&output))?;
    let scale = match map.get("scale") {
        None => 2.0,
        Some(value) => parse_scale(value)?,
    };
    let width = match map.get("width") {
        None => None,
        Some(value) => Some(parse_even_dimension(value, "width")?),
    };
    let height = match map.get("height") {
        None => None,
        Some(value) => Some(parse_even_dimension(value, "height")?),
    };
    let av1 = match map.get("codec") {
        None => false,
        Some(value) => parse_codec(value)?,
    };
    let denoise = match map.get("denoise") {
        None => true,
        Some(value) => parse_bool_field(value, "denoise")?,
    };
    let sharpen = match map.get("sharpen") {
        None => true,
        Some(value) => parse_bool_field(value, "sharpen")?,
    };
    let overwrite = match map.get("overwrite") {
        None => false,
        Some(value) => parse_bool_field(value, "overwrite")?,
    };
    let backend = match map.get("backend") {
        None => String::new(),
        Some(value) => parse_backend(value)?,
    };
    let weights = match map.get("weights") {
        None => None,
        Some(value) => Some(parse_non_empty_path(
            value,
            "weights",
            "weights must be a non-empty path",
        )?),
    };
    let qp = match map.get("qp") {
        None => DEFAULT_QP,
        Some(value) => parse_qp(value)?,
    };
    let bitrate_kbps = match map.get("bitrate_kbps") {
        None => DEFAULT_AUDIO_BITRATE_KBPS,
        Some(value) => parse_bitrate_kbps(value)?,
    };
    Ok(ParsedRequest {
        source,
        output,
        container,
        scale,
        width,
        height,
        av1,
        denoise,
        sharpen,
        overwrite,
        backend,
        weights,
        qp,
        bitrate_kbps,
    })
}

fn resolve_target_dimensions(
    sw: usize,
    sh: usize,
    width: Option<usize>,
    height: Option<usize>,
    scale: f64,
) -> Result<(usize, usize), String> {
    let checked_derived = |value: f64, label: &str| -> Result<usize, String> {
        if !value.is_finite() {
            return Err(format!("Computed output {label} is not finite"));
        }
        let rounded = value.round();
        if rounded < 2.0 {
            return Err(format!("Computed output {label} must be at least 2"));
        }
        if rounded > MAX_DIM as f64 {
            return Err(format!(
                "Computed output {label} exceeds the {MAX_DIM}-pixel limit"
            ));
        }
        let dim = rounded as usize;
        if dim % 2 != 0 {
            return Err(format!(
                "Computed output {label} ({dim}) is odd; 4:2:0 video requires positive even dimensions"
            ));
        }
        Ok(dim)
    };
    match (width, height) {
        (Some(w), Some(h)) => Ok((w, h)),
        (Some(w), None) => {
            let h = checked_derived((w as f64) * (sh as f64) / (sw as f64), "height")?;
            Ok((w, h))
        }
        (None, Some(h)) => {
            let w = checked_derived((h as f64) * (sw as f64) / (sh as f64), "width")?;
            Ok((w, h))
        }
        (None, None) => {
            let w = checked_derived((sw as f64) * scale, "width")?;
            let h = checked_derived((sh as f64) * scale, "height")?;
            Ok((w, h))
        }
    }
}

struct EncodedAudioTrack {
    sample_rate: u32,
    channels: u16,
    bitrate_kbps: u32,
    asc: [u8; 2],
    language: [u8; 3],
    name: String,
    frames: Vec<aac::EncodedAudioFrame>,
}

/// Run the operation described by `x`.
///
/// The request carries `source` and `output` paths (`.mp4` or `.mkv`), an
/// optional `scale` (default two), optional explicit even `width` and `height`
/// targets, the `codec` profile (`hevc` or `av1`), optional `denoise` and
/// `sharpen` flags, an optional AI `backend` command and `weights` path, the
/// coding `qp`, the AAC `bitrate_kbps` of the preserved soundtracks, and the
/// `overwrite` flag that replaces an existing output file only when it is
/// true; without it an existing output path is refused instead of overwritten.
pub fn operation(x: &Value) -> Result<Value, String> {
    let req = parse_request(x)?;

    let src_path = Path::new(&req.source);
    let out_path = Path::new(&req.output);
    crate::tape_media::validate_regular_source_path(src_path)?;
    if req.overwrite {
        validate_overwrite_target(out_path, src_path)?;
    } else {
        crate::tape_media::validate_new_output_path(out_path, Some(src_path))?;
    }

    let clip = footage::read(src_path)?;
    let (sw, sh) = (clip.width, clip.height);
    if sw == 0 || sh == 0 || clip.frames.is_empty() {
        return Err("The source carries no pictures".to_owned());
    }

    let (cw, ch) = resolve_target_dimensions(sw, sh, req.width, req.height, req.scale)?;
    let plan = Plan::validate(sw as u64, sh as u64, cw as u64, ch as u64)?;

    let mut engine = Engine::open(
        &req.backend,
        req.weights.as_deref().map(Path::new),
        plan,
        req.denoise,
        req.sharpen,
    )?;
    let mut hevc_knobs = HevcIntraKnobs::default();
    hevc_knobs.init_qp_minus26 = req.qp - 26;
    let mut av1_knobs = Av1IntraKnobs::default();
    av1_knobs.slice_qp = req.qp;

    let mut video_samples: Vec<Vec<u8>> = Vec::with_capacity(clip.frames.len());
    let mut video_bytes = 0u64;
    let mut config: Option<Vec<u8>> = None;
    for (index, frame) in clip.frames.iter().enumerate() {
        if frame.len() != plan.frame_bytes() {
            return Err(format!(
                "The source picture {index} is {} bytes; the plan expects {}",
                frame.len(),
                plan.frame_bytes()
            ));
        }
        let scaled = engine.upscale_frame(frame)?;
        if scaled.len() != plan.out_bytes() {
            return Err("The picture engine returned a picture of the wrong size".to_owned());
        }
        let (y, u, v) = color::rgb24_to_yuv420p(&scaled, cw, ch)?;
        let picture = DecodedPicture { width: cw, height: ch, y, u, v };
        let sample = if req.av1 {
            let encode = hevc_av1::encode_av1_intra(&picture, &av1_knobs)?;
            if index == 0 {
                config = Some(hevc_av1::build_av1c_from_sequence_header(&encode.sequence_header)?);
            }
            // AV1-in-ISOBMFF / Matroska samples carry raw OBUs with
            // `obu_has_size_field = 1` and no four-byte length prefix.
            let mut unit = Vec::with_capacity(encode.sequence_header.len() + encode.frame.len());
            unit.extend_from_slice(&encode.sequence_header);
            unit.extend_from_slice(&encode.frame);
            unit
        } else {
            let encode = hevc_av1::encode_hevc_intra(&picture, &hevc_knobs)?;
            if index == 0 {
                config = Some(hevc_av1::build_hvcc_from_parameter_sets(
                    &encode.video_parameter_set,
                    &encode.sequence_parameter_set,
                    &encode.picture_parameter_set,
                    4,
                )?);
            }
            mp4_sample(&encode.slice)?
        };
        video_bytes += sample.len() as u64;
        video_samples.push(sample);
    }
    let config = config.ok_or_else(|| "The source carries no pictures".to_owned())?;

    // Every decoded soundtrack is coded and carried; none is dropped and
    // none is replaced by silence.
    let mut encoded_audio: Vec<EncodedAudioTrack> = Vec::with_capacity(clip.audio.len());
    let mut audio_bytes = 0u64;
    for (index, soundtrack) in clip.audio.iter().enumerate() {
        let pcm: Vec<i16> = soundtrack
            .samples
            .iter()
            .map(|value| (f64::from(*value) * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        let sample_rate = if AAC_SAMPLE_RATES.contains(&soundtrack.sample_rate) {
            soundtrack.sample_rate
        } else {
            48_000
        };
        let pcm = if soundtrack.sample_rate == sample_rate {
            pcm
        } else {
            aac::resample_pcm_i16(&pcm, soundtrack.channels, soundtrack.sample_rate, sample_rate)
        };
        let channels = u16::try_from(soundtrack.channels)
            .map_err(|_| "The soundtrack has too many channels".to_owned())?;
        let encoder = aac::AacEncoder::new(sample_rate, channels, req.bitrate_kbps);
        let asc = encoder.audio_specific_config();
        let actual_rate = encoder.sample_rate;
        let actual_channels = encoder.channels;
        let actual_bitrate = encoder.bitrate_kbps;
        let mut stream = aac::AacPcmStream::new(encoder);
        let mut frames = stream.push(&pcm);
        frames.extend(stream.finish());
        for frame in &frames {
            audio_bytes += frame.data.len() as u64;
        }
        let name = if soundtrack.name.is_empty() {
            format!("Sound {}", index + 1)
        } else {
            soundtrack.name.clone()
        };
        encoded_audio.push(EncodedAudioTrack {
            sample_rate: actual_rate,
            channels: actual_channels,
            bitrate_kbps: actual_bitrate,
            asc,
            language: soundtrack.language,
            name,
            frames,
        });
    }

    let fps = (clip.fps.0.max(1), clip.fps.1.max(1));
    let duration_ms = match req.container {
        OutputContainer::Mp4 => write_mp4(
            out_path,
            req.av1,
            cw as u32,
            ch as u32,
            fps,
            &config,
            &video_samples,
            &encoded_audio,
        )?,
        OutputContainer::Matroska => write_matroska(
            out_path,
            req.av1,
            cw as u32,
            ch as u32,
            fps,
            &config,
            &video_samples,
            &encoded_audio,
        )?,
    };

    let route = match engine.route() {
        Route::AiBackend => "ai_backend",
        Route::Model => "model",
        Route::Software => "software",
    };
    let (profile, level) = if req.av1 {
        let record = hevc_av1::parse_av1c(&config)?;
        (format!("av1 profile {}", record.profile), record.level_index as i64)
    } else {
        let record = hevc_av1::parse_hvcc(&config)?;
        (
            format!("hevc {}", record.profile_tier_level.profile_name()),
            record.profile_tier_level.level_idc as i64,
        )
    };
    Ok(json!({
        "operation": "hevc_av1_upscale_sr",
        "source": req.source,
        "output": req.output,
        "container": req.container.as_str(),
        "codec": if req.av1 { "av1" } else { "hevc" },
        "profile": profile,
        "level": level,
        "route": route,
        "source_width": sw,
        "source_height": sh,
        "width": cw,
        "height": ch,
        "frames": video_samples.len(),
        "audio_tracks": encoded_audio.len(),
        "video_bytes": video_bytes,
        "audio_bytes": audio_bytes,
        "duration_ms": duration_ms,
    }))
}

#[allow(clippy::too_many_arguments)]
fn write_mp4(
    path: &Path,
    av1: bool,
    width: u32,
    height: u32,
    fps: (u32, u32),
    config: &[u8],
    video_samples: &[Vec<u8>],
    audio_tracks: &[EncodedAudioTrack],
) -> Result<u64, String> {
    let (clock, picture_ticks) = mp4::delayed_rate(fps.0, fps.1, 0)?;
    let (video_codec, config_box) = if av1 { (*b"av01", *b"av1C") } else { (*b"hvc1", *b"hvcC") };
    let mut tracks = Vec::with_capacity(1 + audio_tracks.len());
    tracks.push(Track::picture_with_codec(
        width,
        height,
        clock,
        *b"und",
        video_codec,
        config_box,
        config,
    ));
    for sound in audio_tracks {
        let esds = aac_config(&sound.asc, sound.bitrate_kbps.saturating_mul(1_000));
        let mut track = Track::sound(
            *b"mp4a",
            sound.sample_rate,
            sound.channels,
            sound.language,
            &esds,
        );
        track.name = sound.name.clone();
        tracks.push(track);
    }

    let mut recorder = Recorder::create(path, &tracks)?;
    for sample in video_samples {
        recorder.add_sample(
            0,
            &Sample {
                data: sample.as_slice(),
                duration: picture_ticks,
                is_key: true,
                composition_offset: 0,
            },
        )?;
    }
    for (index, sound) in audio_tracks.iter().enumerate() {
        for frame in &sound.frames {
            recorder.add_sample(
                index + 1,
                &Sample {
                    data: frame.data.as_slice(),
                    duration: frame.samples_per_channel,
                    is_key: true,
                    composition_offset: 0,
                },
            )?;
        }
    }
    let summary = recorder.finish()?;
    Ok(summary.tracks.first().map_or(0, |track| track.duration_ms))
}

fn ebml_vint(mut value: u64) -> Result<Vec<u8>, String> {
    for width in 1..=8 {
        if value < ((1u64 << (7 * width)) - 1) {
            let mut out = vec![0u8; width];
            for byte in out.iter_mut().rev() {
                *byte = value as u8;
                value >>= 8;
            }
            out[0] |= 1u8 << (8 - width);
            return Ok(out);
        }
    }
    Err("Matroska element exceeds format size".to_owned())
}

fn ebml_element(id: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(id.len() + 8 + data.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&ebml_vint(data.len() as u64)?);
    out.extend_from_slice(data);
    Ok(out)
}

fn ebml_uint(id: &[u8], number: u64) -> Result<Vec<u8>, String> {
    let bytes = number.to_be_bytes();
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    ebml_element(id, &bytes[start..])
}

fn ebml_simple_block(
    track_number: u64,
    relative_ms: i16,
    keyframe: bool,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let track_vint = ebml_vint(track_number)?;
    let mut body = Vec::with_capacity(track_vint.len() + 3 + data.len());
    body.extend_from_slice(&track_vint);
    body.extend_from_slice(&relative_ms.to_be_bytes());
    body.push(if keyframe { 0x80 } else { 0x00 });
    body.extend_from_slice(data);
    ebml_element(&[0xA3], &body)
}

#[allow(clippy::too_many_arguments)]
fn write_matroska(
    path: &Path,
    av1: bool,
    width: u32,
    height: u32,
    fps: (u32, u32),
    config: &[u8],
    video_samples: &[Vec<u8>],
    audio_tracks: &[EncodedAudioTrack],
) -> Result<u64, String> {
    // EBML header (Matroska v4, playback-only metadata).
    let mut ebml = Vec::new();
    ebml.extend(ebml_uint(&[0x42, 0x86], 1)?); // EBMLVersion
    ebml.extend(ebml_uint(&[0x42, 0xF7], 1)?); // EBMLReadVersion
    ebml.extend(ebml_uint(&[0x42, 0xF2], 4)?); // EBMLMaxIDLength
    ebml.extend(ebml_uint(&[0x42, 0xF3], 8)?); // EBMLMaxSizeLength
    ebml.extend(ebml_element(&[0x42, 0x82], b"matroska")?); // DocType
    ebml.extend(ebml_uint(&[0x42, 0x87], 4)?); // DocTypeVersion
    ebml.extend(ebml_uint(&[0x42, 0x85], 2)?); // DocTypeReadVersion

    let video_duration_ms = (video_samples.len() as u128 * 1_000 * u128::from(fps.1)
        / u128::from(fps.0)) as u64;
    let duration_f64 =
        video_samples.len() as f64 * 1_000.0 * f64::from(fps.1) / f64::from(fps.0);
    let default_duration_ns =
        (1_000_000_000u128 * u128::from(fps.1) / u128::from(fps.0)).max(1) as u64;

    // Segment Info: TimestampScale = 1 ms, Duration only (no provenance tags).
    let mut info = Vec::new();
    info.extend(ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000)?);
    info.extend(ebml_element(&[0x44, 0x89], &duration_f64.to_be_bytes())?);

    // Video track entry (Track 1).
    let mut colour = Vec::new();
    colour.extend(ebml_uint(&[0x55, 0xB1], 6)?); // MatrixCoefficients: SMPTE 170M (BT.601)
    colour.extend(ebml_uint(&[0x55, 0xB9], 1)?); // Range: broadcast / TV limited
    colour.extend(ebml_uint(&[0x55, 0xBA], 6)?); // TransferCharacteristics: SMPTE 170M
    colour.extend(ebml_uint(&[0x55, 0xBB], 6)?); // Primaries: SMPTE 170M

    let mut video_box = Vec::new();
    video_box.extend(ebml_uint(&[0xB0], u64::from(width))?);
    video_box.extend(ebml_uint(&[0xBA], u64::from(height))?);
    video_box.extend(ebml_element(&[0x55, 0xB0], &colour)?);

    let mut video_track = Vec::new();
    video_track.extend(ebml_uint(&[0xD7], 1)?); // TrackNumber
    video_track.extend(ebml_uint(&[0x73, 0xC5], 1)?); // TrackUID
    video_track.extend(ebml_uint(&[0x83], 1)?); // TrackType: video
    video_track.extend(ebml_uint(&[0x9C], 0)?); // FlagLacing: false
    video_track.extend(ebml_uint(&[0x23, 0xE3, 0x83], default_duration_ns)?); // DefaultDuration
    video_track.extend(ebml_element(&[0x22, 0xB5, 0x9C], b"und")?); // Language
    let codec_id: &[u8] = if av1 { b"V_AV1" } else { b"V_MPEGH/ISO/HEVC" };
    video_track.extend(ebml_element(&[0x86], codec_id)?); // CodecID
    video_track.extend(ebml_element(&[0x63, 0xA2], config)?); // CodecPrivate (av1C / hvcC)
    video_track.extend(ebml_element(&[0xE0], &video_box)?); // Video

    let mut tracks = ebml_element(&[0xAE], &video_track)?;

    // Audio track entries (Track 2..).
    for (index, sound) in audio_tracks.iter().enumerate() {
        let number = (index + 2) as u64;
        let mut audio_box = Vec::new();
        audio_box.extend(ebml_element(
            &[0xB5],
            &(f64::from(sound.sample_rate)).to_be_bytes(),
        )?);
        audio_box.extend(ebml_uint(&[0x9F], u64::from(sound.channels))?);

        let lang = if sound.language.iter().all(u8::is_ascii_lowercase) {
            sound.language
        } else {
            *b"und"
        };
        let mut track = Vec::new();
        track.extend(ebml_uint(&[0xD7], number)?); // TrackNumber
        track.extend(ebml_uint(&[0x73, 0xC5], number)?); // TrackUID
        track.extend(ebml_uint(&[0x83], 2)?); // TrackType: audio
        track.extend(ebml_uint(&[0x88], u64::from(index == 0))?); // FlagDefault
        track.extend(ebml_uint(&[0x9C], 0)?); // FlagLacing: false
        track.extend(ebml_element(&[0x22, 0xB5, 0x9C], &lang)?); // Language
        if !sound.name.is_empty() {
            track.extend(ebml_element(&[0x53, 0x6E], sound.name.as_bytes())?); // Name
        }
        track.extend(ebml_element(&[0x86], b"A_AAC")?); // CodecID
        track.extend(ebml_element(&[0x63, 0xA2], &sound.asc)?); // CodecPrivate (AudioSpecificConfig)
        track.extend(ebml_element(&[0xE1], &audio_box)?); // Audio
        tracks.extend(ebml_element(&[0xAE], &track)?);
    }

    // Collect and interleave all video & audio packets in timestamp order.
    struct MkvPacket<'a> {
        pts_ms: u64,
        track_number: u64,
        is_key: bool,
        data: &'a [u8],
    }
    let total_packets = video_samples.len()
        + audio_tracks.iter().map(|t| t.frames.len()).sum::<usize>();
    let mut packets: Vec<MkvPacket<'_>> = Vec::with_capacity(total_packets);
    for (index, sample) in video_samples.iter().enumerate() {
        let pts_ms = (index as u128 * 1_000 * u128::from(fps.1) / u128::from(fps.0)) as u64;
        packets.push(MkvPacket {
            pts_ms,
            track_number: 1,
            is_key: true,
            data: sample.as_slice(),
        });
    }
    for (index, sound) in audio_tracks.iter().enumerate() {
        let track_number = (index + 2) as u64;
        let mut acc_samples = 0u128;
        for frame in &sound.frames {
            let pts_ms = (acc_samples * 1_000 / u128::from(sound.sample_rate)) as u64;
            packets.push(MkvPacket {
                pts_ms,
                track_number,
                is_key: true,
                data: frame.data.as_slice(),
            });
            acc_samples += u128::from(frame.samples_per_channel);
        }
    }
    packets.sort_by_key(|packet| (packet.pts_ms, packet.track_number));

    let mut file = File::create(path).map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml)?)
        .map_err(|e| e.to_string())?;
    let segment_size_at = file.stream_position().map_err(|e| e.to_string())? + 4;
    file.write_all(&[0x18, 0x53, 0x80, 0x67, 0x01, 0, 0, 0, 0, 0, 0, 0])
        .map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info)?)
        .map_err(|e| e.to_string())?;
    file.write_all(&ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks)?)
        .map_err(|e| e.to_string())?;

    let mut cluster: Vec<u8> = Vec::new();
    let mut cluster_base_ms: Option<u64> = None;
    for packet in packets {
        let start_new = match cluster_base_ms {
            None => true,
            Some(base) => {
                let delta = packet.pts_ms.saturating_sub(base);
                delta > 30_000 || (packet.track_number == 1 && packet.is_key && delta >= 5_000)
            }
        };
        if start_new {
            if !cluster.is_empty() {
                file.write_all(&ebml_element(&[0x1F, 0x43, 0xB6, 0x75], &cluster)?)
                    .map_err(|e| e.to_string())?;
                cluster.clear();
            }
            cluster_base_ms = Some(packet.pts_ms);
            cluster.extend(ebml_uint(&[0xE7], packet.pts_ms)?);
        }
        let base = cluster_base_ms.unwrap_or(0);
        let rel = i16::try_from(packet.pts_ms.saturating_sub(base))
            .map_err(|_| "Matroska cluster timestamp overflow".to_owned())?;
        cluster.extend(ebml_simple_block(
            packet.track_number,
            rel,
            packet.is_key,
            packet.data,
        )?);
    }
    if !cluster.is_empty() {
        file.write_all(&ebml_element(&[0x1F, 0x43, 0xB6, 0x75], &cluster)?)
            .map_err(|e| e.to_string())?;
    }

    let end = file.stream_position().map_err(|e| e.to_string())?;
    let segment_bytes = end
        .checked_sub(segment_size_at + 8)
        .ok_or_else(|| "Matroska segment length overflow".to_owned())?;
    if segment_bytes >= 0x00FF_FFFF_FFFF_FFFF {
        return Err("Matroska segment exceeds format size".to_owned());
    }
    let mut size_bytes = segment_bytes.to_be_bytes();
    size_bytes[0] |= 1;
    file.seek(SeekFrom::Start(segment_size_at))
        .map_err(|e| e.to_string())?;
    file.write_all(&size_bytes).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;
    Ok(video_duration_ms)
}

/// Frame one network abstraction layer unit the way an MP4/Matroska sample
/// carries it: a four-byte big-endian length followed by the unit's bytes.
fn mp4_sample(nal: &[u8]) -> Result<Vec<u8>, String> {
    let length = u32::try_from(nal.len())
        .map_err(|_| "The coded picture is larger than a sample can carry".to_owned())?;
    let mut sample = Vec::with_capacity(nal.len() + 4);
    sample.extend_from_slice(&length.to_be_bytes());
    sample.extend_from_slice(nal);
    Ok(sample)
}

/// Build the `esds` box that describes an AAC track.
fn aac_config(asc: &[u8; 2], bitrate_bps: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(40);
    body.push(0x03);
    body.push(25);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);
    body.push(0x04);
    body.push(17);
    body.push(0x40);
    body.push(0x15);
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.push(0x05);
    body.push(asc.len() as u8);
    body.extend_from_slice(asc);
    body.push(0x06);
    body.push(0x01);
    body.push(0x02);
    let mut esds = Vec::with_capacity(body.len() + 12);
    esds.extend_from_slice(&((body.len() + 12) as u32).to_be_bytes());
    esds.extend_from_slice(b"esds");
    esds.push(0);
    esds.extend_from_slice(&[0u8; 3]);
    esds.extend_from_slice(&body);
    esds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_mastering::Soundtrack;
    use crate::footage::Clip;
    use crate::media_pipeline::mp4::read_tracks;
    use crate::media_pipeline::types::MediaTags;
    use std::path::PathBuf;

    /// A scratch directory inside the work tree, unique to this process.
    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("upscale-sr-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        dir
    }

    /// A real three-picture clip carrying two soundtracks, the shape every
    /// container the operation accepts carries: coded pictures and decoded
    /// sound that the operation must both preserve.
    fn source_clip(width: usize, height: usize) -> Clip {
        let frames: Vec<Vec<u8>> = (0..3)
            .map(|index| {
                let mut frame = vec![0u8; width * height * 3];
                for (at, pixel) in frame.chunks_exact_mut(3).enumerate() {
                    let x = at % width;
                    let y = at / width;
                    pixel[0] = (x * 4 + index * 30) as u8;
                    pixel[1] = (y * 5 + index * 17) as u8;
                    pixel[2] = ((x + y) * 3 + index * 9) as u8;
                }
                frame
            })
            .collect();
        let tone = |rate: u32, channels: usize, frequency: f32| -> Vec<f32> {
            (0..rate as usize / 10)
                .map(|i| {
                    let t = i as f32 / rate as f32;
                    (t * frequency * std::f32::consts::TAU).sin() * 0.5
                })
                .flat_map(|sample| std::iter::repeat_n(sample, channels))
                .collect()
        };
        Clip {
            width,
            height,
            fps: (25, 1),
            frames,
            audio: vec![
                Soundtrack::new(48_000, 2, tone(48_000, 2, 440.0)),
                Soundtrack::new(44_100, 1, tone(44_100, 1, 997.0)),
            ],
        }
    }

    /// Write the source container the operation reads.
    fn write_source(dir: &Path, tag: &str) -> PathBuf {
        let path = dir.join(format!("source-{tag}.mkv"));
        crate::container_input::write(
            &path,
            &source_clip(64, 48),
            400,
            &MediaTags::default(),
        )
        .expect("the source container is written");
        path
    }

    /// Run the operation through the engine dispatch, the way the command
    /// line and the served RPC both reach it.
    fn run(source: &Path, output: &Path, request: Value) -> Value {
        let mut input = request;
        input["source"] = json!(source.display().to_string());
        input["output"] = json!(output.display().to_string());
        crate::engine_cli::operation("hevc_av1_upscale_sr", &input.to_string())
            .expect("the operation runs")
    }

    /// The decoded pictures carry the source pattern rather than a blank fill.
    fn asserts_pattern(frames: &[Vec<u8>]) {
        let mut distinct = std::collections::BTreeSet::new();
        for byte in frames.iter().flatten() {
            distinct.insert(*byte);
        }
        assert!(
            distinct.len() > 16,
            "the decoded pictures carry only {} distinct values",
            distinct.len()
        );
    }

    #[test]
    fn the_hevc_profile_upscales_and_keeps_every_soundtrack() {
        let dir = scratch_dir("hevc");
        let source = write_source(&dir, "hevc");
        let output = dir.join("out-hevc.mp4");
        let result = run(&source, &output, json!({"codec": "hevc", "scale": 2}));

        assert_eq!(result["operation"], "hevc_av1_upscale_sr");
        assert_eq!(result["container"], "mp4");
        assert_eq!(result["codec"], "hevc");
        assert_eq!(result["profile"], "hevc main");
        assert_eq!(result["level"], 93);
        assert_eq!(result["route"], "software");
        assert_eq!(result["width"], 128);
        assert_eq!(result["height"], 96);
        assert_eq!(result["frames"], 3);
        assert_eq!(result["audio_tracks"], 2);
        assert!(result["video_bytes"].as_u64().is_some_and(|n| n > 0));
        assert!(result["audio_bytes"].as_u64().is_some_and(|n| n > 0));

        // The file reads back as a real MP4: one HEVC picture track at the
        // upscaled geometry and both soundtracks as AAC with their samples.
        let tracks = read_tracks(&output).expect("the output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!(video.codec, "hvc1");
        assert_eq!((video.width, video.height), (128, 96));
        assert_eq!(video.sizes.len(), 3);
        let sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
        assert_eq!(sounds.len(), 2);
        assert!(sounds.iter().all(|track| track.codec == "mp4a"));
        assert!(sounds.iter().all(|track| !track.sizes.is_empty()));
        let rates: Vec<u32> = sounds.iter().map(|track| track.sample_rate).collect();
        assert!(rates.contains(&48_000), "the stereo track keeps its rate");
        assert!(rates.contains(&44_100), "the mono track keeps its rate");

        // The product's own footage reader decodes the file end to end: the
        // pictures come back at the upscaled geometry and the sound comes
        // back louder than silence on both tracks.
        let round = crate::footage::read(&output).expect("the output reads as footage");
        assert_eq!((round.width, round.height), (128, 96));
        assert_eq!(round.frames.len(), 3);
        asserts_pattern(&round.frames);
        assert_eq!(round.audio.len(), 2);
        for sound in &round.audio {
            assert!(
                sound.samples.iter().any(|sample| sample.abs() > 0.01),
                "the decoded track {} is silent",
                sound.sample_rate
            );
        }
    }

    #[test]
    fn the_av1_profile_upscales_and_keeps_every_soundtrack() {
        let dir = scratch_dir("av1");
        let source = write_source(&dir, "av1");
        let output = dir.join("out-av1.mp4");
        let result = run(&source, &output, json!({"codec": "av1", "scale": 2}));

        assert_eq!(result["container"], "mp4");
        assert_eq!(result["codec"], "av1");
        assert_eq!(result["profile"], "av1 profile 0");
        assert_eq!(result["level"], 8);
        assert_eq!((result["width"].as_u64(), result["height"].as_u64()), (Some(128), Some(96)));
        assert_eq!(result["audio_tracks"], 2);

        let tracks = read_tracks(&output).expect("the output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!(video.codec, "av01");
        assert_eq!((video.width, video.height), (128, 96));
        assert_eq!(video.sizes.len(), 3);
        let sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
        assert_eq!(sounds.len(), 2);
        assert!(sounds.iter().all(|track| track.codec == "mp4a"));

        let round = crate::footage::read(&output).expect("the output reads as footage");
        assert_eq!((round.width, round.height), (128, 96));
        assert_eq!(round.frames.len(), 3);
        asserts_pattern(&round.frames);
        assert_eq!(round.audio.len(), 2);
    }

    #[test]
    fn mkv_outputs_write_real_matroska_for_hevc_and_av1() {
        let dir = scratch_dir("mkv");
        let source = write_source(&dir, "mkv");

        for (codec, name) in [("hevc", "out-hevc.mkv"), ("av1", "out-av1.mkv")] {
            let output = dir.join(name);
            let result = run(&source, &output, json!({"codec": codec, "scale": 2}));
            assert_eq!(result["container"], "mkv");
            assert_eq!(result["codec"], codec);
            assert_eq!(
                (result["width"].as_u64(), result["height"].as_u64()),
                (Some(128), Some(96))
            );

            // Must begin with the EBML magic header, never ISO-BMFF `ftyp`.
            let bytes = std::fs::read(&output).expect("mkv exists");
            assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3], "{name} must be EBML Matroska");
            assert!(
                !bytes.windows(4).take(64).any(|w| w == b"ftyp"),
                "{name} must never carry MP4 ftyp header"
            );

            // Round-trip through the native footage reader.
            let round = crate::footage::read(&output).expect("mkv reads back as footage");
            assert_eq!((round.width, round.height), (128, 96));
            assert_eq!(round.frames.len(), 3);
            asserts_pattern(&round.frames);
            assert_eq!(round.audio.len(), 2);
            for sound in &round.audio {
                assert!(
                    sound.samples.iter().any(|sample| sample.abs() > 0.01),
                    "decoded MKV track {} is silent",
                    sound.sample_rate
                );
            }
        }
    }

    #[test]
    fn unsupported_output_containers_are_refused_without_writing_a_file() {
        let dir = scratch_dir("bad-container");
        let source = write_source(&dir, "bad-container");
        for bad_name in ["out.webm", "out.avi", "out.mov", "out.wav", "out_no_ext"] {
            let output = dir.join(bad_name);
            let error = crate::engine_cli::operation(
                "hevc_av1_upscale_sr",
                &json!({
                    "source": source.display().to_string(),
                    "output": output.display().to_string(),
                    "codec": "hevc",
                })
                .to_string(),
            )
            .expect_err(&format!("{bad_name} must be refused"));
            assert!(
                error.contains(".mp4") && error.contains(".mkv"),
                "unexpected error for {bad_name}: {error}"
            );
            assert!(!output.exists(), "refused output {bad_name} must not be created");
        }
    }

    #[test]
    fn strict_validation_refuses_unknown_null_wrong_type_and_odd_dimensions() {
        let dir = scratch_dir("strict-val");
        let source = write_source(&dir, "strict-val");
        let output = dir.join("out.mp4");
        let base = |extra: Value| -> Result<Value, String> {
            let mut req = json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
            });
            for (k, v) in extra.as_object().unwrap() {
                req[k] = v.clone();
            }
            crate::engine_cli::operation("hevc_av1_upscale_sr", &req.to_string())
        };

        // Unknown field
        assert!(base(json!({"bogus": 1})).is_err());
        // Null and wrong types
        assert!(base(json!({"width": null})).is_err());
        assert!(base(json!({"height": "96"})).is_err());
        assert!(base(json!({"width": 128.5})).is_err());
        assert!(base(json!({"width": 0})).is_err());
        assert!(base(json!({"height": -16})).is_err());
        assert!(base(json!({"width": 127, "height": 96})).is_err());
        assert!(base(json!({"width": 128, "height": 95})).is_err());
        // Scale that computes odd dimensions (64 * 1.015625 = 65) — no silent rounding!
        assert!(base(json!({"scale": 1.015625})).is_err());
        // Single width whose aspect height is odd (68 * 48 / 64 = 51) — no silent rounding!
        assert!(base(json!({"width": 68})).is_err());
        assert!(base(json!({"scale": 0})).is_err());
        assert!(base(json!({"scale": -2.0})).is_err());
        assert!(base(json!({"scale": "2"})).is_err());
        assert!(base(json!({"codec": ""})).is_err());
        assert!(base(json!({"codec": null})).is_err());
        assert!(base(json!({"codec": 123})).is_err());
        assert!(base(json!({"denoise": "true"})).is_err());
        assert!(base(json!({"sharpen": null})).is_err());
        assert!(base(json!({"overwrite": "true"})).is_err());
        assert!(base(json!({"overwrite": null})).is_err());
        assert!(base(json!({"qp": -1})).is_err());
        assert!(base(json!({"qp": 52})).is_err());
        assert!(base(json!({"qp": 16.5})).is_err());
        assert!(base(json!({"bitrate_kbps": 0})).is_err());
        assert!(base(json!({"bitrate_kbps": -128})).is_err());
        assert!(base(json!({"bitrate_kbps": "128"})).is_err());
        assert!(base(json!({"backend": 123})).is_err());
        assert!(base(json!({"backend": "prog \"unclosed"})).is_err());
        assert!(base(json!({"weights": ""})).is_err());
        assert!(base(json!({"weights": null})).is_err());
        assert!(!output.exists(), "no output file may be created on validation failure");
    }

    #[test]
    fn an_explicit_width_keeps_the_source_aspect() {
        let dir = scratch_dir("width");
        let source = write_source(&dir, "width");
        let output = dir.join("out-width.mp4");
        let result = run(&source, &output, json!({"width": 96, "codec": "av1"}));
        assert_eq!(result["width"], 96);
        assert_eq!(result["height"], 72);
        let tracks = read_tracks(&output).expect("the output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!((video.width, video.height), (96, 72));
    }

    #[test]
    fn the_operation_refuses_a_profile_it_does_not_carry() {
        let dir = scratch_dir("refusal");
        let source = write_source(&dir, "refusal");
        let output = dir.join("out.mp4");
        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "codec": "vp9"
            })
            .to_string(),
        )
        .expect_err("vp9 is not a profile this operation carries");
        assert!(error.contains("vp9"), "{error}");
        assert!(!output.exists());
    }

    #[test]
    fn the_operation_refuses_a_source_that_carries_no_pictures() {
        let dir = scratch_dir("silent");
        let sound_only = dir.join("sound-only.wav");
        let track = Soundtrack::new(
            48_000,
            1,
            (0..4_800)
                .map(|i| (i as f32 / 4_800.0 * std::f32::consts::TAU).sin() * 0.4)
                .collect(),
        );
        crate::audio_mastering::write_wave(
            &sound_only,
            &track,
            crate::audio_mastering::WaveFormat::Float32,
        )
        .expect("the wav is written");
        let output = dir.join("out.mp4");
        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": sound_only.display().to_string(),
                "output": output.display().to_string()
            })
            .to_string(),
        )
        .expect_err("a sound-only source carries no pictures");
        assert!(error.contains("pictures"), "{error}");
        assert!(!output.exists());
    }

    #[test]
    fn an_existing_output_is_refused_unless_overwrite_is_explicit() {
        let dir = scratch_dir("overwrite");
        let source = write_source(&dir, "overwrite");
        let output = dir.join("out-overwrite.mp4");
        run(&source, &output, json!({"codec": "hevc", "scale": 2}));
        assert!(output.exists());

        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "codec": "hevc",
                "scale": 2
            })
            .to_string(),
        )
        .expect_err("the existing output must be refused without overwrite");
        assert!(
            error.contains("Refusing to overwrite existing output path"),
            "{error}"
        );

        let result = run(
            &source,
            &output,
            json!({"codec": "hevc", "scale": 2, "overwrite": true}),
        );
        assert_eq!(result["codec"], "hevc");
        let tracks = read_tracks(&output).expect("the replaced output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!((video.width, video.height), (128, 96));
    }

    #[test]
    fn parent_directory_traversal_is_refused_with_and_without_overwrite() {
        let dir = scratch_dir("traversal");
        let source = write_source(&dir, "traversal");
        let output = dir.join("..").join("out-traversal.mp4");
        for extra in [json!({}), json!({"overwrite": true})] {
            let mut req = json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "codec": "hevc",
            });
            for (k, v) in extra.as_object().unwrap() {
                req[k] = v.clone();
            }
            let error = crate::engine_cli::operation("hevc_av1_upscale_sr", &req.to_string())
                .expect_err("the '..' output must be refused");
            assert!(
                error.contains("parent directory traversal"),
                "{error}"
            );
        }
        assert!(!output.exists(), "the traversed output must not be created");

        let trav_source = dir.join("..").join("source-traversal.mkv");
        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": trav_source.display().to_string(),
                "output": dir.join("out-trav2.mp4").display().to_string(),
                "codec": "hevc",
            })
            .to_string(),
        )
        .expect_err("the '..' source must be refused");
        assert!(
            error.contains("parent directory traversal"),
            "{error}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn a_symlink_output_is_refused_unless_overwrite_is_explicit() {
        use std::os::unix::fs::symlink;
        let dir = scratch_dir("sym-out");
        let source = write_source(&dir, "sym-out");
        let victim = dir.join("victim.mp4");
        std::fs::write(&victim, b"sentinel").expect("the victim file is written");
        let output = dir.join("out-sym.mp4");
        symlink(&victim, &output).expect("the output symlink is created");

        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "codec": "hevc",
                "scale": 2
            })
            .to_string(),
        )
        .expect_err("the symlink output must be refused without overwrite");
        assert!(
            error.contains("Refusing to write through symbolic link output path"),
            "{error}"
        );
        assert_eq!(
            std::fs::read(&victim).expect("the victim still reads"),
            b"sentinel",
            "the symlink target must not be written through"
        );

        // With overwrite explicit the path is written through: the crash-safe
        // MP4 recorder replaces the link entry with the finished file, so the
        // contract is that the output path carries the upscaled picture.
        let result = run(
            &source,
            &output,
            json!({"codec": "hevc", "scale": 2, "overwrite": true}),
        );
        assert_eq!(result["codec"], "hevc");
        std::fs::symlink_metadata(&output).expect("the output path exists");
        let tracks = read_tracks(&output).expect("the output now carries the MP4");
        let video = tracks
            .iter()
            .find(|track| track.is_video())
            .expect("a picture track");
        assert_eq!((video.width, video.height), (128, 96));
    }

    #[test]
    #[cfg(unix)]
    fn a_symlink_source_is_refused() {
        use std::os::unix::fs::symlink;
        let dir = scratch_dir("sym-src");
        let source = write_source(&dir, "sym-src");
        let linked = dir.join("linked.mkv");
        symlink(&source, &linked).expect("the source symlink is created");
        let output = dir.join("out-sym-src.mp4");
        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": linked.display().to_string(),
                "output": output.display().to_string(),
                "codec": "hevc",
            })
            .to_string(),
        )
        .expect_err("the symlink source must be refused");
        assert!(
            error.contains("Refusing symbolic link source path"),
            "{error}"
        );
        assert!(!output.exists());
    }

    #[test]
    fn source_and_output_aliasing_is_refused_with_and_without_overwrite() {
        let dir = scratch_dir("alias");
        let source = write_source(&dir, "alias");
        for extra in [json!({}), json!({"overwrite": true})] {
            let mut req = json!({
                "source": source.display().to_string(),
                "output": source.display().to_string(),
                "codec": "hevc",
            });
            for (k, v) in extra.as_object().unwrap() {
                req[k] = v.clone();
            }
            let error = crate::engine_cli::operation("hevc_av1_upscale_sr", &req.to_string())
                .expect_err("the aliased output must be refused");
            assert!(
                error.contains("Refusing to overwrite source path with output"),
                "{error}"
            );
        }
        assert!(source.exists(), "the aliased source must survive");
    }

    #[test]
    fn a_directory_output_is_refused_even_with_overwrite() {
        let dir = scratch_dir("dir-out");
        let source = write_source(&dir, "dir-out");
        let output = dir.join("out-dir.mp4");
        std::fs::create_dir(&output).expect("the directory output is created");
        for (extra, expected) in [
            (json!({}), "Refusing to overwrite existing output path"),
            (json!({"overwrite": true}), "must not be a directory"),
        ] {
            let mut req = json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "codec": "hevc",
            });
            for (k, v) in extra.as_object().unwrap() {
                req[k] = v.clone();
            }
            let error = crate::engine_cli::operation("hevc_av1_upscale_sr", &req.to_string())
                .expect_err("the directory output must be refused");
            assert!(error.contains(expected), "{expected} not in {error}");
        }
    }
}
