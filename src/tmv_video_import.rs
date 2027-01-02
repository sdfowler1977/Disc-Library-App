//! Import, analysis, and conversion of 8088flex TMV video files (`.tmv`) into
//! supported Disc Library video and audio container formats.
//!
//! Decodes TMV character-cell graphics via the in-house 8x8 CGA character
//! generator and 16-color RGBI palette alongside the interleaved unsigned
//! 8-bit PCM audio track, preserving exact rational frame rate and A/V
//! synchronization. Video frame decoding and lossless FFV1 frame encoding run
//! across multiple CPU cores by default while honoring resource mode and
//! explicit worker settings. Writes stage into an exclusive sibling directory
//! and publish atomically so cancelled or failed imports never leave partial
//! files behind.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use disc_library::audio_codecs::AudioFormat;
use disc_library::tmv::{self, TmvContainer, TmvDecodedAudio};
use serde_json::{json, Map, Value};

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::disc::{Io, R};
use crate::media_pipeline::aac::{self, AacEncoder};
use crate::media_pipeline::color;
use crate::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
use crate::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth};
use crate::media_pipeline::profile::Colour;
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::{self, ResourceMode};

/// Registered operation identifier across CLI, served RPC, settings, and UI.
pub const NAME: &str = "tmv_video_import";

/// Published JSON schema for CLI, served RPC, and contract validation.
pub fn schema() -> Value {
    let path = json!({"type":"string","minLength":1});
    json!({
        "type":"object",
        "additionalProperties":false,
        "required":["source"],
        "properties":{
            "action":{"type":"string","enum":["convert","analyze"]},
            "source":path,
            "output":{"type":"string"},
            "format":{"type":"string","enum":[
                "auto","mkv","mp4","mov",
                "wav","flac","aiff","aifc","m4a","alac",
                "mp3","mp2","aac","ac3","ogg","opus"
            ]},
            "video_codec":{"type":"string","enum":["auto","h264_lossless","h264"]},
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "workers":{"type":"integer","minimum":0},
            "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
            "overwrite":{"type":"boolean"}
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputTarget {
    Mkv,
    Mp4,
    Mov,
    AudioOnly(AudioFormat),
}

impl OutputTarget {
    fn extension(self) -> &'static str {
        match self {
            Self::Mkv => "mkv",
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::AudioOnly(fmt) => fmt.extension(),
        }
    }

    fn is_video(self) -> bool {
        matches!(self, Self::Mkv | Self::Mp4 | Self::Mov)
    }

    fn parse_format(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mkv" => Ok(Self::Mkv),
            "mp4" | "m4v" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            other => AudioFormat::from_extension(other)
                .map(Self::AudioOnly)
                .ok_or_else(|| format!("Unsupported TMV output format '{raw}'")),
        }
    }

    fn resolve(output: &Path, explicit: Option<&str>) -> R<Self> {
        if let Some(raw) = explicit {
            return Self::parse_format(raw);
        }
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .ok_or_else(|| {
                format!(
                    "Output path {} has no file extension; specify an extension or format",
                    output.display()
                )
            })?;
        Self::parse_format(ext)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoCodecChoice {
    Auto,
    H264,
    H264Lossless,
}

impl VideoCodecChoice {
    fn parse(raw: &str) -> R<Self> {
        match raw {
            "auto" => Ok(Self::Auto),
            "h264" => Ok(Self::H264),
            "h264_lossless" => Ok(Self::H264Lossless),
            other => Err(format!("Unsupported TMV video_codec '{other}'")),
        }
    }

    fn resolve_for(self, target: OutputTarget) -> R<ResolvedVideoCodec> {
        match (self, target) {
            (Self::Auto, OutputTarget::Mkv) | (Self::H264Lossless, OutputTarget::Mkv | OutputTarget::Mp4 | OutputTarget::Mov) => {
                Ok(ResolvedVideoCodec::H264Lossless)
            }
            (Self::Auto, OutputTarget::Mp4 | OutputTarget::Mov) | (Self::H264, OutputTarget::Mkv | OutputTarget::Mp4 | OutputTarget::Mov) => {
                Ok(ResolvedVideoCodec::H264)
            }
            (_, OutputTarget::AudioOnly(_)) => Ok(ResolvedVideoCodec::None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedVideoCodec {
    H264,
    H264Lossless,
    None,
}

impl ResolvedVideoCodec {
    fn label(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::H264Lossless => "h264_lossless",
            Self::None => "none",
        }
    }
}

struct Settings {
    action: String,
    format: Option<String>,
    video_codec: VideoCodecChoice,
    bitrate_kbps: u32,
    overwrite: bool,
}

fn settings(x: &Value) -> R<Settings> {
    let action = x
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("convert")
        .to_owned();
    if !matches!(action.as_str(), "convert" | "analyze") {
        return Err(format!("Unknown TMV video import action '{action}'"));
    }
    let format = match x.get("format").and_then(Value::as_str) {
        None | Some("auto") => None,
        Some(raw) => {
            OutputTarget::parse_format(raw)?;
            Some(raw.to_ascii_lowercase())
        }
    };
    let video_codec = VideoCodecChoice::parse(
        x.get("video_codec")
            .and_then(Value::as_str)
            .unwrap_or("auto"),
    )?;
    let bitrate_kbps = u32::try_from(count(x, "bitrate_kbps")?)
        .map_err(|_| "Invalid bitrate_kbps for this host".to_owned())?;
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    Ok(Settings {
        action,
        format,
        video_codec,
        bitrate_kbps,
        overwrite,
    })
}

/// Suggest a default output filename beside the source `.tmv`.
pub fn output_name(source: &Path, format: Option<&str>) -> String {
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Video");
    let ext = format
        .filter(|f| !f.is_empty() && *f != "auto")
        .unwrap_or("mkv");
    format!("{stem}-tmv.{ext}")
}

/// Validate persisted defaults for this operation; paths and action travel per request.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in ["action", "source", "output"] {
        if values.contains_key(key) {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
    }
    crate::operation_contract::check(NAME, &Value::Object(values.clone()), true)?;
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == NAME)
        .ok_or("Missing TMV video import settings")?
        .2;
    let mut merged: Value = serde_json::from_str(defaults).map_err(|e| e.to_string())?;
    for (key, value) in values {
        if merged.get(key).is_none() {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
        merged[key] = value.clone();
    }
    settings(&merged).map(|_| ())
}

fn count(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("Invalid {key} for this host"))
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) {
        Err("Cancelled".into())
    } else {
        Ok(())
    }
}

fn path_field<'a>(x: &'a Value, key: &str) -> R<&'a Path> {
    let p = x[key]
        .as_str()
        .filter(|p| !p.trim().is_empty())
        .ok_or_else(|| format!("Provide {key}"))?;
    let p = Path::new(p);
    audio_io::refuse_parent_dir_segments(p, key)?;
    Ok(p)
}

/// Exclusive sibling directory so writes stage on the destination filesystem
/// and publish atomically.
struct Staging(PathBuf);

impl Staging {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).msg()?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".tmv-import-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&dir) {
                Ok(()) => {
                    return Ok(Self(
                        dir.join(output.file_name().ok_or("Missing output filename")?),
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn publish(&self, output: &Path, overwrite: bool, stop: &AtomicBool) -> R<()> {
        File::options()
            .write(true)
            .open(&self.0)
            .msg()?
            .sync_all()
            .msg()?;
        check(stop)?;
        if overwrite {
            fs::rename(&self.0, output).msg()
        } else {
            fs::hard_link(&self.0, output).msg()
        }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn bt709_colour() -> Colour {
    Colour {
        space: Some("bt709".into()),
        primaries: Some("bt709".into()),
        transfer: Some("bt709".into()),
        range: Some("tv".into()),
    }
}

/// Convert RGB24 frames to BT.709 YUV420p planes in parallel across CPU cores.
fn convert_yuv420p_parallel(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    workers: usize,
    stop: &AtomicBool,
) -> R<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>> {
    check(stop)?;
    let count = frames_rgb.len();
    let w_used = workers.max(1).min(count.max(1));
    let mut planes = vec![(Vec::new(), Vec::new(), Vec::new()); count];

    if w_used <= 1 || count <= 1 {
        for (rgb, dst) in frames_rgb.iter().zip(planes.iter_mut()) {
            check(stop)?;
            *dst = color::rgb24_to_yuv420p_bt709(rgb, width, height)?;
        }
        return Ok(planes);
    }

    let chunk_len = count.div_ceil(w_used);
    let mut errors: Vec<Result<(), String>> = Vec::with_capacity(w_used);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w_used);
        for (src_chunk, dst_chunk) in frames_rgb
            .chunks(chunk_len)
            .zip(planes.chunks_mut(chunk_len))
        {
            handles.push(scope.spawn(move || -> R<()> {
                for (rgb, dst) in src_chunk.iter().zip(dst_chunk.iter_mut()) {
                    check(stop)?;
                    *dst = color::rgb24_to_yuv420p_bt709(rgb, width, height)?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(r) => errors.push(r),
                Err(_) => errors.push(Err("YUV420p conversion worker panicked".into())),
            }
        }
    });
    for err in errors {
        err?;
    }
    Ok(planes)
}

fn build_h264_encoder(
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    bitrate_kbps: u32,
    lossless: bool,
) -> R<RealH264Encoder> {
    if width < 16 || height < 16 {
        return Err(format!(
            "H.264 video output requires dimensions of at least 16x16 pixels (source is {width}x{height})"
        ));
    }
    let target_kbps = if bitrate_kbps > 0 {
        bitrate_kbps
    } else {
        // Generous default bitrate for crisp CGA text-mode edges.
        let pixels = (width * height) as u64;
        ((pixels * 12) / 1000).clamp(500, 12_000) as u32
    };
    let mut cfg = H264EncoderConfig::new_rational(width, height, fps_num, fps_den, target_kbps);
    cfg.color_primaries = Some(1);
    cfg.transfer_characteristics = Some(1);
    cfg.matrix_coefficients = Some(1);
    cfg.full_range = false;
    cfg.b_frames = 0;
    if lossless {
        cfg.rate_control = RateControlMode::Lossless;
        cfg.all_intra = true;
        cfg.keyframe_interval = 1;
    }
    Ok(RealH264Encoder::with_config(cfg))
}

fn write_mkv_tmv(
    staged: &Path,
    container: &TmvContainer,
    frames_rgb: &[Vec<u8>],
    audio: &TmvDecodedAudio,
    codec: ResolvedVideoCodec,
    bitrate_kbps: u32,
    workers: usize,
    stop: &AtomicBool,
) -> R<(&'static str, &'static str, u32)> {
    let width = container.header.width() as usize;
    let height = container.header.height() as usize;
    let (fps_num, fps_den) = container.header.frame_rate_rational();
    let default_duration_ns = container.header.frame_duration_ns();
    let colour = bt709_colour();

    let (video_codec_id, video_private, video_packets): (&str, Vec<u8>, Vec<(Vec<u8>, bool)>) =
        match codec {
            ResolvedVideoCodec::H264 | ResolvedVideoCodec::H264Lossless => {
                let lossless = codec == ResolvedVideoCodec::H264Lossless;
                let planes = convert_yuv420p_parallel(frames_rgb, width, height, workers, stop)?;
                let mut enc =
                    build_h264_encoder(width, height, fps_num, fps_den, bitrate_kbps, lossless)?;
                let avcc = enc.avcc_record();
                let topo = crate::media_pipeline::active_topology(false);
                let mut packets = Vec::with_capacity(planes.len());
                for (span, (y, u, v)) in container.frames.iter().zip(planes.iter()) {
                    check(stop)?;
                    let (coded, _) =
                        enc.encode_yuv420p(&topo, y, u, v, span.pts_us, span.index == 0);
                    packets.push((coded.avcc_sample, coded.keyframe));
                }
                ("V_MPEG4/ISO/AVC", avcc, packets)
            }
            ResolvedVideoCodec::None => {
                return Err("Internal error: MKV requires a video codec".into());
            }
        };

    let tracks = vec![
        MkvTrackSpec {
            track_number: 1,
            codec_id: video_codec_id.to_owned(),
            codec_private: video_private,
            language: *b"und",
            name: String::new(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: container.header.width(),
                height: container.header.height(),
                default_duration_ns,
                colour,
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_PCM/INT/LIT".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: String::new(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: audio.sample_rate,
                channels: audio.channels,
            },
        },
    ];

    let file = File::create(staged).map_err(|e| format!("Create staged MKV: {e}"))?;
    let mut writer =
        MkvWriter::create_with_options(file, "", &tracks, &[(2, 16)], &[], &[], "matroska")?;

    // Interleave each video frame with its synchronized audio chunk at the
    // exact same presentation timestamp so players keep lockstep A/V sync.
    let audio_chunk_samples = usize::from(container.header.audio_chunk_size);
    let mut pcm_bytes = Vec::with_capacity(audio_chunk_samples * 2);
    for (frame_idx, (span, (v_data, keyframe))) in container
        .frames
        .iter()
        .zip(video_packets.iter())
        .enumerate()
    {
        check(stop)?;
        writer.write_block(1, span.pts_ms, *keyframe, v_data)?;
        let a_start = frame_idx * audio_chunk_samples;
        let a_end = a_start + audio_chunk_samples;
        pcm_bytes.clear();
        for &sample in &audio.pcm_i16[a_start..a_end] {
            pcm_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        writer.write_block(2, span.pts_ms, true, &pcm_bytes)?;
    }

    writer.finish(Some(container.duration_ms()))?;
    Ok((codec.label(), "pcm_s16le", audio.sample_rate))
}

fn write_mp4_mov_tmv(
    staged: &Path,
    target: OutputTarget,
    container: &TmvContainer,
    frames_rgb: &[Vec<u8>],
    audio: &TmvDecodedAudio,
    codec: ResolvedVideoCodec,
    bitrate_kbps: u32,
    workers: usize,
    stop: &AtomicBool,
) -> R<(&'static str, &'static str, u32)> {
    let width = container.header.width() as usize;
    let height = container.header.height() as usize;
    let (fps_num, fps_den) = container.header.frame_rate_rational();
    let fps_rounded = ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den))
        .clamp(1, u64::from(u32::MAX)) as u32;
    let lossless = codec == ResolvedVideoCodec::H264Lossless;

    let planes = convert_yuv420p_parallel(frames_rgb, width, height, workers, stop)?;
    let mut enc = build_h264_encoder(width, height, fps_num, fps_den, bitrate_kbps, lossless)?;
    let avcc = enc.avcc_record();
    let topo = crate::media_pipeline::active_topology(false);

    let mut writer = Mp4Writer::create_exclusive(
        staged,
        container.header.width(),
        container.header.height(),
        fps_rounded,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_brand(if target == OutputTarget::Mov {
        Mp4Brand::QuickTime
    } else {
        Mp4Brand::Isom
    });
    writer.set_picture_rate(fps_num, fps_den)?;
    writer.set_color_info(1, 1, 1, false);
    writer.set_video_config(avcc);

    let (audio_codec_label, output_sample_rate) = if target == OutputTarget::Mov {
        let track = writer.add_audio(AudioTrackSpec::pcm(
            "",
            *b"und",
            audio.sample_rate,
            audio.channels,
            PcmDepth::Bits16,
        ));
        for (span, (y, u, v)) in container.frames.iter().zip(planes.iter()) {
            check(stop)?;
            let (coded, _) = enc.encode_yuv420p(&topo, y, u, v, span.pts_us, span.index == 0);
            writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
        }
        writer.write_pcm_samples(track, &audio.samples_f32)?;
        ("pcm_s16le", audio.sample_rate)
    } else {
        let aac_rate = AacEncoder::nearest_sample_rate(audio.sample_rate);
        let aac_kbps = if bitrate_kbps > 0 {
            (bitrate_kbps / 8).clamp(64, 320)
        } else {
            160
        };
        let aac_enc = AacEncoder::new(aac_rate, audio.channels, aac_kbps);
        let track = writer.add_audio(AudioTrackSpec::aac(
            "",
            *b"und",
            aac_enc.sample_rate,
            aac_enc.channels,
            aac_enc.audio_specific_config(),
        ));
        for (span, (y, u, v)) in container.frames.iter().zip(planes.iter()) {
            check(stop)?;
            let (coded, _) = enc.encode_yuv420p(&topo, y, u, v, span.pts_us, span.index == 0);
            writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
        }
        let mut pcm = audio.pcm_i16.clone();
        if aac_enc.sample_rate != audio.sample_rate {
            pcm = aac::resample_pcm_i16(
                &pcm,
                usize::from(audio.channels),
                audio.sample_rate,
                aac_enc.sample_rate,
            );
        }
        let ch = usize::from(audio.channels);
        let frame_len = 1024 * ch;
        let padded = (pcm.len() + frame_len).div_ceil(frame_len) * frame_len;
        pcm.resize(padded, 0);
        for sample in aac_enc.encode_pcm(&pcm, 0) {
            check(stop)?;
            writer.set_audio_frame_samples(track, sample.samples_per_channel as u32);
            writer.write_audio_sample(track, &sample.data)?;
        }
        ("aac", aac_enc.sample_rate)
    };

    writer.finish()?;
    Ok((codec.label(), audio_codec_label, output_sample_rate))
}

/// Shared conversion entry point usable by `--convert` for TMV video outputs
/// (`.mkv`, `.mp4`, `.mov`).
pub fn convert_tmv_file(
    source: &Path,
    output: &Path,
    video_codec_hint: Option<&str>,
    bitrate_kbps: u32,
    workers: usize,
    stop: &AtomicBool,
) -> R<(String, u64, usize)> {
    let bytes = crate::conversion_resources::read(source)?;
    let container = tmv::parse(&bytes)?;
    let target = OutputTarget::resolve(output, None)?;
    if !target.is_video() {
        return Err("convert_tmv_file expects a video container destination (.mkv, .mp4, .mov)".into());
    }
    let choice = match video_codec_hint {
        Some(raw) if !raw.trim().is_empty() => VideoCodecChoice::parse(raw)?,
        _ => VideoCodecChoice::Auto,
    };
    let resolved_codec = choice.resolve_for(target)?;
    let (frames_rgb, workers_used) =
        tmv::decode_frames_rgb24_parallel(&bytes, &container, workers, Some(stop))?;
    let audio = tmv::decode_audio(&bytes, &container, Some(stop))?;
    let (v_label, a_label, out_sr) = match target {
        OutputTarget::Mkv => write_mkv_tmv(
            output,
            &container,
            &frames_rgb,
            &audio,
            resolved_codec,
            bitrate_kbps,
            workers_used,
            stop,
        )?,
        OutputTarget::Mp4 | OutputTarget::Mov => write_mp4_mov_tmv(
            output,
            target,
            &container,
            &frames_rgb,
            &audio,
            resolved_codec,
            bitrate_kbps,
            workers_used,
            stop,
        )?,
        OutputTarget::AudioOnly(_) => unreachable!(),
    };
    let summary = format!(
        "Converted TMV ({}x{}, {} frames, {:.3} fps, {} Hz {} ch) -> {} ({v_label} + {a_label} @ {out_sr} Hz)",
        container.header.width(),
        container.header.height(),
        container.frame_count(),
        container.header.frame_rate_fps(),
        audio.sample_rate,
        audio.channels,
        target.extension().to_uppercase(),
    );
    Ok((summary, container.frame_count() as u64, workers_used))
}

/// Analyze or convert one TMV file across CLI, served RPC, and Operations UI.
pub fn operation(x: &Value, stop: &AtomicBool) -> R<Value> {
    let started = Instant::now();
    check(stop)?;
    crate::operation_contract::check(NAME, x, false)?;
    let source = path_field(x, "source")?;
    let cfg = settings(x)?;

    let metadata = source
        .metadata()
        .map_err(|e| format!("Cannot read source {}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err("Source must be a media file".into());
    }

    let mut budget = memory_budget::effective_config();
    if let Some(mode) = x["resource_mode"]
        .as_str()
        .and_then(ResourceMode::parse_strict)
    {
        budget.mode = mode;
    }
    let _local = memory_budget::enter_local_config(budget);
    let limits = budget
        .to_policy(memory_budget::measure_system())
        .runtime_limits();
    let requested = count(x, "workers")?;
    let workers = match requested {
        0 if budget.mode.is_yolo() => limits.cpu_cores,
        0 => limits.parallel_encodes.max(limits.cpu_cores.min(8)),
        n => n,
    };

    let mut bytes = Vec::new();
    File::open(source)
        .msg()?
        .read_to_end(&mut bytes)
        .msg()?;
    if !tmv::looks_like_tmv(&bytes) {
        return Err("Source is not a TMV video file (missing TMAV signature)".into());
    }

    if cfg.action == "analyze" {
        if let Some(out) = x.get("output").and_then(Value::as_str) {
            if !out.trim().is_empty() {
                return Err("TMV analysis does not accept an output path".into());
            }
        }
        let report = tmv::analyze(&bytes, workers, Some(stop))?;
        return Ok(json!({
            "operation": NAME,
            "action": "analyze",
            "source": source,
            "container": "tmv",
            "video_codec": "tmv_cga",
            "audio_codec": "pcm_u8",
            "width": report.header.width(),
            "height": report.header.height(),
            "char_cols": report.header.char_cols,
            "char_rows": report.header.char_rows,
            "compression_method": report.header.compression_method,
            "features": report.header.features,
            "padding": report.header.has_padding(),
            "stereo": report.header.is_stereo(),
            "channels": report.header.channels(),
            "sample_rate": report.header.sample_rate,
            "audio_chunk_size": report.header.audio_chunk_size,
            "audio_samples_per_frame": report.header.audio_samples_per_frame(),
            "frames": report.frame_count,
            "total_audio_samples": report.total_audio_samples,
            "fps_num": report.fps_num,
            "fps_den": report.fps_den,
            "fps": (report.fps * 1000.0).round() / 1000.0,
            "duration_ms": report.duration_ms,
            "video_duration_ms": report.video_duration_ms,
            "audio_duration_ms": report.audio_duration_ms,
            "av_sync_delta_ms": report.av_sync_delta_ms,
            "unique_glyphs_used": report.unique_glyphs_used,
            "unique_colors_used": report.unique_colors_used,
            "audio_peak_dbfs": report.audio_peak_dbfs,
            "audio_rms_dbfs": report.audio_rms_dbfs,
            "first_frame_sha256": report.first_frame_sha256,
            "audio_sha256": report.audio_sha256,
            "requested_workers": requested,
            "workers": report.workers_used,
            "resource_mode": budget.mode.key(),
            "elapsed_ms": started.elapsed().as_millis() as u64
        }));
    }

    // Conversion path.
    let output = path_field(x, "output")?;
    let target = OutputTarget::resolve(output, cfg.format.as_deref())?;
    let resolved_codec = cfg.video_codec.resolve_for(target)?;

    if let OutputTarget::AudioOnly(audio_fmt) = target {
        if cfg.bitrate_kbps != 0 && !audio_fmt.uses_lossy_bitrate() {
            return Err("Lossless audio output does not accept bitrate_kbps".into());
        }
    }

    if let Ok(existing) = output.symlink_metadata() {
        if !cfg.overwrite || !existing.is_file() {
            return Err(format!("Output already exists: {}", output.display()));
        }
        if source.canonicalize().msg()? == output.canonicalize().msg()? {
            return Err("Output must differ from source".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (metadata.dev(), metadata.ino()) == (existing.dev(), existing.ino()) {
                return Err("Output aliases the source".into());
            }
        }
    }

    let container = tmv::parse(&bytes)?;
    check(stop)?;
    let audio = tmv::decode_audio(&bytes, &container, Some(stop))?;
    let stage = Staging::new(output)?;

    let (output_video_codec, output_audio_codec, output_sample_rate, workers_used) = match target {
        OutputTarget::Mkv => {
            let (frames_rgb, w_used) =
                tmv::decode_frames_rgb24_parallel(&bytes, &container, workers, Some(stop))?;
            let (vc, ac, sr) = write_mkv_tmv(
                &stage.0,
                &container,
                &frames_rgb,
                &audio,
                resolved_codec,
                cfg.bitrate_kbps,
                w_used,
                stop,
            )?;
            (vc, ac, sr, w_used)
        }
        OutputTarget::Mp4 | OutputTarget::Mov => {
            let (frames_rgb, w_used) =
                tmv::decode_frames_rgb24_parallel(&bytes, &container, workers, Some(stop))?;
            let (vc, ac, sr) = write_mp4_mov_tmv(
                &stage.0,
                target,
                &container,
                &frames_rgb,
                &audio,
                resolved_codec,
                cfg.bitrate_kbps,
                w_used,
                stop,
            )?;
            (vc, ac, sr, w_used)
        }
        OutputTarget::AudioOnly(audio_fmt) => {
            let mut soundtrack = Soundtrack::new(
                audio.sample_rate,
                usize::from(audio.channels),
                audio.samples_f32.clone(),
            );
            soundtrack.source_pcm_bits = Some(8);
            let program = MediaProgram::audio_only(vec![soundtrack]);
            let receipt = audio_io::write_media(
                &stage.0,
                &program,
                Some(audio_fmt.extension()),
                cfg.bitrate_kbps,
            )?;
            ("none", receipt.format.extension(), audio.sample_rate, 1)
        }
    };

    stage.publish(output, cfg.overwrite, stop)?;
    let (fps_num, fps_den) = container.header.frame_rate_rational();
    let video_secs = container.video_duration_seconds();
    let audio_secs = container.duration_seconds();
    let av_sync_delta_ms = ((video_secs - audio_secs) * 1000.0 * 1000.0).round() / 1000.0;

    Ok(json!({
        "operation": NAME,
        "action": "convert",
        "source": source,
        "output": output,
        "format": target.extension(),
        "video_codec": output_video_codec,
        "audio_codec": output_audio_codec,
        "width": container.header.width(),
        "height": container.header.height(),
        "char_cols": container.header.char_cols,
        "char_rows": container.header.char_rows,
        "padding": container.header.has_padding(),
        "stereo": container.header.is_stereo(),
        "channels": audio.channels,
        "sample_rate": audio.sample_rate,
        "output_sample_rate": output_sample_rate,
        "frames": container.frame_count(),
        "total_audio_samples": container.total_audio_samples,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps": (container.header.frame_rate_fps() * 1000.0).round() / 1000.0,
        "duration_ms": container.duration_ms(),
        "video_duration_ms": (video_secs * 1000.0).round() as u64,
        "audio_duration_ms": container.duration_ms(),
        "av_sync_delta_ms": av_sync_delta_ms,
        "bitrate_kbps": cfg.bitrate_kbps,
        "requested_workers": requested,
        "workers": workers_used,
        "resource_mode": budget.mode.key(),
        "elapsed_ms": started.elapsed().as_millis() as u64
    }))
}
