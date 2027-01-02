// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! File operation shared by the operations panel, the command line, and served
//! requests: analyze and import Amiga CDXL video streams into supported video
//! or audio containers while preserving frame timing and interleaved PCM audio.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use disc_library::audio_codecs::{alac, flac, resample_f32, AudioFormat, PcmTrack};
use disc_library::cdxl::{self, Container, DecodedCdxl};
use disc_library::media_organizer::{probe_magic, MediaSignature};
use serde_json::{json, Map, Value};

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::disc::{Io, R};
use crate::media_pipeline::{
    aac::AacEncoder,
    active_topology, color, containers,
    h264::RealH264Encoder,
    mkv::{self, MkvAudioTrack, MkvPacket, MkvVideoTrack},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::MediaTags,
};
use crate::memory_budget::{self, ResourceMode};

/// Registered operation name.
pub const NAME: &str = "cdxl_video_import";

const SUPPORTED_FORMATS: &[&str] = &[
    "auto", "mp4", "mov", "mkv", "avi", "wav", "flac", "aiff", "aifc", "m4a", "alac", "mp3",
    "mp2", "aac", "ac3", "ogg", "opus",
];

/// Published JSON schema for CLI, served RPC, and settings validation.
pub fn schema() -> Value {
    let path = json!({"type":"string","minLength":1});
    json!({
        "type":"object",
        "additionalProperties":false,
        "required":["source"],
        "properties":{
            "action":{"type":"string","enum":["render","analyze"]},
            "source":path,
            "output":path,
            "format":{"type":"string","enum":SUPPORTED_FORMATS},
            "sample_rate":{"type":"integer","minimum":0,"maximum":384_000},
            "fps":{"type":"number","minimum":0.0,"maximum":1000.0},
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "workers":{"type":"integer","minimum":0},
            "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
            "overwrite":{"type":"boolean"}
        }
    })
}

/// Default output filename beside `source` when the UI chooses an output folder.
pub fn output_name(source: &Path, format: &str) -> String {
    let stem = source
        .file_stem()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("Video");
    let normalized = format.trim().to_ascii_lowercase();
    let ext = match normalized.as_str() {
        "" | "auto" => "mp4",
        other if SUPPORTED_FORMATS.contains(&other) => other,
        _ => "mp4",
    };
    format!("{stem}-cdxl.{ext}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputTarget {
    Mp4,
    Mov,
    Mkv,
    Avi,
    Audio(AudioFormat),
}

impl OutputTarget {
    fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::Avi => "avi",
            Self::Audio(fmt) => fmt.extension(),
        }
    }

    fn resolve(output: &Path, format_opt: Option<&str>) -> R<Self> {
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| !e.is_empty())
            .ok_or_else(|| format!("Output path {} must carry a file extension", output.display()))?;
        let chosen = match format_opt.map(|s| s.trim().to_ascii_lowercase()) {
            None => ext.clone(),
            Some(ref s) if s.is_empty() || s == "auto" => ext.clone(),
            Some(explicit) => {
                let normalized_ext = match ext.as_str() {
                    "wave" => "wav",
                    "aif" => "aiff",
                    "oga" => "ogg",
                    "m4v" => "mp4",
                    other => other,
                };
                if explicit != normalized_ext {
                    return Err(format!(
                        "Requested format '{explicit}' does not match output extension '.{ext}'"
                    ));
                }
                explicit
            }
        };
        match chosen.as_str() {
            "mp4" | "m4v" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            "mkv" => Ok(Self::Mkv),
            "avi" => Ok(Self::Avi),
            other => {
                let fmt = AudioFormat::from_extension(other).ok_or_else(|| {
                    format!(
                        "Unsupported CDXL output format '{other}'; supported formats are mp4, mov, mkv, avi, wav, flac, aiff, aifc, m4a, alac, mp3, mp2, aac, ac3, ogg, opus"
                    )
                })?;
                if matches!(fmt, AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::Mkv) {
                    unreachable!("video containers matched above");
                }
                Ok(Self::Audio(fmt))
            }
        }
    }
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) {
        Err("Cancelled".into())
    } else {
        Ok(())
    }
}

fn count_usize(input: &Value, key: &str, default: usize) -> R<usize> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("{key} must be a non-negative whole number")),
    }
}

fn count_u32(input: &Value, key: &str, default: u32) -> R<u32> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("{key} must be an unsigned 32-bit whole number")),
    }
}

fn parse_fps(input: &Value) -> R<Option<f64>> {
    match input.get("fps") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| "fps must be a non-negative number".to_string())?;
            if !f.is_finite() || f < 0.0 || f > 1000.0 {
                return Err("fps must be finite and between 0 and 1000".into());
            }
            Ok((f > 0.0).then_some(f))
        }
    }
}

fn parse_format(input: &Value) -> R<Option<String>> {
    match input.get("format") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let raw = v
                .as_str()
                .ok_or_else(|| "format must be a string".to_string())?
                .trim()
                .to_ascii_lowercase();
            if raw.is_empty() || raw == "auto" {
                Ok(None)
            } else if SUPPORTED_FORMATS.contains(&raw.as_str()) {
                Ok(Some(raw))
            } else {
                Err(format!("Unsupported format '{raw}'"))
            }
        }
    }
}

fn resource_mode(input: &Value) -> R<ResourceMode> {
    match input.get("resource_mode").and_then(Value::as_str) {
        None | Some("") | Some("auto") => Ok(memory_budget::effective_config().mode),
        Some(mode) => ResourceMode::parse_strict(mode)
            .ok_or_else(|| format!("Invalid resource_mode '{mode}'")),
    }
}

/// Reject saved defaults that the operation cannot honor.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for forbidden in ["source", "output", "action", "overwrite"] {
        if values.contains_key(forbidden) {
            return Err(format!(
                "Provide {forbidden} with the operation, not as a saved default"
            ));
        }
    }
    let obj = Value::Object(values.clone());
    let _ = parse_format(&obj)?;
    let sr = count_u32(&obj, "sample_rate", 0)?;
    if sr > 384_000 {
        return Err("sample_rate must be at most 384000 Hz".into());
    }
    let _ = parse_fps(&obj)?;
    let _ = count_u32(&obj, "bitrate_kbps", 0)?;
    let _ = count_usize(&obj, "workers", 0)?;
    let _ = resource_mode(&obj)?;
    for key in values.keys() {
        if !matches!(
            key.as_str(),
            "format" | "sample_rate" | "fps" | "bitrate_kbps" | "workers" | "resource_mode"
        ) {
            return Err(format!("Unknown cdxl_video_import default setting '{key}'"));
        }
    }
    Ok(())
}

/// Exclusive sibling directory for atomic staged publication.
struct Staging(PathBuf);

impl Staging {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).msg()?;
        let file_name = output.file_name().ok_or("Missing output filename")?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".cdxl-import-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir.join(file_name))),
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
            disc_os_ffi::fs::atomic_move_no_replace(&self.0, output).msg()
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

fn validate_output_path(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    audio_io::refuse_parent_dir_segments(output, "output")?;
    if source == output {
        return Err("Output must differ from the source".into());
    }
    match output.symlink_metadata() {
        Ok(meta) => {
            if !meta.is_file() || !overwrite {
                return Err(format!(
                    "Output already exists or is not a regular file: {}",
                    output.display()
                ));
            }
            if disc_os_ffi::fs::same_file_identity(source, output) {
                return Err("Source and output must be different files".into());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    Ok(())
}

fn build_soundtrack(decoded: &DecodedCdxl) -> Option<Soundtrack> {
    if decoded.audio_samples.is_empty() || decoded.audio_channels == 0 {
        return None;
    }
    let mut track = Soundtrack::new(
        decoded.timing.sample_rate,
        decoded.audio_channels,
        decoded.audio_samples.clone(),
    );
    track.source_pcm_bits = Some(8);
    track.name = "CDXL PCM".to_owned();
    Some(track)
}

fn encode_h264_frames(
    decoded: &DecodedCdxl,
    bitrate_kbps: u32,
    stop: &AtomicBool,
) -> R<(Vec<u8>, Vec<Vec<u8>>, Vec<bool>)> {
    if decoded.width < 16
        || decoded.height < 16
        || decoded.width % 2 != 0
        || decoded.height % 2 != 0
    {
        return Err(format!(
            "H.264 container output requires even dimensions of at least 16x16 pixels (source is {}x{}); use .avi for lossless arbitrary-dimension RGB24 output",
            decoded.width, decoded.height
        ));
    }
    let fps_int = ((f64::from(decoded.timing.fps.0.max(1))
        / f64::from(decoded.timing.fps.1.max(1)))
    .round()
    .clamp(1.0, 240.0)) as u32;
    let video_bitrate = if bitrate_kbps == 0 {
        4000
    } else {
        bitrate_kbps
    };
    let mut encoder = RealH264Encoder::new(decoded.width, decoded.height, fps_int, video_bitrate);
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let mut samples = Vec::with_capacity(decoded.frames.len());
    let mut keyframes = Vec::with_capacity(decoded.frames.len());
    let mut pts_ticks = 0u128;
    let timescale = u128::from(decoded.timing.timescale.max(1));

    for (idx, rgb) in decoded.frames.iter().enumerate() {
        check(stop)?;
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, decoded.width, decoded.height)?;
        let time_us = ((pts_ticks * 1_000_000) / timescale) as u64;
        let (encoded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, time_us, idx == 0);
        samples.push(encoded.avcc_sample);
        keyframes.push(encoded.keyframe);
        let dur = decoded
            .timing
            .frame_durations
            .get(idx)
            .copied()
            .unwrap_or(1);
        pts_ticks = pts_ticks.saturating_add(u128::from(dur));
    }

    Ok((encoder.avcc_record(), samples, keyframes))
}

fn write_isobmff_video(
    staged: &Path,
    brand: Mp4Brand,
    prefer_alac: bool,
    decoded: &DecodedCdxl,
    sound: Option<&Soundtrack>,
    bitrate_kbps: u32,
    stop: &AtomicBool,
) -> R<()> {
    let (avcc, samples, keyframes) = encode_h264_frames(decoded, bitrate_kbps, stop)?;
    let fps_int = ((f64::from(decoded.timing.fps.0.max(1))
        / f64::from(decoded.timing.fps.1.max(1)))
    .round()
    .clamp(1.0, 240.0)) as u32;
    let mut writer = Mp4Writer::create(
        staged,
        decoded.width as u32,
        decoded.height as u32,
        fps_int,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_yolo(memory_budget::effective_config().mode.is_yolo())?;
    writer.set_brand(brand);
    writer.set_video_codec(*b"avc1", *b"avcC", avcc);
    let first_delta = decoded
        .timing
        .frame_durations
        .first()
        .copied()
        .unwrap_or(1)
        .max(1);
    writer.set_picture_rate(decoded.timing.timescale.max(1), first_delta)?;
    for (sample, &kf) in samples.iter().zip(keyframes.iter()) {
        check(stop)?;
        writer.write_video_sample(sample, kf)?;
    }
    writer.set_video_durations(&decoded.timing.frame_durations)?;

    if let Some(tr) = sound {
        check(stop)?;
        if prefer_alac {
            let pcm = PcmTrack {
                sample_rate: tr.sample_rate,
                channels: tr.channels,
                samples: tr.samples.clone(),
                language: tr.language,
                name: tr.name.clone(),
            };
            let (cookie, packets) = alac::encode_alac_packets(&pcm)?;
            let idx = writer.add_audio(AudioTrackSpec::alac(
                &tr.name,
                tr.language,
                tr.sample_rate,
                tr.channels as u16,
                cookie,
            ));
            for (pkt, frame_samples) in packets {
                writer.write_audio_sample_with_duration(idx, &pkt, frame_samples.max(1))?;
            }
        } else {
            let rate = AacEncoder::nearest_sample_rate(tr.sample_rate);
            let pcm = if rate != tr.sample_rate {
                resample_f32(&tr.samples, tr.channels, tr.sample_rate, rate)
            } else {
                tr.samples.clone()
            };
            let audio_br = (tr.channels as u32 * 96).max(128);
            let enc = AacEncoder::new(rate, tr.channels as u16, audio_br);
            let asc = enc.audio_specific_config();
            let idx = writer.add_audio(AudioTrackSpec::aac(
                &tr.name,
                tr.language,
                rate,
                tr.channels as u16,
                asc,
            ));
            writer.set_audio_frame_samples(idx, 1024);
            for frame in enc.encode_pcm_f32(&pcm, 0) {
                writer.write_audio_sample(idx, &frame.data)?;
            }
        }
    }

    check(stop)?;
    writer.finish()
}

fn write_mkv_video(
    staged: &Path,
    decoded: &DecodedCdxl,
    sound: Option<&Soundtrack>,
    bitrate_kbps: u32,
    stop: &AtomicBool,
) -> R<()> {
    let (avcc, samples, keyframes) = encode_h264_frames(decoded, bitrate_kbps, stop)?;
    let timescale = u128::from(decoded.timing.timescale.max(1));
    let mut packets = Vec::with_capacity(samples.len());
    let mut acc_ticks = 0u128;
    for (idx, data) in samples.into_iter().enumerate() {
        let dur_ticks = u128::from(
            decoded
                .timing
                .frame_durations
                .get(idx)
                .copied()
                .unwrap_or(1)
                .max(1),
        );
        let ts_ms = ((acc_ticks * 1000 + timescale / 2) / timescale) as u64;
        let next_ms = (((acc_ticks + dur_ticks) * 1000 + timescale / 2) / timescale) as u64;
        let dur_ms = next_ms.saturating_sub(ts_ms).max(1);
        acc_ticks = acc_ticks.saturating_add(dur_ticks);
        packets.push(MkvPacket {
            timestamp_ms: ts_ms,
            duration_ms: dur_ms,
            keyframe: keyframes.get(idx).copied().unwrap_or(idx == 0),
            data,
        });
    }
    let video = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        codec_private: avcc,
        width: decoded.width as u32,
        height: decoded.height as u32,
        fps: decoded.timing.fps,
        packets,
    };

    let mut audio_tracks = Vec::new();
    if let Some(tr) = sound {
        check(stop)?;
        let pcm = PcmTrack {
            sample_rate: tr.sample_rate,
            channels: tr.channels,
            samples: tr.samples.clone(),
            language: tr.language,
            name: tr.name.clone(),
        };
        let (codec_private, frames) = flac::encode_flac_packets(&pcm)?;
        let rate = u64::from(tr.sample_rate.max(1));
        let mut sample_pos = 0u64;
        let mut apkts = Vec::with_capacity(frames.len());
        for (frame_bytes, frame_samples) in frames {
            let ts_ms = (sample_pos.saturating_mul(1000)) / rate;
            let dur_ms = ((u64::from(frame_samples).saturating_mul(1000)) / rate).max(1);
            sample_pos = sample_pos.saturating_add(u64::from(frame_samples));
            apkts.push(MkvPacket {
                timestamp_ms: ts_ms,
                duration_ms: dur_ms,
                keyframe: true,
                data: frame_bytes,
            });
        }
        audio_tracks.push(MkvAudioTrack {
            codec_id: "A_FLAC".to_owned(),
            codec_private,
            sample_rate: tr.sample_rate,
            channels: tr.channels,
            bit_depth: 16,
            language: tr.language,
            name: tr.name.clone(),
            default_track: true,
            codec_delay_ns: 0,
            packets: apkts,
        });
    }

    check(stop)?;
    mkv::write_mkv(staged, Some(&video), &audio_tracks)
}

fn write_avi_video(
    staged: &Path,
    decoded: &DecodedCdxl,
    sound: Option<&Soundtrack>,
    stop: &AtomicBool,
) -> R<()> {
    let row = decoded.width * 3;
    let stride = row.next_multiple_of(4);
    let mut bgr_frames = Vec::with_capacity(decoded.frames.len());
    for rgb in &decoded.frames {
        check(stop)?;
        let mut bytes = vec![0u8; stride * decoded.height];
        for (src_row, dst_row) in rgb.chunks_exact(row).zip(bytes.chunks_exact_mut(stride)) {
            for (from, to) in src_row.chunks_exact(3).zip(dst_row.chunks_exact_mut(3)) {
                to[0] = from[2];
                to[1] = from[1];
                to[2] = from[0];
            }
        }
        bgr_frames.push(bytes);
    }
    let audio_refs: Vec<(&Soundtrack, u16)> = sound.into_iter().map(|s| (s, 16u16)).collect();
    crate::legacy_footage::write_avi(
        staged,
        decoded.width,
        decoded.height,
        decoded.timing.fps,
        crate::legacy_footage::AviVideoCodec::Rgb24,
        &bgr_frames,
        &audio_refs,
    )
}

fn verify_written_video(
    path: &Path,
    target: OutputTarget,
    expected_frames: usize,
    expected_audio_tracks: usize,
) -> R<()> {
    let bytes = crate::conversion_resources::read(path)
        .map_err(|e| format!("Verification cannot read output: {e}"))?;
    if bytes.is_empty() {
        return Err("Output verification failed: file is empty".into());
    }
    let sig = probe_magic(&bytes);
    match target {
        OutputTarget::Mp4 => {
            if sig != Some(MediaSignature::IsoBaseMedia) {
                return Err(format!(
                    "MP4 output verification failed: detected signature {sig:?}"
                ));
            }
            let tracks = mp4::read_tracks(path)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("MP4 output verification failed: missing video track")?;
            if video.sizes.len() != expected_frames {
                return Err(format!(
                    "MP4 output verification failed: expected {expected_frames} frames, found {}",
                    video.sizes.len()
                ));
            }
            let audio_count = tracks.iter().filter(|t| &t.handler == b"soun").count();
            if audio_count != expected_audio_tracks {
                return Err(format!(
                    "MP4 output verification failed: expected {expected_audio_tracks} audio track(s), found {audio_count}"
                ));
            }
            let audit = crate::output_audit::audit_file(path)?;
            if !audit.clean {
                return Err(format!(
                    "MP4 container audit failed: {}",
                    audit.findings.join("; ")
                ));
            }
        }
        OutputTarget::Mov => {
            if sig != Some(MediaSignature::QuickTime) {
                return Err(format!(
                    "MOV output verification failed: detected signature {sig:?}"
                ));
            }
            let tracks = mp4::read_tracks(path)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("MOV output verification failed: missing video track")?;
            if video.sizes.len() != expected_frames {
                return Err(format!(
                    "MOV output verification failed: expected {expected_frames} frames, found {}",
                    video.sizes.len()
                ));
            }
            let audio_count = tracks.iter().filter(|t| &t.handler == b"soun").count();
            if audio_count != expected_audio_tracks {
                return Err(format!(
                    "MOV output verification failed: expected {expected_audio_tracks} audio track(s), found {audio_count}"
                ));
            }
            let audit = crate::output_audit::audit_file(path)?;
            if !audit.clean {
                return Err(format!(
                    "MOV container audit failed: {}",
                    audit.findings.join("; ")
                ));
            }
        }
        OutputTarget::Mkv => {
            if sig != Some(MediaSignature::Matroska) {
                return Err(format!(
                    "MKV output verification failed: detected signature {sig:?}"
                ));
            }
            let info = containers::probe_matroska(path)?;
            if info.video == 0 {
                return Err("MKV output verification failed: missing video track".into());
            }
            let detail = containers::probe_matroska_detail(path)?;
            if detail.audio_tracks != expected_audio_tracks as u64 {
                return Err(format!(
                    "MKV output verification failed: expected {expected_audio_tracks} audio track(s), found {}",
                    detail.audio_tracks
                ));
            }
            let audit = crate::output_audit::audit_file(path)?;
            if !audit.clean {
                return Err(format!(
                    "MKV container audit failed: {}",
                    audit.findings.join("; ")
                ));
            }
        }
        OutputTarget::Avi => {
            if sig != Some(MediaSignature::Avi) {
                return Err(format!(
                    "AVI output verification failed: detected signature {sig:?}"
                ));
            }
            let checked = crate::footage::probe_precision_header(path)?;
            if checked.frame_count != expected_frames
                || checked.audio_tracks != expected_audio_tracks
            {
                return Err(format!(
                    "AVI output verification failed: expected {expected_frames} frames and {expected_audio_tracks} audio track(s), found {} and {}",
                    checked.frame_count, checked.audio_tracks
                ));
            }
        }
        OutputTarget::Audio(_) => {}
    }
    Ok(())
}

fn summary_json(
    action: &str,
    source: &Path,
    output: Option<&Path>,
    container: &Container,
    timing: &cdxl::TimingPlan,
    mode: ResourceMode,
    requested_workers: usize,
    workers: usize,
    participants: usize,
    decode_us: u64,
    elapsed_ms: u64,
) -> Value {
    let fps_float = (f64::from(timing.fps.0) / f64::from(timing.fps.1.max(1)) * 1000.0).round() / 1000.0;
    json!({
        "operation": NAME,
        "action": action,
        "source": source,
        "output": output,
        "file_type": container.file_type.as_str(),
        "video_encoding": container.encoding.as_str(),
        "pixel_format": container.pixel_format.as_str(),
        "palette_format": container.palette_format.as_str(),
        "ehb": container.ehb,
        "width": container.width,
        "height": container.height,
        "bpp": container.bpp,
        "frames": container.chunks.len(),
        "fps_num": timing.fps.0,
        "fps_den": timing.fps.1,
        "fps": fps_float,
        "timescale": timing.timescale,
        "variable_frame_rate": timing.variable_frame_rate,
        "timing_source": timing.timing_source,
        "duration_ms": timing.duration_ms,
        "has_audio": container.has_audio,
        "audio_channels": container.channels,
        "sample_rate": if container.has_audio { Some(timing.sample_rate) } else { None },
        "audio_frames": container.total_audio_frames,
        "audio_tracks": usize::from(container.has_audio),
        "resource_mode": mode.key(),
        "requested_workers": requested_workers,
        "workers": workers,
        "participants": participants,
        "decode_us": decode_us,
        "elapsed_ms": elapsed_ms,
    })
}

/// Run the `cdxl_video_import` operation (`analyze` or `render`).
pub(crate) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let started = Instant::now();
    let local = AtomicBool::new(false);
    let stop = cancel.unwrap_or(&local);
    check(stop)?;

    let path_field = |field: &str| {
        input[field]
            .as_str()
            .filter(|value| !value.trim().is_empty())
            .map(Path::new)
            .ok_or_else(|| format!("Provide a {field} path"))
    };

    let source = path_field("source")?;
    audio_io::refuse_parent_dir_segments(source, "source")?;
    if !source.is_file() {
        return Err(format!(
            "Missing CDXL source or not a regular file: {}",
            source.display()
        ));
    }

    let action = input["action"].as_str().unwrap_or("render");
    let output = match action {
        "render" => Some(path_field("output")?),
        "analyze" if input.get("output").is_none() && input.get("overwrite").is_none() => None,
        "analyze" => return Err("Analysis does not take output or overwrite".into()),
        other => return Err(format!("Unknown CDXL video import action '{other}'")),
    };

    let overwrite = input["overwrite"].as_bool().unwrap_or(false);
    let format_opt = parse_format(input)?;
    let sample_rate_override = match count_u32(input, "sample_rate", 0)? {
        0 => None,
        r if r > 384_000 => return Err("sample_rate must be at most 384000 Hz".into()),
        r => Some(r),
    };
    let fps_override = parse_fps(input)?;
    let bitrate_kbps = count_u32(input, "bitrate_kbps", 0)?;
    let requested_workers = count_usize(input, "workers", 0)?;
    let mode = resource_mode(input)?;
    let config = memory_budget::BudgetConfig {
        mode,
        ..memory_budget::effective_config()
    };
    let _budget = memory_budget::enter_local_config(config);
    let limits = config
        .to_policy(memory_budget::measure_system())
        .runtime_limits();
    let workers = match requested_workers {
        0 if mode.is_yolo() => limits.cpu_cores.max(1),
        0 => memory_budget::host_cpu_cores().max(1),
        n => n,
    };

    let target = match output {
        Some(out) => {
            validate_output_path(source, out, overwrite)?;
            Some(OutputTarget::resolve(out, format_opt.as_deref())?)
        }
        None => None,
    };

    let bytes = crate::conversion_resources::read(source)?;
    let container = cdxl::parse(&bytes)?;

    if action == "analyze" {
        let timing = cdxl::resolve_timing(&container, sample_rate_override, fps_override)?;
        if container.encoding == cdxl::VideoEncoding::Avm {
            return Err("CDXL AVM/DCTV video encoding is not supported".into());
        }
        let elapsed_ms = started.elapsed().as_millis() as u64;
        return Ok(summary_json(
            action,
            source,
            None,
            &container,
            &timing,
            mode,
            requested_workers,
            workers,
            1,
            0,
            elapsed_ms,
        ));
    }

    let out = output.expect("render action requires output");
    let target = target.expect("render action resolves output target");
    if matches!(target, OutputTarget::Audio(_)) && !container.has_audio {
        return Err(format!(
            "CDXL source contains no audio stream for '{}' output",
            target.extension()
        ));
    }

    let decoded = cdxl::decode(
        &bytes,
        &container,
        sample_rate_override,
        fps_override,
        workers,
        Some(stop),
    )?;
    let sound = build_soundtrack(&decoded);
    let stage = Staging::new(out)?;

    match target {
        OutputTarget::Mp4 => {
            write_isobmff_video(
                &stage.0,
                Mp4Brand::Isom,
                false,
                &decoded,
                sound.as_ref(),
                bitrate_kbps,
                stop,
            )?;
            verify_written_video(
                &stage.0,
                target,
                decoded.frames.len(),
                usize::from(sound.is_some()),
            )?;
        }
        OutputTarget::Mov => {
            write_isobmff_video(
                &stage.0,
                Mp4Brand::QuickTime,
                true,
                &decoded,
                sound.as_ref(),
                bitrate_kbps,
                stop,
            )?;
            verify_written_video(
                &stage.0,
                target,
                decoded.frames.len(),
                usize::from(sound.is_some()),
            )?;
        }
        OutputTarget::Mkv => {
            write_mkv_video(&stage.0, &decoded, sound.as_ref(), bitrate_kbps, stop)?;
            verify_written_video(
                &stage.0,
                target,
                decoded.frames.len(),
                usize::from(sound.is_some()),
            )?;
        }
        OutputTarget::Avi => {
            write_avi_video(&stage.0, &decoded, sound.as_ref(), stop)?;
            verify_written_video(
                &stage.0,
                target,
                decoded.frames.len(),
                usize::from(sound.is_some()),
            )?;
        }
        OutputTarget::Audio(fmt) => {
            let track = sound.ok_or("CDXL source contains no decodable audio stream")?;
            let program = MediaProgram::audio_only(vec![track]);
            let _receipt = audio_io::write_media(&stage.0, &program, Some(fmt.extension()), bitrate_kbps)?;
        }
    }

    stage.publish(out, overwrite, stop)?;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let mut response = summary_json(
        action,
        source,
        Some(out),
        &container,
        &decoded.timing,
        mode,
        requested_workers,
        workers,
        decoded.participants,
        decoded.elapsed_us,
        elapsed_ms,
    );
    response["output_format"] = json!(target.extension());
    response["video_written"] = json!(!matches!(target, OutputTarget::Audio(_)));
    response["written_audio_tracks"] = json!(usize::from(decoded.audio_channels > 0));
    Ok(response)
}
