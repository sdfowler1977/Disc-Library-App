//! Legacy media decoding, DVD IFO resolution, DV25 video/audio decoding,
//! and multi-track MP4 delivery output for tape calibration and restoration.
//!
//! All container parsing, MPEG-2 / H.264 / DV25 video decoding, AC-3 / MP2 /
//! AAC / PCM audio extraction, and H.264 + multi-track MP4 muxing run in
//! self-owned Rust with no external programs and no unsafe code.

type R<T> = Result<T, String>;
use crate::legacy_intake;
use crate::media_pipeline::{
    aac::{self, AacEncoder, AacPcmStream},
    ac3,
    h264::{BaselineH264Decoder, H264EncoderConfig, H264FieldOrder, RealH264Encoder},
    metadata, mp2,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    mpeg2::{self, Mpeg2Reader},
    ps::{EsKind, PsDemuxer},
    transport::{self, Codec as TsCodec},
    types::MediaTags,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    sync::OnceLock,
};

pub const TAPE_CONTAINER_MAGIC: [u8; 9] = *b"DISCTAPE1";

/// One decoded 8-bit 4:2:0 planar picture with field-order hint.
#[derive(Clone, Debug)]
pub struct LoadedFrame {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
    pub field_order: MediaFieldOrder,
}

/// Field layout reported by the source container or decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaFieldOrder {
    Unknown,
    Progressive,
    TopFieldFirst,
    BottomFieldFirst,
}

/// One preserved audio track carried alongside video pictures.
#[derive(Clone, Debug)]
pub enum PreservedAudio {
    Ac3 {
        frames: Vec<Vec<u8>>,
        sample_rate: u32,
        channels: u16,
        language: [u8; 3],
        name: String,
    },
    Aac {
        frames: Vec<Vec<u8>>,
        sample_rate: u32,
        channels: u16,
        config: [u8; 2],
        raw_config: Vec<u8>,
        language: [u8; 3],
        name: String,
    },
    Pcm {
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        language: [u8; 3],
        name: String,
    },
}

/// Complete decoded media payload ready for calibration or restoration.
#[derive(Clone, Debug)]
pub struct LoadedMedia {
    pub format: &'static str,
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<LoadedFrame>,
    pub audio_tracks: Vec<PreservedAudio>,
}

/// Summary of one audio track written to an output container.
#[derive(Clone, Debug)]
pub struct WrittenAudioTrack {
    pub index: usize,
    pub codec: &'static str,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: [u8; 3],
    pub name: String,
    pub frames: usize,
}

impl WrittenAudioTrack {
    pub fn to_json(&self) -> Value {
        let lang = std::str::from_utf8(&self.language).unwrap_or("und");
        json!({
            "index": self.index,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "language": lang,
            "name": self.name,
            "frames": self.frames,
        })
    }
}

/// Verified native output containers supported by tape calibration and restoration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputContainer {
    Mp4,
    QuickTimeMov,
    Tape,
    Raw420,
}

/// Reject empty paths, control characters, and `..` (`Component::ParentDir`)
/// directory traversal segments.
pub fn validate_no_parent_or_control(path: &Path, role: &str) -> R<()> {
    let text = path
        .to_str()
        .ok_or_else(|| format!("{role} path must be valid UTF-8"))?;
    if text.trim().is_empty() {
        return Err(format!("{role} path must not be empty"));
    }
    if text.chars().any(char::is_control) {
        return Err(format!("{role} path must not contain control characters"));
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "{role} path must not contain '..' parent directory traversal: {}",
            path.display()
        ));
    }
    Ok(())
}

/// Validate that a source path contains no `..` traversal or control characters
/// and refers directly to a regular file (never a symbolic link).
pub fn validate_regular_source_path(path: &Path) -> R<()> {
    validate_no_parent_or_control(path, "source")?;
    let meta =
        std::fs::symlink_metadata(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "Refusing symbolic link source path: {}",
            path.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "Source path must be a regular file: {}",
            path.display()
        ));
    }
    Ok(())
}

/// Validate that a media source path (regular file or DVD folder) contains no
/// `..` traversal or control characters and is not a symbolic link.
pub fn validate_media_source_path(path: &Path) -> R<()> {
    validate_no_parent_or_control(path, "source")?;
    let meta =
        std::fs::symlink_metadata(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "Refusing symbolic link source path: {}",
            path.display()
        ));
    }
    if !meta.file_type().is_file() && !meta.file_type().is_dir() {
        return Err(format!(
            "Source path must be a regular file or DVD folder: {}",
            path.display()
        ));
    }
    Ok(())
}

/// Precheck an output path for `..` traversal, control characters, symbolic
/// links (including dangling symlinks), and `source == output` aliasing.
pub fn validate_output_path_precheck(output: &Path, source: Option<&Path>) -> R<()> {
    validate_no_parent_or_control(output, "output")?;
    if output.file_name().is_none() {
        return Err(format!(
            "Output path must name a file: {}",
            output.display()
        ));
    }
    if let Some(src) = source {
        if src == output {
            return Err(format!(
                "Refusing to overwrite source path with output: {}",
                output.display()
            ));
        }
        if let (Ok(abs_src), Ok(abs_out)) = (std::path::absolute(src), std::path::absolute(output))
        {
            if abs_src == abs_out {
                return Err(format!(
                    "Refusing to overwrite source path with output: {}",
                    output.display()
                ));
            }
        }
    }
    if let Ok(meta) = std::fs::symlink_metadata(output) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing to write through symbolic link output path: {}",
                output.display()
            ));
        }
    }
    Ok(())
}

/// Enforce full destructive-write safety on an output path: no `..` traversal,
/// no control characters, no `source == output`, no symbolic link or dangling
/// symbolic link, no existing regular file or hardlink overwrite, and a real
/// non-symlink parent directory.
pub fn validate_new_output_path(output: &Path, source: Option<&Path>) -> R<()> {
    validate_output_path_precheck(output, source)?;
    match std::fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing to write through symbolic link output path: {}",
                    output.display()
                ));
            }
            return Err(format!(
                "Refusing to overwrite existing output path: {}",
                output.display()
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(format!(
                "Cannot inspect output path {}: {e}",
                output.display()
            ))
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

/// Write `bytes` to a brand-new output file atomically with `create_new(true)`,
/// refusing existing files, hardlinks, symlinks, dangling symlinks, and `..`.
pub fn write_bytes_exclusive(output: &Path, bytes: &[u8]) -> R<()> {
    validate_new_output_path(output, None)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| format!("write {}: {e}", output.display()))?;
    file.write_all(bytes)
        .map_err(|e| format!("write {}: {e}", output.display()))?;
    file.flush()
        .map_err(|e| format!("write {}: {e}", output.display()))
}

/// Verify an in-memory buffer request against the active R16 resource mode
/// (`Standard`, `Performance`, or unbounded `YOLO`).
pub fn check_tape_allocation_budget(bytes_needed: u64, context: &str) -> R<()> {
    let policy = crate::memory_budget::shared_system_policy();
    if !policy.bounded() {
        return Ok(());
    }
    let ceiling = policy.system_ceiling();
    if ceiling > 0 && bytes_needed > ceiling {
        return Err(format!(
            "{context} requires {bytes_needed} bytes, exceeding the {} resource mode ceiling of {ceiling} bytes",
            policy.mode.label()
        ));
    }
    Ok(())
}

/// Resolve and validate the requested output container from its file extension,
/// refusing `..` traversal, control characters, symlinks, and unsupported
/// extensions so raw or `DISCTAPE1` bytes are never spoofed under `.mkv`,
/// `.avi`, `.webm`, `.ts`, `.wav`, `.flac`, or unknown extensions.
pub fn resolve_output_container(
    path: &Path,
    default_when_extensionless: OutputContainer,
) -> R<OutputContainer> {
    validate_output_path_precheck(path, None)?;
    let Some(ext_os) = path.extension() else {
        return Ok(default_when_extensionless);
    };
    let Some(ext) = ext_os.to_str() else {
        return Err(format!(
            "Unsupported output extension on {}; supported extensions are .mp4, .m4v, .mov, .disctape, .tape, .vhs, .raw, .yuv, .i420",
            path.display()
        ));
    };
    match ext.to_ascii_lowercase().as_str() {
        "mp4" | "m4v" => Ok(OutputContainer::Mp4),
        "mov" => Ok(OutputContainer::QuickTimeMov),
        "disctape" | "tape" | "vhs" => Ok(OutputContainer::Tape),
        "raw" | "yuv" | "i420" => Ok(OutputContainer::Raw420),
        other => Err(format!(
            "Unsupported output container extension '.{other}' for {}; supported extensions are .mp4, .m4v, .mov, .disctape, .tape, .vhs, .raw, .yuv, .i420",
            path.display()
        )),
    }
}

/// Decoded interleaved PCM stream extracted for `DISCTAPE1` tape output or
/// multi-channel sound restoration.
#[derive(Clone, Debug)]
pub struct DecodedTapeAudio {
    pub channels: usize,
    pub sample_rate: u32,
    pub samples: Vec<f32>,
    pub language: [u8; 3],
    pub name: String,
}

/// Decode one preserved audio track (`PCM`, `AAC-LC`, or `AC-3`) into interleaved
/// `f32` PCM samples.
pub fn decode_preserved_track_to_pcm(track: &PreservedAudio) -> R<Option<DecodedTapeAudio>> {
    match track {
        PreservedAudio::Pcm {
            samples,
            sample_rate,
            channels,
            language,
            name,
        } => {
            if samples.is_empty() || *channels == 0 || *sample_rate == 0 {
                return Ok(None);
            }
            let ch = usize::from(*channels);
            let usable = (samples.len() / ch) * ch;
            if usable == 0 {
                return Ok(None);
            }
            Ok(Some(DecodedTapeAudio {
                channels: ch,
                sample_rate: *sample_rate,
                samples: samples[..usable].to_vec(),
                language: *language,
                name: name.clone(),
            }))
        }
        PreservedAudio::Aac {
            frames,
            sample_rate,
            channels,
            config,
            raw_config,
            language,
            name,
        } => {
            if frames.is_empty() {
                return Ok(None);
            }
            let cfg_bytes: &[u8] = if !raw_config.is_empty() {
                raw_config.as_slice()
            } else {
                config.as_slice()
            };
            let (rate, ch_u16) = if cfg_bytes != [0, 0] {
                crate::media_pipeline::aac_lc::validate_aac_lc_config(cfg_bytes)?
            } else {
                ((*sample_rate).max(1), (*channels).max(1))
            };
            let ch = usize::from(ch_u16.max(1));
            let pcm =
                crate::media_pipeline::aac_lc::decode_audio_with_rate(frames, ch, rate.max(1))?;
            let priming = 1024 * ch;
            let trimmed = if frames.len() >= 2 && pcm.len() > priming {
                &pcm[priming..]
            } else {
                pcm.as_slice()
            };
            let usable = (trimmed.len() / ch) * ch;
            if usable == 0 {
                return Ok(None);
            }
            Ok(Some(DecodedTapeAudio {
                channels: ch,
                sample_rate: rate.max(1),
                samples: trimmed[..usable].to_vec(),
                language: *language,
                name: name.clone(),
            }))
        }
        PreservedAudio::Ac3 {
            frames,
            sample_rate,
            channels: _,
            language,
            name,
        } => {
            if frames.is_empty() {
                return Ok(None);
            }
            let total_bytes: usize = frames.iter().map(Vec::len).sum();
            let mut stream = Vec::with_capacity(total_bytes);
            for f in frames {
                stream.extend_from_slice(f);
            }
            let decoded = ac3::decode_pcm(&stream)?;
            if decoded.channels == 0 || decoded.planes.is_empty() {
                return Ok(None);
            }
            let frame_count = decoded.planes.iter().map(Vec::len).min().unwrap_or(0);
            if frame_count == 0 {
                return Ok(None);
            }
            let sr = if decoded.sample_rate > 0 {
                decoded.sample_rate
            } else {
                (*sample_rate).max(1)
            };
            let mut interleaved = Vec::with_capacity(frame_count * decoded.channels);
            for s_idx in 0..frame_count {
                for c_idx in 0..decoded.channels {
                    interleaved.push(f32::from(decoded.planes[c_idx][s_idx]) / 32768.0);
                }
            }
            Ok(Some(DecodedTapeAudio {
                channels: decoded.channels,
                sample_rate: sr,
                samples: interleaved,
                language: *language,
                name: name.clone(),
            }))
        }
    }
}

/// Encode interleaved `f32` PCM samples into an owned ISO/IEC 14496-3 AAC-LC
/// `PreservedAudio::Aac` track with a trailing MDCT flush block so every input
/// sample reconstructs cleanly without double-encoding on mux.
pub fn encode_pcm_to_preserved_aac(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    language: [u8; 3],
    name: String,
) -> R<PreservedAudio> {
    let out_ch = match channels {
        1 => 1,
        2 => 2,
        _ => 6,
    };
    let out_rate = if matches!(
        sample_rate,
        32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
    ) {
        sample_rate
    } else {
        48_000
    };
    let enc = AacEncoder::new(out_rate, out_ch, 192);
    let config = enc.audio_specific_config();
    if samples.is_empty() || channels == 0 {
        return Ok(PreservedAudio::Aac {
            frames: Vec::new(),
            sample_rate: out_rate,
            channels: out_ch,
            config,
            raw_config: config.to_vec(),
            language,
            name,
        });
    }
    let mut pcm = f32_to_i16_pcm(samples);
    let src_ch = channels.max(1);
    if src_ch != out_ch {
        pcm = adapt_channels_i16(&pcm, src_ch, out_ch);
    }
    if sample_rate.max(1) != out_rate {
        pcm = aac::resample_pcm_i16(&pcm, usize::from(out_ch), sample_rate.max(1), out_rate);
    }
    let stride = 1024 * usize::from(out_ch);
    let mut stream = AacPcmStream::new(enc);
    let mut encoded_frames = stream.push(&pcm);
    let had_remainder = pcm.len() % stride != 0;
    encoded_frames.extend(stream.finish());
    if !had_remainder {
        // Flush the final 1024 samples held in the 50%-overlapped MDCT state.
        let flush = vec![0i16; stride];
        encoded_frames.extend(stream.push(&flush));
    }
    let frames: Vec<Vec<u8>> = encoded_frames.into_iter().map(|f| f.data).collect();
    Ok(PreservedAudio::Aac {
        frames,
        sample_rate: out_rate,
        channels: out_ch,
        config,
        raw_config: config.to_vec(),
        language,
        name,
    })
}

/// Decode all preserved audio tracks (`PCM`, `AAC-LC`, `AC-3`) to verify their
/// integrity and return the primary interleaved `f32` PCM stream for `DISCTAPE1`.
pub fn extract_tape_pcm(audio_tracks: &[PreservedAudio]) -> R<Option<DecodedTapeAudio>> {
    let mut primary = None;
    for track in audio_tracks {
        if let Some(decoded) = decode_preserved_track_to_pcm(track)? {
            if primary.is_none() {
                primary = Some(decoded);
            }
        }
    }
    Ok(primary)
}

/// Write raw planar 8-bit 4:2:0 pictures (`Y`, `Cb`, `Cr` per picture).
pub fn write_raw_420_output(output: &Path, frames: &[(&[u8], &[u8], &[u8])]) -> R<()> {
    let total: usize = frames
        .iter()
        .map(|(y, cb, cr)| y.len() + cb.len() + cr.len())
        .sum();
    check_tape_allocation_budget(total as u64, "raw 4:2:0 output buffer")?;
    let mut out = Vec::with_capacity(total);
    for &(y, cb, cr) in frames {
        out.extend_from_slice(y);
        out.extend_from_slice(cb);
        out.extend_from_slice(cr);
    }
    write_bytes_exclusive(output, &out)
}

// ---------------------------------------------------------------------------
// DVD IFO metadata parser and sibling VOB resolver
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct IfoAudioInfo {
    pub codec: &'static str,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct IfoInfo {
    pub codec: &'static str,
    pub width: u32,
    pub height: u32,
    pub fps: (u32, u32),
    pub audio: Vec<IfoAudioInfo>,
}

fn iso639_1_to_2(code: [u8; 2]) -> [u8; 3] {
    match &code {
        b"en" => *b"eng",
        b"fr" => *b"fra",
        b"es" => *b"spa",
        b"de" => *b"deu",
        b"it" => *b"ita",
        b"ja" => *b"jpn",
        b"pt" => *b"por",
        b"ru" => *b"rus",
        b"zh" => *b"zho",
        b"ko" => *b"kor",
        b"nl" => *b"nld",
        b"sv" => *b"swe",
        b"pl" => *b"pol",
        _ => *b"und",
    }
}

fn language_display_name(lang: [u8; 3], index: usize) -> String {
    match &lang {
        b"eng" => "English".to_owned(),
        b"fra" => "French".to_owned(),
        b"spa" => "Spanish".to_owned(),
        b"deu" => "German".to_owned(),
        b"ita" => "Italian".to_owned(),
        b"jpn" => "Japanese".to_owned(),
        b"por" => "Portuguese".to_owned(),
        b"rus" => "Russian".to_owned(),
        b"zho" => "Chinese".to_owned(),
        b"kor" => "Korean".to_owned(),
        _ => format!("Audio {}", index + 1),
    }
}

/// True when `bytes` begins with a DVD-Video IFO signature.
pub fn is_dvd_ifo(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && (&bytes[..12] == b"DVDVIDEO-VTS" || &bytes[..12] == b"DVDVIDEO-VMG")
}

/// Parse video and audio track attributes from a DVD-Video IFO file.
pub fn parse_ifo_info(bytes: &[u8]) -> R<IfoInfo> {
    if !is_dvd_ifo(bytes) {
        return Err("File is not a DVD-Video IFO header".into());
    }
    let is_vmg = &bytes[..12] == b"DVDVIDEO-VMG";
    // VTS title video attributes live at 0x200; VMG menu attributes at 0x100.
    let vattr_off = if is_vmg { 0x100 } else { 0x200 };
    let vattr = if bytes.len() >= vattr_off + 2 {
        u16::from_be_bytes([bytes[vattr_off], bytes[vattr_off + 1]])
    } else {
        0x4000
    };
    let mpeg2 = ((vattr >> 14) & 3) != 0;
    let pal = ((vattr >> 12) & 3) == 1;
    let res_code = (vattr >> 3) & 3;
    let (width, height) = match (pal, res_code) {
        (false, 0) => (720, 480),
        (false, 1) => (704, 480),
        (false, 2) => (352, 480),
        (false, _) => (352, 240),
        (true, 0) => (720, 576),
        (true, 1) => (704, 576),
        (true, 2) => (352, 576),
        (true, _) => (352, 288),
    };
    let fps = if pal { (25, 1) } else { (30000, 1001) };
    let mut audio = Vec::new();
    let count_off = vattr_off + 2;
    let table_off = vattr_off + 4;
    if bytes.len() >= table_off {
        let max_streams = if is_vmg { 1 } else { 8 };
        let count = usize::from(u16::from_be_bytes([bytes[count_off], bytes[count_off + 1]]))
            .min(max_streams);
        for i in 0..count {
            let off = table_off + i * 8;
            if off + 8 > bytes.len() {
                break;
            }
            let b0 = bytes[off];
            let b1 = bytes[off + 1];
            let coding = (b0 >> 5) & 7;
            let codec = match coding {
                0 => "ac3",
                2 | 3 => "mp2",
                4 => "pcm",
                6 => "dts",
                _ => "other",
            };
            let sample_rate = if ((b1 >> 4) & 3) == 1 { 96_000 } else { 48_000 };
            let channels = u16::from((b1 & 7) + 1);
            let lang = if (b0 & 0x0C) == 0x04
                && bytes[off + 2].is_ascii_alphabetic()
                && bytes[off + 3].is_ascii_alphabetic()
            {
                iso639_1_to_2([
                    bytes[off + 2].to_ascii_lowercase(),
                    bytes[off + 3].to_ascii_lowercase(),
                ])
            } else {
                *b"und"
            };
            audio.push(IfoAudioInfo {
                codec,
                sample_rate,
                channels,
                language: lang,
            });
        }
    }
    Ok(IfoInfo {
        codec: if mpeg2 { "mpeg2" } else { "mpeg1" },
        width,
        height,
        fps,
        audio,
    })
}

/// Resolve the sibling title VOB files belonging to a DVD IFO file.
pub fn resolve_ifo_vobs(ifo_path: &Path) -> Vec<PathBuf> {
    let Some(dir) = ifo_path.parent() else {
        return Vec::new();
    };
    let stem = ifo_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();
    let vts_prefix = match stem.strip_prefix("VTS_") {
        Some(rest) if rest.len() >= 2 && rest.as_bytes()[..2].iter().all(u8::is_ascii_digit) => {
            format!("VTS_{}", &rest[..2])
        }
        _ => "VTS_01".to_owned(),
    };
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut candidates: Vec<(String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !std::fs::symlink_metadata(&path)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file())
            {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_ascii_uppercase();
            if name.starts_with(&vts_prefix) && name.ends_with(".VOB") && !name.ends_with("_0.VOB")
            {
                candidates.push((name, path));
            }
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        found.extend(candidates.into_iter().map(|(_, p)| p));
    }
    if found.is_empty() {
        // Fallback: any non-menu VOB in the same directory when VIDEO_TS.IFO
        // points at a single-title layout.
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut candidates: Vec<(String, PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if !std::fs::symlink_metadata(&path)
                    .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file())
                {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().to_ascii_uppercase();
                if name.ends_with(".VOB") && !name.ends_with("_0.VOB") {
                    candidates.push((name, path));
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0));
            found.extend(candidates.into_iter().map(|(_, p)| p));
        }
    }
    found
}

// ---------------------------------------------------------------------------
// IEC 61834 / SMPTE 314M DV25 video and audio decoder (pure Rust)
// ---------------------------------------------------------------------------

const DV_DIF_SIZE: usize = 80;
const DV_SEQ_BYTES: usize = 150 * DV_DIF_SIZE; // 12,000 bytes per DIF sequence

const DV_AUDIO_SHUFFLE_525: [[usize; 9]; 10] = [
    [0, 30, 60, 20, 50, 80, 10, 40, 70],
    [6, 36, 66, 26, 56, 86, 16, 46, 76],
    [12, 42, 72, 2, 32, 62, 22, 52, 82],
    [18, 48, 78, 8, 38, 68, 28, 58, 88],
    [24, 54, 84, 14, 44, 74, 4, 34, 64],
    [1, 31, 61, 21, 51, 81, 11, 41, 71],
    [7, 37, 67, 27, 57, 87, 17, 47, 77],
    [13, 43, 73, 3, 33, 63, 23, 53, 83],
    [19, 49, 79, 9, 39, 69, 29, 59, 89],
    [25, 55, 85, 15, 45, 75, 5, 35, 65],
];

const DV_AUDIO_SHUFFLE_625: [[usize; 9]; 12] = [
    [0, 36, 72, 26, 62, 98, 16, 52, 88],
    [6, 42, 78, 32, 68, 104, 22, 58, 94],
    [12, 48, 84, 2, 38, 74, 28, 64, 100],
    [18, 54, 90, 8, 44, 80, 34, 70, 106],
    [24, 60, 96, 14, 50, 86, 4, 40, 76],
    [30, 66, 102, 20, 56, 92, 10, 46, 82],
    [1, 37, 73, 27, 63, 99, 17, 53, 89],
    [7, 43, 79, 33, 69, 105, 23, 59, 95],
    [13, 49, 85, 3, 39, 75, 29, 65, 101],
    [19, 55, 91, 9, 45, 81, 35, 71, 107],
    [25, 61, 97, 15, 51, 87, 5, 41, 77],
    [31, 67, 103, 21, 57, 93, 11, 47, 83],
];

const DV_ZIGZAG_88: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const DV_ZIGZAG_248: [usize; 64] = [
    0, 8, 1, 9, 16, 24, 2, 10, 17, 25, 32, 40, 48, 56, 33, 41, 18, 26, 3, 11, 4, 12, 19, 27, 34,
    42, 49, 57, 50, 58, 35, 43, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 51, 59, 52, 60, 37, 45, 22,
    30, 7, 15, 23, 31, 38, 46, 53, 61, 54, 62, 39, 47, 55, 63,
];

const DV_IWEIGHT_88: [u32; 64] = [
    32768, 16705, 16705, 17734, 17032, 17734, 18205, 18081, 18081, 18205, 18725, 18562, 19195,
    18562, 18725, 19266, 19091, 19705, 19705, 19091, 19266, 21407, 19643, 20267, 20228, 20267,
    19643, 21407, 22725, 21826, 20853, 20806, 20806, 20853, 21826, 22725, 23170, 23170, 21407,
    21400, 21407, 23170, 23170, 24598, 23786, 22018, 22018, 23786, 24598, 25251, 24465, 22654,
    24465, 25251, 25972, 25172, 25172, 25972, 26722, 27969, 26722, 29692, 29692, 31521,
];

const DV_IWEIGHT_248: [u32; 64] = [
    32768, 16384, 16705, 16705, 17734, 17734, 17734, 17734, 18081, 18081, 18725, 18725, 21407,
    21407, 19091, 19091, 19195, 19195, 18205, 18205, 18725, 18725, 19705, 19705, 20267, 20267,
    21826, 21826, 23170, 23170, 20806, 20806, 20267, 20267, 19266, 19266, 21407, 21407, 20853,
    20853, 21400, 21400, 23786, 23786, 24465, 24465, 22018, 22018, 23170, 23170, 22725, 22725,
    24598, 24598, 24465, 24465, 25172, 25172, 27969, 27969, 25972, 25972, 29692, 29692,
];

const DV_QUANT_SHIFTS: [[u32; 4]; 22] = [
    [3, 3, 4, 4],
    [3, 3, 4, 4],
    [2, 3, 3, 4],
    [2, 3, 3, 4],
    [2, 2, 3, 3],
    [2, 2, 3, 3],
    [1, 2, 2, 3],
    [1, 2, 2, 3],
    [1, 1, 2, 2],
    [1, 1, 2, 2],
    [0, 1, 1, 2],
    [0, 1, 1, 2],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
];

const DV_QUANT_OFFSET: [usize; 4] = [6, 3, 0, 1];
const DV_QUANT_AREAS: [usize; 4] = [6, 21, 43, 64];

// First 89 base entries of SMPTE 314M Table 14 (lengths 2..=12 without sign bit).
// Followed by 64 entries of (len=13, run=0..=63, level=0) and 256 entries of
// (len=15, run=0, level=0..=255). Total = 409 base entries with exact Kraft sum 1.0.
const DV_VLC_BASE_HEAD: [(u8, u8, u8); 89] = [
    (2, 0, 1),
    (3, 0, 2),
    (4, 127, 0),
    (4, 1, 1),
    (4, 0, 3),
    (4, 0, 4),
    (5, 2, 1),
    (5, 1, 2),
    (5, 0, 5),
    (5, 0, 6),
    (6, 3, 1),
    (6, 4, 1),
    (6, 0, 7),
    (6, 0, 8),
    (7, 5, 1),
    (7, 6, 1),
    (7, 2, 2),
    (7, 1, 3),
    (7, 1, 4),
    (7, 0, 9),
    (7, 0, 10),
    (7, 0, 11),
    (8, 7, 1),
    (8, 8, 1),
    (8, 9, 1),
    (8, 10, 1),
    (8, 3, 2),
    (8, 4, 2),
    (8, 2, 3),
    (8, 1, 5),
    (8, 1, 6),
    (8, 1, 7),
    (8, 0, 12),
    (8, 0, 13),
    (8, 0, 14),
    (8, 0, 15),
    (8, 0, 16),
    (8, 0, 17),
    (9, 11, 1),
    (9, 12, 1),
    (9, 13, 1),
    (9, 14, 1),
    (9, 5, 2),
    (9, 6, 2),
    (9, 3, 3),
    (9, 4, 3),
    (9, 2, 4),
    (9, 2, 5),
    (9, 1, 8),
    (9, 0, 18),
    (9, 0, 19),
    (9, 0, 20),
    (9, 0, 21),
    (9, 0, 22),
    (10, 5, 3),
    (10, 3, 4),
    (10, 3, 5),
    (10, 2, 6),
    (10, 1, 9),
    (10, 1, 10),
    (10, 1, 11),
    (11, 0, 0),
    (11, 1, 0),
    (11, 6, 3),
    (11, 4, 4),
    (11, 3, 6),
    (11, 1, 12),
    (11, 1, 13),
    (11, 1, 14),
    (12, 2, 0),
    (12, 3, 0),
    (12, 4, 0),
    (12, 5, 0),
    (12, 7, 2),
    (12, 8, 2),
    (12, 9, 2),
    (12, 10, 2),
    (12, 7, 3),
    (12, 8, 3),
    (12, 4, 5),
    (12, 3, 7),
    (12, 2, 7),
    (12, 2, 8),
    (12, 2, 9),
    (12, 2, 10),
    (12, 2, 11),
    (12, 1, 15),
    (12, 1, 16),
    (12, 1, 17),
];

#[derive(Clone, Copy)]
struct DvVlcEntry {
    len: u8,
    run: u8,
    level: i16,
}

/// 65536-entry direct 16-bit lookup table for SMPTE 314M DV AC VLC decoding.
/// Every DV codeword (including sign bit) is at most 16 bits long.
fn dv_vlc_table() -> &'static [DvVlcEntry; 65536] {
    static TABLE: OnceLock<Box<[DvVlcEntry; 65536]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut entries = Vec::<(u8, u8, i16)>::with_capacity(800);
        for &(len, run, level) in &DV_VLC_BASE_HEAD {
            if level == 0 {
                entries.push((len, run, 0));
            } else {
                entries.push((len + 1, run, i16::from(level)));
                entries.push((len + 1, run, -i16::from(level)));
            }
        }
        for run in 0..64u8 {
            entries.push((13, run, 0));
        }
        entries.push((15, 0, 0));
        for level in 1..=255u8 {
            entries.push((16, 0, i16::from(level)));
            entries.push((16, 0, -i16::from(level)));
        }
        // Assign canonical Huffman codes in exact table order (sorted by length).
        // Group by length while preserving relative order inside each length.
        let mut by_len: Vec<(u8, u8, i16)> = Vec::with_capacity(entries.len());
        for target_len in 1..=16u8 {
            for &e in &entries {
                if e.0 == target_len {
                    by_len.push(e);
                }
            }
        }
        let mut table = vec![
            DvVlcEntry {
                len: 16,
                run: 128,
                level: 0,
            };
            65536
        ]
        .into_boxed_slice();
        let mut code: u32 = 0;
        let mut prev_len: u8 = 0;
        for (len, run, level) in by_len {
            if prev_len > 0 {
                code = (code + 1) << (len - prev_len);
            }
            prev_len = len;
            let shift = 16 - u32::from(len);
            let start = (code << shift) as usize;
            let span = 1usize << shift;
            let entry = DvVlcEntry {
                len,
                run: run.saturating_add(1),
                level,
            };
            for slot in &mut table[start..start + span] {
                *slot = entry;
            }
        }
        table
            .try_into()
            .unwrap_or_else(|_| unreachable!("table length is 65536"))
    })
}

/// Precomputed cosine tables for 8-point and 4-point IDCT.
struct DvIdctTables {
    cos8: [[f64; 8]; 8],
    cos4: [[f64; 4]; 4],
}

fn dv_idct_tables() -> &'static DvIdctTables {
    static TABLES: OnceLock<DvIdctTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut cos8 = [[0.0f64; 8]; 8];
        for x in 0..8 {
            for u in 0..8 {
                let alpha = if u == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                cos8[x][u] = 0.5
                    * alpha
                    * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
            }
        }
        let mut cos4 = [[0.0f64; 4]; 4];
        for y in 0..4 {
            for k in 0..4 {
                let alpha = if k == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                cos4[y][k] = std::f64::consts::FRAC_1_SQRT_2
                    * alpha
                    * ((2 * y + 1) as f64 * k as f64 * std::f64::consts::PI / 8.0).cos();
            }
        }
        DvIdctTables { cos8, cos4 }
    })
}

fn dv_idct_88(block: &[i32; 64]) -> [u8; 64] {
    let t = dv_idct_tables();
    let mut horiz = [0.0f64; 64];
    for r in 0..8 {
        let row = r * 8;
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let v = block[row + u];
                if v != 0 {
                    sum += v as f64 * t.cos8[x][u];
                }
            }
            horiz[row + x] = sum;
        }
    }
    let mut out = [0u8; 64];
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += horiz[v * 8 + x] * t.cos8[y][v];
            }
            out[y * 8 + x] = sum.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn dv_idct_248(block: &[i32; 64]) -> [u8; 64] {
    let t = dv_idct_tables();
    let mut horiz = [0.0f64; 64];
    for r in 0..8 {
        let row = r * 8;
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let v = block[row + u];
                if v != 0 {
                    sum += v as f64 * t.cos8[x][u];
                }
            }
            horiz[row + x] = sum;
        }
    }
    let mut out = [0u8; 64];
    for x in 0..8 {
        let mut top_f = [0.0f64; 4];
        let mut bot_f = [0.0f64; 4];
        for k in 0..4 {
            let even = horiz[(2 * k) * 8 + x];
            let odd = horiz[(2 * k + 1) * 8 + x];
            top_f[k] = (even + odd) * std::f64::consts::FRAC_1_SQRT_2;
            bot_f[k] = (even - odd) * std::f64::consts::FRAC_1_SQRT_2;
        }
        for y in 0..4 {
            let mut st = 0.0;
            let mut sb = 0.0;
            for k in 0..4 {
                st += top_f[k] * t.cos4[y][k];
                sb += bot_f[k] * t.cos4[y][k];
            }
            out[(2 * y) * 8 + x] = st.round().clamp(0.0, 255.0) as u8;
            out[(2 * y + 1) * 8 + x] = sb.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[derive(Default)]
struct BitStream {
    bits: Vec<u8>, // 0 or 1 per bit for simple, bug-free multi-pass redistribution
    pos: usize,
}

impl BitStream {
    fn from_bytes(bytes: &[u8], bit_count: usize) -> Self {
        let mut bits = Vec::with_capacity(bit_count);
        for i in 0..bit_count {
            let b = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
            bits.push(b);
        }
        Self { bits, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bits.len().saturating_sub(self.pos)
    }

    fn read_u32(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(*self.bits.get(self.pos).unwrap_or(&0));
            self.pos = (self.pos + 1).min(self.bits.len());
        }
        v
    }

    fn read_s32(&mut self, n: usize) -> i32 {
        let raw = self.read_u32(n);
        let sign_bit = 1u32 << (n - 1);
        if raw & sign_bit != 0 {
            (raw | !((1u32 << n) - 1)) as i32
        } else {
            raw as i32
        }
    }

    fn push_remaining_to(&mut self, dest: &mut Vec<u8>) {
        if self.pos < self.bits.len() {
            dest.extend_from_slice(&self.bits[self.pos..]);
            self.pos = self.bits.len();
        }
    }
}

struct DvBlockState {
    dct_mode: usize,
    q_idx: usize,
    class3: bool,
    pos: usize,
    partial: Vec<u8>,
    coeffs: [i32; 64],
}

fn dv_dequant_factor(dct_mode: usize, q_idx: usize, class3: bool, pos: usize) -> u32 {
    let iweight = if dct_mode == 0 {
        DV_IWEIGHT_88[pos]
    } else {
        DV_IWEIGHT_248[pos]
    };
    let area = if pos < DV_QUANT_AREAS[0] {
        0
    } else if pos < DV_QUANT_AREAS[1] {
        1
    } else if pos < DV_QUANT_AREAS[2] {
        2
    } else {
        3
    };
    let shift = DV_QUANT_SHIFTS[q_idx.min(21)][area] + 1 + u32::from(class3);
    iweight << shift
}

fn dv_decode_ac_stream(stream: &mut BitStream, blk: &mut DvBlockState) {
    let table = dv_vlc_table();
    let scan = if blk.dct_mode == 0 {
        &DV_ZIGZAG_88
    } else {
        &DV_ZIGZAG_248
    };
    // Combine any partial bits left over from an earlier pass with incoming bits.
    let mut combined_pos = 0usize;
    let combined_len = blk.partial.len() + stream.remaining();
    if combined_len == 0 {
        return;
    }
    let partial_len = blk.partial.len();
    let peek16 = |offset: usize, partial: &[u8], stream: &BitStream| -> u16 {
        let mut v = 0u16;
        for k in 0..16 {
            let idx = offset + k;
            let bit = if idx < partial.len() {
                partial[idx]
            } else {
                let s_idx = stream.pos + (idx - partial.len());
                *stream.bits.get(s_idx).unwrap_or(&0)
            };
            v = (v << 1) | u16::from(bit);
        }
        v
    };
    while blk.pos < 64 {
        let avail = combined_len - combined_pos;
        if avail == 0 {
            break;
        }
        let key = peek16(combined_pos, &blk.partial, stream) as usize;
        let entry = table[key];
        let len = usize::from(entry.len);
        if len > avail {
            // Save partial bits for the next redistribution pass.
            let mut next_partial = Vec::with_capacity(avail);
            for k in 0..avail {
                let idx = combined_pos + k;
                let bit = if idx < partial_len {
                    blk.partial[idx]
                } else {
                    stream.bits[stream.pos + (idx - partial_len)]
                };
                next_partial.push(bit);
            }
            blk.partial = next_partial;
            stream.pos = stream.bits.len();
            return;
        }
        combined_pos += len;
        blk.pos += usize::from(entry.run);
        if blk.pos >= 64 {
            break;
        }
        if entry.level != 0 {
            let factor = dv_dequant_factor(blk.dct_mode, blk.q_idx, blk.class3, blk.pos);
            let mag = i64::from(entry.level.unsigned_abs()) * i64::from(factor);
            let scaled = ((mag + (1 << 13)) >> 14) as i32;
            blk.coeffs[scan[blk.pos]] = if entry.level < 0 { -scaled } else { scaled };
        }
    }
    // Consume the bits we actually used out of partial + stream.
    if combined_pos <= partial_len {
        blk.partial.drain(..combined_pos);
    } else {
        let from_stream = combined_pos - partial_len;
        blk.partial.clear();
        stream.pos = (stream.pos + from_stream).min(stream.bits.len());
    }
}

/// True when `head` looks like a standard IEC 61834 / SMPTE 314M DV25 frame.
pub fn is_iec_dv_frame(head: &[u8]) -> bool {
    if head.len() < 320 {
        return false;
    }
    // DIF block 0: header (SCT=0, 0x1F 0x07), block 1: subcode (SCT=1), block 3: VAUX (SCT=2)
    head[0] == 0x1F
        && head[1] == 0x07
        && (head[DV_DIF_SIZE] >> 5) == 1
        && (head[3 * DV_DIF_SIZE] >> 5) == 2
}

/// Metadata extracted from one real IEC 61834 / SMPTE 314M DV25 frame.
#[derive(Clone, Debug)]
pub struct DvStreamInfo {
    pub pal: bool,
    pub is_420: bool,
    pub width: u32,
    pub height: u32,
    pub fps: (u32, u32),
    pub frame_bytes: usize,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u16>,
    pub audio_bits: Option<u16>,
    pub audio_tracks: usize,
    pub timecode: Option<(u32, u32, u32, u32, bool)>,
}

fn bcd_byte(b: u8, mask: u8) -> u32 {
    let v = b & mask;
    u32::from((v >> 4) * 10 + (v & 0x0F))
}

/// Inspect an IEC 61834 / SMPTE 314M DV25 frame header, subcode, and AAUX packs.
pub fn probe_iec_dv(frame: &[u8]) -> R<DvStreamInfo> {
    if !is_iec_dv_frame(frame) {
        return Err("Not a standard IEC 61834 DV25 frame".into());
    }
    let pal = (frame[3] & 0x80) != 0;
    let apt = frame[4] & 7;
    let is_420 = pal && apt == 0;
    let (width, height, fps, frame_bytes) = if pal {
        (720, 576, (25, 1), 12 * DV_SEQ_BYTES)
    } else {
        (720, 480, (30000, 1001), 10 * DV_SEQ_BYTES)
    };
    // Parse subcode BCD timecode (SSYB packs at block 1 & 2, offsets 3 + i*8 + 3).
    let mut timecode = None;
    for blk_idx in 1..=2 {
        let base = blk_idx * DV_DIF_SIZE;
        if base + DV_DIF_SIZE > frame.len() {
            break;
        }
        let blk = &frame[base..base + DV_DIF_SIZE];
        for ssyb in 0..6 {
            let off = 3 + ssyb * 8 + 3;
            if off + 5 <= DV_DIF_SIZE && blk[off] == 0x13 {
                let frames = bcd_byte(blk[off + 1], 0x3F);
                let drop_frame = (blk[off + 1] & 0x40) != 0;
                let seconds = bcd_byte(blk[off + 2], 0x7F);
                let minutes = bcd_byte(blk[off + 3], 0x7F);
                let hours = bcd_byte(blk[off + 4], 0x3F);
                if hours < 100 && minutes < 60 && seconds < 60 && frames < 30 {
                    timecode = Some((hours, minutes, seconds, frames, drop_frame));
                    break;
                }
            }
        }
        if timecode.is_some() {
            break;
        }
    }
    // Scan first DIF sequence's audio blocks for AAUX SOURCE pack (0x50).
    let (mut audio_sample_rate, mut audio_channels, mut audio_bits, mut audio_tracks) =
        (None, None, None, 0usize);
    let num_seqs = if pal { 12 } else { 10 };
    let seq_limit = (frame.len() / DV_SEQ_BYTES).min(num_seqs);
    let mut quant_mode = None;
    for seq in 0..seq_limit {
        let seq_base = seq * DV_SEQ_BYTES;
        for a in 0..9 {
            let blk_off = seq_base + (6 + a * 16) * DV_DIF_SIZE;
            if blk_off + 8 > frame.len() {
                break;
            }
            if frame[blk_off + 3] == 0x50 {
                let smp = (frame[blk_off + 7] >> 3) & 7;
                let qu = frame[blk_off + 7] & 7;
                let rate = match smp {
                    0 => Some(48_000),
                    1 => Some(44_100),
                    2 => Some(32_000),
                    _ => None,
                };
                if let Some(sr) = rate {
                    audio_sample_rate = Some(sr);
                    quant_mode = Some(qu);
                    audio_bits = Some(if qu == 1 { 12 } else { 16 });
                    audio_channels = Some(2);
                    break;
                }
            }
        }
        if audio_sample_rate.is_some() {
            break;
        }
    }
    if audio_sample_rate.is_some() {
        // In 12-bit 32kHz mode, the second half of DIF sequences can hold a
        // second stereo track (4ch total). Check whether the second half also
        // carries non-empty audio samples.
        audio_tracks = 1;
        if quant_mode == Some(1) && seq_limit >= num_seqs {
            let half = num_seqs / 2;
            let mut has_second = false;
            for seq in half..num_seqs {
                let blk_off = seq * DV_SEQ_BYTES + 6 * DV_DIF_SIZE;
                if blk_off + 8 <= frame.len() && frame[blk_off + 3] == 0x50 {
                    has_second = true;
                    break;
                }
            }
            if has_second {
                audio_tracks = 2;
            }
        }
    }
    Ok(DvStreamInfo {
        pal,
        is_420,
        width,
        height,
        fps,
        frame_bytes,
        audio_sample_rate,
        audio_channels,
        audio_bits,
        audio_tracks,
        timecode,
    })
}

fn dv_audio_12to16(sample: u16) -> i16 {
    let sample = sample & 0x0FFF;
    if sample == 0x0800 {
        return 0;
    }
    let shift = (sample >> 8) & 0x0F;
    let s = sample as i32;
    let out = if shift < 0x02 {
        s
    } else if shift < 0x08 {
        let sh = (shift - 1) as i32;
        (s - 256 * sh) << sh
    } else if shift < 0x0E {
        let sh = (0x0E - shift) as i32;
        (((s - 0x1000) + (256 * sh + 1)) << sh) - 1
    } else {
        s - 0x1000
    };
    out.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// Extract PCM audio track(s) from one IEC 61834 DV25 frame.
/// Returns one interleaved stereo `Vec<f32>` per stereo track (1 track for 16-bit,
/// up to 2 tracks for 12-bit 4ch) plus sample rate.
pub(crate) fn decode_dv_frame_audio(frame: &[u8], pal: bool) -> Option<(u32, Vec<Vec<f32>>)> {
    let num_seqs = if pal { 12 } else { 10 };
    if frame.len() < num_seqs * DV_SEQ_BYTES {
        return None;
    }
    let half = num_seqs / 2;
    let stride = if pal { 108usize } else { 90usize };
    let mut found_pack: Option<[u8; 5]> = None;
    for seq in 0..num_seqs {
        let seq_base = seq * DV_SEQ_BYTES;
        for a in 0..9 {
            let off = seq_base + (6 + a * 16) * DV_DIF_SIZE;
            if frame[off + 3] == 0x50 {
                found_pack = Some([
                    frame[off + 3],
                    frame[off + 4],
                    frame[off + 5],
                    frame[off + 6],
                    frame[off + 7],
                ]);
                break;
            }
        }
        if found_pack.is_some() {
            break;
        }
    }
    let pack = found_pack?;
    let smp = (pack[4] >> 3) & 7;
    let quant = pack[4] & 7;
    if quant > 1 {
        return None;
    }
    let (sample_rate, min_samples) = match (pal, smp) {
        (false, 0) => (48_000u32, 1580usize),
        (false, 1) => (44_100, 1452),
        (false, 2) => (32_000, 1053),
        (true, 0) => (48_000, 1896),
        (true, 1) => (44_100, 1742),
        (true, 2) => (32_000, 1264),
        _ => return None,
    };
    let af_size = usize::from(pack[1] & 0x3F);
    let samples_per_ch = min_samples + af_size;
    let track_count = if quant == 1 {
        let has_second =
            (half..num_seqs).any(|seq| frame[seq * DV_SEQ_BYTES + 6 * DV_DIF_SIZE + 3] == 0x50);
        if has_second {
            2
        } else {
            1
        }
    } else {
        1
    };
    let mut tracks = vec![vec![0.0f32; samples_per_ch * 2]; track_count];
    for seq in 0..num_seqs {
        let seq_base = seq * DV_SEQ_BYTES;
        for a in 0..9 {
            let blk = &frame[seq_base + (6 + a * 16) * DV_DIF_SIZE..][..DV_DIF_SIZE];
            if quant == 0 {
                let base_slot = if pal {
                    DV_AUDIO_SHUFFLE_625[seq][a]
                } else {
                    DV_AUDIO_SHUFFLE_525[seq][a]
                };
                for k in 0..36 {
                    let off = base_slot + k * stride;
                    if off >= samples_per_ch * 2 {
                        continue;
                    }
                    let hi = blk[8 + k * 2];
                    let lo = blk[8 + k * 2 + 1];
                    let raw = i16::from_be_bytes([hi, lo]);
                    let val = if raw == i16::MIN { 0 } else { raw };
                    tracks[0][off] = f32::from(val) / 32768.0;
                }
            } else {
                let track_idx = if seq >= half { 1 } else { 0 };
                if track_idx >= track_count {
                    continue;
                }
                let sh_l = if pal {
                    DV_AUDIO_SHUFFLE_625[seq % half][a]
                } else {
                    DV_AUDIO_SHUFFLE_525[seq % half][a]
                };
                let sh_r = if pal {
                    DV_AUDIO_SHUFFLE_625[seq % half + half][a]
                } else {
                    DV_AUDIO_SHUFFLE_525[seq % half + half][a]
                };
                for k in 0..24 {
                    let d = 8 + k * 3;
                    let lc = (u16::from(blk[d]) << 4) | u16::from(blk[d + 2] >> 4);
                    let rc = (u16::from(blk[d + 1]) << 4) | u16::from(blk[d + 2] & 0x0F);
                    let ls = if lc == 0x800 { 0 } else { dv_audio_12to16(lc) };
                    let rs = if rc == 0x800 { 0 } else { dv_audio_12to16(rc) };
                    let off_l = sh_l + k * stride;
                    let off_r = sh_r + k * stride;
                    if off_l < samples_per_ch * 2 {
                        tracks[track_idx][off_l] = f32::from(ls) / 32768.0;
                    }
                    if off_r < samples_per_ch * 2 {
                        tracks[track_idx][off_r] = f32::from(rs) / 32768.0;
                    }
                }
            }
        }
    }
    Some((sample_rate, tracks))
}

/// Decode one IEC 61834 / SMPTE 314M DV25 video frame into 8-bit 4:2:0 planar YUV.
pub fn decode_dv_frame_video(frame: &[u8]) -> R<LoadedFrame> {
    let info = probe_iec_dv(frame)?;
    if frame.len() < info.frame_bytes {
        return Err("DV frame is truncated".into());
    }
    let width = info.width as usize;
    let height = info.height as usize;
    let num_seqs = if info.pal { 12usize } else { 10usize };
    let mut y_plane = vec![16u8; width * height];
    // For 4:1:1 (NTSC or SMPTE PAL), decode into native 4:1:1 chroma buffers
    // (width/4 x height), then convert cleanly to 4:2:0 (width/2 x height/2).
    let mut cb_420 = vec![128u8; (width / 2) * (height / 2)];
    let mut cr_420 = vec![128u8; (width / 2) * (height / 2)];
    let mut cb_411 = if info.is_420 {
        Vec::new()
    } else {
        vec![128u8; (width / 4) * height]
    };
    let mut cr_411 = if info.is_420 {
        Vec::new()
    } else {
        vec![128u8; (width / 4) * height]
    };

    const OFF: [usize; 5] = [2, 6, 8, 0, 4];
    const SHUF3: [usize; 5] = [18, 9, 27, 0, 36];
    const L_START_SHUF: [usize; 5] = [9, 4, 13, 0, 18];
    const SERPENT1: [usize; 27] = [
        0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2,
    ];
    const SERPENT2: [usize; 30] = [
        0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5,
    ];
    const BLOCK_BITS: [usize; 6] = [112, 112, 112, 112, 80, 80];

    for seq in 0..num_seqs {
        let mut dif_idx = seq * 150 + 6;
        for slot in 0..27usize {
            if slot % 3 == 0 {
                dif_idx += 1; // skip audio DIF block
            }
            let mut mb_states: Vec<[DvBlockState; 6]> = Vec::with_capacity(5);
            let mut vs_extra_bits: Vec<u8> = Vec::new();
            let mut vs_damaged = false;

            // Pass 1 (per block) and Pass 2 (per macroblock)
            for m in 0..5usize {
                let dif = &frame[(dif_idx + m) * DV_DIF_SIZE..][..DV_DIF_SIZE];
                let qno = usize::from(dif[3] & 0x0F);
                let mut byte_pos = 4usize;
                let mut mb_extra_bits: Vec<u8> = Vec::new();
                let mut mb_damaged = false;
                let mut blocks: [DvBlockState; 6] = std::array::from_fn(|_| DvBlockState {
                    dct_mode: 0,
                    q_idx: 0,
                    class3: false,
                    pos: 0,
                    partial: Vec::new(),
                    coeffs: [0; 64],
                });
                for j in 0..6usize {
                    let bbits = BLOCK_BITS[j];
                    let bbytes = bbits / 8;
                    let mut bs = BitStream::from_bytes(&dif[byte_pos..byte_pos + bbytes], bbits);
                    byte_pos += bbytes;
                    let dc = bs.read_s32(9);
                    let dct_mode = bs.read_u32(1) as usize;
                    let class1 = bs.read_u32(2) as usize;
                    let blk = &mut blocks[j];
                    blk.dct_mode = dct_mode;
                    blk.q_idx = qno + DV_QUANT_OFFSET[class1];
                    blk.class3 = class1 == 3;
                    blk.coeffs[0] = dc * 4 + 1024;
                    dv_decode_ac_stream(&mut bs, blk);
                    if blk.pos >= 64 {
                        bs.push_remaining_to(&mut mb_extra_bits);
                    }
                    if blk.pos >= 64 && blk.pos < 127 {
                        mb_damaged = true;
                        vs_damaged = true;
                    }
                }
                if !mb_damaged && !mb_extra_bits.is_empty() {
                    let mut mb_stream = BitStream {
                        bits: mb_extra_bits,
                        pos: 0,
                    };
                    let mut finished_all = true;
                    for blk in &mut blocks {
                        if blk.pos < 64 && mb_stream.remaining() > 0 {
                            dv_decode_ac_stream(&mut mb_stream, blk);
                            if blk.pos < 64 {
                                finished_all = false;
                                break;
                            }
                            if blk.pos < 127 {
                                vs_damaged = true;
                            }
                        } else if blk.pos < 64 {
                            finished_all = false;
                        }
                    }
                    if finished_all {
                        mb_stream.push_remaining_to(&mut vs_extra_bits);
                    }
                }
                mb_states.push(blocks);
            }

            // Pass 3 (across the 5 macroblocks of the video segment)
            if !vs_damaged && !vs_extra_bits.is_empty() {
                let mut vs_stream = BitStream {
                    bits: vs_extra_bits,
                    pos: 0,
                };
                for blocks in &mut mb_states {
                    for blk in blocks.iter_mut() {
                        if blk.pos < 64 && vs_stream.remaining() > 0 {
                            dv_decode_ac_stream(&mut vs_stream, blk);
                        }
                    }
                }
            }

            // Inverse DCT and macroblock placement
            for (m, blocks) in mb_states.iter().enumerate() {
                let (mb_x, mb_y) = if info.is_420 {
                    let x = (SHUF3[m] + slot / 3) << 1;
                    let y = (SERPENT1[slot] + ((seq + OFF[m]) % num_seqs) * 3) << 1;
                    (x, y)
                } else {
                    let i = (seq + OFF[m]) % num_seqs;
                    let k = slot + if m == 1 || m == 2 { 3 } else { 0 };
                    let x = L_START_SHUF[m] + k / 6;
                    let mut y = SERPENT2[k] + i * 6;
                    if x > 21 {
                        y = y * 2 - i * 6;
                    }
                    (x << 2, y)
                };

                let put_8x8 =
                    |plane: &mut [u8], stride: usize, px: usize, py: usize, b: &[u8; 64]| {
                        for r in 0..8 {
                            let dy = py + r;
                            if dy >= height {
                                continue;
                            }
                            let dst = dy * stride + px;
                            let len = 8.min(stride.saturating_sub(px));
                            plane[dst..dst + len].copy_from_slice(&b[r * 8..r * 8 + len]);
                        }
                    };

                let y_blocks: [[u8; 64]; 4] = std::array::from_fn(|idx| {
                    if blocks[idx].dct_mode == 0 {
                        dv_idct_88(&blocks[idx].coeffs)
                    } else {
                        dv_idct_248(&blocks[idx].coeffs)
                    }
                });
                let px = mb_x * 8;
                let py = mb_y * 8;
                let right_edge_411 = !info.is_420 && mb_x >= 88;
                if info.is_420 || right_edge_411 {
                    // 2x2 arrangement of 8x8 luma blocks (16x16)
                    put_8x8(&mut y_plane, width, px, py, &y_blocks[0]);
                    put_8x8(&mut y_plane, width, px + 8, py, &y_blocks[1]);
                    put_8x8(&mut y_plane, width, px, py + 8, &y_blocks[2]);
                    put_8x8(&mut y_plane, width, px + 8, py + 8, &y_blocks[3]);
                } else {
                    // 4x1 horizontal arrangement of 8x8 luma blocks (32x8)
                    for idx in 0..4 {
                        put_8x8(&mut y_plane, width, px + idx * 8, py, &y_blocks[idx]);
                    }
                }

                // Block 4 is Cr (V), block 5 is Cb (U).
                let cr_pix = if blocks[4].dct_mode == 0 {
                    dv_idct_88(&blocks[4].coeffs)
                } else {
                    dv_idct_248(&blocks[4].coeffs)
                };
                let cb_pix = if blocks[5].dct_mode == 0 {
                    dv_idct_88(&blocks[5].coeffs)
                } else {
                    dv_idct_248(&blocks[5].coeffs)
                };

                if info.is_420 {
                    let cx = (mb_x >> 1) * 8;
                    let cy = (mb_y >> 1) * 8;
                    let cstride = width / 2;
                    for r in 0..8 {
                        let dy = cy + r;
                        if dy >= height / 2 {
                            continue;
                        }
                        let dst = dy * cstride + cx;
                        let len = 8.min(cstride.saturating_sub(cx));
                        cr_420[dst..dst + len].copy_from_slice(&cr_pix[r * 8..r * 8 + len]);
                        cb_420[dst..dst + len].copy_from_slice(&cb_pix[r * 8..r * 8 + len]);
                    }
                } else if right_edge_411 {
                    // Rightmost 16x16 superblock column in 4:1:1 packs two 4x8
                    // vertical halves side-by-side inside one 8x8 chroma block.
                    let cx = (mb_x >> 2) * 8;
                    let cy = mb_y * 8;
                    let cstride = width / 4;
                    for r in 0..8 {
                        if cy + r < height && cx + 4 <= cstride {
                            let d0 = (cy + r) * cstride + cx;
                            cr_411[d0..d0 + 4].copy_from_slice(&cr_pix[r * 8..r * 8 + 4]);
                            cb_411[d0..d0 + 4].copy_from_slice(&cb_pix[r * 8..r * 8 + 4]);
                        }
                        if cy + 8 + r < height && cx + 4 <= cstride {
                            let d1 = (cy + 8 + r) * cstride + cx;
                            cr_411[d1..d1 + 4].copy_from_slice(&cr_pix[r * 8 + 4..r * 8 + 8]);
                            cb_411[d1..d1 + 4].copy_from_slice(&cb_pix[r * 8 + 4..r * 8 + 8]);
                        }
                    }
                } else {
                    let cx = (mb_x >> 2) * 8;
                    let cy = mb_y * 8;
                    let cstride = width / 4;
                    for r in 0..8 {
                        let dy = cy + r;
                        if dy >= height {
                            continue;
                        }
                        let dst = dy * cstride + cx;
                        let len = 8.min(cstride.saturating_sub(cx));
                        cr_411[dst..dst + len].copy_from_slice(&cr_pix[r * 8..r * 8 + len]);
                        cb_411[dst..dst + len].copy_from_slice(&cb_pix[r * 8..r * 8 + len]);
                    }
                }
            }

            dif_idx += 5;
        }
    }

    if !info.is_420 {
        // Convert 4:1:1 (width/4 x height) to 4:2:0 (width/2 x height/2)
        // by vertical averaging of row pairs and horizontal linear interpolation.
        let cw411 = width / 4;
        let cw420 = width / 2;
        let ch420 = height / 2;
        for cy in 0..ch420 {
            let y0 = cy * 2;
            let y1 = (y0 + 1).min(height - 1);
            for cx in 0..cw420 {
                let sx0 = cx / 2;
                let sx1 = (sx0 + 1).min(cw411 - 1);
                let sample = |plane: &[u8]| -> u8 {
                    let a0 = u32::from(plane[y0 * cw411 + sx0]);
                    let a1 = u32::from(plane[y1 * cw411 + sx0]);
                    let avg0 = (a0 + a1 + 1) / 2;
                    if cx % 2 == 0 {
                        avg0 as u8
                    } else {
                        let b0 = u32::from(plane[y0 * cw411 + sx1]);
                        let b1 = u32::from(plane[y1 * cw411 + sx1]);
                        let avg1 = (b0 + b1 + 1) / 2;
                        ((avg0 + avg1 + 1) / 2) as u8
                    }
                };
                cb_420[cy * cw420 + cx] = sample(&cb_411);
                cr_420[cy * cw420 + cx] = sample(&cr_411);
            }
        }
    }

    Ok(LoadedFrame {
        width,
        height,
        luma: y_plane,
        cb: cb_420,
        cr: cr_420,
        field_order: MediaFieldOrder::BottomFieldFirst,
    })
}

fn load_dv_bytes(bytes: &[u8]) -> R<LoadedMedia> {
    let info = probe_iec_dv(bytes)?;
    let frame_count = bytes.len() / info.frame_bytes;
    if frame_count == 0 {
        return Err("DV file holds less than one complete frame".into());
    }
    let mut frames = Vec::with_capacity(frame_count);
    let mut audio_rate = 0u32;
    let mut audio_accum: Vec<Vec<f32>> = Vec::new();
    for idx in 0..frame_count {
        let slice = &bytes[idx * info.frame_bytes..(idx + 1) * info.frame_bytes];
        frames.push(decode_dv_frame_video(slice)?);
        if let Some((sr, tracks)) = decode_dv_frame_audio(slice, info.pal) {
            audio_rate = sr;
            if audio_accum.len() < tracks.len() {
                audio_accum.resize_with(tracks.len(), Vec::new);
            }
            for (t, samples) in tracks.into_iter().enumerate() {
                audio_accum[t].extend_from_slice(&samples);
            }
        }
    }
    let mut audio_tracks = Vec::new();
    for (idx, samples) in audio_accum.into_iter().enumerate() {
        if !samples.is_empty() && audio_rate > 0 {
            audio_tracks.push(PreservedAudio::Pcm {
                samples,
                sample_rate: audio_rate,
                channels: 2,
                language: *b"und",
                name: format!("DV Audio {}", idx + 1),
            });
        }
    }
    Ok(LoadedMedia {
        format: "dv",
        width: info.width as usize,
        height: info.height as usize,
        fps: info.fps,
        frames,
        audio_tracks,
    })
}

// ---------------------------------------------------------------------------
// ADTS AAC frame splitter (for MPEG-TS / M2TS AAC audio tracks)
// ---------------------------------------------------------------------------

const ADTS_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn split_adts_aac(data: &[u8]) -> Option<(u32, u16, [u8; 2], Vec<Vec<u8>>)> {
    let mut pos = 0usize;
    let mut frames = Vec::new();
    let mut rate = 48_000u32;
    let mut channels = 2u16;
    let mut config = [0x11, 0x90];
    while pos + 7 <= data.len() {
        if data[pos] != 0xFF || (data[pos + 1] & 0xF0) != 0xF0 {
            pos += 1;
            continue;
        }
        let no_crc = (data[pos + 1] & 1) != 0;
        let hdr_len = if no_crc { 7 } else { 9 };
        let profile = ((data[pos + 2] >> 6) & 3) + 1;
        let freq_idx = ((data[pos + 2] >> 2) & 0x0F) as usize;
        let chan_cfg = ((data[pos + 2] & 1) << 2) | (data[pos + 3] >> 6);
        let frame_len = ((usize::from(data[pos + 3] & 3)) << 11)
            | (usize::from(data[pos + 4]) << 3)
            | usize::from(data[pos + 5] >> 5);
        if frame_len < hdr_len || pos + frame_len > data.len() || freq_idx >= ADTS_RATES.len() {
            pos += 1;
            continue;
        }
        if frames.is_empty() {
            rate = ADTS_RATES[freq_idx];
            channels = match chan_cfg {
                1 => 1,
                2 => 2,
                6 => 6,
                c if c > 0 => u16::from(c),
                _ => 2,
            };
            let word = (u16::from(profile) << 11)
                | ((freq_idx as u16) << 7)
                | (u16::from(chan_cfg.max(1)) << 3);
            config = word.to_be_bytes();
        }
        let mut raw = data[pos + hdr_len..pos + frame_len].to_vec();
        let _ = mp4::clean_aac_sample(&mut raw);
        frames.push(raw);
        pos += frame_len;
    }
    if frames.is_empty() {
        None
    } else {
        Some((rate, channels, config, frames))
    }
}

/// Parse sample rate and channel count from the first valid ADTS AAC header.
pub fn probe_adts_header(data: &[u8]) -> Option<(u32, u16)> {
    split_adts_aac(data).map(|(sr, ch, _, _)| (sr, ch))
}

// ---------------------------------------------------------------------------
// Container loaders: VOB / IFO / M2TS / TS / MP4 / AVI / MPEG-2 ES / DISCTAPE1
// ---------------------------------------------------------------------------

fn take_ifo_audio<'a>(
    ifo_audio: &'a [IfoAudioInfo],
    used: &mut [bool],
    codec: &str,
) -> Option<&'a IfoAudioInfo> {
    if let Some((i, info)) = ifo_audio
        .iter()
        .enumerate()
        .find(|(i, info)| !used[*i] && info.codec == codec)
    {
        used[i] = true;
        return Some(info);
    }
    if let Some((i, info)) = ifo_audio.iter().enumerate().find(|(i, _)| !used[*i]) {
        used[i] = true;
        return Some(info);
    }
    None
}

fn decode_ps_audio_tracks(
    audio_map: BTreeMap<(u8, Option<u8>), Vec<u8>>,
    ifo_audio: &[IfoAudioInfo],
) -> R<Vec<PreservedAudio>> {
    let mut out = Vec::new();
    let mut used = vec![false; ifo_audio.len()];
    for (idx, ((stream_id, substream), data)) in audio_map.into_iter().enumerate() {
        if data.is_empty() {
            continue;
        }
        if matches!(substream, Some(0x80..=0x87)) {
            let meta = take_ifo_audio(ifo_audio, &mut used, "ac3");
            let lang = meta.map_or(*b"und", |m| m.language);
            let name = language_display_name(lang, idx);
            let split = ac3::split_syncframes(&data);
            let Some(first) = split.frames.first() else {
                return Err(format!(
                    "Program stream AC-3 audio track {} has no valid syncframes",
                    idx + 1
                ));
            };
            let Some(info) = ac3::parse_frame_header(first) else {
                return Err(format!(
                    "Program stream AC-3 audio track {} has an unreadable header",
                    idx + 1
                ));
            };
            out.push(PreservedAudio::Ac3 {
                frames: split.frames,
                sample_rate: info.sample_rate.max(1),
                channels: info.channels.max(1),
                language: lang,
                name,
            });
        } else if matches!(substream, Some(0x88..=0x8F)) {
            return Err(format!(
                "Program stream audio track {} uses DTS which has no built-in preservation muxer",
                idx + 1
            ));
        } else if matches!(substream, Some(0xA0..=0xA7)) {
            let meta = take_ifo_audio(ifo_audio, &mut used, "pcm");
            let lang = meta.map_or(*b"und", |m| m.language);
            let name = language_display_name(lang, idx);
            let sample_rate = meta.map_or(48_000, |m| m.sample_rate.max(1));
            let channels = meta.map_or(2, |m| m.channels.max(1));
            // DVD LPCM: big-endian 16-bit PCM.
            let mut samples = Vec::with_capacity(data.len() / 2);
            for pair in data.chunks_exact(2) {
                let s = i16::from_be_bytes([pair[0], pair[1]]);
                samples.push(f32::from(s) / 32768.0);
            }
            if !samples.is_empty() {
                out.push(PreservedAudio::Pcm {
                    samples,
                    sample_rate,
                    channels,
                    language: lang,
                    name,
                });
            }
        } else if (0xC0..=0xDF).contains(&stream_id) {
            let meta = take_ifo_audio(ifo_audio, &mut used, "mp2");
            let lang = meta.map_or(*b"und", |m| m.language);
            let name = language_display_name(lang, idx);
            let decoded = mp2::decode_pcm(&data).map_err(|e| {
                format!(
                    "Program stream MPEG audio track {} decode failed: {e}",
                    idx + 1
                )
            })?;
            if !decoded.samples.is_empty() {
                out.push(PreservedAudio::Pcm {
                    samples: decoded.samples,
                    sample_rate: decoded.sample_rate.max(1),
                    channels: decoded.channels.max(1) as u16,
                    language: lang,
                    name,
                });
            }
        }
    }
    Ok(out)
}

fn load_vob_files(
    paths: &[PathBuf],
    format: &'static str,
    ifo_audio: &[IfoAudioInfo],
) -> R<LoadedMedia> {
    let mut reader = Mpeg2Reader::new();
    let mut frames = Vec::new();
    let mut audio_map: BTreeMap<(u8, Option<u8>), Vec<u8>> = BTreeMap::new();
    let mut fps = (30000u32, 1001u32);
    let mut saw_seq = false;
    let mut seq_buf = Vec::new();

    for path in paths {
        let mut demuxer = PsDemuxer::open(path)?.all_audio();
        while let Some(chunk) = demuxer.next_chunk()? {
            match chunk.kind {
                EsKind::Video => {
                    if !saw_seq {
                        seq_buf.extend_from_slice(&chunk.data);
                        if let Some(seq) = mpeg2::find_sequence_header(&seq_buf) {
                            fps = (seq.frame_rate_num, seq.frame_rate_den);
                            saw_seq = true;
                        } else if seq_buf.len() > 256 * 1024 {
                            seq_buf.drain(..seq_buf.len() - 4096);
                        }
                    }
                    reader.push(&chunk.data);
                    for f in reader.next_pictures()? {
                        frames.push(LoadedFrame {
                            width: f.width,
                            height: f.height,
                            luma: f.y,
                            cb: f.cb,
                            cr: f.cr,
                            field_order: if f.top_field_first {
                                MediaFieldOrder::TopFieldFirst
                            } else {
                                MediaFieldOrder::BottomFieldFirst
                            },
                        });
                    }
                }
                EsKind::Audio => {
                    audio_map
                        .entry((chunk.stream_id, chunk.substream_id))
                        .or_default()
                        .extend_from_slice(&chunk.data);
                }
            }
        }
    }
    reader.finish();
    for f in reader.next_pictures()? {
        frames.push(LoadedFrame {
            width: f.width,
            height: f.height,
            luma: f.y,
            cb: f.cb,
            cr: f.cr,
            field_order: if f.top_field_first {
                MediaFieldOrder::TopFieldFirst
            } else {
                MediaFieldOrder::BottomFieldFirst
            },
        });
    }
    let Some(first) = frames.first() else {
        return Err("The program stream holds no decodable video pictures".into());
    };
    let (width, height) = (first.width, first.height);
    let audio_tracks = decode_ps_audio_tracks(audio_map, ifo_audio)?;
    Ok(LoadedMedia {
        format,
        width,
        height,
        fps,
        frames,
        audio_tracks,
    })
}

fn load_transport_bytes(bytes: &[u8]) -> R<LoadedMedia> {
    let (pkt_size, _) =
        transport::packet_layout(bytes).ok_or("Invalid MPEG transport stream sync")?;
    let format = if pkt_size == 192 { "m2ts" } else { "ts" };
    let tracks = transport::demux(bytes)?;
    let mut frames = Vec::new();
    let mut fps = (30000u32, 1001u32);
    if let Some(video) = tracks.iter().find(|t| t.codec == TsCodec::Video) {
        if let Some(seq) = mpeg2::find_sequence_header(&video.bytes) {
            fps = (seq.frame_rate_num, seq.frame_rate_den);
        }
        let mut reader = Mpeg2Reader::new();
        reader.push(&video.bytes);
        reader.finish();
        for f in reader.next_pictures()? {
            frames.push(LoadedFrame {
                width: f.width,
                height: f.height,
                luma: f.y,
                cb: f.cb,
                cr: f.cr,
                field_order: if f.top_field_first {
                    MediaFieldOrder::TopFieldFirst
                } else {
                    MediaFieldOrder::BottomFieldFirst
                },
            });
        }
    } else if let Some(video) = tracks.iter().find(|t| t.codec == TsCodec::H264) {
        let mut decoder = BaselineH264Decoder::from_annexb(&video.bytes)?;
        let decoded = decoder.decode_annexb_stream(&video.bytes)?;
        fps = (25, 1);
        for f in decoded {
            let field_order = match f.field_order {
                H264FieldOrder::TopFieldFirst => MediaFieldOrder::TopFieldFirst,
                H264FieldOrder::BottomFieldFirst => MediaFieldOrder::BottomFieldFirst,
                H264FieldOrder::Unknown | H264FieldOrder::Progressive => MediaFieldOrder::Unknown,
            };
            frames.push(LoadedFrame {
                width: f.width,
                height: f.height,
                luma: f.y,
                cb: f.u,
                cr: f.v,
                field_order,
            });
        }
    } else if let Some(video) = tracks
        .iter()
        .find(|t| matches!(t.codec, TsCodec::Hevc | TsCodec::Vc1))
    {
        return Err(format!(
            "This transport video codec ({}) is only supported in lossless preservation mode",
            if video.codec == TsCodec::Hevc {
                "HEVC"
            } else {
                "VC-1"
            }
        ));
    } else {
        return Err("Transport stream holds no video track".into());
    }
    let Some(first) = frames.first() else {
        return Err("Transport stream holds no decodable pictures".into());
    };
    let (width, height) = (first.width, first.height);
    let mut audio_tracks = Vec::new();
    for (idx, track) in tracks
        .iter()
        .filter(|t| !matches!(t.codec, TsCodec::Video | TsCodec::H264))
        .enumerate()
    {
        let lang = track.language;
        let name = language_display_name(lang, idx);
        match track.codec {
            TsCodec::Ac3 => {
                if track.bytes.is_empty() {
                    continue;
                }
                let split = ac3::split_syncframes(&track.bytes);
                let Some(first_frame) = split.frames.first() else {
                    return Err(format!(
                        "Transport stream AC-3 audio track {} has no valid syncframes",
                        idx + 1
                    ));
                };
                let Some(info) = ac3::parse_frame_header(first_frame) else {
                    return Err(format!(
                        "Transport stream AC-3 audio track {} has an unreadable header",
                        idx + 1
                    ));
                };
                audio_tracks.push(PreservedAudio::Ac3 {
                    frames: split.frames,
                    sample_rate: info.sample_rate.max(1),
                    channels: info.channels.max(1),
                    language: lang,
                    name,
                });
            }
            TsCodec::Aac => {
                if track.bytes.is_empty() {
                    continue;
                }
                let Some((sr, ch, cfg, aac_frames)) = split_adts_aac(&track.bytes) else {
                    return Err(format!(
                        "Transport stream AAC audio track {} has no valid ADTS frames",
                        idx + 1
                    ));
                };
                audio_tracks.push(PreservedAudio::Aac {
                    frames: aac_frames,
                    sample_rate: sr,
                    channels: ch,
                    config: cfg,
                    raw_config: cfg.to_vec(),
                    language: lang,
                    name,
                });
            }
            TsCodec::MpegAudio => {
                if track.bytes.is_empty() {
                    continue;
                }
                let decoded = mp2::decode_pcm(&track.bytes).map_err(|e| {
                    format!(
                        "Transport stream MPEG audio track {} decode failed: {e}",
                        idx + 1
                    )
                })?;
                if !decoded.samples.is_empty() {
                    audio_tracks.push(PreservedAudio::Pcm {
                        samples: decoded.samples,
                        sample_rate: decoded.sample_rate.max(1),
                        channels: decoded.channels.max(1) as u16,
                        language: lang,
                        name,
                    });
                }
            }
            TsCodec::Lpcm => {
                if track.bytes.is_empty() {
                    continue;
                }
                // MPEG-TS LPCM follows the DVD convention: big-endian 16-bit PCM.
                let mut samples = Vec::with_capacity(track.bytes.len() / 2);
                for pair in track.bytes.chunks_exact(2) {
                    let s = i16::from_be_bytes([pair[0], pair[1]]);
                    samples.push(f32::from(s) / 32768.0);
                }
                if !samples.is_empty() {
                    audio_tracks.push(PreservedAudio::Pcm {
                        samples,
                        sample_rate: 48_000,
                        channels: 2,
                        language: lang,
                        name,
                    });
                }
            }
            TsCodec::Eac3 | TsCodec::Dts | TsCodec::TrueHd => {
                return Err(format!(
                    "Transport stream audio track {} uses {} which has no built-in preservation muxer",
                    idx + 1,
                    match track.codec {
                        TsCodec::Eac3 => "E-AC-3",
                        TsCodec::Dts => "DTS",
                        _ => "TrueHD",
                    }
                ));
            }
            TsCodec::Video | TsCodec::H264 | TsCodec::Hevc | TsCodec::Vc1 | TsCodec::Pgs => {}
        }
    }
    Ok(LoadedMedia {
        format,
        width,
        height,
        fps,
        frames,
        audio_tracks,
    })
}

fn load_mp4_file(path: &Path) -> R<LoadedMedia> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("MP4 source holds no video track")?;
    let mut file = File::open(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let fps = if video.sample_delta > 0 && video.timescale > 0 {
        (video.timescale, video.sample_delta)
    } else {
        (25, 1)
    };
    let container_field_order = match video.field_order {
        Some((1, _)) => Some(MediaFieldOrder::Progressive),
        Some((2, 1 | 9)) => Some(MediaFieldOrder::TopFieldFirst),
        Some((2, 6 | 14)) => Some(MediaFieldOrder::BottomFieldFirst),
        Some((2, _)) => Some(MediaFieldOrder::Unknown),
        _ => None,
    };
    let mut frames = Vec::with_capacity(video.sizes.len());
    if matches!(video.codec.as_str(), "avc1" | "avc3") {
        let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
        let mut ordered: Vec<(i128, usize, LoadedFrame)> = Vec::with_capacity(video.sizes.len());
        let mut dts = 0i128;
        for index in 0..video.sizes.len() {
            let sample = mp4::read_sample(&mut file, video, index)?;
            let f = decoder.decode_avcc_sample(&sample)?;
            let pts = dts + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            let dur = video
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(video.sample_delta.max(1));
            dts += i128::from(dur.max(1));
            let resolved_field_order = match f.field_order {
                H264FieldOrder::TopFieldFirst => MediaFieldOrder::TopFieldFirst,
                H264FieldOrder::BottomFieldFirst => MediaFieldOrder::BottomFieldFirst,
                H264FieldOrder::Unknown => match container_field_order {
                    Some(
                        order
                        @ (MediaFieldOrder::TopFieldFirst | MediaFieldOrder::BottomFieldFirst),
                    ) => order,
                    _ => MediaFieldOrder::Unknown,
                },
                H264FieldOrder::Progressive => match container_field_order {
                    Some(
                        order @ (MediaFieldOrder::TopFieldFirst
                        | MediaFieldOrder::BottomFieldFirst
                        | MediaFieldOrder::Unknown),
                    ) => order,
                    _ => MediaFieldOrder::Progressive,
                },
            };
            ordered.push((
                pts,
                index,
                LoadedFrame {
                    width: f.width,
                    height: f.height,
                    luma: f.y,
                    cb: f.u,
                    cr: f.v,
                    field_order: resolved_field_order,
                },
            ));
        }
        ordered.sort_by_key(|(pts, idx, _)| (*pts, *idx));
        frames.extend(ordered.into_iter().map(|(_, _, f)| f));
    } else {
        // Attempt MPEG-2 elementary stream inside MP4 samples (`mp4v`/`m2v1`/`mp2v`).
        let mut reader = Mpeg2Reader::new();
        for index in 0..video.sizes.len() {
            let sample = mp4::read_sample(&mut file, video, index)?;
            reader.push(&sample);
            for f in reader.next_pictures()? {
                frames.push(LoadedFrame {
                    width: f.width,
                    height: f.height,
                    luma: f.y,
                    cb: f.cb,
                    cr: f.cr,
                    field_order: if f.top_field_first {
                        MediaFieldOrder::TopFieldFirst
                    } else {
                        MediaFieldOrder::BottomFieldFirst
                    },
                });
            }
        }
        reader.finish();
        for f in reader.next_pictures()? {
            frames.push(LoadedFrame {
                width: f.width,
                height: f.height,
                luma: f.y,
                cb: f.cb,
                cr: f.cr,
                field_order: if f.top_field_first {
                    MediaFieldOrder::TopFieldFirst
                } else {
                    MediaFieldOrder::BottomFieldFirst
                },
            });
        }
    }
    let Some(first) = frames.first() else {
        return Err(format!(
            "MP4 video codec '{}' could not be decoded",
            video.codec
        ));
    };
    let (width, height) = (first.width, first.height);
    let mut audio_tracks = Vec::new();
    for (idx, track) in tracks.iter().filter(|t| &t.handler == b"soun").enumerate() {
        let lang = track.language;
        let name = if track.name.trim().is_empty() {
            language_display_name(lang, idx)
        } else {
            track.name.clone()
        };
        if track.is_ac3 {
            let mut ac3_frames = Vec::with_capacity(track.sizes.len());
            for i in 0..track.sizes.len() {
                ac3_frames.push(mp4::read_sample(&mut file, track, i)?);
            }
            if !ac3_frames.is_empty() {
                audio_tracks.push(PreservedAudio::Ac3 {
                    frames: ac3_frames,
                    sample_rate: track.sample_rate.max(1),
                    channels: track.channels.max(1),
                    language: lang,
                    name,
                });
            }
        } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let mut raw = Vec::new();
            for i in 0..track.sizes.len() {
                raw.extend_from_slice(&mp4::read_sample(&mut file, track, i)?);
            }
            if !raw.is_empty() {
                let decoded = mp2::decode_pcm(&raw).map_err(|e| {
                    format!(
                        "MP4 audio track {} ('{}') decode failed: {e}",
                        idx + 1,
                        track.codec
                    )
                })?;
                if !decoded.samples.is_empty() {
                    audio_tracks.push(PreservedAudio::Pcm {
                        samples: decoded.samples,
                        sample_rate: decoded.sample_rate.max(1),
                        channels: decoded.channels.max(1) as u16,
                        language: lang,
                        name,
                    });
                }
            }
        } else if track.codec == "mp4a" || track.codec.is_empty() {
            let mut aac_frames = Vec::with_capacity(track.sizes.len());
            for i in 0..track.sizes.len() {
                let mut sample = mp4::read_sample(&mut file, track, i)?;
                let _ = mp4::clean_aac_sample(&mut sample);
                aac_frames.push(sample);
            }
            if !aac_frames.is_empty() {
                audio_tracks.push(PreservedAudio::Aac {
                    frames: aac_frames,
                    sample_rate: track.sample_rate.max(1),
                    channels: track.channels.max(1),
                    config: track.audio_specific_config,
                    raw_config: track.aac_config().to_vec(),
                    language: lang,
                    name,
                });
            }
        } else {
            return Err(format!(
                "MP4 audio track {} uses unsupported codec '{}'",
                idx + 1,
                track.codec
            ));
        }
    }
    Ok(LoadedMedia {
        format: "mp4",
        width,
        height,
        fps,
        frames,
        audio_tracks,
    })
}

fn load_avi_file(path: &Path) -> R<LoadedMedia> {
    let survey = legacy_intake::probe(path)?;
    let demuxed = legacy_intake::demux(path)?;
    let video_info = survey
        .video
        .as_ref()
        .ok_or("AVI source holds no video stream")?;
    let fps = video_info.fps.unwrap_or((30000, 1001));
    let mut file = File::open(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let mut frames = Vec::new();
    let mut audio_buffers: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let label_low = video_info.label.to_ascii_lowercase();
    let w = video_info.width as usize;
    let h = video_info.height as usize;

    for pkt in &demuxed.packets {
        let Some(end) = pkt.offset.checked_add(pkt.size) else {
            return Err("AVI packet offset overflows".into());
        };
        if end > file_len {
            return Err("AVI packet extends past end of file".into());
        }
        let pkt_size = usize::try_from(pkt.size).map_err(|_| "AVI packet size overflows")?;
        let mut payload = vec![0u8; pkt_size];
        file.seek(SeekFrom::Start(pkt.offset))
            .map_err(|e| format!("seek {}: {e}", path.display()))?;
        file.read_exact(&mut payload)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        match pkt.kind {
            legacy_intake::PacketKind::Video => {
                if payload.is_empty() {
                    continue;
                }
                if video_info.codec == legacy_intake::LegacyCodec::Dv
                    || matches!(
                        label_low.as_str(),
                        "dvsd" | "dvhd" | "dv25" | "dv" | "dv  " | "cdvc"
                    )
                    || is_iec_dv_frame(&payload)
                {
                    frames.push(decode_dv_frame_video(&payload)?);
                } else if matches!(label_low.as_str(), "i420" | "iyuv" | "yv12")
                    && w >= 2
                    && h >= 2
                    && w % 2 == 0
                    && h % 2 == 0
                {
                    let ylen = w.checked_mul(h).ok_or("AVI frame dimensions overflow")?;
                    let clen = (w / 2)
                        .checked_mul(h / 2)
                        .ok_or("AVI frame dimensions overflow")?;
                    let needed = clen
                        .checked_mul(2)
                        .and_then(|c| ylen.checked_add(c))
                        .ok_or("AVI frame dimensions overflow")?;
                    if payload.len() >= needed {
                        let (cb, cr) = if label_low == "yv12" {
                            (
                                payload[ylen + clen..ylen + 2 * clen].to_vec(),
                                payload[ylen..ylen + clen].to_vec(),
                            )
                        } else {
                            (
                                payload[ylen..ylen + clen].to_vec(),
                                payload[ylen + clen..ylen + 2 * clen].to_vec(),
                            )
                        };
                        frames.push(LoadedFrame {
                            width: w,
                            height: h,
                            luma: payload[..ylen].to_vec(),
                            cb,
                            cr,
                            field_order: MediaFieldOrder::Unknown,
                        });
                    }
                } else if matches!(label_low.as_str(), "yuy2" | "yuyv" | "uyvy")
                    && w >= 2
                    && h >= 2
                    && w % 2 == 0
                    && h % 2 == 0
                {
                    let ylen = w.checked_mul(h).ok_or("AVI frame dimensions overflow")?;
                    let clen = (w / 2)
                        .checked_mul(h / 2)
                        .ok_or("AVI frame dimensions overflow")?;
                    let packed = ylen.checked_mul(2).ok_or("AVI frame dimensions overflow")?;
                    if payload.len() < packed {
                        continue;
                    }
                    let uyvy = label_low == "uyvy";
                    let mut luma = vec![16u8; ylen];
                    let mut cb = vec![128u8; clen];
                    let mut cr = vec![128u8; clen];
                    for y in 0..h {
                        for x2 in 0..w / 2 {
                            let p = (y * w + x2 * 2) * 2;
                            let (y0, u, y1, v) = if uyvy {
                                (payload[p + 1], payload[p], payload[p + 3], payload[p + 2])
                            } else {
                                (payload[p], payload[p + 1], payload[p + 2], payload[p + 3])
                            };
                            luma[y * w + x2 * 2] = y0;
                            luma[y * w + x2 * 2 + 1] = y1;
                            if y % 2 == 0 {
                                cb[(y / 2) * (w / 2) + x2] = u;
                                cr[(y / 2) * (w / 2) + x2] = v;
                            }
                        }
                    }
                    frames.push(LoadedFrame {
                        width: w,
                        height: h,
                        luma,
                        cb,
                        cr,
                        field_order: MediaFieldOrder::Unknown,
                    });
                } else if (label_low.is_empty()
                    || label_low == "dib"
                    || label_low == "dib "
                    || label_low == "\0\0\0\0"
                    || label_low == "rgb"
                    || label_low == "rgb ")
                    && w >= 2
                    && h >= 2
                    && w % 2 == 0
                    && h % 2 == 0
                {
                    // Uncompressed bottom-up 24-bit BGR AVI frame -> 4:2:0 YUV.
                    let ylen = w.checked_mul(h).ok_or("AVI frame dimensions overflow")?;
                    let clen = (w / 2)
                        .checked_mul(h / 2)
                        .ok_or("AVI frame dimensions overflow")?;
                    let row_bytes = w.checked_mul(3).ok_or("AVI frame dimensions overflow")?;
                    let stride = row_bytes
                        .checked_add(3)
                        .ok_or("AVI frame dimensions overflow")?
                        & !3;
                    let rgb_needed = stride
                        .checked_mul(h)
                        .ok_or("AVI frame dimensions overflow")?;
                    if payload.len() < rgb_needed {
                        continue;
                    }
                    let mut luma = vec![16u8; ylen];
                    let mut cb = vec![128u8; clen];
                    let mut cr = vec![128u8; clen];
                    for y in 0..h {
                        let src_y = h - 1 - y;
                        let row = src_y * stride;
                        for x in 0..w {
                            let p = row + x * 3;
                            if p + 2 >= payload.len() {
                                continue;
                            }
                            let b = f64::from(payload[p]);
                            let g = f64::from(payload[p + 1]);
                            let r = f64::from(payload[p + 2]);
                            let yv = (16.0 + (65.738 * r + 129.057 * g + 25.064 * b) / 256.0)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            luma[y * w + x] = yv;
                            if y % 2 == 0 && x % 2 == 0 {
                                let u = (128.0 + (-37.945 * r - 74.494 * g + 112.439 * b) / 256.0)
                                    .round()
                                    .clamp(0.0, 255.0)
                                    as u8;
                                let v = (128.0 + (112.439 * r - 94.154 * g - 18.285 * b) / 256.0)
                                    .round()
                                    .clamp(0.0, 255.0)
                                    as u8;
                                cb[(y / 2) * (w / 2) + (x / 2)] = u;
                                cr[(y / 2) * (w / 2) + (x / 2)] = v;
                            }
                        }
                    }
                    frames.push(LoadedFrame {
                        width: w,
                        height: h,
                        luma,
                        cb,
                        cr,
                        field_order: MediaFieldOrder::Progressive,
                    });
                } else {
                    return Err(format!(
                        "AVI video codec '{}' has no built-in picture decoder",
                        video_info.label
                    ));
                }
            }
            legacy_intake::PacketKind::Audio => {
                let tid = pkt.track.unwrap_or(0);
                audio_buffers
                    .entry(tid)
                    .or_default()
                    .extend_from_slice(&payload);
            }
        }
    }
    let Some(first) = frames.first() else {
        return Err("AVI source holds no decodable video pictures".into());
    };
    let (width, height) = (first.width, first.height);
    let mut audio_tracks = Vec::new();
    for (idx, (tid, raw)) in audio_buffers.into_iter().enumerate() {
        if raw.is_empty() {
            continue;
        }
        let meta = survey.audio.get(tid as usize);
        let sr = meta.and_then(|a| a.sample_rate).unwrap_or(48_000);
        let ch = meta.and_then(|a| a.channels).unwrap_or(2) as u16;
        let bits = meta.and_then(|a| a.bits).unwrap_or(16);
        let codec = meta
            .map(|a| a.codec)
            .unwrap_or(legacy_intake::LegacyCodec::Pcm);
        match codec {
            legacy_intake::LegacyCodec::Ac3 => {
                let split = ac3::split_syncframes(&raw);
                let Some(first_f) = split.frames.first() else {
                    return Err(format!(
                        "AVI AC-3 audio track {} has no valid syncframes",
                        idx + 1
                    ));
                };
                let Some(info) = ac3::parse_frame_header(first_f) else {
                    return Err(format!(
                        "AVI AC-3 audio track {} has an unreadable header",
                        idx + 1
                    ));
                };
                audio_tracks.push(PreservedAudio::Ac3 {
                    frames: split.frames,
                    sample_rate: info.sample_rate.max(1),
                    channels: info.channels.max(1),
                    language: *b"und",
                    name: format!("Audio {}", idx + 1),
                });
            }
            legacy_intake::LegacyCodec::Aac => {
                let Some((aac_sr, aac_ch, cfg, aac_frames)) = split_adts_aac(&raw) else {
                    return Err(format!(
                        "AVI AAC audio track {} has no valid ADTS frames",
                        idx + 1
                    ));
                };
                audio_tracks.push(PreservedAudio::Aac {
                    frames: aac_frames,
                    sample_rate: aac_sr,
                    channels: aac_ch,
                    config: cfg,
                    raw_config: cfg.to_vec(),
                    language: *b"und",
                    name: format!("Audio {}", idx + 1),
                });
            }
            legacy_intake::LegacyCodec::Pcm => {
                let samples: Vec<f32> = match bits {
                    8 => raw
                        .iter()
                        .map(|&b| (f32::from(b) - 128.0) / 128.0)
                        .collect(),
                    24 => raw
                        .chunks_exact(3)
                        .map(|c| {
                            let v = ((i32::from(c[2] as i8)) << 16)
                                | (i32::from(c[1]) << 8)
                                | i32::from(c[0]);
                            v as f32 / 8_388_608.0
                        })
                        .collect(),
                    32 => raw
                        .chunks_exact(4)
                        .map(|c| {
                            i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0
                        })
                        .collect(),
                    _ => raw
                        .chunks_exact(2)
                        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                        .collect(),
                };
                if !samples.is_empty() {
                    audio_tracks.push(PreservedAudio::Pcm {
                        samples,
                        sample_rate: sr.max(1),
                        channels: ch.max(1),
                        language: *b"und",
                        name: format!("Audio {}", idx + 1),
                    });
                }
            }
            legacy_intake::LegacyCodec::Mp2 => {
                let decoded = mp2::decode_pcm(&raw)
                    .map_err(|e| format!("AVI MPEG audio track {} decode failed: {e}", idx + 1))?;
                if !decoded.samples.is_empty() {
                    audio_tracks.push(PreservedAudio::Pcm {
                        samples: decoded.samples,
                        sample_rate: decoded.sample_rate.max(1),
                        channels: decoded.channels.max(1) as u16,
                        language: *b"und",
                        name: format!("Audio {}", idx + 1),
                    });
                }
            }
            other => {
                return Err(format!(
                    "AVI audio track {} uses unsupported codec {}",
                    idx + 1,
                    other.name()
                ));
            }
        }
    }
    Ok(LoadedMedia {
        format: "avi",
        width,
        height,
        fps,
        frames,
        audio_tracks,
    })
}

fn load_mpeg2_es(bytes: &[u8]) -> R<LoadedMedia> {
    let seq = mpeg2::find_sequence_header(bytes)
        .ok_or("MPEG-2 elementary stream has no sequence header")?;
    let mut reader = Mpeg2Reader::new();
    reader.push(bytes);
    reader.finish();
    let decoded = reader.next_pictures()?;
    if decoded.is_empty() {
        return Err("MPEG-2 elementary stream holds no decodable pictures".into());
    }
    let frames: Vec<LoadedFrame> = decoded
        .into_iter()
        .map(|f| LoadedFrame {
            width: f.width,
            height: f.height,
            luma: f.y,
            cb: f.cb,
            cr: f.cr,
            field_order: if f.top_field_first {
                MediaFieldOrder::TopFieldFirst
            } else {
                MediaFieldOrder::BottomFieldFirst
            },
        })
        .collect();
    let (width, height) = (frames[0].width, frames[0].height);
    Ok(LoadedMedia {
        format: "mpeg2",
        width,
        height,
        fps: (seq.frame_rate_num, seq.frame_rate_den),
        frames,
        audio_tracks: Vec::new(),
    })
}

fn read_disctape_file(path: &Path, size: Option<(usize, usize)>) -> R<LoadedMedia> {
    let tape = crate::vhs_restore::read_container(path)?;
    if let Some((sw, sh)) = size {
        if sw != tape.width || sh != tape.height {
            return Err(format!(
                "{} is a {}x{} capture, the size says {sw}x{sh}",
                path.display(),
                tape.width,
                tape.height
            ));
        }
    }
    let frames: Vec<LoadedFrame> = tape
        .frames
        .into_iter()
        .map(|f| LoadedFrame {
            width: f.width,
            height: f.height,
            luma: f.luma,
            cb: f.cb,
            cr: f.cr,
            field_order: match f.field_order {
                crate::vhs_restore::FieldOrder::Unknown => MediaFieldOrder::Unknown,
                crate::vhs_restore::FieldOrder::Progressive => MediaFieldOrder::Progressive,
                crate::vhs_restore::FieldOrder::TopFieldFirst => MediaFieldOrder::TopFieldFirst,
                crate::vhs_restore::FieldOrder::BottomFieldFirst => {
                    MediaFieldOrder::BottomFieldFirst
                }
            },
        })
        .collect();
    let mut audio_tracks = Vec::new();
    if tape.channels > 0 && !tape.samples.is_empty() {
        let channels = u16::try_from(tape.channels)
            .map_err(|_| format!("Capture holds {} sound channels", tape.channels))?;
        audio_tracks.push(PreservedAudio::Pcm {
            samples: tape.samples,
            sample_rate: tape.sample_rate.max(1),
            channels,
            language: *b"und",
            name: "Tape Audio".to_owned(),
        });
    }
    Ok(LoadedMedia {
        format: "disctape",
        width: tape.width,
        height: tape.height,
        fps: (30000, 1001),
        frames,
        audio_tracks,
    })
}

/// Load any supported tape capture, legacy container (`vob`, `ifo`, `m2ts`,
/// `mts`, `ts`, `dv`, `mp4`, `mov`, `avi`, `m2v`), or raw 4:2:0 picture file.
pub fn load_media(
    path: &str,
    size: Option<(usize, usize)>,
    default_order: MediaFieldOrder,
) -> R<LoadedMedia> {
    let p = Path::new(path);
    validate_media_source_path(p)?;
    if p.is_dir() {
        // Accept a VIDEO_TS directory or disc root containing VIDEO_TS.
        let sub_vts = p.join("VIDEO_TS");
        let video_ts = if std::fs::symlink_metadata(&sub_vts)
            .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_dir())
        {
            sub_vts
        } else {
            p.to_path_buf()
        };
        let ifo = video_ts.join("VTS_01_0.IFO");
        let fallback_ifo = video_ts.join("VIDEO_TS.IFO");
        let is_reg = |cand: &Path| {
            std::fs::symlink_metadata(cand)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file())
        };
        let chosen = if is_reg(&ifo) {
            ifo
        } else if is_reg(&fallback_ifo) {
            fallback_ifo
        } else {
            return Err(format!("{path} is a directory with no DVD IFO/VOB media"));
        };
        return load_media(
            chosen.to_str().ok_or("Invalid path encoding")?,
            size,
            default_order,
        );
    }
    // Peek a 16 KiB header first so streaming formats (DISCTAPE1, VOB, MP4, AVI)
    // do not double peak memory before dispatching to their file-backed readers.
    let mut head = vec![0u8; 16384];
    let head_len = {
        let mut f = File::open(p).map_err(|e| format!("read {path}: {e}"))?;
        let mut filled = 0usize;
        while filled < head.len() {
            match f.read(&mut head[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("read {path}: {e}")),
            }
        }
        filled
    };
    head.truncate(head_len);
    if head.starts_with(&TAPE_CONTAINER_MAGIC) {
        return read_disctape_file(p, size);
    }
    if is_dvd_ifo(&head) {
        let file_len = std::fs::symlink_metadata(p)
            .map_err(|e| format!("read {path}: {e}"))?
            .len();
        check_tape_allocation_budget(file_len, "tape media file read")?;
        let bytes = std::fs::read(p).map_err(|e| format!("read {path}: {e}"))?;
        let mut info = parse_ifo_info(&bytes)?;
        if &bytes[..12] == b"DVDVIDEO-VMG" {
            if let Some(vts_ifo) = p.parent().map(|d| d.join("VTS_01_0.IFO")) {
                if let Ok(vts_bytes) = std::fs::read(&vts_ifo) {
                    if let Ok(vts_info) = parse_ifo_info(&vts_bytes) {
                        info = vts_info;
                    }
                }
            }
        }
        let vobs = resolve_ifo_vobs(p);
        if vobs.is_empty() {
            return Err(format!(
                "DVD IFO {path} has no accompanying title VOB files in its folder"
            ));
        }
        let mut media = load_vob_files(&vobs, "ifo", &info.audio)?;
        if let Some((sw, sh)) = size {
            if sw != media.width || sh != media.height {
                return Err(format!(
                    "{path} is a {}x{} capture, the size says {sw}x{sh}",
                    media.width, media.height
                ));
            }
        }
        if media.fps.0 == 0 {
            media.fps = info.fps;
        }
        return Ok(media);
    }
    if head.len() >= 4 && head[..4] == [0x00, 0x00, 0x01, 0xBA] {
        let media = load_vob_files(&[p.to_path_buf()], "vob", &[])?;
        if let Some((sw, sh)) = size {
            if sw != media.width || sh != media.height {
                return Err(format!(
                    "{path} is a {}x{} capture, the size says {sw}x{sh}",
                    media.width, media.height
                ));
            }
        }
        return Ok(media);
    }
    if head.len() >= 8
        && matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
        )
    {
        let first_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        if first_size == 1 || first_size >= 8 || (&head[4..8] == b"mdat" && first_size == 0) {
            let media = load_mp4_file(p)?;
            if let Some((sw, sh)) = size {
                if sw != media.width || sh != media.height {
                    return Err(format!(
                        "{path} is a {}x{} capture, the size says {sw}x{sh}",
                        media.width, media.height
                    ));
                }
            }
            return Ok(media);
        }
    }
    if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"AVI " {
        let media = load_avi_file(p)?;
        if let Some((sw, sh)) = size {
            if sw != media.width || sh != media.height {
                return Err(format!(
                    "{path} is a {}x{} capture, the size says {sw}x{sh}",
                    media.width, media.height
                ));
            }
        }
        return Ok(media);
    }
    let file_len = std::fs::symlink_metadata(p)
        .map_err(|e| format!("read {path}: {e}"))?
        .len();
    check_tape_allocation_budget(file_len, "tape media file read")?;
    let bytes = std::fs::read(p).map_err(|e| format!("read {path}: {e}"))?;
    if transport::packet_layout(&bytes).is_some() {
        let media = load_transport_bytes(&bytes)?;
        if let Some((sw, sh)) = size {
            if sw != media.width || sh != media.height {
                return Err(format!(
                    "{path} is a {}x{} capture, the size says {sw}x{sh}",
                    media.width, media.height
                ));
            }
        }
        return Ok(media);
    }
    if is_iec_dv_frame(&bytes) {
        let media = load_dv_bytes(&bytes)?;
        if let Some((sw, sh)) = size {
            if sw != media.width || sh != media.height {
                return Err(format!(
                    "{path} is a {}x{} capture, the size says {sw}x{sh}",
                    media.width, media.height
                ));
            }
        }
        return Ok(media);
    }
    if bytes.len() >= 12 && bytes[..4] == [0x00, 0x00, 0x01, 0xB3] {
        let media = load_mpeg2_es(&bytes)?;
        if let Some((sw, sh)) = size {
            if sw != media.width || sh != media.height {
                return Err(format!(
                    "{path} is a {}x{} capture, the size says {sw}x{sh}",
                    media.width, media.height
                ));
            }
        }
        return Ok(media);
    }

    // Raw 4:2:0 planar fallback requires explicit geometry.
    let (w, h) =
        size.ok_or_else(|| format!("{path} is a raw picture file. Give --size WIDTHxHEIGHT."))?;
    if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    let ylen = w.checked_mul(h).ok_or("Raw picture geometry overflows")?;
    let cplane = (w / 2)
        .checked_mul(h / 2)
        .ok_or("Raw picture geometry overflows")?;
    let frame_bytes = cplane
        .checked_mul(2)
        .and_then(|c| ylen.checked_add(c))
        .ok_or("Raw picture frame size overflows")?;
    if frame_bytes == 0 || bytes.is_empty() || bytes.len() % frame_bytes != 0 {
        return Err(format!("{path} does not hold whole {w}x{h} pictures"));
    }
    let mut frames = Vec::with_capacity(bytes.len() / frame_bytes);
    for chunk in bytes.chunks_exact(frame_bytes) {
        frames.push(LoadedFrame {
            width: w,
            height: h,
            luma: chunk[..ylen].to_vec(),
            cb: chunk[ylen..ylen + cplane].to_vec(),
            cr: chunk[ylen + cplane..].to_vec(),
            field_order: default_order,
        });
    }
    Ok(LoadedMedia {
        format: "raw",
        width: w,
        height: h,
        fps: (30000, 1001),
        frames,
        audio_tracks: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Multi-track MP4 output writer (H.264 + all audio tracks preserved)
// ---------------------------------------------------------------------------

fn f32_to_i16_pcm(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| {
            let clamped = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            (clamped * 32767.0).round() as i16
        })
        .collect()
}

fn adapt_channels_i16(pcm: &[i16], src_ch: u16, dst_ch: u16) -> Vec<i16> {
    if src_ch == dst_ch || src_ch == 0 {
        return pcm.to_vec();
    }
    let sc = usize::from(src_ch);
    let dc = usize::from(dst_ch);
    let frames = pcm.len() / sc;
    let mut out = Vec::with_capacity(frames * dc);
    for f in 0..frames {
        let base = f * sc;
        if dc > sc {
            for c in 0..dc {
                out.push(if c < sc { pcm[base + c] } else { 0 });
            }
        } else {
            // Mix extra channels evenly into output channels rather than dropping them.
            for c in 0..dc {
                let mut acc = i32::from(pcm[base + c]);
                let mut extra = c + dc;
                while extra < sc {
                    acc += i32::from(pcm[base + extra]);
                    extra += dc;
                }
                out.push(acc.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16);
            }
        }
    }
    out
}

/// Encode calibrated or restored 4:2:0 planar frames into a standard MP4 file
/// using the built-in H.264 encoder while preserving EVERY audio track.
pub fn write_mp4_output(
    output: &Path,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frames: &[(&[u8], &[u8], &[u8])],
    audio_tracks: &[PreservedAudio],
) -> R<Vec<WrittenAudioTrack>> {
    write_scaled_mp4_output(
        output,
        (width, height),
        (width, height),
        fps,
        frames,
        audio_tracks,
        None,
    )
}

/// Keep only the current resampled picture resident, even for long captures.
pub fn write_scaled_mp4_output(
    output: &Path,
    source: (usize, usize),
    (width, height): (usize, usize),
    fps: (u32, u32),
    frames: &[(&[u8], &[u8], &[u8])],
    audio_tracks: &[PreservedAudio],
    requested_rate: Option<u32>,
) -> R<Vec<WrittenAudioTrack>> {
    if frames.is_empty() {
        return Err("Cannot write an MP4 output with no pictures".into());
    }
    let (fps_num, fps_den) = if fps.0 > 0 && fps.1 > 0 {
        fps
    } else {
        (30000, 1001)
    };
    let approx_fps =
        ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den)).max(1) as u32;
    let bitrate_kbps = ((width as u64)
        .saturating_mul(height as u64)
        .saturating_mul(u64::from(approx_fps))
        / 2500)
        .max(1500)
        .min(u64::from(u32::MAX)) as u32;
    let bitrate_kbps = requested_rate.unwrap_or(bitrate_kbps);
    validate_new_output_path(output, None)?;
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        width,
        height,
        approx_fps,
        bitrate_kbps,
    ));
    let tags = metadata::playback_tags(&MediaTags::default());
    let mut writer =
        Mp4Writer::create_exclusive(output, width as u32, height as u32, approx_fps, &tags, &[])?;
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(fps_num, fps_den)?;

    // Register every audio track before writing samples.
    let mut track_writers: Vec<(usize, WrittenAudioTrack)> = Vec::new();
    for (idx, track) in audio_tracks.iter().enumerate() {
        match track {
            PreservedAudio::Ac3 {
                frames: ac3_frames,
                sample_rate,
                channels,
                language,
                name,
            } => {
                if ac3_frames.is_empty() {
                    continue;
                }
                let id = writer.add_audio(AudioTrackSpec::ac3(
                    name,
                    *language,
                    (*sample_rate).max(1),
                    (*channels).max(1),
                ));
                track_writers.push((
                    id,
                    WrittenAudioTrack {
                        index: idx,
                        codec: "ac3",
                        sample_rate: (*sample_rate).max(1),
                        channels: (*channels).max(1),
                        language: *language,
                        name: name.clone(),
                        frames: ac3_frames.len(),
                    },
                ));
            }
            PreservedAudio::Aac {
                frames: aac_frames,
                sample_rate,
                channels,
                config,
                raw_config: _,
                language,
                name,
            } => {
                if aac_frames.is_empty() {
                    continue;
                }
                let id = writer.add_audio(AudioTrackSpec::aac(
                    name,
                    *language,
                    (*sample_rate).max(1),
                    (*channels).max(1),
                    *config,
                ));
                track_writers.push((
                    id,
                    WrittenAudioTrack {
                        index: idx,
                        codec: "aac",
                        sample_rate: (*sample_rate).max(1),
                        channels: (*channels).max(1),
                        language: *language,
                        name: name.clone(),
                        frames: aac_frames.len(),
                    },
                ));
            }
            PreservedAudio::Pcm {
                samples,
                sample_rate,
                channels,
                language,
                name,
            } => {
                if samples.is_empty() {
                    continue;
                }
                let out_ch = match *channels {
                    1 => 1,
                    2 => 2,
                    3..=6 => 6,
                    _ => 6,
                };
                let out_rate = if matches!(
                    *sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    *sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(out_rate, out_ch, 192);
                let id = writer.add_audio(AudioTrackSpec::aac(
                    name,
                    *language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                track_writers.push((
                    id,
                    WrittenAudioTrack {
                        index: idx,
                        codec: "aac",
                        sample_rate: enc.sample_rate,
                        channels: enc.channels,
                        language: *language,
                        name: name.clone(),
                        frames: 0,
                    },
                ));
            }
        }
    }

    // Write every video picture.
    for (i, &(y, u, v)) in frames.iter().enumerate() {
        let keyframe = i % 30 == 0;
        let pts_us = ((i as u128) * 1_000_000 * u128::from(fps_den) / u128::from(fps_num)) as u64;
        let scaled;
        let (y, u, v) = if source != (width, height) {
            use crate::media_pipeline::scale::{rescale_yuv420p, Resampler};
            scaled = rescale_yuv420p(
                &topology,
                Resampler::Lanczos,
                y,
                u,
                v,
                source.0,
                source.1,
                width,
                height,
            );
            (&scaled.0[..], &scaled.1[..], &scaled.2[..])
        } else {
            (y, u, v)
        };
        let (encoded, _) = encoder.encode_yuv420p(&topology, y, u, v, pts_us, keyframe);
        writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
    }

    // Write every audio track's samples.
    let mut tw_cursor = 0usize;
    let mut reports = Vec::with_capacity(track_writers.len());
    for track in audio_tracks {
        match track {
            PreservedAudio::Ac3 {
                frames: ac3_frames, ..
            } => {
                if ac3_frames.is_empty() {
                    continue;
                }
                let (id, report) = track_writers[tw_cursor].clone();
                tw_cursor += 1;
                writer.set_audio_frame_samples(id, 1536);
                for f in ac3_frames {
                    writer.write_audio_sample(id, f)?;
                }
                reports.push(report);
            }
            PreservedAudio::Aac {
                frames: aac_frames, ..
            } => {
                if aac_frames.is_empty() {
                    continue;
                }
                let (id, report) = track_writers[tw_cursor].clone();
                tw_cursor += 1;
                writer.set_audio_frame_samples(id, 1024);
                for f in aac_frames {
                    writer.write_audio_sample(id, f)?;
                }
                reports.push(report);
            }
            PreservedAudio::Pcm {
                samples,
                sample_rate,
                channels,
                ..
            } => {
                if samples.is_empty() {
                    continue;
                }
                let (id, mut report) = track_writers[tw_cursor].clone();
                tw_cursor += 1;
                let mut pcm = f32_to_i16_pcm(samples);
                let src_ch = (*channels).max(1);
                if src_ch != report.channels {
                    pcm = adapt_channels_i16(&pcm, src_ch, report.channels);
                }
                if (*sample_rate).max(1) != report.sample_rate {
                    pcm = aac::resample_pcm_i16(
                        &pcm,
                        usize::from(report.channels),
                        (*sample_rate).max(1),
                        report.sample_rate,
                    );
                }
                let enc = AacEncoder::new(report.sample_rate, report.channels, 192);
                let mut stream = AacPcmStream::new(enc);
                let mut encoded_frames = stream.push(&pcm);
                encoded_frames.extend(stream.finish());
                writer.set_audio_frame_samples(id, 1024);
                for f in &encoded_frames {
                    writer.write_audio_sample(id, &f.data)?;
                }
                report.frames = encoded_frames.len();
                reports.push(report);
            }
        }
    }

    writer.finish()?;
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dv_12bit_audio_curve_is_iec61834_exact_and_monotonic() {
        assert_eq!(dv_audio_12to16(0x000), 0);
        assert_eq!(dv_audio_12to16(0x1FF), 511);
        assert_eq!(dv_audio_12to16(0x200), 512);
        assert_eq!(dv_audio_12to16(0x7FF), 32704);
        // 0x800 is the IEC 61834 invalid/mute code.
        assert_eq!(dv_audio_12to16(0x800), 0);
        // 0x801 is the largest negative amplitude, strictly ascending through 0xFFF = -1.
        assert_eq!(dv_audio_12to16(0x801), -32641);
        assert_eq!(dv_audio_12to16(0x8FF), -16385);
        assert_eq!(dv_audio_12to16(0x900), -16353);
        assert_eq!(dv_audio_12to16(0xDFF), -513);
        assert_eq!(dv_audio_12to16(0xE00), -512);
        assert_eq!(dv_audio_12to16(0xFFF), -1);
        for code in 0x000u16..0x7FF {
            assert!(
                dv_audio_12to16(code) < dv_audio_12to16(code + 1),
                "positive DV 12-bit curve not monotonic at 0x{code:03X}"
            );
        }
        for code in 0x801u16..0xFFF {
            assert!(
                dv_audio_12to16(code) < dv_audio_12to16(code + 1),
                "negative DV 12-bit curve not monotonic at 0x{code:03X}"
            );
        }
    }

    #[test]
    fn resolve_ifo_vobs_handles_non_ascii_names_without_panicking() {
        let dir = crate::media_pipeline::scratch_dir("tape-media-utf8-ifo", "check");
        let ifo = dir.join("VTS_aé.IFO");
        std::fs::write(&ifo, b"DVDVIDEO-VTS").unwrap();
        let vobs = resolve_ifo_vobs(&ifo);
        assert!(vobs.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_ifo_info_limits_vmg_menu_audio_to_one_slot() {
        let mut bytes = vec![0u8; 0x200];
        bytes[..12].copy_from_slice(b"DVDVIDEO-VMG");
        // Set audio count = 8 at 0x102; VMG menu only defines 1 slot at 0x104.
        bytes[0x102] = 0;
        bytes[0x103] = 8;
        let info = parse_ifo_info(&bytes).unwrap();
        assert_eq!(info.audio.len(), 1);
    }

    #[test]
    fn raw_load_rejects_overflowing_geometry_without_panicking() {
        let dir = crate::media_pipeline::scratch_dir("tape-media-raw-ovf", "check");
        let raw = dir.join("tiny.raw");
        std::fs::write(&raw, [16u8; 32]).unwrap();
        let err = load_media(
            raw.to_str().unwrap(),
            Some((usize::MAX - 1, usize::MAX - 1)),
            MediaFieldOrder::Unknown,
        )
        .unwrap_err();
        assert!(err.contains("overflow"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
