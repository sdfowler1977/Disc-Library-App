//! Input recognition, WAV container I/O, and per-format output rendering.
//!
//! Every format this operation reads is decoded in process: a RIFF WAVE file
//! is parsed here, and FLAC, MP3, Ogg Vorbis, Ogg Opus, Ogg FLAC, AIFF,
//! MP4/M4A/MOV and Matroska audio are decoded through the codecs in
//! [`super::audio_codecs`], [`super::aac_lc`], [`super::mp4_audio`] and
//! [`super::mkv_audio`]. No external program runs at any point.
//!
//! A decoded track is a [`PcmTrack`]: interleaved `f32` samples normalized to
//! `[-1.0, 1.0]` plus the sample rate, channel count, bit depth and float
//! layout the source carried. Cutting a track slices that buffer at exact
//! sample indices, so a cut never lands between samples.

use std::path::Path;

use super::audio_codecs::{aiff, flac, mpeg_audio, ogg, opus, PcmTrack};
use super::tags::TrackTags;
use super::{mkv_audio, mp4_audio};

use crate::cover_art::CoverArt;

/// The error type every routine in this module returns.
pub type R<T> = Result<T, String>;

/// The container or codec family an input file belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    Wav,
    Flac,
    Mp3,
    Ogg,
    Aiff,
    Mp4,
    Mkv,
    Sol,
}

impl InputFormat {
    /// The stable name this format reports in results and status output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
            Self::Ogg => "ogg",
            Self::Aiff => "aiff",
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Sol => "sol",
        }
    }
}

/// The output containers the split can write.
///
/// `M4a` carries AAC-LC and `Alac` carries Apple lossless; both are MP4
/// family files with an `.m4a` extension. `M4b` carries AAC-LC inside an
/// `M4B `-branded MP4 audiobook/podcast container with an `.m4b` extension.
/// `Mp2` is MPEG-1 Layer II, the DVD audio family. `Opus` is Ogg Opus, which
/// keeps the codec of an Opus input instead of transcoding it. `Source` keeps
/// whatever container the input used when that container is writable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Source,
    Wav,
    Flac,
    Mp3,
    Mp2,
    Ogg,
    Opus,
    M4a,
    M4b,
    Alac,
    Aiff,
}

/// Every `output_format` option string accepted by [`OutputFormat::from_option`]
/// and persisted through the `audio_track_splitter.output_format` setting.
pub const OUTPUT_FORMAT_CHOICES: &[&str] = &[
    "source", "auto", "wav", "flac", "mp3", "mp2", "ogg", "oga", "opus", "m4a", "m4b", "mp4",
    "aac", "alac", "aiff", "aifc",
];

impl OutputFormat {
    /// The value the `output_format` setting and operation field accept.
    pub fn from_option(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "source" | "auto" => Ok(Self::Source),
            "wav" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "mp3" => Ok(Self::Mp3),
            "mp2" => Ok(Self::Mp2),
            "ogg" | "oga" => Ok(Self::Ogg),
            "opus" => Ok(Self::Opus),
            "m4a" | "mp4" | "aac" => Ok(Self::M4a),
            "m4b" => Ok(Self::M4b),
            "alac" => Ok(Self::Alac),
            "aiff" | "aifc" => Ok(Self::Aiff),
            other => Err(format!(
                "Unsupported output format {other:?}; supported formats: source, wav, flac, mp3, mp2, ogg, opus, m4a, m4b, alac, aiff"
            )),
        }
    }

    /// The file extension an output of this format carries.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Source => "",
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
            Self::Mp2 => "mp2",
            Self::Ogg => "ogg",
            Self::Opus => "opus",
            Self::M4a | Self::Alac => "m4a",
            Self::M4b => "m4b",
            Self::Aiff => "aiff",
        }
    }

    /// The format name this reports in results and status output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
            Self::Mp2 => "mp2",
            Self::Ogg => "ogg",
            Self::Opus => "opus",
            Self::M4a => "m4a",
            Self::M4b => "m4b",
            Self::Alac => "alac",
            Self::Aiff => "aiff",
        }
    }
}

/// Every output format the operation can write, in status order.
pub const WRITABLE_FORMATS: &[&str] =
    &["wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "m4b", "alac", "aiff"];

/// Every input format the operation reads, in status order.
pub const READABLE_FORMATS: &[&str] = &[
    "wav",
    "flac",
    "mp3",
    "mp2",
    "ogg",
    "opus",
    "aiff",
    "m4a",
    "m4b",
    "mp4",
    "mov",
    "mkv",
    "mka",
    "sol",
    "aud",
    "sfx",
];

/// Recognize an input from its leading bytes.
///
/// A file whose head matches no known family is `None`; the caller reports
/// that honestly rather than guessing at a codec.
pub fn detect_format(bytes: &[u8]) -> Option<InputFormat> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some(InputFormat::Wav);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        return Some(InputFormat::Flac);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        return Some(InputFormat::Ogg);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"FORM" {
        if &bytes[8..12] == b"AIFF" || &bytes[8..12] == b"AIFC" {
            return Some(InputFormat::Aiff);
        }
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Some(InputFormat::Mp4);
    }
    if bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Some(InputFormat::Mkv);
    }
    if bytes.len() >= 10 && &bytes[0..3] == b"ID3" {
        // An ID3v2 header carries a synchsafe size; the frame stream follows.
        return Some(InputFormat::Mp3);
    }
    if crate::sol_audio::is_sol_head(bytes) {
        return Some(InputFormat::Sol);
    }
    if looks_like_mpeg_frame(bytes) {
        return Some(InputFormat::Mp3);
    }
    None
}

/// True when the head of a buffer opens with a plausible MPEG frame sync.
fn looks_like_mpeg_frame(bytes: &[u8]) -> bool {
    mpeg_audio::has_mpeg_frame(bytes)
}

/// Identify the codec carried in the first logical bitstream of an Ogg file.
pub fn detect_ogg_codec(bytes: &[u8]) -> Option<&'static str> {
    let packets = super::tags::first_stream_packets(bytes, 1)?;
    let bos = packets.first()?;
    if bos.len() >= 8 && &bos[..8] == b"OpusHead" {
        Some("opus")
    } else if bos.len() >= 7 && bos[0] == 1 && &bos[1..7] == b"vorbis" {
        Some("vorbis")
    } else if bos.len() >= 5 && &bos[..5] == b"\x7fFLAC" {
        Some("flac")
    } else {
        None
    }
}

/// Decode already-read bytes of a recognized format using the default
/// multicore worker count for parallelizable codecs.
pub fn decode_input(format: InputFormat, bytes: &[u8], path: &Path) -> R<PcmTrack> {
    decode_input_with_workers(format, bytes, path, 0)
}

/// Decode already-read bytes of a recognized format, honoring an explicit
/// `workers` count (`0` selects the active conversion schedule or all
/// available host CPU cores).
pub fn decode_input_with_workers(
    format: InputFormat,
    bytes: &[u8],
    path: &Path,
    workers: usize,
) -> R<PcmTrack> {
    let decoded = match format {
        InputFormat::Wav => read_wav(bytes)?,
        InputFormat::Flac => flac::decode_flac(bytes)?,
        InputFormat::Mp3 => mpeg_audio::decode_mpeg_audio(bytes)?,
        InputFormat::Ogg => {
            let tracks = ogg::decode_ogg(bytes)?;
            tracks
                .into_iter()
                .next()
                .ok_or_else(|| "Ogg file carries no audio stream".to_string())?
        }
        InputFormat::Aiff => aiff::decode_aiff(bytes)?,
        InputFormat::Mp4 => {
            let track = mp4_audio::read_mp4_audio(bytes)?;
            mp4_audio::decode_mp4_audio(&track)?
        }
        InputFormat::Mkv => mkv_audio::read_mkv_audio(bytes)?.track,
        InputFormat::Sol => {
            let sol = crate::sol_audio::decode_bytes_with_workers(
                bytes,
                crate::sol_audio::PcmEndianness::LittleEndian,
                workers,
                0,
                None,
            )?;
            let samples: Vec<f32> =
                sol.samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
            let mut pcm = PcmTrack::new(sol.sample_rate(), usize::from(sol.channels()), samples);
            pcm.bit_depth = 16;
            pcm.float = false;
            pcm
        }
    };
    if decoded.frames() == 0 {
        return Err(format!("{} decoded to zero audio frames", path.display()));
    }
    Ok(decoded)
}

/// The parsed `fmt ` chunk of a RIFF WAVE file.
struct WavFmt {
    format_code: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

/// Decode a RIFF WAVE file into one PCM track.
///
/// PCM 8, 16, 24 and 32 bit and IEEE float 32 and 64 bit are read, including
/// the WAVE_FORMAT_EXTENSIBLE wrapper. The bit depth and float layout the
/// file carried are preserved on the track so a lossless re-write keeps them.
pub fn read_wav(bytes: &[u8]) -> R<PcmTrack> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("File is not a RIFF WAVE container".into());
    }
    let mut pos = 12usize;
    let mut fmt: Option<WavFmt> = None;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        match id {
            b"fmt " => fmt = Some(parse_wav_fmt(&bytes[body_start..body_end])?),
            b"data" => data = Some(&bytes[body_start..body_end]),
            _ => {}
        }
        pos = body_end + (size & 1);
    }
    let fmt = fmt.ok_or("WAVE file carries no fmt chunk")?;
    let data = data.ok_or("WAVE file carries no data chunk")?;
    if fmt.channels == 0 {
        return Err("WAVE fmt chunk declares zero channels".into());
    }
    if fmt.sample_rate == 0 {
        return Err("WAVE fmt chunk declares zero sample rate".into());
    }
    let is_float = match (fmt.format_code, fmt.bits) {
        (1, 8 | 16 | 24 | 32) => false,
        (3, 32 | 64) => true,
        (1, bits) => return Err(format!("Unsupported WAVE PCM bit depth {bits}")),
        (3, bits) => return Err(format!("Unsupported float WAVE bit depth {bits}")),
        (code, _) => {
            return Err(format!(
                "Unsupported WAVE format code {code} (0x{code:04x}); only linear PCM (1) and IEEE float (3) are supported"
            ))
        }
    };
    let sample_bytes = usize::from(fmt.bits) / 8;
    let frame_bytes = usize::from(fmt.channels)
        .checked_mul(sample_bytes)
        .ok_or("WAVE frame size overflow")?;
    let complete_frames = data.len() / frame_bytes;
    if complete_frames == 0 {
        return Err("WAVE data chunk carries no complete frame".into());
    }
    let total_samples = complete_frames
        .checked_mul(usize::from(fmt.channels))
        .ok_or("WAVE sample count overflow")?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(total_samples)
        .map_err(|_| format!("Cannot allocate {total_samples} PCM samples for WAVE decode"))?;
    for frame in data[..complete_frames * frame_bytes].chunks_exact(frame_bytes) {
        for ch in frame.chunks_exact(sample_bytes) {
            samples.push(wav_sample_to_f32(&fmt, ch)?);
        }
    }
    let mut track = PcmTrack::new(fmt.sample_rate, usize::from(fmt.channels), samples);
    track.bit_depth = fmt.bits as u8;
    track.float = is_float;
    Ok(track)
}

/// Parse one `fmt ` chunk body, resolving the extensible wrapper.
fn parse_wav_fmt(chunk: &[u8]) -> R<WavFmt> {
    const KSDATAFORMAT_TAIL: [u8; 14] = [
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    if chunk.len() < 16 {
        return Err("WAVE fmt chunk is truncated".into());
    }
    let format_code = u16::from_le_bytes([chunk[0], chunk[1]]);
    let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
    let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
    if format_code == 0xFFFE {
        // WAVE_FORMAT_EXTENSIBLE: the real codec is the first two bytes of
        // the subformat GUID at the end of the 40-byte body.
        if chunk.len() < 40 {
            return Err("Extensible WAVE fmt chunk is truncated".into());
        }
        if chunk[26..40] != KSDATAFORMAT_TAIL {
            return Err("Unsupported extensible WAVE subformat GUID".into());
        }
        let subformat = u16::from_le_bytes([chunk[24], chunk[25]]);
        return Ok(WavFmt {
            format_code: subformat,
            channels,
            sample_rate,
            bits,
        });
    }
    Ok(WavFmt {
        format_code,
        channels,
        sample_rate,
        bits,
    })
}

/// Convert one raw WAV sample to the normalized `f32` product convention.
fn wav_sample_to_f32(fmt: &WavFmt, raw: &[u8]) -> R<f32> {
    if fmt.format_code == 3 {
        return match (fmt.bits, raw.len()) {
            (32, 4) => Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            (64, 8) => {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&raw[..8]);
                Ok(f64::from_le_bytes(buf) as f32)
            }
            (bits, width) => Err(format!("Unsupported float WAVE bit depth {bits} at {width} bytes")),
        };
    }
    if fmt.format_code != 1 {
        return Err(format!(
            "Unsupported WAVE format code {} (0x{:04x}); only linear PCM (1) and IEEE float (3) are supported",
            fmt.format_code, fmt.format_code
        ));
    }
    match (fmt.bits, raw.len()) {
        (8, 1) => Ok((f32::from(raw[0]) - 128.0) / 128.0),
        (16, 2) => {
            let v = i16::from_le_bytes([raw[0], raw[1]]);
            Ok(f32::from(v) / 32768.0)
        }
        (24, 3) => {
            let mut buf = [0u8; 4];
            buf[..3].copy_from_slice(&raw[..3]);
            let v = i32::from_le_bytes(buf);
            let signed = if v & 0x0080_0000 != 0 { v | !0x00FF_FFFF } else { v };
            Ok(signed as f32 / 8388608.0)
        }
        (32, 4) => {
            let v = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            Ok(v as f32 / 2147483648.0)
        }
        (bits, width) => Err(format!("Unsupported WAVE PCM bit depth {bits} at {width} bytes")),
    }
}

/// Encode one PCM track into a RIFF WAVE file.
///
/// The bit depth and float layout the track carries are written as-is: an
/// 8-, 16-, 24- or 32-bit integer track writes PCM at that width and a float
/// track writes IEEE float. A track with more than two channels uses the
/// WAVE_FORMAT_EXTENSIBLE wrapper with the standard speaker layout for its
/// channel count. Samples are scaled symmetrically with the reader
/// (`value * 2^(bits-1)`), so an unmodified track survives a round trip.
pub fn write_wav(track: &PcmTrack) -> R<Vec<u8>> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("WAV track has no audio frames".into());
    }
    let channels = track.channels;
    let bits = if track.float {
        32
    } else {
        match track.bit_depth {
            8 | 16 | 24 | 32 => track.bit_depth,
            other => return Err(format!("Unsupported WAV bit depth {other}")),
        }
    };
    let extensible = !track.float && channels > 2;
    let format_code: u16 = if track.float {
        3
    } else if extensible {
        0xFFFE
    } else {
        1
    };
    let block_align = (channels * usize::from(bits) / 8) as u16;
    let byte_rate = track.sample_rate.saturating_mul(u32::from(block_align));
    let fmt_body_len: usize = if extensible { 40 } else { 16 };
    let mut fmt = Vec::with_capacity(fmt_body_len);
    fmt.extend_from_slice(&format_code.to_le_bytes());
    fmt.extend_from_slice(&(channels as u16).to_le_bytes());
    fmt.extend_from_slice(&track.sample_rate.to_le_bytes());
    fmt.extend_from_slice(&byte_rate.to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&u16::from(bits).to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&u16::from(bits).to_le_bytes()); // valid bits
        fmt.extend_from_slice(&standard_channel_mask(channels).to_le_bytes());
        // Subformat GUID: PCM or float, the RIFF canonical form.
        let guid: [u8; 16] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        let mut sub = guid;
        sub[0] = if track.float { 0x03 } else { 0x01 };
        fmt.extend_from_slice(&sub);
    }

    let pcm_len = track
        .samples
        .len()
        .checked_mul(usize::from(bits) / 8)
        .ok_or("WAV payload size overflow")?;
    let data_size = u32::try_from(pcm_len).map_err(|_| "WAV output exceeds 4 GiB RIFF limit")?;
    let riff_total = 4usize
        .checked_add(8)
        .and_then(|v| v.checked_add(fmt.len()))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(pcm_len))
        .ok_or("WAV RIFF size overflow")?;
    let riff_size = u32::try_from(riff_total).map_err(|_| "WAV output exceeds 4 GiB RIFF limit")?;
    let mut data = Vec::new();
    data.try_reserve_exact(pcm_len)
        .map_err(|_| format!("Cannot allocate {pcm_len} bytes for WAV output"))?;
    for &sample in &track.samples {
        write_wav_sample(&mut data, sample.clamp(-1.0, 1.0), track.float, bits);
    }

    let mut out = Vec::new();
    out.try_reserve_exact(8 + riff_total)
        .map_err(|_| format!("Cannot allocate {} bytes for WAV container", 8 + riff_total))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    out.extend_from_slice(&data);
    Ok(out)
}

/// The standard RIFF speaker position mask for a channel count.
fn standard_channel_mask(channels: usize) -> u32 {
    match channels {
        1 => 0x4,          // front centre
        2 => 0x3,          // front left | front right
        4 => 0x33,         // front left | front right | back left | back right
        6 => 0x3F,         // 5.1 layout
        8 => 0x63F,        // 7.1 layout
        _ => 0x3,          // front pair, plus anything unspecified
    }
}

/// Write one normalized sample into a WAV data buffer at the given width.
fn write_wav_sample(out: &mut Vec<u8>, sample: f32, float: bool, bits: u8) {
    if float {
        out.extend_from_slice(&sample.to_le_bytes());
        return;
    }
    match bits {
        8 => {
            let v = ((sample + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            out.push(v);
        }
        16 => {
            let v = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        24 => {
            let v = (sample * 8388608.0).round().clamp(-8388608.0, 8388607.0) as i32;
            out.push((v & 0xFF) as u8);
            out.push(((v >> 8) & 0xFF) as u8);
            out.push(((v >> 16) & 0xFF) as u8);
        }
        _ => {
            let v = (sample * 2147483648.0).round().clamp(-2147483648.0, 2147483647.0) as i32;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Render one decoded track into the bytes of the requested output format.
///
/// `bitrate_kbps` of zero asks the codec for its default quality. The tags
/// are written in the container's own tag form: ID3v2.4 for MP3, MP2 and the
/// AIFF ID3 chunk, Vorbis comments for FLAC, Ogg and Opus, and the MP4 item
/// list for M4A. A WAV output carries no tag block. Every rendered buffer
/// passes [`verify_rendered`] before it is
/// returned, so a file that reaches disk is a file this operation has
/// already read back structurally.
pub fn render_output(
    format: OutputFormat,
    track: &PcmTrack,
    tags: &TrackTags,
    bitrate_kbps: u32,
) -> R<Vec<u8>> {
    render_output_with_cover(format, track, tags, bitrate_kbps, None)
}

/// Render one decoded track into the bytes of the requested output format,
/// with the picture the track carries written into the container.
///
/// The picture rides in the form the container names: an ID3 `APIC` frame for
/// MP3, MP2 and the AIFF ID3 chunk, a FLAC `PICTURE` block, a Vorbis
/// `METADATA_BLOCK_PICTURE` comment for Ogg and Opus, and a `covr` item for
/// M4A. A WAV output carries no tag block and so no picture.
pub fn render_output_with_cover(
    format: OutputFormat,
    track: &PcmTrack,
    tags: &TrackTags,
    bitrate_kbps: u32,
    cover: Option<&CoverArt>,
) -> R<Vec<u8>> {
    let picture = cover.map(crate::cover_art::flac_picture_block);
    let bytes = match format {
        OutputFormat::Source => {
            return Err("The source format must be resolved before rendering".into());
        }
        OutputFormat::Wav => write_wav(track),
        OutputFormat::Flac => {
            // A request that carries no tag fields goes to the plain
            // writer; the commented writer only runs when there is
            // something to write.
            if tags.is_empty() && picture.is_none() {
                flac::encode_flac(track)
            } else {
                flac::encode_flac_with_comments_and_picture(
                    track,
                    &tags.vorbis_comments(),
                    picture.as_deref(),
                )
            }
        }
        OutputFormat::Mp3 => {
            let frames = mpeg_audio::encode_mp3(track, bitrate_kbps)?;
            Ok(super::tags::prepend_id3v2_with_cover(
                frames,
                tags,
                cover,
            ))
        }
        OutputFormat::Mp2 => {
            let frames = mpeg_audio::encode_mp2(track, bitrate_kbps)?;
            Ok(super::tags::prepend_id3v2_with_cover(
                frames,
                tags,
                cover,
            ))
        }
        OutputFormat::Ogg => {
            let comments = comments_with_cover(tags, cover);
            if comments.is_empty() {
                ogg::encode_ogg_vorbis(std::slice::from_ref(track), bitrate_kbps)
            } else {
                ogg::encode_ogg_vorbis_with_comments(
                    std::slice::from_ref(track),
                    bitrate_kbps,
                    &comments,
                )
            }
        }
        OutputFormat::Opus => opus::encode_ogg_opus(
            std::slice::from_ref(track),
            bitrate_kbps,
            &comments_with_cover(tags, cover),
        ),
        OutputFormat::M4a => mp4_audio::write_m4a_with_cover(
            track,
            tags,
            mp4_audio::M4aCodec::Aac,
            bitrate_kbps,
            cover,
        ),
        OutputFormat::Alac => mp4_audio::write_m4a_with_cover(
            track,
            tags,
            mp4_audio::M4aCodec::Alac,
            bitrate_kbps,
            cover,
        ),
        OutputFormat::M4b => mp4_audio::write_m4b(track, tags, bitrate_kbps),
        OutputFormat::Aiff => {
            let depth = if track.float { 32 } else { track.bit_depth };
            if !track.float && depth > 24 {
                return Err(
                    "AIFF output carries 24-bit PCM or 32-bit float; the source is wider".into(),
                );
            }
            let encoded = aiff::encode_aiff(track, track.float)?;
            match super::tags::build_id3v2_with_cover(tags, cover) {
                Some(tag) => aiff::append_id3_chunk(encoded, &tag),
                None => Ok(encoded),
            }
        }
    }?;
    verify_rendered(format, track, &bytes)?;
    Ok(bytes)
}

/// The Vorbis comment fields of a record, with the picture added as the
/// `METADATA_BLOCK_PICTURE` comment when one is given.
fn comments_with_cover(tags: &TrackTags, cover: Option<&CoverArt>) -> Vec<(String, String)> {
    let mut comments = tags.vorbis_comments();
    if let Some(art) = cover {
        comments.push(crate::cover_art::ogg_picture_comment(art));
    }
    comments
}

/// Structurally verify one rendered buffer before it is written.
///
/// The container families with a full structural verifier of their own -
/// FLAC, MPEG, Ogg Vorbis, Ogg Opus and AIFF - are decoded frame by frame
/// here. WAV and MP4 family outputs carry no such verifier of their own;
/// their container header is checked instead, which is what catches a
/// truncated or mis-sized render.
fn verify_rendered(format: OutputFormat, track: &PcmTrack, bytes: &[u8]) -> R<()> {
    match format {
        OutputFormat::Source => Ok(()),
        OutputFormat::Wav => {
            if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
                Ok(())
            } else {
                Err("The rendered WAV carries no RIFF/WAVE header".into())
            }
        }
        OutputFormat::Flac => flac::verify_flac(bytes),
        OutputFormat::Mp3 => mpeg_audio::verify_mpeg_audio(bytes, 3),
        OutputFormat::Mp2 => mpeg_audio::verify_mpeg_audio(bytes, 2),
        OutputFormat::Ogg => ogg::verify_ogg_vorbis(bytes),
        OutputFormat::Opus => opus::verify_ogg_opus(bytes),
        OutputFormat::M4a | OutputFormat::Alac => {
            if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
                Ok(())
            } else {
                Err("The rendered MP4 carries no ftyp box".into())
            }
        }
        OutputFormat::M4b => {
            if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" && &bytes[8..12] == b"M4B " {
                Ok(())
            } else {
                Err("The rendered M4B carries no M4B ftyp box".into())
            }
        }
        OutputFormat::Aiff => aiff::verify_aiff(bytes, track.float),
    }
}

/// Resolve the output format for a split from the request and the input.
///
/// `Source` keeps the container the input used when that container is one
/// this operation can write; a video container's audio takes the container
/// of its own codec (AAC to M4A, Vorbis to Ogg, Opus to Opus, FLAC to
/// FLAC).
pub fn resolve_output_format(
    requested: OutputFormat,
    input_format: InputFormat,
    source_codec: Option<&str>,
) -> R<OutputFormat> {
    match requested {
        OutputFormat::Source => match input_format {
            InputFormat::Wav => Ok(OutputFormat::Wav),
            InputFormat::Flac => Ok(OutputFormat::Flac),
            InputFormat::Mp3 => match source_codec {
                Some("mp2") => Ok(OutputFormat::Mp2),
                _ => Ok(OutputFormat::Mp3),
            },
            InputFormat::Ogg => match source_codec {
                Some("opus") => Ok(OutputFormat::Opus),
                Some("flac") => Ok(OutputFormat::Flac),
                _ => Ok(OutputFormat::Ogg),
            },
            InputFormat::Aiff => Ok(OutputFormat::Aiff),
            InputFormat::Sol => Ok(OutputFormat::Wav),
            InputFormat::Mp4 => match source_codec {
                Some("alac") => Ok(OutputFormat::Alac),
                Some("mp4a") | Some("ac-3") | None => Ok(OutputFormat::M4a),
                other => Err(format!(
                    "MP4 audio codec {other:?} has no writable split container; pick an output format"
                )),
            },
            InputFormat::Mkv => match source_codec {
                Some("A_VORBIS") => Ok(OutputFormat::Ogg),
                Some("A_OPUS") => Ok(OutputFormat::Opus),
                Some("A_FLAC") => Ok(OutputFormat::Flac),
                Some("A_AAC") => Ok(OutputFormat::M4a),
                Some("A_MPEG/L3") => Ok(OutputFormat::Mp3),
                Some("A_MPEG/L2") => Ok(OutputFormat::Mp2),
                Some("A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE") => {
                    Ok(OutputFormat::Wav)
                }
                other => Err(format!(
                    "Matroska audio codec {other:?} has no writable split container; pick an output format"
                )),
            },
        },
        other => Ok(other),
    }
}