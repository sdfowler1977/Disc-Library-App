//! In-house import and decoding of Interactive Sound System (.iss) audio.
//!
//! Format reference:
//! <http://wiki.multimedia.cx/index.php?title=FunCom_ISS>
//! Nibble expansion and tables:
//! <http://wiki.multimedia.cx/index.php?title=IMA_ADPCM>
//! The expansion below matches `adpcm_ima_expand_nibble` in FFmpeg's
//! `libavcodec/adpcm.c`, which lists this container among its users.
//!
//! The file starts with a textual header of ten space-separated ASCII
//! fields: identifier, block size, file identifier, declared output
//! length, stereo flag, an unused field, the rate divisor, another
//! unused field, a version string and the audio stream length in bytes.
//! The sample rate is `44100 / RateDivisor` with integer division. The
//! file identifier may carry an embedded NUL byte, so fields are kept as
//! raw bytes and sanitized only for display.
//!
//! The audio stream is a sequence of fixed-size blocks. Each block opens
//! with a `4 * channels`-byte anchor holding, per channel, a signed
//! 16-bit predictor and an unsigned 16-bit step index (at most 88). The
//! block's first emitted sample(s) are those anchors. Every remaining
//! byte then expands into two nibbles: mono expands the low nibble first
//! and then the high nibble into the single channel; stereo takes the
//! high nibble as the left channel and the low nibble as the right
//! channel, one interleaved frame per byte. Each nibble advances its
//! channel's predictor by `((2 * (nibble & 7) + 1) * step) >> 3`,
//! negated when the nibble's sign bit is set, saturating the predictor
//! at [-32768, 32767] and clamping the step index to [0, 88].
//!
//! Blocks reset their state from the anchor, so blocks decode
//! independently and can be split across worker threads. Decoders append
//! constant-padding tails beyond the real audio; the declared output
//! length trims them, counted in samples for mono and in frames for
//! stereo. A zero declared length keeps everything decoded.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::disc::Io;
use crate::media_pipeline::compute::ConversionSchedule;
use crate::memory_budget::{self, ResourceMode};
use disc_library::audio_codecs::{AudioFormat, FORMAT_CHOICES};
#[cfg(test)]
use disc_library::audio_codecs::PcmTrack;
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

/// The textual header starts with this identifier.
pub const MAGIC: &[u8] = b"IMA_ADPCM_Sound";

/// The identifier of a stream whose packets are raw pulse-code-modulation
/// samples rather than adaptive differential nibbles.
pub const PCM_MAGIC: &[u8] = b"PCM_Sound";

/// IMA ADPCM step sizes, one per step index 0..=88.
const STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
    449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
    9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// Step-index adjustment per nibble; -1 marks a decrement.
const INDEX_TABLE: [i8; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// The rate the divisors divide.
const BASE_RATE: u32 = 44_100;

/// The largest legal step index.
const MAX_STEP_INDEX: usize = 88;

/// Header fields live in the first bytes of the file; the scan is bounded
/// so a binary file that merely starts with the identifier cannot run away.
const HEADER_SCAN_LIMIT: usize = 4096;

/// Upper bound on a single block, keeping allocation planning sane.
const MAX_BLOCK_SIZE: usize = 1 << 20;

/// The parsed textual header plus the offsets needed to reach the stream.
#[derive(Clone, Debug)]
pub struct IssHeader {
    pub block_size: usize,
    /// The file identifier with non-printable bytes replaced by '.'.
    pub file_id: String,
    pub out_size: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub version: String,
    pub size: usize,
    /// Offset of the first audio byte.
    pub header_end: usize,
    /// True when the packets hold raw 16-bit samples instead of ADPCM nibbles.
    pub pcm: bool,
}

/// A decoded file: interleaved 16-bit samples plus the header they came from.
#[derive(Clone, Debug)]
pub struct IssDecoded {
    pub header: IssHeader,
    pub samples: Vec<i16>,
    /// Frames dropped by the trim to the declared output length.
    pub trimmed_frames: usize,
}

/// True when the bytes start with an Interactive Sound System identifier.
pub fn is_iss(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC) || bytes.starts_with(PCM_MAGIC)
}

fn checkpoint(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Relaxed) || disc_os_ffi::fs::shutdown_requested() {
        return Err("ISS decode cancelled".into());
    }
    Ok(())
}

fn field_text(token: &[u8]) -> String {
    String::from_utf8_lossy(token).into_owned()
}

fn parse_field(token: &[u8], name: &str) -> R<usize> {
    std::str::from_utf8(token)
        .ok()
        .and_then(|text| text.parse::<usize>().ok())
        .ok_or_else(|| {
            format!("The {} field '{}' is not a whole number", name, field_text(token))
        })
}

fn sanitize(text: &[u8]) -> String {
    text.iter()
        .map(|&b| char::from_u32(u32::from(b)).filter(|c| !c.is_control()).unwrap_or('.'))
        .collect()
}

/// Parse and validate the textual header. The audio stream starts right
/// after the header, past at most one separating space.
pub fn parse_header(bytes: &[u8]) -> R<IssHeader> {
    if !is_iss(bytes) {
        return Err(
            "The file does not begin with an Interactive Sound System identifier, IMA_ADPCM_Sound or PCM_Sound"
                .into(),
        );
    }
    let limit = bytes.len().min(HEADER_SCAN_LIMIT);
    let window = &bytes[..limit];
    let mut spans: [(usize, usize); 10] = [(0, 0); 10];
    let mut pos = 0;
    for index in 0..10 {
        match window[pos..].iter().position(|byte| *byte == b' ') {
            Some(next) => {
                spans[index] = (pos, pos + next);
                pos += next + 1;
            }
            // The last field may run to the end of a file with no audio.
            None if index == 9 => {
                spans[index] = (pos, window.len());
                pos = window.len();
            }
            None => {
                return Err(
                    "The Interactive Sound System header is truncated: ten space-separated fields were expected"
                        .into(),
                );
            }
        }
    }
    let token = |index: usize| -> &[u8] { &window[spans[index].0..spans[index].1] };
    let pcm = if token(0) == MAGIC {
        false
    } else if token(0) == PCM_MAGIC {
        true
    } else {
        return Err(format!(
            "The header identifier is '{}', expected IMA_ADPCM_Sound or PCM_Sound",
            field_text(token(0))
        ));
    };
    let block_size = parse_field(token(1), "BlockSize")?;
    let out_size = parse_field(token(3), "OutSize")?;
    let stereo = parse_field(token(4), "Stereo")?;
    let rate_divisor = parse_field(token(6), "RateDivisor")?;
    let size = parse_field(token(9), "Size")?;
    let channels = if stereo == 0 { 1 } else { 2 };
    if rate_divisor == 0 {
        return Err("The RateDivisor field '0' must be at least 1".into());
    }
    let sample_rate = BASE_RATE / rate_divisor as u32;
    if sample_rate == 0 {
        return Err(format!(
            "The RateDivisor field '{}' leaves no whole sample rate under {BASE_RATE} Hz",
            rate_divisor
        ));
    }
    let header_bytes = 4 * channels;
    if block_size < header_bytes {
        return Err(format!(
            "The BlockSize field '{block_size}' is below the {header_bytes}-byte block header a {channels}-channel file must contain"
        ));
    }
    if block_size > MAX_BLOCK_SIZE {
        return Err(format!(
            "The BlockSize field '{block_size}' exceeds the {MAX_BLOCK_SIZE}-byte maximum"
        ));
    }
    // The header ends after the Size token, past one separating space.
    let mut header_end = spans[9].1;
    if bytes.get(header_end) == Some(&b' ') {
        header_end += 1;
    }
    let available = bytes.len().saturating_sub(header_end);
    if available < size {
        return Err(format!(
            "The file holds {available} bytes of audio after the header, but the header declares {size} (truncated)"
        ));
    }
    Ok(IssHeader {
        block_size,
        file_id: sanitize(token(2)),
        out_size,
        channels,
        sample_rate,
        version: field_text(token(8)),
        size,
        header_end,
        pcm,
    })
}

/// Samples a block of `len` bytes decodes to. Adaptive packets open with the
/// per-channel anchor and add two per body byte (both nibbles of the single
/// channel for mono, one frame for stereo); raw packets carry nothing but
/// samples, so every even byte pair is one interleaved sample.
fn block_sample_count(len: usize, channels: usize, pcm: bool) -> R<usize> {
    if pcm {
        if len % 2 != 0 {
            return Err(format!(
                "A PCM block holds {len} bytes, an odd count that leaves a sample half-written"
            ));
        }
        return Ok(len / 2);
    }
    let header_bytes = 4 * channels;
    if len < header_bytes {
        return Err(format!(
            "A block holds {len} bytes, fewer than the {header_bytes}-byte block header"
        ));
    }
    Ok(if channels == 1 {
        1 + 2 * (len - header_bytes)
    } else {
        2 * (1 + (len - header_bytes))
    })
}

/// Expand one nibble: the predictor moves by `((2 * (n & 7) + 1) * step) >> 3`,
/// negated when the sign bit is set, saturating at the 16-bit bounds while
/// the step index follows the IMA table and clamps to [0, 88].
#[inline]
fn expand_nibble(nibble: u8, predictor: i32, index: usize) -> (i32, usize) {
    let step = STEP_TABLE[index];
    let mut delta = (i32::from(nibble & 7) * 2 + 1) * step >> 3;
    if nibble & 8 != 0 {
        delta = -delta;
    }
    let predictor = (predictor + delta).clamp(-32768, 32767);
    let index = (index as i32 + i32::from(INDEX_TABLE[nibble as usize]))
        .clamp(0, i32::try_from(MAX_STEP_INDEX).unwrap_or(i32::MAX)) as usize;
    (predictor, index)
}

fn read_anchor(block: &[u8], channel: usize, block_number: usize) -> R<(i32, usize)> {
    let base = 4 * channel;
    let predictor = i16::from_le_bytes([block[base], block[base + 1]]) as i32;
    let step_index = u16::from_le_bytes([block[base + 2], block[base + 3]]);
    if usize::from(step_index) > MAX_STEP_INDEX {
        return Err(format!(
            "Block {block_number} channel {} declares step index {step_index}, above the {MAX_STEP_INDEX} maximum",
            channel,
        ));
    }
    Ok((predictor, step_index as usize))
}

fn decode_blocks(
    payload: &[u8],
    block_size: usize,
    channels: usize,
    pcm: bool,
    out: &mut [i16],
    blocks: std::ops::Range<usize>,
    cancel: &AtomicBool,
) -> R<()> {
    let header_bytes = 4 * channels;
    let mut written = 0;
    for block_number in blocks {
        checkpoint(cancel)?;
        let start = block_number * block_size;
        let end = (start + block_size).min(payload.len());
        let block = &payload[start..end];
        if !pcm && block.len() < header_bytes {
            return Err(format!(
                "Block {block_number} holds {} bytes, fewer than the {header_bytes}-byte block header",
                block.len()
            ));
        }
        let count = block_sample_count(block.len(), channels, pcm)?;
        if written + count > out.len() {
            return Err("The decode buffer is smaller than the packets require".into());
        }
        let mut predictor = [0i32; 2];
        let mut index = [0usize; 2];
        if !pcm {
            for channel in 0..channels {
                let (value, step_index) = read_anchor(block, channel, block_number)?;
                predictor[channel] = value;
                index[channel] = step_index;
            }
        }
        let mut written_block = written;
        if pcm {
            // Raw packets hold no anchor: the block is interleaved samples.
            for pair in block.chunks_exact(2) {
                out[written_block] = i16::from_le_bytes([pair[0], pair[1]]);
                written_block += 1;
            }
        } else if channels == 1 {
            out[written_block] = predictor[0] as i16;
            written_block += 1;
            for &byte in &block[header_bytes..] {
                for nibble in [byte & 0x0F, (byte >> 4) & 0x0F] {
                    let (value, next) = expand_nibble(nibble, predictor[0], index[0]);
                    predictor[0] = value;
                    index[0] = next;
                    out[written_block] = value as i16;
                    written_block += 1;
                }
            }
        } else {
            out[written_block] = predictor[0] as i16;
            out[written_block + 1] = predictor[1] as i16;
            written_block += 2;
            for &byte in &block[header_bytes..] {
                for channel in 0..channels {
                    // The high nibble carries the left channel, the low the right.
                    let nibble = if channel == 0 { (byte >> 4) & 0x0F } else { byte & 0x0F };
                    let (value, next) = expand_nibble(nibble, predictor[channel], index[channel]);
                    predictor[channel] = value;
                    index[channel] = next;
                    out[written_block + channel] = value as i16;
                }
                written_block += 2;
            }
        }
        if written_block != written + count {
            return Err(format!(
                "Block {block_number} decoded {} samples, expected {count}",
                written_block - written
            ));
        }
        written = written_block;
    }
    if written != out.len() {
        return Err(format!(
            "The decoded range holds {written} samples, expected {}",
            out.len()
        ));
    }
    Ok(())
}

/// Decode the whole file, splitting independent blocks across `workers`
/// threads. Zero workers keeps everything on the calling thread. The trim to
/// the declared output length is the caller's choice, because the adaptive
/// decoders append a constant-padding tail past the real audio and keeping it
/// is only ever a deliberate one.
pub fn decode_iss_stream(
    bytes: &[u8],
    workers: usize,
    trim_to_declared: bool,
    cancel: &AtomicBool,
) -> R<IssDecoded> {
    checkpoint(cancel)?;
    let header = parse_header(bytes)?;
    let channels = header.channels;
    let pcm = header.pcm;
    let block_size = header.block_size;
    let payload = &bytes[header.header_end..header.header_end + header.size];
    if payload.is_empty() {
        return Err("The header declares an empty audio stream".into());
    }
    let full = payload.len() / block_size;
    let remainder = payload.len() % block_size;
    let blocks = full + usize::from(remainder > 0);
    let per_full = block_sample_count(block_size, channels, pcm)?;
    let per_last = if remainder > 0 {
        block_sample_count(remainder, channels, pcm)?
    } else {
        0
    };
    // Sample offset of every block boundary, so any block range maps to a
    // disjoint slice of the output.
    let mut starts = Vec::with_capacity(blocks + 1);
    starts.push(0);
    for block_number in 0..blocks {
        let previous = starts[block_number];
        starts.push(previous + if block_number < full { per_full } else { per_last });
    }
    let total = *starts.last().unwrap_or(&0);
    let jobs = workers.max(1).min(blocks);
    let share = |job: usize| blocks / jobs + usize::from(job <= blocks % jobs);
    let mut samples = vec![0i16; total];
    thread::scope(|scope| -> R<()> {
        let mut handles = Vec::new();
        let mut rest = samples.as_mut_slice();
        let mut block_start = 0;
        for job in 1..jobs {
            let count = share(job);
            let block_end = block_start + count;
            let span = starts[block_end] - starts[block_start];
            let (head, tail) = rest.split_at_mut(span);
            rest = tail;
            // Bound before `block_start` advances, so the worker sees its own
            // range rather than the one the next job starts from.
            let range = block_start..block_end;
            block_start = block_end;
            handles.push(
                thread::Builder::new()
                    .name(format!("iss-decode-{job}"))
                    .spawn_scoped(scope, move || {
                        decode_blocks(payload, block_size, channels, pcm, head, range, cancel)
                    })
                    .map_err(|_| "Could not start an ISS decode worker")?,
            );
        }
        // The calling thread works as one of them too.
        decode_blocks(payload, block_size, channels, pcm, rest, block_start..blocks, cancel)?;
        for handle in handles {
            handle
                .join()
                .map_err(|_| "An ISS decode worker panicked")?
                .map_err(|error| error)?;
        }
        Ok(())
    })?;
    let mut trimmed_frames = 0;
    if header.out_size > 0 {
        let units = total / channels;
        if header.out_size > units {
            return Err(format!(
                "The declared output length {} exceeds the {units} frames the packets decode to",
                header.out_size
            ));
        }
        if header.out_size < units && trim_to_declared {
            trimmed_frames = units - header.out_size;
            samples.truncate(header.out_size * channels);
        }
    }
    Ok(IssDecoded {
        header,
        samples,
        trimmed_frames,
    })
}

/// The key this operation is registered under in the settings registry, on
/// the command line, over the served RPC and in the native operations panel.
pub const OPERATION: &str = "iss_audio_import";

/// The published input contract. Declaring it beside [`Config::read`] keeps
/// the RPC schema, the saved preferences and the panel from drifting apart.
pub fn schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["source", "output"],
        "properties": {
            "source": {"type": "string", "minLength": 1,
                "description": "One Interactive Sound System stream, or a folder of them"},
            "output": {"type": "string", "minLength": 1,
                "description": "The destination file, or the destination folder of a folder import"},
            "format": {"type": "string", "enum": FORMAT_CHOICES,
                "description": "Library output format; the destination extension must agree with it"},
            "bitrate_kbps": {"type": "integer", "minimum": 0, "maximum": u32::MAX,
                "description": "Lossy bitrate, zero for automatic or lossless output"},
            "start_frame": {"type": "integer", "minimum": 0,
                "description": "First frame to import, zero from the start"},
            "end_frame": {"type": "integer", "minimum": 0,
                "description": "Frame after the last one to import, zero to the end"},
            "trim_to_declared": {"type": "boolean",
                "description": "Honor the stream length declared in the header"},
            "workers": {"type": "integer", "minimum": 0,
                "description": "Decode and encode worker count, zero for automatic multicore scheduling"},
            "resource_mode": {"type": "string",
                "enum": ["auto", "standard", "performance", "yolo"]},
            "overwrite": {"type": "boolean",
                "description": "Replace an existing destination file"}
        }
    })
}

fn count(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("Invalid {key} for this host"))
}

fn path(x: &Value, key: &str) -> R<PathBuf> {
    let raw = x[key]
        .as_str()
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| format!("Provide {key}"))?;
    let path = Path::new(raw);
    audio_io::refuse_parent_dir_segments(path, key)?;
    Ok(path.to_path_buf())
}

/// Translate a command line into the same typed fields the registry serves.
pub fn arguments(args: &[String]) -> R<String> {
    if let [body] = args {
        if body.trim_start().starts_with('{') {
            return Ok(body.clone());
        }
    }
    let [source, output, flags @ ..] = args else {
        return Err(
            "Use --iss-audio-import SOURCE OUTPUT [OPTIONS] or a JSON object".into(),
        );
    };
    let mut fields = json!({"source": source, "output": output});
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        let key = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("Expected an option, got {flag}"))?
            .replace('-', "_");
        if fields.get(&key).is_some() {
            return Err(format!("Duplicate option {flag}"));
        }
        fields[&key] = match key.as_str() {
            "overwrite" => Value::Bool(true),
            "format" | "resource_mode" => Value::String(
                flags
                    .next()
                    .ok_or_else(|| format!("Missing value for {flag}"))?
                    .clone(),
            ),
            "bitrate_kbps" | "start_frame" | "end_frame" | "workers" => {
                let raw = flags
                    .next()
                    .ok_or_else(|| format!("Missing value for {flag}"))?;
                serde_json::from_str(raw).map_err(|_| format!("Invalid number for {flag}"))?
            }
            "trim_to_declared" => {
                let raw = flags
                    .next()
                    .ok_or_else(|| format!("Missing value for {flag}"))?;
                match raw.as_str() {
                    "true" | "1" => Value::Bool(true),
                    "false" | "0" => Value::Bool(false),
                    _ => return Err(format!("Invalid boolean for {flag}")),
                }
            }
            _ => return Err(format!("Unknown iss_audio_import option {flag}")),
        };
    }
    Ok(fields.to_string())
}

/// Validate a saved preference object. Paths, the frame window and the
/// permission to replace a file belong to one run, never to a preset.
pub fn validate_saved_preferences(fields: &Map<String, Value>) -> R<()> {
    for (key, value) in fields {
        let valid = match key.as_str() {
            "format" => value
                .as_str()
                .is_some_and(|text| FORMAT_CHOICES.contains(&text)),
            "bitrate_kbps" => value.as_u64().is_some_and(|n| u32::try_from(n).is_ok()),
            "start_frame" | "end_frame" | "workers" => value.as_u64().is_some(),
            "trim_to_declared" => value.as_bool().is_some(),
            "resource_mode" => matches!(
                value.as_str(),
                Some("auto" | "standard" | "performance" | "yolo")
            ),
            _ => false,
        };
        if !valid {
            return Err(format!("Cannot save {key} as an ISS import preference"));
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Config {
    format: Option<String>,
    bitrate_kbps: u32,
    start_frame: usize,
    end_frame: usize,
    trim_to_declared: bool,
    overwrite: bool,
}

impl Config {
    fn read(x: &Value) -> R<Self> {
        // The registry has already supplied missing defaults. Check the merged
        // values too, including those supplied by a settings file.
        crate::operation_contract::check(OPERATION, x, false)?;
        let format = x["format"]
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        if let Some(text) = format.as_deref() {
            // "auto" resolves to nothing and lets the destination decide.
            AudioFormat::parse_option(text)?;
        }
        let bitrate_kbps =
            u32::try_from(count(x, "bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?;
        let start_frame = count(x, "start_frame")?;
        let end_frame = count(x, "end_frame")?;
        if end_frame != 0 && end_frame <= start_frame {
            return Err("end_frame must be greater than start_frame".into());
        }
        let trim_to_declared = x["trim_to_declared"]
            .as_bool()
            .ok_or("Invalid trim_to_declared")?;
        let overwrite = x["overwrite"].as_bool().unwrap_or(false);
        Ok(Self {
            format,
            bitrate_kbps,
            start_frame,
            end_frame,
            trim_to_declared,
            overwrite,
        })
    }

    fn resolve(&self, output: &Path) -> R<AudioFormat> {
        let format = AudioFormat::resolve_output(output, self.format.as_deref())
            .map_err(|error| format!("Invalid ISS import format: {error}"))?;
        self.check_bitrate(format)
    }

    /// A folder has no extension to infer a format from, so a folder import
    /// has to name the one it writes.
    fn resolve_named(&self, output: &Path) -> R<AudioFormat> {
        let unnamed = || {
            format!(
                "A folder import needs a format, because {} has no extension to infer one from",
                output.display()
            )
        };
        let text = self.format.as_deref().ok_or_else(unnamed)?;
        let format = AudioFormat::parse_option(text)
            .map_err(|error| format!("Invalid ISS import format: {error}"))?
            .ok_or_else(unnamed)?;
        self.check_bitrate(format)
    }

    fn check_bitrate(&self, format: AudioFormat) -> R<AudioFormat> {
        if self.bitrate_kbps != 0 && !format.uses_lossy_bitrate() {
            return Err(format!(
                "The {} output does not accept bitrate_kbps",
                format.extension()
            ));
        }
        Ok(format)
    }
}

/// One source and the single file it becomes.
struct Job {
    source: PathBuf,
    output: PathBuf,
}

/// True when the first bytes of a file carry an Interactive Sound System
/// identifier. Content decides, so a mislabelled extension still imports.
fn has_iss_head(file: &Path) -> bool {
    let mut head = [0u8; 16];
    match File::open(file) {
        Ok(mut handle) => {
            use std::io::Read;
            let read = handle.read(&mut head).unwrap_or(0);
            is_iss(&head[..read])
        }
        Err(_) => false,
    }
}

/// Expand the request into the files it imports. A file source becomes one
/// file; a folder source becomes every stream it holds, one file each.
fn plan(source: &Path, output: &Path, config: &Config) -> R<Vec<Job>> {
    let metadata = source
        .metadata()
        .map_err(|e| format!("Cannot read source {}: {e}", source.display()))?;
    if metadata.is_file() {
        return Ok(vec![Job {
            source: source.to_path_buf(),
            output: output.to_path_buf(),
        }]);
    }
    if !metadata.is_dir() {
        return Err(format!(
            "Source {} is neither a file nor a folder",
            source.display()
        ));
    }
    let folder = if output.symlink_metadata().is_ok() {
        output.to_path_buf()
    } else {
        fs::create_dir_all(output).msg()?;
        output.to_path_buf()
    };
    let audio = config.resolve_named(output)?;
    let mut found: Vec<PathBuf> = fs::read_dir(source)
        .msg()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|file| file.is_file() && has_iss_head(file))
        .collect();
    found.sort();
    if found.is_empty() {
        return Err(format!(
            "No Interactive Sound System streams were found in {}",
            source.display()
        ));
    }
    found
        .into_iter()
        .map(|file| {
            let stem = file
                .file_stem()
                .and_then(|text| text.to_str())
                .filter(|text| !text.is_empty())
                .unwrap_or("stream");
            let output = folder.join(format!("{stem}.{}", audio.extension()));
            Ok(Job { source: file, output })
        })
        .collect()
}

/// An exclusive sibling directory keeps the writer's path private and on the
/// destination filesystem. Only one atomic operation publishes the file.
struct Staging(PathBuf);

impl Staging {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = match output.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        fs::create_dir_all(&parent).msg()?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".iss-import-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&dir) {
                Ok(()) => {
                    return Ok(Self(
                        dir.join(output.file_name().ok_or("Missing output filename")?),
                    ))
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.to_string()),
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
        checkpoint(stop)?;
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

/// Decode one stream and hand it to the shared audio writers, so the result
/// is an ordinary library track rather than a private artefact.
fn import_stream(job: &Job, config: &Config, workers: usize, stop: &AtomicBool) -> R<Value> {
    checkpoint(stop)?;
    let source = &job.source;
    let output = &job.output;
    let format = config.resolve(output)?;
    let bytes =
        fs::read(source).map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
    // Refuse a file whose bytes do not carry the identifier before decoding
    // anything, and let the parser report a damaged or truncated header.
    let header = parse_header(&bytes)?;
    let decoded = decode_iss_stream(&bytes, workers, config.trim_to_declared, stop)?;
    if let Ok(existing) = output.symlink_metadata() {
        if !config.overwrite || !existing.is_file() {
            return Err(format!("Output already exists: {}", output.display()));
        }
        if source.canonicalize().msg()? == output.canonicalize().msg()? {
            return Err("Output must differ from source".into());
        }
    }
    let channels = decoded.header.channels;
    let frames = decoded.samples.len() / channels;
    let start = config.start_frame.min(frames);
    // A zero end selects the end of the stream, which is the default.
    let end = if config.end_frame == 0 {
        frames
    } else {
        config.end_frame.min(frames)
    }
    .max(start);
    if start == end {
        return Err(format!(
            "The frame window {start}..{end} selects nothing from {frames} frames"
        ));
    }
    let mut track = Soundtrack::new(
        decoded.header.sample_rate,
        channels,
        decoded.samples[start * channels..end * channels]
            .iter()
            .map(|&value| f32::from(value) / 32768.0)
            .collect(),
    );
    // The packets carried signed sixteen-bit samples; no gain, resampling or
    // dithering is applied on the way out.
    track.source_pcm_bits = Some(16);
    track.name = audio_io::clean_track_name(
        source
            .file_stem()
            .and_then(|text| text.to_str())
            .unwrap_or("iss"),
    );
    let program = audio_io::MediaProgram::audio_only(vec![track]);
    let stage = Staging::new(output)?;
    let receipt = audio_io::write_media_preserving_order(
        &stage.0,
        &program,
        &[true],
        Some(format.extension()),
        config.bitrate_kbps,
    )?;
    // Verification confirms the container on disk and reports the audio stream
    // count it found, so the size the receipt promises comes from the file.
    audio_io::verify_output_file(
        &stage.0,
        receipt.format,
        receipt.video_preserved,
        receipt.audio_tracks,
    )?;
    let bytes = fs::metadata(&stage.0)
        .map_err(|e| format!("Cannot measure {}: {e}", stage.0.display()))?
        .len();
    let imported = json!({
        "source": source,
        "output": output,
        "format": receipt.format.extension(),
        "identifier": if header.pcm { "PCM_Sound" } else { "IMA_ADPCM_Sound" },
        "file_id": header.file_id,
        "version": header.version,
        "block_size": header.block_size,
        "channels": channels,
        "sample_rate": header.sample_rate,
        "declared_out_length": header.out_size,
        "declared_size": header.size,
        "decoded_frames": frames,
        "trimmed_frames": decoded.trimmed_frames,
        "imported_frames": end - start,
        "start_frame": start,
        "end_frame": end,
        "source_pcm_bits": 16,
        "bytes": bytes,
    });
    stage.publish(output, config.overwrite, stop)?;
    Ok(imported)
}

/// Import one Interactive Sound System stream, or every stream in a folder,
/// through the existing library audio pipeline.
pub fn operation(x: &Value, stop: &AtomicBool) -> R<Value> {
    checkpoint(stop)?;
    let config = Config::read(x)?;
    let source = path(x, "source")?;
    let output = path(x, "output")?;
    let mut budget = memory_budget::effective_config();
    if let Some(mode) = x["resource_mode"]
        .as_str()
        .and_then(ResourceMode::parse_strict)
    {
        budget.mode = mode;
    }
    let _local = memory_budget::enter_local_config(budget);
    let policy = budget.to_policy(memory_budget::measure_system());
    let limits = policy.runtime_limits();
    let requested = count(x, "workers")?;
    let workers = match requested {
        0 if budget.mode.is_yolo() => limits.cpu_cores,
        0 => limits.parallel_encodes,
        n => n,
    };
    let jobs = plan(&source, &output, &config)?;
    let mut schedule = ConversionSchedule::new(workers, limits.io_chunk_bytes);
    schedule.memory_bytes = policy.system_ceiling();
    schedule.prepare_workers()?;
    let imported = schedule.run(|| -> R<Vec<Value>> {
        let mut imported = Vec::with_capacity(jobs.len());
        for job in &jobs {
            imported.push(import_stream(job, &config, workers, stop)?);
        }
        Ok(imported)
    })?;
    let imported_frames: u64 = imported
        .iter()
        .map(|entry| entry["imported_frames"].as_u64().unwrap_or(0))
        .sum();
    Ok(json!({
        "operation": OPERATION,
        "imports": imported,
        "count": imported.len(),
        "imported_frames": imported_frames,
        "requested_workers": requested,
        "workers": workers,
        "workers_used": schedule.observed_workers(),
        "resource_mode": budget.mode.key(),
        "trim_to_declared": config.trim_to_declared,
        "start_frame": config.start_frame,
        "end_frame": config.end_frame,
        "bitrate_kbps": config.bitrate_kbps,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn header(block_size: usize, file_id: &str, out_size: usize, stereo: usize, rate_divisor: usize, size: usize) -> Vec<u8> {
        format!(
            "IMA_ADPCM_Sound {block_size} {file_id}\x00 {out_size} {stereo} 1 {rate_divisor} 0 1.000 {size} "
        )
        .into_bytes()
    }

    fn mono_block(predictor: i16, index: u16, body: &[u8]) -> Vec<u8> {
        let mut block = Vec::new();
        block.extend(i16::to_le_bytes(predictor));
        block.extend(u16::to_le_bytes(index));
        block.extend(body);
        block
    }

    fn stereo_block(lp: i16, li: u16, rp: i16, ri: u16, body: &[u8]) -> Vec<u8> {
        let mut block = Vec::new();
        block.extend(i16::to_le_bytes(lp));
        block.extend(u16::to_le_bytes(li));
        block.extend(i16::to_le_bytes(rp));
        block.extend(u16::to_le_bytes(ri));
        block.extend(body);
        block
    }

    #[test]
    fn detects_the_identifier() {
        assert!(is_iss(b"IMA_ADPCM_Sound 512 x 1 0 1 0 1.000 0 "));
        assert!(!is_iss(b"RIFFxxxxWAVE"));
        assert!(!is_iss(b"IMA_ADPCM_Sou"));
    }

    fn serial(bytes: &[u8]) -> IssDecoded {
        decode(bytes).expect("decode")
    }

    fn decode(bytes: &[u8]) -> R<IssDecoded> {
        decode_iss_stream(bytes, 1, true, &AtomicBool::new(false))
    }

    fn scale(decoded: &IssDecoded) -> PcmTrack {
        let samples = decoded
            .samples
            .iter()
            .map(|&value| f32::from(value) / 32768.0)
            .collect();
        PcmTrack::new(decoded.header.sample_rate, decoded.header.channels, samples)
    }

    #[test]
    fn decodes_a_mono_block_with_anchor_and_trims() {
        // Anchor -2 at step index 0; body 0x09 then zeros.
        // Nibble 9: delta (3 * 7) >> 3 = 2, negated -> -4, index stays 0.
        // Zero nibbles hold -4. Nine samples per 8-byte block.
        let block = mono_block(-2, 0, &[0x09, 0x00, 0x00, 0x00]);
        let mut file = header(8, "010203", 5, 0, 1, block.len());
        file.extend(block);
        let decoded = serial(&file);
        assert_eq!(decoded.samples, vec![-2, -4, -4, -4, -4]);
        assert_eq!(decoded.trimmed_frames, 4);
        assert_eq!(decoded.header.channels, 1);
        assert_eq!(decoded.header.sample_rate, 44100);
        assert_eq!(decoded.header.file_id, "010203.");
    }

    #[test]
    fn keeps_everything_when_the_declared_length_is_zero() {
        let block = mono_block(0, 0, &[0x00; 4]);
        let mut file = header(8, "010203", 0, 0, 2, block.len());
        file.extend(block);
        let decoded = serial(&file);
        assert_eq!(decoded.samples.len(), 9);
        assert_eq!(decoded.trimmed_frames, 0);
        assert_eq!(decoded.header.sample_rate, 22050);
    }

    #[test]
    fn decodes_stereo_frames_high_nibble_left() {
        // L anchor -1, R anchor 0. Byte 0x12: L nibble 1 -> +2 -> 1;
        // R nibble 2 -> +4 -> 4. Byte 0x34: L nibble 3 -> +6 -> 7;
        // R nibble 4 -> +7 -> 11. Three frames of two samples.
        let block = stereo_block(-1, 0, 0, 0, &[0x12, 0x34]);
        let mut file = header(10, "010203", 0, 1, 1, block.len());
        file.extend(block);
        let decoded = serial(&file);
        assert_eq!(decoded.header.channels, 2);
        assert_eq!(decoded.samples, vec![-1, 0, 1, 4, 7, 11]);
    }

    #[test]
    fn scales_sixteen_bit_samples_to_unit_range() {
        let block = mono_block(-2, 0, &[0x09, 0x00, 0x00, 0x00]);
        let mut file = header(8, "010203", 9, 0, 1, block.len());
        file.extend(block);
        let track = scale(&decode(&file).expect("scale"));
        assert_eq!(track.channels, 1);
        assert_eq!(track.sample_rate, 44100);
        assert_eq!(track.samples[0], -2.0 / 32768.0);
        assert_eq!(track.samples[1], -4.0 / 32768.0);
    }

    #[test]
    fn parallel_matches_serial_across_blocks() {
        // Two 64-byte blocks: 4 anchor bytes plus 60 body bytes each.
        let mut block = mono_block(100, 3, &[0x5A; 60]);
        block.extend(mono_block(-100, 80, &[0xA5; 60]));
        let mut file = header(64, "010203", 0, 0, 1, block.len());
        file.extend(block);
        let expected = serial(&file).samples;
        for workers in [1, 2, 3, 7] {
            let parallel = decode_iss_stream(&file, workers, true, &AtomicBool::new(false)).expect("parallel");
            assert_eq!(parallel.samples, expected, "workers {workers}");
        }
    }

    #[test]
    fn rejects_bad_identifiers_and_headers() {
        let error = decode(b"RIFFxxxxWAVEfmt ").expect_err("magic");
        assert!(error.contains("IMA_ADPCM_Sound"), "{error}");

        let mut short = b"IMA_ADPCM_Sound 512 x 1 0 1 0 1.000 ".to_vec();
        short.extend(mono_block(0, 0, &[0; 4]));
        let error = decode(&short).expect_err("truncated header");
        assert!(error.contains("ten space-separated fields"), "{error}");

        // The identifier prefix holds but the full field does not.
        let mut wrong_id = b"IMA_ADPCM_SoundX 8 010203\x00 9 0 1 1 0 1.000 12 ".to_vec();
        wrong_id.extend(mono_block(0, 0, &[0; 4]));
        let error = decode(&wrong_id).expect_err("identifier");
        assert!(error.contains("expected IMA_ADPCM_Sound"), "{error}");
    }

    #[test]
    fn rejects_bad_numbers() {
        let mut zero_divisor = header(8, "010203", 9, 0, 0, 8);
        zero_divisor.extend(mono_block(0, 0, &[0; 4]));
        let error = decode(&zero_divisor).expect_err("rate divisor");
        assert!(error.contains("RateDivisor"), "{error}");

        let mut huge_divisor = header(8, "010203", 9, 0, 99999, 8);
        huge_divisor.extend(mono_block(0, 0, &[0; 4]));
        let error = decode(&huge_divisor).expect_err("rate divisor");
        assert!(error.contains("no whole sample rate"), "{error}");

        let mut tiny_block = header(3, "010203", 9, 0, 1, 8);
        tiny_block.extend(mono_block(0, 0, &[0; 4]));
        let error = decode(&tiny_block).expect_err("block size");
        assert!(error.contains("BlockSize"), "{error}");

        let mut non_numeric = b"IMA_ADPCM_Sound eight 010203\x00 9 0 1 2 0 1.000 8 ".to_vec();
        non_numeric.extend(mono_block(0, 0, &[0; 4]));
        let error = decode(&non_numeric).expect_err("block size");
        assert!(error.contains("not a whole number"), "{error}");
    }

    #[test]
    fn rejects_step_indices_above_eighty_eight() {
        let block = mono_block(0, 89, &[0; 4]);
        let mut file = header(8, "010203", 9, 0, 1, block.len());
        file.extend(block);
        let error = decode(&file).expect_err("step index");
        assert!(error.contains("step index 89"), "{error}");
    }

    #[test]
    fn rejects_truncated_audio_and_oversized_declarations() {
        let block = mono_block(0, 0, &[0; 4]);
        let mut file = header(8, "010203", 9, 0, 1, 32);
        file.extend(block.clone());
        let error = decode(&file).expect_err("truncated");
        assert!(error.contains("truncated"), "{error}");

        // An 8-byte stream over an 8-byte block decodes to 9 frames.
        let mut oversized = header(8, "010203", 99, 0, 1, block.len());
        oversized.extend(block);
        let error = decode(&oversized).expect_err("oversized");
        assert!(error.contains("exceeds the 9 frames"), "{error}");

        let empty = header(8, "010203", 0, 0, 1, 0);
        let error = decode(&empty).expect_err("empty");
        assert!(error.contains("empty audio stream"), "{error}");
    }

    #[test]
    fn ignores_trailing_bytes_past_the_declared_stream() {
        let block = mono_block(0, 0, &[0; 4]);
        let mut file = header(8, "010203", 9, 0, 1, block.len());
        file.extend(block);
        file.extend([0xFF, 0xFE]);
        let decoded = decode(&file).expect("decode");
        assert_eq!(decoded.samples.len(), 9);
    }

    #[test]
    fn cancellation_stops_the_decode() {
        let mut block = mono_block(0, 0, &[0; 60]);
        for _ in 0..200 {
            block.extend(mono_block(0, 0, &[0; 60]));
        }
        let mut file = header(64, "010203", 0, 0, 1, block.len());
        file.extend(block);
        let cancel = AtomicBool::new(true);
        let error = decode_iss_stream(&file, 4, true, &cancel).expect_err("cancelled");
        assert!(error.contains("cancelled"), "{error}");
    }
}
