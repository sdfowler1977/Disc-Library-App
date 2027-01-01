//! Pure-Rust IRCAM sound file (`.sf`) decoder.
//!
//! The IRCAM `.sf` container — the sound-file format used by IRCAM's Sporth
//! and SoundBridge tooling — is a fixed 1024-byte header followed by raw
//! interleaved sample data. The header's first four bytes hold a marker in
//! which one byte varies (conventionally `0x01..=0x04` across architectures),
//! so the reference format is detected with a marker/mask pair that masks out
//! that byte completely and accepts any value at that position:
//!
//! - big-endian files begin `64 A3 <xx> 00`
//! - little-endian files begin `00 <xx> A3 64`
//!
//! After the marker come the sample rate (IEEE-754 32-bit float), the channel
//! count (32-bit integer), and the sample encoding code (32-bit integer), all
//! in the file's own byte order, then zero padding up to byte 1024. Sample
//! data starts at offset 1024.
//!
//! Every decode path normalizes samples to full scale `1.0`, matching the
//! other `audio_codecs` decoders: 16-bit PCM and G.711 expand to the native
//! 16-bit range divided by 32768, 32-bit PCM divides by 2^31, and 32-bit
//! float is carried through unchanged.
//!
//! # Format references
//!
//! - The IRCAM `.sf` container as implemented by libsndfile, `src/ircam.c`
//!   (<https://github.com/libsndfile/libsndfile/blob/master/src/ircam.c>):
//!   `IRCAM_DATA_OFFSET` = 1024, the `IRCAM_BE_MASK`/`IRCAM_BE_MARKER`
//!   (`0xFFFF00FF`/`0x64A30000`) and `IRCAM_LE_MASK`/`IRCAM_LE_MARKER`
//!   (`0xFF00FFFF`/`0x0000A364`) marker pair, the encoding enum
//!   (`IRCAM_PCM_16` = 0x00002, `IRCAM_FLOAT` = 0x00004, `IRCAM_ALAW` =
//!   0x10001, `IRCAM_ULAW` = 0x20001, `IRCAM_PCM_32` = 0x40004), the
//!   `SF_MAX_CHANNELS` (1024, `src/common.h`) channel-count sanity bound,
//!   nearest-integer sample-rate rounding (`psf_lrintf(samplerate)`), and
//!   the frame-count relation `frames = datalength / blockwidth` (where
//!   upstream truncates trailing bytes, while this decoder requires
//!   `datalength % blockwidth == 0` and refuses partial trailing frames with
//!   a scoped `IRCAM: truncated sample data` error).
//! - ITU-T G.711 for the mu-law and A-law 8-bit companding expansions
//!   (exact signed linear ranges `±32124` and `±32256`, within `i16`),
//!   matching the repository's existing telephony primitives in
//!   `src/capture/studio/whep.rs` and `src/capture/studio/whip.rs`.
//! - IRCAM's `.sf` sound-file documentation for Sporth/SoundBridge, which
//!   describes the same container.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

use super::PcmTrack;

/// Size of the IRCAM `.sf` header in bytes; sample data begins here.
/// Exact reference: `IRCAM_DATA_OFFSET = 1024` in libsndfile `src/ircam.c`.
pub const HEADER_SIZE: usize = 1024;

/// Maximum channel count accepted from an IRCAM header.
/// Exact reference: `SF_MAX_CHANNELS = 1024` in libsndfile `src/common.h`
/// (checked in `src/ircam.c` for `SFE_IRCAM_BAD_CHANNELS`).
pub const MAX_CHANNELS: usize = 1024;

const ENCODING_PCM_16: u32 = 0x0000_0002;
const ENCODING_FLOAT: u32 = 0x0000_0004;
const ENCODING_ALAW: u32 = 0x0001_0001;
const ENCODING_ULAW: u32 = 0x0002_0001;
const ENCODING_PCM_32: u32 = 0x0004_0004;

/// Byte order of the multi-byte IRCAM header fields and samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrcamEndianness {
    Big,
    Little,
}

/// Sample encoding carried by an IRCAM `.sf` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrcamEncoding {
    Pcm16,
    Pcm32,
    Float32,
    MuLaw,
    Alaw,
}

impl IrcamEncoding {
    /// Human-readable encoding name for reports.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pcm16 => "16-bit PCM",
            Self::Pcm32 => "32-bit PCM",
            Self::Float32 => "32-bit float",
            Self::MuLaw => "mu-law",
            Self::Alaw => "A-law",
        }
    }

    /// Bytes one channel's sample occupies.
    pub fn bytes_per_sample(&self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::Pcm32 | Self::Float32 => 4,
            Self::MuLaw | Self::Alaw => 1,
        }
    }

    fn from_code(code: u32) -> Result<Self, String> {
        match code {
            ENCODING_PCM_16 => Ok(Self::Pcm16),
            ENCODING_PCM_32 => Ok(Self::Pcm32),
            ENCODING_FLOAT => Ok(Self::Float32),
            ENCODING_ULAW => Ok(Self::MuLaw),
            ENCODING_ALAW => Ok(Self::Alaw),
            other => Err(format!("IRCAM: unknown sample encoding 0x{other:08X}")),
        }
    }
}

/// Parsed IRCAM `.sf` header describing the stream that follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrcamHeader {
    pub endianness: IrcamEndianness,
    pub sample_rate: u32,
    pub channels: usize,
    pub encoding: IrcamEncoding,
    /// Sample-data bytes available after the 1024-byte header.
    pub data_len: u64,
    /// Whole frames present in the sample data.
    pub frames: u64,
}

impl IrcamHeader {
    /// Bytes one complete frame (all channels) occupies.
    pub fn block_size(&self) -> usize {
        self.channels * self.encoding.bytes_per_sample()
    }

    /// Duration in seconds implied by the frame count and sample rate.
    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames as f64 / self.sample_rate as f64
        }
    }
}

/// Whether `head` begins with an IRCAM `.sf` marker.
///
/// The reference format masks out the varying marker byte completely
/// (`IRCAM_BE_MASK = 0xFFFF00FF` / `IRCAM_BE_MARKER = 0x64A30000`,
/// `IRCAM_LE_MASK = 0xFF00FFFF` / `IRCAM_LE_MARKER = 0x0000A364`), so the
/// fixed disk-order bytes identify both the format and the file's endianness
/// regardless of the varying byte (conventionally `0x01..=0x04`):
/// big-endian `64 A3 <xx> 00`, little-endian `00 <xx> A3 64`.
pub fn looks_like_ircam(head: &[u8]) -> bool {
    if head.len() < 4 {
        return false;
    }
    (head[0] == 0x64 && head[1] == 0xA3 && head[3] == 0x00)
        || (head[0] == 0x00 && head[2] == 0xA3 && head[3] == 0x64)
}

/// Parse and validate an IRCAM `.sf` header.
///
/// `head` must hold at least the first 16 marker/field bytes; `file_len` is
/// the full file size used to derive the sample-data length. The endianness
/// is taken from the disk-order marker, which is equivalent to (and more
/// direct than) the reference implementation's channel-count re-read
/// heuristic; the channel count is then validated against `MAX_CHANNELS`,
/// reproducing the reference's `SFE_IRCAM_BAD_CHANNELS` bound. Malformed or
/// truncated input yields a scoped `IRCAM: ...` error.
pub fn parse_header(head: &[u8], file_len: u64) -> Result<IrcamHeader, String> {
    if head.len() < 16 {
        return Err("IRCAM: header is truncated".to_string());
    }
    if file_len < HEADER_SIZE as u64 {
        return Err("IRCAM: file is shorter than the 1024-byte header".to_string());
    }
    let endianness = if head[0] == 0x64 && head[1] == 0xA3 && head[3] == 0x00 {
        IrcamEndianness::Big
    } else if head[0] == 0x00 && head[2] == 0xA3 && head[3] == 0x64 {
        IrcamEndianness::Little
    } else {
        return Err("IRCAM: missing IRCAM marker".to_string());
    };

    let big = endianness == IrcamEndianness::Big;
    let read_u32 = |off: usize| -> u32 {
        let bytes = [head[off], head[off + 1], head[off + 2], head[off + 3]];
        if big {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        }
    };

    let rate_bits = read_u32(4);
    let channels_raw = read_u32(8);
    let encoding_code = read_u32(12);

    let rate = f32::from_bits(rate_bits);
    if !rate.is_finite() || rate <= 0.0 {
        return Err(format!("IRCAM: invalid sample rate {rate}"));
    }
    // Round to nearest integer to match libsndfile's `psf_lrintf(samplerate)`
    // in `src/ircam.c`, checking against the exact `u32` range in f64.
    let rounded = f64::from(rate).round();
    if rounded < 1.0 || rounded > f64::from(u32::MAX) {
        return Err(format!("IRCAM: invalid sample rate {rate}"));
    }
    let sample_rate = rounded as u32;

    let channels = channels_raw as usize;
    if channels == 0 || channels > MAX_CHANNELS {
        return Err(format!("IRCAM: implausible channel count {channels}"));
    }

    let encoding = IrcamEncoding::from_code(encoding_code)?;

    let data_len = file_len - HEADER_SIZE as u64;
    let block = (channels * encoding.bytes_per_sample()) as u64;
    let frames = data_len / block;
    if data_len % block != 0 {
        let remainder = data_len % block;
        return Err(format!(
            "IRCAM: truncated sample data ({remainder} byte(s) past the last complete frame)"
        ));
    }

    Ok(IrcamHeader {
        endianness,
        sample_rate,
        channels,
        encoding,
        data_len,
        frames,
    })
}

/// Decode a complete IRCAM `.sf` file held in memory.
///
/// Mirrors the other `audio_codecs` decoders: returns a [`PcmTrack`] whose
/// samples are normalized to full scale `1.0`. Malformed or truncated input
/// yields a scoped `IRCAM: ...` error.
pub fn decode_ircam(bytes: &[u8]) -> Result<PcmTrack, String> {
    Ok(decode_ircam_with_header(bytes)?.0)
}

/// Decode a complete IRCAM `.sf` file held in memory and return the parsed
/// header alongside the track, so callers can map the source encoding onto
/// their own fidelity representations (for example keeping 16-bit PCM and
/// G.711 sources on an exact integer path while carrying float and 32-bit PCM
/// sources as floats).
pub fn decode_ircam_with_header(bytes: &[u8]) -> Result<(PcmTrack, IrcamHeader), String> {
    let header = parse_header(bytes, bytes.len() as u64)?;
    let data = &bytes[HEADER_SIZE..];
    let frames = header.frames as usize;
    let mut samples = vec![0f32; frames * header.channels];
    decode_range_into(data, &header, &mut samples, 0, frames);
    Ok((
        PcmTrack::new(header.sample_rate, header.channels, samples),
        header,
    ))
}

/// Decode an IRCAM `.sf` file from a readable stream, distributing frame
/// ranges across `workers` threads.
///
/// The header is read from the stream first, then the sample data is pulled
/// incrementally (no seeking required) and decoded in parallel across whole
/// frame ranges. `workers` is the number of decode threads; values below 1 are
/// treated as 1 and counts above the frame count are clamped to it, so an
/// explicit user worker count is always honored. `cancel` is observed between
/// whole frame ranges, so a cancellation request yields a scoped `Cancelled`
/// error once the running workers finish. Malformed, truncated, or unreadable
/// input yields a scoped `IRCAM: ...` error.
pub fn decode_ircam_streaming<R: Read>(
    reader: &mut R,
    file_len: u64,
    workers: usize,
    cancel: &AtomicBool,
) -> Result<PcmTrack, String> {
    let mut head = [0u8; HEADER_SIZE];
    read_fully(reader, &mut head, "header")?;
    let header = parse_header(&head, file_len)?;
    let channels = header.channels;
    let block = header.block_size();
    let total_frames = header.frames as usize;

    if total_frames == 0 {
        return Ok(PcmTrack::new(header.sample_rate, channels, Vec::new()));
    }

    // Pull the sample data from the stream, then decode whole frame ranges in
    // parallel. The decoded track dominates memory, so holding the compressed
    // input alongside it keeps the streaming path simple and deterministic.
    let data_len = total_frames * block;
    let mut data = vec![0u8; data_len];
    read_fully(reader, &mut data, "sample data")?;

    let workers = workers.clamp(1, total_frames);
    let chunk = (total_frames + workers - 1) / workers;

    let mut samples = vec![0f32; total_frames * channels];
    let data_ref = &data;
    let header_ref = &header;
    let scope_result = std::thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::new();
        let mut rest: &mut [f32] = &mut samples;
        let mut frame_start = 0usize;
        while frame_start < total_frames {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".to_string());
            }
            let frame_end = (frame_start + chunk).min(total_frames);
            let len = (frame_end - frame_start) * channels;
            let (dest, tail) = rest.split_at_mut(len);
            let handle = scope.spawn(move || {
                decode_range_into(data_ref, header_ref, dest, frame_start, frame_end);
            });
            handles.push(handle);
            rest = tail;
            frame_start = frame_end;
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "IRCAM: decoder worker panicked".to_string())?;
        }
        Ok(())
    });
    scope_result?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".to_string());
    }

    Ok(PcmTrack::new(header.sample_rate, channels, samples))
}

fn read_fully<R: Read>(reader: &mut R, buf: &mut [u8], what: &str) -> Result<(), String> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                return Err(format!(
                    "IRCAM: truncated {what} (expected {} byte(s), got {filled})",
                    buf.len()
                ));
            }
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("IRCAM: read error: {e}")),
        }
    }
    Ok(())
}

/// Decode frames `[frame_start, frame_end)` from `data` into `dest`.
fn decode_range_into(
    data: &[u8],
    header: &IrcamHeader,
    dest: &mut [f32],
    frame_start: usize,
    frame_end: usize,
) {
    let block = header.block_size();
    let channels = header.channels;
    let big = header.endianness == IrcamEndianness::Big;
    for (index, frame) in (frame_start..frame_end).enumerate() {
        let base = frame * block;
        for channel in 0..channels {
            let at = base + channel * header.encoding.bytes_per_sample();
            dest[index * channels + channel] = decode_sample(&data[at..], header, big);
        }
    }
}

fn decode_sample(bytes: &[u8], header: &IrcamHeader, big: bool) -> f32 {
    match header.encoding {
        IrcamEncoding::Pcm16 => {
            let v = if big {
                i16::from_be_bytes([bytes[0], bytes[1]])
            } else {
                i16::from_le_bytes([bytes[0], bytes[1]])
            };
            f32::from(v) / 32768.0
        }
        IrcamEncoding::Pcm32 => {
            let v = if big {
                i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            } else {
                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            };
            (f64::from(v) / 2_147_483_648.0) as f32
        }
        IrcamEncoding::Float32 => {
            if big {
                f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            } else {
                f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            }
        }
        IrcamEncoding::MuLaw => f32::from(mu_law_to_linear16(bytes[0])) / 32768.0,
        IrcamEncoding::Alaw => f32::from(a_law_to_linear16(bytes[0])) / 32768.0,
    }
}

/// ITU-T G.711 mu-law expansion (8-bit mu-law to linear 16-bit PCM), matching
/// the repository's existing telephony primitive.
///
/// For every `u8`, the formula produces a magnitude in `[0, 32124]`, which
/// fits inside `i16` (`[-32768, 32767]`) without clamping.
fn mu_law_to_linear16(u: u8) -> i16 {
    let u = !u;
    let sign = (u & 0x80) != 0;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let sample = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    if sign {
        (-sample) as i16
    } else {
        sample as i16
    }
}

/// ITU-T G.711 A-law expansion (8-bit A-law to linear 16-bit PCM).
///
/// Per ITU-T G.711 Tables 1a and 1b, the stored octet is unscrambled with
/// `0x55`, bit 7 is 1 for positive samples and 0 for negative samples, and
/// for every `u8` the magnitude stays in `[8, 32256]`, which fits inside
/// `i16` (`[-32768, 32767]`) without clamping.
fn a_law_to_linear16(a: u8) -> i16 {
    let a = a ^ 0x55;
    let positive = (a & 0x80) != 0;
    let exponent = ((a >> 4) & 0x07) as i32;
    let mantissa = (a & 0x0F) as i32;
    let sample = if exponent == 0 {
        (mantissa << 4) + 8
    } else {
        ((mantissa << 4) + 0x108) << (exponent - 1)
    };
    if positive {
        sample as i16
    } else {
        (-sample) as i16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::atomic::AtomicBool;

    fn put_f32(head: &mut [u8], off: usize, v: f32, big: bool) {
        let bytes = if big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        head[off..off + 4].copy_from_slice(&bytes);
    }

    fn put_u32(head: &mut [u8], off: usize, v: u32, big: bool) {
        let bytes = if big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        head[off..off + 4].copy_from_slice(&bytes);
    }

    /// Build a synthetic IRCAM `.sf` file with the given endianness/encoding.
    fn build_sf(
        big: bool,
        encoding_code: u32,
        sample_rate: f32,
        channels: u32,
        data: &[u8],
    ) -> Vec<u8> {
        let mut head = vec![0u8; HEADER_SIZE];
        if big {
            head[0] = 0x64;
            head[1] = 0xA3;
            head[2] = 0x02;
            head[3] = 0x00;
        } else {
            head[0] = 0x00;
            head[1] = 0x03;
            head[2] = 0xA3;
            head[3] = 0x64;
        }
        put_f32(&mut head, 4, sample_rate, big);
        put_u32(&mut head, 8, channels, big);
        put_u32(&mut head, 12, encoding_code, big);
        head.extend_from_slice(data);
        head
    }

    #[test]
    fn detects_markers() {
        assert!(looks_like_ircam(&[0x64, 0xA3, 0x02, 0x00]));
        assert!(looks_like_ircam(&[0x64, 0xA3, 0x01, 0x00]));
        assert!(looks_like_ircam(&[0x64, 0xA3, 0x00, 0x00]));
        assert!(looks_like_ircam(&[0x64, 0xA3, 0xFF, 0x00]));
        assert!(looks_like_ircam(&[0x00, 0x03, 0xA3, 0x64]));
        assert!(looks_like_ircam(&[0x00, 0x04, 0xA3, 0x64]));
        assert!(looks_like_ircam(&[0x00, 0x00, 0xA3, 0x64]));
        assert!(looks_like_ircam(&[0x00, 0xFF, 0xA3, 0x64]));
        assert!(!looks_like_ircam(&[0x52, 0x49, 0x46, 0x46]));
        assert!(!looks_like_ircam(&[0x64, 0xA3]));
        assert!(!looks_like_ircam(&[]));
    }

    #[test]
    fn rounds_fractional_sample_rate_to_nearest() {
        let up = build_sf(true, ENCODING_PCM_16, 44100.5, 2, &vec![0u8; 4]);
        assert_eq!(
            parse_header(&up, up.len() as u64).unwrap().sample_rate,
            44101
        );

        let down = build_sf(false, ENCODING_PCM_16, 44100.4, 2, &vec![0u8; 4]);
        assert_eq!(
            parse_header(&down, down.len() as u64).unwrap().sample_rate,
            44100
        );

        let tiny_up = build_sf(true, ENCODING_PCM_16, 0.5, 1, &vec![0u8; 2]);
        assert_eq!(
            parse_header(&tiny_up, tiny_up.len() as u64)
                .unwrap()
                .sample_rate,
            1
        );

        let tiny_zero = build_sf(true, ENCODING_PCM_16, 0.4, 1, &vec![0u8; 2]);
        assert!(parse_header(&tiny_zero, tiny_zero.len() as u64).is_err());
    }

    #[test]
    fn g711_tables_stay_within_canonical_linear16_bounds() {
        for byte in 0u8..=u8::MAX {
            let ulaw = mu_law_to_linear16(byte);
            assert!(
                (-32124..=32124).contains(&ulaw),
                "mu-law 0x{byte:02X} = {ulaw}"
            );
            let alaw = a_law_to_linear16(byte);
            assert!(
                (-32256..=32256).contains(&alaw),
                "A-law 0x{byte:02X} = {alaw}"
            );
        }
    }

    #[test]
    fn parses_big_endian_header() {
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &vec![0u8; 8]);
        let header = parse_header(&file, file.len() as u64).unwrap();
        assert_eq!(header.endianness, IrcamEndianness::Big);
        assert_eq!(header.sample_rate, 44100);
        assert_eq!(header.channels, 2);
        assert_eq!(header.encoding, IrcamEncoding::Pcm16);
        assert_eq!(header.block_size(), 4);
        assert_eq!(header.frames, 2);
        assert_eq!(header.data_len, 8);
        assert!((header.duration_seconds() - 2.0 / 44100.0).abs() < 1e-9);
    }

    #[test]
    fn parses_little_endian_header() {
        let file = build_sf(false, ENCODING_FLOAT, 48000.0, 1, &vec![0u8; 16]);
        let header = parse_header(&file, file.len() as u64).unwrap();
        assert_eq!(header.endianness, IrcamEndianness::Little);
        assert_eq!(header.sample_rate, 48000);
        assert_eq!(header.encoding, IrcamEncoding::Float32);
        assert_eq!(header.frames, 4);
    }

    #[test]
    fn decodes_big_endian_pcm16() {
        let mut data = Vec::new();
        for v in [i16::MIN, -1, 0, 1, 1000, -1000, i16::MAX, 0] {
            data.extend_from_slice(&v.to_be_bytes());
        }
        let file = build_sf(true, ENCODING_PCM_16, 48000.0, 2, &data);
        let track = decode_ircam(&file).unwrap();
        assert_eq!(track.sample_rate, 48000);
        assert_eq!(track.channels, 2);
        assert_eq!(track.samples.len(), 8);
        assert_eq!(track.samples[0], f32::from(i16::MIN) / 32768.0);
        assert_eq!(track.samples[3], 1.0 / 32768.0);
        assert_eq!(track.samples[6], f32::from(i16::MAX) / 32768.0);
    }

    #[test]
    fn decodes_little_endian_pcm16() {
        let mut data = Vec::new();
        for v in [i16::MIN, 0, i16::MAX, 1234] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let file = build_sf(false, ENCODING_PCM_16, 44100.0, 2, &data);
        let track = decode_ircam(&file).unwrap();
        assert_eq!(track.samples[0], f32::from(i16::MIN) / 32768.0);
        assert_eq!(track.samples[2], f32::from(i16::MAX) / 32768.0);
    }

    #[test]
    fn decodes_float32_exactly() {
        let vals = [0.0f32, 1.0, -1.0, 0.5, -0.25, f32::MAX, f32::MIN, 3.14159];
        let mut data = Vec::new();
        for v in vals {
            data.extend_from_slice(&v.to_be_bytes());
        }
        let file = build_sf(true, ENCODING_FLOAT, 44100.0, 2, &data);
        let track = decode_ircam(&file).unwrap();
        for (i, v) in vals.iter().enumerate() {
            assert_eq!(track.samples[i], *v);
        }
    }

    #[test]
    fn decodes_big_endian_pcm32() {
        let mut data = Vec::new();
        for v in [i32::MIN, -1, 0, 1, i32::MAX] {
            data.extend_from_slice(&v.to_be_bytes());
        }
        let file = build_sf(true, ENCODING_PCM_32, 44100.0, 1, &data);
        let track = decode_ircam(&file).unwrap();
        assert_eq!(
            track.samples[0],
            (f64::from(i32::MIN) / 2_147_483_648.0) as f32
        );
        assert_eq!(
            track.samples[4],
            (f64::from(i32::MAX) / 2_147_483_648.0) as f32
        );
    }

    #[test]
    fn decodes_mu_law() {
        let bytes = [0x80u8, 0x00, 0xFF, 0x7F, 0x55];
        let file = build_sf(false, ENCODING_ULAW, 8000.0, 1, &bytes);
        let track = decode_ircam(&file).unwrap();
        for (i, &b) in bytes.iter().enumerate() {
            assert_eq!(track.samples[i], f32::from(mu_law_to_linear16(b)) / 32768.0);
        }
        assert_eq!(mu_law_to_linear16(0x80), 32124);
        assert_eq!(mu_law_to_linear16(0x00), -32124);
        assert_eq!(mu_law_to_linear16(0xFF), 0);
    }

    #[test]
    fn decodes_a_law() {
        let bytes = [0x00u8, 0x55, 0xAA, 0x2A, 0xD5, 0x80, 0x7F, 0xFF];
        let file = build_sf(false, ENCODING_ALAW, 8000.0, 1, &bytes);
        let track = decode_ircam(&file).unwrap();
        for (i, &b) in bytes.iter().enumerate() {
            assert_eq!(track.samples[i], f32::from(a_law_to_linear16(b)) / 32768.0);
        }
        // ITU-T G.711 Table 1a/1b landmark values (bit 7 of unscrambled octet = 1 positive).
        assert_eq!(a_law_to_linear16(0x00), -5504);
        assert_eq!(a_law_to_linear16(0x80), 5504);
        assert_eq!(a_law_to_linear16(0xAA), 32256);
        assert_eq!(a_law_to_linear16(0x2A), -32256);
        assert_eq!(a_law_to_linear16(0x55), -8);
        assert_eq!(a_law_to_linear16(0xD5), 8);
        assert_eq!(a_law_to_linear16(0x7F), -848);
        assert_eq!(a_law_to_linear16(0xFF), 848);
        for byte in 0u8..=u8::MAX {
            let v = a_law_to_linear16(byte);
            if byte < 0x80 {
                assert!(v < 0, "A-law 0x{byte:02X} = {v}");
            } else {
                assert!(v > 0, "A-law 0x{byte:02X} = {v}");
            }
            assert_eq!(a_law_to_linear16(byte ^ 0x80), -v);
        }
    }

    #[test]
    fn reports_truncated_sample_data() {
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &[0u8; 5]);
        let err = decode_ircam(&file).unwrap_err();
        assert!(err.contains("truncated"), "got: {err}");
    }

    #[test]
    fn reports_file_shorter_than_header() {
        let mut file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &[]);
        file.truncate(512);
        let err = decode_ircam(&file).unwrap_err();
        assert!(err.contains("shorter"), "got: {err}");
    }

    #[test]
    fn reports_missing_marker() {
        let mut file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &vec![0u8; 8]);
        file[0] = 0x00;
        file[1] = 0x00;
        let err = decode_ircam(&file).unwrap_err();
        assert!(err.contains("marker"), "got: {err}");
    }

    #[test]
    fn reports_unknown_encoding() {
        let file = build_sf(true, 0x0009_9999, 44100.0, 2, &vec![0u8; 8]);
        let err = decode_ircam(&file).unwrap_err();
        assert!(err.contains("unknown sample encoding"), "got: {err}");
    }

    #[test]
    fn reports_implausible_channels() {
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 0, &vec![0u8; 8]);
        let err = decode_ircam(&file).unwrap_err();
        assert!(err.contains("channel count"), "got: {err}");
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 9999, &vec![0u8; 8]);
        let err = decode_ircam(&file).unwrap_err();
        assert!(err.contains("channel count"), "got: {err}");
    }

    #[test]
    fn decodes_empty_file() {
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &[]);
        let track = decode_ircam(&file).unwrap();
        assert_eq!(track.samples.len(), 0);
        assert_eq!(track.channels, 2);
    }

    #[test]
    fn streaming_matches_whole_file() {
        let mut data = Vec::new();
        for i in 0..1000i16 {
            data.extend_from_slice(&i.to_be_bytes());
        }
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &data);
        let expected = decode_ircam(&file).unwrap();
        for workers in [1usize, 3, 8, 64] {
            let mut cursor = Cursor::new(&file);
            let got = decode_ircam_streaming(
                &mut cursor,
                file.len() as u64,
                workers,
                &AtomicBool::new(false),
            )
            .unwrap();
            assert_eq!(got.sample_rate, expected.sample_rate);
            assert_eq!(got.channels, expected.channels);
            assert_eq!(got.samples, expected.samples, "workers={workers}");
        }
    }

    #[test]
    fn streaming_reports_cancellation() {
        let mut data = Vec::new();
        for i in 0..1000i16 {
            data.extend_from_slice(&i.to_be_bytes());
        }
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &data);
        let mut cursor = Cursor::new(&file);
        let cancel = AtomicBool::new(true);
        let err = decode_ircam_streaming(&mut cursor, file.len() as u64, 4, &cancel).unwrap_err();
        assert_eq!(err, "Cancelled");
        let mut cursor = Cursor::new(&file);
        let track =
            decode_ircam_streaming(&mut cursor, file.len() as u64, 4, &AtomicBool::new(false))
                .unwrap();
        assert_eq!(track.samples.len(), 1000);
    }

    #[test]
    fn streaming_reports_truncation() {
        let mut data = Vec::new();
        for i in 0..100i16 {
            data.extend_from_slice(&i.to_be_bytes());
        }
        let file = build_sf(true, ENCODING_PCM_16, 44100.0, 2, &data);
        let mut cursor = Cursor::new(&file);
        // Claim a larger file length than the bytes present so the data read
        // hits end-of-stream.
        let err = decode_ircam_streaming(
            &mut cursor,
            (file.len() + 10) as u64,
            4,
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(err.contains("truncated"), "got: {err}");
    }

    #[test]
    fn streaming_decodes_empty_file() {
        let file = build_sf(false, ENCODING_PCM_16, 44100.0, 2, &[]);
        let mut cursor = Cursor::new(&file);
        let track =
            decode_ircam_streaming(&mut cursor, file.len() as u64, 4, &AtomicBool::new(false))
                .unwrap();
        assert_eq!(track.samples.len(), 0);
    }
}
