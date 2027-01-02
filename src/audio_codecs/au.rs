//! Pure-Rust Sun/NeXT AU (`.au` / `.snd`) audio decoder.
//!
//! The container is the NeXT/Sun "Audio File Formats" `.snd` layout: a 24-byte
//! big-endian header (magic, header size, data size, encoding, sample rate,
//! channel count) followed by an optional NUL-terminated annotation block and
//! interleaved sample data. The encoding codes, the big-endian sample order and
//! the `0xFFFF_FFFF` "unknown length" sentinel follow the published AU
//! container specification. G.711 mu-law and A-law expansion follow
//! ITU-T G.711.
//!
//! Decoding preserves the declared channel count and sample rate exactly and
//! normalizes every sample to `[-1.0, 1.0]`, matching the other codecs in this
//! module. Malformed or truncated files are reported as scoped `String` errors
//! rather than panicking or silently guessing.

use super::{i24_to_f32, PcmTrack};

/// The `.snd` magic that opens every Sun/NeXT AU file.
pub const MAGIC: [u8; 4] = *b".snd";

/// Smallest legal AU header: magic, header size, data size, encoding, sample
/// rate and channel count are each four bytes.
pub const HEADER_MIN: usize = 24;

/// The data-size value that declares the sample length unknown; the payload
/// then runs to end of file.
pub const DATA_SIZE_UNKNOWN: u32 = 0xFFFF_FFFF;

/// 8-bit ISDN mu-law (ITU-T G.711).
pub const ENCODING_MULAW: u32 = 1;
/// 8-bit signed linear PCM.
pub const ENCODING_PCM8: u32 = 2;
/// 16-bit signed big-endian linear PCM.
pub const ENCODING_PCM16: u32 = 3;
/// 24-bit signed big-endian linear PCM.
pub const ENCODING_PCM24: u32 = 4;
/// 32-bit signed big-endian linear PCM.
pub const ENCODING_PCM32: u32 = 5;
/// 32-bit big-endian IEEE floating point.
pub const ENCODING_FLOAT32: u32 = 6;
/// 64-bit big-endian IEEE floating point.
pub const ENCODING_FLOAT64: u32 = 7;
/// 8-bit ISDN A-law (ITU-T G.711).
pub const ENCODING_ALAW: u32 = 27;

/// A parsed AU header, ready for decoding or reporting.
#[derive(Debug, Clone, PartialEq)]
pub struct AuHeader {
    /// Value of the header-size field; samples start here.
    pub header_size: usize,
    /// Byte offset where sample data begins (equals `header_size`).
    pub data_offset: usize,
    /// Resolved payload length in bytes, with the unknown-length sentinel
    /// already expanded to the bytes actually available.
    pub data_size: u64,
    /// True when the file declared the unknown-length sentinel.
    pub data_size_unknown: bool,
    /// Raw AU encoding code; see the `ENCODING_*` constants.
    pub encoding: u32,
    /// Declared sample rate in hertz.
    pub sample_rate: u32,
    /// Declared interleaved channel count.
    pub channels: usize,
    /// Bytes per one channel's sample for this encoding.
    pub bytes_per_sample: usize,
    /// The annotation block, lossily converted, NUL-separated records joined
    /// with spaces and trimmed. Empty when the header carries no annotation.
    pub annotation: String,
    /// Recognized `key=value` annotation records (title, artist, album, track,
    /// genre), keys lower-cased.
    pub annotation_meta: Vec<(String, String)>,
}

impl AuHeader {
    /// Number of complete interleaved frames the payload holds.
    pub fn frames(&self) -> usize {
        self.data_size as usize / (self.bytes_per_sample * self.channels)
    }

    /// Duration in seconds implied by the frame count and sample rate.
    pub fn duration_seconds(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate.max(1))
    }
}

/// True when `prefix` opens with the `.snd` magic. Callers pass at least the
/// first four bytes of a file; this is the cheap probe used by the container
/// dispatcher before the whole file is read.
pub fn looks_like_au(prefix: &[u8]) -> bool {
    prefix.len() >= 4 && prefix[..4] == MAGIC
}

fn be_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Bytes one channel occupies for one sample, or `None` when the encoding code
/// is not one this decoder expands.
fn bytes_per_sample(encoding: u32) -> Option<usize> {
    Some(match encoding {
        ENCODING_MULAW | ENCODING_ALAW | ENCODING_PCM8 => 1,
        ENCODING_PCM16 => 2,
        ENCODING_PCM24 => 3,
        ENCODING_PCM32 | ENCODING_FLOAT32 => 4,
        ENCODING_FLOAT64 => 8,
        _ => return None,
    })
}

/// Human-readable name for an encoding code, used in scoped error messages and
/// the import report.
pub fn encoding_name(encoding: u32) -> &'static str {
    match encoding {
        ENCODING_MULAW => "8-bit ISDN mu-law",
        ENCODING_PCM8 => "8-bit signed linear PCM",
        ENCODING_PCM16 => "16-bit signed big-endian linear PCM",
        ENCODING_PCM24 => "24-bit signed big-endian linear PCM",
        ENCODING_PCM32 => "32-bit signed big-endian linear PCM",
        ENCODING_FLOAT32 => "32-bit big-endian IEEE float",
        ENCODING_FLOAT64 => "64-bit big-endian IEEE float",
        ENCODING_ALAW => "8-bit ISDN A-law",
        // ADPCM families the NeXT table reserves but this decoder does not
        // expand; named so the refusal is actionable.
        23 => "G.726 4-bit ADPCM",
        24 => "G.722 64 kbit ADPCM",
        25 => "G.726 3-bit ADPCM",
        26 => "G.726 5-bit ADPCM",
        0x3732_3632 => "G.726 2-bit ADPCM",
        _ => "unknown",
    }
}

/// Split the annotation block into a readable string and the recognized
/// `key=value` records. Records are NUL-terminated or newline-delimited; the
/// first `=` separates a key from its value.
fn parse_annotation(block: &[u8]) -> (String, Vec<(String, String)>) {
    const RECOGNIZED: [&str; 5] = ["title", "artist", "album", "track", "genre"];
    let mut meta: Vec<(String, String)> = Vec::new();
    let mut key: Vec<u8> = Vec::new();
    let mut value: Vec<u8> = Vec::new();
    let mut in_value = false;
    let mut readable: Vec<u8> = Vec::new();
    for &byte in block {
        if byte == 0 || byte == b'\n' {
            if in_value {
                let name = String::from_utf8_lossy(&key).trim().to_ascii_lowercase();
                let text = String::from_utf8_lossy(&value).trim().to_owned();
                if RECOGNIZED.contains(&name.as_str()) && !text.is_empty() {
                    meta.push((name, text));
                }
            }
            key.clear();
            value.clear();
            in_value = false;
            if !readable.is_empty() && !matches!(readable.last(), Some(b' ')) {
                readable.push(b' ');
            }
        } else if byte == b'=' && !in_value {
            in_value = true;
            readable.push(byte);
        } else {
            if in_value {
                value.push(byte);
            } else {
                key.push(byte);
            }
            readable.push(byte);
        }
    }
    let annotation = String::from_utf8_lossy(&readable)
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .to_owned();
    (annotation, meta)
}

/// Parse and validate an AU header from a whole-file buffer. Every rejection is
/// a scoped message naming the field and the offending value.
pub fn parse(bytes: &[u8]) -> Result<AuHeader, String> {
    if bytes.len() < 4 {
        return Err(format!(
            "AU file is too short to hold a header ({} bytes)",
            bytes.len()
        ));
    }
    if bytes[..4] != MAGIC {
        return Err(format!(
            "Not a Sun/NeXT AU file (magic {:02X?}, expected 2E 73 6E 64)",
            &bytes[..4]
        ));
    }
    if bytes.len() < HEADER_MIN {
        return Err(format!(
            "AU header is truncated ({} of {HEADER_MIN} bytes)",
            bytes.len()
        ));
    }
    let header_size = be_u32(bytes, 4) as usize;
    let data_size_raw = be_u32(bytes, 8);
    let encoding = be_u32(bytes, 12);
    let sample_rate = be_u32(bytes, 16);
    let channels_u32 = be_u32(bytes, 20);

    if header_size < HEADER_MIN {
        return Err(format!(
            "AU header size {header_size} is smaller than the {HEADER_MIN}-byte minimum"
        ));
    }
    if header_size > bytes.len() {
        return Err(format!(
            "AU header size {header_size} exceeds the {}-byte file",
            bytes.len()
        ));
    }
    if channels_u32 == 0 {
        return Err("AU file declares 0 channels".into());
    }
    if sample_rate == 0 {
        return Err("AU file declares a 0 Hz sample rate".into());
    }
    let Some(bytes_per_sample) = bytes_per_sample(encoding) else {
        return Err(format!(
            "Unsupported AU encoding {encoding} ({})",
            encoding_name(encoding)
        ));
    };

    let channels = usize::try_from(channels_u32).map_err(|_| "AU channel count overflow")?;
    let data_offset = header_size;
    let available = bytes.len() - data_offset;
    let data_size_unknown = data_size_raw == DATA_SIZE_UNKNOWN;
    let data_size = if data_size_unknown {
        available as u64
    } else {
        let declared = u64::from(data_size_raw);
        if declared > available as u64 {
            return Err(format!(
                "AU data size {declared} exceeds the {available} bytes available (truncated)"
            ));
        }
        declared
    };
    let frame_bytes = bytes_per_sample * channels;
    if data_size == 0 {
        return Err("AU file contains no audio samples".into());
    }
    if data_size % frame_bytes as u64 != 0 {
        return Err(format!(
            "AU data size {data_size} is not a whole number of {frame_bytes}-byte frames (malformed)"
        ));
    }

    let (annotation, annotation_meta) = parse_annotation(&bytes[HEADER_MIN..header_size]);
    Ok(AuHeader {
        header_size,
        data_offset,
        data_size,
        data_size_unknown,
        encoding,
        sample_rate,
        channels,
        bytes_per_sample,
        annotation,
        annotation_meta,
    })
}

/// Expand one ITU-T G.711 mu-law sample to 16-bit linear PCM. The stored byte
/// is complemented on receipt; the sign, 3-bit exponent and 4-bit mantissa then
/// reassemble the companded magnitude per ITU-T G.711 Table 2a/2b.
pub(crate) fn ulaw_to_linear16(u: u8) -> i16 {
    let u = !u;
    let sign = (u & 0x80) != 0;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let sample = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    let sample = sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    if sign {
        (sample as i16).wrapping_neg()
    } else {
        sample as i16
    }
}

/// Expand one ITU-T G.711 A-law sample to 16-bit linear PCM. The stored byte is
/// unscrambled with `0x55`; per ITU-T G.711 Table 1a/1b bit 7 is 1 for positive
/// samples and 0 for negative samples. Segment 0 is linear and the remaining
/// segments are uniform with an exponent-driven shift.
pub(crate) fn alaw_to_linear16(a: u8) -> i16 {
    let u = a ^ 0x55;
    let positive = (u & 0x80) != 0;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let sample = if exponent == 0 {
        (mantissa << 4) + 8
    } else {
        ((mantissa << 4) + 0x108) << (exponent - 1)
    };
    let sample = sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    if positive {
        sample
    } else {
        sample.wrapping_neg()
    }
}

/// Decode one interleaved sample position (one channel) to normalized `f32`.
fn decode_sample(chunk: &[u8], encoding: u32) -> Result<f32, String> {
    Ok(match encoding {
        ENCODING_MULAW => f32::from(ulaw_to_linear16(chunk[0])) / 32768.0,
        ENCODING_ALAW => f32::from(alaw_to_linear16(chunk[0])) / 32768.0,
        ENCODING_PCM8 => f32::from(chunk[0] as i8) / 128.0,
        ENCODING_PCM16 => f32::from(i16::from_be_bytes([chunk[0], chunk[1]])) / 32768.0,
        ENCODING_PCM24 => {
            let raw = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
            let signed = if raw & 0x80_0000 != 0 {
                (raw | 0xFF00_0000) as i32
            } else {
                raw as i32
            };
            i24_to_f32(signed)
        }
        ENCODING_PCM32 => {
            (f64::from(i32::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ]))
                / 2_147_483_648.0) as f32
        }
        ENCODING_FLOAT32 => f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
        ENCODING_FLOAT64 => f64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]) as f32,
        _ => return Err(format!("Unsupported AU encoding {encoding}")),
    })
}

/// Decode a whole AU file into a `PcmTrack`. Sample rate and channel count are
/// carried through untouched; every sample is normalized to `[-1.0, 1.0]`.
pub fn decode(bytes: &[u8]) -> Result<PcmTrack, String> {
    let header = parse(bytes)?;
    let samples = decode_range(bytes, &header, 0, header.data_size as usize)?;
    if samples.iter().any(|v| !v.is_finite()) {
        return Err("AU contains a nonfinite audio sample".into());
    }
    let mut track = PcmTrack::new(header.sample_rate, header.channels, samples);
    if let Some((_, title)) = header
        .annotation_meta
        .iter()
        .find(|(key, _)| key == "title")
    {
        track.name = title.clone();
    }
    Ok(track)
}

/// Decode the half-open byte range `[start, end)` of the AU sample data
/// (offsets relative to the first encoded sample) into normalized `[-1.0, 1.0]`
/// f32 samples. `start` and `end` must fall on frame boundaries so independently
/// decoded chunks concatenate bit-exactly; this lets an importer spread the
/// per-sample decode across several CPU cores without changing the result.
pub fn decode_range(
    bytes: &[u8],
    header: &AuHeader,
    start: usize,
    end: usize,
) -> Result<Vec<f32>, String> {
    let data = &bytes[header.data_offset + start..header.data_offset + end];
    let stride = header.bytes_per_sample;
    let total = data.len() / stride;
    let mut samples = Vec::with_capacity(total);
    for chunk in data.chunks(stride) {
        samples.push(decode_sample(chunk, header.encoding)?);
    }
    Ok(samples)
}

/// Fidelity provenance for a decoded encoding: the significant bit depth the
/// source samples carried and whether they were IEEE floating point. The pair
/// matches the `Soundtrack::source_pcm_bits` / `source_pcm_float` convention
/// the other decoders use, so fidelity survives retiming and re-encoding.
/// G.711 mu-law and A-law expand to 16-bit linear PCM, so they report 16.
pub fn encoding_fidelity(encoding: u32) -> (Option<u16>, bool) {
    let bits = match encoding {
        ENCODING_MULAW | ENCODING_ALAW => 16,
        ENCODING_PCM8 => 8,
        ENCODING_PCM16 => 16,
        ENCODING_PCM24 => 24,
        ENCODING_PCM32 => 32,
        ENCODING_FLOAT32 => 32,
        ENCODING_FLOAT64 => 64,
        _ => return (None, false),
    };
    let float = matches!(encoding, ENCODING_FLOAT32 | ENCODING_FLOAT64);
    (Some(bits), float)
}

/// The pipeline bit depth (16 or 24) whose quantization grid carries this
/// encoding's fidelity without dither: the 24-bit grid holds the full range
/// of the 24-, 32-bit and float encodings, everything else is 16-bit.
pub fn conversion_bit_depth(encoding: u32) -> u16 {
    match encoding {
        ENCODING_PCM24 | ENCODING_PCM32 | ENCODING_FLOAT32 | ENCODING_FLOAT64 => 24,
        _ => 16,
    }
}

/// Exact 64-bit samples for a Float64 AU file, or `None` when the encoding is
/// anything else. Carries the full-precision source through to writers that
/// support 64-bit float, mirroring the WAV `fl64` path.
pub fn decode_f64(bytes: &[u8]) -> Result<Option<Vec<f64>>, String> {
    let header = parse(bytes)?;
    if header.encoding != ENCODING_FLOAT64 {
        return Ok(None);
    }
    let end = header
        .data_offset
        .checked_add(header.data_size as usize)
        .ok_or("AU data offset overflow")?;
    let data = &bytes[header.data_offset..end];
    let stride = header.bytes_per_sample;
    Ok(Some(
        data.chunks_exact(stride)
            .map(|c| {
                f64::from_be_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ])
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal AU file in memory with the given encoding and payload.
    fn au_file(encoding: u32, sample_rate: u32, channels: u32, payload: &[u8], annotation: &[u8]) -> Vec<u8> {
        let header_size = (HEADER_MIN + annotation.len()) as u32;
        let data_size = payload.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&header_size.to_be_bytes());
        out.extend_from_slice(&data_size.to_be_bytes());
        out.extend_from_slice(&encoding.to_be_bytes());
        out.extend_from_slice(&sample_rate.to_be_bytes());
        out.extend_from_slice(&channels.to_be_bytes());
        out.extend_from_slice(annotation);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn magic_probe_accepts_only_snd() {
        assert!(looks_like_au(b".sndXXXX"));
        assert!(!looks_like_au(b"RIFFxxxxWAVE"));
        assert!(!looks_like_au(b".sn"));
        assert!(!looks_like_au(b""));
    }

    #[test]
    fn mu_law_matches_reference_table() {
        // 0xFF is silence, 0x00 the most negative and 0x80 the largest positive.
        assert_eq!(ulaw_to_linear16(0xFF), 0);
        assert_eq!(ulaw_to_linear16(0x00), -32124);
        assert_eq!(ulaw_to_linear16(0x80), 32124);
        // 0x7F is the sign-flipped zero, which also collapses to zero.
        assert_eq!(ulaw_to_linear16(0x7F), 0);
    }

    /// Complete 256-entry ITU-T G.711 Table 1a/1b A-law to 16-bit signed linear
    /// PCM expansion table (indexed by encoded octet 0x00..=0xFF).
    const G711_ALAW_TABLE: [i16; 256] = [
        -5504, -5248, -6016, -5760, -4480, -4224, -4992, -4736,
        -7552, -7296, -8064, -7808, -6528, -6272, -7040, -6784,
        -2752, -2624, -3008, -2880, -2240, -2112, -2496, -2368,
        -3776, -3648, -4032, -3904, -3264, -3136, -3520, -3392,
        -22016, -20992, -24064, -23040, -17920, -16896, -19968, -18944,
        -30208, -29184, -32256, -31232, -26112, -25088, -28160, -27136,
        -11008, -10496, -12032, -11520, -8960, -8448, -9984, -9472,
        -15104, -14592, -16128, -15616, -13056, -12544, -14080, -13568,
        -344, -328, -376, -360, -280, -264, -312, -296,
        -472, -456, -504, -488, -408, -392, -440, -424,
        -88, -72, -120, -104, -24, -8, -56, -40,
        -216, -200, -248, -232, -152, -136, -184, -168,
        -1376, -1312, -1504, -1440, -1120, -1056, -1248, -1184,
        -1888, -1824, -2016, -1952, -1632, -1568, -1760, -1696,
        -688, -656, -752, -720, -560, -528, -624, -592,
        -944, -912, -1008, -976, -816, -784, -880, -848,
        5504, 5248, 6016, 5760, 4480, 4224, 4992, 4736,
        7552, 7296, 8064, 7808, 6528, 6272, 7040, 6784,
        2752, 2624, 3008, 2880, 2240, 2112, 2496, 2368,
        3776, 3648, 4032, 3904, 3264, 3136, 3520, 3392,
        22016, 20992, 24064, 23040, 17920, 16896, 19968, 18944,
        30208, 29184, 32256, 31232, 26112, 25088, 28160, 27136,
        11008, 10496, 12032, 11520, 8960, 8448, 9984, 9472,
        15104, 14592, 16128, 15616, 13056, 12544, 14080, 13568,
        344, 328, 376, 360, 280, 264, 312, 296,
        472, 456, 504, 488, 408, 392, 440, 424,
        88, 72, 120, 104, 24, 8, 56, 40,
        216, 200, 248, 232, 152, 136, 184, 168,
        1376, 1312, 1504, 1440, 1120, 1056, 1248, 1184,
        1888, 1824, 2016, 1952, 1632, 1568, 1760, 1696,
        688, 656, 752, 720, 560, 528, 624, 592,
        944, 912, 1008, 976, 816, 784, 880, 848,
    ];

    #[test]
    fn a_law_matches_reference_table() {
        // Landmark ITU-T G.711 Table 1a/1b values (bit 7 = 1 positive, 0 negative).
        assert_eq!(alaw_to_linear16(0x00), -5504);
        assert_eq!(alaw_to_linear16(0x80), 5504);
        assert_eq!(alaw_to_linear16(0x2A), -32256);
        assert_eq!(alaw_to_linear16(0xAA), 32256);
        assert_eq!(alaw_to_linear16(0x55), -8);
        assert_eq!(alaw_to_linear16(0xD5), 8);
        assert_eq!(alaw_to_linear16(0x7F), -848);
        assert_eq!(alaw_to_linear16(0xFF), 848);

        // Exhaustive check across all 256 A-law codewords.
        for byte in 0u8..=255u8 {
            let got = alaw_to_linear16(byte);
            let want = G711_ALAW_TABLE[usize::from(byte)];
            assert_eq!(got, want, "A-law mismatch at byte 0x{byte:02X}");
            if byte < 0x80 {
                assert!(got < 0, "A-law byte 0x{byte:02X} must decode negative");
            } else {
                assert!(got > 0, "A-law byte 0x{byte:02X} must decode positive");
            }
            assert_eq!(alaw_to_linear16(byte ^ 0x80), -got);
        }

        // Full AU decode of all 256 A-law codewords matches the normalized table.
        let payload: Vec<u8> = (0u8..=255u8).collect();
        let bytes = au_file(ENCODING_ALAW, 8_000, 1, &payload, b"");
        let track = decode(&bytes).unwrap();
        assert_eq!(track.sample_rate, 8_000);
        assert_eq!(track.channels, 1);
        assert_eq!(track.samples.len(), 256);
        for (i, (&got, &want_i16)) in track.samples.iter().zip(G711_ALAW_TABLE.iter()).enumerate() {
            let want = f32::from(want_i16) / 32768.0;
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "decoded AU A-law sample mismatch at byte 0x{i:02X}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn decodes_silent_mu_law_to_zero() {
        // 100 frames of stereo silence at 8 kHz mu-law.
        let payload = vec![0xFF; 100 * 2];
        let bytes = au_file(ENCODING_MULAW, 8_000, 2, &payload, b"");
        let track = decode(&bytes).unwrap();
        assert_eq!(track.sample_rate, 8_000);
        assert_eq!(track.channels, 2);
        assert_eq!(track.samples.len(), 200);
        assert!(track.samples.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn decodes_big_endian_pcm16_preserving_rate_and_channels() {
        // One stereo frame: -32768, 16384.
        let payload = [0x80, 0x00, 0x40, 0x00];
        let bytes = au_file(ENCODING_PCM16, 44_100, 2, &payload, b"");
        let track = decode(&bytes).unwrap();
        assert_eq!(track.sample_rate, 44_100);
        assert_eq!(track.channels, 2);
        assert_eq!(track.samples.len(), 2);
        assert!((track.samples[0] - (-1.0)).abs() < 1e-6);
        assert!((track.samples[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn decodes_pcm24_32_and_floats() {
        // 24-bit: 0x7F FF FF (largest positive) and 0x80 00 00 (most negative).
        let bytes = au_file(
            ENCODING_PCM24,
            48_000,
            1,
            &[0x7F, 0xFF, 0xFF, 0x80, 0x00, 0x00],
            b"",
        );
        let track = decode(&bytes).unwrap();
        assert!(track.samples[0] > 0.999);
        assert!(track.samples[1] < -0.999);

        let bytes = au_file(
            ENCODING_FLOAT32,
            48_000,
            1,
            &[0x3F, 0x80, 0x00, 0x00, 0xBF, 0x00, 0x00, 0x00],
            b"",
        );
        let track = decode(&bytes).unwrap();
        assert!((track.samples[0] - 1.0).abs() < 1e-6);
        assert!((track.samples[1] + 0.5).abs() < 1e-6);

        let bytes = au_file(
            ENCODING_FLOAT64,
            48_000,
            1,
            &[0x3F, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
            b"",
        );
        let track = decode(&bytes).unwrap();
        assert!((track.samples[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn annotation_title_becomes_track_name() {
        let bytes = au_file(
            ENCODING_PCM16,
            44_100,
            1,
            &[0x00, 0x00],
            b"title=Hello\x00artist=World\x00",
        );
        let track = decode(&bytes).unwrap();
        assert_eq!(track.name, "Hello");
        let header = parse(&bytes).unwrap();
        assert!(header.annotation_meta.contains(&(
            "artist".to_owned(),
            "World".to_owned()
        )));
    }

    #[test]
    fn unknown_length_sentinel_uses_file_tail() {
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 1, &[0x00, 0x00, 0x00, 0x00], b"");
        // Rewrite the data-size field to the unknown sentinel.
        bytes[8..12].copy_from_slice(&DATA_SIZE_UNKNOWN.to_be_bytes());
        let header = parse(&bytes).unwrap();
        assert!(header.data_size_unknown);
        assert_eq!(header.data_size, 4);
        assert_eq!(header.frames(), 2);
    }

    #[test]
    fn scoped_errors_for_malformed_headers() {
        // Wrong magic.
        let err = parse(b"RIFF\x00\x00\x00\x00").unwrap_err();
        assert!(err.contains("Not a Sun/NeXT AU file"), "{err}");

        // Truncated header.
        let err = parse(b".snd\x18\x00").unwrap_err();
        assert!(err.contains("truncated"), "{err}");

        // Header size smaller than the minimum.
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 1, &[0x00, 0x00], b"");
        bytes[4..8].copy_from_slice(&8u32.to_be_bytes());
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("smaller than the 24-byte minimum"), "{err}");

        // Zero channels.
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 0, &[0x00, 0x00], b"");
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("0 channels"), "{err}");

        // Zero sample rate.
        let mut bytes = au_file(ENCODING_PCM16, 0, 1, &[0x00, 0x00], b"");
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("0 Hz"), "{err}");

        // Unsupported (ADPCM) encoding is named.
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 1, &[0x00, 0x00], b"");
        bytes[12..16].copy_from_slice(&23u32.to_be_bytes());
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("G.726 4-bit ADPCM"), "{err}");

        // Declared data size larger than the file.
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 1, &[0x00, 0x00], b"");
        bytes[8..12].copy_from_slice(&99u32.to_be_bytes());
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("truncated"), "{err}");

        // Data size that is not a whole number of frames.
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 2, &[0x00, 0x00, 0x00], b"");
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("whole number of 4-byte frames"), "{err}");

        // Empty payload.
        let mut bytes = au_file(ENCODING_PCM16, 44_100, 1, &[], b"");
        let err = parse(&bytes).unwrap_err();
        assert!(err.contains("no audio samples"), "{err}");
    }

    #[test]
    fn fidelity_reports_bit_depth_and_float_flag() {
        assert_eq!(encoding_fidelity(ENCODING_MULAW), (Some(16), false));
        assert_eq!(encoding_fidelity(ENCODING_ALAW), (Some(16), false));
        assert_eq!(encoding_fidelity(ENCODING_PCM8), (Some(8), false));
        assert_eq!(encoding_fidelity(ENCODING_PCM16), (Some(16), false));
        assert_eq!(encoding_fidelity(ENCODING_PCM24), (Some(24), false));
        assert_eq!(encoding_fidelity(ENCODING_PCM32), (Some(32), false));
        assert_eq!(encoding_fidelity(ENCODING_FLOAT32), (Some(32), true));
        assert_eq!(encoding_fidelity(ENCODING_FLOAT64), (Some(64), true));
        // An unexpanded ADPCM code reports no fidelity.
        assert_eq!(encoding_fidelity(23), (None, false));
    }

    #[test]
    fn decode_f64_preserves_exact_64_bit_samples() {
        // One stereo frame at full-scale positive and half-scale negative.
        let mut payload = Vec::new();
        payload.extend_from_slice(&1.0f64.to_be_bytes());
        payload.extend_from_slice(&(-0.5f64).to_be_bytes());
        let bytes = au_file(ENCODING_FLOAT64, 48_000, 2, &payload, b"");
        let exact = decode_f64(&bytes).unwrap();
        let exact = exact.expect("float64 carries exact samples");
        assert_eq!(exact, vec![1.0, -0.5]);
        // The narrowed f32 decode agrees to within f32 rounding.
        let track = decode(&bytes).unwrap();
        assert!((track.samples[0] - 1.0).abs() < 1e-6);
        assert!((track.samples[1] + 0.5).abs() < 1e-6);
        // Non-float encodings report no exact f64 samples.
        let pcm = au_file(ENCODING_PCM16, 44_100, 1, &[0x00, 0x00], b"");
        assert!(decode_f64(&pcm).unwrap().is_none());
    }

    #[test]
    fn chunked_decode_matches_whole_decode_bit_exactly() {
        // Stereo mu-law: every sample distinct so a chunk-boundary slip shows.
        let mut payload = Vec::new();
        for i in 0..64u8 {
            payload.push(0xD5 ^ i);
            payload.push(0x55 ^ i);
        }
        let bytes = au_file(ENCODING_MULAW, 8_000, 2, &payload, b"");
        let header = parse(&bytes).unwrap();
        let whole = decode(&bytes).unwrap();

        // Split the payload into frame-aligned chunks and concatenate.
        let frame_bytes = header.bytes_per_sample * header.channels;
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < header.data_size as usize {
            let end = (start + frame_bytes).min(header.data_size as usize);
            chunks.push(decode_range(&bytes, &header, start, end).unwrap());
            start = end;
        }
        let joined: Vec<f32> = chunks.concat();
        assert_eq!(joined.len(), whole.samples.len());
        for (a, b) in joined.iter().zip(&whole.samples) {
            assert_eq!(a.to_bits(), b.to_bits(), "chunked decode drifted");
        }

        // A single full-range chunk equals the whole decode too.
        let one = decode_range(&bytes, &header, 0, header.data_size as usize).unwrap();
        assert_eq!(
            one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            whole.samples.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}