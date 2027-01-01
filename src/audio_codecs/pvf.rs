//! Pure-Rust Portable Voice Format (PVF) decoder.
//!
//! The format has no published standard; the contract below is the one
//! conventional PVF readers implement.
//!
//! A PVF file is a five-byte version marker — `PVF1\n` for binary samples or
//! `PVF2\n` for ASCII samples — followed by one ASCII header line holding the
//! channel count, the sample rate and the sample size in bits, separated by
//! whitespace and terminated by a newline, followed by the interleaved sample
//! data. Binary samples are big-endian signed 8-, 16- or 32-bit integers;
//! ASCII samples are decimal integers, clamped to the declared width for the
//! 8- and 16-bit forms and saturated into the signed 32-bit range for the
//! 32-bit form.
//!
//! The header grammar is the one conventional PVF readers use: the three
//! header integers are read from the start of the line and any trailing text
//! after them is ignored. This decoder keeps that tolerance and preserves the
//! trailing text as the file's comment. Those readers scan the header line
//! into a 256-byte buffer; this decoder accepts a header line of up to 1024
//! bytes, so it reads strictly more header text than they do.
//!
//! Sample fidelity: binary and ASCII samples decode to their exact signed
//! integer values, normalized against their own full scale — 8-bit samples
//! divide by 128, 16-bit samples by 32768 and 32-bit samples by 2^31 — which
//! reproduces the amplitude behaviour of the conventional converters for
//! same-width and narrower output widths and keeps every sample inside
//! [-1.0, 1.0).

use super::PcmTrack;

/// The longest header line this decoder accepts. Conventional PVF readers
/// scan the header line into a 256-byte buffer, so this bound accepts
/// strictly more header text than they do; a kilobyte is generous for three
/// integers plus a comment and bounds the scan on malformed files.
const MAX_HEADER_LINE: usize = 1024;

/// The parsed PVF text header: the version marker, the channel count, the
/// sample rate, the sample size in bits, and any comment text trailing the
/// three header integers on the header line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvfHeader {
    /// `1` for a `PVF1` binary file, `2` for a `PVF2` ASCII file.
    pub version: u8,
    /// Interleaved channel count; conventional readers accept 1 through 32.
    pub channels: usize,
    /// Samples per second; conventional readers accept 0 through 50000.
    pub sample_rate: u32,
    /// Sample size in bits: 8, 16 or 32.
    pub bits: u16,
    /// Trailing text on the header line after the three integers, when the
    /// file carries a comment there. Conventional readers tolerate and
    /// ignore it; this decoder preserves it for diagnostics.
    pub comments: Option<String>,
    /// Byte offset of the first sample data byte, right after the header
    /// line's newline.
    data_offset: usize,
}

/// True when `prefix` starts with a PVF version marker (`PVF1` or `PVF2`).
pub fn looks_like_pvf(prefix: &[u8]) -> bool {
    prefix.len() >= 5 && (prefix.starts_with(b"PVF1\n") || prefix.starts_with(b"PVF2\n"))
}

/// Parse the PVF text header. Failures carry this decoder's own scoped
/// messages naming the offending condition (`PVF file: bad header line`,
/// `bad channel count`, `bad sample rate`, `bad sample size`) plus scoped
/// truncation messages.
pub fn parse_pvf_header(bytes: &[u8]) -> Result<PvfHeader, String> {
    if bytes.len() < 5 {
        return Err("PVF file is too short to hold a header".into());
    }
    let version = match &bytes[..4] {
        b"PVF1" => 1_u8,
        b"PVF2" => 2,
        _ => return Err("File is not a PVF file: expected a PVF1 or PVF2 marker".into()),
    };
    if bytes[4] != b'\n' {
        return Err("PVF file: malformed version marker".into());
    }
    // The header line ends at its newline; a file that ends before it is
    // truncated.
    let mut end = 5;
    while end < bytes.len() && bytes[end] != b'\n' {
        end += 1;
        if end - 5 > MAX_HEADER_LINE {
            return Err("PVF file: bad header line".into());
        }
    }
    if end >= bytes.len() {
        return Err("PVF file: truncated header line".into());
    }
    let line = &bytes[5..end];

    // Three-integer header semantics: skip whitespace, accept an optional
    // sign, accumulate digits with saturation, and ignore any text trailing
    // the third integer (the file's comment).
    let mut pos = 0usize;
    let mut values = [0_i64; 3];
    for slot in values.iter_mut() {
        while pos < line.len() && matches!(line[pos], b' ' | b'\t' | b'\r' | 0x0B | 0x0C) {
            pos += 1;
        }
        let mut negative = false;
        if pos < line.len() && (line[pos] == b'-' || line[pos] == b'+') {
            negative = line[pos] == b'-';
            pos += 1;
        }
        let digits_start = pos;
        let mut acc = 0_i64;
        while pos < line.len() && line[pos].is_ascii_digit() {
            acc = acc
                .saturating_mul(10)
                .saturating_add(i64::from(line[pos] - b'0'));
            pos += 1;
        }
        if pos == digits_start {
            return Err("PVF file: bad header line".into());
        }
        *slot = if negative { acc.saturating_neg() } else { acc };
    }
    let comments = {
        let mut rest = pos;
        while rest < line.len() && matches!(line[rest], b' ' | b'\t' | b'\r' | 0x0B | 0x0C) {
            rest += 1;
        }
        if rest < line.len() {
            Some(String::from_utf8_lossy(&line[rest..]).trim_end().to_owned())
        } else {
            None
        }
    };

    let [channels, sample_rate, bits] = values;
    if !(1..=32).contains(&channels) {
        return Err(format!("PVF file: bad channel count {channels}"));
    }
    if !(0..=50000).contains(&sample_rate) {
        return Err(format!("PVF file: bad sample rate {sample_rate}"));
    }
    if !matches!(bits, 8 | 16 | 32) {
        return Err(format!("PVF file: bad sample size {bits}"));
    }
    Ok(PvfHeader {
        version,
        channels: channels as usize,
        sample_rate: sample_rate as u32,
        bits: bits as u16,
        comments,
        data_offset: end + 1,
    })
}

/// Decoded PVF samples at their native integer width, sign-extended to
/// `i32`: 8-bit files yield values in [-128, 127], 16-bit files in
/// [-32768, 32767] and 32-bit files in the full signed range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvfPcm {
    pub sample_rate: u32,
    pub channels: usize,
    pub bits: u16,
    pub samples: Vec<i32>,
}

/// Decode a whole PVF file into native-width integer samples.
pub fn decode_pvf_pcm(bytes: &[u8]) -> Result<PvfPcm, String> {
    let header = parse_pvf_header(bytes)?;
    let samples = scan_samples(bytes, &header)?;
    Ok(PvfPcm {
        sample_rate: header.sample_rate,
        channels: header.channels,
        bits: header.bits,
        samples,
    })
}

/// Decode a whole PVF file into a normalized `PcmTrack`.
pub fn decode_pvf(bytes: &[u8]) -> Result<PcmTrack, String> {
    let pcm = decode_pvf_pcm(bytes)?;
    let samples = pcm
        .samples
        .iter()
        .map(|&value| normalize_sample(value, pcm.bits))
        .collect();
    Ok(PcmTrack::new(pcm.sample_rate, pcm.channels, samples))
}

/// One streaming pass over the sample section, producing the exact signed
/// integer sample values the file stores.
fn scan_samples(bytes: &[u8], header: &PvfHeader) -> Result<Vec<i32>, String> {
    let data = &bytes[header.data_offset.min(bytes.len())..];
    if header.version == 1 {
        let width = usize::from(header.bits) / 8;
        let frame = header.channels.saturating_mul(width);
        if frame == 0 {
            return Ok(Vec::new());
        }
        if !data.is_empty() && data.len() % frame != 0 {
            return Err(format!(
                "PVF file: truncated sample data ({} trailing byte(s))",
                data.len() % frame
            ));
        }
        let mut samples = Vec::with_capacity(data.len() / width);
        let mut i = 0usize;
        while i + width <= data.len() {
            let value = match width {
                1 => i32::from(data[i] as i8),
                2 => i16::from_be_bytes([data[i], data[i + 1]]) as i32,
                _ => i32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]),
            };
            samples.push(value);
            i += width;
        }
        return Ok(samples);
    }
    // PVF2: whitespace-separated decimal integers. Conventional ASCII
    // readers clamp 8- and 16-bit values to the declared width and read
    // 32-bit values into a signed machine integer; this decoder clamps the
    // 8- and 16-bit values the same way and saturates 32-bit values into the
    // `i32` range.
    let mut samples = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        while i < data.len() && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C) {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let token_start = i;
        let mut negative = false;
        if data[i] == b'-' || data[i] == b'+' {
            negative = data[i] == b'-';
            i += 1;
        }
        let digits_start = i;
        let mut acc = 0_i64;
        while i < data.len() && data[i].is_ascii_digit() {
            acc = acc
                .saturating_mul(10)
                .saturating_add(i64::from(data[i] - b'0'));
            i += 1;
        }
        if i == digits_start {
            return Err(format!(
                "PVF ASCII sample data: malformed sample at byte offset {}",
                header.data_offset + token_start
            ));
        }
        let value = if negative { acc.saturating_neg() } else { acc };
        let value = match header.bits {
            8 => value.clamp(-128, 127) as i32,
            16 => value.clamp(-32768, 32767) as i32,
            _ => value.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        };
        samples.push(value);
    }
    Ok(samples)
}

/// Normalize a native-width integer sample against its own full scale.
fn normalize_sample(value: i32, bits: u16) -> f32 {
    match bits {
        8 => f32::from(value as i8) * (1.0 / 128.0),
        16 => f32::from(value as i16) * (1.0 / 32768.0),
        _ => (f64::from(value) / 2147483648.0) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary_header(version: u8, channels: u8, rate: u32, bits: u16) -> Vec<u8> {
        let mut out = format!("PVF{version}\n{channels} {rate} {bits}\n").into_bytes();
        out
    }

    #[test]
    fn detects_pvf_version_markers() {
        assert!(looks_like_pvf(b"PVF1\n1 8000 8"));
        assert!(looks_like_pvf(b"PVF2\n2 44100 16 rest"));
        assert!(!looks_like_pvf(b"PVF3\n1 8000 16"));
        assert!(!looks_like_pvf(b"PVF1x1 8000 16"));
        assert!(!looks_like_pvf(b"PVF"));
        assert!(!looks_like_pvf(b""));
    }

    #[test]
    fn parses_reference_header_layout() {
        let bytes = binary_header(1, 1, 8000, 16);
        let header = parse_pvf_header(&bytes).unwrap();
        assert_eq!(header.version, 1);
        assert_eq!(header.channels, 1);
        assert_eq!(header.sample_rate, 8000);
        assert_eq!(header.bits, 16);
        assert_eq!(header.comments, None);
        assert_eq!(header.data_offset, bytes.len());
    }

    #[test]
    fn preserves_trailing_comment_text() {
        let mut bytes = binary_header(1, 2, 44100, 16);
        // Conventional readers parse three integers and ignore the rest of
        // the line; keep that text as the comment.
        bytes.splice(
            bytes.len() - 1..bytes.len(),
            "  voicemail from the exchange\n".bytes(),
        );
        let header = parse_pvf_header(&bytes).unwrap();
        assert_eq!(header.channels, 2);
        assert_eq!(
            header.comments.as_deref(),
            Some("voicemail from the exchange")
        );
    }

    #[test]
    fn rejects_malformed_headers_with_scoped_errors() {
        assert!(parse_pvf_header(b"RIFF....WAVE").is_err());
        assert!(parse_pvf_header(b"PVF").is_err());
        assert!(parse_pvf_header(b"PVF1").is_err());
        assert_eq!(
            parse_pvf_header(b"PVF1\n1 8000\n").unwrap_err(),
            "PVF file: bad header line"
        );
        assert_eq!(
            parse_pvf_header(b"PVF1\n0 8000 16\n").unwrap_err(),
            "PVF file: bad channel count 0"
        );
        assert_eq!(
            parse_pvf_header(b"PVF1\n33 8000 16\n").unwrap_err(),
            "PVF file: bad channel count 33"
        );
        assert_eq!(
            parse_pvf_header(b"PVF1\n1 50001 16\n").unwrap_err(),
            "PVF file: bad sample rate 50001"
        );
        assert_eq!(
            parse_pvf_header(b"PVF1\n1 8000 12\n").unwrap_err(),
            "PVF file: bad sample size 12"
        );
        assert_eq!(
            parse_pvf_header(b"PVF1\n1 8000 16").unwrap_err(),
            "PVF file: truncated header line"
        );
        // A header line that never terminates stays a bad header line even
        // when its three integers parse; the scan is bounded.
        assert!(
            parse_pvf_header(&format!("PVF1\n1 8000 16{}", "x".repeat(2048)).into_bytes()).is_err()
        );
        // Text after the header line's newline is sample data, not header.
        assert!(
            parse_pvf_header(&format!("PVF1\n1 8000 16\n{}", "x".repeat(2048)).into_bytes())
                .is_ok()
        );
    }

    #[test]
    fn decodes_binary_8_16_32_bit_samples_exactly() {
        // 8-bit: -128, -1, 0, 127
        let mut bytes = binary_header(1, 1, 8000, 8);
        bytes.extend_from_slice(&[0x80, 0xFF, 0x00, 0x7F]);
        let pcm = decode_pvf_pcm(&bytes).unwrap();
        assert_eq!(pcm.samples, vec![-128, -1, 0, 127]);
        let track = decode_pvf(&bytes).unwrap();
        assert_eq!(track.sample_rate, 8000);
        assert_eq!(track.channels, 1);
        assert_eq!(track.samples, vec![-1.0, -1.0 / 128.0, 0.0, 127.0 / 128.0]);

        // 16-bit big-endian: -32768, -2, 2, 32767
        let mut bytes = binary_header(1, 1, 44100, 16);
        bytes.extend_from_slice(&[0x80, 0x00, 0xFF, 0xFE, 0x00, 0x02, 0x7F, 0xFF]);
        let track = decode_pvf(&bytes).unwrap();
        assert_eq!(track.sample_rate, 44100);
        assert_eq!(track.samples[0], -1.0);
        assert_eq!(track.samples[3], 32767.0 / 32768.0);

        // 32-bit big-endian: i32::MIN, -1, 1, i32::MAX
        let mut bytes = binary_header(1, 1, 48000, 32);
        bytes.extend_from_slice(&[0x80, 0x00, 0x00, 0x00]);
        bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        bytes.extend_from_slice(&[0x7F, 0xFF, 0xFF, 0xFF]);
        let track = decode_pvf(&bytes).unwrap();
        assert_eq!(track.samples[0], -1.0);
        assert_eq!(track.samples[3], (i32::MAX as f64 / 2147483648.0) as f32);
    }

    #[test]
    fn decodes_interleaved_stereo_frames() {
        let mut bytes = binary_header(1, 2, 8000, 16);
        // Two frames: (L=-32768, R=32767), (L=0, R=16384)
        bytes.extend_from_slice(&[0x80, 0x00, 0x7F, 0xFF, 0x00, 0x00, 0x40, 0x00]);
        let pcm = decode_pvf_pcm(&bytes).unwrap();
        assert_eq!(pcm.channels, 2);
        assert_eq!(pcm.samples, vec![-32768, 32767, 0, 16384]);
        let track = decode_pvf(&bytes).unwrap();
        assert_eq!(track.samples.len(), 4);
    }

    #[test]
    fn decodes_ascii_samples_with_reference_clamping() {
        // PVF2 8-bit: in-range values plus out-of-range clamping to the
        // declared width (-200 -> -128, 300 -> 127).
        let mut bytes = b"PVF2\n1 8000 8\n".to_vec();
        bytes.extend_from_slice(b"-128\n-1\n0\n127\n-200\n300\n");
        let pcm = decode_pvf_pcm(&bytes).unwrap();
        assert_eq!(pcm.samples, vec![-128, -1, 0, 127, -128, 127]);

        // PVF2 16-bit with whitespace-separated tokens on one line.
        let bytes = b"PVF2\n1 44100 16\n-32768 0 32767 40000\n".to_vec();
        let pcm = decode_pvf_pcm(&bytes).unwrap();
        assert_eq!(pcm.samples, vec![-32768, 0, 32767, 32767]);

        // PVF2 32-bit saturates into the i32 range.
        let bytes = b"PVF2\n1 48000 32\n-2147483648 2147483647 99999999999999\n".to_vec();
        let pcm = decode_pvf_pcm(&bytes).unwrap();
        assert_eq!(pcm.samples, vec![i32::MIN, i32::MAX, i32::MAX]);
    }

    #[test]
    fn reports_truncated_and_malformed_data() {
        // Binary: one trailing byte after complete 16-bit samples.
        let mut bytes = binary_header(1, 1, 8000, 16);
        bytes.extend_from_slice(&[0x00, 0x01, 0x02]);
        let err = decode_pvf(&bytes).unwrap_err();
        assert!(err.starts_with("PVF file: truncated sample data"), "{err}");

        // ASCII: a sign with no digits.
        let bytes = b"PVF2\n1 8000 16\n12 34 x\n".to_vec();
        let err = decode_pvf(&bytes).unwrap_err();
        assert!(
            err.starts_with("PVF ASCII sample data: malformed sample"),
            "{err}"
        );

        // Empty data section is a valid (silent) file.
        let bytes = binary_header(1, 1, 8000, 16);
        let track = decode_pvf(&bytes).unwrap();
        assert_eq!(track.samples.len(), 0);
    }
}
