//! Sequential PCM input, independent fixed-size codec jobs, ordered output.
//! The dither stream and the FLAC stream checksum follow sample order even
//! when the resource setting changes how many blocks run together.

use super::*;
use std::io::{Read, Seek, SeekFrom};

/// Microsoft `WAVEFORMATEX` format tag for integer PCM (`mmreg.h`).
const WAVE_FORMAT_PCM: u16 = 0x0001;
/// Microsoft `WAVEFORMATEX` format tag for IEEE 754 floating-point PCM (`mmreg.h`).
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
/// Microsoft `WAVEFORMATEXTENSIBLE` format tag (`mmreg.h`), defining PCM
/// formats exceeding 16 bits per sample or 2 channels.
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// Minimum `WAVEFORMATEXTENSIBLE` `fmt ` chunk payload size in bytes:
/// 18-byte `WAVEFORMATEX` header + 22-byte extension (`mmreg.h`).
const WAVEFORMATEXTENSIBLE_MIN_BYTES: usize = 40;
/// Minimum `cbSize` extension byte count for `WAVEFORMATEXTENSIBLE` (`mmreg.h`).
const WAVEFORMATEXTENSIBLE_MIN_CB_SIZE: u16 = 22;
/// `KSDATAFORMAT_SUBTYPE_PCM` (`{00000001-0000-0010-8000-00aa00389b71}`, `ksmedia.h`).
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` (`{00000003-0000-0010-8000-00aa00389b71}`, `ksmedia.h`).
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// Reserved speaker bits (`0x7FFC_0000`) in `WAVEFORMATEXTENSIBLE::dwChannelMask`
/// (`ksmedia.h`). Bits `0..=17` (`0x0003_FFFF`) are the 18 standard speaker
/// positions and bit 31 (`0x8000_0000`) is `SPEAKER_ALL`.
const SPEAKER_RESERVED_MASK: u32 = 0x7FFC_0000;
const SPEAKER_ALL: u32 = 0x8000_0000;

pub(super) struct Wave {
    file: File,
    pub rate: u32,
    pub channels: u16,
    /// Internal integer PCM bit depth (`8`, `16`, or `24`, bounded to 24-bit
    /// matching RFC 9639 frame header sample-size codes `0x04`/`0x06` and IEEE
    /// 754-2019 binary32 24-bit significand precision).
    pub bits: u16,
    /// Container `wBitsPerSample` from the `fmt ` chunk (`8`, `16`, `24`, or `32`).
    pub container_bits: u16,
    /// Effective `wValidBitsPerSample` from `WAVEFORMATEXTENSIBLE` (or `container_bits`).
    pub valid_bits: u16,
    /// `WAVEFORMATEXTENSIBLE::dwChannelMask` speaker bitmask (`0` when unspecified).
    pub channel_mask: u32,
    pub is_float: bool,
    stride: usize,
    pub samples: usize,
    random: u64,
}

impl Wave {
    pub fn open(path: &Path) -> R<Self> {
        let mut file = File::open(path).map_err(|e| format!("Open WAV: {e}"))?;
        let mut header = [0u8; 12];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        if !is_wav_header(&header) {
            return Err("Invalid RIFF WAVE header".into());
        }
        let mut format = None;
        loop {
            let mut chunk = [0u8; 8];
            file.read_exact(&mut chunk)
                .map_err(|_| "WAV file has no data chunk")?;
            let len = u32::from_le_bytes(chunk[4..].try_into().unwrap());
            let start = file.stream_position().map_err(|e| e.to_string())?;
            match &chunk[..4] {
                b"fmt " if len >= 16 => {
                    let mut fmt = [0u8; WAVEFORMATEXTENSIBLE_MIN_BYTES];
                    let n = (len as usize).min(fmt.len());
                    file.read_exact(&mut fmt[..n]).map_err(|e| e.to_string())?;
                    let word = |at| u16::from_le_bytes([fmt[at], fmt[at + 1]]);
                    let raw_tag = word(0);
                    let channels = word(2);
                    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                    let container_bits = word(14);
                    let (tag, valid_bits, channel_mask) = if raw_tag == WAVE_FORMAT_EXTENSIBLE {
                        // Microsoft WAVEFORMATEXTENSIBLE: requires 40-byte fmt
                        // chunk (18-byte WAVEFORMATEX + 22-byte extension),
                        // cbSize >= 22 within the chunk, valid bits in
                        // 1..=wBitsPerSample (0 means full container), valid
                        // dwChannelMask, and full 16-byte SubFormat GUID.
                        if (len as usize) < WAVEFORMATEXTENSIBLE_MIN_BYTES {
                            return Err(format!(
                                "Truncated WAVEFORMATEXTENSIBLE fmt chunk ({len} bytes; minimum {WAVEFORMATEXTENSIBLE_MIN_BYTES})"
                            ));
                        }
                        let cb_size = word(16);
                        if cb_size < WAVEFORMATEXTENSIBLE_MIN_CB_SIZE
                            || 18usize + usize::from(cb_size) > len as usize
                        {
                            return Err(format!(
                                "Invalid WAVEFORMATEXTENSIBLE cbSize {cb_size} for {len}-byte fmt chunk"
                            ));
                        }
                        let valid_raw = word(18);
                        let valid = if valid_raw == 0 {
                            container_bits
                        } else {
                            valid_raw
                        };
                        if valid == 0 || valid > container_bits {
                            return Err(format!(
                                "Invalid WAVEFORMATEXTENSIBLE wValidBitsPerSample {valid_raw} for {container_bits}-bit container"
                            ));
                        }
                        let mask = u32::from_le_bytes(fmt[20..24].try_into().unwrap());
                        if (mask & SPEAKER_RESERVED_MASK) != 0 {
                            return Err(format!(
                                "Invalid WAVEFORMATEXTENSIBLE dwChannelMask 0x{mask:08X} sets reserved speaker bits"
                            ));
                        }
                        if mask != 0
                            && mask != SPEAKER_ALL
                            && mask.count_ones() > u32::from(channels)
                        {
                            return Err(format!(
                                "Invalid WAVEFORMATEXTENSIBLE dwChannelMask 0x{mask:08X} defines more speakers than {channels} channel(s)"
                            ));
                        }
                        let subformat = &fmt[24..40];
                        let sub_tag = if subformat == KSDATAFORMAT_SUBTYPE_PCM {
                            WAVE_FORMAT_PCM
                        } else if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                            WAVE_FORMAT_IEEE_FLOAT
                        } else {
                            return Err("Unsupported WAVEFORMATEXTENSIBLE SubFormat GUID".into());
                        };
                        (sub_tag, valid, mask)
                    } else {
                        (raw_tag, container_bits, 0u32)
                    };
                    // Microsoft WAVEFORMATEX defines 8- and 16-bit WAVE_FORMAT_PCM
                    // (1) and 32-bit WAVE_FORMAT_IEEE_FLOAT (3); Microsoft
                    // WAVEFORMATEXTENSIBLE (0xFFFE) extends PCM and IEEE float
                    // to 24- and 32-bit containers and multichannel masks, and
                    // legacy 24/32-bit tag-1 PCM WAV files are accepted too.
                    if !matches!(
                        (tag, container_bits),
                        (WAVE_FORMAT_PCM, 8 | 16 | 24 | 32) | (WAVE_FORMAT_IEEE_FLOAT, 32)
                    ) {
                        return Err(format!(
                            "Unsupported WAV format tag {tag} ({container_bits}-bit)"
                        ));
                    }
                    if tag == WAVE_FORMAT_IEEE_FLOAT && valid_bits != 32 {
                        return Err(format!(
                            "Invalid WAVEFORMATEXTENSIBLE IEEE float valid bit depth {valid_bits}"
                        ));
                    }
                    format = Some((
                        rate,
                        channels,
                        container_bits,
                        valid_bits,
                        channel_mask,
                        tag == WAVE_FORMAT_IEEE_FLOAT,
                    ));
                }
                b"data" => {
                    let (rate, channels, depth, valid_bits, channel_mask, is_float) =
                        format.ok_or("WAV file has incomplete fmt chunk")?;
                    let stride = usize::from(depth / 8);
                    if rate == 0
                        || channels == 0
                        || len as usize % (stride * channels as usize) != 0
                    {
                        return Err("Incomplete WAV format or sample frame".into());
                    }
                    if start + u64::from(len) > file.metadata().map_err(|e| e.to_string())?.len() {
                        return Err("Truncated WAV sample data".into());
                    }
                    return Ok(Self {
                        file,
                        rate,
                        channels,
                        // Internal PCM pipeline encodes 16- or 24-bit signed PCM
                        // (RFC 9639 frame sample-size codes 0x04 and 0x06;
                        // IEEE 754-2019 binary32 has 24-bit significand precision).
                        bits: if depth == 32 { 24 } else { depth },
                        container_bits: depth,
                        valid_bits,
                        channel_mask,
                        is_float,
                        stride,
                        samples: len as usize / stride,
                        random: 0x5EED_CAFE,
                    });
                }
                _ => {}
            }
            file.seek(SeekFrom::Start(start + u64::from(len) + u64::from(len & 1)))
                .map_err(|e| e.to_string())?;
        }
    }

    pub fn read(&mut self, count: usize, bits: u16) -> R<Vec<i32>> {
        let schedule = ConversionSchedule::current();
        let chunk = schedule.as_ref().map_or(64 << 10, |s| s.io_bytes);
        let mut raw = Vec::new();
        let size = count
            .checked_mul(self.stride)
            .ok_or("WAV input size overflow")?;
        raw.try_reserve_exact(size)
            .map_err(|e| format!("WAV input: {e}"))?;
        raw.resize(size, 0);
        for part in raw.chunks_mut(chunk) {
            self.file.read_exact(part).map_err(|e| e.to_string())?;
            if let Some(s) = &schedule {
                s.record_transfer(part.len());
            }
        }
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(count)
            .map_err(|e| format!("WAV samples: {e}"))?;
        // Per Microsoft WAVEFORMATEXTENSIBLE, wValidBitsPerSample < wBitsPerSample
        // stores valid bits MSB-aligned (left-justified) in the container word;
        // clear any undefined padding LSBs outside the valid bit width.
        let pad_8 = 8u16.saturating_sub(self.valid_bits);
        let pad_16 = 16u16.saturating_sub(self.valid_bits);
        let pad_24 = 24u16.saturating_sub(self.valid_bits);
        for sample in raw.chunks_exact(self.stride) {
            let v = match sample {
                // Microsoft WAVEFORMATEX: 8-bit PCM samples are unsigned [0, 255] with silence at 128.
                [a] => {
                    let masked = if pad_8 > 0 {
                        (*a >> pad_8) << pad_8
                    } else {
                        *a
                    };
                    i32::from(masked) - 128
                }
                [a, b] => {
                    let s = i32::from(i16::from_le_bytes([*a, *b]));
                    if pad_16 > 0 {
                        (s >> pad_16) << pad_16
                    } else {
                        s
                    }
                }
                [a, b, c] => {
                    let s = i32::from_le_bytes([0, *a, *b, *c]) >> 8;
                    if pad_24 > 0 {
                        (s >> pad_24) << pad_24
                    } else {
                        s
                    }
                }
                [a, b, c, d] if self.is_float => {
                    // Signed 24-bit two's-complement range [-2^23, 2^23 - 1]
                    // matching IEEE 754-2019 binary32 24-bit significand precision.
                    (f64::from(f32::from_le_bytes([*a, *b, *c, *d])) * 8_388_608.0)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32
                }
                [a, b, c, d] => {
                    let s = i32::from_le_bytes([*a, *b, *c, *d]) >> 8;
                    if pad_24 > 0 {
                        (s >> pad_24) << pad_24
                    } else {
                        s
                    }
                }
                _ => 0,
            };
            pcm.push(match (self.bits, bits) {
                (8, 16) => v << 8,
                (8, 24) => v << 16,
                (16, 24) => v << 8,
                (24, 16) if self.valid_bits <= 16 => v >> 8,
                (24, 16) => dither(v as f32 / 8_388_608.0, &mut self.random),
                _ => v,
            });
        }
        Ok(pcm)
    }
}

pub(super) fn dither(sample: f32, random: &mut u64) -> i32 {
    let mut next = || {
        *random = random
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*random >> 33) as f64 / (1u64 << 31) as f64
    };
    let tpdf = (next() - next()) * 0.5;
    (f64::from(sample) * 32_768.0 + tpdf)
        .round()
        .clamp(-32_768.0, 32_767.0) as i32
}

pub(super) fn packed(samples: &[i32], bits: u16) -> Vec<u8> {
    let stride = usize::from(bits / 8);
    let max = (1 << (bits - 1)) - 1;
    let mut raw = Vec::with_capacity(samples.len() * stride);
    for &value in samples {
        raw.extend_from_slice(&value.clamp(-max - 1, max).to_le_bytes()[..stride]);
    }
    raw
}

pub(super) enum Input<'a> {
    Slice(&'a [i32]),
    Wave(&'a mut Wave),
}

impl Input<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Slice(s) => s.len(),
            Self::Wave(w) => w.samples,
        }
    }

    /// Complete frame numbers, ordered checksum and deterministic publication.
    pub fn blocks(
        &mut self,
        bits: u16,
        block: usize,
        encode: impl Fn(usize, &[i32]) -> Vec<u8> + Sync,
        mut consume: impl FnMut(&[i32], &[u8]) -> R<()>,
        mut progress: impl FnMut(f32) -> R<()>,
    ) -> R<()> {
        let schedule =
            ConversionSchedule::current().unwrap_or_else(|| ConversionSchedule::new(1, 64 << 10));
        let width = schedule.workers;
        let samples = self.len();
        for base in (0..samples).step_by(width * block) {
            let end = samples.min(base + width * block);
            let buffer;
            let data = match self {
                Self::Slice(s) => &s[base..end],
                Self::Wave(w) => {
                    buffer = w.read(end - base, bits)?;
                    &buffer[..]
                }
            };
            let out = schedule.ordered(data.len().div_ceil(block), |i| {
                let slice = &data[i * block..data.len().min((i + 1) * block)];
                encode(base / block + i, slice)
            });
            for (raw, encoded) in data.chunks(block).zip(out) {
                consume(raw, &encoded)?;
            }
            progress(end as f32 / samples as f32)?;
        }
        Ok(())
    }
}
