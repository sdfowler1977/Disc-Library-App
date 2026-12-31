//! Sequential PCM input, independent fixed-size codec jobs, ordered output.
//! The dither stream and the FLAC stream checksum follow sample order even
//! when the resource setting changes how many blocks run together.

use super::*;
use std::io::{Read, Seek, SeekFrom};

pub(super) struct Wave {
    file: File,
    pub rate: u32,
    pub channels: u16,
    pub bits: u16,
    is_float: bool,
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
                    let mut fmt = [0u8; 26];
                    let n = (len as usize).min(fmt.len());
                    file.read_exact(&mut fmt[..n]).map_err(|e| e.to_string())?;
                    let word = |at| u16::from_le_bytes([fmt[at], fmt[at + 1]]);
                    let tag = if word(0) == 0xfffe && n == 26 {
                        word(24)
                    } else {
                        word(0)
                    };
                    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                    let bits = word(14);
                    // Microsoft WAVEFORMATEX specification: WAVE_FORMAT_PCM (1)
                    // carries unsigned 8-bit integer PCM (midpoint 128) and
                    // signed little-endian 16-, 24-, and 32-bit PCM;
                    // WAVE_FORMAT_IEEE_FLOAT (3) carries 32-bit IEEE 754 float.
                    if !matches!((tag, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
                        return Err(format!("Unsupported WAV format tag {tag} ({bits}-bit)"));
                    }
                    format = Some((rate, word(2), bits, tag == 3));
                }
                b"data" => {
                    let (rate, channels, depth, is_float) =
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
                        bits: if depth == 32 { 24 } else { depth },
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
        for sample in raw.chunks_exact(self.stride) {
            let v = match sample {
                // Microsoft WAVEFORMATEX: 8-bit PCM samples are unsigned [0, 255] with silence at 128.
                [a] => i32::from(*a) - 128,
                [a, b] => i32::from(i16::from_le_bytes([*a, *b])),
                [a, b, c] => i32::from_le_bytes([0, *a, *b, *c]) >> 8,
                [a, b, c, d] if self.is_float => {
                    (f64::from(f32::from_le_bytes([*a, *b, *c, *d])) * 8_388_608.0)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32
                }
                [a, b, c, d] => i32::from_le_bytes([*a, *b, *c, *d]) >> 8,
                _ => 0,
            };
            pcm.push(match (self.bits, bits) {
                (8, 16) => v << 8,
                (8, 24) => v << 16,
                (16, 24) => v << 8,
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
