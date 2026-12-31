// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! WAVE to WAVE retains the exact file layout, including speaker masks,
//! loop and cue positions, even for RF64 and binary64 sources.
use super::*;
use crate::audio_mastering::{parse_format, wave_sample_stride};
use std::io::{Seek, SeekFrom};

struct Wave {
    channels: usize,
    rate: u32,
    width: usize,
    float: bool,
    valid_bits: u16,
    ranges: Vec<(u64, u64)>,
}

impl Wave {
    fn read(file: &mut File, len: u64) -> R<Self> {
        let mut header = [0; 12];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        let rf64 = &header[..4] == b"RF64";
        let mut extended = None;
        let mut ranges = Vec::new();
        let mut layout = None;
        let mut pos = 12;
        while pos + 8 <= len {
            let mut chunk = [0; 8];
            file.seek(SeekFrom::Start(pos))
                .and_then(|_| file.read_exact(&mut chunk))
                .map_err(|e| e.to_string())?;
            pos += 8;
            let size = u32::from_le_bytes(chunk[4..].try_into().unwrap());
            let size = if rf64 && size == u32::MAX && &chunk[..4] == b"data" {
                extended.ok_or("RF64 has no data size")?
            } else {
                u64::from(size)
            };
            if size > len - pos {
                return Err("Truncated WAVE chunk".into());
            }
            match &chunk[..4] {
                // EBU Tech 3306 (RF64): minimum ds64 chunk body is 28 bytes.
                b"ds64" if size >= 28 => {
                    let mut sizes = [0; 16];
                    file.read_exact(&mut sizes).map_err(|e| e.to_string())?;
                    extended = Some(u64::from_le_bytes(sizes[8..].try_into().unwrap()));
                }
                // RFC 2361 WAVEFORMATEXTENSIBLE fmt chunk is 40 bytes.
                b"fmt " => {
                    let mut raw = [0; 40];
                    let fmt = &mut raw[..size.min(40) as usize];
                    file.read_exact(fmt).map_err(|e| e.to_string())?;
                    let (code, channels, rate, bits, _) = parse_format(fmt)?;
                    let width = wave_sample_stride(code, bits)?;
                    let align = usize::from(u16::from_le_bytes([fmt[12], fmt[13]]));
                    if layout.is_some() || channels == 0 || rate == 0 || align != width * channels {
                        return Err("Invalid WAVE format or frame alignment".into());
                    }
                    let mut valid_bits = bits;
                    if fmt[..2] == [0xfe, 0xff] {
                        if fmt.len() < 40 {
                            return Err("Truncated WAVE extension".into());
                        }
                        let valid = u16::from_le_bytes([fmt[18], fmt[19]]);
                        if valid > bits {
                            return Err("Invalid WAVE sample depth".into());
                        }
                        if valid != 0 {
                            valid_bits = valid;
                        }
                    }
                    layout = Some((channels, rate, width, code == 3, valid_bits));
                }
                b"data" if size != 0 => ranges.push((pos, size)),
                _ => {}
            }
            pos += size + (size & 1);
        }
        let (channels, rate, width, float, valid_bits) = layout.ok_or("Missing WAVE format")?;
        if ranges.is_empty()
            || ranges
                .iter()
                .any(|(_, n)| n % (channels * width) as u64 != 0)
        {
            return Err("Empty WAVE data or partial frame".into());
        }
        Ok(Self {
            channels,
            rate,
            width,
            float,
            valid_bits,
            ranges,
        })
    }

    fn decode(&self, bytes: &[u8]) -> f64 {
        if self.float {
            return if self.width == 8 {
                f64::from_le_bytes(bytes.try_into().unwrap())
            } else {
                f64::from(f32::from_le_bytes(bytes.try_into().unwrap()))
            };
        }
        // RIFF WAVE 8-bit PCM is unsigned with midpoint 128 (0x80); wider integer
        // PCM is signed two's-complement left-aligned in 32-bit (2^31 = 2147483648).
        if self.width == 1 {
            return (f64::from(bytes[0]) - 128.0) / 128.0;
        }
        let mut sample = [0; 4];
        sample[4 - self.width..].copy_from_slice(bytes);
        f64::from(i32::from_le_bytes(sample)) / 2147483648.0
    }

    fn encode(&self, x: f64, bytes: &mut [u8]) {
        if self.float {
            if self.width == 8 {
                bytes.copy_from_slice(&x.to_le_bytes());
            } else {
                bytes.copy_from_slice(&(x as f32).to_le_bytes());
            }
        } else {
            // Signed two's-complement valid_bits range [-2^(b-1), 2^(b-1) - 1].
            let full = 1i64 << (self.valid_bits - 1);
            let integer = ((x * full as f64).round() as i64).clamp(-full, full - 1);
            let aligned = (integer << (32 - self.valid_bits)) as i32;
            bytes.copy_from_slice(&aligned.to_le_bytes()[4 - self.width..]);
            if self.width == 1 {
                bytes[0] ^= 0x80;
            }
        }
    }
}

pub(super) fn render(session: &Session, output: Option<&Path>, report: &mut Report) -> R<()> {
    session.check_tracks(1)?;
    if output.is_some() && session.request.bitrate_kbps != 0 {
        return Err("WAVE has no lossy bitrate_kbps setting".into());
    }
    let mut file = File::open(session.request.source).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let wave = Wave::read(&mut file, len)?;
    let stride = wave.width * wave.channels;
    let frames = wave.ranges.iter().map(|(_, n)| *n).sum::<u64>() / stride as u64;
    let mut stream = Stream::new(
        session,
        0,
        wave.rate,
        wave.channels,
        usize::try_from(frames).map_err(|_| "Audio too long")?,
    )?;
    let mut destination = output
        .map(File::create_new)
        .transpose()
        .map_err(|e| e.to_string())?;
    let capacity = stride
        .checked_mul(stream.stats.buffer_frames)
        .ok_or("Buffer size overflow")?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|e| e.to_string())?;
    bytes.resize(capacity, 0);
    file.rewind().map_err(|e| e.to_string())?;
    let mut pos = 0;
    for &(offset, size) in &wave.ranges {
        if let Some(out) = &mut destination {
            session.copy(&mut file, out, offset - pos)?;
        } else {
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| e.to_string())?;
        }
        let mut left = size;
        while left != 0 {
            session.check()?;
            let count = left.min(capacity as u64) as usize;
            let raw = &mut bytes[..count];
            file.read_exact(raw).map_err(|e| e.to_string())?;
            let dry: Vec<_> = raw
                .chunks_exact(wave.width)
                .map(|b| wave.decode(b))
                .collect();
            let wet = stream.process(session, &dry)?;
            if let Some(out) = &mut destination {
                if session.request.settings.mix != 0.0 {
                    for (dst, x) in raw.chunks_exact_mut(wave.width).zip(wet) {
                        wave.encode(x, dst);
                    }
                }
                out.write_all(raw).map_err(|e| e.to_string())?;
            }
            left -= count as u64;
        }
        pos = offset + size;
    }
    if let Some(mut out) = destination {
        session.copy(&mut file, &mut out, len - pos)?;
        if out.metadata().map_err(|e| e.to_string())?.len() != len {
            return Err("WAVE output length changed".into());
        }
    }
    report.audio_tracks = 1;
    stream.finish(report);
    Ok(())
}
