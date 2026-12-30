//! Frame-aligned RIFF/RF64 streaming. Keep the original PCM representation,
//! speaker mask, cue positions, instrument loops and sample clock.
use super::{check, Render};
use crate::audio_mastering::{parse_format, wave_sample_stride};
use crate::disc::{Io, R};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub(super) fn decode(bytes: &[u8], float: bool) -> f64 {
    match (float, bytes.len()) {
        (true, 8) => f64::from_le_bytes(bytes.try_into().unwrap()),
        (true, 4) => f64::from(f32::from_le_bytes(bytes.try_into().unwrap())),
        (false, 1) => (f64::from(bytes[0]) - 128.0) / 128.0,
        _ => {
            let mut word = [0; 4];
            word[4 - bytes.len()..].copy_from_slice(bytes);
            f64::from(i32::from_le_bytes(word)) / 2_147_483_648.0
        }
    }
}

fn encode(bytes: &mut [u8], value: f64, float: bool, precision: u16) -> R<()> {
    if float {
        if bytes.len() == 8 {
            bytes.copy_from_slice(&value.to_le_bytes());
        } else {
            let value = value as f32;
            if !value.is_finite() {
                return Err("Phaser result exceeds float WAV range".into());
            }
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    } else {
        let scale = (1u64 << (precision - 1)) as f64;
        let sample = (value * scale).round().clamp(-scale, scale - 1.0) as i32;
        let word = (sample << (32 - precision)).to_le_bytes();
        bytes.copy_from_slice(&word[4 - bytes.len()..]);
        if bytes.len() == 1 {
            bytes[0] ^= 128;
        }
    }
    Ok(())
}

pub(super) fn render(job: &Render<'_>, source: &Path, output: &Path) -> R<Value> {
    let mut input = File::open(source).msg()?;
    let length = input.metadata().msg()?.len();
    let mut file = File::create_new(output).msg()?;
    let mut header = [0; 12];
    input.read_exact(&mut header).msg()?;
    file.write_all(&header).msg()?;
    let rf64 = &header[..4] == b"RF64";
    let mut data_size = None;
    let mut format = None;
    let mut report = None;
    while input.stream_position().msg()? < length {
        check(job.stop)?;
        let mut chunk = [0; 8];
        input
            .read_exact(&mut chunk)
            .map_err(|_| "Truncated wave chunk header")?;
        let id = &chunk[..4];
        let raw = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        let size = if rf64 && id == b"data" && raw == u32::MAX {
            data_size.ok_or("Missing RF64 data size")?
        } else {
            u64::from(raw)
        };
        let start = input.stream_position().msg()?;
        if size > length - start {
            return Err("Truncated wave chunk".into());
        }
        let keep = matches!(
            id,
            b"ds64" | b"fmt " | b"data" | b"fact" | b"cue " | b"plst" | b"smpl" | b"inst"
        );
        if keep {
            file.write_all(&chunk).msg()?;
        }
        match id {
            b"ds64" if rf64 => {
                if size < 28 || start != 20 {
                    return Err("Invalid RF64 size table".into());
                }
                let mut ds = [0u8; 16];
                input.read_exact(&mut ds).msg()?;
                data_size = Some(u64::from_le_bytes(ds[8..].try_into().unwrap()));
            }
            b"fmt " => {
                let mut body = [0; 40];
                let len = size.min(40) as usize;
                input.read_exact(&mut body[..len]).msg()?;
                let (code, channels, rate, bits, mask) = parse_format(&body[..len])?;
                let stride = wave_sample_stride(code, bits)?;
                let extended = body[..2] == 0xfffeu16.to_le_bytes();
                let precision = if extended {
                    u16::from_le_bytes([body[18], body[19]])
                } else {
                    bits
                };
                if format.is_some()
                    || channels == 0
                    || rate == 0
                    || precision == 0
                    || precision > bits
                    || (extended && len < 40)
                    || (code == 3 && bits != precision)
                    || usize::from(u16::from_le_bytes([body[12], body[13]])) != channels * stride
                {
                    return Err("Invalid wave format or alignment".into());
                }
                format = Some((code, channels, rate, stride, precision, mask));
            }
            b"data" => {
                let (code, channels, rate, stride, precision, mask) =
                    format.ok_or("Missing wave format before samples")?;
                let frame_bytes = channels * stride;
                if report.is_some() || size == 0 || size % frame_bytes as u64 != 0 {
                    return Err("Empty, duplicate or incomplete wave data".into());
                }
                let frames = size / frame_bytes as u64;
                let (mut phaser, _state) = job.processor(rate, channels, mask)?;
                let block = (job.block_frames(channels) as u64).min(frames) as usize;
                let mut bytes = vec![0u8; block * frame_bytes];
                let mut samples = vec![0.0; block * channels];
                let mut remaining = frames;
                while remaining > 0 {
                    check(job.stop)?;
                    let n = remaining.min(block as u64) as usize;
                    let bytes = &mut bytes[..n * frame_bytes];
                    let samples = &mut samples[..n * channels];
                    input.read_exact(bytes).msg()?;
                    for (sample, src) in samples.iter_mut().zip(bytes.chunks_exact(stride)) {
                        *sample = decode(src, code == 3);
                    }
                    phaser.process(samples, &job.schedule, job.stop)?;
                    if job.config.mix != 0.0 {
                        for (dst, &sample) in bytes.chunks_exact_mut(stride).zip(samples.iter()) {
                            encode(dst, sample, code == 3, precision)?;
                        }
                    }
                    file.write_all(bytes).msg()?;
                    remaining -= n as u64;
                }
                report = Some(job.describe(0, rate, channels, frames));
            }
            _ => {}
        }
        if keep && id != b"data" {
            input.seek(SeekFrom::Start(start)).msg()?;
            if std::io::copy(&mut (&mut input).take(size), &mut file).msg()? != size {
                return Err("Truncated wave metadata".into());
            }
        }
        if keep && size % 2 != 0 {
            file.write_all(&[0]).msg()?;
        }
        input.seek(SeekFrom::Start(start + size + size % 2)).msg()?;
    }
    let size = file.stream_position().msg()? - 8;
    if rf64 {
        if data_size.is_none() {
            return Err("Missing RF64 size table".into());
        }
        file.seek(SeekFrom::Start(20)).msg()?;
        file.write_all(&size.to_le_bytes()).msg()?;
    } else {
        file.seek(SeekFrom::Start(4)).msg()?;
        file.write_all(
            &u32::try_from(size)
                .map_err(|_| "Wave size overflow")?
                .to_le_bytes(),
        )
        .msg()?;
    }
    report.ok_or_else(|| "Missing wave data".into())
}
