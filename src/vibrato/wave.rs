//! WAVE to WAVE retains the original sample representation and speaker
//! mask, including 32-bit integer and 64-bit float precision. The data chunk
//! is streamed so long recordings do not have to fit in memory.
use super::{Render, R};
use crate::audio_mastering::{parse_format, wave_sample_stride};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

#[derive(Clone, Copy)]
struct Encoding {
    stride: usize,
    float: bool,
    valid_bits: u16,
}

impl Encoding {
    fn decode(self, bytes: &[u8]) -> f64 {
        match (self.float, self.stride) {
            (true, 8) => f64::from_le_bytes(bytes.try_into().unwrap()),
            (true, 4) => f64::from(f32::from_le_bytes(bytes.try_into().unwrap())),
            (false, 1) => (f64::from(bytes[0]) - 128.0) / 128.0,
            _ => {
                let mut value = [0; 4];
                value[4 - self.stride..].copy_from_slice(bytes);
                f64::from(i32::from_le_bytes(value)) / 2147483648.0
            }
        }
    }

    fn encode(self, sample: f64, out: &mut Vec<u8>) -> R<()> {
        match (self.float, self.stride) {
            (true, 8) => out.extend(sample.to_le_bytes()),
            (true, 4) => {
                let value = sample as f32;
                if !value.is_finite() {
                    return Err("Float sample overflow".into());
                }
                out.extend(value.to_le_bytes());
            }
            _ => {
                let full_scale = (1u64 << (self.valid_bits - 1)) as f64;
                let value = (sample * full_scale)
                    .round()
                    .clamp(-full_scale, full_scale - 1.0) as i32;
                // Extensible integer PCM stores its valid bits left-aligned.
                let aligned = value << (self.stride * 8 - usize::from(self.valid_bits));
                if self.stride == 1 {
                    out.push((aligned + 128) as u8);
                } else {
                    out.extend(&aligned.to_le_bytes()[..self.stride]);
                }
            }
        }
        Ok(())
    }
}

fn transfer<T>(result: std::io::Result<T>) -> R<T> {
    result.map_err(|e| format!("Wave transfer: {e}"))
}

pub(super) fn render(
    render: &Render,
    mut source: File,
    path: &Path,
    size: u64,
    header: &[u8; 12],
) -> R<Value> {
    if &header[..4] == b"RIFF"
        && u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap())) != size - 8
    {
        return Err("Truncated or inconsistent wave length".into());
    }
    let mut file = transfer(File::create_new(path))?;
    transfer(file.write_all(header))?;
    let mut layout = None;
    let mut report = None;
    let mut wide_size = None;
    let mut position = 12u64;
    let mut scratch = vec![
        0;
        render
            .job
            .schedule
            .io_bytes
            .min(usize::try_from(size).unwrap_or(usize::MAX))
    ];
    while position < size {
        render.check()?;
        let mut chunk = [0; 8];
        transfer(source.read_exact(&mut chunk))?;
        let id = &chunk[..4];
        let len = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        let len = if id == b"data" && len == u32::MAX && &header[..4] == b"RF64" {
            wide_size.ok_or("Missing RF64 data size")?
        } else {
            u64::from(len)
        };
        let end = position
            .checked_add(8)
            .and_then(|n| n.checked_add(len))
            .filter(|&n| n <= size)
            .ok_or("Truncated wave chunk")?;
        let padding = (len & 1).min(size - end);
        position = end + padding;
        if id == b"data" {
            let (encoding, channels, rate, mask): (Encoding, _, _, _) =
                layout.ok_or("Missing wave format before data")?;
            if channels == 0 || rate == 0 || report.is_some() {
                return Err("Invalid wave track".into());
            }
            let frame_bytes = channels * encoding.stride;
            if len == 0 || !len.is_multiple_of(frame_bytes as u64) {
                return Err("Incomplete wave frames".into());
            }
            let frames = usize::try_from(len / frame_bytes as u64)
                .map_err(|_| "Wave duration exceeds addressable frames")?;
            let mut stream = render.stream(rate, channels, mask, frames, 0)?;
            let block = render.block(channels, frames);
            let mut input = Vec::new();
            let mut output = Vec::new();
            input
                .try_reserve_exact(block * frame_bytes)
                .map_err(|e| e.to_string())?;
            input.resize(block * frame_bytes, 0);
            transfer(file.write_all(&chunk))?;
            let mut written = 0u64;
            let mut write = |samples: Vec<f64>| -> R<()> {
                output.clear();
                output
                    .try_reserve(samples.len() * encoding.stride)
                    .map_err(|e| e.to_string())?;
                for value in samples {
                    encoding.encode(value, &mut output)?;
                }
                transfer(file.write_all(&output))?;
                written += output.len() as u64;
                Ok(())
            };
            report = Some(render.report(1, rate, channels, frames, stream.latency_frames()));
            for at in (0..frames).step_by(block) {
                render.check()?;
                let raw = &mut input[..block.min(frames - at) * frame_bytes];
                transfer(source.read_exact(raw))?;
                let samples: Vec<_> = raw
                    .chunks_exact(encoding.stride)
                    .map(|bytes| encoding.decode(bytes))
                    .collect();
                write(stream.push(&samples, &render.job.schedule, render.cancel)?)?;
            }
            write(stream.finish(&render.job.schedule, render.cancel)?)?;
            if written != len {
                return Err("Incomplete wave output".into());
            }
            if padding != 0 {
                transfer(source.seek(SeekFrom::Current(1)))?;
                transfer(file.write_all(&[0]))?;
            }
            continue;
        }
        // Keep timing, loop, instrument, format and cue information without
        // copying authoring records. Padding preserves the original offsets.
        let keep = matches!(
            id,
            b"fmt " | b"fact" | b"ds64" | b"cue " | b"smpl" | b"inst" | b"plst"
        );
        if keep {
            transfer(file.write_all(&chunk))?;
        } else {
            transfer(file.write_all(b"JUNK"))?;
            transfer(file.write_all(&chunk[4..]))?;
        }
        let mut remaining = len + padding;
        if matches!(id, b"fmt " | b"ds64") {
            let mut prefix = [0; 40];
            let part = &mut prefix[..len.min(40) as usize];
            transfer(source.read_exact(part))?;
            transfer(file.write_all(part))?;
            remaining -= part.len() as u64;
            if id == b"fmt " {
                if layout.is_some() {
                    return Err("Duplicate wave format".into());
                }
                let (code, channels, rate, bits, mask) = parse_format(part)?;
                let stride = wave_sample_stride(code, bits)?;
                let alignment = usize::from(u16::from_le_bytes([part[12], part[13]]));
                if alignment != channels * stride {
                    return Err("Invalid wave block alignment".into());
                }
                let mut valid_bits = bits;
                if part.starts_with(&0xfffeu16.to_le_bytes()) {
                    if part.len() < 40 || u16::from_le_bytes([part[16], part[17]]) < 22 {
                        return Err("Truncated extensible wave format".into());
                    }
                    let valid = u16::from_le_bytes([part[18], part[19]]);
                    if valid > bits || (code == 3 && valid != 0 && valid != bits) {
                        return Err("Invalid wave sample precision".into());
                    }
                    if valid != 0 {
                        valid_bits = valid;
                    }
                }
                layout = Some((
                    Encoding {
                        stride,
                        float: code == 3,
                        valid_bits,
                    },
                    channels,
                    rate,
                    mask,
                ));
            } else {
                if part.len() < 28 || u64::from_le_bytes(part[..8].try_into().unwrap()) != size - 8
                {
                    return Err("Truncated or inconsistent RF64 length".into());
                }
                wide_size = Some(u64::from_le_bytes(
                    part.get(8..16)
                        .ok_or("Truncated RF64 header")?
                        .try_into()
                        .unwrap(),
                ));
            }
        }
        while remaining > 0 {
            render.check()?;
            let bytes = &mut scratch[..remaining.min(render.job.schedule.io_bytes as u64) as usize];
            transfer(source.read_exact(bytes))?;
            if !keep {
                bytes.fill(0);
            }
            transfer(file.write_all(bytes))?;
            remaining -= bytes.len() as u64;
        }
    }
    if transfer(file.stream_position())? != size {
        return Err("Wave length changed during delivery".into());
    }
    report.ok_or_else(|| "Wave source has no audio data".into())
}
