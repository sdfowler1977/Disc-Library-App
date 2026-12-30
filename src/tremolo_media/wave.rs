//! Bounded RIFF/RF64 processing. Retain PCM precision, speaker assignments,
//! cues and loops. Only an active mono pan changes the sample frame width.

use super::*;
use std::io::{Seek, SeekFrom};

fn io(error: std::io::Error) -> String {
    format!("WAVE: {error}")
}

fn word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

struct Format {
    rate: u32,
    channels: usize,
    bytes: usize,
    float: bool,
    unused: u16,
    mask: u32,
}

impl Format {
    fn parse(fmt: &[u8]) -> R<Self> {
        if fmt.len() < 16 {
            return Err("Incomplete WAVE format".into());
        }
        let channels = usize::from(word(fmt, 2));
        let rate = dword(fmt, 4);
        let bits = word(fmt, 14);
        let mut tag = word(fmt, 0);
        let mut mask = 0;
        let mut unused = 0;
        if tag == 0xfffe {
            if fmt.len() < 40
                || word(fmt, 16) < 22
                || fmt[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
            {
                return Err("Invalid extended WAVE format".into());
            }
            tag = word(fmt, 24);
            mask = dword(fmt, 20);
            let valid = word(fmt, 18);
            if valid > bits || (tag == 3 && valid != 0 && valid != bits) {
                return Err("Invalid WAVE sample precision".into());
            }
            if valid != 0 {
                unused = bits - valid;
            }
        }
        let bytes = usize::from(bits / 8);
        if !matches!((tag, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64))
            || channels == 0
            || rate == 0
            || usize::from(word(fmt, 12)) != channels * bytes
        {
            return Err("Invalid WAVE layout or unsupported sample encoding".into());
        }
        Ok(Self {
            rate,
            channels,
            bytes,
            float: tag == 3,
            unused,
            mask,
        })
    }

    fn decode(&self, raw: &[u8]) -> f64 {
        if self.float {
            return if raw.len() == 8 {
                f64::from_le_bytes(raw.try_into().unwrap())
            } else {
                f64::from(f32::from_le_bytes(raw.try_into().unwrap()))
            };
        }
        // Work in signed sample units so every input integer is exact.
        let value = match raw {
            [a] => i32::from(*a) - 128,
            [a, b] => i32::from(i16::from_le_bytes([*a, *b])),
            [a, b, c] => i32::from_le_bytes([0, *a, *b, *c]) >> 8,
            _ => i32::from_le_bytes(raw.try_into().unwrap()),
        };
        f64::from(value >> self.unused)
    }

    fn encode(&self, value: f64, raw: &mut [u8]) {
        if self.float {
            if raw.len() == 8 {
                raw.copy_from_slice(&value.to_le_bytes());
            } else {
                raw.copy_from_slice(&(value as f32).to_le_bytes());
            }
        } else {
            // Gain is bounded by unity. Round once at the original precision.
            let integer = (value.round() as i32) << self.unused;
            if self.bytes == 1 {
                raw[0] = (integer + 128) as u8;
            } else {
                raw.copy_from_slice(&integer.to_le_bytes()[..self.bytes]);
            }
        }
    }

    fn process(
        &self,
        job: &Render,
        effect: &mut Tremolo,
        source: &mut File,
        output: &mut File,
        frames: u64,
    ) -> R<usize> {
        let channels = effect.output_channels();
        let n = job
            .block(channels)
            .min(usize::try_from(frames).unwrap_or(usize::MAX));
        let workspace = n
            .checked_mul(channels)
            .and_then(|v| v.checked_mul(self.bytes + 16))
            .ok_or("WAVE buffer size overflow")?;
        let _lease = BudgetLease::reserve("audio_tremolo.wave", workspace as u64, false)?;
        let mut raw = buffer::<u8>(n, channels * self.bytes)?;
        let mut input = buffer::<f64>(n, self.channels)?;
        let mut result = buffer::<f64>(n, channels)?;
        let mut remaining = frames;
        let mut active = 0;
        while remaining > 0 {
            job.check()?;
            let count = remaining.min(n as u64) as usize;
            let src = &mut input[..count * self.channels];
            let dst = &mut result[..count * channels];
            let bytes = &mut raw[..src.len() * self.bytes];
            source.read_exact(bytes).map_err(io)?;
            for (sample, item) in src.iter_mut().zip(bytes.chunks_exact(self.bytes)) {
                *sample = self.decode(item);
            }
            active = active.max(effect.process(src, dst, job.workers, job.stop)?);
            let bytes = &mut raw[..dst.len() * self.bytes];
            for (sample, item) in dst.iter().zip(bytes.chunks_exact_mut(self.bytes)) {
                self.encode(*sample, item);
            }
            output.write_all(bytes).map_err(io)?;
            remaining -= count as u64;
        }
        Ok(active)
    }
}

fn write_at(file: &mut File, at: u64, bytes: &[u8]) -> R<()> {
    file.seek(SeekFrom::Start(at)).map_err(io)?;
    file.write_all(bytes).map_err(io)
}

pub(super) fn render(job: &Render, source: &Path, stage: &Path) -> R<Value> {
    let mut input = File::open(source).map_err(io)?;
    let mut output = File::create_new(stage).map_err(io)?;
    let size = input.metadata().map_err(io)?.len();
    let mut header = [0; 12];
    input.read_exact(&mut header).map_err(io)?;
    let rf64 = &header[..4] == b"RF64";
    if !rf64 && u64::from(dword(&header, 4)) + 8 != size {
        return Err("Truncated or inconsistent WAVE length".into());
    }
    output.write_all(&header).map_err(io)?;
    let mut extended = None;
    let mut format = None;
    let mut report = None;
    let mut written = 0;
    while input.stream_position().map_err(io)? < size {
        job.check()?;
        let mut chunk = [0; 8];
        input.read_exact(&mut chunk).map_err(io)?;
        let start = input.stream_position().map_err(io)?;
        let length = dword(&chunk, 4);
        let len = if length == u32::MAX && rf64 && &chunk[..4] == b"data" {
            extended.ok_or("Missing RF64 size table")?
        } else {
            u64::from(length)
        };
        let end = start
            .checked_add(len)
            .and_then(|x| x.checked_add(len % 2))
            .filter(|&n| n <= size)
            .ok_or("Truncated WAVE chunk")?;
        match &chunk[..4] {
            b"ds64" if rf64 => {
                if start != 20 || len < 28 {
                    return Err("Invalid RF64 size table".into());
                }
                let mut table = [0; 28];
                input.read_exact(&mut table).map_err(io)?;
                if u64::from_le_bytes(table[..8].try_into().unwrap()) != size - 8
                    || dword(&table, 24) != 0
                {
                    return Err("Inconsistent RF64 length or unsupported extended chunks".into());
                }
                extended = Some(u64::from_le_bytes(table[8..16].try_into().unwrap()));
                output.write_all(b"ds64\x1c\0\0\0").map_err(io)?;
                output.write_all(&table).map_err(io)?;
            }
            b"fmt " => {
                if format.is_some() {
                    return Err("Duplicate WAVE format".into());
                }
                let mut fmt = [0; 40];
                let used = len.min(40) as usize;
                input.read_exact(&mut fmt[..used]).map_err(io)?;
                let info = Format::parse(&fmt[..used])?;
                let effect = Tremolo::new(job.effect, info.rate, info.channels, info.mask)?;
                if effect.output_channels() != info.channels {
                    let align = (2 * info.bytes) as u16;
                    let byte_rate = info
                        .rate
                        .checked_mul(u32::from(align))
                        .ok_or("WAVE byte rate overflow")?;
                    fmt[2..4].copy_from_slice(&2u16.to_le_bytes());
                    fmt[8..12].copy_from_slice(&byte_rate.to_le_bytes());
                    fmt[12..14].copy_from_slice(&align.to_le_bytes());
                    if word(&fmt, 0) == 0xfffe {
                        fmt[20..24].copy_from_slice(&3u32.to_le_bytes());
                    }
                }
                output.write_all(&chunk).map_err(io)?;
                output.write_all(&fmt[..used]).map_err(io)?;
                copy(job, &mut input, &mut output, end - start - used as u64)?;
                format = Some((info, effect));
            }
            b"data" => {
                let (info, effect) = format.as_mut().ok_or("WAVE data precedes format")?;
                let stride = (info.channels * info.bytes) as u64;
                if len == 0 || len % stride != 0 || report.is_some() {
                    return Err("Empty, duplicate or partial WAVE sample data".into());
                }
                let frames = len / stride;
                let channels = effect.output_channels();
                written = frames
                    .checked_mul((channels * info.bytes) as u64)
                    .ok_or("WAVE size overflow")?;
                let data_len = if rf64 {
                    u32::MAX
                } else {
                    u32::try_from(written).map_err(|_| "Stereo data exceeds RIFF size")?
                };
                output.write_all(b"data").map_err(io)?;
                output.write_all(&data_len.to_le_bytes()).map_err(io)?;
                let active = info.process(job, effect, &mut input, &mut output, frames)?;
                if written % 2 != 0 {
                    output.write_all(&[0]).map_err(io)?;
                }
                report = Some(json!({
                    "track":0,"selected":true,"sample_rate":info.rate,"frames":effect.frames(),
                    "channels":channels,"input_channels":info.channels,"workers_used":active,
                    "bits":info.bytes*8,"float":info.float
                }));
            }
            b"cue " | b"fact" | b"smpl" | b"plst" | b"inst" | b"LIST" => {
                // Copy playback annotations but omit authorship tags and stale peak measurements.
                let keep = if &chunk[..4] == b"LIST" && len >= 4 {
                    let mut kind = [0; 4];
                    input.read_exact(&mut kind).map_err(io)?;
                    input.seek(SeekFrom::Start(start)).map_err(io)?;
                    &kind == b"adtl"
                } else {
                    &chunk[..4] != b"LIST"
                };
                if keep {
                    output.write_all(&chunk).map_err(io)?;
                    copy(job, &mut input, &mut output, end - start)?;
                }
            }
            _ => {}
        }
        input.seek(SeekFrom::Start(end)).map_err(io)?;
    }
    let report = report.ok_or("Missing WAVE sample data")?;
    let total = output.stream_position().map_err(io)? - 8;
    if rf64 {
        extended.ok_or("Missing RF64 size table")?;
        write_at(&mut output, 20, &total.to_le_bytes())?;
        write_at(&mut output, 28, &written.to_le_bytes())?;
        write_at(
            &mut output,
            36,
            &report["frames"].as_u64().unwrap().to_le_bytes(),
        )?;
    } else {
        write_at(
            &mut output,
            4,
            &u32::try_from(total)
                .map_err(|_| "Output exceeds RIFF size")?
                .to_le_bytes(),
        )?;
    }
    Ok(report)
}

fn copy(job: &Render, input: &mut File, output: &mut File, mut len: u64) -> R<()> {
    while len > 0 {
        job.check()?;
        let count = len.min(job.io_bytes as u64);
        if std::io::copy(&mut input.take(count), output).map_err(io)? != count {
            return Err("Incomplete WAVE annotation".into());
        }
        len -= count;
    }
    Ok(())
}
