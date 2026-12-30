//! Keep the complete WAVE format descriptor and copy sample bytes verbatim.
//! In particular, an extensible channel mask and 64-bit floats survive a cut.
use super::detection::{Detector, Span};
use super::{check, io, R};
use crate::memory_budget::BudgetLease;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

pub(super) struct Wave {
    fmt: Vec<u8>,
    data: u64,
    pub frames: u64,
    pub rate: u32,
    pub channels: usize,
    word: usize,
    float: bool,
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}

impl Wave {
    pub fn parse(file: &mut File) -> R<Self> {
        file.rewind().map_err(io)?;
        let mut head = [0; 12];
        file.read_exact(&mut head).map_err(io)?;
        let end = 8 + u64::from(u32::from_le_bytes(head[4..8].try_into().unwrap()));
        if &head[..4] != b"RIFF"
            || &head[8..] != b"WAVE"
            || end > file.metadata().map_err(io)?.len()
        {
            return Err("Invalid or truncated WAVE file".into());
        }
        let mut fmt = None;
        let mut data = None;
        let mut pos = 12;
        while pos + 8 <= end {
            file.seek(SeekFrom::Start(pos)).map_err(io)?;
            let mut chunk = [0; 8];
            file.read_exact(&mut chunk).map_err(io)?;
            let size = u64::from(u32::from_le_bytes(chunk[4..].try_into().unwrap()));
            pos += 8;
            if pos + size > end {
                return Err("Truncated WAVE chunk".into());
            }
            match &chunk[..4] {
                b"fmt " => {
                    // Optional WAVEFORMATEX extension size is a 16-bit field.
                    if !(16..=18 + u64::from(u16::MAX)).contains(&size) || fmt.is_some() {
                        return Err("Invalid WAVE format chunk".into());
                    }
                    let mut bytes = vec![0; size as usize];
                    file.read_exact(&mut bytes).map_err(io)?;
                    fmt = Some(bytes);
                }
                b"data" if data.is_none() => data = Some((pos, size)),
                b"data" => return Err("Multiple WAVE data chunks".into()),
                _ => {}
            }
            pos += size + (size & 1);
        }
        let fmt = fmt.ok_or("Missing WAVE format")?;
        let (data, size) = data.ok_or("Missing WAVE samples")?;
        let channels = usize::from(u16_at(&fmt, 2));
        let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
        let stride = usize::from(u16_at(&fmt, 12));
        let bits = u16_at(&fmt, 14);
        let mut code = u16_at(&fmt, 0);
        if code == 0xfffe {
            if fmt.len() < 40
                || u16_at(&fmt, 16) < 22
                || u16_at(&fmt, 18) > bits
                || fmt[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
            {
                return Err("Invalid extensible WAVE format".into());
            }
            code = u16_at(&fmt, 24);
        }
        if !matches!((code, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64)) {
            return Err("Expected integer or floating-point PCM in WAVE".into());
        }
        let word = usize::from(bits / 8);
        if rate == 0
            || channels == 0
            || stride != word * channels
            || size == 0
            || size % stride as u64 != 0
        {
            return Err("Invalid WAVE sample clock or incomplete frame".into());
        }
        Ok(Self {
            fmt,
            data,
            frames: size / stride as u64,
            rate,
            channels,
            word,
            float: code == 3,
        })
    }

    fn value(&self, s: &[u8]) -> f64 {
        match (self.float, self.word) {
            (true, 8) => f64::from_le_bytes(s.try_into().unwrap()),
            (true, 4) => f64::from(f32::from_le_bytes(s.try_into().unwrap())),
            (_, 1) => (f64::from(s[0]) - 128.) / 128.,
            (_, 2) => f64::from(i16::from_le_bytes(s.try_into().unwrap())) / 32768.,
            (_, 3) => f64::from(i32::from_le_bytes([0, s[0], s[1], s[2]])) / 2147483648.,
            _ => f64::from(i32::from_le_bytes(s.try_into().unwrap())) / 2147483648.,
        }
    }

    fn visit(
        &self,
        source: &Path,
        span: Span,
        chunk: usize,
        cancel: &AtomicBool,
        mut accept: impl FnMut(&[u8]) -> R<()>,
    ) -> R<()> {
        let mut file = File::open(source).map_err(io)?;
        let stride = self.word * self.channels;
        file.seek(SeekFrom::Start(self.data + span.start * stride as u64))
            .map_err(io)?;
        let mut left = (span.end - span.start) as usize * stride;
        let len = ((chunk / stride).max(1) * stride).min(left);
        let _lease = BudgetLease::reserve("silence PCM", len as u64, false)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|e| e.to_string())?;
        buf.resize(len, 0);
        while left > 0 {
            check(cancel)?;
            let n = left.min(len);
            file.read_exact(&mut buf[..n]).map_err(io)?;
            accept(&buf[..n])?;
            left -= n;
        }
        Ok(())
    }

    pub fn analyze(
        &self,
        source: &Path,
        span: Span,
        chunk: usize,
        cancel: &AtomicBool,
        d: &mut Detector,
    ) -> R<()> {
        self.visit(source, span, chunk, cancel, |bytes| {
            for f in bytes.chunks_exact(self.channels * self.word) {
                d.frame(f.chunks_exact(self.word).map(|s| self.value(s)))?;
            }
            Ok(())
        })
    }

    pub fn write(
        &self,
        source: &Path,
        file: &mut File,
        span: Span,
        chunk: usize,
        cancel: &AtomicBool,
    ) -> R<()> {
        let frames = span.end - span.start;
        let size = frames * (self.word * self.channels) as u64;
        header(file, &self.fmt, frames, size, self.float)?;
        self.visit(source, span, chunk, cancel, |bytes| {
            file.write_all(bytes).map_err(io)
        })?;
        if size & 1 != 0 {
            file.write_all(&[0]).map_err(io)?;
        }
        Ok(())
    }
}

fn header(file: &mut File, fmt: &[u8], frames: u64, size: u64, float: bool) -> R<()> {
    let total =
        20 + (fmt.len() + (fmt.len() & 1)) as u64 + size + (size & 1) + if float { 12 } else { 0 };
    let total = u32::try_from(total).map_err(|_| "Segment exceeds RIFF capacity")?;
    let mut out = Vec::from(*b"RIFF");
    out.extend(total.to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend((fmt.len() as u32).to_le_bytes());
    out.extend(fmt);
    if fmt.len() & 1 != 0 {
        out.push(0);
    }
    if float {
        out.extend(b"fact");
        out.extend(4u32.to_le_bytes());
        out.extend((frames as u32).to_le_bytes());
    }
    out.extend(b"data");
    out.extend((size as u32).to_le_bytes());
    file.write_all(&out).map_err(io)
}

/// Decoded compressed sources use lossless floating-point sample storage.
/// No second perceptual encode, resampling, clamping or channel folding.
pub(super) fn decoded(
    file: &mut File,
    rate: u32,
    channels: usize,
    samples: &[f32],
    cancel: &AtomicBool,
) -> R<()> {
    let stride = u16::try_from(channels * 4).map_err(|_| "Too many channels for WAVE")?;
    let bytes = rate
        .checked_mul(u32::from(stride))
        .ok_or("WAVE byte rate overflow")?;
    let mut fmt = Vec::new();
    fmt.extend(3u16.to_le_bytes());
    fmt.extend((channels as u16).to_le_bytes());
    fmt.extend(rate.to_le_bytes());
    fmt.extend(bytes.to_le_bytes());
    fmt.extend(stride.to_le_bytes());
    fmt.extend(32u16.to_le_bytes());
    fmt.extend(0u16.to_le_bytes());
    header(
        file,
        &fmt,
        (samples.len() / channels) as u64,
        samples.len() as u64 * 4,
        true,
    )?;
    let mut writer = BufWriter::new(file);
    for part in samples.chunks(writer.capacity() / 4) {
        check(cancel)?;
        for sample in part {
            writer.write_all(&sample.to_le_bytes()).map_err(io)?;
        }
    }
    writer.flush().map_err(io)
}
