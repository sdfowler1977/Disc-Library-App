//! Edit the front pair in place on a private copy. Chunk boundaries, interleave,
//! speaker masks, edit lists, indices and all other streams remain byte-exact.
use super::*;
use std::io::{Seek, SeekFrom};

pub(super) struct Layout {
    pub format: &'static str,
    pub spans: Vec<(u64, usize)>,
    pub channels: usize,
    pub bits: u16,
    pub padding: u16,
    pub floating: bool,
    pub big_endian: bool,
}

fn riff(
    format: &'static str,
    body: &[u8],
    spans: Vec<(u64, usize)>,
    tracks: usize,
    video: bool,
    file: &mut File,
    cancel: &AtomicBool,
) -> R<Input> {
    let (code, channels, rate, bits, mask) = crate::audio_mastering::parse_format(body)?;
    if !matches!(code, 1 | 3) || (body.starts_with(&[0xfe, 0xff]) && body.len() < 40) {
        return Err("Select a PCM or floating-point audio stream".into());
    }
    if mask.is_some_and(|mask| mask & 3 != 3) {
        return Err("This track lacks a front left and right pair".into());
    }
    if usize::from(u16::from_le_bytes([body[12], body[13]])) != channels * usize::from(bits / 8) {
        return Err("Invalid PCM block alignment".into());
    }
    let mut padding = 0;
    if body.starts_with(&[0xfe, 0xff]) {
        let valid = u16::from_le_bytes([body[18], body[19]]);
        if valid > bits || (code == 3 && valid != 0 && valid != bits) {
            return Err("Invalid number of significant bits in PCM samples".into());
        }
        if valid != 0 {
            padding = bits - valid;
        }
    }
    Layout {
        format,
        spans,
        channels,
        bits,
        padding,
        floating: code == 3,
        big_endian: false,
    }
    .load(file, rate, tracks, video, cancel)
}

pub(super) fn avi(file: &mut File, index: usize, cancel: &AtomicBool) -> R<Input> {
    let (body, tracks, video, spans) = crate::legacy_footage::avi_audio_spans(file, index)?;
    riff("avi", &body, spans, tracks, video, file, cancel)
}

pub(super) fn wave(file: &mut File, cancel: &AtomicBool) -> R<Input> {
    let len = file.metadata().map_err(io)?.len();
    let mut offset = 12;
    let mut fmt = Vec::new();
    let mut spans = Vec::new();
    let mut rf_size = None;
    while offset < len {
        checkpoint(cancel)?;
        file.seek(SeekFrom::Start(offset)).map_err(io)?;
        let mut header = [0; 8];
        file.read_exact(&mut header).map_err(io)?;
        let raw = u32::from_le_bytes(header[4..].try_into().unwrap());
        let size = if &header[..4] == b"data" && raw == u32::MAX {
            rf_size.ok_or("RF64 has no data size")?
        } else {
            u64::from(raw)
        };
        let start = offset + 8;
        let end = start
            .checked_add(size)
            .filter(|&n| n <= len)
            .ok_or("Truncated wave chunk")?;
        match &header[..4] {
            b"fmt " => {
                fmt.resize(size.min(40) as usize, 0);
                file.read_exact(&mut fmt).map_err(io)?;
            }
            b"ds64" if size >= 28 => {
                let mut sizes = [0; 16];
                file.read_exact(&mut sizes).map_err(io)?;
                rf_size = Some(u64::from_le_bytes(sizes[8..].try_into().unwrap()));
            }
            b"data" => spans.push((
                start,
                usize::try_from(size).map_err(|_| "Wave data too large")?,
            )),
            _ => (),
        }
        offset = end + (size & 1);
    }
    riff("wav", &fmt, spans, 1, false, file, cancel)
}

impl Layout {
    fn stride(&self) -> usize {
        self.channels * usize::from(self.bits / 8)
    }

    pub fn load(
        self,
        file: &mut File,
        rate: u32,
        tracks: usize,
        video: bool,
        cancel: &AtomicBool,
    ) -> R<Input> {
        if !matches!(
            (self.floating, self.bits),
            (false, 8 | 16 | 24 | 32) | (true, 32 | 64)
        ) {
            return Err("Unsupported PCM depth".into());
        }
        if rate == 0 || self.channels < 2 {
            return Err("Choose a track with left and right channels and a positive rate".into());
        }
        let end = file.metadata().map_err(io)?.len();
        let mut count = 0usize;
        let mut previous = 0;
        for &(pos, len) in &self.spans {
            if pos < previous || len % self.stride() != 0 {
                return Err("Misaligned PCM packet".into());
            }
            previous = pos
                .checked_add(len as u64)
                .filter(|&n| n <= end)
                .ok_or("Truncated PCM packet")?;
            count = count
                .checked_add(len / self.stride())
                .ok_or("PCM sample count overflow")?;
        }
        if count == 0 {
            return Err("The audio stream is empty".into());
        }
        let lease = reserve(
            count,
            self.spans.capacity() as u64 * std::mem::size_of::<(u64, usize)>() as u64,
        )?;
        let mut frames = Vec::new();
        frames.try_reserve_exact(count).map_err(|e| e.to_string())?;
        self.visit(file, cancel, false, |chunk| {
            for raw in chunk.chunks_exact(self.stride()) {
                frames.push(self.decode(raw));
            }
        })?;
        Ok(Input {
            rate,
            channels: self.channels,
            tracks,
            video,
            frames,
            kind: Source::Pcm(self),
            _lease: lease,
        })
    }

    fn visit(
        &self,
        file: &mut File,
        cancel: &AtomicBool,
        write: bool,
        mut process: impl FnMut(&mut [u8]),
    ) -> R<()> {
        let stride = self.stride();
        let mut buffer = vec![0; (65536 / stride).max(1) * stride];
        for &(start, len) in &self.spans {
            let mut pos = start;
            let mut remaining = len;
            file.seek(SeekFrom::Start(pos)).map_err(io)?;
            while remaining > 0 {
                checkpoint(cancel)?;
                let n = remaining.min(buffer.len());
                file.read_exact(&mut buffer[..n]).map_err(io)?;
                process(&mut buffer[..n]);
                if write {
                    file.seek(SeekFrom::Start(pos)).map_err(io)?;
                    file.write_all(&buffer[..n]).map_err(io)?;
                }
                remaining -= n;
                pos += n as u64;
            }
        }
        Ok(())
    }

    fn decode(&self, raw: &[u8]) -> Frame {
        let width = usize::from(self.bits / 8);
        std::array::from_fn(|i| {
            let mut b = [0; 8];
            b[..width].copy_from_slice(&raw[i * width..(i + 1) * width]);
            if self.big_endian {
                b[..width].reverse();
            }
            match (self.floating, self.bits) {
                (true, 64) => f64::from_le_bytes(b),
                (true, _) => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
                (false, 8) => (f64::from(b[0]) - 128.) / 128.,
                (false, _) => {
                    ((i64::from_le_bytes(b) << (64 - self.bits)) as f64) / (1u64 << 63) as f64
                }
            }
        })
    }

    fn store(&self, raw: &mut [u8], pair: Frame) {
        let width = usize::from(self.bits / 8);
        let mut values = pair;
        if !self.floating {
            // Quantize one common side increment so both integer samples
            // remain representable and their sum never changes by even a bit.
            let scale = (1u64 << (self.bits - 1)) as f64;
            let [l, r] = self.decode(raw).map(|v| v * scale);
            // Extensible PCM stores valid bits left-aligned. Keep every
            // increment on that grid, including at either sample limit.
            let step = (1u64 << self.padding) as f64;
            let delta = step
                * ((pair[0] * scale - l) / step).round().clamp(
                    ((-scale - l).max(r - scale + 1.) / step).ceil(),
                    ((scale - 1. - l).min(r + scale) / step).floor(),
                );
            values = [l + delta, r - delta];
        }
        for (channel, v) in values.into_iter().enumerate() {
            let dst = &mut raw[channel * width..(channel + 1) * width];
            match (self.floating, self.bits) {
                (true, 64) => dst.copy_from_slice(&v.to_le_bytes()),
                (true, _) => dst.copy_from_slice(&(v as f32).to_le_bytes()),
                (false, 8) => dst[0] = (v + 128.) as u8,
                (false, _) => dst.copy_from_slice(&(v as i32).to_le_bytes()[..width]),
            }
            if self.big_endian {
                dst.reverse();
            }
        }
    }

    pub fn write(
        &self,
        source: &Path,
        stage: &Path,
        frames: &mut [Frame],
        cancel: &AtomicBool,
    ) -> R<()> {
        let mut file = copy_media(source, stage, cancel)?;
        let checks = if self.format == "mkv" {
            crate::legacy_footage::matroska_sound::pcm_checksums(&mut file, &self.spans, cancel)?
        } else {
            Vec::new()
        };
        let mut cursor = 0;
        self.visit(&mut file, cancel, true, |chunk| {
            for raw in chunk.chunks_exact_mut(self.stride()) {
                self.store(raw, frames[cursor]);
                frames[cursor] = self.decode(raw);
                cursor += 1;
            }
        })?;
        if cursor != frames.len() {
            return Err("Incomplete PCM edit".into());
        }
        for check in checks {
            check.update(&mut file, cancel)?;
        }
        Ok(())
    }
}
