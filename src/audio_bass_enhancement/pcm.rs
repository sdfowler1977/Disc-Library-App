//! Equal-width edits of interleaved RIFF audio. Keep the original format
//! chunk, speaker mask, markers, timing, padding and chunk offsets intact.

use super::{check_cancel, Render, R};
use crate::{audio_mastering, conversion_resources};
use std::io::Write;
use std::ops::Range;
use std::path::Path;

struct Pcm {
    code: u16,
    rate: u32,
    channels: usize,
    bits: u16,
    valid_bits: u16,
}

impl Pcm {
    fn decode(&self, b: &[u8]) -> f64 {
        match (self.code, self.bits) {
            (1, 8) => (f64::from(b[0]) - 128.0) / 128.0,
            (1, 16) => f64::from(i16::from_le_bytes(b.try_into().unwrap())) / 32768.0,
            (1, 24) => f64::from(i32::from_le_bytes([0, b[0], b[1], b[2]])) / 2147483648.0,
            (1, 32) => f64::from(i32::from_le_bytes(b.try_into().unwrap())) / 2147483648.0,
            (3, 32) => f64::from(f32::from_le_bytes(b.try_into().unwrap())),
            (3, 64) => f64::from_le_bytes(b.try_into().unwrap()),
            _ => unreachable!(),
        }
    }

    fn encode(&self, x: f64, dst: &mut [u8]) -> R<()> {
        if self.code == 1 {
            let scale = 1i64 << (self.valid_bits - 1);
            // Extensible integer samples are left-aligned inside their container.
            let sample = ((x * scale as f64).round() as i64).clamp(-scale, scale - 1)
                << (self.bits - self.valid_bits);
            if self.bits == 8 {
                dst[0] = (sample + 128) as u8;
            } else {
                dst.copy_from_slice(&sample.to_le_bytes()[..dst.len()]);
            }
        } else if self.bits == 64 {
            dst.copy_from_slice(&x.to_le_bytes());
        } else {
            if !(x as f32).is_finite() {
                return Err("Output exceeds float32 precision".into());
            }
            dst.copy_from_slice(&(x as f32).to_le_bytes());
        }
        Ok(())
    }
}

impl Render<'_> {
    pub(super) fn matroska_pcm(
        &mut self,
        index: usize,
        track: &crate::media_pipeline::mkv::MkvDemuxTrack,
        bytes: &mut [u8],
    ) -> R<()> {
        let spans =
            crate::media_pipeline::mkv::soundtrack::pcm_spans(bytes, track.track_number, || {
                check_cancel(self.cancel)
            })?;
        let fmt = Pcm {
            code: if track.codec_id == "A_PCM/FLOAT/IEEE" {
                3
            } else {
                1
            },
            rate: track.sample_rate,
            channels: usize::from(track.channels),
            bits: track.bit_depth,
            valid_bits: track.bit_depth,
        };
        let endian = |data: &mut [u8]| {
            if track.codec_id == "A_PCM/INT/BIG" && track.bit_depth >= 16 {
                for span in &spans {
                    for word in
                        data[span.clone()].chunks_exact_mut(usize::from(track.bit_depth / 8))
                    {
                        word.reverse();
                    }
                }
            }
        };
        endian(bytes);
        self.edit_pcm(index, fmt, bytes, &spans)?;
        endian(bytes);
        Ok(())
    }

    fn edit_pcm(
        &mut self,
        index: usize,
        fmt: Pcm,
        bytes: &mut [u8],
        spans: &[Range<usize>],
    ) -> R<()> {
        if !matches!((fmt.code, fmt.bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64))
            || fmt.channels == 0
            || fmt.valid_bits == 0
            || fmt.valid_bits > fmt.bits
            || fmt.rate == 0
        {
            return Err("Expected integer or floating-point PCM audio".into());
        }
        let stride = usize::from(fmt.bits / 8);
        let mut samples = Vec::new();
        for span in spans {
            check_cancel(self.cancel)?;
            let data = bytes.get(span.clone()).ok_or("Truncated audio")?;
            if data.len() % (fmt.channels * stride) != 0 {
                return Err("Partial PCM sample frame".into());
            }
            let count = samples
                .len()
                .checked_add(data.len() / stride)
                .ok_or("PCM size overflow")?;
            self.job.ensure(
                self.resident
                    .saturating_add((count as u64).saturating_mul(8)),
            )?;
            samples
                .try_reserve(data.len() / stride)
                .map_err(|e| e.to_string())?;
            samples.extend(data.chunks_exact(stride).map(|b| fmt.decode(b)));
        }
        self.resident = self
            .resident
            .max(bytes.len() as u64 + samples.len() as u64 * 8);
        self.process(index, &mut samples, fmt.channels, fmt.rate)?;
        let mut values = samples.into_iter();
        for span in spans {
            check_cancel(self.cancel)?;
            for b in bytes[span.clone()].chunks_exact_mut(stride) {
                fmt.encode(values.next().unwrap(), b)?;
            }
        }
        Ok(())
    }

    fn write_pcm(&self, path: &Path, data: &[u8]) -> R<()> {
        let mut output =
            disc_os_ffi::fs::create_exclusive_output(path).map_err(|e| e.to_string())?;
        for block in data.chunks(self.job.schedule.io_bytes) {
            check_cancel(self.cancel)?;
            output.write_all(block).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub(super) fn wave(&mut self, source: &Path, dest: Option<&Path>) -> R<()> {
        self.check_tracks(1)?;
        let mut bytes = conversion_resources::read(source)?;
        let wave = audio_mastering::wave_payload(&bytes)?;
        let fmt = Pcm {
            code: wave.code,
            rate: wave.rate,
            channels: wave.channels,
            bits: wave.bits,
            valid_bits: if wave.valid_bits == 0 {
                wave.bits
            } else {
                wave.valid_bits
            },
        };
        self.edit_pcm(0, fmt, &mut bytes, &wave.data)?;
        if let Some(output) = dest {
            self.write_pcm(output, &bytes)?;
        }
        Ok(())
    }

    pub(super) fn avi(&mut self, source: &Path, dest: Option<&Path>) -> R<()> {
        if self.bitrate != 0
            || dest.is_some_and(|path| {
                !path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("avi"))
            })
        {
            return Err("PCM AVI requires an .avi output without bitrate_kbps".into());
        }
        let (video, tracks) = crate::legacy_footage::avi_audio_chunks(source)?;
        self.video = video;
        self.check_tracks(tracks.len())?;
        let mut bytes = conversion_resources::read(source)?;
        for (index, track) in tracks.iter().enumerate() {
            if !self.selected(index) {
                continue;
            }
            let (code, channels, rate, bits, _) = audio_mastering::parse_format(&track.format)?;
            self.edit_pcm(
                index,
                Pcm {
                    code,
                    channels,
                    rate,
                    bits,
                    valid_bits: bits,
                },
                &mut bytes,
                &track.chunks,
            )?;
        }
        if let Some(output) = dest {
            self.write_pcm(output, &bytes)?;
        }
        Ok(())
    }
}
