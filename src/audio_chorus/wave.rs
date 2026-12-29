// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Keep the source PCM representation and the chunks used for playback,
//! including speaker positions, sample loops and cue points.
use super::{check_cancel, R};
use crate::audio_mastering::Soundtrack;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

pub(super) struct Source {
    bytes: Vec<u8>,
    data: std::ops::Range<usize>,
    stride: usize,
    valid_bits: u16,
}

fn word(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

impl Source {
    pub fn read(path: &Path, track: &mut Soundtrack) -> R<Option<Self>> {
        let mut header = [0; 12];
        if File::open(path)
            .and_then(|mut file| file.read_exact(&mut header))
            .is_err()
            || !matches!(&header[..4], b"RIFF" | b"RF64")
            || &header[8..] != b"WAVE"
        {
            return Ok(None);
        }
        let mut bytes = crate::conversion_resources::read(path)?;
        let mut offset = 12;
        let mut extended_size = None;
        let mut data = None;
        let mut stride = 0;
        let mut valid_bits = 0;
        while offset + 8 <= bytes.len() {
            let start = offset + 8;
            let tag: [u8; 4] = bytes[offset..offset + 4].try_into().unwrap();
            let length = u32::from_le_bytes(bytes[offset + 4..start].try_into().unwrap());
            let size = if &tag == b"data" && length == u32::MAX {
                extended_size.ok_or("Missing RF64 data size")?
            } else {
                length as usize
            };
            let end = start.checked_add(size).ok_or("Wave chunk size overflow")?;
            let chunk = bytes.get(start..end).ok_or("Truncated wave chunk")?;
            match &tag {
                b"ds64" if chunk.len() >= 28 => {
                    extended_size = Some(
                        usize::try_from(u64::from_le_bytes(chunk[8..16].try_into().unwrap()))
                            .map_err(|_| "RF64 audio exceeds addressable memory")?,
                    );
                }
                b"fmt " if chunk.len() >= 16 => {
                    let bits = word(&chunk[14..]);
                    stride = usize::from(bits / 8);
                    valid_bits =
                        if word(chunk) == 0xfffe && chunk.len() >= 40 && word(&chunk[18..]) > 0 {
                            word(&chunk[18..])
                        } else {
                            bits
                        };
                    if word(&chunk[12..]) as usize != stride * track.channels
                        || valid_bits > bits
                        || chunk[4..8] == [0; 4]
                    {
                        return Err("Invalid wave sample layout".into());
                    }
                }
                b"data" if data.is_none() => data = Some(start..end),
                b"data" => {
                    return Err("Multiple wave data chunks cannot be edited as one track".into())
                }
                b"fact" | b"smpl" | b"cue " | b"plst" | b"inst" => {}
                b"LIST" if chunk.starts_with(b"adtl") => {}
                _ => {
                    // Leave RF64 offsets intact without copying origin tags.
                    bytes[offset..offset + 4].copy_from_slice(b"JUNK");
                    bytes[start..end].fill(0);
                }
            }
            offset = end + size % 2;
        }
        let data = data.ok_or("Missing wave audio")?;
        if stride == 0 || track.samples.len().checked_mul(stride) != Some(data.len()) {
            return Err("Partial audio frame in wave data".into());
        }
        // The shared decoder provides exact float64 input. Retain all integer
        // bits too when the original PCM exceeds the float32 significand.
        if !track.source_pcm_float && stride == 4 {
            track.source_f64_samples = Some(
                bytes[data.clone()]
                    .chunks_exact(4)
                    .map(|b| f64::from(i32::from_le_bytes(b.try_into().unwrap())) / 2147483648.0)
                    .collect(),
            );
        }
        Ok(Some(Self {
            bytes,
            data,
            stride,
            valid_bits,
        }))
    }

    pub fn write(mut self, path: &Path, track: &Soundtrack, cancel: Option<&AtomicBool>) -> R<()> {
        for (i, sample) in self.bytes[self.data]
            .chunks_exact_mut(self.stride)
            .enumerate()
        {
            if i % 4096 == 0 {
                check_cancel(cancel)?;
            }
            let value = track
                .source_f64_samples
                .as_ref()
                .map_or_else(|| f64::from(track.samples[i]), |exact| exact[i]);
            if track.source_pcm_float {
                if self.stride == 8 {
                    sample.copy_from_slice(&value.to_le_bytes());
                } else {
                    sample.copy_from_slice(&(value as f32).to_le_bytes());
                }
            } else {
                let scale = (1u64 << (self.valid_bits - 1)) as f64;
                let pcm = (value * scale).round().clamp(-scale, scale - 1.0) as i32;
                let aligned = pcm << (self.stride * 8 - usize::from(self.valid_bits));
                if self.stride == 1 {
                    sample[0] = (aligned + 128) as u8;
                } else {
                    sample.copy_from_slice(&aligned.to_le_bytes()[..self.stride]);
                }
            }
        }
        let mut out = File::create_new(path).map_err(|e| e.to_string())?;
        crate::conversion_resources::write(&mut out, &self.bytes)?;
        out.flush().map_err(|e| e.to_string())
    }
}
