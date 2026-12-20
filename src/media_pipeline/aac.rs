//! Owned AAC-LC encoder and PCM helpers for the media pipeline.
//!
//! The encoder is ISO/IEC 14496-3 AAC-LC: 2048-point windowed MDCT, per-SFB
//! scalefactors, non-linear quantization and Huffman scalefactor coding. It
//! produces raw data blocks that the MP4 writer wraps in an `esds` box.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

use super::aac_lc::encode_aac_lc_frame;

pub fn resample_pcm_i16(src: &[i16], channels: usize, src_rate: u32, dst_rate: u32) -> Vec<i16> {
    let ch = channels.max(1);
    if src.len() < ch || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return src.to_vec();
    }
    let src_frames = src.len() / ch;
    let dst_frames = (((src_frames as u64) * u64::from(dst_rate) + u64::from(src_rate / 2))
        / u64::from(src_rate))
    .max(1) as usize;
    let mut out = Vec::with_capacity(dst_frames * ch);
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = pos - idx as f64;
        for c in 0..ch {
            let a = f64::from(src[idx * ch + c]);
            let b = f64::from(src[next * ch + c]);
            let sample = a * (1.0 - frac) + b * frac;
            out.push(
                sample
                    .round()
                    .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16,
            );
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct EncodedAudioFrame {
    pub data: Vec<u8>,
    pub pts_us: u64,
    pub samples_per_channel: u32,
}

/// Audio codec mode for muxed tracks (owned AAC-LC encode or bit-exact AC-3 passthrough).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioCodecKind {
    AacLc,
    Ac3Passthrough,
}

/// Configuration for AacEncoder driven by 0.4.41 settings (no hardcoded bitrate/channels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AacEncoderConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub bitrate_kbps: u32,
}

impl Default for AacEncoderConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
            bitrate_kbps: 192,
        }
    }
}

/// Wrap raw AC-3 syncframes as bit-exact passthrough EncodedAudioFrames (1536 samples/frame at 48 kHz).
pub fn wrap_ac3_passthrough(
    raw_ac3_frames: &[Vec<u8>],
    sample_rate: u32,
    start_pts_us: u64,
) -> Vec<EncodedAudioFrame> {
    let sr = u64::from(sample_rate.max(1));
    raw_ac3_frames
        .iter()
        .enumerate()
        .map(|(idx, data)| EncodedAudioFrame {
            data: data.clone(),
            pts_us: start_pts_us + (idx as u64 * 1536 * 1_000_000) / sr,
            samples_per_channel: 1536,
        })
        .collect()
}

/// Owned AAC-LC encoder producing ISO/IEC 14496-3 raw data blocks (mono, stereo, or 5.1)
/// with 2048-point windowed MDCT, per-SFB scalefactors, non-linear quantization, and Huffman coding.
pub struct AacEncoder {
    pub sample_rate: u32,
    pub channels: u16,
    pub bitrate_kbps: u32,
}

impl AacEncoder {
    pub fn new(sample_rate: u32, channels: u16, bitrate_kbps: u32) -> Result<Self, String> {
        Self::with_config(AacEncoderConfig {
            sample_rate,
            channels,
            bitrate_kbps,
        })
    }

    pub fn with_config(cfg: AacEncoderConfig) -> Result<Self, String> {
        if !matches!(
            cfg.sample_rate,
            96_000
                | 88_200
                | 64_000
                | 48_000
                | 44_100
                | 32_000
                | 24_000
                | 22_050
                | 16_000
                | 12_000
                | 11_025
                | 8_000
                | 7_350
        ) {
            return Err(format!(
                "unsupported AAC-LC sampling rate: {}",
                cfg.sample_rate
            ));
        }
        if !matches!(cfg.channels, 1 | 2 | 6) {
            return Err(format!(
                "unsupported AAC-LC channel count: {}",
                cfg.channels
            ));
        }
        let ch = match cfg.channels {
            1 => 1,
            6 => 6,
            _ => 2,
        };
        Ok(Self {
            sample_rate: cfg.sample_rate,
            channels: ch,
            // The configured bitrate passes through: the 64 kbps floor was
            // artificial and silently rewrote every lower choice.
            bitrate_kbps: cfg.bitrate_kbps,
        })
    }

    /// 2-byte ISO 14496-3 AudioSpecificConfig (AAC-LC, mono/stereo/5.1).
    pub fn audio_specific_config(&self) -> [u8; 2] {
        let audio_object_type: u16 = 2; // AAC-LC
        let freq_index: u16 = match self.sample_rate {
            96_000 => 0,
            88_200 => 1,
            64_000 => 2,
            48_000 => 3,
            44_100 => 4,
            32_000 => 5,
            24_000 => 6,
            22_050 => 7,
            16_000 => 8,
            12_000 => 9,
            11_025 => 10,
            8_000 => 11,
            7_350 => 12,
            _ => unreachable!("validated at construction"),
        };
        let chan_cfg: u16 = match self.channels {
            1 => 1,
            6 => 6,
            _ => 2,
        };
        let word = (audio_object_type << 11) | (freq_index << 7) | (chan_cfg << 3);
        word.to_be_bytes()
    }

    /// Encode interleaved PCM samples (chunks of 1024 samples/channel) into real AAC-LC frames.
    pub fn encode_pcm(&self, pcm_48k: &[i16], start_pts_us: u64) -> Vec<EncodedAudioFrame> {
        let ch = usize::from(self.channels);
        let frame_samples = 1024usize;
        let stride = frame_samples * ch;
        let mut frames = Vec::new();
        let mut offset = 0usize;
        let mut frame_idx = 0u64;
        let mut prev_pcm = vec![[0.0f64; 1024]; ch];

        while offset + stride <= pcm_48k.len() {
            let chunk = &pcm_48k[offset..offset + stride];
            let data = encode_aac_lc_frame(
                chunk,
                &mut prev_pcm,
                ch,
                self.sample_rate,
                self.bitrate_kbps,
            );
            let pts_us =
                start_pts_us + (frame_idx * 1024 * 1_000_000) / u64::from(self.sample_rate);
            frames.push(EncodedAudioFrame {
                data,
                pts_us,
                samples_per_channel: 1024,
            });
            offset += stride;
            frame_idx += 1;
        }
        frames
    }
}

/// AAC encoder state retained across independently supplied PCM chunks.
pub struct AacPcmStream {
    encoder: AacEncoder,
    pending: Vec<i16>,
    previous: Vec<[f64; 1024]>,
    frame_index: u64,
}

impl AacPcmStream {
    pub fn new(encoder: AacEncoder) -> Self {
        let previous = vec![[0.0; 1024]; usize::from(encoder.channels)];
        Self { encoder, pending: Vec::new(), previous, frame_index: 0 }
    }

    pub fn push(&mut self, samples: &[i16]) -> Vec<EncodedAudioFrame> {
        self.pending.extend_from_slice(samples);
        let stride = 1024 * usize::from(self.encoder.channels);
        let complete = self.pending.len() / stride * stride;
        let mut out = Vec::with_capacity(complete / stride);
        for chunk in self.pending[..complete].chunks_exact(stride) {
            let data = encode_aac_lc_frame(chunk, &mut self.previous,
                usize::from(self.encoder.channels), self.encoder.sample_rate, self.encoder.bitrate_kbps);
            let pts_us = self.frame_index * 1024 * 1_000_000 / u64::from(self.encoder.sample_rate);
            out.push(EncodedAudioFrame { data, pts_us, samples_per_channel: 1024 });
            self.frame_index += 1;
        }
        self.pending.drain(..complete);
        out
    }

    pub fn finish(&mut self) -> Vec<EncodedAudioFrame> {
        if self.pending.is_empty() { return Vec::new(); }
        let stride = 1024 * usize::from(self.encoder.channels);
        self.pending.resize(stride, 0);
        self.push(&[])
    }
}

#[cfg(test)]
mod bitrate_floor_tests {
    use super::AacEncoder;
    use super::AacEncoderConfig;

    #[test]
    fn configured_bitrate_has_no_silent_floor() {
        // The old config silently raised any bitrate below 64 kbps to 64.
        let enc = AacEncoder::with_config(AacEncoderConfig {
            sample_rate: 48_000,
            channels: 2,
            bitrate_kbps: 32,
        })
        .unwrap();
        assert_eq!(enc.bitrate_kbps, 32);
        // Any positive bitrate is honoured.
        let enc = AacEncoder::with_config(AacEncoderConfig {
            sample_rate: 48_000,
            channels: 2,
            bitrate_kbps: 1,
        })
        .unwrap();
        assert_eq!(enc.bitrate_kbps, 1);
    }

    #[test]
    fn unsupported_rate_and_channel_are_errors() {
        assert!(AacEncoder::new(40_000, 1, 128).is_err());
        assert!(AacEncoder::new(48_000, 3, 128).is_err());
    }
}
