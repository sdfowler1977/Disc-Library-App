//! Owned AAC-LC encoder and PCM helpers for the media pipeline.
//!
//! The encoder is ISO/IEC 14496-3 AAC-LC: 2048-point windowed MDCT, per-SFB
//! scalefactors, non-linear quantization and Huffman scalefactor coding. It
//! produces raw data blocks that the MP4 writer wraps in an `esds` box.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

use super::aac_lc::{encode_aac_lc_frame, encode_aac_lc_frame_with_target_bits};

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
    pub fn new(sample_rate: u32, channels: u16, bitrate_kbps: u32) -> Self {
        Self::with_config(AacEncoderConfig {
            sample_rate,
            channels,
            bitrate_kbps,
        })
    }

    pub fn with_config(cfg: AacEncoderConfig) -> Self {
        let ch = match cfg.channels {
            1 | 2 | 3 | 4 | 5 | 6 | 8 => cfg.channels,
            _ => 2,
        };
        Self {
            sample_rate: if cfg.sample_rate == 0 {
                48_000
            } else {
                cfg.sample_rate
            },
            channels: ch,
            // The configured bitrate passes through: the 64 kbps floor was
            // artificial and silently rewrote every lower choice.
            bitrate_kbps: cfg.bitrate_kbps,
        }
    }

    /// ISO/IEC 14496-3 sampling frequency index (0..=12).
    pub fn freq_index(sample_rate: u32) -> u16 {
        match sample_rate {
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
            _ => 3,
        }
    }

    /// Nearest standard AAC sample rate supported by ISO/IEC 14496-3 ADTS / AudioSpecificConfig.
    pub fn nearest_sample_rate(sample_rate: u32) -> u32 {
        const RATES: [u32; 12] = [
            96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
            8_000,
        ];
        RATES
            .into_iter()
            .min_by_key(|&r| r.abs_diff(sample_rate))
            .unwrap_or(48_000)
    }

    /// ISO/IEC 14496-3 channel configuration code (1..=7).
    pub fn chan_config(channels: u16) -> u16 {
        match channels {
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            5 => 5,
            6 => 6,
            8 => 7,
            _ => 2,
        }
    }

    /// 2-byte ISO 14496-3 AudioSpecificConfig (AAC-LC, 1..=6 or 8 channels).
    pub fn audio_specific_config(&self) -> [u8; 2] {
        let audio_object_type: u16 = 2; // AAC-LC
        let freq_index = Self::freq_index(self.sample_rate);
        let chan_cfg = Self::chan_config(self.channels);
        let word = (audio_object_type << 11) | (freq_index << 7) | (chan_cfg << 3);
        word.to_be_bytes()
    }

    /// Encode interleaved `f32` PCM (`[-1.0, 1.0]`) into AAC-LC access units,
    /// padding the final block plus one 1024-sample overlap flush frame so
    /// every input sample is recovered on decode.
    pub fn encode_pcm_f32(&self, samples: &[f32], start_pts_us: u64) -> Vec<EncodedAudioFrame> {
        let ch = usize::from(self.channels);
        let src_frames = samples.len() / ch;
        let padded_frames = (src_frames + 1024).div_ceil(1024) * 1024;
        let mut i16_buf = vec![0i16; padded_frames * ch];
        for (dst, &s) in i16_buf.iter_mut().zip(samples.iter()) {
            *dst = (f64::from(s.clamp(-1.0, 1.0)) * 32767.0).round() as i16;
        }
        self.encode_pcm(&i16_buf, start_pts_us)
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

        let sr = f64::from(self.sample_rate.max(8_000));
        let nominal_frame_bits = (f64::from(self.bitrate_kbps) * 1000.0 * 1024.0) / sr;
        let mut reservoir_bits = 0.0f64;

        while offset + stride <= pcm_48k.len() {
            let chunk = &pcm_48k[offset..offset + stride];
            let frame_budget = (nominal_frame_bits + reservoir_bits).round().max(64.0) as usize;
            let data = if self.bitrate_kbps > 0 {
                encode_aac_lc_frame_with_target_bits(
                    chunk,
                    &mut prev_pcm,
                    ch,
                    self.sample_rate,
                    frame_budget,
                )
            } else {
                encode_aac_lc_frame(
                    chunk,
                    &mut prev_pcm,
                    ch,
                    self.sample_rate,
                    self.bitrate_kbps,
                )
            };
            let actual_bits = (data.len() * 8) as f64;
            reservoir_bits = (reservoir_bits + nominal_frame_bits - actual_bits)
                .clamp(-nominal_frame_bits * 8.0, nominal_frame_bits * 8.0);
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
        Self {
            encoder,
            pending: Vec::new(),
            previous,
            frame_index: 0,
        }
    }

    pub fn audio_specific_config(&self) -> [u8; 2] {
        self.encoder.audio_specific_config()
    }

    pub fn bitrate_kbps(&self) -> u32 {
        self.encoder.bitrate_kbps
    }

    /// Preserve the overlap state and sample clock across decoded chunks.
    /// Only finish the stream once, after the final chunk of the clip.
    pub fn push_f32(&mut self, samples: &[f32]) -> Vec<EncodedAudioFrame> {
        self.pending.extend(
            samples
                .iter()
                .map(|&s| (f64::from(s.clamp(-1.0, 1.0)) * 32767.0).round() as i16),
        );
        self.push(&[])
    }

    pub fn push(&mut self, samples: &[i16]) -> Vec<EncodedAudioFrame> {
        self.pending.extend_from_slice(samples);
        let stride = 1024 * usize::from(self.encoder.channels);
        let complete = self.pending.len() / stride * stride;
        let mut out = Vec::with_capacity(complete / stride);
        for chunk in self.pending[..complete].chunks_exact(stride) {
            let data = encode_aac_lc_frame(
                chunk,
                &mut self.previous,
                usize::from(self.encoder.channels),
                self.encoder.sample_rate,
                self.encoder.bitrate_kbps,
            );
            let pts_us = self.frame_index * 1024 * 1_000_000 / u64::from(self.encoder.sample_rate);
            out.push(EncodedAudioFrame {
                data,
                pts_us,
                samples_per_channel: 1024,
            });
            self.frame_index += 1;
        }
        self.pending.drain(..complete);
        out
    }

    pub fn finish(&mut self) -> Vec<EncodedAudioFrame> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let stride = 1024 * usize::from(self.encoder.channels);
        self.pending.resize(stride, 0);
        self.push(&[])
    }
}

/// Encode interleaved `f32` PCM (`[-1.0, 1.0]`) into a standalone ISO/IEC 14496-3
/// ADTS AAC-LC bitstream (`.aac`) with 7-byte ADTS frame headers.
pub fn encode_adts_aac(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    bitrate_kbps: u32,
) -> Result<Vec<u8>, String> {
    if samples.is_empty() || channels == 0 {
        return Err("AAC track has no audio samples".into());
    }
    if !matches!(channels, 1 | 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(format!(
            "AAC-LC supports 1, 2, 3, 4, 5, 6, or 8 channels, got {channels}"
        ));
    }
    let rate = AacEncoder::nearest_sample_rate(sample_rate);
    let resampled = if rate != sample_rate {
        disc_library::audio_codecs::resample_f32(samples, channels, sample_rate, rate)
    } else {
        samples.to_vec()
    };
    let min_kbps = 16 * (channels as u32);
    let max_kbps = (288 * (channels as u32)).max(320);
    let br = if bitrate_kbps == 0 {
        (channels as u32) * 96
    } else if (min_kbps..=max_kbps).contains(&bitrate_kbps) {
        bitrate_kbps
    } else {
        return Err(format!(
            "Invalid AAC bitrate_kbps {bitrate_kbps} for {channels}-channel audio: must be between {min_kbps} and {max_kbps} kbps"
        ));
    };
    let enc = AacEncoder::new(rate, channels as u16, br);
    let frames = enc.encode_pcm_f32(&resampled, 0);
    if frames.is_empty() {
        return Err("AAC encoder produced zero frames".into());
    }
    let freq_idx = AacEncoder::freq_index(rate) as u8;
    let chan_cfg = AacEncoder::chan_config(channels as u16) as u8;
    let profile: u8 = 1; // AAC-LC (object type 2 - 1)
    let mut out = Vec::with_capacity(frames.iter().map(|f| f.data.len() + 7).sum());
    for frame in frames {
        let total_len = frame.data.len() + 7;
        if total_len > 0x1FFF {
            return Err("AAC ADTS frame exceeds 13-bit length limit".into());
        }
        let header = [
            0xFF,
            0xF1, // MPEG-4, layer 0, no CRC
            (profile << 6) | ((freq_idx & 0x0F) << 2) | ((chan_cfg >> 2) & 0x01),
            ((chan_cfg & 0x03) << 6) | (((total_len >> 11) & 0x03) as u8),
            ((total_len >> 3) & 0xFF) as u8,
            (((total_len & 0x07) << 5) as u8) | 0x1F,
            0xFC, // buffer fullness 0x7FF, 0 extra raw data blocks
        ];
        out.extend_from_slice(&header);
        out.extend_from_slice(&frame.data);
    }
    Ok(out)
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
        });
        assert_eq!(enc.bitrate_kbps, 32);
        // Any positive bitrate is honoured.
        let enc = AacEncoder::with_config(AacEncoderConfig {
            sample_rate: 48_000,
            channels: 2,
            bitrate_kbps: 1,
        });
        assert_eq!(enc.bitrate_kbps, 1);
    }
}
