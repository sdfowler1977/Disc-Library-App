//! Owned AAC-LC encoder and PCM helpers for the M4A writer.
//!
//! The encoder is ISO/IEC 14496-3 AAC-LC: 2048-point windowed MDCT, per-SFB
//! scalefactors, non-linear quantization and Huffman scalefactor coding. It
//! produces raw data blocks that the MP4 writer wraps in an `esds` box.

use super::aac_lc::encode_aac_lc_frame;

#[derive(Debug, Clone)]
pub struct EncodedAudioFrame {
    pub data: Vec<u8>,
    pub samples_per_channel: u32,
}

/// Configuration for AacEncoder driven by caller-supplied audio settings (no hardcoded bitrate/channels).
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
            1 => 1,
            6 => 6,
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
}

/// AAC encoder state retained across independently supplied PCM chunks.
pub struct AacPcmStream {
    encoder: AacEncoder,
    pending: Vec<i16>,
    previous: Vec<[f64; 1024]>,
}

impl AacPcmStream {
    pub fn new(encoder: AacEncoder) -> Self {
        let previous = vec![[0.0; 1024]; usize::from(encoder.channels)];
        Self {
            encoder,
            pending: Vec::new(),
            previous,
        }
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
            out.push(EncodedAudioFrame {
                data,
                samples_per_channel: 1024,
            });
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
