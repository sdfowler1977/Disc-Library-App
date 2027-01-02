// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Incremental multichannel, configurable-rate output. The caller owns staging
//! and publication.

use crate::container_recording::FlacFile;
use crate::media_pipeline::aac::{AacEncoder, AacPcmStream, EncodedAudioFrame};
use disc_os_ffi::pipewire_audio::{channel_map_wave_mask, MAX_AUDIO_CHANNELS};
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};

const AAC_FRAMES: usize = 1024;
// ISO/IEC 14496-3 sampling frequencies supported by ADTS headers.
pub(super) const AAC_SAMPLE_RATES: [u32; 13] = [
    7_350, 8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200,
    96_000,
];
pub(super) const AAC_CHANNELS: [u16; 7] = [1, 2, 3, 4, 5, 6, 8];
pub(super) const FLAC_MAX_SAMPLE_RATE: u32 = 655_350;
pub(super) const FLAC_MAX_CHANNELS: u16 = 8;
pub(super) const AAC_GLOBAL_MIN_KBPS: u32 = 16;
pub(super) const AAC_GLOBAL_MAX_KBPS: u32 = 4_608;

/// KSDATAFORMAT_SUBTYPE_PCM `{00000001-0000-0010-8000-00aa00389b71}`
const WAVE_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT `{00000003-0000-0010-8000-00aa00389b71}`
const WAVE_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// ISO/IEC 14496-3 AAC-LC bitrate range `(min_kbps, max_kbps)` for a given
/// sample rate and channel count.
pub(super) fn aac_bitrate_bounds(sample_rate: u32, channels: u16) -> (u32, u32) {
    // ISO/IEC 14496-3 limits an AAC-LC raw_data_block to 6144 bits per channel.
    let block_bits = (6144u64 * u64::from(channels)).min(8184 * 8);
    let max_kbps = ((block_bits * u64::from(sample_rate)) / (AAC_FRAMES as u64 * 1000))
        .max(1) as u32;
    let min_kbps = (16u32.saturating_mul(u32::from(channels))).min(max_kbps).max(16);
    (min_kbps, max_kbps)
}

pub(super) fn default_aac_bitrate_kbps(sample_rate: u32, channels: u16) -> u32 {
    let (min_kbps, max_kbps) = aac_bitrate_bounds(sample_rate, channels);
    let preferred = if channels <= 2 {
        192
    } else {
        96u32.saturating_mul(u32::from(channels))
    };
    preferred.clamp(min_kbps, max_kbps)
}

pub(super) fn validate_format_compatibility(
    format: &str,
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
) -> Result<(), String> {
    if sample_rate == 0 {
        return Err("sample_rate must be greater than zero.".into());
    }
    if !(1..=MAX_AUDIO_CHANNELS).contains(&channels) {
        return Err(format!(
            "channels must be between 1 and {MAX_AUDIO_CHANNELS}."
        ));
    }
    match format {
        "wav" => {
            if !matches!(bit_depth, 16 | 24 | 32) {
                return Err("Recording bit depth must be 16, 24 or 32.".into());
            }
            let bytes_per_sample = u64::from(bit_depth / 8);
            if u64::from(sample_rate)
                .checked_mul(u64::from(channels).saturating_mul(bytes_per_sample))
                .is_none_or(|b| b > u64::from(u32::MAX))
            {
                return Err("WAV byte rate exceeds 32-bit RIFF/RF64 fmt header range.".into());
            }
            Ok(())
        }
        "flac" => {
            if channels > FLAC_MAX_CHANNELS {
                return Err(format!(
                    "FLAC supports 1 to {FLAC_MAX_CHANNELS} channels (got {channels}). Use wav for more than {FLAC_MAX_CHANNELS} channels."
                ));
            }
            if sample_rate > FLAC_MAX_SAMPLE_RATE {
                return Err(format!(
                    "FLAC supports sample rates up to {FLAC_MAX_SAMPLE_RATE} Hz (got {sample_rate} Hz)."
                ));
            }
            Ok(())
        }
        "aac" => {
            if !AAC_CHANNELS.contains(&channels) {
                return Err(format!(
                    "AAC-LC supports 1, 2, 3, 4, 5, 6 or 8 channels (got {channels}). Use wav or flac for this channel count."
                ));
            }
            if !AAC_SAMPLE_RATES.contains(&sample_rate) {
                return Err(format!(
                    "AAC-LC ADTS does not support {sample_rate} Hz. Choose one of 7350, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200 or 96000 Hz, or use wav/flac."
                ));
            }
            Ok(())
        }
        _ => Err(format!("Unsupported audio format {format:?}.")),
    }
}

pub(super) struct Encoder {
    sink: Sink,
    sample_rate: u32,
    channels: u16,
    channel_mask: u32,
    // None after a failed write. A caller cannot publish a partially written stream.
    samples: Option<u64>,
}

enum Sink {
    Wave { file: File, depth: u16 },
    Flac(FlacFile),
    Aac { file: File, stream: AacPcmStream },
}

fn recording_error(error: io::Error) -> String {
    format!("The audio recording could not be written: {error}")
}

impl Encoder {
    pub(super) fn new(
        mut file: File,
        format: &str,
        sample_rate: u32,
        channels: u16,
        channel_map: &[String],
        bit_depth: u16,
        bitrate_kbps: u32,
    ) -> Result<Self, String> {
        validate_format_compatibility(format, sample_rate, channels, bit_depth)?;
        if file.metadata().map_err(recording_error)?.len() != 0 {
            return Err("The recording needs an empty staging file.".into());
        }
        file.rewind().map_err(recording_error)?;
        let channel_mask = channel_map_wave_mask(channel_map);
        let sink = match format {
            "wav" | "flac" if !matches!(bit_depth, 16 | 24 | 32) => {
                return Err("Recording bit depth must be 16, 24 or 32.".into());
            }
            "wav" => {
                file.write_all(
                    &wave_header(sample_rate, channels, channel_mask, bit_depth, 0)
                        .map_err(recording_error)?,
                )
                .map_err(recording_error)?;
                Sink::Wave {
                    file,
                    depth: bit_depth,
                }
            }
            "flac" => Sink::Flac(
                FlacFile::new_with_channel_mask(
                    file,
                    sample_rate,
                    usize::from(channels),
                    bit_depth,
                    channel_mask,
                )
                .map_err(recording_error)?,
            ),
            "aac" => {
                let (min_kbps, max_kbps) = aac_bitrate_bounds(sample_rate, channels);
                if !(min_kbps..=max_kbps).contains(&bitrate_kbps) {
                    return Err(format!(
                        "AAC bitrate_kbps must be between {min_kbps} and {max_kbps} kbps for {sample_rate} Hz {channels}-channel AAC-LC (6144 bits per channel per block)."
                    ));
                }
                Sink::Aac {
                    file,
                    stream: AacPcmStream::new(AacEncoder::new(sample_rate, channels, bitrate_kbps)),
                }
            }
            _ => return Err(format!("Unsupported audio format {format:?}.")),
        };
        Ok(Self {
            sink,
            sample_rate,
            channels,
            channel_mask,
            samples: Some(0),
        })
    }

    pub(super) fn write(&mut self, samples: &[f32]) -> Result<(), String> {
        let count = self
            .samples
            .take()
            .ok_or("The recording already failed.")?
            .checked_add(samples.len() as u64)
            .ok_or("Audio sample count overflow.")?;
        if !samples.iter().all(|sample| sample.is_finite()) {
            return Err("The audio stream contains a non-finite sample.".into());
        }
        let block_samples = AAC_FRAMES * usize::from(self.channels);
        let sample_rate = self.sample_rate;
        let channels = self.channels;
        // Even a large upstream drain only needs one codec block of scratch space.
        // A partial channel group at the end of a drain pairs with the next drain.
        for block in samples.chunks(block_samples) {
            match &mut self.sink {
                Sink::Wave { file, depth } => write_wave(file, *depth, block),
                Sink::Flac(file) => file.write(block),
                Sink::Aac { file, stream } => {
                    let mut pcm = Vec::with_capacity(block.len());
                    for &value in block {
                        pcm.push((value * 32768.0).round() as i16);
                    }
                    write_adts(file, sample_rate, channels, stream.push(&pcm))
                }
            }
            .map_err(recording_error)?;
        }
        self.samples = Some(count);
        Ok(())
    }

    pub(super) fn finish(self) -> Result<File, String> {
        let count = self
            .samples
            .ok_or("The recording failed before it could be finalized.")?;
        if count == 0 || count % u64::from(self.channels) != 0 {
            return Err("The recording is empty or ends with an incomplete audio frame.".into());
        }
        let frames = count / u64::from(self.channels);
        let sample_rate = self.sample_rate;
        let channels = self.channels;
        let channel_mask = self.channel_mask;
        let mut file = match self.sink {
            Sink::Wave { mut file, depth } => {
                let header = wave_header(sample_rate, channels, channel_mask, depth, frames)
                    .map_err(recording_error)?;
                file.rewind().map_err(recording_error)?;
                file.write_all(&header).map_err(recording_error)?;
                file
            }
            Sink::Flac(file) => file.finish().map_err(recording_error)?,
            Sink::Aac {
                mut file,
                mut stream,
            } => {
                write_adts(&mut file, sample_rate, channels, stream.finish())
                    .map_err(recording_error)?;
                // Flush the overlapping transform even for an exact multiple of 1024.
                let flush = vec![0i16; AAC_FRAMES * usize::from(channels)];
                write_adts(&mut file, sample_rate, channels, stream.push(&flush))
                    .map_err(recording_error)?;
                file
            }
        };
        file.flush().map_err(recording_error)?;
        file.seek(SeekFrom::End(0)).map_err(recording_error)?;
        Ok(file)
    }
}

fn write_adts(
    file: &mut File,
    sample_rate: u32,
    channels: u16,
    frames: Vec<EncodedAudioFrame>,
) -> io::Result<()> {
    let max_block_bits = 6144 * usize::from(channels);
    let frequency = AacEncoder::freq_index(sample_rate) as u8;
    let chan_cfg = AacEncoder::chan_config(channels) as u8;
    for frame in frames {
        let len = frame.data.len() + 7;
        if frame.data.is_empty() || len > 0x1fff || frame.data.len() * 8 > max_block_bits {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid AAC-LC frame length.",
            ));
        }
        file.write_all(&[
            0xff,
            0xf1, // MPEG-4, protection_absent
            (1 << 6) | (frequency << 2) | (chan_cfg >> 2),
            (chan_cfg << 6) | (len >> 11) as u8,
            (len >> 3) as u8,
            ((len as u8) << 5) | 0x1f,
            0xfc,
        ])?;
        file.write_all(&frame.data)?;
    }
    Ok(())
}

fn write_wave(file: &mut File, depth: u16, samples: &[f32]) -> io::Result<()> {
    let width = usize::from(depth / 8);
    let mut payload = vec![0u8; samples.len() * width];
    for (dst, &value) in payload.chunks_exact_mut(width).zip(samples) {
        match depth {
            16 => dst.copy_from_slice(&((value * 32768.0).round() as i16).to_le_bytes()),
            24 => {
                let sample = (value * 8_388_608.0)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i32;
                dst.copy_from_slice(&sample.to_le_bytes()[..3]);
            }
            _ => dst.copy_from_slice(&value.to_le_bytes()),
        }
    }
    file.write_all(&payload)
}

fn wave_header(
    sample_rate: u32,
    channels: u16,
    channel_mask: u32,
    depth: u16,
    frames: u64,
) -> io::Result<Vec<u8>> {
    let float = depth == 32;
    let extensible = channels > 2;
    let align = channels
        .checked_mul(depth / 8)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV block align overflow."))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(align))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV byte rate overflow."))?;
    let fmt_size: u32 = if extensible { 40 } else { 18 };
    // RIFF(12) + ds64/JUNK(36) + fmt(8 + fmt_size) + optional fact(12) + data(8)
    let header_len: u64 = 12 + 36 + 8 + u64::from(fmt_size) + if float { 12 } else { 0 } + 8;
    let overflow = || io::Error::new(io::ErrorKind::InvalidInput, "RF64 file size overflow.");
    let data_size = frames.checked_mul(u64::from(align)).ok_or_else(overflow)?;
    let file_size = data_size.checked_add(header_len).ok_or_else(overflow)?;
    let riff_size = file_size - 8;
    let large = riff_size > u64::from(u32::MAX);
    let mut out = Vec::with_capacity(header_len as usize);
    out.extend_from_slice(if large { b"RF64" } else { b"RIFF" });
    out.extend_from_slice(&u32::try_from(riff_size).unwrap_or(u32::MAX).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    // Reserve exactly the size of ds64 up front. Promotion never moves PCM.
    if large {
        out.extend_from_slice(b"ds64");
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(&data_size.to_le_bytes());
        out.extend_from_slice(&frames.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    } else {
        out.extend_from_slice(b"JUNK");
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&[0; 28]);
    }
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_size.to_le_bytes());
    let format_tag: u16 = if extensible {
        0xFFFE
    } else if float {
        3
    } else {
        1
    };
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&depth.to_le_bytes());
    if extensible {
        out.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        out.extend_from_slice(&depth.to_le_bytes()); // wValidBitsPerSample
        out.extend_from_slice(&channel_mask.to_le_bytes()); // dwChannelMask
        out.extend_from_slice(if float {
            &WAVE_SUBTYPE_IEEE_FLOAT
        } else {
            &WAVE_SUBTYPE_PCM
        });
    } else {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    if float {
        out.extend_from_slice(b"fact");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&u32::try_from(frames).unwrap_or(u32::MAX).to_le_bytes());
    }
    out.extend_from_slice(b"data");
    let size = if large { u32::MAX } else { data_size as u32 };
    out.extend_from_slice(&size.to_le_bytes());
    Ok(out)
}

