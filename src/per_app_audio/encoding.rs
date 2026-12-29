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
    let max_kbps =
        ((block_bits * u64::from(sample_rate)) / (AAC_FRAMES as u64 * 1000)).max(1) as u32;
    let min_kbps = (16u32.saturating_mul(u32::from(channels)))
        .min(max_kbps)
        .max(16);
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

#[cfg(test)]
mod tests {
    use super::*;
    use disc_os_ffi::pipewire_audio::default_channel_map;
    use std::io::Read;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const RATE: u32 = 48_000;
    const STEREO_BLOCK: usize = AAC_FRAMES * 2;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> (Self, File) {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "audio-encoding-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let file = File::create_new(&path).unwrap();
            (Self(path), file)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).unwrap();
        }
    }

    fn recording_with(
        format: &str,
        sample_rate: u32,
        channels: u16,
        map: &[String],
        depth: u16,
        bitrate: u32,
        input: &[f32],
        split: usize,
    ) -> Vec<u8> {
        let (_scratch, file) = Scratch::new();
        let mut encoder =
            Encoder::new(file, format, sample_rate, channels, map, depth, bitrate).unwrap();
        for chunk in input.chunks(split) {
            encoder.write(chunk).unwrap();
        }
        let mut file = encoder.finish().unwrap();
        assert_eq!(
            file.stream_position().unwrap(),
            file.metadata().unwrap().len()
        );
        file.rewind().unwrap();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        bytes
    }

    fn recording(format: &str, depth: u16, bitrate: u32, input: &[f32], split: usize) -> Vec<u8> {
        recording_with(
            format,
            RATE,
            2,
            &default_channel_map(2),
            depth,
            bitrate,
            input,
            split,
        )
    }

    #[test]
    fn wave_payload_precision_and_large_file_sizes() {
        let input = [-1.0, 1.0, 0.5, -0.5, 0.25, -0.25];
        let pcm = recording("wav", 16, 192, &input, 1);
        assert_eq!(&pcm[..4], b"RIFF");
        assert_eq!(&pcm[12..16], b"JUNK");
        assert_eq!(
            &pcm[82..],
            &[0, 128, 255, 127, 0, 64, 0, 192, 0, 32, 0, 224]
        );
        let pcm = recording("wav", 24, 192, &input, 3);
        assert_eq!(
            &pcm[82..94],
            &[0, 0, 128, 255, 255, 127, 0, 0, 64, 0, 0, 192]
        );
        let input = [-1.25, 1.125, 0.1234567, -0.0];
        let float = recording("wav", 32, 192, &input, 1);
        assert_eq!(&float[56..58], &3u16.to_le_bytes());
        assert_eq!(&float[74..78], b"fact");
        assert_eq!(&float[82..86], &2u32.to_le_bytes());
        assert_eq!(&float[94..], input.map(f32::to_le_bytes).concat());

        for depth in [16, 24, 32] {
            let frames = (1u64 << 32) + 13;
            let header = wave_header(RATE, 2, 0x3, depth, frames).unwrap();
            let payload = frames * u64::from(depth / 4);
            assert_eq!(&header[..8], b"RF64\xff\xff\xff\xff");
            assert_eq!(&header[12..16], b"ds64");
            assert_eq!(
                &header[20..28],
                &(payload + header.len() as u64 - 8).to_le_bytes()
            );
            assert_eq!(&header[28..36], &payload.to_le_bytes());
            assert_eq!(&header[36..44], &frames.to_le_bytes());
            assert_eq!(&header[header.len() - 4..], &u32::MAX.to_le_bytes());
            assert!(wave_header(RATE, 2, 0x3, depth, u64::MAX).is_err());
        }
    }

    #[test]
    fn wave_extensible_preserves_multichannel_layout_and_custom_rates() {
        let map: Vec<String> = ["FL", "FR", "FC", "LFE", "SL", "SR"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let input = [0.25, -0.25, 0.5, -0.5, 0.125, -0.125];
        let bytes = recording_with("wav", 96_000, 6, &map, 24, 192, &input, 6);
        assert_eq!(&bytes[..4], b"RIFF");
        // fmt chunk starts at offset 48 (RIFF 12 + JUNK 36)
        assert_eq!(&bytes[48..52], b"fmt ");
        assert_eq!(u32::from_le_bytes(bytes[52..56].try_into().unwrap()), 40);
        assert_eq!(
            u16::from_le_bytes(bytes[56..58].try_into().unwrap()),
            0xFFFE
        );
        assert_eq!(u16::from_le_bytes(bytes[58..60].try_into().unwrap()), 6);
        assert_eq!(
            u32::from_le_bytes(bytes[60..64].try_into().unwrap()),
            96_000
        );
        assert_eq!(u16::from_le_bytes(bytes[70..72].try_into().unwrap()), 24);
        assert_eq!(u16::from_le_bytes(bytes[72..74].try_into().unwrap()), 22);
        assert_eq!(u16::from_le_bytes(bytes[74..76].try_into().unwrap()), 24);
        assert_eq!(
            u32::from_le_bytes(bytes[76..80].try_into().unwrap()),
            0x0000_060F
        );
        assert_eq!(&bytes[80..96], &WAVE_SUBTYPE_PCM);
        assert_eq!(&bytes[96..100], b"data");
        assert_eq!(u32::from_le_bytes(bytes[100..104].try_into().unwrap()), 18);
        assert_eq!(bytes.len(), 104 + 18);

        // 16-channel 192 kHz WAV succeeds without artificial caps.
        let map16 = default_channel_map(16);
        let input16 = vec![0.1f32; 32];
        let bytes16 = recording_with("wav", 192_000, 16, &map16, 32, 192, &input16, 16);
        assert_eq!(u16::from_le_bytes(bytes16[58..60].try_into().unwrap()), 16);
        assert_eq!(
            u32::from_le_bytes(bytes16[60..64].try_into().unwrap()),
            192_000
        );

        // WAV above FLAC's 655,350 Hz limit (e.g. 768 kHz DXD 2x multichannel) succeeds.
        let bytes768 = recording_with("wav", 768_000, 6, &map, 24, 192, &input, 6);
        assert_eq!(
            u32::from_le_bytes(bytes768[60..64].try_into().unwrap()),
            768_000
        );
        assert_eq!(
            u32::from_le_bytes(bytes768[64..68].try_into().unwrap()),
            768_000 * 6 * 3
        );
        // WAV format limit is the actual 32-bit dwAvgBytesPerSec field, aware of bit depth.
        assert!(validate_format_compatibility("wav", 700_000_000, 2, 16).is_ok());
        assert!(validate_format_compatibility("wav", 700_000_000, 2, 32).is_err());
    }

    #[test]
    fn flac_roundtrips_all_depths_multichannel_and_high_sample_rates() {
        let mut input = vec![0.0; STEREO_BLOCK];
        input.extend((0..STEREO_BLOCK + 2).map(|n| (n as f32 * 0.013).sin()));
        input[STEREO_BLOCK..STEREO_BLOCK + 4].copy_from_slice(&[
            -1.0,
            1.0,
            1.0 / 65536.0,
            -1.0 / 65536.0,
        ]);
        for depth in [16, 24, 32] {
            let bytes = recording("flac", depth, 192, &input, 137);
            let fields = u64::from_be_bytes(bytes[18..26].try_into().unwrap());
            assert_eq!((fields >> 36) & 31, u64::from(depth - 1));
            assert_eq!(fields & ((1 << 36) - 1), (input.len() / 2) as u64);
            let decoded = disc_library::audio_codecs::flac::decode_flac(&bytes).unwrap();
            assert_eq!((decoded.sample_rate, decoded.channels), (RATE, 2));
            assert_eq!(decoded.samples.len(), input.len());
            let scale = f64::from(1u32 << (depth - 1));
            for (&value, &sample) in decoded.samples.iter().zip(&input) {
                let expected = (f64::from(sample) * scale)
                    .round()
                    .clamp(-scale, scale - 1.0);
                assert_eq!(value, (expected / scale) as f32);
            }
        }

        // Multichannel 5.1 at 96 kHz preserves all 6 channels, rate, and channel mask metadata.
        let map51: Vec<String> = ["FL", "FR", "FC", "LFE", "SL", "SR"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let surround: Vec<f32> = (0..(1200 * 6))
            .map(|n| 0.25 * (((n / 6) as f32 * (n % 6 + 1) as f32 * 0.01).sin()))
            .collect();
        let bytes51 = recording_with("flac", 96_000, 6, &map51, 24, 192, &surround, 600);
        // Verify VORBIS_COMMENT block carries empty vendor string (zero provenance)
        // and preserves the multichannel speaker mask required for playback.
        assert_eq!(
            bytes51[4] & 0x80,
            0,
            "STREAMINFO must not be last when comment follows"
        );
        assert_eq!(
            bytes51[42], 0x84,
            "expected final VORBIS_COMMENT metadata block"
        );
        let comment_len =
            ((bytes51[43] as usize) << 16) | ((bytes51[44] as usize) << 8) | (bytes51[45] as usize);
        let comment_body = &bytes51[46..46 + comment_len];
        let vendor_len = u32::from_le_bytes(comment_body[0..4].try_into().unwrap());
        assert_eq!(
            vendor_len, 0,
            "FLAC VORBIS_COMMENT vendor string must be empty"
        );
        let tag_count = u32::from_le_bytes(comment_body[4..8].try_into().unwrap());
        assert_eq!(tag_count, 1);
        let tag_len = u32::from_le_bytes(comment_body[8..12].try_into().unwrap()) as usize;
        assert_eq!(
            &comment_body[12..12 + tag_len],
            b"WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x0000060F"
        );
        assert!(
            !bytes51
                .windows(b"disc-library".len())
                .any(|w| w.eq_ignore_ascii_case(b"disc-library")),
            "FLAC output must not embed an encoder/vendor string"
        );
        let decoded51 = disc_library::audio_codecs::flac::decode_flac(&bytes51).unwrap();
        assert_eq!((decoded51.sample_rate, decoded51.channels), (96_000, 6));
        assert_eq!(decoded51.samples.len(), surround.len());

        // FLAC enforces its real RFC 9639 655,350 Hz maximum.
        let bytes_max = recording_with(
            "flac",
            FLAC_MAX_SAMPLE_RATE,
            2,
            &default_channel_map(2),
            16,
            192,
            &input[..64],
            64,
        );
        let decoded_max = disc_library::audio_codecs::flac::decode_flac(&bytes_max).unwrap();
        assert_eq!(decoded_max.sample_rate, FLAC_MAX_SAMPLE_RATE);
        assert!(validate_format_compatibility("flac", FLAC_MAX_SAMPLE_RATE + 1, 2, 16).is_err());
    }

    #[test]
    fn aac_preserves_overlap_multichannel_and_custom_rates() {
        let input: Vec<_> = (0..(STEREO_BLOCK * 2 + 768))
            .map(|n| {
                let frequency = if n % 2 == 0 { 440.0 } else { 880.0 };
                0.5 * ((n / 2) as f32 * std::f32::consts::TAU * frequency / RATE as f32).sin()
            })
            .collect();
        let low = recording("aac", 16, 192, &input, 113);
        assert_eq!(low, recording("aac", 16, 192, &input, input.len()));
        let (_, max_stereo) = aac_bitrate_bounds(RATE, 2);
        let high = recording("aac", 16, max_stereo, &input, 319);
        assert!(high.len() > low.len());
        let mut data = low.as_slice();
        let mut packets = Vec::new();
        while !data.is_empty() {
            assert_eq!(&data[..3], &[0xff, 0xf1, 0x4c]);
            let size = (usize::from(data[3] & 3) << 11)
                | (usize::from(data[4]) << 3)
                | usize::from(data[5] >> 5);
            packets.push(data[7..size].to_vec());
            data = &data[size..];
        }
        assert_eq!(packets.len(), input.len().div_ceil(STEREO_BLOCK) + 1);
        let decoded = crate::media_pipeline::aac_lc::decode_audio(&packets, 2).unwrap();
        for (actual, expected) in decoded[STEREO_BLOCK..]
            .chunks(STEREO_BLOCK)
            .zip(input.chunks(STEREO_BLOCK))
        {
            let mse = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / expected.len() as f32;
            assert!(mse < 0.01, "mean squared error {mse}");
        }

        // 5.1 96 kHz AAC-LC ADTS carries freq_index=0 (96 kHz) and chan_config=6 (5.1).
        let map51 = default_channel_map(6);
        let input51: Vec<f32> = (0..(AAC_FRAMES * 6 * 2))
            .map(|n| 0.3 * ((n / 6) as f32 * std::f32::consts::TAU * 440.0 / 96_000.0).sin())
            .collect();
        let bytes51 = recording_with("aac", 96_000, 6, &map51, 16, 768, &input51, 1024);
        assert_eq!(bytes51[0], 0xff);
        assert_eq!(bytes51[1], 0xf1);
        let freq_idx = (bytes51[2] >> 2) & 0x0f;
        let chan_cfg = ((bytes51[2] & 0x01) << 2) | ((bytes51[3] >> 6) & 0x03);
        assert_eq!(freq_idx, 0);
        assert_eq!(chan_cfg, 6);
    }

    #[test]
    fn blocks_reach_the_file_before_finish_and_invalid_input_cannot_publish() {
        let map2 = default_channel_map(2);
        for format in ["wav", "flac", "aac"] {
            let (scratch, file) = Scratch::new();
            let mut encoder = Encoder::new(file, format, RATE, 2, &map2, 24, 256).unwrap();
            let before = scratch.0.metadata().unwrap().len();
            encoder.write(&[0.25; STEREO_BLOCK]).unwrap();
            assert!(scratch.0.metadata().unwrap().len() > before);
            encoder.write(&[0.0]).unwrap();
            assert!(encoder.finish().is_err());
        }
        let (_, max_stereo) = aac_bitrate_bounds(RATE, 2);
        for (format, rate, ch, depth, bitrate) in [
            ("wav", RATE, 2, 20, 192),
            ("flac", RATE, 2, 8, 192),
            ("flac", RATE, 10, 16, 192),
            ("aac", RATE, 2, 16, 15),
            ("aac", RATE, 2, 16, max_stereo + 1),
            ("aac", 192_000, 2, 16, 192),
            ("aac", RATE, 7, 16, 384),
        ] {
            let (_scratch, file) = Scratch::new();
            let map = default_channel_map(ch);
            assert!(
                Encoder::new(file, format, rate, ch, &map, depth, bitrate).is_err(),
                "{format} {rate} {ch} {depth} {bitrate}"
            );
        }
        let (_scratch, file) = Scratch::new();
        let mut encoder = Encoder::new(file, "wav", RATE, 2, &map2, 32, 192).unwrap();
        encoder.write(&[0.1, 0.2]).unwrap();
        assert!(encoder.write(&[f32::NAN, 0.0]).is_err());
        assert!(encoder.finish().is_err());
    }
}
