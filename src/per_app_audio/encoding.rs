// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Incremental 48 kHz stereo output. The caller owns staging and publication.

use crate::container_recording::FlacFile;
use crate::media_pipeline::aac::{AacEncoder, AacPcmStream, EncodedAudioFrame};
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};

const RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const AAC_FRAMES: usize = 1024;
const BLOCK: usize = AAC_FRAMES * CHANNELS as usize;
// ISO/IEC 14496-3 limits an AAC-LC raw_data_block to 6144 bits per channel.
const AAC_BLOCK_BITS: usize = 6144 * CHANNELS as usize;
const AAC_MAX_KBPS: u32 = AAC_BLOCK_BITS as u32 * RATE / AAC_FRAMES as u32 / 1000;

pub(super) struct Encoder {
    sink: Sink,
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
        bit_depth: u16,
        bitrate_kbps: u32,
    ) -> Result<Self, String> {
        if file.metadata().map_err(recording_error)?.len() != 0 {
            return Err("The recording needs an empty staging file.".into());
        }
        file.rewind().map_err(recording_error)?;
        let sink = match format {
            "wav" | "flac" if !matches!(bit_depth, 16 | 24 | 32) => {
                return Err("Recording bit depth must be 16, 24 or 32.".into());
            }
            "wav" => {
                file.write_all(&wave_header(bit_depth, 0).map_err(recording_error)?)
                    .map_err(recording_error)?;
                Sink::Wave {
                    file,
                    depth: bit_depth,
                }
            }
            "flac" => Sink::Flac(
                FlacFile::new(file, RATE, usize::from(CHANNELS), bit_depth)
                    .map_err(recording_error)?,
            ),
            "aac" => {
                if !(192..=AAC_MAX_KBPS).contains(&bitrate_kbps) {
                    return Err(format!(
                        "AAC bitrate must be at least 192 kbps. At 48 kHz stereo, AAC-LC allows at most {AAC_MAX_KBPS} kbps (6144 bits per channel per block)."
                    ));
                }
                Sink::Aac {
                    file,
                    stream: AacPcmStream::new(AacEncoder::new(RATE, CHANNELS, bitrate_kbps)),
                }
            }
            _ => return Err(format!("Unsupported audio format {format:?}.")),
        };
        Ok(Self {
            sink,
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
        // Even a large upstream drain only needs one codec block of scratch space.
        // An odd sample at the end of a drain pairs with the next drain's first.
        for block in samples.chunks(BLOCK) {
            match &mut self.sink {
                Sink::Wave { file, depth } => write_wave(file, *depth, block),
                Sink::Flac(file) => file.write(block),
                Sink::Aac { file, stream } => {
                    let mut pcm = [0i16; BLOCK];
                    for (dst, &value) in pcm.iter_mut().zip(block) {
                        *dst = (value * 32768.0).round() as i16;
                    }
                    write_adts(file, stream.push(&pcm[..block.len()]))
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
        if count == 0 || count % u64::from(CHANNELS) != 0 {
            return Err("The recording is empty or ends with an incomplete stereo frame.".into());
        }
        let frames = count / u64::from(CHANNELS);
        let mut file = match self.sink {
            Sink::Wave { mut file, depth } => {
                let header = wave_header(depth, frames).map_err(recording_error)?;
                file.rewind().map_err(recording_error)?;
                file.write_all(&header).map_err(recording_error)?;
                file
            }
            Sink::Flac(file) => file.finish().map_err(recording_error)?,
            Sink::Aac {
                mut file,
                mut stream,
            } => {
                write_adts(&mut file, stream.finish()).map_err(recording_error)?;
                // Flush the overlapping transform even for an exact multiple of 1024.
                write_adts(&mut file, stream.push(&[0; BLOCK])).map_err(recording_error)?;
                file
            }
        };
        file.flush().map_err(recording_error)?;
        file.seek(SeekFrom::End(0)).map_err(recording_error)?;
        Ok(file)
    }
}

fn write_adts(file: &mut File, frames: Vec<EncodedAudioFrame>) -> io::Result<()> {
    for frame in frames {
        let len = frame.data.len() + 7;
        if frame.data.is_empty() || len > 0x1fff || frame.data.len() * 8 > AAC_BLOCK_BITS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid AAC-LC frame length.",
            ));
        }
        let frequency = AacEncoder::freq_index(RATE) as u8;
        let channels = AacEncoder::chan_config(CHANNELS) as u8;
        file.write_all(&[
            0xff,
            0xf1, // MPEG-4, protection_absent
            (1 << 6) | (frequency << 2) | (channels >> 2),
            (channels << 6) | (len >> 11) as u8,
            (len >> 3) as u8,
            ((len as u8) << 5) | 0x1f,
            0xfc,
        ])?;
        file.write_all(&frame.data)?;
    }
    Ok(())
}

fn write_wave(file: &mut File, depth: u16, samples: &[f32]) -> io::Result<()> {
    let mut bytes = [0u8; BLOCK * 4];
    let width = usize::from(depth / 8);
    let payload = &mut bytes[..samples.len() * width];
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
    file.write_all(payload)
}

fn wave_header(depth: u16, frames: u64) -> io::Result<Vec<u8>> {
    let float = depth == 32;
    let align = CHANNELS * (depth / 8);
    let header_len = if float { 94 } else { 82 };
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
    out.extend_from_slice(&18u32.to_le_bytes());
    out.extend_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * u32::from(align)).to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&depth.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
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
    use std::io::Read;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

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

    fn recording(format: &str, depth: u16, bitrate: u32, input: &[f32], split: usize) -> Vec<u8> {
        let (_scratch, file) = Scratch::new();
        let mut encoder = Encoder::new(file, format, depth, bitrate).unwrap();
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
            let header = wave_header(depth, frames).unwrap();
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
            assert!(wave_header(depth, u64::MAX).is_err());
        }
    }

    #[test]
    fn flac_roundtrips_all_depths_and_short_final_block() {
        let mut input = vec![0.0; BLOCK];
        input.extend((0..BLOCK + 2).map(|n| (n as f32 * 0.013).sin()));
        input[BLOCK..BLOCK + 4].copy_from_slice(&[-1.0, 1.0, 1.0 / 65536.0, -1.0 / 65536.0]);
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
    }

    #[test]
    fn aac_preserves_overlap_across_chunks_and_drains_tail() {
        let input: Vec<_> = (0..(BLOCK * 2 + 768))
            .map(|n| {
                let frequency = if n % 2 == 0 { 440.0 } else { 880.0 };
                0.5 * ((n / 2) as f32 * std::f32::consts::TAU * frequency / RATE as f32).sin()
            })
            .collect();
        let low = recording("aac", 16, 192, &input, 113);
        assert_eq!(low, recording("aac", 16, 192, &input, input.len()));
        let high = recording("aac", 16, AAC_MAX_KBPS, &input, 319);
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
        assert_eq!(packets.len(), input.len().div_ceil(BLOCK) + 1);
        let decoded = crate::media_pipeline::aac_lc::decode_audio(&packets, 2).unwrap();
        for (actual, expected) in decoded[BLOCK..].chunks(BLOCK).zip(input.chunks(BLOCK)) {
            let mse = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / expected.len() as f32;
            assert!(mse < 0.01, "mean squared error {mse}");
        }
    }

    #[test]
    fn blocks_reach_the_file_before_finish_and_invalid_input_cannot_publish() {
        for format in ["wav", "flac", "aac"] {
            let (scratch, file) = Scratch::new();
            let mut encoder = Encoder::new(file, format, 24, 256).unwrap();
            let before = scratch.0.metadata().unwrap().len();
            encoder.write(&[0.25; BLOCK]).unwrap();
            assert!(scratch.0.metadata().unwrap().len() > before);
            encoder.write(&[0.0]).unwrap();
            assert!(encoder.finish().is_err());
        }
        for (format, depth, bitrate) in [
            ("wav", 20, 192),
            ("flac", 8, 192),
            ("aac", 16, 191),
            ("aac", 16, AAC_MAX_KBPS + 1),
        ] {
            let (_scratch, file) = Scratch::new();
            assert!(Encoder::new(file, format, depth, bitrate).is_err());
        }
        let (_scratch, file) = Scratch::new();
        let mut encoder = Encoder::new(file, "wav", 32, 192).unwrap();
        encoder.write(&[0.1, 0.2]).unwrap();
        assert!(encoder.write(&[f32::NAN, 0.0]).is_err());
        assert!(encoder.finish().is_err());
    }
}
