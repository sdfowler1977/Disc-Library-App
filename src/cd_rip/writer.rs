//! Writing a ripped track to disk.
//!
//! A CD-DA sector holds 588 interleaved stereo 16-bit samples in its 2352
//! bytes, so the audio arrives ready to write. A WAV file takes the samples
//! as they come, which keeps the memory the rip needs to one block of
//! sectors; the other containers are rendered by the product's own encoders,
//! which take the whole track.

use crate::audio_track_splitter::audio_codecs::PcmTrack;
use crate::audio_track_splitter::stream::{render_output, OutputFormat};
use crate::audio_track_splitter::tags::TrackTags;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// The sample rate of a CD-DA.
pub const SAMPLE_RATE: u32 = 44_100;
/// The channel count of a CD-DA.
pub const CHANNELS: usize = 2;
/// The number of bytes one stereo 16-bit sample frame takes.
pub const BYTES_PER_FRAME: usize = CHANNELS * 2;

/// The metadata a WAV file carries in its RIFF INFO chunk.
#[derive(Debug, Clone, Default)]
pub struct InfoTags {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub track: Option<u16>,
    pub genre: Option<String>,
    pub year: Option<String>,
}

impl InfoTags {
    /// Whether the tags carry nothing.
    pub fn is_empty(&self) -> bool {
        self.title.is_none()
            && self.artist.is_none()
            && self.album.is_none()
            && self.track.is_none()
            && self.genre.is_none()
            && self.year.is_none()
    }

    /// The RIFF INFO chunk the tags make, when they carry anything.
    pub fn info_chunk(&self) -> Option<Vec<u8>> {
        let mut body = Vec::new();
        let mut add = |id: &[u8; 4], value: &Option<String>| {
            if let Some(text) = value {
                let text = text.trim();
                if text.is_empty() {
                    return;
                }
                body.extend_from_slice(id);
                let bytes = text.as_bytes();
                body.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                body.extend_from_slice(bytes);
                if bytes.len() % 2 == 1 {
                    body.push(0);
                }
            }
        };
        add(b"INAM", &self.title);
        add(b"IART", &self.artist);
        add(b"IPRD", &self.album);
        add(b"IGNR", &self.genre);
        add(b"ICRD", &self.year);
        if let Some(track) = self.track {
            body.extend_from_slice(b"ITRK");
            let text = track.to_string();
            body.extend_from_slice(&(text.len() as u32).to_le_bytes());
            body.extend_from_slice(text.as_bytes());
            if text.len() % 2 == 1 {
                body.push(0);
            }
        }
        if body.is_empty() {
            return None;
        }
        let mut chunk = Vec::with_capacity(body.len() + 12);
        chunk.extend_from_slice(b"LIST");
        chunk.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        chunk.extend_from_slice(b"INFO");
        chunk.extend_from_slice(&body);
        Some(chunk)
    }
}

/// A WAV file that takes the samples of a track as they arrive.
pub struct WavWriter {
    file: File,
    data_bytes: u64,
    data_size_at: u64,
}

impl WavWriter {
    /// Start a WAV file at `path`.
    pub fn create(path: &Path, info: Option<&InfoTags>) -> Result<Self, String> {
        let mut file = File::create(path)
            .map_err(|e| format!("Cannot create the track file {}: {e}", path.display()))?;
        let byte_rate = SAMPLE_RATE * CHANNELS as u32 * 2;
        let mut header: Vec<u8> = Vec::new();
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
        header.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        header.extend_from_slice(&byte_rate.to_le_bytes());
        header.extend_from_slice(&(BYTES_PER_FRAME as u16).to_le_bytes());
        header.extend_from_slice(&16u16.to_le_bytes());
        if let Some(chunk) = info.and_then(|tags| tags.info_chunk()) {
            header.extend_from_slice(&chunk);
        }
        header.extend_from_slice(b"data");
        header.extend_from_slice(&0u32.to_le_bytes());
        file.write_all(&header)
            .map_err(|e| format!("Cannot write the track file {}: {e}", path.display()))?;
        let data_size_at = header.len() as u64 - 4;
        Ok(Self {
            file,
            data_bytes: 0,
            data_size_at,
        })
    }

    /// Write 16-bit stereo samples.
    pub fn write_samples(&mut self, pcm: &[u8]) -> Result<(), String> {
        self.file
            .write_all(pcm)
            .map_err(|e| format!("Cannot write the track audio: {e}"))?;
        self.data_bytes += pcm.len() as u64;
        Ok(())
    }

    /// The number of audio bytes written so far.
    pub fn data_bytes(&self) -> u64 {
        self.data_bytes
    }

    /// Close the file, patching the sizes the header carries.
    pub fn finish(mut self) -> Result<u64, String> {
        let data_size = self.data_bytes;
        let total = self
            .file
            .metadata()
            .map_err(|e| format!("Cannot size the track file: {e}"))?
            .len();
        self.file
            .seek(SeekFrom::Start(self.data_size_at))
            .map_err(|e| format!("Cannot seek in the track file: {e}"))?;
        self.file
            .write_all(&(data_size as u32).to_le_bytes())
            .map_err(|e| format!("Cannot write the track file: {e}"))?;
        self.file
            .seek(SeekFrom::Start(4))
            .map_err(|e| format!("Cannot seek in the track file: {e}"))?;
        self.file
            .write_all(&((total - 8) as u32).to_le_bytes())
            .map_err(|e| format!("Cannot write the track file: {e}"))?;
        self.file
            .flush()
            .map_err(|e| format!("Cannot flush the track file: {e}"))?;
        Ok(total)
    }
}

/// Where a ripped track's audio goes.
pub enum TrackWriter {
    /// The samples go straight into a WAV file.
    Wav(WavWriter),
    /// The samples are held until the product's own encoder can render them.
    Encoded {
        format: OutputFormat,
        tags: TrackTags,
        bitrate_kbps: u32,
        samples: Vec<f32>,
    },
}

impl TrackWriter {
    /// A writer that puts the samples into a WAV file as they arrive.
    pub fn wav(path: &Path, info: Option<&InfoTags>) -> Result<Self, String> {
        Ok(TrackWriter::Wav(WavWriter::create(path, info)?))
    }

    /// A writer that hands the track to the product's encoder.
    pub fn encoded(format: OutputFormat, tags: TrackTags, bitrate_kbps: u32) -> Self {
        TrackWriter::Encoded {
            format,
            tags,
            bitrate_kbps,
            samples: Vec::new(),
        }
    }

    /// Take the samples of one sector block.
    pub fn write_samples(&mut self, pcm: &[u8]) -> Result<(), String> {
        match self {
            TrackWriter::Wav(writer) => writer.write_samples(pcm),
            TrackWriter::Encoded { samples, .. } => {
                if pcm.len() % BYTES_PER_FRAME != 0 {
                    return Err(format!(
                        "the audio block holds {} bytes, which is not a whole number of stereo 16-bit sample frames",
                        pcm.len()
                    ));
                }
                samples.reserve(pcm.len() / 2);
                for chunk in pcm.chunks_exact(2) {
                    let value = i16::from_le_bytes([chunk[0], chunk[1]]);
                    samples.push(f32::from(value) / 32768.0);
                }
                Ok(())
            }
        }
    }

    /// The number of audio bytes the writer has taken.
    pub fn data_bytes(&self) -> u64 {
        match self {
            TrackWriter::Wav(writer) => writer.data_bytes(),
            TrackWriter::Encoded { samples, .. } => (samples.len() * 2) as u64,
        }
    }

    /// Close the writer, rendering the track into `path`.
    pub fn finish(self, path: &Path) -> Result<u64, String> {
        match self {
            TrackWriter::Wav(writer) => writer.finish(),
            TrackWriter::Encoded {
                format,
                tags,
                bitrate_kbps,
                samples,
            } => {
                let track = PcmTrack::new(SAMPLE_RATE, CHANNELS, samples);
                let bytes = render_output(format, &track, &tags, bitrate_kbps)?;
                let mut file = File::create(path)
                    .map_err(|e| format!("Cannot create the track file {}: {e}", path.display()))?;
                file.write_all(&bytes)
                    .map_err(|e| format!("Cannot write the track file {}: {e}", path.display()))?;
                file.flush()
                    .map_err(|e| format!("Cannot flush the track file {}: {e}", path.display()))?;
                Ok(bytes.len() as u64)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_info_chunk_carries_the_fields_it_is_given() {
        let tags = InfoTags {
            title: Some("Opening".to_owned()),
            artist: Some("The Lantern".to_owned()),
            album: Some("Night Sessions".to_owned()),
            track: Some(1),
            genre: None,
            year: None,
        };
        let chunk = tags.info_chunk().expect("the tags make a chunk");
        assert!(chunk.starts_with(b"LIST"));
        assert!(chunk.windows(4).any(|w| w == b"INAM"));
        assert!(chunk.windows(4).any(|w| w == b"IART"));
        assert!(chunk.windows(4).any(|w| w == b"IPRD"));
        assert!(chunk.windows(4).any(|w| w == b"ITRK"));
    }

    #[test]
    fn a_wav_file_holds_the_samples_it_is_given() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!("cd-rip-wav-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("track.wav");
        let mut writer = WavWriter::create(&path, None).unwrap();
        writer.write_samples(&[0u8; 2352]).unwrap();
        let length = writer.finish().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len() as u64, length);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[36..40], b"data");
        let size = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        assert_eq!(size as usize, 2352);
        std::fs::remove_dir_all(&dir).ok();
    }
}
