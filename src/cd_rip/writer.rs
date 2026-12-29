//! Writing a ripped track to disk.
//!
//! A CD-DA sector holds 588 interleaved stereo 16-bit samples in its 2352
//! bytes, so the audio arrives ready to write. A WAV file takes the samples
//! as they come, which keeps the memory the rip needs to one block of
//! sectors; the other containers are rendered by the product's own encoders,
//! which take the whole track.

use super::media::scoped_err;
use crate::audio_track_splitter::audio_codecs::PcmTrack;
use crate::audio_track_splitter::stream::{render_output, OutputFormat};
use crate::audio_track_splitter::tags::TrackTags;
use crate::memory_budget::{AccountedVec, BudgetLease};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// Create a brand-new file exclusively without following symbolic links or
/// reparse points.
pub(crate) fn open_exclusive_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm"
            )
        ),
        target_os = "macos"
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        opts.custom_flags(0o400000);
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0o100000);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0100);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT ensures symlinks/junctions are never followed.
        opts.custom_flags(0x0020_0000);
    }
    opts.open(path)
}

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
        let mut add = |id: &[u8; 4], value: &Option<String>| -> bool {
            if let Some(text) = value {
                let text = text.trim();
                if text.is_empty() {
                    return true;
                }
                let bytes = text.as_bytes();
                let Ok(len_u32) = u32::try_from(bytes.len()) else {
                    return false;
                };
                let pad = bytes.len() % 2;
                let Some(need) = 8usize
                    .checked_add(bytes.len())
                    .and_then(|n| n.checked_add(pad))
                else {
                    return false;
                };
                if body.try_reserve(need).is_err() {
                    return false;
                }
                body.extend_from_slice(id);
                body.extend_from_slice(&len_u32.to_le_bytes());
                body.extend_from_slice(bytes);
                if pad == 1 {
                    body.push(0);
                }
            }
            true
        };
        if !add(b"INAM", &self.title)
            || !add(b"IART", &self.artist)
            || !add(b"IPRD", &self.album)
            || !add(b"IGNR", &self.genre)
            || !add(b"ICRD", &self.year)
        {
            return None;
        }
        if let Some(track) = self.track {
            let text = track.to_string();
            let pad = text.len() % 2;
            if body.try_reserve(8 + text.len() + pad).is_err() {
                return None;
            }
            body.extend_from_slice(b"ITRK");
            body.extend_from_slice(&(text.len() as u32).to_le_bytes());
            body.extend_from_slice(text.as_bytes());
            if pad == 1 {
                body.push(0);
            }
        }
        if body.is_empty() {
            return None;
        }
        let list_len = u32::try_from(body.len().checked_add(4)?).ok()?;
        let total_len = body.len().checked_add(12)?;
        let mut chunk = Vec::new();
        chunk.try_reserve_exact(total_len).ok()?;
        chunk.extend_from_slice(b"LIST");
        chunk.extend_from_slice(&list_len.to_le_bytes());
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
    /// Start a WAV file at `path` using an exclusive no-follow file creation.
    pub fn create(path: &Path, info: Option<&InfoTags>) -> Result<Self, String> {
        let file = open_exclusive_nofollow(path).map_err(|e| {
            format!(
                "cd_rip: cannot create the track file {}: {e}",
                path.display()
            )
        })?;
        Self::from_file(file, path, info)
    }

    /// Start a WAV writer on an already-opened exclusive staging file handle.
    pub fn from_file(mut file: File, path: &Path, info: Option<&InfoTags>) -> Result<Self, String> {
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
            header
                .try_reserve(chunk.len())
                .map_err(|e| format!("cd_rip: cannot allocate WAV header buffer: {e}"))?;
            header.extend_from_slice(&chunk);
        }
        header.extend_from_slice(b"data");
        header.extend_from_slice(&0u32.to_le_bytes());
        file.write_all(&header).map_err(|e| {
            format!(
                "cd_rip: cannot write the track file {}: {e}",
                path.display()
            )
        })?;
        let data_size_at = header.len() as u64 - 4;
        Ok(Self {
            file,
            data_bytes: 0,
            data_size_at,
        })
    }

    /// Write 16-bit stereo samples.
    pub fn write_samples(&mut self, pcm: &[u8]) -> Result<(), String> {
        let next_bytes = self
            .data_bytes
            .checked_add(pcm.len() as u64)
            .ok_or_else(|| "cd_rip: WAV data byte count overflows u64".to_owned())?;
        if u32::try_from(next_bytes).is_err() {
            return Err(format!(
                "cd_rip: WAV data payload ({next_bytes} bytes) exceeds 32-bit RIFF limit"
            ));
        }
        self.file
            .write_all(pcm)
            .map_err(|e| format!("cd_rip: cannot write the track audio: {e}"))?;
        self.data_bytes = next_bytes;
        Ok(())
    }

    /// The number of audio bytes written so far.
    pub fn data_bytes(&self) -> u64 {
        self.data_bytes
    }

    /// Close the file, patching the sizes the header carries.
    pub fn finish(mut self) -> Result<u64, String> {
        let data_size = u32::try_from(self.data_bytes).map_err(|_| {
            format!(
                "cd_rip: WAV data payload ({} bytes) exceeds 32-bit RIFF limit",
                self.data_bytes
            )
        })?;
        let total = self
            .file
            .metadata()
            .map_err(|e| format!("cd_rip: cannot size the track file: {e}"))?
            .len();
        let riff_size = total
            .checked_sub(8)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                format!("cd_rip: WAV file size ({total} bytes) exceeds 32-bit RIFF limit")
            })?;
        self.file
            .seek(SeekFrom::Start(self.data_size_at))
            .map_err(|e| format!("cd_rip: cannot seek in the track file: {e}"))?;
        self.file
            .write_all(&data_size.to_le_bytes())
            .map_err(|e| format!("cd_rip: cannot write the track file: {e}"))?;
        self.file
            .seek(SeekFrom::Start(4))
            .map_err(|e| format!("cd_rip: cannot seek in the track file: {e}"))?;
        self.file
            .write_all(&riff_size.to_le_bytes())
            .map_err(|e| format!("cd_rip: cannot write the track file: {e}"))?;
        self.file
            .flush()
            .map_err(|e| format!("cd_rip: cannot flush the track file: {e}"))?;
        Ok(total)
    }
}

/// Where a ripped track's audio goes.
pub enum TrackWriter {
    /// The samples go straight into a WAV file.
    Wav(WavWriter),
    /// The samples are held in an R16-accounted buffer until the product's own
    /// encoder renders them.
    Encoded {
        format: OutputFormat,
        tags: TrackTags,
        bitrate_kbps: u32,
        samples: AccountedVec<f32>,
    },
}

impl TrackWriter {
    /// A writer that puts the samples into a new exclusive WAV file as they arrive.
    pub fn wav(path: &Path, info: Option<&InfoTags>) -> Result<Self, String> {
        Ok(TrackWriter::Wav(WavWriter::create(path, info)?))
    }

    /// A writer that puts the samples into an already-opened exclusive WAV staging handle.
    pub fn wav_from_file(file: File, path: &Path, info: Option<&InfoTags>) -> Result<Self, String> {
        Ok(TrackWriter::Wav(WavWriter::from_file(file, path, info)?))
    }

    /// A writer that hands the track to the product's encoder.
    pub fn encoded(format: OutputFormat, tags: TrackTags, bitrate_kbps: u32) -> Self {
        TrackWriter::Encoded {
            format,
            tags,
            bitrate_kbps,
            samples: AccountedVec::new("cd_rip:track_samples", false),
        }
    }

    /// A writer that pre-reserves R16-accounted sample storage for a known track
    /// sample count before extraction begins.
    pub fn encoded_with_capacity(
        format: OutputFormat,
        tags: TrackTags,
        bitrate_kbps: u32,
        expected_samples: usize,
    ) -> Result<Self, String> {
        let samples = AccountedVec::<f32>::try_with_exact_capacity(
            expected_samples,
            "cd_rip:track_samples",
            "encoded track PCM samples",
            false,
        )
        .map_err(scoped_err)?;
        Ok(TrackWriter::Encoded {
            format,
            tags,
            bitrate_kbps,
            samples,
        })
    }

    /// Take the samples of one sector block.
    pub fn write_samples(&mut self, pcm: &[u8]) -> Result<(), String> {
        match self {
            TrackWriter::Wav(writer) => writer.write_samples(pcm),
            TrackWriter::Encoded { samples, .. } => {
                if pcm.len() % BYTES_PER_FRAME != 0 {
                    return Err(format!(
                        "cd_rip: the audio block holds {} bytes, which is not a whole number of stereo 16-bit sample frames",
                        pcm.len()
                    ));
                }
                const STACK_SAMPLES: usize = 588 * CHANNELS;
                let mut scratch = [0.0f32; STACK_SAMPLES];
                let mut offset = 0usize;
                while offset < pcm.len() {
                    let take_bytes = (pcm.len() - offset).min(STACK_SAMPLES * 2);
                    let mut count = 0usize;
                    for pair in pcm[offset..offset + take_bytes].chunks_exact(2) {
                        let value = i16::from_le_bytes([pair[0], pair[1]]);
                        scratch[count] = f32::from(value) / 32768.0;
                        count += 1;
                    }
                    samples
                        .extend_from_slice(&scratch[..count])
                        .map_err(scoped_err)?;
                    offset += take_bytes;
                }
                Ok(())
            }
        }
    }

    /// The number of audio bytes the writer has taken.
    pub fn data_bytes(&self) -> u64 {
        match self {
            TrackWriter::Wav(writer) => writer.data_bytes(),
            TrackWriter::Encoded { samples, .. } => (samples.len() as u64).saturating_mul(2),
        }
    }

    /// Close the writer, rendering the track into `path` using an exclusive
    /// no-follow file handle.
    pub fn finish(self, path: &Path) -> Result<u64, String> {
        self.finish_into(None, path)
    }

    /// Close the writer, rendering an encoded track directly into the
    /// caller-supplied exclusive staging `file` handle (or creating one at
    /// `path` when `file` is `None`).
    pub fn finish_into(self, file: Option<File>, path: &Path) -> Result<u64, String> {
        match self {
            TrackWriter::Wav(writer) => writer.finish(),
            TrackWriter::Encoded {
                format,
                tags,
                bitrate_kbps,
                samples,
            } => {
                let (samples_vec, samples_lease) = samples.into_parts();
                let track = PcmTrack::new(SAMPLE_RATE, CHANNELS, samples_vec);
                let bytes =
                    render_output(format, &track, &tags, bitrate_kbps).map_err(scoped_err)?;
                // Drop the full f32 PCM buffer before releasing its ledger lease.
                drop(track);
                drop(samples_lease);

                let output_lease =
                    BudgetLease::reserve("cd_rip:encoded_output", bytes.len() as u64, false)
                        .map_err(scoped_err)?;
                let mut file = match file {
                    Some(handle) => handle,
                    None => open_exclusive_nofollow(path).map_err(|e| {
                        format!(
                            "cd_rip: cannot create the track file {}: {e}",
                            path.display()
                        )
                    })?,
                };
                file.write_all(&bytes).map_err(|e| {
                    format!(
                        "cd_rip: cannot write the track file {}: {e}",
                        path.display()
                    )
                })?;
                file.flush().map_err(|e| {
                    format!(
                        "cd_rip: cannot flush the track file {}: {e}",
                        path.display()
                    )
                })?;
                let written = bytes.len() as u64;
                drop(bytes);
                drop(output_lease);
                Ok(written)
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
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("cd-rip-wav-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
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
