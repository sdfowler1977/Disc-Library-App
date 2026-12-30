//! Private sibling staging, independent decode and a single publication point.

use super::{audio_io, check, AudioFormat, MediaProgram, Soundtrack, R};
use crate::media_pipeline::{
    matroska_soundtrack, mkv,
    mp4::{self, Mp4Brand},
    soundtrack,
};
use std::{
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub(super) struct Target<'a> {
    pub path: &'a Path,
    pub format: AudioFormat,
    overwrite: bool,
}

struct Stage(PathBuf);

fn matroska(path: &Path) -> R<bool> {
    let mut magic = [0; 4];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .map_err(|e| e.to_string())?;
    Ok(magic == [0x1a, 0x45, 0xdf, 0xa3])
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(parent) = self.0.parent() {
            let _ = fs::remove_dir(parent);
        }
    }
}

impl<'a> Target<'a> {
    pub fn new(source: &Path, path: &'a Path, overwrite: bool, preview: bool) -> R<Self> {
        let format = AudioFormat::resolve_output(path, None)?;
        if preview && format != AudioFormat::Wav {
            return Err("Choose a WAV output for the original and extended preview".into());
        }
        if !matches!(
            format,
            AudioFormat::Wav
                | AudioFormat::Flac
                | AudioFormat::Aiff
                | AudioFormat::Aifc
                | AudioFormat::M4a
                | AudioFormat::Alac
                | AudioFormat::Mp4
                | AudioFormat::Mov
                | AudioFormat::Mkv
        ) {
            return Err(
                "Choose a lossless destination (WAV, FLAC, AIFF, ALAC, M4A, MP4, MOV or MKV)"
                    .into(),
            );
        }
        let target = Self {
            path,
            format,
            overwrite,
        };
        target.check_path(source)?;
        Ok(target)
    }

    fn check_path(&self, source: &Path) -> R<()> {
        match self.path.symlink_metadata() {
            Ok(meta) => {
                if !meta.is_file() || !self.overwrite {
                    return Err("Output already exists. Only a regular file may be replaced with overwrite enabled".into());
                }
                if source.canonicalize().map_err(|e| e.to_string())?
                    == self.path.canonicalize().map_err(|e| e.to_string())?
                {
                    return Err("Choose an output separate from the source".into());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.to_string()),
        }
        Ok(())
    }

    pub fn validate(&self, program: &MediaProgram) -> R<()> {
        if program.has_video() && !self.format.supports_video() {
            return Err("Use MP4, MOV or MKV to retain the picture".into());
        }
        if program.audio.len() > 1 && !self.format.supports_multi_track() {
            return Err("Choose a multi-track output to retain every soundtrack".into());
        }
        Ok(())
    }

    pub fn publish(
        self,
        source: &Path,
        program: &MediaProgram,
        flags: &[bool],
        stop: &AtomicBool,
    ) -> R<u64> {
        check(stop)?;
        let parent = self.path.parent().ok_or("Missing output directory")?;
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let dir = parent.join(format!(".bandwidth-{}", crate::queue::id()));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&dir)
            .map_err(|e| format!("Cannot stage audio: {e}"))?;
        let stage = Stage(dir.join(self.path.file_name().ok_or("Missing output filename")?));
        let path = &stage.0;
        match self.format {
            AudioFormat::Wav => wave(path, &program.audio[0], stop)?,
            AudioFormat::Mkv if matroska(source)? => {
                let bytes = crate::conversion_resources::read(source)?;
                let tracks: Vec<_> = program
                    .audio
                    .iter()
                    .map(audio_io::soundtrack_to_pcm)
                    .collect();
                matroska_soundtrack::write(&bytes, path, &tracks, stop)?;
                audio_io::verify_output_file(path, self.format, program.has_video(), tracks.len())?;
            }
            AudioFormat::Mkv if soundtrack::is_movie(source)? => {
                let tracks = mp4::read_tracks(source)?;
                let offsets: Vec<_> = tracks
                    .iter()
                    .filter(|t| t.is_audio())
                    .map(|t| t.start_delay_ms)
                    .collect();
                let mut picture = program.video_compressed.clone();
                if let (Some(v), Some(t)) = (picture.as_mut(), tracks.iter().find(|t| t.is_video()))
                {
                    let mut ticks = 0i128;
                    let mut pts = Vec::with_capacity(v.samples.len());
                    for (i, &duration) in v.durations.iter().enumerate() {
                        let time = ticks
                            + i128::from(t.composition_offsets.get(i).copied().unwrap_or(0))
                            - i128::from(t.media_start);
                        pts.push(
                            t.start_delay_ms.saturating_add(
                                (time.max(0) * 1000 / i128::from(v.timescale)) as u64,
                            ),
                        );
                        ticks += i128::from(duration);
                    }
                    v.pts_ms = Some(pts);
                }
                audio_io::write_matroska(
                    path,
                    picture.as_ref(),
                    &program.audio,
                    Some(flags),
                    &offsets,
                )?;
                audio_io::verify_output_file(
                    path,
                    self.format,
                    program.has_video(),
                    program.audio.len(),
                )?;
            }
            AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac => {
                let brand = match self.format {
                    AudioFormat::Mp4 => Mp4Brand::Isom,
                    AudioFormat::Mov => Mp4Brand::QuickTime,
                    _ => Mp4Brand::M4a,
                };
                if soundtrack::is_movie(source)? {
                    let tracks: Vec<_> = program
                        .audio
                        .iter()
                        .map(|track| soundtrack::Soundtrack {
                            channels: track.channels,
                            sample_rate: track.sample_rate,
                            samples: &track.samples,
                        })
                        .collect();
                    soundtrack::write(source, path, brand, &tracks, stop)?;
                } else {
                    let encoded = program
                        .video_decoded
                        .as_ref()
                        .map(audio_io::encode_decoded_video)
                        .transpose()?;
                    let mut offsets = Vec::new();
                    if matroska(source)? {
                        let index = mkv::index_mkv_media(source)?;
                        for track in index.tracks.iter().filter(|t| t.track_type == 2) {
                            let start = index
                                .blocks
                                .iter()
                                .find(|b| b.track_number == track.track_number)
                                .ok_or("Missing Matroska audio block")?
                                .pts_ms;
                            offsets.push(start);
                        }
                    }
                    audio_io::write_movie_tracks(
                        path,
                        brand,
                        true,
                        program.video_compressed.as_ref().or(encoded.as_ref()),
                        &program.audio,
                        Some(flags),
                        0,
                        &offsets,
                    )?;
                }
                audio_io::verify_output_file(
                    path,
                    self.format,
                    program.has_video(),
                    program.audio.len(),
                )?;
            }
            _ => {
                audio_io::write_media_preserving_order(path, program, flags, None, 0)?;
            }
        }
        check(stop)?;
        verify(path, program, flags)?;
        let file = File::open(path).map_err(|e| e.to_string())?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush output: {e}"))?;
        let bytes = file.metadata().map_err(|e| e.to_string())?.len();
        drop(file);
        self.check_path(source)?;
        check(stop)?;
        if self.overwrite {
            fs::rename(path, self.path).map_err(|e| format!("Cannot replace output: {e}"))?;
        } else {
            crate::queue::publish(path, self.path)?;
        }
        Ok(bytes)
    }
}

fn verify(path: &Path, expected: &MediaProgram, flags: &[bool]) -> R<()> {
    let (actual, defaults) = audio_io::read_media_container_order(path)?;
    if expected.audio.len() != actual.audio.len() || defaults != flags {
        return Err("Staged media changed the soundtrack count or default track".into());
    }
    for (i, (a, b)) in actual.audio.iter().zip(&expected.audio).enumerate() {
        if (a.sample_rate, a.channels, a.frames()) != (b.sample_rate, b.channels, b.frames()) {
            return Err(format!(
                "Output track {i} changed the requested rate, channel count or frame count"
            ));
        }
        if a.samples
            .iter()
            .zip(&b.samples)
            .any(|(x, y)| (x - y).abs() > 1.0 / 16384.0)
        {
            return Err(format!(
                "Output track {i} failed the lossless playback check"
            ));
        }
    }
    if expected.has_video() {
        let v = actual.video_compressed.ok_or("Missing output picture")?;
        if let Some(original) = &expected.video_compressed {
            if (v.width, v.height) != (original.width, original.height)
                || v.samples != original.samples
            {
                return Err("Output changed the picture samples or dimensions".into());
            }
            if v.timescale == original.timescale
                && (v.durations != original.durations
                    || v.pts_ms != original.pts_ms
                    || v.composition_offsets != original.composition_offsets)
            {
                return Err("Output changed picture timing".into());
            }
        } else if let Some(original) = &expected.video_decoded {
            if (v.width as usize, v.height as usize, v.samples.len())
                != (original.width, original.height, original.frames.len())
            {
                return Err("Output changed picture size or frame count".into());
            }
        }
    }
    Ok(())
}

/// IEEE float WAVE, retaining explicit speaker masks and double precision.
/// RF64 promotes only the size fields when the RIFF clock runs out of bits.
fn wave(path: &Path, track: &Soundtrack, stop: &AtomicBool) -> R<()> {
    let bits = if track.source_f64_samples.is_some() {
        64u16
    } else {
        32
    };
    let channels = u16::try_from(track.channels).map_err(|_| "WAV channel count overflow")?;
    let align = channels
        .checked_mul(bits / 8)
        .ok_or("WAV block size overflow")?;
    let rate = track
        .sample_rate
        .checked_mul(u32::from(align))
        .ok_or("WAV byte rate overflow")?;
    let bytes = track.frames() as u64 * u64::from(align);
    let extended = channels > 2 || track.channel_mask.is_some();
    let fmt = if extended { 40u32 } else { 16 };
    let size = 20 + u64::from(fmt) + bytes;
    let rf64 = size > u32::MAX as u64;
    let mut header = Vec::new();
    if rf64 {
        header.extend_from_slice(b"RF64\xff\xff\xff\xffWAVEds64");
        header.extend_from_slice(&28u32.to_le_bytes());
        header.extend_from_slice(&(size + 36).to_le_bytes());
        header.extend_from_slice(&bytes.to_le_bytes());
        header.extend_from_slice(&(track.frames() as u64).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
    } else {
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&(size as u32).to_le_bytes());
        header.extend_from_slice(b"WAVE");
    }
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&fmt.to_le_bytes());
    header.extend_from_slice(&(if extended { 0xfffeu16 } else { 3 }).to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&track.sample_rate.to_le_bytes());
    header.extend_from_slice(&rate.to_le_bytes());
    header.extend_from_slice(&align.to_le_bytes());
    header.extend_from_slice(&bits.to_le_bytes());
    if extended {
        header.extend_from_slice(&22u16.to_le_bytes());
        header.extend_from_slice(&bits.to_le_bytes());
        header.extend_from_slice(&track.channel_mask.unwrap_or(0).to_le_bytes());
        header.extend_from_slice(&[3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    }
    header.extend_from_slice(b"data");
    header.extend_from_slice(&(if rf64 { u32::MAX } else { bytes as u32 }).to_le_bytes());
    let mut out = BufWriter::new(File::create_new(path).map_err(|e| e.to_string())?);
    out.write_all(&header).map_err(|e| e.to_string())?;
    for (i, s) in track.samples.iter().enumerate() {
        if i % 65536 == 0 {
            check(stop)?;
        }
        match &track.source_f64_samples {
            Some(data) => out.write_all(&data[i].to_le_bytes()),
            None => out.write_all(&s.to_le_bytes()),
        }
        .map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}
