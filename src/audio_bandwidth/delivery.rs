//! Private sibling staging, independent decode and a single publication point.

use super::{audio_io, check, AudioFormat, MediaProgram, Soundtrack, R};
use crate::media_pipeline::{
    matroska_soundtrack, mkv,
    mp4::{self, sample_edits::soundtrack, Mp4Brand},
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
    bitrate_kbps: u32,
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

fn picture_times(track: &mp4::Mp4Track) -> R<Vec<u64>> {
    if track.timescale == 0 {
        return Err("Invalid picture timescale".into());
    }
    // Without an edit list the reader also reports the smallest positive
    // composition offset as a start delay. That offset is already in ctts.
    let delay = if track.edit_delay_ticks == 0 {
        0
    } else {
        track.start_delay_ms
    };
    let mut ticks = 0i128;
    let mut pts = Vec::with_capacity(track.sizes.len());
    for i in 0..track.sizes.len() {
        let time = ticks + i128::from(track.composition_offsets.get(i).copied().unwrap_or(0))
            - i128::from(track.media_start);
        let scale = i128::from(track.timescale);
        let ms = (time.max(0) * 1000 + scale / 2) / scale + i128::from(delay);
        pts.push(u64::try_from(ms).map_err(|_| "Picture timestamp overflow")?);
        ticks += i128::from(
            track
                .sample_durations
                .get(i)
                .copied()
                .unwrap_or(track.sample_delta),
        );
    }
    Ok(pts)
}

/// The shared audio decoder exposes compressed AVC/HEVC for cross-container
/// muxing. Same-container replacement can also copy other picture codecs.
/// Never treat a missing AVC/HEVC plane as proof of an audio-only source.
pub(super) fn picture(
    source: &Path,
    program: &MediaProgram,
    destination: Option<AudioFormat>,
) -> R<Option<(u32, u32)>> {
    if let Some(v) = &program.video_decoded {
        return Ok(Some((v.width as u32, v.height as u32)));
    }
    let (same_family, pictures): (bool, Vec<_>) = if soundtrack::is_movie(source)? {
        (
            matches!(destination, Some(AudioFormat::Mp4 | AudioFormat::Mov)),
            mp4::read_tracks(source)?
                .iter()
                .filter(|t| t.is_video())
                .map(|t| (t.width, t.height))
                .collect(),
        )
    } else if matroska(source)? {
        (
            destination == Some(AudioFormat::Mkv),
            mkv::read_mkv_metadata(source)?
                .tracks
                .iter()
                .filter(|t| t.track_type == 1)
                .map(|t| (t.width, t.height))
                .collect(),
        )
    } else {
        return Ok(None);
    };
    if !pictures.is_empty()
        && destination.is_some()
        && !same_family
        && (pictures.len() > 1 || !program.has_video())
    {
        return Err("Keep the input container family to retain all picture tracks".into());
    }
    Ok(pictures.first().copied())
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
    pub fn new(
        source: &Path,
        path: &'a Path,
        overwrite: bool,
        preview: bool,
        bitrate_kbps: u32,
    ) -> R<Self> {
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
                | AudioFormat::Mp3
                | AudioFormat::Mp2
                | AudioFormat::Aac
                | AudioFormat::Ac3
                | AudioFormat::Ogg
                | AudioFormat::Opus
        ) {
            return Err("Choose a supported audio or media destination".into());
        }
        let target = Self {
            path,
            format,
            bitrate_kbps,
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
                if source
                    .canonicalize()
                    .map_err(|e| format!("{}: {e}", source.display()))?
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

    pub fn validate(&self, source: &Path, program: &MediaProgram, rate: u32, video: bool) -> R<()> {
        if video && !self.format.supports_video() {
            return Err("Use MP4, MOV or MKV to retain the picture".into());
        }
        if program.audio.len() > 1 && !self.format.supports_multi_track() {
            return Err("Choose a multi-track output to retain every soundtrack".into());
        }
        if self.bitrate_kbps != 0 && !self.format.uses_lossy_bitrate() {
            return Err(format!(
                "Output format '{}' does not accept bitrate_kbps",
                self.format.extension()
            ));
        }
        for track in &program.audio {
            self.format
                .validate_bitrate_kbps(self.bitrate_kbps, Some(track.channels), false)?;
            if self.bitrate_kbps != 0
                && matches!(self.format, AudioFormat::M4a | AudioFormat::Mp4)
                && !matches!(track.channels, 1 | 2 | 3 | 4 | 5 | 6 | 8)
            {
                return Err(format!(
                    "Output format '{}' encodes {}-channel audio as lossless ALAC and cannot apply bitrate_kbps {}",
                    self.format.extension(),
                    track.channels,
                    self.bitrate_kbps
                ));
            }
        }
        if video
            && self.bitrate_kbps != 0
            && self.format == AudioFormat::Mp4
            && soundtrack::is_movie(source)?
        {
            let tracks = mp4::read_tracks(source)?;
            if tracks.iter().filter(|track| track.is_video()).count() != 1
                || program.video_compressed.is_none()
            {
                return Err(
                    "Lossy MP4 audio output requires one supported source picture track".into(),
                );
            }
        }
        // Reject unrepresentable clocks before allocating resampled planes.
        match self.format {
            AudioFormat::Wav => {
                wave_format(&program.audio[0], rate)?;
            }
            AudioFormat::Flac | AudioFormat::Mkv if rate > 0xF_FFFF => {
                return Err("FLAC sample rate exceeds the 20-bit stream field".into());
            }
            _ => (),
        }
        Ok(())
    }

    pub fn publish(
        self,
        source: &Path,
        program: &MediaProgram,
        flags: &[bool],
        video: bool,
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
                audio_io::verify_output_file(path, self.format, video, tracks.len())?;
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
                    v.pts_ms = Some(picture_times(t)?);
                }
                audio_io::write_matroska(
                    path,
                    picture.as_ref(),
                    &program.audio,
                    Some(flags),
                    &offsets,
                )?;
                audio_io::verify_output_file(path, self.format, video, program.audio.len())?;
            }
            AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac => {
                let brand = match self.format {
                    AudioFormat::Mp4 => Mp4Brand::Isom,
                    AudioFormat::Mov => Mp4Brand::QuickTime,
                    _ => Mp4Brand::M4a,
                };
                let movie_source = soundtrack::is_movie(source)?;
                let reencode_audio = movie_source
                    && self.bitrate_kbps != 0
                    && matches!(self.format, AudioFormat::M4a | AudioFormat::Mp4);
                if movie_source && !reencode_audio {
                    let tracks: Vec<_> = program
                        .audio
                        .iter()
                        .map(|track| soundtrack::Soundtrack {
                            channels: track.channels,
                            sample_rate: track.sample_rate,
                            samples: &track.samples,
                        })
                        .collect();
                    soundtrack::write_bandwidth(source, path, brand, &tracks, stop)?;
                } else {
                    let encoded = program
                        .video_decoded
                        .as_ref()
                        .map(audio_io::encode_decoded_video)
                        .transpose()?;
                    let picture = program.video_compressed.clone();
                    let mut offsets = Vec::new();
                    let mut video_delay_ms = 0;
                    if movie_source {
                        let tracks = mp4::read_tracks(source)?;
                        offsets.extend(
                            tracks
                                .iter()
                                .filter(|track| track.is_audio())
                                .map(|track| track.start_delay_ms),
                        );
                        if let Some(track) = tracks.iter().find(|track| track.is_video()) {
                            video_delay_ms = track.start_delay_ms;
                        }
                    } else if matroska(source)? {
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
                    audio_io::write_movie_tracks_with_video_delay(
                        path,
                        brand,
                        !self.format.uses_lossy_bitrate() || self.bitrate_kbps == 0,
                        picture.as_ref().or(encoded.as_ref()),
                        &program.audio,
                        Some(flags),
                        if self.format.uses_lossy_bitrate() {
                            self.bitrate_kbps
                        } else {
                            0
                        },
                        &offsets,
                        video_delay_ms,
                    )?;
                }
                audio_io::verify_output_file(path, self.format, video, program.audio.len())?;
            }
            _ => {
                audio_io::write_media_preserving_order(
                    path,
                    program,
                    flags,
                    None,
                    self.bitrate_kbps,
                )?;
                audio_io::verify_output_file(path, self.format, video, program.audio.len())?;
            }
        }
        check(stop)?;
        verify(source, path, program, flags, self.format)?;
        // Windows rejects FlushFileBuffers on a read-only handle, so the
        // staged output is reopened with write access before the flush.
        let file = fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| e.to_string())?;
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

fn verify(
    source: &Path,
    path: &Path,
    expected: &MediaProgram,
    flags: &[bool],
    format: AudioFormat,
) -> R<()> {
    let (actual, defaults) = audio_io::read_media_container_order(path)?;
    if expected.audio.len() != actual.audio.len() || defaults != flags {
        return Err("Staged media changed the soundtrack count or default track".into());
    }
    for (i, (a, b)) in actual.audio.iter().zip(&expected.audio).enumerate() {
        if format.uses_lossy_bitrate() {
            if a.channels != b.channels || a.sample_rate == 0 || a.samples.is_empty() {
                return Err(format!(
                    "Output track {i} failed the decoded audio integrity check"
                ));
            }
            let expected_duration = b.frames() as f64 / f64::from(b.sample_rate);
            let actual_duration = a.frames() as f64 / f64::from(a.sample_rate);
            let frame_samples = match format {
                // The in-process MPEG writer flushes its analysis and
                // synthesis filterbanks with one extra frame before the
                // final whole-frame padding is applied.
                AudioFormat::Mp3 | AudioFormat::Mp2 => 2 * 1152,
                // The in-process AAC-LC writer pads the final block plus one
                // 1024-sample MDCT overlap flush frame so all samples decode.
                AudioFormat::Aac | AudioFormat::M4a | AudioFormat::Mp4 => 2 * 1024,
                AudioFormat::Ac3 => 1536,
                AudioFormat::Opus => 960,
                AudioFormat::Ogg => 1024,
                AudioFormat::Wav
                | AudioFormat::Aiff
                | AudioFormat::Aifc
                | AudioFormat::Flac
                | AudioFormat::Alac
                | AudioFormat::Mkv
                | AudioFormat::Mov => 0,
            };
            let duration_tolerance = f64::from(frame_samples) / f64::from(a.sample_rate);
            if (actual_duration - expected_duration).abs() > duration_tolerance {
                return Err(format!(
                    "Output track {i} changed duration beyond codec-frame padding"
                ));
            }
            if a.samples.iter().any(|sample| !sample.is_finite()) {
                return Err(format!(
                    "Output track {i} contains a nonfinite decoded sample"
                ));
            }
            continue;
        }
        if (a.sample_rate, a.channels, a.frames()) != (b.sample_rate, b.channels, b.frames()) {
            return Err(format!(
                "Output track {i} changed the requested rate, channel count or frame count"
            ));
        }
        if let Some(precise) = &b.source_f64_samples {
            if a.source_f64_samples.as_ref().is_none_or(|decoded| {
                decoded
                    .iter()
                    .zip(precise)
                    .any(|(x, y)| x.to_bits() != y.to_bits())
            }) {
                return Err(format!("Output track {i} changed double-precision samples"));
            }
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
                || v.config_record != original.config_record
                || v.sample_fourcc != original.sample_fourcc
            {
                return Err("Output changed the picture samples or dimensions".into());
            }
            let clock_matches = match (&original.pts_ms, &v.pts_ms) {
                (Some(pts), None) | (None, Some(pts)) => {
                    let to_matroska = v.pts_ms.is_some();
                    let tracks = mp4::read_tracks(if to_matroska { source } else { path })?;
                    let video = tracks
                        .iter()
                        .find(|t| t.is_video())
                        .ok_or("Missing picture clock")?;
                    let mut times = picture_times(video)?;
                    if to_matroska {
                        // The Matroska muxer rebases the earliest packet to zero.
                        let origin = times
                            .iter()
                            .copied()
                            .chain(
                                tracks
                                    .iter()
                                    .filter(|t| t.is_audio())
                                    .map(|t| t.start_delay_ms),
                            )
                            .min()
                            .unwrap_or(0);
                        times.iter_mut().for_each(|t| *t -= origin);
                    }
                    &times == pts
                }
                _ => {
                    v.timescale == original.timescale
                        && v.durations == original.durations
                        && v.pts_ms == original.pts_ms
                        && v.composition_offsets == original.composition_offsets
                }
            };
            if !clock_matches {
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

fn wave_format(track: &Soundtrack, sample_rate: u32) -> R<(u16, u16, u16, u32)> {
    let bits = if track.source_f64_samples.is_some() {
        64u16
    } else {
        32
    };
    let channels = u16::try_from(track.channels).map_err(|_| "WAV channel count overflow")?;
    let align = channels
        .checked_mul(bits / 8)
        .ok_or("WAV block size overflow")?;
    let rate = sample_rate
        .checked_mul(u32::from(align))
        .ok_or("WAV byte rate overflow")?;
    Ok((bits, channels, align, rate))
}

/// IEEE float WAVE, retaining explicit speaker masks and double precision.
/// RF64 promotes only the size fields when the RIFF clock runs out of bits.
fn wave(path: &Path, track: &Soundtrack, stop: &AtomicBool) -> R<()> {
    let (bits, channels, align, rate) = wave_format(track, track.sample_rate)?;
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
