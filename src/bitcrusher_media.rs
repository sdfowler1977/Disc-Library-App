// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! File and preview paths share the same clock, quantizer and worker pool.
mod movie;
mod wave;

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::compute::ConversionSchedule;
use crate::media_pipeline::mkv;
use crate::memory_budget::{self, BudgetPolicy, ResourceMode};
use disc_library::audio_bitcrusher::{Bitcrusher, Settings};
use disc_library::audio_codecs::AudioFormat;
use disc_os_ffi::audio_out::{AudioOutputSink, AudioOutputStats};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

pub struct Request<'a> {
    pub source: &'a Path,
    pub output: Option<&'a Path>,
    pub settings: Settings,
    pub track: Option<usize>,
    pub overwrite: bool,
    pub hardware: bool,
    pub bitrate_kbps: u32,
    pub workers: usize,
    pub buffer_frames: usize,
    pub mode: Option<ResourceMode>,
}

pub struct Track {
    pub index: usize,
    pub channels: usize,
    pub rate: u32,
    pub effective_rate_hz: f64,
    pub frames: u64,
    pub buffer_frames: usize,
    pub peak: f64,
    pub changed: u64,
}

pub struct Report {
    pub tracks: Vec<Track>,
    pub audio_tracks: usize,
    pub video_preserved: bool,
    pub bytes: u64,
    pub mode: ResourceMode,
    pub workers: usize,
    pub participants: usize,
    pub monitor: Option<AudioOutputStats>,
}

struct Session<'a> {
    request: &'a Request<'a>,
    cancel: Option<&'a AtomicBool>,
    pool: ConversionSchedule,
    policy: BudgetPolicy,
}

impl Request<'_> {
    pub fn run(&self, cancel: Option<&AtomicBool>) -> R<Report> {
        self.settings.validate()?;
        let mut config = memory_budget::effective_config();
        if let Some(mode) = self.mode {
            config.mode = mode;
        }
        let _local = memory_budget::enter_local_config(config);
        let policy = memory_budget::shared_system_policy();
        let limits = policy.runtime_limits();
        let workers = if self.workers == 0 {
            limits.parallel_encodes
        } else {
            self.workers
        };
        let mut pool = ConversionSchedule::new(workers, limits.io_chunk_bytes);
        pool.memory_bytes = policy.system_ceiling();
        let session = Session {
            request: self,
            cancel,
            pool,
            policy,
        };
        session.pool.run(|| session.run())
    }
}

impl Session<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
            || disc_os_ffi::fs::shutdown_requested()
    }

    fn check(&self) -> R<()> {
        if self.cancelled() {
            Err("Bitcrusher cancelled".into())
        } else {
            Ok(())
        }
    }

    fn reserve(&self, bytes: u64) -> R<Option<memory_budget::DispatchLease>> {
        if self.policy.mode.is_yolo() {
            Ok(None)
        } else {
            memory_budget::reserve_dispatch(&self.policy, bytes, None).map(Some)
        }
    }

    fn selected(&self, index: usize) -> bool {
        self.request
            .track
            .map_or(self.request.output.is_some() || index == 0, |t| t == index)
    }

    fn check_tracks(&self, count: usize) -> R<()> {
        if count == 0 {
            return Err("Source has no audio tracks".into());
        }
        if let Some(index) = self.request.track {
            if index >= count {
                return Err(format!(
                    "Audio track {index} does not exist ({count} tracks)"
                ));
            }
        }
        Ok(())
    }

    fn run(&self) -> R<Report> {
        self.check()?;
        let request = self.request;
        let source = request.source;
        audio_io::refuse_parent_dir_segments(source, "source")?;
        let meta = source
            .metadata()
            .map_err(|e| format!("{}: {e}", source.display()))?;
        if !meta.is_file() {
            return Err("Bitcrusher source must be a regular file".into());
        }
        let mut prefix = [0; 12];
        File::open(source)
            .and_then(|mut f| f.read_exact(&mut prefix))
            .map_err(|e| format!("Cannot read audio source {}: {e}", source.display()))?;
        let format = request
            .output
            .map(|p| AudioFormat::resolve_output(p, None))
            .transpose()?;
        let stage = request
            .output
            .map(|p| Stage::new(source, p, request.overwrite))
            .transpose()?;
        let output = stage.as_ref().map(|s| s.path.as_path());
        let mut report = Report {
            tracks: Vec::new(),
            audio_tracks: 0,
            video_preserved: false,
            bytes: 0,
            mode: self.policy.mode,
            workers: self.pool.workers,
            participants: 0,
            monitor: None,
        };
        if matches!(&prefix[..4], b"RIFF" | b"RF64")
            && &prefix[8..] == b"WAVE"
            && matches!(format, None | Some(AudioFormat::Wav))
        {
            wave::render(self, output, &mut report)?;
        } else if prefix.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
            self.matroska(output, format, &mut report)?;
        } else if matches!(
            &prefix[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
        ) {
            movie::render(self, output, format, &mut report)?;
        } else {
            self.media(output, format, &mut report)?;
        }
        self.check()?;
        report.participants = self.pool.observed_workers();
        if report.tracks.is_empty() || report.tracks.iter().any(|track| track.frames == 0) {
            return Err("Source carries no audio samples".into());
        }
        if let Some(stage) = stage {
            report.bytes = stage.publish(self)?;
        }
        Ok(report)
    }

    fn matroska(
        &self,
        output: Option<&Path>,
        format: Option<AudioFormat>,
        report: &mut Report,
    ) -> R<()> {
        let source = self.request.source;
        let meta = mkv::read_mkv_metadata(source)?;
        let video = meta.tracks.iter().any(|t| t.track_type == 1);
        if format.is_some_and(|f| f != AudioFormat::Mkv) {
            if video {
                return Err("Use an MKV output to retain all video tracks and timing".into());
            }
            return self.media(output, format, report);
        }
        if output.is_some() && self.request.bitrate_kbps != 0 {
            return Err("Matroska soundtrack replacement is lossless. Omit bitrate_kbps.".into());
        }
        let audio = meta.tracks.iter().filter(|t| t.track_type == 2);
        report.audio_tracks = audio.clone().count();
        self.check_tracks(report.audio_tracks)?;
        let mut replacements = std::collections::BTreeMap::new();
        let mut leases = Vec::new();
        for (index, tr) in audio.enumerate() {
            if !self.selected(index) {
                continue;
            }
            self.check()?;
            let (mut track, _, _, _) = crate::legacy_footage::read_matroska_audio_track_with_peak(
                source,
                index,
                Some(self.policy.system_ceiling()),
                false,
            )?;
            leases.push(self.reserve((track.samples.capacity() as u64).saturating_mul(4))?);
            self.track(index, &mut track, report)?;
            replacements.insert(
                tr.track_number,
                disc_library::audio_codecs::PcmTrack::new(
                    track.sample_rate,
                    track.channels,
                    track.samples,
                ),
            );
        }
        if let Some(path) = output {
            if self.bypass(format) {
                self.copy_source(path)?;
            } else {
                mkv::soundtrack::write(source, path, &meta, replacements, || self.cancelled())?;
            }
            let after = mkv::read_mkv_metadata(path)?;
            if after.tracks.len() != meta.tracks.len()
                || after.duration_ms != meta.duration_ms
                || after.timestamp_scale != meta.timestamp_scale
                || after.chapters != meta.chapters
                || after.tracks.iter().zip(&meta.tracks).any(|(new, old)| {
                    new.track_number != old.track_number
                        || new.track_type != old.track_type
                        || new.language != old.language
                        || new.name != old.name
                        || new.width != old.width
                        || new.height != old.height
                })
            {
                return Err("Matroska playback metadata changed".into());
            }
            report.video_preserved = video;
        }
        Ok(())
    }

    fn media(
        &self,
        output: Option<&Path>,
        format: Option<AudioFormat>,
        report: &mut Report,
    ) -> R<()> {
        let source = self.request.source;
        let (_, bytes) = crate::conversion_resources::audio_footprint(source);
        let _lease = self.reserve(bytes)?;
        let (mut program, defaults) = audio_io::read_media_container_order(source)?;
        report.audio_tracks = program.audio.len();
        self.check_tracks(report.audio_tracks)?;
        if program.has_video() && format.is_some_and(|fmt| !fmt.supports_video()) {
            return Err("Choose a movie output to retain the video".into());
        }
        for (i, track) in program.audio.iter_mut().enumerate() {
            if self.selected(i) {
                self.track(i, track, report)?;
            }
        }
        self.check()?;
        if let Some(path) = output {
            if self.bypass(format) {
                self.copy_source(path)?;
                report.video_preserved = program.has_video();
            } else {
                let receipt = audio_io::write_media_preserving_order(
                    path,
                    &program,
                    &defaults,
                    None,
                    self.request.bitrate_kbps,
                )?;
                report.video_preserved = receipt.video_preserved;
            }
        }
        Ok(())
    }

    fn bypass(&self, format: Option<AudioFormat>) -> bool {
        self.request.settings.mix == 0.0
            && self.request.bitrate_kbps == 0
            && format.is_some()
            && format == AudioFormat::from_path(self.request.source)
    }

    fn copy_source(&self, path: &Path) -> R<()> {
        let mut source = File::open(self.request.source).map_err(|e| e.to_string())?;
        let mut file = File::create_new(path).map_err(|e| e.to_string())?;
        self.copy(&mut source, &mut file, source_length(self.request.source)?)
    }

    fn copy(&self, input: &mut File, output: &mut impl Write, mut left: u64) -> R<()> {
        while left != 0 {
            self.check()?;
            let count = std::io::copy(&mut input.take(left.min(self.pool.io_bytes as u64)), output)
                .map_err(|e| e.to_string())?;
            if count == 0 {
                return Err("Truncated audio data".into());
            }
            left -= count;
        }
        Ok(())
    }

    fn track(&self, index: usize, track: &mut Soundtrack, report: &mut Report) -> R<()> {
        let frames = track.frames();
        let channels = track.channels;
        if frames == 0 || channels == 0 || frames * channels != track.samples.len() {
            return Err(format!("Invalid or empty audio track {index}"));
        }
        let mut stream = Stream::new(self, index, track.sample_rate, channels, frames)?;
        for first in (0..frames).step_by(stream.stats.buffer_frames) {
            let end = (first + stream.stats.buffer_frames).min(frames);
            let range = first * channels..end * channels;
            let input;
            let samples = if let Some(exact) = &track.source_f64_samples {
                exact.get(range.clone()).ok_or("Incomplete audio plane")?
            } else {
                input = track.samples[range.clone()]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                &input
            };
            let processed = stream.process(self, samples)?;
            if let Some(exact) = &mut track.source_f64_samples {
                exact[range.clone()].copy_from_slice(&processed);
            }
            for (dst, x) in track.samples[range].iter_mut().zip(processed) {
                *dst = x as f32;
            }
        }
        stream.finish(report);
        Ok(())
    }
}

fn source_length(path: &Path) -> R<u64> {
    path.metadata().map(|m| m.len()).map_err(|e| e.to_string())
}

struct Stream {
    processor: Bitcrusher,
    stats: Track,
    monitor: Option<AudioOutputSink>,
    start: Instant,
    _lease: Option<memory_budget::DispatchLease>,
}

impl Stream {
    fn new(session: &Session, index: usize, rate: u32, channels: usize, frames: usize) -> R<Self> {
        if rate == 0 || channels == 0 || frames == 0 {
            return Err("Empty or invalid audio".into());
        }
        let request = session.request;
        let buffer_frames = if request.buffer_frames == 0 {
            (session.pool.io_bytes / (channels * size_of::<f64>())).max(1)
        } else {
            request.buffer_frames
        }
        .min(frames);
        // Input, worker results, contiguous output and encoded PCM. Hold
        // state is one interleaved frame per participating worker.
        let bytes = (buffer_frames as u64)
            .saturating_mul(channels as u64)
            .saturating_mul(32)
            .saturating_add(
                (session.pool.workers.min(buffer_frames) as u64 + 2)
                    .saturating_mul(channels as u64)
                    .saturating_mul(8),
            );
        let lease = session.reserve(bytes)?;
        let monitor = request
            .output
            .is_none()
            .then(|| AudioOutputSink::open(rate, request.hardware));
        let processor = Bitcrusher::new(request.settings, channels, rate)?;
        let effective_rate_hz = processor.effective_rate_hz();
        Ok(Self {
            processor,
            stats: Track {
                index,
                channels,
                rate,
                effective_rate_hz,
                frames: 0,
                buffer_frames,
                peak: 0.0,
                changed: 0,
            },
            monitor,
            start: Instant::now(),
            _lease: lease,
        })
    }

    fn process(&mut self, session: &Session, input: &[f64]) -> R<Vec<f64>> {
        session.check()?;
        let output = self
            .processor
            .process(input, &session.pool, &|| session.cancelled())?;
        self.stats.frames = self.processor.frames();
        for (&x, &y) in input.iter().zip(&output) {
            self.stats.peak = self.stats.peak.max(y.abs());
            self.stats.changed += u64::from(x != y);
        }
        if let Some(sink) = &mut self.monitor {
            let channels = u16::try_from(self.stats.channels)
                .map_err(|_| "Unsupported monitor channel count")?;
            // Pace hardware playback in 20 ms (1/50 s) real-time audio frames
            // (RFC 6716 standard 20 ms interactive audio frame duration) so
            // cancellation responds promptly without draining a whole track.
            let rate = self.stats.rate;
            let mut played = self.stats.frames - (output.len() / self.stats.channels) as u64;
            for part in output.chunks((rate as usize / 50).max(1) * self.stats.channels) {
                // Convert normalized [-1, 1] audio to 16-bit signed two's-complement
                // PCM (i16::MIN..=i16::MAX, full scale 2^15 = 32768).
                let pcm: Vec<i16> = part.iter().map(|&x| (x * 32768.0).round() as i16).collect();
                sink.write_pcm_i16(&pcm, rate, channels);
                played += (part.len() / self.stats.channels) as u64;
                if sink.stats().hardware_active {
                    let expected = Duration::from_secs_f64(played as f64 / f64::from(rate));
                    if let Some(delay) = expected.checked_sub(self.start.elapsed()) {
                        std::thread::sleep(delay);
                    }
                }
                if session.cancelled() {
                    sink.pause_and_flush();
                    return Err("Bitcrusher preview cancelled".into());
                }
            }
        }
        Ok(output)
    }

    fn finish(self, report: &mut Report) {
        report.monitor = self.monitor.map(|s| s.stats());
        report.tracks.push(self.stats);
    }
}

// The media writers expect a new extension-bearing path. An exclusive
// sibling directory keeps their intermediate files private on the same
// filesystem. Only the final atomic operation can touch the destination.
struct Stage {
    path: PathBuf,
    directory: PathBuf,
}

impl Stage {
    fn new(source: &Path, output: &Path, overwrite: bool) -> R<Self> {
        audio_io::refuse_parent_dir_segments(output, "output")?;
        check_destination(source, output, overwrite)?;
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        use std::hash::{BuildHasher, RandomState};
        let nonce = RandomState::new().hash_one(output);
        let directory = parent.join(format!(".bitcrusher-{nonce:016x}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&directory)
            .map_err(|e| format!("Cannot stage output: {e}"))?;
        Ok(Self {
            path: directory.join(output.file_name().ok_or("Missing output name")?),
            directory,
        })
    }

    fn publish(self, session: &Session) -> R<u64> {
        let request = session.request;
        let output = request.output.ok_or("Missing output")?;
        let file = File::options()
            .write(true)
            .open(&self.path)
            .map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        if len == 0 {
            return Err("No media was written".into());
        }
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        check_destination(request.source, output, request.overwrite)?;
        session.check()?;
        if request.overwrite {
            fs::rename(&self.path, output)
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&self.path, output)
        }
        .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
        Ok(len)
    }
}

fn check_destination(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    match output.symlink_metadata() {
        Ok(meta) if !meta.is_file() => Err("Output must be a regular file".into()),
        Ok(_) if disc_os_ffi::fs::same_file_identity(source, output) => {
            Err("Source and output must be different files".into())
        }
        Ok(_) if !overwrite => Err("Output already exists. Enable overwrite to replace it.".into()),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(&self.directory);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use disc_library::audio_bitcrusher::Dither;

    #[test]
    fn bitcrusher_cancellation_after_encoding_and_no_replace_race_protect_the_destination() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bitcrusher-cancel");
        let source = data.path.join("tone.wav");
        let output = data.path.join("existing.wav");
        let samples = (0..4800).map(|i| (i as f32 * 0.04).sin() * 0.2).collect();
        crate::audio_mastering::write_wave(
            &source,
            &Soundtrack::new(48000, 1, samples),
            crate::audio_mastering::WaveFormat::Pcm16,
        )
        .unwrap();
        let original = fs::read(&source).unwrap();
        for overwrite in [true, false] {
            if overwrite {
                fs::write(&output, &original).unwrap();
            }
            let request = Request {
                source: &source,
                output: Some(&output),
                track: None,
                overwrite,
                hardware: false,
                bitrate_kbps: 0,
                workers: 3,
                buffer_frames: 67,
                mode: None,
                settings: Settings {
                    bit_depth: 4.0,
                    rate_divisor: 3.0,
                    dither: Dither::Off,
                    seed: 0,
                    mix: 1.0,
                    ..Settings::default()
                },
            };
            let cancel = AtomicBool::new(false);
            let session = Session {
                request: &request,
                cancel: Some(&cancel),
                pool: ConversionSchedule::new(3, 65536),
                policy: memory_budget::shared_system_policy(),
            };
            let stage = Stage::new(&source, &output, overwrite).unwrap();
            let directory = stage.directory.clone();
            let staged_request = Request {
                output: Some(&stage.path),
                ..request
            };
            let report = staged_request.run(Some(&cancel)).unwrap();
            assert!(report.tracks[0].changed > 0);
            assert_ne!(fs::read(&stage.path).unwrap(), original);
            if overwrite {
                cancel.store(true, Ordering::Release);
            } else {
                fs::write(&output, &original).unwrap();
            }
            let error = stage.publish(&session).unwrap_err();
            assert!(
                error.contains(if overwrite {
                    "cancelled"
                } else {
                    "already exists"
                }),
                "{error}"
            );
            assert_eq!(fs::read(&output).unwrap(), original);
            assert!(!directory.exists());
            fs::remove_file(&output).unwrap();
        }
    }
}
