//! Same-directory staging keeps a failed decode, encode, verification or
//! cancellation from changing the named destination.
use super::{check_cancel, AudioFormat, Settings, R};
use crate::audio_io;
use crate::audio_mastering::{self, Soundtrack};
use crate::media_pipeline::{aac::AacEncoder, compute::ConversionSchedule, mkv, mp4};
use disc_library::audio_codecs::{alac, PcmTrack};
use disc_library::audio_dereverberation::{reservation, Processor};
use disc_library::media_organizer::{probe_magic, MediaSignature};
use disc_library::memory_budget;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Stage {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output.parent().ok_or("Missing output directory")?;
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        loop {
            let dir = parent.join(format!(
                ".soundtrack-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage output: {e}")),
            }
        }
    }
}

fn path<'a>(input: &'a Value, key: &str) -> R<&'a Path> {
    let name = input[key]
        .as_str()
        .filter(|s| !s.trim().is_empty() && !s.contains(char::is_control))
        .ok_or_else(|| format!("A {key} path is required"))?;
    let path = Path::new(name);
    audio_io::refuse_parent_dir_segments(path, key)?;
    Ok(path)
}

pub(super) fn render(input: &Value, settings: Settings, cancel: Option<&AtomicBool>) -> R<Value> {
    let source = path(input, "source")?;
    let output = path(input, "output")?;
    let format = AudioFormat::resolve_output(output, input["format"].as_str())?;
    let index =
        usize::try_from(input["track"].as_u64().unwrap_or(0)).map_err(|_| "Invalid track")?;
    let bitrate = u32::try_from(input["bitrate_kbps"].as_u64().unwrap_or(0))
        .map_err(|_| "Invalid bitrate")?;
    let overwrite = input["overwrite"].as_bool().unwrap_or(false);
    if !source.is_file() {
        return Err(format!(
            "Source is missing or not a file: {}",
            source.display()
        ));
    }
    if let Ok(meta) = fs::symlink_metadata(output) {
        if !meta.is_file() || !overwrite {
            return Err(format!("Output already exists: {}", output.display()));
        }
        let canonical = |p: &Path| p.canonicalize().map_err(|e| e.to_string());
        if canonical(source)? == canonical(output)? {
            return Err("Choose an output different from the source".into());
        }
    }
    let _local = memory_budget::enter_local_config(settings.budget());
    let policy = memory_budget::shared_system_policy();
    let (size, estimate) = crate::conversion_resources::audio_footprint(source);
    let mut lease = reservation(&policy, estimate)?;
    let io = memory_budget::shared_io_chunk_bytes()
        .unwrap_or_else(|| memory_budget::delivery_chunk_bytes(&policy, 1 << 20));
    let schedule = ConversionSchedule::new(settings.worker_count(), io);
    let stage = Stage::new(output)?;
    let staged = stage
        .0
        .join(output.file_name().ok_or("Missing output name")?);
    let mut report = schedule.run(|| {
        check_cancel(cancel)?;
        let mut media = Media::open(source, format, index, policy.system_ceiling(), cancel)?;
        if media.video && !format.supports_video() {
            return Err("A video source requires a video output (mp4, mov or mkv)".into());
        }
        let pcm_bytes = media.program.audio.iter().fold(0u64, |sum, t| {
            sum.saturating_add((t.samples.len() as u64).saturating_mul(32))
        });
        let working_set = size.saturating_mul(2).saturating_add(pcm_bytes);
        lease.resize(&policy, estimate.max(working_set))?;
        let track = media
            .program
            .audio
            .get_mut(media.selected)
            .ok_or_else(|| format!("Missing soundtrack {index}"))?;
        if track.frames() == 0 {
            return Err("The soundtrack is empty".into());
        }
        if bitrate > 0 {
            format.validate_bitrate_kbps(bitrate, Some(track.channels), true)?;
        }
        let rate = track.sample_rate;
        let channels = track.channels;
        let frames = track.frames();
        let mut exact = track
            .source_f64_samples
            .take()
            .unwrap_or_else(|| track.samples.iter().map(|&s| f64::from(s)).collect());
        check_cancel(cancel)?;
        let mut processor = Processor::new(rate, channels, settings)?;
        let before = energy(&exact);
        processor.process(&mut exact, cancel)?;
        let after = energy(&exact);
        let workers = processor.workers_used();
        let measured = processor.estimate();
        drop(processor);
        check_cancel(cancel)?;
        let copy =
            settings.bypass() && bitrate == 0 && AudioFormat::from_path(source) == Some(format);
        if copy {
            fs::copy(source, &staged).map_err(|e| e.to_string())?;
        } else {
            media.write(source, &staged, format, bitrate, &exact, cancel)?;
        }
        check_cancel(cancel)?;
        if copy || !matches!(media.layout, Layout::Conversion(_)) {
            audio_io::verify_output_file(&staged, format, media.video, media.count)?;
        }
        Ok::<_, String>(json!({
            "action": "render", "source": source, "output": output, "format": format.extension(),
            "track": index, "audio_tracks": media.count, "video_preserved": media.video,
            "sample_rate": rate, "channels": channels, "frames": frames, "settings": settings,
            "estimated_decay_s": measured, "decay_s": measured.unwrap_or(settings.decay_s),
            "input_rms": (before / exact.len() as f64).sqrt(),
            "output_rms": (after / exact.len() as f64).sqrt(),
            "workers": schedule.workers, "workers_used": workers, "resource_mode": policy.mode.key()
        }))
    })?;
    report["bytes"] = json!(publish_staged(&staged, output, overwrite, cancel)?);
    Ok(report)
}

/// Sync the finished staged file and publish it to `output`.
///
/// Windows denies FlushFileBuffers on a read-only handle, so the staged file is
/// reopened with write access before syncing (os error 5 otherwise). A
/// no-overwrite publish moves the staged file without replacing an existing
/// destination, falling back to a hard link only when the filesystem rejects
/// atomic no-replace moves; an overwrite publish renames over the destination.
/// Returns the published size in bytes.
fn publish_staged(
    staged: &Path,
    output: &Path,
    overwrite: bool,
    cancel: Option<&AtomicBool>,
) -> R<u64> {
    let file = File::options()
        .write(true)
        .open(staged)
        .map_err(|e| e.to_string())?;
    let bytes = file.metadata().map_err(|e| e.to_string())?.len();
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    check_cancel(cancel)?;
    if overwrite {
        fs::rename(staged, output)
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(staged, output).or_else(|e| {
            if e.kind() == std::io::ErrorKind::Unsupported {
                fs::hard_link(staged, output)
            } else {
                Err(e)
            }
        })
    }
    .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
    Ok(bytes)
}

// In a matching movie container only the chosen soundtrack needs decoding.
// Retain packet tables for copying all other streams on their own clocks.
enum Layout {
    Movie(Vec<mp4::Mp4Track>, usize),
    Matroska(usize),
    Wave(Vec<u8>, audio_mastering::WavePayload),
    Conversion(Vec<bool>),
}

struct Media {
    program: audio_io::MediaProgram,
    layout: Layout,
    selected: usize,
    count: usize,
    video: bool,
}

impl Media {
    fn open(
        source: &Path,
        format: AudioFormat,
        index: usize,
        budget: u64,
        cancel: Option<&AtomicBool>,
    ) -> R<Self> {
        let mut file = File::open(source).map_err(|e| e.to_string())?;
        let mut signature = [0; 64];
        let n = file.read(&mut signature).map_err(|e| e.to_string())?;
        let kind = probe_magic(&signature[..n]);
        match (kind, format) {
            (
                Some(MediaSignature::IsoBaseMedia),
                AudioFormat::Mp4 | AudioFormat::M4a | AudioFormat::Alac,
            )
            | (Some(MediaSignature::QuickTime), AudioFormat::Mov) => {
                let tracks = mp4::read_tracks(source)?;
                let mut sounds = tracks.iter().enumerate().filter(|(_, t)| t.is_audio());
                let count = sounds.clone().count();
                let (actual, audio) = sounds
                    .nth(index)
                    .ok_or_else(|| format!("Missing soundtrack {index}"))?;
                let sound = audio_io::decode_movie_audio(source, &mut file, vec![audio])?;
                let video = tracks.iter().any(|t| t.is_video());
                Ok(Self {
                    program: audio_io::MediaProgram::audio_only(sound),
                    layout: Layout::Movie(tracks, actual),
                    selected: 0,
                    count,
                    video,
                })
            }
            (Some(MediaSignature::Matroska), AudioFormat::Mkv) => {
                let meta = crate::media_pipeline::mkv::read_mkv_metadata(source)?;
                let count = meta.tracks.iter().filter(|t| t.track_type == 2).count();
                let video = meta.tracks.iter().any(|t| t.track_type == 1);
                let audio = meta
                    .tracks
                    .iter()
                    .filter(|t| t.track_type == 2)
                    .nth(index)
                    .ok_or_else(|| format!("Missing soundtrack {index}"))?;
                let track = if audio.wide_pcm() {
                    wide_matroska_pcm(source, audio, cancel)?
                } else {
                    crate::legacy_footage::read_matroska_audio_track_with_peak(
                        source,
                        index,
                        Some(budget),
                        false,
                    )?
                    .0
                };
                Ok(Self {
                    program: audio_io::MediaProgram::audio_only(vec![track]),
                    layout: Layout::Matroska(index),
                    selected: 0,
                    count,
                    video,
                })
            }
            (Some(MediaSignature::Wave), AudioFormat::Wav) => {
                let bytes = crate::conversion_resources::read(source)?;
                let wave = audio_mastering::wave_payload(&bytes)?;
                let mut track = audio_mastering::decode_wave(&bytes)?;
                let raw = &bytes[wave.sound.clone()];
                if raw.len() != track.samples.len() * usize::from(wave.bits / 8) {
                    return Err("Invalid or incomplete WAVE frames".into());
                }
                if wave.code == 1 && wave.bits == 32 {
                    track.source_f64_samples = Some(
                        raw.chunks_exact(4)
                            .map(|word| {
                                f64::from(i32::from_le_bytes(word.try_into().unwrap()))
                                    / 2147483648.0
                            })
                            .collect(),
                    );
                }
                Ok(Self {
                    program: audio_io::MediaProgram::audio_only(vec![track]),
                    layout: Layout::Wave(bytes, wave),
                    selected: index,
                    count: 1,
                    video: false,
                })
            }
            _ => {
                let (program, defaults) = audio_io::read_media_container_order(source)?;
                Ok(Self {
                    video: program.has_video(),
                    count: program.audio.len(),
                    program,
                    layout: Layout::Conversion(defaults),
                    selected: index,
                })
            }
        }
    }

    fn write(
        &mut self,
        source: &Path,
        staged: &Path,
        format: AudioFormat,
        bitrate: u32,
        exact: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        if let Layout::Wave(bytes, wave) = &mut self.layout {
            pack_wave(bytes, wave, exact);
            return fs::write(staged, bytes).map_err(|e| e.to_string());
        }
        let track = &mut self.program.audio[self.selected];
        for (dst, &x) in track.samples.iter_mut().zip(exact) {
            *dst = x as f32;
            if !dst.is_finite() {
                return Err("The soundtrack exceeds the working sample range".into());
            }
        }
        match &self.layout {
            Layout::Movie(tracks, actual) => {
                let (spec, packets) = movie_packets(track, bitrate, format, exact)?;
                let file = File::create_new(staged).map_err(|e| e.to_string())?;
                mp4::sample_edits::replace_soundtrack_packets(
                    source, file, tracks, *actual, &spec, packets, cancel,
                )
            }
            Layout::Matroska(index) => matroska(source, staged, track, exact, *index, cancel),
            Layout::Conversion(defaults) => {
                // The media writer reopens and verifies its own output.
                audio_io::write_media_preserving_order(
                    staged,
                    &self.program,
                    defaults,
                    Some(format.extension()),
                    bitrate,
                )?;
                Ok(())
            }
            Layout::Wave(..) => unreachable!(),
        }
    }
}

fn energy(samples: &[f64]) -> f64 {
    samples.iter().map(|x| x * x).sum()
}

fn pack_wave(bytes: &mut [u8], wave: &audio_mastering::WavePayload, samples: &[f64]) {
    let stride = usize::from(wave.bits / 8);
    for (out, &x) in bytes[wave.sound.clone()]
        .chunks_exact_mut(stride)
        .zip(samples)
    {
        match (wave.code, wave.bits) {
            (3, 64) => out.copy_from_slice(&x.to_le_bytes()),
            (3, 32) => out.copy_from_slice(&(x as f32).to_le_bytes()),
            (1, 8) => out[0] = ((x * 128.0).round() + 128.0).clamp(0.0, 255.0) as u8,
            _ => {
                let scale = (1u64 << (wave.bits - 1)) as f64;
                let word = (x * scale).round().clamp(-scale, scale - 1.0) as i32;
                out.copy_from_slice(&word.to_le_bytes()[..stride]);
            }
        }
    }
}

type Packets = Vec<(Vec<u8>, u32)>;

fn movie_packets(
    track: &Soundtrack,
    bitrate: u32,
    format: AudioFormat,
    exact: &[f64],
) -> R<(mp4::AudioTrackSpec, Packets)> {
    let (channels, rate) = (
        u16::try_from(track.channels).map_err(|_| "Too many audio channels")?,
        track.sample_rate,
    );
    if bitrate != 0 {
        if AacEncoder::nearest_sample_rate(rate) != rate
            || !matches!(channels, 1 | 2 | 3 | 4 | 5 | 6 | 8)
        {
            return Err(
                "The requested bitrate requires an AAC-compatible clock and channel layout".into(),
            );
        }
        let encoder = AacEncoder::new(rate, channels, bitrate);
        let spec = mp4::AudioTrackSpec::aac(
            &track.name,
            track.language,
            rate,
            channels,
            encoder.audio_specific_config(),
        );
        // Skip the additional overlap priming block. The last packet keeps
        // only its valid duration on the source clock.
        let packets = encoder
            .encode_pcm_f32(&track.samples, 0)
            .into_iter()
            .skip(1)
            .enumerate()
            .map(|(i, frame)| (frame.data, (track.frames() - i * 1024).min(1024) as u32))
            .collect();
        Ok((spec, packets))
    } else if format == AudioFormat::Mov && track.source_pcm_bits.is_some() {
        let depth = match (track.source_pcm_float, track.source_pcm_bits) {
            (true, Some(64)) => mp4::PcmDepth::Float64,
            (true, _) => mp4::PcmDepth::Float32,
            (false, Some(32)) => mp4::PcmDepth::Bits32,
            (false, Some(24)) => mp4::PcmDepth::Bits24,
            (false, _) => mp4::PcmDepth::Bits16,
        };
        let spec = mp4::AudioTrackSpec::pcm(&track.name, track.language, rate, channels, depth);
        let pcm = mp4::PcmFormat::output(depth);
        let packets = exact
            .chunks(track.channels * 4096)
            .map(|chunk| {
                let mut data = Vec::with_capacity(chunk.len() * usize::from(depth.bits() / 8));
                pcm.encode_f64(chunk, &mut data);
                (data, (chunk.len() / track.channels) as u32)
            })
            .collect();
        Ok((spec, packets))
    } else {
        let pcm = PcmTrack::new(rate, track.channels, track.samples.clone());
        let (cookie, packets) = alac::encode_alac_packets(&pcm)?;
        Ok((
            mp4::AudioTrackSpec::alac(&track.name, track.language, rate, channels, cookie),
            packets,
        ))
    }
}

fn wide_matroska_pcm(
    source: &Path,
    audio: &mkv::MkvDemuxTrack,
    cancel: Option<&AtomicBool>,
) -> R<Soundtrack> {
    let channels = usize::from(audio.channels);
    let stride = usize::from(audio.bit_depth / 8);
    if channels == 0 || audio.sample_rate == 0 {
        return Err("Missing PCM rate or channels".into());
    }
    let mut samples = Vec::new();
    mkv::stream_mkv_blocks(source, |_, block| {
        check_cancel(cancel)?;
        if block.track_number == audio.track_number {
            for frame in &block.frames {
                if frame.len() % (stride * channels) != 0 {
                    return Err("Incomplete Matroska PCM frame".into());
                }
                samples
                    .try_reserve(frame.len() / stride)
                    .map_err(|e| e.to_string())?;
                for word in frame.chunks_exact(stride) {
                    let x = match audio.codec_id.as_str() {
                        "A_PCM/FLOAT/IEEE" => f64::from_le_bytes(word.try_into().unwrap()),
                        "A_PCM/INT/BIG" => {
                            f64::from(i32::from_be_bytes(word.try_into().unwrap())) / 2147483648.0
                        }
                        _ => f64::from(i32::from_le_bytes(word.try_into().unwrap())) / 2147483648.0,
                    };
                    samples.push(x);
                }
            }
        }
        Ok(true)
    })?;
    let mut track = Soundtrack::new(
        audio.sample_rate,
        channels,
        samples.iter().map(|&s| s as f32).collect(),
    );
    track.source_f64_samples = Some(samples);
    Ok(track)
}

fn matroska(
    source: &Path,
    staged: &Path,
    track: &Soundtrack,
    exact: &[f64],
    index: usize,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let file = File::create_new(staged).map_err(|e| e.to_string())?;
    let (mut writer, meta, number) =
        mkv::MkvWriter::soundtrack(file, source, index, track.sample_rate, track.channels)?;
    let original = meta
        .tracks
        .iter()
        .find(|t| t.track_number == number)
        .ok_or("Missing sound description")?;
    let pcm = original.codec_id.starts_with("A_PCM/") && original.bit_depth != 0;
    let aac = original.codec_id.starts_with("A_AAC");
    let mut boundaries = Vec::new();
    if !pcm && !aac {
        // Convert absolute packet boundaries from the original media clock.
        // Rounding them separately as durations would accumulate drift.
        let mut first = None;
        mkv::stream_source_blocks(source, |_, block, raw| {
            check_cancel(cancel)?;
            if block.track_number == number {
                let start = *first.get_or_insert(raw.ticks());
                let elapsed = raw
                    .ticks()
                    .checked_sub(start)
                    .ok_or("Invalid audio timestamps")?;
                let samples = u128::from(elapsed)
                    .checked_mul(u128::from(meta.timestamp_scale))
                    .and_then(|n| n.checked_mul(u128::from(track.sample_rate)))
                    .and_then(|n| n.checked_add(500_000_000))
                    .ok_or("Invalid Matroska time scale")?;
                boundaries.push((samples / 1_000_000_000).min(track.frames() as u128) as usize);
            }
            Ok(true)
        })?;
        boundaries.push(track.frames());
    }
    let mut ends = boundaries.into_iter().skip(1);
    let mut frame = 0;
    mkv::stream_source_blocks(source, |_, block, raw| {
        check_cancel(cancel)?;
        if block.track_number != number {
            writer.soundtrack_block(raw, None)?;
            return Ok(true);
        }
        let end = if pcm {
            let stride = track.channels * usize::from(original.bit_depth.div_ceil(8));
            if block.frames.iter().any(|b| b.len() % stride != 0) {
                return Err("Incomplete Matroska PCM frame".into());
            }
            frame + block.frames.iter().map(|b| b.len() / stride).sum::<usize>()
        } else if aac {
            frame + 1024 * block.frames.len()
        } else {
            ends.next().ok_or("Incomplete Matroska audio timing")?
        };
        if end > track.frames() || end < frame {
            return Err("Invalid soundtrack block timing".into());
        }
        if end > frame {
            let range = frame * track.channels..end * track.channels;
            let bytes: Vec<_> = if original.wide_pcm() {
                exact[range].iter().flat_map(|x| x.to_le_bytes()).collect()
            } else {
                track.samples[range]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect()
            };
            writer.soundtrack_block(raw, Some(&bytes))?;
        }
        frame = end;
        Ok(true)
    })?;
    if frame != track.frames() {
        return Err("Incomplete Matroska soundtrack".into());
    }
    writer.finish_with_chapters(None, &meta.chapters)
}

#[cfg(test)]
mod tests {
    use super::publish_staged;
    use std::fs;
    use std::path::PathBuf;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("derev-publish-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    // The render postlude publishes a staged file, and Windows denies
    // FlushFileBuffers on a read-only handle. These tests pin the publish
    // contract that keeps the staged render durable and non-destructive.
    #[test]
    fn no_overwrite_publish_creates_the_output_with_the_staged_content() {
        let dir = scratch("free");
        let staged = dir.join("staged.wav");
        let output = dir.join("output.wav");
        let content = b"RIFF....WAVEfmt ";
        fs::write(&staged, content).unwrap();
        let bytes = publish_staged(&staged, &output, false, None).unwrap();
        assert_eq!(bytes, content.len() as u64);
        assert_eq!(fs::read(&output).unwrap(), content);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn overwrite_publish_replaces_an_existing_destination() {
        let dir = scratch("over");
        let staged = dir.join("staged.wav");
        let output = dir.join("output.wav");
        fs::write(&staged, b"new").unwrap();
        fs::write(&output, b"old-longer").unwrap();
        let bytes = publish_staged(&staged, &output, true, None).unwrap();
        assert_eq!(bytes, 3);
        assert_eq!(fs::read(&output).unwrap(), b"new");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn no_overwrite_publish_refuses_to_replace_an_existing_destination() {
        let dir = scratch("exists");
        let staged = dir.join("staged.wav");
        let output = dir.join("output.wav");
        fs::write(&staged, b"new").unwrap();
        fs::write(&output, b"existing").unwrap();
        let err = publish_staged(&staged, &output, false, None).unwrap_err();
        assert!(err.contains("Cannot publish"), "{err}");
        assert_eq!(fs::read(&output).unwrap(), b"existing");
        fs::remove_dir_all(&dir).ok();
    }
}
