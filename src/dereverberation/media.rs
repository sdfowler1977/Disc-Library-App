//! Same-directory staging keeps a failed decode, encode, verification or
//! cancellation from changing the named destination.
use super::{check_cancel, AudioFormat, Settings, R};
use crate::audio_io;
use crate::audio_mastering::{self, Soundtrack};
use crate::media_pipeline::{aac::AacEncoder, compute::ConversionSchedule, mp4};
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
    let mut signature = [0; 64];
    let n = File::open(source)
        .and_then(|mut f| f.read(&mut signature))
        .map_err(|e| e.to_string())?;
    let kind = probe_magic(&signature[..n]);
    let stage = Stage::new(output)?;
    let staged = stage
        .0
        .join(output.file_name().ok_or("Missing output name")?);
    let mut report = schedule.run(|| -> R<Value> {
        check_cancel(cancel)?;
        let same_movie = matches!((kind,format),
            (Some(MediaSignature::IsoBaseMedia),AudioFormat::Mp4|AudioFormat::M4a|AudioFormat::Alac)
            | (Some(MediaSignature::QuickTime),AudioFormat::Mov));
        let iso = if same_movie { Some(mp4::read_tracks(source)?) } else { None };
        let mkv = if kind == Some(MediaSignature::Matroska) && format == AudioFormat::Mkv {
            Some(crate::media_pipeline::mkv::read_mkv_metadata(source)?)
        } else { None };
        let (mut program, defaults) = if let Some(tracks) = &iso {
            let audio = tracks.iter().filter(|t| t.is_audio()).nth(index)
                .ok_or_else(||format!("Missing soundtrack {index}"))?;
            let mut file = File::open(source).map_err(|e|e.to_string())?;
            let sound = audio_io::decode_movie_audio(source,&mut file,vec![audio])?;
            (audio_io::MediaProgram::audio_only(sound), Vec::new())
        } else if mkv.is_some() {
            let (track,_,_,_) = crate::legacy_footage::read_matroska_audio_track_inner(source,index,Some(policy.system_ceiling()),false)?;
            (audio_io::MediaProgram::audio_only(vec![track]),Vec::new())
        } else {
            audio_io::read_media_container_order(source)?
        };
        let video = mkv.as_ref().is_some_and(|m|m.tracks.iter().any(|t|t.track_type==1)) || iso.as_ref().map_or_else(|| program.has_video(), |tracks| tracks.iter().any(|t|t.is_video()));
        let count = mkv.as_ref().map(|m|m.tracks.iter().filter(|t|t.track_type==2).count()).unwrap_or_else(||iso.as_ref().map_or(program.audio.len(),|tracks| tracks.iter().filter(|t|t.is_audio()).count()));
        if video && !format.supports_video() {
            return Err("A video source requires a video output (mp4, mov or mkv)".into());
        }
        let pcm_bytes = program.audio.iter().fold(0u64,|sum,t|sum.saturating_add((t.samples.len() as u64).saturating_mul(32)));
        lease.resize(&policy, estimate.max(size.saturating_mul(2).saturating_add(pcm_bytes)))?;
        let track = program.audio.get_mut(if same_movie || mkv.is_some() {0} else {index})
            .ok_or_else(||format!("Missing soundtrack {index}"))?;
        if track.frames() == 0 { return Err("The soundtrack is empty".into()); }
        if bitrate > 0 { format.validate_bitrate_kbps(bitrate,Some(track.channels),false)?; }
        let rate = track.sample_rate;
        let channels = track.channels;
        let frames = track.frames();
        let mut exact = track.source_f64_samples.take().unwrap_or_else(||
            track.samples.iter().map(|&s|f64::from(s)).collect());
        // Keep original sample packing and ancillary WAVE playback chunks.
        let wave = if kind == Some(MediaSignature::Wave) && format == AudioFormat::Wav {
            let bytes = crate::conversion_resources::read(source)?;
            let wave = audio_mastering::wave_payload(&bytes)?;
            let raw = &bytes[wave.sound.clone()];
            if wave.rate != rate || wave.channels != channels || raw.len() != exact.len()*usize::from(wave.bits/8) {
                return Err("Invalid or incomplete WAVE frames".into());
            }
            if wave.code == 1 && wave.bits == 32 {
                for (s, word) in exact.iter_mut().zip(raw.chunks_exact(4)) {
                    *s = f64::from(i32::from_le_bytes(word.try_into().unwrap())) / 2147483648.0;
                }
            }
            Some((bytes,wave))
        } else { None };
        check_cancel(cancel)?;
        let mut processor = Processor::new(rate,channels,settings)?;
        let before = energy(&exact);
        processor.process(&mut exact,cancel)?;
        let after = energy(&exact);
        let workers = processor.workers_used();
        let measured = processor.estimate();
        drop(processor);
        check_cancel(cancel)?;
        for (dst, &x) in track.samples.iter_mut().zip(&exact) {
            *dst = x as f32;
            if !dst.is_finite() { return Err("The soundtrack exceeds the working sample range".into()); }
        }
        if settings.bypass() && bitrate == 0 && AudioFormat::from_path(source) == Some(format) {
            fs::copy(source,&staged).map_err(|e| e.to_string())?;
        } else if let Some((mut bytes,wave)) = wave {
            pack_wave(&mut bytes, wave, &exact);
            fs::write(&staged,bytes).map_err(|e|e.to_string())?;
        } else if let Some(tracks) = iso {
            let actual = tracks.iter().enumerate().filter(|(_,t)|t.is_audio()).nth(index).unwrap().0;
            let (spec, packets) = movie_packets(track, bitrate, format, &exact)?;
            let file = File::create_new(&staged).map_err(|e|e.to_string())?;
            mp4::sample_edits::replace_soundtrack(source,file,&tracks,actual,&spec,packets,cancel)?;
        } else if kind == Some(MediaSignature::Matroska) && format == AudioFormat::Mkv {
            matroska(source,&staged,track,index,cancel)?;
        } else {
            audio_io::write_media_preserving_order(&staged,&program,&defaults,Some(format.extension()),bitrate)?;
        }
        check_cancel(cancel)?;
        audio_io::verify_output_file(&staged,format,video,count)?;
        Ok(json!({"action":"render","source":source,"output":output,"format":format.extension(),
            "track":index,"audio_tracks":count,"video_preserved":video,"sample_rate":rate,
            "channels":channels,"frames":frames,"settings":settings,
            "estimated_decay_s":measured,"decay_s":measured.unwrap_or(settings.decay_s),
            "input_rms":(before / exact.len() as f64).sqrt(),"output_rms":(after / exact.len() as f64).sqrt(),
            "workers":schedule.workers,"workers_used":workers,"resource_mode":policy.mode.key()}))
    })?;
    let file = File::open(&staged).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    report["bytes"] = json!(file.metadata().map_err(|e| e.to_string())?.len());
    drop(file);
    check_cancel(cancel)?;
    if overwrite {
        fs::rename(&staged, output)
    } else {
        fs::hard_link(&staged, output)
    }
    .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
    Ok(report)
}

fn energy(samples: &[f64]) -> f64 {
    samples.iter().map(|x| x * x).sum()
}

fn pack_wave(bytes: &mut [u8], wave: audio_mastering::WavePayload, samples: &[f64]) {
    let stride = usize::from(wave.bits / 8);
    for (out, &x) in bytes[wave.sound].chunks_exact_mut(stride).zip(samples) {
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
    } else if format == AudioFormat::Mov && track.source_pcm_float {
        let depth = if track.source_pcm_bits == Some(64) {
            mp4::PcmDepth::Float64
        } else {
            mp4::PcmDepth::Float32
        };
        let spec = mp4::AudioTrackSpec::pcm(&track.name, track.language, rate, channels, depth);
        let packets = exact
            .chunks_exact(track.channels)
            .map(|frame| {
                let data = if depth == mp4::PcmDepth::Float64 {
                    frame.iter().flat_map(|x| x.to_be_bytes()).collect()
                } else {
                    frame
                        .iter()
                        .flat_map(|&x| (x as f32).to_be_bytes())
                        .collect()
                };
                (data, 1)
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

fn matroska(
    source: &Path,
    staged: &Path,
    track: &Soundtrack,
    index: usize,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    use crate::media_pipeline::mkv::{stream_mkv_blocks, MkvWriter};
    let file = File::create_new(staged).map_err(|e| e.to_string())?;
    let (mut writer, meta, number) =
        MkvWriter::soundtrack(file, source, index, track.sample_rate, track.channels)?;
    let original = meta
        .tracks
        .iter()
        .find(|t| t.track_number == number)
        .ok_or("Missing sound description")?;
    let mut frame = 0;
    let mut first = None;
    let mut pending = None;
    let mut send = |writer: &mut MkvWriter, pts, end: usize| -> R<()> {
        if end > track.frames() || end < frame {
            return Err("Invalid soundtrack block timing".into());
        }
        if end > frame {
            let pcm = &track.samples[frame * track.channels..end * track.channels];
            let bytes: Vec<_> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.write_block(number, pts, true, &bytes)?;
        }
        frame = end;
        Ok(())
    };
    let mut pcm_frames = 0;
    stream_mkv_blocks(source, |_, block| {
        check_cancel(cancel)?;
        if block.track_number != number {
            for data in &block.frames {
                writer.write_block_with_duration(
                    block.track_number,
                    block.pts_ms,
                    block.duration_ms,
                    block.keyframe,
                    data,
                )?;
            }
        } else if original.codec_id.starts_with("A_PCM/") && original.bit_depth != 0 {
            let stride = track.channels * usize::from(original.bit_depth.div_ceil(8));
            pcm_frames += block.frames.iter().map(|b| b.len() / stride).sum::<usize>();
            send(&mut writer, block.pts_ms, pcm_frames)?;
        } else {
            // Unlace compressed packets into PCM on the original presentation
            // clock. Round absolute boundaries so fractional frames never add up.
            let origin = *first.get_or_insert(block.pts_ms);
            if let Some(pts) = pending.replace(block.pts_ms) {
                let elapsed = block
                    .pts_ms
                    .checked_sub(origin)
                    .ok_or("Invalid audio timestamps")?;
                let end = ((u128::from(elapsed) * u128::from(track.sample_rate) + 500) / 1000)
                    .min(track.frames() as u128);
                send(&mut writer, pts, end as usize)?;
            }
        }
        Ok(true)
    })?;
    if let Some(pts) = pending {
        send(&mut writer, pts, track.frames())?;
    }
    if frame != track.frames() {
        return Err("Incomplete Matroska soundtrack".into());
    }
    writer.finish_with_chapters(
        (meta.duration_ms != 0).then_some(meta.duration_ms),
        &meta.chapters,
    )
}
