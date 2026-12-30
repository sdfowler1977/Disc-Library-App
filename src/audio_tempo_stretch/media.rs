//! Audio and picture clocks for tempo changes. Compressed pictures are
//! remuxed in decode order. Rounding absolute boundaries avoids frame drift.
use super::{check_cancel, R};
use crate::audio_io::{self, CompressedVideo, MediaProgram};
use crate::audio_mastering::{channel_mask, decode_wave_precise, Soundtrack};
use crate::conversion_resources;
use crate::media_pipeline::{
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer, PcmDepth, SubtitleTrackSpec},
    types::MediaTags,
};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

pub(super) struct Program {
    pub media: MediaProgram,
    pub defaults: Vec<bool>,
    iso: Vec<Mp4Track>,
}

fn scale(ticks: u64, tempo: f64) -> R<u64> {
    let value = (ticks as f64 / tempo).round();
    if !value.is_finite() || value >= u64::MAX as f64 {
        return Err("Tempo exceeds the media clock range".into());
    }
    Ok(value as u64)
}

impl Program {
    pub fn read(source: &Path) -> R<Self> {
        let mut head = [0; 12];
        File::open(source)
            .and_then(|mut file| file.read_exact(&mut head))
            .map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
        if &head[8..] == b"WAVE" && matches!(&head[..4], b"RIFF" | b"RF64") {
            let sound = decode_wave_precise(&conversion_resources::read(source)?)?;
            return Ok(Self {
                media: MediaProgram::audio_only(vec![sound]),
                defaults: vec![true],
                iso: vec![],
            });
        }
        if !matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
        ) {
            let (media, defaults) = audio_io::read_media_container_order(source)?;
            if head[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
                let info = crate::media_pipeline::mkv::read_mkv_metadata(source)?;
                if info.tracks.iter().filter(|t| t.track_type == 1).count()
                    != usize::from(media.has_video())
                {
                    return Err("Cannot preserve all Matroska picture tracks".into());
                }
            }
            return Ok(Self {
                media,
                defaults,
                iso: vec![],
            });
        }
        let iso = mp4::read_tracks(source)?;
        let (mut media, defaults) = audio_io::read_iso_program(source, &iso, false, true)?;
        if iso.iter().filter(|t| t.is_video()).count() != usize::from(media.has_video()) {
            return Err("Cannot preserve all picture tracks in this movie".into());
        }
        // Decoder priming and edit-list trims precede the playback
        // timeline. Remove those samples before detecting any attacks.
        for (tr, spec) in media
            .audio
            .iter_mut()
            .zip(iso.iter().filter(|t| t.is_audio()))
        {
            if spec.timescale == 0 {
                return Err("Invalid audio clock".into());
            }
            let frame = |ticks: u64| {
                ((ticks as f64 * f64::from(tr.sample_rate) / f64::from(spec.timescale)).round()
                    as usize)
                    .min(tr.frames())
            };
            let start = frame(spec.media_start) * tr.channels;
            let end = frame(spec.duration_ticks) * tr.channels;
            if end <= start {
                return Err("Audio track has no playable samples".into());
            }
            tr.samples.truncate(end);
            tr.samples.drain(..start);
            if let Some(exact) = &mut tr.source_f64_samples {
                exact.truncate(end);
                exact.drain(..start);
            }
        }
        Ok(Self {
            media,
            defaults,
            iso,
        })
    }

    pub fn write(
        &mut self,
        source: &Path,
        path: &Path,
        format: AudioFormat,
        bitrate: u32,
        tempo: f64,
        video_tempo: f64,
        cancel: Option<&AtomicBool>,
    ) -> R<Value> {
        let has_video = self.media.has_video()
            && format.supports_video()
            && !path
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("mka"));
        if !has_video {
            self.media.video_compressed = None;
            self.media.video_decoded = None;
        }
        if let Some(decoded) = self.media.video_decoded.take() {
            let mut encoded = audio_io::encode_decoded_video(&decoded)?;
            // The encoder's rate estimate is integral. Keep the source
            // rational clock for actual presentation, including 1001 rates.
            encoded.fps = decoded.fps;
            encoded.timescale = decoded.fps.0;
            encoded.durations.fill(decoded.fps.1);
            self.media.video_compressed = Some(encoded);
        }
        let mut video = Value::Null;
        let mut offsets = Vec::new();
        if let Some(v) = self.media.video_compressed.as_mut() {
            if format == AudioFormat::Mkv && v.mkv_codec_id.is_empty() {
                return Err("Choose MOV to preserve this picture format".into());
            }
            let original = self.iso.iter().find(|t| t.is_video());
            offsets = picture_clock(v, original, video_tempo, format == AudioFormat::Mkv)?;
            let ticks: u64 = v.durations.iter().map(|&x| u64::from(x)).sum();
            video = json!({
                "frames":v.samples.len(), "width":v.width, "height":v.height,
                "timescale":v.timescale, "duration_ticks":ticks,
                "duration_seconds":ticks as f64 / f64::from(v.timescale),
            });
        }
        check_cancel(cancel)?;
        match format {
            AudioFormat::Wav => {
                if self.media.audio.len() != 1 {
                    return Err("Choose a multitrack container to preserve every soundtrack".into());
                }
                write_wave(path, &self.media.audio[0], cancel)?;
            }
            AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac => {
                self.write_movie(
                    source,
                    path,
                    format,
                    bitrate,
                    tempo,
                    video_tempo,
                    &offsets,
                    cancel,
                )?;
            }
            _ => {
                audio_io::write_media_preserving_order(
                    path,
                    &self.media,
                    &self.defaults,
                    None,
                    bitrate,
                )?;
                return Ok(video);
            }
        }
        check_cancel(cancel)?;
        audio_io::verify_output_file(path, format, has_video, self.media.audio.len())?;
        Ok(video)
    }

    fn write_movie(
        &self,
        source: &Path,
        path: &Path,
        format: AudioFormat,
        bitrate: u32,
        tempo: f64,
        picture_tempo: f64,
        offsets: &[i32],
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        let video = self.media.video_compressed.as_ref();
        let (width, height) = video.map_or((0, 0), |v| (v.width, v.height));
        let mut chapters = Vec::new();
        let mut tags = MediaTags::default();
        if !self.iso.is_empty() {
            chapters = mp4::read_chapters(source)?;
            let clock = if video.is_some() {
                picture_tempo
            } else {
                tempo
            };
            for chapter in &mut chapters {
                chapter.start_ms = scale(chapter.start_ms, clock)?;
                chapter.end_ms = scale(chapter.end_ms, clock)?;
            }
            let metadata = mp4::read_mp4_metadata(source)?;
            tags.title = metadata.title.unwrap_or_default();
            tags.genre = metadata.genre;
            tags.year = metadata.year.and_then(|y| u32::try_from(y).ok());
        }
        let mut writer = Mp4Writer::create_exclusive(path, width, height, 1, &tags, &chapters)?;
        writer.set_yolo(crate::memory_budget::effective_config().mode.is_yolo())?;
        writer.set_independent_timing()?;
        writer.set_brand(match format {
            AudioFormat::Mov => Mp4Brand::QuickTime,
            AudioFormat::Mp4 => Mp4Brand::Isom,
            _ => Mp4Brand::M4a,
        });
        if let Some(v) = video {
            if let Some(spec) = self.iso.iter().find(|t| t.is_video()) {
                writer.set_hdr_boxes(spec.hdr_boxes.clone());
                if let Some((p, t, m, full)) = spec.color_nclx {
                    writer.set_color_info(p, t, m, full);
                }
                writer.copy_picture_layout(source)?;
                if spec.edit_delay_ticks != 0 {
                    writer.set_video_delay_ms(scale(spec.start_delay_ms, picture_tempo)?)?;
                }
            }
            writer.set_picture_rate(v.timescale, v.durations[0])?;
            writer.set_video_codec(v.sample_fourcc, v.config_fourcc, v.config_record.clone());
            for (i, data) in v.samples.iter().enumerate() {
                check_cancel(cancel)?;
                writer.write_video_sample_at(data, v.keyframes[i], offsets[i])?;
            }
            writer.set_video_durations(&v.durations)?;
            for sub in self.iso.iter().filter(|s| s.codec == "tx3g") {
                let id = writer.add_text_subtitle(SubtitleTrackSpec {
                    name: sub.name.clone(),
                    language_iso639_2: sub.language,
                    width: sub.width,
                    height: sub.height,
                    palette_yuv: [0; 64],
                    enabled: sub.enabled,
                });
                let mut file = File::open(source).map_err(|e| e.to_string())?;
                let mut ticks = 0u64;
                let ms = |n: u64| scale(n, f64::from(sub.timescale) * picture_tempo / 1000.0);
                for (i, &duration) in sub.sample_durations.iter().enumerate() {
                    check_cancel(cancel)?;
                    let start = ms(ticks)?;
                    ticks += u64::from(duration);
                    let sample = mp4::read_sample(&mut file, sub, i)?;
                    writer.write_subtitle_sample(
                        id,
                        scale(sub.start_delay_ms, picture_tempo)? + start,
                        ms(ticks)? - start,
                        &sample,
                    )?;
                }
            }
        }
        if format == AudioFormat::Mov {
            for (track, &default) in self.media.audio.iter().zip(&self.defaults) {
                let depth = if track.source_f64_samples.is_some() {
                    PcmDepth::Float64
                } else {
                    PcmDepth::Float32
                };
                let index = writer.add_audio(AudioTrackSpec::pcm(
                    &track.name,
                    track.language,
                    track.sample_rate,
                    u16::try_from(track.channels).map_err(|_| "Too many audio channels")?,
                    depth,
                ));
                writer.set_audio_default(index, default);
                if let Some(samples) = &track.source_f64_samples {
                    writer.write_pcm_samples_f64(index, samples)?;
                } else {
                    writer.write_pcm_samples(index, &track.samples)?;
                }
            }
        } else {
            // Lossless packets have an exact short final frame. A requested
            // bitrate selects AAC for compatible playback containers.
            audio_io::write_iso_audio(
                &mut writer,
                &self.media.audio,
                Some(&self.defaults),
                bitrate == 0,
                bitrate,
                true,
            )?;
        }
        for (i, spec) in self.iso.iter().filter(|t| t.is_audio()).enumerate() {
            writer.set_audio_lead_ms(i, scale(spec.start_delay_ms, tempo)?);
        }
        check_cancel(cancel)?;
        writer.finish()
    }
}

fn picture_clock(
    v: &mut CompressedVideo,
    original: Option<&Mp4Track>,
    tempo: f64,
    matroska: bool,
) -> R<Vec<i32>> {
    if v.timescale == 0
        || v.samples.is_empty()
        || v.samples.len() != v.durations.len()
        || v.samples.len() != v.keyframes.len()
    {
        return Err("Missing picture samples or clock".into());
    }
    let old = v.timescale;
    // Changing the timescale alone preserves every interval exactly when
    // the new clock is integral. Otherwise round cumulative endpoints.
    let scaled = f64::from(old) * tempo;
    let clock = if matroska {
        1000
    } else if scaled.fract() == 0.0 && scaled <= f64::from(u32::MAX) {
        scaled as u32
    } else {
        old.max(1_000_000)
    };
    let ratio = scaled / f64::from(clock);
    let mut src = 0u64;
    let mut dst = 0u64;
    let mut offsets = Vec::with_capacity(v.samples.len());
    let mut timestamps = Vec::with_capacity(v.samples.len());
    for (i, duration) in v.durations.iter_mut().enumerate() {
        let pts = if let Some(spec) = original {
            let offset = spec.composition_offsets.get(i).copied().unwrap_or_default();
            src as f64 + offset as f64 - spec.media_start as f64
        } else if let Some(stamps) = &v.pts_ms {
            stamps[i] as f64 * f64::from(old) / 1000.0
        } else {
            src as f64
        };
        let stamp = (pts / ratio).round();
        let offset = stamp - dst as f64;
        if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&offset) {
            return Err("Picture presentation offset exceeds the container clock".into());
        }
        offsets.push(offset as i32);
        timestamps.push(stamp.max(0.0) as u64);
        src += u64::from(*duration);
        let end = scale(src, ratio)?;
        *duration = u32::try_from(end - dst)
            .ok()
            .filter(|n| *n > 0)
            .ok_or("Picture interval is not representable at this tempo")?;
        dst = end;
    }
    v.timescale = clock;
    if matroska {
        v.pts_ms = Some(timestamps);
        let fps = v.samples.len() as f64 * f64::from(clock) / dst as f64;
        v.fps = ((fps * 1_000_000.0).round() as u32, 1_000_000);
    }
    Ok(offsets)
}

// Preserve extended speaker assignments and all source precision, including
// float headroom. Use RF64 for a data chunk larger than a RIFF file.
fn write_wave(path: &Path, track: &Soundtrack, cancel: Option<&AtomicBool>) -> R<()> {
    let wide = track.source_f64_samples.is_some();
    let bits = if wide { 64u16 } else { 32 };
    let channels = u16::try_from(track.channels).map_err(|_| "WAVE channel count overflow")?;
    let align = channels
        .checked_mul(bits / 8)
        .ok_or("WAVE block alignment overflow")?;
    let rate = track.sample_rate;
    let byte_rate = rate
        .checked_mul(u32::from(align))
        .ok_or("WAVE byte rate overflow")?;
    let data = track.frames() as u64 * u64::from(align);
    let extended = channels > 2 || track.channel_mask.is_some();
    let fmt = if extended { 40u32 } else { 16 };
    let riff = 20 + u64::from(fmt) + data;
    let mut header = Vec::new();
    let size = if riff > u64::from(u32::MAX) {
        header.extend_from_slice(b"RF64\xff\xff\xff\xffWAVEds64");
        header.extend_from_slice(&28u32.to_le_bytes());
        header.extend_from_slice(&(riff + 36).to_le_bytes());
        header.extend_from_slice(&data.to_le_bytes());
        header.extend_from_slice(&(track.frames() as u64).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        u32::MAX
    } else {
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&(riff as u32).to_le_bytes());
        header.extend_from_slice(b"WAVE");
        data as u32
    };
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&fmt.to_le_bytes());
    header.extend_from_slice(&(if extended { 0xfffeu16 } else { 3 }).to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&align.to_le_bytes());
    header.extend_from_slice(&bits.to_le_bytes());
    if extended {
        header.extend_from_slice(&22u16.to_le_bytes());
        header.extend_from_slice(&bits.to_le_bytes());
        header.extend_from_slice(
            &track
                .channel_mask
                .unwrap_or_else(|| channel_mask(track.channels))
                .to_le_bytes(),
        );
        header.extend_from_slice(&[3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    }
    header.extend_from_slice(b"data");
    header.extend_from_slice(&size.to_le_bytes());
    let mut writer = BufWriter::new(File::create_new(path).map_err(|e| e.to_string())?);
    conversion_resources::write(&mut writer, &header)?;
    let block = writer.capacity() / usize::from(bits / 8);
    let mut bytes = Vec::with_capacity(writer.capacity());
    for (index, chunk) in track.samples.chunks(block).enumerate() {
        check_cancel(cancel)?;
        bytes.clear();
        if let Some(exact) = &track.source_f64_samples {
            for sample in &exact[index * block..index * block + chunk.len()] {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        } else {
            for sample in chunk {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        conversion_resources::write(&mut writer, &bytes)?;
    }
    writer.flush().map_err(|e| e.to_string())
}
