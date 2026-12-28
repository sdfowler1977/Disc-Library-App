//! Offline photo movies. The picture clock is the authority for every cut,
//! transition and audio edit. Only adjacent source pictures are resident.
pub(crate) mod jpeg;
mod render;
#[cfg(test)]
mod tests;

use crate::{
    audio_mastering::{downmix, DownmixTarget, LowFrequencyRouting},
    media_pipeline::{
        self,
        aac::{AacEncoder, AacPcmStream},
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        prores::{ProResEncoder, ProResProfile},
        MediaTags,
    },
    scene_transitions::Picture,
    settings_registry::{slideshow_settings, validate_descriptor_value, SettingValue},
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
};

type R<T> = Result<T, String>;
const SOUND_RATE: u32 = 48_000;

/// Per-export control only. A cancelled job never affects another caller.
#[derive(Default)]
pub(crate) struct Progress {
    cancelled: AtomicBool,
    total: AtomicU32,
    written: AtomicU32,
}

impl Progress {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn check(&self) -> R<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err("Photo movie cancelled".into());
        }
        Ok(())
    }

    pub fn status(&self) -> String {
        let total = self.total.load(Ordering::Relaxed);
        let written = self.written.load(Ordering::Relaxed);
        if self.cancelled.load(Ordering::Relaxed) {
            "Cancelling export…".into()
        } else if written == 0 {
            "Preparing photos and sound…".into()
        } else if written == total {
            "Finishing movie…".into()
        } else {
            format!(
                "Exporting movie   ·   {:.1}%   ·   {written} of {total} frames",
                100. * f64::from(written) / f64::from(total)
            )
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    duration_ms: u32,
    transition_ms: u32,
    transition: String,
    fit: String,
    motion: String,
    zoom_start: u32,
    zoom_end: u32,
    pan_x: i32,
    pan_y: i32,
    width: u32,
    height: u32,
    fps: u32,
    denominator: u32,
    codec: String,
    container: String,
    fade_in_ms: u32,
    fade_out_ms: u32,
}

/// A saved operation can tune the render but never select files or redirect a save.
pub(crate) fn validate_options(values: &Map<String, Value>) -> R<()> {
    let descriptors = slideshow_settings();
    for (key, value) in values {
        let d = descriptors
            .iter()
            .find(|d| d.key.strip_prefix("slideshow.") == Some(key))
            .ok_or_else(|| format!("Unknown slideshow option {key}"))?;
        let typed = SettingValue::from_json(value, d.kind).map_err(|e| format!("{key}: {e}"))?;
        validate_descriptor_value(d, &typed).map_err(|e| format!("{key}: {e}"))?;
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Photo {
    Path(PathBuf),
    Timed(Slide),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Slide {
    path: PathBuf,
    duration_ms: Option<u32>,
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn photos(folder: Option<Value>, images: Option<Value>) -> R<Vec<Slide>> {
    let slides = match (folder, images) {
        (Some(Value::String(folder)), None) if !folder.trim().is_empty() => {
            let mut files = Vec::new();
            for entry in fs::read_dir(&folder).map_err(|e| format!("{folder}: {e}"))? {
                let entry = entry.map_err(|e| e.to_string())?;
                let path = entry.path();
                if matches!(
                    extension(&path).as_str(),
                    "png" | "bmp" | "ppm" | "jpg" | "jpeg" | "jfif"
                ) && !entry.file_type().map_err(|e| e.to_string())?.is_dir()
                {
                    files.push(Slide {
                        path,
                        duration_ms: None,
                    });
                }
            }
            files.sort_by_cached_key(|s| (s.path.to_string_lossy().to_lowercase(), s.path.clone()));
            files
        }
        (None, Some(list)) => serde_json::from_value::<Vec<Photo>>(list)
            .map_err(|e| {
                format!("Expected image paths or rows with path and optional duration_ms: {e}")
            })?
            .into_iter()
            .map(|item| match item {
                Photo::Path(path) => Slide {
                    path,
                    duration_ms: None,
                },
                Photo::Timed(slide) => slide,
            })
            .collect(),
        _ => return Err("Choose either a photo folder or an ordered list of images".into()),
    };
    if slides.is_empty() {
        return Err("No photos found. Choose JPEG, PNG, BMP or PPM pictures".into());
    }
    Ok(slides)
}

fn read_photo(path: &Path) -> R<Picture> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if data.starts_with(&[255, 216]) {
        jpeg::decode(&data)
    } else {
        crate::output_projector::still_picture(path, &data)
    }
    .map_err(|e| format!("{}: {e}", path.display()))
}

impl Options {
    fn format(&self, output: &Path) -> R<bool> {
        let ext = extension(output);
        if !matches!(ext.as_str(), "mp4" | "mov")
            || (self.container != "auto" && self.container != ext)
        {
            return Err("Choose a .mp4 or .mov filename matching the movie container".into());
        }
        if self.codec == "prores" && ext != "mov" {
            return Err("Choose a .mov file for 10-bit ProRes".into());
        }
        Ok(ext == "mov" && self.codec != "h264")
    }

    fn dimensions(&self, slides: &[Slide], progress: &Progress) -> R<(u32, u32)> {
        let (mut w, mut h) = (self.width, self.height);
        if (w, h) == (0, 0) {
            // Inspect without retaining the whole album. The first image sets
            // the orientation and the longest original sets a resolution floor.
            let mut long = 1920;
            let mut portrait = false;
            for (i, slide) in slides.iter().enumerate() {
                progress.check()?;
                let p = read_photo(&slide.path)?;
                if i == 0 {
                    portrait = p.height() > p.width();
                }
                long = long.max(p.width()).max(p.height());
            }
            let scale = long.div_ceil(32);
            (w, h) = if portrait {
                (18 * scale, 32 * scale)
            } else {
                (32 * scale, 18 * scale)
            };
        }
        if [w, h]
            .iter()
            .any(|v| !(16..=65534).contains(v) || v % 2 != 0)
        {
            return Err(
                "Set both movie dimensions to even values from 16 to 65534, or both to 0 for Auto"
                    .into(),
            );
        }
        Ok((w, h))
    }

    fn frames_at(&self, ms: u64) -> R<u32> {
        let unit = u128::from(self.denominator) * 1000;
        u32::try_from((u128::from(ms) * u128::from(self.fps) + unit / 2) / unit)
            .map_err(|_| "Movie exceeds the picture clock".into())
    }

    fn timeline(&self, slides: &[Slide]) -> R<Vec<u32>> {
        if self.fps < self.denominator || self.fps > 240 * self.denominator {
            return Err("Choose a frame rate from 1 to 240 frames per second".into());
        }
        let mut ms = 0u64;
        let mut boundaries = vec![0];
        for slide in slides {
            ms = ms
                .checked_add(u64::from(slide.duration_ms.unwrap_or(self.duration_ms)))
                .ok_or("Slideshow duration overflow")?;
            // Round cumulative time, never each photo in isolation.
            let end = self.frames_at(ms)?;
            if end <= *boundaries.last().unwrap() {
                return Err(format!("{} needs at least one frame", slide.path.display()));
            }
            if end.checked_mul(self.denominator).is_none() || ms > u32::MAX as u64 {
                return Err("Movie exceeds the container clock".into());
            }
            boundaries.push(end);
        }
        Ok(boundaries)
    }

    fn ticks(&self, frames: u32, rate: u32) -> u64 {
        (u64::from(frames) * u64::from(self.denominator) * u64::from(rate)
            + u64::from(self.fps) / 2)
            / u64::from(self.fps)
    }
}

fn soundtrack(
    path: &Path,
    writer: &mut Mp4Writer,
    total: u64,
    opt: &Options,
    progress: &Progress,
) -> R<()> {
    use disc_library::audio_codecs::resample_f32;
    let mut media = crate::audio_io::read_media(path)?;
    if media.audio.len() != 1 {
        return Err("Choose a soundtrack file with one audio track".into());
    }
    let mut audio = media.audio.remove(0);
    if audio.channels > 2 {
        audio = downmix(&audio, DownmixTarget::Stereo, LowFrequencyRouting::ToFront);
    }
    let ch = audio.channels;
    if ch == 0
        || audio.samples.is_empty()
        || audio.samples.len() % ch != 0
        || audio.sample_rate == 0
        || audio.samples.iter().any(|s| !s.is_finite())
    {
        return Err("The soundtrack contains no usable audio".into());
    }
    let pcm = if audio.sample_rate == SOUND_RATE {
        audio.samples
    } else {
        resample_f32(&audio.samples, ch, audio.sample_rate, SOUND_RATE)
    };
    let mut stream = AacPcmStream::new(AacEncoder::new(SOUND_RATE, ch as u16, 256));
    let index = writer.add_audio(AudioTrackSpec::aac(
        "Soundtrack",
        *b"und",
        SOUND_RATE,
        ch as u16,
        stream.audio_specific_config(),
    ));
    // AAC's overlap window delays presentation by one block. Flush it and
    // trim priming and final padding on the media clock, including short clips.
    let length = total
        .checked_add(1024)
        .filter(|&n| n <= u32::MAX as u64)
        .ok_or("Soundtrack exceeds the audio clock")?;
    writer.set_audio_media_start(index, 1024)?;
    let mut block = vec![0i16; 1024 * ch];
    for start in (0..length).step_by(1024) {
        progress.check()?;
        for (i, frame) in block.chunks_exact_mut(ch).enumerate() {
            let at = start + i as u64;
            if at >= total {
                frame.fill(0);
                continue;
            }
            let gain = fade_gain(at, total, opt.fade_in_ms, opt.fade_out_ms);
            let src = (at % (pcm.len() / ch) as u64) as usize * ch;
            for (s, &v) in frame.iter_mut().zip(&pcm[src..src + ch]) {
                *s = (v.clamp(-1., 1.) * gain * 32767.).round() as i16;
            }
        }
        let packets = stream.push(&block);
        if packets.len() != 1 || packets[0].data.is_empty() {
            return Err("Could not encode the soundtrack".into());
        }
        writer.write_audio_sample_with_duration(
            index,
            &packets[0].data,
            (length - start).min(1024) as u32,
        )?;
    }
    Ok(())
}

fn fade_gain(at: u64, total: u64, fade_in: u32, fade_out: u32) -> f32 {
    let gain = |distance: u64, ms: u32| {
        let span = (u64::from(ms) * u64::from(SOUND_RATE) / 1000).min(total / 2);
        if span == 0 {
            1.
        } else {
            distance.min(span) as f32 / span as f32
        }
    };
    gain(at, fade_in).min(gain(total - 1 - at, fade_out))
}

struct PartialMovie(PathBuf);
impl Drop for PartialMovie {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

enum Encoder {
    Avc(Box<RealH264Encoder>),
    Intra(ProResEncoder),
}

pub(crate) fn operation(input: &Value, progress: &Progress) -> R<Value> {
    let mut fields = input
        .as_object()
        .ok_or("Expected a photo movie request")?
        .clone();
    let output = PathBuf::from(
        fields
            .remove("output")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or("Choose an output movie file")?,
    );
    let music = fields
        .remove("soundtrack")
        .map(|v| serde_json::from_value::<PathBuf>(v).map_err(|_| "Choose a soundtrack file"))
        .transpose()?;
    let folder = fields.remove("folder");
    let images = fields.remove("images");
    validate_options(&fields)?;
    let opt: Options = serde_json::from_value(Value::Object(fields)).map_err(|e| e.to_string())?;
    let high = opt.format(&output)?;
    if fs::symlink_metadata(&output).is_ok() {
        return Err(format!("{} already exists", output.display()));
    }
    let slides = photos(folder, images)?;
    let boundaries = opt.timeline(&slides)?;
    let frames = *boundaries.last().unwrap();
    progress.total.store(frames, Ordering::Relaxed);
    let (w, h) = opt.dimensions(&slides, progress)?;
    progress.check()?;
    let topo = media_pipeline::active_topology(false);
    let pixels = u64::from(w) * u64::from(h);
    if !topo.memory.allows(pixels * 48) {
        return Err("Insufficient memory for the selected movie dimensions".into());
    }
    let rounded = (opt.fps + opt.denominator / 2) / opt.denominator;
    let container = extension(&output);
    let (staged, file) = mp4::open_unique_scratch_file(&output, &container)?;
    let staged = PartialMovie(staged);
    let mut writer =
        Mp4Writer::create_with_file(&staged.0, file, w, h, rounded, &MediaTags::default(), &[])?;
    writer.set_picture_rate(opt.fps, opt.denominator)?;
    writer.set_color_info(1, 1, 1, false);
    let (width, height) = (w as usize, h as usize);
    let mut encoder = if high {
        let enc = ProResEncoder::new(width, height, ProResProfile::Hq);
        writer.set_video_codec(enc.fourcc(), [0; 4], Vec::new());
        Encoder::Intra(enc)
    } else {
        let rate = (pixels * u64::from(rounded) / 4000).clamp(800, u32::MAX as u64) as u32;
        let mut cfg = H264EncoderConfig::new(width, height, rounded, rate);
        cfg.rate_control = RateControlMode::Crf { crf: 18 };
        cfg.color_primaries = Some(1);
        cfg.transfer_characteristics = Some(1);
        cfg.matrix_coefficients = Some(1);
        let enc = RealH264Encoder::with_config(cfg);
        writer.set_video_config(enc.avcc_record());
        Encoder::Avc(Box::new(enc))
    };
    let sound_frames = opt.ticks(frames, SOUND_RATE);
    if let Some(path) = &music {
        soundtrack(path, &mut writer, sound_frames, &opt, progress)
            .map_err(|e| format!("Soundtrack {}: {e}", path.display()))?;
    }
    let workers = topo.active_workers(height);
    render::sequence(
        &slides,
        &boundaries,
        &opt,
        w,
        h,
        workers,
        |index, picture, cut| {
            progress.check()?;
            match &mut encoder {
                Encoder::Avc(enc) => {
                    let (y, u, v) = render::planes_420(&picture, workers);
                    let (sample, _) =
                        enc.encode_yuv420p(&topo, &y, &u, &v, opt.ticks(index, 1_000_000), cut);
                    writer.write_video_sample(&sample.avcc_sample, sample.keyframe)
                }
                Encoder::Intra(enc) => {
                    let (y, u, v) = render::planes_422(&picture, workers);
                    let sample = enc.encode_yuv422p10(&y, &u, &v)?;
                    writer.write_video_sample(&sample, true)
                }
            }?;
            progress.written.store(index + 1, Ordering::Relaxed);
            Ok(())
        },
    )?;
    progress.check()?;
    writer.finish()?;
    let tracks = mp4::read_tracks(&staged.0)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Missing movie picture track")?;
    if video.codec != if high { "apch" } else { "avc1" }
        || video.width != w
        || video.height != h
        || video.sizes.len() != frames as usize
        || video.sizes.contains(&0)
        || video.timescale != opt.fps
        || video.duration_ticks != u64::from(frames) * u64::from(opt.denominator)
        || video.sample_durations.iter().any(|&d| d != opt.denominator)
    {
        return Err("Movie picture timing or dimensions changed during export".into());
    }
    if music.is_some() {
        let sound = tracks
            .iter()
            .find(|t| t.is_audio())
            .ok_or("Missing movie soundtrack")?;
        if sound.codec != "mp4a"
            || sound.sizes.is_empty()
            || sound.sizes.contains(&0)
            || sound.timescale != SOUND_RATE
            || sound.duration_ticks.checked_sub(sound.media_start) != Some(sound_frames)
        {
            return Err("Incomplete movie soundtrack".into());
        }
    }
    let bytes = fs::metadata(&staged.0).map_err(|e| e.to_string())?.len();
    progress.check()?;
    crate::queue::publish(&staged.0, &output)?;
    Ok(
        json!({"output":output,"images":slides.len(),"frames":frames,"width":w,"height":h,
        "fps":opt.fps,"denominator":opt.denominator,"duration_ms":opt.ticks(frames,1000),
        "codec":if high {"prores"} else {"h264"},"bit_depth":if high {10} else {8},
        "container":container,"audio_frames":if music.is_some(){sound_frames}else{0},
        "audio_tracks":usize::from(music.is_some()),"bytes":bytes,"workers":workers}),
    )
}
