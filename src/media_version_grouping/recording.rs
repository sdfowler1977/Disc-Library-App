//! Read container facts and reduce decoded media to comparable measurements.
//! No media path is ever opened for writing.
use super::{check, R};
use crate::{
    audio_track_splitter::{stream, tags},
    file_intake::{self, Container},
    media_pipeline::{mkv, mp4},
    memory_budget,
};
use disc_library::{
    media_versions::{self, Signature},
    preview_media_io::{self as preview, FrameSelector},
};
use serde_json::{json, Value};
use std::{fs::File, io::Read, path::Path, sync::atomic::AtomicBool};

pub(super) struct Recording {
    pub signature: Signature,
    pub row: Value,
    _memory: memory_budget::HostMemoryLease,
}

fn language(code: [u8; 3]) -> String {
    String::from_utf8_lossy(&code)
        .trim_matches('\0')
        .to_string()
}

fn milliseconds(frames: usize, rate: u32) -> R<u64> {
    if rate == 0 || frames == 0 {
        return Err("No playable samples".into());
    }
    Ok(((frames as u128 * 1000).div_ceil(u128::from(rate))) as u64)
}

fn pictures(
    path: &Path,
    signature: &mut Signature,
    count: usize,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let frame = preview::read_source_frame(path, &FrameSelector::default(), 0)?;
    let info = &frame.media;
    if info.kind != "video" || info.frame_count == 0 {
        return Err("Expected a playable video".into());
    }
    let video = json!({
        "container": info.container, "codec": info.codec, "width": frame.width, "height": frame.height,
        "fps": info.fps, "bit_depth": frame.bit_depth, "frame_count": info.frame_count,
        "pixel_aspect": info.pixel_aspect, "interlaced": info.interlaced,
    });
    let frames = info.frame_count;
    signature.duration_ms = info.duration_ms;
    if signature.duration_ms == 0 && info.fps.0 != 0 {
        signature.duration_ms = (u128::from(frames) * 1000 * u128::from(info.fps.1))
            .div_ceil(u128::from(info.fps.0)) as u64;
    }
    let mut last = 0;
    let mut reduced =
        media_versions::picture(&frame.rgb, frame.width as usize, frame.height as usize)?;
    drop(frame);
    // Use presentation time for variable-rate movies and frame fractions
    // for the constant-rate formats that carry no timestamp index.
    let timestamps = preview::read_source_frame_timestamps_ms(path, 0)?
        .filter(|times| times.len() as u64 == frames && times.is_sorted());
    signature
        .pictures
        .try_reserve_exact(count)
        .map_err(|e| e.to_string())?;
    for index in 0..count {
        check(cancel)?;
        let number = if let Some(times) = &timestamps {
            let ms = media_versions::position(index, count, signature.duration_ms);
            times.partition_point(|&time| time <= ms).saturating_sub(1) as u64
        } else {
            media_versions::position(index, count, frames)
        };
        if number != last {
            let selector = FrameSelector {
                frame: Some(number),
                ..Default::default()
            };
            let frame = preview::read_source_frame(path, &selector, 0)?;
            reduced =
                media_versions::picture(&frame.rgb, frame.width as usize, frame.height as usize)?;
            last = number;
        }
        signature.pictures.push(reduced.clone());
    }
    Ok(video)
}

fn audio_file(
    path: &Path,
    format: stream::InputFormat,
    sig: &mut Signature,
    count: usize,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    use stream::InputFormat::*;
    let bytes = preview::reserve_file_within_budget(path, 0)?;
    let (title, artist, year) = if format == Wav {
        let tags = crate::media_metadata::wave_tags(&bytes)?;
        (tags.title, tags.artist, tags.year)
    } else {
        let tags = tags::read_input_tags(format, &bytes);
        (tags.title, tags.artist, tags.year)
    };
    if let Some(title) = title.filter(|s| !s.trim().is_empty()) {
        sig.title = title;
    }
    if let Some(artist) = artist {
        sig.artist = artist;
    }
    sig.year = year.map(u32::from).or(sig.year);
    let track = stream::decode_input(format, &bytes, path)?;
    let codec = match format {
        Wav | Aiff if track.float => "float PCM",
        Wav | Aiff => "PCM",
        Ogg => stream::detect_ogg_codec(&bytes).unwrap_or("ogg"),
        Mp3 if crate::audio_track_splitter::audio_codecs::mpeg_audio::detect_mpeg_layer(&bytes)
            == Some(2) =>
        {
            "mp2"
        }
        _ => format.name(),
    };
    drop(bytes);
    let _samples =
        memory_budget::reserve_host_memory((track.samples.len() as u64).saturating_mul(4), 0)?;
    sig.duration_ms = milliseconds(track.frames(), track.sample_rate)?;
    sig.sound = media_versions::sound(
        &track.samples,
        track.channels,
        track.sample_rate,
        count,
        || check(cancel),
    )?;
    let bits = matches!(codec, "flac" | "PCM" | "float PCM").then_some(track.bit_depth);
    Ok(
        json!({"codec":codec, "channels":track.channels, "sample_rate":track.sample_rate,
        "bit_depth":bits, "language":language(track.language), "name":track.name, "default":true}),
    )
}

#[derive(Default)]
struct ContainerInfo {
    name: String,
    video: bool,
    audio: Vec<Value>,
    subtitles: Vec<Value>,
}

impl ContainerInfo {
    fn movie(&mut self, path: &Path, sig: &mut Signature) -> R<()> {
        let metadata = mp4::read_mp4_metadata(path)?;
        if let Some(title) = metadata.title {
            sig.title = title;
        }
        if let Some(artist) = metadata.people.first() {
            sig.artist = artist.clone();
        }
        sig.year = metadata.year.and_then(|n| n.try_into().ok()).or(sig.year);
        self.name = "mp4".into();
        let tracks = mp4::read_tracks_budgeted(path, memory_budget::shared_mode().is_yolo())?;
        for track in tracks.iter() {
            self.video |= track.is_video();
            if track.is_audio() {
                self.audio.push(
                    json!({"codec":track.codec, "language":language(track.language),
                    "name":track.name, "channels":track.channels, "sample_rate":track.sample_rate,
                    "bit_depth":track.pcm.map(|p|p.depth.bits()), "default":track.enabled}),
                );
            }
            if track.is_subtitle() {
                self.subtitles.push(
                    json!({"codec":track.codec, "language":language(track.language),
                    "name":track.name, "default":track.enabled}),
                );
            }
        }
        Ok(())
    }

    fn matroska(&mut self, path: &Path, sig: &mut Signature) -> R<()> {
        let metadata = mkv::read_mkv_metadata(path)?;
        self.name = "matroska".into();
        if let Some(title) = metadata.title {
            sig.title = title;
        }
        for (key, value) in metadata.tags {
            match key.to_ascii_lowercase().as_str() {
                "title" => sig.title = value,
                "artist" => sig.artist = value,
                "date_released" | "year" => {
                    sig.year = value.get(..4).and_then(|s| s.parse().ok()).or(sig.year)
                }
                _ => {}
            }
        }
        for track in metadata.tracks {
            match track.track_type {
                1 => self.video = true,
                2 => self.audio.push(json!({"codec":track.codec_id, "language":language(track.language),
                    "name":track.name, "channels":track.channels, "sample_rate":track.sample_rate,
                    "bit_depth": (track.bit_depth > 0).then_some(track.bit_depth)})),
                17 => self.subtitles.push(json!({"codec":track.codec_id,"language":language(track.language),"name":track.name})),
                _ => {}
            }
        }
        Ok(())
    }
}

pub(super) fn inspect(path: &Path, count: usize, cancel: Option<&AtomicBool>) -> R<Recording> {
    check(cancel)?;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    let mut head = [0; 16];
    file.read_exact(&mut head)
        .map_err(|e| format!("Incomplete media header: {e}"))?;
    let container = file_intake::detect_container(&head);
    let tags = crate::media_organizer::auto_tag(path);
    let mut sig = Signature {
        title: tags.title.unwrap_or_else(|| {
            path.file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into()
        }),
        artist: tags.artist.unwrap_or_default(),
        episode: tags.season.zip(tags.episode),
        year: tags.year,
        ..Default::default()
    };
    let memory = memory_budget::reserve_host_memory(media_versions::signature_bytes(count)?, 0)?;
    let mut info = ContainerInfo::default();
    match container {
        Container::IsoBaseMedia => info.movie(path, &mut sig)?,
        Container::Matroska => info.matroska(path, &mut sig)?,
        _ => {
            // A tagless MPEG audio sync can be identified here, but its
            // full frame and layer are validated by the decoder below.
            let format = stream::detect_format(&head).or_else(|| {
                (head[0] == 0xff && head[1] & 0xe0 == 0xe0 && head[1] & 6 != 0)
                    .then_some(stream::InputFormat::Mp3)
            });
            if let Some(format) = format {
                info.name = format.name().into();
                info.audio
                    .push(audio_file(path, format, &mut sig, count, cancel)?);
            } else if &head[..4] == b"RF64"
                || head[0..2] == [0x0b, 0x77]
                || (head[0] == 0xff && head[1] & 0xf6 == 0xf0)
            {
                let (program, _) = crate::audio_io::read_media_container_order(path)?;
                let sound = program.audio.first().ok_or("Missing sound")?;
                sig.duration_ms = milliseconds(sound.frames(), sound.sample_rate)?;
                sig.sound = media_versions::sound(
                    &sound.samples,
                    sound.channels,
                    sound.sample_rate,
                    count,
                    || check(cancel),
                )?;
                info.name = if &head[..4] == b"RF64" {
                    "rf64"
                } else if head[0] == 0xff {
                    "aac"
                } else {
                    "ac3"
                }
                .into();
                info.audio.push(json!({"codec":if info.name=="rf64" {"PCM"} else {&info.name},
                    "sample_rate":sound.sample_rate,"channels":sound.channels, "bit_depth":sound.source_pcm_bits,
                    "language":language(sound.language), "name":sound.name}));
            } else {
                info.video = true;
                if let Some(track) = file_intake::probe(path)?.audio {
                    info.audio.push(json!({"codec":track.codec.name(),"channels":track.channels,"sample_rate":track.sample_rate}));
                }
            }
        }
    }
    let video = if info.video {
        let video = pictures(path, &mut sig, count, cancel)?;
        info.name = video["container"].as_str().unwrap_or_default().to_owned();
        video
    } else {
        Value::Null
    };
    let mut audio_warning = None;
    if !info.audio.is_empty() && sig.sound.is_empty() {
        check(cancel)?;
        let budget = preview::active_preview_headroom(0)?;
        let decoded = match container {
            Container::IsoBaseMedia => crate::footage::read_mp4_audio_track(path, 0, budget),
            Container::Matroska => {
                crate::legacy_footage::read_matroska_audio_track(path, 0, budget)
            }
            Container::Avi => crate::legacy_footage::read_avi_audio_track(path, 0, budget),
            _ => Err("Audio comparison unavailable for this container".into()),
        };
        match decoded {
            Ok((sound, _, _)) => {
                let _samples = memory_budget::reserve_host_memory(
                    (sound.samples.len() as u64).saturating_mul(4),
                    0,
                )?;
                if !info.video {
                    sig.duration_ms = milliseconds(sound.frames(), sound.sample_rate)?;
                }
                sig.sound = media_versions::sound(
                    &sound.samples,
                    sound.channels,
                    sound.sample_rate,
                    count,
                    || check(cancel),
                )?;
            }
            Err(error) if info.video => audio_warning = Some(error),
            Err(error) => return Err(error),
        }
    }
    if sig.duration_ms == 0 || (sig.sound.is_empty() && sig.pictures.is_empty()) {
        return Err("No playable audio or video".into());
    }
    let after = path.metadata().map_err(|e| e.to_string())?;
    if before.len() != after.len() || before.modified().ok() != after.modified().ok() {
        return Err("File changed during analysis".into());
    }
    let row = json!({
        "path":path, "title":sig.title, "artist":sig.artist, "year":sig.year, "episode":sig.episode,
        "duration_ms":sig.duration_ms, "bytes":before.len(),
        "modified_ns":crate::library_catalog::modified_ns(&before),
        "bitrate_bps":(u128::from(before.len()) * 8000 / u128::from(sig.duration_ms)) as u64,
        "container":info.name, "video":video, "audio_tracks":info.audio, "subtitle_tracks":info.subtitles,
        "audio_warning":audio_warning, "picture_samples":sig.pictures.len(), "audio_samples":sig.sound.len()
    });
    Ok(Recording {
        signature: sig,
        row,
        _memory: memory,
    })
}
