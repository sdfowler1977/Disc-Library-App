//! Reading the source and writing the finished export for the timecode
//! burn-in.
//!
//! The source is decoded by the product's own decoders and the export is
//! written by the product's own encoders, so nothing outside the program is
//! called and the finished file holds only what a player needs.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::media_pipeline::{
    self,
    aac::{AacEncoder, AacPcmStream},
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer},
    MediaTags,
};

use super::render::Picture;
use super::{FrameRate, R, Settings};

/// What a finished export carries.
pub struct BurnOutcome {
    /// The container the export was written in.
    pub format: &'static str,
    /// The width of the export in pixels.
    pub width: u32,
    /// The height of the export in pixels.
    pub height: u32,
    /// The pictures the export holds.
    pub frames: u64,
    /// The clock reading the first picture carries.
    pub first_timecode: String,
    /// The clock reading the last picture carries.
    pub last_timecode: String,
    /// The sound tracks the export carries.
    pub audio_tracks: usize,
}

/// The file extension of a path, in lower case.
pub fn extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|text| text.to_str())
        .map(|text| text.to_ascii_lowercase())
}

/// Whether a path names a picture the burn-in can read.
pub fn is_picture_path(path: &Path) -> bool {
    matches!(
        extension(path).as_deref(),
        Some("png" | "jpg" | "jpeg" | "bmp" | "ppm")
    )
}

/// The rate a video track runs at.
pub fn source_frame_rate(path: &Path) -> R<FrameRate> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("The source at {} carries no video track", path.display()))?;
    track_frame_rate(video)
}

/// The rate a video track runs at, taken from the clock of the track.
fn track_frame_rate(video: &Mp4Track) -> R<FrameRate> {
    let timescale = video.timescale.max(1);
    let delta = video
        .sample_durations
        .iter()
        .copied()
        .find(|&duration| duration > 0)
        .unwrap_or(video.sample_delta);
    if delta == 0 {
        return Err("The video track of the source has no frame length".into());
    }
    FrameRate::new(timescale, delta)
}

/// A whole number carried down from a full-range sample.
fn to_u8(sample: u16) -> u8 {
    ((u32::from(sample) + 128) / 257).min(255) as u8
}

/// Reads a picture into the overlay's own picture type.
pub fn read_picture(path: &Path) -> R<Picture> {
    let bytes = std::fs::read(path).map_err(|error| {
        format!(
            "The source picture at {} could not be read: {error}",
            path.display()
        )
    })?;
    let (frame, _format) = crate::color_scopes::decode_still_picture(path, &bytes, false)?;
    let mut picture = Picture::new(frame.width as u32, frame.height as u32);
    for (index, pixel) in picture.rgb.chunks_exact_mut(3).enumerate() {
        pixel[0] = to_u8(frame.red[index]);
        pixel[1] = to_u8(frame.green[index]);
        pixel[2] = to_u8(frame.blue[index]);
    }
    picture.alpha.fill(255);
    Ok(picture)
}

/// Writes bytes beside their destination and only takes the place when they
/// are whole.
fn write_bytes(path: &Path, bytes: &[u8]) -> R<()> {
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|error| format!("Cannot allocate a name: {error}"))?;
    let temporary = path.with_file_name(format!(
        ".timecode-slate-{:032x}.part",
        u128::from_ne_bytes(nonce)
    ));
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("Cannot write {}: {error}", temporary.display()))?;
        file.write_all(bytes)
            .map_err(|error| format!("Cannot write {}: {error}", temporary.display()))?;
        file.sync_all()
            .map_err(|error| format!("Cannot sync {}: {error}", temporary.display()))?;
    }
    std::fs::hard_link(&temporary, path).map_err(|error| {
        let _ = std::fs::remove_file(&temporary);
        format!(
            "Cannot publish {} without overwriting: {error}",
            path.display()
        )
    })?;
    let _ = std::fs::remove_file(&temporary);
    Ok(())
}

/// Writes a picture and returns the format it was written in.
pub fn write_picture(path: &Path, picture: &Picture, transparent: bool) -> R<&'static str> {
    let format = match extension(path).as_deref() {
        Some("png") => "png",
        Some("ppm") => "ppm",
        Some(other) => {
            return Err(format!(
                "The output at {} has unsupported extension '.{other}'; a picture export needs a .png or .ppm output path",
                path.display()
            ))
        }
        None => {
            return Err(format!(
                "The output at {} has no file extension; a picture export needs a .png or .ppm output path",
                path.display()
            ))
        }
    };
    let count = picture.width as usize * picture.height as usize;
    let mut red = Vec::with_capacity(count);
    let mut green = Vec::with_capacity(count);
    let mut blue = Vec::with_capacity(count);
    for pixel in picture.rgb.chunks_exact(3) {
        red.push(u16::from(pixel[0]) * 257);
        green.push(u16::from(pixel[1]) * 257);
        blue.push(u16::from(pixel[2]) * 257);
    }
    let alpha = if transparent {
        Some(
            picture
                .alpha
                .iter()
                .map(|&value| u16::from(value) * 257)
                .collect(),
        )
    } else {
        None
    };
    let frame = crate::color_scopes::Frame {
        width: picture.width as usize,
        height: picture.height as usize,
        red,
        green,
        blue,
        depth: 8,
        alpha,
        primaries: None,
        transfer: None,
        matrix: None,
    };
    let bytes = match format {
        "png" => crate::color_scopes::media::encode_png(&frame)?,
        _ => crate::color_scopes::media::encode_ppm(&frame)?,
    };
    write_bytes(path, &bytes)?;
    Ok(format)
}

/// The colour matrix a track is described by, taken from the colour box of
/// the track and falling back to the size of the picture.
fn matrix_of(video: &Mp4Track) -> u16 {
    if let Some((_primaries, _transfer, matrix, _full_range)) = video.color_description {
        if matrix != 0 && matrix != 2 {
            return matrix;
        }
    }
    if video.width >= 1280 || video.height >= 720 {
        1
    } else {
        6
    }
}

/// Whether a track is written with a full range of luma.
fn full_range_of(video: &Mp4Track) -> bool {
    video
        .color_description
        .and_then(|(_, _, _, full_range)| full_range)
        .unwrap_or(false)
}

/// The decoder that reads the source video.
enum Source {
    /// An advanced video coding stream.
    Avc(BaselineH264Decoder),
    /// A high efficiency video coding stream.
    Hevc(crate::legacy_footage::hevc::dec::HvccStreamDecoder),
}

/// A file that is removed when the export is not published.
struct StagedFile(PathBuf);

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The sound of a source track.
struct Sound {
    /// The sound as whole samples, left channel first.
    samples: Vec<f32>,
    /// The rate the sound runs at.
    sample_rate: u32,
    /// The number of channels the sound carries.
    channels: u16,
}

/// Reads the source video and writes the export with the overlays burned in.
///
/// The slate is written before the program and the sound is held back by the
/// length of the slate, so the sound and the picture stay together.
pub fn burn_video(settings: &Settings, source: &Path, rate: &FrameRate) -> R<BurnOutcome> {
    let container = match extension(&settings.output).as_deref() {
        Some("mp4") => "mp4",
        Some("mov") => "mov",
        Some(other) => {
            return Err(format!(
                "The output at {} has unsupported extension '.{other}'; a video export needs a .mp4 or .mov output path",
                settings.output.display()
            ))
        }
        None => {
            return Err(format!(
                "The output at {} has no file extension; a video export needs a .mp4 or .mov output path",
                settings.output.display()
            ))
        }
    };

    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("The source at {} carries no video track", source.display()))?;
    let width = video.width;
    let height = video.height;
    if width == 0 || height == 0 {
        return Err("The video track of the source has no size".into());
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(format!(
            "The video track of the source is {} by {}, which is not an even size",
            width, height
        ));
    }
    let frame_count = video.sample_durations.len();
    if frame_count == 0 {
        return Err("The video track of the source carries no pictures".into());
    }

    let decoder = match video.codec.as_str() {
        "avc1" | "avc3" => Source::Avc(BaselineH264Decoder::from_avcc(&video.avcc_record)?),
        "hvc1" | "hev1" => Source::Hevc(
            crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?,
        ),
        other => {
            return Err(format!(
                "The source video is coded as {other:?}, which the burn-in cannot read; it reads H.264 and H.265 video"
            ))
        }
    };

    // The sound is read before the pictures are written, so a source whose
    // sound cannot be carried is refused before any work is done.
    let mut sounds = Vec::new();
    for track in tracks.iter().filter(|track| track.is_audio()) {
        if track.codec != "mp4a" {
            return Err(format!(
                "The source sound is coded as {:?}, which the burn-in cannot carry; it carries AAC sound",
                track.codec
            ));
        }
        sounds.push(read_sound(source, track)?);
    }

    let mut topology = media_pipeline::active_topology(false);
    // The workers the job asks for set how many slices the encoder cuts each
    // picture into, so the export runs across the cores the job names.
    if settings.workers > 0 {
        topology.default_workers = settings.workers;
    }
    let pixels = u64::from(width) * u64::from(height);
    if !settings.yolo && !topology.memory.allows(pixels * 48) {
        return Err("Insufficient memory for the export dimensions".into());
    }

    let rounded = rate.nominal();
    let bitrate = (pixels * u64::from(rounded) / 4000).clamp(800, u32::MAX as u64) as u32;
    let mut config = H264EncoderConfig::new(width as usize, height as usize, rounded, bitrate);
    config.rate_control = RateControlMode::Crf { crf: 18 };
    let mut encoder = RealH264Encoder::with_config(config);

    let (staged, file) = mp4::open_unique_scratch_file(&settings.output, container)?;
    let guard = StagedFile(staged.clone());
    let mut writer = Mp4Writer::create_with_file(
        &staged,
        file,
        width,
        height,
        rounded,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_picture_rate(rate.numerator, rate.denominator)?;
    writer.set_video_config(encoder.avcc_record());

    // The sound tracks are declared before the first picture is written.
    let mut sound_writers = Vec::new();
    for sound in &sounds {
        let stream = AacPcmStream::new(AacEncoder::new(sound.sample_rate, sound.channels, 256));
        let index = writer.add_audio(AudioTrackSpec::aac(
            "Source",
            *b"und",
            sound.sample_rate,
            sound.channels,
            stream.audio_specific_config(),
        ));
        // The slate holds the sound back by its own length, and the encoder
        // delay of the sound is trimmed on the media clock.
        writer.set_audio_lead_ms(index, slate_milliseconds(settings, rate));
        writer.set_audio_media_start(index, 1024)?;
        sound_writers.push((index, stream));
    }

    let mut durations: Vec<u32> = Vec::with_capacity(frame_count + settings.slate_frames as usize);
    let mut written = 0u64;
    let first_frame = settings.first_frame(rate);

    // The slate is written first so that the export opens on the card.
    for index in 0..settings.slate_frames {
        let reading =
            super::timecode_at(first_frame + u64::from(index), rate, settings.drop_frame);
        let mut picture = Picture::new(width, height);
        super::apply_slate(&mut picture, settings, &reading);
        write_picture_frame(
            &mut writer,
            &mut encoder,
            &topology,
            &picture,
            &mut durations,
            rate,
            written,
            true,
        )?;
        written += 1;
    }

    let mut input = std::fs::File::open(source).map_err(|error| {
        format!(
            "The source at {} could not be read: {error}",
            source.display()
        )
    })?;
    let matrix = matrix_of(video);
    let full_range = full_range_of(video);
    let pictures = decode_pictures(&mut input, video, decoder, matrix, full_range)?;
    for (index, picture) in pictures.into_iter().enumerate() {
        let reading = super::timecode_at(
            first_frame + u64::from(settings.slate_frames) + index as u64,
            rate,
            settings.drop_frame,
        );
        let mut picture = picture;
        super::apply_overlays(&mut picture, settings, &reading);
        write_picture_frame(
            &mut writer,
            &mut encoder,
            &topology,
            &picture,
            &mut durations,
            rate,
            written,
            index == 0,
        )?;
        written += 1;
    }

    writer.set_video_durations(&durations)?;
    for (index, sound) in sounds.iter().enumerate() {
        let (track, stream) = &mut sound_writers[index];
        write_sound(&mut writer, track, stream, sound)?;
    }
    writer.finish()?;
    drop(guard);

    let first = super::timecode_at(first_frame, rate, settings.drop_frame);
    let last = super::timecode_at(
        first_frame + written.saturating_sub(1),
        rate,
        settings.drop_frame,
    );
    Ok(BurnOutcome {
        format: container,
        width,
        height,
        frames: written,
        first_timecode: first.format(),
        last_timecode: last.format(),
        audio_tracks: sounds.len(),
    })
}

/// The length of the slate in milliseconds.
fn slate_milliseconds(settings: &Settings, rate: &FrameRate) -> u64 {
    let frames = u64::from(settings.slate_frames);
    let numerator = u64::from(rate.numerator);
    let denominator = u64::from(rate.denominator);
    frames * denominator * 1000 / numerator.max(1)
}

/// Reads and decodes the sound of a source track.
fn read_sound(source: &Path, track: &Mp4Track) -> R<Sound> {
    let mut file = std::fs::File::open(source).map_err(|error| {
        format!(
            "The source at {} could not be read: {error}",
            source.display()
        )
    })?;
    let mut samples = Vec::with_capacity(track.sizes.len());
    for index in 0..track.sizes.len() {
        samples.push(mp4::read_sample(&mut file, track, index)?);
    }
    let channels = track.channels.max(1);
    let decoded = crate::media_pipeline::aac_lc::decode_audio(&samples, channels as usize)?;
    Ok(Sound {
        samples: decoded,
        sample_rate: track.sample_rate.max(1),
        channels,
    })
}

/// Writes the sound of the source into the export.
fn write_sound(
    writer: &mut Mp4Writer,
    index: &mut usize,
    stream: &mut AacPcmStream,
    sound: &Sound,
) -> R<()> {
    let channels = sound.channels as usize;
    let total = sound.samples.len() / channels.max(1);
    if total == 0 {
        return Ok(());
    }
    let mut block = vec![0i16; 1024 * channels];
    let mut written = 0u64;
    while written < total as u64 {
        for (position, frame) in block.chunks_exact_mut(channels).enumerate() {
            let at = written + position as u64;
            for (channel, sample) in frame.iter_mut().enumerate() {
                let source_at = (at as usize) * channels + channel;
                let value = sound.samples.get(source_at).copied().unwrap_or(0.0);
                *sample = (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            }
        }
        let packets = stream.push(&block);
        if packets.len() != 1 || packets[0].data.is_empty() {
            return Err("Could not encode the sound of the export".into());
        }
        writer.write_audio_sample_with_duration(
            *index,
            &packets[0].data,
            (total as u64 - written).min(1024) as u32,
        )?;
        written += 1024;
    }
    Ok(())
}

/// Encodes one picture and writes it into the export.
fn write_picture_frame(
    writer: &mut Mp4Writer,
    encoder: &mut RealH264Encoder,
    topology: &ComputeTopology,
    picture: &Picture,
    durations: &mut Vec<u32>,
    rate: &FrameRate,
    index: u64,
    keyframe: bool,
) -> R<()> {
    let (y, u, v) = media_pipeline::color::rgb24_to_yuv420p(
        &picture.rgb,
        picture.width as usize,
        picture.height as usize,
    )?;
    let numerator = u64::from(rate.numerator.max(1));
    let denominator = u64::from(rate.denominator.max(1));
    let pts_us = index * 1_000_000 * denominator / numerator;
    let (sample, _) = encoder.encode_yuv420p(topology, &y, &u, &v, pts_us, keyframe);
    writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
    durations.push(rate.denominator);
    Ok(())
}

/// Reads the source video and gives every picture in the order it is shown.
fn decode_pictures(
    input: &mut std::fs::File,
    video: &Mp4Track,
    decoder: Source,
    matrix: u16,
    full_range: bool,
) -> R<Vec<Picture>> {
    let (mut avc, mut hevc) = match decoder {
        Source::Avc(decoder) => (Some(decoder), None),
        Source::Hevc(decoder) => (None, Some(decoder)),
    };

    // The pictures are shown in the order the composition offsets give, which
    // is not always the order they are decoded in.
    let mut tick = 0i128;
    let mut order = Vec::with_capacity(video.sample_durations.len());
    for (index, &delta) in video.sample_durations.iter().enumerate() {
        let offset = video
            .composition_offsets
            .get(index)
            .copied()
            .unwrap_or_default() as i128;
        order.push((tick + offset, index));
        tick += i128::from(delta);
    }
    order.sort_unstable();

    let mut pictures = Vec::with_capacity(order.len());
    let mut pending: HashMap<usize, media_pipeline::h264::DecodedYuvFrame> = HashMap::new();
    let mut ready: VecDeque<crate::legacy_footage::hevc::SignalPicture> = VecDeque::new();
    let mut next = 0usize;
    for (_, target) in order {
        if let Some(decoder) = avc.as_mut() {
            while next <= target {
                let sample = mp4::read_sample(input, video, next)?;
                let decoded = decoder.decode_avcc_sample(&sample)?;
                pending.insert(next, decoded);
                next += 1;
            }
            let decoded = pending
                .remove(&target)
                .ok_or_else(|| "The source video is missing a picture".to_string())?;
            let rgb = media_pipeline::color::yuv420p_matrix_to_rgb24(
                &decoded.y,
                &decoded.u,
                &decoded.v,
                decoded.width,
                decoded.height,
                matrix,
                full_range,
            )?;
            let mut picture = Picture::new(decoded.width as u32, decoded.height as u32);
            picture.rgb.copy_from_slice(&rgb);
            picture.alpha.fill(255);
            pictures.push(picture);
        } else if let Some(decoder) = hevc.as_mut() {
            while ready.is_empty() && next < video.sample_durations.len() {
                let sample = mp4::read_sample(input, video, next)?;
                ready.extend(decoder.push_signal(&sample)?);
                next += 1;
            }
            if ready.is_empty() {
                ready.extend(decoder.flush_signal());
            }
            let signal = ready
                .pop_front()
                .ok_or_else(|| "The source video is missing a picture".to_string())?;
            let (red, green, blue) = media_pipeline::color::yuv420p_matrix_to_rgb16(
                &signal.y,
                &signal.u,
                &signal.v,
                signal.width,
                signal.height,
                signal.depth,
                matrix,
                full_range,
                None,
            )?;
            let mut picture = Picture::new(signal.width as u32, signal.height as u32);
            for (index, pixel) in picture.rgb.chunks_exact_mut(3).enumerate() {
                pixel[0] = to_u8(red[index]);
                pixel[1] = to_u8(green[index]);
                pixel[2] = to_u8(blue[index]);
            }
            picture.alpha.fill(255);
            pictures.push(picture);
        } else {
            return Err("The source video carries no decoder".into());
        }
    }
    Ok(pictures)
}
