//! Reading real media and writing it back as MP4.
//!
//! The pictures come out of the decoder that reads the file and the sound
//! comes out of the samples the file holds, so every edit that uses this
//! module works on the media itself rather than on a stand-in for it.

use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy};
use std::fs::File;
use std::path::Path;

/// One picture in the 4:2:0 form the decoders and the encoders use.
#[derive(Debug, Clone)]
pub struct Picture {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// A whole video track, decoded.
#[derive(Debug, Clone)]
pub struct Video {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub pictures: Vec<Picture>,
}

impl Video {
    /// The length of the track in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        if self.fps == 0 {
            return 0;
        }
        (self.pictures.len() as u64 * 1000) / u64::from(self.fps)
    }
}

/// A whole audio track, decoded to sixteen bit samples.
#[derive(Debug, Clone)]
pub struct Sound {
    pub sample_rate: u32,
    pub channels: u16,
    /// The samples of every channel, one after the other.
    pub samples: Vec<i16>,
}

impl Sound {
    /// The samples of every channel mixed down to one.
    pub fn mono(&self) -> Vec<f64> {
        let channels = self.channels.max(1) as usize;
        let frames = self.samples.len() / channels;
        let mut out = Vec::with_capacity(frames);
        for frame in 0..frames {
            let mut sum = 0.0f64;
            for channel in 0..channels {
                sum += f64::from(self.samples[frame * channels + channel]);
            }
            out.push(sum / channels as f64);
        }
        out
    }
}

/// One sound track on the way out.
#[derive(Debug, Clone)]
pub struct OutSound {
    pub name: String,
    /// The ISO 639-2 code of the language of the track.
    pub language: [u8; 3],
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

/// One track of an existing file, read back from its sample tables.
#[derive(Debug, Clone)]
pub struct Track {
    pub index: usize,
    pub is_video: bool,
    pub is_pcm: bool,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: Option<String>,
    pub codec: String,
    pub fps: u32,
}

/// Read the tracks of an existing MP4 file.
pub fn read_tracks(path: &Path) -> Result<Vec<Track>, String> {
    let tracks = mp4::read_tracks(path)?;
    let mut out = Vec::with_capacity(tracks.len());
    for (index, track) in tracks.iter().enumerate() {
        let fps = if track.sample_delta > 0 {
            // The rate of the track is its timescale over the length of one
            // of its samples: the timescale is the rate of the track times a
            // thousand, so the two divide into the rate itself.
            (u64::from(track.timescale) / u64::from(track.sample_delta)) as u32
        } else {
            0
        };
        out.push(Track {
            index,
            is_video: track.is_video(),
            is_pcm: track.is_pcm(),
            width: track.width,
            height: track.height,
            sample_rate: track.sample_rate,
            channels: track.channels,
            language: track.language.clone(),
            codec: track.codec.clone(),
            fps,
        });
    }
    Ok(out)
}

/// Decode every picture of the video track of an existing file.
pub fn decode_video(path: &Path) -> Result<Video, String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| "The file holds no video track".to_string())?;
    if video.avcc_record.is_empty() {
        return Err("The video track carries no decoder configuration".into());
    }
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut pictures = Vec::with_capacity(video.sizes.len());
    let mut width = video.width;
    let mut height = video.height;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        let frame = decoder
            .decode_avcc_sample(&sample)
            .map_err(|e| format!("Cannot decode picture {}: {e}", index + 1))?;
        width = frame.width as u32;
        height = frame.height as u32;
        pictures.push(Picture {
            y: frame.y,
            u: frame.u,
            v: frame.v,
        });
    }
    if pictures.is_empty() {
        return Err("The video track holds no pictures".into());
    }
    let fps = if video.sample_delta > 0 {
        // The rate of the track is its timescale over the length of one of
        // its samples.
        (u64::from(video.timescale) / u64::from(video.sample_delta)) as u32
    } else {
        25
    };
    Ok(Video {
        width,
        height,
        fps: fps.max(1),
        pictures,
    })
}

/// Read the samples of an uncompressed audio track of an existing file.
pub fn decode_sound(path: &Path, track_index: usize) -> Result<Sound, String> {
    let tracks = mp4::read_tracks(path)?;
    let track = tracks
        .get(track_index)
        .ok_or_else(|| "The file holds no such track".to_string())?;
    if !track.is_pcm() {
        return Err(format!(
            "The track holds {} sound, and only uncompressed samples can be read",
            track.codec
        ));
    }
    let mut file = File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let samples = mp4::read_pcm_samples(&mut file, track)?;
    Ok(Sound {
        sample_rate: track.sample_rate,
        channels: track.channels.max(1),
        samples,
    })
}

/// The bitrate a picture track of this size and rate is given.
fn bitrate_for(width: u32, height: u32, fps: u32) -> u32 {
    let bits = u64::from(width) * u64::from(height) * u64::from(fps.max(1)) / 10_000;
    bits.clamp(64, 40_000) as u32
}

/// Write pictures and sound tracks into a new MP4 file.
///
/// The sound is written as uncompressed samples, so the samples that came
/// out of the source are the samples that reach the file. The chapters are
/// written in the chapter box a player reads for its chapter list.
pub fn write_mp4(
    target: &Path,
    width: u32,
    height: u32,
    fps: u32,
    pictures: &[Picture],
    sounds: &[OutSound],
    chapters: &[MarkerSpan],
) -> Result<(), String> {
    if pictures.is_empty() {
        return Err("There are no pictures to write".into());
    }
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot make the output folder: {e}"))?;
        }
    }
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps.max(1),
        bitrate_for(width, height, fps),
    ));
    let mut writer = Mp4Writer::create(
        target,
        width,
        height,
        fps.max(1),
        &MediaTags::default(),
        chapters,
    )?;
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let step_us = 1_000_000 / u64::from(fps.max(1));
    for (index, picture) in pictures.iter().enumerate() {
        let (sample, _receipt) = encoder.encode_yuv420p(
            &topology,
            &picture.y,
            &picture.u,
            &picture.v,
            index as u64 * step_us,
            index == 0,
        );
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
    }
    for sound in sounds {
        let track = writer.add_audio(AudioTrackSpec::pcm(
            sound.name.clone(),
            sound.language,
            sound.sample_rate,
            sound.channels,
        ));
        let channels = u32::from(sound.channels.max(1));
        let per_channel = (sound.samples.len() as u32) / channels.max(1);
        writer.set_audio_frame_samples(track, per_channel.max(1));
        let mut bytes = Vec::with_capacity(sound.samples.len() * 2);
        for sample in &sound.samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        writer.write_audio_sample(track, &bytes)?;
    }
    writer.finish()?;
    Ok(())
}

/// Build the chapter list of a file from the markers of a timeline.
pub fn chapters_from_markers(markers: &[(u64, String)]) -> Vec<MarkerSpan> {
    markers
        .iter()
        .map(|(start_ms, label)| MarkerSpan {
            start_ms: *start_ms,
            end_ms: start_ms.saturating_add(1),
            kind: MarkerKind::Chapter,
            label: label.clone(),
        })
        .collect()
}

/// Turn a decoded picture into the colour form the retiming engine works in.
///
/// The engine measures and moves colour, so the picture is turned into
/// colour and back again. The luma of the picture is carried across the
/// change as it is and the two chroma planes are opened out to the size of
/// the picture.
pub fn to_rgb(picture: &Picture, width: u32, height: u32) -> crate::time_remap::Picture {
    let width = width as usize;
    let height = height as usize;
    let mut out = crate::time_remap::Picture::new(width as u32, height as u32);
    for row in 0..height {
        for column in 0..width {
            let luma = f64::from(picture.y[row * width + column]);
            let chroma_row = row / 2;
            let chroma_column = column / 2;
            let chroma_width = width / 2;
            let blue_difference = f64::from(picture.v[chroma_row * chroma_width + chroma_column]) - 128.0;
            let red_difference = f64::from(picture.u[chroma_row * chroma_width + chroma_column]) - 128.0;
            let red = (luma + 1.402 * blue_difference).clamp(0.0, 255.0);
            let green =
                (luma - 0.344_136 * red_difference - 0.714_136 * blue_difference).clamp(0.0, 255.0);
            let blue = (luma + 1.772 * red_difference).clamp(0.0, 255.0);
            out.set(
                column as u32,
                row as u32,
                crate::time_remap::Colour::new(
                    (red * 257.0) as u16,
                    (green * 257.0) as u16,
                    (blue * 257.0) as u16,
                ),
            );
        }
    }
    out
}

/// Turn a picture of the retiming engine back into the form the encoder takes.
///
/// The two chroma planes are averaged over the four pixels they cover, so
/// the picture that comes out holds the same colour the picture that went in
/// held.
pub fn from_rgb(picture: &crate::time_remap::Picture, width: u32, height: u32) -> Picture {
    let width = width as usize;
    let height = height as usize;
    let mut out = Picture {
        y: vec![0u8; width * height],
        u: vec![128u8; (width / 2) * (height / 2)],
        v: vec![128u8; (width / 2) * (height / 2)],
    };
    let chroma_width = width / 2;
    let mut red_sums = vec![0f64; chroma_width * (height / 2)];
    let mut blue_sums = vec![0f64; chroma_width * (height / 2)];
    for row in 0..height {
        for column in 0..width {
            let colour = picture
                .pixel(column as u32, row as u32)
                .unwrap_or_default();
            let red = f64::from(colour.r) / 257.0;
            let green = f64::from(colour.g) / 257.0;
            let blue = f64::from(colour.b) / 257.0;
            let luma = 0.299 * red + 0.587 * green + 0.114 * blue;
            out.y[row * width + column] = luma.clamp(0.0, 255.0) as u8;
            let chroma_row = row / 2;
            let chroma_column = column / 2;
            red_sums[chroma_row * chroma_width + chroma_column] += blue - luma;
            blue_sums[chroma_row * chroma_width + chroma_column] += red - luma;
        }
    }
    for row in 0..height / 2 {
        for column in 0..chroma_width {
            let at = row * chroma_width + column;
            out.u[at] = (0.564 * red_sums[at] / 4.0 + 128.0).clamp(0.0, 255.0) as u8;
            out.v[at] = (0.713 * blue_sums[at] / 4.0 + 128.0).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Draw a picture onto a canvas of a given size at a given share of it.
///
/// The picture is scaled to the share of the canvas it is given and is
/// placed in the middle of the canvas, so the rest of the canvas holds the
/// colour of the picture's own black.
pub fn place_scaled(
    canvas: (u32, u32),
    picture: &Picture,
    width: u32,
    height: u32,
    scale: f64,
) -> Picture {
    let (canvas_width, canvas_height) = (canvas.0.max(1), canvas.1.max(1));
    let target_width = ((f64::from(canvas_width) * scale).round() as u32).max(1);
    let target_height = ((f64::from(canvas_height) * scale).round() as u32).max(1);
    if target_width >= canvas_width && target_height >= canvas_height {
        return scale_picture(picture, width, height, canvas_width, canvas_height);
    }
    let scaled = scale_picture(picture, width, height, target_width, target_height);
    let mut out = Picture {
        y: vec![0u8; (canvas_width * canvas_height) as usize],
        u: vec![128u8; ((canvas_width / 2) * (canvas_height / 2)) as usize],
        v: vec![128u8; ((canvas_width / 2) * (canvas_height / 2)) as usize],
    };
    let left = (canvas_width.saturating_sub(target_width)) / 2;
    let top = (canvas_height.saturating_sub(target_height)) / 2;
    for row in 0..target_height {
        let at_row = (top + row).min(canvas_height - 1);
        for column in 0..target_width {
            let at_column = (left + column).min(canvas_width - 1);
            out.y[(at_row * canvas_width + at_column) as usize] =
                scaled.y[(row * target_width + column) as usize];
        }
    }
    for row in 0..(target_height / 2) {
        let at_row = ((top + row * 2) / 2).min(canvas_height / 2 - 1);
        for column in 0..(target_width / 2) {
            let at_column = ((left + column * 2) / 2).min(canvas_width / 2 - 1);
            out.u[(at_row * canvas_width / 2 + at_column) as usize] =
                scaled.u[(row * target_width / 2 + column) as usize];
            out.v[(at_row * canvas_width / 2 + at_column) as usize] =
                scaled.v[(row * target_width / 2 + column) as usize];
        }
    }
    out
}

/// Scale one picture to another size.
///
/// The luma plane is averaged over the area each new pixel covers and the
/// two chroma planes are averaged over the area each new sample covers, so
/// a picture that shrinks loses detail rather than aliasing it away.
pub fn scale_picture(
    picture: &Picture,
    from_width: u32,
    from_height: u32,
    to_width: u32,
    to_height: u32,
) -> Picture {
    if from_width == to_width && from_height == to_height {
        return picture.clone();
    }
    let from_width = from_width.max(1) as usize;
    let from_height = from_height.max(1) as usize;
    let to_width = to_width.max(1) as usize;
    let to_height = to_height.max(1) as usize;
    let scale_plane = |plane: &[u8], source_width: usize, source_height: usize| -> Vec<u8> {
        let mut out = vec![0u8; to_width * to_height];
        for row in 0..to_height {
            let first_row = row * from_height / to_height;
            let last_row = ((row + 1) * from_height / to_height).max(first_row + 1);
            for column in 0..to_width {
                let first_column = column * from_width / to_width;
                let last_column = ((column + 1) * from_width / to_width).max(first_column + 1);
                let mut sum = 0u32;
                let mut count = 0u32;
                for source_row in first_row..last_row.min(source_height) {
                    for source_column in first_column..last_column.min(source_width) {
                        sum += u32::from(plane[source_row * source_width + source_column]);
                        count += 1;
                    }
                }
                out[row * to_width + column] = if count == 0 {
                    0
                } else {
                    (sum / count) as u8
                };
            }
        }
        out
    };
    Picture {
        y: scale_plane(&picture.y, from_width, from_height),
        u: scale_plane(&picture.u, from_width / 2, from_height / 2),
        v: scale_plane(&picture.v, from_width / 2, from_height / 2),
    }
}
