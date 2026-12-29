//! Reading the image subtitles a disc or a release carries.
//!
//! Six kinds of source are read: a presentation-sequence file, a raw VobSub
//! stream with its index, an MPEG program stream that carries DVD
//! subpictures, a transport stream that carries disc presentation graphics,
//! and a movie file that holds a subtitle track of its own. Each one gives
//! the frames the recognizer reads, with the times the frames are shown for.

use std::path::Path;

use crate::media_pipeline::mp4;
use crate::media_pipeline::transport::{Codec, TsDemuxer};
use crate::pgs_subtitles::PgsAssembler;
use crate::subtitles_chapters::{
    dvd_spu_parse, scan_subpicture_pes, sup_parse, vobsub_idx_parse, vobsub_raw_parse,
    vobsub_rle_decode,
};

use super::layout::ink_from_codes;

/// One frame of image subtitles.
#[derive(Clone, Debug)]
pub struct Frame {
    /// The time the frame appears, in milliseconds.
    pub start_ms: u64,
    /// The time the frame goes away, in milliseconds.
    pub end_ms: u64,
    /// Whether the frame is a forced subtitle.
    pub forced: bool,
    /// The width of the frame, in pixels.
    pub width: usize,
    /// The height of the frame, in pixels.
    pub height: usize,
    /// The coverage of every pixel: solid ink is 1.0.
    pub ink: Vec<f32>,
    /// The colour code of every pixel, row by row.
    pub codes: Vec<u8>,
    /// The subpicture packet the frame came from, when the source keeps one.
    pub packet: Vec<u8>,
}

/// The kind of source the reader was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// A presentation-sequence file.
    Sup,
    /// A raw VobSub stream.
    Sub,
    /// A VobSub index with its stream.
    Idx,
    /// An MPEG program stream carrying DVD subpictures.
    ProgramStream,
    /// A transport stream carrying disc presentation graphics.
    TransportStream,
    /// A movie file carrying a subtitle track of its own.
    Movie,
}

impl SourceKind {
    /// The name of the kind, as it is written in a report.
    pub fn name(&self) -> &'static str {
        match self {
            SourceKind::Sup => "presentation-sequence",
            SourceKind::Sub => "vobsub-stream",
            SourceKind::Idx => "vobsub-index",
            SourceKind::ProgramStream => "mpeg-program-stream",
            SourceKind::TransportStream => "mpeg-transport-stream",
            SourceKind::Movie => "movie-subtitle-track",
        }
    }
}

/// The image subtitles a source holds.
#[derive(Clone, Debug)]
pub struct Source {
    /// The kind of source that was read.
    pub kind: SourceKind,
    /// The frames the source holds, in the order they are shown.
    pub frames: Vec<Frame>,
}

/// Read the image subtitles a file holds.
pub fn read(path: &Path) -> Result<Source, String> {
    let name = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match name.as_str() {
        "sup" => read_sup(path),
        "sub" => read_sub(path),
        "idx" => read_idx(path),
        "ts" | "m2ts" => read_transport(path),
        "mp4" | "m4v" | "mov" => read_movie(path),
        _ => read_program_stream(path),
    }
}

/// Read a presentation-sequence file.
///
/// A file that opens with the presentation-sequence marker holds DVD
/// subpictures. A file that opens with the presentation-graphics marker holds
/// disc presentation graphics, which are read as graphics and not as
/// subpictures.
fn read_sup(path: &Path) -> Result<Source, String> {
    let data =
        std::fs::read(path).map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    if data.starts_with(b"PG") {
        return read_presentation_graphics(path, &data);
    }
    let pictures = sup_parse(&data)
        .map_err(|error| format!("Cannot read the subtitles in {}: {error}", path.display()))?;
    let frames = pictures.into_iter().map(|picture| frame_from_picture(&picture, None)).collect();
    Ok(Source {
        kind: SourceKind::Sup,
        frames,
    })
}

/// The frame of one subpicture, with the ink its colour indices carry.
fn frame_from_picture(
    picture: &crate::subtitles_chapters::SpuSubPicture,
    packet: Option<Vec<u8>>,
) -> Frame {
    let width = picture.width as usize;
    let height = picture.height as usize;
    let palette = if picture.is_8bit {
        None
    } else {
        Some(&picture.colormap)
    };
    let (ink, codes) = ink_from_codes(&picture.bitmap, width, height, palette);
    Frame {
        start_ms: picture.start_ms,
        end_ms: picture.end_ms.max(picture.start_ms + 1),
        forced: picture.forced,
        width,
        height,
        ink,
        codes,
        packet: packet.unwrap_or_default(),
    }
}

/// Read a raw VobSub stream.
fn read_sub(path: &Path) -> Result<Source, String> {
    let data =
        std::fs::read(path).map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let packets = vobsub_raw_parse(&data)
        .map_err(|error| format!("Cannot read the subtitles in {}: {error}", path.display()))?;
    let frames = vobsub_frames(&packets)?;
    Ok(Source {
        kind: SourceKind::Sub,
        frames,
    })
}

/// Turn raw VobSub packets into frames.
fn vobsub_frames(packets: &[crate::subtitles_chapters::RawSubPacket]) -> Result<Vec<Frame>, String> {
    let mut frames = Vec::new();
    for (index, packet) in packets.iter().enumerate() {
        let rows = vobsub_rle_decode(&packet.rle)
            .map_err(|error| format!("Cannot read a VobSub frame: {error}"))?;
        if rows.is_empty() {
            continue;
        }
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let height = rows.len();
        let mut codes = vec![0u8; width * height];
        for (row, line) in rows.iter().enumerate() {
            for (column, value) in line.iter().enumerate().take(width) {
                codes[row * width + column] = *value;
            }
        }
        let end_ms = packets
            .get(index + 1)
            .map(|next| next.pts_ms)
            .unwrap_or(packet.pts_ms + 2_000);
        let (ink, codes) = ink_from_codes(&codes, width, height, None);
        frames.push(Frame {
            start_ms: packet.pts_ms,
            end_ms: end_ms.max(packet.pts_ms + 1),
            forced: false,
            width,
            height,
            ink,
            codes,
            packet: packet.rle.clone(),
        });
    }
    Ok(frames)
}

/// Read a VobSub index and the stream it points into.
fn read_idx(path: &Path) -> Result<Source, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let index = vobsub_idx_parse(&text)
        .map_err(|error| format!("Cannot read the subtitle index in {}: {error}", path.display()))?;
    let stream_path = path.with_extension("sub");
    let data = std::fs::read(&stream_path)
        .map_err(|error| format!("Cannot read {}: {error}", stream_path.display()))?;
    let mut frames = Vec::new();
    for (position, entry) in index.entries.iter().enumerate() {
        let at = entry.filepos as usize;
        if at + 6 > data.len() {
            continue;
        }
        let size = ((data[at + 4] as usize) << 8) | data[at + 5] as usize;
        if at + 6 + size > data.len() {
            continue;
        }
        let rle = data[at + 6..at + 6 + size].to_vec();
        let packets = vec![crate::subtitles_chapters::RawSubPacket {
            pts_ms: entry.start_ms,
            rle,
        }];
        let mut made = vobsub_frames(&packets)?;
        if let Some(frame) = made.first_mut() {
            frame.end_ms = index
                .entries
                .get(position + 1)
                .map(|next| next.start_ms)
                .unwrap_or(frame.end_ms);
            frames.push(frame.clone());
        }
    }
    Ok(Source {
        kind: SourceKind::Idx,
        frames,
    })
}

/// Read an MPEG program stream that carries DVD subpictures.
fn read_program_stream(path: &Path) -> Result<Source, String> {
    let data =
        std::fs::read(path).map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let mut frames = Vec::new();
    for packet in scan_subpicture_pes(&data) {
        let pictures = dvd_spu_parse(&packet.payload)
            .map_err(|error| format!("Cannot read a subpicture: {error}"))?;
        for picture in pictures {
            frames.push(frame_from_picture(&picture, Some(packet.payload.clone())));
        }
    }
    Ok(Source {
        kind: SourceKind::ProgramStream,
        frames,
    })
}

/// Read a transport stream that carries disc presentation graphics.
fn read_transport(path: &Path) -> Result<Source, String> {
    let mut demuxer = TsDemuxer::open(path)?;
    let mut assembler = PgsAssembler::default();
    let mut pts_ms = 0u64;
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.codec != Codec::Pgs {
            continue;
        }
        if chunk.pes_start {
            pts_ms = chunk.pts.map(|ticks| ticks * 1_000 / 90).unwrap_or(pts_ms);
        }
        assembler.push_pes_payload(pts_ms, &chunk.data);
    }
    let sets = assembler.finish();
    let frames = presentation_graphics_frames(&sets);
    Ok(Source {
        kind: SourceKind::TransportStream,
        frames,
    })
}

/// Read a movie file that carries a subtitle track of its own.
fn read_movie(path: &Path) -> Result<Source, String> {
    let tracks = mp4::read_tracks(path)
        .map_err(|error| format!("Cannot read the tracks of {}: {error}", path.display()))?;
    let subtitle = tracks
        .iter()
        .find(|track| track.is_subtitle())
        .ok_or_else(|| format!("{} holds no subtitle track", path.display()))?;
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let mut frames = Vec::new();
    for index in 0..subtitle.sizes.len() {
        let sample = mp4::read_sample(&mut file, subtitle, index)
            .map_err(|error| format!("Cannot read a subtitle sample: {error}"))?;
        let pictures = dvd_spu_parse(&sample)
            .map_err(|error| format!("Cannot read a subpicture: {error}"))?;
        for picture in pictures {
            frames.push(frame_from_picture(&picture, Some(sample.clone())));
        }
    }
    Ok(Source {
        kind: SourceKind::Movie,
        frames,
    })
}

/// Read a presentation-sequence file that holds disc presentation graphics.
fn read_presentation_graphics(path: &Path, data: &[u8]) -> Result<Source, String> {
    let sets = presentation_graphics_sets(data);
    let frames = presentation_graphics_frames(&sets);
    if frames.is_empty() {
        return Err(format!("{} holds no presentation graphics", path.display()));
    }
    Ok(Source {
        kind: SourceKind::Sup,
        frames,
    })
}

/// The display sets of a presentation-sequence file that holds disc
/// presentation graphics.
///
/// Every segment of the file carries the time it is shown for, so the sets are
/// cut where one display set ends and the next begins.
fn presentation_graphics_sets(data: &[u8]) -> Vec<crate::pgs_subtitles::PgsDisplaySet> {
    let mut assembler = PgsAssembler::default();
    let mut at = 0usize;
    while at + 9 <= data.len() {
        if &data[at..at + 2] != b"PG" {
            at += 1;
            continue;
        }
        let ticks = u32::from_be_bytes([data[at + 2], data[at + 3], data[at + 4], data[at + 5]]);
        let pts_ms = u64::from(ticks) * 1_000 / 90;
        let size = u16::from_be_bytes([data[at + 7], data[at + 8]]) as usize;
        let end = (at + 9 + size).min(data.len());
        assembler.push_pes_payload(pts_ms, &data[at + 6..end]);
        at = end;
    }
    assembler.finish()
}

/// The frames of a set of presentation graphics.
fn presentation_graphics_frames(
    sets: &[crate::pgs_subtitles::PgsDisplaySet],
) -> Vec<Frame> {
    crate::pgs_subtitles::pgs_display_sets_to_ink(sets)
        .into_iter()
        .map(|cue| Frame {
            start_ms: cue.pts_ms,
            end_ms: cue.pts_ms + cue.duration_ms,
            forced: false,
            width: cue.width,
            height: cue.height,
            ink: cue.coverage,
            codes: cue.indices,
            packet: Vec::new(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_file_is_reported() {
        let error = read(Path::new("/nonexistent/subtitles.sup")).unwrap_err();
        assert!(error.contains("Cannot read"));
    }

    #[test]
    fn a_presentation_sequence_file_without_graphics_is_reported() {
        let dir = std::env::temp_dir().join("subtitle-image-recognition-sources");
        std::fs::create_dir_all(&dir).expect("the scratch folder is created");
        let path = dir.join("empty.sup");
        std::fs::write(&path, b"PG not really a presentation sequence").unwrap();
        let error = read(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(error.contains("presentation graphics"));
    }
}
