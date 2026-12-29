//! Reading the image subtitles a disc or a release carries.
//!
//! Six kinds of source are read: a presentation-sequence file, a raw VobSub
//! stream with its index, an MPEG program stream that carries DVD
//! subpictures, a transport stream that carries disc presentation graphics,
//! and a movie file that holds a subtitle track of its own. Each one gives
//! the frames the recognizer reads, with the times the frames are shown for.

use std::path::Path;

use crate::media_pipeline::mkv;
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
    /// A Matroska container carrying presentation graphics or VobSub tracks.
    Matroska,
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
            SourceKind::Matroska => "matroska-subtitle-track",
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
    read_with_track_language(path, "")
}

/// Read the image subtitles a file holds, preferring a subtitle track whose
/// language matches `track_language` when non-empty.
pub fn read_with_track_language(path: &Path, track_language: &str) -> Result<Source, String> {
    let name = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match name.as_str() {
        "sup" => read_sup(path),
        "sub" => read_sub(path),
        "idx" => read_idx(path),
        "ts" | "m2ts" => read_transport(path),
        "mkv" | "mks" | "mka" => read_mkv(path, track_language),
        "mp4" | "m4v" | "mov" => read_movie(path, track_language),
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

/// Compare a track's 3-letter ISO-639-2 language tag against a requested filter.
fn track_language_matches(track_lang: &[u8; 3], wanted: &str) -> bool {
    let wanted = wanted.trim().to_ascii_lowercase();
    if wanted.is_empty() {
        return true;
    }
    let tag = std::str::from_utf8(track_lang)
        .unwrap_or("")
        .trim_matches(char::from(0))
        .trim()
        .to_ascii_lowercase();
    tag == wanted
}

/// Read a Matroska container carrying Blu-ray PGS (`S_HDMV/PGS`) or VobSub
/// (`S_VOBSUB`) image subtitle tracks.
fn read_mkv(path: &Path, track_language: &str) -> Result<Source, String> {
    let meta = mkv::read_mkv_metadata(path)
        .map_err(|error| format!("Cannot read the tracks of {}: {error}", path.display()))?;
    let image_tracks: Vec<&mkv::MkvDemuxTrack> = meta
        .tracks
        .iter()
        .filter(|track| {
            track.track_type == 17
                && (track.codec_id == "S_HDMV/PGS" || track.codec_id == "S_VOBSUB")
        })
        .collect();
    if image_tracks.is_empty() {
        return Err(format!("{} holds no image subtitle track", path.display()));
    }
    let chosen = image_tracks
        .iter()
        .copied()
        .find(|track| track_language_matches(&track.language, track_language))
        .ok_or_else(|| {
            format!(
                "{} holds no image subtitle track for language {}",
                path.display(),
                track_language.trim()
            )
        })?;
    let target_track_number = chosen.track_number;
    let is_pgs = chosen.codec_id == "S_HDMV/PGS";

    let mut assembler = PgsAssembler::default();
    let mut frames = Vec::new();
    mkv::stream_mkv_blocks(path, |_meta, blk| {
        if blk.track_number != target_track_number {
            return Ok(true);
        }
        for frame in &blk.frames {
            if is_pgs {
                if frame.starts_with(b"PG") && frame.len() >= 10 {
                    for set in presentation_graphics_sets(frame) {
                        assembler.push_pes_payload(set.pts_ms, &set.raw_segments);
                    }
                } else {
                    assembler.push_pes_payload(blk.pts_ms, frame);
                }
            } else {
                if frame.len() < 10 {
                    continue;
                }
                let pictures = dvd_spu_parse(frame)
                    .map_err(|error| format!("Cannot read a subpicture: {error}"))?;
                let dur_ms = blk.duration_ms.unwrap_or(2_000).max(1);
                for picture in pictures {
                    let mut out = frame_from_picture(&picture, Some(frame.to_vec()));
                    let rel_start = picture.start_ms;
                    let rel_end = picture.end_ms;
                    out.start_ms = blk.pts_ms.saturating_add(rel_start);
                    out.end_ms = if rel_end > rel_start {
                        blk.pts_ms.saturating_add(rel_end)
                    } else {
                        out.start_ms.saturating_add(dur_ms)
                    };
                    frames.push(out);
                }
            }
        }
        Ok(true)
    })
    .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;

    if is_pgs {
        let sets = assembler.finish();
        frames = presentation_graphics_frames(&sets);
    }
    Ok(Source {
        kind: SourceKind::Matroska,
        frames,
    })
}

/// Read a movie file that carries a subtitle track of its own.
fn read_movie(path: &Path, track_language: &str) -> Result<Source, String> {
    let tracks = mp4::read_tracks(path)
        .map_err(|error| format!("Cannot read the tracks of {}: {error}", path.display()))?;
    let image_tracks: Vec<&mp4::Mp4Track> = tracks
        .iter()
        .filter(|track| &track.handler == b"subp" || track.codec == "mp4s")
        .collect();
    let candidate_tracks: Vec<&mp4::Mp4Track> = if !image_tracks.is_empty() {
        image_tracks
    } else {
        tracks.iter().filter(|track| track.is_subtitle()).collect()
    };
    if candidate_tracks.is_empty() {
        return Err(format!("{} holds no subtitle track", path.display()));
    }
    let subtitle = candidate_tracks
        .into_iter()
        .find(|track| track_language_matches(&track.language, track_language))
        .ok_or_else(|| {
            format!(
                "{} holds no subtitle track for language {}",
                path.display(),
                track_language.trim()
            )
        })?;
    let timeline = subtitle
        .presentation_timeline()
        .map_err(|error| format!("Cannot read subtitle timing in {}: {error}", path.display()))?;
    let timescale = u64::from(subtitle.timescale.max(1));
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let mut frames = Vec::new();
    for entry in &timeline.samples {
        let sample = mp4::read_sample(&mut file, subtitle, entry.decode_index)
            .map_err(|error| format!("Cannot read a subtitle sample: {error}"))?;
        if sample.len() < 10 {
            // Skip empty gap/clear samples emitted between timed subpictures.
            continue;
        }
        let sample_pts_ms = entry.pts.saturating_mul(1_000) / timescale;
        let sample_dur_ms = entry.duration.saturating_mul(1_000) / timescale;
        let pictures = dvd_spu_parse(&sample)
            .map_err(|error| format!("Cannot read a subpicture: {error}"))?;
        for picture in pictures {
            let mut frame = frame_from_picture(&picture, Some(sample.clone()));
            let rel_start = picture.start_ms;
            let rel_end = picture.end_ms;
            frame.start_ms = sample_pts_ms.saturating_add(rel_start);
            frame.end_ms = if rel_end > rel_start {
                sample_pts_ms.saturating_add(rel_end)
            } else {
                frame.start_ms.saturating_add(sample_dur_ms.max(1))
            };
            frames.push(frame);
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
/// Supports both the standard 13-byte Blu-ray `.sup` segment header
/// (`"PG"` + 4-byte PTS + 4-byte DTS + 1-byte type + 2-byte length) and the
/// compact 9-byte header without DTS.
fn presentation_graphics_sets(data: &[u8]) -> Vec<crate::pgs_subtitles::PgsDisplaySet> {
    use crate::pgs_subtitles::{
        PGS_SEG_END, PGS_SEG_ODS, PGS_SEG_PCS, PGS_SEG_PDS, PGS_SEG_WDS,
    };
    let is_seg = |b: u8| {
        matches!(
            b,
            PGS_SEG_PDS | PGS_SEG_ODS | PGS_SEG_PCS | PGS_SEG_WDS | PGS_SEG_END
        )
    };
    let mut assembler = PgsAssembler::default();
    let mut at = 0usize;
    while at + 9 <= data.len() {
        if &data[at..at + 2] != b"PG" {
            at += 1;
            continue;
        }
        let ticks = u32::from_be_bytes([data[at + 2], data[at + 3], data[at + 4], data[at + 5]]);
        let pts_ms = u64::from(ticks) * 1_000 / 90;
        // Prefer standard 13-byte Blu-ray .sup header (PG + PTS + DTS + type + len).
        if at + 13 <= data.len() && is_seg(data[at + 10]) {
            let size = u16::from_be_bytes([data[at + 11], data[at + 12]]) as usize;
            let end = at + 13 + size;
            if end <= data.len()
                && (end == data.len() || (end + 2 <= data.len() && &data[end..end + 2] == b"PG"))
            {
                assembler.push_pes_payload(pts_ms, &data[at + 10..end]);
                at = end;
                continue;
            }
        }
        if is_seg(data[at + 6]) {
            let size = u16::from_be_bytes([data[at + 7], data[at + 8]]) as usize;
            let end = (at + 9 + size).min(data.len());
            assembler.push_pes_payload(pts_ms, &data[at + 6..end]);
            at = end;
            continue;
        }
        at += 2;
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
            forced: cue.forced,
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
