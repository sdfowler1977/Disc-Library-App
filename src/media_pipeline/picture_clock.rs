//! Picture and field clock of an MPEG-2 video elementary stream.
//!
//! A DVD title stores its pictures either as progressive frames or as two
//! fields. The container cannot say which: the same 29.97 rate is reported
//! for both. The only trustworthy source is the stream itself, so this module
//! counts the picture coding extensions in the elementary stream and reports
//! how many pictures and fields were seen and where every group of pictures
//! starts.
//!
//! The measurement is the one the restoration clock is built on, so the
//! counting rules are fixed:
//!
//! * a group header (`0x00 0x00 0x01 0xB8`) marks the start of a group,
//! * a picture coding extension (`0x00 0x00 0x01 0xB5` with an extension
//!   identifier of 8) marks a picture, and
//! * every picture counts as two fields, plus one more when the extension
//!   carries the repeat-first-field flag.

use std::path::Path;

use super::ps::{EsKind, PsDemuxer};

type R<T> = Result<T, String>;

/// The measured picture and field timeline of a title.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PictureTimeline {
    /// Pictures seen in the stream.
    pub pictures: u64,
    /// Fields seen in the stream. Every picture is two fields, plus a
    /// repeated field where the picture carries the repeat-first-field flag.
    pub fields: u64,
    /// The picture and field counts at every group header, in stream order.
    pub gops: Vec<(u64, u64)>,
}

/// Counts the pictures and fields of an MPEG-2 video elementary stream.
#[derive(Default)]
pub struct EsScanner {
    tail: Vec<u8>,
    timeline: PictureTimeline,
}

/// The number of fields a picture coding extension stands for.
fn extension_fields(window: &[u8]) -> Option<u64> {
    if window[..4] != [0, 0, 1, 181] || window[4] >> 4 != 8 {
        return None;
    }
    // The repeat-first-field flag sits in the second bit of the eighth byte
    // of the extension.
    Some(2 + u64::from((window[7] >> 1) & 1))
}

fn scan_window(window: &[u8], timeline: &mut PictureTimeline) {
    if window[0] != 0 || window[1] != 0 || window[2] != 1 {
        return;
    }
    match window[3] {
        0xB8 => timeline.gops.push((timeline.pictures, timeline.fields)),
        _ => {
            if let Some(fields) = extension_fields(window) {
                timeline.pictures += 1;
                timeline.fields += fields;
            }
        }
    }
}

impl EsScanner {
    /// Count what the next block of the stream holds.
    pub fn push(&mut self, data: &[u8]) {
        let mut buffer = std::mem::take(&mut self.tail);
        buffer.extend_from_slice(data);
        // Every window of eight bytes is counted once. The last seven bytes
        // are carried into the next block, because a window may straddle the
        // two.
        for window in buffer.windows(8) {
            scan_window(window, &mut self.timeline);
        }
        let keep = buffer.len().saturating_sub(7);
        self.tail = buffer[keep..].to_vec();
    }

    /// Pictures counted so far.
    pub fn pictures(&self) -> u64 {
        self.timeline.pictures
    }

    /// Fields counted so far.
    pub fn fields(&self) -> u64 {
        self.timeline.fields
    }

    /// Finish the measurement and report the timeline.
    pub fn finish(mut self) -> PictureTimeline {
        let tail = std::mem::take(&mut self.tail);
        for window in tail.windows(8) {
            scan_window(window, &mut self.timeline);
        }
        self.timeline
    }
}

/// Measure the picture and field timeline of a bare MPEG-2 elementary stream.
pub fn scan_elementary(stream: &[u8]) -> PictureTimeline {
    let mut scanner = EsScanner::default();
    scanner.push(stream);
    scanner.finish()
}

/// Measure the picture and field timeline of a program stream.
///
/// The video elementary stream is pulled out of the program stream and
/// measured, so no separate tool is needed to learn what the title holds.
pub fn scan_program_stream(source: &Path) -> R<PictureTimeline> {
    let mut demuxer = PsDemuxer::open(source)?;
    let mut scanner = EsScanner::default();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind == EsKind::Video {
            scanner.push(&chunk.data);
        }
    }
    Ok(scanner.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture coding extension with the repeat-first-field flag set or
    /// clear.
    fn extension(repeat: bool) -> Vec<u8> {
        let mut bytes = vec![0, 0, 1, 0xB5, 0x8F, 0xFF, 0x00, 0x00];
        if repeat {
            bytes[7] |= 0x02;
        }
        bytes
    }

    #[test]
    fn the_scanner_counts_pictures_fields_and_groups_across_block_boundaries() {
        let mut stream = Vec::new();
        stream.extend_from_slice(&[0, 0, 1, 0xB3, 0, 0, 0, 0]);
        stream.extend_from_slice(&[0, 0, 1, 0xB8, 0, 0, 0, 0]);
        stream.extend(extension(true));
        stream.extend(extension(false));
        stream.extend_from_slice(&[0, 0, 1, 0xB8, 0, 0, 0, 0]);
        stream.extend(extension(false));
        for split in 1..stream.len() {
            let mut scanner = EsScanner::default();
            scanner.push(&stream[..split]);
            scanner.push(&stream[split..]);
            let timeline = scanner.finish();
            assert_eq!(timeline.pictures, 3, "split {split}");
            assert_eq!(timeline.fields, 7, "split {split}");
            assert_eq!(timeline.gops, vec![(0, 0), (2, 5)], "split {split}");
        }
    }

    #[test]
    fn a_program_stream_is_measured_without_an_external_tool() {
        let dir = crate::media_pipeline::scratch_dir("disc-picture-clock", "test");
        let path = dir.join("feature.mpg");
        let mut stream = Vec::new();
        // One pack header followed by a video packet that holds two
        // pictures and a group header.
        let mut payload = vec![0, 0, 1, 0xB3, 0, 0, 0, 0];
        payload.extend_from_slice(&[0, 0, 1, 0xB8, 0, 0, 0, 0]);
        payload.extend(extension(true));
        payload.extend(extension(false));
        let body_len = payload.len() + 3;
        stream.extend_from_slice(&[0, 0, 1, 0xE0]);
        stream.extend_from_slice(&(body_len as u16).to_be_bytes());
        stream.extend_from_slice(&[0x80, 0x80, 0x00]);
        stream.extend_from_slice(&payload);
        std::fs::write(&path, stream).expect("write");

        let timeline = scan_program_stream(&path).expect("scan");
        assert_eq!(timeline.pictures, 2);
        assert_eq!(timeline.fields, 5);
        assert_eq!(timeline.gops, vec![(0, 0)]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
