//! Owned measurements of decoded pictures.
//!
//! These are the readings the program used to ask an external program for.
//! The picture statistics are taken from the decoded planes, the small gray
//! pictures are made by averaging the area each one covers, and the pictures
//! of a finished file are decoded again with the owned H.264 decoder.

use std::path::Path;

use super::h264::BaselineH264Decoder;
use super::mp4;

type R<T> = Result<T, String>;

/// The readings taken from one picture.
#[derive(Debug, Clone, Copy, Default)]
pub struct SignalStats {
    /// The level below which one tenth of the luma samples fall.
    pub y_low: f64,
    /// The level below which nine tenths of the luma samples fall.
    pub y_high: f64,
    /// The mean luma level.
    pub y_avg: f64,
    /// The mean blue difference level.
    pub u_avg: f64,
    /// The mean red difference level.
    pub v_avg: f64,
    /// The mean colour saturation.
    pub sat_avg: f64,
    /// The mean change of luma from the picture before.
    pub y_dif: f64,
}

/// Take the readings of one picture.
///
/// The picture before is given so the change from it can be measured. When
/// there is no picture before, the change is zero.
pub fn signal_stats(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    previous_y: Option<&[u8]>,
) -> SignalStats {
    if y.is_empty() {
        return SignalStats::default();
    }
    let mut histogram = [0u32; 256];
    let mut total: u64 = 0;
    for &sample in y {
        histogram[usize::from(sample)] += 1;
        total += u64::from(sample);
    }
    let count = y.len() as u64;
    let mut stats = SignalStats {
        y_avg: total as f64 / count as f64,
        ..SignalStats::default()
    };
    stats.y_low = percentile(&histogram, count, 10);
    stats.y_high = percentile(&histogram, count, 90);
    if !cb.is_empty() {
        let u: u64 = cb.iter().map(|&s| u64::from(s)).sum();
        stats.u_avg = u as f64 / cb.len() as f64;
    }
    if !cr.is_empty() {
        let v: u64 = cr.iter().map(|&s| u64::from(s)).sum();
        stats.v_avg = v as f64 / cr.len() as f64;
    }
    if !cb.is_empty() && !cr.is_empty() {
        let saturation: u64 = cb
            .iter()
            .zip(cr.iter())
            .map(|(&u, &v)| u64::from(u.abs_diff(v)))
            .sum();
        stats.sat_avg = saturation as f64 / cb.len() as f64;
    }
    if let Some(previous) = previous_y {
        if previous.len() == y.len() {
            let mut difference: u64 = 0;
            for (now, before) in y.iter().zip(previous.iter()) {
                difference += u64::from(now.abs_diff(*before));
            }
            stats.y_dif = difference as f64 / y.len() as f64;
        }
    }
    stats
}

/// The level below which the given share of the samples fall.
fn percentile(histogram: &[u32; 256], count: u64, share: u32) -> f64 {
    let wanted = (count * u64::from(share)) / 100;
    let mut seen = 0u64;
    for (level, &samples) in histogram.iter().enumerate() {
        seen += u64::from(samples);
        if seen >= wanted {
            return level as f64;
        }
    }
    255.0
}

/// Make a small gray picture from a luma plane.
///
/// Each part of the source is averaged, so the result holds the brightness of
/// the area it covers.
pub fn gray_plane(y: &[u8], width: usize, height: usize, out_width: usize, out_height: usize) -> Vec<u8> {
    let mut out = vec![0u8; out_width * out_height];
    if width == 0 || height == 0 || out_width == 0 || out_height == 0 {
        return out;
    }
    for row in 0..out_height {
        let first = row * height / out_height;
        let last = ((row + 1) * height / out_height).max(first + 1).min(height);
        for column in 0..out_width {
            let first_column = column * width / out_width;
            let last_column = ((column + 1) * width / out_width)
                .max(first_column + 1)
                .min(width);
            let mut total = 0u64;
            let mut samples = 0u64;
            for line in first..last {
                for value in &y[line * width + first_column..line * width + last_column] {
                    total += u64::from(*value);
                    samples += 1;
                }
            }
            out[row * out_width + column] = if samples == 0 {
                0
            } else {
                (total / samples) as u8
            };
        }
    }
    out
}

/// The picture track of a file, and the decoder that reads it.
pub struct VideoTrack {
    /// The pictures the file holds.
    pub frames: Vec<super::h264::DecodedYuvFrame>,
    /// The width of the pictures.
    pub width: usize,
    /// The height of the pictures.
    pub height: usize,
}

/// Decode every picture of a file that holds H.264.
///
/// The file is read back and decoded with the owned decoder, so a file that
/// cannot be decoded is reported rather than counted.
pub fn decode_video(path: &Path) -> R<VideoTrack> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    if video.codec != "avc1" {
        return Err("The file does not hold H.264 video".into());
    }
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut frames = Vec::with_capacity(video.sizes.len());
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        frames.push(decoder.decode_avcc_sample(&sample)?);
    }
    Ok(VideoTrack {
        width: video.width as usize,
        height: video.height as usize,
        frames,
    })
}

/// Count the pictures a file holds by decoding it.
///
/// The number of pictures is returned. A file that cannot be decoded is
/// reported, so a file that was never finished is not counted as finished.
pub fn count_decoded_frames(path: &Path) -> R<u64> {
    Ok(decode_video(path)?.frames.len() as u64)
}

/// The small gray pictures at the end of a file.
///
/// The file is decoded and the last pictures are made small and gray, which
/// is what the ending check reads.
pub fn gray_tail(path: &Path, count: usize, width: usize, height: usize) -> R<Vec<u8>> {
    let track = decode_video(path)?;
    let mut out = Vec::new();
    let start = track.frames.len().saturating_sub(count);
    for frame in &track.frames[start..] {
        out.extend_from_slice(&gray_plane(
            &frame.y,
            frame.width,
            frame.height,
            width,
            height,
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_picture_reads_the_same_at_every_level() {
        let y = vec![128u8; 64];
        let stats = signal_stats(&y, &[128; 16], &[128; 16], None);
        assert_eq!(stats.y_avg, 128.0);
        assert_eq!(stats.y_low, 128.0);
        assert_eq!(stats.y_high, 128.0);
        assert_eq!(stats.u_avg, 128.0);
        assert_eq!(stats.v_avg, 128.0);
        assert_eq!(stats.y_dif, 0.0);
    }

    #[test]
    fn the_change_from_the_picture_before_is_measured() {
        let first = vec![10u8; 16];
        let second = vec![30u8; 16];
        let stats = signal_stats(&second, &[0; 4], &[0; 4], Some(&first));
        assert_eq!(stats.y_dif, 20.0);
    }

    #[test]
    fn a_small_gray_picture_holds_the_brightness_of_the_area_it_covers() {
        // Four quadrants: the first and the last are bright.
        let mut y = vec![0u8; 4 * 4];
        for row in 0..2 {
            for column in 0..2 {
                y[row * 4 + column] = 200;
            }
        }
        for row in 2..4 {
            for column in 2..4 {
                y[row * 4 + column] = 200;
            }
        }
        let gray = gray_plane(&y, 4, 4, 2, 2);
        assert_eq!(gray.len(), 4);
        assert_eq!(gray[0], 200);
        assert_eq!(gray[1], 0);
        assert_eq!(gray[2], 0);
        assert_eq!(gray[3], 200);
    }

    #[test]
    fn a_picture_that_is_all_black_reads_as_black() {
        let gray = gray_plane(&vec![0u8; 16], 4, 4, 2, 2);
        assert!(gray.iter().all(|&v| v == 0));
    }
}
