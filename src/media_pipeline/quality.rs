//! Measurement of the picture quality the encoder delivers.
//!
//! The gate that keeps an encoder honest is a measurement, not a feeling.
//! Every frame of a test sequence is compared with the picture that went in,
//! and the measurement is reduced to the numbers a pass or a fail is decided
//! on: the worst one percent of the frames by peak signal to noise ratio and
//! by structural similarity, the energy that sits on a block boundary, and
//! the share of the fine texture that survived.
//!
//! The scenes are synthetic on purpose. A busy scene is full of moving fine
//! detail, so an encoder that blurs or smears is caught. A dark scene is full
//! of faint detail and noise, so an encoder that crushes the shadows or that
//! turns the grain into blocking is caught.

use std::fs::File;
use std::path::Path;

use super::compute::ComputeTopology;
use super::h264::{compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use super::mp4::Mp4Writer;
use super::types::{MediaTags, MemoryPolicy};

/// The measurement of one frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameQuality {
    /// The peak signal to noise ratio of the luma, in decibels.
    pub psnr_db: f64,
    /// The structural similarity of the luma, between 0 and 1.
    pub ssim: f64,
}

/// The measurement of a whole sequence.
#[derive(Debug, Clone)]
pub struct QualityReport {
    /// The measurement of every frame, in display order.
    pub frames: Vec<FrameQuality>,
    /// The mean peak signal to noise ratio of the luma, in decibels.
    pub mean_psnr_db: f64,
    /// The lowest peak signal to noise ratio of any frame.
    pub worst_psnr_db: f64,
    /// The worst one percent of the frames by peak signal to noise ratio.
    pub psnr_p01_db: f64,
    /// The mean structural similarity of the luma.
    pub mean_ssim: f64,
    /// The lowest structural similarity of any frame.
    pub worst_ssim: f64,
    /// The worst one percent of the frames by structural similarity.
    pub ssim_p01: f64,
    /// The block boundary energy of the result relative to the source.
    ///
    /// A picture may hold real edges on a block boundary, so the growth is
    /// measured against the picture that went in rather than against a fixed
    /// number. Above one means the encoder put blocks where the source had
    /// none.
    pub blocking_growth: f64,
    /// The share of the fine texture of the source that survived.
    pub grain_retention: f64,
}

/// The thresholds a sequence has to clear.
#[derive(Debug, Clone, Copy)]
pub struct QualityGate {
    /// The worst one percent of the frames must reach this ratio.
    pub min_psnr_p01_db: f64,
    /// The worst one percent of the frames must reach this similarity.
    pub min_ssim_p01: f64,
    /// The block boundary energy must not grow beyond this share.
    pub max_blocking_growth: f64,
    /// The fine texture must keep at least this share.
    pub min_grain_retention: f64,
    /// The fine texture must not grow beyond this share.
    pub max_grain_retention: f64,
}

impl QualityGate {
    /// Check a measurement against the gate and name the first failure.
    pub fn check(&self, report: &QualityReport, scene: &str) -> Result<(), String> {
        if report.psnr_p01_db < self.min_psnr_p01_db {
            return Err(format!(
                "{scene}: the worst one percent of the frames reached {:.2} dB, below the {:.2} dB floor",
                report.psnr_p01_db, self.min_psnr_p01_db
            ));
        }
        if report.ssim_p01 < self.min_ssim_p01 {
            return Err(format!(
                "{scene}: the worst one percent of the frames reached {:.4} similarity, below the {:.4} floor",
                report.ssim_p01, self.min_ssim_p01
            ));
        }
        if report.blocking_growth > self.max_blocking_growth {
            return Err(format!(
                "{scene}: the block boundary energy grew to {:.3} of the source, above the {:.3} ceiling",
                report.blocking_growth, self.max_blocking_growth
            ));
        }
        if report.grain_retention < self.min_grain_retention {
            return Err(format!(
                "{scene}: the fine texture kept {:.3} of its share, below the {:.3} floor",
                report.grain_retention, self.min_grain_retention
            ));
        }
        if report.grain_retention > self.max_grain_retention {
            return Err(format!(
                "{scene}: the fine texture kept {:.3} of its share, above the {:.3} ceiling",
                report.grain_retention, self.max_grain_retention
            ));
        }
        Ok(())
    }
}

/// The lowest value that a given share of the measurements falls under.
///
/// The share is a percentage, so one percent is the worst frame of a short
/// sequence. The value is found between the two measurements that bracket it,
/// so a sequence of any length gives a number that moves with the sequence
/// rather than jumping to the last frame.
pub fn percentile(values: &[f64], percent: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (percent / 100.0) * (sorted.len() - 1) as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    if low == high {
        return sorted[low];
    }
    let weight = rank - low as f64;
    sorted[low] * (1.0 - weight) + sorted[high] * weight
}

/// The structural similarity of two luma planes.
///
/// The windows are eight by eight with a step of four, the constants are the
/// ones of Wang and his co-authors, and the result is the mean over every
/// window.
pub fn ssim(reference: &[u8], test: &[u8], width: usize, height: usize) -> f64 {
    const C1: f64 = (0.01f64 * 255.0) * (0.01f64 * 255.0);
    const C2: f64 = (0.03f64 * 255.0) * (0.03f64 * 255.0);
    if reference.len() != test.len() || width < 8 || height < 8 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut count = 0usize;
    let mut by = 0usize;
    while by + 8 <= height {
        let mut bx = 0usize;
        while bx + 8 <= width {
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut sum_xx = 0.0;
            let mut sum_yy = 0.0;
            let mut sum_xy = 0.0;
            for y in by..by + 8 {
                for x in bx..bx + 8 {
                    let a = f64::from(reference[y * width + x]);
                    let b = f64::from(test[y * width + x]);
                    sum_x += a;
                    sum_y += b;
                    sum_xx += a * a;
                    sum_yy += b * b;
                    sum_xy += a * b;
                }
            }
            let n = 64.0;
            let mu_x = sum_x / n;
            let mu_y = sum_y / n;
            let var_x = (sum_xx / n) - mu_x * mu_x;
            let var_y = (sum_yy / n) - mu_y * mu_y;
            let cov = (sum_xy / n) - mu_x * mu_y;
            let numerator = (2.0 * mu_x * mu_y + C1) * (2.0 * cov + C2);
            let denominator = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            total += numerator / denominator;
            count += 1;
            bx += 4;
        }
        by += 4;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// The energy that sits on a macroblock boundary.
///
/// The luma is measured across every column and every row. The mean step at
/// a boundary of sixteen pixels is compared with the mean step everywhere
/// else. A ratio of one means the boundaries are no worse than the picture,
/// and a ratio well above one means the blocks are showing.
pub fn blocking_index(luma: &[u8], width: usize, height: usize) -> f64 {
    if width < 17 || height < 17 || luma.len() < width * height {
        return 0.0;
    }
    let mut boundary = 0.0;
    let mut boundary_count = 0.0;
    let mut interior = 0.0;
    let mut interior_count = 0.0;
    for y in 0..height {
        for x in 1..width {
            let step = f64::from(luma[y * width + x].abs_diff(luma[y * width + x - 1]));
            if x % 16 == 0 {
                boundary += step;
                boundary_count += 1.0;
            } else {
                interior += step;
                interior_count += 1.0;
            }
        }
    }
    for y in 1..height {
        for x in 0..width {
            let step = f64::from(luma[y * width + x].abs_diff(luma[(y - 1) * width + x]));
            if y % 16 == 0 {
                boundary += step;
                boundary_count += 1.0;
            } else {
                interior += step;
                interior_count += 1.0;
            }
        }
    }
    if boundary_count == 0.0 || interior_count == 0.0 {
        return 0.0;
    }
    let boundary_mean = boundary / boundary_count;
    let interior_mean = interior / interior_count;
    if interior_mean <= 0.0 {
        // A picture whose interior holds no energy at all but whose blocks
        // hold a step is blocked by definition.
        return boundary_mean;
    }
    boundary_mean / interior_mean
}

/// The share of the fine texture of a picture that survived.
///
/// The fine texture is the energy of the second difference of the luma, which
/// rises sharply with detail the eye reads as texture. The energy of the
/// source is compared with the energy of the result.
pub fn grain_retention(reference: &[u8], test: &[u8], width: usize, height: usize) -> f64 {
    if width < 3 || height < 1 || reference.len() < width * height || test.len() < width * height {
        return 0.0;
    }
    let energy = |plane: &[u8]| -> f64 {
        let mut sum = 0.0;
        let mut count = 0.0;
        for y in 0..height {
            for x in 1..width - 1 {
                let left = f64::from(plane[y * width + x - 1]);
                let centre = f64::from(plane[y * width + x]);
                let right = f64::from(plane[y * width + x + 1]);
                let second = left - 2.0 * centre + right;
                sum += second * second;
                count += 1.0;
            }
        }
        if count == 0.0 {
            0.0
        } else {
            sum / count
        }
    };
    let source = energy(reference);
    if source <= 0.0 {
        return 1.0;
    }
    energy(test) / source
}

/// Measure a whole sequence against the pictures that went in.
///
/// The two lists must be in the same order: the first picture is compared
/// with the first result.
pub fn measure_sequence(
    reference: &[Vec<u8>],
    result: &[Vec<u8>],
    width: usize,
    height: usize,
) -> QualityReport {
    let count = reference.len().min(result.len());
    let mut frames = Vec::with_capacity(count);
    let mut psnr_values = Vec::with_capacity(count);
    let mut ssim_values = Vec::with_capacity(count);
    let mut growth = 0.0;
    let mut retention = 0.0;
    for index in 0..count {
        let psnr = compute_psnr_db(&reference[index], &result[index]);
        let similarity = ssim(&reference[index], &result[index], width, height);
        frames.push(FrameQuality {
            psnr_db: psnr,
            ssim: similarity,
        });
        psnr_values.push(psnr);
        ssim_values.push(similarity);
        let source_blocks = blocking_index(&reference[index], width, height);
        let result_blocks = blocking_index(&result[index], width, height);
        growth += if source_blocks > 0.0 {
            result_blocks / source_blocks
        } else {
            1.0
        };
        retention += grain_retention(&reference[index], &result[index], width, height);
    }
    let divisor = count.max(1) as f64;
    QualityReport {
        worst_psnr_db: psnr_values.iter().copied().fold(f64::INFINITY, f64::min),
        worst_ssim: ssim_values.iter().copied().fold(f64::INFINITY, f64::min),
        mean_psnr_db: psnr_values.iter().sum::<f64>() / divisor,
        mean_ssim: ssim_values.iter().sum::<f64>() / divisor,
        psnr_p01_db: percentile(&psnr_values, 1.0),
        ssim_p01: percentile(&ssim_values, 1.0),
        blocking_growth: growth / divisor,
        grain_retention: retention / divisor,
        frames,
    }
}

/// One synthetic picture, in the shape the encoder takes.
#[derive(Debug, Clone)]
pub struct SceneFrame {
    /// The luma plane.
    pub y: Vec<u8>,
    /// The blue difference chroma plane.
    pub u: Vec<u8>,
    /// The red difference chroma plane.
    pub v: Vec<u8>,
}

/// A busy scene: fine moving detail over a moving background.
///
/// The detail is a field of small shapes that change from frame to frame, so
/// an encoder that blurs, smears or drops the fine texture loses measurably.
pub fn busy_scene(width: usize, height: usize, frame: usize) -> SceneFrame {
    let mut y = vec![0u8; width * height];
    let mut u = vec![128u8; (width / 2) * (height / 2)];
    let mut v = vec![128u8; (width / 2) * (height / 2)];
    let shift = frame * 3;
    for py in 0..height {
        for px in 0..width {
            // A moving diagonal ramp gives the motion search real work.
            let base = 40 + ((px + shift) * 120 / width.max(1)) + ((py + shift / 2) * 60 / height.max(1));
            // A field of small shapes that move with the frame.
            let cell_x = (px + shift) / 5;
            let cell_y = (py + shift / 2) / 5;
            let shape = ((cell_x * 7 + cell_y * 13 + frame * 5) & 15) as i32;
            let edge = if shape < 4 {
                90
            } else if shape < 8 {
                -60
            } else if shape < 12 {
                35
            } else {
                -20
            };
            y[py * width + px] = (base as i32 + edge).clamp(0, 255) as u8;
        }
    }
    for py in 0..(height / 2) {
        for px in 0..(width / 2) {
            u[py * (width / 2) + px] = (110 + ((px + shift) % 70)) as u8;
            v[py * (width / 2) + px] = (140 - ((py + shift / 2) % 60)) as u8;
        }
    }
    SceneFrame { y, u, v }
}

/// A dark scene: faint detail and sensor noise on a near black picture.
///
/// The picture sits low enough that a quantiser that works on the bright
/// range can crush it, and the noise is fine enough that an encoder that
/// spends its bits on it turns the shadows into blocking.
pub fn dark_scene(width: usize, height: usize, frame: usize) -> SceneFrame {
    let mut y = vec![0u8; width * height];
    let mut u = vec![128u8; (width / 2) * (height / 2)];
    let mut v = vec![128u8; (width / 2) * (height / 2)];
    let shift = frame * 2;
    for py in 0..height {
        for px in 0..width {
            // A faint moving shape, kept just above the black point.
            let ramp = ((px + shift) * 12 / width.max(1)) as i32;
            let body = if ((px + shift) / 12) % 3 == 0 && ((py + shift / 2) / 12) % 2 == 0 {
                14
            } else {
                0
            };
            // A fixed noise pattern, so the grain is the same in every frame.
            let noise = (((px * 31 + py * 17) & 15) as i32) - 8;
            y[py * width + px] = (12 + ramp + body + noise).clamp(0, 255) as u8;
        }
    }
    SceneFrame { y, u, v }
}

/// What a run of the pipeline produced.
#[derive(Debug, Clone)]
pub struct SceneRun {
    /// The pictures that went into the encoder.
    pub source: Vec<Vec<u8>>,
    /// The pictures that came out of the file, in display order.
    pub decoded: Vec<Vec<u8>>,
    /// The measurement of the run.
    pub report: QualityReport,
}

/// Encode a scene into an MP4 file, read the file back and measure it.
///
/// The whole path is walked, not just the encoder: the pictures go in, the
/// file is written, the file is read back and its pictures are decoded and
/// measured. A file that cannot be played is therefore a failure of the
/// measurement and not a surprise later.
pub fn encode_scene_to_mp4(
    scene: &dyn Fn(usize, usize, usize) -> SceneFrame,
    frame_count: usize,
    width: usize,
    height: usize,
    config: H264EncoderConfig,
    target: &Path,
) -> Result<SceneRun, String> {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let fps = config.fps.max(1);
    let mut encoder = RealH264Encoder::with_config(config);
    let mut writer = Mp4Writer::create(
        target,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_video_config(encoder.avcc_record());
    let mut source = Vec::with_capacity(frame_count);
    for index in 0..frame_count {
        let frame = scene(width, height, index);
        source.push(frame.y.clone());
        let pts = (index as u64 * 1_000_000) / u64::from(fps);
        for (compressed, _) in encoder.encode_picture(
            &topology,
            &frame.y,
            &frame.u,
            &frame.v,
            pts,
            index == 0,
        ) {
            writer.write_video_sample_at(
                &compressed.avcc_sample,
                compressed.keyframe,
                compressed.composition_offset_frames,
            )?;
        }
    }
    for (compressed, _) in encoder.flush_pictures(&topology) {
        writer.write_video_sample_at(
            &compressed.avcc_sample,
            compressed.keyframe,
            compressed.composition_offset_frames,
        )?;
    }
    writer.finish()?;

    let tracks = super::mp4::read_tracks(target)?;
    let track = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The finished file holds no picture track")?;
    let mut file = File::open(target).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut decoder = BaselineH264Decoder::from_avcc(&encoder.avcc_record())?;
    let count = track.sizes.len();
    let mut in_decode_order = Vec::with_capacity(count);
    for index in 0..count {
        let sample = super::mp4::read_sample(&mut file, track, index)?;
        let picture = decoder.decode_avcc_sample(&sample)?;
        in_decode_order.push(picture.y);
    }
    // A file that shows its pictures in another order says when each one is
    // shown, so the pictures are put back into the order they are seen in.
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|index| {
        *index as i64 * track.sample_delta as i64
            + track.composition_offsets.get(*index).copied().unwrap_or(0) as i64
    });
    let decoded: Vec<Vec<u8>> = order
        .iter()
        .map(|index| in_decode_order[*index].clone())
        .collect();
    let report = measure_sequence(&source, &decoded, width, height);
    Ok(SceneRun {
        source,
        decoded,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_against_itself_is_perfect() {
        let frame = busy_scene(64, 48, 3);
        let report = measure_sequence(&[frame.y.clone()], &[frame.y.clone()], 64, 48);
        assert!(report.psnr_p01_db > 90.0, "{}", report.psnr_p01_db);
        assert!(report.ssim_p01 > 0.999, "{}", report.ssim_p01);
        assert!((report.blocking_growth - 1.0).abs() < 1e-9);
        assert!((report.grain_retention - 1.0).abs() < 0.001);
    }

    #[test]
    fn a_blurred_picture_measures_worse_than_the_original() {
        let frame = busy_scene(64, 48, 3);
        let mut blurred = frame.y.clone();
        for py in 0..48usize {
            for px in 0..64usize {
                let left = blurred[py * 64 + px.saturating_sub(1)];
                let right = blurred[py * 64 + (px + 1).min(63)];
                let here = blurred[py * 64 + px];
                blurred[py * 64 + px] = ((u16::from(left) + u16::from(here) + u16::from(right)) / 3) as u8;
            }
        }
        let sharp = measure_sequence(&[frame.y.clone()], &[frame.y.clone()], 64, 48);
        let soft = measure_sequence(&[frame.y.clone()], &[blurred], 64, 48);
        assert!(soft.psnr_p01_db < sharp.psnr_p01_db);
        assert!(soft.ssim_p01 < sharp.ssim_p01);
        assert!(soft.grain_retention < sharp.grain_retention);
    }

    #[test]
    fn the_percentile_finds_the_worst_frame() {
        let values = [30.0, 31.0, 32.0, 33.0, 40.0];
        assert!((percentile(&values, 1.0) - 30.04).abs() < 1e-9);
        assert!((percentile(&values, 100.0) - 40.0).abs() < 1e-9);
        assert!((percentile(&[], 1.0)).abs() < 1e-9);
    }

    #[test]
    fn a_step_on_a_block_boundary_is_seen_as_blocking() {
        let mut luma = vec![100u8; 64 * 64];
        for row in 0..64 {
            for col in 32..64 {
                luma[row * 64 + col] = 160;
            }
        }
        assert!(blocking_index(&luma, 64, 64) > 2.0);
        let flat = vec![100u8; 64 * 64];
        assert!(blocking_index(&flat, 64, 64) < 0.01);
    }


    /// The gate the busy scene has to clear.
    ///
    /// The busy scene is full of fine moving detail, so the floor on the
    /// worst one percent of the frames is high and the floor on the share of
    /// the fine texture that survives is high too.
    fn busy_gate() -> QualityGate {
        QualityGate {
            min_psnr_p01_db: 31.0,
            min_ssim_p01: 0.98,
            max_blocking_growth: 1.25,
            min_grain_retention: 0.60,
            max_grain_retention: 1.20,
        }
    }

    /// The gate the dark scene has to clear.
    ///
    /// The noise of the dark scene sits under the quantiser, so removing it is
    /// the right answer and the floor on the surviving texture is low. What
    /// the gate does hold is that the noise is not amplified and that the
    /// shadows do not turn into blocks.
    fn dark_gate() -> QualityGate {
        QualityGate {
            min_psnr_p01_db: 34.0,
            min_ssim_p01: 0.85,
            max_blocking_growth: 1.10,
            min_grain_retention: 0.05,
            max_grain_retention: 1.20,
        }
    }

    #[test]
    fn the_busy_scene_clears_the_quality_gate() {
        let dir = std::env::temp_dir().join(format!("disc-quality-busy-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let target = dir.join("busy.mp4");
        let config = H264EncoderConfig::new(160, 128, 25, 600);
        let run = encode_scene_to_mp4(&busy_scene, 12, 160, 128, config, &target).expect("run");
        assert_eq!(run.decoded.len(), 12);
        eprintln!(
            "BUSY mean_psnr={:.2} p01_psnr={:.2} mean_ssim={:.4} p01_ssim={:.4} blocking_growth={:.3} grain={:.3}",
            run.report.mean_psnr_db,
            run.report.psnr_p01_db,
            run.report.mean_ssim,
            run.report.ssim_p01,
            run.report.blocking_growth,
            run.report.grain_retention
        );
        busy_gate().check(&run.report, "busy").expect("busy gate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_dark_scene_clears_the_quality_gate() {
        let dir = std::env::temp_dir().join(format!("disc-quality-dark-gate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let target = dir.join("dark.mp4");
        let config = H264EncoderConfig::new(160, 128, 25, 600);
        let run = encode_scene_to_mp4(&dark_scene, 12, 160, 128, config, &target).expect("run");
        assert_eq!(run.decoded.len(), 12);
        eprintln!(
            "DARK mean_psnr={:.2} p01_psnr={:.2} mean_ssim={:.4} p01_ssim={:.4} blocking_growth={:.3} grain={:.3}",
            run.report.mean_psnr_db,
            run.report.psnr_p01_db,
            run.report.mean_ssim,
            run.report.ssim_p01,
            run.report.blocking_growth,
            run.report.grain_retention
        );
        dark_gate().check(&run.report, "dark").expect("dark gate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_with_pictures_that_wait_clears_the_quality_gate() {
        let dir = std::env::temp_dir().join(format!("disc-quality-busy-waiting-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        let target = dir.join("busy-waiting.mp4");
        let mut config = H264EncoderConfig::new(160, 128, 25, 600);
        config.b_frames = 1;
        let run = encode_scene_to_mp4(&busy_scene, 12, 160, 128, config, &target).expect("run");
        assert_eq!(run.decoded.len(), 12);
        eprintln!(
            "BUSY-WAITING mean_psnr={:.2} p01_psnr={:.2} mean_ssim={:.4} p01_ssim={:.4} blocking_growth={:.3} grain={:.3}",
            run.report.mean_psnr_db,
            run.report.psnr_p01_db,
            run.report.mean_ssim,
            run.report.ssim_p01,
            run.report.blocking_growth,
            run.report.grain_retention
        );
        busy_gate().check(&run.report, "busy with pictures that wait").expect("busy gate");

        // The file says when each picture is shown, so the pictures come back
        // in the order they were meant to be seen.
        let bytes = std::fs::read(&target).expect("read");
        assert!(
            bytes.windows(4).any(|w| w == b"ctts"),
            "a file with pictures that wait must say when they are shown"
        );
        let tracks = crate::media_pipeline::mp4::read_tracks(&target).expect("tracks");
        let video = tracks.iter().find(|t| t.is_video()).expect("a video track");
        assert_eq!(video.composition_offsets.len(), 12);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
