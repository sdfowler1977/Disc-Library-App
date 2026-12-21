//! Tape checks: the behaviour the VHS refinement lane is held to.
//!
//! The comb must drop the dot-crawl energy strictly on a simulated tape and
//! carry a clean optical-disc pattern through unchanged with no detail
//! combed away; the time-base refinement must drop the line-jitter
//! standard deviation strictly on jittered lines; the bounded field strips
//! must not change a single output byte; the chroma edges must lock onto
//! the luma detail they carry; and a crosstalk stain too sparse to see must
//! back the comb off to an unchanged copy.
//!
//! The modules under test are compiled into this harness through path
//! declarations, so every check runs against the production source.

#[allow(dead_code)]
#[path = "../src/vhs_tbc/comb.rs"]
mod comb;
#[allow(dead_code)]
#[path = "../src/vhs_tbc/line_refine.rs"]
mod line_refine;

// The VHS TBC engine and the production chain it reaches through the crate
// root: the two disc types the restoration borrows, the clip types it
// corrects, and the engine itself. The media-pipeline modules the restoration
// reaches through are declared below. Every production module is loaded
// through its path declaration, so the end-to-end checks below run the engine
// the product binary runs, on the 16-bit internal planes.
mod disc {
    // The error type and the IO conversion the restoration borrows from the
    // disc catalogue, copied from the production definition: the engine
    // reaches for these two and nothing else.
    pub type R<T> = Result<T, String>;
    pub trait Io<T> {
        fn msg(self) -> R<T>;
    }
    impl<T> Io<T> for std::io::Result<T> {
        fn msg(self) -> R<T> {
            self.map_err(|e| e.to_string())
        }
    }
}
// The media-pipeline modules the restoration reaches through once it writes a
// real video container and reads a real video file: the owned picture encoder,
// the owned audio encoder, the MP4 writer, the source probe that tells a real
// video file from a capture, and the decoder that reads the pictures back.
// Every one is loaded through its path declaration, so the checks below run
// the pipeline the product binary runs.
mod media_pipeline {
    #[path = "../../src/media_pipeline/types.rs"]
    #[allow(dead_code)]
    pub mod types;
    #[path = "../../src/media_pipeline/compute.rs"]
    #[allow(dead_code)]
    pub mod compute;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    #[allow(dead_code)]
    pub mod h264_deblock;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    #[allow(dead_code)]
    pub mod h264_cabac;
    #[path = "../../src/media_pipeline/h264.rs"]
    #[allow(dead_code)]
    pub mod h264;
    #[path = "../../src/media_pipeline/metadata.rs"]
    #[allow(dead_code)]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mp4.rs"]
    #[allow(dead_code)]
    pub mod mp4;
    #[path = "../../src/media_pipeline/aac_lc.rs"]
    #[allow(dead_code)]
    pub mod aac_lc;
    #[path = "../../src/media_pipeline/aac.rs"]
    #[allow(dead_code)]
    pub mod aac;
    #[path = "../../src/media_pipeline/transport.rs"]
    #[allow(dead_code)]
    pub mod transport;
    #[path = "../../src/media_pipeline/mpeg2.rs"]
    #[allow(dead_code)]
    pub mod mpeg2;
    #[path = "../../src/media_pipeline/ac3.rs"]
    #[allow(dead_code)]
    pub mod ac3;
    #[path = "../../src/media_pipeline/ps.rs"]
    #[allow(dead_code)]
    pub mod ps;
    #[path = "../../src/media_pipeline/legacy.rs"]
    #[allow(dead_code)]
    pub mod legacy;
    #[path = "../../src/media_pipeline/profile.rs"]
    #[allow(dead_code)]
    pub mod profile;
    #[path = "../../src/media_pipeline/containers.rs"]
    #[allow(dead_code)]
    pub mod containers;
    #[path = "../../src/media_pipeline/source.rs"]
    #[allow(dead_code)]
    pub mod source;
    #[path = "../../src/media_pipeline/analysis.rs"]
    #[allow(dead_code)]
    pub mod analysis;
    #[path = "../../src/media_pipeline/cleanup.rs"]
    #[allow(dead_code)]
    pub mod cleanup;
    #[path = "../../src/media_pipeline/color.rs"]
    #[allow(dead_code)]
    pub mod color;
    #[path = "../../src/media_pipeline/vp8_vorbis.rs"]
    #[allow(dead_code)]
    pub mod vp8_vorbis;
    #[path = "../../src/media_pipeline/container_mux.rs"]
    #[allow(dead_code)]
    pub mod container_mux;

    /// A scratch directory for a test, emptied before the test uses it. The
    /// production definition, copied from `media_pipeline` so the included
    /// source compiles here: an included module's own tests reach for it.
    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}
// The runtime configuration the restoration's time-base knobs resolve
// through. The module stands on its own, so it compiles here unchanged.
#[path = "../src/overrides.rs"]
#[allow(dead_code)]
mod overrides;
#[path = "../src/vhs_restore.rs"]
#[allow(dead_code)]
mod vhs_restore;
#[path = "../src/vhs_tbc.rs"]
#[allow(dead_code)]
mod vhs_tbc;

use comb::Settings as CombSettings;
use line_refine::Settings as RefineSettings;

// ---------------------------------------------------------------- helpers

/// Deterministic values in 0..1, so every case is reproducible.
fn noise(index: u64) -> f64 {
    let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// The standard deviation of a set of values.
fn std_dev(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values
        .iter()
        .map(|v| (v - mean) * (v - mean))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

/// The mean absolute error between two pictures, in code values.
fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as i64 - *y as i64).unsigned_abs())
        .sum::<u64>() as f64
        / a.len() as f64
}

/// The 2-by-2 box average of one plane onto half-rate geometry, matching
/// the reference the refinement locks the chroma onto.
fn downsample(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
    let cw = (width + 1) / 2;
    let ch = (height + 1) / 2;
    let mut out = vec![0u8; cw * ch];
    for r in 0..ch {
        for x in 0..cw {
            let x0 = 2 * x;
            let y0 = 2 * r;
            let a = plane[y0 * width + x0.min(width - 1)];
            let b = plane[y0 * width + (x0 + 1).min(width - 1)];
            let c = plane[y0.min(height - 1) * width + x0.min(width - 1)];
            let d = plane[y0.min(height - 1) * width + (x0 + 1).min(width - 1)];
            out[r * cw + x] = ((a as i32 + b as i32 + c as i32 + d as i32 + 2) / 4) as u8;
        }
    }
    out
}

/// A picture with horizontal structure on every line: vertical stripes with
/// an optional solid bar band, so the tracker has a sharp match everywhere.
fn striped(
    width: usize,
    height: usize,
    hi: u8,
    lo: u8,
    bar: Option<(usize, usize, u8)>,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let value = if (x / 8) % 2 == 0 { hi } else { lo };
            let value = match bar {
                Some((first, rows, solid)) if y >= first && y < first + rows => solid,
                _ => value,
            };
            out[y * width + x] = value;
        }
    }
    out
}

/// The picture with per-line transport jitter applied through the public
/// resampler, the same path the correction runs on.
fn jittered(width: usize, height: usize, clean: &[u8], amplitude: f64) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        let shift = (noise(y as u64) - 0.5) * amplitude;
        let shift_q8 = (shift * 256.0).round() as i32;
        line_refine::resample_line(
            &clean[y * width..(y + 1) * width],
            width,
            shift_q8,
            &mut out[y * width..(y + 1) * width],
        );
    }
    out
}

// ---------------------------------------------------------------- checks

/// The dot-crawl energy must drop strictly on a simulated VHS tape, the
/// error against the clean source must drop with it, and the crosstalk must
/// come back off the flat pixels.
#[test]
fn dot_crawl_energy_drops_strictly_on_simulated_tape() {
    let width = 128usize;
    let height = 96usize;
    // The clean source: vertical stripes and one solid bar, identical on
    // every line.
    let clean = striped(width, height, 200, 56, Some((44, 4, 232)));
    // The crosstalk: a subcarrier of 40 code values on two runs of rows,
    // anti-phase between adjacent lines as the tape records it.
    let masked = [40usize, 41, 42, 49, 50, 51];
    let mut tape = clean.clone();
    for &y in &masked {
        let sign = if y % 2 == 0 { 1.0 } else { -1.0 };
        for x in 0..width {
            let crosstalk = 40.0 * (std::f64::consts::PI * x as f64 / 2.0).cos() * sign;
            let value = (clean[y * width + x] as f64 + crosstalk)
                .round()
                .clamp(0.0, 255.0) as u8;
            tape[y * width + x] = value;
        }
    }
    // Static chroma at half rate: no crosstalk to find there.
    let cw = width / 2;
    let ch = height / 2;
    let cb: Vec<u8> = (0..cw * ch)
        .map(|i| ((i % cw) * 4 % 256) as u8)
        .collect();
    let cr: Vec<u8> = (0..cw * ch)
        .map(|i| (255 - ((i % cw) * 4 % 256)) as u8)
        .collect();

    let settings = CombSettings::default();
    let separated = comb::separate_planar(&tape, width, height, &cb, &cr, cw, ch, &settings);

    assert!(
        !separated.luma_metrics.backed_off,
        "the tape frame carries crosstalk and must be combed"
    );
    assert!(
        separated.luma_metrics.combed_pixels > 0,
        "the comb must touch the crosstalk pixels"
    );

    let before = comb::dot_crawl_energy(&tape, width, height, settings.subcarrier_period, &settings);
    let after =
        comb::dot_crawl_energy(&separated.luma, width, height, settings.subcarrier_period, &settings);
    assert!(before > 0.0, "the simulated tape must carry dot-crawl energy");
    assert!(
        after < before,
        "the dot-crawl energy must drop strictly: {} -> {}",
        after,
        before
    );

    let error_before = mae(&tape, &clean);
    let error_after = mae(&separated.luma, &clean);
    assert!(
        error_after < error_before,
        "the separation must reduce the error against the clean source: {} -> {}",
        error_after,
        error_before
    );

    // The interior of the masked runs recovers to the clean value within
    // one code value. The first row of each run keeps half its crosstalk,
    // because the anti-phase cancellation has no partner there.
    for &y in &[41usize, 42, 50, 51] {
        for x in 8..width - 8 {
            let error =
                (separated.luma[y * width + x] as i32 - clean[y * width + x] as i32).abs();
            assert!(
                error <= 1,
                "row {} at sample {} recovered to {} instead of {}",
                y,
                x,
                separated.luma[y * width + x],
                clean[y * width + x]
            );
        }
    }
    for &y in &[40usize, 49] {
        for x in 8..width - 8 {
            let error =
                (separated.luma[y * width + x] as i32 - clean[y * width + x] as i32).abs();
            assert!(
                error <= 21,
                "run-head row {} at sample {} kept too much crosstalk: {}",
                y,
                x,
                error
            );
        }
    }

    // The rows far from the mask are untouched, bit for bit: the comb takes
    // no detail from a clean line pair.
    for y in (0..40).chain(44..49).chain(53..height) {
        assert_eq!(
            &separated.luma[y * width..(y + 1) * width],
            &tape[y * width..(y + 1) * width],
            "row {} must pass through unchanged",
            y
        );
    }
}

/// The report carries the comb's measurement of the crosstalk it removed:
/// the dot-crawl energy drops strictly through the engine, the comb touches
/// the crosstalk pixels, and the removed amplitude is measured, so the
/// product surface proves the same claim the instrument test proves.
#[test]
fn the_report_carries_the_comb_measurement_of_removed_crosstalk() {
    let width = 128usize;
    let height = 96usize;
    // The clean source and the crosstalk, built as the comb instrument test
    // builds them: a subcarrier of 40 code values on two runs of rows,
    // anti-phase between adjacent lines as the tape records it.
    let clean = striped(width, height, 200, 56, Some((44, 4, 232)));
    let masked = [40usize, 41, 42, 49, 50, 51];
    let mut tape = clean.clone();
    for &y in &masked {
        let sign = if y % 2 == 0 { 1.0 } else { -1.0 };
        for x in 0..width {
            let crosstalk = 40.0 * (std::f64::consts::PI * x as f64 / 2.0).cos() * sign;
            let value = (clean[y * width + x] as f64 + crosstalk)
                .round()
                .clamp(0.0, 255.0) as u8;
            tape[y * width + x] = value;
        }
    }
    let cw = width / 2;
    let ch = height / 2;
    let cb: Vec<u8> = (0..cw * ch).map(|i| ((i % cw) * 4 % 256) as u8).collect();
    let cr: Vec<u8> = (0..cw * ch).map(|i| (255 - ((i % cw) * 4 % 256)) as u8).collect();
    let mut clip = vhs_restore::Clip {
        width,
        height,
        luma: tape,
        cb,
        cr,
        field_order: vhs_restore::FieldOrder::Progressive,
    };
    // Only the comb runs: every other stage is gated off, so the report's
    // comb measurement is the comb's own work on the untouched tape.
    let mut settings = vhs_tbc::Settings::default();
    settings.jitter_limit = 0.0;
    settings.head_switch = false;
    settings.head_switch_inpaint = false;
    settings.dropouts = false;
    settings.temporal_reference = false;
    settings.chroma_align = false;
    let report = vhs_tbc::correct(std::slice::from_mut(&mut clip), &settings)
        .expect("the engine must accept a capture");
    let after = report.after;
    assert!(
        after.comb_backed_off == 0,
        "the tape frame carries crosstalk and the comb must not back off"
    );
    assert!(
        after.combed_pixels > 0,
        "the comb must touch the crosstalk pixels, got {}",
        after.combed_pixels
    );
    assert!(
        after.dot_crawl_before > 0.0,
        "the report must measure the dot-crawl energy the comb found"
    );
    assert!(
        after.dot_crawl_after < after.dot_crawl_before,
        "the comb must drop the dot-crawl energy strictly: {} -> {}",
        after.dot_crawl_before,
        after.dot_crawl_after
    );
    assert!(
        after.crosstalk_removed > 0.0,
        "the report must measure the crosstalk amplitude removed, got {}",
        after.crosstalk_removed
    );
}

/// TEMPORARY debug: where does the clean pattern generate evidence?
#[test]
fn debug_clean_evidence() {
    let width = 128usize;
    let height = 96usize;
    let mut clean = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 40 + x as i32 / 2;
            if (32..48).contains(&y) {
                value = if (x / 4 + y / 4) % 2 == 0 { 180 } else { 90 };
            }
            if (60..90).contains(&y) {
                let period = if x < 32 {
                    5
                } else if x < 64 {
                    7
                } else if x < 96 {
                    11
                } else {
                    13
                };
                value = if (x / period) % 2 == 0 { 160 } else { 80 };
            }
            if (10..28).contains(&y) && (16..56).contains(&x) {
                value = 220;
            }
            if (82..94).contains(&y) && (72..112).contains(&x) {
                value = 60;
            }
            clean[y * width + x] = value.clamp(0, 255) as u8;
        }
    }
    let energy = comb::dot_crawl_energy(&clean, width, height, 4, &CombSettings::default());
    println!("clean energy = {}", energy);
    // Replicate the correlation with the mirror to find the pixels above
    // the floor.
    let taps = 8usize;
    let cos: Vec<i64> = (0..4)
        .map(|k| (32767.0 * (2.0 * std::f64::consts::PI * k as f64 / 4.0).cos()).round() as i64)
        .collect();
    let sin: Vec<i64> = (0..4)
        .map(|k| (32767.0 * (2.0 * std::f64::consts::PI * k as f64 / 4.0).sin()).round() as i64)
        .collect();
    let floor_squared: i64 = (8i64 * 256 * taps as i64).pow(2);
    let mut above = 0usize;
    let mut worst: (i64, usize, usize) = (0, 0, 0);
    for y in 1..height {
        let diff: Vec<i32> = (0..width)
            .map(|x| {
                (clean[y * width + x] as i32 - clean[(y - 1) * width + x] as i32) << 8
            })
            .collect();
        for x in 0..width {
            let mut ip: i64 = 0;
            let mut q: i64 = 0;
            for k in -(taps as i64 / 2)..(taps as i64 - taps as i64 / 2) {
                let raw = x as i64 + k;
                let mirrored = if raw < 0 {
                    -raw
                } else if raw >= width as i64 {
                    2 * width as i64 - 2 - raw
                } else {
                    raw
                };
                let index = mirrored.clamp(0, width as i64 - 1) as usize;
                let phase = index % 4;
                ip += diff[index] as i64 * cos[phase];
                q += diff[index] as i64 * sin[phase];
            }
            let a2 = (ip >> 15) * (ip >> 15) + (q >> 15) * (q >> 15);
            if a2 > floor_squared {
                above += 1;
            }
            if a2 > worst.0 {
                worst = (a2, y, x);
            }
        }
    }
    println!("above floor = {}, worst a2 = {} at row {} x {}", above, worst.0, worst.1, worst.2);

    // Known-jitter correlation: the measured offsets must track the applied
    // jitter, and the single-resample blur must be small.
    let jw = 160usize;
    let jh = 48usize;
    let base = striped(jw, jh, 220, 40, Some((20, 4, 200)));
    let amplitude = 3.0f64;
    let mut jitters = vec![0f64; jh];
    let mut tape = vec![0u8; jw * jh];
    for y in 0..jh {
        let shift = (noise(y as u64) - 0.5) * amplitude;
        jitters[y] = shift;
        line_refine::resample_line(
            &base[y * jw..(y + 1) * jw],
            jw,
            (shift * 256.0).round() as i32,
            &mut tape[y * jw..(y + 1) * jw],
        );
    }
    let mean_j = jitters.iter().sum::<f64>() / jh as f64;
    let measurement = line_refine::measure(&tape, jw, jh, &RefineSettings::default());
    let mut dot = 0f64;
    let mut norm_o = 0f64;
    let mut norm_j = 0f64;
    for (y, &offset) in measurement.line_offsets.iter().enumerate() {
        let expected = mean_j - jitters[y];
        dot += offset * expected;
        norm_o += offset * offset;
        norm_j += expected * expected;
    }
    println!(
        "offset correlation = {} (offset rms = {}, expected rms = {})",
        dot / (norm_o.sqrt() * norm_j.sqrt() + 1e-12),
        (norm_o / jh as f64).sqrt(),
        (norm_j / jh as f64).sqrt()
    );
    for y in 0..jh {
        println!(
            "row {:2}: jitter = {:8.4}, offset = {:8.4}, expected = {:8.4}, confidence = {:6.3}",
            y,
            jitters[y],
            measurement.line_offsets[y],
            mean_j - jitters[y],
            measurement.confidence[y],
        );
    }
    let offset_mean = measurement.line_offsets.iter().sum::<f64>() / jh as f64;
    println!("offset mean = {}", offset_mean);
    // Single-resample blur: resample the base by a fraction and compare.
    let mut blurred = vec![0u8; jw * jh];
    for y in 0..jh {
        line_refine::resample_line(
            &base[y * jw..(y + 1) * jw],
            jw,
            128,
            &mut blurred[y * jw..(y + 1) * jw],
        );
    }
    println!("single-resample blur mae = {}", mae(&blurred, &base));
    println!("tape mae = {}", mae(&tape, &base));
    // Per-row diff structure: print the rows whose vertical diff is nonzero.
    for y in 1..height {
        let mut nonzero = 0usize;
        let mut max_abs = 0i32;
        for x in 0..width {
            let d = clean[y * width + x] as i32 - clean[(y - 1) * width + x] as i32;
            if d != 0 {
                nonzero += 1;
                max_abs = max_abs.max(d.abs());
            }
        }
        if nonzero > 0 {
            println!("row {} nonzero_diffs = {} max_abs = {}", y, nonzero, max_abs);
        }
    }
}

/// TEMPORARY debug: offset statistics on the static and jittered pictures.
#[test]
fn debug_refine_static() {
    let width = 160usize;
    let height = 48usize;
    let clean = striped(width, height, 220, 40, Some((20, 4, 200)));
    let cw = width / 2;
    let ch = height / 2;
    let settings = RefineSettings::default();

    // Static source: what drift does the measurement invent?
    let measurement = line_refine::measure(&clean, width, height, &settings);
    let offsets = &measurement.line_offsets;
    let mean = offsets.iter().sum::<f64>() / height as f64;
    let rms = (offsets.iter().map(|v| v * v).sum::<f64>() / height as f64).sqrt();
    println!(
        "static: offset mean = {:.4}, rms = {:.4}, std_dev = {:.4}, max_abs = {:.4}",
        mean,
        rms,
        std_dev(offsets),
        offsets.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    );
    println!("static confidences: min = {:.3}", measurement.confidence.iter().cloned().fold(f64::MAX, f64::min));
    let seg_rms = (measurement.segment_offsets.iter().map(|v| v * v).sum::<f64>()
        / measurement.segment_offsets.len() as f64)
        .sqrt();
    println!("static segment_offset rms = {:.4}", seg_rms);
    for y in 0..height {
        let segs: Vec<f64> = (0..measurement.segments_per_line)
            .map(|s| measurement.segment_offsets[y * measurement.segments_per_line + s])
            .collect();
        if segs.iter().any(|v| v.abs() > 1e-9) {
            let row: Vec<String> = segs.iter().map(|v| format!("{:8.4}", v)).collect();
            println!("static seg row {:2}: {}  conf = {:.3}", y, row.join(" "), measurement.confidence[y]);
        }
    }
    let refined_static =
        line_refine::refine(&clean, width, height, &downsample(&clean, width, height),
            &downsample(&clean, width, height), cw, ch, &settings);
    println!("static refined luma mae = {}", mae(&refined_static.luma, &clean));

    // Jittered source: the same statistics on the real signal.
    let tape = jittered(width, height, &clean, 3.0);
    let measurement = line_refine::measure(&tape, width, height, &settings);
    let offsets = &measurement.line_offsets;
    let mean = offsets.iter().sum::<f64>() / height as f64;
    let rms = (offsets.iter().map(|v| v * v).sum::<f64>() / height as f64).sqrt();
    println!(
        "jittered: offset mean = {:.4}, rms = {:.4}, std_dev = {:.4}, max_abs = {:.4}",
        mean,
        rms,
        std_dev(offsets),
        offsets.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    );
    println!(
        "jittered confidences: min = {:.3}",
        measurement.confidence.iter().cloned().fold(f64::MAX, f64::min)
    );

    // Full per-row profile: confidence, offset, expected, error.
    let mut jitters = vec![0f64; height];
    for y in 0..height {
        jitters[y] = (noise(y as u64) - 0.5) * 3.0;
    }
    let mean_j = jitters.iter().sum::<f64>() / height as f64;
    let mut err_sq = 0f64;
    let mut trusted_step_sq = 0f64;
    let mut untrusted_step_sq = 0f64;
    let mut trusted_n = 0usize;
    let mut untrusted_n = 0usize;
    for y in 0..height {
        let expected = mean_j - jitters[y];
        let err = measurement.line_offsets[y] - expected;
        err_sq += err * err;
        if y >= 1 {
            let measured_step = measurement.line_offsets[y] - measurement.line_offsets[y - 1];
            let true_step = jitters[y - 1] - jitters[y];
            let d = measured_step - true_step;
            if measurement.confidence[y] >= 0.05 {
                trusted_step_sq += d * d;
                trusted_n += 1;
            } else {
                untrusted_step_sq += d * d;
                untrusted_n += 1;
            }
        }
        println!(
            "row {:2}: conf = {:6.3}, offset = {:8.4}, expected = {:8.4}, err = {:8.4}",
            y,
            measurement.confidence[y],
            measurement.line_offsets[y],
            expected,
            err
        );
    }
    println!(
        "offset err rms = {:.4}; trusted step noise rms = {:.4} (n={}); untrusted step noise rms = {:.4} (n={})",
        (err_sq / height as f64).sqrt(),
        (trusted_step_sq / trusted_n.max(1) as f64).sqrt(),
        trusted_n,
        (untrusted_step_sq / untrusted_n.max(1) as f64).sqrt(),
        untrusted_n
    );
}

/// The line-jitter standard deviation must drop strictly on jittered lines,
/// the picture must come back toward the steady source, and the report must
/// carry the same measurement an independent one takes.
#[test]
fn line_jitter_std_dev_drops_strictly_on_jittered_lines() {
    let width = 160usize;
    let height = 48usize;
    let clean = striped(width, height, 220, 40, Some((20, 4, 200)));
    let tape = jittered(width, height, &clean, 3.0);
    let cw = width / 2;
    let ch = height / 2;
    let cb = downsample(&clean, width, height);
    let cr = downsample(&clean, width, height);

    let settings = RefineSettings::default();
    let measurement = line_refine::measure(&tape, width, height, &settings);
    let before_std = std_dev(&measurement.line_offsets);

    let refined = line_refine::refine(&tape, width, height, &cb, &cr, cw, ch, &settings);

    let residual = line_refine::measure(&refined.luma, width, height, &settings);
    let after_std = std_dev(&residual.line_offsets);

    assert!(
        before_std > 0.5,
        "the measurement must see the jitter: {}",
        before_std
    );
    assert!(
        after_std < before_std,
        "the line-jitter std-dev must drop strictly: {} -> {}",
        after_std,
        before_std
    );
    assert!(
        (refined.metrics.jitter_before - before_std).abs() < 1e-9,
        "the report must carry the same measurement as an independent one"
    );
    assert!(
        refined.metrics.jitter_after < refined.metrics.jitter_before,
        "the reported jitter must drop: {} -> {}",
        refined.metrics.jitter_after,
        refined.metrics.jitter_before
    );
    assert!(
        refined.metrics.jitter_peak_after < refined.metrics.jitter_peak_before,
        "the reported jitter peak must drop: {} -> {}",
        refined.metrics.jitter_peak_after,
        refined.metrics.jitter_peak_before
    );

    let error_before = mae(&tape, &clean);
    let error_after = mae(&refined.luma, &clean);
    assert!(
        error_after < error_before,
        "the refinement must reduce the error against the steady source: {} -> {}",
        error_after,
        error_before
    );
}

/// A clean optical-disc pattern must pass through the comb unchanged, with
/// zero detail combed away and the crosstalk plane filled with the centre.
#[test]
fn clean_patterns_pass_through_unchanged() {
    let width = 128usize;
    let height = 96usize;
    // An optical-disc pattern: a ramp, two boxes, a diagonal weave and fine
    // stripes at periods that are not the subcarrier period, all identical
    // on every line.
    let mut clean = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 40 + x as i32 / 2;
            if (32..48).contains(&y) {
                value = if (x / 4 + y / 4) % 2 == 0 { 180 } else { 90 };
            }
            if (60..90).contains(&y) {
                let period = if x < 32 {
                    5
                } else if x < 64 {
                    7
                } else if x < 96 {
                    11
                } else {
                    13
                };
                value = if (x / period) % 2 == 0 { 160 } else { 80 };
            }
            if (10..28).contains(&y) && (16..56).contains(&x) {
                value = 220;
            }
            if (82..94).contains(&y) && (72..112).contains(&x) {
                value = 60;
            }
            clean[y * width + x] = value.clamp(0, 255) as u8;
        }
    }
    let cw = width / 2;
    let ch = height / 2;
    let cb: Vec<u8> = (0..cw * ch).map(|i| ((i % cw) * 4 % 256) as u8).collect();
    let cr: Vec<u8> = (0..cw * ch)
        .map(|i| (255 - ((i % cw) * 4 % 256)) as u8)
        .collect();

    let settings = CombSettings::default();
    let separated = comb::separate_planar(&clean, width, height, &cb, &cr, cw, ch, &settings);

    assert!(
        separated.luma_metrics.backed_off,
        "the clean pattern carries no crosstalk and must back off"
    );
    assert_eq!(
        separated.luma_metrics.combed_pixels, 0,
        "no pixel may be combed on a clean source"
    );
    assert_eq!(separated.luma, clean, "the luma must pass through bit for bit");
    assert_eq!(separated.cb, cb, "the Cb plane must pass through bit for bit");
    assert_eq!(separated.cr, cr, "the Cr plane must pass through bit for bit");
    assert!(
        separated.luma_crosstalk.iter().all(|&v| v == 128),
        "the crosstalk plane must hold nothing but the centre value"
    );

    let energy = comb::dot_crawl_energy(&clean, width, height, settings.subcarrier_period, &settings);
    assert!(
        energy < 1.0,
        "the clean pattern must read near zero: {}",
        energy
    );
    assert!(
        (separated.luma_metrics.before - energy).abs() < 1e-9
            && (separated.luma_metrics.after - energy).abs() < 1e-9,
        "the report must carry the same measurement as an independent one"
    );
}

/// The strip budget bounds the working memory and must not change a single
/// output byte, nor any reported measurement but the strip count.
#[test]
fn strip_budget_does_not_change_a_single_byte() {
    let width = 160usize;
    let height = 48usize;
    let clean = striped(width, height, 220, 40, Some((20, 4, 200)));
    let tape = jittered(width, height, &clean, 3.0);
    let cw = width / 2;
    let ch = height / 2;
    let cb = downsample(&clean, width, height);
    let cr = downsample(&clean, width, height);

    let mut small = RefineSettings::default();
    small.strip_budget_bytes = 512;
    let mut large = RefineSettings::default();
    large.strip_budget_bytes = 1 << 20;

    let narrow = line_refine::refine(&tape, width, height, &cb, &cr, cw, ch, &small);
    let wide = line_refine::refine(&tape, width, height, &cb, &cr, cw, ch, &large);

    assert_eq!(narrow.luma, wide.luma, "the strip budget must not change a luma byte");
    assert_eq!(narrow.cb, wide.cb, "the strip budget must not change a Cb byte");
    assert_eq!(narrow.cr, wide.cr, "the strip budget must not change a Cr byte");
    assert!(
        (narrow.metrics.jitter_before - wide.metrics.jitter_before).abs() < 1e-12
            && (narrow.metrics.jitter_after - wide.metrics.jitter_after).abs() < 1e-12
            && (narrow.metrics.jitter_peak_before - wide.metrics.jitter_peak_before).abs() < 1e-12
            && (narrow.metrics.jitter_peak_after - wide.metrics.jitter_peak_after).abs() < 1e-12
            && (narrow.metrics.chroma_misalignment_before
                - wide.metrics.chroma_misalignment_before)
                .abs()
                < 1e-12
            && (narrow.metrics.chroma_misalignment_after
                - wide.metrics.chroma_misalignment_after)
                .abs()
                < 1e-12,
        "the strip budget must not change any reported measurement"
    );
    assert!(
        narrow.metrics.strips > 1,
        "the small budget must split the picture into strips: {}",
        narrow.metrics.strips
    );
    assert_eq!(
        narrow.metrics.strips,
        height.div_ceil(512 / width),
        "the small budget must hold the promised strip count"
    );
    assert_eq!(
        wide.metrics.strips, 1,
        "the large budget must hold the whole picture in one strip"
    );
}

/// The chroma edges must lock onto the luma detail they carry: the recorded
/// misalignment must drop, and the refined chroma must match the refined
/// luma's downsample better than the recorded chroma matched the recorded
/// luma.
#[test]
fn chroma_edges_lock_onto_luma_detail() {
    let width = 160usize;
    let height = 48usize;
    let clean = striped(width, height, 220, 40, Some((20, 4, 200)));
    let cw = width / 2;
    let ch = height / 2;
    let reference = downsample(&clean, width, height);
    // The chroma sits 1.5 samples to the left of the luma detail: a positive
    // shift moves the picture left.
    let mut cb = vec![0u8; cw * ch];
    line_refine::resample_line(&reference, cw, 384, &mut cb);
    let cr = cb.clone();

    let settings = RefineSettings::default();
    let refined = line_refine::refine(&clean, width, height, &cb, &cr, cw, ch, &settings);

    assert!(
        refined.metrics.chroma_misalignment_before > 1.0,
        "the test picture must carry the misalignment: {}",
        refined.metrics.chroma_misalignment_before
    );
    assert!(
        refined.metrics.chroma_misalignment_after < refined.metrics.chroma_misalignment_before,
        "the chroma misalignment must drop: {} -> {}",
        refined.metrics.chroma_misalignment_after,
        refined.metrics.chroma_misalignment_before
    );

    let reference_after = downsample(&refined.luma, width, height);
    let before_error = mae(&cb, &reference);
    let after_error = mae(&refined.cb, &reference_after);
    assert!(
        after_error < before_error,
        "the refined chroma must match the refined luma better: {} -> {}",
        after_error,
        before_error
    );

    // A static source must survive the time-base pass nearly unchanged.
    assert!(
        mae(&refined.luma, &clean) < 5.0,
        "a static source must survive the pass nearly unchanged: {}",
        mae(&refined.luma, &clean)
    );
}

/// A crosstalk stain too sparse to see must back the comb off to an
/// unchanged copy: the no-harm guarantee on a nearly clean source.
#[test]
fn sparse_crosstalk_backs_off_to_a_unchanged_copy() {
    let width = 128usize;
    let height = 128usize;
    let clean = striped(width, height, 200, 56, None);
    // One row of crosstalk: a stain far below the visibility fraction.
    let mut tape = clean.clone();
    for x in 0..width {
        let crosstalk = 40.0 * (std::f64::consts::PI * x as f64 / 2.0).cos();
        let value = (clean[60 * width + x] as f64 + crosstalk)
            .round()
            .clamp(0.0, 255.0) as u8;
        tape[60 * width + x] = value;
    }
    let cw = width / 2;
    let ch = height / 2;
    let cb: Vec<u8> = (0..cw * ch).map(|i| ((i % cw) * 4 % 256) as u8).collect();
    let cr: Vec<u8> = (0..cw * ch)
        .map(|i| (255 - ((i % cw) * 4 % 256)) as u8)
        .collect();

    let settings = CombSettings::default();
    let separated = comb::separate_planar(&tape, width, height, &cb, &cr, cw, ch, &settings);

    assert!(
        separated.luma_metrics.backed_off,
        "a single crosstalk row is below the visibility fraction and must back off"
    );
    assert_eq!(
        separated.luma_metrics.combed_pixels, 0,
        "no pixel may be combed on a backed-off frame"
    );
    assert_eq!(separated.luma, tape, "the frame must pass through bit for bit");
    assert_eq!(separated.cb, cb, "the Cb plane must pass through bit for bit");
    assert_eq!(separated.cr, cr, "the Cr plane must pass through bit for bit");
    assert!(
        separated.luma_crosstalk.iter().all(|&v| v == 128),
        "the crosstalk plane must hold nothing but the centre value"
    );
}

// ------------------------------------------------------- engine end to end

/// A picture with horizontal structure on every line and no vertical
/// structure: the texture the time-base tracker matches against on every
/// line, and the band floor the head-switch detector reads.
fn engine_texture(width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height);
    for _ in 0..height {
        for x in 0..width {
            let u = x as f64 / width as f64;
            let value = 70.0
                + 80.0 * u
                + 35.0 * (12.0 * std::f64::consts::TAU * u).sin()
                + 20.0 * (5.0 * std::f64::consts::TAU * u + 1.0).sin();
            out.push(value.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// A heavy noise band of `lines` rows at one edge of a plane: the head
/// switching noise the detector must find and the inpaint must rebuild.
fn damage_band(plane: &mut [u8], w: usize, h: usize, from_top: bool, lines: usize, seed: u64) {
    let range: Vec<usize> = if from_top {
        (0..lines).collect()
    } else {
        (h - lines..h).collect()
    };
    for &y in &range {
        for x in 0..w {
            let i = y * w + x;
            let n = (noise(seed + i as u64) - 0.5) * 90.0;
            plane[i] = (plane[i] as f64 + n).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// The 2-by-2 box average of a plane onto half-rate geometry, in full
/// precision: the chroma a capture records carries the reduced luma.
fn reduce_luma(plane: &[u8], w: usize, cw: usize, ch: usize) -> Vec<f64> {
    let mut reduced = vec![0f64; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let sum = plane[(2 * y) * w + 2 * x] as f64
                + plane[(2 * y) * w + 2 * x + 1] as f64
                + plane[(2 * y + 1) * w + 2 * x] as f64
                + plane[(2 * y + 1) * w + 2 * x + 1] as f64;
            reduced[y * cw + x] = sum / 4.0;
        }
    }
    reduced
}

/// A chroma plane carrying the reduced luma displaced `shift` samples to the
/// right, interpolated so a fractional shift is exact.
fn displaced_chroma(reduced: &[f64], cw: usize, ch: usize, shift: f64) -> Vec<u8> {
    let mut chroma = vec![0u8; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let pos = x as f64 - shift;
            let lo = pos.floor() as i64;
            let t = pos - lo as f64;
            let a = reduced[y * cw + lo.clamp(0, cw as i64 - 1) as usize];
            let b = reduced[y * cw + (lo + 1).clamp(0, cw as i64 - 1) as usize];
            chroma[y * cw + x] = (a + (b - a) * t).round().clamp(0.0, 255.0) as u8;
        }
    }
    chroma
}

/// A degraded capture: a textured picture with a per-line time-base error,
/// head-switching bands at both edges, a dropout run, a lost whole row and a
/// chroma delay — the damage the whole engine exists for. The clean source
/// comes back with it, so every check measures against the truth.
fn degraded_clip(width: usize, height: usize) -> (vhs_restore::Clip, Vec<u8>) {
    let (w, h) = (width, height);
    let base = engine_texture(w, h);
    // Four runs of a constant sideways offset, the way a tape wanders: the
    // wander is symmetric around the picture mean, which is the tape
    // reference the engine recentres on.
    let mut luma = base.clone();
    for (y, row) in luma.chunks_mut(w).enumerate() {
        let shift: i64 = match y / (h / 4) {
            0 => 0,
            1 => 3,
            2 => -2,
            _ => -1,
        };
        let source = base[y * w..(y + 1) * w].to_vec();
        for x in 0..w {
            row[x] = if shift >= 0 {
                source[x.saturating_sub(shift as usize)]
            } else {
                source[(x + (-shift) as usize).min(w - 1)]
            };
        }
    }
    // Reduce the jittered luma to the chroma geometry before the bands and
    // the dropouts damage it, so the chroma carries the same time base as
    // the luma and the only offset between them is the chroma delay.
    let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
    let reduced = reduce_luma(&luma, w, cw, ch);
    // Head-switching bands at both edges.
    damage_band(&mut luma, w, h, true, 5, 11);
    damage_band(&mut luma, w, h, false, 5, 977);
    // A dropout run and a lost whole row. The lost row sits inside a wander
    // block, away from a step boundary: an untrusted step at a real step is
    // replaced by the median of the trusted steps around it, and a lost row
    // on a boundary would hide the step under it.
    for x in 10..13 {
        luma[(h / 3) * w + x] = 255;
    }
    let lost = h / 2 + 8;
    for x in 0..w {
        luma[lost * w + x] = (noise(lost as u64 * 131 + x as u64) * 255.0) as u8;
    }
    // A chroma delay of two samples on both chroma planes.
    let cb = displaced_chroma(&reduced, cw, ch, 2.0);
    let clip = vhs_restore::Clip {
        width: w,
        height: h,
        luma,
        cb: cb.clone(),
        cr: cb,
        field_order: vhs_restore::FieldOrder::Progressive,
    };
    (clip, base)
}

/// The whole engine, end to end over the 16-bit internal planes: every stage
/// runs on the degraded capture, the picture comes back toward the clean
/// source, and the report carries the real before and after condition of the
/// capture — the bands found, the dropouts concealed, the time-base and the
/// chroma delay measured before and after.
#[test]
fn the_tbc_engine_recovers_a_degraded_capture_end_to_end() {
    let (mut clip, base) = degraded_clip(96, 64);
    let before = mae(&clip.luma, &base);
    let report = vhs_tbc::correct(std::slice::from_mut(&mut clip), &vhs_tbc::Settings::default())
        .expect("the engine must accept a capture");
    let after = mae(&clip.luma, &base);
    assert!(
        after < before,
        "the pass must raise the picture quality, {before} to {after}"
    );
    assert_eq!(report.frames, 1);
    assert!(
        report.after.head_switch_lines > 0,
        "the band must be found and rebuilt"
    );
    assert_eq!(report.after.head_switch_frames, 1);
    assert!(report.after.dropouts > 0, "the dropouts must be found");
    assert!(report.after.dropout_samples > 0);
    assert!(
        report.before.jitter > 0.5,
        "the time-base error must be measured, got {}",
        report.before.jitter
    );
    assert!(
        report.after.jitter < report.before.jitter,
        "the correction must reduce the residual, {} to {}",
        report.before.jitter,
        report.after.jitter
    );
    assert!(
        report.before.chroma_delay > 1.0,
        "the chroma delay must be measured, got {}",
        report.before.chroma_delay
    );
    assert!(
        report.after.chroma_delay < report.before.chroma_delay,
        "alignment must reduce the delay, {} to {}",
        report.before.chroma_delay,
        report.after.chroma_delay
    );
}

/// The comb stage contributes end to end: one capture runs through the whole
/// engine and a second identical capture runs through the same engine with
/// the comb gated off, and the comb takes the crosstalk off the picture the
/// other run keeps. The two runs share every stage before the comb, so the
/// difference between them is the comb alone.
#[test]
fn the_comb_stage_contributes_end_to_end() {
    let width = 128usize;
    let height = 96usize;
    let clean = striped(width, height, 200, 56, None);
    // The crosstalk: a subcarrier of 40 code values on two runs of rows,
    // anti-phase between adjacent lines as the tape records it.
    let masked = [40usize, 41, 42, 49, 50, 51];
    let mut tape = clean.clone();
    for &y in &masked {
        let sign = if y % 2 == 0 { 1.0 } else { -1.0 };
        for x in 0..width {
            let crosstalk = 40.0 * (std::f64::consts::PI * x as f64 / 2.0).cos() * sign;
            tape[y * width + x] =
                (clean[y * width + x] as f64 + crosstalk).round().clamp(0.0, 255.0) as u8;
        }
    }
    // Static chroma at half rate: no crosstalk to find there.
    let cw = width / 2;
    let ch = height / 2;
    let cb: Vec<u8> = (0..cw * ch).map(|i| ((i % cw) * 4 % 256) as u8).collect();
    let cr: Vec<u8> = (0..cw * ch)
        .map(|i| (255 - ((i % cw) * 4 % 256)) as u8)
        .collect();

    let mut on = vhs_restore::Clip {
        width,
        height,
        luma: tape.clone(),
        cb: cb.clone(),
        cr: cr.clone(),
        field_order: vhs_restore::FieldOrder::Progressive,
    };
    let mut off = vhs_restore::Clip {
        width,
        height,
        luma: tape,
        cb,
        cr,
        field_order: vhs_restore::FieldOrder::Progressive,
    };
    let mut off_settings = vhs_tbc::Settings::default();
    off_settings.crosstalk = false;
    let report_on =
        vhs_tbc::correct(std::slice::from_mut(&mut on), &vhs_tbc::Settings::default())
            .expect("the engine must accept a capture");
    let report_off =
        vhs_tbc::correct(std::slice::from_mut(&mut off), &off_settings)
            .expect("the engine must accept a capture");

    let error_on = mae(&on.luma, &clean);
    let error_off = mae(&off.luma, &clean);
    assert!(
        error_on < error_off,
        "the comb stage must reduce the error against the clean source: {} -> {}",
        error_on,
        error_off
    );
    // The report must see the crosstalk come off the picture the comb runs
    // on: the noise the crosstalk adds must drop across the pass, and the
    // picture the comb is gated off for must keep it.
    assert!(
        report_on.after.luma_noise < report_on.before.luma_noise,
        "the comb must drop the picture noise: {} -> {}",
        report_on.before.luma_noise,
        report_on.after.luma_noise
    );
    assert!(
        report_on.after.luma_noise < report_off.after.luma_noise,
        "the combed picture must be quieter than the one the comb is gated off for: {} vs {}",
        report_on.after.luma_noise,
        report_off.after.luma_noise
    );
}

/// The refinement chain contributes end to end: the same degraded capture
/// runs through the whole engine and through the two stages that only clean
/// the tape damage, and the full engine comes back strictly closer to the
/// clean source. The difference between the two runs is the time-base stage,
/// the chroma stage, the sub-line refinement and the comb together.
#[test]
fn the_refinement_chain_contributes_end_to_end() {
    let (full, base) = degraded_clip(96, 64);
    let (mut bare, _) = degraded_clip(96, 64);
    let mut bare_settings = vhs_tbc::Settings::default();
    // Every stage past the band and the dropouts off: the time-base stage
    // needs a limit of at least one, the chroma stage and the comb are
    // gated, and the sub-line refinement follows the time-base gate.
    bare_settings.jitter_limit = 0.0;
    bare_settings.chroma_align = false;
    bare_settings.crosstalk = false;
    let mut full_clip = full;
    vhs_tbc::correct(std::slice::from_mut(&mut full_clip), &vhs_tbc::Settings::default())
        .expect("the engine must accept a capture");
    vhs_tbc::correct(std::slice::from_mut(&mut bare), &bare_settings)
        .expect("the engine must accept a capture");
    let full_error = mae(&full_clip.luma, &base);
    let bare_error = mae(&bare.luma, &base);
    assert!(
        full_error < bare_error,
        "the refinement chain must improve the picture past the bare stages: {} -> {}",
        full_error,
        bare_error
    );
}

/// A sub-code-value time-base error must survive the engine: the jitter is
/// applied at the 1/256th precision the 16-bit internal planes carry, and
/// the correction brings the picture back toward the steady source through
/// the whole chain — the 16-bit path end to end, not the code-value path.
#[test]
fn sub_sample_time_base_errors_survive_the_engine_end_to_end() {
    let width = 160usize;
    let height = 48usize;
    let clean = engine_texture(width, height);
    // Per-line transport jitter at sub-code-value amplitude, applied through
    // the Q8 path the refinement resampler carries.
    let tape = jittered(width, height, &clean, 3.0);
    let cb = downsample(&clean, width, height);
    let cr = cb.clone();
    let mut clip = vhs_restore::Clip {
        width,
        height,
        luma: tape,
        cb,
        cr,
        field_order: vhs_restore::FieldOrder::Progressive,
    };
    let before = mae(&clip.luma, &clean);
    let report = vhs_tbc::correct(std::slice::from_mut(&mut clip), &vhs_tbc::Settings::default())
        .expect("the engine must accept a capture");
    let after = mae(&clip.luma, &clean);
    assert!(
        after < before,
        "the correction must reduce the error against the steady source: {} -> {}",
        after,
        before
    );
    assert!(
        report.before.jitter > 0.5,
        "the sub-sample jitter must be measured, got {}",
        report.before.jitter
    );
    assert!(
        report.after.jitter < report.before.jitter,
        "the correction must reduce the residual, {} to {}",
        report.before.jitter,
        report.after.jitter
    );
}

/// The restoration pipeline carries the time-base engine end to end: the
/// degraded capture runs through the whole restoration pass, the pipeline
/// report carries the engine's own outcome, and the same capture running
/// through the pass with the time-base stage gated off comes back further
/// from the clean source. The pipeline's own stabilizer is left at zero so
/// the time-base error stays for the engine to carry, and the two runs share
/// every other picture stage, so the difference between them is the engine
/// alone.
#[test]
fn the_restoration_pipeline_carries_the_time_base_engine_end_to_end() {
    let (mut on_clip, base) = degraded_clip(96, 64);
    let (mut off_clip, _) = degraded_clip(96, 64);
    let raw_error = mae(&on_clip.luma, &base);

    let mut settings = vhs_restore::Settings::default();
    // The pipeline's own stabilizer leaves the time-base error to the engine:
    // the engine inside the pass carries the whole correction.
    settings.picture.tracking = 0.0;
    let report = vhs_restore::restore(std::slice::from_mut(&mut on_clip), &settings, None)
        .expect("the pipeline must accept a capture");
    let on_error = mae(&on_clip.luma, &base);

    let mut bare = vhs_restore::Settings::default();
    bare.picture.tracking = 0.0;
    // Every time-base stage gated off: the engine still runs on the capture,
    // but it repairs nothing and records no measurement of the damage.
    bare.tbc.jitter_limit = 0.0;
    bare.tbc.head_switch = false;
    bare.tbc.head_switch_inpaint = false;
    bare.tbc.dropouts = false;
    bare.tbc.temporal_reference = false;
    bare.tbc.chroma_align = false;
    bare.tbc.crosstalk = false;
    let bare_report = vhs_restore::restore(std::slice::from_mut(&mut off_clip), &bare, None)
        .expect("the pipeline must accept a capture");
    let off_error = mae(&off_clip.luma, &base);

    assert!(
        raw_error > on_error,
        "the pipeline must raise the picture quality, {} to {}",
        raw_error,
        on_error
    );
    // The pipeline report carries the engine's own outcome.
    assert_eq!(report.tbc.frames, 1, "the engine must report on the capture");
    assert!(report.tbc.workers >= 1, "the engine must run on worker bands");
    // The engine inside the pipeline improves the picture past the run where
    // the engine is gated off: the two runs share every other stage.
    assert!(
        on_error < off_error,
        "the time-base stage inside the pipeline must improve the picture: {} -> {}",
        off_error,
        on_error
    );
    // The gated-off run carries no engine repair and no engine measurement:
    // every stage is off, so the report holds the untouched condition only.
    assert_eq!(bare_report.tbc.after.head_switch_lines, 0);
    assert_eq!(bare_report.tbc.after.dropouts, 0);
    assert_eq!(bare_report.tbc.after.chroma_delay, 0.0);
    assert_eq!(bare_report.tbc.after.jitter, 0.0);
    // The engine inside the pipeline measures the time-base error the picture
    // stages leave behind, and brings it and the chroma delay back down.
    assert!(
        report.tbc.before.jitter > 0.5,
        "the engine must measure the time-base error, got {}",
        report.tbc.before.jitter
    );
    assert!(
        report.tbc.after.jitter < report.tbc.before.jitter,
        "the engine must reduce the residual, {} to {}",
        report.tbc.before.jitter,
        report.tbc.after.jitter
    );
    assert!(
        report.tbc.before.chroma_delay > 1.0,
        "the engine must measure the chroma delay, got {}",
        report.tbc.before.chroma_delay
    );
    assert!(
        report.tbc.after.chroma_delay < report.tbc.before.chroma_delay,
        "the engine must reduce the chroma delay, {} to {}",
        report.tbc.before.chroma_delay,
        report.tbc.after.chroma_delay
    );
    // The refinement stage ran on the capture and measured the picture it
    // corrected: the stage's own measurements reach the report with the pass.
    assert!(
        report.tbc.after.refine_strips >= 1,
        "the refinement stage must run on the capture, got {} strips",
        report.tbc.after.refine_strips
    );
    // The gated-off run gates every stage, so no stage measurement is
    // recorded: the report carries the untouched condition only.
    assert_eq!(bare_report.tbc.after.refine_strips, 0);
    assert_eq!(bare_report.tbc.after.refine_confidence, 0.0);
    assert_eq!(bare_report.tbc.after.comb_backed_off, 0);
    assert_eq!(bare_report.tbc.after.combed_pixels, 0);
    assert_eq!(bare_report.tbc.after.crosstalk_removed, 0.0);
    assert_eq!(bare_report.tbc.after.dot_crawl_before, 0.0);
    assert_eq!(bare_report.tbc.after.dot_crawl_after, 0.0);
}