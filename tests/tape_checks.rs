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

#[path = "../src/vhs_tbc/comb.rs"]
mod comb;
#[path = "../src/vhs_tbc/line_refine.rs"]
mod line_refine;

use comb::Settings as CombSettings;
use line_refine::{FieldOrder, Settings as RefineSettings};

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
    (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64).sqrt()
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
    let cb: Vec<u8> = (0..cw * ch).map(|i| ((i % cw) * 4 % 256) as u8).collect();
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
    assert!(
        separated.chroma_metrics.backed_off,
        "the static chroma carries no crosstalk and must be carried through"
    );
    assert_eq!(
        separated.chroma_metrics.combed_pixels, 0,
        "the comb must take no detail from the clean chroma planes"
    );

    let before =
        comb::dot_crawl_energy(&tape, width, height, settings.subcarrier_period, &settings);
    let after = comb::dot_crawl_energy(
        &separated.luma,
        width,
        height,
        settings.subcarrier_period,
        &settings,
    );
    assert!(
        before > 0.0,
        "the simulated tape must carry dot-crawl energy"
    );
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
            let error = (separated.luma[y * width + x] as i32 - clean[y * width + x] as i32).abs();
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
            let error = (separated.luma[y * width + x] as i32 - clean[y * width + x] as i32).abs();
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
            .map(|x| (clean[y * width + x] as i32 - clean[(y - 1) * width + x] as i32) << 8)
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
    println!(
        "above floor = {}, worst a2 = {} at row {} x {}",
        above, worst.0, worst.1, worst.2
    );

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
            println!(
                "row {} nonzero_diffs = {} max_abs = {}",
                y, nonzero, max_abs
            );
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
    println!(
        "static confidences: min = {:.3}",
        measurement
            .confidence
            .iter()
            .cloned()
            .fold(f64::MAX, f64::min)
    );
    let seg_rms = (measurement
        .segment_offsets
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        / measurement.segment_offsets.len() as f64)
        .sqrt();
    println!("static segment_offset rms = {:.4}", seg_rms);
    for y in 0..height {
        let segs: Vec<f64> = (0..measurement.segments_per_line)
            .map(|s| measurement.segment_offsets[y * measurement.segments_per_line + s])
            .collect();
        if segs.iter().any(|v| v.abs() > 1e-9) {
            let row: Vec<String> = segs.iter().map(|v| format!("{:8.4}", v)).collect();
            println!(
                "static seg row {:2}: {}  conf = {:.3}",
                y,
                row.join(" "),
                measurement.confidence[y]
            );
        }
    }
    let refined_static = line_refine::refine(
        &clean,
        width,
        height,
        &downsample(&clean, width, height),
        &downsample(&clean, width, height),
        cw,
        ch,
        &settings,
    );
    println!(
        "static refined luma mae = {}",
        mae(&refined_static.luma, &clean)
    );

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
        measurement
            .confidence
            .iter()
            .cloned()
            .fold(f64::MAX, f64::min)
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
            y, measurement.confidence[y], measurement.line_offsets[y], expected, err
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

/// An interlaced capture is corrected field by field. Both field orders must
/// drop the line-jitter std-dev strictly on a jittered capture, and every
/// layout must answer the enum's documented interlaced question.
#[test]
fn interlaced_captures_are_corrected_field_by_field() {
    let width = 128usize;
    let height = 96usize;
    let clean = striped(width, height, 220, 40, Some((20, 4, 200)));
    let tape = jittered(width, height, &clean, 3.0);
    let cw = width / 2;
    let ch = height / 2;
    let cb = downsample(&clean, width, height);
    let cr = downsample(&clean, width, height);

    assert!(FieldOrder::TopFieldFirst.interlaced());
    assert!(FieldOrder::BottomFieldFirst.interlaced());
    assert!(!FieldOrder::Progressive.interlaced());
    assert!(!FieldOrder::Unknown.interlaced());

    for order in [FieldOrder::TopFieldFirst, FieldOrder::BottomFieldFirst] {
        let settings = RefineSettings {
            field_order: order,
            ..Default::default()
        };
        let measurement = line_refine::measure(&tape, width, height, &settings);
        let before_std = std_dev(&measurement.line_offsets);
        let refined = line_refine::refine(&tape, width, height, &cb, &cr, cw, ch, &settings);
        let residual = line_refine::measure(&refined.luma, width, height, &settings);
        let after_std = std_dev(&residual.line_offsets);
        assert!(
            before_std > 0.5,
            "{order:?}: the measurement must see the jitter: {}",
            before_std
        );
        assert!(
            after_std < before_std,
            "{order:?}: the line-jitter std-dev must drop strictly: {} -> {}",
            after_std,
            before_std
        );
    }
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
    assert_eq!(
        separated.luma, clean,
        "the luma must pass through bit for bit"
    );
    assert_eq!(
        separated.cb, cb,
        "the Cb plane must pass through bit for bit"
    );
    assert_eq!(
        separated.cr, cr,
        "the Cr plane must pass through bit for bit"
    );
    assert!(
        separated.luma_crosstalk.iter().all(|&v| v == 128),
        "the crosstalk plane must hold nothing but the centre value"
    );

    let energy =
        comb::dot_crawl_energy(&clean, width, height, settings.subcarrier_period, &settings);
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

    assert_eq!(
        narrow.luma, wide.luma,
        "the strip budget must not change a luma byte"
    );
    assert_eq!(
        narrow.cb, wide.cb,
        "the strip budget must not change a Cb byte"
    );
    assert_eq!(
        narrow.cr, wide.cr,
        "the strip budget must not change a Cr byte"
    );
    assert!(
        (narrow.metrics.jitter_before - wide.metrics.jitter_before).abs() < 1e-12
            && (narrow.metrics.jitter_after - wide.metrics.jitter_after).abs() < 1e-12
            && (narrow.metrics.jitter_peak_before - wide.metrics.jitter_peak_before).abs() < 1e-12
            && (narrow.metrics.jitter_peak_after - wide.metrics.jitter_peak_after).abs() < 1e-12
            && (narrow.metrics.chroma_misalignment_before
                - wide.metrics.chroma_misalignment_before)
                .abs()
                < 1e-12
            && (narrow.metrics.chroma_misalignment_after - wide.metrics.chroma_misalignment_after)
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
    // shift moves the picture left. Every row carries it — one resample_line
    // over the whole plane would fill only the first row, and the metric
    // averages the reading over every row of the picture.
    let mut cb = vec![0u8; cw * ch];
    for r in 0..ch {
        line_refine::resample_line(
            &reference[r * cw..(r + 1) * cw],
            cw,
            384,
            &mut cb[r * cw..(r + 1) * cw],
        );
    }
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
    assert_eq!(
        separated.luma, tape,
        "the frame must pass through bit for bit"
    );
    assert_eq!(
        separated.cb, cb,
        "the Cb plane must pass through bit for bit"
    );
    assert_eq!(
        separated.cr, cr,
        "the Cr plane must pass through bit for bit"
    );
    assert!(
        separated.luma_crosstalk.iter().all(|&v| v == 128),
        "the crosstalk plane must hold nothing but the centre value"
    );
}
