//! VHS capture calibration engine.
//!
//! Three measurement stages run over the 8-bit 4:2:0 planar pictures of a
//! capture, and the corrections they measure are applied back to the
//! pictures:
//!
//! 1. Head-switching border detection. The head switch at a field join
//!    leaves a band of wide-band noise at a picture edge. The band is
//!    detected from per-line horizontal energy against the quiet floor of
//!    the picture middle, on the average of the whole capture, so one busy
//!    line cannot fake a band and a grainy picture does not read as one.
//!    The detected rows are cropped away when asked for.
//! 2. IRE black and white level calibration. The black and white anchors
//!    of the luma distribution are measured by percentile, reported in IRE
//!    under the signal convention the capture follows, and a linear
//!    correction is computed that restores them to the convention's black
//!    and reference white. Crushed blacks and clipped whites are measured
//!    alongside.
//! 3. Chroma phase and delay auto-alignment. The chroma planes are matched
//!    against a colour bar reference for the phase error, against the luma
//!    detail they carry for the horizontal delay, and their mean drift from
//!    neutral is measured. The correction shifts the chroma by the measured
//!    delay, rotates the phase error back out and removes the drift.
//!
//! The stages measure independently: the border report never depends on the
//! level correction and the chroma alignment never depends on the border,
//! so each can be switched off on its own. The correction is a pure
//! function of the measurement: the same pictures always calibrate to the
//! same numbers and the same corrected bytes.
//!
//! Everything is plain Rust over byte planes: no pointer, no unsafe, no
//! third-party runtime. The command line entry reads and writes files
//! through the standard library only.

pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------- picture

/// One decoded tape picture in 8-bit 4:2:0 planar layout.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
}

impl Picture {
    /// A neutral grey picture. Geometry must be even and at least 2 by 2.
    pub fn new(width: usize, height: usize) -> Self {
        assert!(
            width >= 2 && height >= 2 && width % 2 == 0 && height % 2 == 0,
            "Tape pictures use even 4:2:0 geometry"
        );
        let cplane = (width / 2) * (height / 2);
        Self {
            width,
            height,
            luma: vec![16; width * height],
            cb: vec![128; cplane],
            cr: vec![128; cplane],
        }
    }
    pub fn chroma_width(&self) -> usize {
        self.width / 2
    }
    pub fn chroma_height(&self) -> usize {
        self.height / 2
    }
    pub fn luma_index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }
    pub fn chroma_index(&self, x: usize, y: usize) -> usize {
        y * self.chroma_width() + x
    }
}

// ---------------------------------------------------------------- signal levels

/// The signal convention a capture follows: which code values carry blanking
/// and reference white, and the setup pedestal the recording standard puts
/// under black. IRE runs from blanking at 0 to reference white at 100.
#[derive(Clone, Copy, Debug)]
pub struct Levels {
    /// Code value of blanking, 0 IRE.
    pub blanking_code: f64,
    /// Code value of reference white, 100 IRE.
    pub white_code: f64,
    /// Setup pedestal under black, in IRE.
    pub setup_ire: f64,
}

impl Levels {
    /// Broadcast legal range: 16 blanking, 235 reference white.
    pub fn legal(setup_ire: f64) -> Self {
        Self {
            blanking_code: 16.0,
            white_code: 235.0,
            setup_ire,
        }
    }
    /// Full range: 0 blanking, 255 reference white.
    pub fn full_range(setup_ire: f64) -> Self {
        Self {
            blanking_code: 0.0,
            white_code: 255.0,
            setup_ire,
        }
    }
    /// The IRE value a code value carries under this convention.
    pub fn code_to_ire(&self, code: f64) -> f64 {
        (code - self.blanking_code) * 100.0 / (self.white_code - self.blanking_code)
    }
    /// The code value an IRE value carries under this convention.
    pub fn ire_to_code(&self, ire: f64) -> f64 {
        self.blanking_code + ire * (self.white_code - self.blanking_code) / 100.0
    }
    /// The code value of the black level under this convention.
    pub fn black_code(&self) -> f64 {
        self.ire_to_code(self.setup_ire)
    }
}

// ---------------------------------------------------------------- settings

/// Settings for one calibration pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Measure the head-switching border at the picture edges.
    pub border: bool,
    /// Signal convention the capture follows.
    pub levels: Levels,
    /// Percentile of the luma distribution taken as the black anchor.
    pub black_percentile: f64,
    /// Percentile of the luma distribution taken as the white anchor.
    pub white_percentile: f64,
    /// Energy ratio a border line must reach against the quiet floor.
    pub border_energy_ratio: f64,
    /// Deepest head-switching band accepted per edge, in lines.
    pub border_max_lines: usize,
    /// Shallowest band accepted per edge, in lines.
    pub border_min_lines: usize,
    /// Smallest confidence a detected border must carry.
    pub border_min_confidence: f64,
    /// Measure the chroma phase error against a reference picture.
    pub chroma_phase: bool,
    /// Measure the chroma delay against the luma detail.
    pub chroma_delay: bool,
    /// Measure the chroma mean drift from neutral.
    pub chroma_dc: bool,
    /// Largest delay searched on either side, in chroma samples.
    pub chroma_delay_limit: usize,
    /// Smallest chroma magnitude a phase sample must carry on either side.
    pub phase_min_magnitude: f64,
    /// Smallest number of phase samples the measurement will lock on.
    pub phase_min_samples: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            border: true,
            levels: Levels::legal(7.5),
            black_percentile: 0.005,
            white_percentile: 0.995,
            border_energy_ratio: 2.0,
            border_max_lines: 16,
            border_min_lines: 2,
            border_min_confidence: 0.25,
            chroma_phase: true,
            chroma_delay: true,
            chroma_dc: true,
            chroma_delay_limit: 4,
            phase_min_magnitude: 8.0,
            phase_min_samples: 32,
        }
    }
}

impl Settings {
    fn validate(&self) -> R<()> {
        if !(self.black_percentile > 0.0 && self.black_percentile < 1.0) {
            return Err("The black percentile must sit between 0 and 1".into());
        }
        if !(self.white_percentile > 0.0 && self.white_percentile < 1.0) {
            return Err("The white percentile must sit between 0 and 1".into());
        }
        if self.black_percentile >= self.white_percentile {
            return Err("The black percentile must sit below the white percentile".into());
        }
        if self.border_energy_ratio <= 1.0 {
            return Err("The border energy ratio must be above 1".into());
        }
        if self.border_max_lines < self.border_min_lines {
            return Err("The border line cap must reach the border line floor".into());
        }
        if !(self.border_min_confidence >= 0.0 && self.border_min_confidence <= 1.0) {
            return Err("The border confidence floor must sit between 0 and 1".into());
        }
        if self.chroma_delay_limit < 1 {
            return Err("The chroma delay limit must be at least one sample".into());
        }
        if self.phase_min_magnitude <= 0.0 {
            return Err("The phase magnitude floor must be above zero".into());
        }
        if self.phase_min_samples < 1 {
            return Err("The phase sample floor must be at least one".into());
        }
        if self.levels.white_code <= self.levels.blanking_code {
            return Err("The reference white must sit above blanking".into());
        }
        if !(self.levels.setup_ire >= 0.0 && self.levels.setup_ire <= 100.0) {
            return Err("The setup must sit between 0 and 100 IRE".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- report

/// The head-switching border measured at the picture edges.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BorderReport {
    /// True when a band was found on at least one edge.
    pub found: bool,
    /// Band lines at the top edge.
    pub top_lines: usize,
    /// Band lines at the bottom edge.
    pub bottom_lines: usize,
    /// Mean horizontal energy inside the top band.
    pub top_energy: f64,
    /// Mean horizontal energy inside the bottom band.
    pub bottom_energy: f64,
    /// Quiet floor of the picture middle, the same energy measure.
    pub floor: f64,
    /// Confidence in the measurement, 0 to 1.
    pub confidence: f64,
}

/// The black and white levels measured on the luma plane, and the linear
/// correction that restores them to the signal convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelReport {
    /// Measured black anchor, code values.
    pub black_code: f64,
    /// Measured white anchor, code values.
    pub white_code: f64,
    /// The black anchor in IRE under the capture convention.
    pub black_ire: f64,
    /// The white anchor in IRE under the capture convention.
    pub white_ire: f64,
    /// The setup the convention expects under black, in IRE.
    pub setup_ire: f64,
    /// Share of luma samples sitting on the lowest code value.
    pub crushed_blacks: f64,
    /// Share of luma samples sitting on the highest code value.
    pub clipped_whites: f64,
    /// Luma correction slope: out = slope * in + intercept.
    pub slope: f64,
    /// Luma correction intercept, code values.
    pub intercept: f64,
}

/// The chroma alignment measured on the chroma planes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChromaReport {
    /// Mean Cb drift from neutral, code values.
    pub cb_drift: f64,
    /// Mean Cr drift from neutral, code values.
    pub cr_drift: f64,
    /// Chroma phase error, degrees. Positive rotates the chroma vector.
    pub phase_error_deg: f64,
    /// True when the phase measurement locked on enough samples.
    pub phase_locked: bool,
    /// Chroma samples the phase measurement stood on.
    pub phase_samples: usize,
    /// Chroma delay against the luma detail, chroma samples. Positive
    /// means the chroma detail lags the luma detail.
    pub delay_samples: f64,
    /// Sharpness of the delay correlation peak, 0 to 1.
    pub delay_confidence: f64,
}

/// The full calibration of one capture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    /// The head-switching border at the picture edges.
    pub border: BorderReport,
    /// The black and white levels of the luma plane.
    pub levels: LevelReport,
    /// The chroma alignment of the chroma planes.
    pub chroma: ChromaReport,
}

// ---------------------------------------------------------------- reference

/// A seven bar colour reference at 75 percent amplitude: white, yellow,
/// cyan, green, magenta, red, blue. Each colour is scaled toward black,
/// which keeps every hue angle and puts white at 75 percent. The reference
/// the phase measurement compares a bars capture against.
pub fn bars(width: usize, height: usize) -> Picture {
    let mut out = Picture::new(width, height);
    // The bar colours at full amplitude, in order.
    let colours = [
        (1.0f64, 1.0, 1.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ];
    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = colours[x * colours.len() / width];
            let luma = luma_code(r * 0.75, g * 0.75, b * 0.75);
            let i = out.luma_index(x, y);
            out.luma[i] = luma;
        }
    }
    let cw = out.chroma_width();
    let ch = out.chroma_height();
    for cy in 0..ch {
        for cx in 0..cw {
            // A chroma sample carries the colour of the luma columns it
            // covers.
            let (r, g, b) = colours[(cx * 2) * colours.len() / width];
            let (r, g, b) = (r * 0.75, g * 0.75, b * 0.75);
            let y_prime = 0.299 * r + 0.587 * g + 0.114 * b;
            // The chroma deviation scales with the amplitude; the hue angle
            // does not move.
            let cb = (128.0 + 0.75 * (b - y_prime) * 126.41)
                .round()
                .clamp(0.0, 255.0) as u8;
            let cr = (128.0 + 0.75 * (r - y_prime) * 159.77)
                .round()
                .clamp(0.0, 255.0) as u8;
            let i = out.chroma_index(cx, cy);
            out.cb[i] = cb;
            out.cr[i] = cr;
        }
    }
    out
}

/// The legal range luma code value of one colour at the given amplitude.
fn luma_code(r: f64, g: f64, b: f64) -> u8 {
    (16.0 + 219.0 * (0.299 * r + 0.587 * g + 0.114 * b))
        .round()
        .clamp(0.0, 255.0) as u8
}

// ---------------------------------------------------------------- measurement

/// Measure usable logical CPU parallelism for bounded calibration work,
/// clamped to the independent work unit count to avoid oversubscription.
fn calibration_workers(units: usize, override_workers: Option<usize>) -> usize {
    let max_units = units.max(1);
    let cores = override_workers
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
        .max(1);
    cores.min(max_units)
}

/// Run `work(first_row, last_row)` over disjoint row bands `[first_row, last_row)`
/// concurrently across up to `workers` threads, returning band results in exact
/// row order so callers reduce deterministically.
fn banded_rows<T: Send>(
    rows: usize,
    workers: usize,
    work: &(dyn Fn(usize, usize) -> T + Sync),
) -> R<Vec<T>> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    let active = workers.clamp(1, rows);
    if active <= 1 {
        return Ok(vec![work(0, rows)]);
    }
    let chunk = rows.div_ceil(active);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(active);
        let mut first = 0usize;
        while first < rows {
            let last = (first + chunk).min(rows);
            handles.push(scope.spawn(move || work(first, last)));
            first = last;
        }
        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            results.push(
                handle
                    .join()
                    .map_err(|_| "Calibration worker panicked".to_string())?,
            );
        }
        Ok(results)
    })
}

/// Row energy: the mean absolute horizontal difference of every line, the
/// measure the border detector compares a band against. Head-switching
/// noise is wide-band, so its lines carry far more of it than picture
/// content does.
fn row_energy_banded(picture: &Picture, workers: usize) -> R<Vec<f64>> {
    let w = picture.width;
    let h = picture.height;
    let denom = (w - 1) as f64;
    let bands = banded_rows(h, workers, &|first, last| {
        let mut partial = Vec::with_capacity(last - first);
        for y in first..last {
            let mut sum = 0f64;
            let row = y * w;
            for x in 0..w - 1 {
                sum += (picture.luma[row + x + 1] as f64 - picture.luma[row + x] as f64).abs();
            }
            partial.push(sum / denom);
        }
        partial
    })?;
    let mut out = Vec::with_capacity(h);
    for band in bands {
        out.extend(band);
    }
    Ok(out)
}

/// Scan inward from one edge while the lines stay above the threshold, up
/// to the cap. Returns the band depth and the mean energy of the band.
fn scan_edge(profile: &[f64], threshold: f64, cap: usize, from_bottom: bool) -> (usize, f64) {
    let n = profile.len();
    let mut lines = 0usize;
    let mut energy = 0f64;
    while lines < cap {
        let y = if from_bottom { n - 1 - lines } else { lines };
        if profile[y] > threshold {
            lines += 1;
            energy += profile[y];
        } else {
            break;
        }
    }
    (
        lines,
        if lines > 0 {
            energy / lines as f64
        } else {
            0.0
        },
    )
}

/// Detect the head-switching band on the average energy profile of the
/// capture. Noise is stationary from picture to picture while picture
/// content moves, so the average is what the band and the content separate
/// on. An edge is kept only when it carries at least the minimum lines and
/// clears the minimum confidence; the confidence measures how far the band
/// ratio clears the acceptance ratio.
fn detect_border(profiles: &[Vec<f64>], settings: &Settings) -> BorderReport {
    let h = profiles[0].len();
    let count = profiles.len() as f64;
    let mut profile = vec![0f64; h];
    for p in profiles {
        for (i, v) in p.iter().enumerate() {
            profile[i] += v / count;
        }
    }
    // The quiet floor: the median energy of the picture middle, where no
    // band reaches.
    let margin = h / 5;
    let middle: &[f64] = if h >= 8 && margin > 0 {
        &profile[margin..h - margin]
    } else {
        &profile[..]
    };
    let mut sorted = middle.to_vec();
    sorted.sort_by(f64::total_cmp);
    let floor = sorted[sorted.len() / 2];
    let mut report = BorderReport {
        floor,
        ..Default::default()
    };
    if !(floor > 0.0) {
        return report;
    }
    let threshold = floor * settings.border_energy_ratio;
    let (top_lines, top_energy) = scan_edge(&profile, threshold, settings.border_max_lines, false);
    let (bottom_lines, bottom_energy) =
        scan_edge(&profile, threshold, settings.border_max_lines, true);
    report.top_lines = top_lines;
    report.top_energy = top_energy;
    report.bottom_lines = bottom_lines;
    report.bottom_energy = bottom_energy;
    // The confidence of one edge: how far its band ratio clears the
    // acceptance ratio, on a 0 to 1 scale.
    let confidence = |energy: f64| {
        let ratio = energy / report.floor;
        ((ratio - settings.border_energy_ratio) / settings.border_energy_ratio).clamp(0.0, 1.0)
    };
    let top_kept = top_lines >= settings.border_min_lines
        && confidence(report.top_energy) >= settings.border_min_confidence;
    let bottom_kept = bottom_lines >= settings.border_min_lines
        && confidence(report.bottom_energy) >= settings.border_min_confidence;
    if !top_kept && !bottom_kept {
        report.top_lines = 0;
        report.top_energy = 0.0;
        report.bottom_lines = 0;
        report.bottom_energy = 0.0;
        return report;
    }
    let kept: Vec<f64> = [
        top_kept.then(|| confidence(report.top_energy)),
        bottom_kept.then(|| confidence(report.bottom_energy)),
    ]
    .into_iter()
    .flatten()
    .collect();
    report.found = true;
    report.confidence = kept.into_iter().fold(f64::MAX, f64::min);
    if !top_kept {
        report.top_lines = 0;
        report.top_energy = 0.0;
    }
    if !bottom_kept {
        report.bottom_lines = 0;
        report.bottom_energy = 0.0;
    }
    report
}

/// The code value at a percentile of a histogram, with linear interpolation
/// inside the crossing bin.
fn percentile_value(hist: &[u64; 256], total: u64, percentile: f64) -> f64 {
    let target = percentile.clamp(0.0, 1.0) * total as f64;
    let mut cum = 0f64;
    for (value, &count) in hist.iter().enumerate() {
        let c = count as f64;
        if c > 0.0 && cum + c >= target {
            let need = target - cum;
            return value as f64 + (need / c).clamp(0.0, 1.0);
        }
        cum += c;
    }
    255.0
}

/// Run `work` over disjoint banded chunks of the pictures concurrently across
/// up to `workers` threads. Every worker is spawned before joining so picture
/// bands execute in parallel, and partial results come back in picture order
/// so the caller's reduction is deterministic.
fn banded<T: Send>(
    pictures: &[Picture],
    workers: usize,
    work: &(dyn Fn(&[Picture]) -> T + Sync),
) -> R<Vec<T>> {
    let count = pictures.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let active = workers.clamp(1, count);
    if active <= 1 {
        return Ok(vec![work(pictures)]);
    }
    let chunk_size = count.div_ceil(active);
    std::thread::scope(|scope| {
        let handles: Vec<_> = pictures
            .chunks(chunk_size)
            .map(|chunk| scope.spawn(move || work(chunk)))
            .collect();
        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            results.push(
                handle
                    .join()
                    .map_err(|_| "Calibration worker panicked".to_string())?,
            );
        }
        Ok(results)
    })
}

/// Measure the black and white anchors of the luma distribution and the
/// linear correction that restores them to the signal convention: the
/// measured black maps onto the convention's black level and the measured
/// white onto the convention's reference white.
fn measure_levels(pictures: &[Picture], settings: &Settings, workers: usize) -> R<LevelReport> {
    // Exact integer histograms commute across bands, so picture-banded and
    // row-banded execution (including single-picture input) yield identical
    // counts regardless of worker count.
    let mut hist = [0u64; 256];
    let mut total = 0u64;
    if pictures.len() >= workers && workers > 1 {
        let bands = banded(pictures, workers, &|chunk| {
            let mut local = [0u64; 256];
            let mut count = 0u64;
            for picture in chunk {
                for &v in &picture.luma {
                    local[v as usize] += 1;
                    count += 1;
                }
            }
            (local, count)
        })?;
        for (band_hist, band_total) in bands {
            for (slot, &count) in band_hist.iter().enumerate() {
                hist[slot] += count;
            }
            total += band_total;
        }
    } else {
        for picture in pictures {
            let w = picture.width;
            let bands = banded_rows(picture.height, workers, &|first, last| {
                let mut local = [0u64; 256];
                let mut count = 0u64;
                for &v in &picture.luma[first * w..last * w] {
                    local[v as usize] += 1;
                    count += 1;
                }
                (local, count)
            })?;
            for (band_hist, band_total) in bands {
                for (slot, &count) in band_hist.iter().enumerate() {
                    hist[slot] += count;
                }
                total += band_total;
            }
        }
    }
    if total == 0 {
        return Err("The capture holds no luma samples".into());
    }
    let black = percentile_value(&hist, total, settings.black_percentile);
    let white = percentile_value(&hist, total, settings.white_percentile);
    if white - black < 4.0 {
        return Err(format!(
            "The luma distribution is too flat to calibrate: black {black:.1}, white {white:.1}"
        ));
    }
    let levels = &settings.levels;
    let target_black = levels.black_code();
    let target_white = levels.white_code;
    let slope = (target_white - target_black) / (white - black);
    Ok(LevelReport {
        black_code: black,
        white_code: white,
        black_ire: levels.code_to_ire(black),
        white_ire: levels.code_to_ire(white),
        setup_ire: levels.setup_ire,
        crushed_blacks: hist[0] as f64 / total as f64,
        clipped_whites: hist[255] as f64 / total as f64,
        slope,
        intercept: target_black - slope * black,
    })
}

/// Measure the mean drift of the chroma planes from neutral.
fn measure_chroma_dc(pictures: &[Picture], workers: usize) -> R<(f64, f64)> {
    // Exact integer plane sums accumulate across picture or row bands, so
    // single-picture and multi-picture runs produce identical drifts for any
    // worker count.
    let mut cb_sum = 0u64;
    let mut cr_sum = 0u64;
    let mut samples = 0u64;
    if pictures.len() >= workers && workers > 1 {
        let bands = banded(pictures, workers, &|chunk| {
            let mut local_cb = 0u64;
            let mut local_cr = 0u64;
            let mut local_n = 0u64;
            for picture in chunk {
                for &v in &picture.cb {
                    local_cb += v as u64;
                    local_n += 1;
                }
                for &v in &picture.cr {
                    local_cr += v as u64;
                }
            }
            (local_cb, local_cr, local_n)
        })?;
        for (band_cb, band_cr, band_samples) in bands {
            cb_sum += band_cb;
            cr_sum += band_cr;
            samples += band_samples;
        }
    } else {
        for picture in pictures {
            let cw = picture.chroma_width();
            let ch = picture.chroma_height();
            let bands = banded_rows(ch, workers, &|first, last| {
                let mut local_cb = 0u64;
                let mut local_cr = 0u64;
                let mut local_n = 0u64;
                for &v in &picture.cb[first * cw..last * cw] {
                    local_cb += v as u64;
                    local_n += 1;
                }
                for &v in &picture.cr[first * cw..last * cw] {
                    local_cr += v as u64;
                }
                (local_cb, local_cr, local_n)
            })?;
            for (band_cb, band_cr, band_samples) in bands {
                cb_sum += band_cb;
                cr_sum += band_cr;
                samples += band_samples;
            }
        }
    }
    if samples == 0 {
        return Ok((0.0, 0.0));
    }
    let denom = samples as f64;
    Ok((cb_sum as f64 / denom - 128.0, cr_sum as f64 / denom - 128.0))
}

/// Accumulate circular phase sums over chroma row `cy` of `picture` against
/// `reference`. Reducing per-row sums in strict `(picture, row)` order makes
/// floating-point accumulation bit-identical across any worker count.
fn chroma_phase_row(
    picture: &Picture,
    reference: &Picture,
    cy: usize,
    settings: &Settings,
) -> (f64, f64, f64, usize) {
    let cw = picture.chroma_width();
    let mut sin_sum = 0f64;
    let mut cos_sum = 0f64;
    let mut weight = 0f64;
    let mut samples = 0usize;
    let row = cy * cw;
    for cx in 0..cw {
        let i = row + cx;
        let u = picture.cb[i] as f64 - 128.0;
        let v = picture.cr[i] as f64 - 128.0;
        let ru = reference.cb[i] as f64 - 128.0;
        let rv = reference.cr[i] as f64 - 128.0;
        let m = u.hypot(v);
        let rm = ru.hypot(rv);
        if m < settings.phase_min_magnitude || rm < settings.phase_min_magnitude {
            continue;
        }
        let w = m.min(rm);
        let theta = v.atan2(u) - rv.atan2(ru);
        sin_sum += w * theta.sin();
        cos_sum += w * theta.cos();
        weight += w;
        samples += 1;
    }
    (sin_sum, cos_sum, weight, samples)
}

/// Measure the chroma phase error against a reference picture. Every pixel
/// whose chroma carries on both sides contributes the angle difference
/// between the measured and the reference chroma vector, weighted by the
/// weaker of the two magnitudes; the phase error is the circular mean of
/// those differences.
fn measure_chroma_phase(
    pictures: &[Picture],
    reference: &Picture,
    settings: &Settings,
    workers: usize,
) -> R<(f64, bool, usize)> {
    // Per-row partial sums are reduced sequentially in `(picture, row)` order
    // so single-picture and multi-picture runs are deterministic and
    // bit-identical across worker counts.
    let mut sin_sum = 0f64;
    let mut cos_sum = 0f64;
    let mut weight = 0f64;
    let mut samples = 0usize;
    if pictures.len() >= workers && workers > 1 {
        let bands = banded(pictures, workers, &|chunk| {
            let mut per_pic = Vec::with_capacity(chunk.len());
            for picture in chunk {
                let mut rows = Vec::with_capacity(picture.chroma_height());
                for cy in 0..picture.chroma_height() {
                    rows.push(chroma_phase_row(picture, reference, cy, settings));
                }
                per_pic.push(rows);
            }
            per_pic
        })?;
        for band in bands {
            for rows in band {
                for (row_sin, row_cos, row_weight, row_samples) in rows {
                    sin_sum += row_sin;
                    cos_sum += row_cos;
                    weight += row_weight;
                    samples += row_samples;
                }
            }
        }
    } else {
        for picture in pictures {
            let ch = picture.chroma_height();
            let bands = banded_rows(ch, workers, &|first, last| {
                let mut rows = Vec::with_capacity(last - first);
                for cy in first..last {
                    rows.push(chroma_phase_row(picture, reference, cy, settings));
                }
                rows
            })?;
            for rows in bands {
                for (row_sin, row_cos, row_weight, row_samples) in rows {
                    sin_sum += row_sin;
                    cos_sum += row_cos;
                    weight += row_weight;
                    samples += row_samples;
                }
            }
        }
    }
    if samples < settings.phase_min_samples || weight <= 0.0 {
        return Ok((0.0, false, samples));
    }
    Ok((sin_sum.atan2(cos_sum).to_degrees(), true, samples))
}

/// Measure the horizontal delay between the chroma detail and the luma
/// detail it carries. The luma gradient energy is aggregated down to chroma
/// columns and correlated against the chroma gradient energy over the whole
/// capture; the shift that maximises the normalised correlation is refined
/// to subpixel accuracy by a parabola through the peak, clamped to half a
/// sample. Positive means the chroma detail lags the luma detail.
fn measure_chroma_delay(
    pictures: &[Picture],
    settings: &Settings,
    workers: usize,
) -> R<(f64, f64)> {
    let cw = pictures[0].chroma_width();
    let ch = pictures[0].chroma_height();
    if cw < 4 || ch < 2 {
        return Ok((0.0, 0.0));
    }
    let n = cw - 1;
    // Exact integer column gradient sums accumulate across picture or row
    // bands, so single-picture and multi-picture runs are bit-identical for
    // any worker count.
    let mut y_detail_u = vec![0u64; n];
    let mut c_detail_u = vec![0u64; n];
    let mut c_total_u = 0u64;
    if pictures.len() >= workers && workers > 1 {
        let bands = banded(pictures, workers, &|chunk| {
            let mut local_y = vec![0u64; n];
            let mut local_c = vec![0u64; n];
            let mut local_total = 0u64;
            for picture in chunk {
                let w = picture.width;
                let h = picture.height;
                let mut grad = vec![0u64; w - 1];
                for y in 0..h {
                    let row = y * w;
                    for x in 0..w - 1 {
                        grad[x] += (picture.luma[row + x + 1] as i32 - picture.luma[row + x] as i32)
                            .unsigned_abs() as u64;
                    }
                }
                for cx in 0..n {
                    local_y[cx] += grad[2 * cx] + grad[2 * cx + 1];
                }
                for cy in 0..ch {
                    let row = cy * cw;
                    for cx in 0..n {
                        let d = (picture.cb[row + cx + 1] as i32 - picture.cb[row + cx] as i32)
                            .unsigned_abs() as u64
                            + (picture.cr[row + cx + 1] as i32 - picture.cr[row + cx] as i32)
                                .unsigned_abs() as u64;
                        local_c[cx] += d;
                        local_total += d;
                    }
                }
            }
            (local_y, local_c, local_total)
        })?;
        for (band_y, band_c, band_total) in bands {
            for cx in 0..n {
                y_detail_u[cx] += band_y[cx];
                c_detail_u[cx] += band_c[cx];
            }
            c_total_u += band_total;
        }
    } else {
        for picture in pictures {
            let w = picture.width;
            let h = picture.height;
            let luma_bands = banded_rows(h, workers, &|first, last| {
                let mut grad = vec![0u64; w - 1];
                for y in first..last {
                    let row = y * w;
                    for x in 0..w - 1 {
                        grad[x] += (picture.luma[row + x + 1] as i32 - picture.luma[row + x] as i32)
                            .unsigned_abs() as u64;
                    }
                }
                let mut local_y = vec![0u64; n];
                for cx in 0..n {
                    local_y[cx] = grad[2 * cx] + grad[2 * cx + 1];
                }
                local_y
            })?;
            for band_y in luma_bands {
                for cx in 0..n {
                    y_detail_u[cx] += band_y[cx];
                }
            }
            let chroma_bands = banded_rows(ch, workers, &|first, last| {
                let mut local_c = vec![0u64; n];
                let mut local_total = 0u64;
                for cy in first..last {
                    let row = cy * cw;
                    for cx in 0..n {
                        let d = (picture.cb[row + cx + 1] as i32 - picture.cb[row + cx] as i32)
                            .unsigned_abs() as u64
                            + (picture.cr[row + cx + 1] as i32 - picture.cr[row + cx] as i32)
                                .unsigned_abs() as u64;
                        local_c[cx] += d;
                        local_total += d;
                    }
                }
                (local_c, local_total)
            })?;
            for (band_c, band_total) in chroma_bands {
                for cx in 0..n {
                    c_detail_u[cx] += band_c[cx];
                }
                c_total_u += band_total;
            }
        }
    }
    if c_total_u == 0 {
        // A neutral chroma carries no detail to align.
        return Ok((0.0, 0.0));
    }
    let y_detail: Vec<f64> = y_detail_u.into_iter().map(|v| v as f64).collect();
    let c_detail: Vec<f64> = c_detail_u.into_iter().map(|v| v as f64).collect();
    let limit = settings.chroma_delay_limit.min(n.saturating_sub(1).max(1));
    let slots = 2 * limit + 1;
    let mut curve = vec![0f64; slots];
    let mut norm_c = 0f64;
    for &v in &c_detail {
        norm_c += v * v;
    }
    for slot in 0..slots {
        let s = slot as i32 - limit as i32;
        let mut num = 0f64;
        let mut norm_y = 0f64;
        for x in 0..n {
            let xs = x as i32 + s;
            if xs < 0 || xs as usize >= n {
                continue;
            }
            num += c_detail[x] * y_detail[xs as usize];
            norm_y += y_detail[xs as usize] * y_detail[xs as usize];
        }
        let denom = (norm_c * norm_y).sqrt();
        curve[slot] = if denom > 0.0 { num / denom } else { 0.0 };
    }
    let mut best = 0usize;
    for slot in 1..slots {
        if curve[slot] > curve[best] {
            best = slot;
        }
    }
    let mut delay = -(best as i32 - limit as i32) as f64;
    let confidence = curve[best].clamp(0.0, 1.0);
    if best > 0 && best + 1 < slots {
        let y0 = curve[best - 1];
        let y1 = curve[best];
        let y2 = curve[best + 1];
        let denominator = y0 - 2.0 * y1 + y2;
        if denominator < 0.0 {
            // Subpixel refinement of the peak, clamped to half a sample so
            // the correction never outruns the sample spacing.
            let offset = (0.5 * (y0 - y2) / denominator).clamp(-0.5, 0.5);
            delay -= offset;
        }
    }
    Ok((delay, confidence))
}

/// Measure the head-switching border, the black and white levels and the
/// chroma alignment of a capture. The reference is the colour bar picture
/// the phase measurement compares against; None leaves the phase
/// measurement unlocked.
pub fn measure(
    pictures: &[Picture],
    settings: &Settings,
    reference: Option<&Picture>,
) -> R<Calibration> {
    measure_with_workers(pictures, settings, reference, None)
}

fn measure_with_workers(
    pictures: &[Picture],
    settings: &Settings,
    reference: Option<&Picture>,
    override_workers: Option<usize>,
) -> R<Calibration> {
    settings.validate()?;
    let Some(first) = pictures.first() else {
        return Err("The capture holds no pictures".into());
    };
    for picture in pictures {
        if picture.width != first.width || picture.height != first.height {
            return Err("Every picture of a capture shares one geometry".into());
        }
    }
    if let Some(reference) = reference {
        if reference.width != first.width || reference.height != first.height {
            return Err("The reference picture must share the capture geometry".into());
        }
    }
    let workers = calibration_workers(first.height.max(pictures.len()), override_workers);
    let border = if settings.border {
        let profiles: Vec<Vec<f64>> = if pictures.len() >= workers && workers > 1 {
            let bands = banded(pictures, workers, &|chunk| {
                chunk
                    .iter()
                    .map(|p| row_energy_banded(p, 1))
                    .collect::<R<Vec<Vec<f64>>>>()
            })?;
            let mut out = Vec::with_capacity(pictures.len());
            for band in bands {
                out.extend(band?);
            }
            out
        } else {
            let mut out = Vec::with_capacity(pictures.len());
            for picture in pictures {
                out.push(row_energy_banded(picture, workers)?);
            }
            out
        };
        detect_border(&profiles, settings)
    } else {
        BorderReport::default()
    };
    // Measure levels, chroma delay, phase, and drift inside the active picture
    // rows (excluding any detected head-switching border noise).
    let cropped_storage: Option<Vec<Picture>> = if border.found {
        let bands = banded(pictures, workers, &|chunk| {
            chunk
                .iter()
                .map(|p| crop_border(p, &border))
                .collect::<Vec<R<Picture>>>()
        })?;
        // A picture the crop refuses leaves the whole crop set aside, the
        // same fallback a serial pass takes.
        bands
            .into_iter()
            .flatten()
            .collect::<Result<Vec<Picture>, String>>()
            .ok()
    } else {
        None
    };
    let active_pictures: &[Picture] = cropped_storage.as_deref().unwrap_or(pictures);
    let cropped_reference = if cropped_storage.is_some() {
        reference.and_then(|r| crop_border(r, &border).ok())
    } else {
        None
    };
    let active_reference: Option<&Picture> = if cropped_storage.is_some() {
        cropped_reference.as_ref()
    } else {
        reference
    };
    let levels = measure_levels(active_pictures, settings, workers)?;
    let (delay_samples, delay_confidence) = if settings.chroma_delay {
        measure_chroma_delay(active_pictures, settings, workers)?
    } else {
        (0.0, 0.0)
    };
    let (cb_drift, cr_drift) = if settings.chroma_dc {
        if delay_samples.abs() > 1e-6 {
            let aligned: Vec<Picture> = if active_pictures.len() >= workers && workers > 1 {
                let bands = banded(active_pictures, workers, &|chunk| {
                    chunk
                        .iter()
                        .map(|p| {
                            let cw = p.chroma_width();
                            Ok(Picture {
                                width: p.width,
                                height: p.height,
                                luma: Vec::new(),
                                cb: shift_chroma_banded(&p.cb, cw, delay_samples, 1)?,
                                cr: shift_chroma_banded(&p.cr, cw, delay_samples, 1)?,
                            })
                        })
                        .collect::<R<Vec<Picture>>>()
                })?;
                let mut out = Vec::with_capacity(active_pictures.len());
                for band in bands {
                    out.extend(band?);
                }
                out
            } else {
                let mut out = Vec::with_capacity(active_pictures.len());
                for p in active_pictures {
                    let cw = p.chroma_width();
                    out.push(Picture {
                        width: p.width,
                        height: p.height,
                        luma: Vec::new(),
                        cb: shift_chroma_banded(&p.cb, cw, delay_samples, workers)?,
                        cr: shift_chroma_banded(&p.cr, cw, delay_samples, workers)?,
                    });
                }
                out
            };
            measure_chroma_dc(&aligned, workers)?
        } else {
            measure_chroma_dc(active_pictures, workers)?
        }
    } else {
        (0.0, 0.0)
    };
    let (phase_error_deg, phase_locked, phase_samples) = if settings.chroma_phase {
        match active_reference {
            Some(reference) => measure_chroma_phase(active_pictures, reference, settings, workers)?,
            None => (0.0, false, 0),
        }
    } else {
        (0.0, false, 0)
    };
    Ok(Calibration {
        border,
        levels,
        chroma: ChromaReport {
            cb_drift,
            cr_drift,
            phase_error_deg,
            phase_locked,
            phase_samples,
            delay_samples,
            delay_confidence,
        },
    })
}

/// Measure one picture.
pub fn measure_one(
    picture: &Picture,
    settings: &Settings,
    reference: Option<&Picture>,
) -> R<Calibration> {
    measure(&[picture.clone()], settings, reference)
}

/// Re-measure the corrected pictures and report the error the correction
/// left behind: the largest chroma drift, the largest phase error and the
/// largest black-code error across the pass. A converged correction answers
/// at rounding distance from zero on all three. The reference only stands
/// in while it still shares the corrected geometry; a picture the border
/// crop changed is verified without it.
fn verify_correction(
    corrected: &[Picture],
    settings: &Settings,
    reference: Option<&Picture>,
) -> R<(f64, f64, f64)> {
    let verify_reference = reference.filter(|reference| {
        corrected.first().is_some_and(|picture| {
            reference.width == picture.width && reference.height == picture.height
        })
    });
    let target_black = settings.levels.black_code();
    let mut drift: f64 = 0.0;
    let mut phase: f64 = 0.0;
    let mut black: f64 = 0.0;
    for picture in corrected {
        let remeasured = measure_one(picture, settings, verify_reference)?;
        drift = drift.max(
            remeasured
                .chroma
                .cb_drift
                .abs()
                .max(remeasured.chroma.cr_drift.abs()),
        );
        phase = phase.max(remeasured.chroma.phase_error_deg.abs());
        black = black.max((remeasured.levels.black_code - target_black).abs());
    }
    Ok((drift, phase, black))
}

// ---------------------------------------------------------------- correction

/// Crop the head-switching band rows away. Each edge is rounded down to an
/// even line count so the picture keeps its 4:2:0 geometry.
pub fn crop_border(picture: &Picture, border: &BorderReport) -> R<Picture> {
    if !border.found {
        return Ok(picture.clone());
    }
    let top = border.top_lines - border.top_lines % 2;
    let bottom = border.bottom_lines - border.bottom_lines % 2;
    let cropped = top.saturating_add(bottom);
    if cropped.saturating_add(2) > picture.height {
        let height = picture.height.saturating_sub(cropped);
        return Err(format!(
            "The border leaves {height} picture lines, too few for a 4:2:0 picture"
        ));
    }
    let height = picture.height - cropped;
    let cw = picture.chroma_width();
    let ch = picture.chroma_height();
    let ctop = top / 2;
    let cbottom = bottom / 2;
    Ok(Picture {
        width: picture.width,
        height,
        luma: picture.luma[top * picture.width..(picture.height - bottom) * picture.width].to_vec(),
        cb: picture.cb[ctop * cw..(ch - cbottom) * cw].to_vec(),
        cr: picture.cr[ctop * cw..(ch - cbottom) * cw].to_vec(),
    })
}

/// Shift one chroma plane horizontally by a subpixel delay: the output
/// sample at column x is the input sample at column x + delay, by linear
/// interpolation, with the edge values replicated at the borders.
#[cfg(test)]
fn shift_chroma(plane: &[u8], width: usize, delay: f64) -> Vec<u8> {
    shift_chroma_banded(plane, width, delay, 1).expect("single-worker chroma shift")
}

fn shift_chroma_banded(plane: &[u8], width: usize, delay: f64, workers: usize) -> R<Vec<u8>> {
    if plane.is_empty() || width == 0 {
        return Ok(Vec::new());
    }
    let height = plane.len() / width;
    let last = (width - 1) as f64;
    let bands = banded_rows(height, workers, &|first, last_row| {
        let mut partial = vec![0u8; (last_row - first) * width];
        for y in first..last_row {
            let dst_row = (y - first) * width;
            let src_row = y * width;
            for x in 0..width {
                let source = (x as f64 + delay).clamp(0.0, last);
                let left = source.floor() as usize;
                let right = (left + 1).min(width - 1);
                let blend = source - source.floor();
                let value = plane[src_row + left] as f64 * (1.0 - blend)
                    + plane[src_row + right] as f64 * blend;
                partial[dst_row + x] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
        partial
    })?;
    let mut out = Vec::with_capacity(plane.len());
    for band in bands {
        out.extend_from_slice(&band);
    }
    Ok(out)
}

/// Apply the calibration to one picture: crop the border when asked, then
/// restore the luma levels, and shift the chroma by the measured delay,
/// rotate the phase error back out, remove the drift and scale the chroma
/// amplitude with the luma so the saturation stays where the recording put
/// it.
pub fn apply(picture: &Picture, calibration: &Calibration, crop: bool) -> R<Picture> {
    let workers = calibration_workers(picture.height, None);
    apply_with_workers(picture, calibration, crop, workers)
}

fn apply_with_workers(
    picture: &Picture,
    calibration: &Calibration,
    crop: bool,
    workers: usize,
) -> R<Picture> {
    let base = if crop && calibration.border.found {
        crop_border(picture, &calibration.border)?
    } else {
        picture.clone()
    };
    let slope = calibration.levels.slope;
    let intercept = calibration.levels.intercept;
    let w = base.width;
    let h = base.height;
    let luma_bands = banded_rows(h, workers, &|first, last| {
        let mut partial = Vec::with_capacity((last - first) * w);
        for &v in &base.luma[first * w..last * w] {
            partial.push((slope * v as f64 + intercept).round().clamp(0.0, 255.0) as u8);
        }
        partial
    })?;
    let mut luma = Vec::with_capacity(base.luma.len());
    for band in luma_bands {
        luma.extend_from_slice(&band);
    }
    let phase = calibration.chroma.phase_error_deg.to_radians();
    let (cos_phase, sin_phase) = (phase.cos(), phase.sin());
    let cb_drift = calibration.chroma.cb_drift;
    let cr_drift = calibration.chroma.cr_drift;
    let delay = calibration.chroma.delay_samples;
    let cw = base.chroma_width();
    let ch = base.chroma_height();
    let cb_shifted = shift_chroma_banded(&base.cb, cw, delay, workers)?;
    let cr_shifted = shift_chroma_banded(&base.cr, cw, delay, workers)?;
    let chroma_bands = banded_rows(ch, workers, &|first, last| {
        let len = (last - first) * cw;
        let mut cb_part = Vec::with_capacity(len);
        let mut cr_part = Vec::with_capacity(len);
        for cy in first..last {
            let row = cy * cw;
            for cx in 0..cw {
                let i = row + cx;
                let u = cb_shifted[i] as f64 - 128.0 - cb_drift;
                let v = cr_shifted[i] as f64 - 128.0 - cr_drift;
                let ru = u * cos_phase + v * sin_phase;
                let rv = -u * sin_phase + v * cos_phase;
                cb_part.push((128.0 + ru * slope).round().clamp(0.0, 255.0) as u8);
                cr_part.push((128.0 + rv * slope).round().clamp(0.0, 255.0) as u8);
            }
        }
        (cb_part, cr_part)
    })?;
    let mut cb = Vec::with_capacity(base.cb.len());
    let mut cr = Vec::with_capacity(base.cr.len());
    for (cb_part, cr_part) in chroma_bands {
        cb.extend_from_slice(&cb_part);
        cr.extend_from_slice(&cr_part);
    }
    Ok(Picture {
        width: w,
        height: h,
        luma,
        cb,
        cr,
    })
}

pub fn apply_all(pictures: &[Picture], calibration: &Calibration, crop: bool) -> R<Vec<Picture>> {
    if pictures.is_empty() {
        return Ok(Vec::new());
    }
    let workers = calibration_workers(pictures[0].height.max(pictures.len()), None);
    if pictures.len() >= workers && workers > 1 {
        let bands = banded(pictures, workers, &|chunk| {
            chunk
                .iter()
                .map(|p| apply_with_workers(p, calibration, crop, 1))
                .collect::<R<Vec<Picture>>>()
        })?;
        let mut out = Vec::with_capacity(pictures.len());
        for band in bands {
            out.extend(band?);
        }
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(pictures.len());
        for picture in pictures {
            out.push(apply_with_workers(picture, calibration, crop, workers)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
pub const CONTAINER_MAGIC: [u8; 9] = crate::tape_media::TAPE_CONTAINER_MAGIC;

fn load_media_capture(
    path: &str,
    size: Option<(usize, usize)>,
) -> R<(Vec<Picture>, crate::tape_media::LoadedMedia)> {
    let media =
        crate::tape_media::load_media(path, size, crate::tape_media::MediaFieldOrder::Unknown)?;
    let pictures: Vec<Picture> = media
        .frames
        .iter()
        .map(|f| Picture {
            width: f.width,
            height: f.height,
            luma: f.luma.clone(),
            cb: f.cb.clone(),
            cr: f.cr.clone(),
        })
        .collect();
    if pictures.is_empty() {
        return Err(format!("{path} holds no pictures"));
    }
    Ok((pictures, media))
}

fn write_calibrated_output(
    output: &str,
    container_kind: crate::tape_media::OutputContainer,
    corrected: &[Picture],
    media: &crate::tape_media::LoadedMedia,
) -> R<Vec<serde_json::Value>> {
    let out_path = std::path::Path::new(output);
    let first = corrected.first().ok_or("No calibrated pictures to write")?;
    let refs: Vec<(&[u8], &[u8], &[u8])> = corrected
        .iter()
        .map(|p| (p.luma.as_slice(), p.cb.as_slice(), p.cr.as_slice()))
        .collect();
    match container_kind {
        crate::tape_media::OutputContainer::Mp4
        | crate::tape_media::OutputContainer::QuickTimeMov => {
            let written = crate::tape_media::write_mp4_output(
                out_path,
                first.width,
                first.height,
                media.fps,
                &refs,
                &media.audio_tracks,
            )?;
            Ok(written.iter().map(|t| t.to_json()).collect())
        }
        crate::tape_media::OutputContainer::Tape => {
            let mut container = crate::vhs_restore::Container::new(
                first.width,
                first.height,
                crate::vhs_restore::FieldOrder::Unknown,
            );
            container.frames = corrected
                .iter()
                .map(|p| crate::vhs_restore::Clip {
                    width: p.width,
                    height: p.height,
                    luma: p.luma.clone(),
                    cb: p.cb.clone(),
                    cr: p.cr.clone(),
                    field_order: crate::vhs_restore::FieldOrder::Unknown,
                })
                .collect();
            let mut audio_lang = *b"und";
            let mut audio_name = "Tape Audio".to_owned();
            if let Some(decoded) = crate::tape_media::extract_tape_pcm(&media.audio_tracks)? {
                container.channels = decoded.channels;
                container.sample_rate = decoded.sample_rate;
                container.samples = decoded.samples;
                audio_lang = decoded.language;
                if !decoded.name.trim().is_empty() {
                    audio_name = decoded.name;
                }
            }
            crate::vhs_restore::write_container(out_path, &container)?;
            if container.channels > 0 && !container.samples.is_empty() {
                let lang = std::str::from_utf8(&audio_lang).unwrap_or("und");
                return Ok(vec![serde_json::json!({
                    "index": 0,
                    "codec": "pcm",
                    "sample_rate": container.sample_rate.max(1),
                    "channels": container.channels,
                    "language": lang,
                    "name": audio_name,
                    "frames": container.sound_frames(),
                })]);
            }
            Ok(Vec::new())
        }
        crate::tape_media::OutputContainer::Raw420 => {
            crate::tape_media::write_raw_420_output(out_path, &refs)?;
            Ok(Vec::new())
        }
    }
}

fn parse_size_str(value: &str, name: &str) -> R<(usize, usize)> {
    let (w, h) = value
        .split_once('x')
        .ok_or_else(|| format!("{name} needs WIDTHxHEIGHT, got {value}"))?;
    let w: usize = w
        .trim()
        .parse()
        .map_err(|_| format!("{name} needs WIDTHxHEIGHT, got {value}"))?;
    let h: usize = h
        .trim()
        .parse()
        .map_err(|_| format!("{name} needs WIDTHxHEIGHT, got {value}"))?;
    if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    Ok((w, h))
}

fn parse_setup_f64(value: f64, name: &str) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{name} must be a finite number"));
    }
    if !(0.0..=100.0).contains(&value) {
        return Err("The setup must sit between 0 and 100 IRE".into());
    }
    Ok(value)
}

fn parse_setup_str(raw: &str, name: &str) -> R<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    let value: f64 = trimmed
        .parse()
        .map_err(|_| format!("{name} needs a finite number"))?;
    parse_setup_f64(value, name)
}

fn parse_delay_limit_str(raw: &str, name: &str) -> R<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{name} must not be negative"));
    }
    if let Ok(v) = trimmed.parse::<usize>() {
        if v < 1 {
            return Err("The chroma delay limit must be at least one sample".into());
        }
        return Ok(v);
    }
    let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("{name} exceeds the supported range"));
    }
    Err(format!("{name} needs a positive whole number"))
}

fn parse_delay_limit_json(value: &serde_json::Value, name: &str) -> R<usize> {
    match value {
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                let v = usize::try_from(u)
                    .map_err(|_| format!("{name} exceeds the supported range"))?;
                if v < 1 {
                    return Err("The chroma delay limit must be at least one sample".into());
                }
                return Ok(v);
            }
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    return Err(format!("{name} must not be negative"));
                }
            }
            let text = n.to_string();
            if text.starts_with('-') {
                return Err(format!("{name} must not be negative"));
            }
            if text.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("{name} exceeds the supported range"));
            }
            Err(format!("{name} must be a positive whole number"))
        }
        serde_json::Value::String(s) => parse_delay_limit_str(s, name),
        _ => Err(format!("{name} must be a positive whole number")),
    }
}

fn parse_setup_json(value: &serde_json::Value, name: &str) -> R<f64> {
    match value {
        serde_json::Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("{name} must be a finite number"))?;
            parse_setup_f64(f, name)
        }
        serde_json::Value::String(s) => parse_setup_str(s, name),
        _ => Err(format!("{name} must be a finite number")),
    }
}

fn option(args: &[String], index: &mut usize, name: &str) -> R<String> {
    *index += 1;
    let val = args
        .get(*index)
        .cloned()
        .ok_or_else(|| format!("{name} needs a value"))?;
    if val.trim().is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    Ok(val)
}

/// Command line entry for one calibration pass.
///
/// ```text
/// --vhs-calibrate INPUT OUTPUT [--size WIDTHxHEIGHT] [--levels legal|full]
///     [--setup VALUE] [--no-border] [--no-chroma] [--delay-limit N]
///     [--reference bars|FILE] [--crop-border]
/// ```
///
/// INPUT is any supported legacy/tape container (`disctape`, `vob`, `ifo`,
/// `m2ts`, `mts`, `ts`, `dv`, `mp4`, `avi`, `m2v`) or raw 4:2:0 pictures with
/// `--size`. OUTPUT writes an MP4 container preserving all audio tracks when
/// the path ends in `.mp4`/`.m4v`/`.mov`, a tape container for `.disctape`/
/// `.tape`/`.vhs`, or raw 4:2:0 pictures otherwise.
pub fn run(args: &[String]) -> R<String> {
    let mut settings = Settings::default();
    let mut size: Option<(usize, usize)> = None;
    let mut reference: Option<String> = None;
    let mut crop = false;
    let mut positional: Vec<String> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut index = 1usize;
    while index < args.len() {
        let arg = args[index].clone();
        if matches!(
            arg.as_str(),
            "--size"
                | "--levels"
                | "--setup"
                | "--no-border"
                | "--no-chroma"
                | "--delay-limit"
                | "--reference"
                | "--crop-border"
        ) && !seen.insert(arg.clone())
        {
            return Err(format!("Duplicate option {arg}"));
        }
        match arg.as_str() {
            "--size" => {
                let value = option(args, &mut index, "--size")?;
                size = Some(parse_size_str(&value, "--size")?);
            }
            "--levels" => {
                let value = option(args, &mut index, "--levels")?;
                let setup = settings.levels.setup_ire;
                settings.levels = match value.trim().to_ascii_lowercase().as_str() {
                    "legal" => Levels::legal(setup),
                    "full" => Levels::full_range(setup),
                    other => return Err(format!("Use legal or full for --levels, got {other}")),
                };
            }
            "--setup" => {
                let value = option(args, &mut index, "--setup")?;
                settings.levels.setup_ire = parse_setup_str(&value, "--setup")?;
            }
            "--no-border" => settings.border = false,
            "--no-chroma" => {
                settings.chroma_phase = false;
                settings.chroma_delay = false;
                settings.chroma_dc = false;
            }
            "--delay-limit" => {
                let value = option(args, &mut index, "--delay-limit")?;
                settings.chroma_delay_limit = parse_delay_limit_str(&value, "--delay-limit")?;
            }
            "--reference" => reference = Some(option(args, &mut index, "--reference")?),
            "--crop-border" => crop = true,
            other => {
                if other.starts_with("--") {
                    return Err(format!("Unknown option {other}"));
                }
                positional.push(other.to_string());
            }
        }
        index += 1;
    }
    let (Some(input), Some(output)) = (positional.first(), positional.get(1)) else {
        return Err(
            "Use --vhs-calibrate INPUT OUTPUT [options]. INPUT is a tape capture, legacy \
             media file (VOB, IFO, M2TS/MTS, DV, MP4, AVI) or raw 4:2:0 pictures with --size."
                .into(),
        );
    };
    if positional.len() > 2 {
        return Err("Use --vhs-calibrate INPUT OUTPUT [options]".into());
    }
    if input.trim().is_empty() || output.trim().is_empty() {
        return Err("The calibration source and output paths must not be empty".into());
    }
    let container_kind = crate::tape_media::resolve_output_container(
        std::path::Path::new(output),
        crate::tape_media::OutputContainer::Raw420,
    )?;
    crate::tape_media::validate_output_path_precheck(
        std::path::Path::new(output),
        Some(std::path::Path::new(input)),
    )?;
    let (pictures, media) = load_media_capture(input, size)?;
    let reference: Option<Picture> = match reference.as_deref() {
        Some(value) if value.eq_ignore_ascii_case("bars") => {
            Some(bars(pictures[0].width, pictures[0].height))
        }
        Some(path) => {
            let (mut loaded, _) = load_media_capture(path, size)?;
            if loaded.len() != 1 {
                return Err(format!(
                    "The reference file {path} holds {} pictures",
                    loaded.len()
                ));
            }
            Some(loaded.swap_remove(0))
        }
        None => None,
    };
    crate::tape_media::validate_new_output_path(
        std::path::Path::new(output),
        Some(std::path::Path::new(input)),
    )?;
    let calibration = measure(&pictures, &settings, reference.as_ref())?;
    let (width, height, count) = (pictures[0].width, pictures[0].height, pictures.len());
    let corrected = apply_all(&pictures, &calibration, crop)?;
    let audio_tracks = write_calibrated_output(output, container_kind, &corrected, &media)?;
    let (residual_drift, residual_phase, residual_black) =
        verify_correction(&corrected, &settings, reference.as_ref())?;
    let border = if calibration.border.found {
        format!(
            "head switch: {} top, {} bottom lines, confidence {:.2}",
            calibration.border.top_lines,
            calibration.border.bottom_lines,
            calibration.border.confidence
        )
    } else {
        "head switch: none".to_string()
    };
    let phase = if calibration.chroma.phase_locked {
        format!(
            "phase {:+.1} deg on {} samples",
            calibration.chroma.phase_error_deg, calibration.chroma.phase_samples
        )
    } else {
        "phase not locked".to_string()
    };
    let audio_note = if audio_tracks.is_empty() {
        String::new()
    } else {
        format!("   ·   {} audio tracks preserved", audio_tracks.len())
    };
    Ok(format!(
        "{width} × {height}   ·   {count} pictures   ·   {border}   ·   \
         black {:.1} code ({:.1} IRE, setup {:.1})   ·   \
         white {:.1} code ({:.1} IRE)   ·   \
         crushed {:.1}%, clipped {:.1}%   ·   \
         chroma drift {:+.1}/{:+.1}   ·   {phase}   ·   \
         delay {:+.2} samples (limit {}), confidence {:.2}{audio_note}   ·   \
         verify: residual drift {residual_drift:.1}, phase {residual_phase:.1} deg, \
         black {residual_black:.1} code",
        calibration.levels.black_code,
        calibration.levels.black_ire,
        calibration.levels.setup_ire,
        calibration.levels.white_code,
        calibration.levels.white_ire,
        calibration.levels.crushed_blacks * 100.0,
        calibration.levels.clipped_whites * 100.0,
        calibration.chroma.cb_drift,
        calibration.chroma.cr_drift,
        calibration.chroma.delay_samples,
        settings.chroma_delay_limit,
        calibration.chroma.delay_confidence,
    ))
}

// ------------------------------------------------------------- operation

struct ParsedCalibrationOptions {
    source: Option<String>,
    output: Option<String>,
    settings: Settings,
    size: Option<(usize, usize)>,
    reference: Option<String>,
    crop: bool,
}

fn parse_operation_options(
    x: &serde_json::Value,
    require_paths: bool,
) -> R<ParsedCalibrationOptions> {
    let obj = x
        .as_object()
        .ok_or("vhs_calibration expects a JSON object")?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "source"
                | "output"
                | "size"
                | "levels"
                | "setup"
                | "border"
                | "chroma"
                | "delay_limit"
                | "reference"
                | "crop_border"
        ) {
            return Err(format!("Unknown vhs_calibration field {key:?}"));
        }
    }
    let read_opt_path = |name: &str| -> R<Option<String>> {
        match obj.get(name) {
            None => Ok(None),
            Some(serde_json::Value::Null) => Err(format!("{name} must not be null")),
            Some(serde_json::Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.clone())),
            Some(serde_json::Value::String(_)) => Err(format!("{name} must not be empty")),
            Some(_) => Err(format!("The calibration {name} must be a path string")),
        }
    };
    let source = read_opt_path("source")?;
    let output = read_opt_path("output")?;
    if require_paths {
        if source.is_none() {
            return Err("The calibration needs a source".into());
        }
        if output.is_none() {
            return Err("The calibration needs a output".into());
        }
    }
    if let Some(ref out_str) = output {
        crate::tape_media::resolve_output_container(
            std::path::Path::new(out_str),
            crate::tape_media::OutputContainer::Raw420,
        )?;
    }
    let mut settings = Settings::default();
    let mut size: Option<(usize, usize)> = None;
    let mut reference: Option<String> = None;
    let mut crop = false;

    if let Some(value) = obj.get("size") {
        if value.is_null() {
            return Err("size must not be null".into());
        }
        let text = value.as_str().ok_or("size needs WIDTHxHEIGHT")?;
        if text.trim().is_empty() {
            return Err("size must not be empty".into());
        }
        size = Some(parse_size_str(text, "size")?);
    }
    if let Some(value) = obj.get("levels") {
        if value.is_null() {
            return Err("levels must not be null".into());
        }
        let text = value.as_str().ok_or("Use legal or full for levels")?;
        if text.trim().is_empty() {
            return Err("levels must not be empty".into());
        }
        let setup = settings.levels.setup_ire;
        settings.levels = match text.trim().to_ascii_lowercase().as_str() {
            "legal" => Levels::legal(setup),
            "full" => Levels::full_range(setup),
            other => return Err(format!("Use legal or full for levels, got {other}")),
        };
    }
    if let Some(value) = obj.get("setup") {
        if value.is_null() {
            return Err("setup must not be null".into());
        }
        settings.levels.setup_ire = parse_setup_json(value, "setup")?;
    }
    if let Some(value) = obj.get("border") {
        if value.is_null() {
            return Err("border must not be null".into());
        }
        settings.border = value.as_bool().ok_or("border must be true or false")?;
    }
    if let Some(value) = obj.get("chroma") {
        if value.is_null() {
            return Err("chroma must not be null".into());
        }
        let enabled = value.as_bool().ok_or("chroma must be true or false")?;
        settings.chroma_phase = enabled;
        settings.chroma_delay = enabled;
        settings.chroma_dc = enabled;
    }
    if let Some(value) = obj.get("delay_limit") {
        if value.is_null() {
            return Err("delay_limit must not be null".into());
        }
        settings.chroma_delay_limit = parse_delay_limit_json(value, "delay_limit")?;
    }
    if let Some(value) = obj.get("reference") {
        if value.is_null() {
            return Err("reference must not be null".into());
        }
        let text = value
            .as_str()
            .ok_or("reference must be \"bars\" or a file path")?;
        if text.trim().is_empty() {
            return Err("reference must not be empty".into());
        }
        reference = Some(text.to_owned());
    }
    if let Some(value) = obj.get("crop_border") {
        if value.is_null() {
            return Err("crop_border must not be null".into());
        }
        crop = value.as_bool().ok_or("crop_border must be true or false")?;
    }
    settings.validate()?;
    Ok(ParsedCalibrationOptions {
        source,
        output,
        settings,
        size,
        reference,
        crop,
    })
}

/// Validate saved default settings for `vhs_calibration` with the exact same
/// rules as CLI and served RPC calls.
pub fn validate_defaults(x: &serde_json::Value) -> R<()> {
    parse_operation_options(x, false).map(|_| ())
}

/// The operation entry the command line, the bridge and the operations panel
/// run: it calibrates one tape or legacy capture and answers with the
/// measurement, preserved audio tracks, and closed-loop verify residuals.
pub fn operation(x: &serde_json::Value) -> R<serde_json::Value> {
    let parsed = parse_operation_options(x, true)?;
    let source = parsed.source.unwrap();
    let output = parsed.output.unwrap();
    let container_kind = crate::tape_media::resolve_output_container(
        std::path::Path::new(&output),
        crate::tape_media::OutputContainer::Raw420,
    )?;
    crate::tape_media::validate_output_path_precheck(
        std::path::Path::new(&output),
        Some(std::path::Path::new(&source)),
    )?;
    let settings = parsed.settings;
    let size = parsed.size;
    let crop = parsed.crop;
    let (pictures, media) = load_media_capture(&source, size)?;
    let reference: Option<Picture> = match parsed.reference.as_deref() {
        Some(value) if value.eq_ignore_ascii_case("bars") => {
            Some(bars(pictures[0].width, pictures[0].height))
        }
        Some(path) => {
            let (mut loaded, _) = load_media_capture(path, size)?;
            if loaded.len() != 1 {
                return Err(format!(
                    "The reference file {path} holds {} pictures",
                    loaded.len()
                ));
            }
            Some(loaded.swap_remove(0))
        }
        None => None,
    };
    crate::tape_media::validate_new_output_path(
        std::path::Path::new(&output),
        Some(std::path::Path::new(&source)),
    )?;
    let calibration = measure(&pictures, &settings, reference.as_ref())?;
    let (width, height, count) = (pictures[0].width, pictures[0].height, pictures.len());
    let corrected = apply_all(&pictures, &calibration, crop)?;
    let output_width = corrected[0].width;
    let output_height = corrected[0].height;
    let audio_tracks = write_calibrated_output(&output, container_kind, &corrected, &media)?;
    let (residual_drift, residual_phase, residual_black) =
        verify_correction(&corrected, &settings, reference.as_ref())?;
    Ok(serde_json::json!({
        "source": source,
        "output": output,
        "format": media.format,
        "width": width,
        "height": height,
        "output_width": output_width,
        "output_height": output_height,
        "pictures": count,
        "crop_border": crop,
        "audio_track_count": audio_tracks.len(),
        "audio_tracks": audio_tracks,
        "border": {
            "found": calibration.border.found,
            "top_lines": calibration.border.top_lines,
            "bottom_lines": calibration.border.bottom_lines,
            "confidence": calibration.border.confidence,
        },
        "levels": {
            "black_code": calibration.levels.black_code,
            "white_code": calibration.levels.white_code,
            "black_ire": calibration.levels.black_ire,
            "white_ire": calibration.levels.white_ire,
            "setup_ire": calibration.levels.setup_ire,
            "crushed_blacks": calibration.levels.crushed_blacks,
            "clipped_whites": calibration.levels.clipped_whites,
            "slope": calibration.levels.slope,
            "intercept": calibration.levels.intercept,
        },
        "chroma": {
            "cb_drift": calibration.chroma.cb_drift,
            "cr_drift": calibration.chroma.cr_drift,
            "phase_error_deg": calibration.chroma.phase_error_deg,
            "phase_locked": calibration.chroma.phase_locked,
            "phase_samples": calibration.chroma.phase_samples,
            "delay_samples": calibration.chroma.delay_samples,
            "delay_confidence": calibration.chroma.delay_confidence,
            "delay_limit": settings.chroma_delay_limit,
        },
        "verify": {
            "pictures": count,
            "residual_drift": residual_drift,
            "residual_phase_deg": residual_phase,
            "residual_black_code": residual_black,
        },
    }))
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    /// Deterministic values in 0..1. Tests use this instead of a library so
    /// every case is reproducible.
    fn noise(index: u64) -> f64 {
        let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A scratch path inside the system temp directory, unique per call.
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("vhs-calibration-scratch");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(format!(
            "{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    /// A bars picture the detectors have something to stand on: vertical
    /// square wave bars, so every line carries the same modest horizontal
    /// energy and no band reads against the floor.
    fn bars_picture(width: usize, height: usize) -> Vec<u8> {
        let mut out = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut value = 128.0;
                if (x / 16) % 2 == 0 {
                    value += 30.0;
                }
                out[y * width + x] = value as u8;
            }
        }
        out
    }

    /// A tape picture with head-switching bands: the bars content with the
    /// given rows at each edge replaced by wide-band noise.
    fn banded(
        width: usize,
        height: usize,
        top_lines: usize,
        bottom_lines: usize,
        seed: u64,
    ) -> Picture {
        let mut picture = Picture::new(width, height);
        picture.luma.clone_from(&bars_picture(width, height));
        for y in 0..top_lines {
            for x in 0..width {
                let v = noise(seed + y as u64 * width as u64 + x as u64);
                picture.luma[y * width + x] = (v * 255.0) as u8;
            }
        }
        for y in (height - bottom_lines)..height {
            for x in 0..width {
                let v = noise(seed + 100_000 + y as u64 * width as u64 + x as u64);
                picture.luma[y * width + x] = (v * 255.0) as u8;
            }
        }
        picture
    }

    /// A picture whose luma carries soft vertical edges at fixed columns and
    /// whose chroma carries the same edges delayed by `delay` chroma
    /// samples. The luma ramp is 8 columns wide, the chroma ramp 4 chroma
    /// columns, which is the same physical edge width.
    fn delayed_picture(width: usize, height: usize, delay: f64) -> Picture {
        let mut picture = Picture::new(width, height);
        // The luma carries a soft square wave: -48 below the first ramp,
        // +48 above it, back down after the second. The ramps are 8 columns
        // wide.
        for y in 0..height {
            for x in 0..width {
                let t = (x as f64 / 32.0).rem_euclid(1.0) * 32.0;
                let rise = ((t - 8.0) / 8.0).clamp(0.0, 1.0);
                let fall = ((t - 24.0) / 8.0).clamp(0.0, 1.0);
                let wave = -1.0 + 2.0 * rise - 2.0 * fall;
                picture.luma[y * width + x] = (128.0 + 48.0 * wave).round() as u8;
            }
        }
        let cw = picture.chroma_width();
        let ch = picture.chroma_height();
        for cy in 0..ch {
            for cx in 0..cw {
                // The chroma period is 16 columns with 4 column ramps, the
                // luma waveform sampled at chroma resolution and delayed.
                let u = (cx as f64 - delay).rem_euclid(16.0);
                let rise = ((u - 4.0) / 4.0).clamp(0.0, 1.0);
                let fall = ((u - 12.0) / 4.0).clamp(0.0, 1.0);
                let wave = -1.0 + 2.0 * rise - 2.0 * fall;
                let value = (128.0 + 24.0 * wave).round().clamp(0.0, 255.0) as u8;
                let i = picture.chroma_index(cx, cy);
                picture.cb[i] = value;
                picture.cr[i] = value;
            }
        }
        picture
    }

    /// The bytes of a container file for the pictures.
    fn container_bytes(pictures: &[Picture]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&CONTAINER_MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(pictures[0].width as u32).to_le_bytes());
        out.extend_from_slice(&(pictures[0].height as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(pictures.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for picture in pictures {
            out.extend_from_slice(&picture.luma);
            out.extend_from_slice(&picture.cb);
            out.extend_from_slice(&picture.cr);
        }
        out
    }

    fn raw_bytes(pictures: &[Picture]) -> Vec<u8> {
        let mut out = Vec::new();
        for picture in pictures {
            out.extend_from_slice(&picture.luma);
            out.extend_from_slice(&picture.cb);
            out.extend_from_slice(&picture.cr);
        }
        out
    }

    #[test]
    fn levels_convert_codes_and_ire() {
        let legal = Levels::legal(7.5);
        assert_eq!(legal.code_to_ire(16.0), 0.0);
        assert_eq!(legal.code_to_ire(235.0), 100.0);
        assert!((legal.black_code() - 32.425).abs() < 1e-9);
        let code = 120.0;
        assert!((legal.ire_to_code(legal.code_to_ire(code)) - code).abs() < 1e-9);
        let full = Levels::full_range(0.0);
        assert_eq!(full.code_to_ire(0.0), 0.0);
        assert_eq!(full.code_to_ire(255.0), 100.0);
        assert_eq!(full.black_code(), 0.0);
    }

    #[test]
    fn picture_is_neutral_and_addressable() {
        let picture = Picture::new(8, 6);
        assert_eq!(picture.luma.len(), 48);
        assert_eq!(picture.cb.len(), 12);
        assert_eq!(picture.cr.len(), 12);
        assert!(picture.luma.iter().all(|&v| v == 16));
        assert!(picture.cb.iter().all(|&v| v == 128));
        assert_eq!(picture.luma_index(3, 2), 19);
        assert_eq!(picture.chroma_index(1, 2), 9);
        assert_eq!(picture.chroma_width(), 4);
        assert_eq!(picture.chroma_height(), 3);
    }

    #[test]
    fn detects_a_bottom_head_switch_band() {
        let picture = banded(64, 64, 0, 8, 7);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!(calibration.border.found);
        assert_eq!(calibration.border.bottom_lines, 8);
        assert_eq!(calibration.border.top_lines, 0);
        assert!(calibration.border.confidence > 0.5);
        assert!(calibration.border.bottom_energy > calibration.border.floor);
    }

    #[test]
    fn detects_bands_on_both_edges() {
        let picture = banded(64, 64, 5, 9, 11);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!(calibration.border.found);
        assert_eq!(calibration.border.top_lines, 5);
        assert_eq!(calibration.border.bottom_lines, 9);
        assert!(calibration.border.confidence > 0.5);
    }

    #[test]
    fn clean_and_grainy_pictures_have_no_band() {
        let clean = banded(64, 64, 0, 0, 3);
        let calibration = measure_one(&clean, &Settings::default(), None).unwrap();
        assert!(!calibration.border.found);

        // A picture grainy everywhere raises the floor with the band, so the
        // ratio against the quiet middle never reaches the threshold.
        let mut grainy = Picture::new(64, 64);
        grainy.luma.clone_from(&bars_picture(64, 64));
        for (i, v) in grainy.luma.iter_mut().enumerate() {
            let n = (noise(99 + i as u64) - 0.5) * 80.0;
            *v = (*v as f64 + n).round().clamp(0.0, 255.0) as u8;
        }
        let calibration = measure_one(&grainy, &Settings::default(), None).unwrap();
        assert!(!calibration.border.found);
    }

    #[test]
    fn a_sequence_average_pins_a_stationary_band() {
        let mut frames = Vec::new();
        for frame in 0..3 {
            let mut picture = banded(64, 64, 0, 8, 7 + frame as u64);
            if frame == 0 {
                // A content line just above the band that only this frame
                // carries: the single picture sees a deeper band, the
                // sequence average does not.
                for x in 0..64 {
                    let i = 55 * 64 + x;
                    if x % 2 == 0 {
                        picture.luma[i] = picture.luma[i].saturating_add(2);
                    }
                }
            }
            frames.push(picture);
        }
        let single = measure_one(&frames[0], &Settings::default(), None).unwrap();
        assert_eq!(single.border.bottom_lines, 9);
        let averaged = measure(&frames, &Settings::default(), None).unwrap();
        assert_eq!(averaged.border.bottom_lines, 8);
    }

    /// A picture with near exact black and white anchors: a dark third at
    /// 30, a bright third at 220, and a band of mid content between them so
    /// the luma distribution is not degenerate.
    fn level_picture(width: usize, height: usize) -> Picture {
        let mut picture = Picture::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let third = x * 3 / width;
                let (base, spread) = if third == 0 {
                    (30.0, 0.0)
                } else if third == 2 {
                    (220.0, 0.0)
                } else {
                    (128.0, 8.0)
                };
                let n = (noise(y as u64 * width as u64 + x as u64) * 2.0 * spread) - spread;
                let value = if spread > 0.0 {
                    (base + n).round()
                } else {
                    base
                };
                picture.luma[y * width + x] = value.clamp(0.0, 255.0) as u8;
            }
        }
        picture
    }

    #[test]
    fn levels_measure_black_and_white_anchors() {
        let picture = level_picture(64, 64);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        let levels = &calibration.levels;
        assert!((levels.black_code - 30.0).abs() < 2.0);
        assert!((levels.white_code - 220.0).abs() < 2.0);
        // The anchors in IRE under the legal convention: (code - 16) / 2.19.
        assert!((levels.black_ire - (levels.black_code - 16.0) / 2.19).abs() < 1e-9);
        assert!((levels.white_ire - (levels.white_code - 16.0) / 2.19).abs() < 1e-9);
        assert!((levels.black_ire - 6.4).abs() < 1.0);
        assert!((levels.white_ire - 93.2).abs() < 1.0);
        // The correction maps the measured anchors onto the convention's.
        assert!((levels.slope * levels.black_code + levels.intercept - 32.425).abs() < 0.01);
        assert!((levels.slope * levels.white_code + levels.intercept - 235.0).abs() < 0.01);
    }

    #[test]
    fn apply_restores_levels() {
        let picture = level_picture(64, 64);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        let corrected = apply(&picture, &calibration, false).unwrap();
        // The dark and bright thirds come back onto the correction line.
        let slope = calibration.levels.slope;
        let intercept = calibration.levels.intercept;
        let mut dark_sum = 0f64;
        let mut dark_count = 0f64;
        let mut bright_sum = 0f64;
        let mut bright_count = 0f64;
        for y in 0..64 {
            for x in 0..64 {
                let v = corrected.luma[y * 64 + x] as f64;
                if x * 3 / 64 == 0 {
                    dark_sum += v;
                    dark_count += 1.0;
                } else if x * 3 / 64 == 2 {
                    bright_sum += v;
                    bright_count += 1.0;
                }
            }
        }
        assert!((dark_sum / dark_count - (slope * 30.0 + intercept)).abs() < 0.5);
        assert!((bright_sum / bright_count - (slope * 220.0 + intercept)).abs() < 0.5);
        // And the anchors land on the convention's black and reference
        // white.
        assert!((slope * calibration.levels.black_code + intercept - 32.425).abs() < 0.01);
        assert!((slope * calibration.levels.white_code + intercept - 235.0).abs() < 0.01);
    }

    #[test]
    fn crushed_blacks_and_clipped_whites_are_measured() {
        let mut picture = Picture::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                picture.luma[y * 64 + x] = if x < 16 {
                    0
                } else if x >= 48 {
                    255
                } else {
                    128
                };
            }
        }
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!((calibration.levels.crushed_blacks - 0.25).abs() < 0.01);
        assert!((calibration.levels.clipped_whites - 0.25).abs() < 0.01);
    }

    #[test]
    fn chroma_drift_measured_and_removed() {
        let mut picture = Picture::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                picture.luma[y * 64 + x] = (16.0 + 219.0 * x as f64 / 63.0).round() as u8;
            }
        }
        for v in picture.cb.iter_mut() {
            *v = 138;
        }
        for v in picture.cr.iter_mut() {
            *v = 122;
        }
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!((calibration.chroma.cb_drift - 10.0).abs() < 0.01);
        assert!((calibration.chroma.cr_drift + 6.0).abs() < 0.01);
        let corrected = apply(&picture, &calibration, false).unwrap();
        assert!(corrected.cb.iter().all(|&v| v == 128));
        assert!(corrected.cr.iter().all(|&v| v == 128));
    }

    #[test]
    fn phase_error_measured_against_bars() {
        let reference = bars(64, 64);
        let mut picture = reference.clone();
        let phase = 12f64.to_radians();
        let (cos_p, sin_p) = (phase.cos(), phase.sin());
        for i in 0..picture.cb.len() {
            let u = picture.cb[i] as f64 - 128.0;
            let v = picture.cr[i] as f64 - 128.0;
            picture.cb[i] = (128.0 + u * cos_p - v * sin_p).round().clamp(0.0, 255.0) as u8;
            picture.cr[i] = (128.0 + u * sin_p + v * cos_p).round().clamp(0.0, 255.0) as u8;
        }
        let calibration = measure_one(&picture, &Settings::default(), Some(&reference)).unwrap();
        assert!(calibration.chroma.phase_locked);
        assert!(calibration.chroma.phase_samples > 0);
        assert!((calibration.chroma.phase_error_deg - 12.0).abs() < 1.5);
    }

    #[test]
    fn apply_undoes_the_phase_error() {
        let reference = bars(64, 64);
        let mut picture = reference.clone();
        let phase = 12f64.to_radians();
        let (cos_p, sin_p) = (phase.cos(), phase.sin());
        for i in 0..picture.cb.len() {
            let u = picture.cb[i] as f64 - 128.0;
            let v = picture.cr[i] as f64 - 128.0;
            picture.cb[i] = (128.0 + u * cos_p - v * sin_p).round().clamp(0.0, 255.0) as u8;
            picture.cr[i] = (128.0 + u * sin_p + v * cos_p).round().clamp(0.0, 255.0) as u8;
        }
        let calibration = measure_one(&picture, &Settings::default(), Some(&reference)).unwrap();
        let corrected = apply(&picture, &calibration, false).unwrap();
        let again = measure_one(&corrected, &Settings::default(), Some(&reference)).unwrap();
        assert!(again.chroma.phase_locked);
        assert!(again.chroma.phase_error_deg.abs() < 1.5);
    }

    #[test]
    fn phase_stays_unlocked_without_a_reference() {
        let picture = bars(64, 64);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!(!calibration.chroma.phase_locked);
        assert_eq!(calibration.chroma.phase_samples, 0);
        assert_eq!(calibration.chroma.phase_error_deg, 0.0);
    }

    #[test]
    fn delay_measured_and_aligned() {
        let picture = delayed_picture(64, 64, 2.0);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!((calibration.chroma.delay_samples - 2.0).abs() < 0.4);
        assert!(calibration.chroma.delay_confidence > 0.3);
        let corrected = apply(&picture, &calibration, false).unwrap();
        let again = measure_one(&corrected, &Settings::default(), None).unwrap();
        assert!(again.chroma.delay_samples.abs() < 0.3);
    }

    #[test]
    fn subpixel_delay_stays_within_half_a_sample() {
        let picture = delayed_picture(64, 64, 2.5);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert!((calibration.chroma.delay_samples - 2.5).abs() < 0.6);
    }

    #[test]
    fn flat_chroma_carries_no_delay() {
        let mut picture = Picture::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                picture.luma[y * 64 + x] = (16.0 + 219.0 * x as f64 / 63.0).round() as u8;
            }
        }
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        assert_eq!(calibration.chroma.delay_samples, 0.0);
        assert_eq!(calibration.chroma.delay_confidence, 0.0);
    }

    #[test]
    fn measure_rejects_empty_flat_and_mismatched() {
        let err = measure(&[], &Settings::default(), None).unwrap_err();
        assert!(err.contains("no pictures"));

        let flat = Picture::new(64, 64);
        let err = measure_one(&flat, &Settings::default(), None).unwrap_err();
        assert!(err.contains("too flat"));

        let picture = bars_picture(64, 64);
        let mut mismatched = Picture::new(64, 64);
        mismatched.luma.clone_from(&picture);
        let reference = bars(32, 32);
        let err = measure_one(&mismatched, &Settings::default(), Some(&reference)).unwrap_err();
        assert!(err.contains("geometry"));

        let mut settings = Settings::default();
        settings.black_percentile = 1.5;
        let err = measure_one(&mismatched, &settings, None).unwrap_err();
        assert!(err.contains("percentile"));
    }

    #[test]
    fn crop_border_keeps_geometry_even() {
        let picture = banded(64, 64, 5, 9, 13);
        let calibration = measure_one(&picture, &Settings::default(), None).unwrap();
        let cropped = crop_border(&picture, &calibration.border).unwrap();
        // 5 top lines and 9 bottom lines round down to 4 and 8.
        assert_eq!(cropped.height, 64 - 4 - 8);
        assert_eq!(cropped.luma.len(), cropped.width * cropped.height);
        assert_eq!(cropped.cb.len(), (cropped.width / 2) * (cropped.height / 2));
        assert_eq!(cropped.cr.len(), (cropped.width / 2) * (cropped.height / 2));

        let quiet = BorderReport::default();
        let same = crop_border(&picture, &quiet).unwrap();
        assert_eq!(same.height, 64);
    }

    #[test]
    fn shift_chroma_moves_the_columns() {
        let plane: Vec<u8> = (0..8u8).collect();
        let shifted = shift_chroma(&plane, 8, 2.0);
        assert_eq!(shifted[0], 2);
        assert_eq!(shifted[5], 7);
        // The edge replicates past the last sample.
        assert_eq!(shifted[6], 7);
        assert_eq!(shifted[7], 7);
        let back = shift_chroma(&shifted, 8, -2.0);
        assert_eq!(back[2], 2);
        assert_eq!(back[3], 3);
    }

    #[test]
    fn cli_calibrates_raw_and_container_input() {
        let frames = vec![banded(64, 64, 0, 8, 5), banded(64, 64, 0, 8, 6)];

        let raw_in = scratch("cli-raw-in");
        std::fs::write(&raw_in, raw_bytes(&frames)).unwrap();
        let raw_out = scratch("cli-raw-out");
        let args: Vec<String> = vec![
            "--vhs-calibrate".into(),
            raw_in.to_str().unwrap().into(),
            raw_out.to_str().unwrap().into(),
            "--size".into(),
            "64x64".into(),
        ];
        let report = run(&args).unwrap();
        assert!(report.contains("2 pictures"));
        assert!(report.contains("head switch"));
        assert!(report.contains("bottom lines"));
        let written = std::fs::read(&raw_out).unwrap();
        assert_eq!(written.len(), raw_bytes(&frames).len());

        // The crop flag removes the band rows.
        let cropped_out = scratch("cli-crop-out");
        let args: Vec<String> = vec![
            "--vhs-calibrate".into(),
            raw_in.to_str().unwrap().into(),
            cropped_out.to_str().unwrap().into(),
            "--size".into(),
            "64x64".into(),
            "--crop-border".into(),
        ];
        run(&args).unwrap();
        let cropped = std::fs::read(&cropped_out).unwrap();
        assert!(cropped.len() < written.len());

        // A container input needs no size.
        let tape_in = scratch("cli-tape-in");
        std::fs::write(&tape_in, container_bytes(&frames)).unwrap();
        let tape_out = scratch("cli-tape-out");
        let args: Vec<String> = vec![
            "--vhs-calibrate".into(),
            tape_in.to_str().unwrap().into(),
            tape_out.to_str().unwrap().into(),
        ];
        let report = run(&args).unwrap();
        assert!(report.contains("2 pictures"));

        // Raw input without a size is refused.
        let args: Vec<String> = vec![
            "--vhs-calibrate".into(),
            raw_in.to_str().unwrap().into(),
            raw_out.to_str().unwrap().into(),
        ];
        let err = run(&args).unwrap_err();
        assert!(err.contains("--size"));

        // A reference file must hold one picture.
        let reference_in = scratch("cli-ref");
        std::fs::write(&reference_in, raw_bytes(&frames)).unwrap();
        let args: Vec<String> = vec![
            "--vhs-calibrate".into(),
            raw_in.to_str().unwrap().into(),
            raw_out.to_str().unwrap().into(),
            "--size".into(),
            "64x64".into(),
            "--reference".into(),
            reference_in.to_str().unwrap().into(),
        ];
        let err = run(&args).unwrap_err();
        assert!(err.contains("reference file"));

        for path in [
            &raw_in,
            &raw_out,
            &cropped_out,
            &tape_in,
            &tape_out,
            &reference_in,
        ] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn cli_options_parse() {
        let frames = vec![bars(64, 64)];
        let in_path = scratch("cli-opt-in");
        std::fs::write(&in_path, raw_bytes(&frames)).unwrap();
        let out_path = scratch("cli-opt-out");
        let base: Vec<String> = vec![
            "--vhs-calibrate".into(),
            in_path.to_str().unwrap().into(),
            out_path.to_str().unwrap().into(),
            "--size".into(),
            "64x64".into(),
        ];
        let mut args = base.clone();
        args.push("--levels".into());
        args.push("full".into());
        args.push("--setup".into());
        args.push("0".into());
        args.push("--no-border".into());
        args.push("--no-chroma".into());
        args.push("--delay-limit".into());
        args.push("2".into());
        args.push("--reference".into());
        args.push("bars".into());
        let report = run(&args).unwrap();
        assert!(report.contains("head switch: none"));
        assert!(report.contains("phase not locked") || report.contains("phase"));

        let mut args = base.clone();
        args.push("--levels".into());
        args.push("sideways".into());
        let err = run(&args).unwrap_err();
        assert!(err.contains("legal or full"));

        let mut args = base.clone();
        args.push("--nonsense".into());
        let err = run(&args).unwrap_err();
        assert!(err.contains("Unknown option"));

        let args: Vec<String> = vec!["--vhs-calibrate".into()];
        let err = run(&args).unwrap_err();
        assert!(err.contains("INPUT"));

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn verify_reports_the_residual_a_converged_correction_leaves() {
        let settings = Settings::default();
        let picture = level_picture(64, 64);
        let calibration = measure_one(&picture, &settings, None).unwrap();
        let corrected = apply(&picture, &calibration, false).unwrap();
        let (drift, phase, black) = verify_correction(&[corrected], &settings, None).unwrap();
        assert!(drift < 2.0, "the corrected chroma still drifts by {drift}");
        assert!(
            phase < 2.0,
            "the corrected chroma still carries {phase} deg of phase error"
        );
        assert!(
            black < 2.0,
            "the corrected black still sits {black} codes off target"
        );
    }

    #[test]
    fn verify_drops_a_reference_that_no_longer_matches_the_geometry() {
        let settings = Settings::default();
        let picture = level_picture(64, 64);
        let reference = level_picture(32, 32);
        let (drift, _phase, black) =
            verify_correction(&[picture], &settings, Some(&reference)).unwrap();
        assert!(drift < 2.0, "the flat chroma still drifts by {drift}");
        assert!(black < 10.0, "the verify pass lost the picture: {black}");
    }

    #[test]
    fn operation_calibrates_a_capture_and_reports_the_measurement() {
        let frames = vec![
            banded(64, 64, 0, 6, 21),
            banded(64, 64, 0, 6, 22),
            banded(64, 64, 0, 6, 23),
        ];
        let in_path = scratch("op-in");
        std::fs::write(&in_path, container_bytes(&frames)).unwrap();
        let out_path = scratch("op-out");
        let report = operation(&serde_json::json!({
            "source": in_path.to_str().unwrap(),
            "output": out_path.to_str().unwrap(),
        }))
        .unwrap();
        assert_eq!(report["source"], in_path.to_str().unwrap());
        assert_eq!(report["output"], out_path.to_str().unwrap());
        assert_eq!(report["width"], 64);
        assert_eq!(report["height"], 64);
        assert_eq!(report["pictures"], 3);
        assert_eq!(report["crop_border"], false);
        assert_eq!(report["border"]["found"], true);
        assert_eq!(report["border"]["bottom_lines"], 6);
        assert!(report["border"]["confidence"].as_f64().unwrap() > 0.5);
        assert!(report["levels"]["black_code"].as_f64().unwrap() > 0.0);
        assert!(report["levels"]["white_code"].as_f64().unwrap() > 0.0);
        assert!(report["levels"]["slope"].as_f64().unwrap() > 0.0);
        let written = std::fs::read(&out_path).unwrap();
        assert_eq!(written.len(), 3 * 64 * 64 * 3 / 2);
        for path in [&in_path, &out_path] {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn delay_limit_above_64_is_honored_without_artificial_cap_and_invalid_rejected() {
        // Build a 400x32 picture with a single vertical luma edge at x=80
        // (chroma column 40) and a matching chroma edge shifted by +72 chroma
        // samples to chroma column 112. Capping delay_limit at 64 would fail
        // to find the +72 sample delay.
        let (w, h) = (400usize, 32usize);
        let mut pic = Picture::new(w, h);
        for y in 0..h {
            for x in 0..w {
                pic.luma[y * w + x] = if x < 80 { 40 } else { 210 };
            }
        }
        let cw = pic.chroma_width();
        let ch = pic.chroma_height();
        for cy in 0..ch {
            for cx in 0..cw {
                let v = if cx < 40 + 72 { 96 } else { 160 };
                let idx = pic.chroma_index(cx, cy);
                pic.cb[idx] = v;
                pic.cr[idx] = v;
            }
        }
        let in_path = scratch("op-delay80-in");
        let out_path = scratch("op-delay80-out");
        std::fs::write(&in_path, container_bytes(&[pic])).unwrap();
        let report = operation(&serde_json::json!({
            "source": in_path.to_str().unwrap(),
            "output": out_path.to_str().unwrap(),
            "border": false,
            "delay_limit": 80,
        }))
        .unwrap();
        assert_eq!(report["chroma"]["delay_limit"], 80);
        let measured = report["chroma"]["delay_samples"].as_f64().unwrap();
        assert!(
            (measured - 72.0).abs() < 1.5,
            "delay_limit=80 must detect +72 chroma sample shift, got {measured}"
        );
        // Reject invalid delay_limit values consistently, including 2^64 overflow and float literals.
        for bad in [
            serde_json::json!(-1),
            serde_json::json!(0),
            serde_json::json!(2.5),
            serde_json::json!(80.0),
            serde_json::json!("80.0"),
            serde_json::json!("18446744073709551616"),
            serde_json::json!("NaN"),
            serde_json::json!("inf"),
            serde_json::json!("-5"),
            serde_json::json!(true),
        ] {
            assert!(
                validate_defaults(&serde_json::json!({"delay_limit": bad})).is_err(),
                "expected invalid delay_limit {bad} to fail"
            );
        }
        // Raw output does not store audio tracks, so it must report 0 preserved tracks.
        assert_eq!(report["audio_track_count"], 0);
        // Excessive border crop must return Err rather than underflowing/panicking.
        let tiny = Picture::new(16, 16);
        let huge_border = BorderReport {
            found: true,
            top_lines: 12,
            bottom_lines: 12,
            top_energy: 1.0,
            bottom_energy: 1.0,
            floor: 0.1,
            confidence: 1.0,
        };
        assert!(crop_border(&tiny, &huge_border).is_err());
        // Setup above 40 and up to 100 IRE must not be silently clamped to 40.
        assert!(validate_defaults(&serde_json::json!({"setup": 50.0})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"setup": -1.0})).is_err());
        assert!(validate_defaults(&serde_json::json!({"setup": 101.0})).is_err());
        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn single_and_multi_picture_calibration_run_multicore_and_match_serial_bit_for_bit() {
        let reference = bars(128, 96);
        let mut single = banded(128, 96, 4, 6, 31);
        let delayed = delayed_picture(128, 96, 1.5);
        single.cb = delayed.cb;
        single.cr = delayed.cr;
        for v in single.cb.iter_mut() {
            *v = v.saturating_add(5);
        }

        let serial_one = measure_with_workers(
            std::slice::from_ref(&single),
            &Settings::default(),
            Some(&reference),
            Some(1),
        )
        .expect("serial single-picture calibration");
        let parallel_one =
            measure_one(&single, &Settings::default(), Some(&reference)).expect("parallel one");
        assert_eq!(
            serial_one, parallel_one,
            "single-picture multicore calibration must match single-worker calibration bit-for-bit"
        );
        let serial_applied =
            apply_with_workers(&single, &serial_one, true, 1).expect("serial apply");
        let parallel_applied = apply(&single, &parallel_one, true).expect("parallel apply");
        assert_eq!(serial_applied.luma, parallel_applied.luma);
        assert_eq!(serial_applied.cb, parallel_applied.cb);
        assert_eq!(serial_applied.cr, parallel_applied.cr);

        // Prove single-picture row-banding actually distributes rows across
        // multiple concurrent worker threads on a multicore host.
        let expected_workers = calibration_workers(single.height, None);
        if expected_workers > 1 {
            let barrier = std::sync::Barrier::new(expected_workers);
            let thread_ids = banded_rows(single.height, expected_workers, &|_, _| {
                barrier.wait();
                std::thread::current().id()
            })
            .expect("banded_rows concurrent execution");
            let unique: std::collections::HashSet<_> = thread_ids.into_iter().collect();
            assert_eq!(
                unique.len(),
                expected_workers,
                "single-picture calibration must execute concurrently across {expected_workers} distinct worker threads"
            );
        }

        // Prove multi-picture calibration executes picture bands concurrently
        // (not serially spawn-then-join) and matches single-worker bit-for-bit.
        let multi: Vec<Picture> = (0..4)
            .map(|i| {
                let mut pic = banded(128, 96, 4, 6, 40 + i as u64);
                let d = delayed_picture(128, 96, 1.5);
                pic.cb = d.cb;
                pic.cr = d.cr;
                pic
            })
            .collect();
        let serial_multi =
            measure_with_workers(&multi, &Settings::default(), Some(&reference), Some(1))
                .expect("serial multi-picture calibration");
        let parallel_multi =
            measure(&multi, &Settings::default(), Some(&reference)).expect("parallel multi");
        assert_eq!(
            serial_multi, parallel_multi,
            "multi-picture multicore calibration must match single-worker calibration bit-for-bit"
        );
        let multi_workers = calibration_workers(multi.len(), None);
        if multi_workers > 1 {
            let barrier = std::sync::Barrier::new(multi_workers);
            let thread_ids = super::banded(&multi, multi_workers, &|_| {
                barrier.wait();
                std::thread::current().id()
            })
            .expect("banded concurrent picture execution");
            let unique: std::collections::HashSet<_> = thread_ids.into_iter().collect();
            assert_eq!(
                unique.len(),
                multi_workers,
                "multi-picture banded must execute concurrently across {multi_workers} threads"
            );
        }
    }
}
