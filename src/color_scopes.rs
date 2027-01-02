//! Colour grading, cube look up tables and the scopes that measure a picture.
//!
//! Everything here is plain safe Rust. There is no external program and no
//! unsafe code, and the same picture always produces the same result whichever
//! cores happen to be free. The engine works on the types above; the operation
//! at the foot of the module carries its requests and its reports as JSON.
//!
//! The module holds four things:
//!
//! - the picture itself, as three planes of sixteen bit samples, and the
//!   three-way grading of it: a shadow wheel, a midtone wheel and a highlight
//!   wheel, each of which owns one channel at a time;
//! - the tone curves of a picture, one per channel and one for the luma, as
//!   monotone paths through control points, and the hue, saturation and
//!   luminance keyer that corrects the colours inside a range of its own;
//! - the cube look up table: the standard table file format, read into a one
//!   dimensional and a three dimensional grid, and sampled by tetrahedral
//!   interpolation;
//! - the scopes that measure a picture without changing it: the parade of the
//!   three channels, the luma waveform, the vectorscope and the histogram.
//!
//! # Precision
//!
//! A sample is held at sixteen bits from the moment it enters the module to
//! the moment it leaves it. Every stage carries its arithmetic in double
//! precision and puts the result back on the sixteen bit grid once, at the
//! end of the stage, so a picture that passes through several stages is
//! rounded no more times than it has stages. Nothing in the module narrows a
//! sample to eight bits on the way through, and the measurements the scopes
//! take are taken on the sixteen bit samples, not on a narrowed copy.
//!
//! # Measurement against a published boundary
//!
//! Where the module needs a boundary it takes one from the standard rather
//! than choosing one: the luma coefficients of the high definition range, the
//! divisors that carry the difference signals to full scale, the edges of the
//! legal video range and the edge of the square the difference signals live
//! in are all published values or are derived from them. A count or a
//! resolution that belongs to the display rather than to the picture is a
//! setting the caller supplies, and the module states where each one comes
//! from.

use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[path = "color_scopes_media.rs"]
pub(crate) mod media;

/// Frame or timestamp selector when reading a multi-frame video container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSelection {
    /// Selects the first presentation frame (index 0).
    Default,
    /// Selects an explicit zero-based presentation frame index.
    Frame(usize),
    /// Selects the frame active at the given presentation timestamp in nanoseconds.
    TimestampNs(u64),
}

/// Decoded 16-bit picture frame and container timing metadata from a source.
pub struct VideoSourceFrame {
    pub frame: Frame,
    pub format: &'static str,
    pub total_frames: usize,
    pub selected_frame: usize,
    pub timestamp_ms: u64,
}

/// Pure-Rust in-process video decoder callback registered by the binary crate.
pub type VideoDecoderFn = fn(&Path, VideoSelection, bool) -> R<VideoSourceFrame>;

type MovieWriter = fn(
    &Path,
    &Path,
    &mut std::fs::File,
    bool,
    &dyn Fn() -> bool,
    &mut dyn FnMut(Frame) -> R<Vec<u8>>,
) -> R<usize>;
pub(crate) static MOVIE_WRITER: OnceLock<MovieWriter> = OnceLock::new();

pub(crate) static VIDEO_DECODER: OnceLock<VideoDecoderFn> = OnceLock::new();

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

pub(crate) struct BudgetLease(String);

impl Drop for BudgetLease {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let _ = crate::memory_budget::unload_shared(&self.0);
        }
    }
}

pub(crate) fn charge_ledger(
    ledger: &mut crate::memory_budget::ResidencyLedger,
    lease_name: &str,
    bytes: u64,
) -> R<()> {
    if bytes == 0 {
        return Ok(());
    }
    ledger
        .load(lease_name, bytes, 0)
        .map(|_| ())
        .map_err(|failure| {
            format!(
                "Colour scopes needs {} bytes of resident memory and the memory budget allows {}",
                failure.system_bytes, failure.ceiling
            )
        })
}

pub(crate) fn reserve_budget(bytes: u64) -> R<BudgetLease> {
    if bytes == 0 {
        return Ok(BudgetLease(String::new()));
    }
    static LEASE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = LEASE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("color_scopes:{id}");
    // Sample live host RAM for each allocation without probing drivers for
    // every decoded picture. The shared policy supplies device discovery.
    let fresh = crate::memory_budget::measure_cached();
    {
        let mut ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ledger.refresh_host_capacity(fresh);
        charge_ledger(&mut ledger, &name, bytes)?;
        ledger.pin(&name);
    }
    Ok(BudgetLease(name))
}

fn try_zeroed_vec<T: Clone>(len: usize, zero: T, what: &str) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|error| format!("Could not allocate {len} entries for {what}: {error}"))?;
    out.resize(len, zero);
    Ok(out)
}

fn frame_bytes_for(samples: usize) -> R<u64> {
    u64::try_from(samples)
        .ok()
        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>() as u64))
        .and_then(|plane| plane.checked_mul(3))
        .ok_or_else(|| "Picture byte count overflows memory accounting".into())
}

pub(crate) fn frame_resident_bytes(frame: &Frame) -> u64 {
    let sample_bytes = std::mem::size_of::<u16>() as u64;
    let red = u64::try_from(frame.red.capacity())
        .unwrap_or(u64::MAX)
        .saturating_mul(sample_bytes);
    let green = u64::try_from(frame.green.capacity())
        .unwrap_or(u64::MAX)
        .saturating_mul(sample_bytes);
    let blue = u64::try_from(frame.blue.capacity())
        .unwrap_or(u64::MAX)
        .saturating_mul(sample_bytes);
    let alpha = frame.alpha.as_ref().map_or(0u64, |plane| {
        u64::try_from(plane.capacity())
            .unwrap_or(u64::MAX)
            .saturating_mul(sample_bytes)
    });
    red.saturating_add(green)
        .saturating_add(blue)
        .saturating_add(alpha)
}

/// The largest value a sample of the internal plane carries.
pub const PEAK: u16 = u16::MAX;

/// The number of distinct values a sample of the internal plane carries.
pub const LEVELS: usize = (u16::MAX as usize) + 1;

/// The number of distinct values an eight bit sample carries.
pub const EIGHT_BIT_LEVELS: usize = 256;

/// The factor that carries an eight bit sample into the internal plane.
///
/// Two hundred and fifty seven is the factor that carries the whole of the
/// eight bit range onto the whole of the sixteen bit range: the largest eight
/// bit sample times this factor is the largest sixteen bit sample.
pub const EIGHT_BIT_SCALE: u16 = 257;

/// The luma coefficients of the high definition range.
///
/// These are the coefficients the standard publishes for the range. They do
/// not sum to one by accident: they are the weights that turn a linear light
/// into the luma a picture carries.
pub const LUMA_WEIGHTS: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// The divisor that carries the red difference signal to full scale.
///
/// A difference signal is the difference between one channel and the luma,
/// and the luma already carries part of that channel. Dividing by twice the
/// part the channel does not carry puts a full scale primary of that channel
/// at one half, which is the edge of the square the difference signals live
/// in.
pub const RED_DIFFERENCE_SCALE: f64 = 2.0 * (1.0 - LUMA_WEIGHTS[0]);

/// The divisor that carries the blue difference signal to full scale.
pub const BLUE_DIFFERENCE_SCALE: f64 = 2.0 * (1.0 - LUMA_WEIGHTS[2]);

/// The edge of the square the difference signals live in.
///
/// A primary at full scale lands exactly on this edge, because a difference
/// signal is divided by twice the part of the luma its own primary does not
/// carry. The square is therefore the boundary of what the space can produce
/// and not a number chosen for the scope: a sample that falls outside it is
/// outside the space the picture was made in.
pub const CHROMA_EDGE: f64 = (1.0 - LUMA_WEIGHTS[0]) / RED_DIFFERENCE_SCALE;

/// The low edge of the legal video range, as a part of full scale.
///
/// The video range of the standard reserves sixty four levels below black in
/// a range of one thousand and twenty three, and the scopes measure against
/// that boundary rather than against the edges of the sample plane.
pub const VIDEO_LOW: f64 = 64.0 / 1023.0;

/// The high edge of the legal video range, as a part of full scale.
pub const VIDEO_HIGH: f64 = 940.0 / 1023.0;

/// The mid grey the midtone wheel turns around, as a part of full scale.
///
/// Half of the sample range is the neutral place for a midtone control: a
/// control that turns around it leaves black and white where they are and
/// moves everything between them.
pub const MID_GREY: f64 = 0.5;

/// Carries a sample of the internal plane into the normalised range.
pub fn unit(sample: u16) -> f64 {
    sample as f64 / PEAK as f64
}

/// Carries a normalised value back onto the sixteen bit grid.
///
/// The value is rounded to the nearest sample and held inside the range the
/// plane carries. A value that is not a number is held at black, which is
/// the only reading a broken sample can have.
fn sample_of(value: f64) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    let rounded = (value * PEAK as f64).round();
    if rounded <= 0.0 {
        0
    } else if rounded >= PEAK as f64 {
        PEAK
    } else {
        rounded as u16
    }
}

/// The number of workers to use for a job of the given size.
pub fn worker_count(asked: usize) -> usize {
    let available = crate::memory_budget::host_cpu_cores();
    if asked == 0 {
        available
    } else {
        asked.min(available)
    }
}

/// Cuts a plane of rows into bands of whole rows, at most one per worker.
///
/// The bands cover every row once and in order, so the result of a stage
/// never depends on which worker was free.
fn row_bands(height: usize, workers: usize) -> Vec<(usize, usize)> {
    let workers = worker_count(workers).min(height.max(1));
    let band = height.div_ceil(workers);
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < height {
        let end = start.saturating_add(band).min(height);
        bands.push((start, end));
        start = end;
    }
    bands
}

// ---------------------------------------------------------------------------
// The picture
// ---------------------------------------------------------------------------

/// A picture as three planes of sixteen bit samples.
///
/// The planes are held apart rather than interleaved so that a stage that
/// works on one channel does not touch the others, and so that a scope can
/// read one channel without carrying the rest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The width of the picture in pixels.
    pub width: usize,
    /// The height of the picture in pixels.
    pub height: usize,
    /// The red samples, row by row, left to right.
    pub red: Vec<u16>,
    /// The green samples, row by row, left to right.
    pub green: Vec<u16>,
    /// The blue samples, row by row, left to right.
    pub blue: Vec<u16>,
    pub depth: u8,
    pub alpha: Option<Vec<u16>>,
    pub primaries: Option<u16>,
    pub transfer: Option<u16>,
    pub matrix: Option<u16>,
}

impl Frame {
    /// A picture of the given geometry, every sample black.
    pub fn new(width: usize, height: usize) -> R<Frame> {
        if width == 0 || height == 0 {
            return Err("A picture needs at least one row and one column".into());
        }
        let samples = width
            .checked_mul(height)
            .ok_or_else(|| format!("A {width} by {height} picture overflows host geometry"))?;
        let _lease = reserve_budget(frame_bytes_for(samples)?)?;
        Ok(Frame {
            width,
            height,
            red: try_zeroed_vec(samples, 0u16, "the red plane")?,
            green: try_zeroed_vec(samples, 0u16, "the green plane")?,
            blue: try_zeroed_vec(samples, 0u16, "the blue plane")?,
            depth: 16,
            alpha: None,
            primaries: None,
            transfer: None,
            matrix: None,
        })
    }

    pub fn solid(width: usize, height: usize, value: u16) -> R<Frame> {
        let mut frame = Self::new(width, height)?;
        for plane in [&mut frame.red, &mut frame.green, &mut frame.blue] {
            plane.fill(value);
        }
        Ok(frame)
    }

    /// The luma coefficients the picture's own matrix asks for.
    pub fn weights(&self) -> [f64; 3] {
        match self
            .matrix
            .filter(|&code| code != 0 && code != 2)
            .or(self.primaries)
        {
            Some(9 | 10) => [0.2627, 0.6780, 0.0593],
            Some(5 | 6) => [0.299, 0.587, 0.114],
            Some(7) => [0.212, 0.701, 0.087],
            Some(4) => [0.30, 0.59, 0.11],
            _ => LUMA_WEIGHTS,
        }
    }

    /// Convert the display copy to SDR. The grade and file writer always
    /// receive the original coded signal, including super-white HDR detail.
    pub(crate) fn display_rgb(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let Some(transfer @ (16 | 18)) = self.transfer else {
            return self.to_eight_bit();
        };
        let mut rgb = (
            Vec::with_capacity(self.red.len()),
            Vec::with_capacity(self.red.len()),
            Vec::with_capacity(self.red.len()),
        );
        let weights = self.weights();
        for i in 0..self.red.len() {
            let [r, g, b] = if transfer == 18 {
                // ITU-R BT.2100 Table 5: HLG OOTF scales scene-linear RGB by
                // scene luminance Y_s^(gamma - 1) so saturated hues stay stable.
                let scene = [self.red[i], self.green[i], self.blue[i]]
                    .map(|v| hlg_oetf_inv(unit(v)));
                let ys = (weights[0] * scene[0] + weights[1] * scene[1] + weights[2] * scene[2])
                    .max(0.0);
                let ootf = if ys > 0.0 { 1000.0 * ys.powf(0.2) } else { 0.0 };
                scene.map(|v| v * ootf)
            } else {
                [self.red[i], self.green[i], self.blue[i]]
                    .map(|v| display_nits(unit(v), transfer))
            };
            let display = if self.primaries == Some(9) {
                [
                    1.66049 * r - 0.58764 * g - 0.07285 * b,
                    -0.12455 * r + 1.1329 * g - 0.00835 * b,
                    -0.01815 * r - 0.10058 * g + 1.11873 * b,
                ]
            } else {
                [r, g, b]
            };
            // Common gain preserves hue through the highlight roll-off.
            let gain = 1.0 / (100.0 + display.into_iter().fold(0.0, f64::max));
            let [r, g, b] = display.map(|v| {
                let linear = (v * gain).clamp(0.0, 1.0);
                let encoded = if linear <= 0.0031308 {
                    12.92 * linear
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                (255.0 * encoded).round() as u8
            });
            rgb.0.push(r);
            rgb.1.push(g);
            rgb.2.push(b);
        }
        rgb
    }

    /// A picture lifted from three eight bit planes.
    ///
    /// The lift carries the whole of the eight bit range onto the whole of
    /// the sixteen bit range, so a picture that was eight bit all the way
    /// through keeps every value it had and gains no value it did not.
    pub fn from_eight_bit(
        width: usize,
        height: usize,
        red: &[u8],
        green: &[u8],
        blue: &[u8],
    ) -> R<Frame> {
        if width == 0 || height == 0 {
            return Err("A picture needs at least one row and one column".into());
        }
        let need = width
            .checked_mul(height)
            .ok_or_else(|| format!("A {width} by {height} picture overflows host geometry"))?;
        for (name, plane) in [("red", red), ("green", green), ("blue", blue)] {
            if plane.len() != need {
                return Err(format!(
                    "The {name} plane carries {} samples, a {} by {} picture needs {}",
                    plane.len(),
                    width,
                    height,
                    need
                ));
            }
        }
        let _lease = reserve_budget(frame_bytes_for(need)?)?;
        let lift_plane = |plane: &[u8], what: &str| -> R<Vec<u16>> {
            let mut out = Vec::new();
            out.try_reserve_exact(need).map_err(|error| {
                format!("Could not allocate {need} entries for {what}: {error}")
            })?;
            out.extend(plane.iter().map(|s| *s as u16 * EIGHT_BIT_SCALE));
            Ok(out)
        };
        Ok(Frame {
            width,
            height,
            red: lift_plane(red, "the red plane")?,
            green: lift_plane(green, "the green plane")?,
            blue: lift_plane(blue, "the blue plane")?,
            depth: 8,
            alpha: None,
            primaries: None,
            transfer: None,
            matrix: None,
        })
    }

    /// The sample at a position, as the three channels.
    pub fn sample(&self, x: usize, y: usize) -> [u16; 3] {
        let index = y * self.width + x;
        [self.red[index], self.green[index], self.blue[index]]
    }

    /// Writes the sample at a position.
    pub fn set(&mut self, x: usize, y: usize, sample: [u16; 3]) {
        let index = y * self.width + x;
        self.red[index] = sample[0];
        self.green[index] = sample[1];
        self.blue[index] = sample[2];
    }

    /// The luma of every sample of the picture, in the internal plane.
    ///
    /// The luma is the weighted sum of the three channels the standard
    /// publishes for the range, carried onto the sixteen bit grid once.
    pub fn luma(&self) -> Vec<u16> {
        let weights = self.weights();
        let mut out = Vec::with_capacity(self.red.len());
        for index in 0..self.red.len() {
            let value = weights[0] * unit(self.red[index])
                + weights[1] * unit(self.green[index])
                + weights[2] * unit(self.blue[index]);
            out.push(sample_of(value));
        }
        out
    }

    /// The picture as three eight bit planes.
    ///
    /// The narrowing happens here and nowhere else in the module: a picture
    /// that is graded, keyed and passed through a table is rounded once, on
    /// the way out, to the eight bit grid the plane it is handed to carries.
    pub fn to_eight_bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let narrow = |plane: &Vec<u16>| -> Vec<u8> {
            plane
                .iter()
                .map(|sample| {
                    let value = (*sample as f64) * unit_of_eight();
                    let rounded = value.round().clamp(0.0, (EIGHT_BIT_LEVELS - 1) as f64);
                    rounded as u8
                })
                .collect()
        };
        (narrow(&self.red), narrow(&self.green), narrow(&self.blue))
    }
}

fn hlg_oetf_inv(signal: f64) -> f64 {
    let e = signal.clamp(0.0, 1.0);
    if e <= 0.5 {
        e * e / 3.0
    } else {
        (((e - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0
    }
}

/// PQ absolute display luminance, or HLG on a 1000 cd/m² reference display.
fn display_nits(signal: f64, transfer: u16) -> f64 {
    let e = signal.clamp(0.0, 1.0);
    match transfer {
        16 => {
            let p = e.powf(32.0 / 2523.0);
            let denom = (2413.0 / 128.0 - 2392.0 / 128.0 * p).max(1e-12);
            10000.0
                * ((p - 3424.0 / 4096.0).max(0.0) / denom)
                    .powf(16384.0 / 2610.0)
        }
        18 => 1000.0 * hlg_oetf_inv(e).powf(1.2),
        _ => 100.0 * e.powf(2.4),
    }
}

/// The value that carries the largest sixteen bit sample onto the largest
/// eight bit sample.
fn unit_of_eight() -> f64 {
    (EIGHT_BIT_LEVELS - 1) as f64 / PEAK as f64
}

/// Runs one stage of the grading over every sample of a picture.
///
/// The picture is cut into bands of whole rows and every band is transformed
/// on its own worker. The bands are joined in the order they were cut, so
/// the result does not depend on which worker was free.
fn transform(
    frame: &Frame,
    workers: usize,
    work: impl Fn(usize, usize, [u16; 3]) -> [u16; 3] + Sync,
) -> Frame {
    let width = frame.width;
    let height = frame.height;
    let work = &work;
    let mut red = Vec::with_capacity(width * height);
    let mut green = Vec::with_capacity(width * height);
    let mut blue = Vec::with_capacity(width * height);
    for (band_red, band_green, band_blue) in measure_bands(height, workers, |row_start, row_end| {
        let mut red = Vec::with_capacity((row_end - row_start) * width);
        let mut green = Vec::with_capacity((row_end - row_start) * width);
        let mut blue = Vec::with_capacity((row_end - row_start) * width);
        for y in row_start..row_end {
            for x in 0..width {
                let sample = work(x, y, frame.sample(x, y));
                red.push(sample[0]);
                green.push(sample[1]);
                blue.push(sample[2]);
            }
        }
        (red, green, blue)
    }) {
        red.extend(band_red);
        green.extend(band_green);
        blue.extend(band_blue);
    }
    Frame {
        width,
        height,
        red,
        green,
        blue,
        depth: frame.depth,
        alpha: frame.alpha.clone(),
        primaries: frame.primaries,
        transfer: frame.transfer,
        matrix: frame.matrix,
    }
}

// ---------------------------------------------------------------------------
// The three-way grading
// ---------------------------------------------------------------------------

/// One colour wheel: a per-channel control over one tonal zone.
///
/// A wheel is called a wheel because its three controls place a point in the
/// colour space rather than one number: pushing one channel above the other
/// two moves the zone the wheel owns toward that channel's hue, and pushing
/// all three together moves it along the tone. A wheel that carries zero on
/// every channel leaves the zone alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wheel {
    /// The control over the red samples.
    pub red: f64,
    /// The control over the green samples.
    pub green: f64,
    /// The control over the blue samples.
    pub blue: f64,
}

impl Wheel {
    /// A wheel that leaves every channel alone.
    pub fn neutral() -> Wheel {
        Wheel {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
        }
    }

    /// A wheel with the given per-channel controls.
    pub fn new(red: f64, green: f64, blue: f64) -> Wheel {
        Wheel { red, green, blue }
    }

    /// The control the wheel carries on one channel.
    fn at(self, index: usize) -> f64 {
        match index {
            0 => self.red,
            1 => self.green,
            _ => self.blue,
        }
    }
}

/// The three-way grading of a picture: one wheel per tonal zone.
///
/// The three wheels own three zones of the tone and are applied in the order
/// a grading session works them: the shadows first, then the midtones, then
/// the highlights.
///
/// - The shadow wheel moves the black point. Its control is worth nothing at
///   white and everything at black, so raising it lifts the shadows without
///   touching the highlights, and lowering it crushes them.
/// - The midtone wheel turns the power of the midtones around the mid grey.
///   Black and white are left where they are and everything between them
///   moves toward black or toward white with the sign of the control.
/// - The highlight wheel scales the whole signal. Its effect is largest where
///   the samples are largest, which is why it is the highlight control.
///
/// A grading with every wheel neutral and the mid grey at its default leaves
/// the picture exactly as it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grade {
    /// The shadow wheel.
    pub lift: Wheel,
    /// The midtone wheel.
    pub gamma: Wheel,
    /// The highlight wheel.
    pub gain: Wheel,
    /// The mid grey the midtone wheel turns around, as a part of full scale.
    pub pivot: f64,
}

impl Default for Grade {
    fn default() -> Grade {
        Grade {
            lift: Wheel::neutral(),
            gamma: Wheel::neutral(),
            gain: Wheel::neutral(),
            pivot: MID_GREY,
        }
    }
}

impl Grade {
    /// A grading that leaves the picture alone.
    pub fn neutral() -> Grade {
        Grade::default()
    }

    /// The controls of the three channels, in the order the stage applies
    /// them and in the form the stage uses them.
    fn channels(&self) -> R<[ChannelGrade; 3]> {
        let mut out = [ChannelGrade {
            lift: 0.0,
            exponent: 1.0,
            scale: 1.0,
        }; 3];
        for index in 0..3 {
            let lift = self.lift.at(index);
            let midtone = self.gamma.at(index);
            let highlight = self.gain.at(index);
            for (name, value) in [
                ("shadow", lift),
                ("midtone", midtone),
                ("highlight", highlight),
            ] {
                if !value.is_finite() {
                    let channel = ["red", "green", "blue"][index];
                    return Err(format!(
                        "The {name} wheel carries {value} on {channel}, which is not a number"
                    ));
                }
            }
            let exponent = 1.0 + midtone;
            if exponent <= 0.0 {
                let channel = ["red", "green", "blue"][index];
                return Err(format!(
                    "The midtone wheel carries {midtone} on {channel}, which turns the midtones \
                     past the point where they invert"
                ));
            }
            let scale = 1.0 + highlight;
            if scale < 0.0 {
                let channel = ["red", "green", "blue"][index];
                return Err(format!(
                    "The highlight wheel carries {highlight} on {channel}, which turns the \
                     highlights past black"
                ));
            }
            out[index] = ChannelGrade {
                lift,
                exponent,
                scale,
            };
        }
        if !(self.pivot > 0.0 && self.pivot < 1.0) {
            return Err(format!(
                "The midtone control turns around {}, which is not inside the range of the \
                 picture",
                self.pivot
            ));
        }
        Ok(out)
    }

    /// Grades a picture.
    ///
    /// Every sample is carried through the three wheels in the order the
    /// shadows, the midtones and the highlights are worked, and put back on
    /// the sixteen bit grid once at the end. The picture is cut into bands of
    /// whole rows and every band is graded on its own worker; `workers` of
    /// zero asks for the machine's core count.
    pub fn apply(&self, frame: &Frame, workers: usize) -> R<Frame> {
        let channels = self.channels()?;
        let pivot = self.pivot;
        Ok(transform(frame, workers, move |_x, _y, sample| {
            let mut out = [0u16; 3];
            for index in 0..3 {
                let value = grade_sample(unit(sample[index]), &channels[index], pivot);
                out[index] = sample_of(value);
            }
            out
        }))
    }
}

/// The controls of one channel through the three wheels, in the form the
/// wheels use them.
#[derive(Clone, Copy, Debug)]
struct ChannelGrade {
    /// The amount the black point moves.
    lift: f64,
    /// The power the midtones are raised to.
    exponent: f64,
    /// The factor the whole signal is scaled by.
    scale: f64,
}

/// One sample of one channel through the three wheels.
///
/// The shadow control is worth nothing at white and everything at black, the
/// midtone control turns around the mid grey and leaves both ends of the
/// range where they are, and the highlight control scales the result.
fn grade_sample(value: f64, controls: &ChannelGrade, pivot: f64) -> f64 {
    let lifted = value + controls.lift * (1.0 - value);
    let base = lifted.max(0.0);
    let mid = if controls.exponent == 1.0 {
        base
    } else if base <= pivot {
        pivot * (base / pivot).powf(controls.exponent)
    } else {
        pivot + (1.0 - pivot) * ((base - pivot) / (1.0 - pivot)).powf(controls.exponent)
    };
    mid * controls.scale
}

// ---------------------------------------------------------------------------
// The tone curves
// ---------------------------------------------------------------------------

/// One control point of a tone curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    /// Where the point sits along the tonal range, from black to white.
    pub position: f64,
    /// The value the point maps to.
    pub value: f64,
}

/// A tone curve: a monotone path through control points.
///
/// The path is a cubic through every control point with the slope at each
/// point chosen so that the path never rises where the points fall and never
/// falls where the points rise, and never overshoots a point it was not
/// asked to pass. A curve that would overshoot turns a shadow into a
/// highlight that was never in the picture, so the slope is limited to keep
/// the path inside the values of the points around it.
///
/// A curve with two points is the straight line between them, and a curve
/// through black and white with the slope of one is the line itself.
#[derive(Clone, Debug, PartialEq)]
pub struct ToneCurve {
    /// The control points, in the order of their positions.
    pub points: Vec<CurvePoint>,
    /// The slope of the path at every control point.
    tangents: Vec<f64>,
}

impl ToneCurve {
    /// The straight line from black to white.
    pub fn line() -> ToneCurve {
        ToneCurve {
            points: vec![
                CurvePoint {
                    position: 0.0,
                    value: 0.0,
                },
                CurvePoint {
                    position: 1.0,
                    value: 1.0,
                },
            ],
            tangents: vec![1.0, 1.0],
        }
    }

    /// A curve through the given control points.
    ///
    /// The points must be at least two, must sit at places that rise, must
    /// sit inside the range of the picture and must carry values that are
    /// numbers.
    pub fn through(points: Vec<CurvePoint>) -> R<ToneCurve> {
        if points.len() < 2 {
            return Err(format!(
                "A tone curve carries {} control points and needs at least two",
                points.len()
            ));
        }
        for point in &points {
            if !point.position.is_finite() || !point.value.is_finite() {
                return Err(format!(
                    "A tone curve carries the control point at {}, which is not a number",
                    point.position
                ));
            }
            if !(point.position >= 0.0 && point.position <= 1.0) {
                return Err(format!(
                    "A tone curve carries a control point at {}, which is outside the range of \
                     the picture",
                    point.position
                ));
            }
        }
        for index in 1..points.len() {
            if points[index].position <= points[index - 1].position {
                return Err(format!(
                    "A tone curve carries the control point at {} after the one at {}, so the \
                     path does not rise",
                    points[index].position,
                    points[index - 1].position
                ));
            }
        }
        let tangents = monotone_tangents(&points);
        Ok(ToneCurve { points, tangents })
    }

    /// The value the curve maps a place of the tonal range to.
    ///
    /// A place inside the range the points cover is read off the cubic that
    /// passes through them. A place outside it is read off the end segment
    /// carried straight on, so a curve that only describes the shadows keeps
    /// describing them below the first point and a curve that only describes
    /// the highlights keeps describing them above the last.
    pub fn map(&self, position: f64) -> f64 {
        let points = &self.points;
        let last = points.len() - 1;
        if position <= points[0].position {
            return points[0].value + self.tangents[0] * (position - points[0].position);
        }
        if position >= points[last].position {
            return points[last].value + self.tangents[last] * (position - points[last].position);
        }
        let index = points
            .partition_point(|point| point.position <= position)
            .saturating_sub(1)
            .min(last - 1);
        let x0 = points[index].position;
        let x1 = points[index + 1].position;
        let span = x1 - x0;
        let t = (position - x0) / span;
        hermite(
            points[index].value,
            points[index + 1].value,
            self.tangents[index],
            self.tangents[index + 1],
            span,
            t,
        )
    }
}

/// The slope of the curve at every control point, chosen to keep the path
/// monotone.
///
/// The slope at an interior point is the mean of the two slopes beside it,
/// or nothing at all where the path changes direction, and every slope is
/// then limited so that the cubic over a segment cannot leave the values of
/// the two points that bound it.
fn monotone_tangents(points: &[CurvePoint]) -> Vec<f64> {
    let count = points.len();
    let mut slopes = vec![0.0; count - 1];
    for index in 0..count - 1 {
        let span = points[index + 1].position - points[index].position;
        slopes[index] = (points[index + 1].value - points[index].value) / span;
    }
    let mut tangents = vec![0.0; count];
    tangents[0] = slopes[0];
    tangents[count - 1] = slopes[count - 2];
    for index in 1..count - 1 {
        if slopes[index - 1] * slopes[index] <= 0.0 {
            tangents[index] = 0.0;
        } else {
            tangents[index] = 0.5 * (slopes[index - 1] + slopes[index]);
        }
    }
    for index in 0..count - 1 {
        if slopes[index] == 0.0 {
            tangents[index] = 0.0;
            tangents[index + 1] = 0.0;
            continue;
        }
        let first = tangents[index] / slopes[index];
        let second = tangents[index + 1] / slopes[index];
        let length = (first * first + second * second).sqrt();
        if length > 3.0 {
            let limit = 3.0 / length;
            tangents[index] = limit * first * slopes[index];
            tangents[index + 1] = limit * second * slopes[index];
        }
    }
    tangents
}

/// The value of a cubic between two points at a place along the segment.
///
/// The place is a fraction of the segment and the slopes are the slopes of
/// the curve at its two ends, so the cubic meets both points with the slope
/// the curve was asked to have there.
fn hermite(start: f64, end: f64, start_slope: f64, end_slope: f64, span: f64, t: f64) -> f64 {
    let squared = t * t;
    let cubed = squared * t;
    let basis_start = 2.0 * cubed - 3.0 * squared + 1.0;
    let basis_start_slope = cubed - 2.0 * squared + t;
    let basis_end = -2.0 * cubed + 3.0 * squared;
    let basis_end_slope = cubed - squared;
    basis_start * start
        + basis_start_slope * span * start_slope
        + basis_end * end
        + basis_end_slope * span * end_slope
}

/// The tone curves of one picture.
///
/// The luma curve owns the shape of the whole picture and the channel curves
/// own the shape of each channel. The luma curve is applied first and it
/// carries the chroma with it: a sample is scaled by the ratio of the new
/// luma to the old, which leaves its hue and its saturation where they were
/// and moves only how much light it carries. A sample whose luma is black is
/// black in every channel, so the curve decides what black becomes.
///
/// Both curves are applied in one pass over the picture, so a sample is put
/// back on the sixteen bit grid once and not twice.
#[derive(Clone, Debug, PartialEq)]
pub struct ToneMaps {
    /// The curve applied to the luma of every sample.
    pub luma: ToneCurve,
    /// The curve applied to the red samples.
    pub red: ToneCurve,
    /// The curve applied to the green samples.
    pub green: ToneCurve,
    /// The curve applied to the blue samples.
    pub blue: ToneCurve,
}

impl Default for ToneMaps {
    fn default() -> ToneMaps {
        ToneMaps {
            luma: ToneCurve::line(),
            red: ToneCurve::line(),
            green: ToneCurve::line(),
            blue: ToneCurve::line(),
        }
    }
}

impl ToneMaps {
    /// The curves that leave the picture alone.
    pub fn neutral() -> ToneMaps {
        ToneMaps::default()
    }

    /// Applies the tone curves to a picture.
    ///
    /// The picture is cut into bands of whole rows and every band is
    /// transformed on its own worker; `workers` of zero asks for the
    /// machine's core count.
    pub fn apply(&self, frame: &Frame, workers: usize) -> R<Frame> {
        let weights = frame.weights();
        let luma = &self.luma;
        let red = &self.red;
        let green = &self.green;
        let blue = &self.blue;
        Ok(transform(frame, workers, move |_x, _y, sample| {
            let r = unit(sample[0]);
            let g = unit(sample[1]);
            let b = unit(sample[2]);
            let y = weights[0] * r + weights[1] * g + weights[2] * b;
            let (r, g, b) = if y > 0.0 {
                let scale = luma.map(y) / y;
                (r * scale, g * scale, b * scale)
            } else {
                let black = luma.map(0.0);
                (black, black, black)
            };
            [
                sample_of(red.map(r)),
                sample_of(green.map(g)),
                sample_of(blue.map(b)),
            ]
        }))
    }
}

// ---------------------------------------------------------------------------
// The hue, saturation and luminance keyer
// ---------------------------------------------------------------------------

/// A colour in hue, saturation and luminance.
///
/// The hue is the angle of the colour around the colour circle, measured in
/// degrees from red: yellow sits at sixty, green at one hundred and twenty,
/// cyan at one hundred and eighty, blue at two hundred and forty and magenta
/// at three hundred. The saturation and the luminance are parts of full
/// scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hsl {
    /// The hue of the colour, in degrees from red.
    pub hue: f64,
    /// The saturation of the colour, as a part of full scale.
    pub saturation: f64,
    /// The luminance of the colour, as a part of full scale.
    pub luminance: f64,
}

impl Hsl {
    /// The colour the given channels make.
    ///
    /// The channels are carried in the normalised range. A colour with no
    /// difference between its channels carries no hue and no saturation, and
    /// its luminance is the level all three channels share.
    pub fn from_channels(red: f64, green: f64, blue: f64) -> Hsl {
        let high = red.max(green).max(blue);
        let low = red.min(green).min(blue);
        let luminance = 0.5 * (high + low);
        let difference = high - low;
        if difference <= 0.0 {
            return Hsl {
                hue: 0.0,
                saturation: 0.0,
                luminance,
            };
        }
        let saturation = if luminance > 0.5 {
            difference / (2.0 - high - low)
        } else {
            difference / (high + low)
        };
        let hue = if high == red {
            (green - blue) / difference + if green < blue { 6.0 } else { 0.0 }
        } else if high == green {
            (blue - red) / difference + 2.0
        } else {
            (red - green) / difference + 4.0
        };
        Hsl {
            hue: hue * 60.0,
            saturation,
            luminance,
        }
    }

    /// The channels the colour is made of.
    pub fn to_channels(self) -> [f64; 3] {
        if self.saturation <= 0.0 {
            let level = self.luminance.clamp(0.0, 1.0);
            return [level, level, level];
        }
        let luminance = self.luminance.clamp(0.0, 1.0);
        let saturation = self.saturation.clamp(0.0, 1.0);
        let high = if luminance < 0.5 {
            luminance * (1.0 + saturation)
        } else {
            luminance + saturation - luminance * saturation
        };
        let low = 2.0 * luminance - high;
        let turn = self.hue.rem_euclid(360.0) / 360.0;
        [
            channel_at(low, high, turn + 1.0 / 3.0),
            channel_at(low, high, turn),
            channel_at(low, high, turn - 1.0 / 3.0),
        ]
    }
}

/// One channel of a colour, read off the ramp from the low edge of the
/// channel to the high edge of it.
fn channel_at(low: f64, high: f64, turn: f64) -> f64 {
    let place = turn.rem_euclid(1.0);
    if place < 1.0 / 6.0 {
        return low + (high - low) * 6.0 * place;
    }
    if place < 0.5 {
        return high;
    }
    if place < 2.0 / 3.0 {
        return low + (high - low) * 6.0 * (2.0 / 3.0 - place);
    }
    low
}

/// A range of colours in hue, saturation and luminance.
///
/// A range holds every colour whose hue, saturation and luminance all sit
/// inside its edges. The hue edges may wrap around the colour circle, so a
/// range that runs from three hundred and fifty degrees to ten degrees holds
/// the colours around red.
///
/// The edges are softened by the amount each softness carries: a colour that
/// sits further than the softness from an edge is held by nothing at all, a
/// colour that sits on an edge is held by everything, and the fall between
/// them follows a curve that starts and ends flat. A softness of nothing
/// makes the edge hard, and a colour on the wrong side of a hard edge is held
/// by nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HslRange {
    /// The low edge of the hue range, in degrees from red.
    pub hue_low: f64,
    /// The high edge of the hue range, in degrees from red.
    pub hue_high: f64,
    /// How far the hue edges are softened, in degrees.
    pub hue_softness: f64,
    /// The low edge of the saturation range, as a part of full scale.
    pub saturation_low: f64,
    /// The high edge of the saturation range, as a part of full scale.
    pub saturation_high: f64,
    /// How far the saturation edges are softened, as a part of full scale.
    pub saturation_softness: f64,
    /// The low edge of the luminance range, as a part of full scale.
    pub luminance_low: f64,
    /// The high edge of the luminance range, as a part of full scale.
    pub luminance_high: f64,
    /// How far the luminance edges are softened, as a part of full scale.
    pub luminance_softness: f64,
}

impl HslRange {
    /// The range that holds every colour.
    pub fn everything() -> HslRange {
        HslRange {
            hue_low: 0.0,
            hue_high: 360.0,
            hue_softness: 0.0,
            saturation_low: 0.0,
            saturation_high: 1.0,
            saturation_softness: 0.0,
            luminance_low: 0.0,
            luminance_high: 1.0,
            luminance_softness: 0.0,
        }
    }

    /// How much of a colour falls inside the range, as a part of full scale.
    ///
    /// The three quantities are read one at a time and multiplied together,
    /// so a colour that falls outside any one of them is held by nothing at
    /// all and a colour that falls inside all three is held by everything.
    pub fn holds(&self, colour: &Hsl) -> f64 {
        let hue = edge_weight(
            hue_distance(colour.hue, self.hue_low, self.hue_high),
            self.hue_softness,
        );
        if hue <= 0.0 {
            return 0.0;
        }
        let saturation = edge_weight(
            distance_outside(colour.saturation, self.saturation_low, self.saturation_high),
            self.saturation_softness,
        );
        if saturation <= 0.0 {
            return 0.0;
        }
        let luminance = edge_weight(
            distance_outside(colour.luminance, self.luminance_low, self.luminance_high),
            self.luminance_softness,
        );
        hue * saturation * luminance
    }
}

/// How far a hue sits outside a range that runs from one edge to the other
/// around the colour circle.
fn hue_distance(hue: f64, low: f64, high: f64) -> f64 {
    let raw = high - low;
    let span = if raw >= 360.0 {
        360.0
    } else {
        raw.rem_euclid(360.0)
    };
    let above = (hue - low).rem_euclid(360.0);
    if above <= span {
        return 0.0;
    }
    (above - span).min(360.0 - above)
}

/// How far a value sits outside the range between two edges.
fn distance_outside(value: f64, low: f64, high: f64) -> f64 {
    if value < low {
        low - value
    } else if value > high {
        value - high
    } else {
        0.0
    }
}

/// How much of a quantity a distance from an edge is worth.
///
/// The weight falls from everything at the edge to nothing one softness away
/// along a curve that starts and ends flat, so a colour that sits just
/// outside a soft edge is held by almost nothing and a colour that sits just
/// inside it is held by almost everything.
fn edge_weight(distance: f64, softness: f64) -> f64 {
    if softness <= 0.0 {
        return if distance <= 0.0 { 1.0 } else { 0.0 };
    }
    let place = (distance / softness).clamp(0.0, 1.0);
    let smooth = place * place * (3.0 - 2.0 * place);
    1.0 - smooth
}

/// What a key does inside the colours it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyCorrection {
    /// The turn applied to the hue, in degrees.
    pub hue_turn: f64,
    /// The factor the saturation is scaled by.
    pub saturation: f64,
    /// The factor the luminance is scaled by.
    pub luminance: f64,
}

impl Default for KeyCorrection {
    fn default() -> KeyCorrection {
        KeyCorrection {
            hue_turn: 0.0,
            saturation: 1.0,
            luminance: 1.0,
        }
    }
}

impl KeyCorrection {
    /// A correction that leaves the colours alone.
    pub fn neutral() -> KeyCorrection {
        KeyCorrection::default()
    }
}

/// One key: a range of colours and the correction applied inside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    /// The colours the key holds.
    pub range: HslRange,
    /// The correction the key applies.
    pub correction: KeyCorrection,
}

/// The keys of one picture.
///
/// The keys are applied in order and every key is applied to the picture the
/// keys before it left, so a key that holds a colour an earlier key has
/// already moved reads the moved colour. A key with no correction and a range
/// that holds everything leaves the picture alone.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Keyer {
    /// The keys, in the order they are applied.
    pub keys: Vec<Key>,
}

impl Keyer {
    /// A keyer with the given keys.
    pub fn new(keys: Vec<Key>) -> Keyer {
        Keyer { keys }
    }

    /// Applies the keys to a picture.
    ///
    /// Every sample is read as a colour, held by the matte of every key in
    /// turn and blended toward the colour that key corrects it to by the
    /// amount of the hold. The picture is cut into bands of whole rows and
    /// every band is keyed on its own worker; `workers` of zero asks for the
    /// machine's core count.
    pub fn apply(&self, frame: &Frame, workers: usize) -> R<Frame> {
        for (index, key) in self.keys.iter().enumerate() {
            for (name, value) in [
                ("the hue turn", key.correction.hue_turn),
                ("the saturation factor", key.correction.saturation),
                ("the luminance factor", key.correction.luminance),
            ] {
                if !value.is_finite() {
                    return Err(format!(
                        "Key {index} carries {value} for {name}, which is not a number"
                    ));
                }
            }
            if key.correction.saturation < 0.0 || key.correction.luminance < 0.0 {
                return Err(format!(
                    "Key {index} carries a negative factor, which turns the colour into its \
                     opposite rather than scaling it"
                ));
            }
        }
        let keys = &self.keys;
        Ok(transform(frame, workers, move |_x, _y, sample| {
            let mut red = unit(sample[0]);
            let mut green = unit(sample[1]);
            let mut blue = unit(sample[2]);
            for key in keys.iter() {
                let colour = Hsl::from_channels(red, green, blue);
                let hold = key.range.holds(&colour);
                if hold <= 0.0 {
                    continue;
                }
                let moved = Hsl {
                    hue: (colour.hue + key.correction.hue_turn).rem_euclid(360.0),
                    saturation: (colour.saturation * key.correction.saturation).clamp(0.0, 1.0),
                    luminance: (colour.luminance * key.correction.luminance).clamp(0.0, 1.0),
                };
                let corrected = moved.to_channels();
                red = red * (1.0 - hold) + corrected[0] * hold;
                green = green * (1.0 - hold) + corrected[1] * hold;
                blue = blue * (1.0 - hold) + corrected[2] * hold;
            }
            [sample_of(red), sample_of(green), sample_of(blue)]
        }))
    }
}

// ---------------------------------------------------------------------------
// The cube look up table
// ---------------------------------------------------------------------------

/// A one dimensional cube table: one curve per channel.
///
/// The nodes sit at evenly spaced places across the range of the table and
/// the value between two nodes is read off the straight line between them.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveTable {
    /// The number of nodes every channel curve carries.
    pub size: usize,
    /// The nodes, node by node, three channels each.
    pub samples: Vec<[f64; 3]>,
}

impl CurveTable {
    /// Reads the table at a place in the normalised range.
    ///
    /// A place outside the range is held at the nearest node, because the
    /// table carries nothing about what lies beyond its ends.
    pub fn map(&self, value: [f64; 3]) -> [f64; 3] {
        let last = self.size.saturating_sub(1);
        let mut out = [0.0; 3];
        for channel in 0..3 {
            let place = (value[channel].max(0.0) * last as f64).clamp(0.0, last as f64);
            let whole = place.floor();
            let index = (whole as usize).min(last);
            let next = (index + 1).min(last);
            let between = place - whole;
            let low = self
                .samples
                .get(index)
                .map(|sample| sample[channel])
                .unwrap_or(0.0);
            let high = self
                .samples
                .get(next)
                .map(|sample| sample[channel])
                .unwrap_or(low);
            out[channel] = low + (high - low) * between;
        }
        out
    }
}

/// A cube look up table: a one dimensional table and a three dimensional grid.
///
/// The three dimensional grid holds one sample per node of a cube, and the
/// order the samples are held in is the order the file format publishes: the
/// red index runs fastest, then the green, then the blue. A file may carry a
/// one dimensional table as well, and where it does the one dimensional table
/// is read first and the grid second.
///
/// The range of input the table covers is the range the file declares. A
/// sample that sits outside it is held at the edge of the range, because a
/// table carries nothing about what lies beyond it.
#[derive(Clone, Debug, PartialEq)]
pub struct CubeLut {
    /// The title the table file carries, when it carries one.
    pub title: Option<String>,
    /// The size of the three dimensional grid along one edge.
    pub size: usize,
    /// The grid samples, red index fastest, then green, then blue.
    pub samples: Vec<[f64; 3]>,
    /// The one dimensional table, when the file carries one.
    pub one_dimensional: Option<CurveTable>,
    /// The low edge of the range of input the table covers.
    pub domain_low: [f64; 3],
    /// The high edge of the range of input the table covers.
    pub domain_high: [f64; 3],
}

impl CubeLut {
    /// Reads a cube table from text.
    ///
    /// The reader takes the lines of the format the standard publishes: a
    /// title, the size of the three dimensional grid, the size of the one
    /// dimensional table when there is one, the range of input the table
    /// covers, and the samples themselves. Lines that carry nothing and lines
    /// that begin with the comment marker are passed over, and anything else
    /// the format does not define is refused by name and by line.
    pub fn parse(text: &str) -> R<CubeLut> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut title: Option<String> = None;
        let mut size: Option<usize> = None;
        let mut curve_size: Option<usize> = None;
        let mut domain_low = [0.0; 3];
        let mut domain_high = [1.0; 3];
        let mut samples: Vec<[f64; 3]> = Vec::new();
        let mut curves: Vec<[f64; 3]> = Vec::new();
        let mut block = Block::None;

        for (number, line) in text.lines().enumerate() {
            let line_number = number + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let first = trimmed.as_bytes()[0];
            if first.is_ascii_alphabetic() {
                let split = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
                let (keyword, rest) = trimmed.split_at(split);
                let rest = rest.trim();
                match keyword {
                    "TITLE" => title = Some(unquote(rest)),
                    "LUT_3D_SIZE" => {
                        if size.is_some() {
                            return Err(format!(
                                "The cube table carries the three dimensional size twice, on \
                                 line {line_number}"
                            ));
                        }
                        size = Some(parse_size(rest, "three dimensional", line_number)?);
                        block = Block::ThreeDimensional;
                    }
                    "LUT_1D_SIZE" => {
                        if curve_size.is_some() {
                            return Err(format!(
                                "The cube table carries the one dimensional size twice, on line \
                                 {line_number}"
                            ));
                        }
                        curve_size = Some(parse_size(rest, "one dimensional", line_number)?);
                        block = Block::OneDimensional;
                    }
                    "DOMAIN_MIN" => domain_low = parse_triple(rest, "domain", line_number)?,
                    "DOMAIN_MAX" => domain_high = parse_triple(rest, "domain", line_number)?,
                    other => {
                        return Err(format!(
                            "The cube table carries the keyword {other:?} on line {line_number}, \
                             which the format does not define"
                        ))
                    }
                }
                continue;
            }

            let values = parse_values(trimmed, line_number)?;
            match block {
                Block::None => {
                    return Err(format!(
                        "The cube table carries data on line {line_number} before it carries a \
                         size"
                    ))
                }
                Block::ThreeDimensional => {
                    if values.len() != 3 {
                        return Err(format!(
                            "The cube table carries {} values on line {line_number}, and a grid \
                             sample carries three",
                            values.len()
                        ));
                    }
                    samples
                        .try_reserve(1)
                        .map_err(|e| format!("Cube allocation failed: {e}"))?;
                    samples.push([values[0], values[1], values[2]]);
                }
                Block::OneDimensional => {
                    if values.len() != 3 && values.len() != 4 {
                        return Err(format!(
                            "The cube table carries {} values on line {line_number}, and a \
                             curve node carries three or four",
                            values.len()
                        ));
                    }
                    curves
                        .try_reserve(1)
                        .map_err(|e| format!("Curve allocation failed: {e}"))?;
                    curves.push([values[0], values[1], values[2]]);
                }
            }
        }

        let size = match size {
            Some(size) => size,
            None if curve_size.is_some() => {
                // A standalone shaper has an implicit identity lattice. This
                // also preserves domain mapping for non-unit input ranges.
                samples = (0..8)
                    .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
                    .collect();
                2
            }
            None => return Err("The cube table carries no three dimensional size".into()),
        };
        let need = size
            .checked_mul(size)
            .and_then(|s| s.checked_mul(size))
            .ok_or_else(|| {
                format!("The cube table carries a grid of size {size} along one edge")
            })?;
        if samples.len() != need {
            return Err(format!(
                "The cube table carries {} grid samples and a grid of size {size} along one \
                 edge needs {need}",
                samples.len()
            ));
        }
        let one_dimensional = match curve_size {
            Some(curve_size) => {
                if curves.len() != curve_size {
                    return Err(format!(
                        "The cube table carries {} curve nodes and a one dimensional size of \
                         {curve_size}",
                        curves.len()
                    ));
                }
                Some(CurveTable {
                    size: curve_size,
                    samples: curves,
                })
            }
            None => None,
        };
        for index in 0..3 {
            if !(domain_high[index] > domain_low[index]) {
                return Err(format!(
                    "The cube table covers the input {} to {} on one of its channels, which does \
                     not rise",
                    domain_low[index], domain_high[index]
                ));
            }
        }
        let table = CubeLut {
            title,
            size,
            samples,
            one_dimensional,
            domain_low,
            domain_high,
        };
        table.checked()?;
        Ok(table)
    }

    /// Reads a cube table from a file.
    pub fn read(path: &Path) -> R<CubeLut> {
        let text = std::fs::read_to_string(path).map_err(|error| {
            format!(
                "The cube table at {} could not be read: {error}",
                path.display()
            )
        })?;
        CubeLut::parse(&text)
    }

    /// Checks that the table holds a grid it can be read from.
    pub fn checked(&self) -> R<()> {
        if self.size == 0 {
            return Err("The cube table carries a grid of no size".into());
        }
        let need = self
            .size
            .checked_mul(self.size)
            .and_then(|s| s.checked_mul(self.size));
        match need {
            Some(need) if need == self.samples.len() => {}
            _ => {
                return Err(format!(
                    "The cube table carries {} grid samples and a grid of size {} along one edge \
                     needs {}",
                    self.samples.len(),
                    self.size,
                    need.unwrap_or(0)
                ))
            }
        }
        for sample in self.samples.iter() {
            for value in sample {
                if !value.is_finite() {
                    return Err(format!(
                        "The cube table carries a grid sample of {value}, which is not a number"
                    ));
                }
            }
        }
        if let Some(curves) = &self.one_dimensional {
            if curves.size == 0 || curves.samples.len() != curves.size {
                return Err(format!(
                    "The cube table carries a one dimensional table of {} nodes and {} samples",
                    curves.size,
                    curves.samples.len()
                ));
            }
            for node in curves.samples.iter() {
                for value in node {
                    if !value.is_finite() {
                        return Err(format!(
                            "The cube table carries a curve node of {value}, which is not a number"
                        ));
                    }
                }
            }
        }
        for index in 0..3 {
            if !(self.domain_high[index] > self.domain_low[index]) {
                return Err(format!(
                    "The cube table covers the input {} to {} on one of its channels, which does \
                     not rise",
                    self.domain_low[index], self.domain_high[index]
                ));
            }
        }
        Ok(())
    }

    /// Maps one sample through the table.
    ///
    /// The sample is carried into the normalised range, moved onto the range
    /// the table covers, read through the one dimensional table when the file
    /// carries one, and then read off the three dimensional grid by
    /// tetrahedral interpolation.
    pub fn map(&self, sample: [u16; 3]) -> [f64; 3] {
        let mut value = [0.0; 3];
        for index in 0..3 {
            let span = self.domain_high[index] - self.domain_low[index];
            let place = (unit(sample[index]) - self.domain_low[index]) / span;
            value[index] = place.clamp(0.0, 1.0);
        }
        if let Some(curves) = &self.one_dimensional {
            value = curves.map(value);
        }
        self.grid(value)
    }

    /// Reads the three dimensional grid at a place in the normalised range.
    ///
    /// The place is cut into a whole node and a fraction of the step beside
    /// it. The four grid samples that hold the fraction are the corner of the
    /// node, that corner with one axis stepped, that corner with two axes
    /// stepped and the opposite corner of the cell, and the fraction is read
    /// off the tetrahedron those four samples make rather than off the box
    /// they make. Reading the tetrahedron keeps the result on the plane
    /// between the samples the position sits in, so a table that turns a
    /// smooth gradient into a smooth result stays smooth across the edges of
    /// the cells, which reading the box does not.
    fn grid(&self, position: [f64; 3]) -> [f64; 3] {
        let size = self.size.max(1);
        let step = (size - 1) as f64;
        let mut base = [0usize; 3];
        let mut fraction = [0.0; 3];
        for index in 0..3 {
            let place = (position[index].clamp(0.0, 1.0) * step).clamp(0.0, step);
            let whole = place.floor();
            base[index] = (whole as usize).min(size - 1);
            fraction[index] = place - whole;
        }

        // The axes in the order of their fractions, largest first. The four
        // samples of the tetrahedron are the corner of the cell, that corner
        // with the axis of the largest fraction stepped, that corner with
        // the two largest stepped, and the opposite corner. In that order
        // the weight of every corner is a part of full scale between nothing
        // and everything, so the reading stays on the plane between the four
        // samples; stepping the smallest fraction first does not give that.
        let mut order = [0usize, 1, 2];
        order.sort_by(|a, b| fraction[*b].total_cmp(&fraction[*a]));
        let (first, second, third) = (order[0], order[1], order[2]);
        let mut stepped_one = base;
        stepped_one[first] = (stepped_one[first] + 1).min(size - 1);
        let mut stepped_two = stepped_one;
        stepped_two[second] = (stepped_two[second] + 1).min(size - 1);
        let mut stepped_three = stepped_two;
        stepped_three[third] = (stepped_three[third] + 1).min(size - 1);

        let weights = [
            (base, 1.0 - fraction[first]),
            (stepped_one, fraction[first] - fraction[second]),
            (stepped_two, fraction[second] - fraction[third]),
            (stepped_three, fraction[third]),
        ];
        let fallback = self.samples.first().copied().unwrap_or([0.0; 3]);
        let mut out = [0.0; 3];
        for (corner, weight) in weights {
            let index = corner[0] + size * (corner[1] + size * corner[2]);
            let sample = self.samples.get(index).copied().unwrap_or(fallback);
            for channel in 0..3 {
                out[channel] += weight * sample[channel];
            }
        }
        out
    }

    /// Maps a picture through the table.
    ///
    /// The picture is cut into bands of whole rows and every band is mapped
    /// on its own worker; `workers` of zero asks for the machine's core
    /// count.
    pub fn apply(&self, frame: &Frame, workers: usize) -> R<Frame> {
        self.checked()?;
        Ok(transform(frame, workers, move |_x, _y, sample| {
            let mapped = self.map(sample);
            [
                sample_of(mapped[0]),
                sample_of(mapped[1]),
                sample_of(mapped[2]),
            ]
        }))
    }
}

/// Which block of a table file the reader is filling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    /// Nothing has been asked for yet.
    None,
    /// The three dimensional grid.
    ThreeDimensional,
    /// The one dimensional curves.
    OneDimensional,
}

/// Reads one of the sizes a table file carries.
fn parse_size(rest: &str, name: &str, line_number: usize) -> R<usize> {
    let size: usize = rest.parse().map_err(|_| {
        format!(
            "The cube table carries the {name} size {rest:?} on line {line_number}, which is \
             not a whole number of nodes"
        )
    })?;
    if size == 0 {
        return Err(format!(
            "The cube table carries a {name} size of zero nodes on line {line_number}"
        ));
    }
    Ok(size)
}

/// Reads one of the ranges a table file carries.
fn parse_triple(rest: &str, name: &str, line_number: usize) -> R<[f64; 3]> {
    let values = parse_values(rest, line_number)?;
    if values.len() != 3 {
        return Err(format!(
            "The cube table carries {} values for the {name} on line {line_number}, and a range \
             has three",
            values.len()
        ));
    }
    Ok([values[0], values[1], values[2]])
}

/// Reads the numbers on one line of a table file.
fn parse_values(rest: &str, line_number: usize) -> R<Vec<f64>> {
    let mut out = Vec::new();
    for token in rest.split_whitespace() {
        let value: f64 = token.parse().map_err(|_| {
            format!(
                "The cube table carries the value {token:?} on line {line_number}, which is not \
                 a number"
            )
        })?;
        if !value.is_finite() {
            return Err(format!(
                "The cube table carries the value {token:?} on line {line_number}, which is not \
                 a finite number"
            ));
        }
        out.push(value);
    }
    if out.is_empty() {
        return Err(format!(
            "The cube table carries no values on line {line_number}"
        ));
    }
    Ok(out)
}

/// Reads the title a table file carries, with or without its quotes.
fn unquote(rest: &str) -> String {
    let trimmed = rest.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        return trimmed[1..trimmed.len() - 1].to_string();
    }
    trimmed.to_string()
}

// ---------------------------------------------------------------------------
// The scopes
// ---------------------------------------------------------------------------

/// The measurements a scope takes of the samples it measures.
///
/// The measurements are taken on the sixteen bit samples of the picture and
/// against the published edges of the legal video range: a sample that sits
/// below the low edge or above the high edge is counted as an excursion
/// rather than held at the edge, so a picture that was clipped on the way in
/// still reads as what it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScopeStatistics {
    /// How many samples were measured.
    pub count: usize,
    /// The lowest sample measured.
    pub low: u16,
    /// The highest sample measured.
    pub high: u16,
    /// The mean of the samples measured, on the internal plane.
    pub mean: f64,
    /// The middle of the samples measured, on the internal plane.
    ///
    /// The middle is the lowest level at which at least half of the samples
    /// sit, which is the middle of a set of counted values rather than the
    /// mean of the two middle samples of a sorted list.
    pub median: f64,
    /// How many samples sit below the low edge of the legal video range.
    pub below: usize,
    /// How many samples sit above the high edge of the legal video range.
    pub above: usize,
}

/// The measurements of one column of a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnTrace {
    /// The column the trace measures.
    pub column: usize,
    /// The lowest sample the column carries.
    pub low: u16,
    /// The highest sample the column carries.
    pub high: u16,
    /// The mean of the samples the column carries, on the internal plane.
    pub mean: f64,
}

/// The parade of one channel of a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelParade {
    /// The trace of every column, in the order of the columns.
    pub traces: Vec<ColumnTrace>,
    /// The measurements of the channel.
    pub statistics: ScopeStatistics,
}

/// The parade of a picture: the three channels side by side.
///
/// A parade draws every channel as its own waveform, one beside the other,
/// so that a colour cast shows as three traces that do not sit together and
/// a clipped channel shows as a trace that stops at the edge of the range.
#[derive(Clone, Debug, PartialEq)]
pub struct Parade {
    /// The parade of the red channel.
    pub red: ChannelParade,
    /// The parade of the green channel.
    pub green: ChannelParade,
    /// The parade of the blue channel.
    pub blue: ChannelParade,
}

/// The waveform of a picture: the luma of every column.
///
/// A waveform draws the luma of the picture against time, column by column,
/// so that the shape of a scene reads as the shape of the trace and the
/// places a picture runs past the legal range read as excursions above or
/// below it.
#[derive(Clone, Debug, PartialEq)]
pub struct Waveform {
    /// The trace of every column, in the order of the columns.
    pub traces: Vec<ColumnTrace>,
    /// The measurements of the luma.
    pub statistics: ScopeStatistics,
}

/// The measurements a vectorscope takes of a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorscopeStatistics {
    /// How many samples were measured.
    pub count: usize,
    /// The direction of the mean chroma of the picture, in degrees.
    ///
    /// The direction is read off the mean of the chroma vectors of the
    /// samples, so hues that sit on opposite sides of the colour circle
    /// cancel instead of averaging to a hue between them, and a picture whose
    /// mean cancels carries a chroma near nothing.
    pub hue: f64,
    /// How much chroma the mean chroma of the picture carries.
    pub chroma: f64,
    /// The largest chroma any sample of the picture carries.
    pub peak: f64,
    /// How many samples sit outside the square the space can produce.
    pub outside: usize,
}

/// The vectorscope of a picture.
///
/// The vectorscope plots the two difference signals of every sample: the
/// blue difference on the vertical and the red difference on the horizontal,
/// which puts the red primary at the right of the plot and the blue primary
/// at the top of it. The plot is held as a grid of counts over the square the
/// space can produce, with the rows running from the bottom of the plot
/// upward, so a renderer draws the grid as it stands.
///
/// The number of cells along one edge belongs to the surface the plot is
/// drawn on rather than to the picture, so it is supplied by the caller. The
/// extent of the plot does not: it is the square the difference signals live
/// in, which the divisors of the standard put at one half.
#[derive(Clone, Debug, PartialEq)]
pub struct Vectorscope {
    /// The number of cells along one edge of the grid.
    pub cells: usize,
    /// The number of samples held by every cell, row by row from the bottom.
    pub counts: Vec<u64>,
    /// The measurements of the picture.
    pub statistics: VectorscopeStatistics,
}

/// The histogram of a picture.
///
/// A histogram counts how many samples sit at every level of the range. A
/// caller that counts at the full precision of the sample plane passes
/// `LEVELS` and gets one bin per sample, which loses nothing; a coarser count
/// divides the range as evenly as the arithmetic allows.
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    /// The number of bins along one axis.
    pub bins: usize,
    /// The number of red samples in every bin, in the order of the bins.
    pub red: Vec<u64>,
    /// The number of green samples in every bin, in the order of the bins.
    pub green: Vec<u64>,
    /// The number of blue samples in every bin, in the order of the bins.
    pub blue: Vec<u64>,
    /// The number of luma samples in every bin, in the order of the bins.
    pub luma: Vec<u64>,
}

/// Measures the parade of a picture.
///
/// The picture is cut into bands of whole rows and every band is measured on
/// its own worker; `workers` of zero asks for the machine's core count. The
/// bands are joined in the order they were cut, so the result does not depend
/// on which worker was free.
pub fn measure_parade(frame: &Frame, workers: usize) -> Parade {
    let red = measure_plane(&frame.red, frame.width, frame.height, workers);
    let green = measure_plane(&frame.green, frame.width, frame.height, workers);
    let blue = measure_plane(&frame.blue, frame.width, frame.height, workers);
    Parade {
        red: ChannelParade {
            traces: red.0,
            statistics: red.1,
        },
        green: ChannelParade {
            traces: green.0,
            statistics: green.1,
        },
        blue: ChannelParade {
            traces: blue.0,
            statistics: blue.1,
        },
    }
}

/// Measures the waveform of a picture.
pub fn measure_waveform(frame: &Frame, workers: usize) -> Waveform {
    let luma = frame.luma();
    let (traces, statistics) = measure_plane(&luma, frame.width, frame.height, workers);
    Waveform { traces, statistics }
}

/// Measures the vectorscope of a picture.
///
/// `cells` is the number of cells along one edge of the plot grid and must be
/// at least one. Every sample of the picture is measured; the grid only
/// decides at what resolution the measurement is accumulated.
pub fn measure_vectorscope(frame: &Frame, cells: usize, workers: usize) -> R<Vectorscope> {
    if cells == 0 {
        return Err("A vectorscope grid needs at least one cell along one edge".into());
    }
    if cells > MAX_VECTORSCOPE_CELLS {
        return Err(format!(
            "vectorscope_cells carries {cells}, which exceeds the maximum of \
             {MAX_VECTORSCOPE_CELLS} cells along one edge"
        ));
    }
    let grid_len = cells
        .checked_mul(cells)
        .ok_or_else(|| format!("A vectorscope grid of {cells} cells along one edge overflows"))?;
    let band_count = row_bands(frame.height, workers).len();
    let grid_bytes = u64::try_from(grid_len)
        .ok()
        .and_then(|n| n.checked_mul(std::mem::size_of::<u64>() as u64))
        .and_then(|b| b.checked_mul(band_count.saturating_add(1) as u64))
        .ok_or_else(|| format!("A vectorscope grid of {cells} cells along one edge overflows"))?;
    let _lease = reserve_budget(grid_bytes)?;
    let width = frame.width;
    let bands = measure_bands(
        frame.height,
        workers,
        |row_start, row_end| -> R<BandChroma> {
            let mut counts = try_zeroed_vec(grid_len, 0u64, "the vectorscope grid")?;
            let mut totals = [0u128; 3];
            let mut peak = 0.0f64;
            let mut outside = 0usize;
            let mut count = 0usize;
            for y in row_start..row_end {
                for x in 0..width {
                    let sample = frame.sample(x, y);
                    let [blue_difference, red_difference] =
                        difference_signals_with_weights(sample, frame.weights());
                    let blue_cell = cell_of(blue_difference, cells);
                    let red_cell = cell_of(red_difference, cells);
                    counts[blue_cell * cells + red_cell] += 1;
                    for i in 0..3 {
                        totals[i] += u128::from(sample[i]);
                    }
                    let magnitude = (blue_difference * blue_difference
                        + red_difference * red_difference)
                        .sqrt();
                    if magnitude > peak {
                        peak = magnitude;
                    }
                    if blue_difference.abs() > CHROMA_EDGE || red_difference.abs() > CHROMA_EDGE {
                        outside += 1;
                    }
                    count += 1;
                }
            }
            Ok(BandChroma {
                counts,
                totals,
                peak,
                outside,
                count,
            })
        },
    );

    let mut counts = try_zeroed_vec(grid_len, 0u64, "the vectorscope grid")?;
    let mut totals = [0u128; 3];
    let mut peak = 0.0f64;
    let mut outside = 0usize;
    let mut count = 0usize;
    for band in bands {
        let band = band?;
        for (index, held) in band.counts.iter().enumerate() {
            counts[index] += held;
        }
        for i in 0..3 {
            totals[i] += band.totals[i];
        }
        if band.peak > peak {
            peak = band.peak;
        }
        outside += band.outside;
        count += band.count;
    }

    // Sum exact code values first. A neutral mean has no hue and is
    // represented by zero, independent of floating-point reduction order.
    let [blue_mean, red_mean] = if totals[0] == totals[1] && totals[1] == totals[2] {
        [0.0f64; 2]
    } else {
        let [r, g, b] = totals.map(|v| v as f64 / (count as f64 * PEAK as f64));
        let [kr, kg, kb] = frame.weights();
        let y = kr * r + kg * g + kb * b;
        [(b - y) / (2.0 * (1.0 - kb)), (r - y) / (2.0 * (1.0 - kr))]
    };
    let hue = (blue_mean.atan2(red_mean).to_degrees() + 360.0).rem_euclid(360.0);
    let chroma = (blue_mean * blue_mean + red_mean * red_mean).sqrt();
    Ok(Vectorscope {
        cells,
        counts,
        statistics: VectorscopeStatistics {
            count,
            hue,
            chroma,
            peak,
            outside,
        },
    })
}

/// Measures the histogram of a picture.
///
/// `bins` is the number of bins along one axis and must be at least one and at
/// most `MAX_HISTOGRAM_BINS` (`LEVELS`). A caller that passes `LEVELS` counts
/// every sample at its own level.
pub fn measure_histogram(frame: &Frame, bins: usize, workers: usize) -> R<Histogram> {
    if bins == 0 {
        return Err("A histogram needs at least one bin".into());
    }
    if bins > MAX_HISTOGRAM_BINS {
        return Err(format!(
            "histogram_bins carries {bins}, which exceeds the maximum of {MAX_HISTOGRAM_BINS} bins"
        ));
    }
    let band_count = row_bands(frame.height, workers).len();
    let luma_bytes = (frame.red.len() as u64).saturating_mul(std::mem::size_of::<u16>() as u64);
    let working_bytes = u64::try_from(bins)
        .ok()
        .and_then(|n| n.checked_mul(std::mem::size_of::<u64>() as u64))
        .and_then(|b| b.checked_mul(band_count.saturating_add(4) as u64))
        .and_then(|b| b.checked_add(luma_bytes))
        .ok_or_else(|| format!("A histogram of {bins} bins overflows memory accounting"))?;
    let _lease = reserve_budget(working_bytes)?;
    let weights = frame.weights();
    let mut luma = Vec::new();
    luma.try_reserve_exact(frame.red.len())
        .map_err(|error| format!("Could not allocate luma plane: {error}"))?;
    for index in 0..frame.red.len() {
        let value = weights[0] * unit(frame.red[index])
            + weights[1] * unit(frame.green[index])
            + weights[2] * unit(frame.blue[index]);
        luma.push(sample_of(value));
    }
    Ok(Histogram {
        bins,
        red: measure_bins(&frame.red, frame.width, frame.height, bins, workers)?,
        green: measure_bins(&frame.green, frame.width, frame.height, bins, workers)?,
        blue: measure_bins(&frame.blue, frame.width, frame.height, bins, workers)?,
        luma: measure_bins(&luma, frame.width, frame.height, bins, workers)?,
    })
}

/// The chroma measurements one band of a picture carries.
struct BandChroma {
    /// The number of samples held by every cell of the grid.
    counts: Vec<u64>,
    totals: [u128; 3],
    /// The largest chroma any sample of the band carries.
    peak: f64,
    /// How many samples of the band sit outside the square.
    outside: usize,
    /// How many samples the band carries.
    count: usize,
}

/// The difference signals of one sample.
///
/// A difference signal is the difference between one channel and the luma,
/// divided by the divisor that carries a full scale primary of that channel
/// to one half. The two signals together are the chroma of the sample: how
/// far it sits from grey and in which direction.
fn difference_signals(sample: [u16; 3]) -> [f64; 2] {
    difference_signals_with_weights(sample, LUMA_WEIGHTS)
}

fn difference_signals_with_weights(sample: [u16; 3], weights: [f64; 3]) -> [f64; 2] {
    let red = unit(sample[0]);
    let green = unit(sample[1]);
    let blue = unit(sample[2]);
    let luma = weights[0] * red + weights[1] * green + weights[2] * blue;
    [
        (blue - luma) / (2.0 * (1.0 - weights[2])),
        (red - luma) / (2.0 * (1.0 - weights[0])),
    ]
}

/// The cell of the plot grid one difference signal falls into.
///
/// The signal is carried onto the square the signals live in and the square
/// is cut into cells. A signal that falls outside the square is held in the
/// cell at the edge it passed, because the plot has no cell beyond its edge;
/// the count of samples outside the square is kept beside the grid.
fn cell_of(value: f64, cells: usize) -> usize {
    let place = ((value + CHROMA_EDGE) / (2.0 * CHROMA_EDGE) * cells as f64).floor();
    (place as usize).min(cells - 1)
}

/// The measurements of one plane of a picture: a trace per column and the
/// measurements of the plane.
fn measure_plane(
    plane: &[u16],
    width: usize,
    height: usize,
    workers: usize,
) -> (Vec<ColumnTrace>, ScopeStatistics) {
    let bands = measure_bands(height, workers, |row_start, row_end| {
        let mut counts = vec![0u64; LEVELS];
        let mut columns = vec![
            ColumnMeasure {
                low: u16::MAX,
                high: 0,
                total: 0,
                count: 0,
            };
            width
        ];
        for y in row_start..row_end {
            for x in 0..width {
                let sample = plane[y * width + x];
                counts[sample as usize] += 1;
                let column = &mut columns[x];
                if sample < column.low {
                    column.low = sample;
                }
                if sample > column.high {
                    column.high = sample;
                }
                column.total += sample as u64;
                column.count += 1;
            }
        }
        BandPlane { counts, columns }
    });

    let mut counts = vec![0u64; LEVELS];
    let mut columns = vec![
        ColumnMeasure {
            low: u16::MAX,
            high: 0,
            total: 0,
            count: 0,
        };
        width
    ];
    for band in bands {
        for (index, held) in band.counts.iter().enumerate() {
            counts[index] += held;
        }
        for (index, measured) in band.columns.iter().enumerate() {
            let column = &mut columns[index];
            column.low = column.low.min(measured.low);
            column.high = column.high.max(measured.high);
            column.total += measured.total;
            column.count += measured.count;
        }
    }
    let traces = columns
        .iter()
        .enumerate()
        .map(|(index, column)| ColumnTrace {
            column: index,
            low: column.low,
            high: column.high,
            mean: column.total as f64 / column.count.max(1) as f64,
        })
        .collect();
    (traces, statistics_of(&counts))
}

/// The measurements of one band of one plane, before the bands are joined.
struct BandPlane {
    /// The number of samples at every level of the internal plane.
    counts: Vec<u64>,
    /// The measurements of every column of the band.
    columns: Vec<ColumnMeasure>,
}

/// The measurements of one column, before the bands are joined.
#[derive(Clone, Copy, Debug)]
struct ColumnMeasure {
    /// The lowest sample of the column in the band.
    low: u16,
    /// The highest sample of the column in the band.
    high: u16,
    /// The total of the samples of the column in the band.
    total: u64,
    /// How many samples of the column the band carries.
    count: usize,
}

/// The number of samples of one plane in every bin of a histogram.
fn measure_bins(
    plane: &[u16],
    width: usize,
    height: usize,
    bins: usize,
    workers: usize,
) -> R<Vec<u64>> {
    let bands = measure_bands(height, workers, |row_start, row_end| -> R<Vec<u64>> {
        let mut counts = try_zeroed_vec(bins, 0u64, "the histogram")?;
        for y in row_start..row_end {
            for x in 0..width {
                let sample = plane[y * width + x] as u64;
                let slot = ((sample * bins as u64) / LEVELS as u64) as usize;
                counts[slot.min(bins - 1)] += 1;
            }
        }
        Ok(counts)
    });
    let mut out = try_zeroed_vec(bins, 0u64, "the histogram")?;
    for band in bands {
        for (index, held) in band?.into_iter().enumerate() {
            out[index] += held;
        }
    }
    Ok(out)
}

/// The measurements a set of level counts describes.
///
/// The lowest and highest samples are the ends of the range the counts cover,
/// the mean is the total of every sample over the number of samples, and the
/// middle is the lowest level at which at least half of the samples sit. The
/// excursions are counted against the published edges of the legal video
/// range.
fn statistics_of(counts: &[u64]) -> ScopeStatistics {
    let count: usize = counts.iter().map(|held| *held as usize).sum();
    let mut low = 0usize;
    let mut high = 0usize;
    let mut found = false;
    let mut total = 0u128;
    let mut below = 0usize;
    let mut above = 0usize;
    let mut running = 0u128;
    let mut median: Option<usize> = None;
    for (level, held) in counts.iter().enumerate() {
        if *held == 0 {
            continue;
        }
        if !found {
            low = level;
            found = true;
        }
        high = level;
        total += *held as u128 * level as u128;
        running += *held as u128;
        if median.is_none() && running * 2 >= count as u128 {
            median = Some(level);
        }
        let value = level as f64 / PEAK as f64;
        if value < VIDEO_LOW {
            below += *held as usize;
        } else if value > VIDEO_HIGH {
            above += *held as usize;
        }
    }
    ScopeStatistics {
        count,
        low: low as u16,
        high: high as u16,
        mean: if count > 0 {
            total as f64 / count as f64
        } else {
            0.0
        },
        median: median.unwrap_or(0) as f64,
        below,
        above,
    }
}

// Peak participants in any one band pass on the calling thread's request.
// Only successfully launched workers count, including the caller's own band.
thread_local! {
    static USED_WORKERS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
}

/// Runs one measurement over every band of a picture and joins the results
/// in the order of the bands.
fn measure_bands<T>(
    height: usize,
    workers: usize,
    work: impl Fn(usize, usize) -> T + Sync,
) -> Vec<T>
where
    T: Send,
{
    // Share worker capacity across simultaneous requests. When the OS
    // cannot start another thread, run that exact band in the caller.
    static ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    use std::sync::atomic::Ordering::Relaxed;
    struct Permit;
    impl Drop for Permit {
        fn drop(&mut self) {
            ACTIVE.fetch_sub(1, Relaxed);
        }
    }
    let work = &work;
    let limit = crate::memory_budget::host_cpu_cores().saturating_sub(1);
    let bands = row_bands(height, workers);
    std::thread::scope(|scope| {
        let mut pending = Vec::with_capacity(bands.len());
        for (i, &(start, end)) in bands.iter().enumerate() {
            if i + 1 < bands.len()
                && ACTIVE
                    .fetch_update(Relaxed, Relaxed, |n| (n < limit).then_some(n + 1))
                    .is_ok()
            {
                let permit = Permit;
                if let Ok(handle) = std::thread::Builder::new().spawn_scoped(scope, move || {
                    let _permit = permit;
                    work(start, end)
                }) {
                    pending.push(Ok(handle));
                    continue;
                }
            }
            pending.push(Err(work(start, end)));
        }
        let participants = 1 + pending.iter().filter(|band| band.is_ok()).count();
        USED_WORKERS.set(USED_WORKERS.get().max(participants));
        pending
            .into_iter()
            .map(|band| match band {
                Ok(handle) => handle
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                Err(done) => done,
            })
            .collect()
    })
}

// ---------------------------------------------------------------------------
// The grading of a whole picture
// ---------------------------------------------------------------------------

/// The grading of one picture, in the order the stages run.
///
/// The three-way grading shapes the picture first, the tone curves shape it
/// second, the keys correct the colours inside the shapes the first two left,
/// and the table maps the result through the colour space it was made for. A
/// pipeline with nothing in it is the identity: every stage leaves the picture
/// exactly as it was, so a picture that passes through an empty pipeline
/// comes out sample for sample as it went in.
#[derive(Clone, Debug, Default)]
pub struct GradingPipeline {
    /// The three-way grading of the picture.
    pub grade: Grade,
    /// The tone curves of the picture.
    pub tone: ToneMaps,
    /// The keys that correct colours inside the picture.
    pub keys: Keyer,
    /// The cube table the picture is mapped through, when there is one.
    pub table: Option<CubeLut>,
}

impl GradingPipeline {
    /// A pipeline that leaves the picture alone.
    pub fn neutral() -> GradingPipeline {
        GradingPipeline::default()
    }

    /// Runs every stage of the grading over a picture.
    ///
    /// The stages run in order and every stage cuts the picture into bands of
    /// whole rows and works its bands on their own workers; `workers` of zero
    /// asks for the machine's core count. A sample is put back on the sixteen
    /// bit grid once per stage, so a picture that passes through a pipeline of
    /// four stages is rounded four times and not once more.
    pub fn apply(&self, frame: &Frame, workers: usize) -> R<Frame> {
        let keyed = self.apply_controls(frame, workers, &|| false)?;
        match &self.table {
            Some(table) => table.apply(&keyed, workers),
            None => Ok(keyed),
        }
    }

    /// Matching and export must use the same rounding and key order. Skip
    /// identity stages without copying the planes or launching more workers.
    fn apply_controls(&self, frame: &Frame, workers: usize, cancelled: &dyn Fn() -> bool) -> R<Frame> {
        if cancelled() {
            return Err("Grade cancelled".into());
        }
        let mut graded = self.grade.apply(frame, workers)?;
        if self.tone != ToneMaps::neutral() {
            if cancelled() {
                return Err("Grade cancelled".into());
            }
            graded = self.tone.apply(&graded, workers)?;
        }
        if !self.keys.keys.is_empty() {
            if cancelled() {
                return Err("Grade cancelled".into());
            }
            graded = self.keys.apply(&graded, workers)?;
        }
        Ok(graded)
    }
}

// ---------------------------------------------------------------------------
// The operation the product exposes
// ---------------------------------------------------------------------------

/// The actions the operation answers.
pub const ACTIONS: [&str; 3] = ["measure", "grade", "export_lut"];

/// The scopes a request may name, together with the name that names all of
/// them.
const SCOPES: [&str; 5] = ["all", "parade", "waveform", "vectorscope", "histogram"];

/// The channels a tone curve point may name.
const CURVE_CHANNELS: [&str; 4] = ["luma", "red", "green", "blue"];

/// The largest number of cells along one edge of the vectorscope grid.
pub const MAX_VECTORSCOPE_CELLS: usize = 1024;

/// The largest number of bins along one axis of the histogram: one bin per
/// distinct sixteen bit level.
pub const MAX_HISTOGRAM_BINS: usize = LEVELS;

/// The cells along one edge of the vectorscope grid a request measures at
/// when it names none. The grid belongs to the surface the plot is drawn on
/// rather than to the picture, so the request supplies it; this is the count
/// the operation works at when the request does not.
const VECTORSCOPE_CELLS: usize = 32;

/// The bins along one axis of the histogram a request counts at when it names
/// none.
const HISTOGRAM_BINS: usize = 256;

/// The samples along one edge of the table an exported look up table carries
/// when the request names none.
const EXPORTED_TABLE_EDGE: usize = 33;

/// Every field a request may carry across all actions.
const FIELDS: [&str; 28] = [
    "alpha",
    "output_depth",
    "action",
    "source",
    "output",
    "report",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
    "lut",
    "lut_edge",
    "lut_intensity",
    "workers",
    "scopes",
    "vectorscope_cells",
    "histogram_bins",
    "shadow_red",
    "shadow_green",
    "shadow_blue",
    "midtone_red",
    "midtone_green",
    "midtone_blue",
    "highlight_red",
    "highlight_green",
    "highlight_blue",
    "pivot",
    "curve_points",
    "keys",
];

/// Exact fields accepted by the `measure` action.
const MEASURE_FIELDS: [&str; 11] = [
    "action",
    "source",
    "output",
    "report",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
    "workers",
    "scopes",
    "vectorscope_cells",
    "histogram_bins",
];

/// Exact fields accepted by the `grade` action.
const GRADE_FIELDS: [&str; 24] = [
    "alpha",
    "output_depth",
    "action",
    "source",
    "output",
    "report",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
    "lut",
    "lut_intensity",
    "workers",
    "shadow_red",
    "shadow_green",
    "shadow_blue",
    "midtone_red",
    "midtone_green",
    "midtone_blue",
    "highlight_red",
    "highlight_green",
    "highlight_blue",
    "pivot",
    "curve_points",
    "keys",
];

/// Exact fields accepted by the `export_lut` action.
const EXPORT_LUT_FIELDS: [&str; 17] = [
    "action",
    "output",
    "report",
    "lut_edge",
    "workers",
    "shadow_red",
    "shadow_green",
    "shadow_blue",
    "midtone_red",
    "midtone_green",
    "midtone_blue",
    "highlight_red",
    "highlight_green",
    "highlight_blue",
    "pivot",
    "curve_points",
    "keys",
];

/// Exact fields allowed as saved defaults in `studio.json`.
const DEFAULT_FIELDS: [&str; 20] = [
    "alpha",
    "output_depth",
    "scopes",
    "vectorscope_cells",
    "histogram_bins",
    "lut_edge",
    "lut_intensity",
    "workers",
    "shadow_red",
    "shadow_green",
    "shadow_blue",
    "midtone_red",
    "midtone_green",
    "midtone_blue",
    "highlight_red",
    "highlight_green",
    "highlight_blue",
    "pivot",
    "curve_points",
    "keys",
];

/// Request-specific fields that must never be persisted as saved defaults.
const REQUEST_ONLY_DEFAULT_FIELDS: [&str; 8] = [
    "action",
    "source",
    "output",
    "report",
    "lut",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
];

/// Exact fields allowed on one curve point entry.
const CURVE_POINT_FIELDS: [&str; 3] = ["channel", "position", "value"];

/// Exact fields allowed on one HSL keyer entry.
const KEY_FIELDS: [&str; 12] = [
    "hue_low",
    "hue_high",
    "hue_softness",
    "saturation_low",
    "saturation_high",
    "saturation_softness",
    "luminance_low",
    "luminance_high",
    "luminance_softness",
    "hue_turn",
    "saturation",
    "luminance",
];

/// Returns the exact allowlist of JSON fields for one action.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "measure" => Ok(&MEASURE_FIELDS),
        "grade" => Ok(&GRADE_FIELDS),
        "export_lut" => Ok(&EXPORT_LUT_FIELDS),
        other => Err(format!(
            "The request carries the action {other:?}, which is not one of {}",
            ACTIONS.join(", ")
        )),
    }
}

/// Validates a `color_scopes` request strictly before defaults are merged or
/// work is executed, returning the validated action name.
pub fn validate_request(input: &Value) -> R<String> {
    let map = input
        .as_object()
        .ok_or("The request is not a JSON object")?;
    refuse_unknown_keys(map, &FIELDS, "The request", "the colour grading operation")?;

    let action = match map.get("action") {
        None => {
            return Err(format!(
                "The request carries no action, and the operation answers {}",
                ACTIONS.join(", ")
            ))
        }
        Some(Value::String(name)) if ACTIONS.contains(&name.as_str()) => name.clone(),
        Some(value) => {
            return Err(format!(
                "The request carries the action {value}, which is not one of {}",
                ACTIONS.join(", ")
            ))
        }
    };

    let allowed = allowed_fields_for_action(&action)?;
    refuse_unknown_keys(map, allowed, "The request", &format!("action {action}"))?;

    let _ = validate_workers(input)?;
    let _ = report_output_path_of(input)?;
    delivery_options(input)?;

    match action.as_str() {
        "measure" => {
            let _ = path_of(input, "source")?;
            let _ = scope_output_path_of(input)?;
            let _ = validate_video_selection(input)?;
            let _ = scopes_of(input)?;
            validate_vectorscope_cells(input)?;
            validate_histogram_bins(input)?;
        }
        "grade" => {
            let _ = path_of(input, "source")?;
            if let Some(output) = write_path_of(input, "output")? {
                validate_grade_destination(input, &output)?;
            }
            let _ = validate_video_selection(input)?;
            let _ = path_of(input, "lut")?;
            validate_lut_intensity(input)?;
            validate_grading_controls(input)?;
        }
        "export_lut" => {
            if let Some(output) = write_path_of(input, "output")? {
                validate_cube_output_path(&output)?;
            }
            validate_lut_edge(input)?;
            validate_grading_controls(input)?;
        }
        _ => unreachable!(),
    }

    Ok(action)
}

/// Validates saved `color_scopes` defaults before writing or loading
/// `studio.json`, rejecting unknown, request-only, null, blank, wrong-type,
/// and out-of-range fields.
pub fn validate_defaults(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or("The saved defaults are not a JSON object")?;
    for field in REQUEST_ONLY_DEFAULT_FIELDS {
        if map.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    refuse_unknown_keys(
        map,
        &DEFAULT_FIELDS,
        "The saved defaults",
        "the colour grading operation",
    )?;

    let _ = validate_workers(input)?;
    delivery_options(input)?;
    if map.contains_key("scopes") {
        let _ = scopes_of(input)?;
    }
    validate_vectorscope_cells(input)?;
    validate_histogram_bins(input)?;
    validate_lut_edge(input)?;
    validate_lut_intensity(input)?;
    validate_grading_controls(input)?;
    Ok(())
}

/// Runs one colour grading, look up table or scope request.
///
/// A request names the action it wants and the fields that action reads, and
/// every field it carries must belong to that action. The answer carries what
/// the operation actually did: the picture it measured or wrote, the worker
/// count it worked at, and the measurements themselves.
pub fn operation(input: &Value) -> R<Value> {
    USED_WORKERS.set(1);
    let action = validate_request(input)?;
    let workers = worker_count(validate_workers(input)?);
    match action.as_str() {
        "grade" => grade(input, workers, &|| false),
        "export_lut" => export_lut(input, workers),
        _ => measure(input, workers),
    }
}

/// Refuses any key outside `allowed`, naming every offending key in sorted
/// order.
fn refuse_unknown_keys(
    map: &serde_json::Map<String, Value>,
    allowed: &[&str],
    subject: &str,
    target: &str,
) -> R<()> {
    let mut names = map
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Ok(());
    }
    names.sort_unstable();
    Err(format!(
        "{subject} carries {}, which {target} does not read. It reads {}.",
        names.join(", "),
        allowed.join(", ")
    ))
}

/// The non-empty text a request carries for a field, when it carries one.
pub(crate) fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not text")),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(format!("{key} carries empty text"));
            }
            if text.chars().any(char::is_control) {
                return Err(format!("{key} carries a control character"));
            }
            Ok(Some(text.clone()))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The path a request carries for a field, when it carries one.
pub(crate) fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The path a request must carry for a field.
pub(crate) fn required_path(input: &Value, key: &str) -> R<PathBuf> {
    path_of(input, key)?.ok_or_else(|| format!("The request carries no {key}"))
}

/// Refuses any parent-directory traversal (`..`) component in a destination
/// path before any file is created or written.
fn refuse_parent_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
        || path
            .to_str()
            .is_some_and(|raw| raw.split(['/', '\\']).any(|segment| segment == ".."))
    {
        return Err(format!(
            "{key} carries parent-directory traversal ('..'), which is refused: {}",
            path.display()
        ));
    }
    Ok(())
}

/// The destination path a request carries for a write field, refusing `..`.
pub(crate) fn write_path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    let Some(path) = path_of(input, key)? else {
        return Ok(None);
    };
    refuse_parent_traversal(&path, key)?;
    Ok(Some(path))
}

/// The destination path a request must carry for a write field, refusing `..`.
pub(crate) fn required_write_path(input: &Value, key: &str) -> R<PathBuf> {
    write_path_of(input, key)?.ok_or_else(|| format!("The request carries no {key}"))
}

/// Enforces one of `allowed` case-insensitive file extensions on a destination
/// path before any file is created or written, returning the matched lowercase
/// extension name from `allowed`.
pub(crate) fn require_named_extensions<'a>(
    path: &Path,
    key: &str,
    allowed: &[&'a str],
    format_description: &str,
) -> R<&'a str> {
    let expected_list = allowed
        .iter()
        .map(|ext| format!(".{ext}"))
        .collect::<Vec<_>>()
        .join(" or ");
    let raw = path.as_os_str().to_string_lossy();
    if raw.ends_with(['/', '\\']) {
        return Err(format!(
            "{key} at {} names a directory rather than a {expected_list} file",
            path.display()
        ));
    }
    match path.extension() {
        Some(ext) => {
            if let Some(text) = ext.to_str() {
                for &candidate in allowed {
                    if text.eq_ignore_ascii_case(candidate) {
                        return Ok(candidate);
                    }
                }
            }
            if !ext.is_empty() {
                Err(format!(
                    "{key} at {} has unsupported extension '.{}'; {format_description} require a {expected_list} {key} path",
                    path.display(),
                    ext.to_string_lossy()
                ))
            } else {
                Err(format!(
                    "{key} at {} has no {expected_list} file extension; {format_description} require a {expected_list} {key} path",
                    path.display()
                ))
            }
        }
        None => Err(format!(
            "{key} at {} has no {expected_list} file extension; {format_description} require a {expected_list} {key} path",
            path.display()
        )),
    }
}

/// Refuses to overwrite any existing regular file, directory, or symlink
/// (including broken symlinks) by inspecting `symlink_metadata` directly.
pub(crate) fn refuse_existing_destination(path: &Path, key: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(format!(
            "The {key} at {} already exists; existing files and symlinks are never overwritten",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            if !parent.is_dir() {
                return Err(format!(
                    "The {key} directory {} does not exist or is inaccessible",
                    parent.display()
                ));
            }
            Ok(())
        }
        Err(error) => Err(format!(
            "The {key} destination at {} could not be created: {error}",
            path.display()
        )),
    }
}

/// A MOV requests the entire timeline. The movie reader identifies the
/// container from the source bytes, including files without a suffix.
fn validate_grade_destination(input: &Value, path: &Path) -> R<&'static str> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mov")) {
        refuse_parent_traversal(path, "output")?;
        if let Some(source) = path_of(input, "source")? {
            if still_source(&source)? {
                return validate_picture_output_path(path);
            }
        }
        if validate_video_selection(input)? != VideoSelection::Default {
            return Err(
                "A movie grade requires the whole timeline, without a frame or timestamp selector"
                    .into(),
            );
        }
        return require_named_extensions(path, "output", &["mov"], "graded movies");
    }
    validate_picture_output_path(path)
}

fn validate_picture_output_path(path: &Path) -> R<&'static str> {
    refuse_parent_traversal(path, "output")?;
    require_named_extensions(
        path,
        "output",
        &["ppm", "png", "bmp", "jpg", "jpeg"],
        "graded pictures",
    )
}

/// Refuses parent-directory traversal and enforces `.png` or `.ppm`
/// (case-insensitive) on a rendered scope image destination path.
fn validate_scope_output_path(path: &Path) -> R<&'static str> {
    refuse_parent_traversal(path, "output")?;
    require_named_extensions(path, "output", &["png", "ppm"], "rendered scope images")
}

/// Refuses parent-directory traversal and enforces `.cube` (case-insensitive)
/// on an exported Cube LUT destination path.
pub(crate) fn validate_cube_output_path(path: &Path) -> R<()> {
    refuse_parent_traversal(path, "output")?;
    let _ = require_named_extensions(
        path,
        "output",
        &["cube"],
        "exported LUT tables are written in Cube format and",
    )?;
    Ok(())
}

/// Refuses parent-directory traversal and enforces `.json` (case-insensitive)
/// on a JSON report destination path (R5 anti-spoofing).
pub(crate) fn validate_report_output_path(path: &Path) -> R<()> {
    refuse_parent_traversal(path, "report")?;
    let _ = require_named_extensions(path, "report", &["json"], "JSON operation reports")?;
    Ok(())
}

fn scope_output_path_of(input: &Value) -> R<Option<PathBuf>> {
    let Some(path) = write_path_of(input, "output")? else {
        return Ok(None);
    };
    let _ = validate_scope_output_path(&path)?;
    Ok(Some(path))
}

fn report_output_path_of(input: &Value) -> R<Option<PathBuf>> {
    let Some(path) = write_path_of(input, "report")? else {
        return Ok(None);
    };
    validate_report_output_path(&path)?;
    Ok(Some(path))
}

/// The finite number a request carries for a field, when it carries one.
pub(crate) fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a number")),
        Some(Value::Number(value)) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("{key} carries {value}, which is not a finite number"))?;
            if !number.is_finite() {
                return Err(format!(
                    "{key} carries {number}, which is not a finite number"
                ));
            }
            Ok(Some(number))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The non-negative whole count a request carries for a field, when it carries
/// one. Rejects floats, negative numbers, booleans, strings, and null.
pub(crate) fn count_of(input: &Value, key: &str) -> R<Option<usize>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a whole count")),
        Some(Value::Number(value)) => {
            let raw = value
                .as_u64()
                .ok_or_else(|| format!("{key} carries {value}, which is not a whole count"))?;
            let count = usize::try_from(raw)
                .map_err(|_| format!("{key} carries {raw}, which exceeds host address range"))?;
            Ok(Some(count))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a whole count")),
    }
}

pub(crate) fn validate_video_selection(input: &Value) -> R<VideoSelection> {
    let frame = count_of(input, "frame")?;
    let ts_ms = count_of(input, "timestamp_ms")?;
    let ts_sec = number_of(input, "timestamp_seconds")?;
    if let Some(sec) = ts_sec {
        if sec < 0.0 {
            return Err(format!(
                "timestamp_seconds carries {sec}, which cannot be negative"
            ));
        }
        if sec * 1_000_000_000.0 >= u64::MAX as f64 {
            return Err(format!(
                "timestamp_seconds carries {sec}, which exceeds supported timestamp range"
            ));
        }
    }
    let provided =
        usize::from(frame.is_some()) + usize::from(ts_ms.is_some()) + usize::from(ts_sec.is_some());
    if provided > 1 {
        return Err(
            "Provide at most one of frame, timestamp_ms, or timestamp_seconds in a single request"
                .into(),
        );
    }
    if let Some(index) = frame {
        return Ok(VideoSelection::Frame(index));
    }
    if let Some(ms) = ts_ms {
        let ns = u64::try_from(ms)
            .ok()
            .and_then(|m| m.checked_mul(1_000_000))
            .ok_or_else(|| {
                format!("timestamp_ms carries {ms}, which exceeds supported timestamp range")
            })?;
        return Ok(VideoSelection::TimestampNs(ns));
    }
    if let Some(sec) = ts_sec {
        return Ok(VideoSelection::TimestampNs(
            (sec * 1_000_000_000.0).round() as u64
        ));
    }
    Ok(VideoSelection::Default)
}

fn validate_workers(input: &Value) -> R<usize> {
    Ok(count_of(input, "workers")?.unwrap_or(0))
}

fn validate_vectorscope_cells(input: &Value) -> R<usize> {
    let cells = count_of(input, "vectorscope_cells")?.unwrap_or(VECTORSCOPE_CELLS);
    if cells == 0 {
        return Err("A vectorscope grid needs at least one cell along one edge".into());
    }
    if cells > MAX_VECTORSCOPE_CELLS {
        return Err(format!(
            "vectorscope_cells carries {cells}, which exceeds the maximum of \
             {MAX_VECTORSCOPE_CELLS} cells along one edge"
        ));
    }
    cells
        .checked_mul(cells)
        .ok_or_else(|| format!("A vectorscope grid of {cells} cells along one edge overflows"))?;
    Ok(cells)
}

fn validate_histogram_bins(input: &Value) -> R<usize> {
    let bins = count_of(input, "histogram_bins")?.unwrap_or(HISTOGRAM_BINS);
    if bins == 0 {
        return Err("A histogram needs at least one bin".into());
    }
    if bins > MAX_HISTOGRAM_BINS {
        return Err(format!(
            "histogram_bins carries {bins}, which exceeds the maximum of {MAX_HISTOGRAM_BINS} bins"
        ));
    }
    Ok(bins)
}

pub(crate) fn validate_lut_edge(input: &Value) -> R<usize> {
    let edge = count_of(input, "lut_edge")?.unwrap_or(EXPORTED_TABLE_EDGE);
    if edge < 2 {
        return Err(format!(
            "An exported table carries {edge} samples along one edge and needs at least two to \
             describe a range"
        ));
    }
    edge.checked_mul(edge)
        .and_then(|sq| sq.checked_mul(edge))
        .ok_or_else(|| format!("An exported table of {edge} samples along one edge overflows"))?;
    Ok(edge)
}

fn validate_lut_intensity(input: &Value) -> R<f64> {
    let intensity = number_of(input, "lut_intensity")?.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&intensity) {
        return Err(format!(
            "The table strength carries {intensity}, which is not a part of the picture"
        ));
    }
    Ok(intensity)
}

fn validate_grading_controls(input: &Value) -> R<GradingPipeline> {
    let pipeline = pipeline_of(input)?;
    let _ = pipeline.grade.channels()?;
    for (index, key) in pipeline.keys.keys.iter().enumerate() {
        for (name, value) in [
            ("the hue turn", key.correction.hue_turn),
            ("the saturation factor", key.correction.saturation),
            ("the luminance factor", key.correction.luminance),
        ] {
            if !value.is_finite() {
                return Err(format!(
                    "Key {index} carries {value} for {name}, which is not a number"
                ));
            }
        }
        if key.correction.saturation < 0.0 || key.correction.luminance < 0.0 {
            return Err(format!(
                "Key {index} carries a negative factor, which turns the colour into its \
                 opposite rather than scaling it"
            ));
        }
    }
    Ok(pipeline)
}

/// The scopes a request asks to be measured, as one flag per scope.
fn scopes_of(input: &Value) -> R<[bool; 4]> {
    let asked = match input.get("scopes") {
        None => "all".to_owned(),
        Some(Value::Null) => return Err("scopes carries null, which is not text".into()),
        Some(Value::String(text)) => {
            if !SCOPES.contains(&text.as_str()) {
                return Err(format!(
                    "The request asks for the scope {text}, which is not one of {}",
                    SCOPES.join(", ")
                ));
            }
            text.clone()
        }
        Some(value) => return Err(format!("scopes carries {value}, which is not text")),
    };
    Ok(match asked.as_str() {
        "parade" => [true, false, false, false],
        "waveform" => [false, true, false, false],
        "vectorscope" => [false, false, true, false],
        "histogram" => [false, false, false, true],
        _ => [true, true, true, true],
    })
}

/// One wheel of a request.
///
/// A wheel that names any of its three channels is read, and a channel the
/// request does not name keeps the value the wheel itself holds when it
/// carries nothing, which is the neutral that leaves that channel alone. A
/// wheel no channel of names is absent, and the grading leaves it alone.
fn wheel_of(input: &Value, red: &str, green: &str, blue: &str) -> R<Option<Wheel>> {
    let r = number_of(input, red)?;
    let g = number_of(input, green)?;
    let b = number_of(input, blue)?;
    if r.is_none() && g.is_none() && b.is_none() {
        return Ok(None);
    }
    Ok(Some(Wheel::new(
        r.unwrap_or(0.0),
        g.unwrap_or(0.0),
        b.unwrap_or(0.0),
    )))
}

/// The three-way grading a request asks for.
fn grade_of(input: &Value) -> R<Grade> {
    let mut grade = Grade::neutral();
    if let Some(wheel) = wheel_of(input, "shadow_red", "shadow_green", "shadow_blue")? {
        grade.lift = wheel;
    }
    if let Some(wheel) = wheel_of(input, "midtone_red", "midtone_green", "midtone_blue")? {
        grade.gamma = wheel;
    }
    if let Some(wheel) = wheel_of(input, "highlight_red", "highlight_green", "highlight_blue")? {
        grade.gain = wheel;
    }
    if let Some(pivot) = number_of(input, "pivot")? {
        grade.pivot = pivot;
    }
    Ok(grade)
}

/// The tone curves a request asks for.
///
/// The points of every curve travel in one list, and each point names the
/// channel it belongs to. A channel the list carries nothing for keeps the
/// curve that leaves it alone.
fn tone_of(input: &Value) -> R<ToneMaps> {
    let rows = match input.get("curve_points") {
        None => return Ok(ToneMaps::neutral()),
        Some(Value::Array(rows)) => rows,
        Some(value) => return Err(format!("curve_points carries {value}, which is not a list")),
    };
    let mut grouped: [Vec<CurvePoint>; 4] = Default::default();
    for (position, row) in rows.iter().enumerate() {
        let object = row
            .as_object()
            .ok_or_else(|| format!("The curve point at position {position} is not an object"))?;
        refuse_unknown_keys(
            object,
            &CURVE_POINT_FIELDS,
            &format!("The curve point at position {position}"),
            "a curve point",
        )?;
        let channel = match object.get("channel") {
            None => {
                return Err(format!(
                    "The curve point at position {position} carries no channel"
                ))
            }
            Some(Value::String(name)) => name.as_str(),
            Some(value) => {
                return Err(format!(
                    "The curve point at position {position} carries channel as {value}, which is \
                     not text"
                ))
            }
        };
        let slot = CURVE_CHANNELS
            .iter()
            .position(|name| *name == channel)
            .ok_or_else(|| {
                format!(
                    "The curve point at position {position} names the channel {channel}, which \
                     is not one of {}",
                    CURVE_CHANNELS.join(", ")
                )
            })?;
        let at = |key: &str| -> R<f64> {
            match object.get(key) {
                None => Err(format!(
                    "The curve point at position {position} carries no {key}"
                )),
                Some(Value::Null) => Err(format!(
                    "The curve point at position {position} carries null for {key}"
                )),
                Some(Value::Number(value)) => {
                    let number = value.as_f64().ok_or_else(|| {
                        format!(
                            "The curve point at position {position} carries {key}, which is not \
                             a finite number"
                        )
                    })?;
                    if !number.is_finite() {
                        return Err(format!(
                            "The curve point at position {position} carries {key}, which is not \
                             a finite number"
                        ));
                    }
                    Ok(number)
                }
                Some(_) => Err(format!(
                    "The curve point at position {position} carries {key}, which is not a number"
                )),
            }
        };
        grouped[slot].push(CurvePoint {
            position: at("position")?,
            value: at("value")?,
        });
    }
    let mut tone = ToneMaps::neutral();
    let curves = [
        &mut tone.luma,
        &mut tone.red,
        &mut tone.green,
        &mut tone.blue,
    ];
    for (slot, curve) in curves.into_iter().enumerate() {
        if !grouped[slot].is_empty() {
            *curve = ToneCurve::through(std::mem::take(&mut grouped[slot]))?;
        }
    }
    Ok(tone)
}

/// The keys a request asks for.
///
/// Every field of a key is optional and takes the value the engine itself
/// treats as neutral, so a key that names nothing holds every colour and
/// leaves it alone. Unknown keys, null values, wrong types, and out-of-range
/// parameters are refused.
fn keys_of(input: &Value) -> R<Keyer> {
    let rows = match input.get("keys") {
        None => return Ok(Keyer::new(Vec::new())),
        Some(Value::Array(rows)) => rows,
        Some(value) => return Err(format!("keys carries {value}, which is not a list")),
    };
    let mut keys = Vec::with_capacity(rows.len());
    for (position, row) in rows.iter().enumerate() {
        let object = row
            .as_object()
            .ok_or_else(|| format!("The key at position {position} is not an object"))?;
        refuse_unknown_keys(
            object,
            &KEY_FIELDS,
            &format!("The key at position {position}"),
            "a key",
        )?;
        let number = |key: &str| -> R<Option<f64>> {
            match object.get(key) {
                None => Ok(None),
                Some(Value::Null) => Err(format!(
                    "The key at position {position} carries null for {key}"
                )),
                Some(Value::Number(value)) => {
                    let parsed = value.as_f64().ok_or_else(|| {
                        format!(
                            "The key at position {position} carries {key} as {value}, which is \
                             not a finite number"
                        )
                    })?;
                    if !parsed.is_finite() {
                        return Err(format!(
                            "The key at position {position} carries {key} as {parsed}, which is \
                             not a finite number"
                        ));
                    }
                    Ok(Some(parsed))
                }
                Some(value) => Err(format!(
                    "The key at position {position} carries {key} as {value}, which is not a \
                     number"
                )),
            }
        };
        let mut range = HslRange::everything();
        for (field, slot) in [
            ("hue_low", &mut range.hue_low),
            ("hue_high", &mut range.hue_high),
            ("hue_softness", &mut range.hue_softness),
            ("saturation_low", &mut range.saturation_low),
            ("saturation_high", &mut range.saturation_high),
            ("saturation_softness", &mut range.saturation_softness),
            ("luminance_low", &mut range.luminance_low),
            ("luminance_high", &mut range.luminance_high),
            ("luminance_softness", &mut range.luminance_softness),
        ] {
            if let Some(value) = number(field)? {
                *slot = value;
            }
        }
        for (field, value) in [
            ("hue_softness", range.hue_softness),
            ("saturation_softness", range.saturation_softness),
            ("luminance_softness", range.luminance_softness),
        ] {
            if value < 0.0 {
                return Err(format!(
                    "The key at position {position} carries negative {field} ({value})"
                ));
            }
        }
        for (field, value) in [
            ("saturation_low", range.saturation_low),
            ("saturation_high", range.saturation_high),
            ("luminance_low", range.luminance_low),
            ("luminance_high", range.luminance_high),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "The key at position {position} carries {field} ({value}), which is outside \
                     the unit range"
                ));
            }
        }
        if range.saturation_low > range.saturation_high {
            return Err(format!(
                "The key at position {position} carries saturation_low ({}) above \
                 saturation_high ({})",
                range.saturation_low, range.saturation_high
            ));
        }
        if range.luminance_low > range.luminance_high {
            return Err(format!(
                "The key at position {position} carries luminance_low ({}) above \
                 luminance_high ({})",
                range.luminance_low, range.luminance_high
            ));
        }
        let mut correction = KeyCorrection::neutral();
        for (field, slot) in [
            ("hue_turn", &mut correction.hue_turn),
            ("saturation", &mut correction.saturation),
            ("luminance", &mut correction.luminance),
        ] {
            if let Some(value) = number(field)? {
                *slot = value;
            }
        }
        keys.push(Key { range, correction });
    }
    Ok(Keyer::new(keys))
}

/// The grading a request asks the engine to run, with no table in it.
///
/// The table travels beside the grading rather than inside it, because the
/// strength a request asks a table to carry is not a part of the grading
/// itself.
fn pipeline_of(input: &Value) -> R<GradingPipeline> {
    let mut pipeline = GradingPipeline::neutral();
    pipeline.grade = grade_of(input)?;
    pipeline.tone = tone_of(input)?;
    pipeline.keys = keys_of(input)?;
    Ok(pipeline)
}

pub(crate) fn delivery_options(input: &Value) -> R<(bool, Option<u8>)> {
    let preserve = match input.get("alpha") {
        None => false,
        Some(Value::String(mode)) if mode == "black" => false,
        Some(Value::String(mode)) if mode == "preserve" => true,
        _ => return Err("alpha must be black or preserve".into()),
    };
    let depth = match count_of(input, "output_depth")? {
        None => None,
        Some(bits @ (8 | 16)) => Some(bits as u8),
        _ => return Err("output_depth must be 8 or 16".into()),
    };
    Ok((preserve, depth))
}

fn signal_info(frame: &Frame) -> Value {
    json!({"depth":frame.depth, "primaries":frame.primaries, "transfer":frame.transfer,
        "matrix":frame.matrix,"alpha":frame.alpha.is_some(), "luma_weights": frame.weights()})
}

struct PictureGrade {
    pipeline: GradingPipeline,
    table: Option<CubeLut>,
    intensity: f64,
    preserve: bool,
    depth: Option<u8>,
    _table_lease: Option<BudgetLease>,
}

impl PictureGrade {
    fn new(input: &Value) -> R<Self> {
        let (preserve, depth) = delivery_options(input)?;
        let pipeline = validate_grading_controls(input)?;
        let intensity = validate_lut_intensity(input)?;
        let (table, lease) = if let Some(path) = path_of(input, "lut")? {
            use std::io::Read;
            let file = std::fs::File::open(&path)
                .map_err(|e| format!("Cannot read LUT {}: {e}", path.display()))?;
            let len = file.metadata().map_err(|e| e.to_string())?.len();
            // Even the shortest RGB row requires six bytes of text. Account
            // for vector growth, the source string and the implicit lattice.
            let lease = reserve_budget(len.saturating_mul(10).saturating_add(256))?;
            let mut text = String::new();
            text.try_reserve_exact(usize::try_from(len).map_err(|_| "LUT too large")?)
                .map_err(|e| e.to_string())?;
            file.take(len.saturating_add(1))
                .read_to_string(&mut text)
                .map_err(|e| e.to_string())?;
            if text.len() as u64 != len {
                return Err("LUT size changed while reading".into());
            }
            (Some(CubeLut::parse(&text)?), Some(lease))
        } else {
            (None, None)
        };
        Ok(Self {
            pipeline,
            table,
            intensity,
            preserve,
            depth,
            _table_lease: lease,
        })
    }

    fn apply(&self, frame: &Frame, workers: usize, cancelled: &dyn Fn() -> bool) -> R<Frame> {
        let mut graded = self.pipeline.apply_controls(frame, workers, cancelled)?;
        if let Some(table) = &self.table {
            if cancelled() {
                return Err("Grade cancelled".into());
            }
            let mapped = table.apply(&graded, workers)?;
            graded = if self.intensity >= 1.0 {
                mapped
            } else {
                blend(&graded, &mapped, self.intensity)
            };
        }
        graded.depth = self.depth.unwrap_or(if frame.depth > 8 { 16 } else { 8 });
        Ok(graded)
    }
}

pub(crate) fn preview(input: &Value) -> R<(Frame, Frame)> {
    if validate_request(input)? != "grade" {
        return Err("Preview needs a grade".into());
    }
    let grade = PictureGrade::new(input)?;
    let workers = worker_count(validate_workers(input)?);
    let source = required_path(input, "source")?;
    let decoded = read_source(&source, validate_video_selection(input)?, grade.preserve)?;
    let frame = decoded.frame;
    let bands = row_bands(frame.height, workers).len() as u64;
    let _working = reserve_budget(
        frame_resident_bytes(&frame)
            .saturating_mul(6)
            .saturating_add(
                (bands + 1).saturating_mul(LEVELS as u64 * 8 + frame.width as u64 * 32),
            ),
    )?;
    let graded = grade.apply(&frame, workers, &|| false)?;
    let scopes = media::render_scopes(
        &graded,
        [true; 4],
        Some(&measure_parade(&graded, workers)),
        Some(&measure_waveform(&graded, workers)),
        Some(&measure_vectorscope(&graded, VECTORSCOPE_CELLS, workers)?),
        Some(&measure_histogram(&graded, HISTOGRAM_BINS, workers)?),
    )?;
    Ok((graded, scopes))
}

/// Carries a picture part of the way toward the picture a table produced.
fn blend(source: &Frame, mapped: &Frame, intensity: f64) -> Frame {
    let mix = |from: u16, to: u16| sample_of(unit(from) + (unit(to) - unit(from)) * intensity);
    Frame {
        depth: source.depth,
        alpha: source.alpha.clone(),
        primaries: source.primaries,
        transfer: source.transfer,
        matrix: source.matrix,
        width: source.width,
        height: source.height,
        red: source
            .red
            .iter()
            .zip(&mapped.red)
            .map(|(from, to)| mix(*from, *to))
            .collect(),
        green: source
            .green
            .iter()
            .zip(&mapped.green)
            .map(|(from, to)| mix(*from, *to))
            .collect(),
        blue: source
            .blue
            .iter()
            .zip(&mapped.blue)
            .map(|(from, to)| mix(*from, *to))
            .collect(),
    }
}

/// Decodes still-picture bytes (PNG, JPEG, BMP, or P6 PPM) into a 16-bit
/// [`Frame`] and canonical format tag.
pub(crate) fn decode_still_picture(
    path: &Path,
    bytes: &[u8],
    preserve: bool,
) -> R<(Frame, &'static str)> {
    if preserve && bytes.starts_with(b"\x89PNG") {
        return media::decode_still_bytes_with_alpha(path, bytes, true)?
            .ok_or("Invalid PNG header".into());
    }
    if bytes.starts_with(b"\x89PNG") {
        return Ok((media::decode_png(path, bytes)?, "png"));
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return Ok((media::decode_jpeg(path, bytes)?, "jpeg"));
    }
    if let Some(decoded) = media::decode_still_bytes_with_alpha(path, bytes, preserve)? {
        return Ok(decoded);
    }
    Err(format!(
        "The picture at {} has a truncated or unrecognized PNG, JPEG, BMP, or P6 PPM header",
        path.display()
    ))
}

/// Decodes still-picture bytes (PNG, JPEG, BMP, or P6 PPM) directly to an
/// 8-bit BT.601 studio-range luma plane `(luma, width, height)`.
pub(crate) fn decode_still_luma8(path: &Path, bytes: &[u8]) -> R<(Vec<u8>, usize, usize)> {
    let (frame, _) = decode_still_picture(path, bytes, false)?;
    let (red, green, blue) = frame.to_eight_bit();
    let count = frame
        .width
        .checked_mul(frame.height)
        .ok_or("Picture dimensions overflow the luma plane")?;
    let mut luma = Vec::with_capacity(count);
    for idx in 0..count {
        let r = i32::from(red[idx]);
        let g = i32::from(green[idx]);
        let b = i32::from(blue[idx]);
        luma.push((16 + ((r * 66 + g * 129 + b * 25 + 128) >> 8)).clamp(16, 235) as u8);
    }
    Ok((luma, frame.width, frame.height))
}

/// A source path names a still picture when it carries a picture extension
/// or no extension at all; anything else names a timed clip. The picture
/// operations and the live preview dispatch on this, so every surface reads
/// it the same way.
pub(crate) fn is_still_source(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        None => true,
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "ppm" | "png" | "bmp" | "jpg" | "jpeg"
        ),
    }
}

/// Share the same content probe between destination validation and decoding.
pub(crate) fn still_source(path: &Path) -> R<bool> {
    use std::io::Read;
    let mut head = [0u8; 64];
    let head_len = {
        let mut f = std::fs::File::open(path).map_err(|error| {
            format!(
                "The picture at {} could not be read: {error}",
                path.display()
            )
        })?;
        f.read(&mut head).map_err(|error| {
            format!(
                "The picture at {} could not be read: {error}",
                path.display()
            )
        })?
    };
    let probe = &head[..head_len];

    let is_still_header = probe.starts_with(b"\x89PNG")
        || probe.starts_with(&[0xFF, 0xD8])
        || (probe.len() >= 18
            && &probe[0..2] == b"BM"
            && matches!(
                u32::from_le_bytes([probe[14], probe[15], probe[16], probe[17]]),
                12 | 40 | 52 | 56 | 108 | 124
            ))
        || (probe.len() >= 3
            && probe[0] == b'P'
            && probe[1].is_ascii_digit()
            && probe[2].is_ascii_whitespace());

    Ok(is_still_header)
}

/// Reads a still picture (PNG, JPEG, BMP, or P6 PPM) or a selected frame from
/// a real video container (MP4, MOV, MKV, AVI, MPEG-2) in pure Rust.
pub(crate) fn read_source(
    path: &Path,
    selection: VideoSelection,
    preserve: bool,
) -> R<VideoSourceFrame> {
    let meta = std::fs::metadata(path).map_err(|error| {
        format!(
            "The picture at {} could not be read: {error}",
            path.display()
        )
    })?;
    if meta.is_dir() {
        return Err(format!(
            "The source at {} names a directory rather than a picture or video file",
            path.display()
        ));
    }
    let file_len = meta.len();
    if file_len == 0 {
        return Err(format!(
            "The source at {} is empty (0 bytes)",
            path.display()
        ));
    }

    if still_source(path)? {
        let _file_lease = reserve_budget(file_len)?;
        let bytes = std::fs::read(path).map_err(|error| {
            format!(
                "The picture at {} could not be read: {error}",
                path.display()
            )
        })?;
        let (frame, format) = decode_still_picture(path, &bytes, preserve)?;
        match selection {
            VideoSelection::Default | VideoSelection::Frame(0) | VideoSelection::TimestampNs(0) => {
                return Ok(VideoSourceFrame {
                    frame,
                    format,
                    total_frames: 1,
                    selected_frame: 0,
                    timestamp_ms: 0,
                });
            }
            VideoSelection::Frame(idx) => {
                return Err(format!(
                    "frame {idx} is out of range for still {format} image {} (only frame 0 exists)",
                    path.display()
                ));
            }
            VideoSelection::TimestampNs(ns) => {
                return Err(format!(
                    "timestamp {} ms exceeds the duration of still {format} image {} (0 ms)",
                    ns / 1_000_000,
                    path.display()
                ));
            }
        }
    }

    if let Some(video_decoder) = VIDEO_DECODER.get() {
        return video_decoder(path, selection, preserve);
    }

    // Fallback when running standalone unit tests without the container mux/demux modules:
    // attempt still decoding so corrupt still files still report precise format diagnostics.
    let _file_lease = reserve_budget(file_len)?;
    let bytes = std::fs::read(path).map_err(|error| {
        format!(
            "The picture at {} could not be read: {error}",
            path.display()
        )
    })?;
    if let Some((frame, format)) = media::decode_still_bytes(path, &bytes)? {
        return Ok(VideoSourceFrame {
            frame,
            format,
            total_frames: 1,
            selected_frame: 0,
            timestamp_ms: 0,
        });
    }
    Err(format!(
        "The source at {} is not a supported PNG, JPEG, BMP, P6 PPM, MP4, MOV, or MKV file",
        path.display()
    ))
}

/// Staging and publication share a filesystem. Only a complete, synced
/// inode is ever bound to the requested name, without replacing a racer.
pub(crate) struct Staged {
    temporary: PathBuf,
    destination: PathBuf,
}

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temporary);
    }
}

impl Staged {
    pub(crate) fn new(
        path: &Path,
        key: &str,
        write: impl FnOnce(&mut std::fs::File) -> R<()>,
    ) -> R<Self> {
        refuse_existing_destination(path, key)?;
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|e| format!("Cannot allocate temporary name: {e}"))?;
        let temporary =
            path.with_file_name(format!(".scope-{:032x}.part", u128::from_ne_bytes(nonce)));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|e| format!("Cannot stage {key} at {}: {e}", path.display()))?;
        let stage = Self {
            temporary,
            destination: path.to_owned(),
        };
        write(&mut file).map_err(|e| format!("Cannot write {key} at {}: {e}", path.display()))?;
        file.sync_all()
            .map_err(|e| format!("Cannot sync {key} at {}: {e}", path.display()))?;
        drop(file);
        Ok(stage)
    }

    pub(crate) fn publish(self) -> R<()> {
        std::fs::hard_link(&self.temporary, &self.destination).map_err(|e| {
            format!(
                "Cannot publish {} without overwriting: {e}",
                self.destination.display()
            )
        })
    }
}

// The fixed-code compressor holds a dictionary of 8192 sample positions.
pub(crate) const PNG_WORKSPACE: u64 = 8192 * std::mem::size_of::<usize>() as u64;

fn stage_picture(path: &Path, frame: &Frame) -> R<(Staged, &'static str)> {
    let ext = validate_picture_output_path(path)?;
    let _encoding = reserve_budget(
        frame_resident_bytes(frame)
            .saturating_mul(6)
            .saturating_add(if ext == "png" { PNG_WORKSPACE } else { 0 }),
    )?;
    let (bytes, format) = match ext {
        "ppm" => (media::encode_ppm(frame)?, "ppm"),
        "png" => (media::encode_png(frame)?, "png"),
        "bmp" => (media::encode_bmp(frame)?, "bmp"),
        "jpg" | "jpeg" => (media::encode_jpeg(frame)?, "jpeg"),
        _ => unreachable!(),
    };
    Ok((
        Staged::new(path, "output", |f| {
            f.write_all(&bytes).map_err(|e| e.to_string())
        })?,
        format,
    ))
}

pub(crate) fn write_picture(path: &Path, frame: &Frame) -> R<&'static str> {
    let (stage, format) = stage_picture(path, frame)?;
    stage.publish()?;
    Ok(format)
}

/// Encode straight-alpha 8-bit RGBA pixels (`width * height * 4` bytes) as a
/// standards-compliant 8-bit RGBA PNG (`color_type = 6`) with zero metadata.
pub(crate) fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> R<Vec<u8>> {
    media::encode_rgba8_png_direct(width, height, rgba)
}

/// Encode straight-alpha 8-bit RGBA pixels as an 8-bit RGBA PNG preserving
/// optional `cICP` primaries/transfer metadata needed for playback.
pub(crate) fn encode_rgba8_png_with_cicp(
    width: u32,
    height: u32,
    rgba: &[u8],
    primaries: Option<u16>,
    transfer: Option<u16>,
) -> R<Vec<u8>> {
    media::encode_rgba8_png_cicp_direct(width, height, rgba, primaries, transfer)
}

/// Encode 16-bit RGB or straight-alpha RGBA samples (`width * height` pixels)
/// as a standards-compliant 16-bit PNG (`bit_depth = 16`, `color_type = 2` or
/// `6`), preserving optional `cICP` color metadata.
pub(crate) fn encode_samples16_png(
    width: u32,
    height: u32,
    sample_at: impl Fn(usize) -> [u16; 4],
    include_alpha: bool,
    primaries: Option<u16>,
    transfer: Option<u16>,
) -> R<Vec<u8>> {
    media::encode_samples16_png_direct(width, height, sample_at, include_alpha, primaries, transfer)
}

fn stage_cube(path: &Path, table: &CubeLut) -> R<Staged> {
    validate_cube_output_path(path)?;
    let _buffer = reserve_budget(8192)?;
    Staged::new(path, "output", |file| {
        let mut writer = std::io::BufWriter::new(file);
        if let Some(title) = &table.title {
            writeln!(writer, "TITLE \"{}\"", title.replace('"', "'")).map_err(|e| e.to_string())?;
        }
        let mut rows = |kind: &str, size: usize, samples: &[[f64; 3]]| -> std::io::Result<()> {
            writeln!(writer, "{kind} {size}")?;
            for [r, g, b] in samples {
                writeln!(writer, "{r} {g} {b}")?;
            }
            Ok(())
        };
        if let Some(curve) = &table.one_dimensional {
            rows("LUT_1D_SIZE", curve.size, &curve.samples).map_err(|e| e.to_string())?;
        }
        rows("LUT_3D_SIZE", table.size, &table.samples).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())
    })
}

pub(crate) fn write_cube(path: &Path, table: &CubeLut) -> R<()> {
    stage_cube(path, table)?.publish()
}

/// A picture that carries every sample of a table grid of the given edge.
///
/// The samples sit at the places the grid holds them at, so a picture that
/// passes through the grading and is read back gives the table the grading
/// produces at every one of them.
fn probe_frame(edge: usize) -> R<Frame> {
    let width = edge
        .checked_mul(edge)
        .ok_or_else(|| format!("An exported table of {edge} samples along one edge overflows"))?;
    let mut frame = Frame::new(width, edge)?;
    let span = edge - 1;
    let place = |index: usize| -> u16 { ((PEAK as usize * index + span / 2) / span) as u16 };
    for blue in 0..edge {
        for green in 0..edge {
            for red in 0..edge {
                frame.set(
                    green * edge + red,
                    blue,
                    [place(red), place(green), place(blue)],
                );
            }
        }
    }
    Ok(frame)
}

/// Stage both files before publishing either. An independent report race
/// after the primary commit must not turn a completed grade into a failure.
fn publish_result(
    input: &Value,
    mut result: Value,
    primary: Option<Staged>,
    cancelled: &dyn Fn() -> bool,
) -> R<Value> {
    if let Some(stage) = &primary {
        result["output_bytes"] = json!(std::fs::metadata(&stage.temporary)
            .map_err(|e| e.to_string())?
            .len());
    }
    let report = report_output_path_of(input)?
        .map(|path| {
            let _buffer = reserve_budget(8192)?;
            Staged::new(&path, "report", |file| {
                let mut writer = std::io::BufWriter::new(file);
                serde_json::to_writer_pretty(&mut writer, &result).map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())
            })
        })
        .transpose()?;
    if cancelled() {
        return Err("Grade cancelled before publication".into());
    }
    let committed = primary.is_some();
    if let Some(primary) = primary {
        primary.publish()?;
    }
    if let Some(report) = report {
        if let Err(error) = report.publish() {
            if !committed {
                return Err(error);
            }
            result["report_error"] = json!(error);
        }
    }
    Ok(result)
}

/// The measurements of one set of samples, as JSON.
fn statistics_json(statistics: &ScopeStatistics) -> Value {
    json!({
        "count": statistics.count,
        "low": statistics.low,
        "high": statistics.high,
        "mean": statistics.mean,
        "median": statistics.median,
        "below": statistics.below,
        "above": statistics.above,
    })
}

/// The trace of one column, as JSON.
fn trace_json(trace: &ColumnTrace) -> Value {
    json!({
        "column": trace.column,
        "low": trace.low,
        "high": trace.high,
        "mean": trace.mean,
    })
}

/// Measures the scopes of a still picture or selected video frame and renders
/// a scope image when `output` is requested.
fn measure(input: &Value, workers: usize) -> R<Value> {
    let source = required_path(input, "source")?;
    let output = scope_output_path_of(input)?;
    let report = report_output_path_of(input)?;
    if let Some(ref out) = output {
        if source == *out {
            return Err("The source and the output are the same file".into());
        }
        if report.as_deref() == Some(out.as_path()) {
            return Err("The report and the output are the same file".into());
        }
        refuse_existing_destination(out, "output")?;
    }
    if let Some(ref rep) = report {
        if source == *rep {
            return Err("The source and the report are the same file".into());
        }
        refuse_existing_destination(rep, "report")?;
    }
    let selection = validate_video_selection(input)?;
    let wanted = scopes_of(input)?;
    let cells = validate_vectorscope_cells(input)?;
    let bins = validate_histogram_bins(input)?;
    let decoded = read_source(&source, selection, false)?;
    let frame = decoded.frame;
    let _frame_lease = reserve_budget(frame_resident_bytes(&frame))?;
    let band_count = row_bands(frame.height, workers).len() as u64;
    // Returned traces, bins and their JSON representation stay live together.
    let trace_bytes = (frame.width as u64)
        .saturating_mul(1024)
        .saturating_mul(3 * wanted[0] as u64 + wanted[1] as u64);
    let grid_bytes = if wanted[2] {
        (cells as u64).pow(2) * 64
    } else {
        0
    };
    let histogram_bytes = if wanted[3] { bins as u64 * 4 * 64 } else { 0 };
    let _result = reserve_budget(
        trace_bytes
            .saturating_add(grid_bytes)
            .saturating_add(histogram_bytes),
    )?;
    let plane_scope_bytes = ((LEVELS as u64)
        .saturating_mul(std::mem::size_of::<u64>() as u64)
        .saturating_add((frame.width as u64).saturating_mul(32)))
    .saturating_mul(band_count.saturating_add(1));
    let mut scopes = serde_json::Map::new();
    let parade_data = if wanted[0] {
        let _parade_lease = reserve_budget(plane_scope_bytes)?;
        let parade = measure_parade(&frame, workers);
        scopes.insert(
            "parade".into(),
            json!({
                "red": {
                    "statistics": statistics_json(&parade.red.statistics),
                    "traces": parade.red.traces.iter().map(trace_json).collect::<Vec<_>>(),
                },
                "green": {
                    "statistics": statistics_json(&parade.green.statistics),
                    "traces": parade.green.traces.iter().map(trace_json).collect::<Vec<_>>(),
                },
                "blue": {
                    "statistics": statistics_json(&parade.blue.statistics),
                    "traces": parade.blue.traces.iter().map(trace_json).collect::<Vec<_>>(),
                },
            }),
        );
        Some(parade)
    } else {
        None
    };
    let waveform_data = if wanted[1] {
        let luma_bytes = (frame.red.len() as u64).saturating_mul(std::mem::size_of::<u16>() as u64);
        let _waveform_lease = reserve_budget(plane_scope_bytes.saturating_add(luma_bytes))?;
        let waveform = measure_waveform(&frame, workers);
        scopes.insert(
            "waveform".into(),
            json!({
                "statistics": statistics_json(&waveform.statistics),
                "traces": waveform.traces.iter().map(trace_json).collect::<Vec<_>>(),
            }),
        );
        Some(waveform)
    } else {
        None
    };
    let vectorscope_data = if wanted[2] {
        let vectorscope = measure_vectorscope(&frame, cells, workers)?;
        scopes.insert(
            "vectorscope".into(),
            json!({
                "cells": vectorscope.cells,
                "counts": vectorscope.counts,
                "statistics": {
                    "count": vectorscope.statistics.count,
                    "hue": vectorscope.statistics.hue,
                    "chroma": vectorscope.statistics.chroma,
                    "peak": vectorscope.statistics.peak,
                    "outside": vectorscope.statistics.outside,
                },
            }),
        );
        Some(vectorscope)
    } else {
        None
    };
    let histogram_data = if wanted[3] {
        let histogram = measure_histogram(&frame, bins, workers)?;
        scopes.insert(
            "histogram".into(),
            json!({
                "bins": histogram.bins,
                "red": histogram.red,
                "green": histogram.green,
                "blue": histogram.blue,
                "luma": histogram.luma,
            }),
        );
        Some(histogram)
    } else {
        None
    };

    let rendered_meta = if let Some(ref out) = output {
        let scope_frame = media::render_scopes(
            &frame,
            wanted,
            parade_data.as_ref(),
            waveform_data.as_ref(),
            vectorscope_data.as_ref(),
            histogram_data.as_ref(),
        )?;
        let (stage, fmt) = stage_picture(out, &scope_frame)?;
        Some((
            stage,
            out.clone(),
            fmt,
            scope_frame.width,
            scope_frame.height,
        ))
    } else {
        None
    };

    let mut result = json!({
        "action": "measure",
        "source": source,
        "source_format": decoded.format,
        "width": frame.width,
        "height": frame.height,
        "frames": decoded.total_frames,
        "frame": decoded.selected_frame,
        "timestamp_ms": decoded.timestamp_ms,
        "workers": USED_WORKERS.get(),
        "signal": signal_info(&frame),
        "scopes": Value::Object(scopes),
    });
    let primary = rendered_meta.map(|(stage, out_path, fmt, sw, sh)| {
        if let Some(obj) = result.as_object_mut() {
            obj.insert("output".into(), json!(out_path));
            obj.insert("scope_format".into(), json!(fmt));
            obj.insert("scope_width".into(), json!(sw));
            obj.insert("scope_height".into(), json!(sh));
        }
        stage
    });
    publish_result(input, result, primary, &|| false)
}

/// Grades a still picture or selected video frame, maps it through a table
/// when the request names one, and writes the result.
pub(crate) fn grade_with_cancel(input: &Value, cancelled: &dyn Fn() -> bool) -> R<Value> {
    if validate_request(input)? != "grade" {
        return Err("Expected a grade request".into());
    }
    USED_WORKERS.set(1);
    grade(input, worker_count(validate_workers(input)?), cancelled)
}

fn grade(input: &Value, workers: usize, cancelled: &dyn Fn() -> bool) -> R<Value> {
    let source = required_path(input, "source")?;
    let output = required_write_path(input, "output")?;
    let format = validate_grade_destination(input, &output)?;
    let report = report_output_path_of(input)?;
    if source == output {
        return Err("The source and the output are the same file".into());
    }
    if report.as_deref() == Some(output.as_path()) {
        return Err("The report and the output are the same file".into());
    }
    if Some(source.as_path()) == report.as_deref() {
        return Err("The source and the report are the same file".into());
    }
    refuse_existing_destination(&output, "output")?;
    if let Some(ref rep) = report {
        refuse_existing_destination(rep, "report")?;
    }
    let selection = validate_video_selection(input)?;
    let graph = PictureGrade::new(input)?;
    if format == "mov" {
        let writer = MOVIE_WRITER
            .get()
            .ok_or("Movie export requires the video runtime")?;
        let mut count = 0;
        let mut dimensions = (0usize, 0usize);
        let mut depth = 0;
        let stage = Staged::new(&output, "output", |file| {
            count = writer(&source, &output, file, graph.preserve, cancelled, &mut |picture| {
                let _working = reserve_budget(
                    frame_resident_bytes(&picture)
                        .saturating_mul(10)
                        .saturating_add(PNG_WORKSPACE),
                )?;
                let graded = graph.apply(&picture, workers, cancelled)?;
                dimensions = (graded.width, graded.height);
                depth = graded.depth;
                media::encode_png(&graded)
            })?;
            Ok(())
        })?;
        let result = json!({"action":"grade","source":source,"output":output,"output_format":"mov",
            "width":dimensions.0,"height":dimensions.1,"output_depth":depth,"frames":count,
            "lut":path_of(input,"lut")?, "lut_intensity":graph.intensity,
            "workers":USED_WORKERS.get()});
        return publish_result(input, result, Some(stage), cancelled);
    }
    let decoded = read_source(&source, selection, graph.preserve)?;
    let frame = decoded.frame;
    if frame.alpha.is_some() && format != "png" {
        return Err("Preserving alpha requires PNG output".into());
    }
    let _grade_lease = reserve_budget(frame_resident_bytes(&frame).saturating_mul(6))?;
    let mut graded = graph.apply(&frame, workers, cancelled)?;
    if !matches!(format, "png" | "ppm") {
        if graph.depth == Some(16) {
            return Err("16-bit output requires PNG or PPM".into());
        }
        graded.depth = 8;
    }
    let (stage, output_format) = stage_picture(&output, &graded)?;
    let result = json!({
        "action": "grade",
        "source": source,
        "source_format": decoded.format,
        "output": output,
        "output_format": output_format,
        "width": graded.width,
        "height": graded.height,
        "frames": decoded.total_frames,
        "frame": decoded.selected_frame,
        "timestamp_ms": decoded.timestamp_ms,
        "lut": path_of(input, "lut")?,
        "lut_intensity": graph.intensity,
        "signal": signal_info(&frame),
        "output_depth": graded.depth,
        "workers": USED_WORKERS.get(),
    });
    publish_result(input, result, Some(stage), cancelled)
}

/// Bakes a grading into a cube table by carrying every sample of a table grid
/// through it, and writes the table.
fn export_lut(input: &Value, workers: usize) -> R<Value> {
    let output = required_write_path(input, "output")?;
    validate_cube_output_path(&output)?;
    let report = report_output_path_of(input)?;
    if report.as_deref() == Some(output.as_path()) {
        return Err("The report and the output are the same file".into());
    }
    refuse_existing_destination(&output, "output")?;
    if let Some(ref rep) = report {
        refuse_existing_destination(rep, "report")?;
    }
    let edge = validate_lut_edge(input)?;
    let samples_count = edge
        .checked_mul(edge)
        .and_then(|sq| sq.checked_mul(edge))
        .ok_or_else(|| format!("An exported table of {edge} samples along one edge overflows"))?;
    let working_bytes = (samples_count as u64).saturating_mul(72);
    let _lut_lease = reserve_budget(working_bytes)?;
    let pipeline = validate_grading_controls(input)?;
    let probe = probe_frame(edge)?;
    let baked = pipeline.apply(&probe, workers)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(samples_count)
        .map_err(|error| format!("Could not allocate cube LUT grid: {error}"))?;
    for index in 0..samples_count {
        let red = index % edge;
        let green = (index / edge) % edge;
        let blue = index / (edge * edge);
        let mapped = baked.sample(green * edge + red, blue);
        // The cube lattice has exact rational node positions. A neutral
        // channel must not inherit the rounding error of a 16-bit probe.
        let original = probe.sample(green * edge + red, blue);
        let position = [red, green, blue];
        samples.push(std::array::from_fn(|i| {
            if mapped[i] == original[i] {
                position[i] as f64 / (edge - 1) as f64
            } else {
                unit(mapped[i])
            }
        }));
    }
    let table = CubeLut {
        title: None,
        size: edge,
        samples,
        one_dimensional: None,
        domain_low: [0.0; 3],
        domain_high: [1.0; 3],
    };
    let stage = stage_cube(&output, &table)?;
    let result = json!({
        "action": "export_lut",
        "output": output,
        "lut_edge": table.size,
        "samples": table.samples.len(),
        "workers": USED_WORKERS.get(),
    });
    publish_result(input, result, Some(stage), &|| false)
}
