//! Watercolour painting for photographs and video.
//!
//! The engine paints a picture the way watercolour paints a sheet. The
//! colours are thinned into a small set of washes, the pigment gathers at the
//! rim of every wash, and the sheet the paint sits on shows through the thin
//! places. Everything is made inside the program: the palette is derived from
//! the picture itself, the sheet is generated, and the pigment is mixed from
//! the colours already in the frame.
//!
//! The washes are mixed in a perceptual space, so two colours that look close
//! on the sheet stay close after they are thinned. The palette is held still
//! across a clip, and the frames around a frame are mixed into it, so a
//! painting does not shimmer from one frame to the next.

use crate::memory_budget::{reserve_dispatch, BudgetPolicy, DispatchLease};
use serde_json::{json, Value};
use std::time::Instant;

type R<T> = Result<T, String>;

/// The name the operation surface uses.
pub const OPERATION: &str = "watercolor_effect";

/// The fields one watercolour request carries.
pub const REQUEST_FIELDS: &[&str] = &[
    "source",
    "output",
    "wash_strength",
    "edge_intensity",
    "palette_detail",
    "paper_texture",
    "blend",
    "paper_color",
    "temporal_smooth",
    "workers",
    "bitrate_kbps",
];

/// The number of frames around a frame that are mixed into it.
pub const TEMPORAL_RADIUS: usize = 2;

/// The lowest number of colours the palette may hold.
pub const MIN_PALETTE_DETAIL: u32 = 2;

/// The highest number of colours the palette may hold.
pub const MAX_PALETTE_DETAIL: u32 = 256;

/// The control set one watercolour request carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The share of the colour that is thinned into the palette wash.
    pub wash_strength: f64,
    /// The gain the pigment takes at the rim of a wash.
    pub edge_intensity: f64,
    /// The number of colours the washes are mixed from.
    pub palette_detail: u32,
    /// The share of the sheet that shows through the paint.
    pub paper_texture: f64,
    /// The share of the painting that reaches the output.
    pub blend: f64,
    /// The colour of the sheet.
    pub paper_color: [u8; 3],
    /// The share of the frames around a frame that is mixed into it.
    pub temporal_smooth: f64,
    /// The workers the painting runs on. Zero lets the active resource policy
    /// choose the count.
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            wash_strength: 0.85,
            edge_intensity: 0.7,
            palette_detail: 12,
            paper_texture: 0.35,
            blend: 1.0,
            paper_color: [247, 243, 234],
            temporal_smooth: 0.35,
            workers: 0,
        }
    }
}

impl Settings {
    /// Read the whole control set from one operation request. A field the
    /// request leaves out keeps the product default for it.
    pub fn from_json(request: &Value) -> R<Self> {
        if !request.is_object() {
            return Err("The watercolour request must be a JSON object".into());
        }
        let mut settings = Settings::default();
        settings.wash_strength = number_field(request, "wash_strength", settings.wash_strength)?;
        settings.edge_intensity = number_field(request, "edge_intensity", settings.edge_intensity)?;
        settings.paper_texture = number_field(request, "paper_texture", settings.paper_texture)?;
        settings.blend = number_field(request, "blend", settings.blend)?;
        settings.temporal_smooth = number_field(request, "temporal_smooth", settings.temporal_smooth)?;
        if let Some(value) = request.get("palette_detail") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("palette_detail must be a whole number, got {value}"))?;
            settings.palette_detail = u32::try_from(number)
                .map_err(|_| format!("palette_detail carries {number}, which is out of range"))?;
        }
        if let Some(value) = request.get("workers") {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("workers must be a whole number, got {value}"))?;
            settings.workers = usize::try_from(number)
                .map_err(|_| format!("workers carries {number}, which is out of range"))?;
        }
        if let Some(value) = request.get("paper_color") {
            let text = value
                .as_str()
                .ok_or_else(|| format!("paper_color must be text, got {value}"))?;
            settings.paper_color = parse_colour(text)?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// Whether the control set is within the range the painting can work with.
    pub fn validate(&self) -> R<()> {
        if !(0.0..=1.0).contains(&self.wash_strength) {
            return Err(format!(
                "wash_strength carries {}, which is outside the share of 0 to 1",
                self.wash_strength
            ));
        }
        if !(0.0..=2.0).contains(&self.edge_intensity) {
            return Err(format!(
                "edge_intensity carries {}, which is outside the gain of 0 to 2",
                self.edge_intensity
            ));
        }
        if !(MIN_PALETTE_DETAIL..=MAX_PALETTE_DETAIL).contains(&self.palette_detail) {
            return Err(format!(
                "palette_detail carries {}, which is outside the range of {} to {} colours",
                self.palette_detail, MIN_PALETTE_DETAIL, MAX_PALETTE_DETAIL
            ));
        }
        if !(0.0..=1.0).contains(&self.paper_texture) {
            return Err(format!(
                "paper_texture carries {}, which is outside the share of 0 to 1",
                self.paper_texture
            ));
        }
        if !(0.0..=1.0).contains(&self.blend) {
            return Err(format!(
                "blend carries {}, which is outside the share of 0 to 1",
                self.blend
            ));
        }
        if !(0.0..=1.0).contains(&self.temporal_smooth) {
            return Err(format!(
                "temporal_smooth carries {}, which is outside the share of 0 to 1",
                self.temporal_smooth
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

/// A colour held in the perceptual space the washes are mixed in.
pub type Lab = [f32; 3];

/// The steps the lookup table takes over the lightness.
const LUT_L: usize = 96;
/// The steps the lookup table takes over the green-red axis.
const LUT_A: usize = 32;
/// The steps the lookup table takes over the blue-yellow axis.
const LUT_B: usize = 32;
/// The reach of the lookup table over the two colour axes.
const LUT_CHROMA: f32 = 0.5;
/// The weight the lightness carries when two colours are compared.
const LUT_L_WEIGHT: f32 = 1.0;
/// The weight a colour axis carries when two colours are compared.
const LUT_C_WEIGHT: f32 = 1.6;

/// The linear share of a colour channel.
fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// The encoded share of a linear colour channel.
fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

/// Take a colour into the perceptual space the washes are mixed in.
fn srgb_to_lab(rgb: [f32; 3]) -> Lab {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
    let long = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let medium = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let short = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * long + 0.7936177850 * medium - 0.0040720468 * short,
        1.9779984951 * long - 2.4285922050 * medium + 0.4505937099 * short,
        0.0259040371 * long + 0.7827717662 * medium - 0.8086757660 * short,
    ]
}

/// Bring a colour back out of the perceptual space the washes are mixed in.
fn lab_to_srgb(lab: Lab) -> [f32; 3] {
    let long = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let medium = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let short = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];
    let l = long * long * long;
    let m = medium * medium * medium;
    let s = short * short * short;
    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    [
        linear_to_srgb(r).clamp(0.0, 1.0),
        linear_to_srgb(g).clamp(0.0, 1.0),
        linear_to_srgb(b).clamp(0.0, 1.0),
    ]
}

/// The colour a request names, written the way the receipt carries it.
fn colour_text(colour: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", colour[0], colour[1], colour[2])
}

/// Read a colour from the six hexadecimal digits a request names.
pub fn parse_colour(text: &str) -> R<[u8; 3]> {
    let trimmed = text.trim();
    let digits = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "{text:?} is not a colour written as six hexadecimal digits"
        ));
    }
    let packed = u32::from_str_radix(digits, 16).map_err(|e| e.to_string())?;
    Ok([
        ((packed >> 16) & 0xff) as u8,
        ((packed >> 8) & 0xff) as u8,
        (packed & 0xff) as u8,
    ])
}

/// Read a number a request carries, keeping the current value when the
/// request leaves the field out.
fn number_field(request: &Value, key: &str, current: f64) -> R<f64> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(current),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("{key} must be a number, got {value}")),
    }
}

// ---------------------------------------------------------------------------
// The palette
// ---------------------------------------------------------------------------

/// The colours the washes are mixed from.
///
/// The palette is derived from the picture itself, so the sheet carries the
/// colours that were in the frame and no others. A table maps the space of
/// the picture onto the palette, so a pixel is thinned with one lookup.
pub struct Palette {
    /// The palette colours, in the perceptual space.
    colours: Vec<Lab>,
    /// The palette colour every point of the space falls on.
    lookup: Vec<u16>,
}

impl Palette {
    /// The palette colour a colour falls on.
    fn index_of(&self, lab: Lab) -> usize {
        let lightness = (lab[0].clamp(0.0, 1.0) * (LUT_L - 1) as f32).round() as usize;
        let green_red = (((lab[1].clamp(-LUT_CHROMA, LUT_CHROMA) + LUT_CHROMA)
            * (LUT_A - 1) as f32
            / (2.0 * LUT_CHROMA))
            .round()
            .clamp(0.0, (LUT_A - 1) as f32)) as usize;
        let blue_yellow = (((lab[2].clamp(-LUT_CHROMA, LUT_CHROMA) + LUT_CHROMA)
            * (LUT_B - 1) as f32
            / (2.0 * LUT_CHROMA))
            .round()
            .clamp(0.0, (LUT_B - 1) as f32)) as usize;
        self.lookup[(lightness * LUT_A + green_red) * LUT_B + blue_yellow] as usize
    }

    /// The palette colour a colour falls on, in the perceptual space.
    pub fn colour_at(&self, lab: Lab) -> Lab {
        self.colours[self.index_of(lab)]
    }

    /// The number of colours the palette holds.
    pub fn len(&self) -> usize {
        self.colours.len()
    }

    /// Whether the palette holds no colours at all.
    pub fn is_empty(&self) -> bool {
        self.colours.is_empty()
    }

    /// The palette colours, in the perceptual space.
    pub fn colours(&self) -> &[Lab] {
        &self.colours
    }
}

/// The steps the histogram of the picture takes over the lightness.
const HIST_L: usize = 32;
/// The steps the histogram of the picture takes over the green-red axis.
const HIST_A: usize = 16;
/// The steps the histogram of the picture takes over the blue-yellow axis.
const HIST_B: usize = 16;
/// The reach of the histogram over the two colour axes.
const HIST_CHROMA: f32 = 0.5;

/// The mean colour of the pixels in one cell of the histogram.
struct Bin {
    /// The mean colour of the pixels in the cell.
    colour: Lab,
    /// The number of pixels in the cell.
    count: u64,
}

/// The squared distance between two colours, weighted the way the eye reads
/// them: the lightness carries the most, and the two colour axes carry a
/// little more than the lightness does.
fn colour_distance(one: Lab, other: Lab) -> f32 {
    let lightness = one[0] - other[0];
    let green_red = one[1] - other[1];
    let blue_yellow = one[2] - other[2];
    LUT_L_WEIGHT * lightness * lightness
        + LUT_C_WEIGHT * (green_red * green_red + blue_yellow * blue_yellow)
}

/// Derive the colours the washes are mixed from.
///
/// The colours of the picture are counted into a histogram, the busiest cells
/// of the histogram seed the palette, and the seeds are then drawn towards
/// the colours they hold until they settle. The palette therefore carries the
/// colours that really are in the picture, and the number of them is the
/// detail the request asks for.
pub fn derive_palette(samples: &[(Lab, u64)], detail: u32) -> Palette {
    let detail = detail.max(MIN_PALETTE_DETAIL) as usize;
    let mut counts = vec![0u64; HIST_L * HIST_A * HIST_B];
    let mut sums = vec![[0f64; 3]; HIST_L * HIST_A * HIST_B];
    for (colour, count) in samples {
        let lightness =
            ((colour[0].clamp(0.0, 1.0) * (HIST_L - 1) as f32).round() as usize).min(HIST_L - 1);
        let green_red = (((colour[1].clamp(-HIST_CHROMA, HIST_CHROMA) + HIST_CHROMA)
            * (HIST_A - 1) as f32
            / (2.0 * HIST_CHROMA))
            .round()
            .clamp(0.0, (HIST_A - 1) as f32)) as usize;
        let blue_yellow = (((colour[2].clamp(-HIST_CHROMA, HIST_CHROMA) + HIST_CHROMA)
            * (HIST_B - 1) as f32
            / (2.0 * HIST_CHROMA))
            .round()
            .clamp(0.0, (HIST_B - 1) as f32)) as usize;
        let slot = (lightness * HIST_A + green_red) * HIST_B + blue_yellow;
        counts[slot] += *count;
        for (axis, value) in sums[slot].iter_mut().zip(colour.iter()) {
            *axis += *count as f64 * *value as f64;
        }
    }
    let mut bins: Vec<Bin> = Vec::new();
    for (slot, count) in counts.iter().enumerate() {
        if *count == 0 {
            continue;
        }
        let weight = *count as f64;
        bins.push(Bin {
            colour: [
                (sums[slot][0] / weight) as f32,
                (sums[slot][1] / weight) as f32,
                (sums[slot][2] / weight) as f32,
            ],
            count: *count,
        });
    }
    if bins.is_empty() {
        bins.push(Bin {
            colour: [0.0, 0.0, 0.0],
            count: 1,
        });
    }
    // The busiest cells seed the palette, and the ties are settled by the
    // colour itself so the same picture always yields the same palette.
    bins.sort_by(|one, other| {
        other
            .count
            .cmp(&one.count)
            .then_with(|| one.colour[0].total_cmp(&other.colour[0]))
            .then_with(|| one.colour[1].total_cmp(&other.colour[1]))
            .then_with(|| one.colour[2].total_cmp(&other.colour[2]))
    });
    let mut seeds: Vec<Lab> = bins.iter().take(detail).map(|bin| bin.colour).collect();
    if seeds.is_empty() {
        seeds.push([0.0, 0.0, 0.0]);
    }
    // The seeds are drawn towards the colours they hold until they settle.
    for _ in 0..24 {
        let mut sums = vec![[0f64; 3]; seeds.len()];
        let mut weights = vec![0f64; seeds.len()];
        for bin in &bins {
            let mut nearest = 0usize;
            let mut distance = f32::MAX;
            for (index, seed) in seeds.iter().enumerate() {
                let measured = colour_distance(bin.colour, *seed);
                if measured < distance {
                    distance = measured;
                    nearest = index;
                }
            }
            let weight = bin.count as f64;
            for (axis, value) in sums[nearest].iter_mut().zip(bin.colour.iter()) {
                *axis += weight * f64::from(*value);
            }
            weights[nearest] += weight;
        }
        let mut movement = 0f64;
        for (index, seed) in seeds.iter_mut().enumerate() {
            if weights[index] <= 0.0 {
                continue;
            }
            let moved = [
                (sums[index][0] / weights[index]) as f32,
                (sums[index][1] / weights[index]) as f32,
                (sums[index][2] / weights[index]) as f32,
            ];
            movement += f64::from(colour_distance(*seed, moved));
            *seed = moved;
        }
        if movement < 1e-6 {
            break;
        }
    }
    let lookup = build_lookup(&seeds);
    Palette {
        colours: seeds,
        lookup,
    }
}

/// The palette colour every point of the space falls on.
fn build_lookup(colours: &[Lab]) -> Vec<u16> {
    let mut lookup = Vec::with_capacity(LUT_L * LUT_A * LUT_B);
    for lightness in 0..LUT_L {
        let l = lightness as f32 / (LUT_L - 1) as f32;
        for green_red in 0..LUT_A {
            let a = -LUT_CHROMA + green_red as f32 * (2.0 * LUT_CHROMA) / (LUT_A - 1) as f32;
            for blue_yellow in 0..LUT_B {
                let b = -LUT_CHROMA + blue_yellow as f32 * (2.0 * LUT_CHROMA) / (LUT_B - 1) as f32;
                let mut nearest = 0usize;
                let mut distance = f32::MAX;
                for (index, colour) in colours.iter().enumerate() {
                    let measured = colour_distance(*colour, [l, a, b]);
                    if measured < distance {
                        distance = measured;
                        nearest = index;
                    }
                }
                lookup.push(nearest as u16);
            }
        }
    }
    lookup
}

/// The colours of a frame, counted for the palette.
pub fn sample_frame(rgb: &[f32], limit: usize) -> Vec<(Lab, u64)> {
    let pixels = rgb.len() / 3;
    if pixels == 0 {
        return Vec::new();
    }
    let stride = (pixels / limit.max(1)).max(1);
    let mut samples = Vec::with_capacity(pixels / stride + 1);
    let mut index = 0usize;
    while index < pixels {
        samples.push((
            srgb_to_lab([rgb[index * 3], rgb[index * 3 + 1], rgb[index * 3 + 2]]),
            1,
        ));
        index += stride;
    }
    samples
}

/// The palette a frame of eight bit pixels is painted from.
pub fn palette_for_bytes(rgba: &[u8], width: usize, height: usize, settings: &Settings) -> Palette {
    let count = width.saturating_mul(height);
    let mut rgb = Vec::with_capacity(count * 3);
    for index in 0..count {
        let offset = index * 4;
        if offset + 2 >= rgba.len() {
            break;
        }
        rgb.push(f32::from(rgba[offset]) / 255.0);
        rgb.push(f32::from(rgba[offset + 1]) / 255.0);
        rgb.push(f32::from(rgba[offset + 2]) / 255.0);
    }
    derive_palette(&sample_frame(&rgb, 200_000), settings.palette_detail)
}

/// The palette a set of frames of eight bit pixels is painted from.
///
/// The palette is taken from the frames together, so it holds still for the
/// whole clip and the washes do not change from one frame to the next.
pub fn palette_for_frames(
    frames: &[&[u8]],
    width: usize,
    height: usize,
    settings: &Settings,
) -> Palette {
    let count = width.saturating_mul(height);
    let per_frame = (200_000 / frames.len().max(1)).max(1);
    let mut samples = Vec::new();
    for frame in frames {
        let mut rgb = Vec::with_capacity(count * 3);
        for index in 0..count {
            let offset = index * 4;
            if offset + 2 >= frame.len() {
                break;
            }
            rgb.push(f32::from(frame[offset]) / 255.0);
            rgb.push(f32::from(frame[offset + 1]) / 255.0);
            rgb.push(f32::from(frame[offset + 2]) / 255.0);
        }
        samples.extend(sample_frame(&rgb, per_frame));
    }
    derive_palette(&samples, settings.palette_detail)
}

/// The palette a picture of sixteen bit samples is painted from.
pub fn palette_for_samples(
    samples: &[crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &Settings,
) -> Palette {
    let count = width.saturating_mul(height);
    let mut rgb = Vec::with_capacity(count * 3);
    for sample in samples.iter().take(count) {
        rgb.push(f32::from(sample.r) / 65535.0);
        rgb.push(f32::from(sample.g) / 65535.0);
        rgb.push(f32::from(sample.b) / 65535.0);
    }
    derive_palette(&sample_frame(&rgb, 200_000), settings.palette_detail)
}

// ---------------------------------------------------------------------------
// The sheet
// ---------------------------------------------------------------------------

/// The tooth of the sheet the paint sits on.
///
/// The tooth is a field of height the paper holds: the high points are the
/// raised fibres, the low points are the pits the pigment settles into. The
/// field is the same for every frame of a clip, so the sheet does not crawl
/// under a moving picture.
pub struct Paper {
    /// The width of the sheet, in pixels.
    pub width: usize,
    /// The height of the sheet, in pixels.
    pub height: usize,
    /// The height of the sheet at every pixel.
    tooth: Vec<u8>,
}

impl Paper {
    /// The height of the sheet at a pixel, from 0 to 1.
    fn at(&self, x: usize, y: usize) -> f32 {
        f32::from(self.tooth[y * self.width + x]) / 255.0
    }

    /// The mean height of the sheet.
    pub fn mean_tooth(&self) -> f64 {
        if self.tooth.is_empty() {
            return 0.0;
        }
        let total: u64 = self.tooth.iter().map(|value| u64::from(*value)).sum();
        total as f64 / self.tooth.len() as f64 / 255.0
    }
}

/// The hash a lattice point of the sheet is given.
fn sheet_hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut hash = (x as u32).wrapping_mul(0x27d4_eb2d)
        ^ (y as u32).wrapping_mul(0x1656_67b1)
        ^ seed.wrapping_mul(0x9e37_79b9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2c1b_3c6d);
    hash ^= hash >> 12;
    hash = hash.wrapping_mul(0x2974_5c29);
    hash ^= hash >> 15;
    (hash >> 8) as f32 / 16_777_215.0
}

/// The share of the way across a lattice cell, smoothed.
fn sheet_ramp(value: f32) -> f32 {
    value * value * (3.0 - 2.0 * value)
}

/// The height of the sheet at a point, from the lattice of one octave.
fn sheet_noise(x: f32, y: f32, period: f32, seed: u32) -> f32 {
    let gx = x / period;
    let gy = y / period;
    let x0 = gx.floor();
    let y0 = gy.floor();
    let fx = sheet_ramp(gx - x0);
    let fy = sheet_ramp(gy - y0);
    let ix = x0 as i32;
    let iy = y0 as i32;
    let top = sheet_hash(ix, iy, seed) * (1.0 - fx) + sheet_hash(ix + 1, iy, seed) * fx;
    let bottom =
        sheet_hash(ix, iy + 1, seed) * (1.0 - fx) + sheet_hash(ix + 1, iy + 1, seed) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The octaves the tooth of the sheet is built from: the period of the
/// lattice and the share of the height each octave carries.
const SHEET_OCTAVES: [(f32, f32, u32); 5] = [
    (128.0, 0.40, 0x1357_9bdf),
    (64.0, 0.26, 0x2468_ace0),
    (32.0, 0.16, 0x0f1e_2d3c),
    (16.0, 0.11, 0x4b5c_6d7e),
    (6.0, 0.07, 0x7e8f_a0b1),
];

impl Paper {
    /// Generate the sheet a picture is painted on.
    pub fn generate(width: usize, height: usize) -> R<Self> {
        let count = width
            .checked_mul(height)
            .ok_or("Paper dimensions overflow")?;
        let mut tooth = vec![0u8; count];
        let total: f32 = SHEET_OCTAVES.iter().map(|(_, share, _)| *share).sum();
        for y in 0..height {
            for x in 0..width {
                let mut height_share = 0f32;
                for (period, share, seed) in SHEET_OCTAVES {
                    height_share += share * sheet_noise(x as f32, y as f32, period, seed);
                }
                let normalised = (height_share / total).clamp(0.0, 1.0);
                tooth[y * width + x] = (normalised * 255.0).round() as u8;
            }
        }
        Ok(Paper {
            width,
            height,
            tooth,
        })
    }
}

// ---------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------

/// A picture the painter reads and writes, held as floating point colour.
///
/// The picture carries the colour and the alpha of every pixel, so the same
/// painting serves eight bit pictures and sixteen bit ones.
#[derive(Clone, Debug)]
pub struct Wash {
    /// The width of the picture, in pixels.
    pub width: usize,
    /// The height of the picture, in pixels.
    pub height: usize,
    /// The red, green, blue and alpha of every pixel.
    pub pixels: Vec<[f32; 4]>,
}

impl Wash {
    /// The number of pixels the picture carries.
    pub fn len(&self) -> usize {
        self.pixels.len()
    }

    /// Whether the picture carries no pixel at all.
    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }

    /// Read a picture of eight bit pixels.
    pub fn from_bytes(bytes: &[u8], width: usize, height: usize) -> R<Wash> {
        let count = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        if bytes.len() < count * 4 {
            return Err(format!(
                "The picture carries {} bytes where {} are needed",
                bytes.len(),
                count * 4
            ));
        }
        let mut pixels = Vec::with_capacity(count);
        for index in 0..count {
            let offset = index * 4;
            pixels.push([
                f32::from(bytes[offset]) / 255.0,
                f32::from(bytes[offset + 1]) / 255.0,
                f32::from(bytes[offset + 2]) / 255.0,
                f32::from(bytes[offset + 3]) / 255.0,
            ]);
        }
        Ok(Wash {
            width,
            height,
            pixels,
        })
    }

    /// Write a picture of eight bit pixels.
    pub fn to_bytes(&self, bytes: &mut [u8]) -> R<()> {
        let count = self.pixels.len();
        if bytes.len() < count * 4 {
            return Err(format!(
                "The picture buffer carries {} bytes where {} are needed",
                bytes.len(),
                count * 4
            ));
        }
        for (index, pixel) in self.pixels.iter().enumerate() {
            let offset = index * 4;
            for channel in 0..3 {
                bytes[offset + channel] =
                    (pixel[channel] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            bytes[offset + 3] = (pixel[3] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        Ok(())
    }

    /// Read a picture of sixteen bit pixels.
    pub fn from_samples(samples: &[crate::video_filters::Sample16], width: usize, height: usize) -> R<Wash> {
        let count = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        if samples.len() < count {
            return Err(format!(
                "The picture carries {} samples where {} are needed",
                samples.len(),
                count
            ));
        }
        let mut pixels = Vec::with_capacity(count);
        for sample in samples.iter().take(count) {
            pixels.push([
                f32::from(sample.r) / 65535.0,
                f32::from(sample.g) / 65535.0,
                f32::from(sample.b) / 65535.0,
                f32::from(sample.a) / 65535.0,
            ]);
        }
        Ok(Wash {
            width,
            height,
            pixels,
        })
    }

    /// Write a picture of sixteen bit pixels.
    pub fn to_samples(&self, samples: &mut [crate::video_filters::Sample16]) -> R<()> {
        let count = self.pixels.len();
        if samples.len() < count {
            return Err(format!(
                "The picture buffer carries {} samples where {} are needed",
                samples.len(),
                count
            ));
        }
        for (index, pixel) in self.pixels.iter().enumerate() {
            samples[index] = crate::video_filters::Sample16 {
                r: (pixel[0] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                g: (pixel[1] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                b: (pixel[2] * 65535.0).round().clamp(0.0, 65535.0) as u16,
                a: (pixel[3] * 65535.0).round().clamp(0.0, 65535.0) as u16,
            };
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The painting
// ---------------------------------------------------------------------------

/// What one painted frame measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// The pixels the painting covered.
    pub pixels: u64,
    /// The pixels that carried a pigment rim.
    pub edge_pixels: u64,
}

impl FrameStats {
    /// Fold the measurement of one band of a frame into the whole.
    fn merge(&mut self, other: &FrameStats) {
        self.pixels += other.pixels;
        self.edge_pixels += other.edge_pixels;
    }
}

/// The workspace the painting runs in.
///
/// The workspace holds the colour of every pixel after the pigment has
/// settled and the wash it has been thinned into, so the two can be read
/// again when the rim of a wash is drawn.
pub struct Painter {
    /// The control set the painting runs with.
    settings: Settings,
    /// The colours the washes are mixed from.
    palette: Palette,
    /// The sheet the paint sits on.
    paper: Paper,
    /// The colour of every pixel after the pigment has settled.
    settled: Vec<[f32; 3]>,
    /// The perceptual colour of every pixel after it has been thinned.
    washed: Vec<[f32; 3]>,
    /// The rows of every band the picture is painted in.
    plan: Vec<usize>,
    /// The workers the painting runs on.
    workers: usize,
    /// Keeps the working buffers counted against the active resource policy.
    _lease: DispatchLease,
}

impl Painter {
    /// Prepare the workspace for a picture of the given size.
    pub fn new(
        settings: Settings,
        palette: Palette,
        paper: Paper,
        width: usize,
        height: usize,
        policy: &BudgetPolicy,
    ) -> R<Self> {
        let count = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        let bytes = (count as u64).saturating_mul(2 * std::mem::size_of::<[f32; 3]>() as u64);
        let lease = reserve_dispatch(policy, bytes, None)
            .map_err(|err| format!("Watercolour working buffers ({bytes} bytes): {err}"))?;
        let mut settled = Vec::new();
        settled
            .try_reserve_exact(count)
            .map_err(|err| format!("Watercolour could not allocate the pigment buffer: {err}"))?;
        settled.resize(count, [0.0; 3]);
        let mut washed = Vec::new();
        washed
            .try_reserve_exact(count)
            .map_err(|err| format!("Watercolour could not allocate the wash buffer: {err}"))?;
        washed.resize(count, [0.0; 3]);
        let plan = band_plan(height, settings.workers, policy);
        let workers = plan.len().max(1);
        Ok(Painter {
            settings,
            palette,
            paper,
            settled,
            washed,
            plan,
            workers,
            _lease: lease,
        })
    }

    /// The palette the painting mixes its washes from.
    pub fn palette(&self) -> &Palette {
        &self.palette
    }

    /// The sheet the paint sits on.
    pub fn paper(&self) -> &Paper {
        &self.paper
    }

    /// The workers the painting runs on.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Paint one frame of a picture.
    ///
    /// The `smoothed` picture carries the colour of the frame after the
    /// frames around it were mixed in, and the `target` picture carries the
    /// frame that is painted: its colours are the colours the painting is
    /// blended back into, and the result is written over them.
    pub fn paint(&mut self, smoothed: &Wash, target: &mut Wash) -> R<FrameStats> {
        let width = target.width;
        let height = target.height;
        if width == 0 || height == 0 {
            return Ok(FrameStats::default());
        }
        self.settle(smoothed)?;
        self.thin()?;
        self.finish(target)
    }

    /// Let the pigment settle over the colour of the picture.
    ///
    /// The pigment spreads a little before it settles, so the colour of a
    /// pixel is the mean of the colour around it. Settling the pigment is
    /// what keeps the rim of a wash from breaking into speckle.
    fn settle(&mut self, smoothed: &Wash) -> R<()> {
        let width = smoothed.width;
        let height = smoothed.height;
        let settled = &mut self.settled;
        let plan = self.plan.clone();
        let mut rest: &mut [[f32; 3]] = settled.as_mut_slice();
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for rows in plan.iter() {
            let (data, tail) = rest.split_at_mut(rows * width);
            rest = tail;
            bands.push((top, *rows, data));
            top += rows;
        }
        let source = smoothed;
        run_bands(bands, move |top, rows, data| {
            for y in 0..rows {
                let row = top + y;
                for x in 0..width {
                    let mut sum = [0f32; 3];
                    let mut weight = 0f32;
                    for dy in -1i32..=1 {
                        let sy = (row as i32 + dy).clamp(0, height as i32 - 1) as usize;
                        for dx in -1i32..=1 {
                            let sx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                            let pixel = source.pixels[sy * width + sx];
                            sum[0] += pixel[0];
                            sum[1] += pixel[1];
                            sum[2] += pixel[2];
                            weight += 1.0;
                        }
                    }
                    data[y * width + x] = [sum[0] / weight, sum[1] / weight, sum[2] / weight];
                }
            }
        })
    }

    /// Thin the colour of the picture into the washes of the palette.
    fn thin(&mut self) -> R<()> {
        let width = self.paper.width;
        let settings = self.settings;
        let palette = &self.palette;
        let paper = &self.paper;
        let settled = &self.settled;
        let washed = &mut self.washed;
        let plan = self.plan.clone();
        let mut rest: &mut [[f32; 3]] = washed.as_mut_slice();
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for rows in plan.iter() {
            let (data, tail) = rest.split_at_mut(rows * width);
            rest = tail;
            bands.push((top, *rows, data));
            top += rows;
        }
        let strength = settings.wash_strength as f32;
        let texture = settings.paper_texture as f32;
        run_bands(bands, move |top, rows, data| {
            for y in 0..rows {
                for x in 0..width {
                    let index = (top + y) * width + x;
                    let colour = settled[index];
                    let lab = srgb_to_lab(colour);
                    // The rim of a wash wanders along the tooth of the sheet,
                    // so the boundary of a wash follows the paper instead of
                    // the pixels of the picture.
                    let tooth = paper.at(x, top + y);
                    let wander = (tooth - 0.5) * texture;
                    let wash = palette.colour_at([
                        lab[0] + wander * 0.10,
                        lab[1] + wander * 0.05,
                        lab[2] + wander * 0.05,
                    ]);
                    let mut mixed = lab;
                    for axis in 0..3 {
                        mixed[axis] += (wash[axis] - lab[axis]) * strength;
                    }
                    data[y * width + x] = mixed;
                }
            }
        })
    }

    /// Draw the rim of every wash, lay the sheet under the paint and blend
    /// the painting back into the picture.
    fn finish(&mut self, target: &mut Wash) -> R<FrameStats> {
        let width = target.width;
        let height = target.height;
        let settings = self.settings;
        let paper = &self.paper;
        let washed = &self.washed;
        let plan = self.plan.clone();
        let paper_colour = srgb_to_lab([
            f32::from(settings.paper_color[0]) / 255.0,
            f32::from(settings.paper_color[1]) / 255.0,
            f32::from(settings.paper_color[2]) / 255.0,
        ]);
        let mut rest: &mut [[f32; 4]] = target.pixels.as_mut_slice();
        let mut top = 0usize;
        let mut bands = Vec::with_capacity(plan.len());
        for rows in plan.iter() {
            let (data, tail) = rest.split_at_mut(rows * width);
            rest = tail;
            bands.push((top, *rows, data));
            top += rows;
        }
        let mut stats = FrameStats::default();
        let mut band_stats: Vec<FrameStats> = Vec::with_capacity(bands.len());
        let edge = settings.edge_intensity as f32;
        let texture = settings.paper_texture as f32;
        let share = settings.blend as f32;
        run_bands_collect(
            bands,
            move |top, rows, data| {
                let mut local = FrameStats::default();
                for y in 0..rows {
                    let row = top + y;
                    for x in 0..width {
                        let index = row * width + x;
                        let lab = washed[index];
                        // The rim of a wash is read from how fast the wash
                        // changes around the pixel.
                        let left = washed[row_index(width, height, x.wrapping_sub(1), row)][0];
                        let right = washed[row_index(width, height, x + 1, row)][0];
                        let above = washed[row_index(width, height, x, row.wrapping_sub(1))][0];
                        let below = washed[row_index(width, height, x, row + 1)][0];
                        let gradient = ((right - left).abs() + (below - above).abs()) * 0.25;
                        let rim = (gradient / 0.10).clamp(0.0, 1.0);
                        let mut painted = lab;
                        // The pigment gathers at the rim of a wash and darkens
                        // there, and it carries more colour with it. The
                        // gain is bounded so that the strongest rim darkens
                        // the wash without inverting it.
                        painted[0] = lab[0] * (1.0 - edge * 0.45 * rim).max(0.0);
                        let chroma = 1.0 + edge * 0.20 * rim;
                        painted[1] *= chroma;
                        painted[2] *= chroma;
                        // The sheet shows through the thin places, and the
                        // pigment settles into the pits of the tooth.
                        let density = (1.0 - painted[0]).clamp(0.0, 1.0);
                        let tooth = paper.at(x, row);
                        painted[0] *= 1.0 + texture * (tooth - 0.5) * 0.22;
                        painted[0] *= 1.0 - texture * (0.5 - tooth).max(0.0) * 0.38 * density;
                        let through = texture * (1.0 - density) * 0.40;
                        for axis in 0..3 {
                            painted[axis] += (paper_colour[axis] - painted[axis]) * through;
                        }
                        let washed_rgb = lab_to_srgb(painted);
                        let original = data[y * width + x];
                        let mut blended = [0f32; 4];
                        for axis in 0..3 {
                            blended[axis] =
                                washed_rgb[axis] * share + original[axis] * (1.0 - share);
                        }
                        blended[3] = original[3];
                        data[y * width + x] = blended;
                        local.pixels += 1;
                        if rim > 0.15 {
                            local.edge_pixels += 1;
                        }
                    }
                }
                local
            },
            &mut band_stats,
        )?;
        for local in &band_stats {
            stats.merge(local);
        }
        Ok(stats)
    }
}

/// The index of the pixel at a position, with the position held inside the
/// picture.
fn row_index(width: usize, height: usize, x: usize, y: usize) -> usize {
    let sy = y.min(height.saturating_sub(1));
    let sx = x.min(width.saturating_sub(1));
    sy * width + sx
}

/// Extract a readable message from a panicked worker payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "worker thread aborted unexpectedly".to_owned()
    }
}

/// The rows of every band a picture is painted in, distributed evenly across
/// every effective worker so the requested worker count is honoured.
fn band_plan(
    height: usize,
    workers: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> Vec<usize> {
    if height == 0 {
        return Vec::new();
    }
    let bands = effective_workers(height, workers, policy);
    let base = height / bands;
    let extra = height % bands;
    (0..bands)
        .map(|index| base + usize::from(index < extra))
        .collect()
}

/// How many workers a picture of `height` rows is painted on.
///
/// Zero selects the policy default. Each band needs at least one row.
pub fn effective_workers(
    height: usize,
    requested: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> usize {
    let workers = if requested == 0 {
        crate::memory_budget::auto_parallel_encodes(policy.mode, policy.runtime_limits().cpu_cores)
    } else {
        requested
    };
    workers.min(height.max(1)).max(1)
}

/// Run one pass over the bands of a picture on several workers.
///
/// Every band is read by a worker of its own, so a picture wide enough is
/// painted on several cores at the same time. Any worker panic is propagated
/// as a scoped error after joining all workers so a partly painted picture is
/// never returned as success.
fn run_bands<F>(bands: Vec<(usize, usize, &mut [[f32; 3]])>, band: F) -> R<()>
where
    F: Fn(usize, usize, &mut [[f32; 3]]) + Send + Sync,
{
    if bands.is_empty() {
        return Ok(());
    }
    if bands.len() == 1 {
        let (top, rows, data) = bands.into_iter().next().expect("the single band");
        band(top, rows, data);
        return Ok(());
    }
    let mut error: Option<String> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());
        for (index, (top, rows, data)) in bands.into_iter().enumerate() {
            let band = &band;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                band(top, rows, data);
            }) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    if error.is_none() {
                        error = Some(format!(
                            "Watercolour worker band {} could not start: {err}",
                            index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for handle in handles {
            if let Err(payload) = handle.join() {
                if error.is_none() {
                    error = Some(format!(
                        "Watercolour worker band panicked: {}",
                        panic_message(payload.as_ref())
                    ));
                }
            }
        }
    });
    match error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Run one pass over the bands of a picture on several workers and gather
/// what each band measured.
fn run_bands_collect<F>(
    bands: Vec<(usize, usize, &mut [[f32; 4]])>,
    band: F,
    measured: &mut Vec<FrameStats>,
) -> R<()>
where
    F: Fn(usize, usize, &mut [[f32; 4]]) -> FrameStats + Send + Sync,
{
    if bands.is_empty() {
        return Ok(());
    }
    if bands.len() == 1 {
        let (top, rows, data) = bands.into_iter().next().expect("the single band");
        measured.push(band(top, rows, data));
        return Ok(());
    }
    let mut error: Option<String> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());
        for (index, (top, rows, data)) in bands.into_iter().enumerate() {
            let band = &band;
            match std::thread::Builder::new().spawn_scoped(scope, move || {
                band(top, rows, data)
            }) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    if error.is_none() {
                        error = Some(format!(
                            "Watercolour worker band {} could not start: {err}",
                            index + 1
                        ));
                    }
                    break;
                }
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(stats) => measured.push(stats),
                Err(payload) => {
                    if error.is_none() {
                        error = Some(format!(
                            "Watercolour worker band panicked: {}",
                            panic_message(payload.as_ref())
                        ));
                    }
                }
            }
        }
    });
    match error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// The frames around a frame
// ---------------------------------------------------------------------------

/// The weights of the temporal window, from the centre outwards.
///
/// The centre of the window always carries the frame itself, so the window
/// never replaces a frame with the ones around it; it only mixes them in.
pub fn temporal_kernel(smooth: f64) -> [f64; TEMPORAL_RADIUS * 2 + 1] {
    let radius = TEMPORAL_RADIUS as f64;
    let mut weights = [0f64; TEMPORAL_RADIUS * 2 + 1];
    let mut total = 0f64;
    for (index, weight) in weights.iter_mut().enumerate() {
        let distance = (index as f64 - radius).abs();
        let value = smooth.powf(distance);
        *weight = value;
        total += value;
    }
    if total <= 0.0 {
        weights[TEMPORAL_RADIUS] = 1.0;
        return weights;
    }
    for weight in weights.iter_mut() {
        *weight /= total;
    }
    weights
}

/// Mix the frames around a frame into it, so the painting holds still.
///
/// The `window` holds the frames around the one being mixed, oldest first,
/// and `centre` is where the frame being mixed sits inside the window.
pub fn mix_frames(
    window: &[&[u8]],
    centre: usize,
    kernel: &[f64; TEMPORAL_RADIUS * 2 + 1],
    out: &mut [u8],
) -> R<()> {
    if window.is_empty() {
        return Err("The temporal window carries no frame".into());
    }
    if centre >= window.len() {
        return Err("The temporal window holds no frame at that place".into());
    }
    let count = window[centre].len();
    if out.len() < count {
        return Err("The temporal buffer is short".into());
    }
    let out = &mut out[..count];
    let radius = TEMPORAL_RADIUS as i64;
    let mut sums = vec![0f64; count / 4];
    for channel in 0..3 {
        for sum in sums.iter_mut() {
            *sum = 0.0;
        }
        for (index, weight) in kernel.iter().enumerate() {
            let offset = index as i64 - radius;
            let position =
                (centre as i64 + offset).clamp(0, window.len() as i64 - 1) as usize;
            let frame = window[position];
            if frame.len() < count {
                return Err("The frames of the temporal window differ in size".into());
            }
            for (pixel, value) in frame.chunks_exact(4).enumerate() {
                sums[pixel] += f64::from(value[channel]) * weight;
            }
        }
        for (pixel, value) in sums.iter().enumerate() {
            out[pixel * 4 + channel] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
    for (pixel, value) in out.chunks_exact_mut(4).enumerate() {
        value[3] = window[centre][pixel * 4 + 3];
    }
    Ok(())
}

/// Mix the frames around a frame of sixteen bit pixels into it.
pub fn mix_samples(
    window: &[&[crate::video_filters::Sample16]],
    centre: usize,
    kernel: &[f64; TEMPORAL_RADIUS * 2 + 1],
    out: &mut [crate::video_filters::Sample16],
) -> R<()> {
    if window.is_empty() {
        return Err("The temporal window carries no frame".into());
    }
    if centre >= window.len() {
        return Err("The temporal window holds no frame at that place".into());
    }
    let count = window[centre].len();
    if out.len() < count {
        return Err("The temporal buffer is short".into());
    }
    let out = &mut out[..count];
    let radius = TEMPORAL_RADIUS as i64;
    let mut sums = vec![0f64; count];
    for channel in 0..3 {
        for sum in sums.iter_mut() {
            *sum = 0.0;
        }
        for (index, weight) in kernel.iter().enumerate() {
            let offset = index as i64 - radius;
            let position =
                (centre as i64 + offset).clamp(0, window.len() as i64 - 1) as usize;
            let frame = window[position];
            if frame.len() < count {
                return Err("The frames of the temporal window differ in size".into());
            }
            for (pixel, value) in frame.iter().enumerate() {
                let channel_value = match channel {
                    0 => value.r,
                    1 => value.g,
                    _ => value.b,
                };
                sums[pixel] += f64::from(channel_value) * weight;
            }
        }
        for (pixel, value) in sums.iter().enumerate() {
            let scaled = value.round().clamp(0.0, 65535.0) as u16;
            match channel {
                0 => out[pixel].r = scaled,
                1 => out[pixel].g = scaled,
                _ => out[pixel].b = scaled,
            }
        }
    }
    for (pixel, value) in out.iter_mut().enumerate() {
        value.a = window[centre][pixel].a;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Painting a clip
// ---------------------------------------------------------------------------

/// Paint one frame of a clip of sixteen bit frames.
///
/// The frames around the painted frame are mixed into it before it is
/// painted, so the washes of a clip do not change from one frame to the next.
/// The painting is blended back into the frame it was made from, and the
/// painted frame is written over the frame that was handed in.
pub fn paint_clip_frame(
    painter: &mut Painter,
    kernel: &[f64; TEMPORAL_RADIUS * 2 + 1],
    centre: &mut [crate::video_filters::Sample16],
    before: &[&[crate::video_filters::Sample16]],
    after: &[&[crate::video_filters::Sample16]],
    width: usize,
    height: usize,
) -> R<FrameStats> {
    let mut target = Wash::from_samples(centre, width, height)?;
    let smoothed = {
        let mut window: Vec<&[crate::video_filters::Sample16]> =
            Vec::with_capacity(before.len() + 1 + after.len());
        for frame in before {
            window.push(frame);
        }
        window.push(centre);
        for frame in after {
            window.push(frame);
        }
        let centre_at = before.len();
        let mut mixed = vec![crate::video_filters::Sample16::default(); centre.len()];
        mix_samples(&window, centre_at, kernel, &mut mixed)?;
        Wash::from_samples(&mixed, width, height)?
    };
    let stats = painter.paint(&smoothed, &mut target)?;
    target.to_samples(centre)?;
    Ok(stats)
}

/// Paint one frame of a clip of eight bit frames.
///
/// The frames around the painted frame are mixed into it before it is
/// painted, so the washes of a clip do not change from one frame to the next.
/// The painting is blended back into the frame it was made from, and the
/// painted frame is written over the frame that was handed in.
pub fn paint_clip_frame_bytes(
    painter: &mut Painter,
    kernel: &[f64; TEMPORAL_RADIUS * 2 + 1],
    centre: &mut [u8],
    before: &[&[u8]],
    after: &[&[u8]],
    width: usize,
    height: usize,
) -> R<FrameStats> {
    let mut target = Wash::from_bytes(centre, width, height)?;
    let smoothed = {
        let mut window: Vec<&[u8]> = Vec::with_capacity(before.len() + 1 + after.len());
        for frame in before {
            window.push(frame);
        }
        window.push(centre);
        for frame in after {
            window.push(frame);
        }
        let centre_at = before.len();
        let mut mixed = vec![0u8; centre.len()];
        mix_frames(&window, centre_at, kernel, &mut mixed)?;
        Wash::from_bytes(&mixed, width, height)?
    };
    let stats = painter.paint(&smoothed, &mut target)?;
    let mut painted = vec![0u8; centre.len()];
    target.to_bytes(&mut painted)?;
    centre.copy_from_slice(&painted);
    Ok(stats)
}

/// Paint one picture of sixteen bit frames that stands alone.
///
/// A picture that is not part of a clip has no frames around it, so it is
/// painted from its own colour.
pub fn paint_still_frame(
    painter: &mut Painter,
    frame: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
) -> R<FrameStats> {
    let mut target = Wash::from_samples(frame, width, height)?;
    let smoothed = target.clone();
    let stats = painter.paint(&smoothed, &mut target)?;
    target.to_samples(frame)?;
    Ok(stats)
}

/// Paint one picture of eight bit pixels that stands alone.
///
/// A picture that is not part of a clip has no frames around it, so it is
/// painted from its own colour.
pub fn paint_still_frame_bytes(
    painter: &mut Painter,
    frame: &mut [u8],
    width: usize,
    height: usize,
) -> R<FrameStats> {
    let mut target = Wash::from_bytes(frame, width, height)?;
    let smoothed = target.clone();
    let stats = painter.paint(&smoothed, &mut target)?;
    let mut painted = vec![0u8; frame.len()];
    target.to_bytes(&mut painted)?;
    frame.copy_from_slice(&painted);
    Ok(stats)
}

// ---------------------------------------------------------------------------
// The receipt
// ---------------------------------------------------------------------------

/// What one painting run measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The pixels the painting covered.
    pub pixels: u64,
    /// The pixels that carried a pigment rim.
    pub edge_pixels: u64,
    /// The frames the painting covered.
    pub frames: u64,
    /// The colours the palette holds.
    pub palette_colours: usize,
    /// The mean height of the sheet.
    pub paper_mean: f64,
    /// The workers the painting ran on.
    pub workers: usize,
    /// How long the painting took, in milliseconds.
    pub elapsed_ms: u128,
}

impl Report {
    /// Fold the measurement of one frame into the whole.
    pub fn merge(&mut self, other: &Report) {
        self.pixels += other.pixels;
        self.edge_pixels += other.edge_pixels;
        self.frames += other.frames;
        self.palette_colours = self.palette_colours.max(other.palette_colours);
        self.paper_mean = self.paper_mean.max(other.paper_mean);
        self.workers = self.workers.max(other.workers);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
    }

    /// The measurement as the operation receipt carries it.
    pub fn to_json(&self, settings: &Settings) -> Value {
        let pixels = self.pixels.max(1) as f64;
        json!({
            "wash_strength": settings.wash_strength,
            "edge_intensity": settings.edge_intensity,
            "palette_detail": settings.palette_detail,
            "palette_colours": self.palette_colours,
            "paper_texture": settings.paper_texture,
            "paper_color": colour_text(settings.paper_color),
            "paper_mean": self.paper_mean,
            "blend": settings.blend,
            "temporal_smooth": settings.temporal_smooth,
            "pixels": self.pixels,
            "frames": self.frames,
            "edge_pixels": self.edge_pixels,
            "edge_coverage": self.edge_pixels as f64 / pixels,
            "workers": self.workers,
            "elapsed_ms": self.elapsed_ms,
        })
    }
}

// ---------------------------------------------------------------------------
// The preview
// ---------------------------------------------------------------------------

/// The picture a preview carries, as eight bit red, green, blue and alpha
/// bytes.
pub struct Preview {
    /// The width of the picture, in pixels.
    pub width: usize,
    /// The height of the picture, in pixels.
    pub height: usize,
    /// The pixels of the picture, red, green, blue and alpha each.
    pub rgba: Vec<u8>,
    /// Moves to the canvas along with the pixels.
    pub(crate) _lease: DispatchLease,
}

/// Paint the first frame of a source and return the picture the painting
/// carries, for the live preview of the operation panel.
pub fn preview(request: &Value) -> R<Preview> {
    let settings = Settings::from_json(request)?;
    let source = request
        .get("source")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The watercolour preview needs a source picture")?;
    let policy = crate::memory_budget::shared_system_policy();
    let decoded = crate::color_scopes::read_source(
        std::path::Path::new(source),
        crate::color_scopes::VideoSelection::Default,
        false,
    )?;
    let (width, height) = (decoded.frame.width, decoded.frame.height);
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let rgba_bytes = count
        .checked_mul(4)
        .ok_or("Watercolour preview byte count overflows")?;
    let plane_bytes = crate::color_scopes::frame_resident_bytes(&decoded.frame);
    let planes = reserve_dispatch(&policy, plane_bytes, None)
        .map_err(|err| format!("Watercolour preview source planes: {err}"))?;
    let frame = decoded.frame;
    let (red, green, blue) = frame.display_rgb();
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(rgba_bytes)
        .map_err(|err| format!("Watercolour could not allocate the preview buffer: {err}"))?;
    for index in 0..count {
        rgba.push(red[index]);
        rgba.push(green[index]);
        rgba.push(blue[index]);
        let alpha = frame
            .alpha
            .as_ref()
            .map_or(255.0, |plane| crate::color_scopes::unit(plane[index]) * 255.0);
        rgba.push(alpha.round().clamp(0.0, 255.0) as u8);
    }
    drop(frame);
    drop(planes);
    let started = Instant::now();
    let palette = palette_for_bytes(&rgba, width, height, &settings);
    let paper = Paper::generate(width, height)?;
    let mut painter = Painter::new(settings, palette, paper, width, height, &policy)?;
    let wash = Wash::from_bytes(&rgba, width, height)?;
    let mut target = wash.clone();
    painter.paint(&wash, &mut target)?;
    let mut painted = Vec::new();
    painted.try_reserve_exact(rgba_bytes)
        .map_err(|err| format!("Watercolour could not allocate the painted buffer: {err}"))?;
    painted.resize(rgba_bytes, 0);
    target.to_bytes(&mut painted)?;
    let lease = reserve_dispatch(&policy, rgba_bytes as u64, None)
        .map_err(|err| format!("Watercolour preview buffer: {err}"))?;
    let _ = started;
    Ok(Preview {
        width,
        height,
        rgba: painted,
        _lease: lease,
    })
}

/// Refuse a request that carries a field the engine does not read.
pub fn validate_request_object(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !REQUEST_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown watercolour_effect field '{key}'"));
        }
    }
    Ok(())
}

/// Validate persisted `watercolor_effect` saved defaults before writing to or
/// reading from `studio.json`. Every control is checked so turning the
/// painting back on never uncovers invalid saved defaults.
pub fn validate_defaults(input: &Value) -> R<()> {
    let fields = input
        .as_object()
        .ok_or("The watercolour defaults must be a JSON object")?;
    for field in ["source", "output"] {
        if fields.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    validate_request_object(fields)?;
    let settings = Settings::from_json(input)?;
    settings.validate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The resource policy the painting reads its worker bound from.
    fn policy() -> crate::memory_budget::BudgetPolicy {
        crate::memory_budget::shared_system_policy()
    }

    #[test]
    fn the_colour_round_trip_holds() {
        for colour in [
            [0.0f32, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.25, 0.75],
            [0.9, 0.1, 0.4],
        ] {
            let back = lab_to_srgb(srgb_to_lab(colour));
            for (channel, value) in colour.iter().zip(back.iter()) {
                assert!(
                    (channel - value).abs() < 0.002,
                    "colour {colour:?} came back as {back:?}"
                );
            }
        }
    }

    #[test]
    fn the_palette_holds_the_colours_of_the_picture() {
        let samples = vec![
            (srgb_to_lab([0.8, 0.1, 0.1]), 100u64),
            (srgb_to_lab([0.1, 0.2, 0.9]), 90),
            (srgb_to_lab([0.1, 0.8, 0.2]), 80),
        ];
        let palette = derive_palette(&samples, 3);
        assert_eq!(palette.len(), 3);
        for (colour, _) in &samples {
            let wash = palette.colour_at(*colour);
            let measured = colour_distance(*colour, wash);
            assert!(measured < 0.05, "the palette missed the colour {colour:?}");
        }
    }

    #[test]
    fn the_palette_detail_is_honoured() {
        let mut samples = Vec::new();
        for step in 0..64u32 {
            let share = step as f32 / 63.0;
            samples.push((srgb_to_lab([share, 1.0 - share, share * 0.5]), 1));
        }
        for detail in [2u32, 8, 16] {
            let palette = derive_palette(&samples, detail);
            assert!(
                palette.len() <= detail as usize,
                "the palette holds {} colours for a detail of {detail}",
                palette.len()
            );
            assert!(!palette.is_empty());
        }
    }

    #[test]
    fn a_wash_flattens_the_picture_into_the_palette() {
        let settings = Settings::from_json(&json!({"wash_strength": 1.0, "paper_texture": 0.0}))
            .expect("settings");
        let mut picture = Vec::new();
        for index in 0..64usize {
            let level = (index % 8) as u8 * 32;
            picture.extend_from_slice(&[level, 255 - level, 128, 255]);
        }
        let palette = palette_for_bytes(&picture, 8, 8, &settings);
        let paper = Paper::generate(8, 8).expect("paper");
        let mut painter =
            Painter::new(settings, palette, paper, 8, 8, &policy()).expect("painter");
        let wash = Wash::from_bytes(&picture, 8, 8).expect("wash");
        let mut target = wash.clone();
        let stats = painter.paint(&wash, &mut target).expect("paint");
        assert_eq!(stats.pixels, 64);
        let mut painted = vec![0u8; picture.len()];
        target.to_bytes(&mut painted).expect("bytes");
        let colours: std::collections::BTreeSet<[u8; 3]> = painted
            .chunks_exact(4)
            .map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        assert!(
            colours.len() <= settings.palette_detail as usize,
            "the painting holds {} colours for a palette of {}",
            colours.len(),
            settings.palette_detail
        );
    }

    #[test]
    fn the_temporal_window_keeps_the_centre_frame() {
        let kernel = temporal_kernel(0.5);
        assert!((kernel.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(kernel[TEMPORAL_RADIUS] > 0.0);
        let still = temporal_kernel(0.0);
        assert_eq!(still[TEMPORAL_RADIUS], 1.0);
        assert_eq!(still[0], 0.0);
    }

    #[test]
    fn the_frames_around_a_frame_are_mixed_into_it() {
        let kernel = temporal_kernel(1.0);
        let first = vec![0u8, 0, 0, 255, 100, 100, 100, 255];
        let middle = vec![200u8, 200, 200, 255, 220, 220, 220, 255];
        let last = vec![0u8, 0, 0, 255, 40, 40, 40, 255];
        let window: Vec<&[u8]> = vec![&first, &middle, &last];
        let mut out = vec![0u8; 8];
        mix_frames(&window, 1, &kernel, &mut out).expect("mix");
        // The window holds three frames for a kernel of five taps, so the
        // frames at its ends stand in for the taps that fall outside it.
        assert_eq!(out[0], 40);
        assert_eq!(out[4], 100);
        // A peaked kernel keeps the lead of the centre frame, so a frame of
        // the clip is never replaced by the frames around it.
        let peaked = temporal_kernel(0.35);
        let mut out = vec![0u8; 8];
        mix_frames(&window, 1, &peaked, &mut out).expect("mix");
        assert_eq!(out[0], 103);
        assert_eq!(out[4], 147);
        // A frame that does not change is left where it is, so the painting
        // of a still picture does not drift between its frames.
        let still = vec![120u8, 130, 140, 200, 150, 160, 170, 210];
        let window: Vec<&[u8]> = vec![&still, &still, &still];
        let mut out = vec![0u8; 8];
        mix_frames(&window, 1, &peaked, &mut out).expect("mix");
        assert_eq!(out, still);
    }

    #[test]
    fn the_paper_is_the_same_for_every_frame() {
        let first = Paper::generate(32, 32).expect("paper");
        let second = Paper::generate(32, 32).expect("paper");
        assert_eq!(first.tooth, second.tooth);
        assert!(first.mean_tooth() > 0.2 && first.mean_tooth() < 0.8);
    }

    #[test]
    fn the_request_refuses_a_control_it_cannot_work_with() {
        for request in [
            json!({"wash_strength": 1.5}),
            json!({"edge_intensity": -1.0}),
            json!({"palette_detail": 1}),
            json!({"paper_texture": 2.0}),
            json!({"blend": -0.5}),
            json!({"temporal_smooth": 3.0}),
            json!({"paper_color": "nothex"}),
        ] {
            assert!(
                Settings::from_json(&request).is_err(),
                "the request {request} was accepted"
            );
        }
    }

    #[test]
    fn the_request_refuses_a_field_it_does_not_read() {
        let mut fields = serde_json::Map::new();
        fields.insert("unknown".into(), json!(1));
        assert!(validate_request_object(&fields).is_err());
        let mut fields = serde_json::Map::new();
        fields.insert("wash_strength".into(), json!(0.5));
        assert!(validate_request_object(&fields).is_ok());
    }

    #[test]
    fn the_saved_defaults_refuse_a_path() {
        assert!(validate_defaults(&json!({"source": "in.ppm"})).is_err());
        assert!(validate_defaults(&json!({"wash_strength": 0.5})).is_ok());
    }
}
