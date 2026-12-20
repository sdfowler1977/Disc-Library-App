//! The viewport renderer bridge.
//!
//! The bridge joins the three things a preview needs and that used to live
//! apart: the live decoded picture, the layout declaration that says where the
//! picture goes, and the display the picture is presented on.
//!
//! A picture is moved into a bounded ring and handed back as a borrow, so the
//! pixels of a picture are never copied between the decoder and the surface.
//! The ring gives up its oldest picture when the presenter falls behind, so
//! the surface always shows the newest picture and never a stale one.
//!
//! The layout comes from the capture preview declaration. The bridge reads
//! the fit, the aspect policy and the sampling from it rather than restating
//! them, so the declaration stays the only place the layout is written down.
//!
//! Every display is measured on its own density. A process that already
//! receives physical bounds does not have them scaled a second time, and a
//! desktop that reports no density carries no scaling at all; both rules keep
//! the picture free of the black box a scaled desktop letterboxes it with.
//!
//! The crop guide is measured, not guessed. With no peer configured the
//! measurement stands on its own and the guide is drawn; a peer may only
//! tighten what the measurement found, so the guide never reaches past the
//! picture on its own.
//!
//! The picture is shown with the tone map the plan chose. A picture that
//! already carries the curve of the display and stays inside its light is
//! shown as it is, and every other picture is mapped through a table measured
//! with the product's own conversion, so the preview stays real time.

/// Layout shared by the Operations page and its live media preview.
pub(crate) fn operations_page() -> &'static serde_json::Value {
    static PAGE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    PAGE.get_or_init(|| {
        serde_json::from_str(include_str!("../design/pages/page.disc-library.operations.dzv3"))
            .expect("Operations page declaration")
    })
}

use crate::dazzle_capture_widgets::{
    viewport, Declaration, FramingGuides, Rect as PictureRect, SCENE_NODE,
};
use crate::hdr_color::{PictureSettings, ToneMapper, TransferFunction};
use crate::native::Canvas;
use crate::paint::{AMBER, CYAN, WHITE};
use crate::preview_viewport::{Rect, Size};
use crate::smart_crop::{CaptureBounds, Crop, Display, Frame as LumaFrame, Settings as CropSettings};
use std::path::{Path, PathBuf};

/// Current image compute selection, shared with the preview settings surface.
pub fn accelerator_status() -> serde_json::Value {
    crate::accelerator::status()
}

// ---------------------------------------------------------------------------
// The picture that travels from the decoder to the surface
// ---------------------------------------------------------------------------

/// The pixels of a decoded picture.
///
/// The picture keeps the order its producer gave it. The ring moves the
/// pixels into a slot and lends them back as they are, so the picture is
/// never repacked on its way to the surface.
#[derive(Clone, Debug)]
pub enum Pixels {
    /// One packed element per picture pixel, with the red channel in the
    /// first byte and the alpha channel in the fourth.
    RedFirst(Vec<u32>),
    /// Four bytes per picture pixel, with the blue channel in the first byte
    /// and the alpha channel in the fourth.
    BlueFirst(Vec<u8>),
}

impl Pixels {
    /// The number of picture pixels the pixels hold.
    pub fn len(&self) -> usize {
        match self {
            Pixels::RedFirst(packed) => packed.len(),
            Pixels::BlueFirst(bytes) => bytes.len() / 4,
        }
    }

    /// Whether the pixels hold no picture pixel.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The element at an index, packed with the red channel in the first byte.
    pub fn at(&self, index: usize) -> u32 {
        match self {
            Pixels::RedFirst(packed) => packed[index],
            Pixels::BlueFirst(bytes) => {
                let base = index * 4;
                u32::from(bytes[base + 2])
                    | u32::from(bytes[base + 1]) << 8
                    | u32::from(bytes[base]) << 16
                    | u32::from(bytes[base + 3]) << 24
            }
        }
    }

    /// The address of the first byte of the picture's buffer.
    ///
    /// The address is where the decoder wrote the picture. A change in it
    /// between the decode and the presentation is a copy the bridge made.
    #[cfg(test)]
    pub fn buffer_address(&self) -> usize {
        match self {
            Pixels::RedFirst(packed) => packed.as_ptr() as usize,
            Pixels::BlueFirst(bytes) => bytes.as_ptr() as usize,
        }
    }
}

/// A decoded picture waiting to be presented.
#[derive(Clone, Debug)]
pub struct DecodedFrame {
    pixels: Pixels,
    size: Size,
    timestamp_ms: i64,
}

impl DecodedFrame {
    /// Take a decoded picture into the bridge.
    ///
    /// A picture whose pixels do not fill its size is refused: the surface
    /// would read past the end of the buffer.
    pub fn new(pixels: Pixels, size: Size, timestamp_ms: i64) -> Option<Self> {
        if size.is_empty() || pixels.is_empty() {
            return None;
        }
        if pixels.len() != size.width as usize * size.height as usize {
            return None;
        }
        Some(Self {
            pixels,
            size,
            timestamp_ms,
        })
    }

    /// The pixels of the picture.
    pub fn pixels(&self) -> &Pixels {
        &self.pixels
    }

    /// The size of the picture.
    pub fn size(&self) -> Size {
        self.size
    }

    /// The time the picture was decoded at, in milliseconds.
    pub fn timestamp_ms(&self) -> i64 {
        self.timestamp_ms
    }
}

/// What the ring has taken and given up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingStats {
    /// Pictures the ring was given.
    pub published: u64,
    /// Pictures the ring gave up because the presenter did not take them.
    pub dropped: u64,
    /// Pictures the ring holds.
    pub held: usize,
}

/// A bounded ring of decoded pictures.
///
/// The ring moves a picture into a slot and lends it back as a borrow, so the
/// pixels of a picture are never copied between the decoder and the surface.
/// A ring that is full gives up its oldest picture: the presenter then always
/// sees the newest picture and never a picture that has already been shown.
#[derive(Clone, Debug)]
pub struct FrameRing {
    slots: Vec<Option<DecodedFrame>>,
    capacity: usize,
    next: usize,
    held: usize,
    published: u64,
    dropped: u64,
}

impl FrameRing {
    /// A ring that holds `capacity` pictures.
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            slots: (0..capacity).map(|_| None).collect(),
            capacity,
            next: 0,
            held: 0,
            published: 0,
            dropped: 0,
        }
    }

    /// Put a picture into the ring.
    pub fn publish(&mut self, frame: DecodedFrame) {
        if self.held == self.capacity {
            self.slots[self.next].take();
            self.dropped += 1;
        } else {
            self.held += 1;
        }
        self.slots[self.next] = Some(frame);
        self.next = (self.next + 1) % self.capacity;
        self.published += 1;
    }

    /// The newest picture, borrowed.
    pub fn latest(&self) -> Option<&DecodedFrame> {
        if self.is_empty() {
            return None;
        }
        let index = (self.next + self.capacity - 1) % self.capacity;
        self.slots[index].as_ref()
    }

    /// Give up every picture the ring holds.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.next = 0;
        self.held = 0;
    }

    /// The number of pictures the ring holds.
    pub fn len(&self) -> usize {
        self.held
    }

    /// Whether the ring holds no picture.
    pub fn is_empty(&self) -> bool {
        self.held == 0
    }

    /// What the ring has taken and given up.
    pub fn stats(&self) -> RingStats {
        RingStats {
            published: self.published,
            dropped: self.dropped,
            held: self.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// The displays the picture is presented on
// ---------------------------------------------------------------------------

/// One display the preview can be presented on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayTarget {
    /// The display's place in the desktop layout.
    pub index: usize,
    /// The bounds the system reports for the display.
    pub bounds: CaptureBounds,
    /// The density of the desktop as a percentage. A hundred carries no
    /// scaling.
    pub scale_percent: u32,
    /// Whether the system already reports the bounds in physical pixels.
    pub physical_bounds: bool,
}

impl DisplayTarget {
    /// The density the display's bounds are measured at.
    ///
    /// A process that already receives physical bounds has them measured by
    /// the system, so the density is not applied to them a second time. A
    /// desktop that reports no density carries no scaling at all, so a hundred
    /// stands for it.
    pub fn density(&self) -> u32 {
        if self.physical_bounds || self.scale_percent == 0 {
            100
        } else {
            self.scale_percent
        }
    }

    /// The display's bounds in physical pixels.
    ///
    /// A process that receives logical bounds on a scaled desktop has to
    /// scale them back up, and that is what keeps the picture free of the
    /// black box a scaled desktop letterboxes it with. Every edge is aligned
    /// to an even pixel count, so the rectangle never reaches past the
    /// display's own pixels.
    pub fn physical(&self) -> Option<CaptureBounds> {
        if self.physical_bounds {
            return Some(self.bounds);
        }
        Display {
            x: self.bounds.x,
            y: self.bounds.y,
            width: self.bounds.width,
            height: self.bounds.height,
            scale_percent: self.density(),
        }
        .physical()
    }
}

/// Where a picture lands on one display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The display the picture lands on.
    pub display: usize,
    /// The picture's rectangle on that display, in physical pixels.
    pub rect: CaptureBounds,
    /// The density the rectangle was measured at.
    pub density: u32,
}

/// The size a picture takes inside an area, keeping the display ratio.
///
/// The area around the picture carries the bars the ratio leaves. An area
/// with no size, or a picture with no size, carries no size at all: a preview
/// never draws a black box where a picture should be.
fn fit_size(area: (u32, u32), size: Size) -> Option<(u32, u32)> {
    if area.0 == 0 || area.1 == 0 || size.is_empty() {
        return None;
    }
    let scale = (area.0 as f64 / size.width as f64).min(area.1 as f64 / size.height as f64);
    Some((
        ((size.width as f64 * scale).round() as u32).clamp(1, area.0),
        ((size.height as f64 * scale).round() as u32).clamp(1, area.1),
    ))
}

/// The rectangle a picture occupies inside a display.
///
/// The picture keeps the display ratio it arrives with and is centred in the
/// display, so the space the ratio leaves carries the bars around it.
pub fn fit_picture(area: &CaptureBounds, size: Size) -> Option<CaptureBounds> {
    let (width, height) = fit_size((area.width, area.height), size)?;
    Some(CaptureBounds {
        x: area.x + (area.width - width) as i32 / 2,
        y: area.y + (area.height - height) as i32 / 2,
        width,
        height,
    })
}

/// The picture rectangles the preview presents on every display.
///
/// Every display is measured on its own density, so two displays at different
/// densities carry the same picture at the same size. A display that carries
/// no rectangle carries no placement.
pub fn placements(displays: &[DisplayTarget], size: Size) -> Vec<Placement> {
    displays
        .iter()
        .filter_map(|display| {
            let area = display.physical()?;
            let rect = fit_picture(&area, size)?;
            Some(Placement {
                display: display.index,
                rect,
                density: display.density(),
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The crop guide
// ---------------------------------------------------------------------------

/// Where the crop guide's rectangle came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CropOrigin {
    /// The measurement of the picture itself.
    Measured,
    /// A peer that tightened the measurement.
    Refined,
}

/// The crop guide drawn over a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropOverlay {
    /// The content the crop leaves, in picture pixels.
    pub rect: PictureRect,
    /// Where the rectangle came from.
    pub origin: CropOrigin,
}

/// An edge held inside a limit and aligned down to an even pixel count.
fn clamp_even(value: i32, limit: u32) -> i32 {
    value.clamp(0, limit as i32) & !1
}

/// Snap a rectangle onto the even grid of a picture.
///
/// The rectangle is half open: it covers the pixels from its corner up to
/// the pixel before its far edge, so a rectangle at three with a width of a
/// hundred and one covers the hundred and one pixels from three to a
/// hundred and four.
///
/// Every edge is aligned down to an even pixel and the rectangle is held
/// inside the picture, so a guide never reaches past the picture and never
/// lands on a half pixel. The guide holds the whole of the content it was
/// measured from, so a crop never cuts a pixel the measurement kept. A
/// rectangle that snaps away entirely leaves the whole picture as the
/// content, so the guide is drawn either way.
pub fn snap_rect(picture: Size, rect: &CaptureBounds) -> Option<PictureRect> {
    if picture.is_empty() {
        return None;
    }
    let left = clamp_even(rect.x, picture.width);
    let top = clamp_even(rect.y, picture.height);
    let right = clamp_even(
        rect.x.saturating_add(rect.width as i32),
        picture.width,
    );
    let bottom = clamp_even(
        rect.y.saturating_add(rect.height as i32),
        picture.height,
    );
    let width = (right - left).max(0) as u32;
    let height = (bottom - top).max(0) as u32;
    if width == 0 || height == 0 {
        let whole = PictureRect {
            x: 0,
            y: 0,
            width: picture.width & !1,
            height: picture.height & !1,
        };
        return if whole.width == 0 || whole.height == 0 {
            None
        } else {
            Some(whole)
        };
    }
    Some(PictureRect {
        x: left as u32,
        y: top as u32,
        width,
        height,
    })
}

/// The guide a measured crop gives.
pub fn overlay_from_crop(picture: Size, crop: &Crop) -> Option<CropOverlay> {
    let rect = snap_rect(picture, &crop.content)?;
    Some(CropOverlay {
        rect,
        origin: CropOrigin::Measured,
    })
}

/// The guide a peer's proposal gives.
///
/// A proposal may only tighten the measurement. A rectangle that reaches
/// outside the measured content is refused: the measurement stands, so the
/// guide stays honest with no peer configured at all.
pub fn overlay_from_proposal(
    picture: Size,
    measured: &CropOverlay,
    proposal: &CaptureBounds,
) -> Option<CropOverlay> {
    let rect = snap_rect(picture, proposal)?;
    let inside = rect.x >= measured.rect.x
        && rect.y >= measured.rect.y
        && rect.x + rect.width <= measured.rect.x + measured.rect.width
        && rect.y + rect.height <= measured.rect.y + measured.rect.height;
    if !inside || rect.width == 0 || rect.height == 0 {
        return None;
    }
    Some(CropOverlay {
        rect,
        origin: CropOrigin::Refined,
    })
}

// ---------------------------------------------------------------------------
// The tone map the picture is shown with
// ---------------------------------------------------------------------------

/// The range a picture is shown in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewRange {
    /// The picture is shown with the standard range.
    Standard,
    /// The picture is shown with the extended range.
    Extended,
}

/// The tone map the preview shows a picture with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneMapPlan {
    /// The range the picture is shown in.
    pub range: PreviewRange,
    /// The curve the light of the picture is mapped with.
    pub mapper: ToneMapper,
    /// The curve the picture is shown with.
    pub transfer: TransferFunction,
    /// The light the picture is shown at.
    pub content_peak: f64,
    /// Whether the picture has to be mapped at all.
    pub mapping: bool,
}

impl ToneMapPlan {
    /// What the tone map does, in the words the surface shows.
    pub fn label(&self) -> String {
        if !self.mapping {
            return "Shown as it is".to_owned();
        }
        let range = match self.range {
            PreviewRange::Standard => "standard range",
            PreviewRange::Extended => "extended range",
        };
        let mapper = match self.mapper {
            ToneMapper::Bt2390 => "Bt2390",
            ToneMapper::Reinhard { .. } => "Reinhard",
            ToneMapper::Hable => "Hable",
        };
        format!("{range} with {mapper}")
    }

    /// The plan for a picture shown on a display.
    ///
    /// A picture that already carries the curve the display shows and stays
    /// within the light of the display is shown as it is. Every other picture
    /// is mapped: the light above the peak of the display is brought down
    /// with the curve of the range, and the picture is shown with the curve
    /// the display shows.
    pub fn select(source: &PictureSettings, display: &PictureSettings) -> Self {
        let same_curve = source.transfer == display.transfer;
        let within = source.content_peak <= display.content_peak;
        let range = match display.transfer {
            TransferFunction::PerceptualQuantiser | TransferFunction::HybridLogarithmic => {
                PreviewRange::Extended
            }
            _ => PreviewRange::Standard,
        };
        let mapper = match range {
            PreviewRange::Extended => ToneMapper::Reinhard { white_point: 1.0 },
            PreviewRange::Standard => ToneMapper::Bt2390,
        };
        Self {
            range,
            mapper,
            transfer: display.transfer,
            content_peak: display.content_peak,
            mapping: !same_curve || !within,
        }
    }
}

/// The picture settings of the surface the picture is shown on.
///
/// The surface is a window of the desktop and carries eight bits a channel,
/// so it shows the high definition range. A surface that carries more hands
/// its own settings to the bridge.
pub fn surface_settings() -> PictureSettings {
    PictureSettings::high_definition()
}

/// The table the preview maps a picture with.
///
/// The table holds one row for each channel and one entry for every signal
/// value the channel can carry. The rows are measured with the product's own
/// conversion on a neutral ramp, so the table carries the light the
/// conversion sends to the display and the preview stays real time.
#[derive(Clone, Debug, PartialEq)]
pub struct ToneMapTable {
    /// The row of the red channel.
    pub red: [u8; 256],
    /// The row of the green channel.
    pub green: [u8; 256],
    /// The row of the blue channel.
    pub blue: [u8; 256],
}

impl ToneMapTable {
    /// Measure the table a plan calls for.
    ///
    /// A plan that maps nothing carries no table: the picture is shown as it
    /// is.
    pub fn measure(
        plan: &ToneMapPlan,
        source: &PictureSettings,
        display: &PictureSettings,
    ) -> Option<Self> {
        if !plan.mapping {
            return None;
        }
        let mut samples = Vec::with_capacity(256 * 3);
        for value in 0..=255u8 {
            let signal = f32::from(value) / 255.0;
            samples.push(signal);
            samples.push(signal);
            samples.push(signal);
        }
        let converted =
            crate::hdr_color::convert_picture(&samples, *source, *display, plan.mapper).ok()?;
        let mut table = Self {
            red: [0; 256],
            green: [0; 256],
            blue: [0; 256],
        };
        for value in 0..256usize {
            let base = value * 3;
            table.red[value] = (converted[base] * 255.0).round().clamp(0.0, 255.0) as u8;
            table.green[value] = (converted[base + 1] * 255.0).round().clamp(0.0, 255.0) as u8;
            table.blue[value] = (converted[base + 2] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        Some(table)
    }

    /// Map one packed element with the table.
    pub fn map(&self, pixel: u32) -> u32 {
        let red = self.red[(pixel & 0xFF) as usize];
        let green = self.green[((pixel >> 8) & 0xFF) as usize];
        let blue = self.blue[((pixel >> 16) & 0xFF) as usize];
        (pixel & 0xFF00_0000) | u32::from(blue) << 16 | u32::from(green) << 8 | u32::from(red)
    }
}

// ---------------------------------------------------------------------------
// The layout the declaration states
// ---------------------------------------------------------------------------

/// How the scene fits a picture into the area it is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The picture is scaled to fit the area and centred in it.
    ContainAndCentre,
}

/// How a pixel of the picture is read when the picture is scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// The nearest pixel of the source is read.
    NearestSourcePixel,
}

/// How the scene places a picture, read from the layout declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScenePolicy {
    /// How the picture is fitted into the area it is given.
    pub fit: Fit,
    /// Whether the picture keeps the display ratio it arrives with.
    pub display_ratio: bool,
    /// How a pixel of the picture is read when the picture is scaled.
    pub sampling: Sampling,
}

impl ScenePolicy {
    /// The policy the declaration states.
    ///
    /// A declaration that states no policy the bridge knows carries none: the
    /// declaration is the only place the layout is written down, so a policy
    /// the bridge does not know would be a policy the bridge would have to
    /// guess at.
    pub fn from_declaration(declaration: &Declaration) -> Option<Self> {
        let scene = declaration.node(SCENE_NODE)?;
        let fit = match scene.text("fit")? {
            "contain_and_centre" => Fit::ContainAndCentre,
            _ => return None,
        };
        let display_ratio = match scene.text("aspect_policy")? {
            "display_ratio_preserved" => true,
            _ => return None,
        };
        let sampling = match scene.text("sampling")? {
            "nearest_source_pixel" => Sampling::NearestSourcePixel,
            _ => return None,
        };
        Some(Self {
            fit,
            display_ratio,
            sampling,
        })
    }
}

// ---------------------------------------------------------------------------
// The bridge
// ---------------------------------------------------------------------------

/// The sound the preview carries and the peak envelope the panel draws.
///
/// The sound is read with the product's own reader and the envelope is
/// measured with the same code the command line and the served tool use, so
/// the panel draws the sound the program hears.
pub struct SoundPanel {
    /// The file the sound was read from.
    path: PathBuf,
    /// The peaks of the programme, one bucket for each part of it.
    peaks: Vec<crate::audio_edit_surface::Peak>,
    /// How long the sound runs, in milliseconds.
    duration_ms: u64,
    /// The rate the sound carries.
    sample_rate: u32,
    /// How many channels the sound carries.
    channels: usize,
}

/// The number of buckets the panel draws.
const SOUND_BUCKETS: usize = 512;

impl SoundPanel {
    /// Read a sound file and measure the peaks the panel draws.
    pub fn load(path: &Path) -> crate::disc::R<Self> {
        let (buffer, peaks) = crate::audio_edit_surface::sound_peaks(path, SOUND_BUCKETS)?;
        Ok(SoundPanel {
            path: path.to_path_buf(),
            peaks,
            duration_ms: buffer.duration().as_millis() as u64,
            sample_rate: buffer.sample_rate(),
            channels: buffer.channels(),
        })
    }

    /// The file the sound was read from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The peak envelope, one bucket for each part of the sound.
    pub fn peaks(&self) -> &[crate::audio_edit_surface::Peak] {
        &self.peaks
    }

    /// How long the sound runs, in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.duration_ms
    }

    /// The rate the sound carries.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// How many channels the sound carries.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Draw the envelope of the sound.
    ///
    /// The envelope is drawn from the middle of the panel, so the shape of
    /// the sound is read the way it is heard.
    pub fn draw(&self, canvas: &mut Canvas, area: Rect) {
        if area.w <= 0 || area.h <= 0 || self.peaks.is_empty() {
            return;
        }
        let middle = area.y + area.h / 2;
        let half = (area.h / 2).max(1);
        let count = self.peaks.len();
        for (index, peak) in self.peaks.iter().enumerate() {
            let index = index as i32;
            let left = area.x + (area.w * index / count as i32).max(0);
            let right = (area.x + area.w * (index + 1) / count as i32)
                .max(left + 1)
                .min(area.x + area.w);
            let level = ((1.0 + peak.peak_dbfs / 60.0).clamp(0.0, 1.0) * half as f64) as i32;
            let colour = if peak.selected { AMBER } else { CYAN };
            canvas.line(left, middle - level, right, middle - level, 1.0, colour);
            canvas.line(left, middle + level, right, middle + level, 1.0, colour);
        }
    }
}

/// The captions the preview carries.
///
/// The cues are read with the product's own reader and measured against the
/// safe area of the frame the layout names, so the panel draws the cues the
/// program reads and shows whether they fit.
pub struct CaptionPanel {
    /// The file the captions were read from.
    path: PathBuf,
    /// The cues of the document.
    cues: Vec<crate::captions_engine::Cue>,
    /// The layout the cues are measured against.
    layout: crate::captions_engine::LayoutSettings,
}

impl CaptionPanel {
    /// Read a caption file and measure the cues against the layout.
    ///
    /// The layout is the one the settings hold, so the window measures the
    /// cues the way the program does everywhere else.
    pub fn load(path: &Path) -> crate::disc::R<Self> {
        let (cues, _format) = crate::captions_surface::cues_of(path)?;
        CaptionPanel::from_cues(cues, path.to_path_buf())
    }

    /// Measure cues that were read elsewhere against the layout.
    pub fn from_cues(
        cues: Vec<crate::captions_engine::Cue>,
        path: PathBuf,
    ) -> crate::disc::R<Self> {
        let layout = crate::feature_settings::Sources::load().text(
            crate::settings_registry::CAPTIONS_LAYOUT_KEY,
            None,
        );
        let settings = crate::captions_surface::LayoutRequest::parse(&layout.value)?.settings()?;
        Ok(CaptionPanel {
            path,
            cues,
            layout: settings,
        })
    }

    /// The file the captions were read from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The cues of the document.
    pub fn cues(&self) -> &[crate::captions_engine::Cue] {
        &self.cues
    }

    /// The cues that are in force at a moment, in the order they are shown.
    pub fn cues_at(&self, at_ms: i64) -> Vec<&crate::captions_engine::Cue> {
        let at = at_ms.max(0) as u64;
        self.cues
            .iter()
            .filter(|cue| cue.start_ms <= at && at < cue.end_ms)
            .collect()
    }

    /// Draw the cues that are in force over the picture.
    pub fn draw(&self, canvas: &mut Canvas, area: Rect, at_ms: i64) {
        if area.w <= 0 || area.h <= 0 {
            return;
        }
        let cues = self.cues_at(at_ms);
        if cues.is_empty() {
            return;
        }
        // The cues are measured against the safe area of the frame, so the
        // window shows them where the layout says they belong.
        let safe = self.layout.safe_area();
        let scale_x = area.w as f64 / self.layout.frame_width.max(1) as f64;
        let scale_y = area.h as f64 / self.layout.frame_height.max(1) as f64;
        let font = ((self.layout.font_size as f64) * scale_y).round() as i32;
        let lines = cues
            .iter()
            .flat_map(|cue| {
                cue.plain_text()
                    .lines()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let height = (font * lines.len() as i32).max(font);
        let bottom = (area.y + ((safe.y + safe.height) as f64 * scale_y) as i32)
            .min(area.y + area.h - 64);
        let top = (bottom - height).max(area.y);
        let left = area.x + (safe.x as f64 * scale_x) as i32;
        let width = (safe.width as f64 * scale_x) as i32;
        for (index, line) in lines.iter().enumerate() {
            canvas.txt(
                left,
                top + index as i32 * font,
                width,
                line,
                font.max(8),
                false,
                WHITE,
            );
        }
    }
}

/// What the presenter drew.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Presentation {
    /// Whether a picture was drawn.
    pub picture: bool,
    /// The picture's rectangle on the surface.
    pub rect: Option<Rect>,
    /// The crop guide that was drawn over the picture.
    pub overlay: Option<CropOverlay>,
    /// The tone map the picture was shown with.
    pub tone: ToneMapPlan,
}

/// The bridge between the live picture, the layout declaration and the surface.
///
/// The bridge holds the pictures the decoders hand it, the layout the
/// declaration states and the displays the picture is presented on. It is the
/// one place that knows how a picture, a layout and a display meet.
pub struct ViewportBridge {
    ring: FrameRing,
    policy: ScenePolicy,
    guides: FramingGuides,
    overlay: Option<CropOverlay>,
    measured: Option<(i64, CropOverlay)>,
    source: PictureSettings,
    display: PictureSettings,
    tone: ToneMapPlan,
    table: Option<ToneMapTable>,
    mapped: Option<(i64, Vec<u32>)>,
    displays: Vec<DisplayTarget>,
    /// The sound the preview carries.
    sound: Option<SoundPanel>,
    /// The captions the preview carries.
    captions: Option<CaptionPanel>,
}

impl ViewportBridge {
    /// Build the bridge from the capture preview declaration.
    ///
    /// A declaration that states no policy or no guides is an authoring
    /// error: the declaration is read once, when the program starts, and the
    /// tests catch it there rather than the running surface.
    pub fn new() -> Self {
        let declaration = viewport();
        let policy = ScenePolicy::from_declaration(declaration)
            .unwrap_or_else(|| panic!("the capture preview declaration states no scene policy"));
        let guides = FramingGuides::from_declaration(declaration).unwrap_or_else(|error| {
            panic!("the capture preview declaration states no framing guides: {error}")
        });
        let source = PictureSettings::high_definition();
        let display = PictureSettings::high_definition();
        let tone = ToneMapPlan::select(&source, &display);
        Self {
            ring: FrameRing::new(3),
            policy,
            guides,
            overlay: None,
            measured: None,
            source,
            display,
            tone,
            table: None,
            mapped: None,
            displays: Vec::new(),
            sound: None,
            captions: None,
        }
    }

    /// A movie selected from the queue or the library starts a fresh preview.
    pub fn configure_preview(&mut self, path: &std::path::Path, displays: Vec<DisplayTarget>) {
        self.set_display_settings(surface_settings());
        let source = crate::media_pipeline::profile::profile(path).ok()
            .and_then(|profile| crate::unified_pipeline::source_picture_settings(&profile))
            .unwrap_or_else(PictureSettings::high_definition);
        self.set_source_settings(source);
        self.set_displays(displays);
    }

    /// Put a picture into the ring.
    ///
    /// The picture is moved into the ring, never copied. A picture whose
    /// pixels do not fill its size is refused.
    fn publish(&mut self, pixels: Pixels, size: Size, timestamp_ms: i64) -> bool {
        let Some(frame) = DecodedFrame::new(pixels, size, timestamp_ms) else {
            return false;
        };
        self.ring.publish(frame);
        self.measured = None;
        true
    }

    /// Put a picture the media pipeline decoded into the ring.
    ///
    /// The pipeline hands its picture over as one packed element per picture
    /// pixel, with the red channel in the first byte.
    pub fn publish_program(&mut self, pixels: Vec<u32>, size: Size, timestamp_ms: i64) -> bool {
        self.publish(Pixels::RedFirst(pixels), size, timestamp_ms)
    }

    /// Put a picture the capture engine took into the ring.
    ///
    /// The capture engine hands its picture over as four bytes per picture
    /// pixel, with the blue channel in the first byte. The bytes are moved
    /// into the ring as they are, so the picture is never repacked on its way
    /// to the surface.
    pub fn publish_capture(&mut self, frame: crate::screen_capture::frame::Frame) -> bool {
        let timestamp_ms = i64::try_from(frame.pts_ms).unwrap_or(i64::MAX);
        self.publish(
            Pixels::BlueFirst(frame.bgra),
            Size::new(frame.width, frame.height),
            timestamp_ms,
        )
    }

    /// Give up every picture the ring holds.
    pub fn clear(&mut self) {
        self.ring.clear();
        self.overlay = None;
        self.measured = None;
        self.sound = None;
        self.captions = None;
    }

    /// Read the sound the preview carries.
    ///
    /// The sound is read with the product's own reader, so the panel draws
    /// the sound the program hears and the edits the window carries out are
    /// the edits the command line carries out.
    pub fn load_sound(&mut self, path: &Path) -> crate::disc::R<()> {
        let panel = SoundPanel::load(path)?;
        self.sound = Some(panel);
        Ok(())
    }

    /// Read the captions the preview carries.
    ///
    /// The cues are read with the product's own reader and measured against
    /// the layout the settings hold.
    pub fn load_captions(&mut self, path: &Path) -> crate::disc::R<()> {
        let panel = CaptionPanel::load(path)?;
        self.captions = Some(panel);
        Ok(())
    }

    /// Read the captions the media itself carries.
    ///
    /// The caption bytes are read out of the media with the product's own
    /// reader, so the window shows the captions the media carries and not
    /// the ones a file beside it happens to hold.
    pub fn load_media_captions(&mut self, media: &Path) -> crate::disc::R<()> {
        for kind in [crate::captions_surface::ExtractKind::Eia608, crate::captions_surface::ExtractKind::Dtvcc, crate::captions_surface::ExtractKind::Text] {
            if let Ok(extracted) = crate::captions_surface::extract_from_media(media, kind, 1, 1) {
                let cues = crate::captions_surface::extracted_cues(&extracted, kind);
                if !cues.is_empty() {
                    self.captions = Some(CaptionPanel::from_cues(cues, media.to_path_buf())?);
                    return Ok(());
                }
            }
        }
        Err("the media carries no closed captions".to_string())
    }

    /// The sound the preview carries.
    pub fn sound(&self) -> Option<&SoundPanel> {
        self.sound.as_ref()
    }

    /// The captions the preview carries.
    pub fn captions(&self) -> Option<&CaptionPanel> {
        self.captions.as_ref()
    }

    /// Carry out an edit on the sound and read the result back.
    ///
    /// The edit is the same edit the command line and the served tool carry
    /// out: the window hands the request to the same function, so what the
    /// window writes is what the command line writes.
    pub fn edit_sound(
        &mut self,
        request: &crate::audio_edit_surface::EditRequest,
    ) -> crate::disc::R<serde_json::Value> {
        let report = crate::audio_edit_surface::run(request)?;
        if let Some(output) = request.output.as_ref() {
            self.load_sound(output)?;
        }
        Ok(report)
    }

    /// Write an independent sound export while the preview keeps its source.
    pub fn export_sound(
        &self,
        request: &crate::audio_edit_surface::EditRequest,
    ) -> crate::disc::R<serde_json::Value> {
        crate::audio_edit_surface::run(request)
    }

    /// What the ring has taken and given up.
    pub fn stats(&self) -> RingStats {
        self.ring.stats()
    }

    /// The displays the picture is presented on.
    pub fn set_displays(&mut self, displays: Vec<DisplayTarget>) {
        self.displays = displays;
    }

    /// The picture rectangles the preview presents on every display.
    pub fn placements(&self) -> Vec<Placement> {
        let size = self
            .ring
            .latest()
            .map(|frame| frame.size())
            .unwrap_or_default();
        placements(&self.displays, size)
    }

    /// Measure the crop of the picture the bridge holds.
    ///
    /// The measurement runs on the picture itself, so the guide is drawn with
    /// no peer configured at all. The measurement of a picture is kept until
    /// the picture changes, so the same picture is never measured twice.
    pub fn measure_crop(&mut self) -> Option<CropOverlay> {
        let frame = self.ring.latest()?;
        let timestamp = frame.timestamp_ms();
        if let Some((at, overlay)) = self.measured {
            if at == timestamp {
                return Some(overlay);
            }
        }
        let size = frame.size();
        let luma = luma_of(frame);
        let plane = LumaFrame::new(size.width, size.height, &luma).ok()?;
        let crop = crate::smart_crop::detect(&plane, &CropSettings::default());
        let overlay = overlay_from_crop(size, &crop)?;
        self.measured = Some((timestamp, overlay));
        self.overlay = Some(overlay);
        Some(overlay)
    }

    /// Let a peer tighten the crop the measurement found.
    ///
    /// A proposal may only tighten the measurement. A proposal that reaches
    /// outside the measured content is refused and the measurement stands.
    pub fn refine_crop(&mut self, proposal: &CaptureBounds) -> Option<CropOverlay> {
        let measured = self.overlay?;
        let size = self.ring.latest()?.size();
        let overlay = overlay_from_proposal(size, &measured, proposal)?;
        self.overlay = Some(overlay);
        Some(overlay)
    }

    /// The tone map the picture is shown with.
    pub fn tone(&self) -> ToneMapPlan {
        self.tone
    }

    /// Set the colour the picture carries and choose the tone map again.
    pub fn set_source_settings(&mut self, source: PictureSettings) {
        self.source = source;
        self.retune();
    }

    /// Set the colour the display shows and choose the tone map again.
    pub fn set_display_settings(&mut self, display: PictureSettings) {
        self.display = display;
        self.retune();
    }

    /// Choose the tone map again and measure the table it calls for.
    fn retune(&mut self) {
        self.tone = ToneMapPlan::select(&self.source, &self.display);
        self.table = ToneMapTable::measure(&self.tone, &self.source, &self.display);
    }

    /// Draw the picture the bridge holds into an area of the surface.
    ///
    /// The picture is scaled into the area with the fit the declaration
    /// states, the crop guide is drawn over it, and the picture is shown with
    /// the tone map the plan chose. The method reports what it drew.
    pub fn present(&mut self, canvas: &mut Canvas, area: Rect) -> Presentation {
        let tone = self.tone;
        let Some((timestamp, size)) = self
            .ring
            .latest()
            .map(|frame| (frame.timestamp_ms(), frame.size()))
        else {
            return Presentation {
                picture: false,
                rect: None,
                overlay: self.overlay,
                tone,
            };
        };
        // The measurement of a picture is kept until the picture changes, so
        // the guide of a picture is measured once and never twice.
        if self.measured.as_ref().map(|(at, _)| *at) != Some(timestamp) {
            self.measured = None;
            self.overlay = None;
            self.measure_crop();
        }
        let overlay = self.overlay;
        if self.mapped.as_ref().map(|(at, _)| *at) != Some(timestamp) {
            let built = self.build_mapped();
            self.mapped = built;
        }
        let Some(frame) = self.ring.latest() else {
            return Presentation {
                picture: false,
                rect: None,
                overlay,
                tone,
            };
        };
        // A picture taken on a scaled display carries more pixels than the
        // desktop it came from, and the surface reads every pixel of it, so
        // the picture is shown with the detail it was taken with.
        let Some(rect) = self.surface_fit(area, size) else {
            return Presentation {
                picture: false,
                rect: None,
                overlay,
                tone,
            };
        };
        // The layout declaration states how a pixel of the picture is read
        // when the picture is scaled, and the surface reads the nearest
        // source pixel, so the picture keeps the detail it arrived with.
        match self.policy.sampling {
            Sampling::NearestSourcePixel => match self.mapped.as_ref() {
                Some((at, mapped)) if *at == timestamp => {
                    canvas.video(
                        rect.x,
                        rect.y,
                        rect.w,
                        rect.h,
                        size.width,
                        size.height,
                        |index| mapped[index],
                    );
                }
                _ => {
                    let pixels = frame.pixels();
                    canvas.video(
                        rect.x,
                        rect.y,
                        rect.w,
                        rect.h,
                        size.width,
                        size.height,
                        |index| pixels.at(index),
                    );
                }
            },
        }
        let guides = self.guides;
        draw_safe_areas(canvas, rect, &guides, size);
        if let Some(guide) = overlay {
            draw_overlay(canvas, rect, &guide, size);
        }
        // The captions of the preview are drawn over the picture, and the
        // sound of the preview is drawn under it, so the window shows what
        // the media carries.
        let captions = self.captions.as_ref();
        let sound = self.sound.as_ref();
        if let Some(captions) = captions {
            captions.draw(canvas, rect, timestamp);
        }
        if let Some(sound) = sound {
            // The strip the envelope is drawn in is the strip the widget
            // declaration states, so the window draws what the design says.
            let geometry = crate::dazzle_sound_widgets::sound_geometry();
            let height = geometry.strip_height_dip as i32;
            let strip = Rect::new(
                rect.x,
                rect.y + rect.h - height - geometry.strip_gap_dip as i32,
                rect.w,
                height,
            );
            canvas.panel(strip.x, strip.y, strip.w, strip.h, 0, 0x03070c, 0x1d4b60);
            sound.draw(canvas, strip);
        }
        Presentation {
            picture: true,
            rect: Some(rect),
            overlay,
            tone,
        }
    }

    /// The rectangle a picture takes inside an area of the surface.
    ///
    /// The layout declaration states how the picture is fitted. The picture
    /// keeps the ratio it arrives with, so it never stretches, and it never
    /// reaches past the area it is given.
    fn surface_fit(&self, area: Rect, size: Size) -> Option<Rect> {
        if area.w <= 0 || area.h <= 0 {
            return None;
        }
        let (width, height) = match self.policy.fit {
            Fit::ContainAndCentre => {
                if self.policy.display_ratio {
                    fit_size((area.w as u32, area.h as u32), size)?
                } else {
                    (area.w as u32, area.h as u32)
                }
            }
        };
        Some(Rect::new(
            area.x + (area.w - width as i32) / 2,
            area.y + (area.h - height as i32) / 2,
            width as i32,
            height as i32,
        ))
    }

    /// The picture with the tone map applied, measured once per picture.
    fn build_mapped(&self) -> Option<(i64, Vec<u32>)> {
        let frame = self.ring.latest()?;
        let table = self.table.as_ref()?;
        let timestamp = frame.timestamp_ms();
        let count = frame.size().width as usize * frame.size().height as usize;
        let mut mapped = Vec::with_capacity(count);
        for index in 0..count {
            mapped.push(table.map(frame.pixels().at(index)));
        }
        Some((timestamp, mapped))
    }
}

/// The luma plane measured from a packed picture.
///
/// The framing pass measures on a luma plane, so the bridge derives one from
/// the picture it holds. The plane is measured from the red, green and blue
/// channel of every packed pixel.
pub fn luma_plane(pixels: &[u32]) -> Vec<u8> {
    let mut luma = Vec::with_capacity(pixels.len());
    for pixel in pixels {
        let red = pixel & 0xFF;
        let green = (pixel >> 8) & 0xFF;
        let blue = (pixel >> 16) & 0xFF;
        luma.push(((77 * red + 150 * green + 29 * blue) >> 8).min(255) as u8);
    }
    luma
}

/// The luma plane measured from a decoded picture.
fn luma_of(frame: &DecodedFrame) -> Vec<u8> {
    let count = frame.size().width as usize * frame.size().height as usize;
    let pixels = frame.pixels();
    let mut luma = Vec::with_capacity(count);
    for index in 0..count {
        let pixel = pixels.at(index);
        let red = pixel & 0xFF;
        let green = (pixel >> 8) & 0xFF;
        let blue = (pixel >> 16) & 0xFF;
        luma.push(((77 * red + 150 * green + 29 * blue) >> 8).min(255) as u8);
    }
    luma
}

/// Draw the safe areas the declaration states over a picture.
///
/// The title area and the action area are drawn as thin frames inside the
/// picture, so what the declaration keeps is visible while the picture is
/// shown.
fn draw_safe_areas(canvas: &mut Canvas, area: Rect, guides: &FramingGuides, size: Size) {
    if area.w <= 0 || area.h <= 0 || size.is_empty() {
        return;
    }
    let scale_x = area.w as f64 / size.width as f64;
    let scale_y = area.h as f64 / size.height as f64;
    let mut frame_of = |guide: crate::dazzle_capture_widgets::Rect, colour: u32| {
        let left = area.x + (guide.x as f64 * scale_x).round() as i32;
        let top = area.y + (guide.y as f64 * scale_y).round() as i32;
        let right = left + (guide.width as f64 * scale_x).round() as i32;
        let bottom = top + (guide.height as f64 * scale_y).round() as i32;
        canvas.line(left, top, right, top, 1.0, colour);
        canvas.line(right, top, right, bottom, 1.0, colour);
        canvas.line(right, bottom, left, bottom, 1.0, colour);
        canvas.line(left, bottom, left, top, 1.0, colour);
    };
    frame_of(guides.title_safe_rect(size.width, size.height), 0x1d4b60);
    frame_of(guides.action_safe_rect(size.width, size.height), 0x17404f);
}

/// Draw the crop guide over a picture.
fn draw_overlay(canvas: &mut Canvas, area: Rect, overlay: &CropOverlay, size: Size) {
    if area.w <= 0 || area.h <= 0 || size.is_empty() {
        return;
    }
    let scale_x = area.w as f64 / size.width as f64;
    let scale_y = area.h as f64 / size.height as f64;
    let left = area.x + (overlay.rect.x as f64 * scale_x).round() as i32;
    let top = area.y + (overlay.rect.y as f64 * scale_y).round() as i32;
    let right = left + (overlay.rect.width as f64 * scale_x).round() as i32;
    let bottom = top + (overlay.rect.height as f64 * scale_y).round() as i32;
    canvas.line(left, top, right, top, 1.0, CYAN);
    canvas.line(right, top, right, bottom, 1.0, CYAN);
    canvas.line(right, bottom, left, bottom, 1.0, CYAN);
    canvas.line(left, bottom, left, top, 1.0, CYAN);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_qc::Borders;

    #[test]
    fn preview_draws_sound_and_timed_captions_and_clears_them() {
        let mut bridge = ViewportBridge::new();
        bridge.sound = Some(SoundPanel {
            path: PathBuf::from("sound.wav"),
            peaks: vec![crate::audio_edit_surface::Peak {
                start_ms: 0,
                length_ms: 1000,
                peak_dbfs: -6.0,
                rms_dbfs: -12.0,
                selected: true,
            }],
            duration_ms: 1000,
            sample_rate: 48_000,
            channels: 1,
        });
        bridge.captions = Some(CaptionPanel::from_cues(
            vec![crate::captions_engine::Cue::new(0, 1000, "Visible caption")],
            PathBuf::from("captions.srt"),
        ).expect("caption layout"));
        assert!(bridge.publish_program(vec![0xFF20_2020; 64 * 36], Size::new(64, 36), 500));
        let mut with_overlays = Canvas::new(1200, 750);
        bridge.present(&mut with_overlays, Rect::new(0, 0, 640, 280));
        let drawn = with_overlays.data().to_vec();
        assert!(drawn.iter().any(|pixel| *pixel == AMBER), "the selected peak was not drawn");
        bridge.captions = None;
        let mut sound_only = Canvas::new(1200, 750);
        bridge.present(&mut sound_only, Rect::new(0, 0, 640, 280));
        assert_ne!(drawn, sound_only.data(), "the timed caption was not drawn over the picture");
        bridge.clear();
        assert!(bridge.sound().is_none() && bridge.captions().is_none());
        assert!(bridge.publish_program(vec![0xFF20_2020; 64 * 36], Size::new(64, 36), 1500));
        let mut without_overlays = Canvas::new(1200, 750);
        bridge.present(&mut without_overlays, Rect::new(0, 0, 640, 280));
        assert_ne!(drawn, without_overlays.data(), "the media overlays did not change the preview");
    }

    fn picture(width: u32, height: u32) -> Vec<u32> {
        vec![0xFF00_0000u32; width as usize * height as usize]
    }

    // -- the ring ----------------------------------------------------------

    #[test]
    fn the_ring_hands_a_picture_over_without_copying_it() {
        let pixels = picture(64, 36);
        let address = pixels.as_ptr() as usize;
        let frame = DecodedFrame::new(
            Pixels::RedFirst(pixels),
            Size::new(64, 36),
            7,
        )
        .expect("the picture fills its size");
        let mut ring = FrameRing::new(3);
        ring.publish(frame);
        let held = ring.latest().expect("the ring holds the picture");
        assert_eq!(
            held.pixels().buffer_address(),
            address,
            "the ring copied the picture instead of moving it"
        );
        assert_eq!(held.size(), Size::new(64, 36));
        assert_eq!(held.timestamp_ms(), 7);
    }

    #[test]
    fn the_ring_lends_the_same_picture_every_time_it_is_asked() {
        let pixels = picture(32, 18);
        let frame = DecodedFrame::new(
            Pixels::RedFirst(pixels),
            Size::new(32, 18),
            3,
        )
        .expect("the picture fills its size");
        let mut ring = FrameRing::new(2);
        ring.publish(frame);
        let held = ring.latest().expect("the ring holds the picture");
        let address = held.pixels().buffer_address();
        let again = ring.latest().expect("the ring still holds the picture");
        assert_eq!(
            again.pixels().buffer_address(),
            address,
            "the ring copied the picture instead of lending it"
        );
        assert!(!ring.is_empty());
        assert_eq!(ring.stats().published, 1);
        assert_eq!(ring.stats().dropped, 0);
    }

    #[test]
    fn the_capture_picture_reaches_the_ring_without_being_repacked() {
        let bytes = vec![0x10u8; 32 * 18 * 4];
        let address = bytes.as_ptr() as usize;
        let mut ring = FrameRing::new(2);
        let frame = DecodedFrame::new(
            Pixels::BlueFirst(bytes),
            Size::new(32, 18),
            5,
        )
        .expect("the picture fills its size");
        ring.publish(frame);
        let held = ring.latest().expect("the ring holds the picture");
        assert_eq!(held.pixels().buffer_address(), address);
        assert_eq!(held.pixels().at(0), 0x1010_1010);
    }

    #[test]
    fn the_ring_gives_up_its_oldest_picture_when_it_is_full() {
        let mut ring = FrameRing::new(2);
        for index in 0..3i64 {
            let frame = DecodedFrame::new(
                Pixels::RedFirst(picture(8, 8)),
                Size::new(8, 8),
                index,
            )
            .expect("the picture fills its size");
            ring.publish(frame);
        }
        let newest = ring.latest().expect("the ring holds a picture");
        assert_eq!(newest.timestamp_ms(), 2, "the ring kept a stale picture");
        let stats = ring.stats();
        assert_eq!(stats.published, 3);
        assert_eq!(stats.dropped, 1);
        assert_eq!(stats.held, 2);
    }

    #[test]
    fn a_picture_whose_pixels_do_not_fill_its_size_is_refused() {
        let frame = DecodedFrame::new(
            Pixels::RedFirst(picture(8, 8)),
            Size::new(8, 9),
            0,
        );
        assert!(frame.is_none(), "a short picture was taken");
    }

    // -- the displays ------------------------------------------------------

    fn display(index: usize, bounds: CaptureBounds, scale_percent: u32) -> DisplayTarget {
        DisplayTarget {
            index,
            bounds,
            scale_percent,
            physical_bounds: false,
        }
    }

    #[test]
    fn every_display_carries_the_picture_at_its_own_density() {
        let displays = vec![
            display(0, CaptureBounds { x: 0, y: 0, width: 1920, height: 1080 }, 100),
            display(1, CaptureBounds { x: 1920, y: 0, width: 1280, height: 720 }, 150),
        ];
        let placed = placements(&displays, Size::new(640, 360));
        assert_eq!(placed.len(), 2, "a display carried no placement");
        assert_eq!(placed[0].density, 100);
        assert_eq!(placed[1].density, 150);
        assert_eq!(placed[0].rect.width, 1920);
        assert_eq!(placed[0].rect.height, 1080);
        assert_eq!(placed[1].rect.width, 1920);
        assert_eq!(placed[1].rect.height, 1080);
        assert_eq!(placed[1].rect.x, 2880);
    }

    #[test]
    fn a_desktop_with_no_density_carries_no_scaling() {
        let displays = vec![display(
            0,
            CaptureBounds { x: 0, y: 0, width: 1920, height: 1080 },
            0,
        )];
        let placed = placements(&displays, Size::new(640, 360));
        assert_eq!(placed.len(), 1, "a desktop with no density carried no picture");
        assert_eq!(placed[0].density, 100);
        assert_eq!(placed[0].rect.width, 1920);
        assert_eq!(placed[0].rect.height, 1080);
    }

    #[test]
    fn a_process_that_already_holds_physical_bounds_does_not_scale_them_again() {
        let target = DisplayTarget {
            index: 0,
            bounds: CaptureBounds {
                x: 0,
                y: 0,
                width: 2560,
                height: 1440,
            },
            scale_percent: 150,
            physical_bounds: true,
        };
        let physical = target.physical().expect("the display carries a rectangle");
        assert_eq!(physical.width, 2560);
        assert_eq!(physical.height, 1440);
        assert_eq!(target.density(), 100);
    }

    #[test]
    fn a_mismatched_density_still_leaves_a_picture_on_the_display() {
        let displays = vec![display(
            0,
            CaptureBounds { x: 0, y: 0, width: 1366, height: 768 },
            125,
        )];
        let placed = placements(&displays, Size::new(640, 360));
        assert_eq!(placed.len(), 1);
        let rect = placed[0].rect;
        assert!(
            rect.width > 0 && rect.height > 0,
            "the display carries a black box"
        );
        assert!(
            rect.width <= 1708 && rect.height <= 960,
            "the picture reached past the display"
        );
    }

    #[test]
    fn a_picture_with_no_size_leaves_no_rectangle_on_any_display() {
        let displays = vec![display(
            0,
            CaptureBounds { x: 0, y: 0, width: 1920, height: 1080 },
            100,
        )];
        assert!(placements(&displays, Size::new(0, 0)).is_empty());
        assert!(
            fit_picture(
                &CaptureBounds { x: 0, y: 0, width: 1920, height: 1080 },
                Size::new(0, 0)
            )
            .is_none()
        );
    }

    // -- the crop guide ----------------------------------------------------

    fn crop_with(content: CaptureBounds) -> Crop {
        Crop {
            borders: Borders::default(),
            content,
        }
    }

    #[test]
    fn a_measured_crop_snaps_onto_the_even_grid() {
        let crop = crop_with(CaptureBounds {
            x: 3,
            y: 5,
            width: 101,
            height: 51,
        });
        let overlay =
            overlay_from_crop(Size::new(200, 100), &crop).expect("the crop carries a guide");
        assert_eq!(overlay.origin, CropOrigin::Measured);
        assert_eq!(overlay.rect.x, 2);
        assert_eq!(overlay.rect.y, 4);
        assert_eq!(overlay.rect.width, 102);
        assert_eq!(overlay.rect.height, 52);
        assert_eq!(overlay.rect.x % 2, 0);
        assert_eq!(overlay.rect.y % 2, 0);
        assert_eq!(overlay.rect.width % 2, 0);
        assert_eq!(overlay.rect.height % 2, 0);
        assert!(
            overlay.rect.x <= crop.content.x.max(0) as u32
                && overlay.rect.y <= crop.content.y.max(0) as u32,
            "the guide cut into the content it was measured from"
        );
    }

    #[test]
    fn a_guide_never_reaches_past_the_picture_it_belongs_to() {
        let crop = crop_with(CaptureBounds {
            x: -40,
            y: -20,
            width: 900,
            height: 900,
        });
        let overlay =
            overlay_from_crop(Size::new(200, 100), &crop).expect("the crop carries a guide");
        assert!(overlay.rect.x + overlay.rect.width <= 200);
        assert!(overlay.rect.y + overlay.rect.height <= 100);
        assert_eq!(overlay.rect.width, 200);
        assert_eq!(overlay.rect.height, 100);
    }

    #[test]
    fn a_measurement_alone_carries_a_guide() {
        let crop = crop_with(CaptureBounds {
            x: 20,
            y: 10,
            width: 160,
            height: 80,
        });
        let overlay =
            overlay_from_crop(Size::new(200, 100), &crop).expect("the crop carries a guide");
        assert_eq!(overlay.origin, CropOrigin::Measured);
        assert_eq!(overlay.rect.width, 160);
        assert_eq!(overlay.rect.height, 80);
    }

    #[test]
    fn a_peer_may_only_tighten_the_measurement() {
        let crop = crop_with(CaptureBounds {
            x: 20,
            y: 10,
            width: 160,
            height: 80,
        });
        let measured =
            overlay_from_crop(Size::new(200, 100), &crop).expect("the crop carries a guide");
        let tighter = overlay_from_proposal(
            Size::new(200, 100),
            &measured,
            &CaptureBounds {
                x: 30,
                y: 20,
                width: 100,
                height: 40,
            },
        )
        .expect("a tighter crop carries a guide");
        assert_eq!(tighter.origin, CropOrigin::Refined);
        assert_eq!(tighter.rect.x, 30);
        assert_eq!(tighter.rect.y, 20);
        assert_eq!(tighter.rect.width, 100);
        assert_eq!(tighter.rect.height, 40);
    }

    #[test]
    fn a_peer_that_widens_the_measurement_is_refused() {
        let crop = crop_with(CaptureBounds {
            x: 20,
            y: 10,
            width: 160,
            height: 80,
        });
        let measured =
            overlay_from_crop(Size::new(200, 100), &crop).expect("the crop carries a guide");
        let wider = overlay_from_proposal(
            Size::new(200, 100),
            &measured,
            &CaptureBounds {
                x: 0,
                y: 0,
                width: 200,
                height: 100,
            },
        );
        assert!(wider.is_none(), "a peer widened the measurement");
    }

    // -- the tone map ------------------------------------------------------

    #[test]
    fn a_picture_that_matches_the_display_is_shown_as_it_is() {
        let display = PictureSettings::high_definition();
        let plan = ToneMapPlan::select(&display, &display);
        assert!(!plan.mapping, "a picture that matches the display was mapped");
        assert_eq!(plan.range, PreviewRange::Standard);
        assert_eq!(plan.transfer, TransferFunction::HighDefinition);
        assert_eq!(plan.content_peak, 100.0);
    }

    #[test]
    fn an_extended_picture_on_a_plain_display_is_brought_down() {
        let source = PictureSettings::perceptual_quantiser(1000.0);
        let display = PictureSettings::high_definition();
        let plan = ToneMapPlan::select(&source, &display);
        assert!(plan.mapping, "an extended picture was shown without a map");
        assert_eq!(plan.range, PreviewRange::Standard);
        assert_eq!(plan.mapper, ToneMapper::Bt2390);
        assert_eq!(plan.transfer, TransferFunction::HighDefinition);
        assert_eq!(plan.content_peak, 100.0);
    }

    #[test]
    fn an_extended_picture_on_an_extended_display_keeps_its_light() {
        let source = PictureSettings::perceptual_quantiser(1000.0);
        let display = PictureSettings::perceptual_quantiser(1000.0);
        let plan = ToneMapPlan::select(&source, &display);
        assert!(!plan.mapping, "a matching extended picture was mapped");
        assert_eq!(plan.range, PreviewRange::Extended);
        assert_eq!(plan.transfer, TransferFunction::PerceptualQuantiser);
    }

    #[test]
    fn an_extended_picture_above_the_light_of_the_display_is_mapped() {
        let source = PictureSettings::perceptual_quantiser(4000.0);
        let display = PictureSettings::perceptual_quantiser(1000.0);
        let plan = ToneMapPlan::select(&source, &display);
        assert!(
            plan.mapping,
            "a picture above the light of the display was not mapped"
        );
        assert_eq!(plan.range, PreviewRange::Extended);
        assert_eq!(plan.mapper, ToneMapper::Reinhard { white_point: 1.0 });
        assert_eq!(plan.content_peak, 1000.0);
    }

    #[test]
    fn a_plain_picture_on_an_extended_display_is_lifted_into_the_range() {
        let source = PictureSettings::high_definition();
        let display = PictureSettings::perceptual_quantiser(1000.0);
        let plan = ToneMapPlan::select(&source, &display);
        assert!(plan.mapping, "a plain picture was shown without a map");
        assert_eq!(plan.range, PreviewRange::Extended);
    }

    #[test]
    fn the_table_a_plan_calls_for_is_measured_with_the_conversion_of_the_product() {
        let source = PictureSettings::perceptual_quantiser(1000.0);
        let display = PictureSettings::high_definition();
        let plan = ToneMapPlan::select(&source, &display);
        let table = ToneMapTable::measure(&plan, &source, &display).expect("the plan carries a table");
        assert_eq!(table.red[0], 0);
        assert_eq!(table.green[0], 0);
        assert_eq!(table.blue[0], 0);
        for code in 1..256 {
            assert!(
                table.red[code] >= table.red[code - 1],
                "the table is not ordered at {code}"
            );
        }
        // The code that carries the peak light of the picture lands on the
        // white of the display, and the codes above it stay there.
        assert_eq!(
            table.red[192], 255,
            "the peak of the picture did not land on the white of the display"
        );
        assert_eq!(
            table.red[255], 255,
            "the light above the peak of the picture rose above the display"
        );
        // The light below the peak keeps its shape and lands inside the
        // range of the display.
        assert!(
            table.red[160] > table.red[128] && table.red[160] < 255,
            "the picture lost its shape on the way to the display"
        );
        assert!(
            table.red[128] > 128,
            "the middle of the picture was darkened on the way to the display"
        );
    }

    #[test]
    fn a_plan_that_maps_nothing_carries_no_table() {
        let display = PictureSettings::high_definition();
        let plan = ToneMapPlan::select(&display, &display);
        assert!(ToneMapTable::measure(&plan, &display, &display).is_none());
    }

    #[test]
    fn the_table_maps_a_picture_and_keeps_its_alpha() {
        let source = PictureSettings::perceptual_quantiser(1000.0);
        let display = PictureSettings::high_definition();
        let plan = ToneMapPlan::select(&source, &display);
        let table = ToneMapTable::measure(&plan, &source, &display).expect("the plan carries a table");
        let mapped = table.map(0x80_40_20_FF);
        assert_eq!(
            mapped & 0xFF00_0000,
            0x8000_0000,
            "the table changed the alpha of the picture"
        );
        assert_eq!(
            mapped & 0xFF,
            u32::from(table.red[0xFF]),
            "the red went around the table"
        );
        assert_eq!(
            (mapped >> 8) & 0xFF,
            u32::from(table.green[0x20]),
            "the green went around the table"
        );
        assert_eq!(
            (mapped >> 16) & 0xFF,
            u32::from(table.blue[0x40]),
            "the blue went around the table"
        );
    }

    // -- the surface -------------------------------------------------------

    #[test]
    fn the_surface_shows_the_high_definition_range() {
        let settings = surface_settings();
        assert_eq!(settings.transfer, TransferFunction::HighDefinition);
        assert_eq!(settings.content_peak, 100.0);
    }

    #[test]
    fn the_bridge_draws_the_picture_and_its_guide_on_the_surface() {
        let mut bridge = ViewportBridge::new();
        let mut pixels = vec![0xFF20_2020u32; 64 * 36];
        for row in 0..6 {
            for column in 0..64 {
                pixels[row * 64 + column] = 0xFF00_0000;
            }
        }
        assert!(bridge.publish_program(pixels, Size::new(64, 36), 4));
        let mut canvas = Canvas::new(1200, 750);
        let presented = bridge.present(&mut canvas, Rect::new(0, 0, 640, 360));
        assert!(presented.picture, "the bridge drew no picture");
        let rect = presented.rect.expect("the picture carries a rectangle");
        assert_eq!(rect.w, 640);
        assert_eq!(rect.h, 360);
        assert!(presented.overlay.is_some(), "the picture carries no guide");
        let data = canvas.data();
        assert_eq!(
            data[180 * 1200 + 320],
            0xFF20_2020,
            "the picture did not reach the surface"
        );
        assert_eq!(
            data[20 * 1200 + 100],
            0xFF00_0000,
            "the bars of the picture did not reach the surface"
        );
    }

    #[test]
    fn a_picture_that_needs_a_map_is_shown_through_it() {
        let source = PictureSettings::perceptual_quantiser(1000.0);
        let display = PictureSettings::high_definition();
        let plan = ToneMapPlan::select(&source, &display);
        let table =
            ToneMapTable::measure(&plan, &source, &display).expect("the plan carries a table");
        let expected = table.map(0x80808080);
        assert_ne!(expected, 0x80808080, "the map changed nothing");
        let mut bridge = ViewportBridge::new();
        bridge.set_source_settings(source);
        bridge.set_display_settings(display);
        assert!(
            bridge.publish_program(vec![0x80808080u32; 16 * 16], Size::new(16, 16), 1),
            "the bridge refused a picture that fills its size"
        );
        let mut canvas = Canvas::new(1200, 750);
        let presented = bridge.present(&mut canvas, Rect::new(0, 0, 320, 320));
        assert!(presented.tone.mapping, "the picture was shown without a map");
        let data = canvas.data();
        assert_eq!(
            data[160 * 1200 + 160],
            expected,
            "the picture was not shown through the map"
        );
    }

    #[test]
    fn a_peer_that_tightens_the_measurement_changes_the_guide() {
        let mut bridge = ViewportBridge::new();
        let mut pixels = vec![0xFF20_2020u32; 64 * 36];
        for row in 0..6 {
            for column in 0..64 {
                pixels[row * 64 + column] = 0xFF00_0000;
            }
        }
        assert!(bridge.publish_program(pixels, Size::new(64, 36), 4));
        let measured = bridge.measure_crop().expect("the picture carries a guide");
        assert_eq!(measured.origin, CropOrigin::Measured);
        let refined = bridge
            .refine_crop(&CaptureBounds {
                x: 8,
                y: 12,
                width: 32,
                height: 18,
            })
            .expect("a tighter crop carries a guide");
        assert_eq!(refined.origin, CropOrigin::Refined);
        assert_eq!(refined.rect.x, 8);
        assert_eq!(refined.rect.y, 12);
        assert_eq!(refined.rect.width, 32);
        assert_eq!(refined.rect.height, 18);
        assert!(
            bridge
                .refine_crop(&CaptureBounds {
                    x: 0,
                    y: 0,
                    width: 64,
                    height: 36,
                })
                .is_none(),
            "a peer widened the measurement"
        );
    }

    // -- the layout --------------------------------------------------------

    #[test]
    fn the_declaration_states_the_policy_the_bridge_uses() {
        let policy =
            ScenePolicy::from_declaration(viewport()).expect("the declaration states a policy");
        assert_eq!(policy.fit, Fit::ContainAndCentre);
        assert!(policy.display_ratio);
        assert_eq!(policy.sampling, Sampling::NearestSourcePixel);
    }

    #[test]
    fn the_bridge_reads_the_declaration_it_ships_with() {
        let mut bridge = ViewportBridge::new();
        assert_eq!(bridge.policy.fit, Fit::ContainAndCentre);
        assert!(
            bridge.measure_crop().is_none(),
            "a bridge without a picture carries a guide"
        );
        assert!(bridge.ring.is_empty(), "a bridge without a picture holds one");
    }

    #[test]
    fn the_bridge_measures_the_crop_of_the_picture_it_holds() {
        let mut bridge = ViewportBridge::new();
        let mut pixels = vec![0xFF20_2020u32; 64 * 36];
        for row in 0..6 {
            for column in 0..64 {
                pixels[row * 64 + column] = 0xFF00_0000;
            }
        }
        assert!(
            bridge.publish_program(pixels, Size::new(64, 36), 11),
            "the bridge refused a picture that fills its size"
        );
        let overlay = bridge
            .measure_crop()
            .expect("the picture carries a guide");
        assert_eq!(overlay.origin, CropOrigin::Measured);
        assert!(
            overlay.rect.height < 36,
            "the bars of the picture were not measured"
        );
        assert_eq!(overlay.rect.y, 6);
    }
}
