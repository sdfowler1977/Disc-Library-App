//! The motion graphics compositor: the vector shapes, the gradients, the
//! strokes, the drop shadows, the glyph layout and the title templates that a
//! title sequence is built from.
//!
//! A title sequence is a stack of layers: a rounded plate of colour, a
//! gradient bar, a rule under a name, a drop shadow under the plate, and the
//! text itself. This module owns that work. It rasterises shapes with exact
//! analytic coverage, paints them with gradients, strokes them, casts their
//! shadows, lays glyphs into a box, and renders a template - a saved stack of
//! layers with the parameters the operator fills in - into a picture.
//!
//! It reads a TrueType or OpenType font file into letters of its own,
//! cutting the outline of each letter into cells, and it draws the layers of
//! a template side by side - each onto a picture of its own, laid back
//! together in the order the template gives them - so that a frame takes
//! every core the machine has rather than one.
//!
//! # Precision
//!
//! The picture is held at 16-bit precision and its colour channels are
//! premultiplied by their own alpha, so a shape that covers half a pixel
//! keeps the half, and a colour laid over another does not fringe at the
//! edge. The coverage the rasteriser computes is exact rather than sampled:
//! the area a shape holds inside a pixel is found from the area of the
//! trapezoid the pixel cuts out of the shape, so the fraction along an edge
//! changes smoothly as the shape moves and the total coverage of a shape
//! equals the area of the shape to within the rounding of the arithmetic.
//!
//! # The rule of the module
//!
//! Nothing is baked into the module. Every width, radius, tolerance, colour,
//! offset, scale and font is handed in by the caller, and the module states
//! no limit on the number of shapes, layers, templates, parameters or glyphs
//! it will take. A template names the format it is written in, so a document
//! that is not a template is refused rather than half-read, and a template
//! carries no record of who wrote it or where it was made.
//!
//! # Purity
//!
//! The module holds no unsafe code, starts no program, reads no clock and
//! names no module of the crate: it depends on the standard library and on
//! the crate's own JSON dependency alone. It reads font files from the
//! places it is handed and it draws the layers of a template on threads of
//! its own. The same shape and the same template always produce the same
//! picture, whatever number of threads drew it.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

/// The result of an operation the module can refuse. The message names what
/// was asked for and what was wrong with it.
pub type R<T> = Result<T, String>;

/// The format a template document is written in. A document that declares
/// another format is not a template and is refused.
pub const FORMAT: &str = "motion_graphics_template";

// ---------------------------------------------------------------------------
// Colours and pixels
// ---------------------------------------------------------------------------

/// A colour whose four channels are each held at 16-bit precision.
///
/// The channels are straight: a colour channel carries the colour itself and
/// the alpha channel carries the coverage, and the two are not multiplied
/// together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Color {
    /// The red channel.
    pub r: u16,
    /// The green channel.
    pub g: u16,
    /// The blue channel.
    pub b: u16,
    /// The alpha channel.
    pub a: u16,
}

impl Color {
    /// A colour of the given channels.
    pub const fn new(r: u16, g: u16, b: u16, a: u16) -> Color {
        Color { r, g, b, a }
    }

    /// A colour of the given channels at full opacity.
    pub const fn rgb(r: u16, g: u16, b: u16) -> Color {
        Color { r, g, b, a: 65535 }
    }

    /// The colour of the given shares of the full scale. A share outside the
    /// range from zero to one is held at the end of the range it fell
    /// outside of.
    pub fn shares(r: f64, g: f64, b: f64, a: f64) -> Color {
        Color {
            r: share(r),
            g: share(g),
            b: share(b),
            a: share(a),
        }
    }

    /// The colour of the given 8-bit shares.
    pub fn bytes(r: u8, g: u8, b: u8, a: u8) -> Color {
        Color {
            r: share(f64::from(r) / 255.0),
            g: share(f64::from(g) / 255.0),
            b: share(f64::from(b) / 255.0),
            a: share(f64::from(a) / 255.0),
        }
    }

    /// The colour with its alpha multiplied into its own channels.
    pub fn premultiplied(self) -> Pixel {
        let alpha = unit(self.a);
        Pixel {
            r: share(unit(self.r) * alpha),
            g: share(unit(self.g) * alpha),
            b: share(unit(self.b) * alpha),
            a: self.a,
        }
    }

    /// The colour with the alpha taken back out of its own channels.
    pub fn straight(self) -> Color {
        let alpha = unit(self.a);
        if alpha <= 0.0 {
            return Color::new(0, 0, 0, 0);
        }
        Color {
            r: share(unit(self.r) / alpha),
            g: share(unit(self.g) / alpha),
            b: share(unit(self.b) / alpha),
            a: self.a,
        }
    }

    /// The colour with its alpha scaled by the given factor. A factor of one
    /// leaves the colour as it is and a factor of zero clears it.
    pub fn with_opacity(self, factor: f64) -> Color {
        Color {
            a: share(unit(self.a) * factor),
            ..self
        }
    }
}

/// A pixel whose colour channels are already multiplied by its own alpha.
///
/// The premultiplied form is what a compositor works in: a source is laid
/// over a destination without the destination's colour bleeding into the
/// source's partly covered edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pixel {
    /// The red channel, multiplied by the alpha.
    pub r: u16,
    /// The green channel, multiplied by the alpha.
    pub g: u16,
    /// The blue channel, multiplied by the alpha.
    pub b: u16,
    /// The alpha channel.
    pub a: u16,
}

impl Pixel {
    /// The pixel of the given colour at its own opacity.
    pub fn from_color(color: Color) -> Pixel {
        color.premultiplied()
    }

    /// The pixel of the given colour at the given fraction of its opacity.
    pub fn from_color_scaled(color: Color, coverage: f64) -> Pixel {
        let covered = coverage.clamp(0.0, 1.0);
        let alpha = unit(color.a) * covered;
        Pixel {
            r: share(unit(color.r) * alpha),
            g: share(unit(color.g) * alpha),
            b: share(unit(color.b) * alpha),
            a: share(unit(color.a) * covered),
        }
    }

    /// The colour of the pixel, with the alpha taken back out of the colour
    /// channels.
    pub fn to_color(self) -> Color {
        let alpha = unit(self.a);
        if alpha <= 0.0 {
            return Color::new(0, 0, 0, 0);
        }
        Color {
            r: share(unit(self.r) / alpha),
            g: share(unit(self.g) / alpha),
            b: share(unit(self.b) / alpha),
            a: self.a,
        }
    }

    /// The source pixel laid over the destination pixel.
    ///
    /// The arithmetic is the premultiplied form of the alpha-over
    /// operation: the destination is scaled by the share of it that the
    /// source leaves uncovered and the source is added on top of it. Each
    /// channel is carried at 16 bits and rounded once, so the result is
    /// within half a step of the exact value.
    pub fn over(source: Pixel, destination: Pixel) -> Pixel {
        let inverse = 65535u32 - u32::from(source.a);
        Pixel {
            r: over_channel(source.r, destination.r, inverse),
            g: over_channel(source.g, destination.g, inverse),
            b: over_channel(source.b, destination.b, inverse),
            a: over_channel(source.a, destination.a, inverse),
        }
    }
}

/// The source channel laid over the destination channel, rounded once.
fn over_channel(source: u16, destination: u16, inverse: u32) -> u16 {
    let scaled = (u64::from(destination) * u64::from(inverse) + 32767) / 65535;
    let sum = u64::from(source) + scaled;
    if sum > 65535 {
        65535
    } else {
        sum as u16
    }
}

/// A share of the full scale as a 16-bit channel.
fn share(value: f64) -> u16 {
    if !(value > 0.0) {
        return 0;
    }
    if value >= 1.0 {
        return 65535;
    }
    (value * 65535.0).round() as u16
}

/// A 16-bit channel as a share of the full scale.
fn unit(value: u16) -> f64 {
    f64::from(value) / 65535.0
}

// ---------------------------------------------------------------------------
// The picture
// ---------------------------------------------------------------------------

/// A picture whose pixels are held at 16-bit precision and premultiplied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Surface {
    width: u32,
    height: u32,
    pixels: Vec<Pixel>,
}

impl Surface {
    /// A picture of the given size whose pixels are all clear.
    pub fn new(width: u32, height: u32) -> R<Surface> {
        if width == 0 || height == 0 {
            return Err("motion_graphics: a picture must carry at least one pixel".to_string());
        }
        let count = width as usize * height as usize;
        Ok(Surface {
            width,
            height,
            pixels: vec![Pixel::default(); count],
        })
    }

    /// The width of the picture in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the picture in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The pixels of the picture, row by row.
    pub fn pixels(&self) -> &[Pixel] {
        &self.pixels
    }

    /// The pixel at the given place, if the picture holds one.
    pub fn pixel(&self, x: u32, y: u32) -> Option<Pixel> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.pixels[y as usize * self.width as usize + x as usize])
    }

    /// The pixel at the given place, with its alpha as a share of the full
    /// scale, if the picture holds one.
    pub fn coverage(&self, x: u32, y: u32) -> Option<f64> {
        self.pixel(x, y).map(|pixel| unit(pixel.a))
    }

    /// The pixel at the given place, laid over the pixel already there.
    pub fn blend(&mut self, x: u32, y: u32, source: Pixel) {
        if x >= self.width || y >= self.height {
            return;
        }
        let index = y as usize * self.width as usize + x as usize;
        self.pixels[index] = Pixel::over(source, self.pixels[index]);
    }

    /// Every pixel of the picture laid over the pixel already there.
    pub fn blend_all(&mut self, source: Pixel) {
        for pixel in self.pixels.iter_mut() {
            *pixel = Pixel::over(source, *pixel);
        }
    }

    /// Every pixel of the picture filled with the given pixel.
    pub fn fill(&mut self, pixel: Pixel) {
        for slot in self.pixels.iter_mut() {
            *slot = pixel;
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// A point in picture pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    /// The distance from the left edge.
    pub x: f64,
    /// The distance from the top edge.
    pub y: f64,
}

impl Point {
    /// The point at the given place.
    pub const fn new(x: f64, y: f64) -> Point {
        Point { x, y }
    }

    /// The distance from this point to the other.
    pub fn distance(self, other: Point) -> f64 {
        let dx = other.x - self.x;
        let dy = other.y - self.y;
        (dx * dx + dy * dy).sqrt()
    }
}

/// A rectangle in picture pixels; the origin is the top-left corner.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    /// The distance from the left edge of the picture.
    pub x: f64,
    /// The distance from the top edge of the picture.
    pub y: f64,
    /// The width of the rectangle.
    pub width: f64,
    /// The height of the rectangle.
    pub height: f64,
}

impl Rect {
    /// The rectangle at the given place and size.
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    /// The distance from the left edge to the right edge.
    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    /// The distance from the top edge to the bottom edge.
    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }
}

/// A line of points that bounds a shape.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Contour {
    /// The points of the line.
    pub points: Vec<Point>,
    /// Whether the line closes on itself.
    pub closed: bool,
}

impl Contour {
    /// The line of the given points.
    pub fn new(points: Vec<Point>, closed: bool) -> Contour {
        Contour { points, closed }
    }
}

/// A shape: one or more lines of points that bound it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    /// The lines that bound the shape.
    pub contours: Vec<Contour>,
}

impl Path {
    /// The empty shape.
    pub fn empty() -> Path {
        Path { contours: Vec::new() }
    }

    /// The shape of the given lines.
    pub fn new(contours: Vec<Contour>) -> Path {
        Path { contours }
    }

    /// The shape of a closed line of points.
    pub fn polygon(points: Vec<Point>) -> Path {
        Path {
            contours: vec![Contour::new(points, true)],
        }
    }

    /// The shape of a rectangle.
    pub fn rectangle(rect: Rect) -> Path {
        Path::polygon(vec![
            Point::new(rect.x, rect.y),
            Point::new(rect.right(), rect.y),
            Point::new(rect.right(), rect.bottom()),
            Point::new(rect.x, rect.bottom()),
        ])
    }

    /// The shape of a rectangle whose corners are rounded.
    ///
    /// The radius is held to half the shorter side of the rectangle, which is
    /// the largest radius that keeps the corners from meeting. The arc of
    /// each corner is drawn to the given tolerance, the greatest distance a
    /// chord of the arc may lie from the arc itself.
    pub fn rounded_rectangle(rect: Rect, radius: f64, tolerance: f64) -> Path {
        let half_width = rect.width / 2.0;
        let half_height = rect.height / 2.0;
        let limit = half_width.min(half_height);
        let corner = if radius > limit { limit } else { radius };
        if !(corner > 0.0) {
            return Path::rectangle(rect);
        }
        let mut points = Vec::new();
        let (left, top, right, bottom) = (rect.x, rect.y, rect.right(), rect.bottom());
        let half_turn = std::f64::consts::PI;
        let quarter = std::f64::consts::PI * 0.5;
        // The four corners, each an arc of a quarter turn. The corners run
        // from the left edge to the top edge, from the top edge to the right
        // edge, from the right edge to the bottom edge and from the bottom
        // edge back to the left edge.
        push_arc_points(
            &mut points,
            Point::new(left + corner, top + corner),
            corner,
            half_turn,
            half_turn + quarter,
            tolerance,
        );
        push_arc_points(
            &mut points,
            Point::new(right - corner, top + corner),
            corner,
            half_turn + quarter,
            half_turn + half_turn,
            tolerance,
        );
        push_arc_points(
            &mut points,
            Point::new(right - corner, bottom - corner),
            corner,
            0.0,
            quarter,
            tolerance,
        );
        push_arc_points(
            &mut points,
            Point::new(left + corner, bottom - corner),
            corner,
            quarter,
            half_turn,
            tolerance,
        );
        Path::polygon(points)
    }

    /// The shape of an ellipse.
    ///
    /// The outline is drawn to the given tolerance, the greatest distance a
    /// chord of the outline may lie from the outline itself.
    pub fn ellipse(center: Point, radii: Point, tolerance: f64) -> Path {
        let radius = radii.x.max(radii.y).max(0.0);
        let segments = arc_segments(std::f64::consts::PI * 2.0, radius, tolerance);
        let mut points = Vec::with_capacity(segments);
        for index in 0..segments {
            let angle =
                std::f64::consts::PI * 2.0 * (index as f64) / (segments as f64);
            points.push(Point::new(
                center.x + radii.x * angle.cos(),
                center.y + radii.y * angle.sin(),
            ));
        }
        Path::polygon(points)
    }

    /// The shape of a run of cubic segments.
    ///
    /// Each segment is given by its four control points. The curve is cut
    /// into straight pieces until each piece lies within the given flatness
    /// of the curve it stands for, so a curve that is drawn small is not
    /// flattened more than it needs to be.
    pub fn bezier(segments: &[BezierSegment], flatness: f64) -> Path {
        let mut points = Vec::new();
        for segment in segments {
            flatten_cubic(
                segment.start,
                segment.control_a,
                segment.control_b,
                segment.end,
                flatness,
                &mut points,
            );
        }
        Path {
            contours: vec![Contour::new(points, false)],
        }
    }

    /// The area the shape covers, found from the shoelace of its lines.
    pub fn area(&self) -> f64 {
        self.contours
            .iter()
            .filter(|contour| contour.closed)
            .map(|contour| signed_area(&contour.points).abs())
            .sum()
    }

    /// The coverage of the shape over a picture of the given size.
    ///
    /// The coverage of a pixel is the share of it the shape covers, found
    /// from the area of the trapezoid the pixel cuts out of the shape.
    pub fn rasterize(&self, width: u32, height: u32, rule: FillRule) -> Coverage {
        let raster = rasterize_path(self, width, height, rule);
        let mut values = vec![0.0f64; width as usize * height as usize];
        for row in 0..raster.height {
            for column in 0..raster.width {
                let value = raster.values[row as usize * raster.width as usize + column as usize];
                let x = raster.x0 + column;
                let y = raster.y0 + row;
                values[y as usize * width as usize + x as usize] = value;
            }
        }
        Coverage {
            width,
            height,
            values,
        }
    }
}

/// A cubic segment of a curve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BezierSegment {
    /// The point the curve starts at.
    pub start: Point,
    /// The control point that pulls the curve towards its start.
    pub control_a: Point,
    /// The control point that pulls the curve towards its end.
    pub control_b: Point,
    /// The point the curve ends at.
    pub end: Point,
}

impl BezierSegment {
    /// The segment of the given control points.
    pub fn new(start: Point, control_a: Point, control_b: Point, end: Point) -> BezierSegment {
        BezierSegment {
            start,
            control_a,
            control_b,
            end,
        }
    }
}

/// The rule that decides which part of a shape is inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillRule {
    /// A part is inside the shape when the shape winds around it a number of
    /// times that is not zero.
    NonZero,
    /// A part is inside the shape when the shape winds around it an odd
    /// number of times.
    EvenOdd,
}

/// The coverage of a shape over a picture: the share of each pixel the shape
/// covers.
#[derive(Clone, Debug, PartialEq)]
pub struct Coverage {
    width: u32,
    height: u32,
    values: Vec<f64>,
}

impl Coverage {
    /// The share of the pixel at the given place that the shape covers.
    pub fn value(&self, x: u32, y: u32) -> f64 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        self.values[y as usize * self.width as usize + x as usize]
    }

    /// The sum of the coverage over the whole picture, which is the area the
    /// shape covers.
    pub fn total(&self) -> f64 {
        self.values.iter().sum()
    }

    /// The number of pixels the coverage is held over.
    pub fn pixels(&self) -> usize {
        self.values.len()
    }
}

// ---------------------------------------------------------------------------
// The rasteriser
// ---------------------------------------------------------------------------

/// One side of a shape, running from its top to its bottom.
struct Edge {
    x_top: f64,
    y_top: f64,
    x_bottom: f64,
    y_bottom: f64,
    winding: i32,
}

impl Edge {
    /// The place the side crosses the given height.
    fn x_at(&self, y: f64) -> f64 {
        let span = self.y_bottom - self.y_top;
        if span <= 0.0 {
            return self.x_top;
        }
        self.x_top + (y - self.y_top) * (self.x_bottom - self.x_top) / span
    }
}

/// The coverage of a shape over the part of a picture it reaches.
struct Raster {
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    values: Vec<f64>,
}

impl Raster {
    /// The coverage of the pixel at the given place inside the raster.
    fn at(&self, column: u32, row: u32) -> f64 {
        self.values[row as usize * self.width as usize + column as usize]
    }
}

/// The coverage of a shape over a picture.
fn rasterize_path(path: &Path, width: u32, height: u32, rule: FillRule) -> Raster {
    let mut edges: Vec<Edge> = Vec::new();
    let mut levels: Vec<f64> = Vec::new();
    for contour in &path.contours {
        collect_edges(contour, &mut edges, &mut levels);
    }
    if edges.is_empty() || width == 0 || height == 0 {
        return Raster {
            x0: 0,
            y0: 0,
            width: 0,
            height: 0,
            values: Vec::new(),
        };
    }

    // The part of the picture the shape reaches.
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for edge in &edges {
        min_x = min_x.min(edge.x_top).min(edge.x_bottom);
        max_x = max_x.max(edge.x_top).max(edge.x_bottom);
        min_y = min_y.min(edge.y_top).min(edge.y_bottom);
        max_y = max_y.max(edge.y_top).max(edge.y_bottom);
    }
    let x0 = (min_x.floor().max(0.0) as u32).min(width);
    let x1 = (max_x.ceil().max(0.0) as u32).min(width);
    let y0 = (min_y.floor().max(0.0) as u32).min(height);
    let y1 = (max_y.ceil().max(0.0) as u32).min(height);
    if x1 <= x0 || y1 <= y0 {
        return Raster {
            x0: 0,
            y0: 0,
            width: 0,
            height: 0,
            values: Vec::new(),
        };
    }
    let raster_width = x1 - x0;
    let raster_height = y1 - y0;
    let mut raster = Raster {
        x0,
        y0,
        width: raster_width,
        height: raster_height,
        values: vec![0.0f64; raster_width as usize * raster_height as usize],
    };

    for row in y0..y1 {
        let band_top = f64::from(row);
        let band_bottom = band_top + 1.0;
        // The shape's own corners inside the band divide it into pieces
        // whose sides run the whole way across.
        let mut cuts: Vec<f64> = levels
            .iter()
            .copied()
            .filter(|level| *level > band_top && *level < band_bottom)
            .collect();
        cuts.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        cuts.dedup_by(|left, right| {
            (*left - *right).abs() <= level_slack(left.max(*right))
        });

        let mut piece_top = band_top;
        for piece_bottom in cuts.iter().copied().chain(std::iter::once(band_bottom)) {
            let mut crossings: Vec<(f64, f64, i32)> = Vec::new();
            let slack = level_slack(piece_top.max(piece_bottom));
            for edge in &edges {
                if edge.y_top <= piece_top + slack && edge.y_bottom >= piece_bottom - slack {
                    crossings.push((
                        edge.x_at(piece_top),
                        edge.x_at(piece_bottom),
                        edge.winding,
                    ));
                }
            }
            if crossings.len() >= 2 {
                crossings.sort_by(|left, right| {
                    left.0
                        .partial_cmp(&right.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(left.1.partial_cmp(&right.1).unwrap_or(std::cmp::Ordering::Equal))
                });
                let height = piece_bottom - piece_top;
                let mut winding = 0i32;
                for index in 0..crossings.len() - 1 {
                    winding += crossings[index].2;
                    let inside = match rule {
                        FillRule::NonZero => winding != 0,
                        FillRule::EvenOdd => (index + 1) % 2 == 1,
                    };
                    if !inside {
                        continue;
                    }
                    let (left_top, left_bottom) = (crossings[index].0, crossings[index].1);
                    let (right_top, right_bottom) = (crossings[index + 1].0, crossings[index + 1].1);
                    let reach = [
                        left_top,
                        left_bottom,
                        right_top,
                        right_bottom,
                    ];
                    let lowest = reach.iter().copied().fold(f64::MAX, f64::min);
                    let highest = reach.iter().copied().fold(f64::MIN, f64::max);
                    let first = (lowest.floor() as i64).max(i64::from(x0));
                    let last = (highest.ceil() as i64).min(i64::from(x1));
                    for column in first..last {
                        let area = trapezoid_column_area(
                            left_top,
                            left_bottom,
                            right_top,
                            right_bottom,
                            height,
                            column as f64,
                        );
                        let row_index = row - y0;
                        let index =
                            row_index as usize * raster_width as usize + (column as u32 - x0) as usize;
                        raster.values[index] += area;
                    }
                }
            }
            piece_top = piece_bottom;
        }
    }

    for value in raster.values.iter_mut() {
        if *value < 0.0 {
            *value = 0.0;
        }
        if *value > 1.0 {
            *value = 1.0;
        }
    }
    raster
}

/// The slack allowed when one level of a shape is compared with another.
///
/// Two sides that meet at a corner can carry levels that differ by a hair,
/// because each was worked out in its own arithmetic. The slack keeps such
/// a pair of levels from being taken for two, and from leaving a side out
/// of the piece between them.
fn level_slack(level: f64) -> f64 {
    1e-9 * level.abs().max(1.0)
}

/// The sides of one line of a shape.
fn collect_edges(contour: &Contour, edges: &mut Vec<Edge>, levels: &mut Vec<f64>) {
    let points = &contour.points;
    if points.len() < 2 {
        return;
    }
    let count = if contour.closed {
        points.len()
    } else {
        points.len() - 1
    };
    for index in 0..count {
        let start = points[index];
        let end = points[(index + 1) % points.len()];
        levels.push(start.y);
        levels.push(end.y);
        if start.y == end.y {
            // A level side never crosses a band, so it is not a side.
            continue;
        }
        let (top, bottom, winding) = if start.y < end.y {
            (start, end, 1)
        } else {
            (end, start, -1)
        };
        edges.push(Edge {
            x_top: top.x,
            y_top: top.y,
            x_bottom: bottom.x,
            y_bottom: bottom.y,
            winding,
        });
    }
}

/// The area of the trapezoid that lies inside the column at the given place.
///
/// The trapezoid is bounded by two lines that run from the top of a piece of
/// a row to the bottom of it, and the area is found by cutting the piece
/// where either line crosses the sides of the column and adding up the
/// areas of the parts that are left. The answer is exact: the width of the
/// trapezoid inside the column changes along a straight line, so the area of
/// each part is the area of a triangle or a trapezoid.
fn trapezoid_column_area(
    left_top: f64,
    left_bottom: f64,
    right_top: f64,
    right_bottom: f64,
    height: f64,
    column: f64,
) -> f64 {
    let left_slope = left_bottom - left_top;
    let right_slope = right_bottom - right_top;
    let mut cuts: Vec<f64> = Vec::new();
    for (base, slope) in [(left_top, left_slope), (right_top, right_slope)] {
        if slope.abs() > f64::EPSILON {
            for side in [column, column + 1.0] {
                let place = (side - base) / slope;
                if place > 0.0 && place < 1.0 {
                    cuts.push(place);
                }
            }
        }
    }
    cuts.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    cuts.dedup_by(|left, right| (*left - *right).abs() <= level_slack(left.max(*right)));

    let mut area = 0.0;
    let mut start = 0.0;
    for end in cuts.iter().copied().chain(std::iter::once(1.0)) {
        let first = column_width(
            left_top + left_slope * start,
            right_top + right_slope * start,
            column,
        );
        let second = column_width(
            left_top + left_slope * end,
            right_top + right_slope * end,
            column,
        );
        area += 0.5 * (first + second) * (end - start) * height;
        start = end;
    }
    area
}

/// The width of the trapezoid inside the column at the given place.
fn column_width(left: f64, right: f64, column: f64) -> f64 {
    (right.min(column + 1.0) - left.max(column)).max(0.0)
}

/// The area a line of points encloses, with its sign telling which way round
/// the line runs.
fn signed_area(points: &[Point]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut total = 0.0;
    for index in 0..points.len() {
        let start = points[index];
        let end = points[(index + 1) % points.len()];
        total += start.x * end.y - end.x * start.y;
    }
    total / 2.0
}

// ---------------------------------------------------------------------------
// Curves and arcs
// ---------------------------------------------------------------------------

/// The points of an arc, from the given angle to the given angle.
fn push_arc_points(
    points: &mut Vec<Point>,
    center: Point,
    radius: f64,
    from: f64,
    to: f64,
    tolerance: f64,
) {
    let sweep = to - from;
    let segments = arc_segments(sweep.abs(), radius, tolerance);
    for index in 0..=segments {
        let angle = from + sweep * (index as f64) / (segments as f64);
        points.push(Point::new(
            center.x + radius * angle.cos(),
            center.y + radius * angle.sin(),
        ));
    }
}

/// The number of chords an arc of the given sweep is drawn with.
///
/// The chords are chosen so that no chord lies further than the given
/// tolerance from the arc it stands for. An arc of a whole turn is never
/// drawn with fewer than three chords, because two would leave the shape
/// without an area.
fn arc_segments(sweep: f64, radius: f64, tolerance: f64) -> usize {
    if !(sweep > 0.0) {
        return 1;
    }
    if !(radius > 0.0) {
        return 1;
    }
    let share = 1.0 - tolerance / radius;
    let widest = if share <= -1.0 {
        std::f64::consts::PI
    } else if share >= 1.0 {
        0.0
    } else {
        2.0 * share.acos()
    };
    let mut segments = if widest > 0.0 {
        (sweep / widest).ceil() as usize
    } else {
        1
    };
    if segments < 1 {
        segments = 1;
    }
    if sweep >= std::f64::consts::PI * 2.0 - 1e-9 && segments < 3 {
        segments = 3;
    }
    segments
}

/// The straight pieces a cubic curve is cut into.
fn flatten_cubic(
    start: Point,
    control_a: Point,
    control_b: Point,
    end: Point,
    flatness: f64,
    points: &mut Vec<Point>,
) {
    if points.is_empty() {
        points.push(start);
    }
    if cubic_is_flat(start, control_a, control_b, end, flatness) {
        points.push(end);
        return;
    }
    let (first_control, second_control, middle) = split_cubic(start, control_a, control_b, end);
    flatten_cubic(start, control_a, first_control, middle, flatness, points);
    flatten_cubic(middle, second_control, control_b, end, flatness, points);
}

/// The two control points and the middle of the two halves a cubic curve is
/// cut into at its middle.
fn split_cubic(
    start: Point,
    control_a: Point,
    control_b: Point,
    end: Point,
) -> (Point, Point, Point) {
    let first = Point::new(
        start.x + (control_a.x - start.x) * 0.5,
        start.y + (control_a.y - start.y) * 0.5,
    );
    let second = Point::new(
        control_a.x + (control_b.x - control_a.x) * 0.5,
        control_a.y + (control_b.y - control_a.y) * 0.5,
    );
    let third = Point::new(
        control_b.x + (end.x - control_b.x) * 0.5,
        control_b.y + (end.y - control_b.y) * 0.5,
    );
    let fourth = Point::new(
        first.x + (second.x - first.x) * 0.5,
        first.y + (second.y - first.y) * 0.5,
    );
    let fifth = Point::new(
        second.x + (third.x - second.x) * 0.5,
        second.y + (third.y - second.y) * 0.5,
    );
    let middle = Point::new(
        fourth.x + (fifth.x - fourth.x) * 0.5,
        fourth.y + (fifth.y - fourth.y) * 0.5,
    );
    (fourth, fifth, middle)
}

/// Whether a cubic curve lies within the given flatness of the straight line
/// between its ends.
fn cubic_is_flat(
    start: Point,
    control_a: Point,
    control_b: Point,
    end: Point,
    flatness: f64,
) -> bool {
    let chord_x = end.x - start.x;
    let chord_y = end.y - start.y;
    let length = (chord_x * chord_x + chord_y * chord_y).sqrt();
    if length <= f64::EPSILON {
        // The ends are together: the curve is flat when its control points
        // are close to them.
        let first = (control_a.x - start.x).abs().max((control_a.y - start.y).abs());
        let second = (control_b.x - start.x).abs().max((control_b.y - start.y).abs());
        return first.max(second) <= flatness;
    }
    let first = ((control_a.x - start.x) * chord_y - (control_a.y - start.y) * chord_x).abs() / length;
    let second = ((control_b.x - start.x) * chord_y - (control_b.y - start.y) * chord_x).abs() / length;
    first.max(second) <= flatness
}

// ---------------------------------------------------------------------------
// Paint
// ---------------------------------------------------------------------------

/// A colour at a place along a gradient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientStop {
    /// The place along the gradient the colour stands at.
    pub offset: f64,
    /// The colour of the stop.
    pub color: Color,
}

impl GradientStop {
    /// The stop of the given place and colour.
    pub fn new(offset: f64, color: Color) -> GradientStop {
        GradientStop { offset, color }
    }
}

/// A gradient that runs from one place to another in a straight line.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearGradient {
    /// The place the gradient starts at.
    pub start: Point,
    /// The place the gradient ends at.
    pub end: Point,
    /// The colours of the gradient, in the order they stand.
    pub stops: Vec<GradientStop>,
}

impl LinearGradient {
    /// The colour of the gradient at the given place.
    pub fn color_at(&self, point: Point) -> Color {
        let along_x = self.end.x - self.start.x;
        let along_y = self.end.y - self.start.y;
        let length = along_x * along_x + along_y * along_y;
        let place = if length > 0.0 {
            ((point.x - self.start.x) * along_x + (point.y - self.start.y) * along_y) / length
        } else {
            0.0
        };
        gradient_color(&self.stops, place)
    }
}

/// A gradient that runs outwards from a centre.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialGradient {
    /// The centre of the gradient.
    pub center: Point,
    /// The distance at which the gradient ends.
    pub radius: f64,
    /// The colours of the gradient, in the order they stand.
    pub stops: Vec<GradientStop>,
}

impl RadialGradient {
    /// The colour of the gradient at the given place.
    pub fn color_at(&self, point: Point) -> Color {
        let place = if self.radius > 0.0 {
            point.distance(self.center) / self.radius
        } else {
            0.0
        };
        gradient_color(&self.stops, place)
    }
}

/// The colour of a gradient at the given place along it.
///
/// The colours are mixed with their own opacity already folded in, so a
/// colour that fades out does not leave a dark edge where it fades.
fn gradient_color(stops: &[GradientStop], place: f64) -> Color {
    if stops.is_empty() {
        return Color::new(0, 0, 0, 0);
    }
    if stops.len() == 1 {
        return stops[0].color;
    }
    let first = stops[0];
    let last = stops[stops.len() - 1];
    if place <= first.offset {
        return first.color;
    }
    if place >= last.offset {
        return last.color;
    }
    for pair in stops.windows(2) {
        let start = pair[0];
        let end = pair[1];
        if place >= start.offset && place <= end.offset {
            let span = end.offset - start.offset;
            let amount = if span > 0.0 {
                (place - start.offset) / span
            } else {
                0.0
            };
            return mix_colors(start.color, end.color, amount);
        }
    }
    last.color
}

/// The colour between two colours, with their own opacity folded in.
fn mix_colors(start: Color, end: Color, amount: f64) -> Color {
    let share = amount.clamp(0.0, 1.0);
    let from = start.premultiplied();
    let to = end.premultiplied();
    let channel = |left: u16, right: u16| -> u16 {
        let value = f64::from(left) + (f64::from(right) - f64::from(left)) * share;
        if value <= 0.0 {
            0
        } else if value >= 65535.0 {
            65535
        } else {
            value.round() as u16
        }
    };
    Pixel {
        r: channel(from.r, to.r),
        g: channel(from.g, to.g),
        b: channel(from.b, to.b),
        a: channel(from.a, to.a),
    }
    .to_color()
}

/// The paint a shape is filled with.
#[derive(Clone, Debug, PartialEq)]
pub enum Paint {
    /// One colour over the whole shape.
    Solid(Color),
    /// A gradient that runs from one place to another.
    Linear(LinearGradient),
    /// A gradient that runs outwards from a centre.
    Radial(RadialGradient),
}

impl Paint {
    /// The colour of the paint at the given place.
    pub fn color_at(&self, point: Point) -> Color {
        match self {
            Paint::Solid(color) => *color,
            Paint::Linear(gradient) => gradient.color_at(point),
            Paint::Radial(gradient) => gradient.color_at(point),
        }
    }

    /// The paint with the opacity of every colour in it scaled by the given
    /// factor.
    pub fn with_opacity(&self, factor: f64) -> Paint {
        match self {
            Paint::Solid(color) => Paint::Solid(color.with_opacity(factor)),
            Paint::Linear(gradient) => Paint::Linear(LinearGradient {
                start: gradient.start,
                end: gradient.end,
                stops: gradient
                    .stops
                    .iter()
                    .map(|stop| GradientStop {
                        offset: stop.offset,
                        color: stop.color.with_opacity(factor),
                    })
                    .collect(),
            }),
            Paint::Radial(gradient) => Paint::Radial(RadialGradient {
                center: gradient.center,
                radius: gradient.radius,
                stops: gradient
                    .stops
                    .iter()
                    .map(|stop| GradientStop {
                        offset: stop.offset,
                        color: stop.color.with_opacity(factor),
                    })
                    .collect(),
            }),
        }
    }
}

/// How the corners of a stroke are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    /// The corner is drawn as an arc of the width of the stroke.
    Round,
    /// The corner is cut straight across.
    Bevel,
}

/// The line drawn along the edge of a shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    /// The width of the line.
    pub width: f64,
    /// The paint of the line.
    pub paint: Paint,
    /// How the corners of the line are drawn.
    pub join: Join,
    /// The greatest distance a chord of a corner arc may lie from the arc
    /// itself.
    pub tolerance: f64,
}

impl Stroke {
    /// The line of the given width, paint, corner and tolerance.
    pub fn new(width: f64, paint: Paint, join: Join, tolerance: f64) -> Stroke {
        Stroke {
            width,
            paint,
            join,
            tolerance,
        }
    }
}

/// The shadow a shape casts.
#[derive(Clone, Debug, PartialEq)]
pub struct Shadow {
    /// The distance the shadow lies from the shape.
    pub offset: Point,
    /// The spread of the blur of the shadow.
    pub sigma: f64,
    /// The distance the blur reaches from the shape, which is the half width
    /// of the kernel of the blur.
    pub support: f64,
    /// The colour of the shadow.
    pub color: Color,
}

// ---------------------------------------------------------------------------
// The painter
// ---------------------------------------------------------------------------

/// The settings the painter draws with.
///
/// Every number the painter needs is handed to it: the flatness a curve is
/// cut to and the tolerance an arc is drawn to. The painter holds no
/// setting of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderOptions {
    /// The greatest distance a straight piece of a curve may lie from the
    /// curve it stands for.
    pub flatness: f64,
    /// The greatest distance a chord of an arc may lie from the arc itself.
    pub tolerance: f64,
}

impl RenderOptions {
    /// The settings of the given flatness and tolerance.
    pub fn new(flatness: f64, tolerance: f64) -> R<RenderOptions> {
        if !(flatness > 0.0) {
            return Err(
                "motion_graphics: the flatness a curve is cut to must be greater than zero".to_string(),
            );
        }
        if !(tolerance > 0.0) {
            return Err(
                "motion_graphics: the tolerance an arc is drawn to must be greater than zero".to_string(),
            );
        }
        Ok(RenderOptions { flatness, tolerance })
    }
}

/// The painter that draws shapes onto a picture.
pub struct Painter<'a> {
    surface: &'a mut Surface,
    options: &'a RenderOptions,
}

impl<'a> Painter<'a> {
    /// The painter that draws onto the given picture with the given settings.
    pub fn new(surface: &'a mut Surface, options: &'a RenderOptions) -> Painter<'a> {
        Painter { surface, options }
    }

    /// The settings the painter draws with.
    pub fn options(&self) -> &RenderOptions {
        self.options
    }

    /// The picture the painter draws on.
    pub fn surface(&self) -> &Surface {
        self.surface
    }

    /// The shape filled with the given paint.
    pub fn fill(&mut self, path: &Path, paint: &Paint, rule: FillRule) {
        let raster = rasterize_path(path, self.surface.width, self.surface.height, rule);
        for row in 0..raster.height {
            for column in 0..raster.width {
                let coverage = raster.at(column, row);
                if coverage <= 0.0 {
                    continue;
                }
                let x = raster.x0 + column;
                let y = raster.y0 + row;
                let color = paint.color_at(Point::new(f64::from(x) + 0.5, f64::from(y) + 0.5));
                let source = Pixel::from_color_scaled(color, coverage);
                self.surface.blend(x, y, source);
            }
        }
    }

    /// The shape filled with the given paint, with a shadow cast behind it.
    pub fn fill_with_shadow(
        &mut self,
        path: &Path,
        paint: &Paint,
        rule: FillRule,
        shadow: Option<&Shadow>,
    ) {
        if let Some(shadow) = shadow {
            self.cast_shadow(path, shadow, rule);
        }
        self.fill(path, paint, rule);
    }

    /// The line drawn along the edge of the shape.
    pub fn stroke(&mut self, path: &Path, stroke: &Stroke, rule: FillRule) {
        if !(stroke.width > 0.0) {
            return;
        }
        let outline = stroke_outline(path, stroke.width, stroke.join, stroke.tolerance);
        self.fill(&outline, &stroke.paint, rule);
    }

    /// The shadow the shape casts behind it.
    fn cast_shadow(&mut self, path: &Path, shadow: &Shadow, rule: FillRule) {
        let raster = rasterize_path(path, self.surface.width, self.surface.height, rule);
        if raster.width == 0 || raster.height == 0 {
            return;
        }
        let spread = shadow.support.ceil() as i64;
        let offset_x = shadow.offset.x.round() as i64;
        let offset_y = shadow.offset.y.round() as i64;
        let surface_width = i64::from(self.surface.width);
        let surface_height = i64::from(self.surface.height);

        let x0 = (i64::from(raster.x0) + offset_x - spread).max(0);
        let y0 = (i64::from(raster.y0) + offset_y - spread).max(0);
        let x1 = (i64::from(raster.x0 + raster.width) + offset_x + spread).min(surface_width);
        let y1 = (i64::from(raster.y0 + raster.height) + offset_y + spread).min(surface_height);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let width = (x1 - x0) as usize;
        let height = (y1 - y0) as usize;
        let mut field = vec![0.0f64; width * height];

        // The shape's own coverage, moved to where the shadow sits.
        let shape_x = i64::from(raster.x0) + offset_x;
        let shape_y = i64::from(raster.y0) + offset_y;
        for row in 0..raster.height {
            let target_y = shape_y + i64::from(row) - y0;
            if target_y < 0 || target_y >= height as i64 {
                continue;
            }
            for column in 0..raster.width {
                let target_x = shape_x + i64::from(column) - x0;
                if target_x < 0 || target_x >= width as i64 {
                    continue;
                }
                field[target_y as usize * width + target_x as usize] = raster.at(column, row);
            }
        }

        blur_field(&mut field, width, height, shadow.sigma, shadow.support);

        for row in 0..height {
            for column in 0..width {
                let coverage = field[row * width + column];
                if coverage <= 0.0 {
                    continue;
                }
                let source = Pixel::from_color_scaled(shadow.color, coverage);
                self.surface
                    .blend((x0 + column as i64) as u32, (y0 + row as i64) as u32, source);
            }
        }
    }

    /// The text drawn into the given box.
    pub fn draw_text(&mut self, font: &Font, text: &str, area: Rect, layout: &TextLayout, color: Color) {
        for placed in layout_text(font, text, area, layout) {
            if let Some(glyph) = font.glyphs.get(&placed.character) {
                draw_glyph(self.surface, glyph, placed.x, placed.y, placed.scale, color);
            }
        }
    }
}

/// The shape a stroke of the given width covers.
fn stroke_outline(path: &Path, width: f64, join: Join, tolerance: f64) -> Path {
    let half = width / 2.0;
    let mut contours: Vec<Contour> = Vec::new();
    for contour in &path.contours {
        if contour.points.len() < 2 {
            continue;
        }
        let left = offset_chain(&contour.points, contour.closed, half, 1.0, join, tolerance);
        let right = offset_chain(&contour.points, contour.closed, half, -1.0, join, tolerance);
        if contour.closed {
            // The wider of the two runs is the outside of the stroke and the
            // narrower is the hole inside it. They are run in opposite
            // directions, so the hole is left empty.
            let (outer, inner) = if signed_area(&left).abs() >= signed_area(&right).abs() {
                (left, right)
            } else {
                (right, left)
            };
            let mut outer = outer;
            if signed_area(&outer) < 0.0 {
                outer.reverse();
            }
            let mut inner = inner;
            if signed_area(&inner) > 0.0 {
                inner.reverse();
            }
            contours.push(Contour::new(outer, true));
            contours.push(Contour::new(inner, true));
        } else {
            // The two runs are joined at their ends, so the stroke of an
            // open shape is a closed band with a cap at each end.
            let mut points = left;
            points.extend(right.into_iter().rev());
            contours.push(Contour::new(points, true));
        }
    }
    Path { contours }
}

/// The line of points that runs along one side of a shape, the given
/// distance away from it.
///
/// Each side of the shape is followed by the side that lies the given
/// distance away from it, so the run keeps to the edge of the shape. Where
/// two sides meet, the corner between them is filled by a round of the
/// width of the stroke, or is left as it stands.
fn offset_chain(
    points: &[Point],
    closed: bool,
    distance: f64,
    side: f64,
    join: Join,
    tolerance: f64,
) -> Vec<Point> {
    let count = points.len();
    let edge_count = if closed { count } else { count - 1 };
    let mut directions: Vec<Point> = Vec::with_capacity(edge_count);
    let mut normals: Vec<Point> = Vec::with_capacity(edge_count);
    for index in 0..edge_count {
        let start = points[index];
        let end = points[(index + 1) % count];
        let dx = end.x - start.x;
        let dy = end.y - start.y;
        let length = (dx * dx + dy * dy).sqrt();
        if length > 0.0 {
            directions.push(Point::new(dx / length, dy / length));
            normals.push(Point::new(-dy / length, dx / length));
        } else {
            directions.push(Point::new(0.0, 0.0));
            normals.push(Point::new(0.0, 0.0));
        }
    }

    let mut chain: Vec<Point> = Vec::with_capacity(edge_count * 2 + 8);
    if !closed {
        // The near end of the first side of an open shape.
        chain.push(offset_point(points[0], normals[0], side, distance));
    }
    let first = if closed { 0 } else { 1 };
    let last = if closed { count } else { count - 1 };
    for index in first..last {
        let corner = points[index % count];
        let previous = (index + edge_count - 1) % edge_count;
        let next = index % edge_count;
        let previous_normal = normals[previous];
        let next_normal = normals[next];
        let turn = directions[previous].x * directions[next].y
            - directions[previous].y * directions[next].x;
        if turn.abs() <= 1e-12 {
            continue;
        }
        if turn * side > 0.0 {
            // The two sides come together, so the boundary of the stroke
            // turns where the two of them meet.
            if let Some(place) = meet(
                corner,
                directions[previous],
                previous_normal,
                directions[next],
                next_normal,
                side * distance,
            ) {
                chain.push(place);
            }
        } else {
            // The two sides part, so the corner between them is a gap that
            // a round of the width of the stroke fills.
            let near = offset_point(corner, previous_normal, side, distance);
            let far = offset_point(corner, next_normal, side, distance);
            chain.push(near);
            if join == Join::Round {
                push_join_arc(&mut chain, corner, distance, near, far, tolerance);
            }
            chain.push(far);
        }
    }
    if !closed {
        // The far end of the last side of an open shape.
        chain.push(offset_point(
            points[count - 1],
            normals[edge_count - 1],
            side,
            distance,
        ));
    }
    chain
}

/// The point of a side that stands the given distance away from a corner.
fn offset_point(corner: Point, normal: Point, side: f64, distance: f64) -> Point {
    Point::new(
        corner.x + side * normal.x * distance,
        corner.y + side * normal.y * distance,
    )
}

/// The place where the two sides that meet at a corner meet each other.
///
/// The two sides are the lines that run the given distance away from the
/// two edges of the shape that come together at the corner. The place they
/// meet is where the boundary of a stroke turns.
fn meet(
    corner: Point,
    previous_direction: Point,
    previous_normal: Point,
    next_direction: Point,
    next_normal: Point,
    distance: f64,
) -> Option<Point> {
    let near = Point::new(
        corner.x + previous_normal.x * distance,
        corner.y + previous_normal.y * distance,
    );
    let far = Point::new(
        corner.x + next_normal.x * distance,
        corner.y + next_normal.y * distance,
    );
    let turn =
        previous_direction.x * next_direction.y - previous_direction.y * next_direction.x;
    if turn.abs() <= 1e-12 {
        return None;
    }
    let along = (far.x - near.x) * next_direction.y - (far.y - near.y) * next_direction.x;
    let step = along / turn;
    Some(Point::new(
        near.x + step * previous_direction.x,
        near.y + step * previous_direction.y,
    ))
}

/// The points of the arc that rounds off a corner of a stroke.
///
/// The arc runs from the given point to the other one, both of which lie
/// the given distance from the corner.
fn push_join_arc(
    chain: &mut Vec<Point>,
    corner: Point,
    radius: f64,
    from: Point,
    to: Point,
    tolerance: f64,
) {
    let from = Point::new(from.x - corner.x, from.y - corner.y);
    let to = Point::new(to.x - corner.x, to.y - corner.y);
    let bisector = Point::new(from.x + to.x, from.y + to.y);
    if bisector.x == 0.0 && bisector.y == 0.0 {
        return;
    }
    let start_angle = from.y.atan2(from.x);
    let middle_angle = bisector.y.atan2(bisector.x);
    let mut step = middle_angle - start_angle;
    while step > std::f64::consts::PI {
        step -= std::f64::consts::PI * 2.0;
    }
    while step < -std::f64::consts::PI {
        step += std::f64::consts::PI * 2.0;
    }
    let sweep = 2.0 * step;
    if sweep.abs() < 1e-12 {
        return;
    }
    let segments = arc_segments(sweep.abs(), radius, tolerance);
    for index in 1..segments {
        let angle = start_angle + sweep * (index as f64) / (segments as f64);
        chain.push(Point::new(
            corner.x + radius * angle.cos(),
            corner.y + radius * angle.sin(),
        ));
    }
}

/// The blur of a field of coverage.
///
/// The field is blurred along each side in turn with a kernel of the given
/// spread, whose weights are those of a Gaussian. The weights are taken at
/// the ends of the kernel and are given to the whole, so a field of a single
/// value keeps that value.
fn blur_field(field: &mut [f64], width: usize, height: usize, sigma: f64, support: f64) {
    if !(sigma > 0.0) || !(support > 0.0) || width == 0 || height == 0 {
        return;
    }
    let reach = support.round() as i64;
    if reach < 1 {
        return;
    }
    let mut weights = Vec::with_capacity((reach * 2 + 1) as usize);
    let mut total = 0.0;
    for step in -reach..=reach {
        let place = step as f64 / sigma;
        let weight = (-0.5 * place * place).exp();
        weights.push(weight);
        total += weight;
    }
    if total <= 0.0 {
        return;
    }
    for weight in weights.iter_mut() {
        *weight /= total;
    }

    let mut horizontal = field.to_vec();
    for row in 0..height {
        for column in 0..width {
            let mut value = 0.0;
            for (step, weight) in weights.iter().enumerate() {
                let offset = step as i64 - reach;
                let place = (column as i64 + offset).clamp(0, width as i64 - 1) as usize;
                value += field[row * width + place] * weight;
            }
            horizontal[row * width + column] = value;
        }
    }
    let mut vertical = vec![0.0f64; width * height];
    for row in 0..height {
        for column in 0..width {
            let mut value = 0.0;
            for (step, weight) in weights.iter().enumerate() {
                let offset = step as i64 - reach;
                let place = (row as i64 + offset).clamp(0, height as i64 - 1) as usize;
                value += horizontal[place * width + column] * weight;
            }
            vertical[row * width + column] = value;
        }
    }
    field.copy_from_slice(&vertical);
}

// ---------------------------------------------------------------------------
// Glyphs
// ---------------------------------------------------------------------------

/// The shape of a glyph.
#[derive(Clone, Debug, PartialEq)]
pub enum GlyphCoverage {
    /// A picture of the glyph, one share of the full scale for each pixel.
    Bitmap {
        /// The width of the picture in pixels.
        width: u32,
        /// The height of the picture in pixels.
        height: u32,
        /// The share of each pixel the glyph covers, row by row.
        data: Vec<f64>,
    },
    /// The distance from the edge of the glyph, held for each pixel: the
    /// distance is positive inside the glyph and negative outside it.
    Distance {
        /// The width of the field in pixels.
        width: u32,
        /// The height of the field in pixels.
        height: u32,
        /// The distance from the edge of the glyph, held for each pixel, row
        /// by row.
        data: Vec<f64>,
        /// The distance the field runs over around the edge of the glyph.
        spread: f64,
    },
}

/// A letter of a font.
#[derive(Clone, Debug, PartialEq)]
pub struct Glyph {
    /// The distance the letter moves the pen along.
    pub advance: f64,
    /// The distance from the line the letter stands on to the top of it.
    pub ascent: f64,
    /// The distance from the line the letter stands on to the bottom of it.
    pub descent: f64,
    /// The shape of the letter.
    pub coverage: GlyphCoverage,
}

impl Glyph {
    /// The letter of the given shape.
    pub fn new(advance: f64, ascent: f64, descent: f64, coverage: GlyphCoverage) -> Glyph {
        Glyph {
            advance,
            ascent,
            descent,
            coverage,
        }
    }
}

/// A set of letters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Font {
    /// The letters of the font, by the character they stand for.
    pub glyphs: BTreeMap<char, Glyph>,
}

impl Font {
    /// The font with no letters in it.
    pub fn new() -> Font {
        Font {
            glyphs: BTreeMap::new(),
        }
    }

    /// The letter that stands for the given character.
    pub fn insert(&mut self, character: char, glyph: Glyph) {
        self.glyphs.insert(character, glyph);
    }
}

/// A set of fonts, by the name a template calls them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FontBook {
    fonts: BTreeMap<String, Font>,
}

impl FontBook {
    /// The book with no fonts in it.
    pub fn new() -> FontBook {
        FontBook {
            fonts: BTreeMap::new(),
        }
    }

    /// The font of the given name.
    pub fn insert(&mut self, name: &str, font: Font) {
        self.fonts.insert(name.to_string(), font);
    }

    /// The font of the given name, if the book holds it.
    pub fn font(&self, name: &str) -> Option<&Font> {
        self.fonts.get(name)
    }
}

/// Where a line of text sits inside its box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlignment {
    /// The line sits against the left of the box.
    Left,
    /// The line sits in the middle of the box.
    Center,
    /// The line sits against the right of the box.
    Right,
}

/// Where a block of text sits inside its box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextBaseline {
    /// The block sits against the top of the box.
    Top,
    /// The block sits in the middle of the box.
    Middle,
    /// The block sits against the bottom of the box.
    Bottom,
}

/// The settings a block of text is laid out with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextLayout {
    /// Where a line sits inside the box.
    pub horizontal: TextAlignment,
    /// Where the block sits inside the box.
    pub vertical: TextBaseline,
    /// The scale the letters are drawn at.
    pub scale: f64,
    /// The distance between one letter and the next.
    pub tracking: f64,
    /// The distance between one line and the next.
    pub line_height: f64,
}

impl TextLayout {
    /// The settings of the given alignment, scale, tracking and line height.
    pub fn new(
        horizontal: TextAlignment,
        vertical: TextBaseline,
        scale: f64,
        tracking: f64,
        line_height: f64,
    ) -> TextLayout {
        TextLayout {
            horizontal,
            vertical,
            scale,
            tracking,
            line_height,
        }
    }
}

/// A letter that has been laid out and knows where it stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedGlyph {
    /// The character the letter stands for.
    pub character: char,
    /// The distance from the left edge of the picture to the left edge of the
    /// letter.
    pub x: f64,
    /// The distance from the top edge of the picture to the top edge of the
    /// letter.
    pub y: f64,
    /// The scale the letter is drawn at.
    pub scale: f64,
}

/// The letters of a line of text, and where each of them stands.
pub fn layout_text(font: &Font, text: &str, area: Rect, layout: &TextLayout) -> Vec<PlacedGlyph> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut placed: Vec<PlacedGlyph> = Vec::new();
    let block_height = lines.len() as f64 * layout.line_height;
    let mut top = match layout.vertical {
        TextBaseline::Top => area.y,
        TextBaseline::Middle => area.y + (area.height - block_height) / 2.0,
        TextBaseline::Bottom => area.bottom() - block_height,
    };
    for line in lines {
        let width = measure_line(font, line, layout);
        let mut pen = match layout.horizontal {
            TextAlignment::Left => area.x,
            TextAlignment::Center => area.x + (area.width - width) / 2.0,
            TextAlignment::Right => area.right() - width,
        };
        let mut placed_in_line = false;
        for character in line.chars() {
            if let Some(glyph) = font.glyphs.get(&character) {
                if placed_in_line {
                    // The distance between one letter and the next.
                    pen += layout.tracking;
                }
                placed.push(PlacedGlyph {
                    character,
                    x: pen,
                    y: top,
                    scale: layout.scale,
                });
                pen += glyph.advance * layout.scale;
                placed_in_line = true;
            }
        }
        top += layout.line_height;
    }
    placed
}

/// The width a line of text takes.
fn measure_line(font: &Font, line: &str, layout: &TextLayout) -> f64 {
    let mut width = 0.0;
    let mut letters = 0usize;
    for character in line.chars() {
        if let Some(glyph) = font.glyphs.get(&character) {
            width += glyph.advance * layout.scale;
            letters += 1;
        }
    }
    if letters > 0 {
        width += layout.tracking * (letters - 1) as f64;
    }
    width
}

/// A letter drawn onto a picture.
fn draw_glyph(
    surface: &mut Surface,
    glyph: &Glyph,
    x: f64,
    y: f64,
    scale: f64,
    color: Color,
) {
    let (width, height, data, spread) = match &glyph.coverage {
        GlyphCoverage::Bitmap { width, height, data } => (*width, *height, data, None),
        GlyphCoverage::Distance {
            width,
            height,
            data,
            spread,
        } => (*width, *height, data, Some(*spread)),
    };
    if width == 0 || height == 0 || data.is_empty() {
        return;
    }
    let box_width = f64::from(width) * scale;
    let box_height = f64::from(height) * scale;
    let first_x = x.floor() as i64;
    let first_y = y.floor() as i64;
    let last_x = (x + box_width).ceil() as i64;
    let last_y = (y + box_height).ceil() as i64;
    for row in first_y..last_y {
        if row < 0 || row >= i64::from(surface.height) {
            continue;
        }
        for column in first_x..last_x {
            if column < 0 || column >= i64::from(surface.width) {
                continue;
            }
            // The middle of the pixel, measured in the letter's own cells:
            // the middle of a cell stands at the cell's own place.
            let place_x = (column as f64 + 0.5 - x) / scale;
            let place_y = (row as f64 + 0.5 - y) / scale;
            let value = sample_field(data, width, height, place_x, place_y);
            let coverage = match spread {
                Some(field) => {
                    if field > 0.0 {
                        (0.5 + value / field).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                }
                None => value.clamp(0.0, 1.0),
            };
            if coverage <= 0.0 {
                continue;
            }
            let source = Pixel::from_color_scaled(color, coverage);
            surface.blend(column as u32, row as u32, source);
        }
    }
}

/// The value of a field at the given place, taken between the values that
/// surround it.
fn sample_field(data: &[f64], width: u32, height: u32, x: f64, y: f64) -> f64 {
    let width = i64::from(width);
    let height = i64::from(height);
    if width <= 0 || height <= 0 {
        return 0.0;
    }
    let place_x = x - 0.5;
    let place_y = y - 0.5;
    let column = place_x.floor() as i64;
    let row = place_y.floor() as i64;
    let along = place_x - column as f64;
    let down = place_y - row as f64;
    let at = |left: i64, top: i64| -> f64 {
        let column = left.clamp(0, width - 1) as usize;
        let row = top.clamp(0, height - 1) as usize;
        data[row * width as usize + column]
    };
    let first = at(column, row);
    let second = at(column + 1, row);
    let third = at(column, row + 1);
    let fourth = at(column + 1, row + 1);
    let top = first + (second - first) * along;
    let bottom = third + (fourth - third) * along;
    top + (bottom - top) * down
}

// ---------------------------------------------------------------------------
// The template
// ---------------------------------------------------------------------------

/// The shape a layer draws.
#[derive(Clone, Debug, PartialEq)]
pub enum ShapeSpec {
    /// A rectangle.
    Rectangle(Rect),
    /// A rectangle whose corners are rounded.
    RoundedRectangle {
        /// The rectangle.
        rect: Rect,
        /// The radius of the corners.
        radius: f64,
    },
    /// An ellipse.
    Ellipse {
        /// The centre of the ellipse.
        center: Point,
        /// The distance from the centre to the edge of the ellipse along each
        /// axis.
        radii: Point,
    },
    /// A shape of straight sides.
    Polygon(Vec<Point>),
    /// A shape of curves.
    Bezier(Vec<BezierSegment>),
}

impl ShapeSpec {
    /// The path of the shape, drawn to the given settings.
    pub fn path(&self, options: &RenderOptions) -> Path {
        match self {
            ShapeSpec::Rectangle(rect) => Path::rectangle(*rect),
            ShapeSpec::RoundedRectangle { rect, radius } => {
                Path::rounded_rectangle(*rect, *radius, options.tolerance)
            }
            ShapeSpec::Ellipse { center, radii } => {
                Path::ellipse(*center, *radii, options.tolerance)
            }
            ShapeSpec::Polygon(points) => Path::polygon(points.clone()),
            ShapeSpec::Bezier(segments) => Path::bezier(segments, options.flatness),
        }
    }
}

/// A layer that draws a shape.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeLayer {
    /// The shape the layer draws.
    pub shape: ShapeSpec,
    /// The paint the shape is filled with.
    pub fill: Option<Paint>,
    /// The line drawn along the edge of the shape.
    pub stroke: Option<Stroke>,
    /// The shadow the shape casts.
    pub shadow: Option<Shadow>,
    /// The opacity of the whole layer.
    pub opacity: f64,
}

/// A layer that draws text.
#[derive(Clone, Debug, PartialEq)]
pub struct TextLayer {
    /// The text the layer draws, which may name the parameters it is built
    /// from.
    pub text: String,
    /// The name of the font the text is drawn in.
    pub font: String,
    /// The box the text is laid out in.
    pub area: Rect,
    /// The settings the text is laid out with.
    pub layout: TextLayout,
    /// The colour of the text.
    pub color: Color,
    /// The opacity of the layer.
    pub opacity: f64,
}

/// A layer that draws other layers.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupLayer {
    /// The layers the group draws, in the order they are drawn.
    pub children: Vec<Layer>,
    /// The opacity of the whole group.
    pub opacity: f64,
}

/// A layer of a template.
#[derive(Clone, Debug, PartialEq)]
pub enum Layer {
    /// A layer that draws a shape.
    Shape(ShapeLayer),
    /// A layer that draws text.
    Text(TextLayer),
    /// A layer that draws other layers.
    Group(GroupLayer),
}

/// A title template: the layers of a title and the parameters it is built
/// from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Template {
    /// The name of the template.
    pub name: String,
    /// The width of the picture the template draws into.
    pub width: u32,
    /// The height of the picture the template draws into.
    pub height: u32,
    /// The parameters the template is built from, with the value each one
    /// takes when nothing else is given for it.
    pub parameters: BTreeMap<String, String>,
    /// The layers of the template, in the order they are drawn.
    pub layers: Vec<Layer>,
}

impl Template {
    /// The template as a document.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "format": FORMAT,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "parameters": self
                .parameters
                .iter()
                .map(|(key, value)| (key.clone(), serde_json::Value::String(value.clone())))
                .collect::<serde_json::Map<String, serde_json::Value>>(),
            "layers": self.layers.iter().map(layer_to_json).collect::<Vec<serde_json::Value>>(),
        })
    }

    /// The template as a document, written out in the readable form.
    pub fn to_json_string(&self) -> R<String> {
        serde_json::to_string_pretty(&self.to_json())
            .map_err(|error| format!("motion_graphics: the template cannot be written out: {error}"))
    }

    /// The template of a document.
    pub fn from_json(value: &serde_json::Value) -> R<Template> {
        let object = value
            .as_object()
            .ok_or_else(|| "motion_graphics: a template is a document of named parts".to_string())?;
        let format = object
            .get("format")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "motion_graphics: the template declares no format".to_string())?;
        if format != FORMAT {
            return Err(format!(
                "motion_graphics: the document declares the format {format}, not {FORMAT}"
            ));
        }
        let name = object
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string();
        let width = json_u32(object.get("width"), "width")?;
        let height = json_u32(object.get("height"), "height")?;
        let mut parameters = BTreeMap::new();
        if let Some(values) = object.get("parameters") {
            let values = values.as_object().ok_or_else(|| {
                "motion_graphics: the parameters of a template are named parts".to_string()
            })?;
            for (key, value) in values {
                let text = value.as_str().ok_or_else(|| {
                    format!("motion_graphics: the parameter {key} does not hold text")
                })?;
                parameters.insert(key.clone(), text.to_string());
            }
        }
        let mut layers = Vec::new();
        if let Some(list) = object.get("layers") {
            let list = list.as_array().ok_or_else(|| {
                "motion_graphics: the layers of a template are a list".to_string()
            })?;
            for (index, layer) in list.iter().enumerate() {
                layers.push(layer_from_json(layer, &format!("layers[{index}]"))?);
            }
        }
        Ok(Template {
            name,
            width,
            height,
            parameters,
            layers,
        })
    }

    /// The template of a document written out in text.
    pub fn from_json_str(text: &str) -> R<Template> {
        let value = serde_json::from_str(text)
            .map_err(|error| format!("motion_graphics: the document is not readable: {error}"))?;
        Template::from_json(&value)
    }

    /// The parameters of the template, with the given values laid over the
    /// ones the template carries.
    ///
    /// A parameter the template names and the caller does not give a value
    /// for is an error, because a title that stands for a value that was
    /// never filled in is not the title the operator asked for.
    pub fn resolved_parameters(
        &self,
        given: &BTreeMap<String, String>,
    ) -> R<BTreeMap<String, String>> {
        for key in given.keys() {
            if !self.parameters.contains_key(key) {
                return Err(format!(
                    "motion_graphics: the parameter {key} is given a value, but the template does not name it"
                ));
            }
        }
        let mut resolved = self.parameters.clone();
        for (key, value) in given {
            resolved.insert(key.clone(), value.clone());
        }
        Ok(resolved)
    }
}

/// The document of a layer.
fn layer_to_json(layer: &Layer) -> serde_json::Value {
    match layer {
        Layer::Shape(shape) => {
            let mut object = serde_json::Map::new();
            object.insert("kind".to_string(), serde_json::Value::String("shape".to_string()));
            object.insert("shape".to_string(), shape_spec_to_json(&shape.shape));
            if let Some(fill) = &shape.fill {
                object.insert("fill".to_string(), paint_to_json(fill));
            }
            if let Some(stroke) = &shape.stroke {
                object.insert("stroke".to_string(), stroke_to_json(stroke));
            }
            if let Some(shadow) = &shape.shadow {
                object.insert("shadow".to_string(), shadow_to_json(shadow));
            }
            object.insert("opacity".to_string(), json_number(shape.opacity));
            serde_json::Value::Object(object)
        }
        Layer::Text(text) => {
            let mut object = serde_json::Map::new();
            object.insert("kind".to_string(), serde_json::Value::String("text".to_string()));
            object.insert("text".to_string(), serde_json::Value::String(text.text.clone()));
            object.insert("font".to_string(), serde_json::Value::String(text.font.clone()));
            object.insert("area".to_string(), rect_to_json(text.area));
            object.insert(
                "horizontal".to_string(),
                serde_json::Value::String(alignment_name(text.layout.horizontal).to_string()),
            );
            object.insert(
                "vertical".to_string(),
                serde_json::Value::String(baseline_name(text.layout.vertical).to_string()),
            );
            object.insert("scale".to_string(), json_number(text.layout.scale));
            object.insert("tracking".to_string(), json_number(text.layout.tracking));
            object.insert("line_height".to_string(), json_number(text.layout.line_height));
            object.insert("color".to_string(), color_to_json(text.color));
            object.insert("opacity".to_string(), json_number(text.opacity));
            serde_json::Value::Object(object)
        }
        Layer::Group(group) => {
            let mut object = serde_json::Map::new();
            object.insert("kind".to_string(), serde_json::Value::String("group".to_string()));
            object.insert("opacity".to_string(), json_number(group.opacity));
            object.insert(
                "layers".to_string(),
                serde_json::Value::Array(group.children.iter().map(layer_to_json).collect()),
            );
            serde_json::Value::Object(object)
        }
    }
}

/// The document of a shape.
fn shape_spec_to_json(shape: &ShapeSpec) -> serde_json::Value {
    match shape {
        ShapeSpec::Rectangle(rect) => serde_json::json!({
            "kind": "rectangle",
            "rect": rect_to_json(*rect),
        }),
        ShapeSpec::RoundedRectangle { rect, radius } => serde_json::json!({
            "kind": "rounded_rectangle",
            "rect": rect_to_json(*rect),
            "radius": json_number(*radius),
        }),
        ShapeSpec::Ellipse { center, radii } => serde_json::json!({
            "kind": "ellipse",
            "center": point_to_json(*center),
            "radii": point_to_json(*radii),
        }),
        ShapeSpec::Polygon(points) => serde_json::json!({
            "kind": "polygon",
            "points": points.iter().map(|point| point_to_json(*point)).collect::<Vec<serde_json::Value>>(),
        }),
        ShapeSpec::Bezier(segments) => serde_json::json!({
            "kind": "bezier",
            "segments": segments
                .iter()
                .map(|segment| serde_json::json!([
                    point_to_json(segment.start),
                    point_to_json(segment.control_a),
                    point_to_json(segment.control_b),
                    point_to_json(segment.end),
                ]))
                .collect::<Vec<serde_json::Value>>(),
        }),
    }
}

/// The document of a paint.
fn paint_to_json(paint: &Paint) -> serde_json::Value {
    match paint {
        Paint::Solid(color) => serde_json::json!({
            "kind": "solid",
            "color": color_to_json(*color),
        }),
        Paint::Linear(gradient) => serde_json::json!({
            "kind": "linear",
            "start": point_to_json(gradient.start),
            "end": point_to_json(gradient.end),
            "stops": gradient.stops.iter().map(stop_to_json).collect::<Vec<serde_json::Value>>(),
        }),
        Paint::Radial(gradient) => serde_json::json!({
            "kind": "radial",
            "center": point_to_json(gradient.center),
            "radius": json_number(gradient.radius),
            "stops": gradient.stops.iter().map(stop_to_json).collect::<Vec<serde_json::Value>>(),
        }),
    }
}

/// The document of a stop of a gradient.
fn stop_to_json(stop: &GradientStop) -> serde_json::Value {
    serde_json::json!({
        "offset": json_number(stop.offset),
        "color": color_to_json(stop.color),
    })
}

/// The document of a stroke.
fn stroke_to_json(stroke: &Stroke) -> serde_json::Value {
    serde_json::json!({
        "width": json_number(stroke.width),
        "join": match stroke.join {
            Join::Round => "round",
            Join::Bevel => "bevel",
        },
        "tolerance": json_number(stroke.tolerance),
        "paint": paint_to_json(&stroke.paint),
    })
}

/// The document of a shadow.
fn shadow_to_json(shadow: &Shadow) -> serde_json::Value {
    serde_json::json!({
        "offset": point_to_json(shadow.offset),
        "sigma": json_number(shadow.sigma),
        "support": json_number(shadow.support),
        "color": color_to_json(shadow.color),
    })
}

/// The document of a colour.
///
/// The channels of a colour are held at 16-bit precision, and the document
/// carries them at that precision, so a colour survives a trip through a
/// document unchanged.
fn color_to_json(color: Color) -> serde_json::Value {
    serde_json::json!([color.r, color.g, color.b, color.a])
}

/// The document of a point.
fn point_to_json(point: Point) -> serde_json::Value {
    serde_json::json!([json_number(point.x), json_number(point.y)])
}

/// The document of a rectangle.
fn rect_to_json(rect: Rect) -> serde_json::Value {
    serde_json::json!([
        json_number(rect.x),
        json_number(rect.y),
        json_number(rect.width),
        json_number(rect.height),
    ])
}

/// The number of a value, written as a plain number.
fn json_number(value: f64) -> serde_json::Value {
    serde_json::Number::from_f64(value)
        .map(serde_json::Value::Number)
        .unwrap_or(serde_json::Value::Null)
}

/// The layer of a document.
fn layer_from_json(value: &serde_json::Value, path: &str) -> R<Layer> {
    let object = value.as_object().ok_or_else(|| {
        format!("motion_graphics: the layer at {path} is not a document of named parts")
    })?;
    let kind = object
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("motion_graphics: the layer at {path} names no kind"))?;
    match kind {
        "shape" => {
            let shape = object
                .get("shape")
                .ok_or_else(|| format!("motion_graphics: the layer at {path} names no shape"))?;
            let fill = match object.get("fill") {
                Some(value) => Some(paint_from_json(value, &format!("{path}.fill"))?),
                None => None,
            };
            let stroke = match object.get("stroke") {
                Some(value) => Some(stroke_from_json(value, &format!("{path}.stroke"))?),
                None => None,
            };
            let shadow = match object.get("shadow") {
                Some(value) => Some(shadow_from_json(value, &format!("{path}.shadow"))?),
                None => None,
            };
            Ok(Layer::Shape(ShapeLayer {
                shape: shape_spec_from_json(shape, &format!("{path}.shape"))?,
                fill,
                stroke,
                shadow,
                opacity: optional_number(object.get("opacity"), &format!("{path}.opacity"), 1.0)?,
            }))
        }
        "text" => {
            let text = object
                .get("text")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("motion_graphics: the layer at {path} holds no text"))?;
            let font = object
                .get("font")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("motion_graphics: the layer at {path} names no font"))?;
            let area = match object.get("area") {
                Some(value) => rect_from_json(value, &format!("{path}.area"))?,
                None => Rect::default(),
            };
            let horizontal = match object.get("horizontal").and_then(serde_json::Value::as_str) {
                Some("left") => TextAlignment::Left,
                Some("center") => TextAlignment::Center,
                Some("right") => TextAlignment::Right,
                Some(other) => {
                    return Err(format!(
                        "motion_graphics: the layer at {path} holds the alignment {other}, which is not one"
                    ))
                }
                None => TextAlignment::Left,
            };
            let vertical = match object.get("vertical").and_then(serde_json::Value::as_str) {
                Some("top") => TextBaseline::Top,
                Some("middle") => TextBaseline::Middle,
                Some("bottom") => TextBaseline::Bottom,
                Some(other) => {
                    return Err(format!(
                        "motion_graphics: the layer at {path} holds the baseline {other}, which is not one"
                    ))
                }
                None => TextBaseline::Top,
            };
            Ok(Layer::Text(TextLayer {
                text: text.to_string(),
                font: font.to_string(),
                area,
                layout: TextLayout {
                    horizontal,
                    vertical,
                    scale: optional_number(object.get("scale"), &format!("{path}.scale"), 1.0)?,
                    tracking: optional_number(
                        object.get("tracking"),
                        &format!("{path}.tracking"),
                        0.0,
                    )?,
                    line_height: optional_number(
                        object.get("line_height"),
                        &format!("{path}.line_height"),
                        0.0,
                    )?,
                },
                color: match object.get("color") {
                    Some(value) => color_from_json(value, &format!("{path}.color"))?,
                    None => Color::rgb(65535, 65535, 65535),
                },
                opacity: optional_number(object.get("opacity"), &format!("{path}.opacity"), 1.0)?,
            }))
        }
        "group" => {
            let mut children = Vec::new();
            if let Some(list) = object.get("layers") {
                let list = list.as_array().ok_or_else(|| {
                    format!("motion_graphics: the layers of the group at {path} are not a list")
                })?;
                for (index, child) in list.iter().enumerate() {
                    children.push(layer_from_json(child, &format!("{path}.layers[{index}]"))?);
                }
            }
            Ok(Layer::Group(GroupLayer {
                children,
                opacity: optional_number(object.get("opacity"), &format!("{path}.opacity"), 1.0)?,
            }))
        }
        other => Err(format!(
            "motion_graphics: the layer at {path} is of the kind {other}, which is not one"
        )),
    }
}

/// The shape of a document.
fn shape_spec_from_json(value: &serde_json::Value, path: &str) -> R<ShapeSpec> {
    let object = value.as_object().ok_or_else(|| {
        format!("motion_graphics: the shape at {path} is not a document of named parts")
    })?;
    let kind = object
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("motion_graphics: the shape at {path} names no kind"))?;
    match kind {
        "rectangle" => Ok(ShapeSpec::Rectangle(rect_from_json(
            object
                .get("rect")
                .ok_or_else(|| format!("motion_graphics: the shape at {path} names no rectangle"))?,
            &format!("{path}.rect"),
        )?)),
        "rounded_rectangle" => Ok(ShapeSpec::RoundedRectangle {
            rect: rect_from_json(
                object
                    .get("rect")
                    .ok_or_else(|| format!("motion_graphics: the shape at {path} names no rectangle"))?,
                &format!("{path}.rect"),
            )?,
            radius: number_field(object.get("radius"), &format!("{path}.radius"))?,
        }),
        "ellipse" => Ok(ShapeSpec::Ellipse {
            center: point_from_json(
                object
                    .get("center")
                    .ok_or_else(|| format!("motion_graphics: the shape at {path} names no centre"))?,
                &format!("{path}.center"),
            )?,
            radii: point_from_json(
                object
                    .get("radii")
                    .ok_or_else(|| format!("motion_graphics: the shape at {path} names no radii"))?,
                &format!("{path}.radii"),
            )?,
        }),
        "polygon" => {
            let points = object
                .get("points")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| format!("motion_graphics: the shape at {path} names no points"))?;
            let mut read = Vec::new();
            for (index, point) in points.iter().enumerate() {
                read.push(point_from_json(point, &format!("{path}.points[{index}]"))?);
            }
            Ok(ShapeSpec::Polygon(read))
        }
        "bezier" => {
            let segments = object
                .get("segments")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| format!("motion_graphics: the shape at {path} names no segments"))?;
            let mut read = Vec::new();
            for (index, segment) in segments.iter().enumerate() {
                let controls = segment.as_array().ok_or_else(|| {
                    format!("motion_graphics: the segment at {path}.segments[{index}] is not a list")
                })?;
                if controls.len() != 4 {
                    return Err(format!(
                        "motion_graphics: the segment at {path}.segments[{index}] holds {} points, not four",
                        controls.len()
                    ));
                }
                let mut points = Vec::new();
                for (place, control) in controls.iter().enumerate() {
                    points.push(point_from_json(
                        control,
                        &format!("{path}.segments[{index}][{place}]"),
                    )?);
                }
                read.push(BezierSegment::new(points[0], points[1], points[2], points[3]));
            }
            Ok(ShapeSpec::Bezier(read))
        }
        other => Err(format!(
            "motion_graphics: the shape at {path} is of the kind {other}, which is not one"
        )),
    }
}

/// The paint of a document.
fn paint_from_json(value: &serde_json::Value, path: &str) -> R<Paint> {
    let object = value.as_object().ok_or_else(|| {
        format!("motion_graphics: the paint at {path} is not a document of named parts")
    })?;
    let kind = object
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("motion_graphics: the paint at {path} names no kind"))?;
    match kind {
        "solid" => Ok(Paint::Solid(color_from_json(
            object
                .get("color")
                .ok_or_else(|| format!("motion_graphics: the paint at {path} names no colour"))?,
            &format!("{path}.color"),
        )?)),
        "linear" => Ok(Paint::Linear(LinearGradient {
            start: point_from_json(
                object
                    .get("start")
                    .ok_or_else(|| format!("motion_graphics: the paint at {path} names no start"))?,
                &format!("{path}.start"),
            )?,
            end: point_from_json(
                object
                    .get("end")
                    .ok_or_else(|| format!("motion_graphics: the paint at {path} names no end"))?,
                &format!("{path}.end"),
            )?,
            stops: stops_from_json(object.get("stops"), &format!("{path}.stops"))?,
        })),
        "radial" => Ok(Paint::Radial(RadialGradient {
            center: point_from_json(
                object
                    .get("center")
                    .ok_or_else(|| format!("motion_graphics: the paint at {path} names no centre"))?,
                &format!("{path}.center"),
            )?,
            radius: number_field(object.get("radius"), &format!("{path}.radius"))?,
            stops: stops_from_json(object.get("stops"), &format!("{path}.stops"))?,
        })),
        other => Err(format!(
            "motion_graphics: the paint at {path} is of the kind {other}, which is not one"
        )),
    }
}

/// The stops of a gradient.
fn stops_from_json(value: Option<&serde_json::Value>, path: &str) -> R<Vec<GradientStop>> {
    let list = match value {
        Some(value) => value.as_array().ok_or_else(|| {
            format!("motion_graphics: the stops at {path} are not a list")
        })?,
        None => return Ok(Vec::new()),
    };
    let mut stops = Vec::new();
    for (index, stop) in list.iter().enumerate() {
        let object = stop.as_object().ok_or_else(|| {
            format!("motion_graphics: the stop at {path}[{index}] is not a document of named parts")
        })?;
        stops.push(GradientStop {
            offset: number_field(object.get("offset"), &format!("{path}[{index}].offset"))?,
            color: color_from_json(
                object
                    .get("color")
                    .ok_or_else(|| format!("motion_graphics: the stop at {path}[{index}] names no colour"))?,
                &format!("{path}[{index}].color"),
            )?,
        });
    }
    Ok(stops)
}

/// The stroke of a document.
fn stroke_from_json(value: &serde_json::Value, path: &str) -> R<Stroke> {
    let object = value.as_object().ok_or_else(|| {
        format!("motion_graphics: the stroke at {path} is not a document of named parts")
    })?;
    let join = match object.get("join").and_then(serde_json::Value::as_str) {
        Some("round") | None => Join::Round,
        Some("bevel") => Join::Bevel,
        Some(other) => {
            return Err(format!(
                "motion_graphics: the stroke at {path} holds the join {other}, which is not one"
            ))
        }
    };
    Ok(Stroke {
        width: number_field(object.get("width"), &format!("{path}.width"))?,
        paint: paint_from_json(
            object
                .get("paint")
                .ok_or_else(|| format!("motion_graphics: the stroke at {path} names no paint"))?,
            &format!("{path}.paint"),
        )?,
        join,
        tolerance: number_field(object.get("tolerance"), &format!("{path}.tolerance"))?,
    })
}

/// The shadow of a document.
fn shadow_from_json(value: &serde_json::Value, path: &str) -> R<Shadow> {
    let object = value.as_object().ok_or_else(|| {
        format!("motion_graphics: the shadow at {path} is not a document of named parts")
    })?;
    Ok(Shadow {
        offset: point_from_json(
            object
                .get("offset")
                .ok_or_else(|| format!("motion_graphics: the shadow at {path} names no offset"))?,
            &format!("{path}.offset"),
        )?,
        sigma: number_field(object.get("sigma"), &format!("{path}.sigma"))?,
        support: number_field(object.get("support"), &format!("{path}.support"))?,
        color: color_from_json(
            object
                .get("color")
                .ok_or_else(|| format!("motion_graphics: the shadow at {path} names no colour"))?,
            &format!("{path}.color"),
        )?,
    })
}

/// The colour of a document.
///
/// The four shares of a colour are held at 16-bit precision.
fn color_from_json(value: &serde_json::Value, path: &str) -> R<Color> {
    let list = value.as_array().ok_or_else(|| {
        format!("motion_graphics: the colour at {path} is not a list of four shares")
    })?;
    if list.len() != 4 {
        return Err(format!(
            "motion_graphics: the colour at {path} holds {} shares, not four",
            list.len()
        ));
    }
    let mut shares = [0u16; 4];
    for (index, share) in list.iter().enumerate() {
        let value = share.as_u64().ok_or_else(|| {
            format!("motion_graphics: the colour at {path} holds a share that is not a whole number")
        })?;
        if value > 65535 {
            return Err(format!(
                "motion_graphics: the share at {path}[{index}] is {value}, which is outside the range of a 16-bit channel"
            ));
        }
        shares[index] = value as u16;
    }
    Ok(Color::new(shares[0], shares[1], shares[2], shares[3]))
}

/// The point of a document.
fn point_from_json(value: &serde_json::Value, path: &str) -> R<Point> {
    let list = value.as_array().ok_or_else(|| {
        format!("motion_graphics: the point at {path} is not a list of two places")
    })?;
    if list.len() != 2 {
        return Err(format!(
            "motion_graphics: the point at {path} holds {} places, not two",
            list.len()
        ));
    }
    Ok(Point::new(
        number_at(&list[0], &format!("{path}[0]"))?,
        number_at(&list[1], &format!("{path}[1]"))?,
    ))
}

/// The rectangle of a document.
fn rect_from_json(value: &serde_json::Value, path: &str) -> R<Rect> {
    let list = value.as_array().ok_or_else(|| {
        format!("motion_graphics: the rectangle at {path} is not a list of four places")
    })?;
    if list.len() != 4 {
        return Err(format!(
            "motion_graphics: the rectangle at {path} holds {} places, not four",
            list.len()
        ));
    }
    Ok(Rect::new(
        number_at(&list[0], &format!("{path}[0]"))?,
        number_at(&list[1], &format!("{path}[1]"))?,
        number_at(&list[2], &format!("{path}[2]"))?,
        number_at(&list[3], &format!("{path}[3]"))?,
    ))
}

/// The number a document holds.
fn number_at(value: &serde_json::Value, path: &str) -> R<f64> {
    value
        .as_f64()
        .ok_or_else(|| format!("motion_graphics: the number at {path} is not a number"))
}

/// The number a document holds, or the given number when it holds none.
fn optional_number(value: Option<&serde_json::Value>, path: &str, fallback: f64) -> R<f64> {
    match value {
        Some(value) => number_at(value, path),
        None => Ok(fallback),
    }
}

/// The number a document must hold.
fn number_field(value: Option<&serde_json::Value>, path: &str) -> R<f64> {
    match value {
        Some(value) => number_at(value, path),
        None => Err(format!("motion_graphics: the number at {path} is missing")),
    }
}

/// The number a document holds, which must be a whole number of pixels.
fn json_u32(value: Option<&serde_json::Value>, path: &str) -> R<u32> {
    let number = number_field(value, path)?;
    if number < 0.0 || number > f64::from(u32::MAX) {
        return Err(format!(
            "motion_graphics: the number at {path} is {number}, which is outside the range of a whole number of pixels"
        ));
    }
    Ok(number.round() as u32)
}

/// The name of an alignment.
fn alignment_name(alignment: TextAlignment) -> &'static str {
    match alignment {
        TextAlignment::Left => "left",
        TextAlignment::Center => "center",
        TextAlignment::Right => "right",
    }
}

/// The name of a baseline.
fn baseline_name(baseline: TextBaseline) -> &'static str {
    match baseline {
        TextBaseline::Top => "top",
        TextBaseline::Middle => "middle",
        TextBaseline::Bottom => "bottom",
    }
}

// ---------------------------------------------------------------------------
// Rendering a template
// ---------------------------------------------------------------------------

/// The picture a template draws into.
///
/// The layers are drawn side by side: each of them is drawn onto a picture
/// of its own and the pictures are laid over one another in the order the
/// template gives them. The work of the layers is taken up as the threads
/// come to it, so no layer waits for another and none is left behind. The
/// picture that comes out is the picture the layers would have drawn onto
/// one picture in order, because a layer is laid over the picture beneath
/// it one pixel at a time and the order of the layers is kept.
pub fn render_template(
    template: &Template,
    fonts: &FontBook,
    options: &RenderOptions,
    given: &BTreeMap<String, String>,
) -> R<Surface> {
    let parameters = template.resolved_parameters(given)?;
    let mut surface = Surface::new(template.width, template.height)?;
    let layers = &template.layers;
    if layers.len() <= 1 {
        for layer in layers {
            draw_layer(&mut surface, layer, fonts, options, &parameters, 1.0)?;
        }
        return Ok(surface);
    }
    // Every layer is drawn onto a picture of its own. The layers are taken
    // up as the threads come to them, so the work is shared over every core
    // the machine has and no layer is drawn twice.
    let count = layers.len();
    let workers = std::thread::available_parallelism()
        .map(|places| places.get())
        .unwrap_or(1)
        .min(count);
    let drawn = Mutex::new((0..count).map(|_| None).collect::<Vec<Option<R<Surface>>>>());
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= count {
                    break;
                }
                let mut picture = match Surface::new(template.width, template.height) {
                    Ok(picture) => picture,
                    // The size of the template was proved sound above, so
                    // this can only be the same refusal.
                    Err(error) => {
                        if let Ok(mut slot) = drawn.lock() {
                            slot[index] = Some(Err(error));
                        }
                        continue;
                    }
                };
                let outcome =
                    draw_layer(&mut picture, &layers[index], fonts, options, &parameters, 1.0);
                if let Ok(mut slot) = drawn.lock() {
                    slot[index] = Some(outcome.map(|()| picture));
                }
            });
        }
    });
    // The pictures are laid over one another in the order of the layers.
    let drawn = drawn.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    for outcome in drawn {
        let layer = outcome.ok_or_else(|| {
            "motion_graphics: a layer of the template was never drawn".to_string()
        })??;
        for (row, row_pixels) in layer.pixels().chunks(template.width as usize).enumerate() {
            for (column, pixel) in row_pixels.iter().enumerate() {
                if pixel.a == 0 {
                    continue;
                }
                surface.blend(column as u32, row as u32, *pixel);
            }
        }
    }
    Ok(surface)
}

/// A layer drawn onto a picture.
fn draw_layer(
    surface: &mut Surface,
    layer: &Layer,
    fonts: &FontBook,
    options: &RenderOptions,
    parameters: &BTreeMap<String, String>,
    opacity: f64,
) -> R<()> {
    let opacity = opacity.clamp(0.0, 1.0);
    match layer {
        Layer::Shape(shape) => {
            let path = shape.shape.path(options);
            let mut painter = Painter::new(surface, options);
            if let Some(fill) = &shape.fill {
                let paint = fill.with_opacity(opacity * shape.opacity);
                if let Some(shadow) = &shape.shadow {
                    let mut shadow = shadow.clone();
                    shadow.color = shadow.color.with_opacity(opacity * shape.opacity);
                    painter.fill_with_shadow(&path, &paint, FillRule::NonZero, Some(&shadow));
                } else {
                    painter.fill(&path, &paint, FillRule::NonZero);
                }
            } else if let Some(shadow) = &shape.shadow {
                let mut shadow = shadow.clone();
                shadow.color = shadow.color.with_opacity(opacity * shape.opacity);
                painter.fill_with_shadow(&path, &Paint::Solid(Color::new(0, 0, 0, 0)), FillRule::NonZero, Some(&shadow));
            }
            if let Some(stroke) = &shape.stroke {
                let mut stroke = stroke.clone();
                stroke.paint = stroke.paint.with_opacity(opacity * shape.opacity);
                painter.stroke(&path, &stroke, FillRule::NonZero);
            }
            Ok(())
        }
        Layer::Text(text) => {
            let font = fonts.font(&text.font).ok_or_else(|| {
                format!(
                    "motion_graphics: the template calls the font {}, which the book does not hold",
                    text.font
                )
            })?;
            let written = substitute(&text.text, parameters)?;
            // A letter the font does not hold cannot be drawn, and a title
            // that is quietly left out is not the title that was asked for.
            for character in written.chars() {
                if character.is_whitespace() {
                    continue;
                }
                if !font.glyphs.contains_key(&character) {
                    return Err(format!(
                        "motion_graphics: the font {} does not hold the letter {}",
                        text.font, character
                    ));
                }
            }
            let color = text.color.with_opacity(opacity * text.opacity);
            let mut painter = Painter::new(surface, options);
            painter.draw_text(font, &written, text.area, &text.layout, color);
            Ok(())
        }
        Layer::Group(group) => {
            for child in &group.children {
                draw_layer(
                    surface,
                    child,
                    fonts,
                    options,
                    parameters,
                    opacity * group.opacity,
                )?;
            }
            Ok(())
        }
    }
}

/// The text with the parameters it names laid into it.
///
/// A parameter the template names and the caller gave no value for is an
/// error, because a title that stands for a value that was never filled in
/// is not the title the operator asked for.
fn substitute(text: &str, parameters: &BTreeMap<String, String>) -> R<String> {
    let mut written = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        written.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let end = after.find("}}").ok_or_else(|| {
            "motion_graphics: the text holds a parameter that is never closed".to_string()
        })?;
        let name = &after[..end];
        let value = parameters.get(name).ok_or_else(|| {
            format!("motion_graphics: the text calls the parameter {name}, which has no value")
        })?;
        written.push_str(value);
        rest = &after[end + 2..];
    }
    written.push_str(rest);
    Ok(written)
}

// ---------------------------------------------------------------------------
// The module in writing
// ---------------------------------------------------------------------------

impl fmt::Display for Template {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the template {} at {} by {} with {} layers",
            self.name,
            self.width,
            self.height,
            self.layers.len()
        )
    }
}

// ---------------------------------------------------------------------------
// Font files
// ---------------------------------------------------------------------------

/// The number of cells one full em of a font file stands in when the letters
/// of the file are cut into cells.
///
/// A letter is cut at this one resolution whatever size it is later drawn
/// at: the cells stretch and shrink with the rest of the letter, so the
/// letters of one file keep the same proportion to one another and stand on
/// one line.
const CELLS_PER_EM: f64 = 64.0;

/// A TrueType or OpenType font file read into a set of letters.
///
/// The file is read whole: the offset table at its head, the tables the
/// offset table names - head, hhea, maxp, cmap, loca, glyf and hmtx - and
/// the letters the character map of the file holds. The outline of each
/// letter is cut into cells at the given flatness, the greatest distance a
/// straight piece of a curve may lie from the curve it stands for, and each
/// letter carries the advance, the ascent and the descent the file gives it.
/// Every letter of the file is cut into the one box, so that the letters
/// stand on one line. A file that is not a font, or that is missing a table
/// the letters cannot be cut without, is refused with a message that names
/// what is wrong.
pub fn read_font_file(file: &[u8], flatness: f64) -> R<Font> {
    if !(flatness > 0.0) {
        return Err(
            "motion_graphics: the flatness a curve is cut to must be greater than zero"
                .to_string(),
        );
    }
    FontFile::new(file)?.read(flatness)
}

/// A font file read from the given place into a set of letters.
pub fn load_font_file(place: &std::path::Path, flatness: f64) -> R<Font> {
    let file = std::fs::read(place).map_err(|error| {
        format!(
            "motion_graphics: the font file at {} could not be read: {error}",
            place.display()
        )
    })?;
    read_font_file(&file, flatness)
}

/// The bytes of a font file and the tables found in them.
struct FontFile<'a> {
    file: &'a [u8],
}

/// One table of a font file: the tag that names it and the bytes it holds.
struct Table<'a> {
    tag: [u8; 4],
    bytes: &'a [u8],
}

impl<'a> FontFile<'a> {
    fn new(file: &'a [u8]) -> R<FontFile<'a>> {
        if file.len() < 12 {
            return Err("motion_graphics: the file is too short to hold a font".to_string());
        }
        Ok(FontFile { file })
    }

    /// The place the offset table of the font sits at, following the header
    /// of a collection when the file holds more than one font. The first
    /// font of the collection is the one that is read.
    fn font_start(&self) -> R<usize> {
        match read_u32(self.file, 0)? {
            0x0001_0000 | 0x4F54_544F | 0x7472_7565 => Ok(0),
            0x7474_6366 => {
                let count = read_u32(self.file, 8)?;
                if count == 0 {
                    return Err(
                        "motion_graphics: the font file holds a collection with no font in it"
                            .to_string(),
                    );
                }
                Ok(read_u32(self.file, 12)? as usize)
            }
            other => Err(format!(
                "motion_graphics: the font file opens with {other:#010x}, which is not the head of a font"
            )),
        }
    }

    /// The tables the offset table of the font names.
    fn tables(&self, start: usize) -> R<Vec<Table<'a>>> {
        let count = read_u16(self.file, start + 4)? as usize;
        let mut tables = Vec::with_capacity(count);
        for index in 0..count {
            let record = start + 12 + index * 16;
            let mut tag = [0u8; 4];
            for (place, slot) in tag.iter_mut().enumerate() {
                *slot = read_u8(self.file, record + place)?;
            }
            let offset = read_u32(self.file, record + 8)? as usize;
            let length = read_u32(self.file, record + 12)? as usize;
            let end = offset
                .checked_add(length)
                .ok_or_else(|| "motion_graphics: a table of the font file holds a place past the end of the file".to_string())?;
            if end > self.file.len() {
                return Err(format!(
                    "motion_graphics: a table of the font file reaches to {end}, past the end of the file at {}",
                    self.file.len()
                ));
            }
            tables.push(Table {
                tag,
                bytes: &self.file[offset..end],
            });
        }
        Ok(tables)
    }

    /// The bytes of the table of the given tag, if the font holds it.
    fn table(&self, tables: &[Table<'a>], tag: &[u8; 4]) -> R<&[u8]> {
        for table in tables {
            if table.tag == *tag {
                return Ok(table.bytes);
            }
        }
        Err(format!(
            "motion_graphics: the font file holds no {} table",
            String::from_utf8_lossy(tag)
        ))
    }

    /// The letters of the font.
    fn read(&self, flatness: f64) -> R<Font> {
        let start = self.font_start()?;
        let tables = self.tables(start)?;

        // The head of the file: the size of one em and the way the index
        // table is written.
        let head = self.table(&tables, b"head")?;
        let units_per_em = read_u16(head, 18)?;
        if units_per_em == 0 {
            return Err(
                "motion_graphics: the head of the font file gives the em no size".to_string(),
            );
        }
        let index_format = read_i16(head, 50)?;
        if index_format != 0 && index_format != 1 {
            return Err(format!(
                "motion_graphics: the head of the font file gives the index table the form {index_format}, which is neither the short nor the long form"
            ));
        }

        // The vertical metrics of the font: where the letters stand on the
        // line and how far the index table reaches.
        let hhea = self.table(&tables, b"hhea")?;
        let ascender = read_i16(hhea, 4)? as f64;
        let descender = read_i16(hhea, 6)? as f64;
        let hmetrics = read_u16(hhea, 34)? as usize;

        // The number of letters the font holds.
        let maxp = self.table(&tables, b"maxp")?;
        let glyph_count = read_u16(maxp, 4)? as usize;

        // The advance of each letter.
        let hmtx = self.table(&tables, b"hmtx")?;
        if hmetrics == 0 || hmetrics > glyph_count {
            return Err(format!(
                "motion_graphics: the hhea of the font file names {hmetrics} advances, which the font of {glyph_count} letters cannot hold"
            ));
        }

        // The index table: where each letter sits in the glyph data.
        let loca = self.table(&tables, b"loca")?;
        let entry = if index_format == 0 { 2 } else { 4 };
        if loca.len() < (glyph_count + 1) * entry {
            return Err(
                "motion_graphics: the index table of the font file ends before the letters it names"
                    .to_string(),
            );
        }
        let mut offsets = Vec::with_capacity(glyph_count + 1);
        for index in 0..=glyph_count {
            let value = if index_format == 0 {
                read_u16(loca, index * 2)? as usize * 2
            } else {
                read_u32(loca, index * 4)? as usize
            };
            offsets.push(value);
        }

        // The glyph data itself.
        let glyf = self.table(&tables, b"glyf")?;
        for pair in offsets.windows(2) {
            if pair[1] < pair[0] {
                return Err(
                    "motion_graphics: the index table of the font file runs backwards".to_string(),
                );
            }
            if pair[1] > glyf.len() {
                return Err(
                    "motion_graphics: the index table of the font file points past the end of the glyph data"
                        .to_string(),
                );
            }
        }

        // The character map: the letters the font holds, by the character
        // each of them stands for.
        let cmap = self.table(&tables, b"cmap")?;
        let mappings = character_map(cmap)?;

        // The outline of every letter, in the units of the file.
        let mut outlines: Vec<Vec<Contour>> = Vec::with_capacity(glyph_count);
        let mut advances: Vec<f64> = Vec::with_capacity(glyph_count);
        for glyph in 0..glyph_count {
            let advance = if glyph < hmetrics {
                read_u16(hmtx, glyph * 4)?
            } else {
                read_u16(hmtx, (hmetrics - 1) * 4)?
            } as f64;
            advances.push(advance);
            let place = offsets[glyph];
            let cut = if place == offsets[glyph + 1] {
                Vec::new()
            } else {
                let mut stack = Vec::new();
                glyph_contours(glyf, place, &offsets, glyph_count, flatness, &mut stack)?
            };
            outlines.push(cut);
        }

        // The cells every letter is cut into. Every letter of the font is
        // cut into the one box, so that the letters stand on one line and
        // keep the proportion the file gives them.
        let scale = CELLS_PER_EM / units_per_em as f64;
        let mut min_x = f64::MAX;
        let mut max_x = f64::MIN;
        let mut min_y = f64::MAX;
        let mut max_y = f64::MIN;
        let mut ink = false;
        for outlines in &outlines {
            for contour in outlines {
                for point in &contour.points {
                    ink = true;
                    min_x = min_x.min(point.x);
                    max_x = max_x.max(point.x);
                    min_y = min_y.min(point.y);
                    max_y = max_y.max(point.y);
                }
            }
        }
        let (left, right, top, bottom) = if ink {
            let left = min_x.min(0.0);
            let right = max_x.max(left + 1.0);
            let top = max_y.max(ascender);
            let bottom = min_y.min(descender);
            (left, right, top, bottom)
        } else {
            (0.0, 1.0, ascender.max(0.0), descender.min(0.0))
        };
        let box_width = ((right - left) * scale).ceil() as u32;
        let box_height = ((top - bottom) * scale).ceil() as u32;

        // Each letter is cut into its cells and given to the font.
        let mut font = Font::new();
        for (character, glyph) in mappings {
            let glyph = glyph as usize;
            if glyph >= glyph_count {
                continue;
            }
            let coverage = if box_width == 0 || box_height == 0 || outlines[glyph].is_empty() {
                GlyphCoverage::Bitmap {
                    width: 0,
                    height: 0,
                    data: Vec::new(),
                }
            } else {
                let mut contours = Vec::with_capacity(outlines[glyph].len());
                for contour in &outlines[glyph] {
                    let points = contour
                        .points
                        .iter()
                        .map(|point| {
                            Point::new((point.x - left) * scale, (top - point.y) * scale)
                        })
                        .collect();
                    contours.push(Contour::new(points, contour.closed));
                }
                let raster =
                    rasterize_path(&Path::new(contours), box_width, box_height, FillRule::NonZero);
                let mut data = vec![0.0f64; box_width as usize * box_height as usize];
                for row in 0..raster.height {
                    for column in 0..raster.width {
                        data[(raster.y0 + row) as usize * box_width as usize
                            + (raster.x0 + column) as usize] = raster.at(column, row);
                    }
                }
                GlyphCoverage::Bitmap {
                    width: box_width,
                    height: box_height,
                    data,
                }
            };
            font.insert(
                character,
                Glyph::new(
                    advances[glyph] * scale,
                    top * scale,
                    -bottom * scale,
                    coverage,
                ),
            );
        }
        Ok(font)
    }
}

/// The lines of one letter, cut from the glyph data.
fn glyph_contours(
    glyf: &[u8],
    place: usize,
    offsets: &[usize],
    glyph_count: usize,
    flatness: f64,
    stack: &mut Vec<u32>,
) -> R<Vec<Contour>> {
    let lines = read_i16(glyf, place)?;
    if lines >= 0 {
        simple_contours(glyf, place, lines as usize, flatness)
    } else {
        composite_contours(glyf, place, offsets, glyph_count, flatness, stack)
    }
}

/// The lines of a letter that holds its own outline.
fn simple_contours(glyf: &[u8], place: usize, lines: usize, flatness: f64) -> R<Vec<Contour>> {
    // The place of each point the line ends at.
    let ends_at = place + 10;
    let mut ends = Vec::with_capacity(lines);
    for line in 0..lines {
        ends.push(read_u16(glyf, ends_at + line * 2)? as usize);
    }
    let instructions = read_u16(glyf, ends_at + lines * 2)? as usize;
    let points_at = ends_at + lines * 2 + 2 + instructions;

    // The points of the letter, each with a mark of whether it sits on the
    // curve or pulls it off. Each point is given as a movement from the
    // point before it.
    let total = ends.last().map(|last| last + 1).unwrap_or(0);
    let mut points: Vec<(Point, bool)> = Vec::with_capacity(total);
    let mut across = 0i32;
    let mut down = 0i32;
    let mut cursor = points_at;
    while points.len() < total {
        let flags = read_u8(glyf, cursor)?;
        cursor += 1;
        let mut repeats = 1usize;
        if flags & 0x08 != 0 {
            // The number of further times this mark stands for the points
            // that follow.
            repeats = read_u8(glyf, cursor)? as usize + 1;
            cursor += 1;
        }
        for _ in 0..repeats {
            if points.len() >= total {
                break;
            }
            let on_curve = flags & 0x01 != 0;
            let short_across = flags & 0x02 != 0;
            let short_down = flags & 0x04 != 0;
            let same_across = flags & 0x10 != 0;
            let same_down = flags & 0x20 != 0;
            let move_across = if short_across {
                if same_across {
                    read_u8(glyf, cursor)? as i32
                } else {
                    read_i8(glyf, cursor)? as i32
                }
            } else if same_across {
                0
            } else {
                read_i16(glyf, cursor)? as i32
            };
            cursor += if short_across {
                1
            } else if same_across {
                0
            } else {
                2
            };
            let move_down = if short_down {
                if same_down {
                    read_u8(glyf, cursor)? as i32
                } else {
                    read_i8(glyf, cursor)? as i32
                }
            } else if same_down {
                0
            } else {
                read_i16(glyf, cursor)? as i32
            };
            cursor += if short_down {
                1
            } else if same_down {
                0
            } else {
                2
            };
            across += move_across;
            down += move_down;
            points.push((Point::new(across as f64, down as f64), on_curve));
        }
    }

    // The points are cut into the lines they bound.
    let mut contours = Vec::with_capacity(lines);
    let mut start = 0usize;
    for end in ends {
        if end < start.saturating_sub(1) {
            return Err(
                "motion_graphics: the lines of a letter of the font file run backwards".to_string(),
            );
        }
        let slice = if end + 1 > start {
            points[start..=end].to_vec()
        } else {
            Vec::new()
        };
        contours.push(contour_from_points(&slice, flatness)?);
        start = end + 1;
    }
    Ok(contours)
}

/// The lines of a letter built from other letters.
///
/// Each part of the letter names another letter of the font, a place to
/// move it to and a shape to put it through. The parts are cut in the
/// order the letter gives them; a letter that is built from itself is
/// refused, because it would never end.
fn composite_contours(
    glyf: &[u8],
    place: usize,
    offsets: &[usize],
    glyph_count: usize,
    flatness: f64,
    stack: &mut Vec<u32>,
) -> R<Vec<Contour>> {
    let mut cursor = place + 10; // past the count and the bounding box
    let mut contours: Vec<Contour> = Vec::new();
    let mut last = false;
    while !last {
        let flags = read_u16(glyf, cursor)?;
        cursor += 2;
        let part = read_u16(glyf, cursor)? as usize;
        cursor += 2;
        last = flags & 0x0002 == 0;
        // The place the part is moved to.
        let (move_across, move_down) = if flags & 0x0001 != 0 {
            let across = read_i16(glyf, cursor)? as f64;
            let down = read_i16(glyf, cursor + 2)? as f64;
            cursor += 4;
            (across, down)
        } else {
            let across = read_i8(glyf, cursor)? as f64;
            let down = read_i8(glyf, cursor + 1)? as f64;
            cursor += 2;
            (across, down)
        };
        // The shape the part is put through.
        let (xx, xy, yx, yy) = if flags & 0x0080 != 0 {
            let xx = fixed(read_i16(glyf, cursor)?);
            let xy = fixed(read_i16(glyf, cursor + 2)?);
            let yx = fixed(read_i16(glyf, cursor + 4)?);
            let yy = fixed(read_i16(glyf, cursor + 6)?);
            cursor += 8;
            (xx, xy, yx, yy)
        } else if flags & 0x0040 != 0 {
            let xx = fixed(read_i16(glyf, cursor)?);
            let yy = fixed(read_i16(glyf, cursor + 2)?);
            cursor += 4;
            (xx, 0.0, 0.0, yy)
        } else if flags & 0x0008 != 0 {
            let scale = fixed(read_i16(glyf, cursor)?);
            cursor += 2;
            (scale, 0.0, 0.0, scale)
        } else {
            (1.0, 0.0, 0.0, 1.0)
        };
        if part >= glyph_count {
            return Err(format!(
                "motion_graphics: a letter of the font file is built from letter {part}, which the font does not hold"
            ));
        }
        if stack.contains(&(part as u32)) {
            return Err(format!(
                "motion_graphics: the letter {part} of the font file is built from itself"
            ));
        }
        // The lines of the part, moved and shaped as the letter says. A
        // part that holds no outline adds nothing.
        let part_place = offsets[part];
        if part_place != offsets[part + 1] {
            stack.push(part as u32);
            let parts = glyph_contours(glyf, part_place, offsets, glyph_count, flatness, stack)?;
            stack.pop();
            for contour in parts {
                let points = contour
                    .points
                    .iter()
                    .map(|point| {
                        Point::new(
                            xx * point.x + xy * point.y + move_across,
                            yx * point.x + yy * point.y + move_down,
                        )
                    })
                    .collect();
                contours.push(Contour::new(points, contour.closed));
            }
        }
    }
    Ok(contours)
}

/// A value of the file's fixed point, as a share of one.
fn fixed(value: i16) -> f64 {
    value as f64 / 16384.0
}

/// The line of one contour of a letter, cut into straight pieces.
///
/// A contour of a TrueType letter mixes points that sit on the curve with
/// points that pull it off. The line is walked from a point that sits on
/// the curve: where a point that pulls the curve off is followed by
/// another, the point between them is taken to stand at the middle of the
/// two, which is how the format itself reads them, and a line of nothing
/// but pulling points starts at the middle of its last and first points.
/// Every curve is cut into straight pieces until each piece lies within
/// the given flatness of the curve it stands for.
fn contour_from_points(points: &[(Point, bool)], flatness: f64) -> R<Contour> {
    if points.is_empty() {
        return Ok(Contour::new(Vec::new(), true));
    }
    // The walk starts at a point that sits on the curve.
    let mut walked: Vec<(Point, bool)> = Vec::with_capacity(points.len() + 1);
    match points.iter().position(|(_, on)| *on) {
        Some(index) => {
            walked.extend_from_slice(&points[index..]);
            walked.extend_from_slice(&points[..index]);
        }
        None => {
            let middle = midpoint(points[points.len() - 1].0, points[0].0);
            walked.push((middle, true));
            walked.extend_from_slice(points);
        }
    }
    let count = walked.len();
    let first = walked[0].0;
    let mut cut: Vec<Point> = vec![first];
    let mut current = first;
    let mut index = 1usize;
    while index < count {
        let (point, on) = walked[index];
        if on {
            // A point that sits on the curve is drawn as it stands: the
            // run from the point before it to it is a straight side of
            // the letter.
            cut.push(point);
            current = point;
            index += 1;
            continue;
        }
        // A point that pulls the curve off. The point after it says
        // whether the curve runs on to a point that sits on the curve or
        // to another that pulls it off.
        let after = walked[(index + 1) % count];
        let end = if after.1 {
            after.0
        } else {
            midpoint(point, after.0)
        };
        flatten_quadratic(current, point, end, flatness, &mut cut);
        current = end;
        index += 1;
        if after.1 {
            // The point the curve runs on to has already been drawn by
            // the cut of the curve, so the walk moves past it.
            index += 1;
        }
    }
    Ok(Contour::new(cut, true))
}

/// The curve of one quadratic segment, cut into straight pieces.
///
/// Each piece lies within the given flatness of the curve it stands for:
/// the pulling point of a segment that lies close to the chord between its
/// ends is left as a straight chord, and a segment that pulls far away is
/// cut in two at its middle until every piece is near enough to a straight
/// line.
fn flatten_quadratic(start: Point, control: Point, end: Point, flatness: f64, cut: &mut Vec<Point>) {
    // The distance of the pulling point from the chord between the ends.
    let across = end.x - start.x;
    let down = end.y - start.y;
    let length = (across * across + down * down).sqrt();
    let distance = if length > 0.0 {
        ((control.x - start.x) * down - (control.y - start.y) * across).abs() / length
    } else {
        control.distance(start)
    };
    if distance <= flatness {
        cut.push(end);
        return;
    }
    // The segment is cut at its middle and each half is cut again.
    let first = midpoint(start, control);
    let second = midpoint(control, end);
    let middle = midpoint(first, second);
    flatten_quadratic(start, first, middle, flatness, cut);
    flatten_quadratic(middle, second, end, flatness, cut);
}

/// The point at the middle of two points.
fn midpoint(first: Point, second: Point) -> Point {
    Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0)
}

/// The letters a font file's character map holds: each character the map
/// knows and the letter of the font it stands for.
fn character_map(cmap: &[u8]) -> R<Vec<(char, u32)>> {
    let count = read_u16(cmap, 2)? as usize;
    let mut chosen: Option<(i32, usize)> = None;
    for index in 0..count {
        let record = 4 + index * 8;
        let platform = read_u16(cmap, record)?;
        let encoding = read_u16(cmap, record + 2)?;
        let offset = read_u32(cmap, record + 4)? as usize;
        if offset + 2 > cmap.len() {
            return Err(
                "motion_graphics: the character map of the font file holds a record that points past the end of the map"
                    .to_string(),
            );
        }
        let format = read_u16(cmap, offset)?;
        if format != 4 && format != 12 {
            continue;
        }
        // The map of the Windows platform is taken before the map of the
        // Unicode platform, and the full form of each before the short.
        let rank = match (platform, encoding) {
            (3, 10) => 0,
            (3, 1) => 1,
            (0, 4) => 2,
            (0, 3) => 3,
            (0, _) => 4,
            _ => 5,
        };
        if chosen.map(|(best, _)| rank < best).unwrap_or(true) {
            chosen = Some((rank, offset));
        }
    }
    let (_, offset) = chosen.ok_or_else(|| {
        "motion_graphics: the font file holds no character map that can be read".to_string()
    })?;
    if read_u16(cmap, offset)? == 12 {
        format_twelve_characters(cmap, offset)
    } else {
        format_four_characters(cmap, offset)
    }
}

/// The letters a format 4 character map holds.
fn format_four_characters(cmap: &[u8], at: usize) -> R<Vec<(char, u32)>> {
    let length = read_u16(cmap, at + 2)? as usize;
    let end = at + length.min(cmap.len() - at);
    let segments = read_u16(cmap, at + 6)? as usize;
    if segments % 2 != 0 {
        return Err(
            "motion_graphics: the format 4 character map of the font file gives an odd number of half-segments"
                .to_string(),
        );
    }
    let segments = segments / 2;
    let ends_at = at + 14;
    let starts_at = ends_at + segments * 2 + 2;
    let deltas_at = starts_at + segments * 2;
    let ranges_at = deltas_at + segments * 2;
    if ranges_at + segments * 2 > end {
        return Err(
            "motion_graphics: the format 4 character map of the font file ends before the segments it names"
                .to_string(),
        );
    }
    let mut characters = Vec::new();
    for segment in 0..segments {
        let start = read_u16(cmap, starts_at + segment * 2)?;
        let stop = read_u16(cmap, ends_at + segment * 2)?;
        if stop < start {
            continue;
        }
        let delta = read_i16(cmap, deltas_at + segment * 2)? as i32;
        let range = read_u16(cmap, ranges_at + segment * 2)? as usize;
        for code in start as u32..=stop as u32 {
            let glyph = if range == 0 {
                (code as i32 + delta).rem_euclid(65536) as u32
            } else {
                let address = ranges_at + segment * 2 + range + (code - start as u32) as usize * 2;
                if address + 2 > end {
                    return Err(
                        "motion_graphics: the format 4 character map of the font file ends inside a letter"
                            .to_string(),
                    );
                }
                let value = read_u16(cmap, address)? as i32;
                if value == 0 {
                    0
                } else {
                    (value + delta).rem_euclid(65536) as u32
                }
            };
            if let Some(character) = char::from_u32(code) {
                characters.push((character, glyph));
            }
        }
    }
    Ok(characters)
}

/// The letters a format 12 character map holds.
fn format_twelve_characters(cmap: &[u8], at: usize) -> R<Vec<(char, u32)>> {
    let length = read_u32(cmap, at + 4)? as usize;
    let end = at + length.min(cmap.len() - at);
    let groups = read_u32(cmap, at + 12)? as usize;
    let groups_at = at + 16;
    if groups_at + groups.saturating_mul(12) > end {
        return Err(
            "motion_graphics: the format 12 character map of the font file ends before the groups it names"
                .to_string(),
        );
    }
    let mut characters = Vec::new();
    for group in 0..groups {
        let record = groups_at + group * 12;
        let start = read_u32(cmap, record)?;
        let stop = read_u32(cmap, record + 4)?.min(0x0010_FFFF);
        let glyph = read_u32(cmap, record + 8)?;
        if stop < start {
            continue;
        }
        for code in start..=stop {
            if let Some(character) = char::from_u32(code) {
                characters.push((character, glyph + (code - start)));
            }
        }
    }
    Ok(characters)
}

/// One byte of a font file.
fn read_u8(bytes: &[u8], at: usize) -> R<u8> {
    bytes.get(at).copied().ok_or_else(|| {
        format!("motion_graphics: the font file ends before the byte at {at} of it")
    })
}

/// One byte of a font file, taken as a signed value.
fn read_i8(bytes: &[u8], at: usize) -> R<i8> {
    Ok(read_u8(bytes, at)? as i8)
}

/// Two bytes of a font file, in the order the format writes them: the
/// greatest end first.
fn read_u16(bytes: &[u8], at: usize) -> R<u16> {
    if at.saturating_add(2) > bytes.len() {
        return Err(format!(
            "motion_graphics: the font file ends before the value at {at} of it"
        ));
    }
    Ok(u16::from_be_bytes([bytes[at], bytes[at + 1]]))
}

/// Two bytes of a font file, taken as a signed value.
fn read_i16(bytes: &[u8], at: usize) -> R<i16> {
    Ok(read_u16(bytes, at)? as i16)
}

/// Four bytes of a font file, in the order the format writes them: the
/// greatest end first.
fn read_u32(bytes: &[u8], at: usize) -> R<u32> {
    if at.saturating_add(4) > bytes.len() {
        return Err(format!(
            "motion_graphics: the font file ends before the value at {at} of it"
        ));
    }
    Ok(u32::from_be_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
    ]))
}
