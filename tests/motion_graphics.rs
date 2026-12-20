// ---------------------------------------------------------------------------
// The motion graphics compositor: the coverage of an edge, the paint of a
// shape, the shadow it casts, the arithmetic of the compositor and the
// template that holds it all together.
// ---------------------------------------------------------------------------

#[path = "../src/motion_graphics.rs"]
mod motion_graphics;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use motion_graphics::{
    layout_text, load_font_file, read_font_file, render_template, BezierSegment, Color, FillRule,
    Font, FontBook, Glyph, GlyphCoverage, Join, Layer, LinearGradient, Paint, Painter, Path,
    Pixel, Point, RadialGradient, Rect, RenderOptions, ShapeLayer, ShapeSpec, Shadow, Stroke,
    Template, TextAlignment, TextBaseline, TextLayer, TextLayout, FORMAT,
};

/// The settings every drawing in this file is made with.
fn options() -> &'static RenderOptions {
    static SETTINGS: RenderOptions = RenderOptions {
        flatness: 0.01,
        tolerance: 0.05,
    };
    &SETTINGS
}

/// A letter of a font, drawn as a picture of the given rows.
fn bitmap_glyph(rows: &[&str]) -> GlyphCoverage {
    let height = rows.len() as u32;
    let width = rows[0].chars().count() as u32;
    let mut data = Vec::new();
    for row in rows {
        assert_eq!(row.chars().count() as u32, width, "every row of a letter is the same width");
        for mark in row.chars() {
            data.push(if mark == '#' { 1.0 } else { 0.0 });
        }
    }
    GlyphCoverage::Bitmap { width, height, data }
}

/// A letter of a font, drawn as the distance from its edge.
///
/// The distance is positive inside the letter and negative outside it, and
/// the letter is a disc that stands at the middle of the field.
fn distance_glyph(size: u32) -> GlyphCoverage {
    let mut data = Vec::new();
    let middle = (f64::from(size) - 1.0) / 2.0;
    let radius = middle - 0.5;
    for row in 0..size {
        for column in 0..size {
            let across = f64::from(column) - middle;
            let down = f64::from(row) - middle;
            data.push(radius - (across * across + down * down).sqrt());
        }
    }
    GlyphCoverage::Distance {
        width: size,
        height: size,
        data,
        spread: 1.0,
    }
}

/// A font with two letters that can be told apart: a filled block and a
/// hollow one.
fn font() -> Font {
    let mut font = Font::new();
    font.insert(
        'A',
        Glyph::new(6.0, 4.0, 1.0, bitmap_glyph(&["####", "#  #", "#  #", "####"])),
    );
    font.insert(
        'B',
        Glyph::new(6.0, 4.0, 1.0, bitmap_glyph(&["####", "#  #", "#  #", "####"])),
    );
    font
}

/// The font whose two letters differ: a filled block and a hollow one.
fn distinct_font() -> Font {
    let mut font = Font::new();
    font.insert(
        'A',
        Glyph::new(6.0, 4.0, 1.0, bitmap_glyph(&["####", "####", "####", "####"])),
    );
    font.insert(
        'B',
        Glyph::new(6.0, 4.0, 1.0, bitmap_glyph(&["#  #", "#  #", "#  #", "#  #"])),
    );
    font
}

// ---------------------------------------------------------------------------
// The coverage of an edge
// ---------------------------------------------------------------------------

#[test]
fn the_coverage_of_a_shape_is_the_area_it_covers() {
    let shape = Path::rectangle(Rect::new(2.0, 2.0, 4.0, 3.0));
    let coverage = shape.rasterize(10, 10, FillRule::NonZero);
    assert!(
        (coverage.total() - 12.0).abs() < 1e-9,
        "the coverage of a rectangle of four by three is not twelve but {}",
        coverage.total()
    );
}

#[test]
fn the_coverage_of_a_slanted_shape_is_the_area_it_covers() {
    let shape = Path::polygon(vec![
        Point::new(0.0, 0.0),
        Point::new(10.0, 0.0),
        Point::new(0.0, 10.0),
    ]);
    let coverage = shape.rasterize(12, 12, FillRule::NonZero);
    assert!(
        (coverage.total() - shape.area()).abs() < 1e-6,
        "the coverage of the triangle is {} but its area is {}",
        coverage.total(),
        shape.area()
    );
}

#[test]
fn a_pixel_that_is_half_covered_is_half_covered() {
    let shape = Path::rectangle(Rect::new(2.5, 0.0, 2.0, 2.0));
    let coverage = shape.rasterize(8, 4, FillRule::NonZero);
    let value = coverage.value(2, 1);
    assert!(
        (value - 0.5).abs() < 1e-9,
        "the pixel that the edge runs through the middle of holds {value} and not a half"
    );
}

#[test]
fn the_edge_of_a_shape_moves_with_the_shape() {
    // A rectangle whose left edge slides across one pixel. The coverage of
    // the pixel it stands on has to follow it, or the edge would be a stair
    // rather than a line.
    let mut coverages = Vec::new();
    for step in [0.0, 0.125, 0.25, 0.375, 0.5] {
        let shape = Path::rectangle(Rect::new(2.0 + step, 0.0, 2.0, 2.0));
        let coverage = shape.rasterize(8, 4, FillRule::NonZero);
        coverages.push(coverage.value(2, 0));
    }
    for pair in coverages.windows(2) {
        assert!(
            (pair[0] - pair[1]).abs() <= 0.13,
            "the edge of the shape jumped from {} to {}",
            pair[0],
            pair[1]
        );
    }
    assert!(coverages[0] > 0.99, "the edge of the shape does not start full");
    assert!(coverages[4] < 0.51, "the edge of the shape does not end half");
}

#[test]
fn the_edge_of_a_shape_is_not_a_stair() {
    // The slanted edge of a triangle runs through the pixels of a row, and
    // the pixels it passes through hold something between nothing and all.
    let shape = Path::polygon(vec![
        Point::new(0.0, 0.0),
        Point::new(10.0, 0.0),
        Point::new(0.0, 10.0),
    ]);
    let coverage = shape.rasterize(12, 12, FillRule::NonZero);
    let mut middles = 0;
    for column in 0..12u32 {
        let value = coverage.value(column, 5);
        if value > 0.02 && value < 0.98 {
            middles += 1;
        }
    }
    assert!(
        middles > 0,
        "the slanted edge of the triangle is a stair of whole pixels"
    );
    let step = (coverage.value(3, 5) - coverage.value(4, 5)).abs();
    assert!(
        step <= 0.51,
        "the edge of the triangle jumps by {step} from one pixel to the next"
    );
}

#[test]
fn the_hole_of_a_shape_is_left_empty() {
    let outer = Path::polygon(vec![
        Point::new(0.0, 0.0),
        Point::new(8.0, 0.0),
        Point::new(8.0, 8.0),
        Point::new(0.0, 8.0),
    ]);
    // The inner square runs the other way round, so the two together leave
    // a hole under the rule that counts the turns.
    let inner = Path::polygon(vec![
        Point::new(2.0, 2.0),
        Point::new(2.0, 6.0),
        Point::new(6.0, 6.0),
        Point::new(6.0, 2.0),
    ]);
    let mut shape = outer.clone();
    shape.contours.extend(inner.contours.iter().cloned());
    let coverage = shape.rasterize(10, 10, FillRule::NonZero);
    assert!(
        coverage.value(4, 4) < 1e-9,
        "the hole of the shape holds {} and not nothing",
        coverage.value(4, 4)
    );
    assert!(coverage.value(1, 1) > 0.99, "the body of the shape is not filled");

    // The same two squares under the rule that counts the crossings odd or
    // even leave the same hole.
    let coverage = shape.rasterize(10, 10, FillRule::EvenOdd);
    assert!(
        coverage.value(4, 4) < 1e-9,
        "the hole of the shape holds {} under the other rule",
        coverage.value(4, 4)
    );
}

#[test]
fn a_rounded_corner_covers_less_than_a_square_one() {
    let square = Path::rectangle(Rect::new(0.0, 0.0, 10.0, 10.0));
    let rounded = Path::rounded_rectangle(Rect::new(0.0, 0.0, 10.0, 10.0), 4.0, 0.02);
    let square_area = square.rasterize(12, 12, FillRule::NonZero).total();
    let rounded_area = rounded.rasterize(12, 12, FillRule::NonZero).total();
    assert!(
        rounded_area < square_area - 4.0,
        "the rounded corner covers {rounded_area} against the square's {square_area}"
    );
    // Each corner of the square gives up a quarter of a circle's worth of
    // area: the square of the radius less the quarter circle that stands
    // in it. The four corners of the square give up four times that.
    let corner = 4.0 * 4.0 - std::f64::consts::FRAC_PI_4 * 4.0 * 4.0;
    let expected = 100.0 - 4.0 * corner;
    assert!(
        (rounded_area - expected).abs() < 1.0,
        "the rounded corner covers {rounded_area} and not the area the four corners give up"
    );
}

#[test]
fn a_curve_is_drawn_as_a_curve() {
    // A curve that bulges away from the straight line between its ends
    // covers more of the picture than that line does.
    let curve = Path::bezier(
        &[BezierSegment::new(
            Point::new(0.0, 0.0),
            Point::new(0.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 0.0),
        )],
        0.01,
    );
    let area = curve.rasterize(12, 12, FillRule::NonZero).total();
    assert!(
        area > 40.0,
        "the curve covers {area} and not the area of the bulge it holds"
    );
}

#[test]
fn a_stroke_of_an_open_shape_stops_at_the_ends_of_its_line() {
    // A stroke of an open shape runs along it and is closed at both ends.
    let mut surface = motion_graphics::Surface::new(20, 12).expect("the picture holds its pixels");
    let line = Path::new(vec![motion_graphics::Contour::new(
        vec![Point::new(2.0, 6.0), Point::new(16.0, 6.0)],
        false,
    )]);
    let stroke = Stroke::new(
        4.0,
        Paint::Solid(Color::rgb(65535, 65535, 65535)),
        Join::Round,
        0.05,
    );
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.stroke(&line, &stroke, FillRule::NonZero);
    }
    // The stroke runs along the line, four wide.
    assert!(surface.coverage(8, 4).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(8, 6).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(8, 7).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(8, 3).expect("the picture holds the pixel") < 1e-9);
    assert!(surface.coverage(8, 8).expect("the picture holds the pixel") < 1e-9);
    // The stroke is closed at the ends of the line and reaches no further.
    assert!(surface.coverage(2, 6).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(15, 6).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(1, 6).expect("the picture holds the pixel") < 1e-6);
    assert!(surface.coverage(16, 6).expect("the picture holds the pixel") < 1e-6);
}

// ---------------------------------------------------------------------------
// The paint of a shape
// ---------------------------------------------------------------------------

#[test]
fn a_linear_gradient_runs_from_one_colour_to_the_other() {
    // The gradient runs from the middle of the first pixel of the picture
    // to the middle of the last, so the middle of an odd number of pixels
    // stands at the middle of the gradient.
    let mut surface = motion_graphics::Surface::new(11, 4).expect("the picture holds its pixels");
    let gradient = Paint::Linear(LinearGradient {
        start: Point::new(0.5, 0.0),
        end: Point::new(10.5, 0.0),
        stops: vec![
            motion_graphics::GradientStop::new(0.0, Color::rgb(0, 0, 0)),
            motion_graphics::GradientStop::new(1.0, Color::rgb(65535, 65535, 65535)),
        ],
    });
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.fill(&Path::rectangle(Rect::new(0.0, 0.0, 11.0, 4.0)), &gradient, FillRule::NonZero);
    }
    let left = surface.pixel(0, 0).expect("the picture holds the pixel");
    let middle = surface.pixel(5, 0).expect("the picture holds the pixel");
    let right = surface.pixel(10, 0).expect("the picture holds the pixel");
    assert!(left.r < 4000, "the gradient starts at {} and not at nothing", left.r);
    assert!(
        (i32::from(middle.r) - 32767).abs() < 200,
        "the middle of the gradient holds {} and not the middle of the two ends",
        middle.r
    );
    assert!(right.r > 61500, "the gradient ends at {} and not at the end", right.r);
}

#[test]
fn a_radial_gradient_is_brightest_at_its_centre() {
    // The centre of the gradient stands at the middle of the middle pixel,
    // so that pixel holds the brightest colour of the gradient.
    let mut surface = motion_graphics::Surface::new(9, 9).expect("the picture holds its pixels");
    let gradient = Paint::Radial(RadialGradient {
        center: Point::new(4.5, 4.5),
        radius: 4.0,
        stops: vec![
            motion_graphics::GradientStop::new(0.0, Color::rgb(65535, 65535, 65535)),
            motion_graphics::GradientStop::new(1.0, Color::rgb(0, 0, 0)),
        ],
    });
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.fill(&Path::rectangle(Rect::new(0.0, 0.0, 9.0, 9.0)), &gradient, FillRule::NonZero);
    }
    let centre = surface.pixel(4, 4).expect("the picture holds the pixel");
    let corner = surface.pixel(0, 0).expect("the picture holds the pixel");
    assert!(centre.r > 60000, "the centre of the gradient holds {}", centre.r);
    assert!(corner.r < 6000, "the edge of the gradient holds {}", corner.r);
}

#[test]
fn a_fade_leaves_no_colour_where_it_fades_out() {
    // A gradient that fades to nothing must leave nothing behind: the
    // channels of a clear pixel hold no colour of their own. The fade runs
    // to the middle of the last pixel of the picture, so that pixel is the
    // end of the fade.
    let mut surface = motion_graphics::Surface::new(11, 2).expect("the picture holds its pixels");
    let gradient = Paint::Linear(LinearGradient {
        start: Point::new(0.5, 0.0),
        end: Point::new(10.5, 0.0),
        stops: vec![
            motion_graphics::GradientStop::new(0.0, Color::rgb(65535, 65535, 65535)),
            motion_graphics::GradientStop::new(1.0, Color::new(65535, 65535, 65535, 0)),
        ],
    });
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.fill(&Path::rectangle(Rect::new(0.0, 0.0, 11.0, 2.0)), &gradient, FillRule::NonZero);
    }
    let last = surface.pixel(10, 0).expect("the picture holds the pixel");
    assert!(last.a < 200, "the end of the fade holds an alpha of {}", last.a);
    assert!(last.r < 200, "the end of the fade holds a red of {}", last.r);
}

// ---------------------------------------------------------------------------
// The stroke of a shape
// ---------------------------------------------------------------------------

#[test]
fn a_stroke_lies_along_the_edge_of_a_shape() {
    let mut surface = motion_graphics::Surface::new(20, 20).expect("the picture holds its pixels");
    let shape = Path::rectangle(Rect::new(5.0, 5.0, 10.0, 10.0));
    let stroke = Stroke::new(
        4.0,
        Paint::Solid(Color::rgb(65535, 65535, 65535)),
        Join::Round,
        0.05,
    );
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.stroke(&shape, &stroke, FillRule::NonZero);
    }
    // The stroke lies two pixels either side of the edge of the shape.
    assert!(surface.coverage(5, 10).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(6, 10).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(3, 10).expect("the picture holds the pixel") > 0.99);
    assert!(surface.coverage(4, 10).expect("the picture holds the pixel") > 0.99);
    // The middle of the shape is left alone.
    assert!(surface.coverage(10, 10).expect("the picture holds the pixel") < 1e-9);
    // And nothing lies beyond the stroke.
    assert!(surface.coverage(18, 10).expect("the picture holds the pixel") < 1e-9);
}

#[test]
fn a_stroke_is_as_wide_as_it_is_told() {
    // The stroke of a rectangle is a band of the width it was given, so a
    // row that runs through the middle of the shape is covered by two bands
    // of that width, one at each edge of the shape.
    for width in [2.0, 4.0, 6.0] {
        let mut surface =
            motion_graphics::Surface::new(30, 30).expect("the picture holds its pixels");
        let shape = Path::rectangle(Rect::new(10.0, 10.0, 10.0, 10.0));
        let stroke = Stroke::new(
            width,
            Paint::Solid(Color::rgb(65535, 65535, 65535)),
            Join::Bevel,
            0.05,
        );
        {
            let mut painter = Painter::new(&mut surface, options());
            painter.stroke(&shape, &stroke, FillRule::NonZero);
        }
        // The band at the left edge of the shape is the width that was
        // asked for, so the columns it holds count the width.
        let mut columns = 0;
        for column in 0..15u32 {
            if surface.coverage(column, 15).expect("the picture holds the pixel") > 0.5 {
                columns += 1;
            }
        }
        assert!(
            (columns as f64 - width).abs() <= 1.0,
            "a stroke of {width} covers {columns} columns of the picture"
        );
    }
}

#[test]
fn a_rounded_corner_of_a_stroke_covers_more_than_a_cut_one() {
    let mut rounded = motion_graphics::Surface::new(30, 30).expect("the picture holds its pixels");
    let mut cut = motion_graphics::Surface::new(30, 30).expect("the picture holds its pixels");
    let shape = Path::rectangle(Rect::new(5.0, 5.0, 10.0, 10.0));
    for (surface, join) in [
        (&mut rounded, Join::Round),
        (&mut cut, Join::Bevel),
    ] {
        let stroke = Stroke::new(6.0, Paint::Solid(Color::rgb(65535, 65535, 65535)), join, 0.05);
        let mut painter = Painter::new(surface, options());
        painter.stroke(&shape, &stroke, FillRule::NonZero);
    }
    let rounded_area = rounded.pixels().iter().map(|pixel| pixel.a as f64).sum::<f64>();
    let cut_area = cut.pixels().iter().map(|pixel| pixel.a as f64).sum::<f64>();
    assert!(
        rounded_area > cut_area,
        "the rounded stroke covers {rounded_area} and the cut one {cut_area}"
    );
}

// ---------------------------------------------------------------------------
// The shadow of a shape
// ---------------------------------------------------------------------------

#[test]
fn a_shadow_lies_beyond_the_edge_of_its_shape() {
    let mut surface = motion_graphics::Surface::new(24, 24).expect("the picture holds its pixels");
    let shape = Path::rectangle(Rect::new(4.0, 4.0, 6.0, 6.0));
    let shadow = Shadow {
        offset: Point::new(4.0, 4.0),
        sigma: 2.0,
        support: 6.0,
        color: Color::rgb(0, 0, 0),
    };
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.fill_with_shadow(
            &shape,
            &Paint::Solid(Color::rgb(65535, 65535, 65535)),
            FillRule::NonZero,
            Some(&shadow),
        );
    }
    // The shadow lies beyond the edge of the shape, where the shape itself
    // never reaches.
    let beyond = surface.coverage(14, 8).expect("the picture holds the pixel");
    assert!(beyond > 0.05, "the shadow beyond the shape holds {beyond}");
    // And nowhere near the shape.
    let away = surface.coverage(0, 0).expect("the picture holds the pixel");
    assert!(away < 1e-6, "the shadow reaches the far corner of the picture");
}

#[test]
fn a_shadow_falls_off_with_the_distance() {
    let mut surface = motion_graphics::Surface::new(32, 16).expect("the picture holds its pixels");
    let shape = Path::rectangle(Rect::new(4.0, 2.0, 6.0, 6.0));
    let shadow = Shadow {
        offset: Point::new(3.0, 0.0),
        sigma: 3.0,
        support: 9.0,
        color: Color::rgb(0, 0, 0),
    };
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.fill_with_shadow(
            &shape,
            &Paint::Solid(Color::rgb(65535, 65535, 65535)),
            FillRule::NonZero,
            Some(&shadow),
        );
    }
    let near = surface.coverage(11, 6).expect("the picture holds the pixel");
    let far = surface.coverage(15, 6).expect("the picture holds the pixel");
    assert!(
        near > far,
        "the shadow holds {near} near the shape and {far} away from it"
    );
    assert!(far > 0.0, "the shadow has faded out altogether too early");
}

#[test]
fn the_edge_of_a_shadow_is_soft() {
    let mut surface = motion_graphics::Surface::new(24, 24).expect("the picture holds its pixels");
    let shape = Path::rectangle(Rect::new(4.0, 4.0, 6.0, 6.0));
    let shadow = Shadow {
        offset: Point::new(0.0, 0.0),
        sigma: 2.5,
        support: 8.0,
        color: Color::rgb(0, 0, 0),
    };
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.fill_with_shadow(
            &shape,
            &Paint::Solid(Color::new(0, 0, 0, 0)),
            FillRule::NonZero,
            Some(&shadow),
        );
    }
    // Just outside the edge of the shape the shadow is half there, not all
    // of it and not none of it.
    let edge = surface.coverage(10, 7).expect("the picture holds the pixel");
    assert!(
        edge > 0.02 && edge < 0.98,
        "the edge of the shadow holds {edge} and not a fraction of the pixel"
    );
}

// ---------------------------------------------------------------------------
// The arithmetic of the compositor
// ---------------------------------------------------------------------------

#[test]
fn an_opaque_source_covers_the_destination_exactly() {
    let destination = Pixel {
        r: 1000,
        g: 2000,
        b: 3000,
        a: 65535,
    };
    let source = Pixel {
        r: 4000,
        g: 5000,
        b: 6000,
        a: 65535,
    };
    let result = Pixel::over(source, destination);
    assert_eq!(result, source, "an opaque source does not cover the destination");
}

#[test]
fn a_clear_source_leaves_the_destination_alone() {
    let destination = Pixel {
        r: 1000,
        g: 2000,
        b: 3000,
        a: 65535,
    };
    let source = Pixel::default();
    let result = Pixel::over(source, destination);
    assert_eq!(result, destination, "a clear source changes the destination");
}

#[test]
fn the_compositor_is_within_a_step_of_the_exact_value() {
    // The exact value of the premultiplied operation is worked out in exact
    // arithmetic, and the module must land within one 16-bit step of it.
    let mut worst = 0.0f64;
    for source_alpha in [0u16, 1, 12345, 32768, 40000, 65534, 65535] {
        for destination_alpha in [0u16, 1, 20000, 32768, 65535] {
            // The colour of a pixel is carried multiplied by its own
            // opacity, so a colour never stands above the opacity it
            // belongs to.
            let source = Pixel {
                r: source_alpha / 2,
                g: source_alpha / 4,
                b: source_alpha / 8,
                a: source_alpha,
            };
            let destination = Pixel {
                r: destination_alpha / 2,
                g: destination_alpha / 4,
                b: destination_alpha / 8,
                a: destination_alpha,
            };
            let result = Pixel::over(source, destination);
            let inverse = 1.0 - f64::from(source_alpha) / 65535.0;
            let exact = [
                (
                    f64::from(source.r) + f64::from(destination.r) * inverse,
                    result.r,
                ),
                (
                    f64::from(source.g) + f64::from(destination.g) * inverse,
                    result.g,
                ),
                (
                    f64::from(source.b) + f64::from(destination.b) * inverse,
                    result.b,
                ),
                (
                    f64::from(source_alpha) + f64::from(destination_alpha) * inverse,
                    result.a,
                ),
            ];
            for (wanted, got) in exact {
                let error = (wanted - f64::from(got)).abs();
                if error > worst {
                    worst = error;
                }
                assert!(
                    error <= 1.0,
                    "the compositor landed {got} where the exact value is {wanted}"
                );
            }
        }
    }
    assert!(worst <= 1.0, "the compositor is {worst} steps away from the exact value");
}

#[test]
fn a_covered_pixel_keeps_the_colour_it_is_given() {
    // A colour that covers half of a pixel keeps half of itself.
    let color = Color::rgb(65535, 32768, 0);
    let pixel = Pixel::from_color_scaled(color, 0.5);
    assert!(
        (i32::from(pixel.a) - 32768).abs() <= 1,
        "the pixel holds an alpha of {}",
        pixel.a
    );
    assert!(
        (i32::from(pixel.r) - 32768).abs() <= 1,
        "the pixel holds a red of {}",
        pixel.r
    );
    assert!(
        (i32::from(pixel.g) - 16384).abs() <= 1,
        "the pixel holds a green of {}",
        pixel.g
    );
    assert_eq!(pixel.b, 0, "the pixel holds a colour it was never given");
}

// ---------------------------------------------------------------------------
// The letters of a font
// ---------------------------------------------------------------------------

#[test]
fn a_line_of_text_is_centred_in_its_box() {
    let font = font();
    let layout = TextLayout::new(TextAlignment::Center, TextBaseline::Top, 1.0, 0.0, 10.0);
    let placed = layout_text(&font, "AA", Rect::new(0.0, 0.0, 20.0, 10.0), &layout);
    assert_eq!(placed.len(), 2);
    let left = placed[0].x;
    let right = placed[1].x + 6.0;
    let middle = (left + right) / 2.0;
    assert!(
        (middle - 10.0).abs() < 1e-9,
        "the line of text sits at {middle} and not in the middle of the box"
    );
}

#[test]
fn a_line_of_text_is_set_against_the_edge_of_its_box() {
    let font = font();
    let layout = TextLayout::new(TextAlignment::Right, TextBaseline::Bottom, 1.0, 0.0, 10.0);
    let placed = layout_text(&font, "AA", Rect::new(0.0, 0.0, 20.0, 30.0), &layout);
    let right = placed[1].x + 6.0;
    assert!(
        (right - 20.0).abs() < 1e-9,
        "the line of text ends at {right} and not against the edge of the box"
    );
    assert!(
        (placed[0].y - 20.0).abs() < 1e-9,
        "the line of text sits at {} and not against the bottom of the box",
        placed[0].y
    );
}

#[test]
fn the_gap_between_two_letters_is_the_tracking() {
    let font = font();
    let layout = TextLayout::new(TextAlignment::Left, TextBaseline::Top, 1.0, 2.0, 10.0);
    let placed = layout_text(&font, "AA", Rect::new(0.0, 0.0, 40.0, 10.0), &layout);
    let gap = placed[1].x - (placed[0].x + 6.0);
    assert!((gap - 2.0).abs() < 1e-9, "the gap between the letters is {gap}");
}

#[test]
fn a_letter_is_drawn_where_it_is_laid_out() {
    let mut surface = motion_graphics::Surface::new(12, 8).expect("the picture holds its pixels");
    let font = font();
    let layout = TextLayout::new(TextAlignment::Left, TextBaseline::Top, 1.0, 0.0, 6.0);
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.draw_text(
            &font,
            "A",
            Rect::new(2.0, 1.0, 8.0, 6.0),
            &layout,
            Color::rgb(65535, 65535, 65535),
        );
    }
    // The letter is a block four pixels wide and four pixels high, placed
    // where the layout said it would be.
    assert!(surface.coverage(2, 1).expect("the picture holds the pixel") > 0.9);
    assert!(surface.coverage(5, 4).expect("the picture holds the pixel") > 0.9);
    assert!(surface.coverage(6, 1).expect("the picture holds the pixel") < 1e-6);
    assert!(surface.coverage(0, 0).expect("the picture holds the pixel") < 1e-6);
}

#[test]
fn a_letter_drawn_as_a_distance_field_is_drawn_where_it_is_laid_out() {
    let mut surface = motion_graphics::Surface::new(12, 12).expect("the picture holds its pixels");
    let mut font = Font::new();
    font.insert(
        'A',
        Glyph::new(6.0, 6.0, 1.0, distance_glyph(6)),
    );
    let layout = TextLayout::new(TextAlignment::Left, TextBaseline::Top, 1.0, 0.0, 8.0);
    {
        let mut painter = Painter::new(&mut surface, options());
        painter.draw_text(
            &font,
            "A",
            Rect::new(2.0, 2.0, 8.0, 8.0),
            &layout,
            Color::rgb(65535, 65535, 65535),
        );
    }
    // The middle of the letter is covered and the far corner is not.
    assert!(surface.coverage(4, 4).expect("the picture holds the pixel") > 0.9);
    assert!(surface.coverage(2, 2).expect("the picture holds the pixel") < 0.5);
    assert!(surface.coverage(11, 11).expect("the picture holds the pixel") < 1e-6);
}

// ---------------------------------------------------------------------------
// The template
// ---------------------------------------------------------------------------

/// A template with a plate, a bar and a line of text.
fn template() -> Template {
    let mut parameters = BTreeMap::new();
    parameters.insert("title".to_string(), "A".to_string());
    Template {
        name: "lower third".to_string(),
        width: 64,
        height: 24,
        parameters,
        layers: vec![
            Layer::Shape(ShapeLayer {
                shape: ShapeSpec::RoundedRectangle {
                    rect: Rect::new(4.0, 6.0, 30.0, 12.0),
                    radius: 3.0,
                },
                fill: Some(Paint::Solid(Color::rgb(65535, 65535, 65535))),
                stroke: Some(Stroke::new(
                    1.0,
                    Paint::Solid(Color::rgb(0, 0, 0)),
                    Join::Round,
                    0.05,
                )),
                shadow: Some(Shadow {
                    offset: Point::new(2.0, 2.0),
                    sigma: 2.0,
                    support: 6.0,
                    color: Color::new(0, 0, 0, 65535),
                }),
                opacity: 1.0,
            }),
            Layer::Text(TextLayer {
                text: "{{title}}".to_string(),
                font: "body".to_string(),
                area: Rect::new(8.0, 8.0, 20.0, 8.0),
                layout: TextLayout::new(TextAlignment::Left, TextBaseline::Top, 1.0, 0.0, 6.0),
                color: Color::rgb(0, 0, 0),
                opacity: 1.0,
            }),
        ],
    }
}

/// The book that holds the font the template calls.
fn book() -> FontBook {
    let mut book = FontBook::new();
    book.insert("body", distinct_font());
    book
}

#[test]
fn a_template_survives_a_trip_through_a_document() {
    let template = template();
    let document = template.to_json();
    let read = Template::from_json(&document).expect("the template is read back");
    assert_eq!(read, template, "the template does not survive the document");
    let text = template.to_json_string().expect("the template is written out");
    let read = Template::from_json_str(&text).expect("the template is read back");
    assert_eq!(read, template, "the template does not survive the written form");
}

#[test]
fn a_template_names_the_format_it_is_written_in() {
    let document = template().to_json();
    assert_eq!(
        document.get("format").and_then(|value| value.as_str()),
        Some(FORMAT),
        "the document does not name the format it is written in"
    );
    let mut wrong = document.clone();
    if let Some(object) = wrong.as_object_mut() {
        object.insert(
            "format".to_string(),
            serde_json::Value::String("something else".to_string()),
        );
    }
    let refused = Template::from_json(&wrong);
    assert!(refused.is_err(), "a document of another format is read as a template");
}

#[test]
fn a_template_carries_no_record_of_who_wrote_it() {
    let document = template().to_json();
    let object = document.as_object().expect("the document is a document");
    let mut names: Vec<&str> = object.keys().map(|key| key.as_str()).collect();
    names.sort();
    assert_eq!(
        names,
        vec!["format", "height", "layers", "name", "parameters", "width"],
        "the document carries parts that have nothing to do with the template"
    );
    let text = template().to_json_string().expect("the template is written out");
    for word in ["user", "host", "author", "creator", "machine", "owner"] {
        assert!(
            !text.contains(word),
            "the document mentions {word}"
        );
    }
}

#[test]
fn a_parameter_is_laid_into_the_text_of_a_template() {
    let template = template();
    let mut given = BTreeMap::new();
    given.insert("title".to_string(), "B".to_string());
    let picture = render_template(&template, &book(), options(), &given)
        .expect("the template is drawn");
    assert_eq!(picture.width(), 64);
    assert_eq!(picture.height(), 24);

    // The letter that was asked for is the one that was drawn: the filled
    // block of the first letter and the hollow one of the second give
    // different pictures.
    let mut other = BTreeMap::new();
    other.insert("title".to_string(), "A".to_string());
    let second = render_template(&template, &book(), options(), &other)
        .expect("the template is drawn");
    assert_ne!(
        picture.pixels(),
        second.pixels(),
        "the parameter made no difference to the picture"
    );

    // The plate of the template is drawn either way.
    assert!(picture.coverage(6, 12).expect("the picture holds the pixel") > 0.5);
}

#[test]
fn a_parameter_the_template_does_not_name_is_refused() {
    let template = template();
    let mut given = BTreeMap::new();
    given.insert("subtitle".to_string(), "B".to_string());
    let refused = render_template(&template, &book(), options(), &given);
    assert!(
        refused.is_err(),
        "a value for a parameter the template does not name is accepted"
    );
}

#[test]
fn a_text_that_calls_a_parameter_with_no_value_is_refused() {
    let mut template = template();
    if let Layer::Text(text) = &mut template.layers[1] {
        text.text = "{{subtitle}}".to_string();
    }
    let refused = render_template(&template, &book(), options(), &BTreeMap::new());
    assert!(
        refused.is_err(),
        "a text that calls a parameter with no value is drawn"
    );
}

#[test]
fn a_template_is_drawn_with_the_font_it_calls() {
    let template = template();
    // A book that does not hold the font the template calls cannot draw it.
    let mut other = FontBook::new();
    other.insert("other", distinct_font());
    let refused = render_template(&template, &other, options(), &BTreeMap::new());
    assert!(refused.is_err(), "a template is drawn with a font it calls");
    // Nor can a font that does not hold the letter of the title.
    let mut hollow = FontBook::new();
    hollow.insert("body", Font::new());
    let refused = render_template(&template, &hollow, options(), &BTreeMap::new());
    assert!(
        refused.is_err(),
        "a template is drawn with a font that cannot draw its letters"
    );
}

#[test]
fn a_template_carries_as_many_layers_as_it_is_given() {
    let mut template = template();
    template.layers = (0..250)
        .map(|index| {
            Layer::Shape(ShapeLayer {
                shape: ShapeSpec::Rectangle(Rect::new(
                    f64::from(index % 60),
                    f64::from(index / 60),
                    1.0,
                    1.0,
                )),
                fill: Some(Paint::Solid(Color::rgb(65535, 65535, 65535))),
                stroke: None,
                shadow: None,
                opacity: 1.0,
            })
        })
        .collect();
    let picture = render_template(&template, &book(), options(), &BTreeMap::new())
        .expect("the template is drawn");
    assert_eq!(picture.pixels().len(), 64 * 24);
}

// ---------------------------------------------------------------------------
// The picture, the colour and the painter
// ---------------------------------------------------------------------------

#[test]
fn a_colour_is_given_in_shares_or_in_bytes() {
    // A colour given in shares of the full scale and a colour given in
    // bytes are the same colour when they say the same thing.
    let full = Color::shares(1.0, 1.0, 1.0, 1.0);
    assert_eq!(full, Color::bytes(255, 255, 255, 255));
    assert_eq!(full, Color::rgb(65535, 65535, 65535));
    // A share outside the range from zero to one is held at the end of the
    // range it fell outside of.
    assert_eq!(
        Color::shares(1.5, -0.5, 0.5, 2.0),
        Color::new(65535, 0, 32768, 65535)
    );
    // Half the scale stands at the middle of the range.
    assert_eq!(Color::shares(0.5, 0.5, 0.5, 0.5).a, 32768);
}

#[test]
fn the_opacity_of_a_colour_can_be_taken_back_out_of_it() {
    // A colour that is fully opaque is its own straight colour.
    let color = Color::rgb(65535, 32768, 0);
    assert_eq!(color.straight(), color);
    // A colour that is clear is clear whichever way it is turned.
    assert_eq!(
        Color::new(65535, 65535, 65535, 0).straight(),
        Color::new(0, 0, 0, 0)
    );
    // A pixel holds its colour with the opacity multiplied into it, and the
    // opacity can be taken back out of it again.
    let pixel = Pixel::from_color(Color::new(65535, 0, 0, 32768));
    assert_eq!(pixel.a, 32768);
    assert_eq!(pixel.r, 32768);
    assert_eq!(pixel.to_color().r, 65535);
}

#[test]
fn a_picture_can_be_filled_and_laid_over() {
    let mut surface = motion_graphics::Surface::new(4, 3).expect("the picture holds its pixels");
    // Every pixel of the picture holds the fill.
    surface.fill(Pixel::from_color(Color::rgb(65535, 0, 0)));
    let filled = surface.pixel(3, 2).expect("the picture holds the pixel");
    assert_eq!(filled.r, 65535);
    assert_eq!(filled.a, 65535);
    // A source laid over the whole picture shows the colour beneath it
    // through its own opacity. Half of the red that was there is left.
    surface.blend_all(Pixel::from_color(Color::new(0, 0, 0, 32768)));
    let covered = surface.pixel(3, 2).expect("the picture holds the pixel");
    assert_eq!(covered.r, 32767);
    assert_eq!(covered.a, 65535);
}

#[test]
fn an_empty_shape_covers_nothing() {
    // The empty shape has no lines of its own.
    let empty = Path::empty();
    assert!(empty.contours.is_empty());
    // It covers no ground of a picture.
    let coverage = empty.rasterize(6, 4, FillRule::NonZero);
    assert!(coverage.total() < 1e-9);
    // The coverage holds one value for every pixel of the picture.
    assert_eq!(coverage.pixels(), 24);
}

#[test]
fn the_settings_of_the_painter_are_the_settings_it_was_given() {
    // The flatness a curve is cut to and the tolerance an arc is drawn to
    // must both be greater than nothing.
    assert!(RenderOptions::new(0.0, 0.05).is_err());
    assert!(RenderOptions::new(0.01, 0.0).is_err());
    let settings = RenderOptions::new(0.01, 0.05).expect("the settings are sound");
    let mut surface = motion_graphics::Surface::new(2, 2).expect("the picture holds its pixels");
    {
        let painter = Painter::new(&mut surface, &settings);
        assert_eq!(painter.options(), &settings);
        assert_eq!(painter.surface().width(), 2);
        assert_eq!(painter.surface().height(), 2);
    }
}

// ---------------------------------------------------------------------------
// Font files
// ---------------------------------------------------------------------------

/// A value written into a font file, in the order the format writes it:
/// the greatest end first.
fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn put_i16(out: &mut Vec<u8>, value: i16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

/// A font file built from its tables: the offset table at its head, the
/// record of each table and then the tables themselves, each cut to a
/// multiple of four bytes as the format requires.
fn assemble_font(tables: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    let count = tables.len();
    let mut selector = 0usize;
    while (1usize << (selector + 1)) <= count {
        selector += 1;
    }
    let search_range = (16usize << selector) as u16;
    let mut file: Vec<u8> = Vec::new();
    put_u32(&mut file, 0x0001_0000);
    put_u16(&mut file, count as u16);
    put_u16(&mut file, search_range);
    put_u16(&mut file, selector as u16);
    put_u16(&mut file, (count * 16) as u16 - search_range);
    let mut at = 12 + count * 16;
    let mut records: Vec<(String, u32, u32)> = Vec::new();
    for (tag, data) in tables {
        records.push((tag.clone(), at as u32, data.len() as u32));
        at += data.len() + (4 - data.len() % 4) % 4;
    }
    for (tag, offset, length) in &records {
        file.extend_from_slice(tag.as_bytes());
        put_u32(&mut file, 0);
        put_u32(&mut file, *offset);
        put_u32(&mut file, *length);
    }
    for data in tables.values() {
        file.extend_from_slice(data);
        while file.len() % 4 != 0 {
            file.push(0);
        }
    }
    file
}

/// A format 4 character map holding one run of characters, each of them
/// standing for the letter the run's delta gives it.
fn format_four_subtable(start: u16, stop: u16, delta: i16) -> Vec<u8> {
    let mut subtable: Vec<u8> = Vec::new();
    put_u16(&mut subtable, 4);
    // Two half-segments — the run of characters and the end of the map —
    // and the whole of the subtable is thirty-two bytes long.
    put_u16(&mut subtable, 32);
    put_u16(&mut subtable, 0);
    // One run of characters and the end of the map: two half-segments.
    put_u16(&mut subtable, 4);
    put_u16(&mut subtable, 8);
    put_u16(&mut subtable, 1);
    put_u16(&mut subtable, 0);
    put_u16(&mut subtable, stop);
    put_u16(&mut subtable, 0xFFFF);
    put_u16(&mut subtable, 0);
    put_u16(&mut subtable, start);
    put_u16(&mut subtable, 0xFFFF);
    put_i16(&mut subtable, delta);
    put_i16(&mut subtable, 0);
    put_u16(&mut subtable, 0);
    put_u16(&mut subtable, 0);
    subtable
}

/// A character map built from records of the given platform and encoding,
/// each of them pointing at one of the given subtables.
fn character_map_of(records: &[(u16, u16, Vec<u8>)]) -> Vec<u8> {
    let mut cmap: Vec<u8> = Vec::new();
    put_u16(&mut cmap, 0);
    put_u16(&mut cmap, records.len() as u16);
    let mut at = 4 + records.len() * 8;
    let mut offsets = Vec::new();
    for (_, _, subtable) in records {
        offsets.push(at);
        at += subtable.len();
    }
    for (place, (platform, encoding, _)) in records.iter().enumerate() {
        put_u16(&mut cmap, *platform);
        put_u16(&mut cmap, *encoding);
        put_u32(&mut cmap, offsets[place] as u32);
    }
    for (_, _, subtable) in records {
        cmap.extend_from_slice(subtable);
    }
    cmap
}

/// A character map in the wide form, holding every character of the world.
/// It gives 'A', 'B' and 'C' the letters they stand for, and the snowman
/// the third letter as well.
fn wide_cmap() -> Vec<u8> {
    let mut subtable: Vec<u8> = Vec::new();
    put_u16(&mut subtable, 12);
    put_u16(&mut subtable, 0);
    put_u32(&mut subtable, 64);
    put_u32(&mut subtable, 0);
    put_u32(&mut subtable, 4);
    for (character, glyph) in [(0x41u32, 1u32), (0x42, 2), (0x43, 3), (0x2603, 3)] {
        put_u32(&mut subtable, character);
        put_u32(&mut subtable, character);
        put_u32(&mut subtable, glyph);
    }
    character_map_of(&[(0, 4, subtable)])
}

/// A letter that is a square: four points that all sit on the curve.
fn square_glyph() -> Vec<u8> {
    let mut square: Vec<u8> = Vec::new();
    put_i16(&mut square, 1);
    put_i16(&mut square, 100);
    put_i16(&mut square, 0);
    put_i16(&mut square, 600);
    put_i16(&mut square, 600);
    put_u16(&mut square, 3);
    put_u16(&mut square, 0);
    for (across, down) in [(100i16, 0i16), (500, 0), (0, 600), (-500, 0)] {
        square.push(0x01);
        put_i16(&mut square, across);
        put_i16(&mut square, down);
    }
    square
}

/// A letter that is a square with a hole cut from it. The outer line runs
/// one way round and the hole the other, so the hole is left clear.
fn hollow_glyph() -> Vec<u8> {
    let mut hollow: Vec<u8> = Vec::new();
    put_i16(&mut hollow, 2);
    put_i16(&mut hollow, 100);
    put_i16(&mut hollow, 0);
    put_i16(&mut hollow, 600);
    put_i16(&mut hollow, 600);
    put_u16(&mut hollow, 3);
    put_u16(&mut hollow, 7);
    put_u16(&mut hollow, 0);
    for (across, down) in [(100i16, 0i16), (500, 0), (0, 600), (-500, 0)] {
        hollow.push(0x01);
        put_i16(&mut hollow, across);
        put_i16(&mut hollow, down);
    }
    // The hole runs from (100, 600) by (100, -500), (0, 400), (300, 0)
    // and (0, -400).
    for (across, down) in [(100i16, -500i16), (0, 400), (300, 0), (0, -400)] {
        hollow.push(0x01);
        put_i16(&mut hollow, across);
        put_i16(&mut hollow, down);
    }
    hollow
}

/// A letter built from the square at half its size and from the hollow
/// square moved by (150, 150).
fn built_glyph() -> Vec<u8> {
    let mut built: Vec<u8> = Vec::new();
    put_i16(&mut built, -1);
    put_i16(&mut built, 50);
    put_i16(&mut built, 0);
    put_i16(&mut built, 750);
    put_i16(&mut built, 650);
    // The first part: the square at half its size, its movement given in
    // whole words and its shape given as a scale of one half.
    put_u16(&mut built, 0x000B);
    put_u16(&mut built, 1);
    put_i16(&mut built, 0);
    put_i16(&mut built, 0);
    put_i16(&mut built, 8192);
    // The last part: the hollow square moved by (150, 150). A movement
    // past a single signed byte is given in whole words, as the format
    // requires.
    put_u16(&mut built, 0x0001);
    put_u16(&mut built, 2);
    put_i16(&mut built, 150);
    put_i16(&mut built, 150);
    built
}

/// The head of the test font: one thousand units to the em and the index
/// table in its long form.
fn test_head() -> Vec<u8> {
    let mut head: Vec<u8> = Vec::new();
    put_u32(&mut head, 0x0001_0000);
    put_u32(&mut head, 0);
    put_u32(&mut head, 0);
    put_u32(&mut head, 0x5F0F_3CF5);
    put_u16(&mut head, 0);
    put_u16(&mut head, 1000);
    head.extend_from_slice(&[0u8; 16]);
    put_i16(&mut head, 0);
    put_i16(&mut head, 0);
    put_i16(&mut head, 900);
    put_i16(&mut head, 700);
    put_u16(&mut head, 0);
    put_u16(&mut head, 0);
    put_i16(&mut head, 2);
    put_i16(&mut head, 1);
    put_i16(&mut head, 0);
    head
}

/// The vertical metrics of the test font: an ascent of 800 units, a
/// descent of 200 and an advance of 700 for every letter, `count` of
/// them.
fn test_hhea(count: u16) -> Vec<u8> {
    let mut hhea: Vec<u8> = Vec::new();
    put_u32(&mut hhea, 0x0001_0000);
    put_i16(&mut hhea, 800);
    put_i16(&mut hhea, -200);
    put_i16(&mut hhea, 0);
    put_u16(&mut hhea, 700);
    for _ in 0..11 {
        put_i16(&mut hhea, 0);
    }
    put_u16(&mut hhea, count);
    hhea
}

/// The count of the test font: `count` letters.
fn test_maxp(count: u16) -> Vec<u8> {
    let mut maxp: Vec<u8> = Vec::new();
    put_u32(&mut maxp, 0x0001_0000);
    put_u16(&mut maxp, count);
    maxp.extend_from_slice(&[0u8; 26]);
    maxp
}

/// The advances of the test font: 700 units for each of `count` letters.
fn test_hmtx(count: u16) -> Vec<u8> {
    let mut hmtx: Vec<u8> = Vec::new();
    for _ in 0..count {
        put_u16(&mut hmtx, 700);
        put_i16(&mut hmtx, 0);
    }
    hmtx
}

/// The tables of the test font, every one of them but the character map.
fn test_font_tables() -> BTreeMap<String, Vec<u8>> {
    let square = square_glyph();
    let hollow = hollow_glyph();
    let built = built_glyph();
    let mut glyf: Vec<u8> = Vec::new();
    glyf.extend_from_slice(&square);
    glyf.extend_from_slice(&hollow);
    glyf.extend_from_slice(&built);
    // The index table: one place more than there are letters, the first
    // letter holding nothing and each of the others starting where the
    // last ended.
    let mut loca: Vec<u8> = Vec::new();
    put_u32(&mut loca, 0);
    put_u32(&mut loca, 0);
    put_u32(&mut loca, square.len() as u32);
    put_u32(&mut loca, (square.len() + hollow.len()) as u32);
    put_u32(&mut loca, glyf.len() as u32);
    let mut tables: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    tables.insert("glyf".to_string(), glyf);
    tables.insert("head".to_string(), test_head());
    tables.insert("hhea".to_string(), test_hhea(4));
    tables.insert("hmtx".to_string(), test_hmtx(4));
    tables.insert("loca".to_string(), loca);
    tables.insert("maxp".to_string(), test_maxp(4));
    tables
}

/// The test font file: a letter that is a square, a letter that is a
/// square with a hole, and a letter built from the two. 'A', 'B' and 'C'
/// stand for them in turn.
fn test_font_file() -> Vec<u8> {
    let mut tables = test_font_tables();
    tables.insert(
        "cmap".to_string(),
        character_map_of(&[(3, 1, format_four_subtable(0x41, 0x43, -64))]),
    );
    assemble_font(&tables)
}

/// A font file with one letter whose right side is a curve: a square with
/// its right side pulled out by a point that does not sit on the curve.
fn curve_font_file() -> Vec<u8> {
    let mut letter: Vec<u8> = Vec::new();
    put_i16(&mut letter, 1);
    put_i16(&mut letter, 0);
    put_i16(&mut letter, 0);
    put_i16(&mut letter, 900);
    put_i16(&mut letter, 600);
    put_u16(&mut letter, 4);
    put_u16(&mut letter, 0);
    // Five points: four that sit on the curve and one, at (900, 300),
    // that pulls it out. Each point is given as a movement from the point
    // before it.
    for (flags, across, down) in [
        (0x01u8, 0i16, 0i16),
        (0x01, 600, 0),
        (0x00, 300, 300),
        (0x01, -300, 300),
        (0x01, -600, 0),
    ] {
        letter.push(flags);
        put_i16(&mut letter, across);
        put_i16(&mut letter, down);
    }
    let mut tables = test_font_tables();
    tables.insert("glyf".to_string(), letter.clone());
    let mut loca: Vec<u8> = Vec::new();
    put_u32(&mut loca, 0);
    put_u32(&mut loca, 0);
    put_u32(&mut loca, letter.len() as u32);
    tables.insert("loca".to_string(), loca);
    tables.insert("hhea".to_string(), test_hhea(2));
    tables.insert("hmtx".to_string(), test_hmtx(2));
    tables.insert("maxp".to_string(), test_maxp(2));
    // 'X' stands for the letter with the curve.
    tables.insert(
        "cmap".to_string(),
        character_map_of(&[(3, 1, format_four_subtable(0x58, 0x58, -87))]),
    );
    assemble_font(&tables)
}

/// A unique scratch path inside the project's target directory. The name
/// carries a counter, not a clock, so checks running in parallel never
/// share a file.
fn scratch_path(name: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let directory = PathBuf::from(
        std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "target/tmp".to_string()),
    );
    std::fs::create_dir_all(&directory).expect("the scratch directory can be made");
    directory.join(format!(
        "motion-check-{}-{}-{}.ttf",
        std::process::id(),
        name,
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ))
}

#[test]
fn a_letter_of_a_font_file_carries_the_metrics_the_file_gives_it() {
    let font = read_font_file(&test_font_file(), 0.01).expect("the font file is read");
    let mut names: Vec<char> = font.glyphs.keys().copied().collect();
    names.sort();
    assert_eq!(names, vec!['A', 'B', 'C'], "the font does not hold the letters it maps");
    for character in ['A', 'B', 'C'] {
        let glyph = font.glyphs.get(&character).expect("the font holds the letter");
        // The advance is 700 units and one em is 1000 units, so the pen
        // moves 44.8 cells. The letters stand on a line with an ascent of
        // 800 units and a descent of 200, cut into 51.2 and 12.8 cells.
        let scale = 64.0 / 1000.0;
        assert!(
            (glyph.advance - 700.0 * scale).abs() < 1e-9,
            "the letter {} moves the pen {}",
            character,
            glyph.advance
        );
        assert!(
            (glyph.ascent - 800.0 * scale).abs() < 1e-9,
            "the letter {} rises {}",
            character,
            glyph.ascent
        );
        assert!(
            (glyph.descent - 200.0 * scale).abs() < 1e-9,
            "the letter {} falls {}",
            character,
            glyph.descent
        );
        // Every letter is cut into the one box: the ink of the built
        // letter reaches 750 units across and the em is 1000 units wide,
        // which is 48 cells by 64.
        match &glyph.coverage {
            GlyphCoverage::Bitmap { width, height, .. } => {
                assert_eq!(
                    (*width, *height),
                    (48, 64),
                    "the letter {} is cut into the wrong box",
                    character
                );
            }
            other => panic!("the letter {} is cut as {other:?}", character),
        }
    }
}

#[test]
fn a_letter_cut_from_a_font_file_covers_the_area_the_file_gives_it() {
    let font = read_font_file(&test_font_file(), 0.01).expect("the font file is read");
    let scale = 64.0 / 1000.0;
    let per_unit = scale * scale;
    // The square is 500 by 600 units; the hollow one loses a 300 by 400
    // hole; the built one is the square at half its size laid under the
    // hollow one moved by (150, 150), and the two overlap by 50 by 150
    // units.
    let square = 500.0 * 600.0 * per_unit;
    let hollow = (500.0 * 600.0 - 300.0 * 400.0) * per_unit;
    let built = (500.0 * 600.0 * 0.25 + (500.0 * 600.0 - 300.0 * 400.0) - 50.0 * 150.0) * per_unit;
    for (character, expected) in [('A', square), ('B', hollow), ('C', built)] {
        let glyph = font.glyphs.get(&character).expect("the font holds the letter");
        let area = match &glyph.coverage {
            GlyphCoverage::Bitmap { data, .. } => data.iter().sum::<f64>(),
            other => panic!("the letter {} is cut as {:?}", character, other),
        };
        assert!(
            (area - expected).abs() < 1e-6,
            "the letter {} covers {area} and not {expected}",
            character
        );
    }
}

#[test]
fn the_letters_of_a_font_file_stand_on_one_line() {
    let font = read_font_file(&test_font_file(), 0.01).expect("the font file is read");
    let rows_of = |character: char| -> (usize, usize) {
        let glyph = font.glyphs.get(&character).expect("the font holds the letter");
        let (width, data) = match &glyph.coverage {
            GlyphCoverage::Bitmap { width, data, .. } => (*width as usize, data),
            other => panic!("the letter is cut as {other:?}"),
        };
        let mut first = None;
        let mut last = None;
        for row in 0..data.len() / width {
            if data[row * width..(row + 1) * width].iter().any(|value| *value > 0.0) {
                first.get_or_insert(row);
                last = Some(row);
            }
        }
        (first.expect("the letter covers ground"), last.expect("the letter covers ground"))
    };
    // The square of 'A' runs from 600 units down to nothing, which on the
    // line the font stands on is row 12 to row 51: the ascent of 800 units
    // less the top of the letter at 600 is 12.8 cells, and 800 units is
    // 51.2 cells.
    assert_eq!(rows_of('A'), (12, 51), "the letter A does not stand on the line");
    // The built letter carries the hollow square raised by 150 units:
    // the hollow reaches 750 units up, which stands 3.2 cells below the
    // top of the line, so the letter starts on row three.
    assert_eq!(rows_of('C'), (3, 51), "the letter C does not stand on the line");
    // The rows above and below the letters are clear.
    let glyph = font.glyphs.get(&'A').expect("the font holds the letter");
    let (width, data) = match &glyph.coverage {
        GlyphCoverage::Bitmap { width, data, .. } => (*width as usize, data),
        other => panic!("the letter is cut as {other:?}"),
    };
    for row in (0..12).chain(52..64) {
        assert!(
            data[row * width..(row + 1) * width].iter().all(|value| *value == 0.0),
            "row {row} of the letter A holds ground"
        );
    }
    // The columns either side of the square are clear too: the square
    // runs from cell 6.4 to cell 38.4.
    for column in (0..6).chain(39..48) {
        assert!(
            (0..64).all(|row| data[row * width + column] == 0.0),
            "column {column} of the letter A holds ground"
        );
    }
}

#[test]
fn a_letter_cut_from_a_font_file_is_drawn_in_a_template() {
    let mut book = FontBook::new();
    book.insert(
        "body",
        read_font_file(&test_font_file(), 0.01).expect("the font file is read"),
    );
    let template = Template {
        name: "a letter from a font file".to_string(),
        width: 64,
        height: 80,
        parameters: BTreeMap::new(),
        layers: vec![
            Layer::Shape(ShapeLayer {
                shape: ShapeSpec::Rectangle(Rect::new(0.0, 0.0, 64.0, 80.0)),
                fill: Some(Paint::Solid(Color::rgb(65535, 65535, 65535))),
                stroke: None,
                shadow: None,
                opacity: 1.0,
            }),
            Layer::Text(TextLayer {
                text: "A".to_string(),
                font: "body".to_string(),
                area: Rect::new(8.0, 8.0, 48.0, 64.0),
                layout: TextLayout::new(TextAlignment::Left, TextBaseline::Top, 1.0, 0.0, 64.0),
                color: Color::rgb(0, 0, 0),
                opacity: 1.0,
            }),
        ],
    };
    let picture = render_template(&template, &book, options(), &BTreeMap::new())
        .expect("the template is drawn");
    // The middle of the letter is covered by it: the letter stands at
    // (8, 8) and its square runs across the middle of the picture.
    assert_eq!(
        picture.pixel(30, 40).expect("the picture holds the pixel"),
        Pixel::from_color(Color::rgb(0, 0, 0)),
        "the letter is not drawn at the middle of the picture"
    );
    // Either side of it the plate shows through.
    let white = Pixel::from_color(Color::rgb(65535, 65535, 65535));
    assert_eq!(
        picture.pixel(9, 9).expect("the picture holds the pixel"),
        white,
        "the plate is not clear beside the letter"
    );
    assert_eq!(
        picture.pixel(60, 40).expect("the picture holds the pixel"),
        white,
        "the plate is not clear past the letter"
    );
}

#[test]
fn a_character_map_in_the_wide_form_is_read() {
    let mut tables = test_font_tables();
    tables.insert("cmap".to_string(), wide_cmap());
    let font = read_font_file(&assemble_font(&tables), 0.01).expect("the font file is read");
    let mut names: Vec<char> = font.glyphs.keys().copied().collect();
    names.sort();
    assert_eq!(
        names,
        vec!['A', 'B', 'C', '\u{2603}'],
        "the wide character map is not read"
    );
    // The snowman stands for the same letter as 'C'.
    let snowman = font.glyphs.get(&'\u{2603}').expect("the font holds the snowman");
    let letter = font.glyphs.get(&'C').expect("the font holds the letter C");
    assert_eq!(snowman.coverage, letter.coverage, "the snowman is not the letter C");
}

#[test]
fn the_character_map_the_font_file_prefers_is_the_one_it_reads() {
    let mut tables = test_font_tables();
    // The map of the Unicode platform holds 'Z' and the map of the
    // Windows platform holds 'A', 'B' and 'C'. The Windows map is the one
    // the font is read with.
    tables.insert(
        "cmap".to_string(),
        character_map_of(&[
            (0, 4, format_four_subtable(0x5A, 0x5A, -89)),
            (3, 1, format_four_subtable(0x41, 0x43, -64)),
        ]),
    );
    let font = read_font_file(&assemble_font(&tables), 0.01).expect("the font file is read");
    let mut names: Vec<char> = font.glyphs.keys().copied().collect();
    names.sort();
    assert_eq!(
        names,
        vec!['A', 'B', 'C'],
        "the character map the font prefers is not the one it is read with"
    );
}

#[test]
fn a_font_inside_a_collection_is_read() {
    let font = test_font_file();
    let mut collection: Vec<u8> = Vec::new();
    collection.extend_from_slice(b"ttcf");
    put_u32(&mut collection, 0x0001_0000);
    put_u32(&mut collection, 1);
    put_u32(&mut collection, 16);
    collection.extend_from_slice(&font);
    // The places of the tables of a collection are counted from the head
    // of the collection, so each of them is lifted past the header of the
    // collection.
    let count = u16::from_be_bytes([font[4], font[5]]) as usize;
    for index in 0..count {
        let from = 12 + index * 16 + 8;
        let to = 16 + 12 + index * 16 + 8;
        let offset =
            u32::from_be_bytes([font[from], font[from + 1], font[from + 2], font[from + 3]]) + 16;
        collection[to..to + 4].copy_from_slice(&offset.to_be_bytes());
    }
    let read = read_font_file(&collection, 0.01).expect("the collection is read");
    let alone = read_font_file(&font, 0.01).expect("the font file is read");
    assert_eq!(
        read, alone,
        "the font of the collection is not the font of the file"
    );
}

#[test]
fn a_file_that_is_not_a_font_is_refused() {
    let refused = read_font_file(b"this is not a font file at all", 0.01);
    let message = refused.expect_err("a file that is not a font is read as one");
    assert!(
        message.contains("not the head of a font"),
        "the refusal does not name the fault: {message}"
    );
    // Nor is a file too short to hold an offset table a font.
    let refused = read_font_file(b"short", 0.01);
    let message = refused.expect_err("a file too short is read as a font");
    assert!(
        message.contains("too short"),
        "the refusal does not name the fault: {message}"
    );
    // Nor is a curve cut to no flatness at all.
    let refused = read_font_file(&test_font_file(), 0.0);
    let message = refused.expect_err("a curve cut to no flatness is cut");
    assert!(
        message.contains("greater than zero"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn a_font_file_that_is_cut_short_is_refused() {
    let mut file = test_font_file();
    let half = file.len() / 2;
    file.truncate(half);
    let refused = read_font_file(&file, 0.01);
    let message = refused.expect_err("a font file cut in half is read as one");
    assert!(
        message.contains("past the end of the file"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn a_font_without_a_character_map_is_refused() {
    let tables = test_font_tables();
    let refused = read_font_file(&assemble_font(&tables), 0.01);
    let message = refused.expect_err("a font without a character map is read");
    assert!(
        message.contains("cmap"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn a_character_map_with_an_odd_number_of_half_segments_is_refused() {
    let mut subtable = format_four_subtable(0x41, 0x43, -64);
    // Three half-segments is an odd number, so the ends and the starts
    // cannot be cut in half.
    subtable[6] = 0;
    subtable[7] = 3;
    let mut tables = test_font_tables();
    tables.insert("cmap".to_string(), character_map_of(&[(3, 1, subtable)]));
    let refused = read_font_file(&assemble_font(&tables), 0.01);
    let message = refused.expect_err("a character map of an odd number of half-segments is read");
    assert!(
        message.contains("odd number of half-segments"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn a_letter_built_from_itself_is_refused() {
    // A letter whose one part is itself would be built from itself for
    // ever.
    let mut built: Vec<u8> = Vec::new();
    put_i16(&mut built, -1);
    put_i16(&mut built, 0);
    put_i16(&mut built, 0);
    put_i16(&mut built, 100);
    put_i16(&mut built, 100);
    put_u16(&mut built, 0x0000);
    put_u16(&mut built, 2);
    built.push(0);
    built.push(0);

    let square = square_glyph();
    let mut glyf: Vec<u8> = Vec::new();
    glyf.extend_from_slice(&square);
    glyf.extend_from_slice(&built);
    let mut loca: Vec<u8> = Vec::new();
    put_u32(&mut loca, 0);
    put_u32(&mut loca, 0);
    put_u32(&mut loca, square.len() as u32);
    put_u32(&mut loca, glyf.len() as u32);
    put_u32(&mut loca, glyf.len() as u32);
    let mut tables = test_font_tables();
    tables.insert("glyf".to_string(), glyf);
    tables.insert("loca".to_string(), loca);
    // 'A' stands for the letter that is built from itself.
    tables.insert(
        "cmap".to_string(),
        character_map_of(&[(3, 1, format_four_subtable(0x41, 0x41, -63))]),
    );
    let refused = read_font_file(&assemble_font(&tables), 0.01);
    let message = refused.expect_err("a letter built from itself is read");
    assert!(
        message.contains("itself"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn the_index_table_may_point_past_the_glyph_data() {
    let mut tables = test_font_tables();
    let mut loca: Vec<u8> = Vec::new();
    put_u32(&mut loca, 0);
    put_u32(&mut loca, 0);
    put_u32(&mut loca, square_glyph().len() as u32);
    put_u32(&mut loca, 9999);
    put_u32(&mut loca, 9999);
    tables.insert("loca".to_string(), loca);
    let refused = read_font_file(&assemble_font(&tables), 0.01);
    let message = refused.expect_err("an index table past the glyph data is read");
    assert!(
        message.contains("past the end of the glyph data"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn the_index_table_may_take_a_form_that_is_neither_short_nor_long() {
    let mut head = test_head();
    head[50] = 0;
    head[51] = 2;
    let mut tables = test_font_tables();
    tables.insert("head".to_string(), head);
    let refused = read_font_file(&assemble_font(&tables), 0.01);
    let message = refused.expect_err("an index table of another form is read");
    assert!(
        message.contains("index table the form 2"),
        "the refusal does not name the fault: {message}"
    );
}

#[test]
fn the_index_table_can_be_written_in_the_short_form() {
    let square = square_glyph();
    let hollow = hollow_glyph();
    let built = built_glyph();
    let mut head = test_head();
    head[50] = 0;
    head[51] = 0;
    let mut glyf: Vec<u8> = Vec::new();
    glyf.extend_from_slice(&square);
    glyf.extend_from_slice(&hollow);
    glyf.extend_from_slice(&built);
    let mut loca: Vec<u8> = Vec::new();
    put_u16(&mut loca, 0);
    put_u16(&mut loca, 0);
    put_u16(&mut loca, (square.len() / 2) as u16);
    put_u16(&mut loca, ((square.len() + hollow.len()) / 2) as u16);
    put_u16(&mut loca, (glyf.len() / 2) as u16);
    let mut tables = test_font_tables();
    tables.insert(
        "cmap".to_string(),
        character_map_of(&[(3, 1, format_four_subtable(0x41, 0x43, -64))]),
    );
    tables.insert("head".to_string(), head);
    tables.insert("loca".to_string(), loca);
    let short = read_font_file(&assemble_font(&tables), 0.01).expect("the font file is read");
    let long = read_font_file(&test_font_file(), 0.01).expect("the font file is read");
    assert_eq!(
        short, long,
        "the short and the long index tables do not agree"
    );
}

#[test]
fn a_curve_of_a_font_file_is_cut_to_the_flatness_it_is_given() {
    let font = read_font_file(&curve_font_file(), 0.01).expect("the font file is read");
    let glyph = font.glyphs.get(&'X').expect("the font holds the letter");
    let area = match &glyph.coverage {
        GlyphCoverage::Bitmap { data, .. } => data.iter().sum::<f64>(),
        other => panic!("the letter is cut as {other:?}"),
    };
    // The letter is a square of 600 by 600 units with its right side
    // pulled out by a point 300 units off the chord. The bulge of a
    // quadratic curve is two thirds of the triangle it pulls: 60000
    // square units. One square unit stands for the square of the share
    // one unit of the file takes in a cell.
    let scale = 64.0 / 1000.0;
    let per_unit = scale * scale;
    let expected = (600.0 * 600.0 + 60000.0) * per_unit;
    assert!(
        (area - expected).abs() < 0.05,
        "the curve was cut to an area of {area} and not {expected}"
    );
}

#[test]
fn a_font_file_is_read_from_the_place_it_is_given() {
    let path = scratch_path("font");
    std::fs::write(&path, test_font_file()).expect("the font file can be written");
    let font = load_font_file(&path, 0.01).expect("the font file is read from its place");
    let alone = read_font_file(&test_font_file(), 0.01).expect("the font file is read");
    assert_eq!(
        font, alone,
        "the font read from its place is not the font of the file"
    );
    std::fs::remove_file(&path).expect("the scratch file can be removed");
    // A place that holds no font file is refused with a message that
    // names the place.
    let refused = load_font_file(&scratch_path("missing"), 0.01);
    let message = refused.expect_err("a place that holds no font file is read");
    assert!(
        message.contains("could not be read"),
        "the refusal does not name the fault: {message}"
    );
}

// ---------------------------------------------------------------------------
// The side-by-side drawing of a template
// ---------------------------------------------------------------------------

#[test]
fn a_template_of_many_layers_is_drawn_whole_and_the_same_every_time() {
    // More layers than any machine has cores: every layer must be drawn,
    // and the picture must not depend on the order the threads take the
    // work up.
    let mut layers = Vec::new();
    for index in 0..300 {
        layers.push(Layer::Shape(ShapeLayer {
            shape: ShapeSpec::Rectangle(Rect::new(
                f64::from(index % 20),
                f64::from(index / 20),
                1.0,
                1.0,
            )),
            fill: Some(Paint::Solid(Color::rgb(65535, 65535, 65535))),
            stroke: None,
            shadow: None,
            opacity: 1.0,
        }));
    }
    let template = Template {
        name: "many layers".to_string(),
        width: 20,
        height: 15,
        parameters: BTreeMap::new(),
        layers,
    };
    let first = render_template(&template, &FontBook::new(), options(), &BTreeMap::new())
        .expect("the template is drawn");
    let second = render_template(&template, &FontBook::new(), options(), &BTreeMap::new())
        .expect("the template is drawn");
    assert_eq!(
        first.pixels(),
        second.pixels(),
        "the same template drew two different pictures"
    );
    // Every one of the 300 layers covers one pixel of the picture, and no
    // pixel twice.
    let covered = first.pixels().iter().filter(|pixel| pixel.a == 65535).count();
    assert_eq!(covered, 300, "the layers of the template were not all drawn");
}

#[test]
fn the_layers_of_a_template_are_laid_over_in_the_order_it_gives() {
    let template = Template {
        name: "two plates".to_string(),
        width: 32,
        height: 24,
        parameters: BTreeMap::new(),
        layers: vec![
            Layer::Shape(ShapeLayer {
                shape: ShapeSpec::Rectangle(Rect::new(0.0, 0.0, 32.0, 24.0)),
                fill: Some(Paint::Solid(Color::rgb(65535, 0, 0))),
                stroke: None,
                shadow: None,
                opacity: 1.0,
            }),
            Layer::Shape(ShapeLayer {
                shape: ShapeSpec::Rectangle(Rect::new(16.0, 8.0, 16.0, 8.0)),
                fill: Some(Paint::Solid(Color::rgb(0, 0, 65535))),
                stroke: None,
                shadow: None,
                opacity: 0.5,
            }),
        ],
    };
    let picture = render_template(&template, &FontBook::new(), options(), &BTreeMap::new())
        .expect("the template is drawn");
    // The second plate is laid over the first: where they overlap the
    // blue stands over the red at half its opacity, and where only the
    // red stands it is the red itself.
    let blue = Pixel::from_color(Color::new(0, 0, 65535, 32768));
    let red = Pixel::from_color(Color::rgb(65535, 0, 0));
    let covered = picture.pixel(24, 12).expect("the picture holds the pixel");
    assert_eq!(
        covered,
        Pixel::over(blue, red),
        "the blue plate is not laid over the red one"
    );
    let only_red = picture.pixel(8, 4).expect("the picture holds the pixel");
    assert_eq!(only_red, red, "the red plate is not the red it was given");
}
