// ---------------------------------------------------------------------------
// The motion graphics compositor: the coverage of an edge, the paint of a
// shape, the shadow it casts, the arithmetic of the compositor and the
// template that holds it all together.
// ---------------------------------------------------------------------------

#[path = "../src/motion_graphics.rs"]
mod motion_graphics;

use std::collections::BTreeMap;

use motion_graphics::{
    layout_text, render_template, BezierSegment, Color, FillRule, Font, FontBook, Glyph,
    GlyphCoverage, Join, Layer, LinearGradient, Paint, Painter, Path, Pixel, Point, RadialGradient,
    Rect, RenderOptions, Shadow, ShapeLayer, ShapeSpec, Stroke, Template, TextAlignment,
    TextBaseline, TextLayer, TextLayout, FORMAT,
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
        assert_eq!(
            row.chars().count() as u32,
            width,
            "every row of a letter is the same width"
        );
        for mark in row.chars() {
            data.push(if mark == '#' { 1.0 } else { 0.0 });
        }
    }
    GlyphCoverage::Bitmap {
        width,
        height,
        data,
    }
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
        Glyph::new(
            6.0,
            4.0,
            1.0,
            bitmap_glyph(&["####", "#  #", "#  #", "####"]),
        ),
    );
    font.insert(
        'B',
        Glyph::new(
            6.0,
            4.0,
            1.0,
            bitmap_glyph(&["####", "#  #", "#  #", "####"]),
        ),
    );
    font
}

/// The font whose two letters differ: a filled block and a hollow one.
fn distinct_font() -> Font {
    let mut font = Font::new();
    font.insert(
        'A',
        Glyph::new(
            6.0,
            4.0,
            1.0,
            bitmap_glyph(&["####", "####", "####", "####"]),
        ),
    );
    font.insert(
        'B',
        Glyph::new(
            6.0,
            4.0,
            1.0,
            bitmap_glyph(&["#  #", "#  #", "#  #", "#  #"]),
        ),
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
    assert!(
        coverages[0] > 0.99,
        "the edge of the shape does not start full"
    );
    assert!(
        coverages[4] < 0.51,
        "the edge of the shape does not end half"
    );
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
    assert!(
        coverage.value(1, 1) > 0.99,
        "the body of the shape is not filled"
    );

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
    assert!(
        surface
            .coverage(15, 6)
            .expect("the picture holds the pixel")
            > 0.99
    );
    assert!(surface.coverage(1, 6).expect("the picture holds the pixel") < 1e-6);
    assert!(
        surface
            .coverage(16, 6)
            .expect("the picture holds the pixel")
            < 1e-6
    );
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
        painter.fill(
            &Path::rectangle(Rect::new(0.0, 0.0, 11.0, 4.0)),
            &gradient,
            FillRule::NonZero,
        );
    }
    let left = surface.pixel(0, 0).expect("the picture holds the pixel");
    let middle = surface.pixel(5, 0).expect("the picture holds the pixel");
    let right = surface.pixel(10, 0).expect("the picture holds the pixel");
    assert!(
        left.r < 4000,
        "the gradient starts at {} and not at nothing",
        left.r
    );
    assert!(
        (i32::from(middle.r) - 32767).abs() < 200,
        "the middle of the gradient holds {} and not the middle of the two ends",
        middle.r
    );
    assert!(
        right.r > 61500,
        "the gradient ends at {} and not at the end",
        right.r
    );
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
        painter.fill(
            &Path::rectangle(Rect::new(0.0, 0.0, 9.0, 9.0)),
            &gradient,
            FillRule::NonZero,
        );
    }
    let centre = surface.pixel(4, 4).expect("the picture holds the pixel");
    let corner = surface.pixel(0, 0).expect("the picture holds the pixel");
    assert!(
        centre.r > 60000,
        "the centre of the gradient holds {}",
        centre.r
    );
    assert!(
        corner.r < 6000,
        "the edge of the gradient holds {}",
        corner.r
    );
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
        painter.fill(
            &Path::rectangle(Rect::new(0.0, 0.0, 11.0, 2.0)),
            &gradient,
            FillRule::NonZero,
        );
    }
    let last = surface.pixel(10, 0).expect("the picture holds the pixel");
    assert!(
        last.a < 200,
        "the end of the fade holds an alpha of {}",
        last.a
    );
    assert!(
        last.r < 200,
        "the end of the fade holds a red of {}",
        last.r
    );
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
    assert!(
        surface
            .coverage(5, 10)
            .expect("the picture holds the pixel")
            > 0.99
    );
    assert!(
        surface
            .coverage(6, 10)
            .expect("the picture holds the pixel")
            > 0.99
    );
    assert!(
        surface
            .coverage(3, 10)
            .expect("the picture holds the pixel")
            > 0.99
    );
    assert!(
        surface
            .coverage(4, 10)
            .expect("the picture holds the pixel")
            > 0.99
    );
    // The middle of the shape is left alone.
    assert!(
        surface
            .coverage(10, 10)
            .expect("the picture holds the pixel")
            < 1e-9
    );
    // And nothing lies beyond the stroke.
    assert!(
        surface
            .coverage(18, 10)
            .expect("the picture holds the pixel")
            < 1e-9
    );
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
            if surface
                .coverage(column, 15)
                .expect("the picture holds the pixel")
                > 0.5
            {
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
    for (surface, join) in [(&mut rounded, Join::Round), (&mut cut, Join::Bevel)] {
        let stroke = Stroke::new(
            6.0,
            Paint::Solid(Color::rgb(65535, 65535, 65535)),
            join,
            0.05,
        );
        let mut painter = Painter::new(surface, options());
        painter.stroke(&shape, &stroke, FillRule::NonZero);
    }
    let rounded_area = rounded
        .pixels()
        .iter()
        .map(|pixel| pixel.a as f64)
        .sum::<f64>();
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
    let beyond = surface
        .coverage(14, 8)
        .expect("the picture holds the pixel");
    assert!(beyond > 0.05, "the shadow beyond the shape holds {beyond}");
    // And nowhere near the shape.
    let away = surface.coverage(0, 0).expect("the picture holds the pixel");
    assert!(
        away < 1e-6,
        "the shadow reaches the far corner of the picture"
    );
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
    let near = surface
        .coverage(11, 6)
        .expect("the picture holds the pixel");
    let far = surface
        .coverage(15, 6)
        .expect("the picture holds the pixel");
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
    let edge = surface
        .coverage(10, 7)
        .expect("the picture holds the pixel");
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
    assert_eq!(
        result, source,
        "an opaque source does not cover the destination"
    );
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
    assert_eq!(
        result, destination,
        "a clear source changes the destination"
    );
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
    assert!(
        worst <= 1.0,
        "the compositor is {worst} steps away from the exact value"
    );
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
    assert!(
        (gap - 2.0).abs() < 1e-9,
        "the gap between the letters is {gap}"
    );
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
    font.insert('A', Glyph::new(6.0, 6.0, 1.0, distance_glyph(6)));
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
    assert!(
        surface
            .coverage(11, 11)
            .expect("the picture holds the pixel")
            < 1e-6
    );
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
    let text = template
        .to_json_string()
        .expect("the template is written out");
    let read = Template::from_json_str(&text).expect("the template is read back");
    assert_eq!(
        read, template,
        "the template does not survive the written form"
    );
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
    assert!(
        refused.is_err(),
        "a document of another format is read as a template"
    );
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
    let text = template()
        .to_json_string()
        .expect("the template is written out");
    for word in ["user", "host", "author", "creator", "machine", "owner"] {
        assert!(!text.contains(word), "the document mentions {word}");
    }
}

#[test]
fn a_parameter_is_laid_into_the_text_of_a_template() {
    let template = template();
    let mut given = BTreeMap::new();
    given.insert("title".to_string(), "B".to_string());
    let picture =
        render_template(&template, &book(), options(), &given).expect("the template is drawn");
    assert_eq!(picture.width(), 64);
    assert_eq!(picture.height(), 24);

    // The letter that was asked for is the one that was drawn: the filled
    // block of the first letter and the hollow one of the second give
    // different pictures.
    let mut other = BTreeMap::new();
    other.insert("title".to_string(), "A".to_string());
    let second =
        render_template(&template, &book(), options(), &other).expect("the template is drawn");
    assert_ne!(
        picture.pixels(),
        second.pixels(),
        "the parameter made no difference to the picture"
    );

    // The plate of the template is drawn either way.
    assert!(
        picture
            .coverage(6, 12)
            .expect("the picture holds the pixel")
            > 0.5
    );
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
