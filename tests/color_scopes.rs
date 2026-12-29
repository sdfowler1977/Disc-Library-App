//! Checks for the colour grading, the cube look up tables and the scopes.
//!
//! The module under test is pulled in by path because the package has no
//! library target of its own.
//!
//! Every check is held against a number computed here from the published
//! standard rather than against a number the module produced, so a check that
//! agrees with the module agrees with the standard and not with itself. The
//! pictures are the bars of the standard at full scale and a deterministic
//! sequence that covers the range, and the checks that read a picture through
//! several worker counts prove that the bands are joined in order rather than
//! in whatever order the workers happened to finish.

#[path = "../src/memory_budget.rs"]
pub mod memory_budget;

#[path = "../src/color_scopes.rs"]
mod color_scopes;

use color_scopes::{
    CubeLut, CurvePoint, Frame, Grade, GradingPipeline, Hsl, HslRange, Key, KeyCorrection, Keyer,
    ToneCurve, ToneMaps, Wheel, BLUE_DIFFERENCE_SCALE, CHROMA_EDGE, EIGHT_BIT_LEVELS, LEVELS,
    LUMA_WEIGHTS, PEAK, RED_DIFFERENCE_SCALE, VIDEO_HIGH, VIDEO_LOW,
};
use serde_json::json;

/// The width of one bar of the test picture, in columns.
const BAR_WIDTH: usize = 4;
/// The height of the test picture, in rows.
const BAR_HEIGHT: usize = 8;
/// The number of bars of the test picture.
const BAR_COUNT: usize = 8;
/// The number of samples one bar of the test picture holds.
const BAR_SAMPLES: usize = BAR_WIDTH * BAR_HEIGHT;

/// The bars of the test picture: black and the seven colours of the standard,
/// every colour at full scale, in the order the scopes read them.
fn bars() -> [[u16; 3]; BAR_COUNT] {
    let peak = PEAK;
    [
        [0, 0, 0],
        [peak, 0, 0],
        [0, peak, 0],
        [0, 0, peak],
        [0, peak, peak],
        [peak, 0, peak],
        [peak, peak, 0],
        [peak, peak, peak],
    ]
}

/// The test picture: every bar of the standard side by side, one bar of
/// columns wide and several rows tall.
fn test_picture() -> Frame {
    let bars = bars();
    let mut frame = Frame::new(BAR_COUNT * BAR_WIDTH, BAR_HEIGHT).expect("a picture");
    for (index, bar) in bars.iter().enumerate() {
        for y in 0..BAR_HEIGHT {
            for x in index * BAR_WIDTH..(index + 1) * BAR_WIDTH {
                frame.set(x, y, *bar);
            }
        }
    }
    frame
}

/// A picture whose samples are a deterministic sequence that covers the range.
///
/// The sequence is a linear congruential generator with a fixed start, so
/// every run of the checks reads the same picture and a check that agrees
/// agrees every time.
fn varied_picture(width: usize, height: usize) -> Frame {
    let mut frame = Frame::new(width, height).expect("a picture");
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    for y in 0..height {
        for x in 0..width {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            frame.set(
                x,
                y,
                [
                    (state >> 33) as u16,
                    (state >> 21) as u16,
                    (state >> 9) as u16,
                ],
            );
        }
    }
    frame
}

/// A cube table whose every node is the identity: the node at a place of the
/// grid holds that place.
fn identity_table(size: usize) -> CubeLut {
    let mut samples = Vec::with_capacity(size * size * size);
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                samples.push([
                    red as f64 / (size - 1) as f64,
                    green as f64 / (size - 1) as f64,
                    blue as f64 / (size - 1) as f64,
                ]);
            }
        }
    }
    CubeLut {
        title: None,
        size,
        samples,
        one_dimensional: None,
        domain_low: [0.0; 3],
        domain_high: [1.0; 3],
    }
}

/// A range that holds every colour at every saturation and luminance.
fn whole_range() -> HslRange {
    HslRange::everything()
}

/// The luma of one sample, read off the coefficients the standard publishes.
fn expected_luma(sample: [u16; 3]) -> u16 {
    let value = LUMA_WEIGHTS[0] * sample[0] as f64
        + LUMA_WEIGHTS[1] * sample[1] as f64
        + LUMA_WEIGHTS[2] * sample[2] as f64;
    value.round() as u16
}

/// The cell of the plot grid one difference signal falls into, read here from
/// the square the signals live in.
fn cell_of(value: f64, cells: usize) -> usize {
    let place = ((value + CHROMA_EDGE) / (2.0 * CHROMA_EDGE) * cells as f64).floor();
    (place as usize).min(cells - 1)
}

// ---------------------------------------------------------------------------
// The picture and its precision
// ---------------------------------------------------------------------------

/// A picture lifted from eight bit planes carries every value it had, and a
/// picture put back to eight bits carries every value it had.
#[test]
fn eight_bit_pictures_cross_the_sixteen_bit_plane_whole() {
    let red = vec![0u8, 1, 128, 255];
    let green = vec![7u8, 64, 191, 254];
    let blue = vec![255u8, 0, 63, 128];
    let frame = Frame::from_eight_bit(2, 2, &red, &green, &blue).expect("the picture is built");
    // The planes are held row by row, so the sample at a position is the one
    // at that place in every plane.
    assert_eq!(frame.sample(0, 0), [0, 7 * 257, 255 * 257]);
    assert_eq!(frame.sample(1, 0), [1 * 257, 64 * 257, 0]);
    assert_eq!(frame.sample(0, 1), [128 * 257, 191 * 257, 63 * 257]);
    assert_eq!(frame.sample(1, 1), [255 * 257, 254 * 257, 128 * 257]);

    let (narrow_red, narrow_green, narrow_blue) = frame.to_eight_bit();
    assert_eq!(narrow_red, red);
    assert_eq!(narrow_green, green);
    assert_eq!(narrow_blue, blue);
}

/// A picture that carries one value in the eight bit plane is refused when a
/// plane is short, and a picture of no size is refused.
#[test]
fn a_picture_that_does_not_hold_its_geometry_is_refused() {
    let error = Frame::from_eight_bit(2, 2, &[0; 4], &[0, 1, 2], &[0; 4])
        .expect_err("a short plane is refused");
    assert!(
        error.contains("green"),
        "the refusal names the plane: {error}"
    );
    assert!(Frame::new(0, 4).is_err(), "a picture of no width");
    assert!(Frame::new(4, 0).is_err(), "a picture of no height");
}

/// The luma of a sample is the weighted sum the standard publishes.
#[test]
fn luma_is_the_published_weighted_sum() {
    let frame = test_picture();
    let luma = frame.luma();
    for (index, bar) in bars().iter().enumerate() {
        assert_eq!(
            luma[index * BAR_WIDTH],
            expected_luma(*bar),
            "the luma of the bar at {index}"
        );
    }
    // The coefficients the standard publishes for the range sum to one, so a
    // white sample carries the whole of the range as its luma.
    assert!((LUMA_WEIGHTS[0] + LUMA_WEIGHTS[1] + LUMA_WEIGHTS[2] - 1.0).abs() < 1e-12);
    assert_eq!(expected_luma([PEAK, PEAK, PEAK]), PEAK);
}

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

/// A grading with every wheel neutral leaves the picture exactly as it was,
/// sample for sample, over a picture that covers the range.
#[test]
fn neutral_grade_leaves_the_picture_alone() {
    let frame = varied_picture(64, 32);
    for workers in [1, 3, 8] {
        let graded = Grade::neutral()
            .apply(&frame, workers)
            .expect("the grading runs");
        assert_eq!(
            graded, frame,
            "the grading moved a sample at {workers} workers"
        );
    }
}

/// The tone curves that are the straight line leave the picture alone.
#[test]
fn neutral_tone_curves_leave_the_picture_alone() {
    let frame = varied_picture(64, 32);
    let toned = ToneMaps::neutral()
        .apply(&frame, 4)
        .expect("the curves run");
    assert_eq!(toned, frame);
}

/// A keyer with no keys leaves the picture alone.
#[test]
fn empty_keyer_leaves_the_picture_alone() {
    let frame = varied_picture(32, 16);
    let keyed = Keyer::new(Vec::new())
        .apply(&frame, 4)
        .expect("the keyer runs");
    assert_eq!(keyed, frame);
}

/// A key whose correction is neutral and whose range holds everything leaves
/// the picture alone.
#[test]
fn neutral_key_leaves_the_picture_alone() {
    let frame = varied_picture(32, 16);
    let keyer = Keyer::new(vec![Key {
        range: whole_range(),
        correction: KeyCorrection::neutral(),
    }]);
    let keyed = keyer.apply(&frame, 4).expect("the keyer runs");
    assert_eq!(keyed, frame);
}

/// A table whose every node is the identity maps a picture to itself, over a
/// picture that covers the range and at a grid finer than the samples.
#[test]
fn identity_table_leaves_the_picture_alone() {
    let frame = varied_picture(32, 16);
    for size in [2, 3, 5] {
        let table = identity_table(size);
        let mapped = table.apply(&frame, 4).expect("the table runs");
        assert_eq!(mapped, frame, "the table moved a sample at size {size}");
    }
}

/// A pipeline with nothing in it is the identity.
#[test]
fn empty_pipeline_leaves_the_picture_alone() {
    let frame = varied_picture(48, 24);
    let graded = GradingPipeline::neutral()
        .apply(&frame, 4)
        .expect("the pipeline runs");
    assert_eq!(graded, frame);

    // A solid picture is a picture too, and the empty pipeline leaves a
    // picture that carries one value in every sample alone as well.
    let solid = Frame::solid(16, 8, 0x8000).expect("a picture");
    let graded = GradingPipeline::neutral()
        .apply(&solid, 4)
        .expect("the pipeline runs");
    assert_eq!(graded, solid);
}

// ---------------------------------------------------------------------------
// The three-way grading
// ---------------------------------------------------------------------------

/// The shadow wheel lifts the blacks by the amount it carries and leaves the
/// whites where they are, because its control is worth nothing at white.
#[test]
fn shadow_wheel_lifts_the_blacks_and_leaves_the_whites() {
    let mut frame = Frame::new(2, 1).expect("a picture");
    frame.set(0, 0, [0, 0, 0]);
    frame.set(1, 0, [PEAK, PEAK, PEAK]);

    let mut grade = Grade::neutral();
    grade.lift = Wheel::new(0.25, 0.0, 0.0);
    let graded = grade.apply(&frame, 1).expect("the grading runs");

    let lifted = (0.25 * PEAK as f64).round() as u16;
    assert_eq!(graded.sample(0, 0), [lifted, 0, 0], "the black moved");
    assert_eq!(graded.sample(1, 0), [PEAK, PEAK, PEAK], "the white moved");

    // The same control in the other direction crushes the black.
    let mut grade = Grade::neutral();
    grade.lift = Wheel::new(-0.25, 0.0, 0.0);
    let graded = grade.apply(&frame, 1).expect("the grading runs");
    assert_eq!(graded.sample(0, 0), [0, 0, 0], "the crushed black");
    assert_eq!(graded.sample(1, 0), [PEAK, PEAK, PEAK], "the white moved");
}

/// The midtone wheel turns the power of the midtones around the mid grey and
/// leaves black and white where they are.
#[test]
fn midtone_wheel_moves_the_midtones_and_leaves_both_ends() {
    let mut frame = Frame::new(4, 1).expect("a picture");
    frame.set(0, 0, [0, 0, 0]);
    frame.set(1, 0, [16384, 16384, 16384]);
    frame.set(2, 0, [49152, 49152, 49152]);
    frame.set(3, 0, [PEAK, PEAK, PEAK]);

    let mut grade = Grade::neutral();
    grade.gamma = Wheel::new(0.5, 0.5, 0.5);
    let graded = grade.apply(&frame, 1).expect("the grading runs");

    let pivot = 0.5;
    let exponent = 1.5;
    for (x, sample) in [(1u16, 16384u16), (2, 49152)] {
        let value = sample as f64 / PEAK as f64;
        let expected = if value <= pivot {
            pivot * (value / pivot).powf(exponent)
        } else {
            pivot + (1.0 - pivot) * ((value - pivot) / (1.0 - pivot)).powf(exponent)
        };
        let expected = (expected * PEAK as f64).round() as u16;
        let moved = graded.sample(x as usize, 0);
        assert_eq!(
            moved,
            [expected, expected, expected],
            "the midtone at sample {sample}"
        );
    }
    assert_eq!(graded.sample(0, 0), [0, 0, 0], "the black moved");
    assert_eq!(graded.sample(3, 0), [PEAK, PEAK, PEAK], "the white moved");
}

/// The highlight wheel scales the whole signal, and a sample that the scale
/// pushes past the top of the range is held at the top of it.
#[test]
fn highlight_wheel_scales_the_highlights() {
    let mut frame = Frame::new(2, 1).expect("a picture");
    frame.set(0, 0, [16384, 8192, 4096]);
    frame.set(1, 0, [PEAK, PEAK, PEAK]);

    let mut grade = Grade::neutral();
    grade.gain = Wheel::new(0.5, 0.5, 0.5);
    let graded = grade.apply(&frame, 1).expect("the grading runs");

    assert_eq!(graded.sample(0, 0), [24576, 12288, 6144], "the scale");
    assert_eq!(
        graded.sample(1, 0),
        [PEAK, PEAK, PEAK],
        "the top of the range"
    );
}

/// The three wheels are worked in the order the zones are: shadows, then
/// midtones, then highlights.
#[test]
fn the_wheels_are_worked_in_order() {
    let mut frame = Frame::new(1, 1).expect("a picture");
    frame.set(0, 0, [20000, 20000, 20000]);

    let mut grade = Grade::neutral();
    grade.lift = Wheel::new(0.1, 0.0, 0.0);
    grade.gamma = Wheel::new(0.25, 0.0, 0.0);
    grade.gain = Wheel::new(0.1, 0.0, 0.0);
    let graded = grade.apply(&frame, 1).expect("the grading runs");

    let value = 20000.0 / PEAK as f64;
    let lifted = value + 0.1 * (1.0 - value);
    let mid = 0.5 * (lifted / 0.5).powf(1.25);
    let scaled = mid * 1.1;
    let expected = (scaled * PEAK as f64).round() as u16;
    assert_eq!(graded.sample(0, 0), [expected, 20000, 20000], "the order");
}

/// A midtone wheel that carries the midtones past the point where they invert
/// is refused, and so is a highlight wheel that carries the highlights past
/// black.
#[test]
fn wheels_that_turn_the_picture_over_are_refused() {
    let frame = Frame::new(1, 1).expect("a picture");

    let mut grade = Grade::neutral();
    grade.gamma = Wheel::new(-1.5, 0.0, 0.0);
    let error = grade
        .apply(&frame, 1)
        .expect_err("an inverting midtone wheel is refused");
    assert!(error.contains("invert"), "the refusal says why: {error}");

    let mut grade = Grade::neutral();
    grade.gain = Wheel::new(-1.5, 0.0, 0.0);
    let error = grade
        .apply(&frame, 1)
        .expect_err("a past-black highlight wheel is refused");
    assert!(error.contains("black"), "the refusal says why: {error}");

    let mut grade = Grade::neutral();
    grade.pivot = 0.0;
    let error = grade
        .apply(&frame, 1)
        .expect_err("a pivot at the edge of the picture is refused");
    assert!(
        error.contains("midtone control"),
        "the refusal says why: {error}"
    );

    let mut grade = Grade::neutral();
    grade.lift = Wheel::new(f64::NAN, 0.0, 0.0);
    assert!(
        grade.apply(&frame, 1).is_err(),
        "a wheel that is not a number"
    );
}

// ---------------------------------------------------------------------------
// The tone curves
// ---------------------------------------------------------------------------

/// The curve that is the straight line maps every place to itself.
#[test]
fn line_curve_is_the_line() {
    let curve = ToneCurve::line();
    for step in 0..=1000 {
        let place = step as f64 / 1000.0;
        assert!(
            (curve.map(place) - place).abs() < 1e-12,
            "the line moved at {place}"
        );
    }
}

/// A curve through its control points passes through them, rises and falls
/// where the points do, and never leaves the values of the points around it.
#[test]
fn curve_passes_through_its_points_without_overshooting() {
    let points = vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 0.5,
            value: 1.0,
        },
        CurvePoint {
            position: 1.0,
            value: 0.5,
        },
    ];
    let curve = ToneCurve::through(points.clone()).expect("the curve is built");
    for point in &points {
        assert!(
            (curve.map(point.position) - point.value).abs() < 1e-12,
            "the curve misses its point at {}",
            point.position
        );
    }

    let mut previous = 0.0;
    for step in 0..=2000 {
        let place = step as f64 / 2000.0;
        let value = curve.map(place);
        assert!(
            (-1e-12..=1.0 + 1e-12).contains(&value),
            "the curve leaves the range of the points at {place}: {value}"
        );
        if place <= 0.5 + 1e-12 {
            assert!(
                value + 1e-12 >= previous,
                "the curve falls inside the rise at {place}"
            );
        } else {
            assert!(
                value - 1e-12 <= previous,
                "the curve rises inside the fall at {place}"
            );
        }
        previous = value;
    }
}

/// A curve that carries one control point, or points that do not rise, or a
/// point outside the range of the picture is refused.
#[test]
fn a_curve_that_is_not_a_path_is_refused() {
    let one = ToneCurve::through(vec![CurvePoint {
        position: 0.0,
        value: 0.0,
    }]);
    assert!(one.is_err(), "a curve of one point");

    let falling = ToneCurve::through(vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 1.0,
            value: 1.0,
        },
        CurvePoint {
            position: 1.0,
            value: 0.5,
        },
    ]);
    let error = falling.expect_err("points that do not rise are refused");
    assert!(error.contains("rise"), "the refusal says why: {error}");

    let outside = ToneCurve::through(vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 1.5,
            value: 1.0,
        },
    ]);
    assert!(outside.is_err(), "a point outside the picture");
}

/// The luma curve carries the chroma with it: every channel moves by the same
/// factor, so the hue and the saturation of a colour are left where they were.
#[test]
fn luma_curve_carries_the_chroma_with_it() {
    let mut frame = Frame::new(1, 1).expect("a picture");
    frame.set(0, 0, [49152, 16384, 8192]);

    let mut tone = ToneMaps::neutral();
    tone.luma = ToneCurve::through(vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 1.0,
            value: 0.5,
        },
    ])
    .expect("the curve is built");
    let toned = tone.apply(&frame, 1).expect("the curves run");

    assert_eq!(toned.sample(0, 0), [24576, 8192, 4096], "the light moved");

    // The hue of the result is the hue of the source: the channels keep the
    // ratios they were carried at.
    let before = Hsl::from_channels(
        49152.0 / PEAK as f64,
        16384.0 / PEAK as f64,
        8192.0 / PEAK as f64,
    );
    let after = Hsl::from_channels(
        toned.sample(0, 0)[0] as f64 / PEAK as f64,
        toned.sample(0, 0)[1] as f64 / PEAK as f64,
        toned.sample(0, 0)[2] as f64 / PEAK as f64,
    );
    assert!(
        (before.hue - after.hue).abs() < 1e-9,
        "the hue moved: {} to {}",
        before.hue,
        after.hue
    );
    assert!(
        (before.saturation - after.saturation).abs() < 1e-9,
        "the saturation moved"
    );
}

/// A channel curve shapes its own channel and leaves the others alone.
#[test]
fn channel_curve_shapes_one_channel() {
    let mut frame = Frame::new(1, 1).expect("a picture");
    frame.set(0, 0, [32768, 16384, 8192]);

    let mut tone = ToneMaps::neutral();
    tone.red = ToneCurve::through(vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 1.0,
            value: 0.25,
        },
    ])
    .expect("the curve is built");
    let toned = tone.apply(&frame, 1).expect("the curves run");

    // The red channel at the middle of the range is carried to the middle of
    // the line to the point, and the other two channels are left alone.
    assert_eq!(toned.sample(0, 0), [8192, 16384, 8192]);
}

// ---------------------------------------------------------------------------
// The hue, saturation and luminance keyer
// ---------------------------------------------------------------------------

/// The six primaries of the standard sit at the angles the standard publishes
/// for them, and a colour read as hue, saturation and luminance and read back
/// is the colour it was.
#[test]
fn primaries_sit_at_their_published_angles() {
    let peak = PEAK as f64;
    let cases: [([u16; 3], f64); 6] = [
        ([PEAK, 0, 0], 0.0),
        ([PEAK, PEAK, 0], 60.0),
        ([0, PEAK, 0], 120.0),
        ([0, PEAK, PEAK], 180.0),
        ([0, 0, PEAK], 240.0),
        ([PEAK, 0, PEAK], 300.0),
    ];
    for (sample, hue) in cases {
        let colour = Hsl::from_channels(
            sample[0] as f64 / peak,
            sample[1] as f64 / peak,
            sample[2] as f64 / peak,
        );
        assert!(
            (colour.hue - hue).abs() < 1e-9,
            "the primary at {sample:?} sits at {} rather than {hue}",
            colour.hue
        );
        let back = colour.to_channels();
        for channel in 0..3 {
            assert!(
                (back[channel] * peak - sample[channel] as f64).abs() < 1.0,
                "the colour at {sample:?} reads back as {back:?}"
            );
        }
    }
}

/// A key holds the colours inside its range and nothing outside it: a colour
/// inside is corrected and a colour outside is left alone.
#[test]
fn key_holds_its_colours_and_nothing_else() {
    let mut frame = Frame::new(2, 1).expect("a picture");
    frame.set(0, 0, [PEAK, 0, 0]);
    frame.set(1, 0, [0, PEAK, 0]);

    let mut range = whole_range();
    range.hue_low = 350.0;
    range.hue_high = 10.0;
    let keyed = Keyer::new(vec![Key {
        range,
        correction: KeyCorrection {
            hue_turn: 0.0,
            saturation: 0.0,
            luminance: 1.0,
        },
    }])
    .apply(&frame, 1)
    .expect("the keyer runs");

    // Red is held and desaturated to the luminance it carries; green is not
    // held at all.
    assert_eq!(keyed.sample(0, 0), [32768, 32768, 32768], "the held red");
    assert_eq!(keyed.sample(1, 0), [0, PEAK, 0], "the green moved");
}

/// A softened edge holds a colour that sits on it by everything, a colour
/// half a softness away by half, and a colour a softness away by nothing.
#[test]
fn softened_edges_hold_what_is_beside_them() {
    let mut range = whole_range();
    range.hue_low = 0.0;
    range.hue_high = 10.0;
    range.hue_softness = 20.0;

    let on_the_edge = range.holds(&Hsl {
        hue: 10.0,
        saturation: 1.0,
        luminance: 0.5,
    });
    let halfway = range.holds(&Hsl {
        hue: 20.0,
        saturation: 1.0,
        luminance: 0.5,
    });
    let beyond = range.holds(&Hsl {
        hue: 30.0,
        saturation: 1.0,
        luminance: 0.5,
    });
    assert!(
        (on_the_edge - 1.0).abs() < 1e-12,
        "a colour on the edge is held by {on_the_edge}"
    );
    assert!(
        (halfway - 0.5).abs() < 1e-12,
        "a colour half a softness away is held by {halfway}"
    );
    assert_eq!(beyond, 0.0, "a colour a softness away is held by {beyond}");
}

/// A hue range may wrap around the colour circle, and a range that holds a
/// hue holds it whatever side of red it sits on.
#[test]
fn a_hue_range_wraps_around_red() {
    let mut range = whole_range();
    range.hue_low = 350.0;
    range.hue_high = 10.0;
    for hue in [0.0, 355.0, 5.0, 10.0, 350.0] {
        assert!(
            range.holds(&Hsl {
                hue,
                saturation: 1.0,
                luminance: 0.5
            }) > 0.999,
            "the hue at {hue} is not held"
        );
    }
    for hue in [180.0, 120.0, 60.0, 240.0] {
        assert_eq!(
            range.holds(&Hsl {
                hue,
                saturation: 1.0,
                luminance: 0.5
            }),
            0.0,
            "the hue at {hue} is held by nothing"
        );
    }
}

/// A key that carries a negative factor is refused, because a negative factor
/// turns a colour into its opposite rather than scaling it.
#[test]
fn a_key_that_turns_a_colour_over_is_refused() {
    let frame = Frame::new(1, 1).expect("a picture");
    let keyer = Keyer::new(vec![Key {
        range: whole_range(),
        correction: KeyCorrection {
            hue_turn: 0.0,
            saturation: -0.5,
            luminance: 1.0,
        },
    }]);
    let error = keyer
        .apply(&frame, 1)
        .expect_err("a negative factor is refused");
    assert!(error.contains("negative"), "the refusal says why: {error}");
}

// ---------------------------------------------------------------------------
// The cube look up table
// ---------------------------------------------------------------------------

/// A table file that carries the standard's keywords is read into a table
/// whose fields are the fields the file carried.
#[test]
fn a_standard_table_file_is_read() {
    let text = "\u{feff}# a comment\n\
TITLE \"a table\"\n\
LUT_3D_SIZE 2\n\
DOMAIN_MIN 0.0 0.0 0.0\n\
DOMAIN_MAX 1.0 1.0 1.0\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n";
    let table = CubeLut::parse(text).expect("the file is read");
    assert_eq!(table.title.as_deref(), Some("a table"));
    assert_eq!(table.size, 2);
    assert_eq!(table.samples.len(), 8);
    assert_eq!(table.domain_low, [0.0, 0.0, 0.0]);
    assert_eq!(table.domain_high, [1.0, 1.0, 1.0]);
    assert!(table.one_dimensional.is_none());
    table.checked().expect("the table is sound");
}

/// The grid samples are held in the order the format publishes: the red index
/// runs fastest, then the green, then the blue.
#[test]
fn the_grid_is_held_red_index_fastest() {
    let mut samples = vec![[0.0; 3]; 8];
    // The node whose red index is one carries a mark of its own.
    samples[1] = [1.0, 0.0, 0.0];
    // The node whose blue index is one carries a different mark.
    samples[4] = [0.0, 0.0, 1.0];
    let table = CubeLut {
        title: None,
        size: 2,
        samples,
        one_dimensional: None,
        domain_low: [0.0; 3],
        domain_high: [1.0; 3],
    };
    assert_eq!(table.map([PEAK, 0, 0]), [1.0, 0.0, 0.0], "the red node");
    assert_eq!(table.map([0, PEAK, 0]), [0.0, 0.0, 0.0], "the green node");
    assert_eq!(table.map([0, 0, PEAK]), [0.0, 0.0, 1.0], "the blue node");
}

/// A table whose nodes are a straight line between two values reads that line
/// at every sample, at every place of the range, because a straight line is
/// read the same way from any four samples that bound it.
#[test]
fn a_straight_table_reads_straight_at_every_sample() {
    // The red channel is carried to half of what it was and the other two are
    // left alone. The table is linear in every channel, so the reading is the
    // line itself at every place.
    let mut samples = vec![[0.0; 3]; 8];
    for blue in 0..2 {
        for green in 0..2 {
            for red in 0..2 {
                samples[red + 2 * green + 4 * blue] = [0.5 * red as f64, green as f64, blue as f64];
            }
        }
    }
    let table = CubeLut {
        title: None,
        size: 2,
        samples,
        one_dimensional: None,
        domain_low: [0.0; 3],
        domain_high: [1.0; 3],
    };
    for sample in [
        [0u16, 0, 0],
        [1, 2, 3],
        [16384, 32768, 8192],
        [50000, 20000, 10000],
        [65534, 65535, 40000],
        [PEAK, PEAK, PEAK],
    ] {
        let mapped = table.map(sample);
        for channel in 0..3 {
            let place = sample[channel] as f64 / PEAK as f64;
            let expected = if channel == 0 { 0.5 * place } else { place };
            assert!(
                (mapped[channel] - expected).abs() < 1e-12,
                "channel {channel} reads as {} at sample {sample:?}",
                mapped[channel]
            );
        }
    }
}

/// A table whose nodes are not a straight line is read off the tetrahedron
/// that holds the position and not off the box around it: the two readings
/// disagree, and the tetrahedral one is the straight line between the two
/// corners of the cell that carry the position.
#[test]
fn tetrahedral_reading_is_not_the_box_reading() {
    let mut samples = vec![[0.0; 3]; 8];
    // The corner of the cell is black, the three nodes one step along are
    // black, the three nodes two steps along are white and the opposite
    // corner is half. No straight line runs through these nodes.
    samples[0] = [0.0, 0.0, 0.0];
    samples[1] = [0.0, 0.0, 0.0];
    samples[2] = [0.0, 0.0, 0.0];
    samples[3] = [1.0, 1.0, 1.0];
    samples[4] = [0.0, 0.0, 0.0];
    samples[5] = [1.0, 1.0, 1.0];
    samples[6] = [1.0, 1.0, 1.0];
    samples[7] = [0.5, 0.5, 0.5];
    let table = CubeLut {
        title: None,
        size: 2,
        samples,
        one_dimensional: None,
        domain_low: [0.0; 3],
        domain_high: [1.0; 3],
    };

    // A sample whose three channels are equal sits with the same fraction
    // along every axis, and the tetrahedron that holds it is the corner of
    // the cell and the opposite corner of it, each by that fraction.
    let sample = 32768u16;
    let place = sample as f64 / PEAK as f64;
    let mapped = table.map([sample, sample, sample]);
    for channel in 0..3 {
        assert!(
            (mapped[channel] - 0.5 * place).abs() < 1e-12,
            "channel {channel} reads as {} rather than {}",
            mapped[channel],
            0.5 * place
        );
    }

    // The box reading of the same position averages all eight nodes: the six
    // nodes that are not black or the opposite corner carry weight and pull
    // the reading away from the line between the two corners.
    let box_value = 3.0 * place * place * (1.0 - place) + 0.5 * place * place * place;
    assert!(
        (mapped[0] - box_value).abs() > 0.1,
        "the tetrahedral reading agrees with the box reading, so the check \
         proves nothing: {} against {box_value}",
        mapped[0]
    );

    // A sample that sits on a node of the grid reads that node.
    assert_eq!(table.map([0, 0, 0]), [0.0, 0.0, 0.0]);
    assert_eq!(table.map([PEAK, PEAK, PEAK]), [0.5, 0.5, 0.5]);
}

/// A sample that sits outside the range the table covers is held at the edge
/// of the range, and a table whose range does not rise is refused.
#[test]
fn a_sample_beyond_the_range_is_held_at_the_edge() {
    let table = identity_table(2);
    // The whole of the range below zero reads as the node at zero.
    assert_eq!(table.map([0, 0, 0]), [0.0, 0.0, 0.0]);
    // And the whole of the range above it reads as the node at one.
    let mapped = table.map([PEAK, PEAK, PEAK]);
    assert!(
        (mapped[0] - 1.0).abs() < 1e-12 && (mapped[1] - 1.0).abs() < 1e-12,
        "the top of the range reads as {mapped:?}"
    );

    let flat = CubeLut {
        title: None,
        size: 2,
        samples: vec![[0.0; 3]; 8],
        one_dimensional: None,
        domain_low: [1.0, 0.0, 0.0],
        domain_high: [0.0, 1.0, 1.0],
    };
    let error = flat.checked().expect_err("a range that does not rise");
    assert!(error.contains("rise"), "the refusal says why: {error}");
}

/// A table file that carries a keyword the format does not define, a grid
/// that does not hold the number of samples its size asks for, a file with no
/// size at all, or a sample that is not a number is refused by name.
#[test]
fn a_table_file_that_is_not_a_table_is_refused() {
    let unknown = CubeLut::parse("LUT_3D_SIZE 1\nGAMUT B\n0.0 0.0 0.0\n");
    let error = unknown.expect_err("an unknown keyword is refused");
    assert!(error.contains("GAMUT"), "the refusal names it: {error}");
    assert!(error.contains("line 2"), "the refusal says where: {error}");

    let short = CubeLut::parse("LUT_3D_SIZE 2\n0.0 0.0 0.0\n1.0 0.0 0.0\n");
    let error = short.expect_err("a short grid is refused");
    assert!(
        error.contains("needs 8"),
        "the refusal says the count: {error}"
    );

    let sizeless = CubeLut::parse("TITLE \"nothing\"\n");
    assert!(sizeless.is_err(), "a file with no size");

    let not_a_number = CubeLut::parse("LUT_3D_SIZE 1\nzero zero zero\n");
    let error = not_a_number.expect_err("a sample that is not a number");
    assert!(error.contains("line 2"), "the refusal says where: {error}");

    let data_first = CubeLut::parse("0.0 0.0 0.0\nLUT_3D_SIZE 1\n");
    assert!(data_first.is_err(), "data before a size");
}

/// A table that carries a one dimensional table reads it before the grid: a
/// sample at the top of the range is carried by the curve first and then read
/// off the grid.
#[test]
fn the_one_dimensional_table_is_read_before_the_grid() {
    let text = "LUT_1D_SIZE 2\n\
0.0 0.0 0.0\n\
0.5 0.5 0.5\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n";
    let table = CubeLut::parse(text).expect("the file is read");
    let curve = table
        .one_dimensional
        .as_ref()
        .expect("the table carries a curve");
    assert_eq!(curve.size, 2);
    assert_eq!(curve.samples, vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]);

    // The curve carries the top of the range to half of it, and the grid of
    // the identity leaves the carried sample where the curve put it.
    let mapped = table.map([PEAK, PEAK, PEAK]);
    for channel in 0..3 {
        assert!(
            (mapped[channel] - 0.5).abs() < 1e-12,
            "the curve did not carry the sample: {mapped:?}"
        );
    }

    // The curve table on its own holds its ends at the nearest node.
    assert_eq!(curve.map([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    assert_eq!(curve.map([1.0, 1.0, 1.0]), [0.5, 0.5, 0.5]);
    assert_eq!(curve.map([0.5, 0.5, 0.5]), [0.25, 0.25, 0.25]);
}

/// Regression test for Blocker #2: `CurveTable::map` must index each RGB
/// channel independently instead of applying Red's index to Green and Blue.
#[test]
fn one_dimensional_shaper_lut_maps_each_rgb_channel_independently() {
    let identity_text = "LUT_1D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 1.0 1.0\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n";
    let identity = CubeLut::parse(identity_text).expect("parse identity 1D+3D cube");
    for (sample, expected) in [
        ([PEAK, 0, 0], [1.0, 0.0, 0.0]),
        ([0, PEAK, 0], [0.0, 1.0, 0.0]),
        ([0, 0, PEAK], [0.0, 0.0, 1.0]),
        ([PEAK, PEAK, 0], [1.0, 1.0, 0.0]),
        ([0, PEAK, PEAK], [0.0, 1.0, 1.0]),
        ([PEAK, 0, PEAK], [1.0, 0.0, 1.0]),
        ([PEAK, PEAK, PEAK], [1.0, 1.0, 1.0]),
        ([0, 0, 0], [0.0, 0.0, 0.0]),
        (
            [32 * 257, 192 * 257, 64 * 257],
            [32.0 / 255.0, 192.0 / 255.0, 64.0 / 255.0],
        ),
    ] {
        let out = identity.map(sample);
        for c in 0..3 {
            assert!(
                (out[c] - expected[c]).abs() < 1e-6,
                "identity 1D+3D LUT corrupted channel {c} of {sample:?}: got {out:?}, expected {expected:?}"
            );
        }
    }

    // Asymmetric per-channel 3-node 1D shaper followed by identity 3D grid:
    //   R: 0.0 -> 0.0, 0.5 -> 0.2, 1.0 -> 1.0
    //   G: 0.0 -> 0.0, 0.5 -> 0.8, 1.0 -> 1.0
    //   B: 0.0 -> 0.1, 0.5 -> 0.4, 1.0 -> 0.9
    let asym_text = "LUT_1D_SIZE 3\n\
0.0 0.0 0.1\n\
0.2 0.8 0.4\n\
1.0 1.0 0.9\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n";
    let asym = CubeLut::parse(asym_text).expect("parse asymmetric 1D+3D cube");
    let curve = asym.one_dimensional.as_ref().unwrap();
    // Sample with distinct per-channel positions: R=0.25, G=0.5, B=0.75.
    // Expected: R = lerp(0.0, 0.2, 0.5) = 0.1, G = 0.8, B = lerp(0.4, 0.9, 0.5) = 0.65.
    let c_out = curve.map([0.25, 0.5, 0.75]);
    assert!((c_out[0] - 0.1).abs() < 1e-12, "got {c_out:?}");
    assert!((c_out[1] - 0.8).abs() < 1e-12, "got {c_out:?}");
    assert!((c_out[2] - 0.65).abs() < 1e-12, "got {c_out:?}");

    // Pure green (0, PEAK, 0): R=0 -> 0.0, G=1 -> 1.0, B=0 -> 0.1.
    let green_out = asym.map([0, PEAK, 0]);
    assert!((green_out[0] - 0.0).abs() < 1e-6, "got {green_out:?}");
    assert!((green_out[1] - 1.0).abs() < 1e-6, "got {green_out:?}");
    assert!((green_out[2] - 0.1).abs() < 1e-6, "got {green_out:?}");

    // Out-of-range 1D shaper output (> 1.0) clamps to the 3D grid boundary instead of wrapping to black.
    let overshoot_text = "LUT_1D_SIZE 2\n\
0.0 0.0 0.0\n\
1.25 1.25 1.25\n\
LUT_3D_SIZE 2\n\
0.0 0.0 0.0\n\
1.0 0.0 0.0\n\
0.0 1.0 0.0\n\
1.0 1.0 0.0\n\
0.0 0.0 1.0\n\
1.0 0.0 1.0\n\
0.0 1.0 1.0\n\
1.0 1.0 1.0\n";
    let overshoot = CubeLut::parse(overshoot_text).expect("parse overshoot 1D+3D cube");
    let clamped = overshoot.map([PEAK, 0, PEAK]);
    assert!(
        (clamped[0] - 1.0).abs() < 1e-6,
        "overshoot R clamped: {clamped:?}"
    );
    assert!(
        (clamped[1] - 0.0).abs() < 1e-6,
        "overshoot G clamped: {clamped:?}"
    );
    assert!(
        (clamped[2] - 1.0).abs() < 1e-6,
        "overshoot B clamped: {clamped:?}"
    );
}

/// R1 compliance check: color_scopes modules contain zero subprocess spawning and zero unsafe code.
#[test]
fn color_scopes_modules_hold_no_subprocesses_or_unsafe() {
    for (name, source) in [
        (
            "src/color_scopes.rs",
            include_str!("../src/color_scopes.rs"),
        ),
        (
            "src/color_scopes_media.rs",
            include_str!("../src/color_scopes_media.rs"),
        ),
    ] {
        for forbidden in [
            "Command",
            "std::process",
            "process::Command",
            "CommandExt",
            "unsafe {",
            "unsafe fn",
        ] {
            assert!(
                !source.contains(forbidden),
                "{name} must not contain {forbidden:?}"
            );
        }
    }
}

/// A table is read from the file it is held in.
#[test]
fn a_table_is_read_from_its_file() {
    let dir = ScratchDir::new("a-table");
    let path = dir.path().join("a-table.cube");
    std::fs::write(
        &path,
        "TITLE \"from a file\"\nLUT_3D_SIZE 2\n0.0 0.0 0.0\n1.0 0.0 0.0\n\
         0.0 1.0 0.0\n1.0 1.0 0.0\n0.0 0.0 1.0\n1.0 0.0 1.0\n0.0 1.0 1.0\n1.0 1.0 1.0\n",
    )
    .expect("the file is written");

    let table = CubeLut::read(&path).expect("the file is read");
    assert_eq!(table.title.as_deref(), Some("from a file"));
    assert_eq!(table.size, 2);
    assert_eq!(table.samples.len(), 8);
    assert!(
        CubeLut::read(&path.join("nothing.cube")).is_err(),
        "a missing file"
    );
}

// ---------------------------------------------------------------------------
// The scopes
// ---------------------------------------------------------------------------

/// The parade measures every channel column by column, and a column that sits
/// inside one bar of the standard reads that bar exactly.
#[test]
fn parade_reads_every_channel_column_by_column() {
    let frame = test_picture();
    let parade = color_scopes::measure_parade(&frame, 4);

    assert_eq!(parade.red.traces.len(), frame.width);
    for (index, bar) in bars().iter().enumerate() {
        let column = index * BAR_WIDTH;
        let trace = parade.red.traces[column];
        assert_eq!(trace.column, column);
        assert_eq!(trace.low, bar[0], "the low of the red at bar {index}");
        assert_eq!(trace.high, bar[0], "the high of the red at bar {index}");
        assert!(
            (trace.mean - bar[0] as f64).abs() < 1e-9,
            "the mean of the red at bar {index} reads as {}",
            trace.mean
        );
        let green = parade.green.traces[column];
        assert_eq!(green.low, bar[1], "the low of the green at bar {index}");
        let blue = parade.blue.traces[column];
        assert_eq!(blue.low, bar[2], "the low of the blue at bar {index}");
    }
}

/// The measurements of the parade are the measurements of the picture: the
/// count of every sample, the ends of the range, the mean, the middle and the
/// excursions past the edges of the legal video range.
#[test]
fn parade_statistics_read_the_picture() {
    let frame = test_picture();
    let parade = color_scopes::measure_parade(&frame, 4);
    let count = frame.width * frame.height;
    let bars = bars();

    for (name, statistics, channel) in [
        ("red", parade.red.statistics, 0),
        ("green", parade.green.statistics, 1),
        ("blue", parade.blue.statistics, 2),
    ] {
        assert_eq!(statistics.count, count, "the count of the {name}");
        assert_eq!(statistics.low, 0, "the low of the {name}");
        assert_eq!(statistics.high, PEAK, "the high of the {name}");

        // The mean is the total of every sample over the number of samples,
        // read here off the bars themselves.
        let total: u64 = bars.iter().map(|bar| bar[channel] as u64).sum();
        let expected = total as f64 * BAR_SAMPLES as f64 / count as f64;
        assert!(
            (statistics.mean - expected).abs() < 1e-9,
            "the mean of the {name} reads as {} rather than {expected}",
            statistics.mean
        );

        // The excursions are counted against the edges of the legal video
        // range: the bars that carry nothing in this channel sit below the
        // low edge and the bars that carry the whole of it sit above the
        // high edge.
        let expected_below = bars
            .iter()
            .filter(|bar| (bar[channel] as f64 / PEAK as f64) < VIDEO_LOW)
            .count()
            * BAR_SAMPLES;
        let expected_above = bars
            .iter()
            .filter(|bar| (bar[channel] as f64 / PEAK as f64) > VIDEO_HIGH)
            .count()
            * BAR_SAMPLES;
        assert_eq!(statistics.below, expected_below, "the {name} below");
        assert_eq!(statistics.above, expected_above, "the {name} above");
    }

    // The middle of the red channel is the lowest level at which at least
    // half of the samples sit, read here off a sorted list of the samples.
    let mut red_samples: Vec<u16> = Vec::with_capacity(count);
    for bar in bars.iter().copied() {
        for _ in 0..BAR_SAMPLES {
            red_samples.push(bar[0]);
        }
    }
    red_samples.sort_unstable();
    let middle = red_samples[(count + 1) / 2 - 1];
    assert_eq!(
        parade.red.statistics.median, middle as f64,
        "the middle of the red"
    );
}

/// The waveform measures the luma of every column against the luma the
/// standard publishes for the bars.
#[test]
fn waveform_reads_the_luma_of_every_column() {
    let frame = test_picture();
    let waveform = color_scopes::measure_waveform(&frame, 4);

    assert_eq!(waveform.traces.len(), frame.width);
    for (index, bar) in bars().iter().enumerate() {
        let column = index * BAR_WIDTH;
        let trace = waveform.traces[column];
        let luma = expected_luma(*bar);
        assert_eq!(trace.low, luma, "the low of the luma at bar {index}");
        assert_eq!(trace.high, luma, "the high of the luma at bar {index}");
        assert!(
            (trace.mean - luma as f64).abs() < 1e-9,
            "the mean of the luma at bar {index} reads as {}",
            trace.mean
        );
    }

    let count = frame.width * frame.height;
    assert_eq!(waveform.statistics.count, count);
    assert_eq!(waveform.statistics.low, 0, "the black bar");
    assert_eq!(waveform.statistics.high, PEAK, "the white bar");
}

/// The scopes read the same picture the same way at every worker count, so
/// the bands are joined in order and not in whatever order they finished.
#[test]
fn scopes_agree_at_every_worker_count() {
    let frame = test_picture();
    let parade = color_scopes::measure_parade(&frame, 1);
    let waveform = color_scopes::measure_waveform(&frame, 1);
    for workers in [2, 3, 8, 32] {
        let again = color_scopes::measure_parade(&frame, workers);
        assert_eq!(again, parade, "the parade moved at {workers} workers");
        let again = color_scopes::measure_waveform(&frame, workers);
        assert_eq!(again, waveform, "the waveform moved at {workers} workers");
    }

    let vectors = color_scopes::measure_vectorscope(&frame, 16, 1).expect("a vectorscope");
    for workers in [2, 8] {
        let again = color_scopes::measure_vectorscope(&frame, 16, workers).expect("a vectorscope");
        assert_eq!(again.counts, vectors.counts, "the grid moved at {workers}");
        assert_eq!(again.statistics.count, vectors.statistics.count);
        assert_eq!(again.statistics.outside, vectors.statistics.outside);
        assert!(
            (again.statistics.hue - vectors.statistics.hue).abs() < 1e-9,
            "the mean hue moved at {workers} workers"
        );
        assert!(
            (again.statistics.chroma - vectors.statistics.chroma).abs() < 1e-9,
            "the mean chroma moved at {workers} workers"
        );
    }

    let histogram = color_scopes::measure_histogram(&frame, 256, 1).expect("a histogram");
    for workers in [2, 8] {
        let again = color_scopes::measure_histogram(&frame, 256, workers).expect("a histogram");
        assert_eq!(again, histogram, "the histogram moved at {workers} workers");
    }
}

/// The vectorscope plots the difference signals of the bars of the standard
/// where the divisors of the standard put them, counts every sample exactly
/// once, and measures the mean and the peak of the chroma.
#[test]
fn vectorscope_puts_the_principals_at_the_edges() {
    let cells = 64;
    let frame = test_picture();
    let scope = color_scopes::measure_vectorscope(&frame, cells, 4).expect("a vectorscope");

    assert_eq!(scope.cells, cells);
    assert_eq!(scope.counts.len(), cells * cells);
    let held: u64 = scope.counts.iter().sum();
    assert_eq!(
        held as usize,
        frame.width * frame.height,
        "every sample is held"
    );
    assert_eq!(scope.statistics.count, frame.width * frame.height);

    // The cell of every sample and the measurements of the picture, read
    // here from the divisors and the coefficients the standard publishes.
    let bars = bars();
    let mut expected = vec![0u64; cells * cells];
    let mut blue_total = 0.0;
    let mut red_total = 0.0;
    let mut peak = 0.0;
    let mut outside = 0usize;
    for bar in bars.iter().copied() {
        let red = bar[0] as f64 / PEAK as f64;
        let green = bar[1] as f64 / PEAK as f64;
        let blue = bar[2] as f64 / PEAK as f64;
        let luma = LUMA_WEIGHTS[0] * red + LUMA_WEIGHTS[1] * green + LUMA_WEIGHTS[2] * blue;
        let blue_difference = (blue - luma) / BLUE_DIFFERENCE_SCALE;
        let red_difference = (red - luma) / RED_DIFFERENCE_SCALE;
        let cell = cell_of(blue_difference, cells) * cells + cell_of(red_difference, cells);
        expected[cell] += BAR_SAMPLES as u64;
        blue_total += blue_difference * BAR_SAMPLES as f64;
        red_total += red_difference * BAR_SAMPLES as f64;
        let magnitude =
            (blue_difference * blue_difference + red_difference * red_difference).sqrt();
        if magnitude > peak {
            peak = magnitude;
        }
        if blue_difference.abs() > CHROMA_EDGE || red_difference.abs() > CHROMA_EDGE {
            outside += BAR_SAMPLES;
        }
    }
    assert_eq!(scope.counts, expected, "the grid holds the wrong cells");
    assert_eq!(scope.statistics.outside, outside, "the excursions");
    assert!(
        (scope.statistics.peak - peak).abs() < 1e-12,
        "the peak chroma reads as {} rather than {peak}",
        scope.statistics.peak
    );
    let count = frame.width * frame.height;
    let blue_mean = blue_total / count as f64;
    let red_mean = red_total / count as f64;
    let expected_hue = (blue_mean.atan2(red_mean).to_degrees() + 360.0).rem_euclid(360.0);
    let expected_chroma = (blue_mean * blue_mean + red_mean * red_mean).sqrt();
    assert!(
        (scope.statistics.hue - expected_hue).abs() < 1e-9,
        "the mean hue reads as {} rather than {expected_hue}",
        scope.statistics.hue
    );
    assert!(
        (scope.statistics.chroma - expected_chroma).abs() < 1e-9,
        "the mean chroma reads as {} rather than {expected_chroma}",
        scope.statistics.chroma
    );

    // The red primary carries a red difference of one half, which is the
    // edge of the square, and it sits at the right of the plot. The whole of
    // the red bar sits in that one cell. The luma of the red primary is the
    // red coefficient of the weighted sum, and the blue difference of it is
    // the blue channel less that luma over the divisor of the standard.
    let blue_difference = (0.0 - LUMA_WEIGHTS[0]) / BLUE_DIFFERENCE_SCALE;
    let red_cell = cell_of(blue_difference, cells) * cells + cells - 1;
    assert_eq!(
        scope.counts[red_cell], BAR_SAMPLES as u64,
        "the red bar is not at the right edge of the plot"
    );
}

/// The middle of the plot is grey, a grid of one cell holds the whole
/// picture in that one cell, and a grid of no cells is refused.
#[test]
fn the_grid_covers_the_square_and_nothing_beyond() {
    let cells = 32;
    let frame = test_picture();
    let scope = color_scopes::measure_vectorscope(&frame, cells, 4).expect("a vectorscope");

    // The middle of the plot is grey, and the grey of the picture sits there.
    let middle = cells / 2;
    assert!(
        scope.counts[middle * cells + middle] > 0,
        "the grey is not held"
    );

    // A grid of one cell holds the whole picture in that one cell.
    let one = color_scopes::measure_vectorscope(&frame, 1, 4).expect("a vectorscope");
    assert_eq!(one.counts.len(), 1);
    assert_eq!(
        one.counts[0] as usize,
        frame.width * frame.height,
        "the whole picture is in the one cell"
    );
    assert!(
        color_scopes::measure_vectorscope(&frame, 0, 4).is_err(),
        "a grid of no cells"
    );
}

/// The histogram counts every sample at its own level when it counts at the
/// full precision of the sample plane, and counts every sample at all when
/// it counts coarser.
#[test]
fn histogram_counts_every_sample_at_its_own_level() {
    let frame = test_picture();
    let histogram = color_scopes::measure_histogram(&frame, LEVELS, 4).expect("a histogram");
    assert_eq!(histogram.bins, LEVELS);
    assert_eq!(histogram.red.len(), LEVELS);

    // Every sample of every bar sits in the bin of its own level, read here
    // off the bars themselves.
    let mut expected_red = vec![0u64; LEVELS];
    let mut expected_green = vec![0u64; LEVELS];
    let mut expected_blue = vec![0u64; LEVELS];
    let mut expected_luma_hist = vec![0u64; LEVELS];
    for bar in bars().iter().copied() {
        expected_red[bar[0] as usize] += BAR_SAMPLES as u64;
        expected_green[bar[1] as usize] += BAR_SAMPLES as u64;
        expected_blue[bar[2] as usize] += BAR_SAMPLES as u64;
        expected_luma_hist[expected_luma(bar) as usize] += BAR_SAMPLES as u64;
    }
    assert_eq!(histogram.red, expected_red, "the red histogram");
    assert_eq!(histogram.green, expected_green, "the green histogram");
    assert_eq!(histogram.blue, expected_blue, "the blue histogram");
    assert_eq!(histogram.luma, expected_luma_hist, "the luma histogram");

    let total: u64 = histogram.red.iter().sum();
    assert_eq!(
        total as usize,
        frame.width * frame.height,
        "every sample counted"
    );

    // A coarser count still counts every sample, and a count of no bins is
    // refused.
    let coarse = color_scopes::measure_histogram(&frame, 4, 4).expect("a histogram");
    let total: u64 = coarse.red.iter().sum();
    assert_eq!(total as usize, frame.width * frame.height);
    assert_eq!(coarse.bins, 4);
    assert!(
        color_scopes::measure_histogram(&frame, 0, 4).is_err(),
        "a histogram of no bins"
    );
}

/// The excursions of a picture are counted against the edges of the legal
/// video range the standard publishes, and not against the edges of the
/// sample plane.
#[test]
fn excursions_are_counted_against_the_legal_video_range() {
    // A picture of samples that sit just inside and just outside the edges
    // of the legal video range.
    let low_edge = (VIDEO_LOW * PEAK as f64).round() as u16;
    let high_edge = (VIDEO_HIGH * PEAK as f64).round() as u16;
    let mut frame = Frame::new(4, 1).expect("a picture");
    frame.set(0, 0, [low_edge - 1, low_edge - 1, low_edge - 1]);
    frame.set(1, 0, [low_edge, low_edge, low_edge]);
    frame.set(2, 0, [high_edge - 1, high_edge - 1, high_edge - 1]);
    frame.set(3, 0, [high_edge, high_edge, high_edge]);

    let statistics = color_scopes::measure_parade(&frame, 1).red.statistics;
    assert_eq!(statistics.below, 1, "the sample below the low edge");
    assert_eq!(statistics.above, 1, "the sample above the high edge");
    assert_eq!(statistics.count, 4);
    assert_eq!(statistics.low, low_edge - 1);
    assert_eq!(statistics.high, high_edge);
}

// ---------------------------------------------------------------------------
// The grading of a whole picture
// ---------------------------------------------------------------------------

/// The stages of a pipeline run in order, and a picture that passes through a
/// pipeline of a grading, a curve, a key and a table comes out as it would
/// come out of the four stages run one after another.
#[test]
fn the_stages_of_a_pipeline_run_in_order() {
    let frame = varied_picture(16, 8);

    let mut grade = Grade::neutral();
    grade.lift = Wheel::new(0.05, 0.0, 0.0);
    grade.gain = Wheel::new(0.1, 0.0, 0.0);

    let mut tone = ToneMaps::neutral();
    tone.luma = ToneCurve::through(vec![
        CurvePoint {
            position: 0.0,
            value: 0.0,
        },
        CurvePoint {
            position: 1.0,
            value: 0.75,
        },
    ])
    .expect("the curve is built");

    let mut range = whole_range();
    range.luminance_low = 0.25;
    let keys = Keyer::new(vec![Key {
        range,
        correction: KeyCorrection {
            hue_turn: 0.0,
            saturation: 0.5,
            luminance: 1.0,
        },
    }]);

    let table = identity_table(2);

    let by_hand = table
        .apply(
            &keys
                .apply(
                    &tone
                        .apply(&grade.apply(&frame, 4).expect("the grading runs"), 4)
                        .expect("the curves run"),
                    4,
                )
                .expect("the keyer runs"),
            4,
        )
        .expect("the table runs");

    let pipeline = GradingPipeline {
        grade,
        tone,
        keys,
        table: Some(table),
    };
    let graded = pipeline.apply(&frame, 4).expect("the pipeline runs");
    assert_eq!(graded, by_hand, "the stages did not run in order");
}

/// A pipeline refuses a stage that is not sound, and says which.
#[test]
fn a_pipeline_reports_the_stage_that_is_not_sound() {
    let frame = Frame::new(1, 1).expect("a picture");
    let pipeline = GradingPipeline {
        grade: Grade {
            gamma: Wheel::new(-2.0, 0.0, 0.0),
            ..Grade::neutral()
        },
        ..GradingPipeline::neutral()
    };
    let error = pipeline
        .apply(&frame, 1)
        .expect_err("an inverting midtone wheel is refused");
    assert!(error.contains("invert"), "the refusal says why: {error}");
}

// ---------------------------------------------------------------------------
// The operation the product exposes
// ---------------------------------------------------------------------------

/// A unique per-test temporary directory cleaned up automatically on drop.
struct ScratchDir(std::path::PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "disc-library-color-scopes-{name}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("the scratch directory is made");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The text of a path, which every request carries as text.
fn text(path: &std::path::Path) -> &str {
    path.to_str().expect("a path that is text")
}

/// Writes a picture to a file in the plain sample format the operation reads.
fn write_plain_picture(path: &std::path::Path, frame: &Frame) {
    let (red, green, blue) = frame.to_eight_bit();
    let mut bytes = format!(
        "P6\n{} {}\n{}\n",
        frame.width,
        frame.height,
        EIGHT_BIT_LEVELS - 1
    )
    .into_bytes();
    for index in 0..red.len() {
        bytes.push(red[index]);
        bytes.push(green[index]);
        bytes.push(blue[index]);
    }
    std::fs::write(path, bytes).expect("the picture is written");
}

/// Reads a picture written in the plain sample format back, holding its
/// geometry and its samples.
///
/// The reading is done here rather than through the module, so a check that
/// agrees with the picture agrees with the file on the disk and not with the
/// code that wrote it.
fn read_plain_picture(path: &std::path::Path) -> (usize, usize, Vec<[u8; 3]>) {
    let bytes = std::fs::read(path).expect("the picture is read");
    assert!(
        bytes.starts_with(b"P6\n"),
        "the picture at {} carries the plain sample magic",
        path.display()
    );
    let mut at = 3;
    let mut numbers = Vec::with_capacity(3);
    while numbers.len() < 3 {
        while bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        numbers.push(
            std::str::from_utf8(&bytes[start..at])
                .expect("the header is text")
                .parse::<usize>()
                .expect("the header carries numbers"),
        );
    }
    at += 1;
    let (width, height) = (numbers[0], numbers[1]);
    let mut samples = Vec::with_capacity(width * height);
    for index in 0..width * height {
        samples.push([
            bytes[at + index * 3],
            bytes[at + index * 3 + 1],
            bytes[at + index * 3 + 2],
        ]);
    }
    assert_eq!(
        bytes.len() - at,
        width * height * 3,
        "the picture holds room for every sample it names"
    );
    (width, height, samples)
}

/// The operation measures the scopes a request names and no others, and its
/// answer carries the numbers the standard's bars produce.
#[test]
fn the_operation_measures_the_scopes_a_request_names() {
    let directory = ScratchDir::new("operation-measure");
    let source = directory.path().join("bars.ppm");
    let frame = test_picture();
    write_plain_picture(&source, &frame);

    let answer = color_scopes::operation(&json!({
        "action": "measure",
        "source": text(&source),
        "scopes": "parade",
        "workers": 2,
    }))
    .expect("the measurement runs");

    assert_eq!(answer["action"], "measure", "the answer names what ran");
    assert_eq!(answer["source"], text(&source));
    assert_eq!(answer["width"], frame.width as u64);
    assert_eq!(answer["height"], frame.height as u64);
    assert_eq!(answer["frames"], 1);
    assert_eq!(
        answer["workers"], 2,
        "the receipt names the workers it used"
    );

    let scopes = answer["scopes"]
        .as_object()
        .expect("the scopes are an object");
    assert_eq!(
        scopes.len(),
        1,
        "a scope the request does not name is not measured"
    );
    assert!(scopes.contains_key("parade"), "the named scope is measured");

    let statistics = &answer["scopes"]["parade"]["red"]["statistics"];
    let count = frame.width * frame.height;
    assert_eq!(statistics["count"], count as u64, "the count of the red");
    assert_eq!(statistics["low"], 0, "the low of the red");
    assert_eq!(statistics["high"], PEAK as u64, "the high of the red");

    // The mean is the total of every red sample over the number of samples,
    // read here off the bars themselves.
    let total: u64 = bars().iter().map(|bar| bar[0] as u64).sum();
    let expected = total as f64 * BAR_SAMPLES as f64 / count as f64;
    let mean = statistics["mean"].as_f64().expect("the mean is a number");
    assert!(
        (mean - expected).abs() < 1e-9,
        "the mean of the red reads as {mean} rather than {expected}"
    );
}

/// The operation grades a picture and writes the result, and a grading the
/// request does not name carries the picture across unchanged.
#[test]
fn the_operation_writes_the_picture_the_grading_makes() {
    let directory = ScratchDir::new("operation-grade");
    let source = directory.path().join("bars.ppm");
    let plain = directory.path().join("plain.ppm");
    let lifted = directory.path().join("lifted.ppm");
    let frame = test_picture();
    write_plain_picture(&source, &frame);

    let answer = color_scopes::operation(&json!({
        "action": "grade",
        "source": text(&source),
        "output": text(&plain),
    }))
    .expect("the grading runs");
    assert_eq!(answer["action"], "grade", "the answer names what ran");
    assert_eq!(answer["output"], text(&plain));
    assert_eq!(answer["frames"], 1);

    let (width, height, carried) = read_plain_picture(&plain);
    assert_eq!(
        (width, height),
        (frame.width, frame.height),
        "the geometry is held"
    );
    let (_, _, untouched) = read_plain_picture(&source);
    assert_eq!(
        carried, untouched,
        "a grading the request does not name leaves the picture alone"
    );

    // The shadow wheel lifts the black bar by the amount the wheel publishes
    // and leaves the white bar where it is, because its control is worth
    // nothing at white.
    color_scopes::operation(&json!({
        "action": "grade",
        "source": text(&source),
        "output": text(&lifted),
        "shadow_red": 0.25,
    }))
    .expect("the grading runs");
    let (_, _, graded) = read_plain_picture(&lifted);

    let lifted_sample = (0.25 * PEAK as f64).round();
    let expected = (lifted_sample / PEAK as f64 * (EIGHT_BIT_LEVELS - 1) as f64).round() as u8;
    assert_eq!(
        graded[0],
        [expected, 0, 0],
        "the black bar carries the lift in the channel it was asked for"
    );
    let white = (BAR_COUNT - 1) * BAR_WIDTH;
    assert_eq!(
        graded[white],
        [(EIGHT_BIT_LEVELS - 1) as u8; 3],
        "the white bar did not move"
    );
}

/// The operation bakes a grading into a cube table, and the table it writes
/// carries the grading at every node of the grid.
#[test]
fn the_operation_bakes_a_table_that_carries_the_grading() {
    let directory = ScratchDir::new("operation-lut");
    let table_path = directory.path().join("neutral.cube");

    let answer = color_scopes::operation(&json!({
        "action": "export_lut",
        "output": text(&table_path),
        "lut_edge": 2,
    }))
    .expect("the table is baked");
    assert_eq!(answer["action"], "export_lut", "the answer names what ran");
    assert_eq!(answer["output"], text(&table_path));
    assert_eq!(answer["lut_edge"], 2);
    assert_eq!(answer["samples"], 8);

    let table = CubeLut::read(&table_path).expect("the table is read back");
    assert_eq!(table.size, 2, "the table carries the edge it was asked for");
    assert_eq!(table.samples.len(), 8);

    // A grading the request does not name bakes to the identity, so the node
    // at a place of the grid holds that place. The grid is held red index
    // fastest, which is the order read here off the index itself.
    for (index, sample) in table.samples.iter().enumerate() {
        let expected = [
            (index % 2) as f64,
            ((index / 2) % 2) as f64,
            (index / 4) as f64,
        ];
        for (place, held) in sample.iter().zip(expected) {
            assert!(
                (place - held).abs() < 1e-9,
                "the node at {index} holds {place} rather than {held}"
            );
        }
    }
}

/// The operation refuses unknown fields, cross-action fields, nulls, blanks,
/// wrong types, and invalid saved defaults.
#[test]
fn the_operation_refuses_a_field_it_does_not_read() {
    assert_eq!(color_scopes::ACTIONS, ["measure", "grade", "export_lut"]);
    assert!(color_scopes::allowed_fields_for_action("measure")
        .unwrap()
        .contains(&"scopes"));
    assert!(color_scopes::allowed_fields_for_action("measure")
        .unwrap()
        .contains(&"output"));
    assert!(color_scopes::allowed_fields_for_action("measure")
        .unwrap()
        .contains(&"frame"));
    assert!(!color_scopes::allowed_fields_for_action("measure")
        .unwrap()
        .contains(&"lut"));
    assert!(color_scopes::allowed_fields_for_action("grade")
        .unwrap()
        .contains(&"lut_intensity"));
    assert!(!color_scopes::allowed_fields_for_action("grade")
        .unwrap()
        .contains(&"lut_edge"));
    assert!(color_scopes::allowed_fields_for_action("export_lut")
        .unwrap()
        .contains(&"lut_edge"));
    assert!(!color_scopes::allowed_fields_for_action("export_lut")
        .unwrap()
        .contains(&"source"));
    assert!(!color_scopes::allowed_fields_for_action("export_lut")
        .unwrap()
        .contains(&"frame"));
    assert!(color_scopes::allowed_fields_for_action("shade").is_err());

    let error = color_scopes::operation(&json!({"action": "measure", "colur": "red"}))
        .expect_err("a mistyped field is refused");
    assert!(
        error.contains("colur"),
        "the refusal names the field it read: {error}"
    );

    let error = color_scopes::operation(&json!({"action": "shade"}))
        .expect_err("an action the operation does not answer is refused");
    assert!(
        error.contains("shade"),
        "the refusal names the action it read: {error}"
    );

    // Cross-action fields are strictly rejected.
    for bad in [
        json!({"action": "measure", "source": "a.ppm", "lut": "in.cube"}),
        json!({"action": "measure", "source": "a.ppm", "shadow_red": 0.1}),
        json!({"action": "measure", "source": "a.ppm", "lut_edge": 5}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "scopes": "all"}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "histogram_bins": 16}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "lut_edge": 5}),
        json!({"action": "export_lut", "output": "b.cube", "source": "a.ppm"}),
        json!({"action": "export_lut", "output": "b.cube", "frame": 0}),
        json!({"action": "export_lut", "output": "b.cube", "lut": "in.cube"}),
        json!({"action": "export_lut", "output": "b.cube", "lut_intensity": 0.5}),
        json!({"action": "export_lut", "output": "b.cube", "scopes": "parade"}),
    ] {
        assert!(
            color_scopes::validate_request(&bad).is_err(),
            "cross-action request must be rejected: {bad}"
        );
    }

    // Nulls, empty/blank strings, floats for counts, non-arrays, unknown nested keys, and out-of-range values are rejected.
    for bad in [
        json!({"action": null}),
        json!({"action": ""}),
        json!({"action": "   "}),
        json!({"action": "measure", "source": null}),
        json!({"action": "measure", "source": ""}),
        json!({"action": "measure", "source": "   "}),
        json!({"action": "measure", "source": "a.ppm", "scopes": null}),
        json!({"action": "measure", "source": "a.ppm", "scopes": ""}),
        json!({"action": "measure", "source": "a.ppm", "report": "  "}),
        json!({"action": "measure", "source": "a.ppm", "workers": 1.5}),
        json!({"action": "measure", "source": "a.ppm", "workers": 2.0}),
        json!({"action": "measure", "source": "a.ppm", "workers": -1}),
        json!({"action": "measure", "source": "a.ppm", "scopes": "parade", "vectorscope_cells": 0}),
        json!({"action": "measure", "source": "a.ppm", "scopes": "parade", "histogram_bins": 0}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "shadow_red": null}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "lut_intensity": 1.5}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "lut_intensity": -0.1}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "curve_points": null}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "curve_points": "bad"}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "curve_points": [{"channel": "luma", "position": 0.0, "value": 0.0, "extra": 1}]}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "keys": null}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "keys": "bad"}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "keys": [{"bogus": 1}]}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "keys": [{"hue_softness": -1.0}]}),
        json!({"action": "grade", "source": "a.ppm", "output": "b.ppm", "keys": [{"saturation_low": 0.8, "saturation_high": 0.2}]}),
        json!({"action": "export_lut", "output": "b.cube", "lut_edge": 2.0}),
    ] {
        assert!(
            color_scopes::validate_request(&bad).is_err(),
            "malformed request must be rejected: {bad}"
        );
    }

    // Valid defaults pass; request-only, unknown, null, and out-of-range defaults fail.
    assert!(color_scopes::validate_defaults(&json!({
        "scopes": "histogram",
        "vectorscope_cells": 16,
        "histogram_bins": 64,
        "lut_edge": 17,
        "lut_intensity": 0.75,
        "workers": 2,
        "shadow_red": 0.05,
        "pivot": 0.5,
    }))
    .is_ok());

    for bad_default in [
        json!({"action": "measure"}),
        json!({"source": "/tmp/a.ppm"}),
        json!({"output": "/tmp/b.ppm"}),
        json!({"report": "/tmp/r.json"}),
        json!({"lut": "/tmp/l.cube"}),
        json!({"bogus": 1}),
        json!({"scopes": null}),
        json!({"scopes": "invalid"}),
        json!({"histogram_bins": 0}),
        json!({"vectorscope_cells": 0}),
        json!({"lut_edge": 1}),
        json!({"lut_intensity": 2.0}),
        json!({"pivot": 1.5}),
        json!({"midtone_red": -1.5}),
        json!({"highlight_green": -2.0}),
        json!({"keys": [{"hue_softness": -0.5}]}),
    ] {
        assert!(
            color_scopes::validate_defaults(&bad_default).is_err(),
            "invalid default must be rejected: {bad_default}"
        );
    }
}

#[test]
fn parent_directory_traversal_is_refused_on_output_and_report_before_any_write() {
    let dir = ScratchDir::new("traversal");
    let source = dir.path().join("source.ppm");
    write_plain_picture(&source, &test_picture());
    let clean_out = dir.path().join("never-written.cube");
    let clean_grade = dir.path().join("never-graded.ppm");

    for bad_path in ["../../evil.cube", "/tmp/foo/../../evil2.cube"] {
        let lut_req = json!({
            "action": "export_lut",
            "output": bad_path,
            "lut_edge": 2,
        });
        assert!(
            color_scopes::validate_request(&lut_req).is_err(),
            "{bad_path}"
        );
        let err = color_scopes::operation(&lut_req).expect_err("traversal output refused");
        assert!(err.contains("output") && err.contains(".."), "{err}");

        let grade_req = json!({
            "action": "grade",
            "source": source,
            "output": bad_path,
        });
        assert!(
            color_scopes::validate_request(&grade_req).is_err(),
            "{bad_path}"
        );
        let err = color_scopes::operation(&grade_req).expect_err("traversal grade output refused");
        assert!(err.contains("output") && err.contains(".."), "{err}");

        let measure_report_req = json!({
            "action": "measure",
            "source": source,
            "scopes": "parade",
            "report": bad_path,
        });
        assert!(
            color_scopes::validate_request(&measure_report_req).is_err(),
            "{bad_path}"
        );
        let err = color_scopes::operation(&measure_report_req)
            .expect_err("traversal measure report refused");
        assert!(err.contains("report") && err.contains(".."), "{err}");

        // Valid output + traversal report must refuse before writing output too.
        let lut_bad_report = json!({
            "action": "export_lut",
            "output": clean_out,
            "report": bad_path,
            "lut_edge": 2,
        });
        assert!(
            color_scopes::operation(&lut_bad_report).is_err(),
            "{bad_path}"
        );
        assert!(
            !clean_out.exists(),
            "output must not be created when report has '..'"
        );

        let grade_bad_report = json!({
            "action": "grade",
            "source": source,
            "output": clean_grade,
            "report": bad_path,
        });
        assert!(
            color_scopes::operation(&grade_bad_report).is_err(),
            "{bad_path}"
        );
        assert!(
            !clean_grade.exists(),
            "graded picture must not be created when report has '..'"
        );
    }
}

#[test]
fn huge_histogram_bins_and_vectorscope_cells_are_refused_cleanly_and_budget_is_enforced() {
    let dir = ScratchDir::new("bounds-and-budget");
    let source = dir.path().join("source.ppm");
    let frame = test_picture();
    write_plain_picture(&source, &frame);

    // Direct Rust scope calls reject out-of-range counts cleanly without panicking.
    for bad_bins in [
        usize::MAX,
        20_000_000usize,
        99_999usize,
        color_scopes::MAX_HISTOGRAM_BINS + 1,
    ] {
        let err = color_scopes::measure_histogram(&frame, bad_bins, 2)
            .expect_err("oversized histogram_bins must fail cleanly");
        assert!(err.contains("histogram_bins"), "{bad_bins}: {err}");
    }
    for bad_cells in [
        usize::MAX,
        4_000usize,
        color_scopes::MAX_VECTORSCOPE_CELLS + 1,
    ] {
        let err = color_scopes::measure_vectorscope(&frame, bad_cells, 2)
            .expect_err("oversized vectorscope_cells must fail cleanly");
        assert!(err.contains("vectorscope_cells"), "{bad_cells}: {err}");
    }

    // JSON request and saved-defaults validators reject u64::MAX, 99999, 20_000_000, and 4000.
    for bad_req in [
        json!({"action": "measure", "source": source, "scopes": "histogram", "histogram_bins": u64::MAX}),
        json!({"action": "measure", "source": source, "scopes": "histogram", "histogram_bins": 99_999}),
        json!({"action": "measure", "source": source, "scopes": "histogram", "histogram_bins": 20_000_000}),
        json!({"action": "measure", "source": source, "scopes": "vectorscope", "vectorscope_cells": 4_000}),
        json!({"action": "measure", "source": source, "scopes": "vectorscope", "vectorscope_cells": u64::MAX}),
        json!({"action": "export_lut", "output": dir.path().join("huge.cube"), "lut_edge": usize::MAX}),
        json!({"action": "measure", "source": source, "workers": -1}),
    ] {
        assert!(
            color_scopes::validate_request(&bad_req).is_err(),
            "{bad_req}"
        );
        assert!(color_scopes::operation(&bad_req).is_err(), "{bad_req}");
    }

    for bad_default in [
        json!({"histogram_bins": u64::MAX}),
        json!({"histogram_bins": 99_999}),
        json!({"vectorscope_cells": 4_000}),
        json!({"vectorscope_cells": u64::MAX}),
        json!({"lut_edge": usize::MAX}),
        json!({"workers": -1}),
    ] {
        assert!(
            color_scopes::validate_defaults(&bad_default).is_err(),
            "{bad_default}"
        );
    }

    // A valid grid is constrained by addressability and the active memory
    // policy at execution. Worker requests use the actual host topology.
    color_scopes::validate_defaults(&json!({"lut_edge":512,"workers":usize::MAX})).unwrap();
    color_scopes::validate_request(&json!({
        "action":"export_lut", "output":dir.path().join("large.cube"), "lut_edge":1_000
    }))
    .unwrap();
    assert_eq!(
        color_scopes::worker_count(usize::MAX),
        memory_budget::host_cpu_cores()
    );

    // R16 memory budget charging refuses allocations exceeding the active ceiling cleanly.
    let policy = memory_budget::BudgetPolicy::with_ceiling(
        memory_budget::ResourceMode::Standard,
        memory_budget::MemoryCapacity::new(64 << 20, 64 << 20, 0, 0, false),
        0,
        memory_budget::Ceiling::Bytes(1024),
    );
    let mut ledger = memory_budget::ResidencyLedger::new(policy);
    color_scopes::charge_ledger(&mut ledger, "color_scopes:fit", 512)
        .expect("512 bytes fits under 1024-byte ceiling");
    ledger.pin("color_scopes:fit");
    assert!(color_scopes::charge_ledger(&mut ledger, "concurrent", 513).is_err());
    assert_eq!(ledger.resident_system(), 512);
    assert!(ledger.unload("color_scopes:fit"));
    color_scopes::charge_ledger(&mut ledger, "concurrent", 513).unwrap();
    let refusal = color_scopes::charge_ledger(&mut ledger, "color_scopes:over", 4096)
        .expect_err("4096 bytes must be refused by 1024-byte ceiling");
    assert!(
        refusal.contains("4096") && refusal.contains("1024"),
        "budget refusal must report needed and allowed bytes: {refusal}"
    );
}

#[test]
fn cancellation_and_competing_publishers_leave_only_whole_files() {
    let dir = ScratchDir::new("publication");
    let source = dir.path().join("bars.ppm");
    let output = dir.path().join("grade.ppm");
    let report = dir.path().join("grade.json");
    write_plain_picture(&source, &test_picture());
    let request = json!({"action":"grade", "source":source, "output":output, "report":report});
    let staged = || {
        std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|f| f.path().extension().is_some_and(|e| e == "part"))
            .count()
    };

    // Cancel after writing both files, just before committing the primary.
    let result = color_scopes::grade_with_cancel(&request, &|| staged() == 2);
    assert!(result.unwrap_err().contains("cancelled"));
    assert!(!output.exists() && !report.exists());
    assert_eq!(staged(), 0);

    let result = color_scopes::grade_with_cancel(&request, &|| {
        if staged() == 2 {
            std::fs::write(&output, b"prior output").unwrap();
        }
        false
    });
    assert!(result.is_err());
    assert_eq!(std::fs::read(&output).unwrap(), b"prior output");
    assert!(!report.exists());
    assert_eq!(staged(), 0);

    let retry = dir.path().join("retry.ppm");
    let mut request = request;
    request["output"] = json!(retry);
    let result = color_scopes::grade_with_cancel(&request, &|| {
        if staged() == 2 {
            std::fs::write(&report, b"prior report").unwrap();
        }
        false
    })
    .unwrap();
    assert!(result["report_error"].is_string());
    assert_eq!(
        std::fs::read(&retry).unwrap(),
        std::fs::read(&source).unwrap()
    );
    assert_eq!(std::fs::read(&report).unwrap(), b"prior report");
    assert_eq!(staged(), 0);
}

#[test]
fn output_extension_mismatches_are_refused_with_zero_bytes_written() {
    let dir = ScratchDir::new("extension-enforcement");
    let source = dir.path().join("source.ppm");
    let frame = test_picture();
    write_plain_picture(&source, &frame);
    let table = identity_table(2);
    let report = dir.path().join("never-written-report.json");

    // write_picture and grade strictly enforce picture extensions (.ppm, .png, .bmp, .jpg, .jpeg)
    // and write zero bytes on unsupported/spoofed extensions (.mp4, .mov, .mkv, .txt, .cube, .json, none).
    for bad_name in [
        "spoofed.mp4",
        "spoofed.mov",
        "spoofed.mkv",
        "spoofed.txt",
        "spoofed.cube",
        "spoofed.json",
        "no_extension",
        "trailing_dot.",
        ".ppm",
    ] {
        let bad_out = dir.path().join(bad_name);
        let direct_err = color_scopes::write_picture(&bad_out, &frame)
            .expect_err("write_picture must reject unsupported output extension");
        assert!(
            direct_err.contains(".ppm") && direct_err.contains(".png"),
            "{bad_name} refusal must cite picture extensions: {direct_err}"
        );
        assert!(!bad_out.exists(), "{bad_name} must not be created");

        let req = json!({
            "action": "grade",
            "source": source,
            "output": bad_out,
            "report": report,
        });
        assert!(
            color_scopes::validate_request(&req).is_err(),
            "validate_request must reject {bad_name}"
        );
        let op_err =
            color_scopes::operation(&req).expect_err("grade must reject unsupported output");
        assert!(
            op_err.contains(".ppm") && op_err.contains(".png"),
            "{bad_name} operation refusal must cite picture extensions: {op_err}"
        );
        assert!(!bad_out.exists(), "{bad_name} must not exist after refusal");
        assert!(
            !report.exists(),
            "report must not be written when grade output extension is rejected"
        );
    }

    // R5 report anti-spoofing: non-.json report paths (r.mp4, r.mov, r.png, r.txt, none) are rejected
    // across measure, grade, and export_lut with zero bytes written to report or output.
    for bad_rep_name in [
        "r.mp4", "r.mov", "r.mkv", "r.png", "r.ppm", "r.cube", "r.txt", "r_no_ext", ".json",
    ] {
        let bad_rep = dir.path().join(bad_rep_name);
        let untouched_out = dir.path().join("untouched-by-bad-report.png");
        let untouched_lut = dir.path().join("untouched-by-bad-report.cube");
        for req in [
            json!({"action": "measure", "source": source, "output": untouched_out, "report": bad_rep}),
            json!({"action": "grade", "source": source, "output": untouched_out, "report": bad_rep}),
            json!({"action": "export_lut", "output": untouched_lut, "lut_edge": 2, "report": bad_rep}),
        ] {
            assert!(
                color_scopes::validate_request(&req).is_err(),
                "{bad_rep_name}"
            );
            let err = color_scopes::operation(&req).expect_err("non-.json report must be refused");
            assert!(
                err.contains("report") && err.contains(".json"),
                "{bad_rep_name}: {err}"
            );
            assert!(!bad_rep.exists(), "{bad_rep_name} must not be created");
            assert!(
                !untouched_out.exists(),
                "output must not be created when report is rejected"
            );
            assert!(
                !untouched_lut.exists(),
                "lut must not be created when report is rejected"
            );
        }
    }

    let trailing_sep_ppm = format!("{}/", dir.path().join("dir.ppm").display());
    assert!(color_scopes::write_picture(std::path::Path::new(&trailing_sep_ppm), &frame).is_err());

    // Case-insensitive .PPM and .Ppm are accepted and write valid P6 PPM bytes.
    for ok_name in ["UPPER.PPM", "Mixed.Ppm"] {
        let ok_out = dir.path().join(ok_name);
        color_scopes::operation(&json!({
            "action": "grade",
            "source": source,
            "output": ok_out,
        }))
        .expect("case-insensitive .ppm must succeed");
        let (w, h, samples) = read_plain_picture(&ok_out);
        assert_eq!((w, h), (frame.width, frame.height));
        assert_eq!(samples.len(), frame.width * frame.height);
    }

    // write_cube and export_lut strictly enforce .cube (case-insensitive) and write zero bytes on mismatch.
    for bad_name in [
        "spoofed.mp4",
        "spoofed.mov",
        "spoofed.png",
        "spoofed.ppm",
        "spoofed.jpg",
        "spoofed.txt",
        "no_extension",
        "trailing_dot.",
        ".cube",
    ] {
        let bad_out = dir.path().join(format!("lut-{bad_name}"));
        let bad_out = if bad_name == ".cube" {
            dir.path().join(".cube")
        } else {
            bad_out
        };
        let direct_err = color_scopes::write_cube(&bad_out, &table)
            .expect_err("write_cube must reject non-.cube output");
        assert!(
            direct_err.contains(".cube"),
            "{bad_name} refusal must cite .cube: {direct_err}"
        );
        assert!(!bad_out.exists(), "{bad_name} must not be created");

        let req = json!({
            "action": "export_lut",
            "output": bad_out,
            "lut_edge": 2,
            "report": report,
        });
        assert!(
            color_scopes::validate_request(&req).is_err(),
            "validate_request must reject {bad_name}"
        );
        let op_err =
            color_scopes::operation(&req).expect_err("export_lut must reject non-.cube output");
        assert!(
            op_err.contains(".cube"),
            "{bad_name} operation refusal must cite .cube: {op_err}"
        );
        assert!(!bad_out.exists(), "{bad_name} must not exist after refusal");
        assert!(
            !report.exists(),
            "report must not be written when LUT output extension is rejected"
        );
    }

    let trailing_sep_cube = format!("{}/", dir.path().join("dir.cube").display());
    assert!(color_scopes::write_cube(std::path::Path::new(&trailing_sep_cube), &table).is_err());

    // Case-insensitive .CUBE and .Cube are accepted and write valid Cube LUT text.
    for ok_name in ["UPPER.CUBE", "Mixed.Cube"] {
        let ok_out = dir.path().join(ok_name);
        color_scopes::operation(&json!({
            "action": "export_lut",
            "output": ok_out,
            "lut_edge": 2,
        }))
        .expect("case-insensitive .cube must succeed");
        let parsed = CubeLut::read(&ok_out).expect("written .cube parses cleanly");
        assert_eq!(parsed.size, 2);
        assert_eq!(parsed.samples.len(), 8);
    }
}

#[test]
fn hdr_hlg_display_rgb_preserves_bt2100_ootf_and_waveform_renders_complete_nits_labels() {
    // 1. BT.2100 HLG OOTF scales scene-linear RGB by Y_s^0.2 so chromatic ratios stay faithful.
    let mut hlg = Frame::new(2, 1).expect("frame");
    hlg.primaries = Some(1);
    hlg.transfer = Some(18);
    hlg.matrix = Some(0);
    // Pixel 0: neutral mid-HLG (0.5 -> 1/12 scene-linear -> ~50.76 nits -> gain 50.76/150.76 = 0.3367 -> sRGB ~157).
    // Pixel 1: chromatic HLG with R=0.75, G=0.5, B=0.25. Under luminance-coupled OOTF,
    // R/G linear ratio stays exactly scene_R / scene_G rather than distorting by power 1.2.
    hlg.set(0, 0, [32768, 32768, 32768]);
    hlg.set(1, 0, [49152, 32768, 16384]);
    let (dr, dg, db) = hlg.display_rgb();
    assert_eq!(dr[0], dg[0]);
    assert_eq!(dg[0], db[0]);
    assert!(
        (i32::from(dr[0]) - 157).abs() <= 2,
        "neutral HLG display: {}",
        dr[0]
    );
    // Compute exact ITU-R BT.2100 Table 5 HLG OOTF reference independently and verify
    // luminance-coupled OOTF matches (rather than per-channel power 1.2, which darkens B to ~49).
    let inv_hlg = |e: f64| -> f64 {
        if e <= 0.5 {
            e * e / 3.0
        } else {
            (((e - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0
        }
    };
    let srgb = |linear: f64| -> u8 {
        let enc = if linear <= 0.0031308 {
            12.92 * linear
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (255.0 * enc.clamp(0.0, 1.0)).round() as u8
    };
    let scene = [49152.0 / 65535.0, 32768.0 / 65535.0, 16384.0 / 65535.0].map(inv_hlg);
    let ys = LUMA_WEIGHTS[0] * scene[0] + LUMA_WEIGHTS[1] * scene[1] + LUMA_WEIGHTS[2] * scene[2];
    let disp = scene.map(|v| v * 1000.0 * ys.powf(0.2));
    let gain = 1.0 / (100.0 + disp[0].max(disp[1]).max(disp[2]));
    let expected = disp.map(|v| srgb(v * gain));
    assert_eq!(
        [dr[1], dg[1], db[1]],
        expected,
        "HLG BT.2100 OOTF display RGB mismatch"
    );
    // Verify chromatic B differs materially from independent per-channel power 1.2 (~49 vs 63).
    assert!(
        db[1] >= 60,
        "HLG display B should follow luminance-coupled OOTF (~63), got {}",
        db[1]
    );

    // 2. Render PQ (transfer=16) and HLG (transfer=18) waveform scopes and verify:
    //    - 'N' in "NITS" and '9' in "92" (PQ mid) render actual label pixels (not blank glyphs)
    //    - Plot left border at tile.x + 34 = 42 is never overwritten by LABEL_COLOR [138, 154, 178].
    let dir = ScratchDir::new("hdr-waveform-labels");
    for (name, transfer) in [("pq", 16u16), ("hlg", 18u16)] {
        let mut src_frame = Frame::solid(8, 4, 32768).expect("hdr frame");
        src_frame.primaries = Some(9);
        src_frame.transfer = Some(transfer);
        src_frame.matrix = Some(0);
        let src_png = dir.path().join(format!("{name}.png"));
        color_scopes::write_picture(&src_png, &src_frame).expect("write hdr png");

        let scope_png = dir.path().join(format!("{name}-waveform.png"));
        color_scopes::operation(&json!({
            "action": "measure",
            "source": src_png,
            "output": scope_png,
            "scopes": "waveform",
            "workers": 1,
        }))
        .expect("measure hdr waveform");

        let bytes = std::fs::read(&scope_png).expect("read scope png");
        let (decoded, _) = color_scopes::decode_still_picture(&scope_png, &bytes, false)
            .expect("decode scope png");
        assert_eq!((decoded.width, decoded.height), (768, 320));
        let is_label = |x: usize, y: usize| -> bool {
            let [r, g, b] = decoded.sample(x, y);
            ((r as u32 + 128) / 257) == 138
                && ((g as u32 + 128) / 257) == 154
                && ((b as u32 + 128) / 257) == 178
        };
        // tile = (8, 8, 752, 304) -> "NITS" starts at x = 8 + 752 - 34 = 726, y = 16.
        let n_pixels: usize = (726..731)
            .flat_map(|x| (16..23).map(move |y| (x, y)))
            .filter(|&(x, y)| is_label(x, y))
            .count();
        assert!(
            n_pixels >= 10,
            "{name} waveform 'N' glyph in NITS was not rendered ({n_pixels} pixels)"
        );
        // Plot left border is at x = 8 + 34 = 42, y = 30..300; no label pixel may collide with it.
        let border_collisions = (30..300).filter(|&y| is_label(42, y)).count();
        assert_eq!(
            border_collisions, 0,
            "{name} waveform nit labels collided with plot border at x=42"
        );
        if transfer == 16 {
            // PQ mid label "92" is right-aligned at plot.x - 4 - 11 = 27, y = 8 + 152 = 160.
            let nine_pixels: usize = (27..32)
                .flat_map(|x| (160..167).map(move |y| (x, y)))
                .filter(|&(x, y)| is_label(x, y))
                .count();
            assert!(
                nine_pixels >= 10,
                "PQ waveform '9' glyph in 92 was not rendered ({nine_pixels} pixels)"
            );
        }
    }
}

#[test]
fn malformed_progressive_jpeg_with_invalid_dc_category_is_refused_without_panic() {
    // Minimal SOF2 (progressive) JPEG whose DC Huffman table maps 1-bit code `0` to symbol 12 (> 11).
    let mut jpg = Vec::new();
    jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
                                          // DQT table 0 (all 1s)
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpg.extend_from_slice(&[1u8; 64]);
    // SOF2: 8-bit, 8x8, 1 component (id=1, hv=0x11, q=0)
    jpg.extend_from_slice(&[
        0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
    ]);
    // DHT DC table 0: one 1-bit code -> symbol 12 (illegal 8-bit JPEG DC category)
    jpg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12,
    ]);
    // SOS: 1 component (id=1, td=0, ta=0), Ss=0, Se=0, Ah=0, Al=0
    jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00]);
    // Entropy data: leading 0 bit decodes symbol 12
    jpg.extend_from_slice(&[0x00, 0x00, 0xFF, 0xD9]);

    let dir = ScratchDir::new("bad-prog-jpeg");
    let bad = dir.path().join("bad-dc.jpg");
    std::fs::write(&bad, jpg).expect("write malformed jpeg");
    let err = color_scopes::operation(&json!({
        "action": "measure",
        "source": bad,
        "scopes": "parade",
    }))
    .expect_err("invalid progressive DC category must be refused");
    assert!(
        err.contains("DC category"),
        "expected DC category error, got: {err}"
    );
}
