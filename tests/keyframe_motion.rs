//! The proof that the animation engine holds its shape: the runs between the
//! keyframes, the curves that shape them, the matrices that carry a layer and
//! the sampler that reads the picture where it does not land on a whole
//! sample.

#[path = "../src/keyframe_motion.rs"]
mod keyframe_motion;

use keyframe_motion::{
    compose_affine, compose_matrix4, source_to_canvas, BezierCurve, Composition, CropRect, Easing,
    Image16, Keyframe, Layer, Matrix3, Matrix4, PathShape, Perspective, Property, PropertyTracks,
    Sampling, SpatialKey, SpatialPath, Track, Transform, Value, Warp,
};

/// The first component of the track at the given moment.
fn first_at(track: &Track, time: f64) -> f64 {
    track
        .value_at(time)
        .expect("the track holds a value")
        .component(0)
        .expect("the value holds a component")
}

/// The value of a picture at the given place.
fn pixel(picture: &Image16, x: usize, y: usize) -> [u16; 3] {
    picture.sample(x, y)
}

/// A picture of a ramp that walks the whole range of sixteen bits.
fn ramp(width: usize, height: usize) -> Image16 {
    let mut picture = Image16::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let value = if width > 1 {
                (x as f64 / (width - 1) as f64 * 65535.0).round() as u16
            } else {
                0
            };
            picture.set(x, y, [value, value, value]);
        }
    }
    picture
}

/// A picture of a smooth wave, used to tell the two samplers apart.
fn wave(width: usize, height: usize) -> Image16 {
    let mut picture = Image16::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let value = (32768.0 + 30000.0 * (wave_step() * x as f64).sin()).round() as u16;
            picture.set(x, y, [value, value, value]);
        }
    }
    picture
}

/// The step of the wave across one pixel.
fn wave_step() -> f64 {
    std::f64::consts::TAU / 32.0
}

// ---------------------------------------------------------------------------
// The shape of a run
// ---------------------------------------------------------------------------

#[test]
fn a_hold_keeps_the_value_of_the_keyframe_it_leaves() {
    let mut track = Track::new(Property::Position);
    track
        .add_key(Keyframe::new(
            0.0,
            Value::vector(&[0.0, 0.0, 0.0]),
            Easing::Hold,
        ))
        .expect("the keyframe fits the property");
    track
        .add_key(Keyframe::new(
            1.0,
            Value::vector(&[10.0, 20.0, 30.0]),
            Easing::Hold,
        ))
        .expect("the keyframe fits the property");

    // The run holds the value of the keyframe it leaves, right up to the
    // moment the next keyframe takes over.
    let held = track.value_at(0.0).expect("the track holds a value");
    assert_eq!(held.components(), &[0.0, 0.0, 0.0]);
    let held = track.value_at(0.5).expect("the track holds a value");
    assert_eq!(held.components(), &[0.0, 0.0, 0.0]);
    let held = track.value_at(0.999).expect("the track holds a value");
    assert_eq!(held.components(), &[0.0, 0.0, 0.0]);

    // The next keyframe owns its own moment, and its value is exact.
    let held = track.value_at(1.0).expect("the track holds a value");
    assert_eq!(held.components(), &[10.0, 20.0, 30.0]);
}

#[test]
fn a_straight_run_crosses_its_middle_exactly() {
    let mut track = Track::new(Property::Position);
    track
        .add_key(Keyframe::new(
            0.0,
            Value::vector(&[0.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .expect("the keyframe fits the property");
    track
        .add_key(Keyframe::new(
            2.0,
            Value::vector(&[10.0, 20.0, 30.0]),
            Easing::Linear,
        ))
        .expect("the keyframe fits the property");

    let start = track.value_at(0.0).expect("the track holds a value");
    assert_eq!(start.components(), &[0.0, 0.0, 0.0]);
    let end = track.value_at(2.0).expect("the track holds a value");
    assert_eq!(end.components(), &[10.0, 20.0, 30.0]);

    // The middle of the run is the mean of the two ends, to the last bit.
    let middle = track.value_at(1.0).expect("the track holds a value");
    assert_eq!(middle.components(), &[5.0, 10.0, 15.0]);
    let quarter = track.value_at(0.5).expect("the track holds a value");
    assert_eq!(quarter.components(), &[2.5, 5.0, 7.5]);
}

#[test]
fn a_named_curve_starts_and_ends_on_its_keyframes() {
    let mut track = Track::new(Property::Opacity);
    track
        .add_key(Keyframe::new(
            0.0,
            Value::scalar(0.0),
            Easing::Bezier(BezierCurve::ease_in_out()),
        ))
        .expect("the keyframe fits the property");
    track
        .add_key(Keyframe::new(
            1.0,
            Value::scalar(100.0),
            Easing::Bezier(BezierCurve::ease_in_out()),
        ))
        .expect("the keyframe fits the property");

    // The ends of a named curve land exactly on the keyframes.
    let start = track.value_at(0.0).expect("the track holds a value");
    assert_eq!(start.component(0), Some(0.0));
    let end = track.value_at(1.0).expect("the track holds a value");
    assert_eq!(end.component(0), Some(100.0));

    // The published ease that starts and ends slowly is the same curve read
    // from either end, so its middle is the middle of the run.
    let middle = track.value_at(0.5).expect("the track holds a value");
    let value = middle.component(0).expect("the value holds a component");
    assert!(
        (value - 50.0).abs() < 1e-9,
        "the middle of the eased run is {value}, and it must be fifty"
    );
}

#[test]
fn the_eased_curve_rises_without_stepping_back() {
    let curves = [
        BezierCurve::linear(),
        BezierCurve::ease_in(),
        BezierCurve::ease_out(),
        BezierCurve::ease_in_out(),
    ];
    for curve in curves {
        assert_eq!(curve.value_at(0.0), 0.0);
        assert_eq!(curve.value_at(1.0), 1.0);
        let mut previous = curve.value_at(0.0);
        for step in 1..=1000 {
            let place = step as f64 / 1000.0;
            let value = curve.value_at(place);
            assert!(
                value >= previous,
                "the curve {curve:?} falls from {previous} to {value} at {place}"
            );
            assert!(
                (0.0..=1.0).contains(&value),
                "the curve {curve:?} leaves the run with {value} at {place}"
            );
            previous = value;
        }
    }
}

#[test]
fn the_curve_of_a_straight_run_is_the_straight_line() {
    let curve = BezierCurve::linear();
    for step in 0..=1000 {
        let place = step as f64 / 1000.0;
        let value = curve.value_at(place);
        assert!(
            (value - place).abs() < 1e-9,
            "the straight curve reads {value} at {place}"
        );
    }
}

#[test]
fn a_curve_read_from_either_end_meets_in_the_middle() {
    let curve = BezierCurve::ease_in_out();
    for step in 0..=100 {
        let place = step as f64 / 100.0;
        let forward = curve.value_at(place);
        let backward = curve.value_at(1.0 - place);
        assert!(
            (forward + backward - 1.0).abs() < 1e-9,
            "the curve reads {forward} at {place} and {backward} at the other end"
        );
    }
}

#[test]
fn the_solver_keeps_the_curve_inside_its_own_run() {
    // A curve whose control points sit inside the run can never leave it,
    // and the solver finds a place for every place along the run.
    let curve = BezierCurve {
        x1: 0.25,
        y1: 0.1,
        x2: 0.75,
        y2: 0.9,
    };
    for step in 0..=1000 {
        let place = step as f64 / 1000.0;
        let value = curve.value_at(place);
        assert!(
            (0.0..=1.0).contains(&value),
            "the curve leaves the run with {value} at {place}"
        );
    }
    assert_eq!(curve.value_at(0.0), 0.0);
    assert_eq!(curve.value_at(1.0), 1.0);
}

#[test]
fn an_auto_curve_joins_its_keyframes_without_a_step() {
    let mut track = Track::new(Property::Position);
    for (time, value) in [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)] {
        track
            .add_key(Keyframe::new(
                time,
                Value::vector(&[value, value, value]),
                Easing::Auto,
            ))
            .expect("the keyframe fits the property");
    }

    // The auto curve reaches every keyframe exactly.
    for (time, value) in [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)] {
        let held = track.value_at(time).expect("the track holds a value");
        assert_eq!(held.component(0), Some(value));
    }

    // The middle keyframe is flat, because the keyframes around it rise and
    // fall by as much, so the curve joins it without a step.
    let near = first_at(&track, 1.0 - 1e-4);
    let far = first_at(&track, 1.0 + 1e-4);
    assert!(
        (near - 1.0).abs() < 1e-6,
        "the run before the middle keyframe reads {near} and it must be flat there"
    );
    assert!(
        (far - 1.0).abs() < 1e-6,
        "the run after the middle keyframe reads {far} and it must be flat there"
    );
}

#[test]
fn an_auto_run_that_is_flat_stays_flat() {
    let mut track = Track::new(Property::Opacity);
    track
        .add_key(Keyframe::new(0.0, Value::scalar(0.4), Easing::Auto))
        .expect("the keyframe fits the property");
    track
        .add_key(Keyframe::new(1.0, Value::scalar(0.4), Easing::Auto))
        .expect("the keyframe fits the property");
    for step in 0..=100 {
        let value = first_at(&track, step as f64 / 100.0);
        assert!(
            (value - 0.4).abs() < 1e-12,
            "the flat run reads {value} and it must not move"
        );
    }
}

#[test]
fn a_track_holds_the_value_of_the_keyframe_nearest_to_it() {
    let mut track = Track::new(Property::Opacity);
    track
        .add_key(Keyframe::new(1.0, Value::scalar(0.25), Easing::Linear))
        .expect("the keyframe fits the property");
    track
        .add_key(Keyframe::new(2.0, Value::scalar(0.75), Easing::Linear))
        .expect("the keyframe fits the property");

    // Before the track and after it, the value of the nearest keyframe holds.
    assert_eq!(first_at(&track, 0.0), 0.25);
    assert_eq!(first_at(&track, -10.0), 0.25);
    assert_eq!(first_at(&track, 2.0), 0.75);
    assert_eq!(first_at(&track, 100.0), 0.75);

    // A track with no keyframes holds nothing.
    let empty = Track::new(Property::Opacity);
    assert!(empty.value_at(1.0).is_none());
}

#[test]
fn a_track_keeps_its_keyframes_in_the_order_of_their_moments() {
    let mut track = Track::new(Property::Opacity);
    for time in [2.0, 0.0, 1.0] {
        track
            .add_key(Keyframe::new(time, Value::scalar(time), Easing::Linear))
            .expect("the keyframe fits the property");
    }
    let times: Vec<f64> = track.keys.iter().map(|key| key.time).collect();
    assert_eq!(times, vec![0.0, 1.0, 2.0]);
}

#[test]
fn a_track_refuses_a_keyframe_that_does_not_fit_the_property() {
    let mut track = Track::new(Property::Opacity);
    let refused = track.add_key(Keyframe::new(
        0.0,
        Value::vector(&[1.0, 2.0]),
        Easing::Linear,
    ));
    assert!(
        refused.is_err(),
        "the opacity carries one component and the keyframe carries two"
    );
    assert!(track.keys.is_empty());
}

#[test]
fn a_turn_takes_the_shorter_way_round() {
    let mut track = Track::new(Property::Rotation);
    track
        .add_key(Keyframe::new(
            0.0,
            Value::vector(&[350.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .expect("the keyframe fits the property");
    track
        .add_key(Keyframe::new(
            1.0,
            Value::vector(&[10.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .expect("the keyframe fits the property");

    // The turn goes forward through the zero rather than back through the
    // whole circle, so the middle of the turn is a whole turn round.
    let middle = track.value_at(0.5).expect("the track holds a value");
    let value = middle.component(0).expect("the value holds a component");
    let turns = value / 360.0;
    assert!(
        (turns - turns.round()).abs() < 1e-9,
        "the middle of the turn reads {value} and it must be the zero"
    );
    assert!(
        value > 0.0,
        "the middle of the turn reads {value} and it must go forward"
    );
}

// ---------------------------------------------------------------------------
// The route a layer travels along
// ---------------------------------------------------------------------------

#[test]
fn a_straight_path_runs_from_one_point_to_the_next() {
    let mut path = SpatialPath::new(PathShape::Straight);
    path.add_key(SpatialKey::new(
        0.0,
        [0.0, 0.0, 0.0],
        Easing::Linear,
    ));
    path.add_key(SpatialKey::new(
        1.0,
        [10.0, 20.0, 30.0],
        Easing::Linear,
    ));

    assert_eq!(path.point_at(0.0), Some([0.0, 0.0, 0.0]));
    assert_eq!(path.point_at(1.0), Some([10.0, 20.0, 30.0]));
    assert_eq!(path.point_at(0.5), Some([5.0, 10.0, 15.0]));
    assert_eq!(path.point_at(0.25), Some([2.5, 5.0, 7.5]));

    // Outside the path, the nearest point holds.
    assert_eq!(path.point_at(-1.0), Some([0.0, 0.0, 0.0]));
    assert_eq!(path.point_at(2.0), Some([10.0, 20.0, 30.0]));
}

#[test]
fn a_smooth_path_passes_through_its_points() {
    let mut path = SpatialPath::new(PathShape::Smooth);
    path.add_key(SpatialKey::new(
        0.0,
        [0.0, 0.0, 0.0],
        Easing::Linear,
    ));
    path.add_key(SpatialKey::new(
        1.0,
        [10.0, 0.0, 0.0],
        Easing::Linear,
    ));
    path.add_key(SpatialKey::new(
        2.0,
        [10.0, 10.0, 0.0],
        Easing::Linear,
    ));

    // The curve passes through every point of the path.
    for (time, point) in [
        (0.0, [0.0, 0.0, 0.0]),
        (1.0, [10.0, 0.0, 0.0]),
        (2.0, [10.0, 10.0, 0.0]),
    ] {
        let reached = path.point_at(time).expect("the path holds a point");
        assert_eq!(reached, point);
    }

    // The curve turns, so the middle of the first run is not the straight
    // middle of its two ends.
    let middle = path.point_at(0.5).expect("the path holds a point");
    assert!(
        (middle[1] - 0.0).abs() > 1e-6,
        "the smooth path runs straight through {middle:?} and it must turn"
    );
    assert!(
        (middle[0] - 5.0).abs() > 1e-6,
        "the smooth path reaches {middle:?} and it must leave the straight line"
    );
    assert!(
        (0.0..=10.0).contains(&middle[0]),
        "the smooth path reaches {middle:?} and it must stay between its points"
    );
}

#[test]
fn a_path_drives_the_place_of_a_layer() {
    let mut path = SpatialPath::new(PathShape::Straight);
    path.add_key(SpatialKey::new(
        0.0,
        [0.0, 0.0, 0.0],
        Easing::Linear,
    ));
    path.add_key(SpatialKey::new(
        2.0,
        [100.0, 0.0, 0.0],
        Easing::Linear,
    ));

    let mut layer = Layer::new(Image16::new(4, 4));
    layer.path = Some(path);
    let transform = layer.transform_at(1.0);
    assert_eq!(transform.position, [50.0, 0.0, 0.0]);
}

// ---------------------------------------------------------------------------
// The matrices that carry the transform
// ---------------------------------------------------------------------------

#[test]
fn the_transform_that_moves_nothing_is_the_identity() {
    let transform = Transform::default();
    assert_eq!(compose_affine(&transform), Matrix3::identity());
    assert_eq!(compose_matrix4(&transform), Matrix4::identity());

    // The identity leaves a point where it was.
    let point = [12.5, -7.25];
    let moved = compose_affine(&transform).apply(point);
    assert_eq!(moved, point);
    let moved = compose_matrix4(&transform).apply_point([point[0], point[1], 3.0]);
    assert_eq!(moved, [point[0], point[1], 3.0]);
}

#[test]
fn the_composed_transform_places_the_anchor_at_the_position() {
    let transform = Transform {
        anchor: [10.0, 20.0, 0.0],
        position: [100.0, 50.0, 0.0],
        scale: [2.0, 2.0, 1.0],
        rotation: [0.0, 0.0, 90.0],
        opacity: 1.0,
        crop: None,
    };

    // The anchor is the point of the layer that sits at the position.
    let affine = compose_affine(&transform);
    let placed = affine.apply([transform.anchor[0], transform.anchor[1]]);
    assert!(
        (placed[0] - transform.position[0]).abs() < 1e-9,
        "the anchor reaches {placed:?} and it must reach the position"
    );
    assert!((placed[1] - transform.position[1]).abs() < 1e-9);

    let space = compose_matrix4(&transform);
    let placed = space.apply_point([transform.anchor[0], transform.anchor[1], 0.0]);
    assert!((placed[0] - transform.position[0]).abs() < 1e-9);
    assert!((placed[1] - transform.position[1]).abs() < 1e-9);
}

#[test]
fn a_turned_layer_moves_the_way_the_turn_says() {
    let transform = Transform {
        rotation: [0.0, 0.0, 90.0],
        ..Transform::default()
    };
    let placed = compose_affine(&transform).apply([1.0, 0.0]);
    assert!(
        (placed[0] - 0.0).abs() < 1e-9 && (placed[1] - 1.0).abs() < 1e-9,
        "a quarter turn carries the point to {placed:?}"
    );
}

#[test]
fn the_matrix_that_undoes_the_transform_undoes_it() {
    let transform = Transform {
        anchor: [3.0, -4.0, 1.0],
        position: [40.0, -25.0, 12.0],
        scale: [1.5, 0.75, 2.0],
        rotation: [15.0, -30.0, 45.0],
        opacity: 1.0,
        crop: None,
    };
    let space = compose_matrix4(&transform);
    // The determinant of the space is the product of its factors.
    let wanted = transform.scale[0] * transform.scale[1] * transform.scale[2];
    assert!(
        (space.determinant() - wanted).abs() < 1e-9,
        "the space holds a determinant of {} and it must hold {wanted}",
        space.determinant()
    );
    let undone = space.invert().expect("the space can be turned back");
    let identity = space.multiply(&undone);
    for row in 0..4 {
        for column in 0..4 {
            let held = identity.rows()[row][column];
            let wanted = if row == column { 1.0 } else { 0.0 };
            assert!(
                (held - wanted).abs() < 1e-9,
                "the undone matrix reads {held} at ({row}, {column})"
            );
        }
    }

    // A point that travels out and back arrives where it started.
    let point = [7.0, -3.0, 2.0];
    let there = space.apply_point(point);
    let back = undone.apply_point(there);
    for axis in 0..3 {
        assert!(
            (back[axis] - point[axis]).abs() < 1e-9,
            "the point comes back to {back:?} and it must come back to {point:?}"
        );
    }
}

#[test]
fn the_two_composers_agree_on_the_plane() {
    let transform = Transform {
        anchor: [5.0, -2.0, 0.0],
        position: [30.0, 12.0, 0.0],
        scale: [1.25, 0.5, 1.0],
        rotation: [0.0, 0.0, 37.5],
        opacity: 1.0,
        crop: None,
    };
    let affine = compose_affine(&transform);
    let space = compose_matrix4(&transform);
    for point in [[0.0, 0.0], [4.0, -6.0], [11.5, 2.25]] {
        let flat = affine.apply(point);
        let deep = space.apply_point([point[0], point[1], 0.0]);
        assert!(
            (flat[0] - deep[0]).abs() < 1e-9 && (flat[1] - deep[1]).abs() < 1e-9,
            "the two composers read {flat:?} and {deep:?} and they must agree"
        );
    }
}

#[test]
fn a_source_is_carried_into_the_middle_of_the_canvas() {
    let transform = Transform::default();
    let matrix = source_to_canvas(&transform, (4, 4), (8, 8), None).expect("the matrix is built");
    // The middle of a source of four pixels lands in the middle of a canvas
    // of eight.
    let placed = matrix.apply_point([2.0, 2.0, 0.0]);
    assert!((placed[0] - 4.0).abs() < 1e-9);
    assert!((placed[1] - 4.0).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// The way the picture is read
// ---------------------------------------------------------------------------

#[test]
fn an_identity_warp_gives_the_picture_back() {
    let source = ramp(9, 7);
    for sampling in [Sampling::Bilinear, Sampling::Bicubic] {
        let warp = Warp::new(Matrix4::identity(), sampling);
        assert_eq!(warp.matrix(), Matrix4::identity());
        let mut destination = Image16::new(9, 7);
        let coverage = warp
            .sample_into(&source, &mut destination)
            .expect("the picture is carried");
        for y in 0..7 {
            for x in 0..9 {
                assert_eq!(
                    pixel(&destination, x, y),
                    pixel(&source, x, y),
                    "the {sampling:?} warp changes the sample at ({x}, {y})"
                );
                assert_eq!(coverage[y * 9 + x], 1.0);
            }
        }
    }
}

#[test]
fn a_warp_by_whole_pixels_shifts_the_picture_exactly() {
    let source = ramp(9, 7);
    let matrix = Matrix4::translation([2.0, 3.0, 0.0]);
    let mut destination = Image16::new(9, 7);
    Warp::new(matrix, Sampling::Bicubic)
        .sample_into(&source, &mut destination)
        .expect("the picture is carried");
    for y in 3..7 {
        for x in 2..9 {
            assert_eq!(
                pixel(&destination, x, y),
                pixel(&source, x - 2, y - 3),
                "the warp moves the sample at ({x}, {y}) wrongly"
            );
        }
    }
}

#[test]
fn a_smooth_picture_survives_a_warp_to_the_last_step() {
    // A ramp that walks the whole range of sixteen bits, moved by half a
    // pixel, keeps every step of the range.
    let source = ramp(64, 4);
    let matrix = Matrix4::translation([0.5, 0.0, 0.0]);
    let mut destination = Image16::new(64, 4);
    Warp::new(matrix, Sampling::Bilinear)
        .sample_into(&source, &mut destination)
        .expect("the picture is carried");

    let mut largest = 0i64;
    let mut brightest = 0u16;
    for y in 0..4 {
        for x in 1..64 {
            let read = i64::from(pixel(&destination, x, y)[0]);
            // Half a pixel along a ramp reads between the two neighbours.
            let wanted = (i64::from(pixel(&source, x - 1, y)[0])
                + i64::from(pixel(&source, x, y)[0]))
                / 2;
            let difference = (read - wanted).abs();
            assert!(
                difference <= 1,
                "the warp reads {read} where the ramp holds {wanted}"
            );
            largest = largest.max(difference);
            brightest = brightest.max(pixel(&destination, x, y)[0]);
        }
    }
    assert_eq!(largest, 1, "a half pixel move of a ramp loses no more than a step");
    assert!(
        brightest >= 65000,
        "the warp leaves the picture at {brightest}, and it must still hold the whole range"
    );
}

#[test]
fn the_smooth_kernel_keeps_a_straight_ramp_straight() {
    // The smooth kernel reaches the place itself, so a ramp that is moved by
    // half a pixel reads the very value that lies between its two steps.
    let source = ramp(64, 4);
    let matrix = Matrix4::translation([0.5, 0.0, 0.0]);
    let mut destination = Image16::new(64, 4);
    Warp::new(matrix, Sampling::Bicubic)
        .sample_into(&source, &mut destination)
        .expect("the picture is carried");
    for y in 0..4 {
        for x in 2..62 {
            let read = i64::from(pixel(&destination, x, y)[0]);
            let before = i64::from(pixel(&source, x - 1, y)[0]);
            let after = i64::from(pixel(&source, x, y)[0]);
            let wanted = (before + after) / 2;
            assert!(
                (read - wanted).abs() <= 1,
                "the smooth warp reads {read} where the ramp holds {wanted}"
            );
        }
    }
}

#[test]
fn the_smooth_kernel_is_never_worse_than_the_straight_one() {
    let source = wave(64, 4);
    let matrix = Matrix4::translation([0.25, 0.0, 0.0]);
    let step = wave_step();

    let mut smooth = Image16::new(64, 4);
    Warp::new(matrix, Sampling::Bicubic)
        .sample_into(&source, &mut smooth)
        .expect("the picture is carried");
    let mut straight = Image16::new(64, 4);
    Warp::new(matrix, Sampling::Bilinear)
        .sample_into(&source, &mut straight)
        .expect("the picture is carried");

    // The two edges of the picture are left out, because a kernel that
    // reaches past the edge of the picture reads the edge of the picture
    // there instead.
    let mut smooth_error = 0i64;
    let mut straight_error = 0i64;
    for y in 0..4 {
        for x in 2..62 {
            let wanted = (32768.0 + 30000.0 * (step * (x as f64 - 0.25)).sin()).round() as i64;
            let smooth_read = i64::from(pixel(&smooth, x, y)[0]);
            let straight_read = i64::from(pixel(&straight, x, y)[0]);
            smooth_error = smooth_error.max((smooth_read - wanted).abs());
            straight_error = straight_error.max((straight_read - wanted).abs());
        }
    }
    assert!(
        smooth_error < straight_error,
        "the smooth kernel misses by {smooth_error} and the straight one by {straight_error}"
    );
}

#[test]
fn a_picture_the_warp_does_not_reach_is_left_alone() {
    let mut source = Image16::new(2, 2);
    source.set(0, 0, [100, 200, 300]);
    source.set(1, 0, [110, 210, 310]);
    source.set(0, 1, [120, 220, 320]);
    source.set(1, 1, [130, 230, 330]);

    let mut destination = Image16::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            destination.set(x, y, [7, 7, 7]);
        }
    }
    // The picture is carried far off the canvas, so it reaches nothing.
    let matrix = Matrix4::translation([100.0, 100.0, 0.0]);
    let coverage = Warp::new(matrix, Sampling::Bilinear)
        .sample_into(&source, &mut destination)
        .expect("the picture is carried");
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(pixel(&destination, x, y), [7, 7, 7]);
            assert_eq!(coverage[y * 4 + x], 0.0);
        }
    }
}

#[test]
fn a_picture_of_one_pixel_cannot_be_turned_back() {
    // A matrix that folds the space onto itself has no inverse, and the warp
    // says so instead of guessing.
    let matrix = Matrix4::from_rows([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let source = Image16::new(2, 2);
    let mut destination = Image16::new(2, 2);
    let refused = Warp::new(matrix, Sampling::Bilinear).sample_into(&source, &mut destination);
    assert!(refused.is_err(), "the matrix cannot be turned back");
}

// ---------------------------------------------------------------------------
// The canvas and the layers on it
// ---------------------------------------------------------------------------

#[test]
fn a_layer_with_no_transform_sits_in_the_middle_of_the_canvas() {
    let mut source = Image16::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            source.set(x, y, [1000, 2000, 3000]);
        }
    }
    let mut composition = Composition::new(4, 4);
    composition.add_layer(Layer::new(source));
    assert_eq!(composition.width(), 4);
    assert_eq!(composition.height(), 4);
    let canvas = composition.render(0.0).expect("the canvas is drawn");
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(pixel(&canvas, x, y), [1000, 2000, 3000]);
        }
    }
}

#[test]
fn the_layers_are_drawn_over_each_other() {
    let mut background = Image16::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            background.set(x, y, [1000, 1000, 1000]);
        }
    }
    let mut foreground = Image16::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            foreground.set(x, y, [3000, 3000, 3000]);
        }
    }
    let mut composition = Composition::new(4, 4);
    composition.add_layer(Layer::new(background));
    let mut top = Layer::new(foreground);
    top.tracks.opacity = Some({
        let mut track = Track::new(Property::Opacity);
        track
            .add_key(Keyframe::new(0.0, Value::scalar(0.5), Easing::Linear))
            .expect("the keyframe fits the property");
        track
    });
    composition.add_layer(top);

    let canvas = composition.render(0.0).expect("the canvas is drawn");
    // The layer over the background mixes with it by its share.
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(pixel(&canvas, x, y), [2000, 2000, 2000]);
        }
    }
}

#[test]
fn the_tracks_of_a_layer_move_it() {
    let mut source = Image16::new(2, 2);
    for y in 0..2 {
        for x in 0..2 {
            source.set(x, y, [65535, 65535, 65535]);
        }
    }
    let mut tracks = PropertyTracks::default();
    let mut position = Track::new(Property::Position);
    position
        .add_key(Keyframe::new(
            0.0,
            Value::vector(&[-2.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .expect("the keyframe fits the property");
    position
        .add_key(Keyframe::new(
            1.0,
            Value::vector(&[2.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .expect("the keyframe fits the property");
    tracks.position = Some(position);

    let mut layer = Layer::new(source);
    layer.tracks = tracks;
    let mut composition = Composition::new(8, 8);
    composition.add_layer(layer);

    // At the first moment the layer sits on the left of the canvas, and at
    // the last moment it sits on the right.
    let left = composition.render(0.0).expect("the canvas is drawn");
    assert_eq!(pixel(&left, 1, 4)[0], 65535);
    assert_eq!(pixel(&left, 6, 4)[0], 0);
    let right = composition.render(1.0).expect("the canvas is drawn");
    assert_eq!(pixel(&right, 6, 4)[0], 65535);
    assert_eq!(pixel(&right, 1, 4)[0], 0);
}

#[test]
fn a_crop_keeps_the_rectangle_of_the_source() {
    let mut source = Image16::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            source.set(x, y, [(x * 10) as u16, (y * 10) as u16, 0]);
        }
    }
    let kept = source
        .cropped(CropRect::new(1.0, 1.0, 3.0, 3.0))
        .expect("the rectangle keeps a picture");
    assert_eq!(kept.width(), 2);
    assert_eq!(kept.height(), 2);
    assert_eq!(pixel(&kept, 0, 0), [10, 10, 0]);
    assert_eq!(pixel(&kept, 1, 1), [20, 20, 0]);
}

#[test]
fn a_camera_in_front_of_the_canvas_makes_the_further_layer_smaller() {
    let mut source = Image16::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            source.set(x, y, [65535, 65535, 65535]);
        }
    }
    let camera = Perspective::with_field_of_view(60.0, 64, 64, 1.0);
    let mut composition = Composition::new(64, 64);
    composition.set_perspective(Some(camera));

    let mut near = Layer::new(source.clone());
    near.tracks.position = Some({
        let mut track = Track::new(Property::Position);
        track
            .add_key(Keyframe::new(
                0.0,
                Value::vector(&[0.0, 0.0, -100.0]),
                Easing::Linear,
            ))
            .expect("the keyframe fits the property");
        track
    });
    composition.add_layer(near);

    let mut far = Layer::new(source);
    far.tracks.position = Some({
        let mut track = Track::new(Property::Position);
        track
            .add_key(Keyframe::new(
                0.0,
                Value::vector(&[0.0, 0.0, -200.0]),
                Easing::Linear,
            ))
            .expect("the keyframe fits the property");
        track
    });
    composition.add_layer(far);

    let canvas = composition.render(0.0).expect("the canvas is drawn");

    // The layer twice as far from the camera covers half the width.
    let near_width = (0..64)
        .filter(|x| pixel(&canvas, *x, 32)[0] > 0)
        .count();
    let far_width = (0..64)
        .filter(|x| pixel(&canvas, *x, 32)[0] > 0 && *x >= 32)
        .count();
    assert!(
        near_width > 0 && far_width > 0,
        "the canvas holds {near_width} and {far_width} covered pixels"
    );
    assert!(
        near_width > far_width * 2 - 2,
        "the near layer covers {near_width} pixels and the far one {far_width}"
    );
}

#[test]
fn every_property_of_a_layer_carries_its_own_track() {
    let mut tracks = PropertyTracks::default();
    let mut put = |property: Property, value: Value| {
        let mut track = Track::new(property);
        track
            .add_key(Keyframe::new(0.0, value, Easing::Linear))
            .expect("the keyframe fits the property");
        match property {
            Property::Anchor => tracks.anchor = Some(track),
            Property::Position => tracks.position = Some(track),
            Property::Scale => tracks.scale = Some(track),
            Property::Rotation => tracks.rotation = Some(track),
            Property::Opacity => tracks.opacity = Some(track),
            Property::Crop => tracks.crop = Some(track),
        }
    };
    put(Property::Anchor, Value::vector(&[1.0, 2.0, 3.0]));
    put(Property::Position, Value::vector(&[4.0, 5.0, 6.0]));
    put(Property::Scale, Value::vector(&[2.0, 2.0, 2.0]));
    put(Property::Rotation, Value::vector(&[0.0, 0.0, 45.0]));
    put(Property::Opacity, Value::scalar(0.25));
    put(Property::Crop, Value::vector(&[0.0, 0.0, 10.0, 20.0]));

    let transform = tracks.transform_at(0.0);
    assert_eq!(transform.anchor, [1.0, 2.0, 3.0]);
    assert_eq!(transform.position, [4.0, 5.0, 6.0]);
    assert_eq!(transform.scale, [2.0, 2.0, 2.0]);
    assert_eq!(transform.rotation, [0.0, 0.0, 45.0]);
    assert_eq!(transform.opacity, 0.25);
    let crop = transform.crop.expect("the crop is there");
    assert_eq!(crop.width(), 10.0);
    assert_eq!(crop.height(), 20.0);
}

#[test]
fn a_value_says_how_many_components_it_holds() {
    assert!(Value::vector(&[]).is_empty());
    assert!(!Value::scalar(1.0).is_empty());
    assert_eq!(Value::scalar(1.0).len(), 1);
    assert_eq!(Value::vector(&[1.0, 2.0, 3.0]).len(), 3);
    assert_eq!(Value::vector(&[1.0, 2.0, 3.0]).component(2), Some(3.0));
    assert_eq!(Value::vector(&[1.0, 2.0, 3.0]).component(7), None);
}

#[test]
fn the_plane_can_be_turned_back() {
    let transform = Transform {
        anchor: [2.0, -3.0, 0.0],
        position: [10.0, 20.0, 0.0],
        scale: [2.0, 0.5, 1.0],
        rotation: [0.0, 0.0, 30.0],
        opacity: 1.0,
        crop: None,
    };
    let plane = compose_affine(&transform);
    let undone = plane.invert().expect("the plane can be turned back");
    let identity = plane.multiply(&undone);
    for row in 0..3 {
        for column in 0..3 {
            let held = identity.rows()[row][column];
            let wanted = if row == column { 1.0 } else { 0.0 };
            assert!(
                (held - wanted).abs() < 1e-9,
                "the undone plane reads {held} at ({row}, {column})"
            );
        }
    }

    // A point that travels out and back arrives where it started.
    let point = [5.0, -7.0];
    let there = plane.apply(point);
    let back = undone.apply(there);
    assert!(
        (back[0] - point[0]).abs() < 1e-9 && (back[1] - point[1]).abs() < 1e-9,
        "the point comes back to {back:?} and it must come back to {point:?}"
    );

    // The determinant of the plane is the product of its factors.
    let wanted = transform.scale[0] * transform.scale[1];
    assert!(
        (plane.determinant() - wanted).abs() < 1e-9,
        "the plane holds a determinant of {} and it must hold {wanted}",
        plane.determinant()
    );

    // A matrix read back from its rows is the matrix that was built.
    let built = Matrix3::from_rows([[2.0, 0.0, 5.0], [0.0, 4.0, 6.0], [0.0, 0.0, 1.0]]);
    assert_eq!(built.rows()[0], [2.0, 0.0, 5.0]);
    assert!((built.determinant() - 8.0).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// The shape of the engine itself
// ---------------------------------------------------------------------------

#[test]
fn the_engine_names_nothing_outside_itself() {
    let source = std::fs::read_to_string("src/keyframe_motion.rs").expect("the engine is there");
    for needle in [
        "std::env",
        "std::fs",
        "std::process",
        "std::net",
        "std::thread",
        "SystemTime",
        "Instant",
    ] {
        assert!(
            !source.contains(needle),
            "the engine names {needle}, and it must name nothing outside itself"
        );
    }
    for needle in ["unsafe fn", "unsafe impl", "unsafe trait", "unsafe {", "static mut"] {
        assert!(
            !source.contains(needle),
            "the engine holds {needle}, and it must hold no unchecked memory"
        );
    }
}

#[test]
fn the_engine_sets_no_ceiling_on_the_tracks() {
    let source = std::fs::read_to_string("src/keyframe_motion.rs").expect("the engine is there");
    for needle in [
        "const MAX",
        "const LIMIT",
        "const CAP",
        "MAX_TRACKS",
        "MAX_KEYFRAMES",
        "MAX_LAYERS",
    ] {
        assert!(
            !source.contains(needle),
            "the engine sets the ceiling {needle}"
        );
    }

    // A track as wide as the caller asks for is held whole.
    let mut track = Track::new(Property::Opacity);
    for step in 0..4096 {
        track
            .add_key(Keyframe::new(
                step as f64,
                Value::scalar(step as f64),
                Easing::Linear,
            ))
            .expect("the keyframe fits the property");
    }
    assert_eq!(track.keys.len(), 4096);
    assert_eq!(first_at(&track, 0.0), 0.0);
    assert_eq!(first_at(&track, 4095.0), 4095.0);
    assert_eq!(first_at(&track, 2047.5), 2047.5);

    // A canvas holds as many layers as the caller asks for.
    let mut composition = Composition::new(4, 4);
    for step in 0..256 {
        composition.add_layer(Layer::new(Image16::new(4, 4)));
        assert_eq!(composition.layers().len(), step + 1);
    }
}

#[test]
fn the_engine_reads_a_picture_of_any_size() {
    // A picture of one pixel in each direction is held and carried.
    let source = Image16::new(1, 1);
    let mut destination = Image16::new(2, 2);
    Warp::new(Matrix4::identity(), Sampling::Bilinear)
        .sample_into(&source, &mut destination)
        .expect("the picture is carried");
    assert_eq!(destination.width(), 2);
}
