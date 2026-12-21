//! Keyframe animation, the easing that shapes it and the compositor that
//! draws it.
//!
//! The module holds the parts of an animation and nothing else:
//!
//! * [`Value`] — the numbers a track carries.
//! * [`Easing`] and [`BezierCurve`] — the shape of the run between two
//!   keyframes.
//! * [`Keyframe`] and [`Track`] — the keyframes of one property, and the value
//!   the property holds at any moment.
//! * [`SpatialPath`] — the route a layer travels along.
//! * [`Property`], [`CropRect`], [`Transform`] and [`PropertyTracks`] — the
//!   transform of a layer.
//! * [`Matrix3`] and [`Matrix4`] — the matrices that carry the transform.
//! * [`Image16`], [`Sampling`] and [`Warp`] — the picture, and the way it is
//!   read where it does not land on a whole sample.
//! * [`Layer`] and [`Composition`] — the layers and the canvas they are drawn
//!   on.
//!
//! # The shape of a run
//!
//! Every segment between two keyframes is shaped by the easing of the keyframe
//! it leaves. The shape is a hold, a straight line, a curve the caller names,
//! or a curve taken from the keyframes around the segment. A named curve is
//! solved with Newton's method, and a bisection takes over whenever the step
//! leaves the segment or the curve turns flat, so the value a curve reports
//! depends on the curve alone and never on where the solver started.
//!
//! The curve of a segment is a cubic with two control points. The place along
//! the curve is found by solving the curve across the run for the place the
//! caller asked for, which is what makes a curve that leaves the segment
//! itself impossible to draw.
//!
//! # The transform of a layer
//!
//! A layer carries an anchor, a position, a scale, a rotation, an opacity and
//! a crop. The anchor is the point of the layer the transform turns about, and
//! the position is where that point sits. The composed matrix carries a point
//! of the layer to its place on the canvas:
//!
//! ```text
//! place = position + rotation * scale * (point - anchor)
//! ```
//!
//! The two-dimensional composer carries the plane and the three-dimensional
//! composer carries the space, and the two agree on the plane whenever the
//! layer is turned only about the axis that faces the canvas.
//!
//! # Precision
//!
//! The values of a track are carried at double precision and the picture at
//! sixteen bits per sample. A sample that is read where the picture does not
//! land on a whole sample is weighted at double precision and rounded once, so
//! a difference of a single step out of the whole range survives the warp.
//!
//! # Capacity
//!
//! A track holds as many keyframes as the caller gives it, a path as many
//! points and a composition as many layers. No count is checked, capped or
//! counted against anywhere in the module.
//!
//! # Purity
//!
//! The module holds no unsafe code, starts no program, depends on no crate
//! beyond the standard library, and reads no clock and no file: the same
//! tracks and the same picture always draw the same frame.

use std::fmt;

// ---------------------------------------------------------------------------
// The refusal of an operation
// ---------------------------------------------------------------------------

/// Why an operation of the animation engine was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MotionError {
    /// The values or the pictures given to the operation do not fit each
    /// other.
    Mismatch(String),
    /// The geometry the operation needs cannot be built.
    Geometry(String),
}

impl fmt::Display for MotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MotionError::Mismatch(text) => write!(f, "the values do not fit: {text}"),
            MotionError::Geometry(text) => write!(f, "the geometry cannot be built: {text}"),
        }
    }
}

impl std::error::Error for MotionError {}

fn mismatch(text: impl Into<String>) -> MotionError {
    MotionError::Mismatch(text.into())
}

fn geometry(text: impl Into<String>) -> MotionError {
    MotionError::Geometry(text.into())
}

// ---------------------------------------------------------------------------
// The values a track carries
// ---------------------------------------------------------------------------

/// A value of one or more components.
///
/// The number of components is whatever the property needs: one for the
/// opacity, three for the anchor, the position, the scale and the rotation,
/// four for the crop.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    components: Vec<f64>,
}

impl Value {
    /// A value of one component.
    pub fn scalar(component: f64) -> Value {
        Value {
            components: vec![component],
        }
    }

    /// A value of the given components.
    pub fn vector(components: &[f64]) -> Value {
        Value {
            components: components.to_vec(),
        }
    }

    /// How many components the value holds.
    pub fn len(&self) -> usize {
        self.components.len()
    }

    /// Whether the value holds no component at all.
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// The components of the value.
    pub fn components(&self) -> &[f64] {
        &self.components
    }

    /// The component at the given place, if the value holds one there.
    pub fn component(&self, index: usize) -> Option<f64> {
        self.components.get(index).copied()
    }

    /// The value the two values reach between them at the given place along
    /// the run.
    ///
    /// With `shortest` set, each component takes the shorter way round, which
    /// is what an angle needs: a turn from three hundred and fifty degrees to
    /// ten degrees goes forward through the zero rather than back through the
    /// whole circle.
    ///
    /// Two values that hold a different number of components reach nothing
    /// between them. The keyframes of a track are checked when they are put on
    /// the track, so the two ends of a run always carry the same number of
    /// components.
    fn between(start: &Value, end: &Value, factor: f64, shortest: bool) -> Option<Value> {
        if start.len() != end.len() {
            return None;
        }
        let mut components = Vec::with_capacity(start.len());
        for (from, to) in start.components.iter().zip(end.components.iter()) {
            let change = if shortest {
                shortest_change(*from, *to)
            } else {
                *to - *from
            };
            components.push(from + change * factor);
        }
        Some(Value { components })
    }
}

/// The change from one angle to another that takes the shorter way round.
fn shortest_change(from: f64, to: f64) -> f64 {
    (to - from + 180.0).rem_euclid(360.0) - 180.0
}

// ---------------------------------------------------------------------------
// The shape of a run
// ---------------------------------------------------------------------------

/// A cubic curve with two control points, the shape of a run between two
/// keyframes.
///
/// The first control point is measured across the run and along it, and so is
/// the second. The curve starts at the origin of the run and ends at its far
/// end, so the value the curve holds at the middle of a run is read from the
/// curve alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BezierCurve {
    /// The first control point, measured across the run.
    pub x1: f64,
    /// The first control point, measured along the run.
    pub y1: f64,
    /// The second control point, measured across the run.
    pub x2: f64,
    /// The second control point, measured along the run.
    pub y2: f64,
}

impl BezierCurve {
    /// The curve of a straight run.
    pub fn linear() -> BezierCurve {
        BezierCurve {
            x1: 1.0 / 3.0,
            y1: 1.0 / 3.0,
            x2: 2.0 / 3.0,
            y2: 2.0 / 3.0,
        }
    }

    /// The published ease that starts slowly and ends quickly.
    pub fn ease_in() -> BezierCurve {
        BezierCurve {
            x1: 0.42,
            y1: 0.0,
            x2: 1.0,
            y2: 1.0,
        }
    }

    /// The published ease that starts quickly and ends slowly.
    pub fn ease_out() -> BezierCurve {
        BezierCurve {
            x1: 0.0,
            y1: 0.0,
            x2: 0.58,
            y2: 1.0,
        }
    }

    /// The published ease that starts and ends slowly.
    pub fn ease_in_out() -> BezierCurve {
        BezierCurve {
            x1: 0.42,
            y1: 0.0,
            x2: 0.58,
            y2: 1.0,
        }
    }

    /// The value the curve holds at the given place along the run.
    ///
    /// The place is read across the run, so the curve answers with the value
    /// that sits at that place of the run rather than with the place itself.
    pub fn value_at(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        let t = self.solve(x);
        curve_value(t, self.y1, self.y2)
    }

    /// The place along the curve that reaches the given place across the run.
    ///
    /// The step of Newton's method is taken first, and the bisection takes
    /// over whenever the step leaves the run or the curve turns flat. The
    /// number of steps is a measure of how far the solver may search, not a
    /// limit on what the caller may ask for.
    fn solve(&self, x: f64) -> f64 {
        let mut t = x;
        for _ in 0..NEWTON_STEPS {
            let error = curve_value(t, self.x1, self.x2) - x;
            if error.abs() <= SOLVER_TOLERANCE {
                return t;
            }
            let slope = curve_slope(t, self.x1, self.x2);
            if slope.abs() <= SOLVER_TOLERANCE {
                break;
            }
            let step = t - error / slope;
            if !(0.0..=1.0).contains(&step) {
                break;
            }
            t = step;
        }
        let mut low = 0.0f64;
        let mut high = 1.0f64;
        let mut middle = x;
        for _ in 0..BISECTION_STEPS {
            let value = curve_value(middle, self.x1, self.x2);
            if (value - x).abs() <= SOLVER_TOLERANCE {
                return middle;
            }
            if value < x {
                low = middle;
            } else {
                high = middle;
            }
            middle = (low + high) / 2.0;
        }
        middle
    }
}

/// The number of steps Newton's method may take before the bisection takes
/// over.
const NEWTON_STEPS: usize = 12;

/// The number of steps the bisection may take before it gives its answer.
const BISECTION_STEPS: usize = 64;

/// The closeness the solver holds the curve to.
const SOLVER_TOLERANCE: f64 = 1e-12;

/// The value of a cubic curve with the given control points at the given place
/// along the curve.
fn curve_value(t: f64, first: f64, second: f64) -> f64 {
    let c = 3.0 * first;
    let b = 3.0 * (second - first) - c;
    let a = 1.0 - c - b;
    ((a * t + b) * t + c) * t
}

/// The slope of a cubic curve with the given control points at the given place
/// along the curve.
fn curve_slope(t: f64, first: f64, second: f64) -> f64 {
    let c = 3.0 * first;
    let b = 3.0 * (second - first) - c;
    let a = 1.0 - c - b;
    (3.0 * a * t + 2.0 * b) * t + c
}

/// The shape of the run that leaves a keyframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Easing {
    /// The value holds at the keyframe until the next one.
    Hold,
    /// The value runs in a straight line to the next keyframe.
    Linear,
    /// The value runs along the curve the caller names.
    Bezier(BezierCurve),
    /// The value runs along a curve taken from the keyframes around the run.
    Auto,
}

// ---------------------------------------------------------------------------
// The tracks of a property
// ---------------------------------------------------------------------------

/// The property a track carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Property {
    /// The point of the layer the transform turns about.
    Anchor,
    /// Where the layer sits.
    Position,
    /// How large the layer is.
    Scale,
    /// How the layer is turned, in degrees about each axis.
    Rotation,
    /// How opaque the layer is.
    Opacity,
    /// The rectangle kept of the source.
    Crop,
}

impl Property {
    /// How many components the property carries.
    pub fn component_count(self) -> usize {
        match self {
            Property::Anchor | Property::Position | Property::Scale | Property::Rotation => 3,
            Property::Opacity => 1,
            Property::Crop => 4,
        }
    }

    /// The name of the property.
    pub fn name(self) -> &'static str {
        match self {
            Property::Anchor => "anchor",
            Property::Position => "position",
            Property::Scale => "scale",
            Property::Rotation => "rotation",
            Property::Opacity => "opacity",
            Property::Crop => "crop",
        }
    }
}

/// One point of a track: a value held at a moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// The moment the keyframe sits at, in seconds.
    pub time: f64,
    /// The value the track holds at that moment.
    pub value: Value,
    /// The shape of the run that leaves the keyframe.
    pub easing: Easing,
}

impl Keyframe {
    /// A keyframe at the given moment.
    pub fn new(time: f64, value: Value, easing: Easing) -> Keyframe {
        Keyframe {
            time,
            value,
            easing,
        }
    }
}

/// A track of one property over time.
///
/// The track holds as many keyframes as the caller gives it. The keyframes
/// stay in the order of their moments however they are put on the track.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// The property the track carries.
    pub property: Property,
    /// The keyframes of the track, in the order of their moments.
    pub keys: Vec<Keyframe>,
}

impl Track {
    /// A track of the given property with no keyframes.
    pub fn new(property: Property) -> Track {
        Track {
            property,
            keys: Vec::new(),
        }
    }

    /// Puts a keyframe on the track, keeping the keyframes in the order of
    /// their moments.
    ///
    /// A keyframe whose value does not carry the number of components the
    /// property needs is refused.
    pub fn add_key(&mut self, key: Keyframe) -> Result<(), MotionError> {
        if key.value.len() != self.property.component_count() {
            return Err(mismatch(format!(
                "the {} property carries {} components and the keyframe carries {}",
                self.property.name(),
                self.property.component_count(),
                key.value.len()
            )));
        }
        let position = self.keys.partition_point(|held| held.time <= key.time);
        self.keys.insert(position, key);
        Ok(())
    }

    /// The value the track holds at the given moment.
    ///
    /// A track with no keyframes holds nothing. A moment outside the track
    /// holds the value of the keyframe nearest to it, and a moment that falls
    /// on a keyframe holds exactly the value of that keyframe.
    pub fn value_at(&self, time: f64) -> Option<Value> {
        let first = self.keys.first()?;
        if self.keys.len() == 1 {
            return Some(first.value.clone());
        }
        let last = self.keys.last()?;
        if time <= first.time {
            return Some(first.value.clone());
        }
        if time >= last.time {
            return Some(last.value.clone());
        }
        let index = self.keys.partition_point(|held| held.time <= time) - 1;
        let start = &self.keys[index];
        let end = &self.keys[index + 1];
        let span = end.time - start.time;
        if span <= 0.0 {
            return Some(end.value.clone());
        }
        let place = (time - start.time) / span;
        self.evaluate(index, place)
    }

    /// The value the track holds between the keyframe at the given index and
    /// the one after it, at the given place along the run.
    fn evaluate(&self, index: usize, place: f64) -> Option<Value> {
        let start = &self.keys[index];
        let end = &self.keys[index + 1];
        let shortest = self.property == Property::Rotation;
        match start.easing {
            Easing::Hold => Some(start.value.clone()),
            Easing::Linear => Value::between(&start.value, &end.value, place, shortest),
            Easing::Bezier(curve) => {
                let factor = curve.value_at(place);
                Value::between(&start.value, &end.value, factor, shortest)
            }
            Easing::Auto => {
                // Every component carries its own curve, taken from the
                // keyframes around the run, so a component that runs flat
                // stays flat and a component that rises keeps its own shape.
                let curves = self.auto_curves(index);
                let mut components = Vec::with_capacity(start.value.len());
                for index_of_component in 0..start.value.len() {
                    let from = start.value.component(index_of_component).unwrap_or(0.0);
                    let to = end.value.component(index_of_component).unwrap_or(from);
                    let curve = curves[index_of_component];
                    let factor = curve.value_at(place);
                    let change = if shortest {
                        shortest_change(from, to)
                    } else {
                        to - from
                    };
                    components.push(from + change * factor);
                }
                Some(Value { components })
            }
        }
    }

    /// The curve of every component of the run that leaves the keyframe at the
    /// given index, taken from the keyframes around the run.
    ///
    /// The curve reaches the keyframe it leaves along the slope the keyframes
    /// around it give it, and the same slope carries it into the keyframe it
    /// reaches, so the run joins its neighbours without a step.
    fn auto_curves(&self, index: usize) -> Vec<BezierCurve> {
        let start = &self.keys[index];
        let end = &self.keys[index + 1];
        let span = end.time - start.time;
        let start_slope = self.slope(index);
        let end_slope = self.slope(index + 1);
        let mut curves = Vec::with_capacity(start.value.len());
        for index_of_component in 0..start.value.len() {
            let from = start.value.component(index_of_component).unwrap_or(0.0);
            let to = end.value.component(index_of_component).unwrap_or(from);
            let change = to - from;
            let curve = if change == 0.0 {
                BezierCurve {
                    x1: 1.0 / 3.0,
                    y1: 0.0,
                    x2: 2.0 / 3.0,
                    y2: 0.0,
                }
            } else {
                BezierCurve {
                    x1: 1.0 / 3.0,
                    y1: start_slope[index_of_component] * span / (3.0 * change),
                    x2: 2.0 / 3.0,
                    y2: 1.0 - end_slope[index_of_component] * span / (3.0 * change),
                }
            };
            curves.push(curve);
        }
        curves
    }

    /// The slope of the track at the keyframe at the given index, taken from
    /// the keyframes around it.
    fn slope(&self, index: usize) -> Vec<f64> {
        let count = self.keys[index].value.len();
        let mut slope = vec![0.0f64; count];
        if self.keys.len() < 2 {
            return slope;
        }
        let (before, after) = if index == 0 {
            (0, 1)
        } else if index + 1 == self.keys.len() {
            (index - 1, index)
        } else {
            (index - 1, index + 1)
        };
        let span = self.keys[after].time - self.keys[before].time;
        if span <= 0.0 {
            return slope;
        }
        for index_of_component in 0..count {
            let from = self.keys[before]
                .value
                .component(index_of_component)
                .unwrap_or(0.0);
            let to = self.keys[after]
                .value
                .component(index_of_component)
                .unwrap_or(from);
            slope[index_of_component] = (to - from) / span;
        }
        slope
    }
}

// ---------------------------------------------------------------------------
// The route a layer travels along
// ---------------------------------------------------------------------------

/// The shape of the runs of a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathShape {
    /// Each run is a straight line to the next point.
    Straight,
    /// Each run is a smooth curve through the points around it.
    Smooth,
}

/// One point of a path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialKey {
    /// The moment the point sits at, in seconds.
    pub time: f64,
    /// Where the point sits.
    pub point: [f64; 3],
    /// The shape of the run that leaves the point.
    pub easing: Easing,
}

impl SpatialKey {
    /// A point at the given moment.
    pub fn new(time: f64, point: [f64; 3], easing: Easing) -> SpatialKey {
        SpatialKey {
            time,
            point,
            easing,
        }
    }
}

/// A path a layer travels along.
///
/// The path holds as many points as the caller gives it. A straight path runs
/// from one point to the next, and a smooth path runs on a curve that passes
/// through the points around the run.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialPath {
    /// The shape of the runs.
    pub shape: PathShape,
    /// The points of the path, in the order of their moments.
    pub keys: Vec<SpatialKey>,
}

impl SpatialPath {
    /// A path of the given shape with no points.
    pub fn new(shape: PathShape) -> SpatialPath {
        SpatialPath {
            shape,
            keys: Vec::new(),
        }
    }

    /// Puts a point on the path, keeping the points in the order of their
    /// moments.
    pub fn add_key(&mut self, key: SpatialKey) {
        let position = self.keys.partition_point(|held| held.time <= key.time);
        self.keys.insert(position, key);
    }

    /// The place on the path at the given moment.
    ///
    /// A path with no points is nowhere, and a moment outside the path holds
    /// the point nearest to it.
    pub fn point_at(&self, time: f64) -> Option<[f64; 3]> {
        let first = self.keys.first()?;
        if self.keys.len() == 1 {
            return Some(first.point);
        }
        let last = self.keys.last()?;
        if time <= first.time {
            return Some(first.point);
        }
        if time >= last.time {
            return Some(last.point);
        }
        let index = self.keys.partition_point(|held| held.time <= time) - 1;
        let start = self.keys[index];
        let end = self.keys[index + 1];
        let span = end.time - start.time;
        if span <= 0.0 {
            return Some(end.point);
        }
        let place = (time - start.time) / span;
        let along = match start.easing {
            Easing::Hold => 0.0,
            Easing::Linear => place,
            Easing::Bezier(curve) => curve.value_at(place),
            Easing::Auto => place,
        };
        Some(self.run(index, along))
    }

    /// The place on the run that leaves the point at the given index, at the
    /// given place along the run.
    fn run(&self, index: usize, along: f64) -> [f64; 3] {
        let start = self.keys[index].point;
        let end = self.keys[index + 1].point;
        match self.shape {
            PathShape::Straight => {
                let mut point = [0.0f64; 3];
                for axis in 0..3 {
                    point[axis] = start[axis] + (end[axis] - start[axis]) * along;
                }
                point
            }
            PathShape::Smooth => {
                let before = self.keys[index.saturating_sub(1)].point;
                let after = self.keys.get(index + 2).map(|held| held.point);
                let first = control_point(start, before, end);
                let second = control_point(end, start, after.unwrap_or(end));
                let mut point = [0.0f64; 3];
                let one = 1.0 - along;
                for axis in 0..3 {
                    point[axis] = one * one * one * start[axis]
                        + 3.0 * one * one * along * first[axis]
                        + 3.0 * one * along * along * second[axis]
                        + along * along * along * end[axis];
                }
                point
            }
        }
    }
}

/// The control point a smooth run leaves a point with, taken from the points
/// around it.
fn control_point(point: [f64; 3], before: [f64; 3], after: [f64; 3]) -> [f64; 3] {
    let mut control = [0.0f64; 3];
    for axis in 0..3 {
        control[axis] = point[axis] + (after[axis] - before[axis]) / 6.0;
    }
    control
}

// ---------------------------------------------------------------------------
// The transform of a layer
// ---------------------------------------------------------------------------

/// The rectangle kept of the source of a layer, in the pixels of the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropRect {
    /// The left edge of the kept rectangle.
    pub left: f64,
    /// The top edge of the kept rectangle.
    pub top: f64,
    /// The right edge of the kept rectangle.
    pub right: f64,
    /// The bottom edge of the kept rectangle.
    pub bottom: f64,
}

impl CropRect {
    /// A rectangle from its four edges.
    pub fn new(left: f64, top: f64, right: f64, bottom: f64) -> CropRect {
        CropRect {
            left,
            top,
            right,
            bottom,
        }
    }

    /// The width of the rectangle.
    pub fn width(&self) -> f64 {
        self.right - self.left
    }

    /// The height of the rectangle.
    pub fn height(&self) -> f64 {
        self.bottom - self.top
    }

    /// Whether the rectangle holds no picture.
    pub fn is_empty(&self) -> bool {
        self.width() <= 0.0 || self.height() <= 0.0
    }
}

/// The transform of a layer at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// The point of the layer the transform turns about.
    pub anchor: [f64; 3],
    /// Where the layer sits.
    pub position: [f64; 3],
    /// How large the layer is.
    pub scale: [f64; 3],
    /// How the layer is turned, in degrees about each axis.
    pub rotation: [f64; 3],
    /// How opaque the layer is.
    pub opacity: f64,
    /// The rectangle kept of the source.
    pub crop: Option<CropRect>,
}

impl Default for Transform {
    fn default() -> Transform {
        Transform {
            anchor: [0.0; 3],
            position: [0.0; 3],
            scale: [1.0; 3],
            rotation: [0.0; 3],
            opacity: 1.0,
            crop: None,
        }
    }
}

/// The tracks of every property of a layer.
///
/// A property with no track holds the value it has when nothing moves it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PropertyTracks {
    /// The track of the point the transform turns about.
    pub anchor: Option<Track>,
    /// The track of where the layer sits.
    pub position: Option<Track>,
    /// The track of how large the layer is.
    pub scale: Option<Track>,
    /// The track of how the layer is turned.
    pub rotation: Option<Track>,
    /// The track of how opaque the layer is.
    pub opacity: Option<Track>,
    /// The track of the rectangle kept of the source.
    pub crop: Option<Track>,
}

impl PropertyTracks {
    /// The transform the tracks describe at the given moment.
    pub fn transform_at(&self, time: f64) -> Transform {
        let mut transform = Transform::default();
        if let Some(value) = self.anchor.as_ref().and_then(|track| track.value_at(time)) {
            transform.anchor = components(&value, 3);
        }
        if let Some(value) = self
            .position
            .as_ref()
            .and_then(|track| track.value_at(time))
        {
            transform.position = components(&value, 3);
        }
        if let Some(value) = self.scale.as_ref().and_then(|track| track.value_at(time)) {
            transform.scale = components(&value, 3);
        }
        if let Some(value) = self
            .rotation
            .as_ref()
            .and_then(|track| track.value_at(time))
        {
            transform.rotation = components(&value, 3);
        }
        if let Some(value) = self.opacity.as_ref().and_then(|track| track.value_at(time)) {
            transform.opacity = value.component(0).unwrap_or(1.0);
        }
        if let Some(value) = self.crop.as_ref().and_then(|track| track.value_at(time)) {
            transform.crop = Some(CropRect::new(
                value.component(0).unwrap_or(0.0),
                value.component(1).unwrap_or(0.0),
                value.component(2).unwrap_or(0.0),
                value.component(3).unwrap_or(0.0),
            ));
        }
        transform
    }
}

/// The first components of a value, padded with zeros.
fn components(value: &Value, count: usize) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for axis in 0..count.min(3) {
        out[axis] = value.component(axis).unwrap_or(0.0);
    }
    out
}

// ---------------------------------------------------------------------------
// The matrices that carry the transform
// ---------------------------------------------------------------------------

/// A matrix of three rows of three values, the transform of a plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix3 {
    rows: [[f64; 3]; 3],
}

impl Matrix3 {
    /// The matrix that changes nothing.
    pub fn identity() -> Matrix3 {
        Matrix3 {
            rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// The matrix with the given rows.
    pub fn from_rows(rows: [[f64; 3]; 3]) -> Matrix3 {
        Matrix3 { rows }
    }

    /// The rows of the matrix.
    pub fn rows(&self) -> &[[f64; 3]; 3] {
        &self.rows
    }

    /// The matrix that moves the plane by the given distance.
    pub fn translation(dx: f64, dy: f64) -> Matrix3 {
        Matrix3 {
            rows: [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]],
        }
    }

    /// The matrix that scales the plane by the given factors.
    pub fn scaling(sx: f64, sy: f64) -> Matrix3 {
        Matrix3 {
            rows: [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// The matrix that turns the plane by the given angle, in degrees.
    pub fn rotation(degrees: f64) -> Matrix3 {
        let radians = degrees.to_radians();
        let (sin, cos) = radians.sin_cos();
        Matrix3 {
            rows: [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// The matrix that carries the plane by this matrix and then the other.
    pub fn multiply(&self, other: &Matrix3) -> Matrix3 {
        let mut rows = [[0.0f64; 3]; 3];
        for row in 0..3 {
            for column in 0..3 {
                let mut sum = 0.0;
                for index in 0..3 {
                    sum += self.rows[row][index] * other.rows[index][column];
                }
                rows[row][column] = sum;
            }
        }
        Matrix3 { rows }
    }

    /// The place a point of the plane reaches under the matrix.
    pub fn apply(&self, point: [f64; 2]) -> [f64; 2] {
        let x = self.rows[0][0] * point[0] + self.rows[0][1] * point[1] + self.rows[0][2];
        let y = self.rows[1][0] * point[0] + self.rows[1][1] * point[1] + self.rows[1][2];
        [x, y]
    }

    /// The determinant of the matrix.
    pub fn determinant(&self) -> f64 {
        let m = &self.rows;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// The matrix that undoes this matrix.
    pub fn invert(&self) -> Result<Matrix3, MotionError> {
        let determinant = self.determinant();
        if determinant.abs() <= f64::EPSILON {
            return Err(geometry("the plane cannot be turned back"));
        }
        let m = &self.rows;
        let mut rows = [[0.0f64; 3]; 3];
        rows[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / determinant;
        rows[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant;
        rows[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / determinant;
        rows[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / determinant;
        rows[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant;
        rows[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / determinant;
        rows[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / determinant;
        rows[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant;
        rows[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant;
        Ok(Matrix3 { rows })
    }
}

/// A matrix of four rows of four values, the transform of a space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix4 {
    rows: [[f64; 4]; 4],
}

impl Matrix4 {
    /// The matrix that changes nothing.
    pub fn identity() -> Matrix4 {
        Matrix4 {
            rows: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// The matrix with the given rows.
    pub fn from_rows(rows: [[f64; 4]; 4]) -> Matrix4 {
        Matrix4 { rows }
    }

    /// The rows of the matrix.
    pub fn rows(&self) -> &[[f64; 4]; 4] {
        &self.rows
    }

    /// The matrix that moves the space by the given distance.
    pub fn translation(offset: [f64; 3]) -> Matrix4 {
        Matrix4 {
            rows: [
                [1.0, 0.0, 0.0, offset[0]],
                [0.0, 1.0, 0.0, offset[1]],
                [0.0, 0.0, 1.0, offset[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// The matrix that scales the space by the given factors.
    pub fn scaling(factors: [f64; 3]) -> Matrix4 {
        Matrix4 {
            rows: [
                [factors[0], 0.0, 0.0, 0.0],
                [0.0, factors[1], 0.0, 0.0],
                [0.0, 0.0, factors[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// The matrix that turns the space about the axis that runs across.
    pub fn rotation_x(degrees: f64) -> Matrix4 {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Matrix4 {
            rows: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, cos, -sin, 0.0],
                [0.0, sin, cos, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// The matrix that turns the space about the axis that runs up.
    pub fn rotation_y(degrees: f64) -> Matrix4 {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Matrix4 {
            rows: [
                [cos, 0.0, sin, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-sin, 0.0, cos, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// The matrix that turns the space about the axis that faces the canvas.
    pub fn rotation_z(degrees: f64) -> Matrix4 {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Matrix4 {
            rows: [
                [cos, -sin, 0.0, 0.0],
                [sin, cos, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// The matrix that carries the space by this matrix and then the other.
    pub fn multiply(&self, other: &Matrix4) -> Matrix4 {
        let mut rows = [[0.0f64; 4]; 4];
        for row in 0..4 {
            for column in 0..4 {
                let mut sum = 0.0;
                for index in 0..4 {
                    sum += self.rows[row][index] * other.rows[index][column];
                }
                rows[row][column] = sum;
            }
        }
        Matrix4 { rows }
    }

    /// The place a point of the space reaches under the matrix.
    pub fn apply_point(&self, point: [f64; 3]) -> [f64; 3] {
        let place = self.apply_homogeneous([point[0], point[1], point[2], 1.0]);
        [place[0], place[1], place[2]]
    }

    /// The place a place of the space reaches under the matrix, with the
    /// weight the matrix gives it.
    pub fn apply_homogeneous(&self, point: [f64; 4]) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        for row in 0..4 {
            let mut sum = 0.0;
            for index in 0..4 {
                sum += self.rows[row][index] * point[index];
            }
            out[row] = sum;
        }
        out
    }

    /// The determinant of the matrix.
    pub fn determinant(&self) -> f64 {
        let m = &self.rows;
        let mut total = 0.0;
        for column in 0..4 {
            let mut minor = [[0.0f64; 3]; 3];
            for row in 0..3 {
                let mut taken = 0;
                for index in 0..4 {
                    if index == column {
                        continue;
                    }
                    minor[row][taken] = m[row + 1][index];
                    taken += 1;
                }
            }
            let sign = if column % 2 == 0 { 1.0 } else { -1.0 };
            total += sign * m[0][column] * determinant_of_three(&minor);
        }
        total
    }

    /// The matrix that undoes this matrix.
    pub fn invert(&self) -> Result<Matrix4, MotionError> {
        let mut work = [[0.0f64; 8]; 4];
        for row in 0..4 {
            for column in 0..4 {
                work[row][column] = self.rows[row][column];
            }
            work[row][row + 4] = 1.0;
        }
        for pivot in 0..4 {
            let mut strongest = pivot;
            for row in pivot..4 {
                if work[row][pivot].abs() > work[strongest][pivot].abs() {
                    strongest = row;
                }
            }
            if work[strongest][pivot].abs() <= f64::EPSILON {
                return Err(geometry("the space cannot be turned back"));
            }
            work.swap(pivot, strongest);
            let divisor = work[pivot][pivot];
            for column in 0..8 {
                work[pivot][column] /= divisor;
            }
            for row in 0..4 {
                if row == pivot {
                    continue;
                }
                let factor = work[row][pivot];
                if factor == 0.0 {
                    continue;
                }
                for column in 0..8 {
                    work[row][column] -= factor * work[pivot][column];
                }
            }
        }
        let mut rows = [[0.0f64; 4]; 4];
        for row in 0..4 {
            for column in 0..4 {
                rows[row][column] = work[row][column + 4];
            }
        }
        Ok(Matrix4 { rows })
    }
}

/// The determinant of a matrix of three rows of three values.
fn determinant_of_three(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The matrix that carries a transform in the plane.
pub fn compose_affine(transform: &Transform) -> Matrix3 {
    let turn = Matrix3::rotation(transform.rotation[2]);
    let size = Matrix3::scaling(transform.scale[0], transform.scale[1]);
    let from_anchor = Matrix3::translation(-transform.anchor[0], -transform.anchor[1]);
    let to_place = Matrix3::translation(transform.position[0], transform.position[1]);
    to_place
        .multiply(&turn)
        .multiply(&size)
        .multiply(&from_anchor)
}

/// The matrix that carries a transform in the space.
///
/// The layer is turned about the axis that faces the canvas first, then about
/// the axis that runs up, and then about the axis that runs across.
pub fn compose_matrix4(transform: &Transform) -> Matrix4 {
    let turn = Matrix4::rotation_z(transform.rotation[2])
        .multiply(&Matrix4::rotation_y(transform.rotation[1]))
        .multiply(&Matrix4::rotation_x(transform.rotation[0]));
    let size = Matrix4::scaling(transform.scale);
    let from_anchor = Matrix4::translation([
        -transform.anchor[0],
        -transform.anchor[1],
        -transform.anchor[2],
    ]);
    let to_place = Matrix4::translation(transform.position);
    to_place
        .multiply(&turn)
        .multiply(&size)
        .multiply(&from_anchor)
}

/// The camera a composition is seen through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Perspective {
    /// The distance from the camera to the picture plane, in pixels.
    pub focal_length: f64,
    /// The height of the picture at the picture plane, in pixels.
    pub sensor_height: f64,
    /// The distance from the camera to the near plane.
    pub near: f64,
}

impl Perspective {
    /// A camera that sees the given angle across the picture, with the given
    /// picture size and the given distance to the near plane.
    ///
    /// The picture plane sits the focal length away from the camera, so the
    /// half width of the picture at that plane is the tangent of half the
    /// angle.
    pub fn with_field_of_view(
        field_of_view: f64,
        width: usize,
        height: usize,
        near: f64,
    ) -> Perspective {
        let half = (field_of_view.to_radians() / 2.0).tan();
        let focal_length = if half > 0.0 {
            (width.max(1) as f64 / 2.0) / half
        } else {
            width.max(1) as f64
        };
        Perspective {
            focal_length,
            sensor_height: height.max(1) as f64,
            near,
        }
    }

    /// The matrix that carries the space in front of the camera onto the
    /// picture.
    pub fn projection(&self, aspect: f64) -> Matrix4 {
        let focal = if self.sensor_height > 0.0 {
            self.focal_length / self.sensor_height
        } else {
            1.0
        };
        let width = if aspect > 0.0 {
            2.0 * focal / aspect
        } else {
            2.0 * focal
        };
        Matrix4::from_rows([
            [width, 0.0, 0.0, 0.0],
            [0.0, 2.0 * focal, 0.0, 0.0],
            [0.0, 0.0, -1.0, -self.near],
            [0.0, 0.0, -1.0, 0.0],
        ])
    }
}

/// The matrix that carries the pixels of a source into the canvas.
///
/// The pixels of the source are measured from the middle of the source, and
/// the canvas is measured from its middle as well, so a layer with no
/// transform sits in the middle of the canvas. With a camera in front of the
/// canvas, the space in front of the camera is carried onto the picture
/// first.
pub fn source_to_canvas(
    transform: &Transform,
    source: (usize, usize),
    canvas: (usize, usize),
    perspective: Option<&Perspective>,
) -> Result<Matrix4, MotionError> {
    let (source_width, source_height) = source;
    let (canvas_width, canvas_height) = canvas;
    if source_width == 0 || source_height == 0 {
        return Err(geometry("the source holds no picture"));
    }
    if canvas_width == 0 || canvas_height == 0 {
        return Err(geometry("the canvas holds no picture"));
    }
    let to_middle = Matrix4::translation([
        -(source_width as f64) / 2.0,
        -(source_height as f64) / 2.0,
        0.0,
    ]);
    let placed = compose_matrix4(transform).multiply(&to_middle);
    match perspective {
        None => {
            let to_pixels =
                Matrix4::translation([canvas_width as f64 / 2.0, canvas_height as f64 / 2.0, 0.0]);
            Ok(to_pixels.multiply(&placed))
        }
        Some(camera) => {
            let aspect = canvas_width as f64 / canvas_height as f64;
            let projected = camera.projection(aspect).multiply(&placed);
            let to_pixels = Matrix4::from_rows([
                [canvas_width as f64 / 2.0, 0.0, 0.0, 0.0],
                [0.0, canvas_height as f64 / 2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [
                    canvas_width as f64 / 2.0,
                    canvas_height as f64 / 2.0,
                    0.0,
                    1.0,
                ],
            ]);
            Ok(to_pixels.multiply(&projected))
        }
    }
}

// ---------------------------------------------------------------------------
// The picture and the way it is read
// ---------------------------------------------------------------------------

/// A picture of sixteen-bit samples, three channels wide.
#[derive(Clone, Debug, PartialEq)]
pub struct Image16 {
    width: usize,
    height: usize,
    samples: Vec<[u16; 3]>,
}

impl Image16 {
    /// A picture of the given size, filled with black.
    pub fn new(width: usize, height: usize) -> Image16 {
        Image16 {
            width,
            height,
            samples: vec![[0, 0, 0]; width * height],
        }
    }

    /// A picture of the given size holding the given samples, one per pixel.
    pub fn from_samples(
        width: usize,
        height: usize,
        samples: Vec<[u16; 3]>,
    ) -> Result<Image16, MotionError> {
        if samples.len() != width * height {
            return Err(mismatch(format!(
                "a picture of {} pixels holds {} samples",
                width * height,
                samples.len()
            )));
        }
        Ok(Image16 {
            width,
            height,
            samples,
        })
    }

    /// The width of the picture in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The height of the picture in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The sample at the given place.
    pub fn sample(&self, x: usize, y: usize) -> [u16; 3] {
        self.samples[y * self.width + x]
    }

    /// Puts the sample at the given place.
    pub fn set(&mut self, x: usize, y: usize, value: [u16; 3]) {
        self.samples[y * self.width + x] = value;
    }

    /// The samples of the picture, one per pixel, in the order of the rows.
    pub fn samples(&self) -> &[[u16; 3]] {
        &self.samples
    }

    /// The samples of the picture, one per pixel, in the order of the rows.
    pub fn samples_mut(&mut self) -> &mut [[u16; 3]] {
        &mut self.samples
    }

    /// The rectangle of the picture the given rectangle keeps.
    ///
    /// The edges of the rectangle are in the pixels of the picture, and the
    /// rectangle kept reaches from the whole pixel below the left and top
    /// edges to the whole pixel above the right and bottom edges.
    pub fn cropped(&self, crop: CropRect) -> Result<Image16, MotionError> {
        if crop.is_empty() {
            return Err(geometry("the rectangle keeps no picture"));
        }
        let left = crop.left.floor().max(0.0).min(self.width as f64) as usize;
        let top = crop.top.floor().max(0.0).min(self.height as f64) as usize;
        let right = (crop.right.ceil().max(0.0).min(self.width as f64)) as usize;
        let bottom = (crop.bottom.ceil().max(0.0).min(self.height as f64)) as usize;
        if right <= left || bottom <= top {
            return Err(geometry("the rectangle keeps no picture"));
        }
        let mut samples = Vec::with_capacity((right - left) * (bottom - top));
        for y in top..bottom {
            for x in left..right {
                samples.push(self.sample(x, y));
            }
        }
        Image16::from_samples(right - left, bottom - top, samples)
    }
}

/// How a source is read where the picture does not land on a whole sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// The four samples around the place are weighted by their distance.
    Bilinear,
    /// The sixteen samples around the place are weighted by a smooth kernel.
    Bicubic,
}

/// A warp that carries a source picture into another place.
///
/// The matrix of the warp maps the place in the source to the place in the
/// destination.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Warp {
    matrix: Matrix4,
    sampling: Sampling,
}

impl Warp {
    /// A warp that carries the source by the given matrix.
    pub fn new(matrix: Matrix4, sampling: Sampling) -> Warp {
        Warp { matrix, sampling }
    }

    /// The matrix the warp carries the source by.
    pub fn matrix(&self) -> Matrix4 {
        self.matrix
    }

    /// Carries the source into the destination, reporting the share of every
    /// destination pixel the source covers.
    ///
    /// A destination pixel the source does not reach is left as it was.
    pub fn sample_into(
        &self,
        source: &Image16,
        destination: &mut Image16,
    ) -> Result<Vec<f64>, MotionError> {
        if source.width() == 0 || source.height() == 0 {
            return Err(geometry("the source holds no picture"));
        }
        let backward = self.matrix.invert()?;
        let mut coverage = vec![0.0f64; destination.width() * destination.height()];
        let last_x = source.width() as f64;
        let last_y = source.height() as f64;
        for y in 0..destination.height() {
            for x in 0..destination.width() {
                let place = backward.apply_homogeneous([x as f64 + 0.5, y as f64 + 0.5, 0.0, 1.0]);
                let weight = place[3];
                if weight == 0.0 || !weight.is_finite() {
                    continue;
                }
                let source_x = place[0] / weight;
                let source_y = place[1] / weight;
                // The picture covers the place from its first edge to its
                // last, and the sample at an edge is the sample at the
                // nearest whole pixel.
                if !(0.0..=last_x).contains(&source_x) || !(0.0..=last_y).contains(&source_y) {
                    continue;
                }
                let value = match self.sampling {
                    Sampling::Bilinear => sample_bilinear(source, source_x - 0.5, source_y - 0.5),
                    Sampling::Bicubic => sample_bicubic(source, source_x - 0.5, source_y - 0.5),
                };
                destination.set(x, y, value);
                coverage[y * destination.width() + x] = 1.0;
            }
        }
        Ok(coverage)
    }
}

/// The colour of the source at the given place, taken from the four samples
/// around it.
fn sample_bilinear(source: &Image16, x: f64, y: f64) -> [u16; 3] {
    let width = source.width() as i64;
    let height = source.height() as i64;
    let left = (x.floor() as i64).clamp(0, width - 1);
    let top = (y.floor() as i64).clamp(0, height - 1);
    let right = (left + 1).min(width - 1);
    let bottom = (top + 1).min(height - 1);
    let blend_x = x - x.floor();
    let blend_y = y - y.floor();
    let mut value = [0.0f64; 3];
    for (index, weight) in [
        (top * width + left, (1.0 - blend_x) * (1.0 - blend_y)),
        (top * width + right, blend_x * (1.0 - blend_y)),
        (bottom * width + left, (1.0 - blend_x) * blend_y),
        (bottom * width + right, blend_x * blend_y),
    ] {
        let sample = source.samples()[index as usize];
        for channel in 0..3 {
            value[channel] += f64::from(sample[channel]) * weight;
        }
    }
    [
        to_sample(value[0]),
        to_sample(value[1]),
        to_sample(value[2]),
    ]
}

/// The colour of the source at the given place, taken from the sixteen samples
/// around it and weighted by a smooth kernel.
fn sample_bicubic(source: &Image16, x: f64, y: f64) -> [u16; 3] {
    let width = source.width() as i64;
    let height = source.height() as i64;
    let base_x = x.floor() as i64;
    let base_y = y.floor() as i64;
    let weights_x = kernel(x - x.floor());
    let weights_y = kernel(y - y.floor());
    let mut value = [0.0f64; 3];
    for row in 0..4 {
        let sample_y = (base_y - 1 + row as i64).clamp(0, height - 1);
        for column in 0..4 {
            let sample_x = (base_x - 1 + column as i64).clamp(0, width - 1);
            let weight = weights_x[column] * weights_y[row];
            let sample = source.samples()[(sample_y * width + sample_x) as usize];
            for channel in 0..3 {
                value[channel] += f64::from(sample[channel]) * weight;
            }
        }
    }
    [
        to_sample(value[0]),
        to_sample(value[1]),
        to_sample(value[2]),
    ]
}

/// The weights of the four samples around a place, for the smooth kernel.
///
/// The kernel is the one that runs a curve through the four samples around
/// the place, so the weights add up to one and they reach the place itself:
/// a picture that carries a straight ramp keeps it through the warp, and a
/// picture that carries a curve is followed closely.
fn kernel(place: f64) -> [f64; 4] {
    let squared = place * place;
    let cubed = squared * place;
    [
        0.5 * (-place + 2.0 * squared - cubed),
        0.5 * (2.0 - 5.0 * squared + 3.0 * cubed),
        0.5 * (place + 4.0 * squared - 3.0 * cubed),
        0.5 * (-squared + cubed),
    ]
}

/// The sixteen-bit sample the weighted sum comes to.
fn to_sample(value: f64) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    if value >= 65535.0 {
        return 65535;
    }
    value.round() as u16
}

// ---------------------------------------------------------------------------
// The canvas and the layers on it
// ---------------------------------------------------------------------------

/// A source picture and the tracks that move it.
#[derive(Clone, Debug)]
pub struct Layer {
    /// The picture of the layer.
    pub source: Image16,
    /// The tracks that move the layer.
    pub tracks: PropertyTracks,
    /// The route the layer travels along, which takes the place of the
    /// position track when it is there.
    pub path: Option<SpatialPath>,
    /// How the source is read where it does not land on a whole sample.
    pub sampling: Sampling,
}

impl Layer {
    /// A layer of the given source.
    pub fn new(source: Image16) -> Layer {
        Layer {
            source,
            tracks: PropertyTracks::default(),
            path: None,
            sampling: Sampling::Bilinear,
        }
    }

    /// The transform of the layer at the given moment.
    ///
    /// A path on the layer takes the place of the position track, because the
    /// path says where the layer travels and the track says where it sits.
    pub fn transform_at(&self, time: f64) -> Transform {
        let mut transform = self.tracks.transform_at(time);
        if let Some(path) = &self.path {
            if let Some(point) = path.point_at(time) {
                transform.position = point;
            }
        }
        transform
    }
}

/// A canvas the layers are drawn on.
#[derive(Clone, Debug)]
pub struct Composition {
    width: usize,
    height: usize,
    layers: Vec<Layer>,
    perspective: Option<Perspective>,
}

impl Composition {
    /// A canvas of the given size with no layers on it.
    pub fn new(width: usize, height: usize) -> Composition {
        Composition {
            width,
            height,
            layers: Vec::new(),
            perspective: None,
        }
    }

    /// Puts a layer on the canvas, over the layers already there.
    pub fn add_layer(&mut self, layer: Layer) {
        self.layers.push(layer);
    }

    /// The camera the canvas is seen through.
    pub fn set_perspective(&mut self, perspective: Option<Perspective>) {
        self.perspective = perspective;
    }

    /// The layers of the canvas, in the order they are drawn.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The width of the canvas in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The height of the canvas in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Draws the layers on the canvas at the given moment.
    ///
    /// The canvas starts black, and every layer is drawn over the layers
    /// already there with the share of its opacity.
    pub fn render(&self, time: f64) -> Result<Image16, MotionError> {
        let mut canvas = Image16::new(self.width, self.height);
        for layer in &self.layers {
            let transform = layer.transform_at(time);
            let cropped;
            let source = match transform.crop {
                Some(crop) => {
                    cropped = layer.source.cropped(crop)?;
                    &cropped
                }
                None => &layer.source,
            };
            let matrix = source_to_canvas(
                &transform,
                (source.width(), source.height()),
                (self.width, self.height),
                self.perspective.as_ref(),
            )?;
            let warp = Warp::new(matrix, layer.sampling);
            let mut painted = Image16::new(self.width, self.height);
            let coverage = warp.sample_into(&source, &mut painted)?;
            blend(&mut canvas, &painted, &coverage, transform.opacity);
        }
        Ok(canvas)
    }
}

/// The layer is drawn over the canvas with the share of its opacity.
fn blend(canvas: &mut Image16, painted: &Image16, coverage: &[f64], opacity: f64) {
    let share_of_opacity = opacity.clamp(0.0, 1.0);
    let width = canvas.width();
    for index in 0..width * canvas.height() {
        let share = share_of_opacity * coverage[index];
        if share <= 0.0 {
            continue;
        }
        let source = painted.samples()[index];
        let target = canvas.samples()[index];
        for channel in 0..3 {
            let mixed =
                f64::from(target[channel]) * (1.0 - share) + f64::from(source[channel]) * share;
            canvas.samples_mut()[index][channel] = to_sample(mixed);
        }
    }
}
