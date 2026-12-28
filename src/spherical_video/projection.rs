//! The spherical picture math: the projections a spherical picture is laid
//! out in, the packing of a stereo pair, the view a flat picture is rendered
//! from, and the rotations that carry a horizon correction.

use serde_json::Value;

use crate::keyframe_motion::{
    BezierCurve, Easing, Keyframe, Property, Track, Value as MotionValue,
};

/// The projection a spherical picture is laid out in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// The whole sphere: the full circle of yaw across the picture and the
    /// full rise of pitch down it.
    Equirectangular,
    /// The front hemisphere: half the circle of yaw across the picture and
    /// the full rise of pitch down it.
    HalfEquirectangular,
    Cubemap,
    Mesh,
}

impl Projection {
    /// The projection a name names.
    pub fn parse(name: &str) -> Result<Projection, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "equirectangular" => Ok(Projection::Equirectangular),
            "half_equirectangular" => Ok(Projection::HalfEquirectangular),
            "cubemap" => Ok(Projection::Cubemap),
            "mesh" => Ok(Projection::Mesh),
            other => Err(format!("Unknown projection: {other}")),
        }
    }

    /// The name of the projection.
    pub fn name(self) -> &'static str {
        match self {
            Projection::Equirectangular => "equirectangular",
            Projection::HalfEquirectangular => "half_equirectangular",
            Projection::Cubemap => "cubemap",
            Projection::Mesh => "mesh",
        }
    }

    /// The yaw and pitch degrees a point of the projection looks at. The yaw
    /// runs across the picture and the pitch up from the horizon, so the top
    /// of the picture is the sky and the middle is the horizon.
    pub fn angle(self, u: f64, v: f64) -> (f64, f64) {
        let pitch = 90.0 - v * 180.0;
        match self {
            Projection::Equirectangular => (u * 360.0 - 180.0, pitch),
            Projection::HalfEquirectangular => ((u - 0.5) * 180.0, pitch),
            Projection::Cubemap | Projection::Mesh => {
                let [x, y, z] = cube_direction(u, v);
                (x.atan2(z).to_degrees(), y.atan2(x.hypot(z)).to_degrees())
            }
        }
    }

    /// The point of the projection a direction falls at, or nothing when the
    /// direction falls outside the picture. The yaw of a full sphere wraps
    /// through the seam; the yaw of a half sphere does not.
    pub fn point(self, yaw_deg: f64, pitch_deg: f64) -> Option<(f64, f64)> {
        let v = ((90.0 - pitch_deg) / 180.0).clamp(0.0, 1.0);
        let u = match self {
            Projection::Cubemap | Projection::Mesh => {
                return Some(cube_point(direction(yaw_deg, pitch_deg), [0.0; 2]));
            }
            Projection::Equirectangular => {
                let mut wrapped = (yaw_deg + 180.0) / 360.0;
                wrapped -= wrapped.floor();
                wrapped
            }
            Projection::HalfEquirectangular => {
                let u = yaw_deg / 180.0 + 0.5;
                if !(0.0..=1.0).contains(&u) {
                    return None;
                }
                u
            }
        };
        Some((u, v))
    }

    /// The point of the projection a direction falls at.
    pub fn point_of(self, direction: [f64; 3]) -> Option<(f64, f64)> {
        if matches!(self, Self::Cubemap | Self::Mesh) {
            return Some(cube_point(direction, [0.0; 2]));
        }
        let yaw = direction[0].atan2(direction[2]).to_degrees();
        let horizontal = (direction[0] * direction[0] + direction[2] * direction[2]).sqrt();
        let pitch = direction[1].atan2(horizontal).to_degrees();
        self.point(yaw, pitch)
    }
}

// Layout zero has right, left and up above down, front and back. The same
// atlas is used for newly authored triangle meshes. Local Y increases down.
pub fn cube_face(face: usize, x: f64, y: f64) -> [f64; 3] {
    match face {
        0 => [1.0, -y, -x],
        1 => [-1.0, -y, x],
        2 => [-x, 1.0, -y],
        3 => [-x, -1.0, y],
        4 => [x, -y, 1.0],
        _ => [-x, -y, -1.0],
    }
}

pub fn cube_direction(u: f64, v: f64) -> [f64; 3] {
    let col = ((u * 3.0) as usize).min(2);
    let row = ((v * 2.0) as usize).min(1);
    cube_face(
        col + 3 * row,
        (3.0 * u - col as f64) * 2.0 - 1.0,
        (2.0 * v - row as f64) * 2.0 - 1.0,
    )
}

pub fn cube_point([x, y, z]: [f64; 3], padding: [f64; 2]) -> (f64, f64) {
    let major = x.abs().max(y.abs()).max(z.abs());
    let (face, a, b) = if major == x.abs() {
        if x > 0.0 {
            (0, -z, -y)
        } else {
            (1, z, -y)
        }
    } else if major == y.abs() {
        if y > 0.0 {
            (2, -x, -z)
        } else {
            (3, -x, z)
        }
    } else if z > 0.0 {
        (4, x, -y)
    } else {
        (5, -x, -y)
    };
    let local = |n: f64, p: f64| 0.5 + (0.5 - p) * n / major;
    (
        ((face % 3) as f64 + local(a, padding[0])) / 3.0,
        ((face / 3) as f64 + local(b, padding[1])) / 2.0,
    )
}

/// How a stereo pair is packed into one picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StereoLayout {
    /// One eye fills the picture.
    Monoscopic,
    /// The eyes sit side by side.
    SideBySide,
    /// The eyes sit one above the other.
    TopBottom,
}

impl StereoLayout {
    /// The layout a name names.
    pub fn parse(name: &str) -> Result<StereoLayout, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "monoscopic" => Ok(StereoLayout::Monoscopic),
            "side_by_side" => Ok(StereoLayout::SideBySide),
            "top_bottom" => Ok(StereoLayout::TopBottom),
            other => Err(format!("Unknown stereo layout: {other}")),
        }
    }

    /// The name of the layout.
    pub fn name(self) -> &'static str {
        match self {
            StereoLayout::Monoscopic => "monoscopic",
            StereoLayout::SideBySide => "side_by_side",
            StereoLayout::TopBottom => "top_bottom",
        }
    }

    /// Whether the layout packs two eyes.
    pub fn is_stereo(self) -> bool {
        !matches!(self, StereoLayout::Monoscopic)
    }
}

/// The vector product of two directions.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The unit direction a pair of yaw and pitch degrees looks at. The yaw runs
/// about the vertical and the pitch above the horizon, so a yaw of zero
/// looks along the positive axis and the pole stands above.
pub fn direction(yaw_deg: f64, pitch_deg: f64) -> [f64; 3] {
    let (sin_yaw, cos_yaw) = yaw_deg.to_radians().sin_cos();
    let (sin_pitch, cos_pitch) = pitch_deg.to_radians().sin_cos();
    [sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch]
}

/// The direction turned about the given unit axis by the given degrees.
pub fn rotate_about(direction: [f64; 3], axis: [f64; 3], degrees: f64) -> [f64; 3] {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let along = axis[0] * direction[0] + axis[1] * direction[1] + axis[2] * direction[2];
    let across = cross(axis, direction);
    [
        direction[0] * cos + across[0] * sin + axis[0] * along * (1.0 - cos),
        direction[1] * cos + across[1] * sin + axis[1] * along * (1.0 - cos),
        direction[2] * cos + across[2] * sin + axis[2] * along * (1.0 - cos),
    ]
}

/// The direction turned about the front axis, the turn a horizon roll is.
pub fn rotate_roll(direction: [f64; 3], degrees: f64) -> [f64; 3] {
    rotate_about(direction, [0.0, 0.0, 1.0], degrees)
}

/// The view a flat picture is rendered from: where it looks and how wide it
/// sees, in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Where the view looks, about the vertical.
    pub yaw: f64,
    /// Where the view looks, above the horizon.
    pub pitch: f64,
    /// How the view is turned about its own axis.
    pub roll: f64,
    /// How wide the view sees, across the picture.
    pub fov: f64,
}

impl View {
    /// The basis of the camera: the forward, the right and the up unit
    /// directions. At the pole the east direction stands in for the right.
    pub fn basis(self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let forward = direction(self.yaw, self.pitch);
        let right_raw = cross([0.0, 1.0, 0.0], forward);
        let norm = (right_raw[0] * right_raw[0]
            + right_raw[1] * right_raw[1]
            + right_raw[2] * right_raw[2])
            .sqrt();
        let right = if norm < 1e-9 {
            let (sin_yaw, cos_yaw) = self.yaw.to_radians().sin_cos();
            [cos_yaw, 0.0, -sin_yaw]
        } else {
            [
                right_raw[0] / norm,
                right_raw[1] / norm,
                right_raw[2] / norm,
            ]
        };
        let up = cross(forward, right);
        // The roll turns the right and the up about the forward axis.
        let (sin_roll, cos_roll) = self.roll.to_radians().sin_cos();
        let turned_right = [
            right[0] * cos_roll + up[0] * sin_roll,
            right[1] * cos_roll + up[1] * sin_roll,
            right[2] * cos_roll + up[2] * sin_roll,
        ];
        let turned_up = [
            up[0] * cos_roll - right[0] * sin_roll,
            up[1] * cos_roll - right[1] * sin_roll,
            up[2] * cos_roll - right[2] * sin_roll,
        ];
        (forward, turned_right, turned_up)
    }

    /// The direction a pixel of a flat picture looks at, through the view.
    pub fn ray(self, px: usize, py: usize, width: usize, height: usize) -> [f64; 3] {
        let (forward, right, up) = self.basis();
        let tan = (self.fov / 2.0).to_radians().tan();
        let aspect = height as f64 / width as f64;
        let across = ((2.0 * (px as f64 + 0.5) / width as f64) - 1.0) * tan;
        let down = (1.0 - (2.0 * (py as f64 + 0.5) / height as f64)) * tan * aspect;
        [
            forward[0] + right[0] * across + up[0] * down,
            forward[1] + right[1] * across + up[1] * down,
            forward[2] + right[2] * across + up[2] * down,
        ]
    }
}

/// The rectangle one eye of a picture occupies inside the packed frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EyeRect {
    /// The column the eye starts at.
    pub x: usize,
    /// The row the eye starts at.
    pub y: usize,
    /// The columns the eye spans.
    pub width: usize,
    /// The rows the eye spans.
    pub height: usize,
}

impl EyeRect {
    /// The rectangle one eye fills. The eye fills its slot whole, or sits at
    /// half the slot's size in the middle of it when the halves are half
    /// size.
    pub fn of(
        frame_width: usize,
        frame_height: usize,
        layout: StereoLayout,
        half: bool,
        right: bool,
    ) -> EyeRect {
        let (slot_x, slot_y, slot_w, slot_h) = match layout {
            StereoLayout::Monoscopic => (0, 0, frame_width, frame_height),
            StereoLayout::SideBySide => {
                let slot_w = frame_width / 2;
                let slot_x = if right { slot_w } else { 0 };
                (slot_x, 0, slot_w, frame_height)
            }
            StereoLayout::TopBottom => {
                let slot_h = frame_height / 2;
                let slot_y = if right { slot_h } else { 0 };
                (0, slot_y, frame_width, slot_h)
            }
        };
        if !half || layout == StereoLayout::Monoscopic {
            return EyeRect {
                x: slot_x,
                y: slot_y,
                width: slot_w,
                height: slot_h,
            };
        }
        let eye_w = (slot_w / 2).max(1);
        let eye_h = (slot_h / 2).max(1);
        EyeRect {
            x: slot_x + (slot_w - eye_w) / 2,
            y: slot_y + (slot_h - eye_h) / 2,
            width: eye_w,
            height: eye_h,
        }
    }
}

/// A view placed at a moment: the keyframe a reframing run carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewKeyframe {
    /// The moment the view sits at, in milliseconds.
    pub millis: f64,
    /// The view the moment holds.
    pub view: View,
    /// The shape of the run that leaves the keyframe.
    pub easing: Easing,
}

/// The tracks the keyframes run on: the three angles take the shorter way
/// round between keyframes, and the field of view runs on its own.
pub fn view_tracks(keys: &[ViewKeyframe]) -> Result<(Track, Track), String> {
    let mut angles = Track::new(Property::Rotation);
    let mut field = Track::new(Property::Opacity);
    let mut ordered: Vec<&ViewKeyframe> = keys.iter().collect();
    ordered.sort_by(|left, right| left.millis.total_cmp(&right.millis));
    for key in ordered {
        let seconds = key.millis / 1000.0;
        let view = key.view;
        angles
            .add_key(Keyframe::new(
                seconds,
                MotionValue::vector(&[view.yaw, view.pitch, view.roll]),
                key.easing,
            ))
            .map_err(|error| error.to_string())?;
        field
            .add_key(Keyframe::new(
                seconds,
                MotionValue::scalar(view.fov),
                key.easing,
            ))
            .map_err(|error| error.to_string())?;
    }
    Ok((angles, field))
}

/// The view the tracks hold at the given moment.
pub fn view_at(angles: &Track, field: &Track, seconds: f64) -> Option<View> {
    let held = angles.value_at(seconds)?;
    let components = held.components();
    let fov = field.value_at(seconds)?.component(0)?;
    Some(View {
        yaw: *components.first()?,
        pitch: *components.get(1)?,
        roll: *components.get(2)?,
        fov,
    })
}

/// The easing a name names, with the curve a bezier easing carries.
pub fn parse_easing(name: &str, key: &Value) -> Result<Easing, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "" | "smooth" => Ok(Easing::Bezier(BezierCurve::ease_in_out())),
        "hold" => Ok(Easing::Hold),
        "linear" => Ok(Easing::Linear),
        "bezier" => {
            let curve = BezierCurve {
                x1: crate::spherical_video::number(key, "bezier_x1", 1.0 / 3.0)?,
                y1: crate::spherical_video::number(key, "bezier_y1", 1.0 / 3.0)?,
                x2: crate::spherical_video::number(key, "bezier_x2", 2.0 / 3.0)?,
                y2: crate::spherical_video::number(key, "bezier_y2", 2.0 / 3.0)?,
            };
            if !curve.x1.is_finite()
                || !curve.y1.is_finite()
                || !curve.x2.is_finite()
                || !curve.y2.is_finite()
            {
                return Err(
                    "The bezier curve of a view keyframe holds a number that is not finite".into(),
                );
            }
            Ok(Easing::Bezier(curve))
        }
        other => Err(format!("Unknown easing: {other}")),
    }
}
