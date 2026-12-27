//! Lens correction, perspective geometry and keyframed animation of the
//! correction, over still pictures and video.
//!
//! One correction carries four parts. A lens geometry bends the picture with
//! the published radial and tangential model and scales it per channel for
//! transverse chromatic aberration. A perspective geometry pulls the four
//! corners of the picture with a projective transform and shears it with a
//! keystone. A mesh displaces the picture on a control grid. A vignetting
//! compensation restores the light the lens loses toward the edge of the
//! picture. A keyframe track animates the lens and the perspective across a
//! timeline, so a movie can carry a correction that changes while it plays.
//!
//! Every part is a runtime setting, and every part is measured from the
//! picture it is applied to rather than asserted.

use serde_json::{json, Value};
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use crate::color_scopes::{
    frame_resident_bytes, media, path_of, publish_result, read_source, refuse_existing_destination,
    refuse_unknown_keys, report_output_path_of, required_path, required_write_path,
    require_named_extensions, reserve_budget, validate_video_selection, BudgetLease, Frame,
    MovieWriter, R, Staged, MOVIE_WRITER,
};

/// The actions the operation answers.
pub const ACTIONS: [&str; 3] = ["analyze", "correct", "preset"];

/// Every field the operation reads, whether it arrives in the request, in a
/// saved setting, or seeded from a `lens.` preference.
pub const FIELDS: [&str; 32] = [
    "action",
    "source",
    "output",
    "report",
    "preset",
    "mode",
    "workers",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
    "alpha",
    "radial_k1",
    "radial_k2",
    "radial_k3",
    "tangential_p1",
    "tangential_p2",
    "principal_x",
    "principal_y",
    "zoom",
    "chromatic_red",
    "chromatic_green",
    "chromatic_blue",
    "vignette",
    "vignette_falloff",
    "corner_pins",
    "keystone_x",
    "keystone_y",
    "mesh_columns",
    "mesh_rows",
    "mesh_points",
    "keyframes",
    "easing",
];

/// Every field the `correct` action reads: the whole surface, since a
/// correction writes a corrected picture or movie.
const CORRECT_FIELDS: [&str; 32] = [
    "action",
    "source",
    "output",
    "report",
    "preset",
    "mode",
    "workers",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
    "alpha",
    "radial_k1",
    "radial_k2",
    "radial_k3",
    "tangential_p1",
    "tangential_p2",
    "principal_x",
    "principal_y",
    "zoom",
    "chromatic_red",
    "chromatic_green",
    "chromatic_blue",
    "vignette",
    "vignette_falloff",
    "corner_pins",
    "keystone_x",
    "keystone_y",
    "mesh_columns",
    "mesh_rows",
    "mesh_points",
    "keyframes",
    "easing",
];

/// The fields the `analyze` action reads: the correction surface it measures,
/// without the destination the `correct` action writes to.
const ANALYZE_FIELDS: [&str; 31] = [
    "action",
    "source",
    "report",
    "preset",
    "mode",
    "workers",
    "frame",
    "timestamp_ms",
    "timestamp_seconds",
    "alpha",
    "radial_k1",
    "radial_k2",
    "radial_k3",
    "tangential_p1",
    "tangential_p2",
    "principal_x",
    "principal_y",
    "zoom",
    "chromatic_red",
    "chromatic_green",
    "chromatic_blue",
    "vignette",
    "vignette_falloff",
    "corner_pins",
    "keystone_x",
    "keystone_y",
    "mesh_columns",
    "mesh_rows",
    "mesh_points",
    "keyframes",
    "easing",
];

/// The fields the `preset` action reads: the correction document it writes
/// plus the keyframe track, without a source picture, an alpha mode, or a
/// video selection.
const PRESET_FIELDS: [&str; 27] = [
    "action",
    "output",
    "report",
    "preset",
    "mode",
    "workers",
    "radial_k1",
    "radial_k2",
    "radial_k3",
    "tangential_p1",
    "tangential_p2",
    "principal_x",
    "principal_y",
    "zoom",
    "chromatic_red",
    "chromatic_green",
    "chromatic_blue",
    "vignette",
    "vignette_falloff",
    "corner_pins",
    "keystone_x",
    "keystone_y",
    "mesh_columns",
    "mesh_rows",
    "mesh_points",
    "keyframes",
    "easing",
];

/// The number of passes the inverse of the lens model takes to recover the
/// ideal position of a point. Twenty-four passes carry a coefficient set that
/// is far past the point where the picture itself changes.
const UNDISTORT_PASSES: usize = 24;

/// The lattice one axis of the geometry measurement carries.
const MEASURE_LATTICE: usize = 64;

/// The smallest denominator the vignetting compensation divides by. It holds
/// the gain finite when the vignetting reaches full strength at the corner of
/// the picture, and it is a numerical floor rather than a budget.
const VIGNETTE_DENOMINATOR_FLOOR: f64 = 1.0e-3;

/// The names a keyframe segment easing carries.
const EASINGS: [&str; 4] = ["linear", "ease_in", "ease_out", "ease_in_out"];

/// The number of scalar values a keyframe can animate.
const ANIMATED: usize = 15;

/// The scalar fields a keyframe can animate, in slot order.
const ANIMATED_FIELDS: [&str; ANIMATED] = [
    "radial_k1",
    "radial_k2",
    "radial_k3",
    "tangential_p1",
    "tangential_p2",
    "principal_x",
    "principal_y",
    "zoom",
    "chromatic_red",
    "chromatic_green",
    "chromatic_blue",
    "vignette",
    "vignette_falloff",
    "keystone_x",
    "keystone_y",
];

// ---------------------------------------------------------------------------
// The correction
// ---------------------------------------------------------------------------

/// Whether the lens model is inverted to remove the distortion of a lens, or
/// applied to put distortion into a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistortionMode {
    Correct,
    Distort,
}

/// The lens geometry: how a lens bends a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensGeometry {
    /// The radial coefficients of the published model, in order.
    pub radial: [f64; 3],
    /// The tangential decentering coefficients, in order.
    pub tangential: [f64; 2],
    /// The offset of the principal point from the centre of the picture.
    pub principal: [f64; 2],
    /// The zoom carried after the distortion is removed.
    pub zoom: f64,
    /// The per-channel radial scale that carries transverse chromatic
    /// aberration, red, green and blue in order.
    pub chromatic: [f64; 3],
}

/// A mesh of control points that displaces a picture.
#[derive(Clone)]
pub struct MeshWarp {
    /// The number of control columns.
    pub columns: usize,
    /// The number of control rows.
    pub rows: usize,
    /// The displacement of every control point, row by row.
    pub offsets: Arc<Vec<[f64; 2]>>,
    /// Resident memory lease held while the mesh buffer is allocated.
    _lease: Option<Arc<BudgetLease>>,
}

impl PartialEq for MeshWarp {
    fn eq(&self, other: &Self) -> bool {
        self.columns == other.columns
            && self.rows == other.rows
            && self.offsets == other.offsets
    }
}

impl fmt::Debug for MeshWarp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeshWarp")
            .field("columns", &self.columns)
            .field("rows", &self.rows)
            .field("offsets", &self.offsets)
            .finish()
    }
}

fn mesh_bytes(columns: usize, rows: usize) -> R<(usize, u64)> {
    let count = columns
        .checked_mul(rows)
        .ok_or_else(|| format!("Mesh dimensions {columns} by {rows} overflow host geometry"))?;
    let bytes = u64::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(std::mem::size_of::<[f64; 2]>() as u64))
        .ok_or_else(|| format!("Mesh dimensions {columns} by {rows} overflow memory accounting"))?;
    Ok((count, bytes))
}

fn allocate_mesh_offsets(columns: usize, rows: usize) -> R<(Vec<[f64; 2]>, Option<Arc<BudgetLease>>)> {
    let (count, bytes) = mesh_bytes(columns, rows)?;
    if count == 0 {
        return Ok((Vec::new(), None));
    }
    let lease = reserve_budget(bytes)?;
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(count).map_err(|error| {
        format!("Could not allocate {count} mesh control points ({bytes} bytes): {error}")
    })?;
    offsets.resize(count, [0.0, 0.0]);
    Ok((offsets, Some(Arc::new(lease))))
}

impl MeshWarp {
    /// A mesh with no control points, which displaces nothing.
    pub fn plain() -> Self {
        Self {
            columns: 0,
            rows: 0,
            offsets: Arc::new(Vec::new()),
            _lease: None,
        }
    }

    /// Serializes the displaced control points as `[column, row, offset_x, offset_y]`.
    pub fn to_points_json(&self) -> Vec<Value> {
        let mut points = Vec::new();
        if self.columns == 0 || self.rows == 0 {
            return points;
        }
        for row in 0..self.rows {
            for column in 0..self.columns {
                let offset = self.offsets[row * self.columns + column];
                if offset[0] != 0.0 || offset[1] != 0.0 {
                    points.push(json!([column, row, offset[0], offset[1]]));
                }
            }
        }
        points
    }

    /// Whether the mesh carries any displacement at all.
    pub fn is_plain(&self) -> bool {
        self.offsets
            .iter()
            .all(|offset| offset[0] == 0.0 && offset[1] == 0.0)
    }

    /// The displacement of the mesh at a position of the picture, held on the
    /// bilinear surface the control points describe.
    pub fn displacement(&self, u: f64, v: f64) -> [f64; 2] {
        if self.columns < 2 || self.rows < 2 {
            return [0.0, 0.0];
        }
        let columns = self.columns as f64 - 1.0;
        let rows = self.rows as f64 - 1.0;
        let gx = (u.clamp(0.0, 1.0) * columns).min(columns);
        let gy = (v.clamp(0.0, 1.0) * rows).min(rows);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(self.columns - 1);
        let y1 = (y0 + 1).min(self.rows - 1);
        let fx = gx - x0 as f64;
        let fy = gy - y0 as f64;
        let at = |row: usize, column: usize| self.offsets[row * self.columns + column];
        let blend = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| [
            a[0] * (1.0 - fx) * (1.0 - fy) + b[0] * fx * (1.0 - fy) + c[0] * (1.0 - fx) * fy
                + d[0] * fx * fy,
            a[1] * (1.0 - fx) * (1.0 - fy) + b[1] * fx * (1.0 - fy) + c[1] * (1.0 - fx) * fy
                + d[1] * fx * fy,
        ];
        blend(at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1))
    }
}

/// The perspective geometry: where the corners of the picture are pulled to.
#[derive(Clone, Debug, PartialEq)]
pub struct PerspectiveGeometry {
    /// The four corners of the picture, top left, top right, bottom right and
    /// bottom left, as positions inside the picture.
    pub pins: [[f64; 2]; 4],
    /// The horizontal and vertical keystone shear.
    pub keystone: [f64; 2],
    /// The mesh that displaces the picture.
    pub mesh: MeshWarp,
}

/// One complete correction of one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    /// Whether the lens model is inverted or applied.
    pub mode: DistortionMode,
    /// The lens geometry.
    pub lens: LensGeometry,
    /// The perspective geometry.
    pub perspective: PerspectiveGeometry,
    /// The vignetting strength and the falloff it follows.
    pub vignette: [f64; 2],
}

impl Default for Correction {
    fn default() -> Self {
        Self {
            mode: DistortionMode::Correct,
            lens: LensGeometry {
                radial: [0.0; 3],
                tangential: [0.0; 2],
                principal: [0.0; 2],
                zoom: 1.0,
                chromatic: [1.0; 3],
            },
            perspective: PerspectiveGeometry {
                pins: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                keystone: [0.0; 2],
                mesh: MeshWarp::plain(),
            },
            vignette: [0.0, 2.0],
        }
    }
}

impl Correction {
    /// The correction as JSON, which is also the shape a preset file holds.
    pub fn to_json(&self) -> Value {
        json!({
            "mode": if self.mode == DistortionMode::Correct { "correct" } else { "distort" },
            "radial_k1": self.lens.radial[0],
            "radial_k2": self.lens.radial[1],
            "radial_k3": self.lens.radial[2],
            "tangential_p1": self.lens.tangential[0],
            "tangential_p2": self.lens.tangential[1],
            "principal_x": self.lens.principal[0],
            "principal_y": self.lens.principal[1],
            "zoom": self.lens.zoom,
            "chromatic_red": self.lens.chromatic[0],
            "chromatic_green": self.lens.chromatic[1],
            "chromatic_blue": self.lens.chromatic[2],
            "corner_pins": self.perspective.pins,
            "keystone_x": self.perspective.keystone[0],
            "keystone_y": self.perspective.keystone[1],
            "mesh_columns": self.perspective.mesh.columns,
            "mesh_rows": self.perspective.mesh.rows,
            "mesh_points": self.perspective.mesh.to_points_json(),
            "vignette": self.vignette[0],
            "vignette_falloff": self.vignette[1],
        })
    }
}

// ---------------------------------------------------------------------------
// The lens model
// ---------------------------------------------------------------------------

/// The distorted position of an ideal point under the published radial and
/// tangential model.
pub fn distort_point(x: f64, y: f64, lens: &LensGeometry) -> (f64, f64) {
    let r2 = x * x + y * y;
    let radial =
        1.0 + lens.radial[0] * r2 + lens.radial[1] * r2 * r2 + lens.radial[2] * r2 * r2 * r2;
    let tx = 2.0 * lens.tangential[0] * x * y + lens.tangential[1] * (r2 + 2.0 * x * x);
    let ty = lens.tangential[0] * (r2 + 2.0 * y * y) + 2.0 * lens.tangential[1] * x * y;
    (x * radial + tx, y * radial + ty)
}

/// The ideal position of a distorted point, recovered by a bounded fixed
/// point iteration over the same model. The iteration is deterministic: it
/// starts from the distorted position and stops when a pass moves a point by
/// less than a hundredth of a sample.
pub fn undistort_point(x: f64, y: f64, lens: &LensGeometry) -> (f64, f64) {
    let mut px = x;
    let mut py = y;
    for _ in 0..UNDISTORT_PASSES {
        let r2 = px * px + py * py;
        let radial =
            1.0 + lens.radial[0] * r2 + lens.radial[1] * r2 * r2 + lens.radial[2] * r2 * r2 * r2;
        if !radial.is_finite() || radial.abs() < 1.0e-12 {
            break;
        }
        let tx = 2.0 * lens.tangential[0] * px * py + lens.tangential[1] * (r2 + 2.0 * px * px);
        let ty = lens.tangential[0] * (r2 + 2.0 * py * py) + 2.0 * lens.tangential[1] * px * py;
        let next_x = (x - tx) / radial;
        let next_y = (y - ty) / radial;
        let moved = (next_x - px).abs() + (next_y - py).abs();
        px = next_x;
        py = next_y;
        if moved < 1.0e-12 || !px.is_finite() || !py.is_finite() {
            break;
        }
    }
    (px, py)
}

/// Solves the eight by eight system that carries the four source corners onto
/// the four corners of the unit square, and returns the projective matrix.
fn corner_homography(pins: &[[f64; 2]; 4]) -> R<[[f64; 3]; 3]> {
    let mut system = vec![0.0f64; 64];
    let mut rhs = vec![0.0f64; 8];
    for (row, pin) in pins.iter().enumerate() {
        let [s, t] = *pin;
        let target = match row {
            0 => (0.0f64, 0.0f64),
            1 => (1.0, 0.0),
            2 => (1.0, 1.0),
            _ => (0.0, 1.0),
        };
        let base = row * 2;
        system[base * 8 + 0] = s;
        system[base * 8 + 1] = t;
        system[base * 8 + 2] = 1.0;
        system[base * 8 + 6] = -s * target.0;
        system[base * 8 + 7] = -t * target.0;
        rhs[base] = target.0;
        system[(base + 1) * 8 + 3] = s;
        system[(base + 1) * 8 + 4] = t;
        system[(base + 1) * 8 + 5] = 1.0;
        system[(base + 1) * 8 + 6] = -s * target.1;
        system[(base + 1) * 8 + 7] = -t * target.1;
        rhs[base + 1] = target.1;
    }
    // Gaussian elimination with the largest pivot in the column.
    for column in 0..8 {
        let mut pivot = column;
        for row in column + 1..8 {
            if system[row * 8 + column].abs() > system[pivot * 8 + column].abs() {
                pivot = row;
            }
        }
        if system[pivot * 8 + column].abs() < 1.0e-12 {
            return Err("The corner pins carry a degenerate quadrilateral".into());
        }
        if pivot != column {
            for index in 0..8 {
                system.swap(column * 8 + index, pivot * 8 + index);
            }
            rhs.swap(column, pivot);
        }
        let scale = system[column * 8 + column];
        for index in column..8 {
            system[column * 8 + index] /= scale;
        }
        rhs[column] /= scale;
        for row in (0..8).filter(|r| *r != column) {
            let factor = system[row * 8 + column];
            if factor == 0.0 {
                continue;
            }
            for index in column..8 {
                system[row * 8 + index] -= factor * system[column * 8 + index];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut matrix = [[0.0f64; 3]; 3];
    for (index, value) in rhs.iter().enumerate() {
        matrix[index / 3][index % 3] = *value;
    }
    matrix[2][2] = 1.0;
    Ok(matrix)
}

/// The inverse of a three by three matrix, by its cofactors.
fn invert(matrix: &[[f64; 3]; 3]) -> R<[[f64; 3]; 3]> {
    let [a, b, c] = matrix[0];
    let [d, e, f] = matrix[1];
    let [g, h, i] = matrix[2];
    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if determinant.abs() < 1.0e-12 {
        return Err("The corner pins carry a degenerate quadrilateral".into());
    }
    Ok([
        [
            (e * i - f * h) / determinant,
            (c * h - b * i) / determinant,
            (b * f - c * e) / determinant,
        ],
        [
            (f * g - d * i) / determinant,
            (a * i - c * g) / determinant,
            (c * d - a * f) / determinant,
        ],
        [
            (d * h - e * g) / determinant,
            (b * g - a * h) / determinant,
            (a * e - b * d) / determinant,
        ],
    ])
}

/// Whether the four pins sit on the four corners of the picture, which needs
/// no projective transform.
fn pins_are_corners(pins: &[[f64; 2]; 4]) -> bool {
    let corners = [[0.0f64, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    pins.iter()
        .zip(corners)
        .all(|(pin, corner)| (pin[0] - corner[0]).abs() < 1.0e-12 && (pin[1] - corner[1]).abs() < 1.0e-12)
}

// ---------------------------------------------------------------------------
// The mapper
// ---------------------------------------------------------------------------

/// Carries every position of an output picture back to the position it takes
/// from the source, through the keystone, the mesh, the corner pins, the lens
/// model and the per-channel scale.
pub struct Mapper {
    width: usize,
    height: usize,
    aspect: f64,
    homography: Option<[[f64; 3]; 3]>,
    mesh: MeshWarp,
    lens: LensGeometry,
    keystone: [f64; 2],
    vignette: [f64; 2],
    mode: DistortionMode,
    /// The corner of the picture in the same normalised units the lens model
    /// uses, which normalises the radius the vignetting follows.
    corner_radius: f64,
}

impl Mapper {
    /// A mapper for a picture of the given geometry under a correction.
    pub fn new(width: usize, height: usize, correction: &Correction) -> R<Self> {
        if width == 0 || height == 0 {
            return Err("A picture needs at least one row and one column".into());
        }
        let homography = if pins_are_corners(&correction.perspective.pins) {
            None
        } else {
            Some(invert(&corner_homography(&correction.perspective.pins)?)?)
        };
        let aspect = width as f64 / height as f64;
        Ok(Self {
            width,
            height,
            aspect,
            homography,
            mesh: correction.perspective.mesh.clone(),
            lens: correction.lens,
            keystone: correction.perspective.keystone,
            vignette: correction.vignette,
            mode: correction.mode,
            corner_radius: (aspect * aspect + 1.0).sqrt(),
        })
    }

    /// Whether the correction moves no sample of the picture at all: no
    /// keystone, no mesh warp, no corner-pin homography, and a lens that
    /// neither distorts, scales nor shifts.
    fn carries_no_displacement(&self) -> bool {
        self.keystone == [0.0; 2]
            && self.mesh.is_plain()
            && self.homography.is_none()
            && self.lens.radial == [0.0; 3]
            && self.lens.tangential == [0.0; 2]
            && self.lens.principal == [0.0; 2]
            && (self.lens.zoom.abs() < 1.0e-12 || self.lens.zoom == 1.0)
    }

    /// The position of an output sample inside the source picture, in
    /// continuous pixel coordinates, for one channel scale.
    fn source_position(&self, x: f64, y: f64, chromatic: f64) -> (f64, f64) {
        // The round trip through normalised picture coordinates does not
        // always land back on the exact sample it started from, so a
        // correction that displaces nothing answers with its own position.
        if self.carries_no_displacement() && chromatic == 1.0 {
            return (x, y);
        }
        let u0 = (x + 0.5) / self.width as f64;
        let v0 = (y + 0.5) / self.height as f64;
        let mut u = u0;
        let mut v = v0;
        if self.keystone[0] != 0.0 {
            u = (u - 0.5) * (1.0 + self.keystone[0] * (2.0 * v - 1.0)) + 0.5;
        }
        if self.keystone[1] != 0.0 {
            v = (v - 0.5) * (1.0 + self.keystone[1] * (2.0 * u - 1.0)) + 0.5;
        }
        if !self.mesh.is_plain() {
            let offset = self.mesh.displacement(u, v);
            u += offset[0];
            v += offset[1];
        }
        if let Some(homography) = &self.homography {
            let w = homography[2][0] * u + homography[2][1] * v + homography[2][2];
            if w.abs() > 1.0e-12 {
                let nu = (homography[0][0] * u + homography[0][1] * v + homography[0][2]) / w;
                let nv = (homography[1][0] * u + homography[1][1] * v + homography[1][2]) / w;
                u = nu;
                v = nv;
            }
        }
        let nx = (u - 0.5) * 2.0 * self.aspect;
        let ny = (v - 0.5) * 2.0;
        let (dx, dy) = match self.mode {
            DistortionMode::Distort => distort_point(nx, ny, &self.lens),
            DistortionMode::Correct => undistort_point(nx, ny, &self.lens),
        };
        let zoom = if self.lens.zoom.abs() < 1.0e-12 {
            1.0
        } else {
            self.lens.zoom
        };
        let mut nx = dx / zoom + self.lens.principal[0];
        let mut ny = dy / zoom + self.lens.principal[1];
        nx *= chromatic;
        ny *= chromatic;
        let su = nx / (2.0 * self.aspect) + 0.5;
        let sv = ny / 2.0 + 0.5;
        (su * self.width as f64 - 0.5, sv * self.height as f64 - 0.5)
    }

    /// The gain the vignetting compensation carries at an output sample.
    fn vignette_gain(&self, x: usize, y: usize) -> f64 {
        if self.vignette[0] <= 0.0 {
            return 1.0;
        }
        let u = (x as f64 + 0.5) / self.width as f64;
        let v = (y as f64 + 0.5) / self.height as f64;
        let nx = (u - 0.5) * 2.0 * self.aspect;
        let ny = (v - 0.5) * 2.0;
        let radius = ((nx * nx + ny * ny).sqrt() / self.corner_radius).clamp(0.0, 1.0);
        let falloff = if self.vignette[1] < 1.0 { 1.0 } else { self.vignette[1] };
        let loss = self.vignette[0] * radius.powf(falloff);
        1.0 / (1.0 - loss).max(VIGNETTE_DENOMINATOR_FLOOR)
    }
}

/// One bilinear sample of a plane of a picture, held at the edge of the
/// picture when the position falls outside it.
fn sample_plane(plane: &[u16], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let last_x = (width - 1) as f64;
    let last_y = (height - 1) as f64;
    let cx = x.clamp(0.0, last_x);
    let cy = y.clamp(0.0, last_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = cx - x0 as f64;
    let fy = cy - y0 as f64;
    let a = plane[y0 * width + x0] as f64;
    let b = plane[y0 * width + x1] as f64;
    let c = plane[y1 * width + x0] as f64;
    let d = plane[y1 * width + x1] as f64;
    a * (1.0 - fx) * (1.0 - fy) + b * fx * (1.0 - fy) + c * (1.0 - fx) * fy + d * fx * fy
}

/// The number of workers a job of the given geometry uses.
fn worker_count(workers: usize) -> usize {
    if workers > 0 {
        workers
    } else {
        crate::memory_budget::host_cpu_cores().max(1)
    }
}

/// Cuts the rows of a picture into bands, at most one per worker.
fn row_bands(height: usize, workers: usize) -> R<Vec<(usize, usize)>> {
    if height == 0 {
        return Ok(Vec::new());
    }
    let count = worker_count(workers).min(height);
    let band = height.div_ceil(count);
    let mut bands = Vec::new();
    bands
        .try_reserve_exact(count)
        .map_err(|error| format!("Could not allocate {count} worker row bands: {error}"))?;
    let mut start = 0usize;
    while start < height {
        let end = start.saturating_add(band).min(height);
        bands.push((start, end));
        start = end;
    }
    Ok(bands)
}

/// Runs independent work bands across OS worker threads, returning a scoped
/// error if spawning any worker fails instead of panicking.
fn run_parallel_bands<T, F>(bands: &[(usize, usize)], work: F) -> R<Vec<T>>
where
    T: Send + 'static,
    F: Fn(usize, usize) -> R<T> + Sync,
{
    run_parallel_bands_with_spawn(bands, work, |scope, name, task| {
        std::thread::Builder::new()
            .name(name)
            .spawn_scoped(scope, task)
    })
}

fn run_parallel_bands_with_spawn<T, F, S>(
    bands: &[(usize, usize)],
    work: F,
    mut spawn: S,
) -> R<Vec<T>>
where
    T: Send + 'static,
    F: Fn(usize, usize) -> R<T> + Sync,
    S: for<'scope, 'env> FnMut(
        &'scope std::thread::Scope<'scope, 'env>,
        String,
        Box<dyn FnOnce() -> R<T> + Send + 'scope>,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, R<T>>>,
{
    if bands.is_empty() {
        return Ok(Vec::new());
    }
    if bands.len() == 1 {
        let (start, end) = bands[0];
        return Ok(vec![work(start, end)?]);
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(bands.len())
            .map_err(|error| format!("Could not allocate worker handles: {error}"))?;
        for (index, &(start, end)) in bands.iter().enumerate() {
            let work_ref = &work;
            let name = format!("lens-worker-{index}");
            let handle = spawn(scope, name, Box::new(move || work_ref(start, end)))
                .map_err(|error| {
                    format!(
                        "Could not spawn lens correction worker thread {} of {}: {error}",
                        index + 1,
                        bands.len()
                    )
                })?;
            handles.push(handle);
        }
        let mut results = Vec::new();
        results
            .try_reserve_exact(handles.len())
            .map_err(|error| format!("Could not allocate worker results: {error}"))?;
        for handle in handles {
            let band_result = handle
                .join()
                .map_err(|_| "A lens correction worker thread failed".to_owned())??;
            results.push(band_result);
        }
        Ok(results)
    })
}

/// Carries one picture through a correction.
///
/// Every row band is worked on by its own worker and the bands cover every
/// row once, so the result never depends on which worker was free.
pub fn apply(frame: &Frame, mapper: &Mapper, workers: usize) -> R<Frame> {
    let width = frame.width;
    let height = frame.height;
    let samples = width
        .checked_mul(height)
        .ok_or_else(|| format!("Picture dimensions {width} by {height} overflow host geometry"))?;
    if frame.red.len() != samples || frame.green.len() != samples || frame.blue.len() != samples {
        return Err("The picture planes do not match the picture geometry".into());
    }
    if let Some(alpha) = frame.alpha.as_ref() {
        if alpha.len() != samples {
            return Err("The alpha plane does not match the picture geometry".into());
        }
    }
    let _lease = reserve_budget(frame_resident_bytes(frame).saturating_mul(4))?;
    let bands = row_bands(height, workers)?;
    let has_alpha = frame.alpha.is_some();
    let band_outputs = run_parallel_bands(&bands, |start, end| {
        let band_samples = (end - start)
            .checked_mul(width)
            .ok_or_else(|| "Worker band sample count overflow".to_owned())?;
        let mut red = Vec::new();
        red.try_reserve_exact(band_samples)
            .map_err(|e| format!("Could not allocate red band buffer: {e}"))?;
        let mut green = Vec::new();
        green
            .try_reserve_exact(band_samples)
            .map_err(|e| format!("Could not allocate green band buffer: {e}"))?;
        let mut blue = Vec::new();
        blue.try_reserve_exact(band_samples)
            .map_err(|e| format!("Could not allocate blue band buffer: {e}"))?;
        let mut alpha = if has_alpha {
            let mut buf = Vec::new();
            buf.try_reserve_exact(band_samples)
                .map_err(|e| format!("Could not allocate alpha band buffer: {e}"))?;
            Some(buf)
        } else {
            None
        };
        let needs_unit_pos = has_alpha
            || mapper.lens.chromatic[0] == 1.0
            || mapper.lens.chromatic[1] == 1.0
            || mapper.lens.chromatic[2] == 1.0;
        for y in start..end {
            for x in 0..width {
                let gain = mapper.vignette_gain(x, y);
                let unit_pos = if needs_unit_pos {
                    Some(mapper.source_position(x as f64, y as f64, 1.0))
                } else {
                    None
                };
                let mut out = [0.0f64; 3];
                for channel in 0..3 {
                    let chromatic = mapper.lens.chromatic[channel];
                    let (sx, sy) = if chromatic == 1.0 {
                        unit_pos.unwrap()
                    } else {
                        mapper.source_position(x as f64, y as f64, chromatic)
                    };
                    let plane = match channel {
                        0 => &frame.red,
                        1 => &frame.green,
                        _ => &frame.blue,
                    };
                    out[channel] = sample_plane(plane, width, height, sx, sy) * gain;
                }
                red.push(round_sample(out[0]));
                green.push(round_sample(out[1]));
                blue.push(round_sample(out[2]));
                if let (Some(src_alpha), Some(dst_alpha)) =
                    (frame.alpha.as_deref(), alpha.as_mut())
                {
                    let (ax, ay) = unit_pos.unwrap();
                    dst_alpha.push(round_sample(sample_plane(src_alpha, width, height, ax, ay)));
                }
            }
        }
        Ok((red, green, blue, alpha))
    })?;
    let mut red = Vec::new();
    red.try_reserve_exact(samples)
        .map_err(|e| format!("Could not allocate corrected red plane: {e}"))?;
    let mut green = Vec::new();
    green
        .try_reserve_exact(samples)
        .map_err(|e| format!("Could not allocate corrected green plane: {e}"))?;
    let mut blue = Vec::new();
    blue.try_reserve_exact(samples)
        .map_err(|e| format!("Could not allocate corrected blue plane: {e}"))?;
    let mut alpha = if has_alpha {
        let mut buf = Vec::new();
        buf.try_reserve_exact(samples)
            .map_err(|e| format!("Could not allocate corrected alpha plane: {e}"))?;
        Some(buf)
    } else {
        None
    };
    for (band_red, band_green, band_blue, band_alpha) in band_outputs {
        red.extend(band_red);
        green.extend(band_green);
        blue.extend(band_blue);
        if let (Some(dst_alpha), Some(src_band)) = (alpha.as_mut(), band_alpha) {
            dst_alpha.extend(src_band);
        }
    }
    let out = Frame {
        width,
        height,
        red,
        green,
        blue,
        depth: frame.depth,
        alpha,
        primaries: frame.primaries,
        transfer: frame.transfer,
        matrix: frame.matrix,
    };
    if out.red.len() != samples
        || out.green.len() != samples
        || out.blue.len() != samples
        || out.alpha.as_ref().is_some_and(|a| a.len() != samples)
    {
        return Err("The corrected picture did not carry every sample".into());
    }
    Ok(out)
}

/// Carries a sample onto the grid of the picture it came from.
fn round_sample(value: f64) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    value.clamp(0.0, crate::color_scopes::PEAK as f64).round() as u16
}

// ---------------------------------------------------------------------------
// Keyframes
// ---------------------------------------------------------------------------

/// One keyframe of the animated correction.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// The frame the keyframe sits on.
    pub frame: u64,
    /// The easing of the segment that leaves this keyframe.
    pub easing: String,
    /// Explicitly specified scalar values, in `ANIMATED_FIELDS` order.
    /// `None` means the keyframe omitted the field; `Some(0.0)` means it
    /// explicitly set the field to zero.
    pub values: [Option<f64>; ANIMATED],
    /// Explicitly specified corner pins, if this keyframe animates them.
    pub corner_pins: Option<[[f64; 2]; 4]>,
}

/// A track of keyframes that animates the lens and the perspective over a
/// timeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeyframeTrack {
    /// The keyframes, in frame order.
    pub keyframes: Vec<Keyframe>,
    /// The easing carried by a segment whose keyframe names none.
    pub easing: String,
}

impl KeyframeTrack {
    /// Whether the track carries any keyframe.
    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty()
    }

    /// The animated values the track carries at a frame. Each field is
    /// interpolated independently across the keyframes that explicitly name it.
    /// A frame before the first keyframe that names a field takes that first
    /// keyframe's value and a frame after the last takes the last; a field no
    /// keyframe names returns `None` so the base correction keeps its value.
    pub fn values_at(&self, frame: u64) -> ([Option<f64>; ANIMATED], Option<[[f64; 2]; 4]>) {
        let mut values = [None; ANIMATED];
        for (slot, out) in values.iter_mut().enumerate() {
            let prev = self
                .keyframes
                .iter()
                .rev()
                .find(|kf| kf.frame <= frame && kf.values[slot].is_some());
            let next = self
                .keyframes
                .iter()
                .find(|kf| kf.frame > frame && kf.values[slot].is_some());
            *out = match (prev, next) {
                (None, None) => None,
                (Some(p), None) => p.values[slot],
                (None, Some(n)) => n.values[slot],
                (Some(p), Some(n)) => {
                    let from = p.values[slot].unwrap();
                    let to = n.values[slot].unwrap();
                    let span = (n.frame - p.frame) as f64;
                    let weight = if span <= 0.0 {
                        1.0
                    } else {
                        easing_weight(&p.easing, ((frame - p.frame) as f64) / span)
                    };
                    Some(from + (to - from) * weight)
                }
            };
        }
        let prev_pins = self
            .keyframes
            .iter()
            .rev()
            .find(|kf| kf.frame <= frame && kf.corner_pins.is_some());
        let next_pins = self
            .keyframes
            .iter()
            .find(|kf| kf.frame > frame && kf.corner_pins.is_some());
        let corner_pins = match (prev_pins, next_pins) {
            (None, None) => None,
            (Some(p), None) => p.corner_pins,
            (None, Some(n)) => n.corner_pins,
            (Some(p), Some(n)) => {
                let from = p.corner_pins.unwrap();
                let to = n.corner_pins.unwrap();
                let span = (n.frame - p.frame) as f64;
                let weight = if span <= 0.0 {
                    1.0
                } else {
                    easing_weight(&p.easing, ((frame - p.frame) as f64) / span)
                };
                let mut blended = [[0.0f64; 2]; 4];
                for corner in 0..4 {
                    for axis in 0..2 {
                        blended[corner][axis] =
                            from[corner][axis] + (to[corner][axis] - from[corner][axis]) * weight;
                    }
                }
                Some(blended)
            }
        };
        (values, corner_pins)
    }
}

/// The easing of a segment, carried onto the fraction of the segment that has
/// passed.
fn easing_weight(name: &str, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match name {
        "ease_in" => t * t,
        "ease_out" => 1.0 - (1.0 - t) * (1.0 - t),
        "ease_in_out" => {
            if t < 0.5 {
                2.0 * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(2) / 2.0
            }
        }
        _ => t,
    }
}

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

/// What the geometry measurement finds about a correction.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryMeasurement {
    /// The largest distance, in pixels, between an ideal lattice position and
    /// the position the correction carries it to.
    pub maximum_pixels: f64,
    /// The mean distance over the lattice.
    pub mean_pixels: f64,
    /// The displacement of the four corners, in pixels.
    pub corners: [[f64; 2]; 4],
    /// The coefficient a least squares fit of the deviation to the square of
    /// the radius carries, which names the barrel or pincushion the
    /// correction puts into the picture.
    pub radial_fit: f64,
}

/// Measures the geometry a correction carries over a picture of the given
/// size, on a lattice that covers the whole picture, distributed across
/// parallel worker threads.
pub fn measure_geometry_with_workers(mapper: &Mapper, workers: usize) -> R<GeometryMeasurement> {
    let steps = MEASURE_LATTICE;
    let mut corners = [[0.0f64; 2]; 4];
    let corner_at = [[0, 0], [steps - 1, 0], [steps - 1, steps - 1], [0, steps - 1]];
    for (corner, [cx, cy]) in corners.iter_mut().zip(corner_at) {
        let px = cx as f64 / (steps - 1) as f64 * mapper.width as f64 - 0.5;
        let py = cy as f64 / (steps - 1) as f64 * mapper.height as f64 - 0.5;
        let (sx, sy) = mapper.source_position(px, py, 1.0);
        *corner = [(sx - px).abs(), (sy - py).abs()];
    }
    let bands = row_bands(steps, workers)?;
    let partials = run_parallel_bands(&bands, |start, end| {
        let mut maximum = 0.0f64;
        let mut total = 0.0f64;
        let mut count = 0usize;
        let mut sum_r2 = 0.0f64;
        let mut sum_r2_sq = 0.0f64;
        let mut sum_r2_dev = 0.0f64;
        for j in start..end {
            let uy = j as f64 / (steps - 1) as f64;
            let py = uy * mapper.height as f64 - 0.5;
            for i in 0..steps {
                let ux = i as f64 / (steps - 1) as f64;
                let px = ux * mapper.width as f64 - 0.5;
                let (sx, sy) = mapper.source_position(px, py, 1.0);
                let dx = sx - px;
                let dy = sy - py;
                let distance = (dx * dx + dy * dy).sqrt();
                maximum = maximum.max(distance);
                total += distance;
                count += 1;
                let radius = (((ux - 0.5) * 2.0 * mapper.aspect).powi(2)
                    + ((uy - 0.5) * 2.0).powi(2))
                    .sqrt()
                    / mapper.corner_radius;
                let r2 = radius * radius;
                sum_r2 += r2;
                sum_r2_sq += r2 * r2;
                sum_r2_dev += r2 * distance;
            }
        }
        Ok((maximum, total, count, sum_r2, sum_r2_sq, sum_r2_dev))
    })?;
    let mut maximum = 0.0f64;
    let mut total = 0.0f64;
    let mut count = 0usize;
    let mut sum_r2 = 0.0f64;
    let mut sum_r2_sq = 0.0f64;
    let mut sum_r2_dev = 0.0f64;
    for (b_max, b_total, b_count, b_r2, b_r2_sq, b_r2_dev) in partials {
        maximum = maximum.max(b_max);
        total += b_total;
        count += b_count;
        sum_r2 += b_r2;
        sum_r2_sq += b_r2_sq;
        sum_r2_dev += b_r2_dev;
    }
    let variance = sum_r2_sq - sum_r2 * sum_r2 / count as f64;
    let radial_fit = if variance.abs() > 1.0e-12 {
        (sum_r2_dev - sum_r2 * total / count as f64) / variance
    } else {
        0.0
    };
    Ok(GeometryMeasurement {
        maximum_pixels: maximum,
        mean_pixels: total / count as f64,
        corners,
        radial_fit,
    })
}

/// Measures the geometry a correction carries over a picture of the given
/// size, on a lattice that covers the whole picture.
#[allow(dead_code)]
pub fn measure_geometry(mapper: &Mapper) -> GeometryMeasurement {
    measure_geometry_with_workers(mapper, 0)
        .unwrap_or_else(|_| measure_geometry_with_workers(mapper, 1).unwrap())
}

/// The luminance measurements one picture carries, and the ratio between the
/// light at the centre of the picture and the light at its edge, distributed
/// across parallel worker threads.
pub fn measure_luminance_with_workers(frame: &Frame, workers: usize) -> R<Value> {
    let weights = frame.weights();
    let aspect = frame.width as f64 / frame.height as f64;
    let corner = (aspect * aspect + 1.0).sqrt();
    let bands = row_bands(frame.height, workers)?;
    let partials = run_parallel_bands(&bands, |start, end| {
        let mut minimum = u32::MAX;
        let mut maximum = 0u32;
        let mut total = 0u64;
        let mut centre = 0u64;
        let mut centre_count = 0u64;
        let mut edge = 0u64;
        let mut edge_count = 0u64;
        for y in start..end {
            let ny = ((y as f64 + 0.5) / frame.height as f64 - 0.5) * 2.0;
            for x in 0..frame.width {
                let sample = frame.sample(x, y);
                let luma = (weights[0] * sample[0] as f64
                    + weights[1] * sample[1] as f64
                    + weights[2] * sample[2] as f64)
                    .round() as u32;
                minimum = minimum.min(luma);
                maximum = maximum.max(luma);
                total += luma as u64;
                let nx = ((x as f64 + 0.5) / frame.width as f64 - 0.5) * 2.0 * aspect;
                let radius = ((nx * nx + ny * ny).sqrt() / corner).clamp(0.0, 1.0);
                if radius < 0.5 {
                    centre += luma as u64;
                    centre_count += 1;
                } else if radius > 0.9 {
                    edge += luma as u64;
                    edge_count += 1;
                }
            }
        }
        Ok((
            minimum,
            maximum,
            total,
            centre,
            centre_count,
            edge,
            edge_count,
        ))
    })?;
    let mut minimum = u32::MAX;
    let mut maximum = 0u32;
    let mut total = 0u64;
    let mut centre = 0u64;
    let mut centre_count = 0u64;
    let mut edge = 0u64;
    let mut edge_count = 0u64;
    for (b_min, b_max, b_total, b_centre, b_centre_count, b_edge, b_edge_count) in partials {
        minimum = minimum.min(b_min);
        maximum = maximum.max(b_max);
        total += b_total;
        centre += b_centre;
        centre_count += b_centre_count;
        edge += b_edge;
        edge_count += b_edge_count;
    }
    let samples = (frame.width * frame.height) as u64;
    let centre_mean = if centre_count > 0 {
        centre as f64 / centre_count as f64
    } else {
        0.0
    };
    let edge_mean = if edge_count > 0 {
        edge as f64 / edge_count as f64
    } else {
        0.0
    };
    Ok(json!({
        "minimum": minimum,
        "mean": total as f64 / samples as f64,
        "maximum": maximum,
        "centre": centre_mean,
        "edge": edge_mean,
        "ratio": if edge_mean > 0.0 { centre_mean / edge_mean } else { 1.0 },
    }))
}

/// The luminance measurements one picture carries, and the ratio between the
/// light at the centre of the picture and the light at its edge.
#[allow(dead_code)]
pub fn measure_luminance(frame: &Frame) -> Value {
    measure_luminance_with_workers(frame, 0)
        .unwrap_or_else(|_| measure_luminance_with_workers(frame, 1).unwrap())
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

fn text_of(input: &Value, key: &str) -> Option<String> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("{key} must be a finite number"))?;
            if !number.is_finite() {
                return Err(format!("{key} must be a finite number"));
            }
            Ok(Some(number))
        }
    }
}

fn integer_of(input: &Value, key: &str) -> R<Option<usize>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("{key} must be a whole number"))?;
            let parsed = usize::try_from(number)
                .map_err(|_| format!("{key} value {number} exceeds host range"))?;
            Ok(Some(parsed))
        }
    }
}

/// The fields an action reads, which is what a saved preference may fill.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "analyze" => Ok(&ANALYZE_FIELDS),
        "correct" => Ok(&CORRECT_FIELDS),
        "preset" => Ok(&PRESET_FIELDS),
        other => Err(format!(
            "Unknown lens correction action {other:?}; expected {}",
            ACTIONS.join(", ")
        )),
    }
}

/// Refuses a request that carries a field the operation does not read.
pub fn validate_request(input: &Value) -> R<String> {
    let object = input
        .as_object()
        .ok_or_else(|| "Expected a JSON object".to_owned())?;
    refuse_unknown_keys(object, &FIELDS, "Lens correction", "the operation")?;
    let action = match object.get("action").and_then(Value::as_str) {
        Some(value) if ACTIONS.contains(&value) => value.to_owned(),
        Some(other) => {
            return Err(format!(
                "Unknown lens correction action {other:?}; expected {}",
                ACTIONS.join(", ")
            ))
        }
        None => return Err("The request carries no action".into()),
    };
    let allowed = allowed_fields_for_action(&action)?;
    refuse_unknown_keys(object, allowed, "Lens correction", &format!("the {action} action"))?;
    match action.as_str() {
        "analyze" => {
            let _ = required_path(input, "source")?;
            let _ = validate_mode(input)?;
            let _ = validate_workers(input)?;
            let _ = validate_alpha(input)?;
            let _ = validate_keyframes(input)?;
            let _ = validate_mesh(input)?;
            let _ = validate_pins(input)?;
            Ok(action)
        }
        "correct" => {
            let source = required_path(input, "source")?;
            let output = required_write_path(input, "output")?;
            if source == output {
                return Err("The source and the output are the same file".into());
            }
            let _ = destination_format(&output)?;
            let _ = validate_mode(input)?;
            let _ = validate_workers(input)?;
            let _ = validate_alpha(input)?;
            let _ = validate_keyframes(input)?;
            let _ = validate_mesh(input)?;
            let _ = validate_pins(input)?;
            Ok(action)
        }
        _ => {
            let output = required_write_path(input, "output")?;
            let _ = refuse_parent_traversal(&output, "output")?;
            let _ = require_named_extensions(&output, "output", &["json"], "correction presets")?;
            let _ = validate_mode(input)?;
            let _ = validate_workers(input)?;
            let _ = validate_keyframes(input)?;
            let _ = validate_mesh(input)?;
            let _ = validate_pins(input)?;
            Ok(action)
        }
    }
}

/// The fields a saved `lens_correction` document may carry: every operational
/// setting, without the request-only paths, the action and the video selection.
const SAVED_FIELDS: [&str; 25] = [
    "mode",
    "workers",
    "alpha",
    "preset",
    "radial_k1",
    "radial_k2",
    "radial_k3",
    "tangential_p1",
    "tangential_p2",
    "principal_x",
    "principal_y",
    "zoom",
    "chromatic_red",
    "chromatic_green",
    "chromatic_blue",
    "vignette",
    "vignette_falloff",
    "corner_pins",
    "keystone_x",
    "keystone_y",
    "mesh_columns",
    "mesh_rows",
    "mesh_points",
    "keyframes",
    "easing",
];

/// Validates a saved `lens_correction` defaults document. The request-only
/// paths, the action and the video selection are refused, unknown keys are
/// refused, and every value carries the shape the operation enforces.
pub fn validate_saved_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    for key in [
        "action",
        "source",
        "output",
        "report",
        "frame",
        "timestamp_ms",
        "timestamp_seconds",
    ] {
        if values.contains_key(key) {
            return Err(format!(
                "The saved lens correction defaults carry {key:?}, which a request carries instead"
            ));
        }
    }
    for key in values.keys() {
        if !SAVED_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown lens correction saved field {key:?}; it reads {}.",
                SAVED_FIELDS.join(", ")
            ));
        }
    }
    let input = Value::Object(values.clone());
    let _ = validate_mode(&input)?;
    let _ = validate_workers(&input)?;
    let _ = validate_alpha(&input)?;
    let _ = validate_pins(&input)?;
    let _ = validate_mesh(&input)?;
    let _ = validate_keyframes(&input)?;
    if values.contains_key("preset") && text_of(&input, "preset").is_none() {
        return Err("The saved lens correction preset carries no text".into());
    }
    for key in [
        "radial_k1",
        "radial_k2",
        "radial_k3",
        "tangential_p1",
        "tangential_p2",
        "principal_x",
        "principal_y",
        "zoom",
        "chromatic_red",
        "chromatic_green",
        "chromatic_blue",
        "vignette",
        "vignette_falloff",
        "keystone_x",
        "keystone_y",
    ] {
        let _ = number_of(&input, key)?;
    }
    for key in ["mesh_columns", "mesh_rows"] {
        let _ = integer_of(&input, key)?;
    }
    Ok(())
}

/// Refuses parent-directory traversal in a destination path.
fn refuse_parent_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!("{key} at {} carries a parent-directory step", path.display()));
    }
    Ok(())
}

/// The format a destination names.
fn destination_format(path: &Path) -> R<&'static str> {
    refuse_parent_traversal(path, "output")?;
    let raw = path.as_os_str().to_string_lossy();
    if raw.ends_with(['/', '\\']) {
        return Err(format!(
            "The output at {} names a directory rather than a picture or movie file",
            path.display()
        ));
    }
    let movie = ["mp4", "mov", "m4v", "mkv", "qt"];
    let picture = ["ppm", "png", "bmp", "jpg", "jpeg"];
    if path
        .extension()
        .is_some_and(|extension| movie.iter().any(|m| extension.eq_ignore_ascii_case(m)))
    {
        return Ok("movie");
    }
    Ok(require_named_extensions(path, "output", &picture, "corrected pictures")?)
}

fn validate_mode(input: &Value) -> R<DistortionMode> {
    match text_of(input, "mode").as_deref() {
        None | Some("correct") => Ok(DistortionMode::Correct),
        Some("distort") => Ok(DistortionMode::Distort),
        Some(other) => Err(format!(
            "The lens correction mode {other:?} is unknown; expected correct or distort"
        )),
    }
}

fn validate_workers(input: &Value) -> R<usize> {
    Ok(match integer_of(input, "workers")? {
        Some(0) | None => 0,
        Some(value) => value,
    })
}

fn validate_alpha(input: &Value) -> R<bool> {
    match text_of(input, "alpha").as_deref() {
        None | Some("preserve") => Ok(true),
        Some("black") => Ok(false),
        Some(other) => Err(format!(
            "The alpha mode {other:?} is unknown; expected black or preserve"
        )),
    }
}

/// Reads a field that carries a list, which may arrive as a list or as JSON
/// text holding a list.
fn json_list(value: &Value, field: &str) -> R<Vec<Value>> {
    match value {
        Value::Array(entries) => Ok(entries.clone()),
        Value::String(text) => {
            let parsed: Value = serde_json::from_str(text)
                .map_err(|error| format!("{field} is not valid JSON: {error}"))?;
            parsed
                .as_array()
                .cloned()
                .ok_or_else(|| format!("{field} must be a list, got {parsed}"))
        }
        other => Err(format!("{field} must be a list, got {other}")),
    }
}

fn validate_pins(input: &Value) -> R<Option<[[f64; 2]; 4]>> {
    let Some(value) = input.get("corner_pins") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let mut pins = [[0.0f64; 2]; 4];
    let entries = json_list(value, "corner_pins")?;
    if entries.len() != 4 {
        return Err(format!(
            "corner_pins carries {} positions and the transform needs exactly four",
            entries.len()
        ));
    }
    for (slot, entry) in entries.iter().enumerate() {
        let pair: [f64; 2] = match entry {
            Value::Array(pair) if pair.len() == 2 => {
                let read = |axis: usize| -> R<f64> {
                    pair[axis]
                        .as_f64()
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| format!("corner pin {slot} axis {axis} is not a number"))
                };
                [read(0)?, read(1)?]
            }
            Value::Object(map) => {
                let read = |key: &str| -> R<f64> {
                    map.get(key)
                        .and_then(Value::as_f64)
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| format!("corner pin {slot} carries no {key}"))
                };
                [read("x")?, read("y")?]
            }
            other => return Err(format!("corner pin {slot} is not a position, got {other}")),
        };
        pins[slot] = pair;
    }
    Ok(Some(pins))
}

fn validate_mesh(input: &Value) -> R<MeshWarp> {
    validate_mesh_with_base(input, None)
}

fn validate_mesh_with_base(input: &Value, base_dims: Option<(usize, usize)>) -> R<MeshWarp> {
    let columns = integer_of(input, "mesh_columns")?
        .or_else(|| base_dims.map(|dims| dims.0))
        .unwrap_or(0);
    let rows = integer_of(input, "mesh_rows")?
        .or_else(|| base_dims.map(|dims| dims.1))
        .unwrap_or(0);
    let entries = match input.get("mesh_points") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => json_list(value, "mesh_points")?,
    };
    if !entries.is_empty() && (columns == 0 || rows == 0) {
        return Err("A mesh needs mesh_columns and mesh_rows before its points".into());
    }
    let (mut offsets, lease) = allocate_mesh_offsets(columns, rows)?;
    for (index, entry) in entries.iter().enumerate() {
        let (column, row, offset_x, offset_y) = match entry {
            Value::Array(items) if items.len() == 4 => {
                let read = |slot: usize, what: &str| -> R<f64> {
                    items[slot]
                        .as_f64()
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| format!("mesh point {index} {what} is not a number"))
                };
                let column = items[0]
                    .as_u64()
                    .ok_or_else(|| format!("mesh point {index} column is not a whole number"))?;
                let row = items[1]
                    .as_u64()
                    .ok_or_else(|| format!("mesh point {index} row is not a whole number"))?;
                (
                    usize::try_from(column)
                        .map_err(|_| format!("mesh point {index} column exceeds host range"))?,
                    usize::try_from(row)
                        .map_err(|_| format!("mesh point {index} row exceeds host range"))?,
                    read(2, "offset_x")?,
                    read(3, "offset_y")?,
                )
            }
            Value::Object(map) => {
                let number = |key: &str| -> R<f64> {
                    map.get(key)
                        .and_then(Value::as_f64)
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| format!("mesh point {index} carries no {key}"))
                };
                let whole = |key: &str| -> R<usize> {
                    let value = map
                        .get(key)
                        .and_then(Value::as_u64)
                        .ok_or_else(|| format!("mesh point {index} carries no {key}"))?;
                    usize::try_from(value)
                        .map_err(|_| format!("mesh point {index} {key} exceeds host range"))
                };
                (
                    whole("column")?,
                    whole("row")?,
                    number("offset_x")?,
                    number("offset_y")?,
                )
            }
            other => return Err(format!("mesh point {index} is not a point, got {other}")),
        };
        if column >= columns || row >= rows {
            return Err(format!(
                "mesh point {index} sits at column {column} row {row}, outside a mesh of {columns} by {rows} control points"
            ));
        }
        offsets[row * columns + column] = [offset_x, offset_y];
    }
    Ok(MeshWarp {
        columns,
        rows,
        offsets: Arc::new(offsets),
        _lease: lease,
    })
}

/// Reads one point of a keyframe list, preserving explicit zeros and
/// distinguishing omitted fields (`None`) from explicit zero values
/// (`Some(0.0)`).
fn keyframe_values(entry: &Value, index: usize) -> R<([Option<f64>; ANIMATED], Option<[[f64; 2]; 4]>)> {
    let map = entry
        .as_object()
        .ok_or_else(|| format!("keyframe {index} is not an object"))?;
    for key in map.keys() {
        if key != "frame"
            && key != "easing"
            && key != "corner_pins"
            && !ANIMATED_FIELDS.contains(&key.as_str())
        {
            return Err(format!(
                "keyframe {index} carries unknown field {key:?}; expected frame, easing, corner_pins, or {}",
                ANIMATED_FIELDS.join(", ")
            ));
        }
    }
    let mut values = [None; ANIMATED];
    for (slot, name) in ANIMATED_FIELDS.iter().enumerate() {
        values[slot] = match map.get(*name) {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| format!("keyframe {index} carries a non-numeric {name}"))?,
            ),
        };
    }
    let corner_pins = validate_pins(entry)
        .map_err(|error| format!("keyframe {index} {error}"))?;
    Ok((values, corner_pins))
}

fn validate_keyframes(input: &Value) -> R<KeyframeTrack> {
    let easing = match text_of(input, "easing") {
        None => "linear".to_owned(),
        Some(name) if EASINGS.contains(&name.as_str()) => name,
        Some(other) => {
            return Err(format!(
                "The keyframe easing {other:?} is unknown; expected {}",
                EASINGS.join(", ")
            ))
        }
    };
    let Some(value) = input.get("keyframes") else {
        return Ok(KeyframeTrack {
            keyframes: Vec::new(),
            easing,
        });
    };
    if value.is_null() {
        return Ok(KeyframeTrack {
            keyframes: Vec::new(),
            easing,
        });
    }
    let entries = json_list(value, "keyframes")?;
    let mut keyframes: Vec<Keyframe> = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let map = entry
            .as_object()
            .ok_or_else(|| format!("keyframe {index} is not an object"))?;
        let frame = map
            .get("frame")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("keyframe {index} carries no frame"))?;
        let name = match map.get("easing").and_then(Value::as_str) {
            None => easing.clone(),
            Some(name) if EASINGS.contains(&name) => name.to_owned(),
            Some(other) => {
                return Err(format!(
                    "keyframe {index} carries the unknown easing {other:?}; expected {}",
                    EASINGS.join(", ")
                ))
            }
        };
        let (values, corner_pins) = keyframe_values(entry, index)?;
        keyframes.push(Keyframe {
            frame,
            easing: name,
            values,
            corner_pins,
        });
    }
    keyframes.sort_by_key(|keyframe| keyframe.frame);
    for pair in keyframes.windows(2) {
        if pair[0].frame == pair[1].frame {
            return Err(format!(
                "Two keyframes sit on frame {}",
                pair[0].frame
            ));
        }
    }
    Ok(KeyframeTrack { keyframes, easing })
}

/// Reads a saved preset document.
fn read_preset(path: &Path) -> R<(Correction, KeyframeTrack)> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("The preset at {} could not be read: {error}", path.display()))?;
    let document: Value = serde_json::from_str(&text)
        .map_err(|error| format!("The preset at {} is not valid JSON: {error}", path.display()))?;
    let mut correction = Correction::default();
    let mut track = KeyframeTrack::default();
    if let Value::Object(map) = &document {
        if let Some(mode) = map.get("mode").and_then(Value::as_str) {
            correction.mode = match mode {
                "correct" => DistortionMode::Correct,
                "distort" => DistortionMode::Distort,
                other => {
                    return Err(format!(
                        "The preset at {} carries the unknown mode {other:?}",
                        path.display()
                    ))
                }
            };
        }
        let number = |key: &str| -> R<Option<f64>> {
            match map.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => Ok(Some(
                    value
                        .as_f64()
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| {
                            format!("The preset at {} carries a non-numeric {key}", path.display())
                        })?,
                )),
            }
        };
        let assign = |slot: &mut f64, value: Option<f64>| {
            if let Some(value) = value {
                *slot = value;
            }
        };
        assign(&mut correction.lens.radial[0], number("radial_k1")?);
        assign(&mut correction.lens.radial[1], number("radial_k2")?);
        assign(&mut correction.lens.radial[2], number("radial_k3")?);
        assign(&mut correction.lens.tangential[0], number("tangential_p1")?);
        assign(&mut correction.lens.tangential[1], number("tangential_p2")?);
        assign(&mut correction.lens.principal[0], number("principal_x")?);
        assign(&mut correction.lens.principal[1], number("principal_y")?);
        assign(&mut correction.lens.zoom, number("zoom")?);
        assign(&mut correction.lens.chromatic[0], number("chromatic_red")?);
        assign(&mut correction.lens.chromatic[1], number("chromatic_green")?);
        assign(&mut correction.lens.chromatic[2], number("chromatic_blue")?);
        assign(&mut correction.vignette[0], number("vignette")?);
        assign(&mut correction.vignette[1], number("vignette_falloff")?);
        assign(&mut correction.perspective.keystone[0], number("keystone_x")?);
        assign(&mut correction.perspective.keystone[1], number("keystone_y")?);
        if let Some(pins) = validate_pins(&document)
            .map_err(|error| format!("The preset at {} carries invalid corner pins: {error}", path.display()))?
        {
            correction.perspective.pins = pins;
        }
        if map.contains_key("mesh_points")
            || map.contains_key("mesh_columns")
            || map.contains_key("mesh_rows")
        {
            correction.perspective.mesh = validate_mesh(&document)
                .map_err(|error| format!("The preset at {} carries an invalid mesh: {error}", path.display()))?;
        }
        if map.contains_key("keyframes") || map.contains_key("easing") {
            let mut kf_doc = serde_json::Map::new();
            if let Some(keyframes) = map.get("keyframes") {
                kf_doc.insert("keyframes".to_owned(), keyframes.clone());
            }
            if let Some(easing) = map.get("easing") {
                kf_doc.insert("easing".to_owned(), easing.clone());
            }
            track = validate_keyframes(&Value::Object(kf_doc))
                .map_err(|error| format!("The preset at {} carries invalid keyframes: {error}", path.display()))?;
        }
    }
    Ok((correction, track))
}

/// Builds the correction a request carries, reading a saved preset first and
/// letting every explicit field override it.
fn correction_of(input: &Value) -> R<(Correction, KeyframeTrack)> {
    let (mut correction, mut track) = match path_of(input, "preset")? {
        Some(path) => read_preset(&path)?,
        None => (Correction::default(), KeyframeTrack::default()),
    };
    if let Some(name) = text_of(input, "easing") {
        if EASINGS.contains(&name.as_str()) {
            track.easing = name;
        } else {
            return Err(format!(
                "The keyframe easing {name:?} is unknown; expected {}",
                EASINGS.join(", ")
            ));
        }
    }
    if input.get("mode").is_some_and(|v| !v.is_null()) {
        correction.mode = validate_mode(input)?;
    }
    let assign = |slot: &mut f64, key: &str| -> R<()> {
        if let Some(value) = number_of(input, key)? {
            *slot = value;
        }
        Ok(())
    };
    assign(&mut correction.lens.radial[0], "radial_k1")?;
    assign(&mut correction.lens.radial[1], "radial_k2")?;
    assign(&mut correction.lens.radial[2], "radial_k3")?;
    assign(&mut correction.lens.tangential[0], "tangential_p1")?;
    assign(&mut correction.lens.tangential[1], "tangential_p2")?;
    assign(&mut correction.lens.principal[0], "principal_x")?;
    assign(&mut correction.lens.principal[1], "principal_y")?;
    assign(&mut correction.lens.zoom, "zoom")?;
    assign(&mut correction.lens.chromatic[0], "chromatic_red")?;
    assign(&mut correction.lens.chromatic[1], "chromatic_green")?;
    assign(&mut correction.lens.chromatic[2], "chromatic_blue")?;
    assign(&mut correction.vignette[0], "vignette")?;
    assign(&mut correction.vignette[1], "vignette_falloff")?;
    assign(&mut correction.perspective.keystone[0], "keystone_x")?;
    assign(&mut correction.perspective.keystone[1], "keystone_y")?;
    if let Some(pins) = validate_pins(input)? {
        correction.perspective.pins = pins;
    }
    if input.get("mesh_points").is_some()
        || input.get("mesh_columns").is_some()
        || input.get("mesh_rows").is_some()
    {
        let base_dims = if correction.perspective.mesh.columns > 0
            && correction.perspective.mesh.rows > 0
        {
            Some((
                correction.perspective.mesh.columns,
                correction.perspective.mesh.rows,
            ))
        } else {
            None
        };
        correction.perspective.mesh = validate_mesh_with_base(input, base_dims)?;
    }
    if input.get("keyframes").is_some() {
        if input.get("easing").is_none()
            && !track.easing.is_empty()
            && EASINGS.contains(&track.easing.as_str())
        {
            let mut merged = input.clone();
            if let Some(map) = merged.as_object_mut() {
                map.insert("easing".to_owned(), json!(track.easing));
            }
            track = validate_keyframes(&merged)?;
        } else {
            track = validate_keyframes(input)?;
        }
    }
    Ok((correction, track))
}

/// The correction as it stands at a frame of a timeline. A keyframe that
/// names no value of an animated parameter keeps the value the correction
/// already carries, while an explicit zero value overrides the base correction
/// with zero.
fn correction_at_frame(
    correction: &Correction,
    track: &KeyframeTrack,
    frame: u64,
) -> Correction {
    if track.is_empty() {
        return correction.clone();
    }
    let (values, corner_pins) = track.values_at(frame);
    let mut animated = correction.clone();
    if let Some(v) = values[0] {
        animated.lens.radial[0] = v;
    }
    if let Some(v) = values[1] {
        animated.lens.radial[1] = v;
    }
    if let Some(v) = values[2] {
        animated.lens.radial[2] = v;
    }
    if let Some(v) = values[3] {
        animated.lens.tangential[0] = v;
    }
    if let Some(v) = values[4] {
        animated.lens.tangential[1] = v;
    }
    if let Some(v) = values[5] {
        animated.lens.principal[0] = v;
    }
    if let Some(v) = values[6] {
        animated.lens.principal[1] = v;
    }
    if let Some(v) = values[7] {
        animated.lens.zoom = v;
    }
    if let Some(v) = values[8] {
        animated.lens.chromatic[0] = v;
    }
    if let Some(v) = values[9] {
        animated.lens.chromatic[1] = v;
    }
    if let Some(v) = values[10] {
        animated.lens.chromatic[2] = v;
    }
    if let Some(v) = values[11] {
        animated.vignette[0] = v;
    }
    if let Some(v) = values[12] {
        animated.vignette[1] = v;
    }
    if let Some(v) = values[13] {
        animated.perspective.keystone[0] = v;
    }
    if let Some(v) = values[14] {
        animated.perspective.keystone[1] = v;
    }
    if let Some(pins) = corner_pins {
        animated.perspective.pins = pins;
    }
    animated
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

fn is_video_source(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        ["mp4", "mov", "m4v", "mkv", "qt"]
            .iter()
            .any(|movie| extension.eq_ignore_ascii_case(movie))
    })
}

/// Runs the lens correction operation.
pub fn operation(input: &Value) -> R<Value> {
    crate::engine_cli::register_scope_codecs();
    let object = input
        .as_object()
        .ok_or_else(|| "Expected a JSON object".to_owned())?;
    refuse_unknown_keys(object, &FIELDS, "Lens correction", "the operation")?;
    let action = match object.get("action").and_then(Value::as_str) {
        Some(value) if ACTIONS.contains(&value) => value.to_owned(),
        Some(other) => {
            return Err(format!(
                "Unknown lens correction action {other:?}; expected {}",
                ACTIONS.join(", ")
            ))
        }
        None => return Err("The request carries no action".into()),
    };
    let workers = validate_workers(input)?;
    match action.as_str() {
        "analyze" => analyze(input, workers),
        "correct" => correct(input, workers, &never_cancelled),
        _ => preset(input, workers),
    }
}

/// The cancellation a synchronous run reports: never.
fn never_cancelled() -> bool {
    false
}

fn analyze(input: &Value, workers: usize) -> R<Value> {
    let source = required_path(input, "source")?;
    // The report guard names the file a report is written to before it names
    // the extension it must carry, so a report that is the source itself is
    // refused here, on the path the request carries.
    if let Some(report) = path_of(input, "report")? {
        if report == source {
            return Err("The source and the report are the same file".into());
        }
    }
    let (correction, track) = correction_of(input)?;
    let selection = validate_video_selection(input)?;
    let preserve = validate_alpha(input)?;
    let decoded = read_source(&source, selection, preserve)?;
    let frame = &decoded.frame;
    let _lease = reserve_budget(frame_resident_bytes(frame).saturating_mul(2))?;
    let active_workers = worker_count(workers);
    let frame_correction = correction_at_frame(&correction, &track, decoded.selected_frame as u64);
    let mapper = Mapper::new(frame.width, frame.height, &frame_correction)?;
    let measurement = measure_geometry_with_workers(&mapper, active_workers)?;
    let luminance = measure_luminance_with_workers(frame, active_workers)?;
    let mut result = json!({
        "action": "analyze",
        "source": source,
        "source_format": decoded.format,
        "frames": decoded.total_frames,
        "frame": decoded.selected_frame,
        "timestamp_ms": decoded.timestamp_ms,
        "width": frame.width,
        "height": frame.height,
        "depth": frame.depth,
        "alpha": frame.alpha.is_some(),
        "luminance": luminance,
        "geometry": {
            "maximum_pixels": measurement.maximum_pixels,
            "mean_pixels": measurement.mean_pixels,
            "corners": measurement.corners,
            "radial_fit": measurement.radial_fit,
        },
        "correction": frame_correction.to_json(),
        "keyframes": track.keyframes.len(),
        "workers": active_workers,
    });
    if let Some(report) = report_output_path_of(input)? {
        refuse_existing_destination(&report, "report")?;
        let _buffer = reserve_budget(8192)?;
        Staged::new(&report, "report", |file| {
            let mut writer = std::io::BufWriter::new(file);
            serde_json::to_writer_pretty(&mut writer, &result).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())
        })?
        .publish()?;
        result["report"] = json!(report);
    }
    Ok(result)
}

fn correct(input: &Value, workers: usize, cancelled: &dyn Fn() -> bool) -> R<Value> {
    let source = required_path(input, "source")?;
    let output = required_write_path(input, "output")?;
    let format = destination_format(&output)?;
    // The report guard names the file a report is written to before it names
    // the extension it must carry, so a report that is the source itself is
    // refused here, on the path the request carries.
    if let Some(report) = path_of(input, "report")? {
        if report == source {
            return Err("The source and the report are the same file".into());
        }
    }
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
    let (correction, track) = correction_of(input)?;
    let preserve = validate_alpha(input)?;
    let selection = validate_video_selection(input)?;
    let worker = worker_count(workers);

    if format == "movie" {
        if !is_video_source(&source) {
            return Err(format!(
                "A movie output needs a movie source; {} is not a movie",
                source.display()
            ));
        }
        let writer: MovieWriter = *MOVIE_WRITER
            .get()
            .ok_or("Movie export requires the video runtime")?;
        let mut count = 0usize;
        let mut dimensions = (0usize, 0usize);
        let mut depth = 0u8;
        let mut frame_index = 0u64;
        let stage = Staged::new(&output, "output", |file| {
            count = writer(&source, file, preserve, cancelled, &mut |picture| {
                let _working =
                    reserve_budget(frame_resident_bytes(&picture).saturating_mul(8))?;
                let frame_correction = correction_at_frame(&correction, &track, frame_index);
                frame_index += 1;
                let mapper = Mapper::new(picture.width, picture.height, &frame_correction)?;
                let corrected = apply(&picture, &mapper, worker)?;
                dimensions = (corrected.width, corrected.height);
                depth = corrected.depth;
                media::encode_png(&corrected)
            })?;
            Ok(())
        })?;
        let result = json!({
            "action": "correct",
            "source": source,
            "output": output,
            "output_format": "movie",
            "width": dimensions.0,
            "height": dimensions.1,
            "output_depth": depth,
            "frames": count,
            "keyframes": track.keyframes.len(),
            "correction": correction.to_json(),
            "workers": worker,
        });
        return publish_result(input, result, Some(stage), cancelled);
    }

    let decoded = read_source(&source, selection, preserve)?;
    let source_frame = decoded.frame;
    if source_frame.alpha.is_some() && format != "png" {
        return Err("Preserving alpha requires PNG output".into());
    }
    let frame_index = decoded.selected_frame as u64;
    let frame_correction = correction_at_frame(&correction, &track, frame_index);
    let mapper = Mapper::new(source_frame.width, source_frame.height, &frame_correction)?;
    let corrected = apply(&source_frame, &mapper, worker)?;
    let (stage, output_format) = stage_picture(&output, &corrected)?;
    let result = json!({
        "action": "correct",
        "source": source,
        "source_format": decoded.format,
        "output": output,
        "output_format": output_format,
        "width": corrected.width,
        "height": corrected.height,
        "frames": decoded.total_frames,
        "frame": decoded.selected_frame,
        "timestamp_ms": decoded.timestamp_ms,
        "output_depth": corrected.depth,
        "keyframes": track.keyframes.len(),
        "correction": correction.to_json(),
        "workers": worker,
    });
    publish_result(input, result, Some(stage), cancelled)
}

/// Writes a picture to a destination, staging it so nothing is overwritten.
fn stage_picture(path: &Path, frame: &Frame) -> R<(Staged, &'static str)> {
    let format = destination_format(path)?;
    if format == "movie" {
        return Err("A picture destination needs a picture format".into());
    }
    let _lease = reserve_budget(frame_resident_bytes(frame).saturating_mul(6))?;
    let bytes = match format {
        "ppm" => media::encode_ppm(frame)?,
        "png" => media::encode_png(frame)?,
        "bmp" => media::encode_bmp(frame)?,
        "jpg" | "jpeg" => media::encode_jpeg(frame)?,
        _ => unreachable!(),
    };
    Ok((
        Staged::new(path, "output", |file| {
            file.write_all(&bytes).map_err(|e| e.to_string())
        })?,
        format,
    ))
}

fn preset(input: &Value, workers: usize) -> R<Value> {
    let output = required_write_path(input, "output")?;
    let report = report_output_path_of(input)?;
    if report.as_deref() == Some(output.as_path()) {
        return Err("The report and the output are the same file".into());
    }
    refuse_existing_destination(&output, "output")?;
    if let Some(ref rep) = report {
        refuse_existing_destination(rep, "report")?;
    }
    let (correction, track) = correction_of(input)?;
    let _ = worker_count(workers);
    let mut document = correction.to_json();
    let mut keyframes = Vec::with_capacity(track.keyframes.len());
    for keyframe in &track.keyframes {
        let mut entry = serde_json::Map::new();
        entry.insert("frame".to_owned(), json!(keyframe.frame));
        entry.insert("easing".to_owned(), json!(keyframe.easing));
        for (slot, name) in ANIMATED_FIELDS.iter().enumerate() {
            if let Some(value) = keyframe.values[slot] {
                entry.insert((*name).to_owned(), json!(value));
            }
        }
        if let Some(pins) = keyframe.corner_pins {
            entry.insert("corner_pins".to_owned(), json!(pins));
        }
        keyframes.push(Value::Object(entry));
    }
    document["keyframes"] = Value::Array(keyframes);
    document["easing"] = json!(track.easing);
    let _buffer = reserve_budget(8192)?;
    Staged::new(&output, "output", |file| {
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &document).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())
    })?
    .publish()?;
    let mut result = json!({
        "action": "preset",
        "output": output,
        "keyframes": track.keyframes.len(),
        "correction": correction.to_json(),
    });
    if let Some(report) = report {
        let _report = reserve_budget(8192)?;
        Staged::new(&report, "report", |file| {
            let mut writer = std::io::BufWriter::new(file);
            serde_json::to_writer_pretty(&mut writer, &result).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())
        })?
        .publish()?;
        result["report"] = json!(report);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Mutex;

    static BUDGET_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct BudgetGuard(crate::memory_budget::BudgetConfig);

    impl BudgetGuard {
        fn set(config: crate::memory_budget::BudgetConfig) -> Self {
            let previous = crate::memory_budget::shared_config();
            crate::memory_budget::apply_shared_config(config);
            Self(previous)
        }
    }

    impl Drop for BudgetGuard {
        fn drop(&mut self) {
            crate::memory_budget::apply_shared_config(self.0);
        }
    }

    fn rgba_gradient_frame(width: usize, height: usize) -> Frame {
        let samples = width * height;
        let mut red = Vec::with_capacity(samples);
        let mut green = Vec::with_capacity(samples);
        let mut blue = Vec::with_capacity(samples);
        let mut alpha = Vec::with_capacity(samples);
        for _y in 0..height {
            for x in 0..width {
                let level = ((x as u64 * u16::MAX as u64) / (width as u64 - 1)) as u16;
                red.push(level);
                green.push(0);
                blue.push(0);
                alpha.push(level);
            }
        }
        Frame {
            width,
            height,
            red,
            green,
            blue,
            depth: 16,
            alpha: Some(alpha),
            primaries: None,
            transfer: None,
            matrix: None,
        }
    }

    #[test]
    fn alpha_channel_transforms_with_image_and_ignores_vignette() {
        let frame = rgba_gradient_frame(64, 48);

        // Zoom pulls interior alpha toward the left edge, matching red.
        let mut zoomed_corr = Correction::default();
        zoomed_corr.lens.zoom = 2.0;
        let mapper = Mapper::new(frame.width, frame.height, &zoomed_corr).unwrap();
        let zoomed = apply(&frame, &mapper, 4).unwrap();
        let out_alpha = zoomed.alpha.as_ref().expect("alpha plane preserved");
        assert_eq!(out_alpha.len(), frame.width * frame.height);
        let idx = 10 * frame.width;
        assert_eq!(frame.alpha.as_ref().unwrap()[idx], 0);
        assert!(
            out_alpha[idx] > 10_000,
            "alpha at left edge was not zoomed: {}",
            out_alpha[idx]
        );
        assert_eq!(
            out_alpha[idx], zoomed.red[idx],
            "alpha must track the geometric transform identically to red"
        );

        // Vignetting brightens RGB corners without altering alpha opacity.
        let mut vig_corr = Correction::default();
        vig_corr.vignette = [0.5, 2.0];
        let mut flat = rgba_gradient_frame(64, 48);
        for sample in &mut flat.red {
            *sample = 20_000;
        }
        for sample in flat.alpha.as_mut().unwrap() {
            *sample = 32_768;
        }
        let vig_mapper = Mapper::new(flat.width, flat.height, &vig_corr).unwrap();
        let vig = apply(&flat, &vig_mapper, 2).unwrap();
        let corner = 2 * flat.width + 2;
        assert!(vig.red[corner] > flat.red[corner]);
        assert_eq!(vig.alpha.as_ref().unwrap()[corner], 32_768);
    }

    #[test]
    fn mesh_allocation_is_fallible_and_charged_to_configured_budget() {
        let _lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        // Geometry overflow returns an error instead of panicking or saturating.
        let overflow = validate_mesh(&json!({
            "mesh_columns": usize::MAX,
            "mesh_rows": 2,
        }));
        assert!(overflow.is_err());

        // Under a tight configured budget, oversized meshes are refused while
        // meshes within budget succeed and release their ledger charge on drop.
        let ledger_base = crate::memory_budget::shared_ledger()
            .lock()
            .map(|l| l.resident_system())
            .unwrap_or(0);
        let _guard = BudgetGuard::set(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(ledger_base.saturating_add(1024)),
            reserve: None,
        });
        let too_big = validate_mesh(&json!({
            "mesh_columns": 32,
            "mesh_rows": 32,
        }));
        assert!(too_big.is_err(), "16 KiB mesh must be refused under 1 KiB headroom");
        let small = validate_mesh(&json!({
            "mesh_columns": 4,
            "mesh_rows": 4,
            "mesh_points": [[1, 2, 0.05, -0.02]],
        }))
        .expect("256-byte mesh fits inside 1 KiB headroom");
        assert_eq!(small.offsets[2 * 4 + 1], [0.05, -0.02]);
        let during_resident = crate::memory_budget::shared_ledger()
            .lock()
            .map(|l| l.resident_system())
            .unwrap_or(0);
        assert!(
            during_resident >= ledger_base.saturating_add(256),
            "mesh allocation was not charged to shared memory ledger"
        );
        drop(small);

        // Under YOLO mode, there is no fixed artificial cap, while impossible
        // allocations still fail cleanly via fallible reservation.
        let _yolo = BudgetGuard::set(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Yolo,
        ));
        let large = validate_mesh(&json!({
            "mesh_columns": 256,
            "mesh_rows": 256,
            "mesh_points": [[128, 128, 0.01, -0.01]],
        }))
        .expect("YOLO mode allows large meshes with no fixed cap");
        assert_eq!(large.offsets[128 * 256 + 128], [0.01, -0.01]);
        let impossible = validate_mesh(&json!({
            "mesh_columns": 1_000_000_000usize,
            "mesh_rows": 1_000_000usize,
        }));
        assert!(impossible.is_err(), "impossible mesh allocation must fail cleanly");
    }

    #[test]
    fn presets_preserve_mesh_points_and_keyframe_zeros_and_fields() {
        let dir = std::env::temp_dir().join(format!(
            "disc-library-lens-unit-preset-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let preset_path = dir.join("mesh-and-kf.json");
        let _ = std::fs::remove_file(&preset_path);

        let request = json!({
            "action": "preset",
            "output": preset_path.to_str().unwrap(),
            "mode": "distort",
            "radial_k1": 0.3,
            "principal_x": 0.08,
            "principal_y": -0.04,
            "vignette": 0.4,
            "vignette_falloff": 3.0,
            "mesh_columns": 3,
            "mesh_rows": 3,
            "mesh_points": [[1, 1, 0.05, -0.03], [2, 0, -0.02, 0.04]],
            "easing": "ease_in_out",
            "keyframes": [
                {
                    "frame": 0,
                    "radial_k1": 0.3,
                    "principal_x": 0.08,
                    "principal_y": -0.04,
                    "vignette": 0.4,
                    "vignette_falloff": 3.0,
                    "corner_pins": [[0.2, 0.2], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                },
                {
                    "frame": 2,
                    "radial_k1": 0.0,
                    "principal_x": 0.0,
                    "principal_y": 0.0,
                    "vignette": 0.0,
                    "vignette_falloff": 2.0,
                    "corner_pins": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                }
            ]
        });
        let _ = preset(&request, 1).expect("write preset");

        let (loaded, track) = read_preset(&preset_path).expect("reload preset");
        assert_eq!(loaded.mode, DistortionMode::Distort);
        assert_eq!(loaded.perspective.mesh.columns, 3);
        assert_eq!(loaded.perspective.mesh.rows, 3);
        assert_eq!(loaded.perspective.mesh.offsets[1 * 3 + 1], [0.05, -0.03]);
        assert_eq!(loaded.perspective.mesh.offsets[0 * 3 + 2], [-0.02, 0.04]);
        assert_eq!(track.easing, "ease_in_out");
        assert_eq!(track.keyframes.len(), 2);

        // Keyframe 2 explicit zeros must override the non-zero base correction.
        let at_end = correction_at_frame(&loaded, &track, 2);
        assert_eq!(at_end.lens.radial[0], 0.0);
        assert_eq!(at_end.lens.principal[0], 0.0);
        assert_eq!(at_end.lens.principal[1], 0.0);
        assert_eq!(at_end.vignette[0], 0.0);
        assert_eq!(at_end.vignette[1], 2.0);
        assert_eq!(at_end.perspective.pins[0], [0.0, 0.0]);
        // Omitted keyframe field (zoom) must keep the base correction value.
        assert_eq!(at_end.lens.zoom, 1.0);

        // Midpoint interpolates smoothly across all newly animated fields.
        let at_mid = correction_at_frame(&loaded, &track, 1);
        assert!((at_mid.lens.radial[0] - 0.15).abs() < 1.0e-9);
        assert!((at_mid.lens.principal[0] - 0.04).abs() < 1.0e-9);
        assert!((at_mid.lens.principal[1] + 0.02).abs() < 1.0e-9);
        assert!((at_mid.vignette[0] - 0.2).abs() < 1.0e-9);
        assert!((at_mid.vignette[1] - 2.5).abs() < 1.0e-9);
        assert!((at_mid.perspective.pins[0][0] - 0.1).abs() < 1.0e-9);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keyframes_preserve_zero_crossing_over_nonzero_base() {
        let mut base = Correction::default();
        base.lens.radial[0] = 0.5;
        let track = validate_keyframes(&json!({
            "keyframes": [
                {"frame": 0, "radial_k1": -0.2},
                {"frame": 2, "radial_k1": 0.2}
            ]
        }))
        .unwrap();
        let mid = correction_at_frame(&base, &track, 1);
        assert_eq!(mid.lens.radial[0], 0.0);
    }

    #[test]
    fn analyze_uses_parallel_workers_and_handles_thread_spawn_error() {
        let frame = rgba_gradient_frame(64, 48);
        let mut corr = Correction::default();
        corr.lens.radial[0] = 0.25;
        let mapper = Mapper::new(frame.width, frame.height, &corr).unwrap();

        let g1 = measure_geometry_with_workers(&mapper, 1).unwrap();
        let g4 = measure_geometry_with_workers(&mapper, 4).unwrap();
        assert!((g1.maximum_pixels - g4.maximum_pixels).abs() < 1.0e-9);
        assert!((g1.mean_pixels - g4.mean_pixels).abs() < 1.0e-9);
        assert!((g1.radial_fit - g4.radial_fit).abs() < 1.0e-9);

        let l1 = measure_luminance_with_workers(&frame, 1).unwrap();
        let l4 = measure_luminance_with_workers(&frame, 4).unwrap();
        assert_eq!(l1, l4);

        // Verify multiple distinct worker threads are spawned when bands > 1.
        let bands = row_bands(48, 4).unwrap();
        assert_eq!(bands.len(), 4);
        let caller = std::thread::current().id();
        let ids = run_parallel_bands(&bands, |_, _| Ok(std::thread::current().id())).unwrap();
        let unique: HashSet<_> = ids.into_iter().collect();
        assert!(unique.len() >= 2);
        assert!(!unique.contains(&caller));

        // Verify a thread spawn failure returns a clean scoped error without panicking.
        let err = run_parallel_bands_with_spawn(
            &bands,
            |start, end| Ok(end - start),
            |_, _, _| Err(std::io::Error::new(std::io::ErrorKind::WouldBlock, "EAGAIN")),
        )
        .expect_err("spawn failure must return a scoped error");
        assert!(err.contains("Could not spawn lens correction worker thread"));
        assert!(err.contains("EAGAIN"));
    }
}
