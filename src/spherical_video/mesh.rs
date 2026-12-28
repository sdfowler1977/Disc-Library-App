//! Triangle meshes in a spherical visual sample entry.
use super::{image_io, metadata, projection};
use crate::memory_budget::AccountedVec;

type Vertex = [f64; 5];
type Point = [f64; 3];

struct Bits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl Bits<'_> {
    fn read(&mut self, count: usize) -> Result<u32, String> {
        let mut value = 0;
        for _ in 0..count {
            let byte = *self.bytes.get(self.bit / 8).ok_or("Truncated mesh")?;
            value = (value << 1) | u32::from((byte >> (7 - self.bit % 8)) & 1);
            self.bit += 1;
        }
        Ok(value)
    }

    fn align(&mut self) {
        self.bit = self.bit.next_multiple_of(8);
    }

    fn count(&mut self, bits: usize) -> Result<usize, String> {
        let n = self.read(32)? as usize;
        if n == 0 || n > i32::MAX as usize || n > (self.bytes.len() * 8 - self.bit) / bits {
            return Err("Invalid mesh element count".into());
        }
        Ok(n)
    }

    fn index(&mut self, previous: &mut usize, count: usize) -> Result<usize, String> {
        let coded = self.read(width(count))?;
        let delta = (coded >> 1) as i64 ^ -i64::from(coded & 1);
        let i = *previous as i64 + delta;
        if i < 0 || i as usize >= count {
            return Err("Mesh index out of range".into());
        }
        *previous = i as usize;
        Ok(*previous)
    }
}

fn width(count: usize) -> usize {
    (usize::BITS - (count * 2 - 1).leading_zeros()) as usize
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross([x, y, z]: Point, [a, b, c]: Point) -> Point {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn xyz(v: Vertex) -> Point {
    [v[0], v[1], v[2]]
}

struct Node {
    low: Point,
    high: Point,
    range: std::ops::Range<usize>,
    children: Option<[usize; 2]>,
}

pub struct Mesh {
    vertices: AccountedVec<Vertex>,
    triangles: AccountedVec<[usize; 3]>,
    nodes: AccountedVec<Node>,
}

impl Mesh {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut bits = Bits { bytes, bit: 0 };
        let count = bits.count(32)?;
        let mut coords = AccountedVec::try_with_exact_capacity(
            count,
            "spherical_video",
            "mesh coordinates",
            false,
        )?;
        for _ in 0..count {
            let v = f32::from_bits(bits.read(32)?);
            if !v.is_finite() {
                return Err("Nonfinite mesh coordinate".into());
            }
            coords.push(f64::from(v))?;
        }
        let n = bits.count(5 * width(count))?;
        let mut vertices =
            AccountedVec::try_with_exact_capacity(n, "spherical_video", "mesh vertices", false)?;
        let mut previous = [0usize; 5];
        for _ in 0..n {
            let mut v = [0.0; 5];
            for i in 0..5 {
                v[i] = coords.as_slice()[bits.index(&mut previous[i], count)?];
            }
            // The wire format looks down -Z and has a bottom-left texture origin.
            v[2] = -v[2];
            v[4] = 1.0 - v[4];
            vertices.push(v)?;
        }
        bits.align();
        let lists = bits.count(48)?;
        let mut triangles = AccountedVec::new("spherical_video", false);
        for _ in 0..lists {
            if bits.read(8)? != 0 {
                return Err("Reserved mesh texture ID".into());
            }
            let mode = bits.read(8)?;
            let len = bits.count(width(n))?;
            if mode > 2 || len < 3 || (mode == 0 && len % 3 != 0) {
                return Err("Invalid mesh triangle list".into());
            }
            let mut last = 0;
            let mut pair = [0; 2];
            for i in 0..len {
                let v = bits.index(&mut last, n)?;
                if i >= 2 && (mode != 0 || i % 3 == 2) {
                    let [a, b] = pair;
                    if a != b && a != v && b != v {
                        triangles.push([a, b, v])?;
                    }
                }
                if mode == 2 {
                    if i == 0 {
                        pair[0] = v;
                    }
                    pair[1] = v;
                } else {
                    pair = [pair[1], v];
                }
            }
            bits.align();
        }
        if triangles.is_empty() {
            return Err("Empty projection mesh".into());
        }
        let mut mesh = Self {
            vertices,
            triangles,
            nodes: AccountedVec::new("spherical_video", false),
        };
        mesh.partition(0..mesh.triangles.len())?;
        Ok(mesh)
    }

    // Median splits bound the traversal depth even for coincident geometry.
    fn partition(&mut self, range: std::ops::Range<usize>) -> Result<usize, String> {
        let verts = self.vertices.as_slice();
        let tris = &mut self.triangles.as_mut_slice()[range.clone()];
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for &i in tris.iter().flatten() {
            for a in 0..3 {
                low[a] = low[a].min(verts[i][a]);
                high[a] = high[a].max(verts[i][a]);
            }
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            low,
            high,
            range: range.clone(),
            children: None,
        })?;
        if tris.len() > 8 {
            let axis = (0..3)
                .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
                .unwrap();
            let center = |t: &[usize; 3]| t.iter().map(|&i| verts[i][axis]).sum::<f64>();
            let half = tris.len() / 2;
            tris.select_nth_unstable_by(half, |a, b| center(a).total_cmp(&center(b)));
            let mid = range.start + half;
            let children = [
                self.partition(range.start..mid)?,
                self.partition(mid..range.end)?,
            ];
            self.nodes.as_mut_slice()[id].children = Some(children);
        }
        Ok(id)
    }

    fn trace(&self, id: usize, ray: Point, hit: &mut (f64, Option<(f64, f64)>)) {
        let node = &self.nodes.as_slice()[id];
        let (mut near, mut far) = (0.0_f64, hit.0);
        for a in 0..3 {
            if ray[a] == 0.0 {
                if node.low[a] > 0.0 || node.high[a] < 0.0 {
                    return;
                }
            } else {
                let (u, v) = (node.low[a] / ray[a], node.high[a] / ray[a]);
                near = near.max(u.min(v));
                far = far.min(u.max(v));
                if far < near {
                    return;
                }
            }
        }
        if let Some(children) = node.children {
            for child in children {
                self.trace(child, ray, hit);
            }
            return;
        }
        for triangle in &self.triangles.as_slice()[node.range.clone()] {
            let [a, b, c] = triangle.map(|i| self.vertices.as_slice()[i]);
            let e = sub(xyz(b), xyz(a));
            let f = sub(xyz(c), xyz(a));
            let p = cross(ray, f);
            let det = dot(e, p);
            if det == 0.0 {
                continue;
            }
            let offset = sub([0.0; 3], xyz(a));
            let u = dot(offset, p) / det;
            let q = cross(offset, e);
            let v = dot(ray, q) / det;
            let t = dot(f, q) / det;
            if t > 0.0 && t < hit.0 && u >= -1e-10 && v >= -1e-10 && u + v <= 1.0 + 1e-10 {
                let blend = |i: usize| a[i] * (1.0 - u - v) + b[i] * u + c[i] * v;
                *hit = (t, Some((blend(3), blend(4))));
            }
        }
    }

    pub fn point(&self, ray: Point) -> Option<(f64, f64)> {
        let mut hit = (f64::INFINITY, None);
        self.trace(0, ray, &mut hit);
        hit.1
    }
}

pub fn decode(data: &[u8]) -> Result<Vec<Mesh>, String> {
    let encoded = data.get(4..).ok_or("Missing mesh checksum")?;
    if image_io::crc32(encoded).to_be_bytes() != data[..4] {
        return Err("Invalid mesh checksum".into());
    }
    let payload = encoded.get(4..).ok_or("Missing mesh encoding")?;
    let expanded;
    let raw = match &encoded[..4] {
        b"raw " => payload,
        b"dfl8" => {
            expanded = image_io::inflate_raw(payload, None)?;
            expanded.as_slice()
        }
        _ => return Err("Unsupported projection mesh encoding".into()),
    };
    let mut meshes = Vec::new();
    for (code, body) in metadata::boxes(raw) {
        if code == b"mesh" {
            if meshes.len() == 2 {
                return Err("Too many projection meshes".into());
            }
            meshes.push(Mesh::parse(body)?);
        }
    }
    if meshes.is_empty() {
        return Err("Missing projection mesh".into());
    }
    Ok(meshes)
}

fn delta(out: &mut Vec<u8>, bit: &mut usize, prev: &mut i32, index: i32, count: usize) {
    let diff = index - *prev;
    *prev = index;
    let value = ((diff << 1) ^ (diff >> 31)) as u32;
    for i in (0..width(count)).rev() {
        if *bit == 0 {
            out.push(0);
        }
        *out.last_mut().unwrap() |= (((value >> i) & 1) as u8) << (7 - *bit);
        *bit = (*bit + 1) % 8;
    }
}

/// A closed cube with independent UV seams, two inward-facing triangles per face.
fn cube_mesh(area: [f64; 4]) -> Vec<u8> {
    let [left, bottom, width, height] = area;
    let mut coordinates = Vec::new();
    let mut vertices = Vec::new();
    for face in 0..6 {
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            let [x, y, z] = projection::cube_face(face, u * 2.0 - 1.0, v * 2.0 - 1.0);
            vertices.push(
                [
                    x,
                    y,
                    -z,
                    left + width * ((face % 3) as f64 + u) / 3.0,
                    bottom + height * (1.0 - ((face / 3) as f64 + v) / 2.0),
                ]
                .map(|value| {
                    let f = value as f32;
                    if !coordinates.contains(&f) {
                        coordinates.push(f);
                    }
                    coordinates.iter().position(|&n| n == f).unwrap() as i32
                }),
            );
        }
    }
    let mut data = (coordinates.len() as u32).to_be_bytes().to_vec();
    for value in &coordinates {
        data.extend(value.to_be_bytes());
    }
    data.extend((vertices.len() as u32).to_be_bytes());
    let mut prev = [0; 5];
    let mut bit = 0;
    for vertex in &vertices {
        for i in 0..5 {
            delta(
                &mut data,
                &mut bit,
                &mut prev[i],
                vertex[i],
                coordinates.len(),
            );
        }
    }
    data.extend(1u32.to_be_bytes());
    data.extend([0, 0]);
    data.extend(36u32.to_be_bytes());
    bit = 0;
    let mut last = 0;
    for face in 0..6 {
        for corner in [0, 2, 1, 0, 3, 2] {
            delta(
                &mut data,
                &mut bit,
                &mut last,
                face * 4 + corner,
                vertices.len(),
            );
        }
    }
    metadata::atom(b"mesh", &data)
}

pub fn encode(eyes: Option<[[f64; 4]; 2]>) -> Vec<u8> {
    let mut encoded = b"raw ".to_vec();
    if let Some(areas) = eyes {
        for area in areas {
            encoded.extend(cube_mesh(area));
        }
    } else {
        encoded.extend(cube_mesh([0.0, 0.0, 1.0, 1.0]));
    }
    let mut out = image_io::crc32(&encoded).to_be_bytes().to_vec();
    out.extend(encoded);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_triangle_coordinates_and_compressed_mesh() {
        // Hand-packed signed deltas for one triangle on the front plane.
        // Texture (0,0) is the bottom left. No encoder is used to build it.
        let mut bytes = 3u32.to_be_bytes().to_vec();
        for n in [-1.0f32, 0.0, 1.0] {
            bytes.extend(n.to_be_bytes());
        }
        bytes.extend(3u32.to_be_bytes());
        bytes.extend([0x00, 0x25, 0x00, 0x41, 0xc0, 0x50]);
        bytes.extend(1u32.to_be_bytes());
        bytes.extend([0, 0, 0, 0, 0, 3, 0x09, 0]);
        for mode in 0..=2 {
            let at = bytes.len() - 7;
            bytes[at] = mode;
            let mut raw = ((bytes.len() + 8) as u32).to_be_bytes().to_vec();
            raw.extend(b"mesh");
            raw.extend(&bytes);
            let len = raw.len() as u16;
            let mut compressed = b"dfl8\x01".to_vec();
            compressed.extend(len.to_le_bytes());
            compressed.extend((!len).to_le_bytes());
            compressed.extend(raw);
            let mut packet = image_io::crc32(&compressed).to_be_bytes().to_vec();
            packet.extend(compressed);
            let mesh = decode(&packet).unwrap();
            assert_eq!(mesh[0].point([-0.5, -0.5, 1.0]), Some((0.25, 0.75)));
            assert_eq!(mesh[0].point([0.5, 0.5, 1.0]), None);
            assert_eq!(mesh[0].point([0.0, 0.0, -1.0]), None);
        }
    }

    #[test]
    fn cube_face_orientation_and_exported_mesh_agree() {
        let mesh = decode(&encode(None)).unwrap();
        for (face, ray) in [
            [1., 0., 0.],
            [-1., 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ]
        .into_iter()
        .enumerate()
        {
            let u = ((face % 3) as f64 + 0.5) / 3.0;
            let v = ((face / 3) as f64 + 0.5) / 2.0;
            assert_eq!(projection::cube_direction(u, v), ray);
            let (s, t) = mesh[0].point(ray).unwrap();
            assert!((s - u).abs() < 1e-6 && (t - v).abs() < 1e-6);
        }
        assert!(projection::cube_direction(5.0 / 6.0, 0.0)[2] > 0.0);
        assert!(projection::cube_direction(1.0 / 6.0, 0.5)[2] < 0.0);
    }
}
