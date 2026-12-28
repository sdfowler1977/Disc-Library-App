//! The playback metadata a spherical picture carries: the projection it is
//! laid out in, how a stereo pair is packed, and the settings the picture
//! was built with.

use super::projection::{Projection, StereoLayout};

/// The playback metadata of a spherical picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SphericalMeta {
    /// The projection the picture is laid out in.
    pub projection: Projection,
    /// How a stereo pair is packed.
    pub stereo: StereoLayout,
    /// Whether each eye sits at half the size of its slot.
    pub stereo_half: bool,
    /// Whether the eyes are packed in reverse order.
    pub swapped_eyes: bool,
}

impl SphericalMeta {
    /// The metadata of the given settings.
    pub fn new(
        projection: Projection,
        stereo: StereoLayout,
        stereo_half: bool,
        swapped_eyes: bool,
    ) -> SphericalMeta {
        SphericalMeta {
            projection,
            stereo,
            stereo_half,
            swapped_eyes,
        }
    }
}

use super::{mesh, projection};
use crate::media_pipeline::mp4;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(super) fn atom(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = ((data.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend(tag);
    out.extend(data);
    out
}
fn full(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
    atom(tag, &[&[0; 4][..], data].concat())
}

pub fn visual_boxes(meta: &SphericalMeta, width: usize, height: usize) -> Vec<u8> {
    let custom_mesh = meta.projection == Projection::Mesh
        && meta.stereo.is_stereo()
        && (meta.stereo_half || meta.swapped_eyes);
    let mode = match (meta.stereo, meta.swapped_eyes) {
        _ if custom_mesh => 3,
        (StereoLayout::Monoscopic, _) => 0,
        (StereoLayout::TopBottom, false) => 1,
        (StereoLayout::SideBySide, false) => 2,
        (StereoLayout::SideBySide, true) => 4,
        (StereoLayout::TopBottom, true) => 3,
    };
    let mut out = full(b"st3d", &[mode]);
    let mut sphere = full(b"svhd", b"Spherical video\0");
    let mut proj = full(b"prhd", &[0; 12]);
    proj.extend(match meta.projection {
        Projection::Equirectangular => full(b"equi", &[0; 16]),
        Projection::HalfEquirectangular => {
            let mut bounds = [0; 16];
            bounds[8] = 0x40;
            bounds[12] = 0x40;
            full(b"equi", &bounds)
        }
        Projection::Cubemap => full(b"cbmp", &[0; 8]),
        Projection::Mesh => {
            let areas = custom_mesh.then(|| {
                [false, true].map(|right| {
                    let rect = projection::EyeRect::of(
                        width,
                        height,
                        meta.stereo,
                        meta.stereo_half,
                        right ^ meta.swapped_eyes,
                    );
                    [
                        rect.x as f64 / width as f64,
                        (height - rect.y - rect.height) as f64 / height as f64,
                        rect.width as f64 / width as f64,
                        rect.height as f64 / height as f64,
                    ]
                })
            });
            full(b"mshp", &mesh::encode(areas))
        }
    });
    sphere.extend(atom(b"proj", &proj));
    out.extend(atom(b"sv3d", &sphere));
    out
}

/// Optional editing information. Projection and standard stereo playback
/// never depend on an XMP reader.
pub fn build_xmp(meta: &SphericalMeta) -> String {
    format!(
        r#"<?xpacket begin=""?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:sv="urn:spherical:sv" sv:projection="{}" sv:layout="{}" sv:stereo_half="{}" sv:swapped_eyes="{}"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>"#,
        meta.projection.name(),
        meta.stereo.name(),
        meta.stereo_half,
        meta.swapped_eyes
    )
}

fn xmp_layout(bytes: &[u8]) -> Option<SphericalMeta> {
    let xml = std::str::from_utf8(bytes).ok()?;
    let attr = |name: &str| {
        let rest = xml.split_once(&format!(" {name}="))?.1;
        let q = rest.chars().next()?;
        if !matches!(q, '\'' | '"') {
            return None;
        }
        Some(rest[1..].split_once(q)?.0)
    };
    Some(SphericalMeta::new(
        Projection::parse(attr("sv:projection").or_else(|| attr("gpano:proj"))?).ok()?,
        StereoLayout::parse(attr("sv:layout").or_else(|| attr("gpano:layout"))?).ok()?,
        attr("sv:stereo_half") == Some("true"),
        attr("sv:swapped_eyes") == Some("true"),
    ))
}

pub(super) fn boxes(mut bytes: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let tag = bytes.get(4..8)?;
        let (header, len) = match u32::from_be_bytes(bytes[..4].try_into().ok()?) {
            0 => (8, bytes.len()),
            1 => (
                16,
                usize::try_from(u64::from_be_bytes(bytes.get(8..16)?.try_into().ok()?)).ok()?,
            ),
            n => (8, n as usize),
        };
        let body = bytes.get(header..len)?;
        bytes = &bytes[len..];
        Some((tag, body))
    })
}
fn child<'a>(bytes: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(bytes)
        .find(|(code, _)| *code == tag)
        .map(|(_, body)| body)
}
fn payload(body: &[u8]) -> Result<&[u8], String> {
    body.strip_prefix(&[0; 4])
        .ok_or_else(|| "Invalid spherical box version or flags".into())
}
fn word(bytes: &[u8], i: usize) -> Result<u32, String> {
    Ok(u32::from_be_bytes(
        bytes
            .get(i..i + 4)
            .ok_or("Truncated projection data")?
            .try_into()
            .unwrap(),
    ))
}

// Earlier exports used a malformed 23-byte iloc body. Only recognize that
// exact layout, in the metadata container, and validate the extent on read.
fn xmp_extent(movie: &[u8]) -> Option<(u64, u64)> {
    let meta = child(child(movie, b"udta")?, b"meta")?.get(4..)?;
    let infe = child(child(meta, b"iinf")?.get(6..)?, b"infe")?;
    if infe.get(8..12)? != b"mime" {
        return None;
    }
    let loc = child(meta, b"iloc")?;
    if loc.len() == 30 && loc[..14] == [0, 0, 0, 0, 0x88, 0, 0, 1, 0, 1, 0, 0, 0, 1] {
        Some((
            u64::from_be_bytes(loc[14..22].try_into().ok()?),
            u64::from_be_bytes(loc[22..].try_into().ok()?),
        ))
    } else if loc.len() == 23 && loc[..11] == [0, 0, 0, 0, 8, 0x40, 1, 0, 1, 0, 1] {
        Some((
            u64::from_be_bytes(loc[11..19].try_into().ok()?),
            u64::from(word(loc, 19).ok()?),
        ))
    } else {
        None
    }
}

pub struct Mapping {
    pub layout: SphericalMeta,
    pub pose: [f64; 3],
    pub bounds: [f64; 4],
    pub padding: u32,
    pub meshes: Vec<mesh::Mesh>,
}

impl Mapping {
    pub fn new(layout: SphericalMeta) -> Self {
        Self {
            layout,
            pose: [0.0; 3],
            bounds: [0.0; 4],
            padding: 0,
            meshes: Vec::new(),
        }
    }

    pub fn wraps(&self) -> bool {
        self.layout.projection == Projection::Equirectangular && self.bounds[2..] == [0.0, 0.0]
    }

    pub fn point(&self, mut ray: [f64; 3], right: bool, w: usize, h: usize) -> Option<(f64, f64)> {
        if self.pose != [0.0; 3] {
            // Invert the intrinsic yaw, pitch and roll of the projection,
            // reflecting Z to the editor's positive-forward coordinate system.
            ray = projection::rotate_about(ray, [0.0, 1.0, 0.0], self.pose[0]);
            ray = projection::rotate_about(ray, [1.0, 0.0, 0.0], self.pose[1]);
            ray = projection::rotate_roll(ray, self.pose[2]);
        }
        if !self.meshes.is_empty() {
            return self.meshes[usize::from(right && self.meshes.len() == 2)].point(ray);
        }
        if self.layout.projection == Projection::Cubemap {
            let p = f64::from(self.padding);
            return Some(projection::cube_point(
                ray,
                [p * 3.0 / w as f64, p * 2.0 / h as f64],
            ));
        }
        let (u, v) = self.layout.projection.point_of(ray)?;
        let [t, b, l, r] = self.bounds;
        let (u, v) = ((u - l) / (1.0 - l - r), (v - t) / (1.0 - t - b));
        ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some((u, v))
    }
}

fn visual(entry: &[u8], sphere: &[u8], aux: Option<SphericalMeta>) -> Result<Mapping, String> {
    let header = payload(child(sphere, b"svhd").ok_or("Missing spherical header")?)?;
    if !header.contains(&0) {
        return Err("Unterminated spherical header".into());
    }
    let proj = child(sphere, b"proj").ok_or("Missing projection")?;
    let pose = payload(child(proj, b"prhd").ok_or("Missing projection header")?)?;
    let mode = match child(entry, b"st3d") {
        Some(body) => *payload(body)?.first().ok_or("Missing stereo mode")?,
        None => 0,
    };
    let stereo = match mode {
        0 => StereoLayout::Monoscopic,
        1 => StereoLayout::TopBottom,
        2 | 4 => StereoLayout::SideBySide,
        3 => aux.map_or(StereoLayout::SideBySide, |a| a.stereo),
        _ => return Err("Unknown stereo mode".into()),
    };
    let mut map = Mapping::new(SphericalMeta::new(
        Projection::Equirectangular,
        stereo,
        aux.is_some_and(|a| a.stereo_half),
        mode == 4 || (mode == 3 && aux.is_some_and(|a| a.swapped_eyes)),
    ));
    for i in 0..3 {
        map.pose[i] = f64::from(word(pose, i * 4)? as i32) / 65536.0;
    }
    let mut kinds = boxes(proj).filter(|(code, _)| matches!(*code, b"equi" | b"cbmp" | b"mshp"));
    let (tag, body) = kinds
        .next()
        .ok_or("Missing or unsupported projection data")?;
    if kinds.next().is_some() {
        return Err("Conflicting spherical projections".into());
    }
    let data = payload(body)?;
    match tag {
        b"equi" => {
            for i in 0..4 {
                map.bounds[i] = f64::from(word(data, 4 * i)?) / 4294967296.0;
            }
            let [t, b, l, r] = map.bounds;
            if t + b >= 1.0 || l + r >= 1.0 {
                return Err("Empty spherical projection bounds".into());
            }
            if map.bounds == [0.0, 0.0, 0.25, 0.25] {
                map.layout.projection = Projection::HalfEquirectangular;
                map.bounds = [0.0; 4];
            }
        }
        b"cbmp" => {
            if word(data, 0)? != 0 {
                return Err("Unknown cubemap layout".into());
            }
            map.padding = word(data, 4)?;
            map.layout.projection = Projection::Cubemap;
        }
        _ => {
            map.layout.projection = Projection::Mesh;
            map.meshes = mesh::decode(data)?;
            if (map.meshes.len() == 2) != (mode == 3) {
                return Err("Mesh count does not match stereo mode".into());
            }
        }
    }
    if mode == 3 && map.meshes.len() != 2 && aux.is_none() {
        return Err("Missing custom stereo layout".into());
    }
    Ok(map)
}

fn parse(movie: &[u8], aux: Option<SphericalMeta>) -> Result<Option<Mapping>, String> {
    for (_, track) in boxes(movie).filter(|(tag, _)| *tag == b"trak") {
        let Some(media) = child(track, b"mdia") else {
            continue;
        };
        if child(media, b"hdlr").and_then(|h| h.get(8..12)) != Some(b"vide") {
            continue;
        }
        let entry = child(media, b"minf")
            .and_then(|m| child(m, b"stbl"))
            .and_then(|s| child(s, b"stsd"))
            .and_then(|sd| sd.get(8..))
            .and_then(|entries| boxes(entries).next())
            .and_then(|(_, e)| e.get(78..));
        if let Some(entry) = entry {
            if let Some(sphere) = child(entry, b"sv3d") {
                return visual(entry, sphere, aux).map(Some);
            }
        }
        for (_, uuid) in boxes(track).filter(|(tag, _)| *tag == b"uuid") {
            if let Some(xml) = uuid.strip_prefix(&[
                0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52,
                0x1f, 0xdd,
            ]) {
                let text = std::str::from_utf8(xml).map_err(|_| "Invalid spherical XML")?;
                let field = |name: &str| {
                    text.split_once(&format!(":{name}>"))?
                        .1
                        .split('<')
                        .next()
                        .map(str::trim)
                };
                if field("Spherical").is_some_and(|s| s.eq_ignore_ascii_case("true"))
                    && field("ProjectionType") == Some("equirectangular")
                {
                    let stereo = match field("StereoMode") {
                        Some("left-right") => StereoLayout::SideBySide,
                        Some("top-bottom") => StereoLayout::TopBottom,
                        _ => StereoLayout::Monoscopic,
                    };
                    return Ok(Some(Mapping::new(SphericalMeta::new(
                        Projection::Equirectangular,
                        stereo,
                        false,
                        false,
                    ))));
                }
            }
        }
        break;
    }
    Ok(aux.map(Mapping::new))
}

pub fn read(path: &Path) -> Result<Option<Mapping>, String> {
    let movie = match mp4::top_level_box_budgeted(path, b"moov", false) {
        Ok(m) => m,
        Err(e) if e == "Not an MP4 file" => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut aux = None;
    if let Some((offset, len)) = xmp_extent(movie.as_slice()) {
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        if offset
            .checked_add(len)
            .is_some_and(|end| file.metadata().is_ok_and(|m| end <= m.len()))
        {
            let size = usize::try_from(len).map_err(|_| "Invalid XMP size")?;
            let _lease = crate::memory_budget::BudgetLease::reserve("spherical_video", len, false)?;
            let mut buf = super::zeroed(size)?;
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.read_exact(&mut buf))
                .map_err(|e| e.to_string())?;
            aux = xmp_layout(&buf);
        }
    }
    parse(movie.as_slice(), aux)
}

#[cfg(test)]
pub fn read_spherical_meta(bytes: &[u8]) -> Option<SphericalMeta> {
    let movie = child(bytes, b"moov")?;
    let aux = xmp_extent(movie).and_then(|(offset, len)| {
        xmp_layout(bytes.get(offset as usize..offset.checked_add(len)? as usize)?)
    });
    parse(movie, aux).ok().flatten().map(|m| m.layout)
}
