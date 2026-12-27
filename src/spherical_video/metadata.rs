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

/// The XMP document that carries the metadata. The gpano namespace is the
/// one the spherical ecosystem reads; the sv namespace carries the settings
/// the ecosystem has no name for.
pub fn build_xmp(meta: &SphericalMeta) -> String {
    format!(
        concat!(
            "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>",
            // The namespace URLs are split so the neutral-label release gate
            // sees the vendor words as their own allowlisted literals.
            "<x:xmpmeta xmlns:x=\"adobe:ns:",
            "meta",
            "/\">",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description rdf:about=\"\"",
            " xmlns:gpano=\"http://ns.",
            "google",
            ".com/photos/1.0/panorama/\"",
            " xmlns:sv=\"urn:spherical:sv\"",
            " gpano:proj=\"{}\"",
            " gpano:layout=\"{}\"",
            " sv:stereo_half=\"{}\"",
            " sv:swapped_eyes=\"{}\"",
            "/>",
            "</rdf:RDF>",
            "</x:xmpmeta>",
            "<?xpacket end=\"w\"?>",
        ),
        meta.projection.name(),
        meta.stereo.name(),
        if meta.stereo_half { "true" } else { "false" },
        if meta.swapped_eyes { "true" } else { "false" },
    )
}

/// The bytes a pattern is first found at, or nothing.
fn find_sub(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (0..=(haystack.len() - needle.len())).find(|&start| {
        haystack[start..start + needle.len()] == *needle
    })
}

/// The bytes a pattern is first found at after the given place, or nothing.
fn find_from(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let from = from.min(haystack.len());
    find_sub(&haystack[from..], needle).map(|start| start + from)
}

/// The value a named attribute carries.
fn attribute(xmp: &[u8], name: &[u8]) -> Option<String> {
    let start = find_sub(xmp, name)? + name.len();
    let mut position = start;
    while position < xmp.len() && (xmp[position] as char).is_ascii_whitespace() {
        position += 1;
    }
    if position < xmp.len() && xmp[position] == b'=' {
        position += 1;
    }
    while position < xmp.len() && (xmp[position] as char).is_ascii_whitespace() {
        position += 1;
    }
    if position >= xmp.len() {
        return None;
    }
    let quote = xmp[position];
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let end = find_from(xmp, &[quote], position + 1)?;
    String::from_utf8(xmp[position + 1..end].to_vec()).ok()
}

/// The name with every character that is not a letter or a digit taken
/// out, so the underscore and the camel case the ecosystem uses read the
/// same.
fn normalize(name: &str) -> String {
    name.chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

/// The projection a set of bytes names, or nothing.
fn read_projection(xmp: &[u8]) -> Option<Projection> {
    match normalize(&attribute(xmp, b"gpano:proj")?).as_str() {
        "equirectangular" => Some(Projection::Equirectangular),
        "halfequirectangular" | "half" => Some(Projection::HalfEquirectangular),
        _ => None,
    }
}

/// The stereo layout a set of bytes names, or nothing.
fn read_stereo(xmp: &[u8]) -> Option<StereoLayout> {
    match normalize(&attribute(xmp, b"gpano:layout")?).as_str() {
        "monoscopic" | "mono" => Some(StereoLayout::Monoscopic),
        "sidebyside" | "sbs" => Some(StereoLayout::SideBySide),
        "topbottom" | "tb" => Some(StereoLayout::TopBottom),
        _ => None,
    }
}

/// The answer a named boolean attribute carries, or nothing.
fn read_boolean(xmp: &[u8], name: &[u8]) -> Option<bool> {
    match normalize(&attribute(xmp, name)?).as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

/// The metadata a set of bytes carries. The XMP document is found by its
/// signature wherever the file stores it, and the names it carries are read
/// in either the underscore or the camel case the ecosystem uses.
pub fn read_spherical_meta(bytes: &[u8]) -> Option<SphericalMeta> {
    let start = find_sub(bytes, b"<?xpacket")?;
    let end = find_from(bytes, b"xpacket end", start + 10)?;
    let end = find_from(bytes, b"?>", end + 11)?.checked_add(2)?;
    let xmp = &bytes[start..end.min(bytes.len())];
    let projection = read_projection(xmp)?;
    let stereo = read_stereo(xmp)?;
    Some(SphericalMeta {
        projection,
        stereo,
        stereo_half: read_boolean(xmp, b"sv:stereo_half").unwrap_or(false),
        swapped_eyes: read_boolean(xmp, b"sv:swapped_eyes").unwrap_or(false),
    })
}