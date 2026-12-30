//! SMPTE ST 268-2 fields 85–87. XMP carries only image colour properties.
//! The packet is always UTF-8, including in a little-endian file.

use super::{Endianness, HdrExtended, HDR_HEADER_SIZE};
use crate::library_export::{parse_xml, XmlNode};

const DESCRIPTOR_BYTES: usize = 128;
const PREFIX_BYTES: usize = DESCRIPTOR_BYTES + 4;
const XY_SCALE: f64 = 50_000.0;
const LUMINANCE_SCALE: f64 = 10_000.0;

fn valid_xy(x: f64, y: f64) -> bool {
    (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y) && x + y <= 1.0 + f64::from(f32::EPSILON)
}

impl HdrExtended {
    /// Zero peak denotes light-level signalling without a mastering display.
    pub fn light_levels() -> Self {
        Self {
            mastering_luminance: 0.0,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        for xy in self
            .mastering_primaries
            .chunks_exact(2)
            .chain(std::iter::once(&self.mastering_white_point[..]))
        {
            if !valid_xy(f64::from(xy[0]), f64::from(xy[1])) {
                return Err("invalid DPX mastering chromaticity coordinates".into());
            }
        }
        if self.mastering_luminance == 0.0
            && self.mastering_min_luminance == 0.0
            && (self.max_content_light_level != 0 || self.max_frame_average_light_level != 0)
        {
            return Ok(());
        }
        let min = (self.mastering_min_luminance * LUMINANCE_SCALE).round();
        let max = (self.mastering_luminance * LUMINANCE_SCALE).round();
        if !(self.mastering_min_luminance >= 0.0 && min < max && max <= f64::from(u32::MAX)) {
            return Err("invalid DPX mastering luminance range".into());
        }
        Ok(())
    }
}

pub(super) fn write(
    section: &mut [u8],
    data: &HdrExtended,
    endian: Endianness,
) -> Result<(), String> {
    data.validate()?;
    let xy = |v: f32| (f64::from(v) * XY_SCALE).round() as u32;
    let [rx, ry, gx, gy, bx, by] = data.mastering_primaries.map(xy);
    let [wx, wy] = data.mastering_white_point.map(xy);
    let min = (data.mastering_min_luminance * LUMINANCE_SCALE).round() as u32;
    let max = (data.mastering_luminance * LUMINANCE_SCALE).round() as u32;
    let cll = data.max_content_light_level;
    let fall = data.max_frame_average_light_level;
    let mut properties = String::new();
    if max != 0 {
        properties.push_str(&format!(r#"<r1:MasteringDisplayMaximumLuminance>{max}</r1:MasteringDisplayMaximumLuminance>
<r1:MasteringDisplayMinimumLuminance>{min}</r1:MasteringDisplayMinimumLuminance>
<r1:MasteringDisplayWhitePointChromaticity><r2:X>{wx}</r2:X><r2:Y>{wy}</r2:Y></r1:MasteringDisplayWhitePointChromaticity>
<r1:MasteringDisplayPrimaries>
<r2:ColorPrimary><r2:X>{rx}</r2:X><r2:Y>{ry}</r2:Y></r2:ColorPrimary>
<r2:ColorPrimary><r2:X>{gx}</r2:X><r2:Y>{gy}</r2:Y></r2:ColorPrimary>
<r2:ColorPrimary><r2:X>{bx}</r2:X><r2:Y>{by}</r2:Y></r2:ColorPrimary>
</r1:MasteringDisplayPrimaries>
"#));
    }
    if cll != 0 {
        properties.push_str(&format!(
            "<r1:MaximumContentLightLevel>{cll}</r1:MaximumContentLightLevel>"
        ));
    }
    if fall != 0 {
        properties.push_str(&format!(
            "<r1:MaximumFrameAverageLightLevel>{fall}</r1:MaximumFrameAverageLightLevel>"
        ));
    }
    let packet = format!(
        r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:r0="http://www.smpte-ra.org/reg/395/2014/13/1/aaf"
 xmlns:r1="http://www.smpte-ra.org/reg/335/2012/" xmlns:r2="http://www.smpte-ra.org/reg/2003/2012/">
<r0:RGBADescriptor>{properties}</r0:RGBADescriptor>
</rdf:Description></rdf:RDF>"#
    );
    let body = section
        .get_mut(PREFIX_BYTES..PREFIX_BYTES + packet.len())
        .ok_or("insufficient DPX metadata space")?;
    body.copy_from_slice(packet.as_bytes());
    section[..3].copy_from_slice(b"XMP");
    endian.put_word(section, DESCRIPTOR_BYTES, packet.len() as u32);
    Ok(())
}

fn local_name(node: &XmlNode) -> &str {
    node.name.rsplit(':').next().unwrap_or_default()
}

fn element<'a>(node: &'a XmlNode, name: &str) -> Option<&'a XmlNode> {
    if local_name(node) == name {
        Some(node)
    } else {
        node.children.iter().find_map(|child| element(child, name))
    }
}

fn number(node: &XmlNode, name: &str) -> Result<u32, String> {
    element(node, name)
        .and_then(|n| n.text.trim().parse().ok())
        .ok_or_else(|| format!("invalid DPX XMP {name}"))
}

fn coordinates(node: &XmlNode) -> Result<[f32; 2], String> {
    let x = f64::from(number(node, "X")?) / XY_SCALE;
    let y = f64::from(number(node, "Y")?) / XY_SCALE;
    if !valid_xy(x, y) {
        return Err("invalid DPX XMP chromaticity".into());
    }
    Ok([x as f32, y as f32])
}

fn read_packet(packet: &[u8]) -> Result<Option<HdrExtended>, String> {
    let root = parse_xml(packet).map_err(|e| format!("invalid DPX XMP packet: {e}"))?;
    let primaries = element(&root, "MasteringDisplayPrimaries");
    let white = element(&root, "MasteringDisplayWhitePointChromaticity");
    let maximum = "MasteringDisplayMaximumLuminance";
    let minimum = "MasteringDisplayMinimumLuminance";
    let cll = "MaximumContentLightLevel";
    let fall = "MaximumFrameAverageLightLevel";
    if primaries.is_none()
        && white.is_none()
        && [maximum, minimum, cll, fall]
            .iter()
            .all(|name| element(&root, name).is_none())
    {
        return Ok(None);
    }
    let mut data = HdrExtended::light_levels();
    if let Some(rgb) = primaries {
        let mut entries = rgb
            .children
            .iter()
            .filter(|n| local_name(n) == "ColorPrimary");
        for pair in data.mastering_primaries.chunks_exact_mut(2) {
            pair.copy_from_slice(&coordinates(
                entries.next().ok_or("missing DPX XMP primary")?,
            )?);
        }
        if entries.next().is_some() {
            return Err("too many DPX XMP primaries".into());
        }
    }
    if let Some(point) = white {
        data.mastering_white_point = coordinates(point)?;
    }
    if element(&root, maximum).is_some() {
        data.mastering_luminance = f64::from(number(&root, maximum)?) / LUMINANCE_SCALE;
    }
    if element(&root, minimum).is_some() {
        data.mastering_min_luminance = f64::from(number(&root, minimum)?) / LUMINANCE_SCALE;
    }
    let light = |name| -> Result<u16, String> {
        if element(&root, name).is_none() {
            return Ok(0);
        }
        u16::try_from(number(&root, name)?).map_err(|_| format!("invalid DPX XMP {name}"))
    };
    data.max_content_light_level = light(cll)?;
    data.max_frame_average_light_level = light(fall)?;
    data.validate()?;
    Ok(Some(data))
}

/// Fields 85–87 can precede or follow the image. Check both boundaries
/// before interpreting the descriptor or allocating for the XML document.
pub(super) fn read(
    bytes: &[u8],
    start: usize,
    raster: std::ops::Range<usize>,
    endian: Endianness,
) -> Result<Option<HdrExtended>, String> {
    let section = bytes
        .get(start..)
        .filter(|s| start >= HDR_HEADER_SIZE && s.len() >= PREFIX_BYTES)
        .ok_or("invalid DPX metadata offset")?;
    let len = endian.word(section, DESCRIPTOR_BYTES) as usize;
    let end = PREFIX_BYTES
        .checked_add(len)
        .filter(|&end| end <= section.len())
        .ok_or("truncated DPX metadata")?;
    if start < raster.end && start + end > raster.start {
        return Err("DPX metadata overlaps image data".into());
    }
    let descriptor = section[..DESCRIPTOR_BYTES]
        .split(|&b| b == 0)
        .next()
        .unwrap_or_default();
    match descriptor {
        b"XMP" => read_packet(&section[PREFIX_BYTES..end]),
        _ => Ok(None),
    }
}
