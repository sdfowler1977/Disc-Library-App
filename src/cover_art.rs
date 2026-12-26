//! The picture a tagged track carries, and the container forms that picture
//! takes in MP3, FLAC, M4A and Ogg.
//!
//! The four containers carry one picture in four different forms: an ID3
//! `APIC` frame, a FLAC `PICTURE` metadata block, an MP4 `covr` item and an
//! Ogg `METADATA_BLOCK_PICTURE` comment. The picture is named from its own
//! bytes rather than from the name of the file it was read from, so an image
//! that lies about its type is refused instead of being written under the
//! wrong label.

use std::path::Path;

/// The MIME name of a JPEG picture.
pub const JPEG_MIME: &str = "image/jpeg";
/// The MIME name of a PNG picture.
pub const PNG_MIME: &str = "image/png";

/// A picture a tagged track carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverArt {
    /// The image bytes, exactly as they were read.
    pub data: Vec<u8>,
    /// The image type, named from the bytes.
    pub mime: String,
}

impl CoverArt {
    /// Read a picture from a file and name its type from the bytes.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|error| format!("Cannot read the cover image {}: {error}", path.display()))?;
        Self::from_bytes(data)
    }

    /// Build a picture from bytes and name its type from them.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        let mime = detect_mime(&data)?;
        Ok(Self {
            data,
            mime: mime.to_owned(),
        })
    }

    /// The image type.
    pub fn mime(&self) -> &str {
        &self.mime
    }

    /// The width and height of the picture in pixels, and its colour depth
    /// in bits per pixel.
    ///
    /// A picture whose header does not state a size reports zero, which is
    /// the size the FLAC picture block allows.
    pub fn dimensions(&self) -> (u32, u32, u32) {
        image_dimensions(&self.data, &self.mime)
    }
}

/// Name the image type of some bytes.
///
/// Only the two types the four containers agree on are accepted: JPEG and
/// PNG. A picture of any other type is refused with the type that was found,
/// because a container that mislabels its artwork plays as a broken picture
/// rather than as the picture it carries.
pub fn detect_mime(data: &[u8]) -> Result<&'static str, String> {
    if data.len() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
        return Ok(JPEG_MIME);
    }
    if data.len() >= 8 && data[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Ok(PNG_MIME);
    }
    Err(format!(
        "The cover image is not a JPEG or PNG picture ({} bytes)",
        data.len()
    ))
}

/// The width and height of a picture in pixels and its colour depth in bits.
///
/// The size is read from the picture's own header: the `IHDR` chunk of a PNG
/// and the frame header of a JPEG. A picture whose header cannot be read
/// reports zero for every value.
fn image_dimensions(data: &[u8], mime: &str) -> (u32, u32, u32) {
    match mime {
        PNG_MIME => png_dimensions(data),
        JPEG_MIME => jpeg_dimensions(data),
        _ => (0, 0, 0),
    }
}

/// The width, height and colour depth of a PNG picture.
fn png_dimensions(data: &[u8]) -> (u32, u32, u32) {
    // The IHDR chunk is the first one: eight bytes of signature, then the
    // chunk length and name, then the width, the height, the bit depth and
    // the colour type.
    if data.len() < 26 || &data[12..16] != b"IHDR" {
        return (0, 0, 0);
    }
    let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
    let bit_depth = u32::from(data[24]);
    let channels = match data[25] {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => 0,
    };
    (width, height, bit_depth * channels)
}

/// The width, height and colour depth of a JPEG picture.
fn jpeg_dimensions(data: &[u8]) -> (u32, u32, u32) {
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker = data[pos + 1];
        pos += 2;
        // A stand-alone marker carries no length.
        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if marker == 0xFF {
            pos -= 1;
            continue;
        }
        // Start of Scan marks the beginning of entropy-coded image data.
        if marker == 0xDA {
            break;
        }
        if pos + 2 > data.len() {
            break;
        }
        let length = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        if length < 2 {
            break;
        }
        let is_frame = matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
        if is_frame {
            if pos + 8 > data.len() {
                break;
            }
            let precision = u32::from(data[pos + 2]);
            let height = u32::from(u16::from_be_bytes([data[pos + 3], data[pos + 4]]));
            let width = u32::from(u16::from_be_bytes([data[pos + 5], data[pos + 6]]));
            let components = u32::from(data[pos + 7]);
            return (width, height, precision * components);
        }
        pos += length;
    }
    (0, 0, 0)
}

/// The ID3 `APIC` frame payload: the text encoding, the MIME name of the
/// picture, the kind of picture and the image bytes.
///
/// The description is empty, so the frame carries nothing a player would
/// have to translate.
pub fn id3_apic_payload(art: &CoverArt) -> Vec<u8> {
    let mut payload = Vec::with_capacity(art.data.len() + art.mime.len() + 8);
    payload.push(0x00); // ISO-8859-1 text encoding
    payload.extend_from_slice(art.mime.as_bytes());
    payload.push(0x00); // end of the MIME name
    payload.push(0x03); // front cover
    payload.push(0x00); // empty description
    payload.extend_from_slice(&art.data);
    payload
}

/// The FLAC `PICTURE` metadata block body: the kind of picture, the MIME
/// name, the description, the size of the picture and the image bytes.
///
/// The description is empty, which is the form the FLAC picture block allows.
pub fn flac_picture_block(art: &CoverArt) -> Vec<u8> {
    let (width, height, depth) = art.dimensions();
    let mut body = Vec::with_capacity(art.data.len() + art.mime.len() + 40);
    body.extend_from_slice(&3u32.to_be_bytes()); // front cover
    body.extend_from_slice(&(art.mime.len() as u32).to_be_bytes());
    body.extend_from_slice(art.mime.as_bytes());
    body.extend_from_slice(&0u32.to_be_bytes()); // empty description
    body.extend_from_slice(&width.to_be_bytes());
    body.extend_from_slice(&height.to_be_bytes());
    body.extend_from_slice(&depth.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes()); // not an indexed-colour picture
    body.extend_from_slice(&(art.data.len() as u32).to_be_bytes());
    body.extend_from_slice(&art.data);
    body
}

/// The Ogg Vorbis comment that carries the picture: the FLAC picture block,
/// base64 encoded.
///
/// The Ogg comment field is a text field, so the binary picture block is
/// carried the way the Vorbis comment specification names it.
pub fn ogg_picture_comment(art: &CoverArt) -> (String, String) {
    (
        "METADATA_BLOCK_PICTURE".to_owned(),
        base64_encode(&flac_picture_block(art)),
    )
}

/// The MP4 `covr` item: the artwork atom a player reads from the item list.
///
/// The item holds one `data` box whose flags name the type of the picture,
/// which is the well-known type 13 for JPEG and 14 for PNG.
pub fn mp4_covr_item(art: &CoverArt) -> Vec<u8> {
    let well_known: u32 = if art.mime == PNG_MIME { 14 } else { 13 };
    let mut data_body = Vec::with_capacity(8 + art.data.len());
    data_body.extend_from_slice(&well_known.to_be_bytes());
    data_body.extend_from_slice(&0u32.to_be_bytes()); // empty locale
    data_body.extend_from_slice(&art.data);
    let data_box = wrap_box(b"data", &data_body);
    wrap_box(b"covr", &data_box)
}

/// Wrap one ISO BMFF box: its size, its code and its body.
fn wrap_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

/// Encode bytes as the standard base64 text the Vorbis comment carries.
pub fn base64_encode(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Decode standard base64 text back into bytes.
pub fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(text.as_bytes())
        .map_err(|error| format!("The base64 picture is not valid base64: {error}"))
}

/// Read the FLAC picture block out of a picture block body, so a picture
/// that was written can be read back and compared.
pub fn parse_flac_picture_block(body: &[u8]) -> Result<(String, Vec<u8>), String> {
    let mut pos = 0usize;
    let read_u32 = |pos: &mut usize| -> Result<u32, String> {
        if *pos + 4 > body.len() {
            return Err("The FLAC picture block is truncated".into());
        }
        let value = u32::from_be_bytes([
            body[*pos],
            body[*pos + 1],
            body[*pos + 2],
            body[*pos + 3],
        ]);
        *pos += 4;
        Ok(value)
    };
    read_u32(&mut pos)?; // the kind of picture
    let mime_len = read_u32(&mut pos)? as usize;
    let mime_end = pos
        .checked_add(mime_len)
        .filter(|&end| end <= body.len())
        .ok_or_else(|| "The FLAC picture block is truncated".to_owned())?;
    let mime = String::from_utf8_lossy(&body[pos..mime_end]).into_owned();
    pos = mime_end;
    let description_len = read_u32(&mut pos)? as usize;
    pos = pos
        .checked_add(description_len)
        .filter(|&end| end <= body.len())
        .ok_or_else(|| "The FLAC picture block is truncated".to_owned())?;
    pos = pos
        .checked_add(16)
        .filter(|&end| end <= body.len())
        .ok_or_else(|| "The FLAC picture block is truncated".to_owned())?; // width, height, depth, colour count
    let data_len = read_u32(&mut pos)? as usize;
    let data_end = pos
        .checked_add(data_len)
        .filter(|&end| end <= body.len())
        .ok_or_else(|| "The FLAC picture block is truncated".to_owned())?;
    Ok((mime, body[pos..data_end].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jpeg() -> Vec<u8> {
        // A minimal JPEG header: the start of image marker, a frame header
        // that states the size, and the rest of the picture.
        let mut data = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08];
        data.extend_from_slice(&0x0100u16.to_be_bytes()); // height
        data.extend_from_slice(&0x0180u16.to_be_bytes()); // width
        data.push(3); // components
        data.extend_from_slice(&[0x11, 0x22, 0x33]);
        data.push(0xFF);
        data.push(0xD9);
        data
    }

    fn png() -> Vec<u8> {
        let mut data = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        data.extend_from_slice(&13u32.to_be_bytes());
        data.extend_from_slice(b"IHDR");
        data.extend_from_slice(&320u32.to_be_bytes());
        data.extend_from_slice(&180u32.to_be_bytes());
        data.push(8); // bit depth
        data.push(2); // truecolour
        data.extend_from_slice(&[0, 0, 0]);
        data
    }

    #[test]
    fn the_picture_type_is_named_from_the_bytes() {
        assert_eq!(detect_mime(&jpeg()).unwrap(), JPEG_MIME);
        assert_eq!(detect_mime(&png()).unwrap(), PNG_MIME);
        assert!(detect_mime(b"not a picture").is_err());
    }

    #[test]
    fn the_size_of_the_picture_is_read_from_its_header() {
        let art = CoverArt::from_bytes(png()).unwrap();
        assert_eq!(art.dimensions(), (320, 180, 24));
        let art = CoverArt::from_bytes(jpeg()).unwrap();
        assert_eq!(art.dimensions(), (384, 256, 24));
    }

    #[test]
    fn the_flac_picture_block_carries_the_picture_back() {
        let art = CoverArt::from_bytes(png()).unwrap();
        let body = flac_picture_block(&art);
        let (mime, data) = parse_flac_picture_block(&body).unwrap();
        assert_eq!(mime, PNG_MIME);
        assert_eq!(data, art.data);
    }

    #[test]
    fn the_base64_picture_survives_the_round_trip() {
        let art = CoverArt::from_bytes(jpeg()).unwrap();
        let (_, encoded) = ogg_picture_comment(&art);
        let decoded = base64_decode(&encoded).unwrap();
        let (mime, data) = parse_flac_picture_block(&decoded).unwrap();
        assert_eq!(mime, JPEG_MIME);
        assert_eq!(data, art.data);
    }
}
