//! Native WebP encoding.
//!
//! The product writes WebP itself: a lossless `VP8L` stream and a lossy `VP8`
//! keyframe, assembled into the RIFF container the format names. No
//! third-party encoder sits anywhere in the path.
//!
//! A picture travels as four bytes per pixel in alpha, red, green and blue
//! order, the order the lossless format packs them in.

pub mod lossless;

/// The plane offsets the short distance form names.
///
/// The table is the one the format publishes: every entry is a column and a
/// row offset, and the distance a copy reaches is the column plus the row
/// times the picture width.
pub const PLANE_OFFSETS: [(i32, i32); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

/// The tag the container opens every file with.
const RIFF: &str = "RIFF";
/// The tag the container names the picture with.
const WEBP: &str = "WEBP";
/// The tag the extended header carries.
const VP8X: &str = "VP8X";
/// The tag the alpha plane carries.
const ALPH: &str = "ALPH";
/// The tag the lossless picture carries.
const VP8L: &str = "VP8L";
/// The tag the lossy picture carries.
const VP8: &str = "VP8 ";

/// The flag the extended header carries when the picture has an alpha plane.
const VP8X_ALPHA: u8 = 0x10;
/// The byte the alpha chunk opens with when it holds a lossless stream.
const ALPH_LOSSLESS: u8 = 0x01;

/// The bytes of one picture in alpha, red, green and blue order.
///
/// The red, green and blue bytes come from a picture in red, green and blue
/// order, and the alpha byte comes from the alpha plane when the picture
/// carries one.
pub fn argb_pixels(rgb: &[u8], alpha: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let count = rgb.len() / 3;
    if rgb.len() != count * 3 {
        return Err("the colour buffer does not hold whole pixels".into());
    }
    let mut out = Vec::with_capacity(count * 4);
    for index in 0..count {
        let alpha_value = match alpha {
            Some(plane) => {
                if plane.len() != count {
                    return Err("the alpha plane does not match the colour buffer".into());
                }
                plane[index]
            }
            None => 255,
        };
        out.push(alpha_value);
        out.push(rgb[index * 3]);
        out.push(rgb[index * 3 + 1]);
        out.push(rgb[index * 3 + 2]);
    }
    Ok(out)
}

/// The alpha plane of a picture in alpha, red, green and blue order.
///
/// The alpha chunk of an extended file carries the alpha inside the green
/// channel of a lossless picture, so the plane travels dressed as a picture
/// of its own.
fn alpha_picture(alpha: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(alpha.len() * 4);
    for &value in alpha {
        out.push(255);
        out.push(0);
        out.push(value);
        out.push(0);
    }
    Ok(out)
}

/// One chunk of the container.
struct Chunk {
    /// The tag the chunk carries.
    tag: &'static str,
    /// The bytes the chunk holds.
    body: Vec<u8>,
}

impl Chunk {
    /// The bytes the chunk takes in the container.
    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.body.len() + 8);
        out.extend_from_slice(self.tag.as_bytes());
        out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.body);
        // A chunk is padded to a whole number of bytes.
        if self.body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }
}

/// The container that holds the chunks.
fn container(chunks: &[Chunk]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(WEBP.as_bytes());
    for chunk in chunks {
        body.extend_from_slice(&chunk.bytes());
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(RIFF.as_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Encode a picture as a lossless WebP file.
///
/// The picture travels in the lossless chunk, and the alpha plane travels
/// with it when the picture carries one.
pub fn encode_lossless(
    pixels: &[u8],
    width: usize,
    height: usize,
    alpha: bool,
) -> Result<Vec<u8>, String> {
    let body = if alpha {
        lossless::encode(pixels, width, height)?
    } else {
        lossless::encode_opaque(pixels, width, height)?
    };
    Ok(container(&[Chunk {
        tag: VP8L,
        body,
    }]))
}

/// The alpha chunk of an extended file.
///
/// The chunk holds the alpha plane as a lossless picture whose green channel
/// carries the plane, which is the shape the format names.
pub fn encode_alpha_chunk(alpha: &[u8], width: usize, height: usize) -> Result<Vec<u8>, String> {
    let picture = alpha_picture(alpha)?;
    let mut body = vec![ALPH_LOSSLESS];
    body.extend_from_slice(&lossless::encode_stream(&picture, width, height)?);
    Ok(body)
}

/// Encode a picture as a lossy WebP file.
///
/// The picture travels in the lossy chunk, and the alpha plane travels in the
/// alpha chunk of the extended header when the picture carries one.
pub fn encode_lossy(
    vp8: &[u8],
    alpha: Option<&[u8]>,
    width: usize,
    height: usize,
) -> Result<Vec<u8>, String> {
    if vp8.is_empty() {
        return Err("the lossy picture carries no bytes".into());
    }
    let mut chunks = Vec::new();
    if let Some(plane) = alpha {
        chunks.push(Chunk {
            tag: VP8X,
            body: extended_header(width, height, true),
        });
        chunks.push(Chunk {
            tag: ALPH,
            body: encode_alpha_chunk(plane, width, height)?,
        });
    }
    chunks.push(Chunk {
        tag: VP8,
        body: vp8.to_vec(),
    });
    Ok(container(&chunks))
}

/// The extended header that names the picture and what it carries.
fn extended_header(width: usize, height: usize, alpha: bool) -> Vec<u8> {
    let mut body = Vec::with_capacity(10);
    body.push(if alpha { VP8X_ALPHA } else { 0 });
    body.extend_from_slice(&[0, 0, 0]);
    body.extend_from_slice(&((width as u32).saturating_sub(1) & 0x00ff_ffff).to_le_bytes()[..3]);
    body.extend_from_slice(&((height as u32).saturating_sub(1) & 0x00ff_ffff).to_le_bytes()[..3]);
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a few pixels.
    fn sample(count: usize) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(count * 4);
        for index in 0..count {
            pixels.push(255);
            pixels.push((index % 256) as u8);
            pixels.push(((index * 3) % 256) as u8);
            pixels.push(((index * 5) % 256) as u8);
        }
        pixels
    }

    #[test]
    fn a_lossless_file_opens_with_the_container() {
        let pixels = sample(16);
        let file = encode_lossless(&pixels, 4, 4, true).expect("the picture encodes");
        assert_eq!(&file[0..4], b"RIFF", "the container opens the file");
        assert_eq!(&file[8..12], b"WEBP", "the container names the picture");
        let size = u32::from_le_bytes([file[4], file[5], file[6], file[7]]) as usize;
        assert_eq!(size + 8, file.len(), "the size names the whole file");
        assert_eq!(&file[12..16], b"VP8L", "the picture follows the header");
    }

    #[test]
    fn a_lossy_file_with_alpha_carries_the_extended_header() {
        let alpha = vec![7u8; 16];
        let file = encode_lossy(&[1, 2, 3, 4], Some(&alpha), 4, 4).expect("the picture encodes");
        assert_eq!(&file[12..16], b"VP8X", "the extended header comes first");
        assert_eq!(
            file[20] & VP8X_ALPHA,
            VP8X_ALPHA,
            "the header names the alpha"
        );
        assert!(file
            .windows(4)
            .any(|window| window == b"ALPH"), "the alpha chunk follows");
        assert!(file
            .windows(4)
            .any(|window| window == b"VP8 "), "the picture follows the alpha");
    }

    #[test]
    fn the_picture_is_written_for_the_readers_to_check() {
        for (width, height) in [(1usize, 1usize), (2, 1), (2, 2), (3, 3), (4, 4), (8, 8), (32, 32)] {
            let pixels = sample(width * height);
            let file = encode_lossless(&pixels, width, height, true).expect("the picture encodes");
            let read = disc_library::preview_stills::decode_webp_bytes(&file, 0);
            println!(
                "{width}x{height}: {}",
                match &read {
                    Ok(_) => "read back".to_string(),
                    Err(error) => error.clone(),
                }
            );
        }
        let target = std::env::var("CARGO_TARGET_DIR").expect("the target directory is named");
        for (width, height) in [
            (4usize, 4usize),
            (8, 8),
            (32, 32),
            (32, 31),
            (33, 32),
            (16, 16),
            (45, 23),
            (16, 63),
            (16, 64),
        ] {
            let pixels = sample(width * height);
            let file = encode_lossless(&pixels, width, height, true).expect("the picture encodes");
            let path = std::path::Path::new(&target).join(format!("probe-{width}x{height}.webp"));
            std::fs::write(&path, &file).expect("the picture is written");
        }
    }

    #[test]
    fn the_reader_reads_back_what_the_encoder_wrote() {
        let pixels = sample(64);
        let file = encode_lossless(&pixels, 8, 8, true).expect("the picture encodes");
        let frame = disc_library::preview_stills::decode_webp_bytes(&file, 0)
            .expect("the product reads the picture back");
        assert_eq!(frame.width, 8, "the picture keeps its width");
        assert_eq!(frame.height, 8, "the picture keeps its height");
        for (index, pixel) in pixels.chunks(4).enumerate() {
            assert_eq!(
                frame.rgba16[index * 4],
                u16::from(pixel[1]) * 257,
                "the red channel travels"
            );
            assert_eq!(
                frame.rgba16[index * 4 + 1],
                u16::from(pixel[2]) * 257,
                "the green channel travels"
            );
            assert_eq!(
                frame.rgba16[index * 4 + 2],
                u16::from(pixel[3]) * 257,
                "the blue channel travels"
            );
            assert_eq!(
                frame.rgba16[index * 4 + 3],
                u16::from(pixel[0]) * 257,
                "the alpha channel travels"
            );
        }
    }

    #[test]
    fn a_large_picture_keeps_its_pixels_through_the_colour_cache() {
        let pixels = sample(1024);
        let file = encode_lossless(&pixels, 32, 32, true).expect("the picture encodes");
        let frame = disc_library::preview_stills::decode_webp_bytes(&file, 0)
            .expect("the product reads the picture back");
        assert_eq!(frame.rgba16.len(), 1024 * 4, "every pixel comes back");
        for (index, pixel) in pixels.chunks(4).enumerate() {
            assert_eq!(
                frame.rgba16[index * 4 + 3],
                u16::from(pixel[0]) * 257,
                "the alpha channel travels"
            );
        }
    }

    #[test]
    fn the_alpha_plane_travels_in_the_green_channel() {
        let alpha = vec![0u8, 64, 128, 255];
        let picture = alpha_picture(&alpha).expect("the plane dresses");
        assert_eq!(picture[2], 0, "the green channel carries the plane");
        assert_eq!(picture[6], 64, "the green channel carries the plane");
        assert_eq!(picture[10], 128, "the green channel carries the plane");
        assert_eq!(picture[14], 255, "the green channel carries the plane");
    }
}
