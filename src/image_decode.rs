//! Still-image decoding for the live picture sources.
//!
//! A slideshow source reads still pictures off disk. The formats the
//! product reads are PNG, JPEG, BMP and the binary netpbm pixmap, and the
//! format is taken from the bytes themselves rather than from the file name,
//! so a picture that was mislabelled still decodes.
//!
//! The PNG, BMP and netpbm decoders belong to the output projector, which
//! already reads those formats off disk; they are shared here rather than
//! written twice. The JPEG decoder lives in this module's own submodule,
//! because a slideshow of photographs is mostly JPEG and the product ships
//! its own baseline JPEG encoder.

mod jpeg;

use std::fs;
use std::path::Path;

use crate::R;

/// A decoded still picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StillImage {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The pixels, top-down, four bytes per pixel in red, green, blue, alpha
    /// order.
    pub rgba: Vec<u8>,
}

/// The still picture formats the product reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StillFormat {
    /// A portable network graphic.
    Png,
    /// A baseline JPEG photograph.
    Jpeg,
    /// A windows bitmap.
    Bmp,
    /// A binary netpbm pixmap.
    Netpbm,
}

impl StillFormat {
    /// The name the format is described by.
    pub fn name(self) -> &'static str {
        match self {
            StillFormat::Png => "png",
            StillFormat::Jpeg => "jpeg",
            StillFormat::Bmp => "bmp",
            StillFormat::Netpbm => "netpbm",
        }
    }
}

/// The format the bytes of a file carry, read from the magic number rather
/// than from the file name.
pub fn sniff(bytes: &[u8]) -> Option<StillFormat> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some(StillFormat::Png);
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(StillFormat::Jpeg);
    }
    if bytes.starts_with(b"BM") {
        return Some(StillFormat::Bmp);
    }
    if bytes.len() >= 2 && bytes[0] == b'P' && matches!(bytes[1], b'1'..=b'6') {
        return Some(StillFormat::Netpbm);
    }
    None
}

/// Read a still picture off disk and decode it.
pub fn decode_still_image(path: &Path) -> R<StillImage> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_still_bytes(&bytes, path)
}

/// Decode still picture bytes whose origin is named by `path`, so a failure
/// names the file the picture came from.
pub fn decode_still_bytes(bytes: &[u8], path: &Path) -> R<StillImage> {
    match sniff(bytes) {
        Some(StillFormat::Jpeg) => {
            let decoded = jpeg::decode(bytes)?;
            Ok(StillImage {
                width: decoded.width,
                height: decoded.height,
                rgba: decoded.rgba,
            })
        }
        Some(StillFormat::Png) => {
            let picture = crate::output_projector::decode_png(bytes).map_err(restate)?;
            Ok(StillImage {
                width: picture.width,
                height: picture.height,
                rgba: picture.pixels,
            })
        }
        Some(StillFormat::Bmp) => {
            let picture =
                crate::output_projector::decode_bmp_bytes(bytes, path).map_err(restate)?;
            Ok(StillImage {
                width: picture.width,
                height: picture.height,
                rgba: picture.pixels,
            })
        }
        Some(StillFormat::Netpbm) => {
            let picture =
                crate::output_projector::read_ppm_bytes(bytes, path).map_err(restate)?;
            Ok(StillImage {
                width: picture.width,
                height: picture.height,
                rgba: picture.pixels,
            })
        }
        None => Err(format!(
            "{}: the bytes carry no picture format the product reads",
            path.display()
        )),
    }
}

/// The shared decoders name the projector in the failures they raise. This
/// surface speaks for itself, so the subject is swapped for the one this
/// surface speaks.
fn restate(failure: String) -> String {
    match failure.strip_prefix("projector picture ") {
        Some(rest) => format!("still image {rest}"),
        None => failure,
    }
}
