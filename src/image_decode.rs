//! Still-image decoding for live picture sources.
//!
//! A slideshow source reads still pictures off disk. Format dispatch inspects
//! the file's magic bytes first so mislabelled pictures still decode, then
//! delegates to the product's shared pure-Rust still-image decoders:
//! - [`crate::preview_stills`] for JPEG (baseline `SOF0`, extended `SOF1`, and
//!   progressive `SOF2`), WebP, GIF, TIFF, QOI, DPX, TGA, PCX, and PNM/PFM;
//! - [`crate::output_projector`] for PNG, BMP, and binary `P6` PPM.

use std::fs;
use std::path::Path;

use crate::screen_capture::frame::R;
use crate::preview_media_io::{FrameData, FrameSelector};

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

/// One timed frame of a decoded picture (1 frame for static images,
/// multiple timed frames for animated GIFs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame pixels in top-down RGBA8 order.
    pub rgba: Vec<u8>,
    /// How long this frame displays in milliseconds (0 for single-frame stills).
    pub delay_ms: u64,
}

/// A decoded still or animated picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPicture {
    /// One or more timed frames in presentation order.
    pub frames: Vec<DecodedFrame>,
}

/// The still picture formats the product reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StillFormat {
    /// A portable network graphic.
    Png,
    /// A JPEG photograph (baseline, extended, or progressive).
    Jpeg,
    /// A Windows bitmap.
    Bmp,
    /// A netpbm pixmap or portable floatmap.
    Netpbm,
    /// A WebP still image.
    Webp,
    /// A GIF still image (first frame).
    Gif,
    /// A TIFF still image.
    Tiff,
    /// A QOI lossless image.
    Qoi,
    /// A SMPTE 268M DPX film still.
    Dpx,
    /// A Truevision TGA image.
    Tga,
    /// A PCX bitmap image.
    Pcx,
}

impl StillFormat {
    /// The name the format is described by.
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            StillFormat::Png => "png",
            StillFormat::Jpeg => "jpeg",
            StillFormat::Bmp => "bmp",
            StillFormat::Netpbm => "netpbm",
            StillFormat::Webp => "webp",
            StillFormat::Gif => "gif",
            StillFormat::Tiff => "tiff",
            StillFormat::Qoi => "qoi",
            StillFormat::Dpx => "dpx",
            StillFormat::Tga => "tga",
            StillFormat::Pcx => "pcx",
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
    if bytes.len() >= 2
        && bytes[0] == b'P'
        && (matches!(bytes[1], b'1'..=b'6') || matches!(bytes[1], b'F' | b'f'))
    {
        return Some(StillFormat::Netpbm);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(StillFormat::Webp);
    }
    if bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        return Some(StillFormat::Gif);
    }
    if bytes.len() >= 4
        && ((&bytes[0..2] == b"II" && bytes[2] == 42 && bytes[3] == 0)
            || (&bytes[0..2] == b"MM" && bytes[2] == 0 && bytes[3] == 42))
    {
        return Some(StillFormat::Tiff);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"qoif" {
        return Some(StillFormat::Qoi);
    }
    if bytes.len() >= 4 && (&bytes[0..4] == b"SDPX" || &bytes[0..4] == b"XPDS") {
        return Some(StillFormat::Dpx);
    }
    None
}

/// Extension fallback for formats that do not carry a unique leading magic
/// signature (TGA and PCX).
fn sniff_by_extension(path: &Path) -> Option<StillFormat> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;
    match ext.as_str() {
        "tga" => Some(StillFormat::Tga),
        "pcx" => Some(StillFormat::Pcx),
        _ => None,
    }
}

/// Read a picture off disk and decode it, preserving all timed frames for
/// animated GIFs and delegating all other formats to the shared still decoders.
pub fn decode_picture(path: &Path) -> R<DecodedPicture> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_picture_bytes(&bytes, path)
}

/// Decode still or animated picture bytes whose origin is named by `path`.
pub fn decode_picture_bytes(bytes: &[u8], path: &Path) -> R<DecodedPicture> {
    let format = sniff(bytes).or_else(|| sniff_by_extension(path));
    if matches!(format, Some(StillFormat::Gif)) {
        let animation = crate::preview_stills::decode_gif_animation_bytes(bytes, 0)
            .map_err(|err| with_path(path, err))?;
        let frames = animation
            .frames
            .into_iter()
            .map(|frame| DecodedFrame {
                width: animation.width,
                height: animation.height,
                rgba: frame.rgba,
                delay_ms: frame.delay_ms.max(1),
            })
            .collect();
        return Ok(DecodedPicture { frames });
    }
    let still = decode_still_bytes(bytes, path)?;
    Ok(DecodedPicture {
        frames: vec![DecodedFrame {
            width: still.width,
            height: still.height,
            rgba: still.rgba,
            delay_ms: 0,
        }],
    })
}

/// Read a still picture off disk and decode it.
#[allow(dead_code)]
pub fn decode_still_image(path: &Path) -> R<StillImage> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_still_bytes(&bytes, path)
}

/// Decode still picture bytes whose origin is named by `path`, so a failure
/// names the file the picture came from.
pub fn decode_still_bytes(bytes: &[u8], path: &Path) -> R<StillImage> {
    let format = sniff(bytes).or_else(|| sniff_by_extension(path));
    match format {
        Some(StillFormat::Jpeg) => {
            let decoded = crate::preview_stills::decode_jpeg_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Png) => {
            let picture = crate::output_projector::decode_png(bytes)
                .map_err(|err| with_path(path, restate(err)))?;
            Ok(StillImage {
                width: picture.width,
                height: picture.height,
                rgba: picture.pixels,
            })
        }
        Some(StillFormat::Bmp) => {
            let mut picture = crate::output_projector::decode_bmp_bytes(bytes, path)
                .map_err(|err| with_path(path, restate(err)))?;
            // BI_RGB's unused fourth byte is often zero on opaque bitmaps.
            if !picture.pixels.is_empty() && picture.pixels.chunks_exact(4).all(|p| p[3] == 0) {
                for px in picture.pixels.chunks_exact_mut(4) {
                    px[3] = 255;
                }
            }
            Ok(StillImage {
                width: picture.width,
                height: picture.height,
                rgba: picture.pixels,
            })
        }
        Some(StillFormat::Netpbm) => {
            if bytes.starts_with(b"P6") {
                let picture = crate::output_projector::read_ppm_bytes(bytes, path)
                    .map_err(|err| with_path(path, restate(err)))?;
                Ok(StillImage {
                    width: picture.width,
                    height: picture.height,
                    rgba: picture.pixels,
                })
            } else {
                let decoded = crate::preview_stills::decode_pnm_or_pfm_bytes(bytes, 0)
                    .map_err(|err| with_path(path, err))?;
                Ok(from_frame_data(decoded))
            }
        }
        Some(StillFormat::Webp) => {
            let decoded = crate::preview_stills::decode_webp_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Gif) => {
            let selector = FrameSelector {
                frame: Some(0),
                time_ms: None,
                timecode: None,
            };
            let decoded = crate::preview_stills::decode_gif_bytes(bytes, &selector, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Tiff) => {
            let decoded = crate::preview_stills::decode_tiff_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Qoi) => {
            let decoded = crate::preview_stills::decode_qoi_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Dpx) => {
            let decoded = crate::preview_stills::decode_dpx_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Tga) => {
            let decoded = crate::preview_stills::decode_tga_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        Some(StillFormat::Pcx) => {
            let decoded = crate::preview_stills::decode_pcx_bytes(bytes, 0)
                .map_err(|err| with_path(path, err))?;
            Ok(from_frame_data(decoded))
        }
        None => Err(format!(
            "{}: the bytes carry no picture format the product reads",
            path.display()
        )),
    }
}

/// Convert a high-precision [`FrameData`] from `preview_stills` into an 8-bit
/// RGBA [`StillImage`] for the studio compositor.
fn from_frame_data(frame: FrameData) -> StillImage {
    let pixels = (frame.width as usize).saturating_mul(frame.height as usize);
    let mut rgba = Vec::with_capacity(pixels * 4);
    if frame.rgba16.len() >= pixels * 4 {
        for px in frame.rgba16[..pixels * 4].chunks_exact(4) {
            rgba.push((px[0] >> 8) as u8);
            rgba.push((px[1] >> 8) as u8);
            rgba.push((px[2] >> 8) as u8);
            rgba.push(if frame.has_alpha { (px[3] >> 8) as u8 } else { 255 });
        }
    } else if frame.rgb.len() >= pixels * 3 {
        for px in frame.rgb[..pixels * 3].chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    StillImage {
        width: frame.width,
        height: frame.height,
        rgba,
    }
}

/// Ensure a decoder error names the file the picture came from without
/// repeating the path prefix.
fn with_path(path: &Path, failure: String) -> String {
    let prefix = format!("{}: ", path.display());
    if failure.starts_with(&prefix) {
        failure
    } else {
        format!("{prefix}{failure}")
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
