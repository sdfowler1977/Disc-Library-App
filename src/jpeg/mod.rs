//! The product's own JPEG codec.
//!
//! The module carries the tables the format fixes, the encoder that writes
//! a picture with them, and the reader that takes a picture back. The
//! decoder that reads a JPEG back lives with the still picture reader,
//! which shares these tables.

pub mod encoder;
pub mod tables;

pub use encoder::{
    encode, JpegColorRange, JpegEncoderConfig, JpegMode, JpegSubsampling,
};

/// Read a JPEG picture back into sixteen bit RGBA samples.
///
/// The reader takes baseline, extended and progressive streams alike, so a
/// sequence the exporter writes comes back whole. The samples are row
/// major, four per pixel, in red, green, blue and alpha order.
pub fn decode_to_rgba16(data: &[u8]) -> Result<(u32, u32, Vec<u16>), String> {
    let frame = crate::preview_stills::decode_jpeg_bytes(data, 0)?;
    Ok((frame.width, frame.height, frame.rgba16))
}
