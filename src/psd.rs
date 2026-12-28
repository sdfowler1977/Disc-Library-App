//! A codec for layered raster documents.
//!
//! A document of this format is written from the published structure: a file
//! header that names the size, the depth, the colour mode and the number of
//! channels, a colour mode block that carries the palette of an indexed
//! document, an image resource block, a layer and mask block that holds the
//! layer records together with the picture of every layer channel, and a
//! composite picture that carries the flattened document.
//!
//! The picture of a document is stored in one of four ways: raw, run length
//! encoded per row, packed with the zlib container, or packed with the zlib
//! container after every sample has been reduced to the difference from the
//! sample before it in its row. The run length encoding and the zlib
//! container are the ones the product already carries for its other still
//! formats, so a document needs no codec of its own beyond the container
//! this module writes.
//!
//! Every channel of a layer carries its own word for the way its picture is
//! stored, and the picture of the flattened document carries one word of its
//! own. The two are read apart, so a document that mixes them is read the
//! way it was written.
//!
//! Every document written here keeps the alpha plane of its picture in the
//! transparency channel of its layer and in the alpha plane of the composite,
//! so a document read back carries the alpha it was written with.

use crate::preview_media_io::inflate_zlib_into_public;
use crate::tiff::{packbits_encode, zlib_encode};

/// The four bytes every document starts with.
const SIGNATURE: [u8; 4] = *b"8BPS";

/// The version of a document that carries pictures of at most thirty thousand
/// pixels on a side.
const VERSION_BASE: u16 = 1;
/// The version of a document that carries larger pictures.
const VERSION_LARGE: u16 = 2;

/// The colour mode of a document with red, green and blue channels.
const COLOR_MODE_RGB: u16 = 3;

/// The largest picture a document of the base version carries on a side.
const MAX_BASE_DIMENSION: u32 = 30_000;

/// The identifier of the transparency channel of a layer.
pub const CHANNEL_TRANSPARENCY: i16 = -1;
/// The identifier of the red channel of a layer.
pub const CHANNEL_RED: i16 = 0;
/// The identifier of the green channel of a layer.
pub const CHANNEL_GREEN: i16 = 1;
/// The identifier of the blue channel of a layer.
pub const CHANNEL_BLUE: i16 = 2;

/// The number of bits a sample of a picture carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    /// Eight bits a sample.
    Eight,
    /// Sixteen bits a sample.
    Sixteen,
}

impl Depth {
    /// The number of bits a sample of this depth carries.
    pub fn bits(self) -> u16 {
        match self {
            Depth::Eight => 8,
            Depth::Sixteen => 16,
        }
    }

    /// The number of bytes one sample of this depth occupies.
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Depth::Eight => 1,
            Depth::Sixteen => 2,
        }
    }

    /// The depth that carries the given number of bits.
    pub fn from_bits(bits: u16) -> Option<Depth> {
        match bits {
            8 => Some(Depth::Eight),
            16 => Some(Depth::Sixteen),
            _ => None,
        }
    }

    /// The name the depth carries.
    pub fn name(self) -> &'static str {
        match self {
            Depth::Eight => "8",
            Depth::Sixteen => "16",
        }
    }
}

/// The colour mode a document is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    /// One channel that holds a bit a pixel.
    Bitmap,
    /// One channel that holds a grey level.
    Grayscale,
    /// One channel that holds an index into a palette.
    Indexed,
    /// Red, green and blue channels.
    Rgb,
    /// Cyan, magenta, yellow and black channels.
    Cmyk,
    /// Channels that carry their own meaning.
    Multichannel,
    /// One channel that holds a grey level and an ink table.
    Duotone,
    /// Three channels that carry a perceptual lightness and two colour axes.
    Lab,
}

impl ColorMode {
    /// The colour mode that carries the given code.
    pub fn from_code(code: u16) -> Option<ColorMode> {
        match code {
            0 => Some(ColorMode::Bitmap),
            1 => Some(ColorMode::Grayscale),
            2 => Some(ColorMode::Indexed),
            3 => Some(ColorMode::Rgb),
            4 => Some(ColorMode::Cmyk),
            7 => Some(ColorMode::Multichannel),
            8 => Some(ColorMode::Duotone),
            9 => Some(ColorMode::Lab),
            _ => None,
        }
    }

    /// The code the colour mode carries.
    pub fn code(self) -> u16 {
        match self {
            ColorMode::Bitmap => 0,
            ColorMode::Grayscale => 1,
            ColorMode::Indexed => 2,
            ColorMode::Rgb => 3,
            ColorMode::Cmyk => 4,
            ColorMode::Multichannel => 7,
            ColorMode::Duotone => 8,
            ColorMode::Lab => 9,
        }
    }

    /// The name the colour mode carries.
    pub fn name(self) -> &'static str {
        match self {
            ColorMode::Bitmap => "bitmap",
            ColorMode::Grayscale => "grayscale",
            ColorMode::Indexed => "indexed",
            ColorMode::Rgb => "rgb",
            ColorMode::Cmyk => "cmyk",
            ColorMode::Multichannel => "multichannel",
            ColorMode::Duotone => "duotone",
            ColorMode::Lab => "lab",
        }
    }
}

/// The way the picture of a channel is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// The samples are stored as they are.
    Raw,
    /// Every row of the channel is run length encoded on its own.
    Rle,
    /// The picture is packed with the zlib container.
    Zip,
    /// The picture is packed with the zlib container after every sample has
    /// been reduced to the difference from the sample before it in its row.
    ZipPrediction,
}

impl Compression {
    /// The code the compression carries in a document.
    pub fn code(self) -> u16 {
        match self {
            Compression::Raw => 0,
            Compression::Rle => 1,
            Compression::Zip => 2,
            Compression::ZipPrediction => 3,
        }
    }

    /// The compression that carries the given code.
    pub fn from_code(code: u16) -> Option<Compression> {
        match code {
            0 => Some(Compression::Raw),
            1 => Some(Compression::Rle),
            2 => Some(Compression::Zip),
            3 => Some(Compression::ZipPrediction),
            _ => None,
        }
    }

    /// The compression that carries the given name.
    pub fn from_name(name: &str) -> Option<Compression> {
        match name
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_")
            .as_str()
        {
            "raw" | "none" => Some(Compression::Raw),
            "rle" | "run_length" => Some(Compression::Rle),
            "zip" | "zlib" | "deflate" => Some(Compression::Zip),
            "zip_prediction" | "predicted" => Some(Compression::ZipPrediction),
            _ => None,
        }
    }

    /// The name the compression carries.
    pub fn name(self) -> &'static str {
        match self {
            Compression::Raw => "raw",
            Compression::Rle => "rle",
            Compression::Zip => "zip",
            Compression::ZipPrediction => "zip_prediction",
        }
    }

    /// The compressions a document may be written with.
    pub fn names() -> &'static [&'static str] {
        &["raw", "rle", "zip", "zip_prediction"]
    }
}

/// The picture of one channel, one sample a pixel, row by row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plane {
    /// The samples of the plane, row by row.
    pub samples: Vec<u16>,
}

impl Plane {
    /// A plane that holds the given samples.
    pub fn new(samples: Vec<u16>) -> Plane {
        Plane { samples }
    }
}

/// One channel of a layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerChannel {
    /// The identifier of the channel: zero red, one green, two blue and
    /// minus one the transparency of the layer.
    pub id: i16,
    /// The width of the picture of the channel.
    pub width: u32,
    /// The height of the picture of the channel.
    pub height: u32,
    /// The samples of the channel, row by row.
    pub samples: Vec<u16>,
}

/// One layer of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    /// The name the layer carries.
    pub name: String,
    /// The row the picture of the layer starts at.
    pub top: i32,
    /// The column the picture of the layer starts at.
    pub left: i32,
    /// The row the picture of the layer ends at.
    pub bottom: i32,
    /// The column the picture of the layer ends at.
    pub right: i32,
    /// The opacity of the layer, two hundred and fifty five being whole.
    pub opacity: u8,
    /// The way the layer is mixed with the layers under it.
    pub blend: String,
    /// The channels of the layer, in the order they are written.
    pub channels: Vec<LayerChannel>,
}

impl Layer {
    /// A layer that covers the whole picture and carries the given channels.
    pub fn full(width: u32, height: u32, name: &str, channels: Vec<LayerChannel>) -> Layer {
        Layer {
            name: name.to_owned(),
            top: 0,
            left: 0,
            bottom: height as i32,
            right: width as i32,
            opacity: 255,
            blend: "norm".to_owned(),
            channels,
        }
    }
}

/// A document of this format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Document {
    /// The width of the picture of the document.
    pub width: u32,
    /// The height of the picture of the document.
    pub height: u32,
    /// The number of bits a sample of the picture carries.
    pub depth: Depth,
    /// The colour mode of the document.
    pub color_mode: ColorMode,
    /// The layers of the document, the topmost layer first.
    pub layers: Vec<Layer>,
    /// The flattened picture of the document: red, green and blue, and the
    /// alpha plane when the document carries one.
    pub composite: Vec<Plane>,
}

impl Document {
    /// Builds a document that holds one layer with the given picture.
    ///
    /// The picture is given as three samples a pixel, red, green and blue in
    /// that order, and the alpha plane holds one sample a pixel. The alpha
    /// plane is written into the transparency channel of the layer and into
    /// the alpha plane of the composite when it is given.
    pub fn single_layer(
        width: u32,
        height: u32,
        depth: Depth,
        name: &str,
        rgb: &[u16],
        alpha: Option<&[u16]>,
    ) -> Document {
        let pixels = width as usize * height as usize;
        let mut red = Vec::with_capacity(pixels);
        let mut green = Vec::with_capacity(pixels);
        let mut blue = Vec::with_capacity(pixels);
        for pixel in 0..pixels {
            red.push(rgb[pixel * 3]);
            green.push(rgb[pixel * 3 + 1]);
            blue.push(rgb[pixel * 3 + 2]);
        }
        let mut channels = vec![
            LayerChannel {
                id: CHANNEL_RED,
                width,
                height,
                samples: red.clone(),
            },
            LayerChannel {
                id: CHANNEL_GREEN,
                width,
                height,
                samples: green.clone(),
            },
            LayerChannel {
                id: CHANNEL_BLUE,
                width,
                height,
                samples: blue.clone(),
            },
        ];
        if let Some(alpha) = alpha {
            channels.push(LayerChannel {
                id: CHANNEL_TRANSPARENCY,
                width,
                height,
                samples: alpha.to_vec(),
            });
        }
        let mut composite = vec![
            Plane::new(red),
            Plane::new(green),
            Plane::new(blue),
        ];
        if let Some(alpha) = alpha {
            composite.push(Plane::new(alpha.to_vec()));
        }
        Document {
            width,
            height,
            depth,
            color_mode: ColorMode::Rgb,
            layers: vec![Layer::full(width, height, name, channels)],
            composite,
        }
    }

    /// The number of channels the composite of the document carries.
    pub fn composite_channels(&self) -> usize {
        self.composite.len()
    }

    /// The alpha plane of the composite, when the document carries one.
    pub fn composite_alpha(&self) -> Option<&Plane> {
        self.composite.get(3)
    }

    /// The names of the layers of the document.
    pub fn layer_names(&self) -> Vec<&str> {
        self.layers
            .iter()
            .map(|layer| layer.name.as_str())
            .collect()
    }
}

/// A reader that walks the bytes of a document.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    /// A reader that starts at the first byte of the document.
    fn new(data: &'a [u8]) -> Cursor<'a> {
        Cursor { data, at: 0 }
    }

    /// The number of bytes the reader has not walked over yet.
    fn remaining(&self) -> usize {
        self.data.len() - self.at
    }

    /// Takes the next bytes of the document.
    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        let end = self
            .at
            .checked_add(count)
            .ok_or("the offsets of the document overflow")?;
        if end > self.data.len() {
            return Err("the document ends before the field it holds".to_owned());
        }
        let slice = &self.data[self.at..end];
        self.at = end;
        Ok(slice)
    }

    /// Takes the next byte of the document.
    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    /// Takes the next two bytes of the document.
    fn u16(&mut self) -> Result<u16, String> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    /// Takes the next four bytes of the document.
    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Takes the next eight bytes of the document.
    fn u64(&mut self) -> Result<u64, String> {
        let bytes = self.take(8)?;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }
}

/// Turns the samples of a picture into the bytes they are stored as.
fn samples_to_bytes(samples: &[u16], depth: Depth) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * depth.bytes_per_sample());
    match depth {
        Depth::Eight => bytes.extend(samples.iter().map(|sample| *sample as u8)),
        Depth::Sixteen => bytes.extend(samples.iter().flat_map(|sample| sample.to_be_bytes())),
    }
    bytes
}

/// Turns the bytes of a picture into the samples they carry.
fn bytes_to_samples(bytes: &[u8], depth: Depth) -> Result<Vec<u16>, String> {
    match depth {
        Depth::Eight => Ok(bytes.iter().map(|byte| u16::from(*byte)).collect()),
        Depth::Sixteen => {
            if bytes.len() % 2 != 0 {
                return Err("the samples of a picture are not whole".to_owned());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
                .collect())
        }
    }
}

/// Unpacks one row of a channel that is stored with the run length encoding.
///
/// The encoding of the format repeats a byte with a header that counts the
/// copies back from one hundred and twenty eight, and carries a run of
/// literal bytes with a header that counts them from zero.
fn packbits_decode(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected);
    let mut at = 0usize;
    while at < data.len() && out.len() < expected {
        let header = data[at] as i8;
        at += 1;
        if header >= 0 {
            let count = header as usize + 1;
            let end = at
                .checked_add(count)
                .ok_or("the run length data overflows")?;
            if end > data.len() {
                return Err("the run length data ends inside a run of bytes".to_owned());
            }
            out.extend_from_slice(&data[at..end]);
            at = end;
        } else if header != -128 {
            let count = (-(i32::from(header)) + 1) as usize;
            let value = *data
                .get(at)
                .ok_or("the run length data ends inside a repeated byte")?;
            at += 1;
            for _ in 0..count {
                if out.len() == expected {
                    break;
                }
                out.push(value);
            }
        }
    }
    if out.len() != expected {
        return Err(format!(
            "the run length data holds {} bytes where {expected} are needed",
            out.len()
        ));
    }
    Ok(out)
}

/// Packs the rows of one channel with the run length encoding.
fn pack_rows(
    samples: &[u16],
    width: u32,
    height: u32,
    depth: Depth,
) -> Result<(Vec<u16>, Vec<u8>), String> {
    let per_row = width as usize;
    let bytes_per_row = per_row * depth.bytes_per_sample();
    if bytes_per_row > u16::MAX as usize {
        return Err("a row of this picture is wider than the run length encoding counts; use the zip compression".to_owned());
    }
    let mut counts = Vec::with_capacity(height as usize);
    let mut packed = Vec::new();
    for row in 0..height as usize {
        let start = row * per_row;
        let end = start + per_row;
        let bytes = samples_to_bytes(&samples[start..end], depth);
        // The table counts the bytes the row takes once it is packed.
        let row_bytes = packbits_encode(&bytes);
        counts.push(row_bytes.len() as u16);
        packed.extend_from_slice(&row_bytes);
    }
    Ok((counts, packed))
}

/// Unpacks the rows of one channel that is stored with the run length
/// encoding.
fn unpack_rows(
    counts: &[u16],
    packed: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
) -> Result<Vec<u16>, String> {
    let per_row = width as usize;
    let bytes_per_row = per_row * depth.bytes_per_sample();
    let mut samples = Vec::with_capacity(per_row * height as usize);
    let mut at = 0usize;
    for row in 0..height as usize {
        let count = *counts
            .get(row)
            .ok_or("the run length table holds fewer rows than the picture has")?
            as usize;
        let end = at
            .checked_add(count)
            .ok_or("the run length data overflows")?;
        if end > packed.len() {
            return Err("the run length data holds fewer rows than the table names".to_owned());
        }
        let bytes = packbits_decode(&packed[at..end], bytes_per_row)?;
        samples.extend(bytes_to_samples(&bytes, depth)?);
        at = end;
    }
    Ok(samples)
}

/// Turns the samples of a picture into the difference from the sample before
/// them in their row.
///
/// The prediction the format offers is the difference between a sample and
/// the sample before it, taken along a row and started afresh at every row.
/// The difference is taken in the width of the samples, so that a picture of
/// eight bit samples keeps the difference inside eight bits.
fn predict_samples(samples: &[u16], per_row: usize, rows: usize, depth: Depth) -> Vec<u16> {
    let modulus = 1u32 << depth.bits();
    let mut out = samples.to_vec();
    for row in 0..rows {
        let start = row * per_row;
        for index in (start + 1)..(start + per_row) {
            let previous = u32::from(samples[index - 1]);
            let current = u32::from(samples[index]);
            out[index] = ((current + modulus - previous) % modulus) as u16;
        }
    }
    out
}

/// Turns the difference between a sample and the one before it back into the
/// sample.
fn unpredict_samples(delta: &[u16], per_row: usize, rows: usize, depth: Depth) -> Vec<u16> {
    let modulus = 1u32 << depth.bits();
    let mut out = delta.to_vec();
    for row in 0..rows {
        let start = row * per_row;
        for index in (start + 1)..(start + per_row) {
            let previous = u32::from(out[index - 1]);
            let current = u32::from(delta[index]);
            out[index] = ((previous + current) % modulus) as u16;
        }
    }
    out
}

/// Stores the picture of one channel with the given compression.
///
/// The picture of a channel is stored on its own, apart from the word that
/// names the compression, which the caller writes.
fn store_channel(
    samples: &[u16],
    width: u32,
    height: u32,
    depth: Depth,
    compression: Compression,
) -> Result<Vec<u8>, String> {
    match compression {
        Compression::Raw => Ok(samples_to_bytes(samples, depth)),
        Compression::Rle => {
            let (counts, packed) = pack_rows(samples, width, height, depth)?;
            let mut out = Vec::with_capacity(counts.len() * 2 + packed.len());
            for count in counts {
                out.extend_from_slice(&count.to_be_bytes());
            }
            out.extend_from_slice(&packed);
            Ok(out)
        }
        Compression::Zip => {
            let bytes = samples_to_bytes(samples, depth);
            Ok(zlib_encode(&bytes, 6))
        }
        Compression::ZipPrediction => {
            let predicted = predict_samples(samples, width as usize, height as usize, depth);
            let bytes = samples_to_bytes(&predicted, depth);
            Ok(zlib_encode(&bytes, 6))
        }
    }
}

/// Reads the picture of one channel that is stored with the given
/// compression.
fn load_channel(
    data: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
    compression: Compression,
) -> Result<Vec<u16>, String> {
    let per_row = width as usize;
    let expected = per_row
        .checked_mul(height as usize)
        .ok_or("the picture of the channel overflows")?;
    match compression {
        Compression::Raw => {
            if data.len() < expected * depth.bytes_per_sample() {
                return Err("the picture data ends before the channel it holds".to_owned());
            }
            bytes_to_samples(&data[..expected * depth.bytes_per_sample()], depth)
        }
        Compression::Rle => {
            let rows = height as usize;
            let table = rows
                .checked_mul(2)
                .ok_or("the run length table of the channel overflows")?;
            if data.len() < table {
                return Err("the picture data ends inside the run length table".to_owned());
            }
            let mut counts = Vec::with_capacity(rows);
            for row in 0..rows {
                let at = row * 2;
                counts.push(u16::from_be_bytes([data[at], data[at + 1]]));
            }
            unpack_rows(&counts, &data[table..], width, height, depth)
        }
        Compression::Zip | Compression::ZipPrediction => {
            let bytes = expected * depth.bytes_per_sample();
            let mut out = Vec::with_capacity(bytes);
            inflate_zlib_into_public(data, &mut out, bytes)?;
            if out.len() != bytes {
                return Err(format!(
                    "the packed picture holds {} bytes where {bytes} are needed",
                    out.len()
                ));
            }
            let samples = bytes_to_samples(&out, depth)?;
            if compression == Compression::ZipPrediction {
                Ok(unpredict_samples(&samples, per_row, height as usize, depth))
            } else {
                Ok(samples)
            }
        }
    }
}

/// Stores the flattened picture of a document with the given compression.
///
/// The planes of the picture follow one another, and the run length table
/// counts the rows of every plane.
fn store_picture(
    planes: &[Plane],
    width: u32,
    height: u32,
    depth: Depth,
    compression: Compression,
) -> Result<Vec<u8>, String> {
    match compression {
        Compression::Raw => {
            let mut out = Vec::new();
            for plane in planes {
                out.extend_from_slice(&samples_to_bytes(&plane.samples, depth));
            }
            Ok(out)
        }
        Compression::Rle => {
            let mut counts = Vec::new();
            let mut packed = Vec::new();
            for plane in planes {
                let (rows, bytes) = pack_rows(&plane.samples, width, height, depth)?;
                counts.extend(rows);
                packed.extend_from_slice(&bytes);
            }
            let mut out = Vec::with_capacity(counts.len() * 2 + packed.len());
            for count in counts {
                out.extend_from_slice(&count.to_be_bytes());
            }
            out.extend_from_slice(&packed);
            Ok(out)
        }
        Compression::Zip => {
            let mut bytes = Vec::new();
            for plane in planes {
                bytes.extend_from_slice(&samples_to_bytes(&plane.samples, depth));
            }
            Ok(zlib_encode(&bytes, 6))
        }
        Compression::ZipPrediction => {
            let mut samples = Vec::new();
            for plane in planes {
                samples.extend_from_slice(&plane.samples);
            }
            let rows = height as usize * planes.len();
            let predicted = predict_samples(&samples, width as usize, rows, depth);
            let bytes = samples_to_bytes(&predicted, depth);
            Ok(zlib_encode(&bytes, 6))
        }
    }
}

/// Reads the flattened picture of a document as one plane a channel.
fn load_picture(
    picture: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
    count: usize,
    compression: Compression,
) -> Result<Vec<Vec<u16>>, String> {
    let per_row = width as usize;
    let plane = per_row
        .checked_mul(height as usize)
        .ok_or("the picture of the document overflows")?;
    let total = plane
        .checked_mul(count)
        .ok_or("the picture of the document overflows")?;
    match compression {
        Compression::Raw => {
            if picture.len() < total * depth.bytes_per_sample() {
                return Err("the picture data ends before the channel it holds".to_owned());
            }
            (0..count)
                .map(|channel| {
                    let start = channel * plane * depth.bytes_per_sample();
                    let end = start + plane * depth.bytes_per_sample();
                    bytes_to_samples(&picture[start..end], depth)
                })
                .collect()
        }
        Compression::Rle => {
            let rows = (height as usize)
                .checked_mul(count)
                .ok_or("the run length table of the picture overflows")?;
            let table = rows
                .checked_mul(2)
                .ok_or("the run length table of the picture overflows")?;
            if picture.len() < table {
                return Err("the picture data ends inside the run length table".to_owned());
            }
            let mut counts = Vec::with_capacity(rows);
            for row in 0..rows {
                let at = row * 2;
                counts.push(u16::from_be_bytes([picture[at], picture[at + 1]]));
            }
            let height = height as usize;
            let mut planes = Vec::with_capacity(count);
            let mut at = table;
            for channel in 0..count {
                let rows = &counts[channel * height..(channel + 1) * height];
                let packed: usize = rows.iter().map(|count| *count as usize).sum();
                let end = at
                    .checked_add(packed)
                    .ok_or("the run length data overflows")?;
                if end > picture.len() {
                    return Err(
                        "the run length data holds fewer rows than the table names".to_owned()
                    );
                }
                planes.push(unpack_rows(
                    rows,
                    &picture[at..end],
                    width,
                    height as u32,
                    depth,
                )?);
                at = end;
            }
            Ok(planes)
        }
        Compression::Zip | Compression::ZipPrediction => {
            let bytes = total * depth.bytes_per_sample();
            let mut out = Vec::with_capacity(bytes);
            inflate_zlib_into_public(picture, &mut out, bytes)?;
            if out.len() != bytes {
                return Err(format!(
                    "the packed picture holds {} bytes where {bytes} are needed",
                    out.len()
                ));
            }
            let samples = bytes_to_samples(&out, depth)?;
            let samples = if compression == Compression::ZipPrediction {
                unpredict_samples(&samples, per_row, height as usize * count, depth)
            } else {
                samples
            };
            let planes = (0..count)
                .map(|channel| samples[channel * plane..(channel + 1) * plane].to_vec())
                .collect::<Vec<_>>();
            Ok(planes)
        }
    }
}

/// Writes the name of a layer as the padded text the format uses.
fn push_layer_name(out: &mut Vec<u8>, name: &str) {
    let bytes = name.as_bytes();
    let count = bytes.len().min(255);
    out.push(count as u8);
    out.extend_from_slice(&bytes[..count]);
    // The text of the name is padded so that the whole field is a multiple
    // of four bytes.
    let padding = (4 - ((count + 1) % 4)) % 4;
    out.extend(std::iter::repeat_n(0u8, padding));
}

/// Writes the record of one layer and notes where the length of the picture
/// of every channel has to be filled in.
fn push_layer_record(out: &mut Vec<u8>, layer: &Layer, large: bool, slots: &mut Vec<usize>) {
    if large {
        out.extend_from_slice(&(layer.top as i64).to_be_bytes());
        out.extend_from_slice(&(layer.left as i64).to_be_bytes());
        out.extend_from_slice(&(layer.bottom as i64).to_be_bytes());
        out.extend_from_slice(&(layer.right as i64).to_be_bytes());
    } else {
        out.extend_from_slice(&layer.top.to_be_bytes());
        out.extend_from_slice(&layer.left.to_be_bytes());
        out.extend_from_slice(&layer.bottom.to_be_bytes());
        out.extend_from_slice(&layer.right.to_be_bytes());
    }
    out.extend_from_slice(&(layer.channels.len() as u16).to_be_bytes());
    for channel in &layer.channels {
        out.extend_from_slice(&channel.id.to_be_bytes());
        slots.push(out.len());
        out.resize(out.len() + if large { 8 } else { 4 }, 0);
    }
    out.extend_from_slice(b"8BIM");
    let mut blend = [b' '; 4];
    for (index, byte) in layer.blend.as_bytes().iter().take(4).enumerate() {
        blend[index] = *byte;
    }
    out.extend_from_slice(&blend);
    out.push(layer.opacity);
    out.push(0);
    out.push(0);
    out.push(0);
    let mut extra = Vec::new();
    extra.extend_from_slice(&0u32.to_be_bytes());
    extra.extend_from_slice(&0u32.to_be_bytes());
    push_layer_name(&mut extra, &layer.name);
    out.extend_from_slice(&(extra.len() as u32).to_be_bytes());
    out.extend_from_slice(&extra);
}

/// Writes the layer information of a document.
fn push_layers(
    out: &mut Vec<u8>,
    layers: &[Layer],
    depth: Depth,
    compression: Compression,
    large: bool,
) -> Result<(), String> {
    if layers.is_empty() {
        return Ok(());
    }
    let mut records = Vec::new();
    records.extend_from_slice(&(layers.len() as i16).to_be_bytes());
    let mut slots = Vec::new();
    for layer in layers {
        push_layer_record(&mut records, layer, large, &mut slots);
    }
    // The picture of every channel of every layer follows the records, and
    // the length of each channel is written into its record. Every channel
    // carries its own word for the way its picture is stored.
    let mut pictures = Vec::new();
    let mut lengths = Vec::with_capacity(slots.len());
    for layer in layers {
        for channel in &layer.channels {
            let mut data = Vec::new();
            data.extend_from_slice(&compression.code().to_be_bytes());
            data.extend_from_slice(&store_channel(
                &channel.samples,
                channel.width,
                channel.height,
                depth,
                compression,
            )?);
            lengths.push(data.len());
            pictures.extend_from_slice(&data);
        }
    }
    for (slot, length) in slots.iter().zip(lengths.iter()) {
        if large {
            records[*slot..slot + 8].copy_from_slice(&(*length as u64).to_be_bytes());
        } else {
            records[*slot..slot + 4].copy_from_slice(&(*length as u32).to_be_bytes());
        }
    }
    // The layer information is padded so that it takes a whole number of
    // four byte words.
    let body = records.len() + pictures.len();
    let padding = (4 - (body % 4)) % 4;
    out.extend_from_slice(&((body + padding) as u32).to_be_bytes());
    out.extend_from_slice(&records);
    out.extend_from_slice(&pictures);
    out.resize(out.len() + padding, 0);
    Ok(())
}

/// Reads the layer and mask block of a document.
///
/// The block holds the layer information followed by the global mask, which
/// this reader leaves aside.
fn load_layers(
    section: &[u8],
    large: bool,
    depth: Depth,
) -> Result<Vec<Layer>, String> {
    let mut inner = Cursor::new(section);
    let info_length = if large {
        inner.u64()? as usize
    } else {
        inner.u32()? as usize
    };
    if info_length == 0 {
        return Ok(Vec::new());
    }
    let info = inner.take(info_length)?;
    let mut reader = Cursor::new(info);
    let count = reader.u16()? as i16;
    let count = count.unsigned_abs() as usize;
    let mut layers = Vec::with_capacity(count);
    let mut ids = Vec::with_capacity(count);
    let mut lengths = Vec::with_capacity(count);
    for _ in 0..count {
        let (top, left, bottom, right) = if large {
            (
                reader.u64()? as i64 as i32,
                reader.u64()? as i64 as i32,
                reader.u64()? as i64 as i32,
                reader.u64()? as i64 as i32,
            )
        } else {
            (
                reader.u32()? as i32,
                reader.u32()? as i32,
                reader.u32()? as i32,
                reader.u32()? as i32,
            )
        };
        let channels = reader.u16()? as usize;
        let mut channel_ids = Vec::with_capacity(channels);
        let mut channel_lengths = Vec::with_capacity(channels);
        for _ in 0..channels {
            channel_ids.push(reader.u16()? as i16);
            channel_lengths.push(if large {
                reader.u64()? as usize
            } else {
                reader.u32()? as usize
            });
        }
        let signature = reader.take(4)?;
        if signature != b"8BIM" {
            return Err("the layer record does not carry the expected signature".to_owned());
        }
        let blend = String::from_utf8_lossy(reader.take(4)?)
            .trim_end()
            .to_owned();
        let opacity = reader.byte()?;
        reader.byte()?;
        reader.byte()?;
        reader.byte()?;
        let extra_length = reader.u32()? as usize;
        let extra = reader.take(extra_length)?;
        let mut extra_reader = Cursor::new(extra);
        let mask_length = extra_reader.u32()? as usize;
        extra_reader.take(mask_length)?;
        let ranges_length = extra_reader.u32()? as usize;
        extra_reader.take(ranges_length)?;
        let name_length = extra_reader.byte()? as usize;
        let name = String::from_utf8_lossy(extra_reader.take(name_length)?)
            .trim_end()
            .to_owned();
        layers.push(Layer {
            name,
            top,
            left,
            bottom,
            right,
            opacity,
            blend,
            channels: Vec::new(),
        });
        ids.push(channel_ids);
        lengths.push(channel_lengths);
    }
    for (index, layer) in layers.iter_mut().enumerate() {
        let width = (layer.right - layer.left).max(0) as u32;
        let height = (layer.bottom - layer.top).max(0) as u32;
        for channel in 0..ids[index].len() {
            let length = lengths[index][channel];
            let data = reader.take(length)?;
            // The picture of a layer channel carries its own word for the way
            // it is stored.
            if data.len() < 2 {
                return Err("the picture of a layer channel is too short".to_owned());
            }
            let compression = Compression::from_code(u16::from_be_bytes([data[0], data[1]]))
                .ok_or("the picture of a layer channel carries a compression that is not known")?;
            let samples = if width == 0 || height == 0 {
                Vec::new()
            } else {
                load_channel(&data[2..], width, height, depth, compression)?
            };
            layer.channels.push(LayerChannel {
                id: ids[index][channel],
                width,
                height,
                samples,
            });
        }
    }
    Ok(layers)
}

/// Writes a document into the bytes that carry it.
pub fn encode(document: &Document, compression: Compression) -> Result<Vec<u8>, String> {
    if document.width == 0 || document.height == 0 {
        return Err("a document needs a picture of at least one pixel".to_owned());
    }
    let pixels = (document.width as usize)
        .checked_mul(document.height as usize)
        .ok_or("the picture of the document overflows")?;
    if document.composite.len() < 3 {
        return Err("the picture of a document needs a red, a green and a blue channel".to_owned());
    }
    if document.composite.len() > 4 {
        return Err("the picture of a document carries at most an alpha plane beside its colour".to_owned());
    }
    for plane in &document.composite {
        if plane.samples.len() != pixels {
            return Err("a channel of the picture does not hold one sample a pixel".to_owned());
        }
    }
    for layer in &document.layers {
        for channel in &layer.channels {
            let expected = (channel.width as usize) * (channel.height as usize);
            if channel.samples.len() != expected {
                return Err("a channel of a layer does not hold one sample a pixel".to_owned());
            }
        }
    }
    let large = document.width > MAX_BASE_DIMENSION || document.height > MAX_BASE_DIMENSION;
    let mut out = Vec::new();
    out.extend_from_slice(&SIGNATURE);
    out.extend_from_slice(&(if large { VERSION_LARGE } else { VERSION_BASE }).to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    out.extend_from_slice(&(document.composite.len() as u16).to_be_bytes());
    out.extend_from_slice(&document.height.to_be_bytes());
    out.extend_from_slice(&document.width.to_be_bytes());
    out.extend_from_slice(&document.depth.bits().to_be_bytes());
    out.extend_from_slice(&COLOR_MODE_RGB.to_be_bytes());
    // The colour mode block of a document with red, green and blue channels
    // holds nothing.
    out.extend_from_slice(&0u32.to_be_bytes());
    // The image resource block holds nothing.
    out.extend_from_slice(&0u32.to_be_bytes());
    // The layer and mask block holds the layers of the document and the
    // global mask, which is empty.
    let mut layers = Vec::new();
    push_layers(
        &mut layers,
        &document.layers,
        document.depth,
        compression,
        large,
    )?;
    let section = layers.len() + 4;
    if large {
        out.extend_from_slice(&(section as u64).to_be_bytes());
    } else {
        out.extend_from_slice(&(section as u32).to_be_bytes());
    }
    out.extend_from_slice(&layers);
    out.extend_from_slice(&0u32.to_be_bytes());
    // The picture of the document is written as the flattened composite.
    out.extend_from_slice(&compression.code().to_be_bytes());
    out.extend_from_slice(&store_picture(
        &document.composite,
        document.width,
        document.height,
        document.depth,
        compression,
    )?);
    Ok(out)
}

/// Reads a document from the bytes that carry it.
pub fn decode(data: &[u8]) -> Result<Document, String> {
    let mut cursor = Cursor::new(data);
    let signature = cursor.take(4)?;
    if signature != SIGNATURE {
        return Err("the file does not start with the signature of the format".to_owned());
    }
    let version = cursor.u16()?;
    let large = match version {
        VERSION_BASE => false,
        VERSION_LARGE => true,
        other => return Err(format!("the document carries the unknown version {other}")),
    };
    cursor.take(6)?;
    let channels = cursor.u16()?;
    let height = cursor.u32()?;
    let width = cursor.u32()?;
    let depth_bits = cursor.u16()?;
    let color_mode = cursor.u16()?;
    if width == 0 || height == 0 {
        return Err("the document holds no picture".to_owned());
    }
    let depth = Depth::from_bits(depth_bits)
        .ok_or_else(|| format!("the document carries the depth {depth_bits}, which is not read"))?;
    let mode = ColorMode::from_code(color_mode).ok_or_else(|| {
        format!("the document carries the colour mode {color_mode}, which is not known")
    })?;
    // The colour mode block holds the palette of an indexed document.
    let mode_length = cursor.u32()? as usize;
    let mode_data = cursor.take(mode_length)?;
    // The image resource block holds the resources of the document.
    let resource_length = cursor.u32()? as usize;
    cursor.take(resource_length)?;
    // The layer and mask block holds the layers of the document.
    let layer_length = if large {
        cursor.u64()? as usize
    } else {
        cursor.u32()? as usize
    };
    let layer_data = cursor.take(layer_length)?;
    // The picture of the flattened document follows.
    let compression = Compression::from_code(cursor.u16()?)
        .ok_or("the document carries a compression that is not known")?;
    let picture = cursor.take(cursor.remaining())?;
    let layers = load_layers(layer_data, large, depth)?;
    let composite = load_composite(
        picture,
        width,
        height,
        depth,
        mode,
        channels,
        compression,
        mode_data,
    )?;
    Ok(Document {
        width,
        height,
        depth,
        color_mode: mode,
        layers,
        composite,
    })
}

/// Reads the flattened picture of a document and returns it as red, green and
/// blue planes with an alpha plane when the document carries one.
fn load_composite(
    picture: &[u8],
    width: u32,
    height: u32,
    depth: Depth,
    mode: ColorMode,
    channels: u16,
    compression: Compression,
    mode_data: &[u8],
) -> Result<Vec<Plane>, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("the picture of the document overflows")?;
    match mode {
        ColorMode::Rgb => {
            let count = channels as usize;
            if !(3..=4).contains(&count) {
                return Err(format!(
                    "the document carries {count} channels, which is not a picture with an optional alpha plane"
                ));
            }
            let planes = load_picture(picture, width, height, depth, count, compression)?;
            Ok(planes.into_iter().map(Plane::new).collect())
        }
        ColorMode::Grayscale => {
            let samples = load_picture(picture, width, height, depth, 1, compression)?;
            let samples = samples.into_iter().next().unwrap_or_default();
            Ok(vec![
                Plane::new(samples.clone()),
                Plane::new(samples.clone()),
                Plane::new(samples),
            ])
        }
        ColorMode::Indexed => {
            if mode_data.len() < 768 {
                return Err("the palette of the indexed document is short".to_owned());
            }
            let samples = load_picture(picture, width, height, depth, 1, compression)?;
            let samples = samples.into_iter().next().unwrap_or_default();
            let mut red = Vec::with_capacity(pixels);
            let mut green = Vec::with_capacity(pixels);
            let mut blue = Vec::with_capacity(pixels);
            for sample in samples {
                let index = (sample as usize) * 3;
                red.push(u16::from(mode_data[index]));
                green.push(u16::from(mode_data[index + 1]));
                blue.push(u16::from(mode_data[index + 2]));
            }
            Ok(vec![Plane::new(red), Plane::new(green), Plane::new(blue)])
        }
        other => Err(format!(
            "the colour mode {} of the document is not read",
            other.name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of a colour that changes from pixel to pixel.
    fn picture(width: u32, height: u32) -> Vec<u16> {
        let mut samples = Vec::with_capacity(width as usize * height as usize * 3);
        for index in 0..width as usize * height as usize {
            samples.push((index % 251) as u16);
            samples.push(((index * 3) % 241) as u16);
            samples.push(((index * 7) % 239) as u16);
        }
        samples
    }

    /// A document that holds one layer with the given picture.
    fn document(width: u32, height: u32, depth: Depth, alpha: bool) -> Document {
        let rgb = picture(width, height);
        let alpha_samples: Option<Vec<u16>> = if alpha {
            Some(
                (0..width as usize * height as usize)
                    .map(|index| (index % 256) as u16)
                    .collect(),
            )
        } else {
            None
        };
        Document::single_layer(
            width,
            height,
            depth,
            "Picture",
            &rgb,
            alpha_samples.as_deref(),
        )
    }

    #[test]
    fn the_run_length_encoding_round_trips() {
        let data = vec![7u8; 300];
        let packed = packbits_encode(&data);
        let back = packbits_decode(&packed, data.len()).expect("the row unpacks");
        assert_eq!(back, data);
    }

    #[test]
    fn the_run_length_encoding_refuses_a_short_row() {
        let error = packbits_decode(&[1, 2, 3], 8).expect_err("the row is short");
        assert!(error.contains("where 8 are needed"), "{error}");
    }

    #[test]
    fn the_prediction_starts_afresh_at_every_row() {
        let samples: Vec<u16> = (0..16u16).collect();
        let predicted = predict_samples(&samples, 4, 4, Depth::Sixteen);
        assert_eq!(predicted, vec![0, 1, 1, 1, 4, 1, 1, 1, 8, 1, 1, 1, 12, 1, 1, 1]);
        assert_eq!(unpredict_samples(&predicted, 4, 4, Depth::Sixteen), samples);
    }

    #[test]
    fn the_prediction_of_eight_bit_samples_wraps_inside_eight_bits() {
        let samples = vec![238u16, 6, 13];
        let predicted = predict_samples(&samples, 3, 1, Depth::Eight);
        assert_eq!(predicted, vec![238, 24, 7]);
        assert_eq!(unpredict_samples(&predicted, 3, 1, Depth::Eight), samples);
    }

    #[test]
    fn every_compression_carries_the_picture_back() {
        for compression in [
            Compression::Raw,
            Compression::Rle,
            Compression::Zip,
            Compression::ZipPrediction,
        ] {
            for depth in [Depth::Eight, Depth::Sixteen] {
                let source = document(9, 7, depth, true);
                let bytes = encode(&source, compression).expect("the document is written");
                let back = decode(&bytes).expect("the document is read");
                assert_eq!(back.width, source.width);
                assert_eq!(back.height, source.height);
                assert_eq!(back.depth, depth);
                assert_eq!(back.composite.len(), 4);
                for (plane, expected) in back.composite.iter().zip(source.composite.iter()) {
                    assert_eq!(plane.samples, expected.samples, "{compression:?}");
                }
                assert_eq!(back.layers.len(), 1);
                assert_eq!(back.layers[0].name, "Picture");
                assert_eq!(back.layers[0].channels.len(), 4);
                // Every colour of a pixel lands in the plane that carries it.
                let rgb = picture(9, 7);
                for (index, pixel) in rgb.chunks_exact(3).enumerate() {
                    assert_eq!(back.composite[0].samples[index], pixel[0]);
                    assert_eq!(back.composite[1].samples[index], pixel[1]);
                    assert_eq!(back.composite[2].samples[index], pixel[2]);
                }
                let transparency = back.layers[0]
                    .channels
                    .iter()
                    .find(|channel| channel.id == CHANNEL_TRANSPARENCY)
                    .expect("the layer carries its transparency");
                assert_eq!(
                    transparency.samples,
                    source.composite_alpha().expect("the picture has alpha").samples
                );
            }
        }
    }

    #[test]
    fn a_document_without_an_alpha_plane_carries_three_channels() {
        let source = document(5, 4, Depth::Eight, false);
        let bytes = encode(&source, Compression::Rle).expect("the document is written");
        let back = decode(&bytes).expect("the document is read");
        assert_eq!(back.composite.len(), 3);
        assert_eq!(back.layers[0].channels.len(), 3);
    }

    #[test]
    fn the_header_names_the_size_and_the_depth() {
        let source = document(4, 3, Depth::Sixteen, false);
        let bytes = encode(&source, Compression::Raw).expect("the document is written");
        assert_eq!(&bytes[..4], b"8BPS");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), VERSION_BASE);
        assert_eq!(u16::from_be_bytes([bytes[12], bytes[13]]), 3);
        assert_eq!(
            u32::from_be_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]),
            3
        );
        assert_eq!(
            u32::from_be_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]),
            4
        );
        assert_eq!(u16::from_be_bytes([bytes[22], bytes[23]]), 16);
    }

    #[test]
    fn a_file_without_the_signature_is_refused() {
        let error = decode(b"not a document").expect_err("the file is refused");
        assert!(error.contains("signature"), "{error}");
    }

    #[test]
    fn a_truncated_document_is_refused() {
        let source = document(4, 3, Depth::Eight, false);
        let bytes = encode(&source, Compression::Rle).expect("the document is written");
        let error = decode(&bytes[..bytes.len() / 2]).expect_err("the file is refused");
        assert!(error.contains("ends before"), "{error}");
    }
}
