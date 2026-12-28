//! PCX picture codec.
//!
//! A PCX file opens with a header of 128 bytes, carries the picture data as
//! one or more colour planes and, for an 8-bit paletted picture, ends with a
//! palette of 256 colours. The picture data is stored row by row: every row
//! holds one run of samples for each plane. The data is either stored as it
//! is or run-length encoded.
//!
//! The codec is the product's own; no third-party library takes part in it.

use std::collections::HashMap;

/// The manufacturer byte every PCX file carries.
pub const MANUFACTURER: u8 = 0x0A;

/// The size of the header that opens every PCX file.
pub const HEADER_BYTES: usize = 128;

/// The marker that precedes the palette of an 8-bit paletted picture.
pub const PALETTE_MARKER: u8 = 0x0C;

/// The number of colours an 8-bit paletted picture carries.
pub const PALETTE_COLOURS: usize = 256;

/// The size of the palette that follows an 8-bit paletted picture.
pub const PALETTE_BYTES: usize = PALETTE_COLOURS * 3;

/// The header version a paletted picture is written with.
const VERSION_PALETTE: u8 = 2;

/// The header version a true-colour picture is written with.
const VERSION_TRUECOLOUR: u8 = 5;

/// The resolution written into the header of a written picture.
const RESOLUTION: u16 = 72;

/// The header versions the reader knows.
const KNOWN_VERSIONS: [u8; 5] = [0, 2, 3, 4, 5];

/// The sample format of a PCX picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Eight bits per pixel with a palette of 256 colours.
    Palette8,
    /// Twenty-four bits per pixel as three colour planes.
    Rgb24,
    /// Thirty-two bits per pixel as three colour planes and an alpha plane.
    Rgba32,
}

impl PixelFormat {
    /// The name the operation reports for this format.
    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::Palette8 => "palette8",
            PixelFormat::Rgb24 => "rgb24",
            PixelFormat::Rgba32 => "rgba32",
        }
    }

    /// The number of planes the format stores.
    pub fn planes(self) -> usize {
        match self {
            PixelFormat::Palette8 => 1,
            PixelFormat::Rgb24 => 3,
            PixelFormat::Rgba32 => 4,
        }
    }
}

/// The way the picture data is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// Run-length encoded picture data.
    Rle,
    /// Picture data stored as it is.
    None,
}

impl Compression {
    /// The name the operation reports for this storage.
    pub fn name(self) -> &'static str {
        match self {
            Compression::Rle => "rle",
            Compression::None => "none",
        }
    }
}

/// A picture of 8-bit colour samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The red, green and blue samples of every pixel, three bytes each.
    pub rgb: Vec<u8>,
    /// The alpha sample of every pixel when the picture carries one.
    pub alpha: Option<Vec<u8>>,
}

impl Image {
    /// A picture of the given size.
    pub fn new(
        width: u32,
        height: u32,
        rgb: Vec<u8>,
        alpha: Option<Vec<u8>>,
    ) -> Result<Image, String> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "the picture size overflows".to_owned())?;
        if rgb.len() != pixels * 3 {
            return Err("the picture holds a wrong number of colour samples".into());
        }
        if let Some(plane) = &alpha {
            if plane.len() != pixels {
                return Err("the picture holds a wrong number of alpha samples".into());
            }
        }
        Ok(Image {
            width,
            height,
            rgb,
            alpha,
        })
    }

    /// The number of pixels in the picture.
    pub fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The colour of one pixel.
    pub fn colour(&self, pixel: usize) -> [u8; 3] {
        [
            self.rgb[pixel * 3],
            self.rgb[pixel * 3 + 1],
            self.rgb[pixel * 3 + 2],
        ]
    }
}

/// A written picture.
#[derive(Clone, Debug)]
pub struct Encoded {
    /// The bytes of the written file.
    pub bytes: Vec<u8>,
    /// The picture changed no sample: every colour of the picture is in the
    /// palette, or the format stores the colour samples themselves.
    pub exact: bool,
}

/// A picture read back from a file.
#[derive(Clone, Debug)]
pub struct Decoded {
    /// The picture the file carries.
    pub image: Image,
    /// The format the file carried.
    pub format: PixelFormat,
    /// The storage the file carried.
    pub compression: Compression,
}

/// Whether the bytes open a PCX picture.
pub fn looks_like_pcx(bytes: &[u8]) -> bool {
    bytes.len() >= HEADER_BYTES
        && bytes[0] == MANUFACTURER
        && KNOWN_VERSIONS.contains(&bytes[1])
        && bytes[2] <= 1
        && matches!(bytes[3], 1 | 2 | 4 | 8)
}

/// Write a picture as a PCX file.
pub fn encode(
    image: &Image,
    format: PixelFormat,
    compression: Compression,
) -> Result<Encoded, String> {
    let width = image.width as usize;
    let height = image.height as usize;
    if width == 0 || height == 0 {
        return Err("the picture holds no pixels".into());
    }
    if width > u16::MAX as usize || height > u16::MAX as usize {
        return Err("the picture is larger than the format holds".into());
    }
    if image.rgb.len() != width * height * 3 {
        return Err("the picture holds a wrong number of colour samples".into());
    }
    let bytes_per_line = width.next_multiple_of(2);
    if bytes_per_line > u16::MAX as usize {
        return Err("a picture row is longer than the format holds".into());
    }
    let planes = format.planes();

    let mut header = [0u8; HEADER_BYTES];
    header[0] = MANUFACTURER;
    header[1] = match format {
        PixelFormat::Palette8 => VERSION_PALETTE,
        PixelFormat::Rgb24 | PixelFormat::Rgba32 => VERSION_TRUECOLOUR,
    };
    header[2] = match compression {
        Compression::Rle => 1,
        Compression::None => 0,
    };
    header[3] = 8;
    header[4..6].copy_from_slice(&0u16.to_le_bytes());
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..10].copy_from_slice(&((width - 1) as u16).to_le_bytes());
    header[10..12].copy_from_slice(&((height - 1) as u16).to_le_bytes());
    header[12..14].copy_from_slice(&RESOLUTION.to_le_bytes());
    header[14..16].copy_from_slice(&RESOLUTION.to_le_bytes());
    header[65] = planes as u8;
    header[66..68].copy_from_slice(&(bytes_per_line as u16).to_le_bytes());
    header[68..70].copy_from_slice(&0u16.to_le_bytes());

    let mut data = vec![0u8; height * planes * bytes_per_line];
    let mut palette = None;
    let mut exact = true;
    match format {
        PixelFormat::Palette8 => {
            let quantised = quantise(&image.rgb);
            exact = quantised.exact;
            for row in 0..height {
                for column in 0..width {
                    data[row * bytes_per_line + column] = quantised.indices[row * width + column];
                }
            }
            palette = Some(quantised.entries);
        }
        PixelFormat::Rgb24 | PixelFormat::Rgba32 => {
            for row in 0..height {
                for column in 0..width {
                    let pixel = row * width + column;
                    for channel in 0..3 {
                        data[(row * planes + channel) * bytes_per_line + column] =
                            image.rgb[pixel * 3 + channel];
                    }
                    if format == PixelFormat::Rgba32 {
                        let sample = image.alpha.as_ref().map_or(255, |plane| plane[pixel]);
                        data[(row * planes + 3) * bytes_per_line + column] = sample;
                    }
                }
            }
        }
    }

    let mut bytes = Vec::with_capacity(HEADER_BYTES + data.len() + PALETTE_BYTES);
    bytes.extend_from_slice(&header);
    match compression {
        Compression::Rle => bytes.extend_from_slice(&run_length_encode(&data)),
        Compression::None => bytes.extend_from_slice(&data),
    }
    if let Some(entries) = palette {
        bytes.push(PALETTE_MARKER);
        for index in 0..PALETTE_COLOURS {
            let colour = entries.get(index).copied().unwrap_or([0, 0, 0]);
            bytes.extend_from_slice(&colour);
        }
    }
    Ok(Encoded { bytes, exact })
}

/// Read a picture from a PCX file.
pub fn decode(bytes: &[u8]) -> Result<Decoded, String> {
    if bytes.len() < HEADER_BYTES {
        return Err("the file is shorter than a PCX header".into());
    }
    if bytes[0] != MANUFACTURER {
        return Err("the file does not carry the PCX manufacturer byte".into());
    }
    let version = bytes[1];
    if !KNOWN_VERSIONS.contains(&version) {
        return Err(format!("the file carries the unknown PCX version {version}"));
    }
    let compression = match bytes[2] {
        0 => Compression::None,
        1 => Compression::Rle,
        other => return Err(format!("the file carries the unknown PCX encoding {other}")),
    };
    let bits = bytes[3];
    if bits != 8 {
        return Err(format!(
            "the file carries {bits} bits per pixel; only 8 bits per pixel is read"
        ));
    }
    let xmin = u32::from(u16::from_le_bytes([bytes[4], bytes[5]]));
    let ymin = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let xmax = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let ymax = u32::from(u16::from_le_bytes([bytes[10], bytes[11]]));
    if xmax < xmin || ymax < ymin {
        return Err("the file carries an empty picture window".into());
    }
    let width = (xmax - xmin + 1) as usize;
    let height = (ymax - ymin + 1) as usize;
    let planes = bytes[65];
    let format = match planes {
        1 => PixelFormat::Palette8,
        3 => PixelFormat::Rgb24,
        4 => PixelFormat::Rgba32,
        other => {
            return Err(format!(
                "the file carries {other} colour planes; 1, 3 and 4 planes are read"
            ))
        }
    };
    let planes = format.planes();
    let bytes_per_line = usize::from(u16::from_le_bytes([bytes[66], bytes[67]]));
    if bytes_per_line < width {
        return Err("the file carries fewer samples per row than its window needs".into());
    }

    let mut data_end = bytes.len();
    let mut palette = None;
    if planes == 1 && bytes.len() >= HEADER_BYTES + PALETTE_BYTES + 1 {
        let marker = bytes.len() - PALETTE_BYTES - 1;
        if bytes[marker] == PALETTE_MARKER {
            let mut entries = Vec::with_capacity(PALETTE_COLOURS);
            for index in 0..PALETTE_COLOURS {
                let at = marker + 1 + index * 3;
                entries.push([bytes[at], bytes[at + 1], bytes[at + 2]]);
            }
            palette = Some(entries);
            data_end = marker;
        }
    }

    let expected = height * planes * bytes_per_line;
    let data = &bytes[HEADER_BYTES..data_end];
    let raw = match compression {
        Compression::None => {
            if data.len() < expected {
                return Err("the file holds fewer picture bytes than its window needs".into());
            }
            data[..expected].to_vec()
        }
        Compression::Rle => run_length_decode(data, expected)?,
    };

    let mut rgb = vec![0u8; width * height * 3];
    let mut alpha = if planes == 4 {
        Some(vec![255u8; width * height])
    } else {
        None
    };
    for row in 0..height {
        for column in 0..width {
            let pixel = row * width + column;
            match format {
                PixelFormat::Palette8 => {
                    let index = usize::from(raw[row * bytes_per_line + column]);
                    let colour = match &palette {
                        Some(entries) => entries[index],
                        None => [index as u8, index as u8, index as u8],
                    };
                    rgb[pixel * 3] = colour[0];
                    rgb[pixel * 3 + 1] = colour[1];
                    rgb[pixel * 3 + 2] = colour[2];
                }
                PixelFormat::Rgb24 | PixelFormat::Rgba32 => {
                    for channel in 0..3 {
                        rgb[pixel * 3 + channel] =
                            raw[(row * planes + channel) * bytes_per_line + column];
                    }
                    if let Some(plane) = alpha.as_mut() {
                        plane[pixel] = raw[(row * planes + 3) * bytes_per_line + column];
                    }
                }
            }
        }
    }
    let image = Image::new(
        width as u32,
        height as u32,
        rgb,
        alpha,
    )?;
    Ok(Decoded {
        image,
        format,
        compression,
    })
}

/// Encode the picture data as a run of literal samples and repeated runs.
fn run_length_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 8 + 16);
    let mut at = 0;
    while at < data.len() {
        let value = data[at];
        let mut run = 1;
        while at + run < data.len() && data[at + run] == value && run < 63 {
            run += 1;
        }
        if run > 1 || value >= 0xC0 {
            out.push(0xC0 | run as u8);
            out.push(value);
        } else {
            out.push(value);
        }
        at += run;
    }
    out
}

/// Decode the picture data into its samples.
fn run_length_decode(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected);
    let mut at = 0;
    while out.len() < expected {
        let byte = *data
            .get(at)
            .ok_or_else(|| "the file ends inside its picture data".to_owned())?;
        at += 1;
        if byte & 0xC0 == 0xC0 {
            let count = usize::from(byte & 0x3F);
            let value = *data
                .get(at)
                .ok_or_else(|| "the file ends inside a run".to_owned())?;
            at += 1;
            if out.len() + count > expected {
                return Err("the file holds a run that runs past its picture".into());
            }
            out.resize(out.len() + count, value);
        } else {
            out.push(byte);
        }
    }
    Ok(out)
}

/// The palette of a picture and the index of every one of its pixels.
struct Quantised {
    /// The colours of the palette, in the order the indices name them.
    entries: Vec<[u8; 3]>,
    /// The palette index of every pixel.
    indices: Vec<u8>,
    /// The palette holds every colour of the picture.
    exact: bool,
}

/// Build the palette of a picture and the index of every one of its pixels.
///
/// A picture with at most 256 colours keeps every one of them, so the
/// paletted write changes no sample. A picture with more colours has its
/// colours split into 256 groups whose colours are averaged, so the write
/// brings the colours closer together.
fn quantise(rgb: &[u8]) -> Quantised {
    let pixels = rgb.len() / 3;
    let mut colours: Vec<u32> = Vec::new();
    let mut seen: HashMap<u32, u32> = HashMap::new();
    let mut pixel_colour: Vec<u32> = Vec::with_capacity(pixels);
    for pixel in 0..pixels {
        let colour = (u32::from(rgb[pixel * 3]) << 16)
            | (u32::from(rgb[pixel * 3 + 1]) << 8)
            | u32::from(rgb[pixel * 3 + 2]);
        let next = seen.len() as u32;
        let index = *seen.entry(colour).or_insert_with(|| {
            colours.push(colour);
            next
        });
        pixel_colour.push(index);
    }

    if colours.len() <= PALETTE_COLOURS {
        let entries = colours.iter().map(|colour| colour_bytes(*colour)).collect();
        let indices = pixel_colour.iter().map(|index| *index as u8).collect();
        return Quantised {
            entries,
            indices,
            exact: true,
        };
    }

    // Split the colours into groups: the group with the widest colour range
    // is split again, at its median, until the palette holds every group.
    let mut groups: Vec<Vec<u32>> = vec![(0..colours.len() as u32).collect()];
    while groups.len() < PALETTE_COLOURS {
        let mut chosen = None;
        let mut widest = 0u32;
        let mut largest = 0usize;
        for (index, group) in groups.iter().enumerate() {
            if group.len() < 2 {
                continue;
            }
            let range = colour_range(group, &colours);
            if chosen.is_none() || range > widest || (range == widest && group.len() > largest) {
                chosen = Some(index);
                widest = range;
                largest = group.len();
            }
        }
        let Some(index) = chosen else { break };
        let channel = widest_channel(&groups[index], &colours);
        let mut group = std::mem::take(&mut groups[index]);
        group.sort_by_key(|colour| {
            let value = colours[*colour as usize];
            (channel_value(value, channel), value)
        });
        let middle = group.len() / 2;
        let rest = group.split_off(middle);
        groups[index] = group;
        groups.push(rest);
    }

    let mut group_of = vec![0u32; colours.len()];
    for (index, group) in groups.iter().enumerate() {
        for colour in group {
            group_of[*colour as usize] = index as u32;
        }
    }
    let entries = groups
        .iter()
        .map(|group| {
            let mut sum = [0u64; 3];
            for colour in group {
                let value = colours[*colour as usize];
                sum[0] += u64::from((value >> 16) as u8);
                sum[1] += u64::from((value >> 8) as u8);
                sum[2] += u64::from(value as u8);
            }
            let count = group.len() as u64;
            [
                ((sum[0] + count / 2) / count) as u8,
                ((sum[1] + count / 2) / count) as u8,
                ((sum[2] + count / 2) / count) as u8,
            ]
        })
        .collect();
    let indices = pixel_colour
        .iter()
        .map(|colour| group_of[*colour as usize] as u8)
        .collect();
    Quantised {
        entries,
        indices,
        exact: false,
    }
}

/// The three colour samples of a packed colour.
fn colour_bytes(colour: u32) -> [u8; 3] {
    [
        (colour >> 16) as u8,
        (colour >> 8) as u8,
        colour as u8,
    ]
}

/// The colour of one channel of a packed colour.
fn channel_value(colour: u32, channel: usize) -> u8 {
    match channel {
        0 => (colour >> 16) as u8,
        1 => (colour >> 8) as u8,
        _ => colour as u8,
    }
}

/// The widest colour range of a group of colours.
fn colour_range(group: &[u32], colours: &[u32]) -> u32 {
    let mut lowest = [255u8; 3];
    let mut highest = [0u8; 3];
    for colour in group {
        let value = colours[*colour as usize];
        for channel in 0..3 {
            let sample = channel_value(value, channel);
            lowest[channel] = lowest[channel].min(sample);
            highest[channel] = highest[channel].max(sample);
        }
    }
    (0..3)
        .map(|channel| u32::from(highest[channel] - lowest[channel]))
        .max()
        .unwrap_or(0)
}

/// The channel a group of colours is split along.
fn widest_channel(group: &[u32], colours: &[u32]) -> usize {
    let mut lowest = [255u8; 3];
    let mut highest = [0u8; 3];
    for colour in group {
        let value = colours[*colour as usize];
        for channel in 0..3 {
            let sample = channel_value(value, channel);
            lowest[channel] = lowest[channel].min(sample);
            highest[channel] = highest[channel].max(sample);
        }
    }
    (0..3)
        .max_by_key(|channel| highest[*channel] - lowest[*channel])
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: u32, height: u32) -> Image {
        let pixels = (width * height) as usize;
        let rgb = (0..pixels)
            .flat_map(|pixel| [(pixel % 256) as u8, 0x20, 0x40])
            .collect();
        Image::new(width, height, rgb, None).expect("the picture is built")
    }

    #[test]
    fn a_true_colour_picture_survives_the_trip() {
        let image = picture(7, 5);
        let encoded = encode(&image, PixelFormat::Rgb24, Compression::Rle).expect("the write works");
        assert!(encoded.exact);
        let decoded = decode(&encoded.bytes).expect("the file reads back");
        assert_eq!(decoded.format, PixelFormat::Rgb24);
        assert_eq!(decoded.compression, Compression::Rle);
        assert_eq!(decoded.image.width, 7);
        assert_eq!(decoded.image.height, 5);
        assert_eq!(decoded.image.rgb, image.rgb);
    }

    #[test]
    fn an_uncompressed_picture_survives_the_trip() {
        let image = picture(4, 4);
        let encoded = encode(&image, PixelFormat::Rgb24, Compression::None).expect("the write works");
        let decoded = decode(&encoded.bytes).expect("the file reads back");
        assert_eq!(decoded.compression, Compression::None);
        assert_eq!(decoded.image.rgb, image.rgb);
    }

    #[test]
    fn a_paletted_picture_keeps_every_colour_it_has() {
        let rgb = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
        let image = Image::new(3, 1, rgb.clone(), None).expect("the picture is built");
        let encoded = encode(&image, PixelFormat::Palette8, Compression::Rle).expect("the write works");
        assert!(encoded.exact, "three colours fit in the palette");
        let decoded = decode(&encoded.bytes).expect("the file reads back");
        assert_eq!(decoded.format, PixelFormat::Palette8);
        assert_eq!(decoded.image.rgb, rgb);
    }

    #[test]
    fn a_paletted_picture_with_too_many_colours_is_grouped() {
        let rgb = (0..300u32)
            .flat_map(|colour| [(colour % 256) as u8, (colour / 256) as u8, 0x10])
            .collect();
        let image = Image::new(300, 1, rgb, None).expect("the picture is built");
        let encoded = encode(&image, PixelFormat::Palette8, Compression::Rle).expect("the write works");
        assert!(!encoded.exact, "three hundred colours do not fit in the palette");
        let decoded = decode(&encoded.bytes).expect("the file reads back");
        assert_eq!(decoded.image.width, 300);
        assert_eq!(decoded.image.height, 1);
    }

    #[test]
    fn an_alpha_plane_survives_the_trip() {
        let rgb = vec![1, 2, 3, 4, 5, 6];
        let alpha = vec![7, 8];
        let image = Image::new(2, 1, rgb, Some(alpha)).expect("the picture is built");
        let encoded = encode(&image, PixelFormat::Rgba32, Compression::Rle).expect("the write works");
        let decoded = decode(&encoded.bytes).expect("the file reads back");
        assert_eq!(decoded.format, PixelFormat::Rgba32);
        assert_eq!(decoded.image.alpha, Some(vec![7, 8]));
        assert_eq!(decoded.image.rgb, vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn a_picture_without_an_alpha_plane_is_written_opaque() {
        let image = picture(2, 2);
        let encoded = encode(&image, PixelFormat::Rgba32, Compression::Rle).expect("the write works");
        let decoded = decode(&encoded.bytes).expect("the file reads back");
        assert_eq!(decoded.image.alpha, Some(vec![255; 4]));
    }

    #[test]
    fn a_run_of_equal_samples_is_one_run() {
        let encoded = run_length_encode(&[7; 300]);
        assert_eq!(encoded.len(), 10);
        assert_eq!(encoded[0], 0xC0 | 63);
        assert_eq!(encoded[1], 7);
    }

    #[test]
    fn a_sample_that_looks_like_a_run_is_written_as_one() {
        let encoded = run_length_encode(&[0xC5]);
        assert_eq!(encoded, vec![0xC1, 0xC5]);
        assert_eq!(run_length_decode(&encoded, 1).unwrap(), vec![0xC5]);
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let image = picture(4, 4);
        let encoded = encode(&image, PixelFormat::Rgb24, Compression::Rle).expect("the write works");
        let cut = &encoded.bytes[..encoded.bytes.len() - 4];
        assert!(decode(cut).is_err(), "a truncated file is refused");
    }

    #[test]
    fn a_file_that_is_not_a_picture_is_refused() {
        assert!(decode(&[0u8; 200]).is_err());
        assert!(!looks_like_pcx(&[0u8; 200]));
    }
}
