//! The studio compositor: a scene graph, a pixel compositor with a filter
//! chain, a preview and program transition engine, a multi-track audio mixer
//! and the scene collection store.
//!
//! Every part of the module is pure Rust over plain buffers, so a scene can be
//! built, edited, rendered and saved without a capture device, a display or a
//! sound card being present. The module owns no global state and starts no
//! process; a caller supplies the frames of its live sources through
//! [`FrameProvider`] and supplies the audio through [`MixInput`] values.
//!
//! The picture side works in RGBA8. A frame may also be carried as BGRA8, as
//! BT.709 full-range 4:4:4 or as BT.709 full-range 4:2:0; the compositor
//! converts a frame to RGBA on entry, and a YUV frame has no alpha channel, so
//! a source that carries one is opaque.
//!
//! The module is self-contained: it names no module of the crate and uses only
//! the standard library and the crate's own JSON dependency.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// The result every fallible operation of the module returns. The message
/// names what was asked for and what was wrong with it.
pub type R<T> = Result<T, String>;

/// A point or an offset, in canvas pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    /// The origin.
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };

    /// A point at the given coordinates.
    pub fn new(x: f32, y: f32) -> Vec2 {
        Vec2 { x, y }
    }
}

/// A rectangle in source pixels; the origin is the top-left corner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    /// A rectangle with the given origin and size.
    pub fn new(x: i32, y: i32, width: u32, height: u32) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    /// The x coordinate just past the right edge.
    pub fn right(&self) -> i32 {
        self.x + self.width as i32
    }

    /// The y coordinate just past the bottom edge.
    pub fn bottom(&self) -> i32 {
        self.y + self.height as i32
    }
}

/// Where a layer sits inside the canvas bounds when the layer is smaller than
/// the bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Alignment {
    /// Centred on both axes.
    #[default]
    Center,
    TopLeft,
    Top,
    TopRight,
    Left,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

impl Alignment {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            Alignment::Center => "center",
            Alignment::TopLeft => "top_left",
            Alignment::Top => "top",
            Alignment::TopRight => "top_right",
            Alignment::Left => "left",
            Alignment::Right => "right",
            Alignment::BottomLeft => "bottom_left",
            Alignment::Bottom => "bottom",
            Alignment::BottomRight => "bottom_right",
        }
    }

    /// The alignment a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Alignment> {
        Some(match name {
            "center" => Alignment::Center,
            "top_left" => Alignment::TopLeft,
            "top" => Alignment::Top,
            "top_right" => Alignment::TopRight,
            "left" => Alignment::Left,
            "right" => Alignment::Right,
            "bottom_left" => Alignment::BottomLeft,
            "bottom" => Alignment::Bottom,
            "bottom_right" => Alignment::BottomRight,
            _ => return None,
        })
    }

    /// The offset of a layer of the given size inside bounds of the given
    /// size. The offset may be negative when the layer is larger than the
    /// bounds; the caller clips.
    pub fn offset(&self, bounds: (u32, u32), size: (u32, u32)) -> (i32, i32) {
        let slack_x = bounds.0 as i32 - size.0 as i32;
        let slack_y = bounds.1 as i32 - size.1 as i32;
        let x = match self {
            Alignment::TopLeft | Alignment::Left | Alignment::BottomLeft => 0,
            Alignment::Top | Alignment::Center | Alignment::Bottom => slack_x / 2,
            Alignment::TopRight | Alignment::Right | Alignment::BottomRight => slack_x,
        };
        let y = match self {
            Alignment::TopLeft | Alignment::Top | Alignment::TopRight => 0,
            Alignment::Left | Alignment::Center | Alignment::Right => slack_y / 2,
            Alignment::BottomLeft | Alignment::Bottom | Alignment::BottomRight => slack_y,
        };
        (x, y)
    }
}

/// A colour whose three channels run from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rgb {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl Rgb {
    /// The colour with no light in it.
    pub const BLACK: Rgb = Rgb {
        r: 0.0,
        g: 0.0,
        b: 0.0,
    };

    /// The colour with full light in every channel.
    pub const WHITE: Rgb = Rgb {
        r: 1.0,
        g: 1.0,
        b: 1.0,
    };

    /// A colour with the given channels.
    pub fn new(r: f32, g: f32, b: f32) -> Rgb {
        Rgb { r, g, b }
    }

    /// The colour of a pixel, whose channels run from 0 to 255.
    pub fn from_rgb8(pixel: [u8; 3]) -> Rgb {
        Rgb {
            r: pixel[0] as f32 / 255.0,
            g: pixel[1] as f32 / 255.0,
            b: pixel[2] as f32 / 255.0,
        }
    }

    /// The colour as a pixel, whose channels run from 0 to 255.
    pub fn to_rgb8(self) -> [u8; 3] {
        let level = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
        [level(self.r), level(self.g), level(self.b)]
    }

    /// The luma of the colour, weighted by the Rec.709 coefficients.
    pub fn luma(self) -> f32 {
        0.2126 * self.r + 0.7152 * self.g + 0.0722 * self.b
    }

    /// The colour as a luma and a pair of chroma values, each from 0 to 1.
    /// The chroma of a grey colour is one half.
    pub fn ycbcr(self) -> (f32, f32, f32) {
        let y = self.luma();
        let cb = (self.b - y) / 1.8556 + 0.5;
        let cr = (self.r - y) / 1.5748 + 0.5;
        (y, cb, cr)
    }
}

/// The layout of the bytes a frame carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Four interleaved bytes per pixel: red, green, blue, alpha.
    Rgba8,
    /// Four interleaved bytes per pixel: blue, green, red, alpha.
    Bgra8,
    /// A luma plane at full size and two chroma planes at half size, in that
    /// order.
    Yuv420p,
    /// A luma plane and two chroma planes, each at full size, in that order.
    Yuv444p,
}

impl PixelFormat {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            PixelFormat::Rgba8 => "rgba8",
            PixelFormat::Bgra8 => "bgra8",
            PixelFormat::Yuv420p => "yuv420p",
            PixelFormat::Yuv444p => "yuv444p",
        }
    }

    /// The format a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<PixelFormat> {
        Some(match name {
            "rgba8" => PixelFormat::Rgba8,
            "bgra8" => PixelFormat::Bgra8,
            "yuv420p" => PixelFormat::Yuv420p,
            "yuv444p" => PixelFormat::Yuv444p,
            _ => return None,
        })
    }

    /// True when the bytes are laid out in separate planes.
    pub fn is_planar(&self) -> bool {
        matches!(self, PixelFormat::Yuv420p | PixelFormat::Yuv444p)
    }

    /// True when the layout carries an alpha channel.
    pub fn has_alpha(&self) -> bool {
        matches!(self, PixelFormat::Rgba8 | PixelFormat::Bgra8)
    }

    /// The number of bytes a frame of the given size holds in this layout.
    pub fn byte_len(&self, width: u32, height: u32) -> usize {
        let w = width as usize;
        let h = height as usize;
        match self {
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => w * h * 4,
            PixelFormat::Yuv444p => w * h * 3,
            PixelFormat::Yuv420p => {
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                w * h + cw * ch * 2
            }
        }
    }
}

/// A picture buffer: the pixels of one image, in one layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub data: Vec<u8>,
}

impl Frame {
    /// A frame of the given size and layout, filled with zeroes.
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Frame {
        Frame {
            width,
            height,
            format,
            data: vec![0u8; format.byte_len(width, height)],
        }
    }

    /// A frame of the given size and layout, every pixel the given colour.
    pub fn solid(width: u32, height: u32, format: PixelFormat, colour: Rgb) -> Frame {
        let mut frame = Frame::new(width, height, format);
        match format {
            PixelFormat::Rgba8 => {
                let pixel = [colour.to_rgb8()[0], colour.to_rgb8()[1], colour.to_rgb8()[2], 255];
                for chunk in frame.data.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&pixel);
                }
            }
            PixelFormat::Bgra8 => {
                let rgb = colour.to_rgb8();
                let pixel = [rgb[2], rgb[1], rgb[0], 255];
                for chunk in frame.data.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&pixel);
                }
            }
            PixelFormat::Yuv444p => {
                let (y, u, v) = rgb_to_yuv(colour);
                let plane = width as usize * height as usize;
                for i in 0..plane {
                    frame.data[i] = y;
                    frame.data[plane + i] = u;
                    frame.data[plane * 2 + i] = v;
                }
            }
            PixelFormat::Yuv420p => {
                let (y, u, v) = rgb_to_yuv(colour);
                let luma = width as usize * height as usize;
                let chroma_w = width as usize / 2 + (width as usize) % 2;
                let chroma_h = height as usize / 2 + (height as usize) % 2;
                for i in 0..luma {
                    frame.data[i] = y;
                }
                for i in 0..chroma_w * chroma_h {
                    frame.data[luma + i] = u;
                    frame.data[luma + chroma_w * chroma_h + i] = v;
                }
            }
        }
        frame
    }

    /// A frame carrying the given red, green, blue and alpha bytes, four per
    /// pixel, row by row.
    pub fn from_rgba(width: u32, height: u32, pixels: Vec<u8>) -> R<Frame> {
        let wanted = width as usize * height as usize * 4;
        if pixels.len() != wanted {
            return Err(format!(
                "a {width} by {height} frame needs {wanted} bytes, {} were given",
                pixels.len()
            ));
        }
        Ok(Frame {
            width,
            height,
            format: PixelFormat::Rgba8,
            data: pixels,
        })
    }

    /// A frame carrying the given bytes in the given layout.
    pub fn from_bytes(width: u32, height: u32, format: PixelFormat, bytes: Vec<u8>) -> R<Frame> {
        let wanted = format.byte_len(width, height);
        if bytes.len() != wanted {
            return Err(format!(
                "a {width} by {height} {format:?} frame needs {wanted} bytes, {} were given",
                bytes.len()
            ));
        }
        Ok(Frame {
            width,
            height,
            format,
            data: bytes,
        })
    }

    /// The pixel at the given position, as red, green, blue and alpha bytes.
    pub fn pixel(&self, x: u32, y: u32) -> R<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return Err(format!(
                "the pixel {x},{y} lies outside a {} by {} frame",
                self.width, self.height
            ));
        }
        match self.format {
            PixelFormat::Rgba8 => {
                let at = (y as usize * self.width as usize + x as usize) * 4;
                Ok([
                    self.data[at],
                    self.data[at + 1],
                    self.data[at + 2],
                    self.data[at + 3],
                ])
            }
            PixelFormat::Bgra8 => {
                let at = (y as usize * self.width as usize + x as usize) * 4;
                Ok([
                    self.data[at + 2],
                    self.data[at + 1],
                    self.data[at],
                    self.data[at + 3],
                ])
            }
            PixelFormat::Yuv444p => {
                let at = y as usize * self.width as usize + x as usize;
                let plane = self.width as usize * self.height as usize;
                let y = self.data[at] as f32 / 255.0;
                let u = self.data[plane + at] as f32 / 255.0;
                let v = self.data[plane * 2 + at] as f32 / 255.0;
                Ok(yuv_to_rgba(y, u, v))
            }
            PixelFormat::Yuv420p => {
                let at = y as usize * self.width as usize + x as usize;
                let luma = self.width as usize * self.height as usize;
                let chroma_w = self.width as usize / 2 + (self.width as usize) % 2;
                let chroma_h = self.height as usize / 2 + (self.height as usize) % 2;
                let cy = (y as usize / 2).min(chroma_h.saturating_sub(1));
                let cx = (x as usize / 2).min(chroma_w.saturating_sub(1));
                let y = self.data[at] as f32 / 255.0;
                let u = self.data[luma + cy * chroma_w + cx] as f32 / 255.0;
                let v = self.data[luma + chroma_w * chroma_h + cy * chroma_w + cx] as f32 / 255.0;
                Ok(yuv_to_rgba(y, u, v))
            }
        }
    }

    /// The pixels of the frame as red, green, blue and alpha bytes, four per
    /// pixel, row by row. A frame with no alpha channel reads as opaque.
    pub fn to_rgba(&self) -> Vec<u8> {
        match self.format {
            PixelFormat::Rgba8 => self.data.clone(),
            PixelFormat::Bgra8 => {
                let mut out = vec![0u8; self.data.len()];
                for (src, dst) in self.data.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = src[3];
                }
                out
            }
            PixelFormat::Yuv444p => {
                let plane = self.width as usize * self.height as usize;
                let mut out = vec![0u8; plane * 4];
                for i in 0..plane {
                    let y = self.data[i] as f32 / 255.0;
                    let u = self.data[plane + i] as f32 / 255.0;
                    let v = self.data[plane * 2 + i] as f32 / 255.0;
                    let pixel = yuv_to_rgba(y, u, v);
                    out[i * 4..i * 4 + 4].copy_from_slice(&pixel);
                }
                out
            }
            PixelFormat::Yuv420p => {
                let luma = self.width as usize * self.height as usize;
                let chroma_w = self.width as usize / 2 + (self.width as usize) % 2;
                let chroma_h = self.height as usize / 2 + (self.height as usize) % 2;
                let mut out = vec![0u8; luma * 4];
                for y in 0..self.height as usize {
                    for x in 0..self.width as usize {
                        let cy = (y / 2).min(chroma_h.saturating_sub(1));
                        let cx = (x / 2).min(chroma_w.saturating_sub(1));
                        let luma_value = self.data[y * self.width as usize + x] as f32 / 255.0;
                        let u = self.data[luma + cy * chroma_w + cx] as f32 / 255.0;
                        let v =
                            self.data[luma + chroma_w * chroma_h + cy * chroma_w + cx] as f32 / 255.0;
                        let pixel = yuv_to_rgba(luma_value, u, v);
                        let at = (y * self.width as usize + x) * 4;
                        out[at..at + 4].copy_from_slice(&pixel);
                    }
                }
                out
            }
        }
    }

    /// A frame of the given layout holding the given red, green, blue and
    /// alpha bytes. A layout with no alpha channel reads the alpha as opaque.
    pub fn from_rgba_bytes(width: u32, height: u32, format: PixelFormat, bytes: &[u8]) -> R<Frame> {
        if bytes.len() != width as usize * height as usize * 4 {
            return Err("the pixel bytes do not match the frame size".into());
        }
        match format {
            PixelFormat::Rgba8 => {
                let mut frame = Frame::new(width, height, format);
                frame.data.copy_from_slice(bytes);
                Ok(frame)
            }
            PixelFormat::Bgra8 => {
                let mut frame = Frame::new(width, height, format);
                for (src, dst) in bytes.chunks_exact(4).zip(frame.data.chunks_exact_mut(4)) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = src[3];
                }
                Ok(frame)
            }
            PixelFormat::Yuv444p | PixelFormat::Yuv420p => {
                let mut frame = Frame::new(width, height, format);
                let plane = width as usize * height as usize;
                for i in 0..plane {
                    let r = bytes[i * 4] as f32 / 255.0;
                    let g = bytes[i * 4 + 1] as f32 / 255.0;
                    let b = bytes[i * 4 + 2] as f32 / 255.0;
                    let (y, u, v) = rgb_to_yuv(Rgb { r, g, b });
                    frame.data[i] = y;
                    if format == PixelFormat::Yuv444p {
                        frame.data[plane + i] = u;
                        frame.data[plane * 2 + i] = v;
                    }
                }
                if format == PixelFormat::Yuv420p {
                    let chroma_w = width as usize / 2 + (width as usize) % 2;
                    let chroma_h = height as usize / 2 + (height as usize) % 2;
                    for y in 0..chroma_h {
                        for x in 0..chroma_w {
                            let sx = (x * 2).min(width as usize - 1);
                            let sy = (y * 2).min(height as usize - 1);
                            let at = sy * width as usize + sx;
                            let r = bytes[at * 4] as f32 / 255.0;
                            let g = bytes[at * 4 + 1] as f32 / 255.0;
                            let b = bytes[at * 4 + 2] as f32 / 255.0;
                            let (_, u, v) = rgb_to_yuv(Rgb { r, g, b });
                            frame.data[plane + y * chroma_w + x] = u;
                            frame.data[plane + chroma_w * chroma_h + y * chroma_w + x] = v;
                        }
                    }
                }
                Ok(frame)
            }
        }
    }
}

/// The colour of a luma and a pair of chroma values, as a pixel. The matrix is
/// BT.709 over a full range, so a luma of 255 is white.
fn yuv_to_rgba(y: f32, u: f32, v: f32) -> [u8; 4] {
    let cb = u - 0.5;
    let cr = v - 0.5;
    let r = y + 1.5748 * cr;
    let g = y - 0.187324 * cb - 0.468124 * cr;
    let b = y + 1.8556 * cb;
    let level = |value: f32| (value * 255.0).round().clamp(0.0, 255.0) as u8;
    [level(r), level(g), level(b), 255]
}

/// The luma and the pair of chroma values of a colour.
fn rgb_to_yuv(colour: Rgb) -> (u8, u8, u8) {
    let (y, cb, cr) = colour.ycbcr();
    let level = |value: f32| (value * 255.0).round().clamp(0.0, 255.0) as u8;
    (level(y), level(cb), level(cr))
}

/// A three-dimensional colour lookup table: a cube of colours sampled on a
/// regular grid, interpolated between its entries.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3d {
    /// The number of entries along each axis of the cube.
    pub size: u32,
    /// The lowest input value of each channel.
    pub domain_min: [f32; 3],
    /// The highest input value of each channel.
    pub domain_max: [f32; 3],
    /// The entries of the cube. The red index moves fastest, then the green
    /// index, then the blue index.
    pub table: Vec<[f32; 3]>,
}

impl Lut3d {
    /// A cube of the given size that leaves every colour as it is.
    pub fn identity(size: u32) -> Lut3d {
        let side = size.max(2);
        let mut table = Vec::with_capacity((side * side * side) as usize);
        for b in 0..side {
            for g in 0..side {
                for r in 0..side {
                    let last = side - 1;
                    table.push([
                        r as f32 / last as f32,
                        g as f32 / last as f32,
                        b as f32 / last as f32,
                    ]);
                }
            }
        }
        Lut3d {
            size: side,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table,
        }
    }

    /// The cube a stored cube file holds.
    ///
    /// The file names its size, its input range and its entries; a file whose
    /// entries do not match its size is refused rather than read partly.
    pub fn parse_cube(text: &str) -> R<Lut3d> {
        let mut size: Option<u32> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut entries: Vec<[f32; 3]> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut words = line.split_whitespace();
            let keyword = words.next().unwrap_or_default();
            match keyword {
                "TITLE" => continue,
                "LUT_3D_SIZE" => {
                    let value = words
                        .next()
                        .and_then(|word| word.parse::<u32>().ok())
                        .ok_or_else(|| {
                            format!("cube line {}: the size needs a number", number + 1)
                        })?;
                    size = Some(value);
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" => {
                    let mut range = [0.0f32; 3];
                    for slot in range.iter_mut() {
                        *slot = words.next().and_then(|word| word.parse::<f32>().ok()).ok_or_else(
                            || format!("cube line {}: the range needs three numbers", number + 1),
                        )?;
                    }
                    if keyword == "DOMAIN_MIN" {
                        domain_min = range;
                    } else {
                        domain_max = range;
                    }
                }
                _ => {
                    // An entry of the cube is three numbers with no name in
                    // front of them, so the first word is the first number.
                    let mut entry = [0.0f32; 3];
                    let mut numbers = std::iter::once(keyword).chain(words);
                    for slot in entry.iter_mut() {
                        *slot = numbers.next().and_then(|word| word.parse::<f32>().ok()).ok_or_else(
                            || format!("cube line {}: an entry needs three numbers", number + 1),
                        )?;
                    }
                    entries.push(entry);
                }
            }
        }
        let size = size.ok_or("the cube file names no size")?;
        if size < 2 {
            return Err(format!("a cube of size {size} holds no room for an entry"));
        }
        let wanted = (size as usize) * (size as usize) * (size as usize);
        if entries.len() != wanted {
            return Err(format!(
                "the cube file holds {} entries, its size needs {wanted}",
                entries.len()
            ));
        }
        Ok(Lut3d {
            size,
            domain_min,
            domain_max,
            table: entries,
        })
    }

    /// The cube file that holds this cube.
    pub fn to_cube_text(&self) -> String {
        let mut text = String::new();
        text.push_str(&format!("LUT_3D_SIZE {}\n", self.size));
        text.push_str(&format!(
            "DOMAIN_MIN {} {} {}\n",
            self.domain_min[0], self.domain_min[1], self.domain_min[2]
        ));
        text.push_str(&format!(
            "DOMAIN_MAX {} {} {}\n",
            self.domain_max[0], self.domain_max[1], self.domain_max[2]
        ));
        let side = self.size as usize;
        for b in 0..side {
            for g in 0..side {
                for r in 0..side {
                    let entry = self.table[(b * side + g) * side + r];
                    text.push_str(&format!("{} {} {}\n", entry[0], entry[1], entry[2]));
                }
            }
        }
        text
    }

    /// The colour the cube maps the given colour to, interpolated between the
    /// entries of the cube.
    pub fn apply(&self, colour: [f32; 3]) -> [f32; 3] {
        let side = self.size.max(2) as usize;
        let last = (side - 1) as f32;
        let mut grid = [0.0f32; 3];
        for channel in 0..3 {
            let span = self.domain_max[channel] - self.domain_min[channel];
            let scaled = if span.abs() < f32::EPSILON {
                0.0
            } else {
                (colour[channel] - self.domain_min[channel]) / span
            };
            grid[channel] = (scaled.clamp(0.0, 1.0) * last).clamp(0.0, last);
        }
        let low = [
            grid[0].floor() as usize,
            grid[1].floor() as usize,
            grid[2].floor() as usize,
        ];
        let high = [
            (low[0] + 1).min(side - 1),
            (low[1] + 1).min(side - 1),
            (low[2] + 1).min(side - 1),
        ];
        let blend = [
            grid[0] - low[0] as f32,
            grid[1] - low[1] as f32,
            grid[2] - low[2] as f32,
        ];
        let mut out = [0.0f32; 3];
        for corner in 0..8 {
            let weight = if corner & 1 == 0 {
                1.0 - blend[0]
            } else {
                blend[0]
            } * if corner & 2 == 0 {
                1.0 - blend[1]
            } else {
                blend[1]
            } * if corner & 4 == 0 {
                1.0 - blend[2]
            } else {
                blend[2]
            };
            if weight == 0.0 {
                continue;
            }
            let r = if corner & 1 == 0 { low[0] } else { high[0] };
            let g = if corner & 2 == 0 { low[1] } else { high[1] };
            let b = if corner & 4 == 0 { low[2] } else { high[2] };
            let entry = self.table[(b * side + g) * side + r];
            for channel in 0..3 {
                out[channel] += entry[channel] * weight;
            }
        }
        out
    }
}

/// The border a crop and pad filter adds around a picture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl Pad {
    /// A border with the given width on every side.
    pub fn uniform(width: u32) -> Pad {
        Pad {
            left: width,
            top: width,
            right: width,
            bottom: width,
        }
    }
}

/// One step of a source's filter chain.
#[derive(Clone, Debug, PartialEq)]
pub enum Filter {
    /// Drops the pixels close to the key colour, so the layers below show
    /// through. The similarity is the share of the key colour's own chroma
    /// distance that is keyed out, and the smoothness is the band beyond it
    /// that fades back to full opacity. The spill is the share of the colour
    /// that leaked into the keyed channel that is taken back.
    ChromaKey {
        key: Rgb,
        similarity: f32,
        smoothness: f32,
        spill: f32,
    },
    /// Keeps the pixels whose luma falls between the two bounds. A pixel below
    /// the low bound is dropped, a pixel above the high bound is kept, and the
    /// band between them fades in.
    LumaKey { low: f32, high: f32 },
    /// Moves the brightness, the contrast, the saturation, the tone curve and
    /// the hue of every pixel, in that order.
    ColorCorrection {
        brightness: f32,
        contrast: f32,
        saturation: f32,
        gamma: f32,
        hue_degrees: f32,
    },
    /// Maps every colour through a three-dimensional lookup table.
    Lut3d { lut: Lut3d },
    /// Cuts a rectangle out of the picture and surrounds it with a border.
    CropPad {
        crop: Option<Rect>,
        pad: Option<Pad>,
        fill: Rgb,
    },
    /// Sharpens the picture by the given amount, where no amount leaves it as
    /// it is.
    Sharpen { amount: f32 },
    /// Resizes the picture to the given size.
    Scale { width: u32, height: u32 },
}

impl Filter {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            Filter::ChromaKey { .. } => "chroma_key",
            Filter::LumaKey { .. } => "luma_key",
            Filter::ColorCorrection { .. } => "color_correction",
            Filter::Lut3d { .. } => "lut3d",
            Filter::CropPad { .. } => "crop_pad",
            Filter::Sharpen { .. } => "sharpen",
            Filter::Scale { .. } => "scale",
        }
    }
}

/// The filter chain of a source, applied in the order the source lists it.
pub fn apply_filters(frame: &mut Frame, chain: &[Filter]) -> R<()> {
    for filter in chain {
        apply_filter(frame, filter)?;
    }
    Ok(())
}

/// One filter, applied to the frame in place.
pub fn apply_filter(frame: &mut Frame, filter: &Filter) -> R<()> {
    match filter {
        Filter::ChromaKey {
            key,
            similarity,
            smoothness,
            spill,
        } => {
            if !frame.format.has_alpha() {
                return Err(format!(
                    "the {} layout carries no alpha channel, so a chroma key cannot be applied to it",
                    frame.format.name()
                ));
            }
            let pixels = frame.to_rgba();
            let keyed = chroma_key_pixels(&pixels, *key, *similarity, *smoothness, *spill);
            frame.data = keyed;
            Ok(())
        }
        Filter::LumaKey { low, high } => {
            if !frame.format.has_alpha() {
                return Err(format!(
                    "the {} layout carries no alpha channel, so a luma key cannot be applied to it",
                    frame.format.name()
                ));
            }
            let pixels = frame.to_rgba();
            let keyed = luma_key_pixels(&pixels, *low, *high);
            frame.data = keyed;
            Ok(())
        }
        Filter::ColorCorrection {
            brightness,
            contrast,
            saturation,
            gamma,
            hue_degrees,
        } => {
            let pixels = frame.to_rgba();
            let corrected = correct_pixels(
                &pixels,
                *brightness,
                *contrast,
                *saturation,
                *gamma,
                *hue_degrees,
            );
            let updated = Frame::from_rgba_bytes(frame.width, frame.height, frame.format, &corrected)?;
            *frame = updated;
            Ok(())
        }
        Filter::Lut3d { lut } => {
            let pixels = frame.to_rgba();
            let mapped = lut_pixels(&pixels, lut);
            let updated = Frame::from_rgba_bytes(frame.width, frame.height, frame.format, &mapped)?;
            *frame = updated;
            Ok(())
        }
        Filter::CropPad { crop, pad, fill } => {
            let pixels = frame.to_rgba();
            let cropped = crop_pixels(&pixels, frame.width, frame.height, crop.as_ref())?;
            let (mut width, mut height) = (frame.width, frame.height);
            if let Some(crop) = crop.as_ref() {
                width = crop.width;
                height = crop.height;
            }
            let padded = pad_pixels(&cropped, width, height, pad.as_ref(), *fill);
            let (final_width, final_height) = match pad {
                Some(pad) => (
                    width + pad.left + pad.right,
                    height + pad.top + pad.bottom,
                ),
                None => (width, height),
            };
            let updated = Frame::from_rgba_bytes(final_width, final_height, frame.format, &padded)?;
            *frame = updated;
            Ok(())
        }
        Filter::Sharpen { amount } => {
            let pixels = frame.to_rgba();
            let sharpened = sharpen_pixels(&pixels, frame.width, frame.height, *amount);
            let updated = Frame::from_rgba_bytes(frame.width, frame.height, frame.format, &sharpened)?;
            *frame = updated;
            Ok(())
        }
        Filter::Scale { width, height } => {
            let pixels = frame.to_rgba();
            let resized = resize_pixels(&pixels, frame.width, frame.height, *width, *height)?;
            let updated = Frame::from_rgba_bytes(*width, *height, frame.format, &resized)?;
            *frame = updated;
            Ok(())
        }
    }
}

/// The pixels of a picture with the pixels close to the key colour dropped.
fn chroma_key_pixels(
    pixels: &[u8],
    key: Rgb,
    similarity: f32,
    smoothness: f32,
    spill: f32,
) -> Vec<u8> {
    let similarity = similarity.clamp(0.0, 1.0);
    let smoothness = smoothness.clamp(0.0, 1.0);
    let (_, key_cb, key_cr) = key.ycbcr();
    let key_span = ((key_cb - 0.5).powi(2) + (key_cr - 0.5).powi(2)).sqrt();
    let span = if key_span > 1.0e-6 { key_span } else { 1.0 };
    let inner = similarity * span;
    let outer = (similarity + smoothness) * span;
    let dominant = key_channel(key);
    let mut out = pixels.to_vec();
    for pixel in out.chunks_exact_mut(4) {
        let colour = Rgb::from_rgb8([pixel[0], pixel[1], pixel[2]]);
        let (_, cb, cr) = colour.ycbcr();
        let distance = ((cb - key_cb).powi(2) + (cr - key_cr).powi(2)).sqrt();
        let kept = if distance <= inner {
            0.0
        } else if distance >= outer {
            1.0
        } else if outer > inner {
            (distance - inner) / (outer - inner)
        } else {
            1.0
        };
        let alpha = pixel[3] as f32 / 255.0;
        pixel[3] = (alpha * kept * 255.0).round().clamp(0.0, 255.0) as u8;
        if spill > 0.0 {
            suppress_spill(pixel, dominant, spill * (1.0 - kept));
        }
    }
    out
}

/// The channel of the key colour that carries the colour of the key most.
fn key_channel(key: Rgb) -> usize {
    let channels = [key.r, key.g, key.b];
    let mut best = 0;
    for (index, value) in channels.iter().enumerate() {
        if *value > channels[best] {
            best = index;
        }
    }
    best
}

/// Takes back the colour that spilled into the keyed channel of a pixel.
fn suppress_spill(pixel: &mut [u8], dominant: usize, amount: f32) {
    let others: Vec<usize> = (0..3).filter(|channel| *channel != dominant).collect();
    let highest = others
        .iter()
        .map(|channel| pixel[*channel])
        .max()
        .unwrap_or(pixel[dominant]);
    if pixel[dominant] <= highest {
        return;
    }
    let excess = (pixel[dominant] - highest) as f32 / 255.0;
    let cut = (amount * excess).clamp(0.0, 1.0);
    let removed = ((pixel[dominant] - highest) as f32 * cut).round() as u8;
    pixel[dominant] = pixel[dominant].saturating_sub(removed);
}

/// The pixels of a picture with the pixels outside the luma band dropped.
fn luma_key_pixels(pixels: &[u8], low: f32, high: f32) -> Vec<u8> {
    let low = low.clamp(0.0, 1.0);
    let high = high.clamp(0.0, 1.0);
    let mut out = pixels.to_vec();
    for pixel in out.chunks_exact_mut(4) {
        let colour = Rgb::from_rgb8([pixel[0], pixel[1], pixel[2]]);
        let luma = colour.luma();
        let kept = if luma <= low {
            0.0
        } else if luma >= high {
            1.0
        } else if high > low {
            (luma - low) / (high - low)
        } else {
            1.0
        };
        let alpha = pixel[3] as f32 / 255.0;
        pixel[3] = (alpha * kept * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// The pixels of a picture with the colour correction applied.
fn correct_pixels(
    pixels: &[u8],
    brightness: f32,
    contrast: f32,
    saturation: f32,
    gamma: f32,
    hue_degrees: f32,
) -> Vec<u8> {
    let gamma = if gamma.abs() < 1.0e-6 { 1.0 } else { gamma };
    let mut out = pixels.to_vec();
    for pixel in out.chunks_exact_mut(4) {
        let mut colour = Rgb::from_rgb8([pixel[0], pixel[1], pixel[2]]);
        colour.r = (colour.r + brightness * 0.5).clamp(0.0, 1.0);
        colour.g = (colour.g + brightness * 0.5).clamp(0.0, 1.0);
        colour.b = (colour.b + brightness * 0.5).clamp(0.0, 1.0);
        colour.r = ((colour.r - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        colour.g = ((colour.g - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        colour.b = ((colour.b - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        let luma = colour.luma();
        colour.r = (luma + (colour.r - luma) * saturation).clamp(0.0, 1.0);
        colour.g = (luma + (colour.g - luma) * saturation).clamp(0.0, 1.0);
        colour.b = (luma + (colour.b - luma) * saturation).clamp(0.0, 1.0);
        colour.r = colour.r.powf(1.0 / gamma);
        colour.g = colour.g.powf(1.0 / gamma);
        colour.b = colour.b.powf(1.0 / gamma);
        if hue_degrees % 360.0 != 0.0 {
            colour = rotate_hue(colour, hue_degrees);
        }
        let rgb = colour.to_rgb8();
        pixel[0] = rgb[0];
        pixel[1] = rgb[1];
        pixel[2] = rgb[2];
    }
    out
}

/// The colour with its hue turned by the given number of degrees.
fn rotate_hue(colour: Rgb, degrees: f32) -> Rgb {
    let (hue, saturation, lightness) = rgb_to_hsl(colour);
    let turned = (hue + degrees / 360.0).rem_euclid(1.0);
    hsl_to_rgb(turned, saturation, lightness)
}

/// A colour as a hue, a saturation and a lightness, each from 0 to 1.
fn rgb_to_hsl(colour: Rgb) -> (f32, f32, f32) {
    let max = colour.r.max(colour.g).max(colour.b);
    let min = colour.r.min(colour.g).min(colour.b);
    let lightness = (max + min) / 2.0;
    let span = max - min;
    if span.abs() < 1.0e-6 {
        return (0.0, 0.0, lightness);
    }
    let saturation = if lightness > 0.5 {
        span / (2.0 - max - min)
    } else {
        span / (max + min)
    };
    let hue = if max == colour.r {
        ((colour.g - colour.b) / span + if colour.g < colour.b { 6.0 } else { 0.0 }) / 6.0
    } else if max == colour.g {
        ((colour.b - colour.r) / span + 2.0) / 6.0
    } else {
        ((colour.r - colour.g) / span + 4.0) / 6.0
    };
    (hue, saturation, lightness)
}

/// The colour of a hue, a saturation and a lightness.
fn hsl_to_rgb(hue: f32, saturation: f32, lightness: f32) -> Rgb {
    if saturation.abs() < 1.0e-6 {
        return Rgb {
            r: lightness,
            g: lightness,
            b: lightness,
        };
    }
    let q = if lightness < 0.5 {
        lightness * (1.0 + saturation)
    } else {
        lightness + saturation - lightness * saturation
    };
    let p = 2.0 * lightness - q;
    let channel = |mut t: f32| -> f32 {
        if t < 0.0 {
            t += 1.0;
        }
        if t > 1.0 {
            t -= 1.0;
        }
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    Rgb {
        r: channel(hue + 1.0 / 3.0),
        g: channel(hue),
        b: channel(hue - 1.0 / 3.0),
    }
}

/// The pixels of a picture with every colour mapped through the cube.
fn lut_pixels(pixels: &[u8], lut: &Lut3d) -> Vec<u8> {
    let mut out = pixels.to_vec();
    for pixel in out.chunks_exact_mut(4) {
        let colour = Rgb::from_rgb8([pixel[0], pixel[1], pixel[2]]);
        let mapped = lut.apply([colour.r, colour.g, colour.b]);
        let rgb = Rgb::new(mapped[0], mapped[1], mapped[2]).to_rgb8();
        pixel[0] = rgb[0];
        pixel[1] = rgb[1];
        pixel[2] = rgb[2];
    }
    out
}

/// The pixels of a picture with the rectangle cut out of it.
fn crop_pixels(pixels: &[u8], width: u32, height: u32, crop: Option<&Rect>) -> R<Vec<u8>> {
    let Some(crop) = crop else {
        return Ok(pixels.to_vec());
    };
    if crop.width == 0 || crop.height == 0 {
        return Err("the crop rectangle has no area".into());
    }
    if crop.x < 0 || crop.y < 0 || crop.right() > width as i32 || crop.bottom() > height as i32 {
        return Err(format!(
            "the crop rectangle {crop:?} lies outside a picture of {width} by {height} pixels"
        ));
    }
    let mut out = Vec::with_capacity(crop.width as usize * crop.height as usize * 4);
    for row in crop.y..crop.bottom() {
        let start = (row as usize * width as usize + crop.x as usize) * 4;
        let end = start + crop.width as usize * 4;
        out.extend_from_slice(&pixels[start as usize..end as usize]);
    }
    Ok(out)
}

/// The pixels of a picture with a border added around them.
fn pad_pixels(pixels: &[u8], width: u32, height: u32, pad: Option<&Pad>, fill: Rgb) -> Vec<u8> {
    let Some(pad) = pad else {
        return pixels.to_vec();
    };
    let width = width as usize;
    let height = height as usize;
    let new_width = width + pad.left as usize + pad.right as usize;
    let new_height = height + pad.top as usize + pad.bottom as usize;
    let border = [fill.to_rgb8()[0], fill.to_rgb8()[1], fill.to_rgb8()[2], 255];
    let mut out = vec![0u8; new_width * new_height * 4];
    for row in 0..new_height {
        for column in 0..new_width {
            let at = (row * new_width + column) * 4;
            let inside_row = row >= pad.top as usize && row < pad.top as usize + height;
            let inside_column = column >= pad.left as usize && column < pad.left as usize + width;
            if inside_row && inside_column {
                let source = ((row - pad.top as usize) * width + (column - pad.left as usize)) * 4;
                out[at..at + 4].copy_from_slice(&pixels[source..source + 4]);
            } else {
                out[at..at + 4].copy_from_slice(&border);
            }
        }
    }
    out
}

/// The pixels of a picture with the edges sharpened.
fn sharpen_pixels(pixels: &[u8], width: u32, height: u32, amount: f32) -> Vec<u8> {
    let width = width as usize;
    let height = height as usize;
    if width < 3 || height < 3 {
        return pixels.to_vec();
    }
    let kernel = [1.0f32, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0];
    let mut out = pixels.to_vec();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            for channel in 0..3 {
                let mut blur = 0.0f32;
                for row in 0..3 {
                    for column in 0..3 {
                        let at = ((y + row - 1) * width + (x + column - 1)) * 4 + channel;
                        blur += pixels[at] as f32 * kernel[row * 3 + column];
                    }
                }
                blur /= 16.0;
                let at = (y * width + x) * 4 + channel;
                let value = pixels[at] as f32 + amount * (pixels[at] as f32 - blur);
                out[at] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// The pixels of a picture resized to the given size, sampled with a bilinear
/// filter over the colour weighted by the alpha.
pub fn resize_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
) -> R<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err("a picture with no pixels cannot be resized".into());
    }
    if target_width == 0 || target_height == 0 {
        return Err("a picture cannot be resized to no pixels".into());
    }
    let source_width = width as usize;
    let source_height = height as usize;
    let mut out = vec![0u8; target_width as usize * target_height as usize * 4];
    for y in 0..target_height as usize {
        let source_y = (y as f32 + 0.5) * source_height as f32 / target_height as f32 - 0.5;
        for x in 0..target_width as usize {
            let source_x = (x as f32 + 0.5) * source_width as f32 / target_width as f32 - 0.5;
            let sample = sample_bilinear(pixels, source_width, source_height, source_x, source_y);
            let at = (y * target_width as usize + x) * 4;
            out[at..at + 4].copy_from_slice(&sample);
        }
    }
    Ok(out)
}

/// The colour at a position of a picture, taken from the four pixels around
/// it and weighted by their alpha.
fn sample_bilinear(
    pixels: &[u8],
    width: usize,
    height: usize,
    x: f32,
    y: f32,
) -> [u8; 4] {
    let x = x.clamp(0.0, (width - 1) as f32);
    let y = y.clamp(0.0, (height - 1) as f32);
    let left = x.floor() as usize;
    let top = y.floor() as usize;
    let right = (left + 1).min(width - 1);
    let bottom = (top + 1).min(height - 1);
    let blend_x = x - left as f32;
    let blend_y = y - top as f32;
    let mut total = [0.0f32; 4];
    for (offset, weight) in [
        (top * width + left, (1.0 - blend_x) * (1.0 - blend_y)),
        (top * width + right, blend_x * (1.0 - blend_y)),
        (bottom * width + left, (1.0 - blend_x) * blend_y),
        (bottom * width + right, blend_x * blend_y),
    ] {
        let at = offset * 4;
        let alpha = pixels[at + 3] as f32 / 255.0;
        for channel in 0..3 {
            total[channel] += pixels[at + channel] as f32 * alpha * weight;
        }
        total[3] += alpha * weight;
    }
    if total[3] <= 1.0e-6 {
        return [0, 0, 0, 0];
    }
    let alpha = total[3].clamp(0.0, 1.0);
    let mut pixel = [0u8; 4];
    for channel in 0..3 {
        pixel[channel] = (total[channel] / alpha).round().clamp(0.0, 255.0) as u8;
    }
    pixel[3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
    pixel
}

/// How a source is laid over the layers below it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendMode {
    /// The source is drawn over the layers below it.
    #[default]
    Normal,
    /// The colours of the source and the layer below it are added.
    Add,
    /// The colours of the source and the layer below it are multiplied.
    Multiply,
    /// The colours of the source and the layer below it are screened.
    Screen,
    /// The source is multiplied or screened with the layer below it, according
    /// to which of the two is the lighter.
    Overlay,
    /// The lighter of the two colours is kept.
    Lighten,
    /// The darker of the two colours is kept.
    Darken,
    /// The distance between the two colours is kept.
    Difference,
}

impl BlendMode {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            BlendMode::Normal => "normal",
            BlendMode::Add => "add",
            BlendMode::Multiply => "multiply",
            BlendMode::Screen => "screen",
            BlendMode::Overlay => "overlay",
            BlendMode::Lighten => "lighten",
            BlendMode::Darken => "darken",
            BlendMode::Difference => "difference",
        }
    }

    /// The blend mode a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<BlendMode> {
        Some(match name {
            "normal" => BlendMode::Normal,
            "add" => BlendMode::Add,
            "multiply" => BlendMode::Multiply,
            "screen" => BlendMode::Screen,
            "overlay" => BlendMode::Overlay,
            "lighten" => BlendMode::Lighten,
            "darken" => BlendMode::Darken,
            "difference" => BlendMode::Difference,
            _ => return None,
        })
    }
}

/// The colour one blend mode makes of a colour above a colour.
fn blend_channel(mode: BlendMode, below: f32, above: f32) -> f32 {
    match mode {
        BlendMode::Normal => above,
        BlendMode::Add => (below + above).min(1.0),
        BlendMode::Multiply => below * above,
        BlendMode::Screen => 1.0 - (1.0 - below) * (1.0 - above),
        BlendMode::Overlay => {
            if below <= 0.5 {
                2.0 * below * above
            } else {
                1.0 - 2.0 * (1.0 - below) * (1.0 - above)
            }
        }
        BlendMode::Lighten => below.max(above),
        BlendMode::Darken => below.min(above),
        BlendMode::Difference => (below - above).abs(),
    }
}

/// The pixel one source leaves on the canvas, laid over the pixel below it.
pub fn blend_pixel(below: [u8; 4], above: [u8; 4], mode: BlendMode, opacity: f32) -> [u8; 4] {
    let source_alpha = above[3] as f32 / 255.0 * opacity.clamp(0.0, 1.0);
    let below_alpha = below[3] as f32 / 255.0;
    let out_alpha = source_alpha + below_alpha * (1.0 - source_alpha);
    if out_alpha <= 1.0e-6 {
        return [0, 0, 0, 0];
    }
    let mut out = [0u8; 4];
    for channel in 0..3 {
        let below_value = below[channel] as f32 / 255.0;
        let above_value = above[channel] as f32 / 255.0;
        let mixed = blend_channel(mode, below_value, above_value);
        let value = (source_alpha * above_value * (1.0 - below_alpha)
            + below_alpha * below_value * (1.0 - source_alpha)
            + source_alpha * below_alpha * mixed)
            / out_alpha;
        out[channel] = (value * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out[3] = (out_alpha * 255.0).round().clamp(0.0, 255.0) as u8;
    out
}

/// What a source brings to a scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceKind {
    /// A display the machine drives.
    #[default]
    Display,
    /// A window of the machine.
    Window,
    /// A game the machine captures.
    GameHook,
    /// A camera.
    Camera,
    /// A picture or a clip played back.
    Media,
    /// A flat colour.
    Color,
    /// A still picture.
    Image,
    /// Sound with no picture.
    Audio,
    /// Another scene of the same collection.
    Scene,
    /// A self-contained HTML/CSS/SVG browser overlay source.
    Browser,
    /// A rendered text source.
    Text,
    /// A timed image slide show source.
    ImageSlideShow,
    /// System or application audio output capture.
    AudioOutput,
    /// A live SRT stream source.
    Srt,
    /// A live network stream source.
    NetworkStream,
    /// A live WebRTC WHEP/WHIP stream source.
    WhepStream,
}

impl SourceKind {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            SourceKind::Display => "display",
            SourceKind::Window => "window",
            SourceKind::GameHook => "game_hook",
            SourceKind::Camera => "camera",
            SourceKind::Media => "media",
            SourceKind::Color => "color",
            SourceKind::Image => "image",
            SourceKind::Audio => "audio",
            SourceKind::Scene => "scene",
            SourceKind::Browser => "browser",
            SourceKind::Text => "text",
            SourceKind::ImageSlideShow => "image_slideshow",
            SourceKind::AudioOutput => "audio_output",
            SourceKind::Srt => "srt",
            SourceKind::NetworkStream => "network_stream",
            SourceKind::WhepStream => "whep_stream",
        }
    }

    /// The kind a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<SourceKind> {
        Some(match name {
            "display" | "screen" => SourceKind::Display,
            "window" => SourceKind::Window,
            "game_hook" | "game_capture" => SourceKind::GameHook,
            "camera" => SourceKind::Camera,
            "media" => SourceKind::Media,
            "color" => SourceKind::Color,
            "image" => SourceKind::Image,
            "audio" | "microphone" => SourceKind::Audio,
            "scene" => SourceKind::Scene,
            "browser" => SourceKind::Browser,
            "text" => SourceKind::Text,
            "image_slideshow" | "slideshow" => SourceKind::ImageSlideShow,
            "audio_output" => SourceKind::AudioOutput,
            "srt" => SourceKind::Srt,
            "network_stream" => SourceKind::NetworkStream,
            "whep_stream" => SourceKind::WhepStream,
            _ => return None,
        })
    }
}

/// What a source draws.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceContent {
    /// A flat colour that fills the canvas.
    Color(Rgb),
    /// Another scene of the same collection, drawn as one layer.
    Scene(String),
    /// A live source whose frame the caller supplies.
    External,
}

/// Where and how a source sits on the canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// The offset of the source from the place its bounds alignment puts it.
    pub position: Vec2,
    /// The size of the source relative to its own size.
    pub scale: Vec2,
    /// The turn of the source about its centre, in degrees.
    pub rotation_degrees: f32,
    /// The rectangle cut out of the source before it is placed.
    pub crop: Option<Rect>,
    /// The border added around the source before it is placed.
    pub pad: Option<Pad>,
    /// Where the source sits inside the canvas when it does not fill it.
    pub bounds: Alignment,
}

impl Default for Transform {
    fn default() -> Transform {
        Transform {
            position: Vec2::ZERO,
            scale: Vec2::new(1.0, 1.0),
            rotation_degrees: 0.0,
            crop: None,
            pad: None,
            bounds: Alignment::Center,
        }
    }
}

/// One layer of a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// The name the scene collection store keeps the source under.
    pub id: String,
    /// The name shown for the source.
    pub name: String,
    /// What the source brings to the scene.
    pub kind: SourceKind,
    /// What the source draws.
    pub content: SourceContent,
    /// Where and how the source sits on the canvas.
    pub transform: Transform,
    /// The share of the source that is drawn, from 0 to 1.
    pub opacity: f32,
    /// How the source is laid over the layers below it.
    pub blend_mode: BlendMode,
    /// Whether the source is drawn.
    pub visible: bool,
    /// Whether the source may be moved or taken out of the scene.
    pub locked: bool,
    /// The filters the source's picture passes through.
    pub filters: Vec<Filter>,
    /// The tracks the source's sound is routed to.
    pub routing: AudioRouting,
}

impl Source {
    /// A source with the given name, kind and content, at its default place on
    /// the canvas and with no filter. The sound of the source is routed
    /// nowhere until the caller says where it goes.
    pub fn new(id: &str, name: &str, kind: SourceKind, content: SourceContent) -> Source {
        Source {
            id: id.to_string(),
            name: name.to_string(),
            kind,
            content,
            transform: Transform::default(),
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            visible: true,
            locked: false,
            filters: Vec::new(),
            routing: AudioRouting::default(),
        }
    }
}

/// A scene: an ordered list of layers, the first one at the back.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    /// The name the scene collection store keeps the scene under.
    pub id: String,
    /// The name shown for the scene.
    pub name: String,
    /// The layers of the scene, the first one at the back.
    pub sources: Vec<Source>,
}

impl Scene {
    /// A scene with no layers.
    pub fn new(id: &str, name: &str) -> Scene {
        Scene {
            id: id.to_string(),
            name: name.to_string(),
            sources: Vec::new(),
        }
    }

    /// Puts a source at the top of the scene and returns where it sits.
    pub fn add_source(&mut self, source: Source) -> usize {
        self.sources.push(source);
        self.sources.len() - 1
    }

    /// The source with the given name.
    pub fn source(&self, id: &str) -> Option<&Source> {
        self.sources.iter().find(|source| source.id == id)
    }

    /// The source with the given name, for change.
    pub fn source_mut(&mut self, id: &str) -> Option<&mut Source> {
        self.sources.iter_mut().find(|source| source.id == id)
    }

    /// Takes a source out of the scene. A locked source stays in the scene.
    pub fn remove_source(&mut self, id: &str) -> R<Source> {
        let index = self
            .sources
            .iter()
            .position(|source| source.id == id)
            .ok_or_else(|| format!("the scene holds no source named {id}"))?;
        if self.sources[index].locked {
            return Err(format!("the source {id} is locked and stays in the scene"));
        }
        Ok(self.sources.remove(index))
    }

    /// Moves a source to the given place in the stack. A locked source stays
    /// where it is.
    pub fn move_source(&mut self, id: &str, index: usize) -> R<()> {
        let current = self
            .sources
            .iter()
            .position(|source| source.id == id)
            .ok_or_else(|| format!("the scene holds no source named {id}"))?;
        if self.sources[current].locked {
            return Err(format!("the source {id} is locked and stays where it is"));
        }
        if index >= self.sources.len() {
            return Err(format!(
                "a scene of {} layers has no place {index}",
                self.sources.len()
            ));
        }
        let source = self.sources.remove(current);
        self.sources.insert(index, source);
        Ok(())
    }

    /// Shows or hides a source.
    pub fn set_visible(&mut self, id: &str, visible: bool) -> R<()> {
        let source = self
            .source_mut(id)
            .ok_or_else(|| format!("the scene holds no source named {id}"))?;
        source.visible = visible;
        Ok(())
    }

    /// Locks or unlocks a source.
    pub fn set_locked(&mut self, id: &str, locked: bool) -> R<()> {
        let source = self
            .source_mut(id)
            .ok_or_else(|| format!("the scene holds no source named {id}"))?;
        source.locked = locked;
        Ok(())
    }
}

/// Where the frames of the live sources come from.
pub trait FrameProvider {
    /// The frame the source shows now, or nothing when the source has none to
    /// show.
    fn frame_for(&mut self, source: &Source) -> Option<Frame>;
}

/// A provider that holds the frames it is given, keyed by the name of the
/// source they belong to.
#[derive(Clone, Debug, Default)]
pub struct StaticFrames {
    frames: BTreeMap<String, Frame>,
}

impl StaticFrames {
    /// A provider with no frames in it.
    pub fn new() -> StaticFrames {
        StaticFrames {
            frames: BTreeMap::new(),
        }
    }

    /// Holds a frame for the named source, in place of any frame it held.
    pub fn insert(&mut self, source_id: &str, frame: Frame) -> &mut StaticFrames {
        self.frames.insert(source_id.to_string(), frame);
        self
    }

    /// The frame held for the named source.
    pub fn get(&self, source_id: &str) -> Option<&Frame> {
        self.frames.get(source_id)
    }
}

impl FrameProvider for StaticFrames {
    fn frame_for(&mut self, source: &Source) -> Option<Frame> {
        self.frames.get(&source.id).cloned()
    }
}

/// The scenes of a show and the canvas they are drawn on.
#[derive(Clone, Debug, PartialEq)]
pub struct Compositor {
    /// The scenes of the show, in the order they were added.
    pub scenes: Vec<Scene>,
    /// The width of the canvas, in pixels.
    pub width: u32,
    /// The height of the canvas, in pixels.
    pub height: u32,
    /// The scene shown in the preview.
    pub preview: Option<String>,
    /// The scene shown in the program.
    pub program: Option<String>,
}

impl Compositor {
    /// A compositor with no scenes and a canvas of the given size.
    pub fn new(width: u32, height: u32) -> Compositor {
        Compositor {
            scenes: Vec::new(),
            width,
            height,
            preview: None,
            program: None,
        }
    }

    /// Puts a scene in the show and returns where it sits.
    pub fn add_scene(&mut self, scene: Scene) -> usize {
        self.scenes.push(scene);
        self.scenes.len() - 1
    }

    /// The scene with the given name.
    pub fn scene(&self, id: &str) -> Option<&Scene> {
        self.scenes.iter().find(|scene| scene.id == id)
    }

    /// The scene with the given name, for change.
    pub fn scene_mut(&mut self, id: &str) -> Option<&mut Scene> {
        self.scenes.iter_mut().find(|scene| scene.id == id)
    }

    /// Takes a scene out of the show.
    pub fn remove_scene(&mut self, id: &str) -> R<Scene> {
        let index = self
            .scenes
            .iter()
            .position(|scene| scene.id == id)
            .ok_or_else(|| format!("the show holds no scene named {id}"))?;
        let scene = self.scenes.remove(index);
        if self.preview.as_deref() == Some(id) {
            self.preview = None;
        }
        if self.program.as_deref() == Some(id) {
            self.program = None;
        }
        Ok(scene)
    }

    /// Shows the named scene in the preview.
    pub fn set_preview(&mut self, id: &str) -> R<()> {
        if self.scene(id).is_none() {
            return Err(format!("the show holds no scene named {id}"));
        }
        self.preview = Some(id.to_string());
        Ok(())
    }

    /// Shows the named scene in the program.
    pub fn set_program(&mut self, id: &str) -> R<()> {
        if self.scene(id).is_none() {
            return Err(format!("the show holds no scene named {id}"));
        }
        self.program = Some(id.to_string());
        Ok(())
    }

    /// The picture of the named scene.
    pub fn render_scene(&self, id: &str, provider: &mut dyn FrameProvider) -> R<Frame> {
        let mut stack = Vec::new();
        self.render_scene_inner(id, provider, &mut stack)
    }

    /// The picture shown in the preview.
    pub fn render_preview(&self, provider: &mut dyn FrameProvider) -> R<Frame> {
        let id = self
            .preview
            .as_deref()
            .ok_or("no scene is shown in the preview")?;
        self.render_scene(id, provider)
    }

    /// The picture shown in the program.
    pub fn render_program(&self, provider: &mut dyn FrameProvider) -> R<Frame> {
        let id = self
            .program
            .as_deref()
            .ok_or("no scene is shown in the program")?;
        self.render_scene(id, provider)
    }

    /// The picture of a scene, with the scenes it holds watched for a scene
    /// that holds itself.
    fn render_scene_inner(
        &self,
        id: &str,
        provider: &mut dyn FrameProvider,
        stack: &mut Vec<String>,
    ) -> R<Frame> {
        let scene = self
            .scene(id)
            .ok_or_else(|| format!("the show holds no scene named {id}"))?;
        if stack.iter().any(|held| held == id) {
            return Err(format!("the scene {id} holds itself"));
        }
        stack.push(id.to_string());
        let mut canvas = Frame::solid(self.width, self.height, PixelFormat::Rgba8, Rgb::BLACK);
        for source in &scene.sources {
            if !source.visible {
                continue;
            }
            let Some(layer) = self.layer_frame(source, provider, stack)? else {
                continue;
            };
            composite(&mut canvas, &layer, source);
        }
        stack.pop();
        Ok(canvas)
    }

    /// The picture of one source, after its filters and its transform.
    fn layer_frame(
        &self,
        source: &Source,
        provider: &mut dyn FrameProvider,
        stack: &mut Vec<String>,
    ) -> R<Option<Frame>> {
        let frame = match &source.content {
            SourceContent::Color(colour) => {
                Frame::solid(self.width, self.height, PixelFormat::Rgba8, *colour)
            }
            SourceContent::Scene(scene_id) => self.render_scene_inner(scene_id, provider, stack)?,
            SourceContent::External => match provider.frame_for(source) {
                Some(frame) => frame,
                None => return Ok(None),
            },
        };
        let mut frame = frame;
        apply_filters(&mut frame, &source.filters)?;
        let placed = apply_transform(&frame, &source.transform)?;
        Ok(Some(placed))
    }
}

/// The picture of a source after its crop, its border, its size and its turn.
pub fn apply_transform(frame: &Frame, transform: &Transform) -> R<Frame> {
    if transform.scale.x <= 0.0 || transform.scale.y <= 0.0 {
        return Err("the scale of a source has to be above zero".into());
    }
    let mut pixels = frame.to_rgba();
    let mut width = frame.width;
    let mut height = frame.height;
    if let Some(crop) = &transform.crop {
        pixels = crop_pixels(&pixels, width, height, Some(crop))?;
        width = crop.width;
        height = crop.height;
    }
    if let Some(pad) = &transform.pad {
        pixels = pad_pixels(&pixels, width, height, Some(pad), Rgb::BLACK);
        width += pad.left + pad.right;
        height += pad.top + pad.bottom;
    }
    let target_width = ((width as f32 * transform.scale.x).round() as u32).max(1);
    let target_height = ((height as f32 * transform.scale.y).round() as u32).max(1);
    if target_width != width || target_height != height {
        pixels = resize_pixels(&pixels, width, height, target_width, target_height)?;
        width = target_width;
        height = target_height;
    }
    if transform.rotation_degrees != 0.0 {
        pixels = rotate_pixels(&pixels, width, height, transform.rotation_degrees)?;
    }
    Frame::from_rgba_bytes(width, height, PixelFormat::Rgba8, &pixels)
}

/// The pixels of a picture turned about its centre.
fn rotate_pixels(pixels: &[u8], width: u32, height: u32, degrees: f32) -> R<Vec<u8>> {
    let source_width = width as usize;
    let source_height = height as usize;
    let radians = degrees.to_radians();
    let (sin, cos) = radians.sin_cos();
    let centre_x = (source_width as f32 - 1.0) / 2.0;
    let centre_y = (source_height as f32 - 1.0) / 2.0;
    let mut out = vec![0u8; pixels.len()];
    for y in 0..source_height {
        for x in 0..source_width {
            let delta_x = x as f32 - centre_x;
            let delta_y = y as f32 - centre_y;
            let source_x = centre_x + delta_x * cos + delta_y * sin;
            let source_y = centre_y - delta_x * sin + delta_y * cos;
            let at = (y * source_width + x) * 4;
            if source_x < -0.5
                || source_y < -0.5
                || source_x > source_width as f32 - 0.5
                || source_y > source_height as f32 - 0.5
            {
                out[at..at + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let sample = sample_bilinear(pixels, source_width, source_height, source_x, source_y);
            out[at..at + 4].copy_from_slice(&sample);
        }
    }
    Ok(out)
}

/// Draws a source over the canvas, at the place its transform puts it.
fn composite(canvas: &mut Frame, layer: &Frame, source: &Source) {
    let (offset_x, offset_y) = source.transform.bounds.offset(
        (canvas.width, canvas.height),
        (layer.width, layer.height),
    );
    let offset_x = offset_x + source.transform.position.x.round() as i32;
    let offset_y = offset_y + source.transform.position.y.round() as i32;
    let pixels = layer.to_rgba();
    for y in 0..layer.height as i32 {
        let canvas_y = offset_y + y;
        if canvas_y < 0 || canvas_y >= canvas.height as i32 {
            continue;
        }
        for x in 0..layer.width as i32 {
            let canvas_x = offset_x + x;
            if canvas_x < 0 || canvas_x >= canvas.width as i32 {
                continue;
            }
            let source_at = (y as usize * layer.width as usize + x as usize) * 4;
            let above = [
                pixels[source_at],
                pixels[source_at + 1],
                pixels[source_at + 2],
                pixels[source_at + 3],
            ];
            let canvas_at = (canvas_y as usize * canvas.width as usize + canvas_x as usize) * 4;
            let below = [
                canvas.data[canvas_at],
                canvas.data[canvas_at + 1],
                canvas.data[canvas_at + 2],
                canvas.data[canvas_at + 3],
            ];
            let out = blend_pixel(below, above, source.blend_mode, source.opacity);
            canvas.data[canvas_at..canvas_at + 4].copy_from_slice(&out);
        }
    }
}

/// The kind of change of scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransitionKind {
    /// The new scene is shown at once.
    #[default]
    Cut,
    /// The two scenes are mixed into each other.
    Fade,
    /// An edge crosses the canvas and the new scene comes in behind it.
    Swipe,
    /// The two scenes slide across each other.
    Slide,
    /// A map of light decides which part of the new scene is shown.
    LumaWipe,
    /// A clip is played over the change of scene.
    Stinger,
}

impl TransitionKind {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            TransitionKind::Cut => "cut",
            TransitionKind::Fade => "fade",
            TransitionKind::Swipe => "swipe",
            TransitionKind::Slide => "slide",
            TransitionKind::LumaWipe => "luma_wipe",
            TransitionKind::Stinger => "stinger",
        }
    }

    /// The kind a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<TransitionKind> {
        Some(match name {
            "cut" => TransitionKind::Cut,
            "fade" => TransitionKind::Fade,
            "swipe" => TransitionKind::Swipe,
            "slide" => TransitionKind::Slide,
            "luma_wipe" => TransitionKind::LumaWipe,
            "stinger" => TransitionKind::Stinger,
            _ => return None,
        })
    }
}

/// The way the edge of a transition travels across the canvas. The new scene
/// is revealed at the edge the travel starts from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Direction {
    /// The edge travels to the right, so the new scene comes in from the left.
    #[default]
    Right,
    /// The edge travels to the left, so the new scene comes in from the right.
    Left,
    /// The edge travels down, so the new scene comes in from the top.
    Down,
    /// The edge travels up, so the new scene comes in from the bottom.
    Up,
}

impl Direction {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            Direction::Right => "right",
            Direction::Left => "left",
            Direction::Down => "down",
            Direction::Up => "up",
        }
    }

    /// The direction a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Direction> {
        Some(match name {
            "right" => Direction::Right,
            "left" => Direction::Left,
            "down" => Direction::Down,
            "up" => Direction::Up,
            _ => return None,
        })
    }

    /// True when the travel runs along the width of the canvas.
    pub fn is_horizontal(&self) -> bool {
        matches!(self, Direction::Left | Direction::Right)
    }

    /// The distance of a pixel from the edge the travel starts at.
    pub fn axis_distance(&self, x: u32, y: u32, width: u32, height: u32) -> f32 {
        match self {
            Direction::Right => x as f32,
            Direction::Left => (width - 1 - x) as f32,
            Direction::Down => y as f32,
            Direction::Up => (height - 1 - y) as f32,
        }
    }
}

/// The pace a transition moves at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Easing {
    /// The same pace all the way.
    #[default]
    Linear,
    QuadraticIn,
    QuadraticOut,
    QuadraticInOut,
    CubicIn,
    CubicOut,
    CubicInOut,
    SineIn,
    SineOut,
    SineInOut,
    ExponentialIn,
    ExponentialOut,
    ExponentialInOut,
}

impl Easing {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            Easing::Linear => "linear",
            Easing::QuadraticIn => "quadratic_in",
            Easing::QuadraticOut => "quadratic_out",
            Easing::QuadraticInOut => "quadratic_in_out",
            Easing::CubicIn => "cubic_in",
            Easing::CubicOut => "cubic_out",
            Easing::CubicInOut => "cubic_in_out",
            Easing::SineIn => "sine_in",
            Easing::SineOut => "sine_out",
            Easing::SineInOut => "sine_in_out",
            Easing::ExponentialIn => "exponential_in",
            Easing::ExponentialOut => "exponential_out",
            Easing::ExponentialInOut => "exponential_in_out",
        }
    }

    /// The easing a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Easing> {
        Some(match name {
            "linear" => Easing::Linear,
            "quadratic_in" => Easing::QuadraticIn,
            "quadratic_out" => Easing::QuadraticOut,
            "quadratic_in_out" => Easing::QuadraticInOut,
            "cubic_in" => Easing::CubicIn,
            "cubic_out" => Easing::CubicOut,
            "cubic_in_out" => Easing::CubicInOut,
            "sine_in" => Easing::SineIn,
            "sine_out" => Easing::SineOut,
            "sine_in_out" => Easing::SineInOut,
            "exponential_in" => Easing::ExponentialIn,
            "exponential_out" => Easing::ExponentialOut,
            "exponential_in_out" => Easing::ExponentialInOut,
            _ => return None,
        })
    }

    /// The progress the easing makes of the raw progress, which runs from 0 to
    /// 1.
    pub fn apply(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Easing::Linear => t,
            Easing::QuadraticIn => t * t,
            Easing::QuadraticOut => 1.0 - (1.0 - t) * (1.0 - t),
            Easing::QuadraticInOut => {
                if t < 0.5 {
                    2.0 * t * t
                } else {
                    1.0 - 2.0 * (1.0 - t) * (1.0 - t)
                }
            }
            Easing::CubicIn => t * t * t,
            Easing::CubicOut => 1.0 - (1.0 - t).powi(3),
            Easing::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - 4.0 * (1.0 - t).powi(3)
                }
            }
            Easing::SineIn => 1.0 - (t * std::f32::consts::FRAC_PI_2).cos(),
            Easing::SineOut => (t * std::f32::consts::FRAC_PI_2).sin(),
            Easing::SineInOut => -(std::f32::consts::PI * t).cos() * 0.5 + 0.5,
            Easing::ExponentialIn => 2.0f32.powf(10.0 * (t - 1.0)),
            Easing::ExponentialOut => 1.0 - 2.0f32.powf(-10.0 * t),
            Easing::ExponentialInOut => {
                if t < 0.5 {
                    0.5 * 2.0f32.powf(20.0 * t - 10.0)
                } else {
                    1.0 - 0.5 * 2.0f32.powf(-20.0 * t + 10.0)
                }
            }
        }
    }
}

/// The map of light a luma wipe follows.
#[derive(Clone, Debug, PartialEq)]
pub enum LumaMap {
    /// A ramp that runs from the edge the travel starts at to the far edge.
    Gradient(Direction),
    /// A picture whose light decides what is shown.
    Pattern(Frame),
}

/// A clip played over a change of scene.
#[derive(Clone, Debug, PartialEq)]
pub struct Stinger {
    /// The frames of the clip, in order.
    pub frames: Vec<Frame>,
    /// The progress at which the scene changes under the clip, from 0 to 1.
    pub cut_point: f32,
}

impl Stinger {
    /// A clip that changes the scene half way through.
    pub fn new(frames: Vec<Frame>) -> Stinger {
        Stinger {
            frames,
            cut_point: 0.5,
        }
    }
}

/// A change of scene: how it moves, how long it takes and which way it goes.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// The kind of change of scene.
    pub kind: TransitionKind,
    /// How long the change takes, in milliseconds.
    pub duration_ms: u32,
    /// The way the change travels across the canvas.
    pub direction: Direction,
    /// The pace the change moves at.
    pub easing: Easing,
    /// The width of the soft edge of a wipe, in pixels.
    pub softness: f32,
    /// The map of light a luma wipe follows.
    pub luma_map: LumaMap,
    /// The clip played over the change of scene.
    pub stinger: Option<Stinger>,
}

impl Default for Transition {
    fn default() -> Transition {
        Transition {
            kind: TransitionKind::Cut,
            duration_ms: 0,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Gradient(Direction::Right),
            stinger: None,
        }
    }
}

/// A change of scene in progress: the two pictures and the way they meet.
#[derive(Clone, Debug)]
pub struct TransitionEngine {
    from: Frame,
    to: Frame,
    transition: Transition,
    start_ms: u64,
}

impl TransitionEngine {
    /// A change of scene between two pictures. The second picture is resized
    /// to the size of the first when the two differ.
    pub fn new(from: Frame, to: Frame, transition: Transition) -> R<TransitionEngine> {
        let to = match (to.width == from.width, to.height == from.height) {
            (true, true) => to,
            _ => {
                let resized = resize_pixels(&to.to_rgba(), to.width, to.height, from.width, from.height)?;
                Frame::from_rgba_bytes(from.width, from.height, PixelFormat::Rgba8, &resized)?
            }
        };
        Ok(TransitionEngine {
            from,
            to,
            transition,
            start_ms: 0,
        })
    }

    /// Starts the change at the given moment.
    pub fn start(&mut self, at_ms: u64) {
        self.start_ms = at_ms;
    }

    /// The change of scene in progress.
    pub fn transition(&self) -> &Transition {
        &self.transition
    }

    /// The raw progress of the change, from 0 to 1.
    pub fn progress(&self, now_ms: u64) -> f32 {
        if self.transition.duration_ms == 0 {
            return 1.0;
        }
        let elapsed = now_ms.saturating_sub(self.start_ms) as f32;
        (elapsed / self.transition.duration_ms as f32).clamp(0.0, 1.0)
    }

    /// The progress of the change after its easing.
    pub fn eased(&self, now_ms: u64) -> f32 {
        self.transition.easing.apply(self.progress(now_ms))
    }

    /// True when the change has run its course.
    pub fn is_complete(&self, now_ms: u64) -> bool {
        self.progress(now_ms) >= 1.0
    }

    /// The picture of the change at the given moment.
    pub fn render(&self, now_ms: u64) -> Frame {
        let t = self.eased(now_ms);
        match self.transition.kind {
            TransitionKind::Cut => self.to.clone(),
            TransitionKind::Fade => mix_frames(&self.from, &self.to, t).unwrap_or_else(|_| self.from.clone()),
            TransitionKind::Swipe => self.render_swipe(t),
            TransitionKind::Slide => self.render_slide(t),
            TransitionKind::LumaWipe => self.render_luma_wipe(t),
            TransitionKind::Stinger => self.render_stinger(t),
        }
    }

    /// The picture of a wipe: an edge crosses the canvas and the new scene
    /// comes in behind it.
    fn render_swipe(&self, t: f32) -> Frame {
        let width = self.from.width;
        let height = self.from.height;
        let softness = self.transition.softness.max(0.0);
        let span = if self.transition.direction.is_horizontal() {
            width as f32
        } else {
            height as f32
        };
        let edge = t * (span + softness);
        let below = self.from.to_rgba();
        let above = self.to.to_rgba();
        let mut out = below.clone();
        for y in 0..height {
            for x in 0..width {
                let distance = self.transition.direction.axis_distance(x, y, width, height);
                let amount = if softness <= 0.0 {
                    if edge > distance {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    ((edge - distance) / softness).clamp(0.0, 1.0)
                };
                let at = (y as usize * width as usize + x as usize) * 4;
                for channel in 0..4 {
                    out[at + channel] = (below[at + channel] as f32 * (1.0 - amount)
                        + above[at + channel] as f32 * amount)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        }
        Frame::from_rgba_bytes(width, height, PixelFormat::Rgba8, &out)
            .unwrap_or_else(|_| self.from.clone())
    }

    /// The picture of a slide: the two scenes travel across each other.
    fn render_slide(&self, t: f32) -> Frame {
        let width = self.from.width;
        let height = self.from.height;
        let travel = if self.transition.direction.is_horizontal() {
            width as f32
        } else {
            height as f32
        };
        let distance = (t * travel).round() as i32;
        let travel = travel as i32;
        // The new scene comes in at the edge the travel starts at, and the old
        // scene is pushed out at the far edge.
        let (old_x, old_y, new_x, new_y) = match self.transition.direction {
            Direction::Right => (-distance, 0, travel - distance, 0),
            Direction::Left => (distance, 0, distance - travel, 0),
            Direction::Down => (0, -distance, 0, travel - distance),
            Direction::Up => (0, distance, 0, distance - travel),
        };
        let old = shift_frame(&self.from, old_x, old_y);
        let new = shift_frame(&self.to, new_x, new_y);
        let old_pixels = old.to_rgba();
        let new_pixels = new.to_rgba();
        let mut out = vec![0u8; old_pixels.len()];
        for at in (0..out.len()).step_by(4) {
            let above = [
                old_pixels[at],
                old_pixels[at + 1],
                old_pixels[at + 2],
                old_pixels[at + 3],
            ];
            let below = [
                new_pixels[at],
                new_pixels[at + 1],
                new_pixels[at + 2],
                new_pixels[at + 3],
            ];
            let mixed = blend_pixel(below, above, BlendMode::Normal, 1.0);
            out[at..at + 4].copy_from_slice(&mixed);
        }
        Frame::from_rgba_bytes(width, height, PixelFormat::Rgba8, &out)
            .unwrap_or_else(|_| self.from.clone())
    }

    /// The picture of a luma wipe: the map of light decides which part of the
    /// new scene is shown.
    fn render_luma_wipe(&self, t: f32) -> Frame {
        let width = self.from.width;
        let height = self.from.height;
        let softness = self.transition.softness.max(0.0);
        let below = self.from.to_rgba();
        let above = self.to.to_rgba();
        let pattern = match &self.transition.luma_map {
            LumaMap::Pattern(frame) => {
                let pixels = if frame.width == width && frame.height == height {
                    frame.to_rgba()
                } else {
                    resize_pixels(&frame.to_rgba(), frame.width, frame.height, width, height)
                        .unwrap_or_else(|_| vec![0u8; width as usize * height as usize * 4])
                };
                Some(pixels)
            }
            LumaMap::Gradient(_) => None,
        };
        let mut out = below.clone();
        for y in 0..height {
            for x in 0..width {
                let value = match &pattern {
                    Some(pixels) => {
                        let at = (y as usize * width as usize + x as usize) * 4;
                        Rgb::from_rgb8([pixels[at], pixels[at + 1], pixels[at + 2]]).luma()
                    }
                    None => {
                        let span = if self.transition.direction.is_horizontal() {
                            width as f32
                        } else {
                            height as f32
                        };
                        let distance =
                            self.transition.direction.axis_distance(x, y, width, height);
                        if span > 1.0 {
                            distance / (span - 1.0)
                        } else {
                            0.0
                        }
                    }
                };
                let amount = if softness <= 0.0 {
                    if value <= t {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    ((t - value) / softness + 0.5).clamp(0.0, 1.0)
                };
                let at = (y as usize * width as usize + x as usize) * 4;
                for channel in 0..4 {
                    out[at + channel] = (below[at + channel] as f32 * (1.0 - amount)
                        + above[at + channel] as f32 * amount)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        }
        Frame::from_rgba_bytes(width, height, PixelFormat::Rgba8, &out)
            .unwrap_or_else(|_| self.from.clone())
    }

    /// The picture of a stinger: the clip is played over the change of scene.
    fn render_stinger(&self, t: f32) -> Frame {
        let scene = if t < self
            .transition
            .stinger
            .as_ref()
            .map(|stinger| stinger.cut_point)
            .unwrap_or(0.5)
        {
            self.from.clone()
        } else {
            self.to.clone()
        };
        let Some(stinger) = self.transition.stinger.as_ref() else {
            return scene;
        };
        if stinger.frames.is_empty() {
            return scene;
        }
        let index = ((t * stinger.frames.len() as f32).floor() as usize)
            .min(stinger.frames.len() - 1);
        let clip = &stinger.frames[index];
        let mut canvas = scene;
        let clip_pixels = clip.to_rgba();
        let offset_x = (canvas.width as i32 - clip.width as i32) / 2;
        let offset_y = (canvas.height as i32 - clip.height as i32) / 2;
        for y in 0..clip.height as i32 {
            let canvas_y = offset_y + y;
            if canvas_y < 0 || canvas_y >= canvas.height as i32 {
                continue;
            }
            for x in 0..clip.width as i32 {
                let canvas_x = offset_x + x;
                if canvas_x < 0 || canvas_x >= canvas.width as i32 {
                    continue;
                }
                let clip_at = (y as usize * clip.width as usize + x as usize) * 4;
                let above = [
                    clip_pixels[clip_at],
                    clip_pixels[clip_at + 1],
                    clip_pixels[clip_at + 2],
                    clip_pixels[clip_at + 3],
                ];
                let canvas_at =
                    (canvas_y as usize * canvas.width as usize + canvas_x as usize) * 4;
                let below = [
                    canvas.data[canvas_at],
                    canvas.data[canvas_at + 1],
                    canvas.data[canvas_at + 2],
                    canvas.data[canvas_at + 3],
                ];
                let mixed = blend_pixel(below, above, BlendMode::Normal, 1.0);
                canvas.data[canvas_at..canvas_at + 4].copy_from_slice(&mixed);
            }
        }
        canvas
    }
}

/// The picture of a frame moved by the given offset. The parts of the frame
/// the move leaves behind are empty.
fn shift_frame(frame: &Frame, offset_x: i32, offset_y: i32) -> Frame {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let pixels = frame.to_rgba();
    let mut out = vec![0u8; pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = x as i32 + offset_x;
            let source_y = y as i32 + offset_y;
            if source_x < 0 || source_y < 0 || source_x >= width as i32 || source_y >= height as i32 {
                continue;
            }
            let source_at = (source_y as usize * width + source_x as usize) * 4;
            let at = (y * width + x) * 4;
            out[at..at + 4].copy_from_slice(&pixels[source_at..source_at + 4]);
        }
    }
    Frame::from_rgba_bytes(width as u32, height as u32, PixelFormat::Rgba8, &out)
        .unwrap_or_else(|_| frame.clone())
}

/// The picture of two frames mixed into each other, the second one over the
/// first, by the given share.
pub fn mix_frames(below: &Frame, above: &Frame, t: f32) -> R<Frame> {
    let t = t.clamp(0.0, 1.0);
    let below_pixels = below.to_rgba();
    let above_pixels = if above.width == below.width && above.height == below.height {
        above.to_rgba()
    } else {
        resize_pixels(&above.to_rgba(), above.width, above.height, below.width, below.height)?
    };
    let mut out = vec![0u8; below_pixels.len()];
    for at in 0..out.len() {
        out[at] = (below_pixels[at] as f32 * (1.0 - t) + above_pixels[at] as f32 * t)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    Frame::from_rgba_bytes(below.width, below.height, PixelFormat::Rgba8, &out)
}

/// The bus a track belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bus {
    /// The bus that carries the program.
    #[default]
    Output,
    /// The bus that carries the monitor.
    Monitor,
}

impl Bus {
    /// The name the scene collection store writes.
    pub fn name(&self) -> &'static str {
        match self {
            Bus::Output => "output",
            Bus::Monitor => "monitor",
        }
    }

    /// The bus a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Bus> {
        Some(match name {
            "output" => Bus::Output,
            "monitor" => Bus::Monitor,
            _ => return None,
        })
    }
}

/// Where the sound of a source goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioRouting {
    /// The bits of the tracks of the program bus the sound is sent to.
    pub output_tracks: u64,
    /// The bits of the tracks of the monitor bus the sound is sent to.
    pub monitor_tracks: u64,
}

impl AudioRouting {
    /// The routing that sends a source to one track of the program bus.
    pub fn to_output(track: usize) -> AudioRouting {
        AudioRouting {
            output_tracks: 1u64 << track,
            monitor_tracks: 0,
        }
    }

    /// The routing that sends a source to one track of the monitor bus.
    pub fn to_monitor(track: usize) -> AudioRouting {
        AudioRouting {
            output_tracks: 0,
            monitor_tracks: 1u64 << track,
        }
    }
}

/// A band of the equaliser.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    /// The frequency of the band, in hertz.
    pub frequency: f32,
    /// The gain of the band, in decibels.
    pub gain_db: f32,
    /// The width of the band. A band of one and a half is a little broad.
    pub q: f32,
}

impl Band {
    /// A band with the given frequency and gain.
    pub fn new(frequency: f32, gain_db: f32, q: f32) -> Band {
        Band {
            frequency,
            gain_db,
            q,
        }
    }
}

/// One step of a track's chain of effects.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioEffect {
    /// Hushes the sound that falls below the threshold. The range is the
    /// depth of the hush, the attack is how fast the hush takes hold and the
    /// release is how fast it lets go.
    NoiseGate {
        threshold_db: f32,
        range_db: f32,
        attack_ms: f32,
        release_ms: f32,
    },
    /// Holds the loud sound down. The ratio is the fold the sound is held down
    /// by, the attack is how fast the hold takes hold and the release is how
    /// fast it lets go. The makeup lifts the result, and the knee is the
    /// width of the band over which the hold begins.
    Compressor {
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
        makeup_db: f32,
        knee_db: f32,
    },
    /// Holds the sound under a ceiling. The release is how fast the hold lets
    /// go.
    Limiter {
        ceiling_db: f32,
        release_ms: f32,
    },
    /// Turns the quiet sound down, so that it falls away from the rest. The
    /// ratio is the fold the quiet sound is turned down by, the attack is how
    /// fast the turn takes hold and the release is how fast it lets go.
    Expander {
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
    },
    /// Three bands of sound: one shelf below, one band in the middle and one
    /// shelf above.
    Equalizer {
        low: Band,
        mid: Band,
        high: Band,
    },
    /// Hushes the track while another track is loud. The key is the track the
    /// hush follows, the depth is the most the hush can take away.
    Sidechain {
        key_track: usize,
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
        depth_db: f32,
    },
}

/// A track of the mixer.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrack {
    /// The name the mixer keeps the track under.
    pub id: String,
    /// The name shown for the track.
    pub name: String,
    /// The bus the track belongs to.
    pub bus: Bus,
    /// The gain of the track, in decibels.
    pub gain_db: f32,
    /// Where the sound sits between the two channels, from minus one for the
    /// left channel to one for the right channel.
    pub balance: f32,
    /// The delay of the track, in milliseconds. A positive delay holds the
    /// sound back.
    pub sync_offset_ms: f32,
    /// Whether the track is silent.
    pub mute: bool,
    /// Whether the track is the only one heard on its bus.
    pub solo: bool,
    /// The share of the track that reaches the monitor, from 0 to 1.
    pub monitor_send: f32,
    /// The effects the sound of the track passes through, in order.
    pub effects: Vec<AudioEffect>,
}

impl AudioTrack {
    /// A track on the program bus, at its neutral setting.
    pub fn new(id: &str, name: &str, bus: Bus) -> AudioTrack {
        AudioTrack {
            id: id.to_string(),
            name: name.to_string(),
            bus,
            gain_db: 0.0,
            balance: 0.0,
            sync_offset_ms: 0.0,
            mute: false,
            solo: false,
            monitor_send: 0.0,
            effects: Vec::new(),
        }
    }
}

/// A piece of sound: the samples of one source, interleaved.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioClip {
    /// The rate the samples were taken at, in hertz.
    pub sample_rate: u32,
    /// The number of channels the samples carry.
    pub channels: u16,
    /// The samples, one per channel per frame.
    pub samples: Vec<f32>,
}

impl AudioClip {
    /// A piece of sound with one channel.
    pub fn mono(sample_rate: u32, samples: Vec<f32>) -> AudioClip {
        AudioClip {
            sample_rate,
            channels: 1,
            samples,
        }
    }

    /// A piece of sound with two channels.
    pub fn stereo(sample_rate: u32, samples: Vec<f32>) -> AudioClip {
        AudioClip {
            sample_rate,
            channels: 2,
            samples,
        }
    }

    /// The number of frames the piece of sound holds.
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            return 0;
        }
        self.samples.len() / self.channels as usize
    }

    /// The length of the piece of sound, in milliseconds.
    pub fn duration_ms(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.frames() as f32 * 1000.0 / self.sample_rate as f32
    }
}

/// The sound of one source, and where it goes.
#[derive(Clone, Debug, PartialEq)]
pub struct MixInput {
    /// The name of the source the sound came from.
    pub source_id: String,
    /// Where the sound goes.
    pub routing: AudioRouting,
    /// The sound itself.
    pub clip: AudioClip,
}

/// What a mix produced.
#[derive(Clone, Debug, PartialEq)]
pub struct MixResult {
    /// The program, interleaved with two channels.
    pub output: Vec<f32>,
    /// The monitor, interleaved with two channels.
    pub monitor: Vec<f32>,
    /// The signal of every track, interleaved with two channels.
    pub track_signals: Vec<Vec<f32>>,
    /// The most every track was held down, in decibels. The number is zero
    /// for a track that was never held down.
    pub gain_reduction_db: Vec<f32>,
    /// The loudest sample of every track.
    pub peaks: Vec<f32>,
}

/// The mixer: a set of tracks and the buses they reach.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMixer {
    /// The tracks of the mixer.
    pub tracks: Vec<AudioTrack>,
    /// The rate the mixer works at, in hertz.
    pub sample_rate: u32,
    /// The gain of the program, in decibels.
    pub output_gain_db: f32,
    /// The gain of the monitor, in decibels.
    pub monitor_gain_db: f32,
}

impl AudioMixer {
    /// A mixer with six tracks on the program bus and nothing else.
    pub fn new(sample_rate: u32) -> AudioMixer {
        let names = [
            ("main", "Main"),
            ("auxiliary", "Auxiliary"),
            ("music", "Music"),
            ("voice", "Voice"),
            ("effects", "Effects"),
            ("room", "Room"),
        ];
        AudioMixer {
            tracks: names
                .iter()
                .map(|(id, name)| AudioTrack::new(id, name, Bus::Output))
                .collect(),
            sample_rate,
            output_gain_db: 0.0,
            monitor_gain_db: 0.0,
        }
    }

    /// Puts a track in the mixer and returns where it sits.
    pub fn add_track(&mut self, track: AudioTrack) -> usize {
        self.tracks.push(track);
        self.tracks.len() - 1
    }

    /// The track with the given name, for change.
    pub fn track_mut(&mut self, id: &str) -> Option<&mut AudioTrack> {
        self.tracks.iter_mut().find(|track| track.id == id)
    }

    /// The track with the given name.
    pub fn track(&self, id: &str) -> Option<&AudioTrack> {
        self.tracks.iter().find(|track| track.id == id)
    }

    /// Mixes the sound of the sources into the buses of the mixer.
    ///
    /// Every source is sent to the tracks its routing names. A source routed
    /// to a track of the wrong bus is refused rather than mixed into it.
    pub fn mix(&self, inputs: &[MixInput]) -> R<MixResult> {
        for input in inputs {
            for (mask, bus) in [
                (input.routing.output_tracks, Bus::Output),
                (input.routing.monitor_tracks, Bus::Monitor),
            ] {
                for (index, track) in self.tracks.iter().enumerate() {
                    if mask & (1u64 << index) == 0 {
                        continue;
                    }
                    if track.bus != bus {
                        return Err(format!(
                            "the sound of {} is routed to the track {} of the {} bus, and that track belongs to the {} bus",
                            input.source_id,
                            index,
                            bus.name(),
                            track.bus.name()
                        ));
                    }
                }
            }
        }
        let channels = 2usize;
        let mut sums: Vec<Vec<f32>> = Vec::with_capacity(self.tracks.len());
        for (index, track) in self.tracks.iter().enumerate() {
            let mut sum: Vec<f32> = Vec::new();
            for input in inputs {
                let mask = match track.bus {
                    Bus::Output => input.routing.output_tracks,
                    Bus::Monitor => input.routing.monitor_tracks,
                };
                if mask & (1u64 << index) == 0 {
                    continue;
                }
                let samples = to_stereo(
                    &resample_clip(&input.clip, self.sample_rate),
                    input.clip.channels.max(1) as usize,
                );
                if sum.is_empty() {
                    sum = samples;
                } else {
                    sum = add_signals(&sum, &samples);
                }
            }
            let delay = track.sync_offset_ms * self.sample_rate as f32 / 1000.0;
            sums.push(delay_signal(&sum, channels, delay));
        }
        let levels: Vec<Vec<f32>> = sums
            .iter()
            .map(|signal| signal_levels(signal, channels))
            .collect();
        let mut track_signals: Vec<Vec<f32>> = Vec::with_capacity(self.tracks.len());
        let mut gain_reduction_db: Vec<f32> = Vec::with_capacity(self.tracks.len());
        let mut peaks: Vec<f32> = Vec::with_capacity(self.tracks.len());
        for (index, track) in self.tracks.iter().enumerate() {
            let (signal, reduction) =
                process_track(track, &sums[index], channels, self.sample_rate, &levels);
            peaks.push(signal_peak(&signal));
            track_signals.push(signal);
            gain_reduction_db.push(reduction);
        }
        let frames = track_signals
            .iter()
            .map(|signal| signal.len() / channels)
            .max()
            .unwrap_or(0);
        let mut output = vec![0.0f32; frames * channels];
        let mut monitor = vec![0.0f32; frames * channels];
        let output_solo = self
            .tracks
            .iter()
            .any(|track| track.bus == Bus::Output && track.solo);
        let monitor_solo = self
            .tracks
            .iter()
            .any(|track| track.bus == Bus::Monitor && track.solo);
        for (index, track) in self.tracks.iter().enumerate() {
            if track.mute {
                continue;
            }
            let signal = &track_signals[index];
            let audible = match track.bus {
                Bus::Output => !output_solo || track.solo,
                Bus::Monitor => !monitor_solo || track.solo,
            };
            if !audible {
                continue;
            }
            let frames_of_track = signal.len() / channels;
            for frame in 0..frames_of_track {
                let at = frame * channels;
                let left = signal[at];
                let right = signal[at + 1];
                match track.bus {
                    Bus::Output => {
                        output[at] += left;
                        output[at + 1] += right;
                        let send = track.monitor_send.clamp(0.0, 1.0);
                        monitor[at] += left * send;
                        monitor[at + 1] += right * send;
                    }
                    Bus::Monitor => {
                        monitor[at] += left;
                        monitor[at + 1] += right;
                    }
                }
            }
        }
        let output_gain = db_to_gain(self.output_gain_db);
        let monitor_gain = db_to_gain(self.monitor_gain_db);
        for sample in output.iter_mut() {
            *sample *= output_gain;
        }
        for sample in monitor.iter_mut() {
            *sample *= monitor_gain;
        }
        Ok(MixResult {
            output,
            monitor,
            track_signals,
            gain_reduction_db,
            peaks,
        })
    }
}

/// The gain a number of decibels stands for.
fn db_to_gain(decibels: f32) -> f32 {
    10.0f32.powf(decibels / 20.0)
}

/// The gain of the left and the right channel for a balance between minus one
/// and one.
fn balance_gains(balance: f32) -> (f32, f32) {
    let balance = balance.clamp(-1.0, 1.0);
    if balance < 0.0 {
        (1.0, 1.0 + balance)
    } else {
        (1.0 - balance, 1.0)
    }
}

/// The samples of a piece of sound, laid out as two channels. A piece of
/// sound with one channel is heard in both, and a piece with more than two
/// keeps its first two.
fn to_stereo(samples: &[f32], channels: usize) -> Vec<f32> {
    match channels {
        0 => Vec::new(),
        1 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for sample in samples {
                out.push(*sample);
                out.push(*sample);
            }
            out
        }
        2 => samples.to_vec(),
        _ => {
            let mut out = Vec::with_capacity(samples.len() / channels * 2);
            for frame in samples.chunks_exact(channels) {
                out.push(frame[0]);
                out.push(frame[1]);
            }
            out
        }
    }
}

/// The samples of a piece of sound, brought to the rate of the mixer.
fn resample_clip(clip: &AudioClip, sample_rate: u32) -> Vec<f32> {
    let channels = clip.channels.max(1) as usize;
    let frames = clip.frames();
    if clip.sample_rate == sample_rate || frames == 0 {
        return clip.samples.clone();
    }
    let ratio = clip.sample_rate as f32 / sample_rate as f32;
    let target = ((frames as f32 / ratio).round() as usize).max(1);
    let mut out = vec![0.0f32; target * channels];
    for frame in 0..target {
        let position = frame as f32 * ratio;
        let base = position.floor() as usize;
        let blend = position - base as f32;
        for channel in 0..channels {
            let first = clip.samples.get(base * channels + channel).copied().unwrap_or(0.0);
            let second = clip
                .samples
                .get((base + 1) * channels + channel)
                .copied()
                .unwrap_or(0.0);
            out[frame * channels + channel] = first + (second - first) * blend;
        }
    }
    out
}

/// Two signals added into one, the shorter one padded with silence.
fn add_signals(left: &[f32], right: &[f32]) -> Vec<f32> {
    let mut out = left.to_vec();
    if right.len() > out.len() {
        out.resize(right.len(), 0.0);
    }
    for (slot, value) in out.iter_mut().zip(right.iter()) {
        *slot += value;
    }
    out
}

/// A signal held back by a number of frames. The signal grows by the delay, so
/// that the sound that is held back is still heard.
fn delay_signal(signal: &[f32], channels: usize, delay: f32) -> Vec<f32> {
    if delay <= 0.0 || signal.is_empty() {
        return signal.to_vec();
    }
    let frames = signal.len() / channels;
    let whole = delay.floor() as usize;
    let blend = delay - whole as f32;
    let mut out = vec![0.0f32; signal.len() + whole * channels + channels];
    for frame in 0..frames {
        let source = frame as f32 + blend;
        let base = source.floor() as usize;
        let fraction = source - base as f32;
        for channel in 0..channels {
            let first = signal.get(base * channels + channel).copied().unwrap_or(0.0);
            let second = signal
                .get((base + 1) * channels + channel)
                .copied()
                .unwrap_or(0.0);
            let value = first + (second - first) * fraction;
            let at = (frame + whole) * channels + channel;
            if at < out.len() {
                out[at] += value;
            }
        }
    }
    out
}

/// The level of every frame of a signal, in decibels.
fn signal_levels(signal: &[f32], channels: usize) -> Vec<f32> {
    let frames = signal.len() / channels;
    let mut levels = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut peak = 0.0f32;
        for channel in 0..channels {
            let value = signal[frame * channels + channel].abs();
            if value > peak {
                peak = value;
            }
        }
        levels.push(amplitude_to_db(peak));
    }
    levels
}

/// The loudest sample of a signal.
fn signal_peak(signal: &[f32]) -> f32 {
    signal.iter().fold(0.0f32, |peak, value| {
        let value = value.abs();
        if value > peak {
            value
        } else {
            peak
        }
    })
}

/// The level of an amplitude, in decibels.
fn amplitude_to_db(amplitude: f32) -> f32 {
    20.0 * amplitude.max(1.0e-9).log10()
}

/// The amplitude a level of decibels stands for.
fn db_to_amplitude(decibels: f32) -> f32 {
    10.0f32.powf(decibels / 20.0)
}

/// A follower that follows the level of a signal, quickly when it rises and
/// slowly when it falls.
struct Envelope {
    attack: f32,
    release: f32,
    value: f32,
}

impl Envelope {
    fn new(sample_rate: u32, attack_ms: f32, release_ms: f32) -> Envelope {
        let rate = sample_rate.max(1) as f32;
        Envelope {
            attack: smoothing(attack_ms, rate),
            release: smoothing(release_ms, rate),
            value: 0.0,
        }
    }

    fn process(&mut self, level: f32) -> f32 {
        let coefficient = if level > self.value {
            self.attack
        } else {
            self.release
        };
        self.value += (level - self.value) * coefficient;
        self.value
    }
}

/// The coefficient that smooths a signal over a number of milliseconds.
fn smoothing(milliseconds: f32, rate: f32) -> f32 {
    if milliseconds <= 0.0 {
        return 1.0;
    }
    let samples = milliseconds * rate / 1000.0;
    (1.0 - (-1.0 / samples).exp()).clamp(0.0, 1.0)
}

/// A filter that keeps one band of a signal and holds the rest.
#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl Biquad {
    /// A shelf that lifts everything below the frequency.
    fn low_shelf(frequency: f32, gain_db: f32, sample_rate: u32) -> Biquad {
        let amplitude = 10.0f32.powf(gain_db / 40.0);
        let omega = 2.0 * std::f32::consts::PI * frequency / sample_rate.max(1) as f32;
        let alpha = omega.sin() / 2.0 * 2.0f32.sqrt();
        let cosine = omega.cos();
        let root = amplitude.sqrt();
        let b0 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root * alpha);
        let b1 = 2.0 * amplitude * ((amplitude - 1.0) - (amplitude + 1.0) * cosine);
        let b2 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root * alpha);
        let a0 = (amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root * alpha;
        let a1 = -2.0 * ((amplitude - 1.0) + (amplitude + 1.0) * cosine);
        let a2 = (amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root * alpha;
        Biquad::normalised(b0, b1, b2, a0, a1, a2)
    }

    /// A band that is lifted or turned down.
    fn peak(frequency: f32, gain_db: f32, q: f32, sample_rate: u32) -> Biquad {
        let amplitude = 10.0f32.powf(gain_db / 40.0);
        let omega = 2.0 * std::f32::consts::PI * frequency / sample_rate.max(1) as f32;
        let alpha = omega.sin() / (2.0 * q.max(0.1));
        let cosine = omega.cos();
        let b0 = 1.0 + alpha * amplitude;
        let b1 = -2.0 * cosine;
        let b2 = 1.0 - alpha * amplitude;
        let a0 = 1.0 + alpha / amplitude;
        let a1 = -2.0 * cosine;
        let a2 = 1.0 - alpha / amplitude;
        Biquad::normalised(b0, b1, b2, a0, a1, a2)
    }

    /// A shelf that lifts everything above the frequency.
    fn high_shelf(frequency: f32, gain_db: f32, sample_rate: u32) -> Biquad {
        let amplitude = 10.0f32.powf(gain_db / 40.0);
        let omega = 2.0 * std::f32::consts::PI * frequency / sample_rate.max(1) as f32;
        let alpha = omega.sin() / 2.0 * 2.0f32.sqrt();
        let cosine = omega.cos();
        let root = amplitude.sqrt();
        let b0 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root * alpha);
        let b1 = -2.0 * amplitude * ((amplitude - 1.0) + (amplitude + 1.0) * cosine);
        let b2 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root * alpha);
        let a0 = (amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root * alpha;
        let a1 = 2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cosine);
        let a2 = (amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root * alpha;
        Biquad::normalised(b0, b1, b2, a0, a1, a2)
    }

    fn normalised(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Biquad {
        if a0.abs() < 1.0e-9 {
            return Biquad {
                b0: 1.0,
                b1: 0.0,
                b2: 0.0,
                a1: 0.0,
                a2: 0.0,
            };
        }
        Biquad {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }
}

/// What a filter remembers from the samples it has already seen.
#[derive(Clone, Copy, Debug, Default)]
struct BiquadState {
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadState {
    fn process(&mut self, filter: &Biquad, input: f32) -> f32 {
        let output = filter.b0 * input + filter.b1 * self.x1 + filter.b2 * self.x2
            - filter.a1 * self.y1
            - filter.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = input;
        self.y2 = self.y1;
        self.y1 = output;
        output
    }
}

/// The state one effect keeps while the track is mixed.
enum EffectState {
    Gate {
        envelope: Envelope,
        gain_db: f32,
    },
    Compressor {
        envelope: Envelope,
        gain_db: f32,
    },
    Limiter {
        envelope: Envelope,
        gain_db: f32,
    },
    Expander {
        envelope: Envelope,
        gain_db: f32,
    },
    Equalizer {
        filters: [Biquad; 3],
        states: [[BiquadState; 3]; 2],
    },
    Sidechain {
        attack: f32,
        release: f32,
        gain_db: f32,
    },
}

/// The state the effects of a track start in.
fn effect_states(track: &AudioTrack, sample_rate: u32) -> Vec<EffectState> {
    track
        .effects
        .iter()
        .map(|effect| match effect {
            AudioEffect::NoiseGate {
                attack_ms,
                release_ms,
                ..
            } => EffectState::Gate {
                envelope: Envelope::new(sample_rate, *attack_ms, *release_ms),
                gain_db: 0.0,
            },
            AudioEffect::Compressor {
                attack_ms,
                release_ms,
                ..
            } => EffectState::Compressor {
                envelope: Envelope::new(sample_rate, *attack_ms, *release_ms),
                gain_db: 0.0,
            },
            AudioEffect::Limiter { release_ms, .. } => EffectState::Limiter {
                envelope: Envelope::new(sample_rate, 1.0, *release_ms),
                gain_db: 0.0,
            },
            AudioEffect::Expander {
                attack_ms,
                release_ms,
                ..
            } => EffectState::Expander {
                envelope: Envelope::new(sample_rate, *attack_ms, *release_ms),
                gain_db: 0.0,
            },
            AudioEffect::Equalizer { low, mid, high } => EffectState::Equalizer {
                filters: [
                    Biquad::low_shelf(low.frequency, low.gain_db, sample_rate),
                    Biquad::peak(mid.frequency, mid.gain_db, mid.q, sample_rate),
                    Biquad::high_shelf(high.frequency, high.gain_db, sample_rate),
                ],
                states: [[BiquadState::default(); 3]; 2],
            },
            AudioEffect::Sidechain {
                attack_ms,
                release_ms,
                ..
            } => EffectState::Sidechain {
                attack: smoothing(*attack_ms, sample_rate as f32),
                release: smoothing(*release_ms, sample_rate as f32),
                gain_db: 0.0,
            },
        })
        .collect()
}

/// The gain a compressor holds a sound down by, in decibels.
fn compressor_reduction(
    level_db: f32,
    threshold_db: f32,
    ratio: f32,
    knee_db: f32,
) -> f32 {
    let ratio = ratio.max(1.0);
    let slope = 1.0 / ratio - 1.0;
    let over = level_db - threshold_db;
    if knee_db > 0.0 {
        if over <= -knee_db / 2.0 {
            return 0.0;
        }
        if over < knee_db / 2.0 {
            return slope * (over + knee_db / 2.0).powi(2) / (2.0 * knee_db);
        }
    } else if over <= 0.0 {
        // A sound that sits below the threshold is left alone: the
        // compressor holds a loud sound down, it does not lift a quiet one.
        return 0.0;
    }
    slope * over
}

/// The gain an expander turns a quiet sound down by, in decibels.
fn expander_reduction(level_db: f32, threshold_db: f32, ratio: f32) -> f32 {
    let ratio = ratio.max(1.0);
    if level_db >= threshold_db {
        return 0.0;
    }
    (1.0 / ratio - 1.0) * (threshold_db - level_db)
}

/// The gain a sidechain holds a track down by, in decibels.
fn sidechain_reduction(key_db: f32, threshold_db: f32, ratio: f32, depth_db: f32) -> f32 {
    let over = key_db - threshold_db;
    if over <= 0.0 {
        return 0.0;
    }
    let ratio = ratio.max(1.0);
    (-(1.0 - 1.0 / ratio) * over).max(-depth_db.abs())
}

/// The signal of a track after its effects, its gain and its balance, and the
/// most it was held down.
fn process_track(
    track: &AudioTrack,
    signal: &[f32],
    channels: usize,
    sample_rate: u32,
    levels: &[Vec<f32>],
) -> (Vec<f32>, f32) {
    let mut out = signal.to_vec();
    if out.is_empty() {
        return (out, 0.0);
    }
    let mut states = effect_states(track, sample_rate);
    let frames = out.len() / channels;
    let mut reduction = 0.0f32;
    for frame in 0..frames {
        for (state, effect) in states.iter_mut().zip(track.effects.iter()) {
            match (state, effect) {
                (
                    EffectState::Gate {
                        envelope,
                        gain_db,
                    },
                    AudioEffect::NoiseGate {
                        threshold_db,
                        range_db,
                        ..
                    },
                ) => {
                    let level = frame_peak(&out, frame, channels);
                    let tracked = envelope.process(level);
                    let target = if amplitude_to_db(tracked) >= *threshold_db {
                        0.0
                    } else {
                        -*range_db
                    };
                    *gain_db = move_gain(*gain_db, target, envelope);
                    let gain = db_to_gain(*gain_db);
                    scale_frame(&mut out, frame, channels, gain);
                    reduction = reduction.min(*gain_db);
                }
                (
                    EffectState::Compressor {
                        envelope,
                        gain_db,
                    },
                    AudioEffect::Compressor {
                        threshold_db,
                        ratio,
                        makeup_db,
                        knee_db,
                        ..
                    },
                ) => {
                    let level = frame_peak(&out, frame, channels);
                    let tracked = envelope.process(level);
                    let target = compressor_reduction(
                        amplitude_to_db(tracked),
                        *threshold_db,
                        *ratio,
                        *knee_db,
                    );
                    *gain_db = move_gain(*gain_db, target, envelope);
                    let gain = db_to_gain(*gain_db + *makeup_db);
                    scale_frame(&mut out, frame, channels, gain);
                    reduction = reduction.min(*gain_db);
                }
                (
                    EffectState::Limiter {
                        envelope,
                        gain_db,
                    },
                    AudioEffect::Limiter {
                        ceiling_db,
                        ..
                    },
                ) => {
                    let level = frame_peak(&out, frame, channels);
                    let tracked = envelope.process(level);
                    let target = (*ceiling_db - amplitude_to_db(tracked)).min(0.0);
                    *gain_db = move_gain(*gain_db, target, envelope);
                    let gain = db_to_gain(*gain_db);
                    scale_frame(&mut out, frame, channels, gain);
                    let ceiling = db_to_amplitude(*ceiling_db);
                    clamp_frame(&mut out, frame, channels, ceiling);
                    reduction = reduction.min(*gain_db);
                }
                (
                    EffectState::Expander {
                        envelope,
                        gain_db,
                    },
                    AudioEffect::Expander {
                        threshold_db,
                        ratio,
                        ..
                    },
                ) => {
                    let level = frame_peak(&out, frame, channels);
                    let tracked = envelope.process(level);
                    let target = expander_reduction(
                        amplitude_to_db(tracked),
                        *threshold_db,
                        *ratio,
                    );
                    *gain_db = move_gain(*gain_db, target, envelope);
                    let gain = db_to_gain(*gain_db);
                    scale_frame(&mut out, frame, channels, gain);
                    reduction = reduction.min(*gain_db);
                }
                (
                    EffectState::Equalizer { filters, states },
                    AudioEffect::Equalizer { .. },
                ) => {
                    for channel in 0..channels {
                        let slot = channel.min(1);
                        let value = out[frame * channels + channel];
                        let mut filtered = value;
                        // Every filter of the chain keeps its own memory of
                        // the samples it has already seen.
                        for (index, filter) in filters.iter().enumerate() {
                            filtered = states[slot][index].process(filter, filtered);
                        }
                        out[frame * channels + channel] = filtered;
                    }
                }
                (
                    EffectState::Sidechain {
                        attack,
                        release,
                        gain_db,
                    },
                    AudioEffect::Sidechain {
                        key_track,
                        threshold_db,
                        ratio,
                        depth_db,
                        ..
                    },
                ) => {
                    let key = levels
                        .get(*key_track)
                        .and_then(|track_levels| track_levels.get(frame))
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY);
                    let target = sidechain_reduction(key, *threshold_db, *ratio, *depth_db);
                    let coefficient = if target < *gain_db { *attack } else { *release };
                    *gain_db += (target - *gain_db) * coefficient;
                    let gain = db_to_gain(*gain_db);
                    scale_frame(&mut out, frame, channels, gain);
                    reduction = reduction.min(*gain_db);
                }
                _ => {}
            }
        }
    }
    let gain = db_to_gain(track.gain_db);
    let (left_gain, right_gain) = balance_gains(track.balance);
    for frame in 0..frames {
        out[frame * channels] *= gain * left_gain;
        out[frame * channels + 1] *= gain * right_gain;
    }
    (out, reduction)
}

/// The gain moved towards a target, quickly when it falls and slowly when it
/// rises.
fn move_gain(current: f32, target: f32, envelope: &Envelope) -> f32 {
    let coefficient = if target < current {
        envelope.attack
    } else {
        envelope.release
    };
    current + (target - current) * coefficient
}

/// The loudest sample of a frame of a signal.
fn frame_peak(signal: &[f32], frame: usize, channels: usize) -> f32 {
    let mut peak = 0.0f32;
    for channel in 0..channels {
        let value = signal[frame * channels + channel].abs();
        if value > peak {
            peak = value;
        }
    }
    peak
}

/// A frame of a signal turned down by a gain.
fn scale_frame(signal: &mut [f32], frame: usize, channels: usize, gain: f32) {
    for channel in 0..channels {
        signal[frame * channels + channel] *= gain;
    }
}

/// A frame of a signal held under a ceiling.
fn clamp_frame(signal: &mut [f32], frame: usize, channels: usize, ceiling: f32) {
    for channel in 0..channels {
        let value = &mut signal[frame * channels + channel];
        *value = value.clamp(-ceiling, ceiling);
    }
}

/// A named set of settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profile {
    /// The name the show keeps the profile under.
    pub name: String,
    /// The settings of the profile, by name.
    pub settings: BTreeMap<String, String>,
}

impl Profile {
    /// A profile with no settings.
    pub fn new(name: &str) -> Profile {
        Profile {
            name: name.to_string(),
            settings: BTreeMap::new(),
        }
    }

    /// Holds a setting, in place of any setting of the same name.
    pub fn set(&mut self, key: &str, value: &str) -> &mut Profile {
        self.settings.insert(key.to_string(), value.to_string());
        self
    }

    /// The setting of the given name.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.settings.get(key).map(|value| value.as_str())
    }
}

/// A show: the scenes and the profiles that belong to it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneCollection {
    /// The name of the show.
    pub name: String,
    /// The scenes of the show.
    pub scenes: Vec<Scene>,
    /// The profiles of the show.
    pub profiles: Vec<Profile>,
}

/// The name the store gives the format it writes.
const COLLECTION_FORMAT: &str = "scene-collection";

/// The counter that keeps the name of a partly written file unique.
static SAVE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

impl SceneCollection {
    /// A show with no scenes and no profiles.
    pub fn new(name: &str) -> SceneCollection {
        SceneCollection {
            name: name.to_string(),
            scenes: Vec::new(),
            profiles: Vec::new(),
        }
    }

    /// Puts a scene in the show and returns where it sits.
    pub fn add_scene(&mut self, scene: Scene) -> usize {
        self.scenes.push(scene);
        self.scenes.len() - 1
    }

    /// The profile with the given name.
    pub fn profile(&self, name: &str) -> Option<&Profile> {
        self.profiles.iter().find(|profile| profile.name == name)
    }

    /// Puts a profile in the show and returns where it sits.
    pub fn add_profile(&mut self, profile: Profile) -> usize {
        self.profiles.push(profile);
        self.profiles.len() - 1
    }

    /// The show as a JSON document.
    ///
    /// The document holds the names and the settings of the show and nothing
    /// else: it carries no record of the machine it was written on, of the
    /// person who wrote it or of the moment it was written.
    pub fn to_json(&self) -> String {
        let value = serde_json::json!({
            "format": COLLECTION_FORMAT,
            "name": self.name,
            "scenes": self.scenes.iter().map(scene_to_json).collect::<Vec<_>>(),
            "profiles": self.profiles.iter().map(profile_to_json).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string())
    }

    /// The show a JSON document holds.
    pub fn from_json(text: &str) -> R<SceneCollection> {
        let value: serde_json::Value = serde_json::from_str(text)
            .map_err(|error| format!("the show is not a JSON document: {error}"))?;
        let format = json_string(&value, "format")?;
        if format != COLLECTION_FORMAT {
            return Err(format!(
                "the document holds the format {format}, and this store reads {COLLECTION_FORMAT}"
            ));
        }
        let name = json_string(&value, "name")?;
        let scenes_value = json_field(&value, "scenes")?;
        let scenes_array = scenes_value.as_array().ok_or("the scenes of the show are not a list")?;
        let mut scenes = Vec::with_capacity(scenes_array.len());
        for (index, scene_value) in scenes_array.iter().enumerate() {
            scenes.push(scene_from_json(scene_value, index)?);
        }
        let profiles_value = json_field(&value, "profiles")?;
        let profiles_array = profiles_value
            .as_array()
            .ok_or("the profiles of the show are not a list")?;
        let mut profiles = Vec::with_capacity(profiles_array.len());
        for (index, profile_value) in profiles_array.iter().enumerate() {
            profiles.push(profile_from_json(profile_value, index)?);
        }
        Ok(SceneCollection {
            name,
            scenes,
            profiles,
        })
    }

    /// Writes the show to a file.
    ///
    /// The document is written to a file beside the target, flushed to the
    /// disk and then moved into place, so that a reader never sees half a
    /// show.
    pub fn save(&self, path: &Path) -> R<()> {
        let text = self.to_json();
        write_file_atomic(path, text.as_bytes())
    }

    /// Reads the show from a file.
    pub fn load(path: &Path) -> R<SceneCollection> {
        let text = fs::read_to_string(path)
            .map_err(|error| format!("the show {} could not be read: {error}", path.display()))?;
        SceneCollection::from_json(&text)
    }

    /// Applies a profile to the compositor and the mixer.
    pub fn apply_profile(
        &self,
        name: &str,
        compositor: &mut Compositor,
        mixer: &mut AudioMixer,
    ) -> R<()> {
        let profile = self
            .profile(name)
            .ok_or_else(|| format!("the show holds no profile named {name}"))?;
        for (key, value) in &profile.settings {
            match key.as_str() {
                "canvas.width" => compositor.width = parse_setting_u32(value, key)?,
                "canvas.height" => compositor.height = parse_setting_u32(value, key)?,
                "audio.sample_rate" => mixer.sample_rate = parse_setting_u32(value, key)?,
                "audio.output_gain_db" => mixer.output_gain_db = parse_setting_f32(value, key)?,
                "audio.monitor_gain_db" => mixer.monitor_gain_db = parse_setting_f32(value, key)?,
                other => {
                    return Err(format!(
                        "the profile {name} carries the setting {other}, which the show does not know"
                    ))
                }
            }
        }
        Ok(())
    }
}

/// A studio: the show, the canvas it is drawn on and the mixer it plays
/// through.
#[derive(Clone, Debug, PartialEq)]
pub struct Studio {
    /// The name of the show.
    pub name: String,
    /// The scenes and the canvas.
    pub compositor: Compositor,
    /// The tracks and the buses.
    pub mixer: AudioMixer,
    /// The profiles of the show.
    pub profiles: Vec<Profile>,
}

impl Studio {
    /// A studio with an empty show, a canvas of the given size and a mixer
    /// that works at the given rate.
    pub fn new(name: &str, width: u32, height: u32, sample_rate: u32) -> Studio {
        Studio {
            name: name.to_string(),
            compositor: Compositor::new(width, height),
            mixer: AudioMixer::new(sample_rate),
            profiles: Vec::new(),
        }
    }

    /// The show as it is written to a file.
    pub fn collection(&self) -> SceneCollection {
        SceneCollection {
            name: self.name.clone(),
            scenes: self.compositor.scenes.clone(),
            profiles: self.profiles.clone(),
        }
    }

    /// Takes a show into the studio.
    pub fn load_collection(&mut self, collection: SceneCollection) {
        self.name = collection.name;
        self.compositor.scenes = collection.scenes;
        self.profiles = collection.profiles;
    }

    /// Writes the show to a file.
    pub fn save(&self, path: &Path) -> R<()> {
        self.collection().save(path)
    }

    /// Reads a show from a file into a studio with a canvas of the given size
    /// and a mixer that works at the given rate.
    pub fn load(path: &Path, width: u32, height: u32, sample_rate: u32) -> R<Studio> {
        let collection = SceneCollection::load(path)?;
        let mut studio = Studio::new(&collection.name, width, height, sample_rate);
        studio.load_collection(collection);
        Ok(studio)
    }

    /// The picture shown in the preview.
    pub fn render_preview(&self, provider: &mut dyn FrameProvider) -> R<Frame> {
        self.compositor.render_preview(provider)
    }

    /// The picture shown in the program.
    pub fn render_program(&self, provider: &mut dyn FrameProvider) -> R<Frame> {
        self.compositor.render_program(provider)
    }

    /// Mixes the sound of the sources.
    pub fn mix_audio(&self, inputs: &[MixInput]) -> R<MixResult> {
        self.mixer.mix(inputs)
    }

    /// Starts a change of scene in the program. The picture of the scene that
    /// is in the program now and the picture of the scene that comes next are
    /// rendered before the change begins.
    pub fn begin_transition(
        &self,
        to_scene: &str,
        transition: Transition,
        provider: &mut dyn FrameProvider,
    ) -> R<TransitionEngine> {
        let from = self.compositor.render_program(provider)?;
        let to = self.compositor.render_scene(to_scene, provider)?;
        TransitionEngine::new(from, to, transition)
    }

    /// Applies a profile of the show.
    pub fn apply_profile(&mut self, name: &str) -> R<()> {
        let collection = self.collection();
        collection.apply_profile(name, &mut self.compositor, &mut self.mixer)
    }
}

/// The JSON of a scene.
fn scene_to_json(scene: &Scene) -> serde_json::Value {
    serde_json::json!({
        "id": scene.id,
        "name": scene.name,
        "sources": scene.sources.iter().map(source_to_json).collect::<Vec<_>>(),
    })
}

/// The JSON of a source.
fn source_to_json(source: &Source) -> serde_json::Value {
    let content = match &source.content {
        SourceContent::Color(colour) => serde_json::json!({
            "kind": "color",
            "color": [colour.r, colour.g, colour.b],
        }),
        SourceContent::Scene(scene_id) => serde_json::json!({
            "kind": "scene",
            "scene": scene_id,
        }),
        SourceContent::External => serde_json::json!({ "kind": "external" }),
    };
    let transform = &source.transform;
    serde_json::json!({
        "id": source.id,
        "name": source.name,
        "kind": source.kind.name(),
        "content": content,
        "visible": source.visible,
        "locked": source.locked,
        "opacity": source.opacity,
        "blend_mode": source.blend_mode.name(),
        "transform": {
            "position": [transform.position.x, transform.position.y],
            "scale": [transform.scale.x, transform.scale.y],
            "rotation_degrees": transform.rotation_degrees,
            "crop": transform.crop.map(rect_to_json),
            "pad": transform.pad.map(pad_to_json),
            "bounds": transform.bounds.name(),
        },
        "filters": source.filters.iter().map(filter_to_json).collect::<Vec<_>>(),
        "routing": {
            "output_tracks": source.routing.output_tracks,
            "monitor_tracks": source.routing.monitor_tracks,
        },
    })
}

/// The JSON of a filter.
fn filter_to_json(filter: &Filter) -> serde_json::Value {
    match filter {
        Filter::ChromaKey {
            key,
            similarity,
            smoothness,
            spill,
        } => serde_json::json!({
            "kind": filter.name(),
            "key": [key.r, key.g, key.b],
            "similarity": similarity,
            "smoothness": smoothness,
            "spill": spill,
        }),
        Filter::LumaKey { low, high } => serde_json::json!({
            "kind": filter.name(),
            "low": low,
            "high": high,
        }),
        Filter::ColorCorrection {
            brightness,
            contrast,
            saturation,
            gamma,
            hue_degrees,
        } => serde_json::json!({
            "kind": filter.name(),
            "brightness": brightness,
            "contrast": contrast,
            "saturation": saturation,
            "gamma": gamma,
            "hue_degrees": hue_degrees,
        }),
        Filter::Lut3d { lut } => serde_json::json!({
            "kind": filter.name(),
            "cube": lut.to_cube_text(),
        }),
        Filter::CropPad { crop, pad, fill } => serde_json::json!({
            "kind": filter.name(),
            "crop": crop.map(rect_to_json),
            "pad": pad.map(pad_to_json),
            "fill": [fill.r, fill.g, fill.b],
        }),
        Filter::Sharpen { amount } => serde_json::json!({
            "kind": filter.name(),
            "amount": amount,
        }),
        Filter::Scale { width, height } => serde_json::json!({
            "kind": filter.name(),
            "width": width,
            "height": height,
        }),
    }
}

/// The JSON of a rectangle.
fn rect_to_json(rect: Rect) -> serde_json::Value {
    serde_json::json!({
        "x": rect.x,
        "y": rect.y,
        "width": rect.width,
        "height": rect.height,
    })
}

/// The JSON of a border.
fn pad_to_json(pad: Pad) -> serde_json::Value {
    serde_json::json!({
        "left": pad.left,
        "top": pad.top,
        "right": pad.right,
        "bottom": pad.bottom,
    })
}

/// The JSON of a profile.
fn profile_to_json(profile: &Profile) -> serde_json::Value {
    serde_json::json!({
        "name": profile.name,
        "settings": profile.settings,
    })
}

/// The scene a JSON document holds.
fn scene_from_json(value: &serde_json::Value, index: usize) -> R<Scene> {
    let id = json_string(value, "id")?;
    if id.is_empty() {
        return Err(format!("the scene {index} carries no name"));
    }
    let name = json_string(value, "name")?;
    let sources_value = json_field(value, "sources")?;
    let sources_array = sources_value
        .as_array()
        .ok_or_else(|| format!("the sources of the scene {id} are not a list"))?;
    let mut sources = Vec::with_capacity(sources_array.len());
    for source_value in sources_array {
        sources.push(source_from_json(source_value)?);
    }
    Ok(Scene {
        id,
        name,
        sources,
    })
}

/// The source a JSON document holds.
fn source_from_json(value: &serde_json::Value) -> R<Source> {
    let id = json_string(value, "id")?;
    let name = json_string(value, "name")?;
    let kind_name = json_string(value, "kind")?;
    let kind = SourceKind::parse(&kind_name)
        .ok_or_else(|| format!("the source {id} names the kind {kind_name}, which is not a kind"))?;
    let content_value = json_field(value, "content")?;
    let content_kind = json_string(content_value, "kind")?;
    let content = match content_kind.as_str() {
        "color" => {
            let colour = json_field(content_value, "color")?;
            SourceContent::Color(Rgb::new(
                json_f32_at(colour, 0, "the colour of the source")?,
                json_f32_at(colour, 1, "the colour of the source")?,
                json_f32_at(colour, 2, "the colour of the source")?,
            ))
        }
        "scene" => SourceContent::Scene(json_string(content_value, "scene")?),
        "external" => SourceContent::External,
        other => {
            return Err(format!(
                "the source {id} names the content {other}, which is not a content"
            ))
        }
    };
    let visible = json_bool(value, "visible")?;
    let locked = json_bool(value, "locked")?;
    let opacity = json_f32(value, "opacity")?;
    let blend_name = json_string(value, "blend_mode")?;
    let blend_mode = BlendMode::parse(&blend_name).ok_or_else(|| {
        format!("the source {id} names the blend mode {blend_name}, which is not a blend mode")
    })?;
    let transform_value = json_field(value, "transform")?;
    let position = json_field(transform_value, "position")?;
    let scale = json_field(transform_value, "scale")?;
    let bounds_name = json_string(transform_value, "bounds")?;
    let bounds = Alignment::parse(&bounds_name).ok_or_else(|| {
        format!("the source {id} names the bounds {bounds_name}, which are not a placement")
    })?;
    let crop = match json_field(transform_value, "crop")? {
        serde_json::Value::Null => None,
        crop_value => Some(rect_from_json(crop_value)?),
    };
    let pad = match json_field(transform_value, "pad")? {
        serde_json::Value::Null => None,
        pad_value => Some(pad_from_json(pad_value)?),
    };
    let transform = Transform {
        position: Vec2::new(
            json_f32_at(position, 0, "the position of the source")?,
            json_f32_at(position, 1, "the position of the source")?,
        ),
        scale: Vec2::new(
            json_f32_at(scale, 0, "the size of the source")?,
            json_f32_at(scale, 1, "the size of the source")?,
        ),
        rotation_degrees: json_f32(transform_value, "rotation_degrees")?,
        crop,
        pad,
        bounds,
    };
    let filters_value = json_field(value, "filters")?;
    let filters_array = filters_value
        .as_array()
        .ok_or_else(|| format!("the filters of the source {id} are not a list"))?;
    let mut filters = Vec::with_capacity(filters_array.len());
    for filter_value in filters_array {
        filters.push(filter_from_json(filter_value)?);
    }
    let routing_value = json_field(value, "routing")?;
    let routing = AudioRouting {
        output_tracks: json_u64(routing_value, "output_tracks")?,
        monitor_tracks: json_u64(routing_value, "monitor_tracks")?,
    };
    Ok(Source {
        id,
        name,
        kind,
        content,
        transform,
        opacity,
        blend_mode,
        visible,
        locked,
        filters,
        routing,
    })
}

/// The filter a JSON document holds.
fn filter_from_json(value: &serde_json::Value) -> R<Filter> {
    let kind = json_string(value, "kind")?;
    Ok(match kind.as_str() {
        "chroma_key" => {
            let key = json_field(value, "key")?;
            Filter::ChromaKey {
                key: Rgb::new(
                    json_f32_at(key, 0, "the key colour")?,
                    json_f32_at(key, 1, "the key colour")?,
                    json_f32_at(key, 2, "the key colour")?,
                ),
                similarity: json_f32(value, "similarity")?,
                smoothness: json_f32(value, "smoothness")?,
                spill: json_f32(value, "spill")?,
            }
        }
        "luma_key" => Filter::LumaKey {
            low: json_f32(value, "low")?,
            high: json_f32(value, "high")?,
        },
        "color_correction" => Filter::ColorCorrection {
            brightness: json_f32(value, "brightness")?,
            contrast: json_f32(value, "contrast")?,
            saturation: json_f32(value, "saturation")?,
            gamma: json_f32(value, "gamma")?,
            hue_degrees: json_f32(value, "hue_degrees")?,
        },
        "lut3d" => {
            let cube = json_string(value, "cube")?;
            Filter::Lut3d {
                lut: Lut3d::parse_cube(&cube)?,
            }
        }
        "crop_pad" => {
            let fill = json_field(value, "fill")?;
            let crop = match json_field(value, "crop")? {
                serde_json::Value::Null => None,
                crop_value => Some(rect_from_json(crop_value)?),
            };
            let pad = match json_field(value, "pad")? {
                serde_json::Value::Null => None,
                pad_value => Some(pad_from_json(pad_value)?),
            };
            Filter::CropPad {
                crop,
                pad,
                fill: Rgb::new(
                    json_f32_at(fill, 0, "the fill colour")?,
                    json_f32_at(fill, 1, "the fill colour")?,
                    json_f32_at(fill, 2, "the fill colour")?,
                ),
            }
        }
        "sharpen" => Filter::Sharpen {
            amount: json_f32(value, "amount")?,
        },
        "scale" => Filter::Scale {
            width: json_u32(value, "width")?,
            height: json_u32(value, "height")?,
        },
        other => return Err(format!("the filter kind {other} is not a kind of filter")),
    })
}

/// The rectangle a JSON document holds.
fn rect_from_json(value: &serde_json::Value) -> R<Rect> {
    Ok(Rect {
        x: json_i32(value, "x")?,
        y: json_i32(value, "y")?,
        width: json_u32(value, "width")?,
        height: json_u32(value, "height")?,
    })
}

/// The border a JSON document holds.
fn pad_from_json(value: &serde_json::Value) -> R<Pad> {
    Ok(Pad {
        left: json_u32(value, "left")?,
        top: json_u32(value, "top")?,
        right: json_u32(value, "right")?,
        bottom: json_u32(value, "bottom")?,
    })
}

/// The profile a JSON document holds.
fn profile_from_json(value: &serde_json::Value, index: usize) -> R<Profile> {
    let name = json_string(value, "name")?;
    if name.is_empty() {
        return Err(format!("the profile {index} carries no name"));
    }
    let settings_value = json_field(value, "settings")?;
    let settings_object = settings_value
        .as_object()
        .ok_or_else(|| format!("the settings of the profile {name} are not a list of pairs"))?;
    let mut settings = BTreeMap::new();
    for (key, setting) in settings_object {
        let text = setting
            .as_str()
            .ok_or_else(|| format!("the setting {key} of the profile {name} is not a text"))?;
        settings.insert(key.clone(), text.to_string());
    }
    Ok(Profile { name, settings })
}

/// A field of a JSON document.
fn json_field<'a>(
    value: &'a serde_json::Value,
    key: &str,
) -> R<&'a serde_json::Value> {
    value
        .get(key)
        .ok_or_else(|| format!("the document holds no field named {key}"))
}

/// A text field of a JSON document.
fn json_string(value: &serde_json::Value, key: &str) -> R<String> {
    let field = json_field(value, key)?;
    field
        .as_str()
        .map(|text| text.to_string())
        .ok_or_else(|| format!("the field {key} is not a text"))
}

/// A true or false field of a JSON document.
fn json_bool(value: &serde_json::Value, key: &str) -> R<bool> {
    let field = json_field(value, key)?;
    field
        .as_bool()
        .ok_or_else(|| format!("the field {key} is not true or false"))
}

/// A number field of a JSON document.
fn json_f32(value: &serde_json::Value, key: &str) -> R<f32> {
    let field = json_field(value, key)?;
    field
        .as_f64()
        .map(|number| number as f32)
        .ok_or_else(|| format!("the field {key} is not a number"))
}

/// A whole number field of a JSON document.
fn json_u32(value: &serde_json::Value, key: &str) -> R<u32> {
    let field = json_field(value, key)?;
    field
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .ok_or_else(|| format!("the field {key} is not a whole number"))
}

/// A whole number field of a JSON document that may be negative.
fn json_i32(value: &serde_json::Value, key: &str) -> R<i32> {
    let field = json_field(value, key)?;
    field
        .as_i64()
        .and_then(|number| i32::try_from(number).ok())
        .ok_or_else(|| format!("the field {key} is not a whole number"))
}

/// A whole number field of a JSON document that holds a set of bits.
fn json_u64(value: &serde_json::Value, key: &str) -> R<u64> {
    let field = json_field(value, key)?;
    field
        .as_u64()
        .ok_or_else(|| format!("the field {key} is not a whole number"))
}

/// A number of a list of a JSON document.
fn json_f32_at(value: &serde_json::Value, index: usize, what: &str) -> R<f32> {
    let list = value
        .as_array()
        .ok_or_else(|| format!("{what} is not a list of numbers"))?;
    list.get(index)
        .and_then(|entry| entry.as_f64())
        .map(|number| number as f32)
        .ok_or_else(|| format!("{what} holds no number at the place {index}"))
}

/// A whole number of a setting.
fn parse_setting_u32(value: &str, key: &str) -> R<u32> {
    value
        .parse::<u32>()
        .map_err(|_| format!("the setting {key} holds {value}, which is not a whole number"))
}

/// A number of a setting.
fn parse_setting_f32(value: &str, key: &str) -> R<f32> {
    value
        .parse::<f32>()
        .map_err(|_| format!("the setting {key} holds {value}, which is not a number"))
}

/// Writes bytes to a file in one step: the bytes go to a file beside the
/// target, are flushed to the disk, and the file is then moved into place.
fn write_file_atomic(path: &Path, bytes: &[u8]) -> R<()> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => Path::new(".").to_path_buf(),
    };
    let name = path
        .file_name()
        .ok_or_else(|| format!("the file {} has no name", path.display()))?
        .to_string_lossy()
        .to_string();
    let sequence = SAVE_SEQUENCE.fetch_add(1, Ordering::SeqCst);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.subsec_nanos())
        .unwrap_or(0);
    let temp = parent.join(format!(".{name}.{sequence}.{stamp}.part"));
    {
        let mut file = File::create(&temp).map_err(|error| {
            format!("the file {} could not be created: {error}", temp.display())
        })?;
        file.write_all(bytes).map_err(|error| {
            format!("the file {} could not be written: {error}", temp.display())
        })?;
        file.sync_all().map_err(|error| {
            format!("the file {} could not be flushed: {error}", temp.display())
        })?;
    }
    fs::rename(&temp, path).map_err(|error| {
        let _ = fs::remove_file(&temp);
        format!(
            "the file {} could not be moved into place: {error}",
            path.display()
        )
    })?;
    if let Ok(directory) = File::open(&parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure-Rust PNG decoder for Studio image/mask/slideshow sources
// ---------------------------------------------------------------------------

const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const PNG_LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const PNG_LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const PNG_DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const PNG_DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

fn png_crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in kind.iter().chain(data.iter()) {
        let mut v = (crc ^ u32::from(b)) & 0xFF;
        for _ in 0..8 {
            v = if v & 1 != 0 { 0xEDB8_8320 ^ (v >> 1) } else { v >> 1 };
        }
        crc = v ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn png_adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

struct PngBits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> PngBits<'a> {
    fn bits(&mut self, count: usize) -> R<u32> {
        let mut v = 0u32;
        for i in 0..count {
            let pos = self.bit + i;
            let byte = *self
                .bytes
                .get(pos / 8)
                .ok_or_else(|| "PNG deflate stream truncated".to_owned())?;
            v |= u32::from((byte >> (pos % 8)) & 1) << i;
        }
        self.bit += count;
        Ok(v)
    }

    fn align(&mut self) {
        self.bit = (self.bit + 7) / 8 * 8;
    }
}

struct PngHuff {
    counts: [u16; 16],
    bases: [u32; 16],
    offsets: [u16; 16],
    symbols: Vec<u16>,
}

fn png_huff_build(lengths: &[u8]) -> R<PngHuff> {
    let mut counts = [0u16; 16];
    for &l in lengths {
        let li = usize::from(l);
        if li >= 16 {
            return Err("PNG Huffman length out of range".to_owned());
        }
        if li != 0 {
            counts[li] += 1;
        }
    }
    let mut left = 1i32;
    for &c in &counts[1..16] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err("PNG Huffman table oversubscribed".to_owned());
        }
    }
    let (mut bases, mut offsets) = ([0u32; 16], [0u16; 16]);
    let (mut next, mut total) = (0u32, 0u16);
    for len in 1..16 {
        bases[len] = next;
        next = (next + u32::from(counts[len])) << 1;
        offsets[len] = total;
        total = total
            .checked_add(counts[len])
            .ok_or_else(|| "PNG Huffman symbol count overflow".to_owned())?;
    }
    let mut symbols = vec![0u16; usize::from(total)];
    let mut cur = offsets;
    for (sym, &l) in lengths.iter().enumerate() {
        if l != 0 {
            let li = usize::from(l);
            symbols[usize::from(cur[li])] = sym as u16;
            cur[li] += 1;
        }
    }
    Ok(PngHuff { counts, bases, offsets, symbols })
}

fn png_huff_decode(r: &mut PngBits<'_>, h: &PngHuff) -> R<u16> {
    let mut v = 0u32;
    for len in 1..=15 {
        v = (v << 1) | r.bits(1)?;
        let span = u32::from(h.counts[len]);
        if span > 0 && v >= h.bases[len] && v - h.bases[len] < span {
            let idx = usize::from(h.offsets[len]) + (v - h.bases[len]) as usize;
            return h
                .symbols
                .get(idx)
                .copied()
                .ok_or_else(|| "PNG Huffman symbol index out of range".to_owned());
        }
    }
    Err("PNG invalid Huffman code".to_owned())
}

fn png_inflate(data: &[u8], max_bytes: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("PNG zlib stream truncated".to_owned());
    }
    let (cmf, flg) = (data[0], data[1]);
    if (cmf & 0x0F) != 8
        || (cmf >> 4) > 7
        || ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0
        || (flg & 0x20) != 0
    {
        return Err("PNG zlib header invalid".to_owned());
    }
    let deflate = &data[2..];
    let mut r = PngBits { bytes: deflate, bit: 0 };
    let mut out = Vec::new();
    loop {
        let final_blk = r.bits(1)? == 1;
        let kind = r.bits(2)?;
        match kind {
            0 => {
                r.align();
                let off = r.bit / 8;
                if off + 4 > deflate.len() {
                    return Err("PNG stored block truncated".to_owned());
                }
                let len = u16::from_le_bytes([deflate[off], deflate[off + 1]]);
                let nlen = u16::from_le_bytes([deflate[off + 2], deflate[off + 3]]);
                if len != !nlen {
                    return Err("PNG stored block length check failed".to_owned());
                }
                let s = off + 4;
                let e = s + usize::from(len);
                if e > deflate.len() || out.len().saturating_add(usize::from(len)) > max_bytes {
                    return Err("PNG stored block out of bounds".to_owned());
                }
                out.extend_from_slice(&deflate[s..e]);
                r.bit = e * 8;
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 {
                    let mut ll = [0u8; 288];
                    for (i, l) in ll.iter_mut().enumerate() {
                        *l = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    (png_huff_build(&ll)?, png_huff_build(&[5u8; 30])?)
                } else {
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let hlit = 257 + r.bits(5)? as usize;
                    let hdist = 1 + r.bits(5)? as usize;
                    let hclen = 4 + r.bits(4)? as usize;
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[ORDER[i]] = r.bits(3)? as u8;
                    }
                    let cl_h = png_huff_build(&cl)?;
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut pos = 0usize;
                    while pos < lens.len() {
                        let sym = png_huff_decode(&mut r, &cl_h)?;
                        match sym {
                            0..=15 => {
                                lens[pos] = sym as u8;
                                pos += 1;
                            }
                            16 => {
                                if pos == 0 {
                                    return Err("PNG dynamic Huffman repeat before symbol".to_owned());
                                }
                                let prev = lens[pos - 1];
                                let rep = 3 + r.bits(2)? as usize;
                                for _ in 0..rep {
                                    if pos >= lens.len() {
                                        return Err("PNG dynamic Huffman table overflow".to_owned());
                                    }
                                    lens[pos] = prev;
                                    pos += 1;
                                }
                            }
                            17 => {
                                let rep = 3 + r.bits(3)? as usize;
                                for _ in 0..rep {
                                    if pos >= lens.len() {
                                        return Err("PNG dynamic Huffman table overflow".to_owned());
                                    }
                                    lens[pos] = 0;
                                    pos += 1;
                                }
                            }
                            18 => {
                                let rep = 11 + r.bits(7)? as usize;
                                for _ in 0..rep {
                                    if pos >= lens.len() {
                                        return Err("PNG dynamic Huffman table overflow".to_owned());
                                    }
                                    lens[pos] = 0;
                                    pos += 1;
                                }
                            }
                            _ => return Err("PNG unknown Huffman code-length symbol".to_owned()),
                        }
                    }
                    (png_huff_build(&lens[..hlit])?, png_huff_build(&lens[hlit..])?)
                };
                loop {
                    let sym = png_huff_decode(&mut r, &lit)?;
                    match sym {
                        0..=255 => {
                            if out.len() >= max_bytes {
                                return Err("PNG exceeds image decode budget".to_owned());
                            }
                            out.push(sym as u8);
                        }
                        256 => break,
                        ls => {
                            let idx = usize::from(ls).checked_sub(257).ok_or_else(|| {
                                "PNG invalid deflate length symbol".to_owned()
                            })?;
                            if idx >= PNG_LEN_EXTRA.len() {
                                return Err("PNG invalid deflate length code".to_owned());
                            }
                            let len = usize::from(PNG_LEN_BASE[idx])
                                + r.bits(usize::from(PNG_LEN_EXTRA[idx]))? as usize;
                            let dsym = usize::from(png_huff_decode(&mut r, &dist)?);
                            if dsym >= PNG_DIST_EXTRA.len() {
                                return Err("PNG invalid deflate distance code".to_owned());
                            }
                            let d = usize::from(PNG_DIST_BASE[dsym])
                                + r.bits(usize::from(PNG_DIST_EXTRA[dsym]))? as usize;
                            if d == 0 || d > out.len() || out.len().saturating_add(len) > max_bytes
                            {
                                return Err("PNG deflate back-reference out of range".to_owned());
                            }
                            let start = out.len() - d;
                            for k in 0..len {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err("PNG invalid deflate block type".to_owned()),
        }
        if final_blk {
            break;
        }
    }
    r.align();
    let tr = r.bit / 8;
    if tr + 4 > deflate.len() {
        return Err("PNG zlib checksum truncated".to_owned());
    }
    let expected = u32::from_be_bytes([deflate[tr], deflate[tr + 1], deflate[tr + 2], deflate[tr + 3]]);
    if png_adler32(&out) != expected {
        return Err("PNG zlib checksum mismatch".to_owned());
    }
    Ok(out)
}

fn png_defilter(kind: u8, cur: &mut [u8], prev: &[u8], bpp: usize) -> R<()> {
    let n = cur.len();
    match kind {
        0 => {}
        1 => {
            for x in bpp..n {
                cur[x] = cur[x].wrapping_add(cur[x - bpp]);
            }
        }
        2 => {
            for x in 0..n {
                cur[x] = cur[x].wrapping_add(prev[x]);
            }
        }
        3 => {
            for x in 0..n {
                let l = if x >= bpp { u32::from(cur[x - bpp]) } else { 0 };
                let u = u32::from(prev[x]);
                cur[x] = cur[x].wrapping_add(((l + u) / 2) as u8);
            }
        }
        4 => {
            for x in 0..n {
                let l = if x >= bpp { i32::from(cur[x - bpp]) } else { 0 };
                let u = i32::from(prev[x]);
                let ul = if x >= bpp { i32::from(prev[x - bpp]) } else { 0 };
                let p = l + u - ul;
                let (pa, pb, pc) = ((p - l).abs(), (p - u).abs(), (p - ul).abs());
                let pr = if pa <= pb && pa <= pc { l } else if pb <= pc { u } else { ul };
                cur[x] = cur[x].wrapping_add(pr as u8);
            }
        }
        _ => return Err(format!("PNG unsupported filter type {kind}")),
    }
    Ok(())
}

fn png_sample(
    row: &[u8],
    x: u32,
    color: u8,
    channels: u8,
    depth: u8,
    palette: &[u8],
    trns: Option<&[u8]>,
) -> R<[u8; 4]> {
    let (d, c) = (usize::from(depth), usize::from(channels));
    let read_bits = |bit: usize, bits: usize| -> R<u32> {
        let mut v = 0u32;
        for b in 0..bits {
            let pos = bit + b;
            let src = *row.get(pos / 8).ok_or_else(|| "PNG sample truncated".to_owned())?;
            v = (v << 1) | u32::from((src >> (7 - (pos % 8))) & 1);
        }
        Ok(v)
    };
    let scale = |v: u32| -> u8 {
        match depth {
            16 => (v >> 8) as u8,
            8 => v as u8,
            4 => (v * 17) as u8,
            2 => (v * 85) as u8,
            _ => (v * 255) as u8,
        }
    };
    let base = x as usize * c * d;
    match color {
        0 => {
            let v = read_bits(base, d)?;
            let g = scale(v);
            let a = trns
                .filter(|t| t.len() == 2 && u32::from(u16::from_be_bytes([t[0], t[1]])) == v)
                .map_or(255, |_| 0);
            Ok([g, g, g, a])
        }
        2 => {
            let (r, g, b) = (read_bits(base, d)?, read_bits(base + d, d)?, read_bits(base + 2 * d, d)?);
            let a = trns
                .filter(|t| {
                    t.len() == 6
                        && u32::from(u16::from_be_bytes([t[0], t[1]])) == r
                        && u32::from(u16::from_be_bytes([t[2], t[3]])) == g
                        && u32::from(u16::from_be_bytes([t[4], t[5]])) == b
                })
                .map_or(255, |_| 0);
            Ok([scale(r), scale(g), scale(b), a])
        }
        3 => {
            let idx = read_bits(base, d)? as usize;
            let s = idx * 3;
            if s + 2 >= palette.len() {
                return Err("PNG palette index out of range".to_owned());
            }
            let a = trns.and_then(|t| t.get(idx).copied()).unwrap_or(255);
            Ok([palette[s], palette[s + 1], palette[s + 2], a])
        }
        4 => {
            let g = scale(read_bits(base, d)?);
            let a = scale(read_bits(base + d, d)?);
            Ok([g, g, g, a])
        }
        6 => Ok([
            scale(read_bits(base, d)?),
            scale(read_bits(base + d, d)?),
            scale(read_bits(base + 2 * d, d)?),
            scale(read_bits(base + 3 * d, d)?),
        ]),
        _ => Err("PNG unsupported colour type".to_owned()),
    }
}

/// Decode a PNG byte stream into `(width, height, rgba_bytes)` in pure Rust.
pub fn decode_png_rgba(data: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if data.len() < 8 || data[..8] != PNG_SIG {
        return Err("image is not a valid PNG".to_owned());
    }
    let mut off = 8usize;
    let (mut w, mut h) = (0u32, 0u32);
    let (mut depth, mut color, mut comp, mut filt, mut interlace) = (0u8, 0u8, 0u8, 0u8, 0u8);
    let mut palette = Vec::new();
    let mut trns = None;
    let mut compressed = Vec::new();
    let mut ended = false;
    let max_bytes: usize = 256 * 1024 * 1024;
    for _ in 0..8_192 {
        if off + 12 > data.len() {
            return Err("PNG chunk header truncated".to_owned());
        }
        let len = u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as usize;
        let kind = [data[off + 4], data[off + 5], data[off + 6], data[off + 7]];
        if off + 12 + len > data.len() {
            return Err("PNG chunk payload truncated".to_owned());
        }
        let payload = &data[off + 8..off + 8 + len];
        let crc = u32::from_be_bytes([
            data[off + 8 + len],
            data[off + 9 + len],
            data[off + 10 + len],
            data[off + 11 + len],
        ]);
        if png_crc32(&kind, payload) != crc {
            return Err("PNG chunk CRC mismatch".to_owned());
        }
        match &kind {
            b"IHDR" => {
                if len != 13 {
                    return Err("PNG IHDR invalid length".to_owned());
                }
                w = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                h = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                depth = payload[8];
                color = payload[9];
                comp = payload[10];
                filt = payload[11];
                interlace = payload[12];
            }
            b"PLTE" => {
                if len % 3 != 0 || len > 768 {
                    return Err("PNG PLTE malformed".to_owned());
                }
                palette = payload.to_vec();
            }
            b"tRNS" => trns = Some(payload.to_vec()),
            b"IDAT" => {
                if compressed.len().saturating_add(len) > max_bytes {
                    return Err("PNG compressed stream exceeds budget".to_owned());
                }
                compressed.extend_from_slice(payload);
            }
            b"IEND" => {
                ended = true;
                break;
            }
            _ => {}
        }
        off += 12 + len;
    }
    if !ended || w == 0 || h == 0 || comp != 0 || filt != 0 || interlace > 1 {
        return Err("PNG header or structure unsupported".to_owned());
    }
    let channels: u8 = match color {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err("PNG colour type unsupported".to_owned()),
    };
    if color == 3 && palette.is_empty() {
        return Err("PNG indexed image missing palette".to_owned());
    }
    let out_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(|| "PNG image dimensions exceed decode budget".to_owned())?;
    let raw = png_inflate(&compressed, max_bytes)?;
    let bpp = (usize::from(channels) * usize::from(depth)).div_ceil(8).max(1);
    let mut rgba = vec![0u8; out_len];
    let mut input = 0usize;
    if interlace == 0 {
        let stride = (w as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
        let need = (stride + 1).checked_mul(h as usize).ok_or_else(|| "PNG overflow".to_owned())?;
        if raw.len() < need {
            return Err("PNG scanline data truncated".to_owned());
        }
        let mut prev = vec![0u8; stride];
        let mut cur = vec![0u8; stride];
        for y in 0..h {
            let fk = raw[input];
            input += 1;
            cur.copy_from_slice(&raw[input..input + stride]);
            input += stride;
            png_defilter(fk, &mut cur, &prev, bpp)?;
            for x in 0..w {
                let px = png_sample(&cur, x, color, channels, depth, &palette, trns.as_deref())?;
                let dst = ((y as usize) * (w as usize) + (x as usize)) * 4;
                rgba[dst..dst + 4].copy_from_slice(&px);
            }
            prev.copy_from_slice(&cur);
        }
    } else {
        const ADAM7: [(u32, u32, u32, u32); 7] = [
            (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
            (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
        ];
        for (x0, y0, dx, dy) in ADAM7 {
            if x0 >= w || y0 >= h {
                continue;
            }
            let pw = (w - x0).div_ceil(dx);
            let ph = (h - y0).div_ceil(dy);
            let stride = (pw as usize * usize::from(channels) * usize::from(depth)).div_ceil(8);
            let need = (stride + 1).checked_mul(ph as usize).ok_or_else(|| "PNG overflow".to_owned())?;
            if input.saturating_add(need) > raw.len() {
                return Err("PNG interlaced scanlines truncated".to_owned());
            }
            let mut prev = vec![0u8; stride];
            let mut cur = vec![0u8; stride];
            for py in 0..ph {
                let fk = raw[input];
                input += 1;
                cur.copy_from_slice(&raw[input..input + stride]);
                input += stride;
                png_defilter(fk, &mut cur, &prev, bpp)?;
                let y = y0 + py * dy;
                for px_i in 0..pw {
                    let px = png_sample(&cur, px_i, color, channels, depth, &palette, trns.as_deref())?;
                    let x = x0 + px_i * dx;
                    let dst = ((y as usize) * (w as usize) + (x as usize)) * 4;
                    rgba[dst..dst + 4].copy_from_slice(&px);
                }
                prev.copy_from_slice(&cur);
            }
        }
    }
    Ok((w, h, rgba))
}
