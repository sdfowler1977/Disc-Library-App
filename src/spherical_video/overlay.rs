//! The graphics a spherical picture carries: titles drawn in the house
//! typeface and pictures placed at a point of the sphere.

use crate::motion_graphics::{
    render_template, Color, FontBook, Layer, Rect, RenderOptions, Template, TextAlignment,
    TextBaseline, TextLayer, TextLayout,
};

use super::image_io::{self, RgbaImage};
use super::projection::{direction, View};

/// A graphic placed at a point of the sphere: a title or a picture.
pub struct Overlay {
    /// The raster the graphic carries.
    pub image: RgbaImage,
    /// Where the graphic sits, about the vertical.
    pub yaw: f64,
    /// Where the graphic sits, above the horizon.
    pub pitch: f64,
    /// How wide the graphic stands, as a share of a right angle.
    pub scale: f64,
    /// How opaque the graphic is.
    pub opacity: f64,
}

/// The raster a title alone is drawn at: four times as wide as it is tall,
/// and wide enough to keep the letters sharp at the scale a graphic reaches.
const TITLE_WIDTH: u32 = 1024;
const TITLE_HEIGHT: u32 = 256;
pub(super) const TITLE_PIXELS: usize = (TITLE_WIDTH * TITLE_HEIGHT) as usize;

/// The colour a name names: white when nothing is named.
fn parse_color(color: &str) -> Result<[u8; 3], String> {
    let trimmed = color.trim().trim_start_matches('#');
    if trimmed.is_empty() {
        return Ok([255, 255, 255]);
    }
    if trimmed.len() != 6 && trimmed.len() != 8 {
        return Err(format!("The title colour {color} is not a colour"));
    }
    let bytes = trimmed
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let hex = std::str::from_utf8(pair)
                .map_err(|_| format!("The title colour {color} is not a colour"))?;
            u8::from_str_radix(hex, 16)
                .map_err(|_| format!("The title colour {color} is not a colour"))
        })
        .collect::<Result<Vec<u8>, String>>()?;
    Ok([bytes[0], bytes[1], bytes[2]])
}

/// The title drawn in the house typeface, as a raster the compositing lays
/// like any other graphic.
pub fn render_title(
    text: &str,
    color: &str,
    opacity: f64,
    width: u32,
    height: u32,
) -> Result<RgbaImage, String> {
    let width = width.max(16);
    let height = height.max(16);
    let [red, green, blue] = parse_color(color)?;
    let size = height as f64 * 0.6;
    let scale = size / 7.0;
    let template = Template {
        name: "spherical title".to_string(),
        width,
        height,
        parameters: Default::default(),
        layers: vec![Layer::Text(TextLayer {
            text: text.to_string(),
            font: "default".to_string(),
            area: Rect::new(0.0, 0.0, width as f64, height as f64),
            layout: TextLayout::new(
                TextAlignment::Center,
                TextBaseline::Middle,
                scale,
                scale,
                size * 1.25,
            ),
            color: Color::bytes(red, green, blue, 255),
            opacity: opacity.clamp(0.0, 1.0),
        })],
    };
    let options = RenderOptions::new(0.25, 0.25).map_err(|error| error.to_string())?;
    let surface = render_template(&template, &FontBook::new(), &options, &Default::default())
        .map_err(|error| error.to_string())?;
    let mut pixels = Vec::with_capacity(surface.pixels().len());
    for pixel in surface.pixels() {
        let alpha = u32::from(pixel.a);
        let straight = |channel: u16| -> u8 {
            if alpha == 0 {
                0
            } else {
                ((u32::from(channel) * 255 + alpha / 2) / alpha) as u8
            }
        };
        pixels.push([
            straight(pixel.r),
            straight(pixel.g),
            straight(pixel.b),
            ((alpha * 255 + 32_767) / 65_535) as u8,
        ]);
    }
    Ok(RgbaImage {
        width: surface.width() as usize,
        height: surface.height() as usize,
        pixels,
    })
}

/// The vector product of two directions.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The product of two directions taken along.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The graphic the parts make: a title, a picture, a title over a picture,
/// or nothing at all.
pub fn build(
    text: &str,
    color: &str,
    yaw: f64,
    pitch: f64,
    scale: f64,
    opacity: f64,
    image: Option<&[u8]>,
) -> Result<Option<Overlay>, String> {
    let text = text.trim();
    let picture = match image {
        Some(bytes) if !bytes.is_empty() => Some(image_io::decode(bytes)?),
        Some(_) => return Err("The graphic picture carries no pixels".into()),
        None => None,
    };
    if text.is_empty() && picture.is_none() {
        return Ok(None);
    }
    let raster = match picture {
        Some(base) if !text.is_empty() => {
            let title = render_title(text, color, 1.0, base.width as u32, base.height as u32)?;
            let mut pixels = base.pixels.clone();
            for (index, pixel) in pixels.iter_mut().zip(title.pixels.iter()) {
                let alpha = f64::from(pixel[3]) / 255.0;
                for channel in 0..3 {
                    index[channel] = (f64::from(pixel[channel]) * alpha
                        + f64::from(index[channel]) * (1.0 - alpha))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                index[3] = (f64::from(pixel[3]) + f64::from(index[3]) * (1.0 - alpha))
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            RgbaImage {
                width: base.width,
                height: base.height,
                pixels,
            }
        }
        Some(base) => base,
        None => render_title(text, color, 1.0, TITLE_WIDTH, TITLE_HEIGHT)?,
    };
    Ok(Some(Overlay {
        image: raster,
        yaw,
        pitch,
        scale,
        opacity: opacity.clamp(0.0, 1.0),
    }))
}

/// The colour of the overlay at a point of it, mixed across the pixels.
fn sample(image: &RgbaImage, u: f64, v: f64) -> [u8; 4] {
    let span_x = (image.width.saturating_sub(1)) as f64;
    let span_y = (image.height.saturating_sub(1)) as f64;
    let sx = u.clamp(0.0, 1.0) * span_x;
    let sy = v.clamp(0.0, 1.0) * span_y;
    let x0 = (sx.floor() as usize).min(image.width.saturating_sub(1));
    let y0 = (sy.floor() as usize).min(image.height.saturating_sub(1));
    let x1 = (x0 + 1).min(image.width.saturating_sub(1));
    let y1 = (y0 + 1).min(image.height.saturating_sub(1));
    let fx = sx - x0 as f64;
    let fy = sy - y0 as f64;
    let pixel = |x: usize, y: usize| -> [f64; 4] {
        let entry = image.at(x as i64, y as i64).unwrap_or([0, 0, 0, 0]);
        [
            f64::from(entry[0]),
            f64::from(entry[1]),
            f64::from(entry[2]),
            f64::from(entry[3]),
        ]
    };
    let top = pixel(x0, y0);
    let top_right = pixel(x1, y0);
    let bottom = pixel(x0, y1);
    let bottom_right = pixel(x1, y1);
    let mut out = [0.0f64; 4];
    for channel in 0..4 {
        let upper = top[channel] + (top_right[channel] - top[channel]) * fx;
        let lower = bottom[channel] + (bottom_right[channel] - bottom[channel]) * fx;
        out[channel] = (upper + (lower - upper) * fy).round().clamp(0.0, 255.0);
    }
    [out[0] as u8, out[1] as u8, out[2] as u8, out[3] as u8]
}

impl Overlay {
    pub fn blend(&self, ray: [f64; 3], pixel: &mut [u8]) {
        let (forward, right, up) = View {
            yaw: self.yaw,
            pitch: self.pitch,
            roll: 0.0,
            fov: 90.0,
        }
        .basis();
        let depth = dot(ray, forward);
        if depth <= 0.0 {
            return;
        }
        let span = self.scale * (22.5f64).to_radians().tan() * 2.0 * depth;
        let u = 0.5 + dot(ray, right) / span;
        let v = 0.5 - dot(ray, up) / span * self.image.width as f64 / self.image.height as f64;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return;
        }
        let rgba = sample(&self.image, u, v);
        let alpha = f64::from(rgba[3]) / 255.0 * self.opacity;
        for i in 0..3 {
            pixel[i] =
                (f64::from(pixel[i]) * (1.0 - alpha) + f64::from(rgba[i]) * alpha).round() as u8;
        }
    }
}

/// The frame with the graphic laid at its point of the sphere. The graphic
/// stands on the tangent plane at its anchor, so it keeps its shape when the
/// view turns, and the per-pixel test keeps it off the pixels behind it.
pub fn composite(
    frame: &mut [u8],
    frame_width: usize,
    frame_height: usize,
    view: View,
    overlay: &Overlay,
) {
    let scale = overlay.scale;
    let opacity = overlay.opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 || overlay.image.width == 0 || overlay.image.height == 0 {
        return;
    }
    let (forward, right, up) = view.basis();
    let anchor = direction(overlay.yaw, overlay.pitch);
    let anchor_right_raw = cross([0.0, 1.0, 0.0], anchor);
    let norm = (anchor_right_raw[0] * anchor_right_raw[0]
        + anchor_right_raw[1] * anchor_right_raw[1]
        + anchor_right_raw[2] * anchor_right_raw[2])
        .sqrt();
    let anchor_right = if norm < 1e-9 {
        let (sin_yaw, cos_yaw) = overlay.yaw.to_radians().sin_cos();
        [cos_yaw, 0.0, -sin_yaw]
    } else {
        [
            anchor_right_raw[0] / norm,
            anchor_right_raw[1] / norm,
            anchor_right_raw[2] / norm,
        ]
    };
    let anchor_up = cross(anchor, anchor_right);
    let tangent = scale * (22.5f64).to_radians().tan();
    if !tangent.is_finite() || tangent <= 0.0 {
        return;
    }
    let tangent_height = tangent * (overlay.image.height as f64 / overlay.image.width as f64);
    // The corners of the graphic stand on the tangent plane; project them to
    // find the box of the picture the graphic can reach.
    let tan_fov = (view.fov / 2.0).to_radians().tan();
    let aspect = frame_height as f64 / frame_width as f64;
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    let mut reaches_past = false;
    for across in [-tangent, tangent] {
        for heightward in [-tangent_height, tangent_height] {
            let corner = [
                anchor[0] + anchor_right[0] * across + anchor_up[0] * heightward,
                anchor[1] + anchor_right[1] * across + anchor_up[1] * heightward,
                anchor[2] + anchor_right[2] * across + anchor_up[2] * heightward,
            ];
            let depth = dot(corner, forward);
            if depth <= 1e-9 {
                reaches_past = true;
                continue;
            }
            let x = dot(corner, right) / depth;
            let y = dot(corner, up) / depth;
            let px = ((x / tan_fov + 1.0) / 2.0) * frame_width as f64;
            let py = ((1.0 - y / (tan_fov * aspect)) / 2.0) * frame_height as f64;
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
        }
    }
    if reaches_past {
        min_x = 0.0;
        max_x = frame_width as f64;
        min_y = 0.0;
        max_y = frame_height as f64;
    }
    let x_start = min_x.floor().max(0.0) as usize;
    let y_start = min_y.floor().max(0.0) as usize;
    let x_end = (max_x.ceil().min(frame_width as f64 - 1.0)) as usize;
    let y_end = (max_y.ceil().min(frame_height as f64 - 1.0)) as usize;
    if x_end < x_start || y_end < y_start {
        return;
    }
    for py in y_start..=y_end {
        for px in x_start..=x_end {
            let ray = view.ray(px, py, frame_width, frame_height);
            let depth = dot(ray, anchor);
            if depth <= 1e-9 {
                continue;
            }
            let across = dot(ray, anchor_right) / depth;
            let heightward = dot(ray, anchor_up) / depth;
            let u = (across + tangent) / (2.0 * tangent);
            let v = (tangent_height - heightward) / (2.0 * tangent_height);
            if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                continue;
            }
            let source = sample(&overlay.image, u, v);
            let alpha = f64::from(source[3]) / 255.0 * opacity;
            let start = (py * frame_width + px) * 3;
            for channel in 0..3 {
                let under = f64::from(frame[start + channel]);
                frame[start + channel] = (f64::from(source[channel]) * alpha
                    + under * (1.0 - alpha))
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}
