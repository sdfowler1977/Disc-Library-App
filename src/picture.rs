//! File-backed picture operations exposed by the command bridge.
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path};

type R<T> = Result<T, String>;
fn field<'a>(x: &'a Value, key: &str) -> R<&'a str> {
    x.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Missing {key}"))
}
fn integer(x: &Value, key: &str, default: u32) -> R<u32> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}
fn frame_index(x: &Value, key: &str, default: usize) -> R<usize> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}
fn title_template(x: &Value, width: u32, height: u32) -> R<crate::motion_graphics::Template> {
    use crate::motion_graphics::{
        Color, Layer, Rect, Template, TextAlignment, TextBaseline, TextLayer, TextLayout,
    };
    if x.get("title").is_none() {
        return Template::from_json(&x["template"]);
    }
    let title = field(x, "title")?;
    let size = number(x, "font_size", 48.0)?;
    if size <= 0.0 {
        return Err("Invalid font_size".into());
    }
    let color = x
        .get("title_color")
        .and_then(Value::as_str)
        .unwrap_or("#ffffff")
        .trim_start_matches('#');
    if color.len() != 6 && color.len() != 8 {
        return Err("Invalid title_color".into());
    }
    let bytes: Vec<u8> = color
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let hex = std::str::from_utf8(pair).map_err(|_| "Invalid title_color".to_string())?;
            u8::from_str_radix(hex, 16).map_err(|_| "Invalid title_color".to_string())
        })
        .collect::<R<_>>()?;
    let title_x = number(x, "title_x", 32.0)?;
    let title_y = number(x, "title_y", 32.0)?;
    let scale = size / 7.0;
    Ok(Template {
        name: "title".into(),
        width,
        height,
        parameters: Default::default(),
        layers: vec![Layer::Text(TextLayer {
            text: title.into(),
            font: "default".into(),
            area: Rect::new(
                title_x,
                title_y,
                f64::from(width) - title_x,
                f64::from(height) - title_y,
            ),
            layout: TextLayout::new(
                TextAlignment::Left,
                TextBaseline::Top,
                scale,
                scale,
                size * 1.25,
            ),
            color: Color::bytes(
                bytes[0],
                bytes[1],
                bytes[2],
                bytes.get(3).copied().unwrap_or(255),
            ),
            opacity: 1.0,
        })],
    })
}
fn number(x: &Value, key: &str, default: f64) -> R<f64> {
    let n = x
        .get(key)
        .map_or(Some(default), Value::as_f64)
        .ok_or_else(|| format!("Invalid {key}"))?;
    if n.is_finite() {
        Ok(n)
    } else {
        Err(format!("Invalid {key}"))
    }
}
fn motion_easing(value: Option<&str>) -> R<crate::keyframe_motion::Easing> {
    use crate::keyframe_motion::{BezierCurve, Easing};
    match value.unwrap_or("linear") {
        "linear" => Ok(Easing::Linear),
        "hold" => Ok(Easing::Hold),
        "auto" => Ok(Easing::Auto),
        "ease_in" => Ok(Easing::Bezier(BezierCurve::ease_in())),
        "ease_out" => Ok(Easing::Bezier(BezierCurve::ease_out())),
        "ease_in_out" => Ok(Easing::Bezier(BezierCurve::ease_in_out())),
        _ => Err("Unknown keyframe easing".into()),
    }
}
fn motion_tracks(
    x: &Value,
    last: usize,
    width: usize,
    height: usize,
) -> R<crate::keyframe_motion::PropertyTracks> {
    use crate::keyframe_motion::{Keyframe, Property, PropertyTracks, Track, Value as MotionValue};
    let mut tracks = PropertyTracks::default();
    let properties = [
        ("position", Property::Position),
        ("scale", Property::Scale),
        ("rotation", Property::Rotation),
        ("opacity", Property::Opacity),
        ("crop", Property::Crop),
    ];
    if let Some(keys) = x.get("keyframes").and_then(Value::as_array) {
        if keys.is_empty() {
            return Err("Keyframes array is empty".into());
        }
        for (name, property) in properties {
            let mut track = Track::new(property);
            for key in keys {
                let Some(raw) = key.get(name).or_else(|| {
                    if name == "rotation" {
                        key.get("degrees")
                    } else {
                        None
                    }
                }) else {
                    continue;
                };
                let frame = key
                    .get("frame")
                    .and_then(Value::as_u64)
                    .ok_or("Invalid keyframe frame")?;
                let values: Vec<f64> = if let Some(array) = raw.as_array() {
                    array
                        .iter()
                        .map(|v| {
                            v.as_f64()
                                .filter(|n| n.is_finite())
                                .ok_or_else(|| format!("Invalid {name}"))
                        })
                        .collect::<R<_>>()?
                } else if name == "rotation" || name == "opacity" {
                    vec![raw
                        .as_f64()
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| format!("Invalid {name}"))?]
                } else {
                    return Err(format!("Invalid {name}"));
                };
                let values = if name == "rotation" && values.len() == 1 {
                    vec![0.0, 0.0, values[0]]
                } else if (name == "position" || name == "scale") && values.len() == 2 {
                    vec![
                        values[0],
                        values[1],
                        if name == "scale" { 1.0 } else { 0.0 },
                    ]
                } else {
                    values
                };
                track
                    .add_key(Keyframe::new(
                        frame as f64,
                        MotionValue::vector(&values),
                        motion_easing(key.get("easing").and_then(Value::as_str))?,
                    ))
                    .map_err(|e| e.to_string())?;
            }
            if !track.keys.is_empty() {
                match property {
                    Property::Position => tracks.position = Some(track),
                    Property::Scale => tracks.scale = Some(track),
                    Property::Rotation => tracks.rotation = Some(track),
                    Property::Opacity => tracks.opacity = Some(track),
                    Property::Crop => tracks.crop = Some(track),
                    _ => {}
                }
            }
        }
    }
    if tracks.rotation.is_none() && (x.get("degrees").is_some() || x.get("end_degrees").is_some()) {
        let start = number(x, "degrees", 0.0)?;
        let end = number(x, "end_degrees", start)?;
        let mut track = Track::new(Property::Rotation);
        track
            .add_key(Keyframe::new(
                0.0,
                MotionValue::vector(&[0.0, 0.0, start]),
                motion_easing(x.get("easing").and_then(Value::as_str))?,
            ))
            .map_err(|e| e.to_string())?;
        track
            .add_key(Keyframe::new(
                last as f64,
                MotionValue::vector(&[0.0, 0.0, end]),
                crate::keyframe_motion::Easing::Linear,
            ))
            .map_err(|e| e.to_string())?;
        tracks.rotation = Some(track);
    }
    let _ = (width, height);
    Ok(tracks)
}
fn animated_frame(
    frame: &mut Vec<u8>,
    width: usize,
    height: usize,
    transform: crate::keyframe_motion::Transform,
) -> R<()> {
    use crate::keyframe_motion::{Image16, Matrix4, Sampling, Warp};
    if transform.position[2] != 0.0
        || transform.rotation[0] != 0.0
        || transform.rotation[1] != 0.0
        || transform.scale[2] != 1.0
    {
        return Err("Video frame requires a planar transform".into());
    }
    if !(0.0..=1.0).contains(&transform.opacity)
        || transform.scale.iter().any(|v| !v.is_finite() || *v == 0.0)
    {
        return Err("Invalid animated transform".into());
    }
    let samples = frame
        .chunks_exact(3)
        .map(|p| {
            [
                u16::from(p[0]) * 257,
                u16::from(p[1]) * 257,
                u16::from(p[2]) * 257,
            ]
        })
        .collect();
    let mut image = Image16::from_samples(width, height, samples).map_err(|e| e.to_string())?;
    if let Some(crop) = transform.crop {
        if crop.is_empty() {
            return Err("Invalid animated crop".into());
        }
        for (i, p) in image.samples_mut().iter_mut().enumerate() {
            let x = (i % width) as f64;
            let y = (i / width) as f64;
            if x < crop.left || x >= crop.right || y < crop.top || y >= crop.bottom {
                *p = [0; 3];
            }
        }
    }
    let mut dest = Image16::new(width, height);
    let cx = width as f64 / 2.0;
    let cy = height as f64 / 2.0;
    let (s, c) = transform.rotation[2].to_radians().sin_cos();
    let sx = transform.scale[0];
    let sy = transform.scale[1];
    let tx = cx + transform.position[0];
    let ty = cy + transform.position[1];
    let matrix = Matrix4::from_rows([
        [c * sx, -s * sy, 0.0, tx - c * sx * cx + s * sy * cy],
        [s * sx, c * sy, 0.0, ty - s * sx * cx - c * sy * cy],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    Warp::new(matrix, Sampling::Bilinear)
        .sample_into(&image, &mut dest)
        .map_err(|e| e.to_string())?;
    *frame = dest
        .samples()
        .iter()
        .flat_map(|p| p.map(|v| ((f64::from(v) * transform.opacity).round() as u16 / 257) as u8))
        .collect();
    Ok(())
}
fn blend_animated_layer(
    frame: &mut [u8],
    surface: &crate::motion_graphics::Surface,
    width: usize,
    height: usize,
    transform: crate::keyframe_motion::Transform,
) -> R<()> {
    if transform.position[2] != 0.0
        || transform.rotation[0] != 0.0
        || transform.rotation[1] != 0.0
        || transform.scale[2] != 1.0
    {
        return Err("Motion layer requires a planar transform".into());
    }
    if !(0.0..=1.0).contains(&transform.opacity)
        || transform.scale[0] == 0.0
        || transform.scale[1] == 0.0
    {
        return Err("Invalid layer transform".into());
    }
    let (s, c) = transform.rotation[2].to_radians().sin_cos();
    let cx = width as f64 / 2.0;
    let cy = height as f64 / 2.0;
    let pixels = surface.pixels();
    for (i, dest) in frame.chunks_exact_mut(3).enumerate() {
        let dx = i % width;
        let dy = i / width;
        let px = dx as f64 - cx - transform.position[0];
        let py = dy as f64 - cy - transform.position[1];
        let sx = ((c * px + s * py) / transform.scale[0] + cx).round();
        let sy = ((-s * px + c * py) / transform.scale[1] + cy).round();
        if sx < 0.0 || sy < 0.0 || sx >= width as f64 || sy >= height as f64 {
            continue;
        }
        if let Some(crop) = transform.crop {
            if sx < crop.left || sx >= crop.right || sy < crop.top || sy >= crop.bottom {
                continue;
            }
        }
        let src = pixels[sy as usize * width + sx as usize];
        let alpha = (f64::from(src.a) * transform.opacity).round() as u32;
        for (j, channel) in dest.iter_mut().enumerate() {
            let sample = [src.r, src.g, src.b][j] as u32;
            let scaled = (f64::from(sample) * transform.opacity).round() as u32;
            let mixed = scaled + (u32::from(*channel) * 257 * (65535 - alpha) + 32767) / 65535;
            *channel = (mixed.min(65535) / 257) as u8;
        }
    }
    Ok(())
}
fn paths(x: &Value) -> R<(&Path, &Path)> {
    let a = Path::new(field(x, "source")?);
    let b = Path::new(field(x, "output")?);
    if a == b {
        return Err("Source and output must differ".into());
    }
    if let (Ok(real_a), Ok(real_b)) = (a.canonicalize(), b.canonicalize()) {
        if real_a == real_b {
            return Err("Source and output refer to the same file".into());
        }
    }
    Ok((a, b))
}
fn write_new(path: &Path, bytes: &[u8]) -> R<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.write_all(bytes).map_err(|e| e.to_string())
}
fn token(bytes: &[u8], at: &mut usize) -> R<String> {
    while *at < bytes.len() {
        if bytes[*at] == b'#' {
            while *at < bytes.len() && bytes[*at] != b'\n' {
                *at += 1
            }
        } else if bytes[*at].is_ascii_whitespace() {
            *at += 1
        } else {
            break;
        }
    }
    let start = *at;
    while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
        *at += 1
    }
    if start == *at {
        return Err("Truncated PPM header".into());
    }
    String::from_utf8(bytes[start..*at].to_vec()).map_err(|e| e.to_string())
}
fn read_ppm(path: &Path) -> R<(u32, u32, Vec<u8>)> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let mut at = 0;
    if token(&bytes, &mut at)? != "P6" {
        return Err("Only binary P6 PPM is supported".into());
    }
    let w = token(&bytes, &mut at)?
        .parse::<u32>()
        .map_err(|_| "Invalid width")?;
    let h = token(&bytes, &mut at)?
        .parse::<u32>()
        .map_err(|_| "Invalid height")?;
    if token(&bytes, &mut at)? != "255" {
        return Err("Only 8-bit PPM is supported".into());
    }
    if w == 0 || h == 0 {
        return Err("Empty picture".into());
    }
    let len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture too large")?;
    if bytes.get(at).is_none_or(|b| !b.is_ascii_whitespace()) {
        return Err("Invalid PPM data separator".into());
    }
    at += 1;
    if bytes.len() - at != len {
        return Err("PPM pixel count mismatch".into());
    }
    Ok((w, h, bytes[at..].to_vec()))
}
fn write_ppm(path: &Path, w: u32, h: u32, rgb: &[u8]) -> R<()> {
    let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
    b.extend_from_slice(rgb);
    write_new(path, &b)
}
fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    rgb.chunks_exact(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect()
}
fn rgba_to_rgb(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect()
}
fn ppm_result(output: &Path, w: u32, h: u32) -> Value {
    json!({"output":output,"width":w,"height":h,"format":"ppm","frames":1})
}
fn filter_color(x: &Value, key: &str, default: &str) -> R<crate::video_filters::Rgb16> {
    let value = x
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .trim_start_matches('#');
    if value.len() != 6 || !value.is_ascii() {
        return Err(format!("Invalid {key}"));
    }
    let bytes = (0..3)
        .map(|n| {
            u8::from_str_radix(&value[n * 2..n * 2 + 2], 16).map_err(|_| format!("Invalid {key}"))
        })
        .collect::<R<Vec<_>>>()?;
    Ok(crate::video_filters::Rgb16::from_rgb8([
        bytes[0], bytes[1], bytes[2],
    ]))
}
fn filter_effect(x: &Value) -> R<crate::video_filters::Effect> {
    use crate::video_filters::{
        ChromaKeySettings, ColorCorrectionSettings, ColorKeySettings, CropPadSettings, Effect,
        Frame16, ImageMaskSettings, LumaKeySettings, MaskMode, Pad, Rect, ScrollSettings,
        SharpenSettings,
    };
    let name = x.get("effect").and_then(Value::as_str).unwrap_or("sharpen");
    let f = |key, default| number(x, key, default).map(|n| n as f32);
    let effect = match name {
        "sharpen" => Effect::Sharpen(SharpenSettings::new(
            f("amount", 1.0)?,
            integer(x, "radius", 1)?,
            f("threshold", 0.0)?,
        )?),
        "chroma_key" => Effect::ChromaKey(ChromaKeySettings::new(
            filter_color(x, "key_color", "00ff00")?,
            f("similarity", 0.2)?,
            f("smoothness", 0.1)?,
            f("spill", 0.0)?,
        )?),
        "luma_key" => Effect::LumaKey(LumaKeySettings::new(f("low", 0.0)?, f("high", 1.0)?)?),
        "color_key" => Effect::ColorKey(ColorKeySettings::new(
            filter_color(x, "key_color", "00ff00")?,
            f("tolerance", 0.2)?,
            f("softness", 0.1)?,
        )?),
        "color_correction" => Effect::ColorCorrection(ColorCorrectionSettings::new(
            f("gamma", 1.0)?,
            f("contrast", 1.0)?,
            f("brightness", 0.0)?,
            f("saturation", 1.0)?,
            f("hue", 0.0)?,
            f("opacity", 1.0)?,
        )?),
        "crop_pad" => {
            let crop = if x.get("crop_width").is_some() || x.get("crop_height").is_some() {
                Some(Rect::new(
                    integer(x, "crop_x", 0)?,
                    integer(x, "crop_y", 0)?,
                    integer(x, "crop_width", 0)?,
                    integer(x, "crop_height", 0)?,
                ))
            } else {
                None
            };
            let pad = if ["pad_left", "pad_top", "pad_right", "pad_bottom"]
                .iter()
                .any(|k| x.get(k).is_some())
            {
                Some(Pad {
                    left: integer(x, "pad_left", 0)?,
                    top: integer(x, "pad_top", 0)?,
                    right: integer(x, "pad_right", 0)?,
                    bottom: integer(x, "pad_bottom", 0)?,
                })
            } else {
                None
            };
            Effect::CropPad(CropPadSettings::new(
                crop,
                pad,
                filter_color(x, "fill_color", "000000")?,
            )?)
        }
        "image_mask" => {
            let path = Path::new(field(x, "mask_source")?);
            let (w, h, rgb) = read_ppm(path)?;
            let mode = match x.get("mask_mode").and_then(Value::as_str).unwrap_or("mask") {
                "mask" => MaskMode::Mask,
                "blend" => MaskMode::Blend,
                _ => return Err("Invalid mask_mode".into()),
            };
            let mut settings = ImageMaskSettings::new(
                mode,
                Frame16::from_rgba8(w, h, &rgb_to_rgba(&rgb))?,
                f("opacity", 1.0)?,
            )?;
            settings.floor = f("floor", 0.0)?;
            settings.ceiling = f("ceiling", 1.0)?;
            settings.inverted = x.get("inverted").and_then(Value::as_bool).unwrap_or(false);
            settings.blend = crate::video_filters::BlendMode::parse(
                x.get("blend").and_then(Value::as_str).unwrap_or("normal"),
            )
            .ok_or("Invalid blend mode")?;
            settings.validate()?;
            Effect::ImageMask(settings)
        }
        "scroll" => {
            let offset_x = x
                .get("offset_x")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .try_into()
                .map_err(|_| "Invalid offset_x")?;
            let offset_y = x
                .get("offset_y")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .try_into()
                .map_err(|_| "Invalid offset_y")?;
            Effect::Scroll(ScrollSettings::new(
                offset_x,
                offset_y,
                x.get("wrap").and_then(Value::as_bool).unwrap_or(false),
                filter_color(x, "fill_color", "000000")?,
            )?)
        }
        _ => return Err(format!("Unknown filter effect: {name}")),
    };
    Ok(effect)
}
fn filter_chain(x: &Value) -> R<crate::video_filters::FilterChain> {
    let mut chain = crate::video_filters::FilterChain::new();
    if let Some(effects) = x.get("effects") {
        let list = effects.as_array().ok_or("effects must be an array")?;
        if list.is_empty() {
            return Err("effects must not be empty".into());
        }
        for effect in list {
            chain.push(filter_effect(effect)?);
        }
    } else {
        chain.push(filter_effect(x)?);
    }
    Ok(chain)
}
#[cfg(test)]
mod filter_tests {
    use super::*;
    #[test]
    fn selected_chain_changes_geometry_and_colour() {
        let settings = json!({"effects":[
            {"effect":"crop_pad","crop_x":1,"crop_y":0,"crop_width":2,"crop_height":2,"pad_left":1,"fill_color":"ff0000"},
            {"effect":"color_correction","brightness":0.1}
        ]});
        let mut image = crate::video_filters::Frame16::solid(
            4,
            2,
            crate::video_filters::Rgb16::from_rgb8([0, 0, 0]),
        )
        .expect("frame");
        filter_chain(&settings)
            .expect("chain")
            .apply(&mut image)
            .expect("apply");
        assert_eq!((image.width(), image.height()), (3, 2));
        assert!(image.pixel(0, 0).expect("pixel").r > image.pixel(1, 0).expect("pixel").r);
    }
}
pub fn operation(name: &str, x: &Value) -> R<Value> {
    if name == "interchange_atoms" {
        if x.get("action").and_then(Value::as_str) == Some("read") {
            return interchange_read(x);
        }
        return interchange_write(x);
    }
    let (source, output) = paths(x)?;
    let source_is_ppm = source.extension().is_none_or(|e| e == "ppm");
    if !source_is_ppm {
        return video_operation(name, source, output, x);
    }
    if output.extension().is_none_or(|e| e != "ppm") {
        return Err("Picture output must be a PPM file".into());
    }
    match name {
        "video_filters" => {
            let (w, h, rgb) = read_ppm(source)?;
            let mut f = crate::video_filters::Frame16::from_rgba8(w, h, &rgb_to_rgba(&rgb))?;
            filter_chain(x)?.apply(&mut f)?;
            write_ppm(output, f.width(), f.height(), &rgba_to_rgb(&f.to_rgba8()))?;
            Ok(ppm_result(output, f.width(), f.height()))
        }
        "keyframe_motion" => {
            use crate::keyframe_motion::{Image16, Matrix4, Sampling, Warp};
            let (w, h, rgb) = read_ppm(source)?;
            if x.get("keyframes")
                .and_then(Value::as_array)
                .is_some_and(|keys| {
                    keys.iter().any(|k| {
                        ["position", "scale", "opacity", "crop", "rotation"]
                            .iter()
                            .any(|name| k.get(*name).is_some())
                    })
                })
            {
                let tracks = motion_tracks(x, 0, w as usize, h as usize)?;
                let mut out = rgb;
                animated_frame(&mut out, w as usize, h as usize, tracks.transform_at(0.0))?;
                write_ppm(output, w, h, &out)?;
                return Ok(ppm_result(output, w, h));
            }
            let samples = rgb
                .chunks_exact(3)
                .map(|p| {
                    [
                        u16::from(p[0]) * 257,
                        u16::from(p[1]) * 257,
                        u16::from(p[2]) * 257,
                    ]
                })
                .collect();
            let image = Image16::from_samples(w as usize, h as usize, samples)
                .map_err(|e| e.to_string())?;
            let mut dest = Image16::new(w as usize, h as usize);
            let deg = number(x, "degrees", 0.0)?;
            let cx = w as f64 / 2.0;
            let cy = h as f64 / 2.0;
            let (s, c) = deg.to_radians().sin_cos();
            let matrix = Matrix4::from_rows([
                [c, -s, 0.0, cx - c * cx + s * cy],
                [s, c, 0.0, cy - s * cx - c * cy],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]);
            let coverage = Warp::new(matrix, Sampling::Bilinear)
                .sample_into(&image, &mut dest)
                .map_err(|e| e.to_string())?;
            let out: Vec<u8> = dest
                .samples()
                .iter()
                .flat_map(|p| p.map(|v| (v / 257) as u8))
                .collect();
            write_ppm(output, w, h, &out)?;
            Ok(
                json!({"output":output,"width":w,"height":h,"covered_pixels":coverage.iter().filter(|v|**v>0.0).count(),"format":"ppm","frames":1}),
            )
        }
        "motion_graphics" => {
            let (w, h, rgb) = read_ppm(source)?;
            let template = title_template(x, w, h)?;
            if template.layers.is_empty() {
                return Err("Template has no visible layers".into());
            }
            if template.width != w || template.height != h {
                return Err("Template and picture dimensions differ".into());
            }
            let overlay = crate::motion_graphics::render_template(
                &template,
                &crate::motion_graphics::FontBook::new(),
                &crate::motion_graphics::RenderOptions::new(0.25, 0.25)?,
                &Default::default(),
            )?;
            let mut out = rgb;
            for (p, src) in out.chunks_exact_mut(3).zip(overlay.pixels()) {
                let a = u32::from(src.a);
                for (channel, v) in p.iter_mut().enumerate() {
                    let s = [src.r, src.g, src.b][channel] as u32;
                    let background = u32::from(*v) * 257;
                    let mixed = s + (background * (65535 - a) + 32767) / 65535;
                    *v = (mixed.min(65535) / 257) as u8;
                }
            }
            write_ppm(output, w, h, &out)?;
            Ok(ppm_result(output, w, h))
        }
        _ => Err(format!("Unknown picture operation: {name}")),
    }
}
fn video_operation(name: &str, source: &Path, output: &Path, x: &Value) -> R<Value> {
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    let mut clip = if compressed_audio.is_some() {
        crate::footage::read_picture_only(source)?
    } else { crate::footage::read(source)? };
    if clip.width == 0 || clip.height == 0 || clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let mut width = u32::try_from(clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let mut height =
        u32::try_from(clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = clip.frames.len();
    match name {
        "video_filters" => {
            let chain = filter_chain(x)?;
            let source_width = width;
            let source_height = height;
            for frame in &mut clip.frames {
                let mut image = crate::video_filters::Frame16::from_rgba8(
                    source_width,
                    source_height,
                    &rgb_to_rgba(frame),
                )?;
                chain.apply(&mut image)?;
                width = image.width();
                height = image.height();
                *frame = rgba_to_rgb(&image.to_rgba8());
            }
            clip.width = width as usize;
            clip.height = height as usize;
        }
        "keyframe_motion" => {
            if x.get("keyframes")
                .and_then(Value::as_array)
                .is_some_and(|keys| {
                    keys.iter().any(|k| {
                        ["position", "scale", "opacity", "crop", "rotation"]
                            .iter()
                            .any(|name| k.get(*name).is_some())
                    })
                })
            {
                let tracks = motion_tracks(x, count.saturating_sub(1), clip.width, clip.height)?;
                for (index, frame) in clip.frames.iter_mut().enumerate() {
                    animated_frame(
                        frame,
                        clip.width,
                        clip.height,
                        tracks.transform_at(index as f64),
                    )?;
                }
            } else {
                use crate::keyframe_motion::{
                    BezierCurve, Easing, Image16, Keyframe, Matrix4, Property, Sampling, Track,
                    Value as MotionValue, Warp,
                };
                let start = number(x, "degrees", 0.0)?;
                let end = number(x, "end_degrees", start)?;
                let easing = x.get("easing").and_then(Value::as_str).unwrap_or("linear");
                if !matches!(easing, "linear" | "ease_in" | "ease_out" | "ease_in_out") {
                    return Err("Unknown easing".into());
                }
                let mut rotation = Track::new(Property::Rotation);
                if let Some(keys) = x.get("keyframes").and_then(Value::as_array) {
                    if keys.is_empty() {
                        return Err("Keyframes array is empty".into());
                    }
                    for key in keys {
                        let frame = key
                            .get("frame")
                            .and_then(Value::as_u64)
                            .ok_or("Invalid keyframe frame")?;
                        let degrees = key
                            .get("degrees")
                            .and_then(Value::as_f64)
                            .filter(|v| v.is_finite())
                            .ok_or("Invalid keyframe degrees")?;
                        let easing = match key
                            .get("easing")
                            .and_then(Value::as_str)
                            .unwrap_or("linear")
                        {
                            "linear" => Easing::Linear,
                            "hold" => Easing::Hold,
                            "ease_in" => Easing::Bezier(BezierCurve::ease_in()),
                            "ease_out" => Easing::Bezier(BezierCurve::ease_out()),
                            "ease_in_out" => Easing::Bezier(BezierCurve::ease_in_out()),
                            "auto" => Easing::Auto,
                            _ => return Err("Unknown keyframe easing".into()),
                        };
                        rotation
                            .add_key(Keyframe::new(
                                frame as f64,
                                MotionValue::vector(&[0.0, 0.0, degrees]),
                                easing,
                            ))
                            .map_err(|e| e.to_string())?;
                    }
                } else {
                    let curve = match easing {
                        "ease_in" => Easing::Bezier(BezierCurve::ease_in()),
                        "ease_out" => Easing::Bezier(BezierCurve::ease_out()),
                        "ease_in_out" => Easing::Bezier(BezierCurve::ease_in_out()),
                        _ => Easing::Linear,
                    };
                    rotation
                        .add_key(Keyframe::new(
                            0.0,
                            MotionValue::vector(&[0.0, 0.0, start]),
                            curve,
                        ))
                        .map_err(|e| e.to_string())?;
                    rotation
                        .add_key(Keyframe::new(
                            count.saturating_sub(1) as f64,
                            MotionValue::vector(&[0.0, 0.0, end]),
                            Easing::Linear,
                        ))
                        .map_err(|e| e.to_string())?;
                }
                for (index, frame) in clip.frames.iter_mut().enumerate() {
                    let deg = rotation
                        .value_at(index as f64)
                        .and_then(|v| v.component(2))
                        .ok_or("Rotation track has no angle")?;
                    let samples = frame
                        .chunks_exact(3)
                        .map(|p| {
                            [
                                u16::from(p[0]) * 257,
                                u16::from(p[1]) * 257,
                                u16::from(p[2]) * 257,
                            ]
                        })
                        .collect();
                    let image = Image16::from_samples(clip.width, clip.height, samples)
                        .map_err(|e| e.to_string())?;
                    let mut dest = Image16::new(clip.width, clip.height);
                    let cx = clip.width as f64 / 2.0;
                    let cy = clip.height as f64 / 2.0;
                    let (s, c) = deg.to_radians().sin_cos();
                    let matrix = Matrix4::from_rows([
                        [c, -s, 0.0, cx - c * cx + s * cy],
                        [s, c, 0.0, cy - s * cx - c * cy],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]);
                    Warp::new(matrix, Sampling::Bilinear)
                        .sample_into(&image, &mut dest)
                        .map_err(|e| e.to_string())?;
                    *frame = dest
                        .samples()
                        .iter()
                        .flat_map(|p| p.map(|v| (v / 257) as u8))
                        .collect();
                }
            }
        }
        "motion_graphics" => {
            if let Some(layers) = x.get("layers").and_then(Value::as_array) {
                if layers.is_empty() {
                    return Err("No motion layers".into());
                }
                for layer in layers {
                    let start = frame_index(layer, "start_frame", 0)?;
                    let end = frame_index(layer, "end_frame", count)?;
                    if start >= end || end > count {
                        return Err("Invalid layer timeline range".into());
                    }
                    let template = title_template(layer, width, height)?;
                    if template.width != width
                        || template.height != height
                        || template.layers.is_empty()
                    {
                        return Err("Invalid motion layer template".into());
                    }
                    let surface = crate::motion_graphics::render_template(
                        &template,
                        &crate::motion_graphics::FontBook::new(),
                        &crate::motion_graphics::RenderOptions::new(0.25, 0.25)?,
                        &Default::default(),
                    )?;
                    let tracks =
                        motion_tracks(layer, end - start - 1, width as usize, height as usize)?;
                    for (relative, frame) in clip.frames[start..end].iter_mut().enumerate() {
                        blend_animated_layer(
                            frame,
                            &surface,
                            width as usize,
                            height as usize,
                            tracks.transform_at(relative as f64),
                        )?;
                    }
                }
            } else {
                let template = title_template(x, width, height)?;
                if template.layers.is_empty() {
                    return Err("Template has no visible layers".into());
                }
                if template.width != width || template.height != height {
                    return Err("Template and video dimensions differ".into());
                }
                let start = frame_index(x, "start_frame", 0)?;
                let end = frame_index(x, "end_frame", count)?;
                if start >= end || end > count {
                    return Err("Invalid title timeline range".into());
                }
                let overlay = crate::motion_graphics::render_template(
                    &template,
                    &crate::motion_graphics::FontBook::new(),
                    &crate::motion_graphics::RenderOptions::new(0.25, 0.25)?,
                    &Default::default(),
                )?;
                for frame in &mut clip.frames[start..end] {
                    for (p, src) in frame.chunks_exact_mut(3).zip(overlay.pixels()) {
                        let a = u32::from(src.a);
                        for (channel, v) in p.iter_mut().enumerate() {
                            let s = [src.r, src.g, src.b][channel] as u32;
                            let background = u32::from(*v) * 257;
                            *v = ((s + (background * (65535 - a) + 32767) / 65535).min(65535) / 257)
                                as u8;
                        }
                    }
                }
            }
        }
        _ => return Err(format!("Unknown picture operation: {name}")),
    }
    crate::footage::write_with_audio(output, &clip, integer(x, "bitrate_kbps", 8000)?,
        &crate::media_pipeline::types::MediaTags::default(), compressed_audio.as_deref())?;
    Ok(
        json!({"output":output,"width":width,"height":height,"frames":count,"format":"video","audio_preserved":compressed_audio.as_ref().is_some_and(|tracks| !tracks.is_empty()) || !clip.audio.is_empty()}),
    )
}
fn interchange_format(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "mp4" | "m4v" => Some("mp4"),
        "mov" => Some("mov"),
        "xmp" => Some("xmp"),
        "edl" => Some("edl"),
        "mxf" => Some("mxf"),
        _ => None,
    }
}

fn interchange_to_json(meta: &crate::interchange_atoms::InterchangeMetadata) -> serde_json::Map<String, Value> {
    let mut atoms = serde_json::Map::new();
    if let Some(read) = &meta.pixel_aspect_ratio {
        atoms.insert(
            "pixel_aspect_ratio".into(),
            json!({"horizontal": read.h_spacing, "vertical": read.v_spacing}),
        );
    }
    if let Some(read) = &meta.clean_aperture {
        atoms.insert(
            "clean_aperture".into(),
            json!({
                "width": [read.width.0, read.width.1],
                "height": [read.height.0, read.height.1],
                "horizontal_offset": [read.horizontal_offset.0, read.horizontal_offset.1],
                "vertical_offset": [read.vertical_offset.0, read.vertical_offset.1]
            }),
        );
    }
    if let Some(read) = &meta.colour {
        atoms.insert(
            "colour".into(),
            json!({
                "primaries": format!("{:?}", read.primaries),
                "transfer": format!("{:?}", read.transfer),
                "matrix": format!("{:?}", read.matrix),
                "full_range": read.full_range
            }),
        );
    }
    if let Some(read) = &meta.field_order {
        atoms.insert(
            "field_order".into(),
            json!({"fields": read.fields, "detail": read.detail}),
        );
    }
    if let Some(read) = &meta.timecode {
        atoms.insert(
            "timecode".into(),
            json!({
                "hours": read.timecode.hours,
                "minutes": read.timecode.minutes,
                "seconds": read.timecode.seconds,
                "frames": read.timecode.frames,
                "drop_frame": read.timecode.drop_frame,
                "rate": read.rate.label(),
                "formatted": read.timecode.format()
            }),
        );
    }
    if !meta.chapters.is_empty() {
        atoms.insert(
            "chapters".into(),
            json!(meta
                .chapters
                .iter()
                .map(|c| json!({"start_ms": c.start_ms, "label": c.label}))
                .collect::<Vec<_>>()),
        );
    }
    if let Some(duration) = meta.chapter_duration_ms {
        atoms.insert(
            "chapter_track".into(),
            json!({
                "duration_ms": duration,
                "chapters": meta
                    .chapters
                    .iter()
                    .map(|c| json!({"start_ms": c.start_ms, "label": c.label}))
                    .collect::<Vec<_>>()
            }),
        );
    }
    if let Some(name) = &meta.track_name {
        atoms.insert("track_name".into(), json!(name));
    }
    if let Some(reel) = &meta.reel_name {
        atoms.insert("reel_name".into(), json!(reel));
    }
    if let Some(lang) = &meta.language {
        atoms.insert(
            "language".into(),
            json!(crate::interchange_atoms::format_language_code(lang)),
        );
    }
    if !meta.markers.is_empty() {
        atoms.insert(
            "markers".into(),
            json!(meta
                .markers
                .iter()
                .map(|m| json!({
                    "start_ms": m.start_ms,
                    "duration_ms": m.duration_ms,
                    "name": m.name,
                    "note": m.note,
                    "color": m.color
                }))
                .collect::<Vec<_>>()),
        );
    }
    atoms
}

fn parse_interchange_request(x: &Value) -> R<crate::interchange_atoms::InterchangeMetadata> {
    use crate::interchange_atoms::{
        parse_language_code, Chapter, CleanAperture, ColourMetadata, FieldOrder, FrameRate,
        InterchangeMetadata, Marker, PixelAspectRatio, Timecode, TimecodeDescription,
    };
    let mut meta = InterchangeMetadata::default();
    if x.get("horizontal").is_some() || x.get("vertical").is_some() {
        meta.pixel_aspect_ratio = Some(PixelAspectRatio {
            h_spacing: integer(x, "horizontal", 1)?,
            v_spacing: integer(x, "vertical", 1)?,
        });
    }
    let crop_keys = [
        "crop_width_n",
        "crop_width_d",
        "crop_height_n",
        "crop_height_d",
        "horizontal_offset_n",
        "horizontal_offset_d",
        "vertical_offset_n",
        "vertical_offset_d",
    ];
    if crop_keys.iter().any(|key| x.get(key).is_some()) {
        meta.clean_aperture = Some(CleanAperture {
            width: (
                integer(x, "crop_width_n", 1)?,
                integer(x, "crop_width_d", 1)?,
            ),
            height: (
                integer(x, "crop_height_n", 1)?,
                integer(x, "crop_height_d", 1)?,
            ),
            horizontal_offset: (
                x.get("horizontal_offset_n")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .try_into()
                    .map_err(|_| "Invalid horizontal_offset_n")?,
                integer(x, "horizontal_offset_d", 1)?,
            ),
            vertical_offset: (
                x.get("vertical_offset_n")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .try_into()
                    .map_err(|_| "Invalid vertical_offset_n")?,
                integer(x, "vertical_offset_d", 1)?,
            ),
        });
    }
    if let Some(colour) = x.get("colour").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        meta.colour = Some(match colour {
            "bt601_ntsc" => ColourMetadata::bt601_ntsc(),
            "bt601_pal" => ColourMetadata::bt601_pal(),
            "bt709" => ColourMetadata::bt709(),
            "bt2020_sdr" => ColourMetadata::bt2020_sdr(),
            "bt2020_pq" => ColourMetadata::bt2020_pq(),
            "bt2020_hlg" => ColourMetadata::bt2020_hlg(),
            _ => return Err("Unknown colour metadata".into()),
        });
    }
    if x.get("fields").is_some() || x.get("field_detail").is_some() {
        let fields = u8::try_from(integer(x, "fields", 1)?).map_err(|_| "Invalid fields")?;
        let detail =
            u8::try_from(integer(x, "field_detail", 0)?).map_err(|_| "Invalid field_detail")?;
        meta.field_order = Some(FieldOrder { fields, detail });
    }
    if let Some(value) = x.get("timecode") {
        let rate_str = value
            .get("rate")
            .and_then(Value::as_str)
            .or_else(|| x.get("default_timecode_rate").and_then(Value::as_str))
            .filter(|s| !s.is_empty())
            .ok_or("Missing timecode rate")?;
        let rate = match rate_str {
            "23.976" => FrameRate::Fps23976,
            "24" => FrameRate::Fps24,
            "25" => FrameRate::Fps25,
            "29.97" => FrameRate::Fps2997,
            "30" => FrameRate::Fps30,
            "50" => FrameRate::Fps50,
            "59.94" => FrameRate::Fps5994,
            "60" => FrameRate::Fps60,
            _ => return Err("Unknown timecode rate".into()),
        };
        let component = |key: &str| -> R<u8> {
            u8::try_from(integer(value, key, 0)?).map_err(|_| format!("Invalid timecode {key}"))
        };
        meta.timecode = Some(TimecodeDescription {
            timecode: Timecode {
                hours: component("hours")?,
                minutes: component("minutes")?,
                seconds: component("seconds")?,
                frames: component("frames")?,
                drop_frame: value
                    .get("drop_frame")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            },
            rate,
        });
    }
    if let Some(values) = x.get("chapters").and_then(Value::as_array) {
        meta.chapters = values
            .iter()
            .map(|v| {
                Ok(Chapter {
                    start_ms: v
                        .get("start_ms")
                        .and_then(Value::as_u64)
                        .ok_or("Invalid chapter start_ms")?,
                    label: v
                        .get("label")
                        .and_then(Value::as_str)
                        .ok_or("Invalid chapter label")?
                        .to_owned(),
                })
            })
            .collect::<R<Vec<_>>>()?;
        meta.chapter_duration_ms = x.get("chapter_duration_ms").and_then(Value::as_u64);
    }
    if let Some(name) = x
        .get("track_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        meta.track_name = Some(name.to_owned());
    }
    if let Some(reel) = x
        .get("reel_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        meta.reel_name = Some(reel.to_owned());
    }
    if let Some(lang) = x
        .get("language")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            x.get("default_language")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
    {
        meta.language = Some(parse_language_code(lang)?);
    }
    if let Some(values) = x.get("markers").and_then(Value::as_array) {
        meta.markers = values
            .iter()
            .map(|v| {
                Ok(Marker {
                    start_ms: v
                        .get("start_ms")
                        .and_then(Value::as_u64)
                        .ok_or("Invalid marker start_ms")?,
                    duration_ms: v
                        .get("duration_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    name: v
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    note: v
                        .get("note")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    color: v
                        .get("color")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                })
            })
            .collect::<R<Vec<_>>>()?;
    }
    meta.validate()?;
    Ok(meta)
}

/// Read interchange metadata atoms from an MP4, MOV, XMP, EDL, or MXF file.
pub fn interchange_read(x: &Value) -> R<Value> {
    let source_str = x
        .get("source")
        .or_else(|| x.get("path"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("Provide source path to read interchange metadata")?;
    let source = Path::new(source_str);
    let format = interchange_format(source)
        .ok_or("Interchange read supports MP4, MOV, XMP, EDL, or MXF files")?;
    let bytes = fs::read(source).map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
    let (meta, frames, track_languages) = match format {
        "mp4" | "mov" => {
            let meta = crate::media_pipeline::mp4::read_interchange(source)?;
            let tracks = crate::media_pipeline::mp4::read_tracks(source)?;
            let frames: usize = tracks
                .iter()
                .filter(|t| t.is_video())
                .map(|t| t.sizes.len())
                .sum();
            let langs: Vec<String> = tracks
                .iter()
                .map(|t| crate::interchange_atoms::format_language_code(&t.language))
                .collect();
            (meta, frames, langs)
        }
        "xmp" => {
            let text = String::from_utf8(bytes).map_err(|e| format!("XMP is not UTF-8: {e}"))?;
            (crate::interchange_atoms::parse_xmp_packet(&text)?, 0, Vec::new())
        }
        "edl" => {
            let text = String::from_utf8(bytes).map_err(|e| format!("EDL is not UTF-8: {e}"))?;
            (crate::interchange_atoms::parse_edl_metadata(&text)?, 0, Vec::new())
        }
        "mxf" => (
            crate::interchange_atoms::parse_mxf_interchange(&bytes)?,
            0,
            Vec::new(),
        ),
        _ => return Err("Unsupported interchange format".into()),
    };
    let raw = fs::read(source).map_err(|e| e.to_string())?;
    let playback_only = crate::interchange_atoms::verify_playback_only(&raw).is_ok();
    let atoms = interchange_to_json(&meta);
    let horizontal = atoms
        .get("pixel_aspect_ratio")
        .and_then(|v| v.get("horizontal"))
        .cloned()
        .unwrap_or(Value::Null);
    let vertical = atoms
        .get("pixel_aspect_ratio")
        .and_then(|v| v.get("vertical"))
        .cloned()
        .unwrap_or(Value::Null);
    Ok(json!({
        "source": source,
        "format": format,
        "frames": frames,
        "horizontal": horizontal,
        "vertical": vertical,
        "track_languages": track_languages,
        "playback_only_clean": playback_only,
        "atoms": atoms,
    }))
}

/// Write interchange metadata atoms into an MP4, MOV, XMP, EDL, or MXF output.
pub fn interchange_write(x: &Value) -> R<Value> {
    let output_str = x
        .get("output")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("Missing output")?;
    let output = Path::new(output_str);
    let out_format = interchange_format(output)
        .ok_or("Interchange output must be an MP4, MOV, XMP, EDL, or MXF file")?;
    let write_xmp = x
        .get("write_xmp")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let requested = parse_interchange_request(x)?;

    if matches!(out_format, "xmp" | "edl" | "mxf") {
        let mut combined = requested;
        if let Some(src_str) = x.get("source").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            let src = Path::new(src_str);
            if let Some(src_fmt) = interchange_format(src) {
                let existing = match src_fmt {
                    "mp4" | "mov" => crate::media_pipeline::mp4::read_interchange(src)?,
                    "xmp" => crate::interchange_atoms::parse_xmp_packet(
                        &fs::read_to_string(src).map_err(|e| e.to_string())?,
                    )?,
                    "edl" => crate::interchange_atoms::parse_edl_metadata(
                        &fs::read_to_string(src).map_err(|e| e.to_string())?,
                    )?,
                    "mxf" => crate::interchange_atoms::parse_mxf_interchange(
                        &fs::read(src).map_err(|e| e.to_string())?,
                    )?,
                    _ => Default::default(),
                };
                combined.merge_missing(&existing);
            }
        }
        let encoded: Vec<u8> = match out_format {
            "xmp" => crate::interchange_atoms::write_xmp_packet(&combined)?.into_bytes(),
            "edl" => crate::interchange_atoms::write_edl_metadata(&combined)?.into_bytes(),
            "mxf" => crate::interchange_atoms::write_mxf_interchange(&combined)?,
            _ => unreachable!(),
        };
        write_new(output, &encoded)?;
        let readback = match out_format {
            "xmp" => crate::interchange_atoms::parse_xmp_packet(
                &fs::read_to_string(output).map_err(|e| e.to_string())?,
            )?,
            "edl" => crate::interchange_atoms::parse_edl_metadata(
                &fs::read_to_string(output).map_err(|e| e.to_string())?,
            )?,
            "mxf" => crate::interchange_atoms::parse_mxf_interchange(
                &fs::read(output).map_err(|e| e.to_string())?,
            )?,
            _ => unreachable!(),
        };
        let atoms = interchange_to_json(&readback);
        return Ok(json!({
            "output": output,
            "format": out_format,
            "bytes_written": encoded.len(),
            "frames": 0,
            "playback_only_clean": true,
            "atoms": atoms,
        }));
    }

    // MP4 or QuickTime MOV output.
    let (source, output) = paths(x)?;
    let src_is_iso = interchange_format(source).is_some_and(|f| matches!(f, "mp4" | "mov"));
    if !src_is_iso {
        // Non-ISO video source (e.g. MPEG-2): mux through Mp4Writer with interchange atoms.
        let clip = crate::footage::read(source)?;
        if clip.frames.is_empty() {
            return Err("Source has no video frames".into());
        }
        let bitrate = integer(x, "bitrate_kbps", 8000)?;
        crate::footage::write_with_interchange(
            output,
            &clip,
            bitrate,
            &crate::media_pipeline::types::MediaTags::default(),
            &requested,
            write_xmp,
        )?;
        let readback = crate::media_pipeline::mp4::read_interchange(output)?;
        let atoms = interchange_to_json(&readback);
        let horizontal = atoms
            .get("pixel_aspect_ratio")
            .and_then(|v| v.get("horizontal"))
            .cloned()
            .unwrap_or(Value::Null);
        let vertical = atoms
            .get("pixel_aspect_ratio")
            .and_then(|v| v.get("vertical"))
            .cloned()
            .unwrap_or(Value::Null);
        let bytes_written = fs::metadata(output).map_err(|e| e.to_string())?.len();
        return Ok(json!({
            "output": output,
            "format": out_format,
            "horizontal": horizontal,
            "vertical": vertical,
            "bytes_written": bytes_written,
            "frames": clip.frames.len(),
            "playback_only_clean": true,
            "atoms": atoms,
        }));
    }

    let original = crate::media_pipeline::mp4::read_tracks(source)?;
    let videos: Vec<_> = original
        .iter()
        .filter(|t| t.is_video() && !t.sizes.is_empty())
        .collect();
    if videos.is_empty() {
        return Err("MP4/MOV has no video frames".into());
    }
    let input = fs::read(source).map_err(|e| e.to_string())?;
    let mut changed =
        crate::interchange_atoms::write_mp4_interchange(&input, &requested, write_xmp)?;
    // If converting MP4 -> MOV, mark ftyp major brand as QuickTime `qt  `.
    if out_format == "mov" && changed.len() >= 12 && &changed[4..8] == b"ftyp" {
        changed[8..12].copy_from_slice(b"qt  ");
    }
    write_new(output, &changed)?;
    let checked = crate::media_pipeline::mp4::read_tracks(output)?;
    if checked.len() != original.len()
        || checked.iter().zip(&original).any(|(a, b)| {
            a.handler != b.handler
                || a.sizes != b.sizes
                || a.offsets.len() != b.offsets.len()
                || a.offsets
                    .iter()
                    .zip(&b.offsets)
                    .zip(&a.sizes)
                    .any(|((x, y), size)| {
                        changed.get(*x as usize..(*x as usize).saturating_add(*size as usize))
                            != input.get(*y as usize..(*y as usize).saturating_add(*size as usize))
                    })
        })
    {
        return Err("Interchange edit changed sample tables or data".into());
    }
    let frames: usize = checked
        .iter()
        .filter(|t| t.is_video())
        .map(|t| t.sizes.len())
        .sum();
    let readback = crate::media_pipeline::mp4::read_interchange(output)?;
    let atoms = interchange_to_json(&readback);
    let horizontal = atoms
        .get("pixel_aspect_ratio")
        .and_then(|v| v.get("horizontal"))
        .cloned()
        .unwrap_or(Value::Null);
    let vertical = atoms
        .get("pixel_aspect_ratio")
        .and_then(|v| v.get("vertical"))
        .cloned()
        .unwrap_or(Value::Null);
    Ok(json!({
        "output": output,
        "format": out_format,
        "horizontal": horizontal,
        "vertical": vertical,
        "bytes_written": changed.len(),
        "frames": frames,
        "playback_only_clean": true,
        "atoms": atoms,
    }))
}
