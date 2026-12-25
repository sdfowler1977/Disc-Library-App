//! File-backed picture operations exposed by the command bridge.
use serde_json::{json, Value};
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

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
fn ppm_result(output: &Path, w: u32, h: u32) -> Value {
    json!({"output":output,"width":w,"height":h,"format":"ppm","frames":1})
}
fn filter_bool(x: &Value, key: &str, default: bool) -> R<bool> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("{key} must be a boolean")),
    }
}
fn filter_i32(x: &Value, key: &str, default: i32) -> R<i32> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}
fn filter_str<'a>(x: &'a Value, key: &str, default: &'a str) -> R<&'a str> {
    match x.get(key) {
        None => Ok(default),
        Some(v) => v.as_str().ok_or_else(|| format!("Invalid {key}")),
    }
}
fn filter_color(x: &Value, key: &str, default: &str) -> R<crate::video_filters::Rgb16> {
    let value = filter_str(x, key, default)?.trim_start_matches('#');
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
pub(crate) fn filter_effect(x: &Value) -> R<crate::video_filters::Effect> {
    use crate::video_filters::{
        ChromaKeySettings, ColorCorrectionSettings, ColorKeySettings, CropPadSettings, Effect,
        Frame16, ImageMaskSettings, LumaKeySettings, MaskMode, Pad, Rect, ScrollSettings,
        SharpenSettings,
    };
    let name = match x.get("effect") {
        None => "sharpen",
        Some(v) => v.as_str().ok_or("effect must be a string")?,
    };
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
            let has_crop_size = x.get("crop_width").is_some() || x.get("crop_height").is_some();
            let has_crop_origin = x.get("crop_x").is_some() || x.get("crop_y").is_some();
            if has_crop_origin && !has_crop_size {
                return Err("crop_pad requires crop_width and crop_height when crop_x or crop_y is set".into());
            }
            let crop = if has_crop_size {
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
            let mode = match filter_str(x, "mask_mode", "mask")? {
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
            settings.inverted = filter_bool(x, "inverted", false)?;
            settings.blend =
                crate::video_filters::BlendMode::parse(filter_str(x, "blend", "normal")?)
                    .ok_or("Invalid blend mode")?;
            settings.validate()?;
            Effect::ImageMask(settings)
        }
        "scroll" => Effect::Scroll(ScrollSettings::new(
            filter_i32(x, "offset_x", 0)?,
            filter_i32(x, "offset_y", 0)?,
            filter_bool(x, "wrap", false)?,
            filter_color(x, "fill_color", "000000")?,
        )?),
        _ => return Err(format!("Unknown filter effect: {name}")),
    };
    Ok(effect)
}
pub(crate) fn filter_chain(x: &Value) -> R<crate::video_filters::FilterChain> {
    let mut chain = crate::video_filters::FilterChain::new();
    if let Some(effects) = x.get("effects") {
        let list = effects.as_array().ok_or("effects must be an array")?;
        if list.is_empty() {
            return Err("effects must not be empty".into());
        }
        for effect in list {
            chain.push(filter_effect(effect)?);
            let index = chain.len() - 1;
            if let Some(enabled) = effect.get("enabled") {
                chain.set_enabled(
                    index,
                    enabled.as_bool().ok_or("enabled must be a boolean")?,
                )?;
            }
        }
    } else {
        chain.push(filter_effect(x)?);
        if let Some(enabled) = x.get("enabled") {
            chain.set_enabled(0, enabled.as_bool().ok_or("enabled must be a boolean")?)?;
        }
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
    let (source, output) = paths(x)?;
    if name == "interchange_atoms" && output.extension().is_none_or(|e| e != "mp4") {
        return Err("Interchange output must be an MP4 file".into());
    }
    let source_is_ppm = source
        .extension()
        .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
    if name != "interchange_atoms" && !source_is_ppm {
        return video_operation(name, source, output, x);
    }
    if name != "interchange_atoms"
        && output
            .extension()
            .is_none_or(|e| !e.eq_ignore_ascii_case("ppm"))
    {
        return Err("Picture output must be a PPM file".into());
    }
    if name == "video_filters" && x.get("container").is_some() {
        return Err("container selection only applies to video outputs".into());
    }
    validate_output_path(output)?;
    match name {
        "video_filters" => {
            let (w, h, rgb) = read_ppm(source)?;
            let mut f = crate::video_filters::Frame16::from_rgba8(w, h, &rgb_to_rgba(&rgb))?;
            filter_chain(x)?.apply(&mut f)?;
            write_ppm(output, f.width(), f.height(), &f.to_rgb8_over_black())?;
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
        "interchange_atoms" => interchange(source, output, x),
        _ => Err(format!("Unknown picture operation: {name}")),
    }
}
fn video_operation(name: &str, source: &Path, output: &Path, x: &Value) -> R<Value> {
    use crate::media_pipeline::source::{detect, SourceKind};
    let explicit_container = match x.get("container") {
        None => None,
        Some(v) => Some(v.as_str().ok_or("container must be a string")?),
    };
    let container = VideoContainer::resolve(output, explicit_container)?;
    let bitrate_kbps = integer(x, "bitrate_kbps", 8000)?;
    if bitrate_kbps == 0 {
        return Err("bitrate_kbps must be greater than zero".into());
    }
    let compressed_audio = if container.supports_compressed_aac() {
        match detect(source) {
            Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
            Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
            _ => None,
        }
    } else {
        None
    };
    let mut clip = if compressed_audio.is_some() {
        crate::footage::read_picture_only(source)?
    } else {
        crate::footage::read(source)?
    };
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
            let cpu_cores = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .max(1);
            let workers = cpu_cores.min(clip.frames.len().max(1));
            if workers <= 1 {
                for frame in &mut clip.frames {
                    let mut image = crate::video_filters::Frame16::from_rgba8(
                        source_width,
                        source_height,
                        &rgb_to_rgba(frame),
                    )?;
                    chain.apply(&mut image)?;
                    width = image.width();
                    height = image.height();
                    *frame = image.to_rgb8_over_black();
                }
            } else {
                let chunk_len = clip.frames.len().div_ceil(workers);
                let results: Vec<R<(u32, u32)>> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for chunk in clip.frames.chunks_mut(chunk_len) {
                        let chain_ref = &chain;
                        handles.push(scope.spawn(move || -> R<(u32, u32)> {
                            let mut out_dims = (source_width, source_height);
                            for frame in chunk.iter_mut() {
                                let mut image = crate::video_filters::Frame16::from_rgba8(
                                    source_width,
                                    source_height,
                                    &rgb_to_rgba(frame),
                                )?;
                                chain_ref.apply_with_threads(&mut image, 1)?;
                                out_dims = (image.width(), image.height());
                                *frame = image.to_rgb8_over_black();
                            }
                            Ok(out_dims)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err("Video filter worker panicked".into()))
                        })
                        .collect()
                });
                for outcome in results {
                    let (out_w, out_h) = outcome?;
                    width = out_w;
                    height = out_h;
                }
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
    let written_audio_tracks = write_video_container(
        output,
        &clip,
        bitrate_kbps,
        &crate::media_pipeline::types::MediaTags::default(),
        compressed_audio.as_deref(),
        container,
    )?;
    Ok(json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container.key(),
        "audio_tracks": written_audio_tracks,
        "audio_preserved": written_audio_tracks > 0
    }))
}

fn validate_output_path(output: &Path) -> R<()> {
    let text = output
        .to_str()
        .ok_or("Output path must be valid UTF-8")?;
    if text.trim().is_empty() || text.chars().any(char::is_control) {
        return Err("Output path contains invalid characters".into());
    }
    if output
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err("Output path must not contain parent directory traversal".into());
    }
    match fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err("Refusing to write through a symbolic link output path".into());
            }
            return Err("The output already exists".into());
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("Cannot inspect output path: {e}")),
    }
    Ok(())
}

/// Supported video output containers across the unified container set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VideoContainer {
    Mp4,
    HybridMp4,
    FragmentedMp4,
    QuickTimeMov,
    Matroska,
    Webm,
    MpegTs,
    M2ts,
    Flv,
    Avi,
}

impl VideoContainer {
    pub(crate) const ALLOWED_NAMES: &'static [&'static str] = &[
        "mp4",
        "hybrid_mp4",
        "fmp4",
        "fragmented_mp4",
        "mov",
        "mkv",
        "webm",
        "ts",
        "m2ts",
        "flv",
        "avi",
    ];

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "hybrid_mp4" | "hybrid-mp4" => Some(Self::HybridMp4),
            "fmp4" | "fragmented_mp4" | "fragmented-mp4" => Some(Self::FragmentedMp4),
            "mov" | "qt" | "quicktime" => Some(Self::QuickTimeMov),
            "mkv" | "matroska" => Some(Self::Matroska),
            "webm" => Some(Self::Webm),
            "ts" | "mpegts" | "mpeg-ts" => Some(Self::MpegTs),
            "m2ts" | "mts" => Some(Self::M2ts),
            "flv" => Some(Self::Flv),
            "avi" => Some(Self::Avi),
            _ => None,
        }
    }

    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::HybridMp4 => "hybrid_mp4",
            Self::FragmentedMp4 => "fmp4",
            Self::QuickTimeMov => "mov",
            Self::Matroska => "mkv",
            Self::Webm => "webm",
            Self::MpegTs => "ts",
            Self::M2ts => "m2ts",
            Self::Flv => "flv",
            Self::Avi => "avi",
        }
    }

    fn supports_compressed_aac(self) -> bool {
        !matches!(self, Self::Webm | Self::Avi)
    }

    pub(crate) fn matches_extension(self, ext: &str) -> bool {
        match self {
            Self::Mp4 | Self::HybridMp4 => matches!(ext, "mp4" | "m4v"),
            Self::FragmentedMp4 => matches!(ext, "mp4" | "fmp4" | "m4s"),
            Self::QuickTimeMov => ext == "mov",
            Self::Matroska => ext == "mkv",
            Self::Webm => ext == "webm",
            Self::MpegTs => ext == "ts",
            Self::M2ts => matches!(ext, "m2ts" | "mts"),
            Self::Flv => ext == "flv",
            Self::Avi => ext == "avi",
        }
    }

    fn resolve(output: &Path, explicit: Option<&str>) -> R<Self> {
        validate_output_path(output)?;
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .ok_or("Video output must carry a supported container extension (mp4, fmp4, mov, mkv, webm, ts, m2ts, flv, avi)")?;
        if let Some(raw) = explicit {
            let requested = Self::parse(raw)
                .ok_or_else(|| format!("Unsupported output container: {raw}"))?;
            if !requested.matches_extension(&ext) {
                return Err(format!(
                    "Output extension '.{ext}' does not match requested container '{}'",
                    requested.key()
                ));
            }
            return Ok(requested);
        }
        match ext.as_str() {
            "mp4" | "m4v" => Ok(Self::Mp4),
            "fmp4" | "m4s" => Ok(Self::FragmentedMp4),
            "mov" => Ok(Self::QuickTimeMov),
            "mkv" => Ok(Self::Matroska),
            "webm" => Ok(Self::Webm),
            "ts" => Ok(Self::MpegTs),
            "m2ts" | "mts" => Ok(Self::M2ts),
            "flv" => Ok(Self::Flv),
            "avi" => Ok(Self::Avi),
            other => Err(format!(
                "Unsupported video output extension '.{other}'; supported containers are mp4, hybrid_mp4, fmp4, mov, mkv, webm, ts, m2ts, flv, avi"
            )),
        }
    }
}

struct PreparedAacTrack {
    name: String,
    language: [u8; 3],
    sample_rate: u32,
    channels: u16,
    asc: [u8; 2],
    media_start: u64,
    video_delay_ms: u64,
    frames: Vec<(Vec<u8>, u32)>,
}

fn prepare_aac_tracks(
    clip: &crate::footage::Clip,
    bitrate_kbps: u32,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Vec<PreparedAacTrack>> {
    use crate::media_pipeline::{aac::AacEncoder, mp4};
    if let Some(tracks) = compressed {
        let mut out = Vec::with_capacity(tracks.len());
        for track in tracks {
            let mut frames = Vec::with_capacity(track.samples.len());
            for (sample, &duration) in track.samples.iter().zip(&track.durations) {
                let mut clean = sample.clone();
                mp4::clean_aac_sample(&mut clean)?;
                frames.push((clean, duration));
            }
            let asc = match track.spec.codec {
                mp4::AudioCodec::Aac {
                    audio_specific_config,
                } => audio_specific_config,
                mp4::AudioCodec::Ac3 => {
                    return Err("Compressed AC-3 passthrough requires decoded PCM path".into());
                }
                mp4::AudioCodec::Alac { .. } => {
                    return Err("Compressed ALAC passthrough requires decoded PCM path".into());
                }
            };
            out.push(PreparedAacTrack {
                name: track.spec.name.clone(),
                language: track.spec.language_iso639_2,
                sample_rate: track.spec.sample_rate,
                channels: track.spec.channels,
                asc,
                media_start: track.media_start,
                video_delay_ms: track.video_delay_ms,
                frames,
            });
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(clip.audio.len());
    for sound in &clip.audio {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|s| !s.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
        let rate = if matches!(
            sound.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            sound.sample_rate
        } else {
            48_000
        };
        let audio_kbps = (bitrate_kbps / 8).clamp(64, 320);
        let enc = AacEncoder::new(rate, sound.channels as u16, audio_kbps);
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = crate::media_pipeline::aac::resample_pcm_i16(
                &pcm,
                sound.channels,
                sound.sample_rate,
                enc.sample_rate,
            );
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        let frames = enc
            .encode_pcm(&pcm, 0)
            .into_iter()
            .map(|s| (s.data, s.samples_per_channel as u32))
            .collect();
        out.push(PreparedAacTrack {
            name: sound.name.clone(),
            language: sound.language,
            sample_rate: enc.sample_rate,
            channels: enc.channels,
            asc: enc.audio_specific_config(),
            media_start: 0,
            video_delay_ms: 0,
            frames,
        });
    }
    Ok(out)
}

fn validate_video_clip(clip: &crate::footage::Clip) -> R<u32> {
    if clip.frames.is_empty() {
        return Err("Video has no pictures".into());
    }
    if clip.width < 16
        || clip.height < 16
        || clip.width % 2 != 0
        || clip.height % 2 != 0
        || clip.width > u32::MAX as usize
        || clip.height > u32::MAX as usize
    {
        return Err("Video encoding requires even picture dimensions of at least 16 pixels".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let expected = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture dimensions overflow")?;
    if clip.frames.iter().any(|frame| frame.len() != expected) {
        return Err("A picture has invalid RGB24 length".into());
    }
    let fps = (u64::from(clip.fps.0) + u64::from(clip.fps.1) / 2) / u64::from(clip.fps.1);
    u32::try_from(fps.max(1)).map_err(|_| "Picture rate exceeds encoder range".into())
}

fn encode_h264_clip(
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    gop: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<(Vec<u8>, bool, u64)>)> {
    use crate::media_pipeline::{color, h264::RealH264Encoder};
    let topology = crate::footage::active_topology();
    let mut encoder = RealH264Encoder::new(clip.width, clip.height, fps, bitrate_kbps);
    let avcc = encoder.avcc_record();
    let sps = encoder.sps_nal().to_vec();
    let pps = encoder.pps_nal().to_vec();
    let mut frames = Vec::with_capacity(clip.frames.len());
    for (index, rgb) in clip.frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
        let pts_us =
            (index as u128 * 1_000_000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
        let force_key = index == 0 || (gop > 0 && index % gop == 0);
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, force_key);
        frames.push((sample.avcc_sample, sample.keyframe, pts_us));
    }
    Ok((avcc, sps, pps, frames))
}

fn write_video_container(
    path: &Path,
    clip: &crate::footage::Clip,
    bitrate_kbps: u32,
    tags: &crate::media_pipeline::types::MediaTags,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
    container: VideoContainer,
) -> R<usize> {
    let fps = validate_video_clip(clip)?;
    match container {
        VideoContainer::Mp4 | VideoContainer::QuickTimeMov => {
            write_mp4_or_mov_container(path, clip, fps, bitrate_kbps, tags, compressed)
        }
        VideoContainer::HybridMp4 => {
            write_fragmented_or_hybrid_mp4(path, clip, fps, bitrate_kbps, compressed, true)
        }
        VideoContainer::FragmentedMp4 => {
            write_fragmented_or_hybrid_mp4(path, clip, fps, bitrate_kbps, compressed, false)
        }
        VideoContainer::Matroska => {
            write_mkv_container(path, clip, fps, bitrate_kbps, tags, compressed)
        }
        VideoContainer::Webm => write_webm_container(path, clip, fps, bitrate_kbps, tags),
        VideoContainer::MpegTs => {
            write_ts_container(path, clip, fps, bitrate_kbps, compressed, false)
        }
        VideoContainer::M2ts => {
            write_ts_container(path, clip, fps, bitrate_kbps, compressed, true)
        }
        VideoContainer::Flv => write_flv_container(path, clip, fps, bitrate_kbps, compressed),
        VideoContainer::Avi => write_avi_container(path, clip, fps, bitrate_kbps),
    }
}

fn write_mp4_or_mov_container(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    tags: &crate::media_pipeline::types::MediaTags,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<usize> {
    use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    let aac_tracks = prepare_aac_tracks(clip, bitrate_kbps, compressed)?;
    let (avcc, _, _, video_frames) = encode_h264_clip(clip, fps, bitrate_kbps, 0)?;
    let mut writer = Mp4Writer::create_exclusive(
        path,
        clip.width as u32,
        clip.height as u32,
        fps,
        tags,
        &[],
    )?;
    writer.set_picture_rate(clip.fps.0, clip.fps.1)?;
    writer.set_video_config(avcc);
    if let Some(first) = aac_tracks.first() {
        if first.video_delay_ms > 0 {
            writer.set_video_delay_ms(first.video_delay_ms)?;
        }
    }
    let mut track_ids = Vec::with_capacity(aac_tracks.len());
    for tr in &aac_tracks {
        let id = writer.add_audio(AudioTrackSpec::aac(
            if tr.name.is_empty() { "Sound" } else { &tr.name },
            tr.language,
            tr.sample_rate,
            tr.channels,
            tr.asc,
        ));
        if tr.media_start > 0 {
            writer.set_audio_media_start(id, tr.media_start)?;
        }
        track_ids.push(id);
    }
    for (sample, keyframe, _) in &video_frames {
        writer.write_video_sample(sample, *keyframe)?;
    }
    for (id, tr) in track_ids.into_iter().zip(&aac_tracks) {
        for (sample, duration) in &tr.frames {
            writer.write_audio_sample_with_duration(id, sample, *duration)?;
        }
    }
    writer.finish()?;
    Ok(aac_tracks.len())
}

fn build_esds_for_aac(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let dec_specific_total = 2 + asc.len();
    let dec_config_len = 13 + dec_specific_total;
    let es_len = 3 + (2 + dec_config_len) + 3;
    let mut payload = Vec::with_capacity(es_len + 4);
    payload.extend_from_slice(&[0u8; 4]); // FullBox version + flags
    payload.push(0x03);
    payload.push(es_len as u8);
    payload.extend_from_slice(&1u16.to_be_bytes());
    payload.push(0x00);
    payload.push(0x04);
    payload.push(dec_config_len as u8);
    payload.push(0x40);
    payload.push(0x15);
    payload.extend_from_slice(&[0x00, 0x06, 0x00]);
    payload.extend_from_slice(&bitrate_bps.to_be_bytes());
    payload.extend_from_slice(&bitrate_bps.to_be_bytes());
    payload.push(0x05);
    payload.push(asc.len() as u8);
    payload.extend_from_slice(asc);
    payload.push(0x06);
    payload.push(0x01);
    payload.push(0x02);
    let total = (8 + payload.len()) as u32;
    let mut boxed = Vec::with_capacity(total as usize);
    boxed.extend_from_slice(&total.to_be_bytes());
    boxed.extend_from_slice(b"esds");
    boxed.extend_from_slice(&payload);
    boxed
}

fn write_fragmented_or_hybrid_mp4(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
    finalize_to_mp4: bool,
) -> R<usize> {
    use crate::crash_safe_mp4::{Recorder, Sample as FragSample, Track as FragTrack};
    let aac_tracks = prepare_aac_tracks(clip, bitrate_kbps, compressed)?;
    let gop = usize::try_from(fps).unwrap_or(25).clamp(10, 30);
    let (avcc, _, _, video_frames) = encode_h264_clip(clip, fps, bitrate_kbps, gop)?;
    let mut tracks = Vec::with_capacity(1 + aac_tracks.len());
    let mut v_track = FragTrack::picture(
        clip.width as u32,
        clip.height as u32,
        clip.fps.0,
        *b"eng",
        &avcc,
    );
    if let Some(first) = aac_tracks.first() {
        v_track.start_delay_ms = first.video_delay_ms;
    }
    tracks.push(v_track);
    let audio_bps = (bitrate_kbps / 8).clamp(64, 320).saturating_mul(1_000);
    for tr in &aac_tracks {
        let esds = build_esds_for_aac(&tr.asc, audio_bps);
        let mut s_track = FragTrack::sound(*b"mp4a", tr.sample_rate, tr.channels, tr.language, &esds);
        if !tr.name.is_empty() {
            s_track.name = tr.name.clone();
        }
        s_track.media_start = tr.media_start;
        tracks.push(s_track);
    }
    let mut recorder = Recorder::create(path, &tracks)?;
    let mut audio_cursors = vec![(0usize, 0u64); aac_tracks.len()];
    for (idx, (sample, keyframe, _)) in video_frames.iter().enumerate() {
        if idx > 0 && *keyframe {
            recorder.flush_fragment()?;
        }
        recorder.add_sample(
            0,
            &FragSample {
                data: sample,
                duration: clip.fps.1,
                is_key: *keyframe,
                composition_offset: 0,
            },
        )?;
        let next_video_us = ((idx as u128 + 1) * 1_000_000 * u128::from(clip.fps.1)
            / u128::from(clip.fps.0)) as u64;
        for (t_idx, tr) in aac_tracks.iter().enumerate() {
            let (cursor, emitted_ticks) = &mut audio_cursors[t_idx];
            while *cursor < tr.frames.len() {
                let sample_us = (*emitted_ticks as u128 * 1_000_000
                    / u128::from(tr.sample_rate.max(1))) as u64;
                if idx + 1 < video_frames.len() && sample_us >= next_video_us {
                    break;
                }
                let (ref data, dur) = tr.frames[*cursor];
                recorder.add_sample(
                    1 + t_idx,
                    &FragSample {
                        data,
                        duration: dur,
                        is_key: true,
                        composition_offset: 0,
                    },
                )?;
                *emitted_ticks += u64::from(dur);
                *cursor += 1;
            }
        }
    }
    if finalize_to_mp4 {
        recorder.finish()?;
    } else {
        recorder.finish_fragmented()?;
    }
    Ok(aac_tracks.len())
}

fn write_mkv_container(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    tags: &crate::media_pipeline::types::MediaTags,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<usize> {
    use crate::media_pipeline::{
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        profile::Colour,
    };
    let aac_tracks = prepare_aac_tracks(clip, bitrate_kbps, compressed)?;
    let (avcc, _, _, video_frames) = encode_h264_clip(clip, fps, bitrate_kbps, 25)?;
    let default_duration_ns =
        (1_000_000_000u128 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
    let mut specs = Vec::with_capacity(1 + aac_tracks.len());
    specs.push(MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: avcc,
        language: *b"und",
        name: "Video".into(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: clip.width as u32,
            height: clip.height as u32,
            default_duration_ns,
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    });
    for (idx, tr) in aac_tracks.iter().enumerate() {
        specs.push(MkvTrackSpec {
            track_number: (idx + 2) as u64,
            codec_id: "A_AAC".into(),
            codec_private: tr.asc.to_vec(),
            language: tr.language,
            name: if tr.name.is_empty() {
                format!("Sound {}", idx + 1)
            } else {
                tr.name.clone()
            },
            default_track: idx == 0,
            kind: MkvTrackKind::Audio {
                sample_rate: tr.sample_rate,
                channels: tr.channels,
            },
        });
    }
    let mut events: Vec<(u64, u64, bool, &[u8])> = Vec::new();
    for (sample, keyframe, pts_us) in &video_frames {
        events.push((*pts_us / 1_000, 1, *keyframe, sample.as_slice()));
    }
    for (idx, tr) in aac_tracks.iter().enumerate() {
        let mut ticks = 0u64;
        for (sample, dur) in &tr.frames {
            let pts_ms = (ticks as u128 * 1_000 / u128::from(tr.sample_rate.max(1))) as u64;
            events.push((pts_ms, (idx + 2) as u64, true, sample.as_slice()));
            ticks += u64::from(*dur);
        }
    }
    events.sort_by_key(|&(pts_ms, track, _, _)| (pts_ms, track));
    let mut writer = MkvWriter::create_clean(path, "matroska", &tags.title, &specs)?;
    for (pts_ms, track, keyframe, payload) in events {
        writer.write_block(track, pts_ms, keyframe, payload)?;
    }
    let total_ms = (clip.frames.len() as u128 * 1_000 * u128::from(clip.fps.1)
        / u128::from(clip.fps.0)) as u64;
    writer.finish(Some(total_ms))?;
    Ok(aac_tracks.len())
}

fn soundtrack_to_48k_stereo_i16(sound: &crate::audio_mastering::Soundtrack) -> R<Vec<i16>> {
    if !matches!(sound.channels, 1 | 2 | 6)
        || sound.sample_rate == 0
        || sound.samples.len() % sound.channels != 0
    {
        return Err("Unsupported soundtrack layout for Opus encoding".into());
    }
    if sound.samples.iter().any(|s| !s.is_finite()) {
        return Err("The soundtrack contains a nonfinite sample".into());
    }
    let frames = sound.samples.len() / sound.channels;
    let mut stereo = Vec::with_capacity(frames * 2);
    let to_i16 = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    match sound.channels {
        1 => {
            for &s in &sound.samples {
                let v = to_i16(s);
                stereo.push(v);
                stereo.push(v);
            }
        }
        2 => {
            for &s in &sound.samples {
                stereo.push(to_i16(s));
            }
        }
        6 => {
            for ch in sound.samples.chunks_exact(6) {
                let l = ch[0] + 0.707_106_77 * ch[2] + 0.707_106_77 * ch[4];
                let r = ch[1] + 0.707_106_77 * ch[2] + 0.707_106_77 * ch[5];
                stereo.push(to_i16(l));
                stereo.push(to_i16(r));
            }
        }
        _ => unreachable!(),
    }
    if sound.sample_rate != 48_000 {
        stereo = crate::media_pipeline::aac::resample_pcm_i16(&stereo, 2, sound.sample_rate, 48_000);
    }
    Ok(stereo)
}

fn opus_head_packet(channels: u8, pre_skip: u16, input_rate: u32) -> Vec<u8> {
    let mut head = Vec::with_capacity(19);
    head.extend_from_slice(b"OpusHead");
    head.push(1); // Version
    head.push(channels);
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&input_rate.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes()); // Output gain
    head.push(0); // Channel mapping family 0
    head
}

fn write_webm_container(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    tags: &crate::media_pipeline::types::MediaTags,
) -> R<usize> {
    use crate::media_pipeline::{
        color,
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        opus_celt::{OpusCeltEncoder, OPUS_FRAME_SAMPLES},
        profile::Colour,
        vp8,
    };
    let qindex = vp8::quantizer_for_bitrate(clip.width, clip.height, fps, bitrate_kbps);
    let cpu_cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
        .min(clip.frames.len().max(1));
    let vp8_frames: Vec<(Vec<u8>, u64)> = if cpu_cores <= 1 {
        let mut out = Vec::with_capacity(clip.frames.len());
        for (idx, rgb) in clip.frames.iter().enumerate() {
            let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
            let encoded = vp8::encode_keyframe(&y, &u, &v, clip.width, clip.height, qindex)?;
            let pts_ms =
                (idx as u128 * 1_000 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
            out.push((encoded, pts_ms));
        }
        out
    } else {
        let chunk_len = clip.frames.len().div_ceil(cpu_cores);
        let parts: Vec<R<Vec<(Vec<u8>, u64)>>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk_idx, chunk) in clip.frames.chunks(chunk_len).enumerate() {
                let start_idx = chunk_idx * chunk_len;
                let w = clip.width;
                let h = clip.height;
                let fps_pair = clip.fps;
                handles.push(scope.spawn(move || -> R<Vec<(Vec<u8>, u64)>> {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (rel, rgb) in chunk.iter().enumerate() {
                        let idx = start_idx + rel;
                        let (y, u, v) = color::rgb24_to_yuv420p(rgb, w, h)?;
                        let encoded = vp8::encode_keyframe(&y, &u, &v, w, h, qindex)?;
                        let pts_ms = (idx as u128 * 1_000 * u128::from(fps_pair.1)
                            / u128::from(fps_pair.0)) as u64;
                        local.push((encoded, pts_ms));
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("WebM VP8 encoder worker panicked".into()))
                })
                .collect()
        });
        let mut merged = Vec::with_capacity(clip.frames.len());
        for part in parts {
            merged.extend(part?);
        }
        merged
    };

    let audio_kbps = (bitrate_kbps / 8).clamp(64, 192);
    let mut opus_tracks: Vec<(&crate::audio_mastering::Soundtrack, Vec<(Vec<u8>, u64)>)> =
        Vec::with_capacity(clip.audio.len());
    for sound in &clip.audio {
        let mut pcm = soundtrack_to_48k_stereo_i16(sound)?;
        let frame_samples = OPUS_FRAME_SAMPLES * 2;
        if pcm.len() % frame_samples != 0 {
            pcm.resize(pcm.len().div_ceil(frame_samples) * frame_samples, 0);
        }
        // Flush the 120-sample CELT MDCT overlap tail cleanly.
        pcm.resize(pcm.len() + frame_samples, 0);
        let mut enc = OpusCeltEncoder::new(audio_kbps);
        let mut packets = Vec::with_capacity(pcm.len() / frame_samples);
        for (frame_idx, chunk) in pcm.chunks_exact(frame_samples).enumerate() {
            let pkt = enc.encode_frame(chunk)?;
            packets.push((pkt, (frame_idx as u64) * 20));
        }
        opus_tracks.push((sound, packets));
    }

    let default_duration_ns =
        (1_000_000_000u128 * u128::from(clip.fps.1) / u128::from(clip.fps.0)) as u64;
    let mut specs = Vec::with_capacity(1 + opus_tracks.len());
    specs.push(MkvTrackSpec {
        track_number: 1,
        codec_id: "V_VP8".into(),
        codec_private: Vec::new(),
        language: *b"und",
        name: "Video".into(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: clip.width as u32,
            height: clip.height as u32,
            default_duration_ns,
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    });
    for (idx, (sound, _)) in opus_tracks.iter().enumerate() {
        specs.push(MkvTrackSpec {
            track_number: (idx + 2) as u64,
            codec_id: "A_OPUS".into(),
            codec_private: opus_head_packet(2, 120, 48_000),
            language: sound.language,
            name: if sound.name.is_empty() {
                format!("Sound {}", idx + 1)
            } else {
                sound.name.clone()
            },
            default_track: idx == 0,
            kind: MkvTrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
        });
    }

    let mut events: Vec<(u64, u64, bool, &[u8])> = Vec::new();
    for (frame, pts_ms) in &vp8_frames {
        events.push((*pts_ms, 1, true, frame.as_slice()));
    }
    for (idx, (_, packets)) in opus_tracks.iter().enumerate() {
        for (pkt, pts_ms) in packets {
            events.push((*pts_ms, (idx + 2) as u64, true, pkt.as_slice()));
        }
    }
    events.sort_by_key(|&(pts_ms, track, _, _)| (pts_ms, track));

    let mut writer = MkvWriter::create_clean(path, "webm", &tags.title, &specs)?;
    for (pts_ms, track, keyframe, payload) in events {
        writer.write_block(track, pts_ms, keyframe, payload)?;
    }
    let total_ms = (clip.frames.len() as u128 * 1_000 * u128::from(clip.fps.1)
        / u128::from(clip.fps.0)) as u64;
    writer.finish(Some(total_ms))?;
    Ok(opus_tracks.len())
}

fn adts_rate_index(rate: u32) -> u8 {
    match rate {
        96_000 => 0,
        88_200 => 1,
        64_000 => 2,
        48_000 => 3,
        44_100 => 4,
        32_000 => 5,
        24_000 => 6,
        22_050 => 7,
        16_000 => 8,
        12_000 => 9,
        11_025 => 10,
        8_000 => 11,
        _ => 3,
    }
}

fn mpeg2_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn build_ts_pes(stream_id: u8, pts_90k: u64, payload: &[u8], unbounded_video: bool) -> Vec<u8> {
    let pts = pts_90k & 0x1_FFFF_FFFF;
    let pts_bytes = [
        0x21 | (((pts >> 30) as u8 & 0x07) << 1),
        ((pts >> 22) & 0xFF) as u8,
        0x01 | (((pts >> 15) as u8 & 0x7F) << 1),
        ((pts >> 7) & 0xFF) as u8,
        0x01 | (((pts & 0x7F) as u8) << 1),
    ];
    let after_len = 3 + 5 + payload.len();
    let pes_len: u16 = if unbounded_video || after_len > usize::from(u16::MAX) {
        0
    } else {
        after_len as u16
    };
    let mut pes = Vec::with_capacity(14 + payload.len());
    pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    pes.extend_from_slice(&pes_len.to_be_bytes());
    pes.extend_from_slice(&[0x84, 0x80, 0x05]);
    pes.extend_from_slice(&pts_bytes);
    pes.extend_from_slice(payload);
    pes
}

fn write_ts_container(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
    m2ts: bool,
) -> R<usize> {
    const PID_PAT: u16 = 0x0000;
    const PID_PMT: u16 = 0x1000;
    const PID_VIDEO: u16 = 0x0100;
    const PID_AUDIO_BASE: u16 = 0x0101;

    let aac_tracks = prepare_aac_tracks(clip, bitrate_kbps, compressed)?;
    let (_, sps, pps, video_frames) = encode_h264_clip(clip, fps, bitrate_kbps, 25)?;

    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut cc_pat = 0u8;
    let mut cc_pmt = 0u8;
    let mut cc_video = 0u8;
    let mut cc_audio = vec![0u8; aac_tracks.len()];
    let mut packet_index = 0u64;

    let mut emit_raw_packet = |pkt: &[u8; 188]| -> R<()> {
        if m2ts {
            let ats = ((packet_index.saturating_mul(2_048)) & 0x3FFF_FFFF) as u32;
            file.write_all(&ats.to_be_bytes())
                .map_err(|e| e.to_string())?;
        }
        file.write_all(pkt).map_err(|e| e.to_string())?;
        packet_index += 1;
        Ok(())
    };

    let emit_psi = |emit: &mut dyn FnMut(&[u8; 188]) -> R<()>,
                    cc_pat: &mut u8,
                    cc_pmt: &mut u8|
     -> R<()> {
        let mut pat = vec![
            0x00, 0xB0, 13, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01,
            0xE0 | ((PID_PMT >> 8) as u8 & 0x1F),
            (PID_PMT & 0xFF) as u8,
        ];
        pat.extend_from_slice(&mpeg2_crc32(&pat).to_be_bytes());
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = 0x40 | ((PID_PAT >> 8) as u8 & 0x1F);
        pkt[2] = (PID_PAT & 0xFF) as u8;
        pkt[3] = 0x10 | (*cc_pat & 0x0F);
        *cc_pat = (*cc_pat + 1) & 0x0F;
        pkt[4] = 0x00;
        pkt[5..5 + pat.len()].copy_from_slice(&pat);
        emit(&pkt)?;

        let mut es_info = Vec::with_capacity(5 + aac_tracks.len() * 11);
        es_info.push(0x1B); // H.264
        es_info.push(0xE0 | ((PID_VIDEO >> 8) as u8 & 0x1F));
        es_info.push((PID_VIDEO & 0xFF) as u8);
        es_info.extend_from_slice(&[0xF0, 0x00]);
        for (idx, tr) in aac_tracks.iter().enumerate() {
            let pid = PID_AUDIO_BASE + idx as u16;
            es_info.push(0x0F); // ADTS AAC
            es_info.push(0xE0 | ((pid >> 8) as u8 & 0x1F));
            es_info.push((pid & 0xFF) as u8);
            es_info.extend_from_slice(&[
                0xF0,
                0x06,
                0x0A,
                0x04,
                tr.language[0],
                tr.language[1],
                tr.language[2],
                0x00,
            ]);
        }
        let section_len = (9 + es_info.len() + 4) as u16;
        let mut pmt = vec![
            0x02,
            0xB0 | ((section_len >> 8) as u8 & 0x0F),
            (section_len & 0xFF) as u8,
            0x00,
            0x01,
            0xC1,
            0x00,
            0x00,
            0xE0 | ((PID_VIDEO >> 8) as u8 & 0x1F),
            (PID_VIDEO & 0xFF) as u8,
            0xF0,
            0x00,
        ];
        pmt.extend_from_slice(&es_info);
        pmt.extend_from_slice(&mpeg2_crc32(&pmt).to_be_bytes());
        if pmt.len() > 183 {
            return Err("Transport PMT exceeds single section payload".into());
        }
        let mut pmt_pkt = [0xFFu8; 188];
        pmt_pkt[0] = 0x47;
        pmt_pkt[1] = 0x40 | ((PID_PMT >> 8) as u8 & 0x1F);
        pmt_pkt[2] = (PID_PMT & 0xFF) as u8;
        pmt_pkt[3] = 0x10 | (*cc_pmt & 0x0F);
        *cc_pmt = (*cc_pmt + 1) & 0x0F;
        pmt_pkt[4] = 0x00;
        pmt_pkt[5..5 + pmt.len()].copy_from_slice(&pmt);
        emit(&pmt_pkt)
    };

    let packetize = |emit: &mut dyn FnMut(&[u8; 188]) -> R<()>,
                     pid: u16,
                     cc: &mut u8,
                     random_access: bool,
                     pcr_90k: Option<u64>,
                     pes: &[u8]|
     -> R<()> {
        let mut cursor = 0usize;
        let mut first = true;
        while cursor < pes.len() {
            let mut pkt = [0xFFu8; 188];
            pkt[0] = 0x47;
            pkt[1] = (if first { 0x40 } else { 0x00 }) | ((pid >> 8) as u8 & 0x1F);
            pkt[2] = (pid & 0xFF) as u8;
            let min_adapt = if first && pcr_90k.is_some() {
                8
            } else if first && random_access {
                2
            } else {
                0
            };
            let remain = pes.len() - cursor;
            let max_payload = 184 - min_adapt;
            let (adapt_total, take) = if remain >= max_payload {
                (min_adapt, max_payload)
            } else {
                ((184 - remain).max(min_adapt), remain)
            };
            pkt[3] = (if adapt_total > 0 { 0x30 } else { 0x10 }) | (*cc & 0x0F);
            *cc = (*cc + 1) & 0x0F;
            if adapt_total > 0 {
                let adapt_len = (adapt_total - 1) as u8;
                pkt[4] = adapt_len;
                if adapt_len >= 1 {
                    let mut flags = 0u8;
                    if first && random_access {
                        flags |= 0x40;
                    }
                    if first && pcr_90k.is_some() && adapt_len >= 7 {
                        flags |= 0x10;
                    }
                    pkt[5] = flags;
                    if (flags & 0x10) != 0 {
                        let base = pcr_90k.unwrap_or(0) & 0x1_FFFF_FFFF;
                        pkt[6] = ((base >> 25) & 0xFF) as u8;
                        pkt[7] = ((base >> 17) & 0xFF) as u8;
                        pkt[8] = ((base >> 9) & 0xFF) as u8;
                        pkt[9] = ((base >> 1) & 0xFF) as u8;
                        pkt[10] = (((base & 1) as u8) << 7) | 0x7E;
                        pkt[11] = 0x00;
                    }
                }
            }
            let start = 4 + adapt_total;
            pkt[start..start + take].copy_from_slice(&pes[cursor..cursor + take]);
            emit(&pkt)?;
            cursor += take;
            first = false;
        }
        Ok(())
    };

    enum TsEvent<'a> {
        Video {
            pts_90k: u64,
            keyframe: bool,
            avcc_sample: &'a [u8],
        },
        Audio {
            pts_90k: u64,
            track_idx: usize,
            raw_aac: &'a [u8],
        },
    }
    let mut events = Vec::new();
    for (sample, keyframe, pts_us) in &video_frames {
        events.push((
            (*pts_us).saturating_mul(90) / 1_000,
            0usize,
            TsEvent::Video {
                pts_90k: (*pts_us).saturating_mul(90) / 1_000,
                keyframe: *keyframe,
                avcc_sample: sample.as_slice(),
            },
        ));
    }
    for (t_idx, tr) in aac_tracks.iter().enumerate() {
        let mut ticks = 0u64;
        for (sample, dur) in &tr.frames {
            let pts_90k =
                (ticks as u128 * 90_000 / u128::from(tr.sample_rate.max(1))) as u64;
            events.push((
                pts_90k,
                1 + t_idx,
                TsEvent::Audio {
                    pts_90k,
                    track_idx: t_idx,
                    raw_aac: sample.as_slice(),
                },
            ));
            ticks += u64::from(*dur);
        }
    }
    events.sort_by_key(|&(pts, order, _)| (pts, order));

    emit_psi(&mut emit_raw_packet, &mut cc_pat, &mut cc_pmt)?;
    for (_, _, event) in events {
        match event {
            TsEvent::Video {
                pts_90k,
                keyframe,
                avcc_sample,
            } => {
                if keyframe {
                    emit_psi(&mut emit_raw_packet, &mut cc_pat, &mut cc_pmt)?;
                }
                let mut annex_b = Vec::with_capacity(avcc_sample.len() + 128);
                annex_b.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
                if keyframe {
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(&sps);
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(&pps);
                }
                let mut pos = 0usize;
                while pos + 4 <= avcc_sample.len() {
                    let nalu_len = u32::from_be_bytes([
                        avcc_sample[pos],
                        avcc_sample[pos + 1],
                        avcc_sample[pos + 2],
                        avcc_sample[pos + 3],
                    ]) as usize;
                    pos += 4;
                    if pos + nalu_len > avcc_sample.len() {
                        break;
                    }
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(&avcc_sample[pos..pos + nalu_len]);
                    pos += nalu_len;
                }
                let pes = build_ts_pes(0xE0, pts_90k, &annex_b, true);
                packetize(
                    &mut emit_raw_packet,
                    PID_VIDEO,
                    &mut cc_video,
                    keyframe,
                    Some(pts_90k),
                    &pes,
                )?;
            }
            TsEvent::Audio {
                pts_90k,
                track_idx,
                raw_aac,
            } => {
                let tr = &aac_tracks[track_idx];
                let sr_idx = adts_rate_index(tr.sample_rate);
                let ch = tr.channels.clamp(1, 7) as u8;
                let frame_len = (7 + raw_aac.len()) as u16;
                let mut adts = Vec::with_capacity(7 + raw_aac.len());
                adts.push(0xFF);
                adts.push(0xF1);
                adts.push((1u8 << 6) | ((sr_idx & 0x0F) << 2) | ((ch >> 2) & 0x01));
                adts.push(((ch & 0x03) << 6) | ((frame_len >> 11) as u8 & 0x03));
                adts.push(((frame_len >> 3) & 0xFF) as u8);
                adts.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
                adts.push(0xFC);
                adts.extend_from_slice(raw_aac);
                let stream_id = 0xC0u8.saturating_add((track_idx as u8).min(31));
                let pes = build_ts_pes(stream_id, pts_90k, &adts, false);
                packetize(
                    &mut emit_raw_packet,
                    PID_AUDIO_BASE + track_idx as u16,
                    &mut cc_audio[track_idx],
                    true,
                    None,
                    &pes,
                )?;
            }
        }
    }
    file.sync_data().map_err(|e| e.to_string())?;
    Ok(aac_tracks.len())
}

fn write_flv_tag(file: &mut fs::File, tag_type: u8, ts_ms: u32, payload: &[u8]) -> R<()> {
    let size = u32::try_from(payload.len()).map_err(|_| "FLV tag exceeds 32-bit size")?;
    let mut hdr = [0u8; 11];
    hdr[0] = tag_type;
    hdr[1] = ((size >> 16) & 0xFF) as u8;
    hdr[2] = ((size >> 8) & 0xFF) as u8;
    hdr[3] = (size & 0xFF) as u8;
    hdr[4] = ((ts_ms >> 16) & 0xFF) as u8;
    hdr[5] = ((ts_ms >> 8) & 0xFF) as u8;
    hdr[6] = (ts_ms & 0xFF) as u8;
    hdr[7] = ((ts_ms >> 24) & 0xFF) as u8;
    file.write_all(&hdr).map_err(|e| e.to_string())?;
    file.write_all(payload).map_err(|e| e.to_string())?;
    file.write_all(&(11 + size).to_be_bytes())
        .map_err(|e| e.to_string())
}

fn amf0_key(out: &mut Vec<u8>, key: &str) {
    out.extend_from_slice(&(key.len() as u16).to_be_bytes());
    out.extend_from_slice(key.as_bytes());
}

fn amf0_num_prop(out: &mut Vec<u8>, key: &str, v: f64) {
    amf0_key(out, key);
    out.push(0x00);
    out.extend_from_slice(&v.to_be_bytes());
}

fn write_flv_container(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
    compressed: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<usize> {
    let aac_tracks = prepare_aac_tracks(clip, bitrate_kbps, compressed)?;
    let (avcc, _, _, video_frames) = encode_h264_clip(clip, fps, bitrate_kbps, 25)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;

    let primary_audio = aac_tracks.first();
    let has_audio = primary_audio.is_some();
    let flags: u8 = 0x01 | if has_audio { 0x04 } else { 0x00 };
    file.write_all(&[b'F', b'L', b'V', 0x01, flags, 0, 0, 0, 9])
        .map_err(|e| e.to_string())?;
    file.write_all(&0u32.to_be_bytes())
        .map_err(|e| e.to_string())?;

    let mut meta = Vec::new();
    meta.push(0x02);
    amf0_key(&mut meta, "onMetaData");
    meta.push(0x08);
    let prop_count: u32 = if has_audio { 8 } else { 5 };
    meta.extend_from_slice(&prop_count.to_be_bytes());
    amf0_key(&mut meta, "duration");
    meta.push(0x00);
    let duration_rel = meta.len();
    meta.extend_from_slice(&0.0f64.to_be_bytes());
    amf0_num_prop(&mut meta, "width", clip.width as f64);
    amf0_num_prop(&mut meta, "height", clip.height as f64);
    amf0_num_prop(
        &mut meta,
        "framerate",
        f64::from(clip.fps.0) / f64::from(clip.fps.1.max(1)),
    );
    amf0_num_prop(&mut meta, "videocodecid", 7.0);
    if let Some(tr) = primary_audio {
        amf0_num_prop(&mut meta, "audiocodecid", 10.0);
        amf0_num_prop(&mut meta, "audiosamplerate", f64::from(tr.sample_rate));
        amf0_key(&mut meta, "stereo");
        meta.push(0x01);
        meta.push(u8::from(tr.channels >= 2));
    }
    meta.extend_from_slice(&[0x00, 0x00, 0x09]);
    let duration_pos = 13 + 11 + duration_rel as u64;
    write_flv_tag(&mut file, 0x12, 0, &meta)?;

    let mut v_seq = Vec::with_capacity(5 + avcc.len());
    v_seq.extend_from_slice(&[0x17, 0x00, 0x00, 0x00, 0x00]);
    v_seq.extend_from_slice(&avcc);
    write_flv_tag(&mut file, 0x09, 0, &v_seq)?;

    if let Some(tr) = primary_audio {
        let mut a_seq = vec![0xAF, 0x00];
        a_seq.extend_from_slice(&tr.asc);
        write_flv_tag(&mut file, 0x08, 0, &a_seq)?;
    }

    let mut events: Vec<(u32, u8, bool, &[u8])> = Vec::new();
    for (sample, keyframe, pts_us) in &video_frames {
        events.push(((*pts_us / 1_000) as u32, 0x09, *keyframe, sample.as_slice()));
    }
    if let Some(tr) = primary_audio {
        let mut ticks = 0u64;
        for (sample, dur) in &tr.frames {
            let pts_ms = (ticks as u128 * 1_000 / u128::from(tr.sample_rate.max(1))) as u32;
            events.push((pts_ms, 0x08, true, sample.as_slice()));
            ticks += u64::from(*dur);
        }
    }
    events.sort_by_key(|&(pts_ms, tag, _, _)| (pts_ms, if tag == 0x09 { 0 } else { 1 }));

    for (pts_ms, tag, keyframe, payload) in events {
        if tag == 0x09 {
            let mut body = Vec::with_capacity(5 + payload.len());
            body.push(if keyframe { 0x17 } else { 0x27 });
            body.push(0x01);
            body.extend_from_slice(&[0x00, 0x00, 0x00]);
            body.extend_from_slice(payload);
            write_flv_tag(&mut file, 0x09, pts_ms, &body)?;
        } else {
            let mut body = Vec::with_capacity(2 + payload.len());
            body.extend_from_slice(&[0xAF, 0x01]);
            body.extend_from_slice(payload);
            write_flv_tag(&mut file, 0x08, pts_ms, &body)?;
        }
    }

    let duration_sec =
        clip.frames.len() as f64 * f64::from(clip.fps.1) / f64::from(clip.fps.0.max(1));
    file.seek(SeekFrom::Start(duration_pos))
        .map_err(|e| e.to_string())?;
    file.write_all(&duration_sec.max(0.001).to_be_bytes())
        .map_err(|e| e.to_string())?;
    file.sync_data().map_err(|e| e.to_string())?;
    Ok(usize::from(has_audio))
}

fn avi_chunk(tag: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let size = u32::try_from(body.len()).map_err(|_| "AVI chunk exceeds 32-bit size")?;
    let mut out = Vec::with_capacity(8 + body.len() + (body.len() & 1));
    out.extend_from_slice(tag);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(body);
    if (body.len() & 1) != 0 {
        out.push(0);
    }
    Ok(out)
}

fn avi_list(kind: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let mut full = Vec::with_capacity(4 + body.len());
    full.extend_from_slice(kind);
    full.extend_from_slice(body);
    avi_chunk(b"LIST", &full)
}

fn write_avi_container(
    path: &Path,
    clip: &crate::footage::Clip,
    fps: u32,
    bitrate_kbps: u32,
) -> R<usize> {
    let (avcc, _, _, video_frames) = encode_h264_clip(clip, fps, bitrate_kbps, 25)?;
    for sound in &clip.audio {
        if sound.channels == 0
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
            || sound.samples.iter().any(|s| !s.is_finite())
        {
            return Err("Invalid PCM soundtrack for AVI container".into());
        }
    }
    let audio_pcm_bytes: Vec<Vec<u8>> = clip
        .audio
        .iter()
        .map(|sound| {
            let mut bytes = Vec::with_capacity(sound.samples.len() * 2);
            for &s in &sound.samples {
                let sample = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            bytes
        })
        .collect();

    let total_streams = 1 + clip.audio.len();
    let us_per_frame =
        (1_000_000u64 * u64::from(clip.fps.1) / u64::from(clip.fps.0.max(1))) as u32;
    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&us_per_frame.to_le_bytes());
    avih[12..16].copy_from_slice(&0x0000_0110u32.to_le_bytes()); // AVIF_HASINDEX | AVIF_ISINTERLEAVED
    avih[16..20].copy_from_slice(&(video_frames.len() as u32).to_le_bytes());
    avih[24..28].copy_from_slice(&(total_streams as u32).to_le_bytes());
    avih[32..36].copy_from_slice(&(clip.width as u32).to_le_bytes());
    avih[36..40].copy_from_slice(&(clip.height as u32).to_le_bytes());

    let mut hdrl_body = avi_chunk(b"avih", &avih)?;

    // Video stream list (stream 0, AVCC H.264)
    let mut v_strh = vec![0u8; 56];
    v_strh[0..4].copy_from_slice(b"vids");
    v_strh[4..8].copy_from_slice(b"avc1");
    v_strh[20..24].copy_from_slice(&clip.fps.1.to_le_bytes());
    v_strh[24..28].copy_from_slice(&clip.fps.0.to_le_bytes());
    v_strh[32..36].copy_from_slice(&(video_frames.len() as u32).to_le_bytes());
    let mut v_strf = vec![0u8; 40 + avcc.len()];
    v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    v_strf[4..8].copy_from_slice(&(clip.width as u32).to_le_bytes());
    v_strf[8..12].copy_from_slice(&(clip.height as u32).to_le_bytes());
    v_strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    v_strf[14..16].copy_from_slice(&24u16.to_le_bytes());
    v_strf[16..20].copy_from_slice(b"avc1");
    v_strf[40..].copy_from_slice(&avcc);
    let mut v_strl = avi_chunk(b"strh", &v_strh)?;
    v_strl.extend_from_slice(&avi_chunk(b"strf", &v_strf)?);
    hdrl_body.extend_from_slice(&avi_list(b"strl", &v_strl)?);

    // Audio stream lists (streams 1..=N, 16-bit LE PCM)
    for (sound, pcm) in clip.audio.iter().zip(&audio_pcm_bytes) {
        let block_align = (sound.channels * 2) as u16;
        let sample_frames = (pcm.len() / usize::from(block_align)) as u32;
        let mut a_strh = vec![0u8; 56];
        a_strh[0..4].copy_from_slice(b"auds");
        a_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        a_strh[24..28].copy_from_slice(&sound.sample_rate.to_le_bytes());
        a_strh[32..36].copy_from_slice(&sample_frames.to_le_bytes());
        a_strh[44..48].copy_from_slice(&u32::from(block_align).to_le_bytes());
        let mut a_strf = vec![0u8; 18];
        a_strf[0..2].copy_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        a_strf[2..4].copy_from_slice(&(sound.channels as u16).to_le_bytes());
        a_strf[4..8].copy_from_slice(&sound.sample_rate.to_le_bytes());
        let avg_bps = sound.sample_rate.saturating_mul(u32::from(block_align));
        a_strf[8..12].copy_from_slice(&avg_bps.to_le_bytes());
        a_strf[12..14].copy_from_slice(&block_align.to_le_bytes());
        a_strf[14..16].copy_from_slice(&16u16.to_le_bytes());
        let mut a_strl = avi_chunk(b"strh", &a_strh)?;
        a_strl.extend_from_slice(&avi_chunk(b"strf", &a_strf)?);
        hdrl_body.extend_from_slice(&avi_list(b"strl", &a_strl)?);
    }

    let hdrl = avi_list(b"hdrl", &hdrl_body)?;
    let mut movi_body = Vec::new();
    let mut idx1_body = Vec::new();
    let mut audio_offsets = vec![0usize; clip.audio.len()];

    for (frame_idx, (sample, keyframe, _)) in video_frames.iter().enumerate() {
        let rel_offset = (4 + movi_body.len()) as u32;
        let chunk = avi_chunk(b"00dc", sample)?;
        movi_body.extend_from_slice(&chunk);
        idx1_body.extend_from_slice(b"00dc");
        idx1_body.extend_from_slice(&(if *keyframe { 0x10u32 } else { 0u32 }).to_le_bytes());
        idx1_body.extend_from_slice(&rel_offset.to_le_bytes());
        idx1_body.extend_from_slice(&(sample.len() as u32).to_le_bytes());

        for (a_idx, (sound, pcm)) in clip.audio.iter().zip(&audio_pcm_bytes).enumerate() {
            let block_align = sound.channels * 2;
            let end_byte = if frame_idx + 1 == video_frames.len() {
                pcm.len()
            } else {
                let target_frames = ((frame_idx as u128 + 1)
                    * u128::from(sound.sample_rate)
                    * u128::from(clip.fps.1)
                    / u128::from(clip.fps.0.max(1))) as usize;
                (target_frames * block_align).min(pcm.len())
            };
            if end_byte > audio_offsets[a_idx] {
                let slice = &pcm[audio_offsets[a_idx]..end_byte];
                audio_offsets[a_idx] = end_byte;
                let stream_num = a_idx + 1;
                let tag = [
                    b'0' + ((stream_num / 10) % 10) as u8,
                    b'0' + (stream_num % 10) as u8,
                    b'w',
                    b'b',
                ];
                let rel_offset = (4 + movi_body.len()) as u32;
                let chunk = avi_chunk(&tag, slice)?;
                movi_body.extend_from_slice(&chunk);
                idx1_body.extend_from_slice(&tag);
                idx1_body.extend_from_slice(&0x10u32.to_le_bytes());
                idx1_body.extend_from_slice(&rel_offset.to_le_bytes());
                idx1_body.extend_from_slice(&(slice.len() as u32).to_le_bytes());
            }
        }
    }

    let movi = avi_list(b"movi", &movi_body)?;
    let idx1 = avi_chunk(b"idx1", &idx1_body)?;
    let riff_payload_len = u32::try_from(4 + hdrl.len() + movi.len() + idx1.len())
        .map_err(|_| "AVI file exceeds 4 GiB RIFF limit")?;

    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(b"RIFF").map_err(|e| e.to_string())?;
    file.write_all(&riff_payload_len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    file.write_all(b"AVI ").map_err(|e| e.to_string())?;
    file.write_all(&hdrl).map_err(|e| e.to_string())?;
    file.write_all(&movi).map_err(|e| e.to_string())?;
    file.write_all(&idx1).map_err(|e| e.to_string())?;
    file.sync_data().map_err(|e| e.to_string())?;
    Ok(clip.audio.len())
}
fn interchange(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let original = crate::media_pipeline::mp4::read_tracks(source)?;
    let videos: Vec<_> = original
        .iter()
        .filter(|t| t.is_video() && !t.sizes.is_empty())
        .collect();
    if videos.is_empty() {
        return Err("MP4 has no video frames".into());
    }
    let input = fs::read(source).map_err(|e| e.to_string())?;
    let mut changed = input.clone();
    if x.get("horizontal").is_some() || x.get("vertical").is_some() {
        let ratio = crate::interchange_atoms::PixelAspectRatio {
            h_spacing: integer(x, "horizontal", 1)?,
            v_spacing: integer(x, "vertical", 1)?,
        };
        // The interchange stream carries version and flags. Inside a video
        // sample entry pasp is a plain box with just the two spacing fields.
        let interchange = crate::interchange_atoms::write_pixel_aspect_ratio(&ratio)?;
        let mut atom = 16u32.to_be_bytes().to_vec();
        atom.extend_from_slice(&interchange[4..8]);
        atom.extend_from_slice(&interchange[12..]);
        changed = replace_atom(&changed, &atom, b"pasp")?;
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
        let aperture = crate::interchange_atoms::CleanAperture {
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
        };
        let crop = crate::interchange_atoms::write_clean_aperture(&aperture)?;
        changed = replace_atom(&changed, &crop, b"clap")?;
    }
    if let Some(colour) = x.get("colour").and_then(Value::as_str) {
        let metadata = match colour {
            "bt709" => crate::interchange_atoms::ColourMetadata::bt709(),
            "bt2020_sdr" => crate::interchange_atoms::ColourMetadata::bt2020_sdr(),
            "bt2020_pq" => crate::interchange_atoms::ColourMetadata::bt2020_pq(),
            "bt2020_hlg" => crate::interchange_atoms::ColourMetadata::bt2020_hlg(),
            _ => return Err("Unknown colour metadata".into()),
        };
        let full = crate::interchange_atoms::write_colour_metadata(&metadata)?;
        let mut plain = (full.len() as u32 - 4).to_be_bytes().to_vec();
        plain.extend_from_slice(&full[4..8]);
        plain.extend_from_slice(&full[12..]);
        changed = replace_atom(&changed, &plain, b"colr")?;
    }
    if x.get("fields").is_some() || x.get("field_detail").is_some() {
        let fields = u8::try_from(integer(x, "fields", 1)?).map_err(|_| "Invalid fields")?;
        let detail =
            u8::try_from(integer(x, "field_detail", 0)?).map_err(|_| "Invalid field_detail")?;
        let atom =
            crate::interchange_atoms::write_field_order(&crate::interchange_atoms::FieldOrder {
                fields,
                detail,
            })?;
        changed = replace_atom(&changed, &atom, b"fiel")?;
    }
    if let Some(value) = x.get("timecode") {
        use crate::interchange_atoms::{FrameRate, Timecode, TimecodeDescription};
        let rate = match value
            .get("rate")
            .and_then(Value::as_str)
            .ok_or("Missing timecode rate")?
        {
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
        let description = TimecodeDescription {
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
        };
        changed = replace_user_atom(
            &changed,
            &crate::interchange_atoms::write_timecode_description(&description)?,
            b"tmcd",
        )?;
    }
    if let Some(values) = x.get("chapters").and_then(Value::as_array) {
        use crate::interchange_atoms::{Chapter, ChapterTrack};
        let chapters = values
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
        changed = replace_user_atom(
            &changed,
            &crate::interchange_atoms::write_chpl(&chapters)?,
            b"chpl",
        )?;
        if let Some(duration) = x.get("chapter_duration_ms").and_then(Value::as_u64) {
            changed = replace_user_atom(
                &changed,
                &crate::interchange_atoms::write_chapter_track(&ChapterTrack {
                    chapters,
                    duration_ms: duration,
                })?,
                b"ctra",
            )?;
        }
    }
    if let Some(name) = x.get("track_name").and_then(Value::as_str) {
        let item = crate::interchange_atoms::write_track_name(name)?;
        changed = replace_user_atom(&changed, &item, b"\xa9nam")?;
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
        return Err("Aspect edit changed sample tables or data".into());
    }
    let frames: usize = checked
        .iter()
        .filter(|t| t.is_video())
        .map(|t| t.sizes.len())
        .sum();
    let mut atoms = serde_json::Map::new();
    if let Some(atom) = video_atom(&changed, b"pasp")? {
        let full = plain_as_full(atom)?;
        let read = crate::interchange_atoms::parse_pixel_aspect_ratio(&full)?;
        atoms.insert(
            "pixel_aspect_ratio".into(),
            json!({"horizontal":read.h_spacing,"vertical":read.v_spacing}),
        );
    }
    if let Some(atom) = video_atom(&changed, b"clap")? {
        let read = crate::interchange_atoms::parse_clean_aperture(atom)?;
        atoms.insert("clean_aperture".into(),json!({"width":[read.width.0,read.width.1],"height":[read.height.0,read.height.1],"horizontal_offset":[read.horizontal_offset.0,read.horizontal_offset.1],"vertical_offset":[read.vertical_offset.0,read.vertical_offset.1]}));
    }
    if let Some(atom) = video_atom(&changed, b"colr")? {
        let full = plain_as_full(atom)?;
        let read = crate::interchange_atoms::parse_colour_metadata(&full)?;
        atoms.insert("colour".into(),json!({"primaries":format!("{:?}",read.primaries),"transfer":format!("{:?}",read.transfer),"matrix":format!("{:?}",read.matrix),"full_range":read.full_range}));
    }
    if let Some(atom) = video_atom(&changed, b"fiel")? {
        let read = crate::interchange_atoms::parse_field_order(atom)?;
        atoms.insert(
            "field_order".into(),
            json!({"fields":read.fields,"detail":read.detail}),
        );
    }
    if let Some(atom) = user_atom(&changed, &[*b"udta", *b"tmcd"])? {
        let read = crate::interchange_atoms::parse_timecode_description(atom)?;
        atoms.insert("timecode".into(),json!({"hours":read.timecode.hours,"minutes":read.timecode.minutes,"seconds":read.timecode.seconds,"frames":read.timecode.frames,"drop_frame":read.timecode.drop_frame,"rate":read.rate.label()}));
    }
    if let Some(atom) = user_atom(&changed, &[*b"udta", *b"chpl"])? {
        let read = crate::interchange_atoms::parse_chpl(atom)?;
        atoms.insert(
            "chapters".into(),
            json!(read
                .iter()
                .map(|c| json!({"start_ms":c.start_ms,"label":c.label}))
                .collect::<Vec<_>>()),
        );
    }
    if let Some(atom) = user_atom(&changed, &[*b"udta", *b"ctra"])? {
        let read = crate::interchange_atoms::parse_chapter_track(atom)?;
        atoms.insert("chapter_track".into(),json!({"duration_ms":read.duration_ms,"chapters":read.chapters.iter().map(|c|json!({"start_ms":c.start_ms,"label":c.label})).collect::<Vec<_>>()}));
    }
    if let Some(atom) = user_atom(&changed, &[*b"udta", *b"meta", *b"ilst", *b"\xa9nam"])? {
        atoms.insert(
            "track_name".into(),
            json!(crate::interchange_atoms::parse_track_name(atom)?),
        );
    }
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
    Ok(
        json!({"output":output,"horizontal":horizontal,"vertical":vertical,"bytes_written":changed.len(),"frames":frames,"atoms":atoms}),
    )
}
fn plain_as_full(atom: &[u8]) -> R<Vec<u8>> {
    let len = u32::try_from(atom.len() + 4).map_err(|_| "MP4 atom too large")?;
    if atom.len() < 8 {
        return Err("Invalid MP4 atom".into());
    }
    let mut full = len.to_be_bytes().to_vec();
    full.extend_from_slice(&atom[4..8]);
    full.extend_from_slice(&[0; 4]);
    full.extend_from_slice(&atom[8..]);
    Ok(full)
}
fn video_atom<'a>(bytes: &'a [u8], tag: &[u8; 4]) -> R<Option<&'a [u8]>> {
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4 box")?,
        ) as usize;
        if size < 8 || at + size > bytes.len() {
            return Err("Invalid MP4 top-level box".into());
        }
        if &bytes[at + 4..at + 8] == b"moov" {
            if let Some((position, _, length)) =
                locate_atom(bytes, at + 8, at + size, vec![at], tag, false, false)?
            {
                if length > 0 {
                    return Ok(Some(&bytes[position..position + length]));
                }
            }
        }
        at += size;
    }
    Ok(None)
}
fn replace_user_atom(input: &[u8], atom: &[u8], tag: &[u8; 4]) -> R<Vec<u8>> {
    let path: Vec<[u8; 4]> = if tag == b"\xa9nam" {
        vec![*b"udta", *b"meta", *b"ilst", *tag]
    } else {
        vec![*b"udta", *tag]
    };
    let mut at = 0;
    while at + 8 <= input.len() {
        let size = u32::from_be_bytes(
            input[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4 box")?,
        ) as usize;
        if size < 8 || at + size > input.len() {
            return Err("Invalid MP4 top-level box".into());
        }
        if &input[at + 4..at + 8] == b"moov" {
            let first = replace_child_box(&input[at..at + size], &path, atom)?;
            let delta = i32::try_from(first.len() as i64 - size as i64)
                .map_err(|_| "MP4 metadata exceeds box range")?;
            let mut adjusted = input.to_vec();
            adjust_offsets(&mut adjusted, at + 8, at + size, at + size, delta)?;
            let next = replace_child_box(&adjusted[at..at + size], &path, atom)?;
            adjusted.splice(at..at + size, next);
            return Ok(adjusted);
        }
        at += size;
    }
    Err("MP4 contains no movie box".into())
}
fn child_box<'a>(parent: &'a [u8], tag: &[u8; 4]) -> R<Option<&'a [u8]>> {
    if parent.len() < 8 {
        return Err("Invalid MP4 box".into());
    }
    let mut at = if &parent[4..8] == b"meta" { 12 } else { 8 };
    while at + 8 <= parent.len() {
        let size = u32::from_be_bytes(
            parent[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4 box")?,
        ) as usize;
        if size < 8 || at + size > parent.len() {
            return Err("Invalid MP4 child".into());
        }
        if &parent[at + 4..at + 8] == tag {
            return Ok(Some(&parent[at..at + size]));
        }
        at += size;
    }
    if at != parent.len() {
        return Err("Invalid MP4 trailing bytes".into());
    }
    Ok(None)
}
fn user_atom<'a>(bytes: &'a [u8], path: &[[u8; 4]]) -> R<Option<&'a [u8]>> {
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4 box")?,
        ) as usize;
        if size < 8 || at + size > bytes.len() {
            return Err("Invalid MP4 top-level box".into());
        }
        if &bytes[at + 4..at + 8] == b"moov" {
            let mut current = &bytes[at..at + size];
            for tag in path {
                match child_box(current, tag)? {
                    Some(child) => current = child,
                    None => return Ok(None),
                }
            }
            return Ok(Some(current));
        }
        at += size;
    }
    Ok(None)
}
fn replace_child_box(parent: &[u8], path: &[[u8; 4]], atom: &[u8]) -> R<Vec<u8>> {
    if path.is_empty() {
        return Ok(atom.to_vec());
    }
    if parent.len() < 8 {
        return Err("Invalid MP4 parent box".into());
    }
    let header = if &parent[4..8] == b"meta" { 12 } else { 8 };
    if parent.len() < header {
        return Err("Invalid MP4 metadata box".into());
    }
    let mut out = parent[..header].to_vec();
    let mut at = header;
    let mut found = false;
    while at + 8 <= parent.len() {
        let size = u32::from_be_bytes(
            parent[at..at + 4]
                .try_into()
                .map_err(|_| "Invalid MP4 child")?,
        ) as usize;
        if size < 8 || at + size > parent.len() {
            return Err("Invalid MP4 child size".into());
        }
        if !found && parent[at + 4..at + 8] == path[0] {
            let replacement = if path.len() == 1 {
                atom.to_vec()
            } else {
                replace_child_box(&parent[at..at + size], &path[1..], atom)?
            };
            out.extend_from_slice(&replacement);
            found = true;
        } else {
            out.extend_from_slice(&parent[at..at + size]);
        }
        at += size;
    }
    if at != parent.len() {
        return Err("Invalid trailing MP4 child".into());
    }
    if !found {
        if path.len() == 1 {
            out.extend_from_slice(atom);
        } else {
            let mut child = vec![0u8; 8];
            child[4..8].copy_from_slice(&path[0]);
            if path[0] == *b"meta" {
                child.extend_from_slice(&[0; 4]);
                let mut handler = 33u32.to_be_bytes().to_vec();
                handler.extend_from_slice(b"hdlr");
                handler.extend_from_slice(&[0; 8]);
                handler.extend_from_slice(b"mdir");
                handler.extend_from_slice(&[0; 13]);
                child.extend_from_slice(&handler);
            }
            out.extend_from_slice(&replace_child_box(&child, &path[1..], atom)?);
        }
    }
    let size = u32::try_from(out.len()).map_err(|_| "MP4 metadata box too large")?;
    out[..4].copy_from_slice(&size.to_be_bytes());
    Ok(out)
}
// Insert within the video sample entry, widening its ancestor boxes and sample offsets.
fn replace_atom(input: &[u8], atom: &[u8], tag: &[u8; 4]) -> R<Vec<u8>> {
    let mut out = input.to_vec();
    let mut pos = 0;
    while pos + 8 <= out.len() {
        let size =
            u32::from_be_bytes(out[pos..pos + 4].try_into().map_err(|_| "Invalid box")?) as usize;
        if size < 8 || pos + size > out.len() {
            return Err(format!("Invalid top-level MP4 box at {pos}, size {size}"));
        }
        if &out[pos + 4..pos + 8] == b"moov" {
            if let Some((at, ancestors, existing)) =
                locate_atom(&out, pos + 8, pos + size, vec![pos], tag, false, true)?
            {
                if atom.len() < 8 {
                    return Err("Invalid sample entry atom".into());
                }
                let delta = atom.len() as i32 - existing as i32;
                // Traverse before resizing the original boxes.
                adjust_offsets(&mut out, pos + 8, pos + size, at, delta)?;
                for &parent in &ancestors {
                    let old = u32::from_be_bytes(
                        out[parent..parent + 4]
                            .try_into()
                            .map_err(|_| "Invalid box")?,
                    );
                    let new = old
                        .checked_add_signed(delta)
                        .ok_or("MP4 box size overflow")?;
                    out[parent..parent + 4].copy_from_slice(&new.to_be_bytes());
                }
                out.splice(at..at + existing, atom.iter().copied());
                return Ok(out);
            }
        }
        pos += size
    }
    Err("MP4 contains no video sample entry".into())
}
fn locate_atom(
    bytes: &[u8],
    start: usize,
    end: usize,
    parents: Vec<usize>,
    sought: &[u8; 4],
    in_sample_entry: bool,
    insert_if_missing: bool,
) -> R<Option<(usize, Vec<usize>, usize)>> {
    let mut pos = start;
    while pos + 8 <= end {
        let size =
            u32::from_be_bytes(bytes[pos..pos + 4].try_into().map_err(|_| "Invalid box")?) as usize;
        if size < 8 || pos + size > end {
            return Err("Invalid nested MP4 box".into());
        }
        let tag = &bytes[pos + 4..pos + 8];
        if in_sample_entry && tag == sought {
            if size < 8 {
                return Err("Unsupported sample entry atom".into());
            }
            return Ok(Some((pos, parents, size)));
        }
        if tag == b"trak" || tag == b"mdia" || tag == b"minf" || tag == b"stbl" {
            let mut chain = parents.clone();
            chain.push(pos);
            if let Some(p) = locate_atom(
                bytes,
                pos + 8,
                pos + size,
                chain,
                sought,
                false,
                insert_if_missing,
            )? {
                return Ok(Some(p));
            }
        }
        if tag == b"stsd" && size >= 16 {
            let count = u32::from_be_bytes(
                bytes[pos + 12..pos + 16]
                    .try_into()
                    .map_err(|_| "Invalid stsd")?,
            ) as usize;
            let mut entry = pos + 16;
            for _ in 0..count {
                if entry + 8 > pos + size {
                    return Err("Invalid sample entry".into());
                }
                let n = u32::from_be_bytes(
                    bytes[entry..entry + 4]
                        .try_into()
                        .map_err(|_| "Invalid sample entry")?,
                ) as usize;
                if n < 8 || entry + n > pos + size {
                    return Err("Unsupported sample entry".into());
                }
                if !matches!(
                    &bytes[entry + 4..entry + 8],
                    b"avc1" | b"hvc1" | b"hev1" | b"av01"
                ) {
                    entry += n;
                    continue;
                }
                if n < 86 {
                    return Err("Truncated video sample entry".into());
                }
                let mut chain = parents.clone();
                chain.extend([pos, entry]);
                if let Some(p) = locate_atom(
                    bytes,
                    entry + 86,
                    entry + n,
                    chain.clone(),
                    sought,
                    true,
                    insert_if_missing,
                )? {
                    return Ok(Some(p));
                }
                if insert_if_missing {
                    return Ok(Some((entry + n, chain, 0)));
                }
                entry += n;
            }
        }
        pos += size
    }
    Ok(None)
}
fn adjust_offsets(bytes: &mut [u8], start: usize, end: usize, insert: usize, delta: i32) -> R<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let size =
            u32::from_be_bytes(bytes[pos..pos + 4].try_into().map_err(|_| "Invalid box")?) as usize;
        if size < 8 || pos + size > end {
            return Err(format!(
                "Invalid nested MP4 box at {pos}, size {size}, end {end}"
            ));
        }
        let tag: [u8; 4] = bytes[pos + 4..pos + 8]
            .try_into()
            .map_err(|_| "Invalid box")?;
        if tag == *b"stco" || tag == *b"co64" {
            if size < 16 {
                return Err("Invalid chunk offsets".into());
            }
            let count = u32::from_be_bytes(
                bytes[pos + 12..pos + 16]
                    .try_into()
                    .map_err(|_| "Invalid chunk offsets")?,
            ) as usize;
            let width = if tag == *b"stco" { 4 } else { 8 };
            if count
                .checked_mul(width)
                .and_then(|n| n.checked_add(16))
                .is_none_or(|n| n > size)
            {
                return Err("Invalid chunk offsets".into());
            }
            for i in 0..count {
                let at = pos + 16 + i * width;
                if width == 4 {
                    let old = u32::from_be_bytes(
                        bytes[at..at + 4].try_into().map_err(|_| "Invalid offset")?,
                    );
                    if (old as usize) >= insert {
                        bytes[at..at + 4].copy_from_slice(
                            &old.checked_add_signed(delta)
                                .ok_or("Chunk offset overflow")?
                                .to_be_bytes(),
                        )
                    }
                } else {
                    let old = u64::from_be_bytes(
                        bytes[at..at + 8].try_into().map_err(|_| "Invalid offset")?,
                    );
                    if old >= insert as u64 {
                        bytes[at..at + 8].copy_from_slice(
                            &old.checked_add_signed(i64::from(delta))
                                .ok_or("Chunk offset overflow")?
                                .to_be_bytes(),
                        )
                    }
                }
            }
        }
        if tag == *b"trak" || tag == *b"mdia" || tag == *b"minf" || tag == *b"stbl" {
            adjust_offsets(bytes, pos + 8, pos + size, insert, delta)?
        }
        pos += size;
    }
    Ok(())
}
