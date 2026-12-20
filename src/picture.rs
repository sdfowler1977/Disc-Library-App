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
    let (source, output) = paths(x)?;
    if name != "interchange_atoms" && source.extension().is_some_and(|e| e != "ppm") {
        return video_operation(name, source, output, x);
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
    let mut clip = crate::footage::read(source)?;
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
        "motion_graphics" => {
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
        _ => return Err(format!("Unknown picture operation: {name}")),
    }
    crate::footage::write(output, &clip, integer(x, "bitrate_kbps", 8000)?)?;
    Ok(
        json!({"output":output,"width":width,"height":height,"frames":count,"format":"video","audio_preserved":clip.audio.is_some()}),
    )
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
    let input = fs::read(source).map_err(|e| e.to_string())?;
    let mut changed = replace_atom(&input, &atom, b"pasp")?;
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
    Ok(
        json!({"output":output,"horizontal":ratio.h_spacing,"vertical":ratio.v_spacing,"bytes_written":changed.len(),"frames":frames}),
    )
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
                locate_atom(&out, pos + 8, pos + size, vec![pos], tag)?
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
) -> R<Option<(usize, Vec<usize>, usize)>> {
    let mut pos = start;
    while pos + 8 <= end {
        let size =
            u32::from_be_bytes(bytes[pos..pos + 4].try_into().map_err(|_| "Invalid box")?) as usize;
        if size < 8 || pos + size > end {
            return Err("Invalid nested MP4 box".into());
        }
        let tag = &bytes[pos + 4..pos + 8];
        if tag == sought {
            if size < 8 {
                return Err("Unsupported sample entry atom".into());
            }
            return Ok(Some((pos, parents, size)));
        }
        if tag == b"trak" || tag == b"mdia" || tag == b"minf" || tag == b"stbl" {
            let mut chain = parents.clone();
            chain.push(pos);
            if let Some(p) = locate_atom(bytes, pos + 8, pos + size, chain, sought)? {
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
                if let Some(p) = locate_atom(bytes, entry + 86, entry + n, chain.clone(), sought)? {
                    return Ok(Some(p));
                }
                return Ok(Some((entry + n, chain, 0)));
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
