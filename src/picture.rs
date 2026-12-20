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
pub fn operation(name: &str, x: &Value) -> R<Value> {
    let (source, output) = paths(x)?;
    match name {
        "video_filters" => {
            let (w, h, rgb) = read_ppm(source)?;
            let mut f = crate::video_filters::Frame16::from_rgba8(w, h, &rgb_to_rgba(&rgb))?;
            let settings = crate::video_filters::SharpenSettings::new(
                number(x, "amount", 1.0)? as f32,
                integer(x, "radius", 1)?,
                number(x, "threshold", 0.0)? as f32,
            )?;
            crate::video_filters::Effect::Sharpen(settings).apply(&mut f)?;
            write_ppm(output, w, h, &rgba_to_rgb(&f.to_rgba8()))?;
            Ok(ppm_result(output, w, h))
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
            let template = crate::motion_graphics::Template::from_json(&x["template"])?;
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
    let changed = replace_pasp(&input, &atom)?;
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
fn replace_pasp(input: &[u8], atom: &[u8]) -> R<Vec<u8>> {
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
                locate_pasp(&out, pos + 8, pos + size, vec![pos])?
            {
                if atom.len() != 16 {
                    return Err("Invalid aspect atom".into());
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
fn locate_pasp(
    bytes: &[u8],
    start: usize,
    end: usize,
    parents: Vec<usize>,
) -> R<Option<(usize, Vec<usize>, usize)>> {
    let mut pos = start;
    while pos + 8 <= end {
        let size =
            u32::from_be_bytes(bytes[pos..pos + 4].try_into().map_err(|_| "Invalid box")?) as usize;
        if size < 8 || pos + size > end {
            return Err("Invalid nested MP4 box".into());
        }
        let tag = &bytes[pos + 4..pos + 8];
        if tag == b"pasp" {
            if !matches!(size, 16 | 20) {
                return Err("Unsupported aspect atom".into());
            }
            return Ok(Some((pos, parents, size)));
        }
        if tag == b"trak" || tag == b"mdia" || tag == b"minf" || tag == b"stbl" {
            let mut chain = parents.clone();
            chain.push(pos);
            if let Some(p) = locate_pasp(bytes, pos + 8, pos + size, chain)? {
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
                if let Some(p) = locate_pasp(bytes, entry + 86, entry + n, chain.clone())? {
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
