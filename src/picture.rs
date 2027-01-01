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
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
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
/// The keying control set one request carries, checked against its ranges and
/// reserving any key-colour list through `policy` before allocating.
fn key_settings(
    x: &Value,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<(
    crate::chroma_key::Settings,
    Option<crate::memory_budget::DispatchLease>,
)> {
    let (settings, lease) =
        crate::chroma_key::Settings::from_json_with_policy_leased(x, policy)?;
    settings.validate()?;
    Ok((settings, lease))
}
/// Refuses parent-directory traversal and any existing regular file, directory
/// or symlink at the destination, so a keyed picture never lands on top of
/// work it did not write.
fn refuse_key_destination(path: &Path) -> R<()> {
    if path
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(format!(
            "The keyed picture destination {} carries a parent-directory step",
            path.display()
        ));
    }
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(format!(
            "The keyed picture destination {} already exists; existing files and symlinks are never overwritten",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!(
            "The keyed picture destination {} could not be checked: {error}",
            path.display()
        )),
    }
}
/// Reserve host memory for a picture operation under `policy` before allocating.
fn reserve_picture_memory(
    operation: &str,
    policy: &crate::memory_budget::BudgetPolicy,
    bytes: u64,
    what: &str,
) -> R<crate::memory_budget::DispatchLease> {
    crate::memory_budget::reserve_dispatch(policy, bytes, None).map_err(|err| {
        format!(
            "{operation} {what} requires {bytes} bytes under the {} memory policy: {err}",
            policy.mode.label()
        )
    })
}

/// Remove a newly created output file if an operation fails before completing.
struct OutputCleanup<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> OutputCleanup<'a> {
    fn new(path: &'a Path) -> Self {
        Self { path, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for OutputCleanup<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(self.path);
        }
    }
}

/// Read one whitespace-delimited PPM header token from a buffered stream,
/// skipping `#` comments, without reading the pixel payload into memory.
fn read_ppm_token_stream<Rd: std::io::Read>(
    reader: &mut std::io::BufReader<Rd>,
    offset: &mut u64,
) -> R<String> {
    use std::io::Read;
    let mut byte = [0u8; 1];
    let mut token = Vec::new();
    loop {
        if reader.read(&mut byte).map_err(|e| e.to_string())? == 0 {
            return Err("Truncated PPM header".into());
        }
        *offset += 1;
        let b = byte[0];
        if b == b'#' {
            loop {
                if reader.read(&mut byte).map_err(|e| e.to_string())? == 0 {
                    return Err("Truncated PPM header".into());
                }
                *offset += 1;
                if byte[0] == b'\n' {
                    break;
                }
            }
        } else if b.is_ascii_whitespace() {
            continue;
        } else {
            token.push(b);
            break;
        }
    }
    loop {
        if reader.read(&mut byte).map_err(|e| e.to_string())? == 0 {
            break;
        }
        *offset += 1;
        let b = byte[0];
        if b.is_ascii_whitespace() {
            break;
        }
        token.push(b);
        if token.len() > 64 {
            return Err("Invalid PPM header token".into());
        }
    }
    if token.is_empty() {
        return Err("Truncated PPM header".into());
    }
    String::from_utf8(token).map_err(|e| e.to_string())
}

/// Open a binary P6 PPM file and parse only its header (8-bit peak 255 or
/// 16-bit peak 65535), verifying the exact remaining pixel payload length
/// without loading the file into RAM.
fn open_ppm_stream_any_depth(path: &Path) -> R<(u32, u32, u8, std::io::BufReader<fs::File>)> {
    let file = fs::File::open(path)
        .map_err(|e| format!("The source at {} could not be read: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("The source at {} could not be read: {e}", path.display()))?
        .len();
    let mut reader = std::io::BufReader::new(file);
    let mut offset = 0u64;
    if read_ppm_token_stream(&mut reader, &mut offset)? != "P6" {
        return Err("Only binary P6 PPM is supported".into());
    }
    let w = read_ppm_token_stream(&mut reader, &mut offset)?
        .parse::<u32>()
        .map_err(|_| "Invalid width")?;
    let h = read_ppm_token_stream(&mut reader, &mut offset)?
        .parse::<u32>()
        .map_err(|_| "Invalid height")?;
    let maxval = read_ppm_token_stream(&mut reader, &mut offset)?;
    let (depth, bytes_per_sample) = match maxval.as_str() {
        "255" => (8u8, 1u64),
        "65535" => (16u8, 2u64),
        other => {
            return Err(format!(
                "Only 8-bit (255) or 16-bit (65535) P6 PPM is supported, got maxval {other}"
            ))
        }
    };
    if w == 0 || h == 0 {
        return Err("Empty picture".into());
    }
    let expected = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or("Picture too large")?;
    if file_len.saturating_sub(offset) != expected {
        return Err("PPM pixel count mismatch".into());
    }
    Ok((w, h, depth, reader))
}

/// Open a binary P6 PPM file and parse only its header, verifying the exact
/// remaining pixel payload length without loading the file into RAM.
fn open_ppm_stream(path: &Path) -> R<(u32, u32, std::io::BufReader<fs::File>)> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut reader = std::io::BufReader::new(file);
    let mut offset = 0u64;
    if read_ppm_token_stream(&mut reader, &mut offset)? != "P6" {
        return Err("Only binary P6 PPM is supported".into());
    }
    let w = read_ppm_token_stream(&mut reader, &mut offset)?
        .parse::<u32>()
        .map_err(|_| "Invalid width")?;
    let h = read_ppm_token_stream(&mut reader, &mut offset)?
        .parse::<u32>()
        .map_err(|_| "Invalid height")?;
    if read_ppm_token_stream(&mut reader, &mut offset)? != "255" {
        return Err("Only 8-bit PPM is supported".into());
    }
    if w == 0 || h == 0 {
        return Err("Empty picture".into());
    }
    let expected = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture too large")?;
    if file_len.saturating_sub(offset) != expected {
        return Err("PPM pixel count mismatch".into());
    }
    Ok((w, h, reader))
}

/// Available host headroom for picking streaming strip sizes under `policy`.
fn chroma_key_available_headroom(policy: &crate::memory_budget::BudgetPolicy) -> u64 {
    if policy.mode.is_yolo() {
        return crate::memory_budget::UNBOUNDED_CEILING;
    }
    let ledger_headroom = crate::memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .headroom_system();
    let live = crate::memory_budget::shared_config().to_policy(policy.capacity);
    let mut limit = policy
        .system_ceiling()
        .min(live.system_ceiling())
        .min(ledger_headroom);
    if policy.capacity.system_available != 0 {
        limit = limit.min(policy.capacity.system_available);
    }
    limit
}

/// Stream a P6 PPM still through chroma keying directly into a P6 PPM output
/// in memory-budgeted row strips without allocating a full-frame buffer.
fn stream_ppm_to_ppm_key(
    source: &Path,
    output: &Path,
    settings: &crate::chroma_key::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Value> {
    use std::io::Read;
    let started = std::time::Instant::now();
    let (w, h, mut reader) = open_ppm_stream(source)?;
    let width = w as usize;
    let height = h as usize;
    let row_rgb = width.checked_mul(3).ok_or("Picture row width overflows")?;
    let row_pixels_bytes = width
        .checked_mul(std::mem::size_of::<crate::chroma_key::Pixel>())
        .ok_or("Picture pixel row size overflows")?;
    let per_row_bytes = u64::try_from(
        row_rgb
            .checked_add(row_pixels_bytes)
            .ok_or("Picture strip row size overflows")?,
    )
    .map_err(|_| "Picture strip row size overflows")?;

    let desired_max = height.min(256).max(1);
    let mut strip_rows = if policy.mode.is_yolo() {
        desired_max
    } else {
        let headroom = chroma_key_available_headroom(policy);
        let fit = usize::try_from(headroom / per_row_bytes.max(1)).unwrap_or(desired_max);
        fit.clamp(1, desired_max)
    };
    let (strip_rows, _strip_lease) = loop {
        let bytes = per_row_bytes
            .checked_mul(strip_rows as u64)
            .ok_or("Streaming strip size overflows")?;
        match reserve_picture_memory("Chroma key", policy, bytes, "streaming PPM strip buffers") {
            Ok(lease) => break (strip_rows, lease),
            Err(err) => {
                if strip_rows > 1 {
                    strip_rows = (strip_rows / 2).max(1);
                } else {
                    return Err(err);
                }
            }
        }
    };

    let mut rgb_buf = Vec::new();
    rgb_buf
        .try_reserve_exact(strip_rows * row_rgb)
        .map_err(|e| format!("Chroma key could not allocate PPM strip buffer: {e}"))?;
    rgb_buf.resize(strip_rows * row_rgb, 0);
    let mut pixel_buf = Vec::new();
    pixel_buf
        .try_reserve_exact(strip_rows * width)
        .map_err(|e| format!("Chroma key could not allocate pixel strip buffer: {e}"))?;
    pixel_buf.resize(
        strip_rows * width,
        crate::chroma_key::Pixel::opaque(0.0, 0.0, 0.0),
    );

    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| e.to_string())?;
    let mut cleanup = OutputCleanup::new(output);
    let mut writer = std::io::BufWriter::new(file);
    write!(writer, "P6\n{w} {h}\n255\n").map_err(|e| e.to_string())?;

    let mut merged: Option<crate::chroma_key::KeyReport> = None;
    let mut y = 0usize;
    while y < height {
        let rows = (height - y).min(strip_rows);
        let rgb_slice = &mut rgb_buf[..rows * row_rgb];
        let pixel_slice = &mut pixel_buf[..rows * width];
        reader.read_exact(rgb_slice).map_err(|e| e.to_string())?;
        for (src, dst) in rgb_slice.chunks_exact(3).zip(pixel_slice.iter_mut()) {
            *dst = crate::chroma_key::Pixel::opaque(
                f64::from(src[0]) / 255.0,
                f64::from(src[1]) / 255.0,
                f64::from(src[2]) / 255.0,
            );
        }
        let part = crate::chroma_key::try_key_with_policy(
            pixel_slice, width, rows, settings, policy,
        )?;
        merged = Some(match merged {
            Some(mut into) => {
                crate::chroma_key::merge_reports(&mut into, &part);
                into
            }
            None => part,
        });
        for (src, dst) in pixel_slice.iter().zip(rgb_slice.chunks_exact_mut(3)) {
            let level = src.a.clamp(0.0, 1.0);
            dst[0] = (src.r * level * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[1] = (src.g * level * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[2] = (src.b * level * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        writer.write_all(rgb_slice).map_err(|e| e.to_string())?;
        y += rows;
    }
    writer.flush().map_err(|e| e.to_string())?;
    cleanup.disarm();

    let mut report = merged.expect("non-empty picture produced at least one strip");
    if settings.enabled && !settings.keys.is_empty() {
        report.workers = crate::chroma_key::effective_workers(height, settings.workers, policy);
    }
    report.elapsed_ms = started.elapsed().as_millis();

    let mut result = ppm_result(output, w, h);
    result["alpha"] = json!(false);
    result["key"] = report.to_json();
    Ok(result)
}

/// Stream an RGBA8 frame to a newly created P6 PPM file using one row buffer.
fn write_rgba_as_ppm_streaming(
    output: &Path,
    w: u32,
    h: u32,
    rgba: &[u8],
    row_rgb: &mut [u8],
) -> R<()> {
    let width = w as usize;
    let height = h as usize;
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| e.to_string())?;
    let mut cleanup = OutputCleanup::new(output);
    let mut writer = std::io::BufWriter::new(file);
    write!(writer, "P6\n{w} {h}\n255\n").map_err(|e| e.to_string())?;
    for y in 0..height {
        let src_row = &rgba[y * width * 4..(y + 1) * width * 4];
        for (px, dst) in src_row.chunks_exact(4).zip(row_rgb.chunks_exact_mut(3)) {
            let level = f64::from(px[3]) / 255.0;
            dst[0] = (f64::from(px[0]) * level).round().clamp(0.0, 255.0) as u8;
            dst[1] = (f64::from(px[1]) * level).round().clamp(0.0, 255.0) as u8;
            dst[2] = (f64::from(px[2]) * level).round().clamp(0.0, 255.0) as u8;
        }
        writer.write_all(row_rgb).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    cleanup.disarm();
    Ok(())
}

/// Stream a 16-bit RGBA sample buffer to a newly created P6 PPM file using one
/// reserved row buffer.
fn write_samples_as_ppm_streaming(
    operation: &str,
    output: &Path,
    w: u32,
    h: u32,
    samples: &[crate::video_filters::Sample16],
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<()> {
    let width = w as usize;
    let height = h as usize;
    let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
    let _row_lease = reserve_picture_memory(operation, policy, row_bytes as u64, "PPM output row buffer")?;
    let mut row_rgb = Vec::new();
    row_rgb
        .try_reserve_exact(row_bytes)
        .map_err(|e| format!("{operation} could not allocate PPM row buffer: {e}"))?;
    row_rgb.resize(row_bytes, 0);

    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| e.to_string())?;
    let mut cleanup = OutputCleanup::new(output);
    let mut writer = std::io::BufWriter::new(file);
    write!(writer, "P6\n{w} {h}\n255\n").map_err(|e| e.to_string())?;
    for y in 0..height {
        let src_row = &samples[y * width..(y + 1) * width];
        for (px, dst) in src_row.iter().zip(row_rgb.chunks_exact_mut(3)) {
            let level = f64::from(px.a) / 65535.0;
            dst[0] = ((f64::from(px.r) / 65535.0) * level * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst[1] = ((f64::from(px.g) / 65535.0) * level * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst[2] = ((f64::from(px.b) / 65535.0) * level * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        writer.write_all(&row_rgb).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    cleanup.disarm();
    Ok(())
}

/// Stream a 16-bit RGBA sample buffer to a newly created 16-bit P6 PPM file
/// (`maxval = 65535`) using one reserved row buffer.
fn write_samples16_as_ppm_streaming(
    operation: &str,
    output: &Path,
    w: u32,
    h: u32,
    samples: &[crate::video_filters::Sample16],
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<()> {
    let width = w as usize;
    let height = h as usize;
    let row_bytes = width.checked_mul(6).ok_or("16-bit PPM row width overflows")?;
    let _row_lease = reserve_picture_memory(operation, policy, row_bytes as u64, "16-bit PPM output row buffer")?;
    let mut row_rgb = Vec::new();
    row_rgb
        .try_reserve_exact(row_bytes)
        .map_err(|e| format!("{operation} could not allocate 16-bit PPM row buffer: {e}"))?;
    row_rgb.resize(row_bytes, 0);

    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| e.to_string())?;
    let mut cleanup = OutputCleanup::new(output);
    let mut writer = std::io::BufWriter::new(file);
    write!(writer, "P6\n{w} {h}\n65535\n").map_err(|e| e.to_string())?;
    for y in 0..height {
        let src_row = &samples[y * width..(y + 1) * width];
        for (px, dst) in src_row.iter().zip(row_rgb.chunks_exact_mut(6)) {
            let (r, g, b) = if px.a == 65535 {
                (px.r, px.g, px.b)
            } else {
                let level = f64::from(px.a) / 65535.0;
                (
                    (f64::from(px.r) * level).round().clamp(0.0, 65535.0) as u16,
                    (f64::from(px.g) * level).round().clamp(0.0, 65535.0) as u16,
                    (f64::from(px.b) * level).round().clamp(0.0, 65535.0) as u16,
                )
            };
            dst[0..2].copy_from_slice(&r.to_be_bytes());
            dst[2..4].copy_from_slice(&g.to_be_bytes());
            dst[4..6].copy_from_slice(&b.to_be_bytes());
        }
        writer.write_all(&row_rgb).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    cleanup.disarm();
    Ok(())
}

/// Return `true` when `path` is a still image rather than a video container.
///
/// Inspects file magic bytes first when the file exists so still pictures are
/// recognized regardless of filename extension, while video containers (`mp4`,
/// `mov`, `mkv`, `avi`, `y4m`, `ivf`, `flv`, `disctape`, etc.) stay on the
/// video route. Falls back to extension recognition when the file does not
/// exist yet (so missing-source errors still route deterministically) or for
/// headerless formats such as TGA.
fn is_still_source(path: &Path) -> bool {
    if let Ok(mut file) = fs::File::open(path) {
        use std::io::Read;
        let mut head = [0u8; 64];
        if let Ok(n) = file.read(&mut head) {
            let p = &head[..n];
            // Still image magic signatures checked before generic video containers.
            if p.len() >= 12
                && &p[4..8] == b"ftyp"
                && matches!(&p[8..12], b"avif" | b"avis" | b"mif1" | b"msf1")
            {
                return true;
            }
            // Video containers: route to video even if extensionless.
            if (p.len() >= 8 && &p[4..8] == b"ftyp")
                || p.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
                || (p.len() >= 12 && &p[0..4] == b"RIFF" && &p[8..12] == b"AVI ")
                || p.starts_with(b"YUV4MPEG2")
                || p.starts_with(b"DKIF")
                || p.starts_with(b"FLV")
                || p.starts_with(b"DISCTAPE1")
            {
                return false;
            }
            if p.starts_with(b"\x89PNG\r\n\x1a\n")
                || (p.len() >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF)
                || (p.len() >= 18
                    && &p[0..2] == b"BM"
                    && matches!(
                        u32::from_le_bytes([p[14], p[15], p[16], p[17]]),
                        12 | 40 | 52 | 56 | 108 | 124
                    ))
                || (p.len() >= 2
                    && matches!(
                        &p[..2],
                        b"P1" | b"P2" | b"P3" | b"P4" | b"P5" | b"P6" | b"P7" | b"PF" | b"Pf"
                    ))
                || (p.len() >= 4
                    && ((&p[0..2] == b"II"
                        && matches!(u16::from_le_bytes([p[2], p[3]]), 42 | 43))
                        || (&p[0..2] == b"MM"
                            && matches!(u16::from_be_bytes([p[2], p[3]]), 42 | 43))))
                || (p.len() >= 12 && &p[0..4] == b"RIFF" && &p[8..12] == b"WEBP")
                || p.starts_with(b"qoif")
                || p.starts_with(b"GIF87a")
                || p.starts_with(b"GIF89a")
                || p.starts_with(b"SDPX")
                || p.starts_with(b"XPDS")
                || p.starts_with(b"farbfeld")
                || p.starts_with(b"#?RADIANCE")
                || p.starts_with(b"#?RGBE")
                || p.starts_with(&[0x00, 0x00, 0x00, 0x0C, b'j', b'P', b' ', b' '])
                || p.starts_with(&[0xFF, 0x4F, 0xFF, 0x51])
                || p.starts_with(b"DDS ")
                || p.starts_with(&[0x80, 0x2A, 0x5F, 0xD7])
                || p.starts_with(&[0xD7, 0x5F, 0x2A, 0x80])
                || (p.len() >= 4
                    && p[0] == crate::pcx::MANUFACTURER
                    && matches!(p[1], 0 | 2 | 3 | 4 | 5)
                    && p[2] <= 1
                    && matches!(p[3], 1 | 2 | 4 | 8))
                || crate::web_page::images::looks_like_svg(p)
            {
                return true;
            }
        }
    }
    match path.extension().and_then(|e| e.to_str()) {
        None => true,
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "ppm"
                | "pgm"
                | "pbm"
                | "pnm"
                | "pam"
                | "pfm"
                | "png"
                | "bmp"
                | "jpg"
                | "jpeg"
                | "jpe"
                | "jfif"
                | "tif"
                | "tiff"
                | "webp"
                | "qoi"
                | "tga"
                | "gif"
                | "pcx"
                | "dpx"
                | "ff"
                | "hdr"
                | "pic"
                | "jp2"
                | "j2k"
                | "j2c"
                | "dds"
                | "cin"
                | "avif"
                | "svg"
        ),
    }
}

fn chroma_key_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let (settings, key_list_lease) = key_settings(x, &policy)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        let format = match out_ext.as_deref() {
            Some("png") => "png",
            Some("ppm") => "ppm",
            _ => return Err("Chroma key picture output must be a PNG or PPM file".into()),
        };
        let is_ppm_source = source
            .extension()
            .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
        if is_ppm_source {
            if format == "ppm" && settings.choke == 0.0 && settings.feather == 0.0 {
                return stream_ppm_to_ppm_key(source, output, &settings, &policy);
            }
            use std::io::Read;
            let (w, h, mut reader) = open_ppm_stream(source)?;
            let width = w as usize;
            let height = h as usize;
            let count = width
                .checked_mul(height)
                .ok_or("Picture dimensions overflow")?;
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA picture byte count overflows")?;
            let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
            let total_bytes = u64::try_from(
                rgba_bytes
                    .checked_add(row_bytes)
                    .ok_or("Picture buffer byte count overflows")?,
            )
            .map_err(|_| "Picture buffer byte count overflows")?;
            let _frame_lease =
                reserve_picture_memory("Chroma key", &policy, total_bytes, "decoded RGBA picture buffer")?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Chroma key could not allocate RGBA picture: {e}"))?;
            rgba.resize(rgba_bytes, 0);
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Chroma key could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            for y in 0..height {
                reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
                let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            let report = crate::chroma_key::try_key_bytes_with_policy(
                &mut rgba, width, height, false, &settings, &policy,
            )?;
            if format == "png" {
                let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "frames": 1,
                    "alpha": true,
                    "key": report.to_json(),
                }));
            }
            write_rgba_as_ppm_streaming(output, w, h, &rgba, &mut row_rgb)?;
            let mut result = ppm_result(output, w, h);
            result["alpha"] = json!(false);
            result["key"] = report.to_json();
            return Ok(result);
        }

        // Non-PPM still (PNG, BMP, JPEG): reserve raw file bytes before read,
        // convert to 16-bit Sample16 under a reserved lease, drop source bytes
        // and decoded planes immediately, and key in place.
        let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
        let (w, h, mut samples, samples_lease) = {
            let _file_lease = reserve_picture_memory("Chroma key", &policy, file_len, "source picture file")?;
            let bytes = fs::read(source).map_err(|e| e.to_string())?;
            let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
            drop(bytes);
            drop(_file_lease);
            let w = u32::try_from(frame.width)
                .map_err(|_| "Picture width exceeds renderer range")?;
            let h = u32::try_from(frame.height)
                .map_err(|_| "Picture height exceeds renderer range")?;
            let count = frame
                .width
                .checked_mul(frame.height)
                .ok_or("Picture dimensions overflow")?;
            let samples_bytes = u64::try_from(
                count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit picture byte count overflows")?,
            )
            .map_err(|_| "16-bit picture byte count overflows")?;
            let samples_lease =
                reserve_picture_memory("Chroma key", &policy, samples_bytes, "16-bit still picture buffer")?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("Chroma key could not allocate 16-bit picture: {e}"))?;
            for i in 0..count {
                samples.push(crate::video_filters::Sample16 {
                    r: frame.red[i],
                    g: frame.green[i],
                    b: frame.blue[i],
                    a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
                });
            }
            (w, h, samples, samples_lease)
        };
        let report = crate::chroma_key::try_key_samples_with_policy(
            &mut samples,
            w as usize,
            h as usize,
            &settings,
            &policy,
        )?;
        if format == "png" {
            let count = (w as usize) * (h as usize);
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA8 output byte count overflows")?;
            let _rgba_lease =
                reserve_picture_memory("Chroma key", &policy, rgba_bytes as u64, "RGBA8 PNG conversion buffer")?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Chroma key could not allocate RGBA8 buffer: {e}"))?;
            for sample in &samples {
                rgba.extend_from_slice(&sample.to_rgba8());
            }
            drop(samples);
            drop(samples_lease);
            let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
            write_new(output, &png_bytes)?;
            return Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "png",
                "frames": 1,
                "alpha": true,
                "key": report.to_json(),
            }));
        }
        write_samples_as_ppm_streaming("Chroma key", output, w, h, &samples, &policy)?;
        drop(samples);
        drop(samples_lease);
        let mut result = ppm_result(output, w, h);
        result["alpha"] = json!(false);
        result["key"] = report.to_json();
        return Ok(result);
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Chroma key video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease = reserve_picture_memory("Chroma key", &policy, clip_bytes, "decoded RGBA video clip")?;

    let mut key_report: Option<crate::chroma_key::KeyReport> = None;
    for rgba_frame in &mut rgba_clip.frames {
        let measured = crate::chroma_key::try_key_bytes_with_policy(
            rgba_frame,
            rgba_clip.width,
            rgba_clip.height,
            false,
            &settings,
            &policy,
        )?;
        key_report = Some(match key_report {
            Some(mut into) => {
                crate::chroma_key::merge_reports(&mut into, &measured);
                into
            }
            None => measured,
        });
    }

    drop(settings);
    drop(key_list_lease);

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &key_report {
        result["key"] = report.to_json();
    }
    Ok(result)
}
/// Write a decoded RGBA clip to a video container and report the codec and
/// the alpha the container holds.
fn write_rgba_clip(
    output: &Path,
    container: &str,
    rgba_clip: crate::footage::RgbaClip,
    bitrate_kbps: u32,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<(&'static str, bool)> {
    match container {
        "mov" => {
            crate::footage::write_rgba_mov_with_audio(
                output,
                &rgba_clip,
                bitrate_kbps,
                &crate::media_pipeline::types::MediaTags::default(),
                compressed_audio,
            )?;
            Ok(("png", true))
        }
        "mkv" => {
            crate::footage::write_rgba_mkv_with_audio(
                output,
                &rgba_clip,
                bitrate_kbps,
                compressed_audio,
            )?;
            Ok(("ffv1", true))
        }
        _ => {
            let pixel_count = rgba_clip.width * rgba_clip.height;
            let rgb_frames: Vec<Vec<u8>> = rgba_clip
                .frames
                .into_iter()
                .map(|mut rgba| {
                    // Compact straight-alpha RGBA8 -> RGB8 over black in place
                    // so no second full-clip frame buffer is allocated.
                    for i in 0..pixel_count {
                        let src = i * 4;
                        let dst = i * 3;
                        let q = [rgba[src], rgba[src + 1], rgba[src + 2], rgba[src + 3]];
                        let level = f64::from(q[3]) / 255.0;
                        rgba[dst] = (f64::from(q[0]) * level).round().clamp(0.0, 255.0) as u8;
                        rgba[dst + 1] =
                            (f64::from(q[1]) * level).round().clamp(0.0, 255.0) as u8;
                        rgba[dst + 2] =
                            (f64::from(q[2]) * level).round().clamp(0.0, 255.0) as u8;
                    }
                    rgba.truncate(pixel_count * 3);
                    rgba
                })
                .collect();
            let clip = crate::footage::Clip {
                width: rgba_clip.width,
                height: rgba_clip.height,
                fps: rgba_clip.fps,
                frames: rgb_frames,
                audio: rgba_clip.audio,
            };
            crate::footage::write_with_audio(
                output,
                &clip,
                bitrate_kbps,
                &crate::media_pipeline::types::MediaTags::default(),
                compressed_audio,
                None,
            )?;
            Ok(("h264", false))
        }
    }
}

/// A still picture read into memory for an operation.
enum StillPicture {
    /// The picture is held as eight bit red, green, blue and alpha bytes.
    Bytes {
        /// The width of the picture, in pixels.
        width: u32,
        /// The height of the picture, in pixels.
        height: u32,
        /// The pixels of the picture, red, green, blue and alpha each.
        pixels: Vec<u8>,
        /// Keeps the picture counted against the active resource policy.
        _lease: crate::memory_budget::DispatchLease,
    },
    /// The picture is held as sixteen bit samples.
    Samples {
        /// The width of the picture, in pixels.
        width: u32,
        /// The height of the picture, in pixels.
        height: u32,
        /// The number of bits each colour channel of the picture carries.
        depth: u8,
        /// Whether the picture carries an alpha channel.
        has_alpha: bool,
        /// The colour primaries the picture was made with.
        primaries: Option<u16>,
        /// The transfer characteristic the picture was made with.
        transfer: Option<u16>,
        /// The pixels of the picture.
        pixels: Vec<crate::video_filters::Sample16>,
        /// Keeps the picture counted against the active resource policy.
        _lease: crate::memory_budget::DispatchLease,
    },
}

/// Convert an encoded sRGB channel in `[0, 1]` to scene-linear light using
/// the IEC 61966-2-1 sRGB transfer constants (0.04045, 12.92, 0.055, 1.055, 2.4).
fn still_srgb_to_linear(v: f64) -> f64 {
    // Exact reference: [0, 1] is the IEC 61966-2-1 normalized sRGB domain.
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert scene-linear light in `[0, inf)` to display-referred sRGB in `[0, 1]`
/// using the IEC 61966-2-1 sRGB inverse transfer constants (0.0031308, 12.92,
/// 0.055, 1.055, 2.4).
fn still_linear_to_srgb(v: f64) -> f64 {
    let v = if v <= 0.0 {
        0.0
    } else if v <= 1.0 {
        v
    } else {
        v / (1.0 + v)
    };
    if v <= 0.0031308 {
        v * 12.92
    } else {
        // Exact reference: [0, 1] is the IEC 61966-2-1 normalized sRGB domain.
        (1.055 * v.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

/// Convert a `FrameData` decoded by `preview_stills` / `preview_media_io` into
/// a budgeted `StillPicture::Samples`.
fn frame_data_to_still_picture(
    frame: crate::preview_media_io::FrameData,
    policy: &crate::memory_budget::BudgetPolicy,
    label: &str,
) -> R<StillPicture> {
    let w = frame.width;
    let h = frame.height;
    let count = (w as usize)
        .checked_mul(h as usize)
        .ok_or("Picture dimensions overflow")?;
    if frame.rgba16.len() < count * 4 {
        return Err(format!("{label}: decoded still frame buffer is truncated"));
    }
    let samples_bytes = u64::try_from(
        count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit picture byte count overflows")?,
    )
    .map_err(|_| "16-bit picture byte count overflows")?;
    let lease = reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
    for px in frame.rgba16.chunks_exact(4).take(count) {
        pixels.push(crate::video_filters::Sample16 {
            r: px[0],
            g: px[1],
            b: px[2],
            a: px[3],
        });
    }
    Ok(StillPicture::Samples {
        width: w,
        height: h,
        // Exact reference: 8 bits per channel is the minimum byte-aligned
        // still sample precision carried by `StillPicture::Samples`.
        depth: frame.bit_depth.max(8),
        has_alpha: frame.has_alpha,
        primaries: None,
        transfer: None,
        pixels,
        _lease: lease,
    })
}

/// Read any supported still picture into memory for an operation.
///
/// Standard 8-bit binary P6 PPM files use the streaming 8-bit RGBA path. All
/// other supported still formats (16-bit/ASCII PNM, PAM, PFM, PNG, BMP, JPEG,
/// TIFF/BigTIFF, WebP, QOI, TGA, GIF, PCX, DPX, Farbfeld, Radiance HDR, JPEG
/// 2000 JP2/J2K, DDS, Cineon, AVIF, SVG) decode into full 16-bit `Sample16`
/// precision under the active R16 memory budget.
fn read_still_picture(
    source: &Path,
    policy: &crate::memory_budget::BudgetPolicy,
    label: &str,
) -> R<StillPicture> {
    let io_err = |e: std::io::Error| format!("{}: {e}", source.display());
    let file_len = fs::metadata(source).map_err(io_err)?.len();

    // Fast path for standard 8-bit binary P6 PPM stills.
    if let Ok((w, h, mut reader)) = open_ppm_stream(source) {
        use std::io::Read;
        let width = w as usize;
        let height = h as usize;
        let count = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        let rgba_bytes = count
            .checked_mul(4)
            .ok_or("RGBA picture byte count overflows")?;
        let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
        let total_bytes = u64::try_from(
            rgba_bytes
                .checked_add(row_bytes)
                .ok_or("Picture buffer byte count overflows")?,
        )
        .map_err(|_| "Picture buffer byte count overflows")?;
        let lease =
            reserve_picture_memory(label, policy, total_bytes, "decoded RGBA picture buffer")?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(rgba_bytes)
            .map_err(|e| format!("{label} could not allocate RGBA picture: {e}"))?;
        pixels.resize(rgba_bytes, 0);
        let mut row_rgb = Vec::new();
        row_rgb
            .try_reserve_exact(row_bytes)
            .map_err(|e| format!("{label} could not allocate PPM row buffer: {e}"))?;
        row_rgb.resize(row_bytes, 0);
        for y in 0..height {
            reader
                .read_exact(&mut row_rgb)
                .map_err(|e| format!("{}: {e}", source.display()))?;
            let dst_row = &mut pixels[y * width * 4..(y + 1) * width * 4];
            for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = 255;
            }
        }
        return Ok(StillPicture::Bytes {
            width: w,
            height: h,
            pixels,
            _lease: lease,
        });
    }

    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    // Read raw file bytes once under a reserved memory lease, then dispatch by
    // content magic (with extension fallback for headerless formats like TGA).
    let file_lease = reserve_picture_memory(label, policy, file_len, "source picture file")?;
    let bytes = fs::read(source).map_err(|e| format!("{}: {e}", source.display()))?;
    let resident_hint = usize::try_from(file_len).unwrap_or(usize::MAX);

    let is_png = bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    let is_jpeg = bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF;
    let is_bmp = bytes.len() >= 18
        && &bytes[0..2] == b"BM"
        && matches!(
            u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]),
            12 | 40 | 52 | 56 | 108 | 124
        );
    let is_tiff = bytes.len() >= 4
        && ((&bytes[0..2] == b"II" && matches!(u16::from_le_bytes([bytes[2], bytes[3]]), 42 | 43))
            || (&bytes[0..2] == b"MM"
                && matches!(u16::from_be_bytes([bytes[2], bytes[3]]), 42 | 43)));
    let is_webp = bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP";
    let is_qoi = bytes.starts_with(b"qoif");
    let is_gif = bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a");
    let is_dpx = bytes.starts_with(b"SDPX") || bytes.starts_with(b"XPDS");
    let is_farbfeld = bytes.starts_with(b"farbfeld");
    let is_hdr = bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE");
    let is_jp2 = bytes.starts_with(&[0x00, 0x00, 0x00, 0x0C, b'j', b'P', b' ', b' '])
        || bytes.starts_with(&[0xFF, 0x4F, 0xFF, 0x51]);
    let is_dds = bytes.starts_with(b"DDS ");
    let is_cineon =
        bytes.starts_with(&[0x80, 0x2A, 0x5F, 0xD7]) || bytes.starts_with(&[0xD7, 0x5F, 0x2A, 0x80]);
    let is_pam = bytes.starts_with(b"P7");
    let is_pnm_or_pfm = bytes.len() >= 2
        && matches!(
            &bytes[..2],
            b"P1" | b"P2" | b"P3" | b"P4" | b"P5" | b"P6" | b"PF" | b"Pf"
        );
    let is_pcx = bytes.len() >= 4
        && bytes[0] == crate::pcx::MANUFACTURER
        && matches!(bytes[1], 0 | 2 | 3 | 4 | 5)
        && bytes[2] <= 1
        && matches!(bytes[3], 1 | 2 | 4 | 8);
    let is_avif = crate::web_page::images::looks_like_avif(&bytes);
    let is_svg = crate::web_page::images::looks_like_svg(&bytes);
    let is_tga = ext.as_deref() == Some("tga");

    // 1. PNG / BMP / JPEG via full-precision color_scopes still decoder (preserves
    //    16-bit PNG depth and cICP primaries/transfer metadata).
    if is_png || is_jpeg || is_bmp {
        let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
        drop(bytes);
        drop(file_lease);
        let w = u32::try_from(frame.width).map_err(|_| "Picture width exceeds renderer range")?;
        let h = u32::try_from(frame.height).map_err(|_| "Picture height exceeds renderer range")?;
        let depth = frame.depth;
        let has_alpha = frame.alpha.is_some();
        let primaries = frame.primaries;
        let transfer = frame.transfer;
        let count = frame
            .width
            .checked_mul(frame.height)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = u64::try_from(
            count
                .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                .ok_or("16-bit picture byte count overflows")?,
        )
        .map_err(|_| "16-bit picture byte count overflows")?;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        for i in 0..count {
            samples.push(crate::video_filters::Sample16 {
                r: frame.red[i],
                g: frame.green[i],
                b: frame.blue[i],
                a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
            });
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth,
            has_alpha,
            primaries,
            transfer,
            pixels: samples,
            _lease: lease,
        });
    }

    // 2. TIFF / BigTIFF (8-bit, 16-bit, float, RGBA/RGB/grayscale/CMYK).
    if is_tiff || matches!(ext.as_deref(), Some("tif" | "tiff")) {
        let pic = crate::tiff::decode(&bytes)?;
        let rgba16 = pic.to_rgba16()?;
        let w = pic.width;
        let h = pic.height;
        let depth = if pic.bits_per_sample > 8 { 16 } else { 8 };
        let has_alpha = pic.samples_per_pixel == 2 || pic.samples_per_pixel >= 4;
        drop(pic);
        drop(bytes);
        drop(file_lease);
        let count = (w as usize)
            .checked_mul(h as usize)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        for px in rgba16.chunks_exact(4).take(count) {
            samples.push(crate::video_filters::Sample16 {
                r: px[0],
                g: px[1],
                b: px[2],
                a: px[3],
            });
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth,
            has_alpha,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    // 3. Farbfeld (16-bit RGBA).
    if is_farbfeld || ext.as_deref() == Some("ff") {
        drop(bytes);
        drop(file_lease);
        let ff = crate::farbfeld_sequence::read(source)?;
        let w = ff.width;
        let h = ff.height;
        let count = (w as usize)
            .checked_mul(h as usize)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        for px in ff.samples.chunks_exact(4).take(count) {
            samples.push(crate::video_filters::Sample16 {
                r: px[0],
                g: px[1],
                b: px[2],
                a: px[3],
            });
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth: 16,
            has_alpha: true,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    // 4. JPEG 2000 (JP2 / J2K / J2C, 8-bit through 16-bit).
    if is_jp2 || matches!(ext.as_deref(), Some("jp2" | "j2k" | "j2c")) {
        let img = crate::jpeg2000::jp2::decode_jp2_or_j2k(&bytes, 0)?;
        drop(bytes);
        drop(file_lease);
        let w = u32::try_from(img.width).map_err(|_| "Picture width exceeds renderer range")?;
        let h = u32::try_from(img.height).map_err(|_| "Picture height exceeds renderer range")?;
        let depth = if img.max_bit_depth() > 8 { 16 } else { 8 };
        let has_alpha = img.has_alpha() || img.components.len() == 4 || img.components.len() == 2;
        let count = img
            .width
            .checked_mul(img.height)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        let scale_comp = |c: &crate::jpeg2000::codestream::Component, x: usize, y: usize| -> u16 {
            let cx = (x / c.xrsiz.max(1)).min(c.width.saturating_sub(1));
            let cy = (y / c.yrsiz.max(1)).min(c.height.saturating_sub(1));
            let raw = c.samples[cy * c.width + cx];
            // Exact reference: ISO/IEC 15444-1 Table A.11 defines JPEG 2000
            // Part 1 component bit depth in the range 1..=38 bits per sample.
            let bit_depth = c.bit_depth.clamp(1, 38);
            let max_val = (1i64 << bit_depth) - 1;
            let shifted = if c.signed {
                raw + (1i64 << (bit_depth - 1))
            } else {
                raw
            };
            let clamped = shifted.clamp(0, max_val) as f64;
            // Exact reference: [0, 65535] is the unsigned 16-bit integer domain.
            ((clamped / max_val as f64) * 65535.0)
                .round()
                .clamp(0.0, 65535.0) as u16
        };
        let n_comp = img.components.len();
        for y in 0..img.height {
            for x in 0..img.width {
                let (r, g, b, a) = match n_comp {
                    1 => {
                        let v = scale_comp(&img.components[0], x, y);
                        (v, v, v, 65535)
                    }
                    2 => {
                        let v = scale_comp(&img.components[0], x, y);
                        let a = scale_comp(&img.components[1], x, y);
                        (v, v, v, a)
                    }
                    3 => (
                        scale_comp(&img.components[0], x, y),
                        scale_comp(&img.components[1], x, y),
                        scale_comp(&img.components[2], x, y),
                        65535,
                    ),
                    _ => (
                        scale_comp(&img.components[0], x, y),
                        scale_comp(&img.components[1], x, y),
                        scale_comp(&img.components[2], x, y),
                        scale_comp(&img.components[3], x, y),
                    ),
                };
                samples.push(crate::video_filters::Sample16 { r, g, b, a });
            }
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth,
            has_alpha,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    // 5. DDS (uncompressed & BC1-BC7).
    if is_dds || ext.as_deref() == Some("dds") {
        let dds = crate::dds_sequence::decode_dds(&bytes)?;
        drop(bytes);
        drop(file_lease);
        let w = dds.width;
        let h = dds.height;
        let count = (w as usize)
            .checked_mul(h as usize)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        if dds.rgba16.len() >= count * 4 {
            for px in dds.rgba16.chunks_exact(4).take(count) {
                samples.push(crate::video_filters::Sample16 {
                    r: px[0],
                    g: px[1],
                    b: px[2],
                    a: px[3],
                });
            }
        } else {
            for px in dds.rgba.chunks_exact(4).take(count) {
                samples.push(crate::video_filters::Sample16 {
                    r: u16::from(px[0]) * 257,
                    g: u16::from(px[1]) * 257,
                    b: u16::from(px[2]) * 257,
                    a: u16::from(px[3]) * 257,
                });
            }
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth: if dds.bit_depth > 8 { 16 } else { 8 },
            has_alpha: dds.has_alpha,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    // 6. Radiance HDR (RGBE).
    if is_hdr || matches!(ext.as_deref(), Some("hdr" | "pic")) {
        let hdr = crate::radiance_hdr::decode_with_resident(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        let w = hdr.width;
        let h = hdr.height;
        let count = (w as usize)
            .checked_mul(h as usize)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        let w_usize = w as usize;
        let h_usize = h as usize;
        for y in 0..h_usize {
            let src_y = if hdr.top_down { y } else { h_usize - 1 - y };
            for x in 0..w_usize {
                let rgb = hdr.pixels[src_y * w_usize + x];
                samples.push(crate::video_filters::Sample16 {
                    r: (still_linear_to_srgb(rgb[0]) * 65535.0).round() as u16,
                    g: (still_linear_to_srgb(rgb[1]) * 65535.0).round() as u16,
                    b: (still_linear_to_srgb(rgb[2]) * 65535.0).round() as u16,
                    a: 65535,
                });
            }
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth: 16,
            has_alpha: false,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    // 7. Cineon (10-bit log RGB).
    if is_cineon || ext.as_deref() == Some("cin") {
        drop(bytes);
        drop(file_lease);
        let cin = crate::film_log_sequence::read(source)?;
        let w = cin.width;
        let h = cin.height;
        let count = (w as usize)
            .checked_mul(h as usize)
            .ok_or("Picture dimensions overflow")?;
        // Exact reference: SMPTE 268M / Cineon image elements carry 1..=32 bits
        // per sample.
        let max_val = ((1u64 << cin.bit_depth.clamp(1, 32)) - 1) as f64;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        let channels = cin.elements.len().max(1);
        for i in 0..count {
            let base = i * channels;
            let scale_v = |idx: usize| -> u16 {
                let raw = cin.samples.get(idx).copied().unwrap_or(0) as f64;
                ((raw / max_val) * 65535.0).round().clamp(0.0, 65535.0) as u16
            };
            let (r, g, b) = if channels >= 3 {
                (scale_v(base), scale_v(base + 1), scale_v(base + 2))
            } else {
                let v = scale_v(base);
                (v, v, v)
            };
            samples.push(crate::video_filters::Sample16 { r, g, b, a: 65535 });
        }
        return Ok(StillPicture::Samples {
            width: w,
            height: h,
            depth: if cin.bit_depth > 8 { 16 } else { 8 },
            has_alpha: false,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    // 8. WebP, QOI, TGA, GIF, PCX, DPX, PAM, PNM/PGM/PBM/PFM/16-bit PPM via
    //    the shared pure-Rust still decoders in `preview_stills` / `preview_media_io`.
    if is_webp || ext.as_deref() == Some("webp") {
        let frame = crate::preview_stills::decode_webp_bytes(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_qoi || ext.as_deref() == Some("qoi") {
        let frame = crate::preview_stills::decode_qoi_bytes(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_gif || ext.as_deref() == Some("gif") {
        let frame = crate::preview_stills::decode_gif_bytes(
            &bytes,
            &crate::preview_media_io::FrameSelector { frame: Some(0), time_ms: None, timecode: None },
            resident_hint,
        )?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_dpx || ext.as_deref() == Some("dpx") {
        let frame = crate::preview_stills::decode_dpx_bytes(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_pcx || ext.as_deref() == Some("pcx") {
        let frame = crate::preview_stills::decode_pcx_bytes(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_pnm_or_pfm || matches!(ext.as_deref(), Some("ppm" | "pgm" | "pbm" | "pnm" | "pfm")) {
        let frame = crate::preview_stills::decode_pnm_or_pfm_bytes(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_pam || ext.as_deref() == Some("pam") {
        drop(bytes);
        drop(file_lease);
        let frame = crate::preview_media_io::read_source_frame(
            source,
            &crate::preview_media_io::FrameSelector { frame: Some(0), time_ms: None, timecode: None },
            0,
        )?;
        return frame_data_to_still_picture(frame, policy, label);
    }
    if is_tga {
        let frame = crate::preview_stills::decode_tga_bytes(&bytes, resident_hint)?;
        drop(bytes);
        drop(file_lease);
        return frame_data_to_still_picture(frame, policy, label);
    }

    // 9. AVIF and SVG via the built-in pure-Rust decoders.
    if is_avif || ext.as_deref() == Some("avif") {
        let budget_avail = usize::try_from(policy.system_ceiling()).unwrap_or(usize::MAX);
        let pic = crate::web_page::images::decode_avif_with_budget(&bytes, budget_avail)?;
        drop(bytes);
        drop(file_lease);
        let count = (pic.width as usize)
            .checked_mul(pic.height as usize)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        for px in pic.pixels.iter().take(count) {
            samples.push(crate::video_filters::Sample16 {
                r: u16::from(px.r) * 257,
                g: u16::from(px.g) * 257,
                b: u16::from(px.b) * 257,
                a: u16::from(px.a) * 257,
            });
        }
        return Ok(StillPicture::Samples {
            width: pic.width,
            height: pic.height,
            depth: 8,
            has_alpha: true,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }
    if is_svg || ext.as_deref() == Some("svg") {
        let budget_avail = usize::try_from(policy.system_ceiling()).unwrap_or(usize::MAX);
        let pic = crate::web_page::images::decode_svg_with_budget(&bytes, budget_avail)?;
        drop(bytes);
        drop(file_lease);
        let count = (pic.width as usize)
            .checked_mul(pic.height as usize)
            .ok_or("Picture dimensions overflow")?;
        let samples_bytes = (count * std::mem::size_of::<crate::video_filters::Sample16>()) as u64;
        let lease =
            reserve_picture_memory(label, policy, samples_bytes, "16-bit still picture buffer")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| format!("{label} could not allocate 16-bit picture: {e}"))?;
        for px in pic.pixels.iter().take(count) {
            samples.push(crate::video_filters::Sample16 {
                r: u16::from(px.r) * 257,
                g: u16::from(px.g) * 257,
                b: u16::from(px.b) * 257,
                a: u16::from(px.a) * 257,
            });
        }
        return Ok(StillPicture::Samples {
            width: pic.width,
            height: pic.height,
            depth: 8,
            has_alpha: true,
            primaries: None,
            transfer: None,
            pixels: samples,
            _lease: lease,
        });
    }

    Err(format!(
        "{}: unrecognized still image header",
        source.display()
    ))
}

/// Screen a picture through a halftone screen and write the result.
fn halftone_print_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The halftone request must be a JSON object")?;
    crate::halftone_print::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::halftone_print::Settings::from_json(x)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        let format = match out_ext.as_deref() {
            Some("png") => "png",
            Some("ppm") => "ppm",
            other => {
                return Err(format!(
                    "Halftone picture output must be a PNG or PPM file, not {}",
                    other.unwrap_or("a file without an extension")
                ))
            }
        };
        match read_still_picture(source, &policy, "Halftone")? {
            StillPicture::Bytes {
                width: w,
                height: h,
                mut pixels,
                _lease,
            } => {
                let report = crate::halftone_print::screen_bytes(
                    &mut pixels,
                    w as usize,
                    h as usize,
                    &settings,
                    0,
                    &policy,
                )?;
                if format == "png" {
                    let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &pixels)?;
                    write_new(output, &png_bytes)?;
                    return Ok(json!({
                        "output": output,
                        "width": w,
                        "height": h,
                        "format": "png",
                        "frames": 1,
                        "alpha": true,
                        "halftone": report.to_json(&settings),
                    }));
                }
                let row_bytes = (w as usize)
                    .checked_mul(3)
                    .ok_or("PPM row width overflows")?;
                let _row_lease = reserve_picture_memory(
                    "Halftone",
                    &policy,
                    row_bytes as u64,
                    "PPM output row buffer",
                )?;
                let mut row_rgb = Vec::new();
                row_rgb
                    .try_reserve_exact(row_bytes)
                    .map_err(|e| format!("Halftone could not allocate PPM row buffer: {e}"))?;
                row_rgb.resize(row_bytes, 0);
                write_rgba_as_ppm_streaming(output, w, h, &pixels, &mut row_rgb)?;
                let mut result = ppm_result(output, w, h);
                result["alpha"] = json!(false);
                result["halftone"] = report.to_json(&settings);
                return Ok(result);
            }
            StillPicture::Samples {
                width: w,
                height: h,
                depth: source_depth,
                has_alpha,
                primaries,
                transfer,
                pixels: mut samples,
                _lease: samples_lease,
            } => {
                let report = crate::halftone_print::screen_samples(
                    &mut samples,
                    w as usize,
                    h as usize,
                    &settings,
                    0,
                    &policy,
                )?;
                if format == "png" {
                    if source_depth > 8 {
                        let png_bytes = crate::color_scopes::encode_samples16_png(
                            w,
                            h,
                            |i| {
                                let s = samples[i];
                                [s.r, s.g, s.b, s.a]
                            },
                            has_alpha,
                            primaries,
                            transfer,
                        )?;
                        drop(samples);
                        drop(samples_lease);
                        write_new(output, &png_bytes)?;
                        return Ok(json!({
                            "output": output,
                            "width": w,
                            "height": h,
                            "format": "png",
                            "bit_depth": 16,
                            "frames": 1,
                            "alpha": has_alpha,
                            "halftone": report.to_json(&settings),
                        }));
                    }
                    let count = (w as usize) * (h as usize);
                    let rgba_bytes = count
                        .checked_mul(4)
                        .ok_or("RGBA8 output byte count overflows")?;
                    let _rgba_lease = reserve_picture_memory(
                        "Halftone",
                        &policy,
                        rgba_bytes as u64,
                        "RGBA8 PNG conversion buffer",
                    )?;
                    let mut rgba = Vec::new();
                    rgba.try_reserve_exact(rgba_bytes)
                        .map_err(|e| format!("Halftone could not allocate RGBA8 buffer: {e}"))?;
                    for sample in &samples {
                        rgba.extend_from_slice(&sample.to_rgba8());
                    }
                    drop(samples);
                    drop(samples_lease);
                    let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                    write_new(output, &png_bytes)?;
                    return Ok(json!({
                        "output": output,
                        "width": w,
                        "height": h,
                        "format": "png",
                        "bit_depth": 8,
                        "frames": 1,
                        "alpha": true,
                        "halftone": report.to_json(&settings),
                    }));
                }
                if source_depth > 8 {
                    write_samples16_as_ppm_streaming("Halftone", output, w, h, &samples, &policy)?;
                } else {
                    write_samples_as_ppm_streaming("Halftone", output, w, h, &samples, &policy)?;
                }
                drop(samples);
                drop(samples_lease);
                let mut result = ppm_result(output, w, h);
                result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
                result["alpha"] = json!(false);
                result["halftone"] = report.to_json(&settings);
                return Ok(result);
            }
        }
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Halftone video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            return halftone_high_depth_video(
                reader,
                output,
                container,
                bitrate_kbps,
                &settings,
                &policy,
                compressed_audio.as_deref(),
            );
        }
    }
    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease = reserve_picture_memory("Halftone", &policy, clip_bytes, "decoded RGBA video clip")?;

    let mut halftone_report: Option<crate::halftone_print::Report> = None;
    for (frame, rgba_frame) in rgba_clip.frames.iter_mut().enumerate() {
        let measured = crate::halftone_print::screen_bytes(
            rgba_frame,
            rgba_clip.width,
            rgba_clip.height,
            &settings,
            frame as u64,
            &policy,
        )?;
        halftone_report = Some(match halftone_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });
    }

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &halftone_report {
        result["halftone"] = report.to_json(&settings);
    }
    Ok(result)
}

/// Still picture output formats supported by `oil_paint_effect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StillOutputFormat {
    Png,
    Ppm,
    Pam,
    Bmp,
    Jpeg,
    Tiff,
    Webp,
    Avif,
    Qoi,
    Tga,
    Farbfeld,
    Jp2,
    J2k,
    Dds,
    Hdr,
}

impl StillOutputFormat {
    fn from_extension(ext: Option<&str>) -> R<Self> {
        match ext {
            Some("png") => Ok(Self::Png),
            Some("ppm") => Ok(Self::Ppm),
            Some("pam") => Ok(Self::Pam),
            Some("bmp") => Ok(Self::Bmp),
            Some("jpg" | "jpeg") => Ok(Self::Jpeg),
            Some("tif" | "tiff") => Ok(Self::Tiff),
            Some("webp") => Ok(Self::Webp),
            Some("avif") => Ok(Self::Avif),
            Some("qoi") => Ok(Self::Qoi),
            Some("tga") => Ok(Self::Tga),
            Some("ff") => Ok(Self::Farbfeld),
            Some("jp2") => Ok(Self::Jp2),
            Some("j2k" | "j2c") => Ok(Self::J2k),
            Some("dds") => Ok(Self::Dds),
            Some("hdr") => Ok(Self::Hdr),
            other => Err(format!(
                "Oil paint picture output must be a PNG, PPM, PAM, BMP, JPEG, TIFF, WebP, AVIF, QOI, TGA, Farbfeld (.ff), JPEG 2000 (.jp2/.j2k/.j2c), DDS, or Radiance HDR (.hdr) file, not {}",
                other.unwrap_or("a file without an extension")
            )),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Ppm => "ppm",
            Self::Pam => "pam",
            Self::Bmp => "bmp",
            Self::Jpeg => "jpeg",
            Self::Tiff => "tiff",
            Self::Webp => "webp",
            Self::Avif => "avif",
            Self::Qoi => "qoi",
            Self::Tga => "tga",
            Self::Farbfeld => "farbfeld",
            Self::Jp2 => "jp2",
            Self::J2k => "j2k",
            Self::Dds => "dds",
            Self::Hdr => "hdr",
        }
    }
}

fn build_isobmff_box(fourcc: &[u8; 4], payload: &[u8]) -> R<Vec<u8>> {
    let size = u32::try_from(
        8usize
            .checked_add(payload.len())
            .ok_or("AVIF ISOBMFF box size overflows")?,
    )
    .map_err(|_| "AVIF ISOBMFF box exceeds 32-bit box size")?;
    let mut out = Vec::new();
    out.try_reserve_exact(size as usize)
        .map_err(|e| format!("Oil paint could not allocate AVIF box: {e}"))?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    Ok(out)
}

/// Encode a still picture as an ISO/IEC 23000-22 AVIF image (spec-compliant
/// AV1 4:4:4 primary item at 8-bit or 12-bit precision, with an optional
/// monochrome AV1 auxiliary alpha item and zero provenance metadata).
#[allow(clippy::too_many_arguments)]
fn encode_avif_still(
    width: u32,
    height: u32,
    high_depth: bool,
    has_alpha: bool,
    primaries: Option<u16>,
    transfer: Option<u16>,
    rgba8: Option<&[u8]>,
    samples16: Option<&[crate::video_filters::Sample16]>,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<(Vec<u8>, u8)> {
    use crate::media_pipeline::av1::encode_av1_still_keyframe;

    let w = width as usize;
    let h = height as usize;
    let count = w.checked_mul(h).ok_or("Picture dimensions overflow")?;
    // Exact reference: AV1 specification §5.5.2 defines 8-bit and 12-bit
    // sample precisions (12-bit is the AV1 / AVIF maximum published depth).
    let bit_depth: u8 = if high_depth { 12 } else { 8 };
    let max_val = f64::from((1u32 << bit_depth) - 1);
    let plane_count = if has_alpha { 4usize } else { 3usize };
    let plane_bytes = u64::try_from(
        count
            .checked_mul(plane_count)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or("AVIF working plane byte count overflows")?,
    )
    .map_err(|_| "AVIF working plane byte count overflows")?;
    let _plane_lease = reserve_picture_memory("Oil paint", policy, plane_bytes, "AVIF YCbCr planes")?;

    let mut y_plane = Vec::new();
    let mut cb_plane = Vec::new();
    let mut cr_plane = Vec::new();
    let mut alpha_plane = Vec::new();
    y_plane
        .try_reserve_exact(count)
        .map_err(|e| format!("Oil paint could not allocate AVIF luma plane: {e}"))?;
    cb_plane
        .try_reserve_exact(count)
        .map_err(|e| format!("Oil paint could not allocate AVIF Cb plane: {e}"))?;
    cr_plane
        .try_reserve_exact(count)
        .map_err(|e| format!("Oil paint could not allocate AVIF Cr plane: {e}"))?;
    if has_alpha {
        alpha_plane
            .try_reserve_exact(count)
            .map_err(|e| format!("Oil paint could not allocate AVIF alpha plane: {e}"))?;
    }

    // Exact reference: ITU-R BT.709 luma matrix constants (Kr = 0.2126,
    // Kg = 0.7152, Kb = 0.0722) in full-range [0, 2^bit_depth - 1] coding.
    const KR: f64 = 0.2126;
    const KG: f64 = 0.7152;
    const KB: f64 = 0.0722;
    let push_pixel = |r: f64,
                      g: f64,
                      b: f64,
                      a: f64,
                      yp: &mut Vec<u16>,
                      cbp: &mut Vec<u16>,
                      crp: &mut Vec<u16>,
                      ap: &mut Vec<u16>| {
        let y = KR * r + KG * g + KB * b;
        let cb = 0.5 + (b - y) / (2.0 * (1.0 - KB));
        let cr = 0.5 + (r - y) / (2.0 * (1.0 - KR));
        // Exact reference: [0, 2^bit_depth - 1] is the AV1 unsigned sample domain.
        yp.push((y * max_val).round().clamp(0.0, max_val) as u16);
        cbp.push((cb * max_val).round().clamp(0.0, max_val) as u16);
        crp.push((cr * max_val).round().clamp(0.0, max_val) as u16);
        if has_alpha {
            ap.push((a * max_val).round().clamp(0.0, max_val) as u16);
        }
    };

    if let Some(samples) = samples16 {
        for s in samples.iter().take(count) {
            push_pixel(
                f64::from(s.r) / 65535.0,
                f64::from(s.g) / 65535.0,
                f64::from(s.b) / 65535.0,
                f64::from(s.a) / 65535.0,
                &mut y_plane,
                &mut cb_plane,
                &mut cr_plane,
                &mut alpha_plane,
            );
        }
    } else if let Some(rgba) = rgba8 {
        for px in rgba.chunks_exact(4).take(count) {
            push_pixel(
                f64::from(px[0]) / 255.0,
                f64::from(px[1]) / 255.0,
                f64::from(px[2]) / 255.0,
                f64::from(px[3]) / 255.0,
                &mut y_plane,
                &mut cb_plane,
                &mut cr_plane,
                &mut alpha_plane,
            );
        }
    } else {
        return Err("Oil paint missing pixel buffer for AVIF output".into());
    }

    // Exact reference: ITU-T H.273 defaults: primaries=1 (BT.709/sRGB),
    // transfer=13 (IEC 61966-2-1 sRGB), matrix=1 (BT.709).
    let cicp_primaries = primaries.unwrap_or(1);
    let cicp_transfer = transfer.unwrap_or(13);
    let (av1c_payload, primary_coded) = encode_av1_still_keyframe(
        w,
        h,
        bit_depth,
        false,
        u8::try_from(cicp_primaries).unwrap_or(1),
        u8::try_from(cicp_transfer).unwrap_or(13),
        1,
        true,
        &y_plane,
        &cb_plane,
        &cr_plane,
    )?;

    let alpha_item = if has_alpha {
        // Exact reference: ISO/IEC 23000-22 §4 specifies monochrome full-range
        // AV1 with unspecified CICP (2, 2, 2) for auxiliary alpha image items.
        Some(encode_av1_still_keyframe(
            w,
            h,
            bit_depth,
            true,
            2,
            2,
            2,
            true,
            &alpha_plane,
            &[],
            &[],
        )?)
    } else {
        None
    };

    // ISO/IEC 23000-22 ftyp box: major=avif, minor=0, compat=avif, mif1, miaf, MA1A.
    let mut ftyp_body = Vec::with_capacity(24);
    ftyp_body.extend_from_slice(b"avif");
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    ftyp_body.extend_from_slice(b"avif");
    ftyp_body.extend_from_slice(b"mif1");
    ftyp_body.extend_from_slice(b"miaf");
    ftyp_body.extend_from_slice(b"MA1A");
    let ftyp = build_isobmff_box(b"ftyp", &ftyp_body)?;

    // hdlr box (ISO/IEC 23008-12 required `pict` handler).
    let mut hdlr_body = Vec::with_capacity(25);
    hdlr_body.extend_from_slice(&[0, 0, 0, 0]); // FullBox v0
    hdlr_body.extend_from_slice(&[0, 0, 0, 0]); // pre_defined
    hdlr_body.extend_from_slice(b"pict");
    hdlr_body.extend_from_slice(&[0u8; 12]); // reserved
    hdlr_body.push(0); // empty name
    let hdlr = build_isobmff_box(b"hdlr", &hdlr_body)?;

    // pitm box (version 0): primary item_id = 1.
    let pitm = build_isobmff_box(b"pitm", &[0, 0, 0, 0, 0, 1])?;

    // iinf box with version-2 infe entries (`av01`).
    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&[0, 0, 0, 0]); // FullBox v0
    let item_count: u16 = if alpha_item.is_some() { 2 } else { 1 };
    iinf_body.extend_from_slice(&item_count.to_be_bytes());
    let mut infe1_body = Vec::with_capacity(13);
    infe1_body.extend_from_slice(&[2, 0, 0, 0]); // FullBox v2, flags=0
    infe1_body.extend_from_slice(&1u16.to_be_bytes()); // item_id=1
    infe1_body.extend_from_slice(&0u16.to_be_bytes()); // item_protection_index=0
    infe1_body.extend_from_slice(b"av01");
    infe1_body.push(0);
    iinf_body.extend_from_slice(&build_isobmff_box(b"infe", &infe1_body)?);
    if alpha_item.is_some() {
        let mut infe2_body = Vec::with_capacity(13);
        infe2_body.extend_from_slice(&[2, 0, 0, 1]); // FullBox v2, flags=1 (hidden auxiliary)
        infe2_body.extend_from_slice(&2u16.to_be_bytes()); // item_id=2
        infe2_body.extend_from_slice(&0u16.to_be_bytes());
        infe2_body.extend_from_slice(b"av01");
        infe2_body.push(0);
        iinf_body.extend_from_slice(&build_isobmff_box(b"infe", &infe2_body)?);
    }
    let iinf = build_isobmff_box(b"iinf", &iinf_body)?;

    // Optional iref box linking auxiliary alpha item 2 -> primary item 1.
    let iref = if alpha_item.is_some() {
        let mut auxl_body = Vec::with_capacity(6);
        auxl_body.extend_from_slice(&2u16.to_be_bytes()); // from_item_id=2
        auxl_body.extend_from_slice(&1u16.to_be_bytes()); // reference_count=1
        auxl_body.extend_from_slice(&1u16.to_be_bytes()); // to_item_id=1
        let auxl = build_isobmff_box(b"auxl", &auxl_body)?;
        let mut iref_body = vec![0, 0, 0, 0]; // FullBox v0
        iref_body.extend_from_slice(&auxl);
        Some(build_isobmff_box(b"iref", &iref_body)?)
    } else {
        None
    };

    // ipco + ipma inside iprp.
    let mut ispe_body = Vec::with_capacity(12);
    ispe_body.extend_from_slice(&[0, 0, 0, 0]);
    ispe_body.extend_from_slice(&width.to_be_bytes());
    ispe_body.extend_from_slice(&height.to_be_bytes());
    let ispe = build_isobmff_box(b"ispe", &ispe_body)?;
    let pixi_color = build_isobmff_box(b"pixi", &[0, 0, 0, 0, 3, bit_depth, bit_depth, bit_depth])?;
    let av1c_color = build_isobmff_box(b"av1C", &av1c_payload)?;
    let mut colr_body = Vec::with_capacity(11);
    colr_body.extend_from_slice(b"nclx");
    colr_body.extend_from_slice(&cicp_primaries.to_be_bytes());
    colr_body.extend_from_slice(&cicp_transfer.to_be_bytes());
    colr_body.extend_from_slice(&1u16.to_be_bytes()); // BT.709 matrix
    colr_body.push(0x80); // full_range_flag = 1
    let colr = build_isobmff_box(b"colr", &colr_body)?;

    let mut ipco_body = Vec::new();
    ipco_body.extend_from_slice(&ispe); // property 1
    ipco_body.extend_from_slice(&pixi_color); // property 2
    ipco_body.extend_from_slice(&av1c_color); // property 3
    ipco_body.extend_from_slice(&colr); // property 4
    if let Some((ref a_av1c, _)) = alpha_item {
        let mut auxc_body = vec![0, 0, 0, 0];
        auxc_body.extend_from_slice(b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0");
        ipco_body.extend_from_slice(&build_isobmff_box(b"auxC", &auxc_body)?); // property 5
        ipco_body.extend_from_slice(&build_isobmff_box(b"pixi", &[0, 0, 0, 0, 1, bit_depth])?); // property 6
        ipco_body.extend_from_slice(&build_isobmff_box(b"av1C", a_av1c)?); // property 7
    }
    let ipco = build_isobmff_box(b"ipco", &ipco_body)?;

    let mut ipma_body = Vec::new();
    ipma_body.extend_from_slice(&[0, 0, 0, 0]); // FullBox v0, flags=0 (1-byte property index)
    ipma_body.extend_from_slice(&u32::from(item_count).to_be_bytes());
    // Item 1: ispe(1), pixi(2), essential av1C(3), colr(4)
    ipma_body.extend_from_slice(&1u16.to_be_bytes());
    ipma_body.push(4);
    ipma_body.extend_from_slice(&[1, 2, 0x80 | 3, 4]);
    if alpha_item.is_some() {
        // Item 2: ispe(1), essential auxC(5), pixi(6), essential av1C(7)
        ipma_body.extend_from_slice(&2u16.to_be_bytes());
        ipma_body.push(4);
        ipma_body.extend_from_slice(&[1, 0x80 | 5, 6, 0x80 | 7]);
    }
    let ipma = build_isobmff_box(b"ipma", &ipma_body)?;

    let mut iprp_body = Vec::with_capacity(ipco.len() + ipma.len());
    iprp_body.extend_from_slice(&ipco);
    iprp_body.extend_from_slice(&ipma);
    let iprp = build_isobmff_box(b"iprp", &iprp_body)?;

    let primary_len =
        u32::try_from(primary_coded.len()).map_err(|_| "AVIF primary item exceeds 32-bit size")?;
    let alpha_len = match &alpha_item {
        Some((_, coded)) => {
            u32::try_from(coded.len()).map_err(|_| "AVIF alpha item exceeds 32-bit size")?
        }
        None => 0,
    };

    let build_meta = |mdat_payload_offset: u32| -> R<Vec<u8>> {
        let mut iloc_body = Vec::new();
        iloc_body.extend_from_slice(&[0, 0, 0, 0]); // FullBox v0
        iloc_body.push(0x44); // offset_size=4, length_size=4
        iloc_body.push(0x00); // base_offset_size=0, reserved=0
        iloc_body.extend_from_slice(&item_count.to_be_bytes());
        // Item 1
        iloc_body.extend_from_slice(&1u16.to_be_bytes());
        iloc_body.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index=0
        iloc_body.extend_from_slice(&1u16.to_be_bytes()); // extent_count=1
        iloc_body.extend_from_slice(&mdat_payload_offset.to_be_bytes());
        iloc_body.extend_from_slice(&primary_len.to_be_bytes());
        if alpha_item.is_some() {
            let alpha_offset = mdat_payload_offset
                .checked_add(primary_len)
                .ok_or("AVIF alpha item offset overflows 32-bit iloc")?;
            iloc_body.extend_from_slice(&2u16.to_be_bytes());
            iloc_body.extend_from_slice(&0u16.to_be_bytes());
            iloc_body.extend_from_slice(&1u16.to_be_bytes());
            iloc_body.extend_from_slice(&alpha_offset.to_be_bytes());
            iloc_body.extend_from_slice(&alpha_len.to_be_bytes());
        }
        let iloc = build_isobmff_box(b"iloc", &iloc_body)?;

        let mut meta_body = vec![0, 0, 0, 0]; // FullBox v0
        meta_body.extend_from_slice(&hdlr);
        meta_body.extend_from_slice(&pitm);
        meta_body.extend_from_slice(&iinf);
        if let Some(ref iref_box) = iref {
            meta_body.extend_from_slice(iref_box);
        }
        meta_body.extend_from_slice(&iprp);
        meta_body.extend_from_slice(&iloc);
        build_isobmff_box(b"meta", &meta_body)
    };

    let meta_size = build_meta(0)?.len();
    let mdat_payload_offset = u32::try_from(
        ftyp.len()
            .checked_add(meta_size)
            .and_then(|n| n.checked_add(8))
            .ok_or("AVIF mdat offset overflows")?,
    )
    .map_err(|_| "AVIF mdat offset exceeds 32-bit iloc range")?;
    let meta = build_meta(mdat_payload_offset)?;

    let mut mdat_payload = Vec::new();
    let total_coded = primary_coded
        .len()
        .checked_add(alpha_item.as_ref().map_or(0, |(_, c)| c.len()))
        .ok_or("AVIF coded data size overflows")?;
    mdat_payload
        .try_reserve_exact(total_coded)
        .map_err(|e| format!("Oil paint could not allocate AVIF mdat payload: {e}"))?;
    mdat_payload.extend_from_slice(&primary_coded);
    if let Some((_, a_coded)) = alpha_item {
        mdat_payload.extend_from_slice(&a_coded);
    }
    let mdat = build_isobmff_box(b"mdat", &mdat_payload)?;

    let mut avif = Vec::new();
    avif.try_reserve_exact(ftyp.len() + meta.len() + mdat.len())
        .map_err(|e| format!("Oil paint could not allocate AVIF output buffer: {e}"))?;
    avif.extend_from_slice(&ftyp);
    avif.extend_from_slice(&meta);
    avif.extend_from_slice(&mdat);
    Ok((avif, bit_depth))
}

/// Encode an uncompressed top-down 24-bit BGR or 32-bit BGRA Targa file with
/// standard TGA 2.0 footer and zero provenance metadata.
fn encode_tga_still(width: u32, height: u32, rgba: &[u8], with_alpha: bool) -> R<Vec<u8>> {
    let w = u16::try_from(width).map_err(|_| "TGA picture width exceeds 65535 pixels")?;
    let h = u16::try_from(height).map_err(|_| "TGA picture height exceeds 65535 pixels")?;
    let bpp: u8 = if with_alpha { 32 } else { 24 };
    let descriptor: u8 = if with_alpha { 0x28 } else { 0x20 }; // top-down origin + 8 alpha bits
    let pixel_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(if with_alpha { 4 } else { 3 }))
        .ok_or("TGA output byte count overflows")?;
    let mut out = Vec::new();
    out.try_reserve_exact(18 + pixel_bytes + 26)
        .map_err(|e| format!("Oil paint could not allocate TGA buffer: {e}"))?;
    let mut header = [0u8; 18];
    header[2] = 2; // uncompressed true-color
    header[12..14].copy_from_slice(&w.to_le_bytes());
    header[14..16].copy_from_slice(&h.to_le_bytes());
    header[16] = bpp;
    header[17] = descriptor;
    out.extend_from_slice(&header);
    for px in rgba.chunks_exact(4) {
        out.push(px[2]);
        out.push(px[1]);
        out.push(px[0]);
        if with_alpha {
            out.push(px[3]);
        }
    }
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(b"TRUEVISION-XFILE.\0");
    Ok(out)
}

/// Write a painted still picture (either 8-bit RGBA or 16-bit `Sample16`) in
/// any supported [`StillOutputFormat`], preserving bit depth and alpha
/// wherever the target format supports them.
#[allow(clippy::too_many_arguments)]
fn write_oil_paint_still(
    output: &Path,
    format: StillOutputFormat,
    w: u32,
    h: u32,
    source_depth: u8,
    has_alpha: bool,
    primaries: Option<u16>,
    transfer: Option<u16>,
    rgba8: Option<&[u8]>,
    samples16: Option<&[crate::video_filters::Sample16]>,
    jpeg_config: &crate::jpeg::encoder::JpegEncoderConfig,
    policy: &crate::memory_budget::BudgetPolicy,
    report_json: Value,
) -> R<Value> {
    let count = (w as usize)
        .checked_mul(h as usize)
        .ok_or("Picture dimensions overflow")?;
    let high_depth = source_depth > 8 && samples16.is_some();

    let to_rgba8 = || -> R<Vec<u8>> {
        if let Some(buf) = rgba8 {
            return Ok(buf.to_vec());
        }
        let samples = samples16.ok_or("Oil paint missing pixel buffer for 8-bit output")?;
        let rgba_bytes = count.checked_mul(4).ok_or("RGBA8 output byte count overflows")?;
        let _lease = reserve_picture_memory(
            "Oil paint",
            policy,
            rgba_bytes as u64,
            "RGBA8 output conversion buffer",
        )?;
        let mut out = Vec::new();
        out.try_reserve_exact(rgba_bytes)
            .map_err(|e| format!("Oil paint could not allocate RGBA8 buffer: {e}"))?;
        for s in samples {
            out.extend_from_slice(&s.to_rgba8());
        }
        Ok(out)
    };

    let to_rgba16 = || -> R<Vec<u16>> {
        let len = count.checked_mul(4).ok_or("RGBA16 output count overflows")?;
        let bytes = len
            .checked_mul(2)
            .ok_or("RGBA16 output byte count overflows")?;
        let _lease = reserve_picture_memory(
            "Oil paint",
            policy,
            bytes as u64,
            "RGBA16 output conversion buffer",
        )?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|e| format!("Oil paint could not allocate RGBA16 buffer: {e}"))?;
        if let Some(samples) = samples16 {
            for s in samples {
                out.extend_from_slice(&[s.r, s.g, s.b, s.a]);
            }
        } else if let Some(buf) = rgba8 {
            for px in buf.chunks_exact(4).take(count) {
                out.extend_from_slice(&[
                    u16::from(px[0]) * 257,
                    u16::from(px[1]) * 257,
                    u16::from(px[2]) * 257,
                    u16::from(px[3]) * 257,
                ]);
            }
        }
        Ok(out)
    };

    match format {
        StillOutputFormat::Png => {
            if high_depth {
                let samples = samples16.unwrap();
                let png_bytes = crate::color_scopes::encode_samples16_png(
                    w,
                    h,
                    |i| {
                        let s = samples[i];
                        [s.r, s.g, s.b, s.a]
                    },
                    has_alpha,
                    primaries,
                    transfer,
                )?;
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 16,
                    "frames": 1,
                    "alpha": has_alpha,
                    "oil_paint": report_json,
                }));
            }
            let rgba = to_rgba8()?;
            let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
            write_new(output, &png_bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "png",
                "bit_depth": 8,
                "frames": 1,
                "alpha": true,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Ppm => {
            if let Some(samples) = samples16 {
                if high_depth {
                    write_samples16_as_ppm_streaming("Oil paint", output, w, h, samples, policy)?;
                } else {
                    write_samples_as_ppm_streaming("Oil paint", output, w, h, samples, policy)?;
                }
            } else {
                let rgba = rgba8.unwrap();
                let row_bytes = (w as usize)
                    .checked_mul(3)
                    .ok_or("PPM row width overflows")?;
                let _row_lease = reserve_picture_memory(
                    "Oil paint",
                    policy,
                    row_bytes as u64,
                    "PPM output row buffer",
                )?;
                let mut row_rgb = Vec::new();
                row_rgb
                    .try_reserve_exact(row_bytes)
                    .map_err(|e| format!("Oil paint could not allocate PPM row buffer: {e}"))?;
                row_rgb.resize(row_bytes, 0);
                write_rgba_as_ppm_streaming(output, w, h, rgba, &mut row_rgb)?;
            }
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(if high_depth { 16 } else { 8 });
            result["alpha"] = json!(false);
            result["oil_paint"] = report_json;
            Ok(result)
        }
        StillOutputFormat::Pam => {
            let maxval = if high_depth { 65_535 } else { 255 };
            let mut out = format!(
                "P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH 4\nMAXVAL {maxval}\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
            )
            .into_bytes();
            if high_depth {
                let rgba16 = to_rgba16()?;
                out.try_reserve_exact(rgba16.len() * 2)
                    .map_err(|e| format!("Oil paint could not allocate PAM buffer: {e}"))?;
                for &s in &rgba16 {
                    out.extend_from_slice(&s.to_be_bytes());
                }
            } else {
                let rgba = to_rgba8()?;
                out.extend_from_slice(&rgba);
            }
            write_new(output, &out)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": if high_depth { 16 } else { 8 },
                "frames": 1,
                "alpha": true,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Bmp => {
            let rgba = to_rgba8()?;
            let mut rgb = Vec::with_capacity(count * 3);
            let mut alpha_plane = if has_alpha {
                Some(Vec::with_capacity(count))
            } else {
                None
            };
            for px in rgba.chunks_exact(4).take(count) {
                rgb.extend_from_slice(&px[0..3]);
                if let Some(plane) = alpha_plane.as_mut() {
                    plane.push(px[3]);
                }
            }
            let bmp_depth = if has_alpha {
                crate::bmp_sequence::BitDepth::Bgra32
            } else {
                crate::bmp_sequence::BitDepth::Bgr24
            };
            let bytes = crate::bmp_sequence::encode_bmp(
                w,
                h,
                &rgb,
                alpha_plane.as_deref(),
                bmp_depth,
                crate::bmp_sequence::RowOrder::BottomUp,
            )?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 8,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Jpeg => {
            let rgba = to_rgba8()?;
            let mut rgb = Vec::with_capacity(count * 3);
            for px in rgba.chunks_exact(4).take(count) {
                let a = f64::from(px[3]) / 255.0;
                rgb.push((f64::from(px[0]) * a).round().clamp(0.0, 255.0) as u8);
                rgb.push((f64::from(px[1]) * a).round().clamp(0.0, 255.0) as u8);
                rgb.push((f64::from(px[2]) * a).round().clamp(0.0, 255.0) as u8);
            }
            let bytes = crate::jpeg::encoder::encode(&rgb, w as usize, h as usize, jpeg_config)?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 8,
                "frames": 1,
                "alpha": false,
                "jpeg_quality": jpeg_config.quality,
                "jpeg_subsampling": jpeg_config.subsampling.label(),
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Tiff => {
            let rgba16 = to_rgba16()?;
            let bits = if high_depth { 16u16 } else { 8u16 };
            let bytes = crate::tiff::encode(
                w,
                h,
                &rgba16,
                has_alpha,
                crate::tiff::PixelFormat::Rgba,
                bits,
                crate::tiff::SampleFormat::Unsigned,
                &crate::tiff::EncodeOptions::default(),
            )?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": bits,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Webp => {
            let rgba = to_rgba8()?;
            // `webp::encode_lossless` expects ARGB byte order.
            let mut argb = Vec::with_capacity(count * 4);
            for px in rgba.chunks_exact(4).take(count) {
                argb.push(if has_alpha { px[3] } else { 255 });
                argb.push(px[0]);
                argb.push(px[1]);
                argb.push(px[2]);
            }
            let bytes = crate::webp::encode_lossless(&argb, w as usize, h as usize, has_alpha)?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 8,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Avif => {
            let (bytes, bit_depth) = encode_avif_still(
                w,
                h,
                high_depth,
                has_alpha,
                primaries,
                transfer,
                rgba8,
                samples16,
                policy,
            )?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": bit_depth,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Qoi => {
            let rgba = to_rgba8()?;
            let channels = if has_alpha {
                crate::qoi_sequence::ChannelMode::Rgba
            } else {
                crate::qoi_sequence::ChannelMode::Rgb
            };
            let mut enc = crate::qoi_sequence::QoiEncoder::new(
                w as usize,
                h as usize,
                channels,
                crate::qoi_sequence::ColorSpace::Srgb,
            );
            let row_stride = (w as usize) * 4;
            for y in 0..(h as usize) {
                enc.write_row(&rgba[y * row_stride..(y + 1) * row_stride])?;
            }
            let bytes = enc.finish();
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 8,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Tga => {
            let rgba = to_rgba8()?;
            let bytes = encode_tga_still(w, h, &rgba, has_alpha)?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 8,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Farbfeld => {
            let rgba16 = to_rgba16()?;
            let bytes = crate::farbfeld_sequence::encode_farbfeld(w, h, &rgba16)?;
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 16,
                "frames": 1,
                "alpha": true,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Jp2 | StillOutputFormat::J2k => {
            let depth = if high_depth { 16u8 } else { 8u8 };
            let comp_count = if has_alpha { 4usize } else { 3usize };
            let mut planes: Vec<Vec<i64>> = (0..comp_count)
                .map(|_| Vec::with_capacity(count))
                .collect();
            if high_depth {
                let samples = samples16.unwrap();
                for s in samples.iter().take(count) {
                    planes[0].push(i64::from(s.r));
                    planes[1].push(i64::from(s.g));
                    planes[2].push(i64::from(s.b));
                    if has_alpha {
                        planes[3].push(i64::from(s.a));
                    }
                }
            } else {
                let rgba = to_rgba8()?;
                for px in rgba.chunks_exact(4).take(count) {
                    planes[0].push(i64::from(px[0]));
                    planes[1].push(i64::from(px[1]));
                    planes[2].push(i64::from(px[2]));
                    if has_alpha {
                        planes[3].push(i64::from(px[3]));
                    }
                }
            }
            let roles = [
                crate::jpeg2000::codestream::ChannelRole::Color(1),
                crate::jpeg2000::codestream::ChannelRole::Color(2),
                crate::jpeg2000::codestream::ChannelRole::Color(3),
                crate::jpeg2000::codestream::ChannelRole::Alpha,
            ];
            let components = planes
                .into_iter()
                .enumerate()
                .map(|(idx, data)| crate::jpeg2000::codestream::Component {
                    width: w as usize,
                    height: h as usize,
                    bit_depth: depth,
                    signed: false,
                    xrsiz: 1,
                    yrsiz: 1,
                    role: roles[idx],
                    samples: data,
                })
                .collect();
            let img = crate::jpeg2000::codestream::J2kImage {
                width: w as usize,
                height: h as usize,
                components,
                color_space: crate::jpeg2000::codestream::ColorSpace::Srgb,
            };
            let mut params = crate::jpeg2000::codestream::CodestreamEncodeParams::default();
            params.lossless = true;
            // Exact reference: ISO/IEC 15444-1 dyadic wavelet decomposition
            // admits at most floor(log2(min(width, height))) levels.
            params.decomposition_levels = params
                .decomposition_levels
                .min((w.min(h) as f64).log2().floor().max(0.0) as u8);
            let bytes = if format == StillOutputFormat::Jp2 {
                crate::jpeg2000::jp2::encode_jp2(&img, &params)?
            } else {
                crate::jpeg2000::codestream::encode_codestream(&img, &params)?
            };
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": depth,
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Dds => {
            let bytes = if high_depth {
                let rgba16 = to_rgba16()?;
                let (encoded, _) = crate::dds_sequence::encode_dds_16(
                    &rgba16,
                    w,
                    h,
                    None,
                    crate::dds_sequence::Compression::UncompressedRgba16,
                    crate::dds_sequence::HeaderStyle::Dx10,
                    false,
                    if has_alpha {
                        crate::dds_sequence::AlphaMode::Source
                    } else {
                        crate::dds_sequence::AlphaMode::Opaque
                    },
                    0,
                )?;
                encoded
            } else {
                let rgba = to_rgba8()?;
                crate::dds_sequence::encode_dds(
                    &rgba,
                    w,
                    h,
                    None,
                    crate::dds_sequence::Compression::UncompressedRgba,
                    crate::dds_sequence::HeaderStyle::Classic,
                    false,
                    if has_alpha {
                        crate::dds_sequence::AlphaMode::Source
                    } else {
                        crate::dds_sequence::AlphaMode::Opaque
                    },
                )?
            };
            write_new(output, &bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": if high_depth { 16 } else { 8 },
                "frames": 1,
                "alpha": has_alpha,
                "oil_paint": report_json,
            }))
        }
        StillOutputFormat::Hdr => {
            let mut linear = Vec::with_capacity(count);
            if let Some(samples) = samples16 {
                for s in samples.iter().take(count) {
                    linear.push([
                        still_srgb_to_linear(f64::from(s.r) / 65535.0),
                        still_srgb_to_linear(f64::from(s.g) / 65535.0),
                        still_srgb_to_linear(f64::from(s.b) / 65535.0),
                    ]);
                }
            } else if let Some(rgba) = rgba8 {
                for px in rgba.chunks_exact(4).take(count) {
                    linear.push([
                        still_srgb_to_linear(f64::from(px[0]) / 255.0),
                        still_srgb_to_linear(f64::from(px[1]) / 255.0),
                        still_srgb_to_linear(f64::from(px[2]) / 255.0),
                    ]);
                }
            }
            let encoded =
                crate::radiance_hdr::try_encode_frame(&linear, w, h, true, 1.0, true, None)?;
            write_new(output, encoded.as_bytes())?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": format.label(),
                "bit_depth": 16,
                "frames": 1,
                "alpha": false,
                "oil_paint": report_json,
            }))
        }
    }
}

/// Paint a picture with brush strokes and write the result.
fn oil_paint_jpeg_encoder_config(x: &Value) -> R<crate::jpeg::encoder::JpegEncoderConfig> {
    let quality = match x.get("jpeg_quality") {
        None => 92,
        Some(value) => value
            .as_u64()
            .filter(|quality| (1..=100).contains(quality))
            .ok_or("jpeg_quality must be an integer from 1 through 100")?,
    };
    let subsampling = match x.get("jpeg_subsampling") {
        None => "444",
        Some(value) => value
            .as_str()
            .ok_or("jpeg_subsampling must be 444, 422, or 420")?,
    };
    let subsampling = match subsampling {
        "444" => crate::jpeg::encoder::JpegSubsampling::FourFourFour,
        "422" => crate::jpeg::encoder::JpegSubsampling::FourTwoTwo,
        "420" => crate::jpeg::encoder::JpegSubsampling::FourTwoZero,
        _ => return Err("jpeg_subsampling must be 444, 422, or 420".into()),
    };
    Ok(crate::jpeg::encoder::JpegEncoderConfig {
        quality: quality as u8,
        subsampling,
        ..Default::default()
    })
}

fn oil_paint_effect_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The oil painting request must be a JSON object")?;
    crate::oil_paint::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::oil_paint::Settings::from_json(x)?;
    let jpeg_config = oil_paint_jpeg_encoder_config(x)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        let format = StillOutputFormat::from_extension(out_ext.as_deref())?;
        match read_still_picture(source, &policy, "Oil paint")? {
            StillPicture::Bytes {
                width: w,
                height: h,
                mut pixels,
                _lease,
            } => {
                let report = crate::oil_paint::paint_bytes(
                    &mut pixels,
                    w as usize,
                    h as usize,
                    &settings,
                    None,
                    &policy,
                )?;
                return write_oil_paint_still(
                    output,
                    format,
                    w,
                    h,
                    8,
                    false,
                    None,
                    None,
                    Some(&pixels),
                    None,
                    &jpeg_config,
                    &policy,
                    report.to_json(&settings),
                );
            }
            StillPicture::Samples {
                width: w,
                height: h,
                depth: source_depth,
                has_alpha,
                primaries,
                transfer,
                pixels: mut samples,
                _lease: samples_lease,
            } => {
                let report = crate::oil_paint::paint_samples(
                    &mut samples,
                    w as usize,
                    h as usize,
                    &settings,
                    None,
                    &policy,
                )?;
                let result = write_oil_paint_still(
                    output,
                    format,
                    w,
                    h,
                    source_depth,
                    has_alpha,
                    primaries,
                    transfer,
                    None,
                    Some(&samples),
                    &jpeg_config,
                    &policy,
                    report.to_json(&settings),
                );
                drop(samples);
                drop(samples_lease);
                return result;
            }
        }
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Oil paint video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            let mut report: Option<crate::oil_paint::Report> = None;
            let mut memory = crate::oil_paint::FrameMemory::new(
                reader.header().width as usize,
                reader.header().height as usize,
                &policy,
            )?;
            let mut result = precision_video_pipeline(
                reader,
                output,
                container,
                bitrate_kbps,
                "Oil paint",
                &policy,
                compressed_audio.as_deref(),
                |samples, width, height, frame| {
                    let measured = crate::oil_paint::paint_samples(
                        samples,
                        width,
                        height,
                        &settings,
                        Some(&mut memory),
                        &policy,
                    )?;
                    match report.take() {
                        Some(mut into) => {
                            into.merge(&measured);
                            report = Some(into);
                        }
                        None => report = Some(measured),
                    }
                    let _ = frame;
                    Ok(())
                },
            )?;
            if let Some(report) = &report {
                result["oil_paint"] = report.to_json(&settings);
            }
            return Ok(result);
        }
    }
    let mut rgba_clip =
        crate::footage::read_rgba(source, compressed_audio.is_none()).map_err(|e| {
            let path_text = source.display().to_string();
            if e.contains(&path_text) {
                e
            } else {
                format!("{path_text}: {e}")
            }
        })?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease =
        reserve_picture_memory("Oil paint", &policy, clip_bytes, "decoded RGBA video clip")?;

    // The memory carries the direction of the frame before, so the strokes
    // hold their place from one frame of the clip to the next.
    let mut memory =
        crate::oil_paint::FrameMemory::new(rgba_clip.width, rgba_clip.height, &policy)?;
    let mut oil_paint_report: Option<crate::oil_paint::Report> = None;
    for rgba_frame in rgba_clip.frames.iter_mut() {
        let measured = crate::oil_paint::paint_bytes(
            rgba_frame,
            rgba_clip.width,
            rgba_clip.height,
            &settings,
            Some(&mut memory),
            &policy,
        )?;
        oil_paint_report = Some(match oil_paint_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });
    }

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &oil_paint_report {
        result["oil_paint"] = report.to_json(&settings);
    }
    Ok(result)
}

/// Write a high-depth (10/12/16-bit) or HDR video clip frame by frame at full
/// 16-bit precision without 8-bit truncation, into a matching high-depth MOV,
/// MKV, or MP4 container with staged atomic publication.
///
/// The transform is given the pixels of one frame, so an operation lays its
/// own effect over the clip while the container work is written once.
fn precision_video_pipeline<F>(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    label: &str,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
    mut transform: F,
) -> R<Value>
where
    F: FnMut(&mut [crate::video_filters::Sample16], usize, usize, usize) -> R<()>,
{
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    use crate::footage::{pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame};
    use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
    use crate::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    use disc_library::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighDepthCodec {
        Rgba16,
        Yuv16,
        V210,
        HevcIntra,
    }

    struct StagedOutput(std::path::PathBuf);
    impl Drop for StagedOutput {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let header = reader.header().clone();
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("Source has no video frames".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Source has an invalid picture rate".into());
    }
    let width = header.width;
    let height = header.height;
    let width_u32 = u32::try_from(width).map_err(|_| "Video width exceeds renderer range")?;
    let height_u32 = u32::try_from(height).map_err(|_| "Video height exceeds renderer range")?;
    let frame_count = header.frame_count;
    let fps = header.fps;
    let color = header.color;

    let hevc_aligned = |chroma: ChromaSubsampling| -> bool {
        let (sw, sh) = match chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        width >= 2 && height >= 2 && width % sw == 0 && height % sh == 0
    };

    let (codec_kind, target_depth, target_chroma, out_alpha) = if header.has_alpha {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    } else if header.bit_depth >= 16 {
        if header.is_native_yuv {
            (HighDepthCodec::Yuv16, 16u8, header.chroma, false)
        } else {
            (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
        }
    } else if header.bit_depth == 10
        && header.chroma == ChromaSubsampling::Yuv422
        && width % 2 == 0
        && container != "mp4"
    {
        (HighDepthCodec::V210, 10u8, ChromaSubsampling::Yuv422, false)
    } else if hevc_aligned(header.chroma) {
        (
            HighDepthCodec::HevcIntra,
            // The exact reference values are the ITU-T H.265 Main 10 profile's
            // own bit-depth range: 8 to 12 bits per sample. A source deeper
            // than the profile carries is encoded at the profile maximum.
            header.bit_depth.clamp(8, 12),
            header.chroma,
            false,
        )
    } else {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    };

    let codec_label = match codec_kind {
        HighDepthCodec::Rgba16 => "b64a",
        HighDepthCodec::Yuv16 => "yuv16",
        HighDepthCodec::V210 => "v210",
        HighDepthCodec::HevcIntra => "hevc_intra",
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("Video frame dimensions overflow")?;
    let sample_frame_bytes = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit video frame byte size overflows")?,
    )
    .map_err(|_| "16-bit video frame byte size overflows")?;
    let _frame_lease = reserve_picture_memory(
        label,
        policy,
        sample_frame_bytes,
        "16-bit high-depth video working frame",
    )?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("{label} could not allocate 16-bit video frame: {e}"))?;

    let use_compressed_audio = container != "mkv"
        && compressed_audio.is_some_and(|tracks| !tracks.is_empty());
    let decoded_audio = if !use_compressed_audio && header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = use_compressed_audio || !decoded_audio.is_empty();

    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(label);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tag = label.to_ascii_lowercase().replace(' ', "-");
    let staged_path = parent.join(format!(
        ".{file_name}.{tag}-stage-{}-{nanos}.{container}",
        std::process::id()
    ));
    let _staged_guard = StagedOutput(staged_path.clone());

    let fps_rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1))
        .max(1) as u32;
    let frame_dur_ns =
        (u128::from(fps.1) * 1_000_000_000 / u128::from(fps.0.max(1))) as u64;

    enum HighDepthSink {
        Mp4 {
            writer: Mp4Writer,
            hevc: Option<HevcPrecisionIntraEncoder>,
            audio_encoders: Vec<(usize, AacEncoder)>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_sink = if container == "mkv" {
        let mut enc_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width,
            height,
            fps,
            bitrate_kbps,
            decoded_audio.first().map(|a| (a.sample_rate, a.channels)),
        );
        enc_opts.video_bit_depth = target_depth;
        enc_opts.color_primaries = color.primaries;
        enc_opts.transfer_characteristics = color.transfer_characteristics;
        enc_opts.matrix_coefficients = color.matrix_coefficients;
        enc_opts.full_range = color.full_range;
        enc_opts.write_colr_nclx = true;
        enc_opts.audio_codec = RecordingAudioCodec::Aac;
        let audio_meta: Vec<(u32, usize, [u8; 3], String)> = decoded_audio
            .iter()
            .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
            .collect();
        let mut hevc = None;
        let (fourcc, cfg): ([u8; 4], Vec<u8>) = match codec_kind {
            HighDepthCodec::Rgba16 => (*b"b64a", Vec::new()),
            HighDepthCodec::Yuv16 => (yuv16_fourcc(target_chroma), Vec::new()),
            HighDepthCodec::V210 => (*b"v210", Vec::new()),
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                let hvcc = enc.hvcc();
                hevc = Some(enc);
                (*b"hvc1", hvcc)
            }
        };
        let sink = PrecisionMatroskaSink::create(&staged_path, &enc_opts, fourcc, &cfg, &audio_meta)?;
        HighDepthSink::Mkv { sink, hevc }
    } else {
        let mut writer = Mp4Writer::create_exclusive(
            &staged_path,
            width_u32,
            height_u32,
            fps_rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        writer.set_brand(if container == "mov" {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let mut hevc = None;
        match codec_kind {
            HighDepthCodec::Rgba16 => {
                writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                writer.set_video_sample_depth(0x0040);
            }
            HighDepthCodec::Yuv16 => {
                writer.set_video_codec(yuv16_fourcc(target_chroma), [0; 4], Vec::new());
            }
            HighDepthCodec::V210 => {
                writer.set_video_codec(*b"v210", [0; 4], Vec::new());
            }
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                hevc = Some(enc);
            }
        }
        let mut audio_encoders = Vec::new();
        if use_compressed_audio {
            if let Some(tracks) = compressed_audio {
                if let Some(first) = tracks.first() {
                    writer.set_video_delay_ms(first.video_delay_ms)?;
                }
                for track in tracks {
                    let index = writer.add_audio(track.spec.clone());
                    writer.set_audio_media_start(index, track.media_start)?;
                }
            }
        } else {
            for track in &decoded_audio {
                let rate = if matches!(
                    track.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    track.sample_rate
                } else {
                    48_000
                };
                // Exact reference: when `bitrate_kbps` is 0, use the encoder's
                // default audio bitrate; otherwise 1 kbps is the positive
                // integer floor (matching `AacEncoder::with_config`).
                let audio_kbps = if bitrate_kbps == 0 {
                    crate::media_pipeline::aac::AacEncoderConfig::default().bitrate_kbps
                } else {
                    (bitrate_kbps / 8).max(1)
                };
                let enc = AacEncoder::new(rate, track.channels as u16, audio_kbps);
                let index = writer.add_audio(AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                audio_encoders.push((index, enc));
            }
        }
        HighDepthSink::Mp4 {
            writer,
            hevc,
            audio_encoders,
        }
    };

    for frame_index in 0..frame_count {
        let pframe = reader.load_frame(frame_index)?;
        let pic_in = match pframe {
            PrecisionFrame::Rgb16(pic) => pic,
            PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
        };
        samples.clear();
        let src_rgb = pic_in.pixels();
        let src_alpha = pic_in.alpha();
        for i in 0..pixel_count {
            let c = src_rgb[i];
            samples.push(crate::video_filters::Sample16 {
                r: c.r,
                g: c.g,
                b: c.b,
                a: src_alpha.map_or(65535, |plane| plane[i]),
            });
        }
        drop(pic_in);

        transform(&mut samples, width, height, frame_index)?;

        let mut rgb_out = Vec::with_capacity(pixel_count);
        let mut alpha_out = if out_alpha {
            Some(Vec::with_capacity(pixel_count))
        } else {
            None
        };
        for s in &samples {
            rgb_out.push(Colour::new(s.r, s.g, s.b));
            if let Some(ref mut a) = alpha_out {
                a.push(s.a);
            }
        }
        let pic_out = Picture::with_alpha(width_u32, height_u32, rgb_out, alpha_out)
            .map_err(|e| e.to_string())?;
        let pts_ns = (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
            / u128::from(fps.0.max(1))) as u64;

        match &mut active_sink {
            HighDepthSink::Mp4 { writer, hevc, .. } => match codec_kind {
                HighDepthCodec::Rgba16 => {
                    let packed = pack_b64a(&pic_out);
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::Yuv16 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                    let (_, packed) = pack_yuv16(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::V210 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                    let packed = pack_v210(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::HevcIntra => {
                    let yuv = YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                    let sample = hevc
                        .as_ref()
                        .expect("HEVC intra encoder")
                        .encode_idr_hvcc(&yuv)?;
                    writer.write_video_sample(&sample, true)?;
                }
            },
            HighDepthSink::Mkv { sink, hevc } => {
                let packet = match codec_kind {
                    HighDepthCodec::Rgba16 => pack_b64a(&pic_out),
                    HighDepthCodec::Yuv16 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        packed
                    }
                    HighDepthCodec::V210 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                        pack_v210(&yuv)?
                    }
                    HighDepthCodec::HevcIntra => {
                        let yuv = YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                        hevc.as_ref()
                            .expect("HEVC intra encoder")
                            .encode_idr_hvcc(&yuv)?
                    }
                };
                sink.write_video_packet(TimedPacket {
                    data: &packet,
                    pts_ns,
                    duration_ns: frame_dur_ns,
                    keyframe: true,
                })?;
            }
        }
    }

    match active_sink {
        HighDepthSink::Mp4 {
            mut writer,
            audio_encoders,
            ..
        } => {
            if use_compressed_audio {
                if let Some(tracks) = compressed_audio {
                    for (index, track) in tracks.iter().enumerate() {
                        for (sample, duration) in track.samples.iter().zip(&track.durations) {
                            let mut sample = sample.clone();
                            mp4::clean_aac_sample(&mut sample)?;
                            writer.write_audio_sample_with_duration(index, &sample, *duration)?;
                        }
                    }
                }
            } else {
                for ((track, enc), sound) in audio_encoders.iter().zip(&decoded_audio) {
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
                    for sample in enc.encode_pcm(&pcm, 0) {
                        writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
                        writer.write_audio_sample(*track, &sample.data)?;
                    }
                }
            }
            writer.finish()?;
        }
        HighDepthSink::Mkv { mut sink, .. } => {
            if !decoded_audio.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = decoded_audio
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    crate::queue::publish(&staged_path, output)
        .map_err(|e| format!("Cannot publish {} without overwriting: {e}", output.display()))?;

    let mut result = json!({
        "output": output,
        "width": width_u32,
        "height": height_u32,
        "frames": frame_count,
        "format": "video",
        "container": container,
        "codec": codec_label,
        "bit_depth": target_depth,
        "alpha": out_alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    Ok(result)
}


/// Convert a product-owned posterize report to the shared operation boundary JSON value.
fn posterize_report_json(
    report: &crate::posterize_effect::Report,
    settings: &crate::posterize_effect::Settings,
) -> R<Value> {
    serde_json::from_str(&report.to_json(settings).to_json_string())
        .map_err(|e| format!("Posterize report serialization error: {e}"))
}

/// Reduce every colour channel of a picture or a clip to a number of levels.
///
/// The ladder, the dither and the strength carry over the whole source, and
/// the keyframes carry them over the timeline of a clip.
fn posterize_effect_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The posterize request must be a JSON object")?;
    crate::posterize_effect::validate_request_fields(fields.keys().map(String::as_str))?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::posterize_effect::Settings::from_json_str(&x.to_string())?;
    refuse_key_destination(output)?;
    let workers = crate::posterize_effect::effective_workers(settings.workers, &policy);
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        return posterize_still(
            source,
            output,
            out_ext.as_deref(),
            &settings,
            workers,
            &policy,
        );
    }
    posterize_clip(
        source,
        output,
        out_ext.as_deref(),
        bitrate_kbps,
        &settings,
        workers,
        &policy,
    )
}

/// Reduce the colour channels of a still picture to a number of levels.
///
/// An 8-bit still executes directly in the 8-bit sample domain `[0, 255]` so
/// `changed_pixels` matches the exact written 8-bit artifact. A 16-bit still
/// executes in full 16-bit `[0, 65535]` precision and writes 16-bit output.
fn posterize_still(
    source: &Path,
    output: &Path,
    out_ext: Option<&str>,
    settings: &crate::posterize_effect::Settings,
    workers: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Value> {
    let format = match out_ext {
        Some("png") => "png",
        Some("ppm") => "ppm",
        other => {
            return Err(format!(
                "Posterize picture output must be a PNG or PPM file, not {}",
                other.unwrap_or("a file without an extension")
            ))
        }
    };
    let frame_settings = settings.at(0);
    let is_ppm_source = source
        .extension()
        .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
    if is_ppm_source {
        // Fast 8-bit streaming path for 8-bit binary P6 PPMs (`maxval = 255`).
        // 16-bit P6 PPMs (`maxval = 65535`) and extensionless non-PPM stills
        // fall through to `decode_still_picture`, which preserves full 16-bit
        // precision.
        if let Ok((w, h, mut reader)) = open_ppm_stream(source) {
            use std::io::Read;
            let width = w as usize;
            let height = h as usize;
            let count = width
                .checked_mul(height)
                .ok_or("Picture dimensions overflow")?;
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA picture byte count overflows")?;
            let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
            let total_bytes = u64::try_from(
                rgba_bytes
                    .checked_add(row_bytes)
                    .ok_or("Picture buffer byte count overflows")?,
            )
            .map_err(|_| "Picture buffer byte count overflows")?;
            let _frame_lease = reserve_picture_memory(
                "Posterize",
                policy,
                total_bytes,
                "decoded RGBA picture buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Posterize could not allocate RGBA picture: {e}"))?;
            rgba.resize(rgba_bytes, 0);
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Posterize could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            for y in 0..height {
                reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
                let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    // Opaque 8-bit alpha ceiling (`u8::MAX = 255`; ISO/IEC 15948 PNG).
                    dst[3] = 255;
                }
            }
            let report = crate::posterize_effect::posterize_bytes(
                &mut rgba,
                width,
                height,
                frame_settings,
                workers,
                settings.accelerator,
                policy,
            )?;
            let posterize_json = posterize_report_json(&report, settings)?;
            if format == "png" {
                let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 8,
                    "frames": 1,
                    "alpha": true,
                    "posterize": posterize_json,
                }));
            }
            write_rgba_as_ppm_streaming(output, w, h, &rgba, &mut row_rgb)?;
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(8);
            result["alpha"] = json!(false);
            result["posterize"] = posterize_json;
            return Ok(result);
        }
    }

    // Any still that did not take the 8-bit PPM fast path (including 16-bit
    // P6 PPMs with `maxval = 65535`, PNG, BMP, and JPEG) is decoded through
    // `decode_still_picture` under a reserved lease, and the source bytes and
    // decoded planes are dropped as soon as they have been read.
    let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
    enum DecodedStill {
        Rgba8(Vec<u8>, crate::memory_budget::DispatchLease),
        Samples16(
            Vec<crate::video_filters::Sample16>,
            crate::memory_budget::DispatchLease,
        ),
    }
    let (w, h, source_depth, has_alpha, primaries, transfer, decoded_buf) = {
        let _file_lease =
            reserve_picture_memory("Posterize", policy, file_len, "source picture file")?;
        let bytes = fs::read(source).map_err(|e| e.to_string())?;
        let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
        drop(bytes);
        drop(_file_lease);
        // PNG/PPM 32-bit unsigned image dimension limit (`u32::MAX = 4_294_967_295`).
        let w = u32::try_from(frame.width).map_err(|_| "Picture width exceeds renderer range")?;
        let h = u32::try_from(frame.height).map_err(|_| "Picture height exceeds renderer range")?;
        let source_depth = frame.depth;
        let has_alpha = frame.alpha.is_some();
        let primaries = frame.primaries;
        let transfer = frame.transfer;
        let count = frame
            .width
            .checked_mul(frame.height)
            .ok_or("Picture dimensions overflow")?;
        if source_depth <= 8 {
            // Execute 8-bit stills directly in `[0, 255]` so `changed_pixels`
            // describes the exact written 8-bit output bytes without 16->8 rounding drift.
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA8 picture byte count overflows")?;
            let rgba_lease = reserve_picture_memory(
                "Posterize",
                policy,
                rgba_bytes as u64,
                "8-bit still picture buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Posterize could not allocate 8-bit picture: {e}"))?;
            let (red, green, blue) = frame.display_rgb();
            for i in 0..count {
                // Exact 16-bit (0..=65535) to 8-bit (0..=255) scale: 65535 / 255 = 257,
                // half-up rounding bias 128 = 257 / 2; opaque default = 255 (`u8::MAX`).
                let alpha = frame
                    .alpha
                    .as_ref()
                    .map_or(255, |plane| ((u32::from(plane[i]) + 128) / 257) as u8);
                rgba.extend_from_slice(&[red[i], green[i], blue[i], alpha]);
            }
            (
                w,
                h,
                source_depth,
                has_alpha,
                primaries,
                transfer,
                DecodedStill::Rgba8(rgba, rgba_lease),
            )
        } else {
            let samples_bytes = u64::try_from(
                count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit picture byte count overflows")?,
            )
            .map_err(|_| "16-bit picture byte count overflows")?;
            let samples_lease = reserve_picture_memory(
                "Posterize",
                policy,
                samples_bytes,
                "16-bit still picture buffer",
            )?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("Posterize could not allocate 16-bit picture: {e}"))?;
            for i in 0..count {
                samples.push(crate::video_filters::Sample16 {
                    r: frame.red[i],
                    g: frame.green[i],
                    b: frame.blue[i],
                    // Opaque 16-bit alpha ceiling (`u16::MAX = 65535`; ISO/IEC 15948 PNG).
                    a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
                });
            }
            (
                w,
                h,
                source_depth,
                has_alpha,
                primaries,
                transfer,
                DecodedStill::Samples16(samples, samples_lease),
            )
        }
    };

    match decoded_buf {
        DecodedStill::Rgba8(mut rgba, rgba_lease) => {
            let report = crate::posterize_effect::posterize_bytes(
                &mut rgba,
                w as usize,
                h as usize,
                frame_settings,
                workers,
                settings.accelerator,
                policy,
            )?;
            let posterize_json = posterize_report_json(&report, settings)?;
            if format == "png" {
                let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                drop(rgba);
                drop(rgba_lease);
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 8,
                    "frames": 1,
                    "alpha": has_alpha,
                    "posterize": posterize_json,
                }));
            }
            let row_bytes = (w as usize)
                .checked_mul(3)
                .ok_or("PPM row width overflows")?;
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Posterize could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            write_rgba_as_ppm_streaming(output, w, h, &rgba, &mut row_rgb)?;
            drop(rgba);
            drop(rgba_lease);
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(8);
            result["alpha"] = json!(false);
            result["posterize"] = posterize_json;
            Ok(result)
        }
        DecodedStill::Samples16(mut samples, samples_lease) => {
            let report = crate::posterize_effect::posterize_samples(
                &mut samples,
                w as usize,
                h as usize,
                frame_settings,
                workers,
                settings.accelerator,
                policy,
            )?;
            let posterize_json = posterize_report_json(&report, settings)?;
            if format == "png" {
                let png_bytes = crate::color_scopes::encode_samples16_png(
                    w,
                    h,
                    |i| {
                        let s = samples[i];
                        [s.r, s.g, s.b, s.a]
                    },
                    has_alpha,
                    primaries,
                    transfer,
                )?;
                drop(samples);
                drop(samples_lease);
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 16,
                    "frames": 1,
                    "alpha": has_alpha,
                    "posterize": posterize_json,
                }));
            }
            if source_depth > 8 {
                write_samples16_as_ppm_streaming("Posterize", output, w, h, &samples, policy)?;
            } else {
                write_samples_as_ppm_streaming("Posterize", output, w, h, &samples, policy)?;
            }
            drop(samples);
            drop(samples_lease);
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
            result["alpha"] = json!(false);
            result["posterize"] = posterize_json;
            Ok(result)
        }
    }
}

/// Reduce the colour channels of a clip to a number of levels.
///
/// The frames of a clip stand on their own, so they are reduced on several
/// workers at once. A frame outside the active range is written unchanged.
fn posterize_clip(
    source: &Path,
    output: &Path,
    out_ext: Option<&str>,
    bitrate_kbps: u32,
    settings: &crate::posterize_effect::Settings,
    workers: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Value> {
    let container = match out_ext {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Posterize video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    // Two-frame sequential read cache (current + lookahead) matching sibling zero-radius clip painters.
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            return posterize_high_depth_video(
                reader,
                output,
                container,
                bitrate_kbps,
                settings,
                workers,
                policy,
                compressed_audio.as_deref(),
            );
        }
    }
    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease =
        reserve_picture_memory("Posterize", policy, clip_bytes, "decoded RGBA video clip")?;
    let report = crate::posterize_effect::posterize_clip(
        &mut rgba_clip.frames,
        rgba_clip.width,
        rgba_clip.height,
        rgba_clip.fps,
        settings,
        workers,
        policy,
    )?;
    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    Ok(json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
        "posterize": posterize_report_json(&report, settings)?,
    }))
}

fn is_privacy_still_source(path: &Path) -> bool {
    is_still_source(path)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("pic"))
}

/// Hide the regions of a still picture or of every frame of a clip.
///
/// The input file is left alone. High-bit and HDR sources retain their full
/// precision (16-bit PNG/PPM, linear float Radiance HDR, and 10/12/16-bit or
/// HDR video). All frame and effect scratch memory is reserved in the active
/// resource budget before decoding and allocation.
fn parse_privacy_json(text: String) -> Value {
    serde_json::from_str(&text).unwrap_or(Value::Null)
}

fn privacy_samples_from_decoded_frame(
    frame: crate::color_scopes::Frame,
    decoded_frame_lease: Option<crate::memory_budget::DispatchLease>,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<crate::privacy_pixelation::BudgetedVec<crate::video_filters::Sample16>> {
    let count = frame
        .width
        .checked_mul(frame.height)
        .ok_or("Privacy picture dimensions overflow")?;
    let mut samples = crate::privacy_pixelation::BudgetedVec::with_capacity(
        count,
        policy,
        "16-bit still picture",
    )?;
    for index in 0..count {
        samples.data.push(crate::video_filters::Sample16 {
            r: frame.red[index],
            g: frame.green[index],
            b: frame.blue[index],
            a: frame.alpha.as_ref().map_or(65535, |plane| plane[index]),
        });
    }
    drop(frame);
    drop(decoded_frame_lease);
    Ok(samples)
}

fn privacy_pixelation_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let request_text = x.to_string();
    crate::privacy_pixelation::validate_request_json_str(&request_text)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::privacy_pixelation::Settings::from_json_str(&request_text)?;
    refuse_key_destination(output)?;
    if is_privacy_still_source(source) {
        privacy_pixelation_still(source, output, &settings, &policy)
    } else {
        privacy_pixelation_video(source, output, &settings, &policy, bitrate_kbps)
    }
}

/// Write 16-bit masked samples into any supported still output format while
/// accounting for every encoding buffer in `policy`.
#[allow(clippy::too_many_arguments)]
fn write_privacy_samples_still(
    output: &Path,
    format: &str,
    w: u32,
    h: u32,
    source_depth: u8,
    has_alpha: bool,
    primaries: Option<u16>,
    transfer: Option<u16>,
    samples: &[crate::video_filters::Sample16],
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<(u8, bool)> {
    // ITU-T H.273 / ISO/IEC 23091-2 CICP codes: transfer 16 = SMPTE ST 2084 PQ,
    // 18 = ARIB STD-B67 HLG; colour primaries 9 = ITU-R BT.2020/BT.2100.
    let is_hdr = matches!(transfer, Some(16 | 18)) || matches!(primaries, Some(9));
    let keep_high_depth = source_depth > 8 || is_hdr;
    let count = (w as usize)
        .checked_mul(h as usize)
        .ok_or("Privacy picture dimensions overflow")?;
    match format {
        "png" => {
            if keep_high_depth {
                let channels = if has_alpha { 4usize } else { 3usize };
                let est_bytes = u64::try_from(
                    count
                        .checked_mul(channels)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or("Privacy 16-bit PNG workspace overflows")?,
                )
                .map_err(|_| "Privacy 16-bit PNG workspace overflows")?;
                let _enc_lease = reserve_picture_memory(
                    "Privacy",
                    policy,
                    est_bytes,
                    "16-bit PNG encode workspace",
                )?;
                let png = crate::color_scopes::encode_samples16_png(
                    w,
                    h,
                    |i| {
                        let s = samples[i];
                        [s.r, s.g, s.b, s.a]
                    },
                    has_alpha,
                    primaries,
                    transfer,
                )?;
                write_new(output, &png)?;
                Ok((16, has_alpha))
            } else {
                let rgba_bytes = count
                    .checked_mul(4)
                    .ok_or("Privacy RGBA8 output byte count overflows")?;
                let mut rgba = crate::privacy_pixelation::BudgetedVec::with_capacity(
                    rgba_bytes,
                    policy,
                    "RGBA8 PNG conversion buffer",
                )?;
                for sample in samples {
                    rgba.data.extend_from_slice(&sample.to_rgba8());
                }
                let _enc_lease = reserve_picture_memory(
                    "Privacy",
                    policy,
                    u64::try_from(rgba_bytes.saturating_mul(2))
                        .map_err(|_| "Privacy PNG encode workspace overflows")?,
                    "8-bit PNG encode workspace",
                )?;
                let png = crate::color_scopes::encode_rgba8_png(w, h, &rgba.data)?;
                drop(rgba);
                write_new(output, &png)?;
                Ok((8, has_alpha))
            }
        }
        "ppm" => {
            if keep_high_depth {
                write_samples16_as_ppm_streaming("Privacy", output, w, h, samples, policy)?;
                Ok((16, false))
            } else {
                write_samples_as_ppm_streaming("Privacy", output, w, h, samples, policy)?;
                Ok((8, false))
            }
        }
        "hdr" | "pic" => {
            let mut linear = crate::privacy_pixelation::BudgetedVec::with_capacity(
                count,
                policy,
                "Radiance HDR conversion buffer",
            )?;
            for s in samples {
                linear.data.push([
                    f64::from(s.r) / 65535.0,
                    f64::from(s.g) / 65535.0,
                    f64::from(s.b) / 65535.0,
                ]);
            }
            let encoded =
                crate::radiance_hdr::try_encode_frame(&linear.data, w, h, true, 1.0, true, None)?;
            drop(linear);
            write_new(output, encoded.as_bytes())?;
            Ok((32, false))
        }
        "bmp" | "jpg" | "jpeg" => {
            let plane_bytes = u64::try_from(
                count
                    .checked_mul(3)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                    .ok_or("Privacy output frame byte count overflows")?,
            )
            .map_err(|_| "Privacy output frame byte count overflows")?;
            let _frame_lease =
                reserve_picture_memory("Privacy", policy, plane_bytes, "still output frame")?;
            let mut red = Vec::new();
            let mut green = Vec::new();
            let mut blue = Vec::new();
            red.try_reserve_exact(count)
                .map_err(|e| format!("Privacy could not allocate red plane: {e}"))?;
            green
                .try_reserve_exact(count)
                .map_err(|e| format!("Privacy could not allocate green plane: {e}"))?;
            blue.try_reserve_exact(count)
                .map_err(|e| format!("Privacy could not allocate blue plane: {e}"))?;
            for s in samples {
                if s.a == 65535 {
                    red.push(s.r);
                    green.push(s.g);
                    blue.push(s.b);
                } else {
                    let level = f64::from(s.a) / 65535.0;
                    red.push((f64::from(s.r) * level).round().clamp(0.0, 65535.0) as u16);
                    green.push((f64::from(s.g) * level).round().clamp(0.0, 65535.0) as u16);
                    blue.push((f64::from(s.b) * level).round().clamp(0.0, 65535.0) as u16);
                }
            }
            let frame = crate::color_scopes::Frame {
                width: w as usize,
                height: h as usize,
                red,
                green,
                blue,
                depth: 8,
                alpha: None,
                primaries,
                transfer,
                matrix: None,
            };
            crate::color_scopes::write_picture(output, &frame)?;
            Ok((8, false))
        }
        other => Err(format!(
            "Privacy picture output must be a PNG, PPM, BMP, JPEG, or HDR file, not {other}"
        )),
    }
}

/// Hide the regions of a still picture and write the masked picture, reserving
/// frame memory before decoding and preserving full 16-bit and HDR precision.
fn privacy_pixelation_still(
    source: &Path,
    output: &Path,
    settings: &crate::privacy_pixelation::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<Value> {
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    let format = match out_ext.as_deref() {
        Some("png") => "png",
        Some("ppm") => "ppm",
        Some("bmp") => "bmp",
        Some("jpg") => "jpg",
        Some("jpeg") => "jpeg",
        Some("hdr") => "hdr",
        Some("pic") => "pic",
        other => {
            return Err(format!(
                "Privacy picture output must be a PNG, PPM, BMP, JPEG, or HDR file, not {}",
                other.unwrap_or("a file without an extension")
            ))
        }
    };

    // Radiance HDR linear floating-point path.
    let src_ext = source
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    let probed_hdr = crate::privacy_pixelation::probe_still_file_header(source)
        .is_some_and(|header| header.is_hdr);
    if matches!(src_ext.as_deref(), Some("hdr" | "pic")) || probed_hdr {
        let file_len = fs::metadata(source)
            .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?
            .len();
        let file_lease =
            reserve_picture_memory("Privacy", policy, file_len, "source HDR picture file")?;
        let bytes = fs::read(source)
            .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?;
        let decoded = crate::radiance_hdr::decode(&bytes)?;
        drop(bytes);
        drop(file_lease);
        let width = decoded.width as usize;
        let height = decoded.height as usize;
        let (masked_hdr, report) = crate::privacy_pixelation::apply_frame_hdr_with_policy(
            &decoded.pixels,
            width,
            height,
            settings,
            0,
            30.0,
            settings.workers,
            policy,
        )?;
        let exposure = decoded.exposure;
        let hdr_primaries = decoded.primaries;
        drop(decoded);
        if matches!(format, "hdr" | "pic") {
            let encoded = crate::radiance_hdr::try_encode_frame(
                &masked_hdr.data,
                width as u32,
                height as u32,
                true,
                exposure,
                true,
                hdr_primaries,
            )?;
            drop(masked_hdr);
            write_new(output, encoded.as_bytes())?;
            return Ok(json!({
                "output": output,
                "width": width,
                "height": height,
                "frames": 1,
                "format": "picture",
                "container": format,
                "bit_depth": 32,
                "hdr": true,
                "alpha": false,
                "regions": parse_privacy_json(settings.summary_json_string()),
                "privacy": parse_privacy_json(report.to_json_string()),
            }));
        }
        let count = width
            .checked_mul(height)
            .ok_or("Privacy HDR dimensions overflow")?;
        let mut samples = crate::privacy_pixelation::BudgetedVec::with_capacity(
            count,
            policy,
            "HDR to 16-bit conversion buffer",
        )?;
        for px in &masked_hdr.data {
            // Map linear scene values into unit SDR range [0.0, 1.0] for 16-bit
            // unsigned integer output [0, u16::MAX] (65535, ISO/IEC 15948 / Netpbm P6).
            let to16 = |v: f64| (v.clamp(0.0, 1.0) * f64::from(u16::MAX)).round() as u16;
            samples.data.push(crate::video_filters::Sample16 {
                r: to16(px[0]),
                g: to16(px[1]),
                b: to16(px[2]),
                a: u16::MAX,
            });
        }
        drop(masked_hdr);
        let (out_depth, out_alpha) = write_privacy_samples_still(
            output,
            format,
            width as u32,
            height as u32,
            16,
            false,
            None,
            None,
            &samples.data,
            policy,
        )?;
        drop(samples);
        return Ok(json!({
            "output": output,
            "width": width,
            "height": height,
            "frames": 1,
            "format": "picture",
            "container": format,
            "bit_depth": out_depth,
            "hdr": false,
            "alpha": out_alpha,
            "regions": parse_privacy_json(settings.summary_json_string()),
            "privacy": parse_privacy_json(report.to_json_string()),
        }));
    }

    // Streaming P6 PPM path (both 8-bit maxval=255 and 16-bit maxval=65535):
    // parses only the header and reserves memory BEFORE reading pixel data.
    if source
        .extension()
        .is_none_or(|e| e.eq_ignore_ascii_case("ppm"))
    {
        use std::io::Read;
        let (w, h, depth, mut reader) = open_ppm_stream_any_depth(source)?;
        let width = w as usize;
        let height = h as usize;
        let count = width
            .checked_mul(height)
            .ok_or("Privacy picture dimensions overflow")?;
        if depth == 8 {
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("Privacy RGBA byte count overflows")?;
            let row_bytes = width
                .checked_mul(3)
                .ok_or("Privacy PPM row width overflows")?;
            let mut rgba = crate::privacy_pixelation::BudgetedVec::filled(
                rgba_bytes,
                0u8,
                policy,
                "decoded 8-bit PPM picture",
            )?;
            let mut row_rgb = crate::privacy_pixelation::BudgetedVec::filled(
                row_bytes,
                0u8,
                policy,
                "8-bit PPM input row buffer",
            )?;
            for y in 0..height {
                reader.read_exact(&mut row_rgb.data).map_err(|e| {
                    format!("The source at {} could not be read: {e}", source.display())
                })?;
                let dst_row = &mut rgba.data[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb
                    .data
                    .chunks_exact(3)
                    .zip(dst_row.chunks_exact_mut(4))
                {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            drop(row_rgb);
            let (masked, report) = crate::privacy_pixelation::apply_frame_with_policy(
                &rgba.data,
                width,
                height,
                settings,
                0,
                30.0,
                settings.workers,
                policy,
            )?;
            drop(rgba);
            let (out_depth, out_alpha) = if format == "png" {
                let _enc_lease = reserve_picture_memory(
                    "Privacy",
                    policy,
                    u64::try_from(rgba_bytes.saturating_mul(2))
                        .map_err(|_| "Privacy PNG encode workspace overflows")?,
                    "8-bit PNG encode workspace",
                )?;
                let png = crate::color_scopes::encode_rgba8_png(w, h, &masked.data)?;
                write_new(output, &png)?;
                (8u8, false)
            } else if format == "ppm" {
                let mut out_row = crate::privacy_pixelation::BudgetedVec::filled(
                    row_bytes,
                    0u8,
                    policy,
                    "8-bit PPM output row buffer",
                )?;
                write_rgba_as_ppm_streaming(output, w, h, &masked.data, &mut out_row.data)?;
                (8u8, false)
            } else {
                let mut samples = crate::privacy_pixelation::BudgetedVec::with_capacity(
                    count,
                    policy,
                    "8-bit to 16-bit conversion buffer",
                )?;
                for px in masked.data.chunks_exact(4) {
                    samples.data.push(crate::video_filters::Sample16 {
                        r: u16::from(px[0]) * 257,
                        g: u16::from(px[1]) * 257,
                        b: u16::from(px[2]) * 257,
                        a: u16::from(px[3]) * 257,
                    });
                }
                write_privacy_samples_still(
                    output,
                    format,
                    w,
                    h,
                    8,
                    false,
                    None,
                    None,
                    &samples.data,
                    policy,
                )?
            };
            drop(masked);
            return Ok(json!({
                "output": output,
                "width": width,
                "height": height,
                "frames": 1,
                "format": "picture",
                "container": format,
                "bit_depth": out_depth,
                "hdr": false,
                "alpha": out_alpha,
                "regions": parse_privacy_json(settings.summary_json_string()),
                "privacy": parse_privacy_json(report.to_json_string()),
            }));
        }

        // 16-bit P6 PPM (maxval = 65535): full 16-bit precision end-to-end.
        let row_bytes = width
            .checked_mul(6)
            .ok_or("Privacy 16-bit PPM row width overflows")?;
        let mut samples = crate::privacy_pixelation::BudgetedVec::with_capacity(
            count,
            policy,
            "decoded 16-bit PPM picture",
        )?;
        let mut row_rgb = crate::privacy_pixelation::BudgetedVec::filled(
            row_bytes,
            0u8,
            policy,
            "16-bit PPM input row buffer",
        )?;
        for _ in 0..height {
            reader.read_exact(&mut row_rgb.data).map_err(|e| {
                format!("The source at {} could not be read: {e}", source.display())
            })?;
            for px in row_rgb.data.chunks_exact(6) {
                samples.data.push(crate::video_filters::Sample16 {
                    r: u16::from_be_bytes([px[0], px[1]]),
                    g: u16::from_be_bytes([px[2], px[3]]),
                    b: u16::from_be_bytes([px[4], px[5]]),
                    a: 65535,
                });
            }
        }
        drop(row_rgb);
        let (masked, report) = crate::privacy_pixelation::apply_frame_samples_with_policy(
            &samples.data,
            width,
            height,
            settings,
            0,
            30.0,
            settings.workers,
            16,
            policy,
        )?;
        drop(samples);
        let (out_depth, out_alpha) = write_privacy_samples_still(
            output,
            format,
            w,
            h,
            16,
            false,
            None,
            None,
            &masked.data,
            policy,
        )?;
        drop(masked);
        return Ok(json!({
            "output": output,
            "width": width,
            "height": height,
            "frames": 1,
            "format": "picture",
            "container": format,
            "bit_depth": out_depth,
            "hdr": false,
            "alpha": out_alpha,
            "regions": parse_privacy_json(settings.summary_json_string()),
            "privacy": parse_privacy_json(report.to_json_string()),
        }));
    }

    // PNG / BMP / JPEG path: reserve file bytes before reading, probe header
    // dimensions and reserve decoded working buffers BEFORE decoding pixels.
    let file_len = fs::metadata(source)
        .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?
        .len();
    let file_lease = reserve_picture_memory("Privacy", policy, file_len, "source picture file")?;
    let bytes = fs::read(source)
        .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?;
    let probed = crate::privacy_pixelation::probe_still_header(&bytes);
    let decoded_frame_lease = if let Some(header) = probed {
        let decoded_bytes = header.decoded_frame_bytes()?;
        Some(reserve_picture_memory(
            "Privacy",
            policy,
            decoded_bytes,
            "decoded still picture planes",
        )?)
    } else {
        None
    };
    let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
    drop(bytes);
    drop(file_lease);
    let width = frame.width;
    let height = frame.height;
    let w = u32::try_from(width).map_err(|_| "Privacy picture width exceeds renderer range")?;
    let h = u32::try_from(height).map_err(|_| "Privacy picture height exceeds renderer range")?;
    let source_depth = frame.depth;
    let has_alpha = frame.alpha.is_some();
    let primaries = frame.primaries;
    let transfer = frame.transfer;
    // ITU-T H.273 / ISO/IEC 23091-2 CICP codes: transfer 16 = SMPTE ST 2084 PQ,
    // 18 = ARIB STD-B67 HLG; colour primaries 9 = ITU-R BT.2020/BT.2100.
    let is_hdr = matches!(transfer, Some(16 | 18)) || matches!(primaries, Some(9));
    let samples = privacy_samples_from_decoded_frame(frame, decoded_frame_lease, policy)?;

    let (masked, report) = crate::privacy_pixelation::apply_frame_samples_with_policy(
        &samples.data,
        width,
        height,
        settings,
        0,
        30.0,
        settings.workers,
        source_depth,
        policy,
    )?;
    drop(samples);

    let (out_depth, out_alpha) = write_privacy_samples_still(
        output,
        format,
        w,
        h,
        source_depth,
        has_alpha,
        primaries,
        transfer,
        &masked.data,
        policy,
    )?;
    drop(masked);
    Ok(json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": 1,
        "format": "picture",
        "container": format,
        "bit_depth": out_depth,
        "hdr": is_hdr,
        "alpha": out_alpha,
        "regions": parse_privacy_json(settings.summary_json_string()),
        "privacy": parse_privacy_json(report.to_json_string()),
    }))
}

/// Mask every frame of a high-depth (10/12/16-bit) or HDR clip at full 16-bit
/// precision through `high_depth_video`.
struct PrivacyPainter<'a> {
    settings: &'a crate::privacy_pixelation::Settings,
    policy: &'a crate::memory_budget::BudgetPolicy,
    fps_rate: f64,
    bit_depth: u8,
    report: crate::privacy_pixelation::Report,
}

impl ClipPainter for PrivacyPainter<'_> {
    fn radius(&self) -> usize {
        0
    }

    fn paint(
        &mut self,
        centre: &mut [crate::video_filters::Sample16],
        _before: &[&[crate::video_filters::Sample16]],
        _after: &[&[crate::video_filters::Sample16]],
        width: usize,
        height: usize,
        index: usize,
    ) -> R<()> {
        let (masked, measured) = crate::privacy_pixelation::apply_frame_samples_with_policy(
            centre,
            width,
            height,
            self.settings,
            index as u64,
            self.fps_rate,
            self.settings.workers,
            self.bit_depth,
            self.policy,
        )?;
        centre.copy_from_slice(&masked.data);
        drop(masked);
        self.report.merge(&measured);
        Ok(())
    }
}

/// Hide the regions of every frame of a high-depth or HDR clip at full 16-bit
/// precision without 8-bit truncation.
fn privacy_high_depth_video(
    reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::privacy_pixelation::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    let header = reader.header().clone();
    let fps = header.fps;
    let fps_rate = if fps.1 == 0 {
        0.0
    } else {
        f64::from(fps.0) / f64::from(fps.1)
    };
    let is_hdr = header.color.is_hdr();
    let frame_count = header.frame_count;
    let mut painter = PrivacyPainter {
        settings,
        policy,
        fps_rate,
        bit_depth: header.bit_depth.max(8),
        report: crate::privacy_pixelation::Report {
            bit_depth: header.bit_depth.max(8),
            precision: "u16",
            ..crate::privacy_pixelation::Report::default()
        },
    };
    let mut result = high_depth_video(
        reader,
        output,
        container,
        bitrate_kbps,
        policy,
        compressed_audio,
        &[],
        "Privacy",
        &mut painter,
    )?;
    painter.report.regions = settings.regions.len();
    painter.report.active_regions = settings
        .regions
        .iter()
        .filter(|region| (0..frame_count as u64).any(|frame| region.active_at(frame, fps_rate)))
        .count();
    result["fps"] = json!(fps);
    result["hdr"] = json!(is_hdr);
    result["regions"] = parse_privacy_json(settings.summary_json_string());
    result["privacy"] = parse_privacy_json(painter.report.to_json_string());
    Ok(result)
}

/// Hide the regions of every frame of a clip and write the masked clip.
///
/// Probes clip metadata and reserves memory BEFORE decoding any pixel frames,
/// routing 10/12/16-bit and HDR clips through full 16-bit streaming.
fn privacy_pixelation_video(
    source: &Path,
    output: &Path,
    settings: &crate::privacy_pixelation::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    bitrate_kbps: u32,
) -> R<Value> {
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Privacy video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };

    // Probe clip geometry, bit depth, and color metadata BEFORE decoding a
    // single frame.
    let probed_header = crate::footage::probe_precision_header(source).ok();
    if let Some(ref header) = probed_header {
        if header.bit_depth > 8 || header.color.is_hdr() {
            if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 1) {
                return privacy_high_depth_video(
                    reader,
                    output,
                    container,
                    bitrate_kbps,
                    settings,
                    policy,
                    compressed_audio.as_deref(),
                );
            }
        }
    }

    // Reserve decoded RGBA clip + audio bytes BEFORE calling `read_rgba`.
    let pre_clip_bytes = if let Some(ref header) = probed_header {
        let video_bytes = u64::try_from(
            header
                .width
                .checked_mul(header.height)
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_mul(header.frame_count))
                .ok_or("Privacy RGBA clip size overflows")?,
        )
        .map_err(|_| "Privacy RGBA clip size overflows")?;
        let audio_bytes = if compressed_audio.is_none() {
            header.estimated_audio_bytes
        } else {
            0
        };
        video_bytes.saturating_add(audio_bytes)
    } else {
        fs::metadata(source)
            .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?
            .len()
    };
    let mut clip_lease =
        reserve_picture_memory("Privacy", policy, pre_clip_bytes, "decoded RGBA video clip")?;

    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width = rgba_clip.width;
    let height = rgba_clip.height;
    let count = rgba_clip.frames.len();
    let fps = rgba_clip.fps;
    let fps_rate = if fps.1 == 0 {
        0.0
    } else {
        f64::from(fps.0) / f64::from(fps.1)
    };
    let actual_clip_bytes = u64::try_from(
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Privacy RGBA clip size overflows")?,
    )
    .map_err(|_| "Privacy RGBA clip size overflows")?;
    let actual_audio_bytes = u64::try_from(
        rgba_clip
            .audio
            .iter()
            .map(|track| {
                track
                    .samples
                    .len()
                    .saturating_mul(std::mem::size_of::<f32>())
            })
            .sum::<usize>(),
    )
    .unwrap_or(0);
    clip_lease
        .resize(policy, actual_clip_bytes.saturating_add(actual_audio_bytes))
        .map_err(|err| format!("Privacy decoded RGBA video clip: {err}"))?;

    let mut report = crate::privacy_pixelation::Report::default();
    for (index, frame) in rgba_clip.frames.iter_mut().enumerate() {
        let (masked, measured) = crate::privacy_pixelation::apply_frame_with_policy(
            frame,
            width,
            height,
            settings,
            index as u64,
            fps_rate,
            settings.workers,
            policy,
        )?;
        report.merge(&measured);
        let (masked_data, _masked_lease) = masked.into_parts();
        *frame = masked_data;
    }
    report.regions = settings.regions.len();
    report.active_regions = settings
        .regions
        .iter()
        .filter(|region| {
            (0..rgba_clip.frames.len() as u64).any(|frame| region.active_at(frame, fps_rate))
        })
        .count();
    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    drop(clip_lease);
    Ok(json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "hdr": false,
        "alpha": alpha,
        "fps": fps,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
        "regions": parse_privacy_json(settings.summary_json_string()),
        "privacy": parse_privacy_json(report.to_json_string()),
    }))
}

/// Paint a picture through a watercolour wash and write the result.
fn watercolor_effect_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The watercolour request must be a JSON object")?;
    crate::watercolor_effect::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::watercolor_effect::Settings::from_json(x)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        let format = match out_ext.as_deref() {
            Some("png") => "png",
            Some("ppm") => "ppm",
            other => {
                return Err(format!(
                    "Watercolour picture output must be a PNG or PPM file, not {}",
                    other.unwrap_or("a file without an extension")
                ))
            }
        };
        match read_still_picture(source, &policy, "Watercolour")? {
            StillPicture::Bytes {
                width: w,
                height: h,
                mut pixels,
                _lease,
            } => {
                let report = watercolor_paint_bytes(
                    &mut pixels,
                    w as usize,
                    h as usize,
                    &settings,
                    &policy,
                )?;
                if format == "png" {
                    let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &pixels)?;
                    write_new(output, &png_bytes)?;
                    return Ok(json!({
                        "output": output,
                        "width": w,
                        "height": h,
                        "format": "png",
                        "frames": 1,
                        "alpha": true,
                        "watercolor_effect": report.to_json(&settings),
                    }));
                }
                let row_bytes = (w as usize)
                    .checked_mul(3)
                    .ok_or("PPM row width overflows")?;
                let _row_lease = reserve_picture_memory(
                    "Watercolour",
                    &policy,
                    row_bytes as u64,
                    "PPM output row buffer",
                )?;
                let mut row_rgb = Vec::new();
                row_rgb
                    .try_reserve_exact(row_bytes)
                    .map_err(|e| format!("Watercolour could not allocate PPM row buffer: {e}"))?;
                row_rgb.resize(row_bytes, 0);
                write_rgba_as_ppm_streaming(output, w, h, &pixels, &mut row_rgb)?;
                let mut result = ppm_result(output, w, h);
                result["alpha"] = json!(false);
                result["watercolor_effect"] = report.to_json(&settings);
                return Ok(result);
            }
            StillPicture::Samples {
                width: w,
                height: h,
                depth: source_depth,
                has_alpha,
                primaries,
                transfer,
                pixels: mut samples,
                _lease: samples_lease,
            } => {
                let report = watercolor_paint_samples(
                    &mut samples,
                    w as usize,
                    h as usize,
                    &settings,
                    &policy,
                )?;
                if format == "png" {
                    if source_depth > 8 {
                        let png_bytes = crate::color_scopes::encode_samples16_png(
                            w,
                            h,
                            |i| {
                                let s = samples[i];
                                [s.r, s.g, s.b, s.a]
                            },
                            has_alpha,
                            primaries,
                            transfer,
                        )?;
                        drop(samples);
                        drop(samples_lease);
                        write_new(output, &png_bytes)?;
                        return Ok(json!({
                            "output": output,
                            "width": w,
                            "height": h,
                            "format": "png",
                            "bit_depth": 16,
                            "frames": 1,
                            "alpha": has_alpha,
                            "watercolor_effect": report.to_json(&settings),
                        }));
                    }
                    let count = (w as usize) * (h as usize);
                    let rgba_bytes = count
                        .checked_mul(4)
                        .ok_or("RGBA8 output byte count overflows")?;
                    let _rgba_lease = reserve_picture_memory(
                        "Watercolour",
                        &policy,
                        rgba_bytes as u64,
                        "RGBA8 PNG conversion buffer",
                    )?;
                    let mut rgba = Vec::new();
                    rgba.try_reserve_exact(rgba_bytes)
                        .map_err(|e| format!("Watercolour could not allocate RGBA8 buffer: {e}"))?;
                    for sample in &samples {
                        rgba.extend_from_slice(&sample.to_rgba8());
                    }
                    drop(samples);
                    drop(samples_lease);
                    let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                    write_new(output, &png_bytes)?;
                    return Ok(json!({
                        "output": output,
                        "width": w,
                        "height": h,
                        "format": "png",
                        "bit_depth": 8,
                        "frames": 1,
                        "alpha": true,
                        "watercolor_effect": report.to_json(&settings),
                    }));
                }
                if source_depth > 8 {
                    write_samples16_as_ppm_streaming("Watercolour", output, w, h, &samples, &policy)?;
                } else {
                    write_samples_as_ppm_streaming(
                        "Watercolour",
                        output,
                        w,
                        h,
                        &samples,
                        &policy,
                    )?;
                }
                drop(samples);
                drop(samples_lease);
                let mut result = ppm_result(output, w, h);
                result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
                result["alpha"] = json!(false);
                result["watercolor_effect"] = report.to_json(&settings);
                return Ok(result);
            }
        }
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Watercolour video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            return watercolor_high_depth_video(
                reader,
                output,
                container,
                bitrate_kbps,
                &settings,
                &policy,
                compressed_audio.as_deref(),
            );
        }
    }
    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let radius = if settings.temporal_smooth > 0.0 {
        crate::watercolor_effect::TEMPORAL_RADIUS
    } else {
        0
    };
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    // The frames behind the painted frame are kept as they came in, so the
    // window of a frame is the same wherever the frame sits in the clip.
    let frame_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .ok_or("Video RGBA frame size overflows")?,
    )
    .map_err(|_| "Video RGBA frame size overflows")?;
    let _clip_lease = reserve_picture_memory(
        "Watercolour",
        &policy,
        clip_bytes.saturating_add(frame_bytes.saturating_mul(radius as u64)),
        "decoded RGBA video clip",
    )?;

    // The palette is taken from the whole clip, so the washes of the clip do
    // not change from one frame to the next.
    let palette = {
        let sampled: Vec<&[u8]> = rgba_clip.frames.iter().map(|frame| frame.as_slice()).collect();
        crate::watercolor_effect::palette_for_frames(
            &sampled,
            rgba_clip.width,
            rgba_clip.height,
            &settings,
        )
    };
    let paper = crate::watercolor_effect::Paper::generate(rgba_clip.width, rgba_clip.height)?;
    let mut painter = crate::watercolor_effect::Painter::new(
        settings,
        palette,
        paper,
        rgba_clip.width,
        rgba_clip.height,
        &policy,
    )?;
    let kernel = crate::watercolor_effect::temporal_kernel(settings.temporal_smooth);
    let mut report = crate::watercolor_effect::Report::default();
    // The frames behind the painted frame are read from the clip as it came
    // in, so the window of a frame is the same wherever the frame sits in
    // the clip. The painted frame takes the place of the frame that was
    // there, so the frames behind are kept aside as they came in.
    let mut carried: std::collections::VecDeque<Vec<u8>> = std::collections::VecDeque::new();
    for index in 0..count {
        let high = (index + radius).min(count - 1);
        // The frames are split so the painted frame can be written while the
        // frames around it are read.
        let (_, rest) = rgba_clip.frames.split_at_mut(index);
        let (centre_frame, after_frames) = rest.split_first_mut().expect("the painted frame");
        let after: Vec<&[u8]> = after_frames
            .iter()
            .take(high - index)
            .map(|frame| frame.as_slice())
            .collect();
        let before: Vec<&[u8]> = carried.iter().map(|frame| frame.as_slice()).collect();
        let original = if radius > 0 {
            Some((*centre_frame).clone())
        } else {
            None
        };
        let measured = crate::watercolor_effect::paint_clip_frame_bytes(
            &mut painter,
            &kernel,
            centre_frame,
            &before,
            &after,
            rgba_clip.width,
            rgba_clip.height,
        )?;
        if let Some(original) = original {
            carried.push_back(original);
            while carried.len() > radius {
                carried.pop_front();
            }
        }
        report.pixels += measured.pixels;
        report.edge_pixels += measured.edge_pixels;
    }
    report.frames = count as u64;
    report.palette_colours = painter.palette().len();
    report.paper_mean = painter.paper().mean_tooth();
    report.workers = painter.workers();

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    result["watercolor_effect"] = report.to_json(&settings);
    Ok(result)
}

/// Paint a picture of eight bit pixels and report what the painting measured.
fn watercolor_paint_bytes(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    settings: &crate::watercolor_effect::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<crate::watercolor_effect::Report> {
    let palette = crate::watercolor_effect::palette_for_bytes(pixels, width, height, settings);
    let paper = crate::watercolor_effect::Paper::generate(width, height)?;
    let mut painter =
        crate::watercolor_effect::Painter::new(*settings, palette, paper, width, height, policy)?;
    let measured = crate::watercolor_effect::paint_still_frame_bytes(
        &mut painter,
        pixels,
        width,
        height,
    )?;
    let mut report = crate::watercolor_effect::Report::default();
    report.pixels = measured.pixels;
    report.edge_pixels = measured.edge_pixels;
    report.frames = 1;
    report.palette_colours = painter.palette().len();
    report.paper_mean = painter.paper().mean_tooth();
    report.workers = painter.workers();
    Ok(report)
}

/// Paint a picture of sixteen bit samples and report what the painting
/// measured.
fn watercolor_paint_samples(
    samples: &mut [crate::video_filters::Sample16],
    width: usize,
    height: usize,
    settings: &crate::watercolor_effect::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<crate::watercolor_effect::Report> {
    let palette = crate::watercolor_effect::palette_for_samples(samples, width, height, settings);
    let paper = crate::watercolor_effect::Paper::generate(width, height)?;
    let mut painter =
        crate::watercolor_effect::Painter::new(*settings, palette, paper, width, height, policy)?;
    let measured =
        crate::watercolor_effect::paint_still_frame(&mut painter, samples, width, height)?;
    let mut report = crate::watercolor_effect::Report::default();
    report.pixels = measured.pixels;
    report.edge_pixels = measured.edge_pixels;
    report.frames = 1;
    report.palette_colours = painter.palette().len();
    report.paper_mean = painter.paper().mean_tooth();
    report.workers = painter.workers();
    Ok(report)
}

/// A painter of the frames of a high-depth clip.
///
/// The painter is handed the frame being painted and the frames around it, so
/// a painter that has to hold a clip steady can read the frames beside it.
/// The frames around the painted frame are given oldest first.
pub(crate) trait ClipPainter {
    /// How many frames on each side of the painted frame the painter reads.
    fn radius(&self) -> usize;
    /// A single-frame filter may work directly on coded luma and chroma.
    /// Returning None selects the RGB window used by the other painters.
    fn paint_yuv(
        &mut self,
        _source: &disc_library::time_remap::YuvPicture,
    ) -> R<Option<disc_library::time_remap::YuvPicture>> {
        Ok(None)
    }
    /// Prepare the painter for the clip it is about to paint.
    fn prepare(
        &mut self,
        _reader: &mut crate::footage::PrecisionVideoReader,
        _frame_count: usize,
    ) -> R<()> {
        Ok(())
    }
    /// Paint one frame of the clip.
    fn paint(
        &mut self,
        centre: &mut [crate::video_filters::Sample16],
        before: &[&[crate::video_filters::Sample16]],
        after: &[&[crate::video_filters::Sample16]],
        width: usize,
        height: usize,
        index: usize,
    ) -> R<()>;
}

/// Paint a high-depth (10/12/16-bit) or HDR video clip frame-by-frame at full
/// 16-bit precision without 8-bit truncation, writing a matching high-depth
/// MOV, MKV, or MP4 container with staged atomic publication.
///
/// The frames around the painted frame are held while the frame is painted, so
/// a painter can read them. The window never holds more frames than the
/// painter asked for.
pub(crate) fn high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
    chapters: &[crate::media_pipeline::MarkerSpan],
    label: &str,
    painter: &mut dyn ClipPainter,
) -> R<Value> {
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    use crate::footage::{pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame};
    use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
    use crate::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    use disc_library::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighDepthCodec {
        Rgba16,
        Yuv16,
        V210,
        HevcIntra,
    }

    struct StagedOutput(std::path::PathBuf);
    impl Drop for StagedOutput {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let header = reader.header().clone();
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("Source has no video frames".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Source has an invalid picture rate".into());
    }
    let width = header.width;
    let height = header.height;
    let width_u32 = u32::try_from(width).map_err(|_| "Video width exceeds renderer range")?;
    let height_u32 = u32::try_from(height).map_err(|_| "Video height exceeds renderer range")?;
    let frame_count = header.frame_count;
    let fps = header.fps;
    let color = header.color;

    let hevc_aligned = |chroma: ChromaSubsampling| -> bool {
        let (sw, sh) = match chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        width >= 2 && height >= 2 && width % sw == 0 && height % sh == 0
    };

    let (codec_kind, target_depth, target_chroma, out_alpha) = if header.has_alpha {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    } else if header.bit_depth >= 16 {
        if header.is_native_yuv {
            (HighDepthCodec::Yuv16, 16u8, header.chroma, false)
        } else {
            (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
        }
    } else if header.bit_depth == 10
        && header.chroma == ChromaSubsampling::Yuv422
        && width % 2 == 0
        && container != "mp4"
    {
        (HighDepthCodec::V210, 10u8, ChromaSubsampling::Yuv422, false)
    } else if hevc_aligned(header.chroma) {
        (
            HighDepthCodec::HevcIntra,
            header.bit_depth.clamp(8, 12),
            header.chroma,
            false,
        )
    } else {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    };

    let codec_label = match codec_kind {
        HighDepthCodec::Rgba16 => "b64a",
        HighDepthCodec::Yuv16 => "yuv16",
        HighDepthCodec::V210 => "v210",
        HighDepthCodec::HevcIntra => "hevc_intra",
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("Video frame dimensions overflow")?;
    let sample_frame_bytes = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit video frame byte size overflows")?,
    )
    .map_err(|_| "16-bit video frame byte size overflows")?;
    let radius = painter.radius();
    let _frame_lease = reserve_picture_memory(
        label,
        policy,
        sample_frame_bytes.saturating_mul((2 * radius + 1) as u64),
        "16-bit high-depth video working frame",
    )?;

    let use_compressed_audio = container != "mkv"
        && compressed_audio.is_some_and(|tracks| !tracks.is_empty());
    let decoded_audio = if !use_compressed_audio && header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = use_compressed_audio || !decoded_audio.is_empty();

    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("clip");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staged_path = parent.join(format!(
        ".{file_name}.{}-stage-{}-{nanos}.{container}",
        label.to_ascii_lowercase(),
        std::process::id()
    ));
    let _staged_guard = StagedOutput(staged_path.clone());

    let fps_rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1))
        .max(1) as u32;
    let frame_dur_ns =
        (u128::from(fps.1) * 1_000_000_000 / u128::from(fps.0.max(1))) as u64;

    enum HighDepthSink {
        Mp4 {
            writer: Mp4Writer,
            hevc: Option<HevcPrecisionIntraEncoder>,
            audio_encoders: Vec<(usize, AacEncoder)>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_sink = if container == "mkv" {
        let mut enc_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width,
            height,
            fps,
            bitrate_kbps,
            decoded_audio.first().map(|a| (a.sample_rate, a.channels)),
        );
        enc_opts.video_bit_depth = target_depth;
        enc_opts.color_primaries = color.primaries;
        enc_opts.transfer_characteristics = color.transfer_characteristics;
        enc_opts.matrix_coefficients = color.matrix_coefficients;
        enc_opts.full_range = color.full_range;
        enc_opts.write_colr_nclx = true;
        enc_opts.audio_codec = RecordingAudioCodec::Aac;
        enc_opts.audio_bitrate_kbps = (bitrate_kbps / 8).max(64);
        let audio_meta: Vec<(u32, usize, [u8; 3], String)> = decoded_audio
            .iter()
            .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
            .collect();
        let mut hevc = None;
        let (fourcc, cfg): ([u8; 4], Vec<u8>) = match codec_kind {
            HighDepthCodec::Rgba16 => (*b"b64a", Vec::new()),
            HighDepthCodec::Yuv16 => (yuv16_fourcc(target_chroma), Vec::new()),
            HighDepthCodec::V210 => (*b"v210", Vec::new()),
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                let hvcc = enc.hvcc();
                hevc = Some(enc);
                (*b"hvc1", hvcc)
            }
        };
        let sink = PrecisionMatroskaSink::create(&staged_path, &enc_opts, fourcc, &cfg, &audio_meta)?;
        HighDepthSink::Mkv { sink, hevc }
    } else {
        let mut writer = Mp4Writer::create_exclusive(
            &staged_path,
            width_u32,
            height_u32,
            fps_rounded,
            &MediaTags::default(),
            chapters,
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        writer.set_brand(if container == "mov" {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let mut hevc = None;
        match codec_kind {
            HighDepthCodec::Rgba16 => {
                writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                writer.set_video_sample_depth(0x0040);
            }
            HighDepthCodec::Yuv16 => {
                writer.set_video_codec(yuv16_fourcc(target_chroma), [0; 4], Vec::new());
            }
            HighDepthCodec::V210 => {
                writer.set_video_codec(*b"v210", [0; 4], Vec::new());
            }
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                hevc = Some(enc);
            }
        }
        let mut audio_encoders = Vec::new();
        if use_compressed_audio {
            if let Some(tracks) = compressed_audio {
                if let Some(first) = tracks.first() {
                    writer.set_video_delay_ms(first.video_delay_ms)?;
                }
                for track in tracks {
                    let index = writer.add_audio(track.spec.clone());
                    writer.set_audio_media_start(index, track.media_start)?;
                }
            }
        } else {
            for track in &decoded_audio {
                let rate = if matches!(
                    track.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    track.sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(rate, track.channels as u16, (bitrate_kbps / 8).max(64));
                let index = writer.add_audio(AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                audio_encoders.push((index, enc));
            }
        }
        HighDepthSink::Mp4 {
            writer,
            hevc,
            audio_encoders,
        }
    };

    // Keep planar filters in the source sample grid. An RGB round trip can
    // clip legal excursions and move low chroma bits even on a spared frame.
    let mut write_frame = |frame_index: usize, frame: PrecisionFrame| -> R<()> {
        let encode_yuv = |yuv: &YuvPicture| -> R<Vec<u8>> {
            match codec_kind {
                HighDepthCodec::Yuv16 => Ok(pack_yuv16(yuv)?.1),
                HighDepthCodec::V210 => pack_v210(yuv),
                HighDepthCodec::HevcIntra => {
                    let hevc = match &active_sink {
                        HighDepthSink::Mp4 { hevc, .. } | HighDepthSink::Mkv { hevc, .. } => hevc,
                    };
                    hevc.as_ref()
                        .ok_or("Missing HEVC encoder")?
                        .encode_idr_hvcc(yuv)
                }
                HighDepthCodec::Rgba16 => Err("Expected an RGB picture".into()),
            }
        };
        let packet = match frame {
            PrecisionFrame::Yuv(yuv) => encode_yuv(&yuv)?,
            PrecisionFrame::Rgb16(pic) if codec_kind == HighDepthCodec::Rgba16 => pack_b64a(&pic),
            PrecisionFrame::Rgb16(pic) => encode_yuv(&YuvPicture::from_picture(
                &pic,
                target_depth,
                target_chroma,
                color,
            ))?,
        };
        match &mut active_sink {
            HighDepthSink::Mp4 { writer, .. } => writer.write_video_sample(&packet, true),
            HighDepthSink::Mkv { sink, .. } => sink.write_video_packet(TimedPacket {
                data: &packet,
                pts_ns: (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
                    / u128::from(fps.0.max(1))) as u64,
                duration_ns: frame_dur_ns,
                keyframe: true,
            }),
        }
    };
    let mut window: Vec<Vec<crate::video_filters::Sample16>> = Vec::new();
    let mut window_start = 0usize;
    let mut next_load = 0usize;
    'frames: for frame_index in 0..frame_count {
        // The frames that are no longer beside the painted frame are let go
        // before the new ones are read, so the window never holds more frames
        // than the painter asked for.
        let keep_from = frame_index.saturating_sub(radius);
        while window_start < keep_from && !window.is_empty() {
            window.remove(0);
            window_start += 1;
        }
        let wanted = (frame_index + radius).min(frame_count - 1);
        while next_load <= wanted {
            let pframe = reader.load_frame(next_load)?;
            if radius == 0 && !out_alpha {
                if let PrecisionFrame::Yuv(yuv) = &pframe {
                    if let Some(painted) = painter.paint_yuv(yuv)? {
                        write_frame(frame_index, PrecisionFrame::Yuv(painted))?;
                        next_load += 1;
                        window_start = next_load;
                        continue 'frames;
                    }
                }
            }
            let pic_in = match pframe {
                PrecisionFrame::Rgb16(pic) => pic,
                PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
            };
            let src_rgb = pic_in.pixels();
            let src_alpha = pic_in.alpha();
            let mut frame_samples = Vec::with_capacity(pixel_count);
            for i in 0..pixel_count {
                let c = src_rgb[i];
                frame_samples.push(crate::video_filters::Sample16 {
                    r: c.r,
                    g: c.g,
                    b: c.b,
                    a: src_alpha.map_or(65535, |plane| plane[i]),
                });
            }
            drop(pic_in);
            window.push(frame_samples);
            next_load += 1;
        }

        let centre_at = frame_index - window_start;
        let (before, rest) = window.split_at_mut(centre_at);
        let (centre_frame, after) = rest.split_first_mut().expect("the painted frame");
        let before_refs: Vec<&[crate::video_filters::Sample16]> =
            before.iter().map(|frame| frame.as_slice()).collect();
        let after_refs: Vec<&[crate::video_filters::Sample16]> =
            after.iter().map(|frame| frame.as_slice()).collect();
        // The painted frame takes the place of the frame that was there, so
        // the frame that was there is kept for the frames that come after it.
        let original = if radius > 0 {
            Some((*centre_frame).clone())
        } else {
            None
        };
        painter.paint(
            centre_frame.as_mut_slice(),
            &before_refs,
            &after_refs,
            width,
            height,
            frame_index,
        )?;

        let mut rgb_out = Vec::with_capacity(pixel_count);
        let mut alpha_out = if out_alpha {
            Some(Vec::with_capacity(pixel_count))
        } else {
            None
        };
        for s in centre_frame.iter() {
            rgb_out.push(Colour::new(s.r, s.g, s.b));
            if let Some(ref mut a) = alpha_out {
                a.push(s.a);
            }
        }
        // The window keeps the frame as it came in, so the window of a frame
        // is the same wherever the frame sits in the clip.
        if let Some(original) = original {
            centre_frame.as_mut_slice().copy_from_slice(&original);
        }
        let pic_out = Picture::with_alpha(width_u32, height_u32, rgb_out, alpha_out)
            .map_err(|e| e.to_string())?;
        write_frame(frame_index, PrecisionFrame::Rgb16(pic_out))?;
    }

    match active_sink {
        HighDepthSink::Mp4 {
            mut writer,
            audio_encoders,
            ..
        } => {
            if use_compressed_audio {
                if let Some(tracks) = compressed_audio {
                    for (index, track) in tracks.iter().enumerate() {
                        for (sample, duration) in track.samples.iter().zip(&track.durations) {
                            let mut sample = sample.clone();
                            mp4::clean_aac_sample(&mut sample)?;
                            writer.write_audio_sample_with_duration(index, &sample, *duration)?;
                        }
                    }
                }
            } else {
                for ((track, enc), sound) in audio_encoders.iter().zip(&decoded_audio) {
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
                    for sample in enc.encode_pcm(&pcm, 0) {
                        writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
                        writer.write_audio_sample(*track, &sample.data)?;
                    }
                }
            }
            writer.finish()?;
        }
        HighDepthSink::Mkv { mut sink, .. } => {
            if !decoded_audio.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = decoded_audio
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    if crate::net::operation_cancelled() {
        return Err(format!("{label} cancelled"));
    }
    crate::queue::publish(&staged_path, output)
        .map_err(|e| format!("Cannot publish {} without overwriting: {e}", output.display()))?;

    let mut result = json!({
        "output": output,
        "width": width_u32,
        "height": height_u32,
        "frames": frame_count,
        "format": "video",
        "container": container,
        "codec": codec_label,
        "bit_depth": target_depth,
        "alpha": out_alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    Ok(result)
}

/// The halftone screen that paints the frames of a high-depth clip.
struct HalftonePainter<'a> {
    settings: &'a crate::halftone_print::Settings,
    policy: &'a crate::memory_budget::BudgetPolicy,
    report: crate::halftone_print::Report,
}

impl ClipPainter for HalftonePainter<'_> {
    fn radius(&self) -> usize {
        0
    }

    fn paint(
        &mut self,
        centre: &mut [crate::video_filters::Sample16],
        _before: &[&[crate::video_filters::Sample16]],
        _after: &[&[crate::video_filters::Sample16]],
        width: usize,
        height: usize,
        index: usize,
    ) -> R<()> {
        let measured = crate::halftone_print::screen_samples(
            centre,
            width,
            height,
            self.settings,
            index as u64,
            self.policy,
        )?;
        self.report.merge(&measured);
        Ok(())
    }
}

/// Screen a high-depth clip through a halftone screen and write the result.
fn halftone_high_depth_video(
    reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::halftone_print::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    let mut painter = HalftonePainter {
        settings,
        policy,
        report: crate::halftone_print::Report::default(),
    };
    let mut result = high_depth_video(
        reader,
        output,
        container,
        bitrate_kbps,
        policy,
        compressed_audio,
        &[],
        "Halftone",
        &mut painter,
    )?;
    result["halftone"] = painter.report.to_json(settings);
    Ok(result)
}

/// The posterizer that reduces the frames of a high-depth clip.
struct PosterizePainter<'a> {
    settings: &'a crate::posterize_effect::Settings,
    workers: usize,
    policy: &'a crate::memory_budget::BudgetPolicy,
    fps: (u32, u32),
    report: crate::posterize_effect::Report,
}

impl ClipPainter for PosterizePainter<'_> {
    fn radius(&self) -> usize {
        0
    }

    fn paint(
        &mut self,
        centre: &mut [crate::video_filters::Sample16],
        _before: &[&[crate::video_filters::Sample16]],
        _after: &[&[crate::video_filters::Sample16]],
        width: usize,
        height: usize,
        index: usize,
    ) -> R<()> {
        let time_ms = crate::posterize_effect::frame_time_ms(index as u64, self.fps);
        if !self.settings.active_at(time_ms) {
            self.report.frames += 1;
            return Ok(());
        }
        let measured = crate::posterize_effect::posterize_samples(
            centre,
            width,
            height,
            self.settings.at(time_ms),
            self.workers,
            self.settings.accelerator,
            self.policy,
        )?;
        self.report.merge(&measured);
        Ok(())
    }
}

/// Reduce a high-depth clip to a number of levels and write the result.
fn posterize_high_depth_video(
    reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::posterize_effect::Settings,
    workers: usize,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    let fps = reader.header().fps;
    let mut painter = PosterizePainter {
        settings,
        workers,
        policy,
        fps,
        report: crate::posterize_effect::Report::default(),
    };
    let mut result = high_depth_video(
        reader,
        output,
        container,
        bitrate_kbps,
        policy,
        compressed_audio,
        &[],
        "Posterize",
        &mut painter,
    )?;
    result["posterize"] = posterize_report_json(&painter.report, settings)?;
    Ok(result)
}

/// The watercolour painter that paints the frames of a high-depth clip.
///
/// The palette is taken from the whole clip before the first frame is
/// painted, so the washes of the clip do not change from one frame to the
/// next.
struct WatercolourPainter {
    settings: crate::watercolor_effect::Settings,
    policy: crate::memory_budget::BudgetPolicy,
    kernel: [f64; crate::watercolor_effect::TEMPORAL_RADIUS * 2 + 1],
    painter: Option<crate::watercolor_effect::Painter>,
    report: crate::watercolor_effect::Report,
}

impl WatercolourPainter {
    /// How many frames of the clip are read for the palette.
    const PALETTE_FRAMES: usize = 8;
}

impl ClipPainter for WatercolourPainter {
    fn radius(&self) -> usize {
        if self.settings.temporal_smooth > 0.0 {
            crate::watercolor_effect::TEMPORAL_RADIUS
        } else {
            0
        }
    }

    fn prepare(
        &mut self,
        reader: &mut crate::footage::PrecisionVideoReader,
        frame_count: usize,
    ) -> R<()> {
        let header = reader.header().clone();
        let width = header.width;
        let height = header.height;
        let wanted = Self::PALETTE_FRAMES.min(frame_count.max(1));
        let mut samples = Vec::new();
        for step in 0..wanted {
            let at = if wanted <= 1 {
                0
            } else {
                step * (frame_count - 1) / (wanted - 1)
            };
            let pframe = reader.load_frame(at)?;
            let picture = match pframe {
                crate::footage::PrecisionFrame::Rgb16(pic) => pic,
                crate::footage::PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
            };
            let mut rgb = Vec::with_capacity(width.saturating_mul(height) * 3);
            for pixel in picture.pixels() {
                rgb.push(f32::from(pixel.r) / 65535.0);
                rgb.push(f32::from(pixel.g) / 65535.0);
                rgb.push(f32::from(pixel.b) / 65535.0);
            }
            drop(picture);
            samples.extend(crate::watercolor_effect::sample_frame(
                &rgb,
                (200_000 / wanted.max(1)).max(1),
            ));
        }
        let palette = crate::watercolor_effect::derive_palette(&samples, self.settings.palette_detail);
        let paper = crate::watercolor_effect::Paper::generate(width, height)?;
        self.painter = Some(crate::watercolor_effect::Painter::new(
            self.settings,
            palette,
            paper,
            width,
            height,
            &self.policy,
        )?);
        Ok(())
    }

    fn paint(
        &mut self,
        centre: &mut [crate::video_filters::Sample16],
        before: &[&[crate::video_filters::Sample16]],
        after: &[&[crate::video_filters::Sample16]],
        width: usize,
        height: usize,
        _index: usize,
    ) -> R<()> {
        let painter = self
            .painter
            .as_mut()
            .ok_or("The watercolour painting was not prepared")?;
        let measured = crate::watercolor_effect::paint_clip_frame(
            painter,
            &self.kernel,
            centre,
            before,
            after,
            width,
            height,
        )?;
        self.report.pixels += measured.pixels;
        self.report.edge_pixels += measured.edge_pixels;
        Ok(())
    }
}

/// Paint a high-depth clip through a watercolour wash and write the result.
fn watercolor_high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::watercolor_effect::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    let mut painter = WatercolourPainter {
        settings: *settings,
        policy: *policy,
        kernel: crate::watercolor_effect::temporal_kernel(settings.temporal_smooth),
        painter: None,
        report: crate::watercolor_effect::Report::default(),
    };
    let frame_count = reader.header().frame_count;
    painter.prepare(&mut reader, frame_count)?;
    let palette_colours = painter
        .painter
        .as_ref()
        .map(|painter| painter.palette().len())
        .unwrap_or_default();
    let paper_mean = painter
        .painter
        .as_ref()
        .map(|painter| painter.paper().mean_tooth())
        .unwrap_or_default();
    let workers = painter
        .painter
        .as_ref()
        .map(|painter| painter.workers())
        .unwrap_or(1);
    let mut result = high_depth_video(
        reader,
        output,
        container,
        bitrate_kbps,
        policy,
        compressed_audio,
        &[],
        "Watercolour",
        &mut painter,
    )?;
    painter.report.frames = frame_count as u64;
    painter.report.palette_colours = palette_colours;
    painter.report.paper_mean = paper_mean;
    painter.report.workers = workers;
    result["watercolor_effect"] = painter.report.to_json(settings);
    Ok(result)
}

/// Apply the kaleidoscope polar-mirror effect to a photo or video and write
/// the result while preserving resolution, alpha (where supported), audio,
/// timing, and playback-required metadata.
fn kaleidoscope_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The kaleidoscope request must be a JSON object")?;
    crate::kaleidoscope::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::kaleidoscope::Settings::from_json(x)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        let format = match out_ext.as_deref() {
            Some("png") => "png",
            Some("ppm") => "ppm",
            other => {
                return Err(format!(
                    "Kaleidoscope picture output must be a PNG or PPM file, not {}",
                    other.unwrap_or("a file without an extension")
                ))
            }
        };
        let is_ppm_source = source
            .extension()
            .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
        let params = settings.evaluate_at(0, (30, 1));
        if is_ppm_source {
            use std::io::Read;
            let (w, h, mut reader) = open_ppm_stream(source)?;
            let width = w as usize;
            let height = h as usize;
            let count = width
                .checked_mul(height)
                .ok_or("Picture dimensions overflow")?;
            let rgba_bytes = count.checked_mul(4).ok_or("RGBA picture byte count overflows")?;
            let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
            let total_bytes = u64::try_from(
                rgba_bytes
                    .checked_add(row_bytes)
                    .ok_or("Picture buffer byte count overflows")?,
            )
            .map_err(|_| "Picture buffer byte count overflows")?;
            let _frame_lease = reserve_picture_memory(
                "Kaleidoscope",
                &policy,
                total_bytes,
                "decoded RGBA picture buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Kaleidoscope could not allocate RGBA picture: {e}"))?;
            rgba.resize(rgba_bytes, 0);
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Kaleidoscope could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            for y in 0..height {
                reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
                let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            let report = crate::kaleidoscope::transform_bytes(
                &mut rgba,
                width,
                height,
                &settings,
                params,
                &policy,
            )?;
            if format == "png" {
                let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 8,
                    "frames": 1,
                    "alpha": true,
                    "kaleidoscope": report.to_json(&settings),
                }));
            }
            write_rgba_as_ppm_streaming(output, w, h, &rgba, &mut row_rgb)?;
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(8);
            result["alpha"] = json!(false);
            result["kaleidoscope"] = report.to_json(&settings);
            return Ok(result);
        }

        // Non-PPM still (PNG, BMP, JPEG): preserve 8/16-bit depth, alpha, and cICP.
        let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
        let (w, h, source_depth, has_alpha, primaries, transfer, mut samples, samples_lease) = {
            let _file_lease =
                reserve_picture_memory("Kaleidoscope", &policy, file_len, "source picture file")?;
            let bytes = fs::read(source).map_err(|e| e.to_string())?;
            let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
            drop(bytes);
            drop(_file_lease);
            let w = u32::try_from(frame.width)
                .map_err(|_| "Picture width exceeds renderer range")?;
            let h = u32::try_from(frame.height)
                .map_err(|_| "Picture height exceeds renderer range")?;
            let source_depth = frame.depth;
            let has_alpha = frame.alpha.is_some();
            let primaries = frame.primaries;
            let transfer = frame.transfer;
            let count = frame
                .width
                .checked_mul(frame.height)
                .ok_or("Picture dimensions overflow")?;
            let samples_bytes = u64::try_from(
                count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit picture byte count overflows")?,
            )
            .map_err(|_| "16-bit picture byte count overflows")?;
            let samples_lease = reserve_picture_memory(
                "Kaleidoscope",
                &policy,
                samples_bytes,
                "16-bit still picture buffer",
            )?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("Kaleidoscope could not allocate 16-bit picture: {e}"))?;
            for i in 0..count {
                samples.push(crate::video_filters::Sample16 {
                    r: frame.red[i],
                    g: frame.green[i],
                    b: frame.blue[i],
                    a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
                });
            }
            (
                w,
                h,
                source_depth,
                has_alpha,
                primaries,
                transfer,
                samples,
                samples_lease,
            )
        };
        let report = crate::kaleidoscope::transform_samples(
            &mut samples,
            w as usize,
            h as usize,
            &settings,
            params,
            &policy,
        )?;
        let out_alpha = has_alpha || settings.edge_mode == crate::kaleidoscope::EdgeMode::Transparent;
        if format == "png" {
            if source_depth > 8 {
                let png_bytes = crate::color_scopes::encode_samples16_png(
                    w,
                    h,
                    |i| {
                        let s = samples[i];
                        [s.r, s.g, s.b, s.a]
                    },
                    out_alpha,
                    primaries,
                    transfer,
                )?;
                drop(samples);
                drop(samples_lease);
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 16,
                    "frames": 1,
                    "alpha": out_alpha,
                    "kaleidoscope": report.to_json(&settings),
                }));
            }
            let count = (w as usize) * (h as usize);
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA8 output byte count overflows")?;
            let _rgba_lease = reserve_picture_memory(
                "Kaleidoscope",
                &policy,
                rgba_bytes as u64,
                "RGBA8 PNG conversion buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Kaleidoscope could not allocate RGBA8 buffer: {e}"))?;
            for sample in &samples {
                rgba.extend_from_slice(&sample.to_rgba8());
            }
            drop(samples);
            drop(samples_lease);
            let png_bytes = crate::color_scopes::encode_rgba8_png_with_cicp(
                w,
                h,
                &rgba,
                primaries,
                transfer,
            )?;
            write_new(output, &png_bytes)?;
            return Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "png",
                "bit_depth": 8,
                "frames": 1,
                "alpha": true,
                "kaleidoscope": report.to_json(&settings),
            }));
        }
        if source_depth > 8 {
            write_samples16_as_ppm_streaming("Kaleidoscope", output, w, h, &samples, &policy)?;
        } else {
            write_samples_as_ppm_streaming("Kaleidoscope", output, w, h, &samples, &policy)?;
        }
        drop(samples);
        drop(samples_lease);
        let mut result = ppm_result(output, w, h);
        result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
        result["alpha"] = json!(false);
        result["kaleidoscope"] = report.to_json(&settings);
        return Ok(result);
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Kaleidoscope video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            return kaleidoscope_high_depth_video(
                reader,
                output,
                container,
                bitrate_kbps,
                &settings,
                &policy,
                compressed_audio.as_deref(),
            );
        }
    }
    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let fps = rgba_clip.fps;
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease = reserve_picture_memory(
        "Kaleidoscope",
        &policy,
        clip_bytes,
        "decoded RGBA video clip",
    )?;

    let mut kal_report: Option<crate::kaleidoscope::Report> = None;
    for (frame_idx, rgba_frame) in rgba_clip.frames.iter_mut().enumerate() {
        let params = settings.evaluate_at(frame_idx as u64, fps);
        let measured = crate::kaleidoscope::transform_bytes(
            rgba_frame,
            rgba_clip.width,
            rgba_clip.height,
            &settings,
            params,
            &policy,
        )?;
        kal_report = Some(match kal_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });
    }

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "fps_num": fps.0,
        "fps_den": fps.1,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &kal_report {
        result["kaleidoscope"] = report.to_json(&settings);
    }
    Ok(result)
}

/// Apply the kaleidoscope effect to a high-depth (10/12/16-bit) or HDR video
/// clip frame-by-frame at full 16-bit precision with keyframed center,
/// rotation, and zoom, preserving audio, timing, colorimetry, and alpha.
fn kaleidoscope_high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::kaleidoscope::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    use crate::footage::{pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame};
    use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
    use crate::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    use disc_library::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighDepthCodec {
        Rgba16,
        Yuv16,
        V210,
        HevcIntra,
    }

    struct StagedOutput(std::path::PathBuf);
    impl Drop for StagedOutput {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let header = reader.header().clone();
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("Source has no video frames".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Source has an invalid picture rate".into());
    }
    let width = header.width;
    let height = header.height;
    let width_u32 = u32::try_from(width).map_err(|_| "Video width exceeds renderer range")?;
    let height_u32 = u32::try_from(height).map_err(|_| "Video height exceeds renderer range")?;
    let frame_count = header.frame_count;
    let fps = header.fps;
    let color = header.color;

    let hevc_aligned = |chroma: ChromaSubsampling| -> bool {
        let (sw, sh) = match chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        width >= 2 && height >= 2 && width % sw == 0 && height % sh == 0
    };

    let needs_alpha = header.has_alpha
        || settings.edge_mode == crate::kaleidoscope::EdgeMode::Transparent;
    let (codec_kind, target_depth, target_chroma, out_alpha) = if needs_alpha {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    } else if header.bit_depth >= 16 {
        if header.is_native_yuv {
            (HighDepthCodec::Yuv16, 16u8, header.chroma, false)
        } else {
            (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
        }
    } else if header.bit_depth == 10
        && header.chroma == ChromaSubsampling::Yuv422
        && width % 2 == 0
        && container != "mp4"
    {
        (HighDepthCodec::V210, 10u8, ChromaSubsampling::Yuv422, false)
    } else if hevc_aligned(header.chroma) {
        (
            HighDepthCodec::HevcIntra,
            header.bit_depth.clamp(8, 12),
            header.chroma,
            false,
        )
    } else {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    };

    let codec_label = match codec_kind {
        HighDepthCodec::Rgba16 => "b64a",
        HighDepthCodec::Yuv16 => "yuv16",
        HighDepthCodec::V210 => "v210",
        HighDepthCodec::HevcIntra => "hevc_intra",
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("Video frame dimensions overflow")?;
    let sample_frame_bytes = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit video frame byte size overflows")?,
    )
    .map_err(|_| "16-bit video frame byte size overflows")?;
    let _frame_lease = reserve_picture_memory(
        "Kaleidoscope",
        policy,
        sample_frame_bytes,
        "16-bit high-depth video working frame",
    )?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Kaleidoscope could not allocate 16-bit video frame: {e}"))?;

    let use_compressed_audio =
        container != "mkv" && compressed_audio.is_some_and(|tracks| !tracks.is_empty());
    let decoded_audio = if !use_compressed_audio && header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = use_compressed_audio || !decoded_audio.is_empty();

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("kaleidoscope");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staged_path = parent.join(format!(
        ".{file_name}.kaleidoscope-stage-{}-{nanos}.{container}",
        std::process::id()
    ));
    let _staged_guard = StagedOutput(staged_path.clone());

    let fps_rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32;
    let frame_dur_ns = (u128::from(fps.1) * 1_000_000_000 / u128::from(fps.0.max(1))) as u64;

    enum HighDepthSink {
        Mp4 {
            writer: Mp4Writer,
            hevc: Option<HevcPrecisionIntraEncoder>,
            audio_encoders: Vec<(usize, AacEncoder)>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_sink = if container == "mkv" {
        let mut enc_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width,
            height,
            fps,
            bitrate_kbps,
            decoded_audio.first().map(|a| (a.sample_rate, a.channels)),
        );
        enc_opts.video_bit_depth = target_depth;
        enc_opts.color_primaries = color.primaries;
        enc_opts.transfer_characteristics = color.transfer_characteristics;
        enc_opts.matrix_coefficients = color.matrix_coefficients;
        enc_opts.full_range = color.full_range;
        enc_opts.write_colr_nclx = true;
        enc_opts.audio_codec = RecordingAudioCodec::Aac;
        enc_opts.audio_bitrate_kbps = (bitrate_kbps / 8).max(64);
        let audio_meta: Vec<(u32, usize, [u8; 3], String)> = decoded_audio
            .iter()
            .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
            .collect();
        let mut hevc = None;
        let (fourcc, cfg): ([u8; 4], Vec<u8>) = match codec_kind {
            HighDepthCodec::Rgba16 => (*b"b64a", Vec::new()),
            HighDepthCodec::Yuv16 => (yuv16_fourcc(target_chroma), Vec::new()),
            HighDepthCodec::V210 => (*b"v210", Vec::new()),
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                let hvcc = enc.hvcc();
                hevc = Some(enc);
                (*b"hvc1", hvcc)
            }
        };
        let sink =
            PrecisionMatroskaSink::create(&staged_path, &enc_opts, fourcc, &cfg, &audio_meta)?;
        HighDepthSink::Mkv { sink, hevc }
    } else {
        let mut writer = Mp4Writer::create_exclusive(
            &staged_path,
            width_u32,
            height_u32,
            fps_rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        writer.set_brand(if container == "mov" {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let mut hevc = None;
        match codec_kind {
            HighDepthCodec::Rgba16 => {
                writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                writer.set_video_sample_depth(0x0040);
            }
            HighDepthCodec::Yuv16 => {
                writer.set_video_codec(yuv16_fourcc(target_chroma), [0; 4], Vec::new());
            }
            HighDepthCodec::V210 => {
                writer.set_video_codec(*b"v210", [0; 4], Vec::new());
            }
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                hevc = Some(enc);
            }
        }
        let mut audio_encoders = Vec::new();
        if use_compressed_audio {
            if let Some(tracks) = compressed_audio {
                if let Some(first) = tracks.first() {
                    writer.set_video_delay_ms(first.video_delay_ms)?;
                }
                for track in tracks {
                    let index = writer.add_audio(track.spec.clone());
                    writer.set_audio_media_start(index, track.media_start)?;
                }
            }
        } else {
            for track in &decoded_audio {
                let rate = if matches!(
                    track.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    track.sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(rate, track.channels as u16, (bitrate_kbps / 8).max(64));
                let index = writer.add_audio(AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                audio_encoders.push((index, enc));
            }
        }
        HighDepthSink::Mp4 {
            writer,
            hevc,
            audio_encoders,
        }
    };

    let mut kal_report: Option<crate::kaleidoscope::Report> = None;
    for frame_index in 0..frame_count {
        let pframe = reader.load_frame(frame_index)?;
        let pic_in = match pframe {
            PrecisionFrame::Rgb16(pic) => pic,
            PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
        };
        samples.clear();
        let src_rgb = pic_in.pixels();
        let src_alpha = pic_in.alpha();
        for i in 0..pixel_count {
            let c = src_rgb[i];
            samples.push(crate::video_filters::Sample16 {
                r: c.r,
                g: c.g,
                b: c.b,
                a: src_alpha.map_or(65535, |plane| plane[i]),
            });
        }
        drop(pic_in);

        let params = settings.evaluate_at(frame_index as u64, fps);
        let measured = crate::kaleidoscope::transform_samples(
            &mut samples,
            width,
            height,
            settings,
            params,
            policy,
        )?;
        kal_report = Some(match kal_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });

        let mut rgb_out = Vec::with_capacity(pixel_count);
        let mut alpha_out = if out_alpha {
            Some(Vec::with_capacity(pixel_count))
        } else {
            None
        };
        for s in &samples {
            rgb_out.push(Colour::new(s.r, s.g, s.b));
            if let Some(ref mut a) = alpha_out {
                a.push(s.a);
            }
        }
        let pic_out = Picture::with_alpha(width_u32, height_u32, rgb_out, alpha_out)
            .map_err(|e| e.to_string())?;
        let pts_ns = (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
            / u128::from(fps.0.max(1))) as u64;

        match &mut active_sink {
            HighDepthSink::Mp4 { writer, hevc, .. } => match codec_kind {
                HighDepthCodec::Rgba16 => {
                    let packed = pack_b64a(&pic_out);
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::Yuv16 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                    let (_, packed) = pack_yuv16(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::V210 => {
                    let yuv =
                        YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                    let packed = pack_v210(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::HevcIntra => {
                    let yuv = YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                    let sample = hevc
                        .as_ref()
                        .expect("HEVC intra encoder")
                        .encode_idr_hvcc(&yuv)?;
                    writer.write_video_sample(&sample, true)?;
                }
            },
            HighDepthSink::Mkv { sink, hevc } => {
                let packet = match codec_kind {
                    HighDepthCodec::Rgba16 => pack_b64a(&pic_out),
                    HighDepthCodec::Yuv16 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        packed
                    }
                    HighDepthCodec::V210 => {
                        let yuv = YuvPicture::from_picture(
                            &pic_out,
                            10,
                            ChromaSubsampling::Yuv422,
                            color,
                        );
                        pack_v210(&yuv)?
                    }
                    HighDepthCodec::HevcIntra => {
                        let yuv =
                            YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                        hevc.as_ref()
                            .expect("HEVC intra encoder")
                            .encode_idr_hvcc(&yuv)?
                    }
                };
                sink.write_video_packet(TimedPacket {
                    data: &packet,
                    pts_ns,
                    duration_ns: frame_dur_ns,
                    keyframe: true,
                })?;
            }
        }
    }

    match active_sink {
        HighDepthSink::Mp4 {
            mut writer,
            audio_encoders,
            ..
        } => {
            if use_compressed_audio {
                if let Some(tracks) = compressed_audio {
                    for (index, track) in tracks.iter().enumerate() {
                        for (sample, duration) in track.samples.iter().zip(&track.durations) {
                            let mut sample = sample.clone();
                            mp4::clean_aac_sample(&mut sample)?;
                            writer.write_audio_sample_with_duration(index, &sample, *duration)?;
                        }
                    }
                }
            } else {
                for ((track, enc), sound) in audio_encoders.iter().zip(&decoded_audio) {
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
                    for sample in enc.encode_pcm(&pcm, 0) {
                        writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
                        writer.write_audio_sample(*track, &sample.data)?;
                    }
                }
            }
            writer.finish()?;
        }
        HighDepthSink::Mkv { mut sink, .. } => {
            if !decoded_audio.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = decoded_audio
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    crate::queue::publish(&staged_path, output)
        .map_err(|e| format!("Cannot publish {} without overwriting: {e}", output.display()))?;

    let mut result = json!({
        "output": output,
        "width": width_u32,
        "height": height_u32,
        "frames": frame_count,
        "fps_num": fps.0,
        "fps_den": fps.1,
        "format": "video",
        "container": container,
        "codec": codec_label,
        "bit_depth": target_depth,
        "alpha": out_alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &kal_report {
        result["kaleidoscope"] = report.to_json(settings);
    }
    Ok(result)
}

/// Apply the tilt-shift miniature effect to a still photo or video clip,
/// preserving alpha where supported, audio, timing, resolution, and playback
/// metadata.
fn tilt_shift_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The tilt_shift request must be a JSON object")?;
    crate::tilt_shift::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::tilt_shift::Settings::from_json(x)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if is_still_source(source) {
        let format = match out_ext.as_deref() {
            Some("png") => "png",
            Some("jpg") | Some("jpeg") => "jpeg",
            Some("bmp") => "bmp",
            Some("ppm") => "ppm",
            other => {
                return Err(format!(
                    "Tilt-shift picture output must be a PNG, JPEG, BMP, or PPM file, not {}",
                    other.unwrap_or("a file without an extension")
                ))
            }
        };
        let frame_params = settings.resolve_at_frame(0, (30, 1));
        let is_ppm_source = source
            .extension()
            .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
        if is_ppm_source {
            use std::io::Read;
            let (w, h, mut reader) = open_ppm_stream(source)?;
            let width = w as usize;
            let height = h as usize;
            let count = width
                .checked_mul(height)
                .ok_or("Picture dimensions overflow")?;
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA picture byte count overflows")?;
            let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
            let total_bytes = u64::try_from(
                rgba_bytes
                    .checked_add(row_bytes)
                    .ok_or("Picture buffer byte count overflows")?,
            )
            .map_err(|_| "Picture buffer byte count overflows")?;
            let _frame_lease = reserve_picture_memory(
                "Tilt-shift",
                &policy,
                total_bytes,
                "decoded RGBA picture buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Tilt-shift could not allocate RGBA picture: {e}"))?;
            rgba.resize(rgba_bytes, 0);
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Tilt-shift could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            for y in 0..height {
                reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
                let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            let report = crate::tilt_shift::process_bytes(
                &mut rgba,
                width,
                height,
                &frame_params,
                settings.preview_focus,
                settings.workers,
                &policy,
            )?;
            return write_tilt_shift_still_rgba8(
                output, format, w, h, &rgba, false, &mut row_rgb, &report, &settings,
            );
        }

        let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
        let (w, h, source_depth, has_alpha, primaries, transfer, mut samples, samples_lease) = {
            let _file_lease =
                reserve_picture_memory("Tilt-shift", &policy, file_len, "source picture file")?;
            let bytes = fs::read(source).map_err(|e| e.to_string())?;
            let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
            drop(bytes);
            drop(_file_lease);
            let w = u32::try_from(frame.width)
                .map_err(|_| "Picture width exceeds renderer range")?;
            let h = u32::try_from(frame.height)
                .map_err(|_| "Picture height exceeds renderer range")?;
            let source_depth = frame.depth;
            let has_alpha = frame.alpha.is_some();
            let primaries = frame.primaries;
            let transfer = frame.transfer;
            let count = frame
                .width
                .checked_mul(frame.height)
                .ok_or("Picture dimensions overflow")?;
            let samples_bytes = u64::try_from(
                count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit picture byte count overflows")?,
            )
            .map_err(|_| "16-bit picture byte count overflows")?;
            let samples_lease = reserve_picture_memory(
                "Tilt-shift",
                &policy,
                samples_bytes,
                "16-bit still picture buffer",
            )?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("Tilt-shift could not allocate 16-bit picture: {e}"))?;
            for i in 0..count {
                samples.push(crate::video_filters::Sample16 {
                    r: frame.red[i],
                    g: frame.green[i],
                    b: frame.blue[i],
                    a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
                });
            }
            (
                w,
                h,
                source_depth,
                has_alpha,
                primaries,
                transfer,
                samples,
                samples_lease,
            )
        };
        let report = crate::tilt_shift::process_samples(
            &mut samples,
            w as usize,
            h as usize,
            &frame_params,
            settings.preview_focus,
            settings.workers,
            &policy,
        )?;
        if format == "png" && source_depth > 8 {
            let png_bytes = crate::color_scopes::encode_samples16_png(
                w,
                h,
                |i| {
                    let s = samples[i];
                    [s.r, s.g, s.b, s.a]
                },
                has_alpha,
                primaries,
                transfer,
            )?;
            drop(samples);
            drop(samples_lease);
            write_new(output, &png_bytes)?;
            return Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "png",
                "bit_depth": 16,
                "frames": 1,
                "alpha": has_alpha,
                "tilt_shift": report.to_json(&settings),
            }));
        }
        if format == "ppm" {
            if source_depth > 8 {
                write_samples16_as_ppm_streaming("Tilt-shift", output, w, h, &samples, &policy)?;
            } else {
                write_samples_as_ppm_streaming("Tilt-shift", output, w, h, &samples, &policy)?;
            }
            drop(samples);
            drop(samples_lease);
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
            result["alpha"] = json!(false);
            result["tilt_shift"] = report.to_json(&settings);
            return Ok(result);
        }
        let count = (w as usize) * (h as usize);
        let rgba_bytes = count
            .checked_mul(4)
            .ok_or("RGBA8 output byte count overflows")?;
        let _rgba_lease = reserve_picture_memory(
            "Tilt-shift",
            &policy,
            rgba_bytes as u64,
            "RGBA8 still conversion buffer",
        )?;
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(rgba_bytes)
            .map_err(|e| format!("Tilt-shift could not allocate RGBA8 buffer: {e}"))?;
        for sample in &samples {
            rgba.extend_from_slice(&sample.to_rgba8());
        }
        drop(samples);
        drop(samples_lease);
        let mut scratch_row = Vec::new();
        return write_tilt_shift_still_rgba8(
            output,
            format,
            w,
            h,
            &rgba,
            has_alpha,
            &mut scratch_row,
            &report,
            &settings,
        );
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Tilt-shift video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            return tilt_shift_high_depth_video(
                reader,
                output,
                container,
                bitrate_kbps,
                &settings,
                &policy,
                compressed_audio.as_deref(),
            );
        }
    }
    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let fps = rgba_clip.fps;
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease = reserve_picture_memory(
        "Tilt-shift",
        &policy,
        clip_bytes,
        "decoded RGBA video clip",
    )?;

    let mut tilt_report: Option<crate::tilt_shift::Report> = None;
    for (frame_index, rgba_frame) in rgba_clip.frames.iter_mut().enumerate() {
        let frame_params = settings.resolve_at_frame(frame_index, fps);
        let measured = crate::tilt_shift::process_bytes(
            rgba_frame,
            rgba_clip.width,
            rgba_clip.height,
            &frame_params,
            settings.preview_focus,
            settings.workers,
            &policy,
        )?;
        tilt_report = Some(match tilt_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });
    }

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "fps": [fps.0, fps.1],
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &tilt_report {
        result["tilt_shift"] = report.to_json(&settings);
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn write_tilt_shift_still_rgba8(
    output: &Path,
    format: &str,
    w: u32,
    h: u32,
    rgba: &[u8],
    has_alpha: bool,
    scratch_row: &mut Vec<u8>,
    report: &crate::tilt_shift::Report,
    settings: &crate::tilt_shift::Settings,
) -> R<Value> {
    match format {
        "png" => {
            let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, rgba)?;
            write_new(output, &png_bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "png",
                "bit_depth": 8,
                "frames": 1,
                "alpha": true,
                "tilt_shift": report.to_json(settings),
            }))
        }
        "jpeg" => {
            let rgb = rgba_to_rgb(rgba);
            let jpeg_bytes = crate::jpeg::encoder::encode(
                &rgb,
                w as usize,
                h as usize,
                &crate::jpeg::encoder::JpegEncoderConfig::default(),
            )?;
            write_new(output, &jpeg_bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "jpeg",
                "bit_depth": 8,
                "frames": 1,
                "alpha": false,
                "tilt_shift": report.to_json(settings),
            }))
        }
        "bmp" => {
            let pixels = (w as usize) * (h as usize);
            let mut rgb = Vec::with_capacity(pixels * 3);
            let mut alpha_plane = if has_alpha {
                Some(Vec::with_capacity(pixels))
            } else {
                None
            };
            for px in rgba.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
                if let Some(ref mut a) = alpha_plane {
                    a.push(px[3]);
                }
            }
            let depth = if has_alpha {
                crate::bmp_sequence::BitDepth::Bgra32
            } else {
                crate::bmp_sequence::BitDepth::Bgr24
            };
            let bmp_bytes = crate::bmp_sequence::encode_bmp(
                w,
                h,
                &rgb,
                alpha_plane.as_deref(),
                depth,
                crate::bmp_sequence::RowOrder::BottomUp,
            )?;
            write_new(output, &bmp_bytes)?;
            Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "bmp",
                "bit_depth": 8,
                "frames": 1,
                "alpha": has_alpha,
                "tilt_shift": report.to_json(settings),
            }))
        }
        _ => {
            if scratch_row.len() != (w as usize) * 3 {
                scratch_row.resize((w as usize) * 3, 0);
            }
            write_rgba_as_ppm_streaming(output, w, h, rgba, scratch_row)?;
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(8);
            result["alpha"] = json!(false);
            result["tilt_shift"] = report.to_json(settings);
            Ok(result)
        }
    }
}

/// Apply tilt-shift miniature processing to a high-depth (10/12/16-bit) or HDR
/// video clip frame-by-frame at full 16-bit precision, evaluating keyframes at
/// each frame timestamp and publishing atomically.
fn tilt_shift_high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::tilt_shift::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    use crate::footage::{pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame};
    use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
    use crate::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    use disc_library::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighDepthCodec {
        Rgba16,
        Yuv16,
        V210,
        HevcIntra,
    }

    struct StagedOutput(std::path::PathBuf);
    impl Drop for StagedOutput {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let header = reader.header().clone();
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("Source has no video frames".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Source has an invalid picture rate".into());
    }
    let width = header.width;
    let height = header.height;
    let width_u32 = u32::try_from(width).map_err(|_| "Video width exceeds renderer range")?;
    let height_u32 = u32::try_from(height).map_err(|_| "Video height exceeds renderer range")?;
    let frame_count = header.frame_count;
    let fps = header.fps;
    let color = header.color;

    let hevc_aligned = |chroma: ChromaSubsampling| -> bool {
        let (sw, sh) = match chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        width >= 2 && height >= 2 && width % sw == 0 && height % sh == 0
    };

    let (codec_kind, target_depth, target_chroma, out_alpha) = if header.has_alpha {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    } else if header.bit_depth >= 16 {
        if header.is_native_yuv {
            (HighDepthCodec::Yuv16, 16u8, header.chroma, false)
        } else {
            (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
        }
    } else if header.bit_depth == 10
        && header.chroma == ChromaSubsampling::Yuv422
        && width % 2 == 0
        && container != "mp4"
    {
        (HighDepthCodec::V210, 10u8, ChromaSubsampling::Yuv422, false)
    } else if hevc_aligned(header.chroma) {
        (
            HighDepthCodec::HevcIntra,
            header.bit_depth.clamp(8, 12),
            header.chroma,
            false,
        )
    } else {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    };

    let codec_label = match codec_kind {
        HighDepthCodec::Rgba16 => "b64a",
        HighDepthCodec::Yuv16 => "yuv16",
        HighDepthCodec::V210 => "v210",
        HighDepthCodec::HevcIntra => "hevc_intra",
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("Video frame dimensions overflow")?;
    let sample_frame_bytes = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit video frame byte size overflows")?,
    )
    .map_err(|_| "16-bit video frame byte size overflows")?;
    let _frame_lease = reserve_picture_memory(
        "Tilt-shift",
        policy,
        sample_frame_bytes,
        "16-bit high-depth video working frame",
    )?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Tilt-shift could not allocate 16-bit video frame: {e}"))?;

    let use_compressed_audio = container != "mkv"
        && compressed_audio.is_some_and(|tracks| !tracks.is_empty());
    let decoded_audio = if !use_compressed_audio && header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = use_compressed_audio || !decoded_audio.is_empty();

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("tilt_shift");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staged_path = parent.join(format!(
        ".{file_name}.tilt-shift-stage-{}-{nanos}.{container}",
        std::process::id()
    ));
    let _staged_guard = StagedOutput(staged_path.clone());

    let fps_rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32;
    let frame_dur_ns = (u128::from(fps.1) * 1_000_000_000 / u128::from(fps.0.max(1))) as u64;

    enum HighDepthSink {
        Mp4 {
            writer: Mp4Writer,
            hevc: Option<HevcPrecisionIntraEncoder>,
            audio_encoders: Vec<(usize, AacEncoder)>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_sink = if container == "mkv" {
        let mut enc_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width,
            height,
            fps,
            bitrate_kbps,
            decoded_audio.first().map(|a| (a.sample_rate, a.channels)),
        );
        enc_opts.video_bit_depth = target_depth;
        enc_opts.color_primaries = color.primaries;
        enc_opts.transfer_characteristics = color.transfer_characteristics;
        enc_opts.matrix_coefficients = color.matrix_coefficients;
        enc_opts.full_range = color.full_range;
        enc_opts.write_colr_nclx = true;
        enc_opts.audio_codec = RecordingAudioCodec::Aac;
        enc_opts.audio_bitrate_kbps = (bitrate_kbps / 8).max(64);
        let audio_meta: Vec<(u32, usize, [u8; 3], String)> = decoded_audio
            .iter()
            .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
            .collect();
        let mut hevc = None;
        let (fourcc, cfg): ([u8; 4], Vec<u8>) = match codec_kind {
            HighDepthCodec::Rgba16 => (*b"b64a", Vec::new()),
            HighDepthCodec::Yuv16 => (yuv16_fourcc(target_chroma), Vec::new()),
            HighDepthCodec::V210 => (*b"v210", Vec::new()),
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                let hvcc = enc.hvcc();
                hevc = Some(enc);
                (*b"hvc1", hvcc)
            }
        };
        let sink = PrecisionMatroskaSink::create(&staged_path, &enc_opts, fourcc, &cfg, &audio_meta)?;
        HighDepthSink::Mkv { sink, hevc }
    } else {
        let mut writer = Mp4Writer::create_exclusive(
            &staged_path,
            width_u32,
            height_u32,
            fps_rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        writer.set_brand(if container == "mov" {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let mut hevc = None;
        match codec_kind {
            HighDepthCodec::Rgba16 => {
                writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                writer.set_video_sample_depth(0x0040);
            }
            HighDepthCodec::Yuv16 => {
                writer.set_video_codec(yuv16_fourcc(target_chroma), [0; 4], Vec::new());
            }
            HighDepthCodec::V210 => {
                writer.set_video_codec(*b"v210", [0; 4], Vec::new());
            }
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                hevc = Some(enc);
            }
        }
        let mut audio_encoders = Vec::new();
        if use_compressed_audio {
            if let Some(tracks) = compressed_audio {
                if let Some(first) = tracks.first() {
                    writer.set_video_delay_ms(first.video_delay_ms)?;
                }
                for track in tracks {
                    let index = writer.add_audio(track.spec.clone());
                    writer.set_audio_media_start(index, track.media_start)?;
                }
            }
        } else {
            for track in &decoded_audio {
                let rate = if matches!(
                    track.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    track.sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(rate, track.channels as u16, (bitrate_kbps / 8).max(64));
                let index = writer.add_audio(AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                audio_encoders.push((index, enc));
            }
        }
        HighDepthSink::Mp4 {
            writer,
            hevc,
            audio_encoders,
        }
    };

    let mut tilt_report: Option<crate::tilt_shift::Report> = None;
    for frame_index in 0..frame_count {
        let pframe = reader.load_frame(frame_index)?;
        let pic_in = match pframe {
            PrecisionFrame::Rgb16(pic) => pic,
            PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
        };
        samples.clear();
        let src_rgb = pic_in.pixels();
        let src_alpha = pic_in.alpha();
        for i in 0..pixel_count {
            let c = src_rgb[i];
            samples.push(crate::video_filters::Sample16 {
                r: c.r,
                g: c.g,
                b: c.b,
                a: src_alpha.map_or(65535, |plane| plane[i]),
            });
        }
        drop(pic_in);

        let frame_params = settings.resolve_at_frame(frame_index, fps);
        let measured = crate::tilt_shift::process_samples(
            &mut samples,
            width,
            height,
            &frame_params,
            settings.preview_focus,
            settings.workers,
            policy,
        )?;
        tilt_report = Some(match tilt_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });

        let mut rgb_out = Vec::with_capacity(pixel_count);
        let mut alpha_out = if out_alpha {
            Some(Vec::with_capacity(pixel_count))
        } else {
            None
        };
        for s in &samples {
            rgb_out.push(Colour::new(s.r, s.g, s.b));
            if let Some(ref mut a) = alpha_out {
                a.push(s.a);
            }
        }
        let pic_out = Picture::with_alpha(width_u32, height_u32, rgb_out, alpha_out)
            .map_err(|e| e.to_string())?;
        let pts_ns = (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
            / u128::from(fps.0.max(1))) as u64;

        match &mut active_sink {
            HighDepthSink::Mp4 { writer, hevc, .. } => match codec_kind {
                HighDepthCodec::Rgba16 => {
                    let packed = pack_b64a(&pic_out);
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::Yuv16 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                    let (_, packed) = pack_yuv16(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::V210 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                    let packed = pack_v210(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::HevcIntra => {
                    let yuv = YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                    let sample = hevc
                        .as_ref()
                        .expect("HEVC intra encoder")
                        .encode_idr_hvcc(&yuv)?;
                    writer.write_video_sample(&sample, true)?;
                }
            },
            HighDepthSink::Mkv { sink, hevc } => {
                let packet = match codec_kind {
                    HighDepthCodec::Rgba16 => pack_b64a(&pic_out),
                    HighDepthCodec::Yuv16 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        packed
                    }
                    HighDepthCodec::V210 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                        pack_v210(&yuv)?
                    }
                    HighDepthCodec::HevcIntra => {
                        let yuv = YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                        hevc.as_ref()
                            .expect("HEVC intra encoder")
                            .encode_idr_hvcc(&yuv)?
                    }
                };
                sink.write_video_packet(TimedPacket {
                    data: &packet,
                    pts_ns,
                    duration_ns: frame_dur_ns,
                    keyframe: true,
                })?;
            }
        }
    }

    match active_sink {
        HighDepthSink::Mp4 {
            mut writer,
            audio_encoders,
            ..
        } => {
            if use_compressed_audio {
                if let Some(tracks) = compressed_audio {
                    for (index, track) in tracks.iter().enumerate() {
                        for (sample, duration) in track.samples.iter().zip(&track.durations) {
                            let mut sample = sample.clone();
                            mp4::clean_aac_sample(&mut sample)?;
                            writer.write_audio_sample_with_duration(index, &sample, *duration)?;
                        }
                    }
                }
            } else {
                for ((track, enc), sound) in audio_encoders.iter().zip(&decoded_audio) {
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
                    for sample in enc.encode_pcm(&pcm, 0) {
                        writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
                        writer.write_audio_sample(*track, &sample.data)?;
                    }
                }
            }
            writer.finish()?;
        }
        HighDepthSink::Mkv { mut sink, .. } => {
            if !decoded_audio.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = decoded_audio
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    crate::queue::publish(&staged_path, output)
        .map_err(|e| format!("Cannot publish {} without overwriting: {e}", output.display()))?;

    let mut result = json!({
        "output": output,
        "width": width_u32,
        "height": height_u32,
        "frames": frame_count,
        "fps": [fps.0, fps.1],
        "format": "video",
        "container": container,
        "codec": codec_label,
        "bit_depth": target_depth,
        "alpha": out_alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &tilt_report {
        result["tilt_shift"] = report.to_json(settings);
    }
    Ok(result)
}

/// Apply directional, radial, zoom, or temporal motion blur to a still picture
/// or video clip while preserving alpha (where supported), audio, timing, and
/// resolution.
fn motion_blur_operation(source: &Path, output: &Path, x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The motion_blur request must be a JSON object")?;
    crate::motion_blur::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::motion_blur::Settings::from_json(x)?;
    refuse_key_destination(output)?;
    let out_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    if is_still_source(source) {
        let format = match out_ext.as_deref() {
            Some("png") => "png",
            Some("ppm") => "ppm",
            other => {
                return Err(format!(
                    "Motion blur picture output must be a PNG or PPM file, not {}",
                    other.unwrap_or("a file without an extension")
                ))
            }
        };
        let is_ppm_source = source
            .extension()
            .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
        if is_ppm_source {
            use std::io::Read;
            let (w, h, mut reader) = open_ppm_stream(source)?;
            let width = w as usize;
            let height = h as usize;
            let count = width
                .checked_mul(height)
                .ok_or("Picture dimensions overflow")?;
            let rgba_bytes = count.checked_mul(4).ok_or("RGBA picture byte count overflows")?;
            let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
            let total_bytes = u64::try_from(
                rgba_bytes
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(row_bytes))
                    .ok_or("Picture buffer byte count overflows")?,
            )
            .map_err(|_| "Picture buffer byte count overflows")?;
            let _frame_lease = reserve_picture_memory(
                "Motion blur",
                &policy,
                total_bytes,
                "decoded RGBA picture buffers",
            )?;
            let mut src_rgba = Vec::new();
            src_rgba
                .try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Motion blur could not allocate RGBA picture: {e}"))?;
            src_rgba.resize(rgba_bytes, 0);
            let mut dst_rgba = Vec::new();
            dst_rgba
                .try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Motion blur could not allocate RGBA output picture: {e}"))?;
            dst_rgba.resize(rgba_bytes, 0);
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Motion blur could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            for y in 0..height {
                reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
                let dst_row = &mut src_rgba[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            let report = crate::motion_blur::blur_rgba8_frame(
                &src_rgba,
                &mut dst_rgba,
                width,
                height,
                &settings,
                0,
                &policy,
            )?;
            if format == "png" {
                let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &dst_rgba)?;
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 8,
                    "frames": 1,
                    "alpha": true,
                    "motion_blur": report.to_json(&settings),
                }));
            }
            write_rgba_as_ppm_streaming(output, w, h, &dst_rgba, &mut row_rgb)?;
            let mut result = ppm_result(output, w, h);
            result["bit_depth"] = json!(8);
            result["alpha"] = json!(false);
            result["motion_blur"] = report.to_json(&settings);
            return Ok(result);
        }

        let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
        let (w, h, source_depth, has_alpha, primaries, transfer, src_samples, src_lease) = {
            let _file_lease =
                reserve_picture_memory("Motion blur", &policy, file_len, "source picture file")?;
            let bytes = fs::read(source).map_err(|e| e.to_string())?;
            let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
            drop(bytes);
            drop(_file_lease);
            let w = u32::try_from(frame.width)
                .map_err(|_| "Picture width exceeds renderer range")?;
            let h = u32::try_from(frame.height)
                .map_err(|_| "Picture height exceeds renderer range")?;
            let source_depth = frame.depth;
            let has_alpha = frame.alpha.is_some();
            let primaries = frame.primaries;
            let transfer = frame.transfer;
            let count = frame
                .width
                .checked_mul(frame.height)
                .ok_or("Picture dimensions overflow")?;
            let samples_bytes = u64::try_from(
                count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit picture byte count overflows")?,
            )
            .map_err(|_| "16-bit picture byte count overflows")?;
            let samples_lease = reserve_picture_memory(
                "Motion blur",
                &policy,
                samples_bytes,
                "16-bit still source buffer",
            )?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("Motion blur could not allocate 16-bit picture: {e}"))?;
            for i in 0..count {
                samples.push(crate::video_filters::Sample16 {
                    r: frame.red[i],
                    g: frame.green[i],
                    b: frame.blue[i],
                    a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
                });
            }
            (
                w,
                h,
                source_depth,
                has_alpha,
                primaries,
                transfer,
                samples,
                samples_lease,
            )
        };
        let count = (w as usize) * (h as usize);
        let samples_bytes = u64::try_from(
            count
                .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                .ok_or("16-bit picture byte count overflows")?,
        )
        .map_err(|_| "16-bit picture byte count overflows")?;
        let dst_lease = reserve_picture_memory(
            "Motion blur",
            &policy,
            samples_bytes,
            "16-bit still output buffer",
        )?;
        let mut dst_samples = Vec::new();
        dst_samples
            .try_reserve_exact(count)
            .map_err(|e| format!("Motion blur could not allocate 16-bit output picture: {e}"))?;
        dst_samples.resize(
            count,
            crate::video_filters::Sample16 {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            },
        );
        let report = crate::motion_blur::blur_samples16_frame(
            &src_samples,
            &mut dst_samples,
            w as usize,
            h as usize,
            &settings,
            0,
            &policy,
        )?;
        drop(src_samples);
        drop(src_lease);

        if format == "png" {
            if source_depth > 8 {
                let png_bytes = crate::color_scopes::encode_samples16_png(
                    w,
                    h,
                    |i| {
                        let s = dst_samples[i];
                        [s.r, s.g, s.b, s.a]
                    },
                    has_alpha,
                    primaries,
                    transfer,
                )?;
                drop(dst_samples);
                drop(dst_lease);
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 16,
                    "frames": 1,
                    "alpha": has_alpha,
                    "motion_blur": report.to_json(&settings),
                }));
            }
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA8 output byte count overflows")?;
            let _rgba_lease = reserve_picture_memory(
                "Motion blur",
                &policy,
                rgba_bytes as u64,
                "RGBA8 PNG conversion buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Motion blur could not allocate RGBA8 buffer: {e}"))?;
            for sample in &dst_samples {
                rgba.extend_from_slice(&sample.to_rgba8());
            }
            drop(dst_samples);
            drop(dst_lease);
            let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
            write_new(output, &png_bytes)?;
            return Ok(json!({
                "output": output,
                "width": w,
                "height": h,
                "format": "png",
                "bit_depth": 8,
                "frames": 1,
                "alpha": true,
                "motion_blur": report.to_json(&settings),
            }));
        }
        if source_depth > 8 {
            write_samples16_as_ppm_streaming("Motion blur", output, w, h, &dst_samples, &policy)?;
        } else {
            write_samples_as_ppm_streaming("Motion blur", output, w, h, &dst_samples, &policy)?;
        }
        drop(dst_samples);
        drop(dst_lease);
        let mut result = ppm_result(output, w, h);
        result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
        result["alpha"] = json!(false);
        result["motion_blur"] = report.to_json(&settings);
        return Ok(result);
    }

    let container = match out_ext.as_deref() {
        Some("mov") => "mov",
        Some("mkv") => "mkv",
        Some("mp4") => "mp4",
        _ => return Err("Motion blur video output must be an MOV, MKV, or MP4 file".into()),
    };
    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    let initial_cache = crate::motion_blur::resolve_max_cached_frames(
        settings.max_cached_frames,
        policy.mode,
        0,
    );
    if let Ok(reader) = crate::footage::PrecisionVideoReader::open(source, initial_cache) {
        let header = reader.header();
        if header.bit_depth > 8 || header.color.is_hdr() {
            let effective_cache = crate::motion_blur::resolve_max_cached_frames(
                settings.max_cached_frames,
                policy.mode,
                header.frame_count,
            );
            let reader = if reader.cache_capacity() != effective_cache {
                reader.with_cache_capacity(effective_cache)
            } else {
                reader
            };
            return motion_blur_high_depth_video(
                reader,
                output,
                container,
                bitrate_kbps,
                &settings,
                &policy,
                compressed_audio.as_deref(),
            );
        }
    }

    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let frame_bytes = rgba_clip
        .width
        .checked_mul(rgba_clip.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Video RGBA frame size overflows")?;
    let keep_back = if settings.temporal && settings.temporal_frames > 1 && count > 1 {
        (settings.temporal_frames / 2).min(count - 1)
    } else {
        0
    };
    let total_frames_reserved = count
        .checked_add(1)
        .and_then(|n| n.checked_add(keep_back))
        .ok_or("Video frame reservation overflows")?;
    let clip_bytes = u64::try_from(
        frame_bytes
            .checked_mul(total_frames_reserved)
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease = reserve_picture_memory(
        "Motion blur",
        &policy,
        clip_bytes,
        "decoded RGBA video clip and working buffers",
    )?;

    let mut dst_frame = Vec::new();
    dst_frame
        .try_reserve_exact(frame_bytes)
        .map_err(|e| format!("Motion blur could not allocate output video frame: {e}"))?;
    dst_frame.resize(frame_bytes, 0);

    let mut prev_originals: std::collections::VecDeque<(usize, Vec<u8>)> =
        std::collections::VecDeque::with_capacity(keep_back);
    let mut blur_report: Option<crate::motion_blur::Report> = None;

    for frame_idx in 0..count {
        let weights = crate::motion_blur::temporal_neighbor_weights(frame_idx, count, &settings);
        let measured = {
            let mut neighbors: Vec<(&[u8], f64)> = Vec::with_capacity(weights.len());
            let mut center_pos = 0usize;
            for (pos, &(n_idx, w)) in weights.iter().enumerate() {
                if n_idx == frame_idx {
                    center_pos = pos;
                }
                let slice: &[u8] = if n_idx < frame_idx {
                    prev_originals
                        .iter()
                        .find(|(idx, _)| *idx == n_idx)
                        .map(|(_, buf)| buf.as_slice())
                        .ok_or("Internal temporal history frame missing")?
                } else {
                    rgba_clip.frames[n_idx].as_slice()
                };
                neighbors.push((slice, w));
            }
            crate::motion_blur::blur_rgba8_temporal_frame(
                &neighbors,
                center_pos,
                &mut dst_frame,
                rgba_clip.width,
                rgba_clip.height,
                &settings,
                frame_idx as u64,
                &policy,
            )?
        };
        blur_report = Some(match blur_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });

        if keep_back > 0 {
            let original = std::mem::replace(&mut rgba_clip.frames[frame_idx], dst_frame);
            if prev_originals.len() >= keep_back {
                let (_, recycled) = prev_originals.pop_front().unwrap();
                dst_frame = recycled;
            } else {
                dst_frame = Vec::new();
                dst_frame
                    .try_reserve_exact(frame_bytes)
                    .map_err(|e| format!("Motion blur could not allocate working frame: {e}"))?;
                dst_frame.resize(frame_bytes, 0);
            }
            prev_originals.push_back((frame_idx, original));
        } else {
            std::mem::swap(&mut rgba_clip.frames[frame_idx], &mut dst_frame);
        }
    }
    drop(prev_originals);
    drop(dst_frame);

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();
    let (codec, alpha) = write_rgba_clip(
        output,
        container,
        rgba_clip,
        bitrate_kbps,
        compressed_audio.as_deref(),
    )?;
    let mut result = json!({
        "output": output,
        "width": width,
        "height": height,
        "frames": count,
        "format": "video",
        "container": container,
        "codec": codec,
        "bit_depth": 8,
        "alpha": alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &blur_report {
        result["motion_blur"] = report.to_json(&settings);
    }
    Ok(result)
}

/// Apply motion blur to a high-depth (10/12/16-bit) or HDR video clip at full
/// 16-bit precision with optional sliding-window temporal frame accumulation.
fn motion_blur_high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::motion_blur::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    use crate::footage::{pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame};
    use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
    use crate::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    use disc_library::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighDepthCodec {
        Rgba16,
        Yuv16,
        V210,
        HevcIntra,
    }

    struct StagedOutput(std::path::PathBuf);
    impl Drop for StagedOutput {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let reader_cache_capacity = reader.cache_capacity();
    let header = reader.header().clone();
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("Source has no video frames".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Source has an invalid picture rate".into());
    }
    let width = header.width;
    let height = header.height;
    let width_u32 = u32::try_from(width).map_err(|_| "Video width exceeds renderer range")?;
    let height_u32 = u32::try_from(height).map_err(|_| "Video height exceeds renderer range")?;
    let frame_count = header.frame_count;
    let fps = header.fps;
    let color = header.color;

    let hevc_aligned = |chroma: ChromaSubsampling| -> bool {
        let (sw, sh) = match chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        width >= 2 && height >= 2 && width % sw == 0 && height % sh == 0
    };

    let (codec_kind, target_depth, target_chroma, out_alpha) = if header.has_alpha {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    } else if header.bit_depth >= 16 {
        if header.is_native_yuv {
            (HighDepthCodec::Yuv16, 16u8, header.chroma, false)
        } else {
            (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
        }
    } else if header.bit_depth == 10
        && header.chroma == ChromaSubsampling::Yuv422
        && width % 2 == 0
        && container != "mp4"
    {
        (HighDepthCodec::V210, 10u8, ChromaSubsampling::Yuv422, false)
    } else if hevc_aligned(header.chroma) {
        (
            HighDepthCodec::HevcIntra,
            header.bit_depth.clamp(8, 12),
            header.chroma,
            false,
        )
    } else {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    };

    let codec_label = match codec_kind {
        HighDepthCodec::Rgba16 => "b64a",
        HighDepthCodec::Yuv16 => "yuv16",
        HighDepthCodec::V210 => "v210",
        HighDepthCodec::HevcIntra => "hevc_intra",
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("Video frame dimensions overflow")?;
    let window_cap = if settings.temporal && settings.temporal_frames > 1 {
        settings.temporal_frames.min(frame_count)
    } else {
        1
    };
    let sample_frame_bytes = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit video frame byte size overflows")?,
    )
    .map_err(|_| "16-bit video frame byte size overflows")?;
    let total_working_bytes = sample_frame_bytes
        .checked_mul((window_cap + 1) as u64)
        .ok_or("16-bit video working window overflows")?;
    let _frame_lease = reserve_picture_memory(
        "Motion blur",
        policy,
        total_working_bytes,
        "16-bit high-depth video working frames",
    )?;
    let mut dst_samples = Vec::new();
    dst_samples
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Motion blur could not allocate 16-bit video frame: {e}"))?;
    dst_samples.resize(
        pixel_count,
        crate::video_filters::Sample16 {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        },
    );

    let use_compressed_audio =
        container != "mkv" && compressed_audio.is_some_and(|tracks| !tracks.is_empty());
    let decoded_audio = if !use_compressed_audio && header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = use_compressed_audio || !decoded_audio.is_empty();

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("motion_blur");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staged_path = parent.join(format!(
        ".{file_name}.motion-blur-stage-{}-{nanos}.{container}",
        std::process::id()
    ));
    let _staged_guard = StagedOutput(staged_path.clone());

    let fps_rounded =
        ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32;
    let frame_dur_ns = (u128::from(fps.1) * 1_000_000_000 / u128::from(fps.0.max(1))) as u64;

    enum HighDepthSink {
        Mp4 {
            writer: Mp4Writer,
            hevc: Option<HevcPrecisionIntraEncoder>,
            audio_encoders: Vec<(usize, AacEncoder)>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_sink = if container == "mkv" {
        let mut enc_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width,
            height,
            fps,
            bitrate_kbps,
            decoded_audio.first().map(|a| (a.sample_rate, a.channels)),
        );
        enc_opts.video_bit_depth = target_depth;
        enc_opts.color_primaries = color.primaries;
        enc_opts.transfer_characteristics = color.transfer_characteristics;
        enc_opts.matrix_coefficients = color.matrix_coefficients;
        enc_opts.full_range = color.full_range;
        enc_opts.write_colr_nclx = true;
        enc_opts.audio_codec = RecordingAudioCodec::Aac;
        enc_opts.audio_bitrate_kbps = (bitrate_kbps / 8).max(64);
        let audio_meta: Vec<(u32, usize, [u8; 3], String)> = decoded_audio
            .iter()
            .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
            .collect();
        let mut hevc = None;
        let (fourcc, cfg): ([u8; 4], Vec<u8>) = match codec_kind {
            HighDepthCodec::Rgba16 => (*b"b64a", Vec::new()),
            HighDepthCodec::Yuv16 => (yuv16_fourcc(target_chroma), Vec::new()),
            HighDepthCodec::V210 => (*b"v210", Vec::new()),
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                let hvcc = enc.hvcc();
                hevc = Some(enc);
                (*b"hvc1", hvcc)
            }
        };
        let sink = PrecisionMatroskaSink::create(&staged_path, &enc_opts, fourcc, &cfg, &audio_meta)?;
        HighDepthSink::Mkv { sink, hevc }
    } else {
        let mut writer = Mp4Writer::create_exclusive(
            &staged_path,
            width_u32,
            height_u32,
            fps_rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        writer.set_brand(if container == "mov" {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let mut hevc = None;
        match codec_kind {
            HighDepthCodec::Rgba16 => {
                writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                writer.set_video_sample_depth(0x0040);
            }
            HighDepthCodec::Yuv16 => {
                writer.set_video_codec(yuv16_fourcc(target_chroma), [0; 4], Vec::new());
            }
            HighDepthCodec::V210 => {
                writer.set_video_codec(*b"v210", [0; 4], Vec::new());
            }
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                hevc = Some(enc);
            }
        }
        let mut audio_encoders = Vec::new();
        if use_compressed_audio {
            if let Some(tracks) = compressed_audio {
                if let Some(first) = tracks.first() {
                    writer.set_video_delay_ms(first.video_delay_ms)?;
                }
                for track in tracks {
                    let index = writer.add_audio(track.spec.clone());
                    writer.set_audio_media_start(index, track.media_start)?;
                }
            }
        } else {
            for track in &decoded_audio {
                let rate = if matches!(
                    track.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    track.sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(rate, track.channels as u16, (bitrate_kbps / 8).max(64));
                let index = writer.add_audio(AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                audio_encoders.push((index, enc));
            }
        }
        HighDepthSink::Mp4 {
            writer,
            hevc,
            audio_encoders,
        }
    };

    let load_sample16_frame = |reader: &mut crate::footage::PrecisionVideoReader,
                               idx: usize|
     -> R<Vec<crate::video_filters::Sample16>> {
        let pframe = reader.load_frame(idx)?;
        let pic_in = match pframe {
            PrecisionFrame::Rgb16(pic) => pic,
            PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
        };
        let src_rgb = pic_in.pixels();
        let src_alpha = pic_in.alpha();
        let mut buf = Vec::new();
        buf.try_reserve_exact(pixel_count)
            .map_err(|e| format!("Motion blur could not allocate 16-bit frame {idx}: {e}"))?;
        for i in 0..pixel_count {
            let c = src_rgb[i];
            buf.push(crate::video_filters::Sample16 {
                r: c.r,
                g: c.g,
                b: c.b,
                a: src_alpha.map_or(65535, |plane| plane[i]),
            });
        }
        Ok(buf)
    };

    let mut cache: std::collections::VecDeque<(usize, Vec<crate::video_filters::Sample16>)> =
        std::collections::VecDeque::with_capacity(window_cap);
    let mut blur_report: Option<crate::motion_blur::Report> = None;

    for frame_index in 0..frame_count {
        let weights =
            crate::motion_blur::temporal_neighbor_weights(frame_index, frame_count, settings);
        let min_needed = weights.iter().map(|(i, _)| *i).min().unwrap_or(frame_index);
        while cache.front().is_some_and(|(idx, _)| *idx < min_needed) {
            cache.pop_front();
        }
        for &(n_idx, _) in &weights {
            if !cache.iter().any(|(idx, _)| *idx == n_idx) {
                let loaded = load_sample16_frame(&mut reader, n_idx)?;
                cache.push_back((n_idx, loaded));
            }
        }

        let measured = {
            let mut neighbors: Vec<(&[crate::video_filters::Sample16], f64)> =
                Vec::with_capacity(weights.len());
            let mut center_pos = 0usize;
            for (pos, &(n_idx, w)) in weights.iter().enumerate() {
                if n_idx == frame_index {
                    center_pos = pos;
                }
                let slice = cache
                    .iter()
                    .find(|(idx, _)| *idx == n_idx)
                    .map(|(_, buf)| buf.as_slice())
                    .ok_or("Internal high-depth temporal cache frame missing")?;
                neighbors.push((slice, w));
            }
            crate::motion_blur::blur_samples16_temporal_frame(
                &neighbors,
                center_pos,
                &mut dst_samples,
                width,
                height,
                settings,
                frame_index as u64,
                policy,
            )?
        };
        blur_report = Some(match blur_report {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });

        let mut rgb_out = Vec::with_capacity(pixel_count);
        let mut alpha_out = if out_alpha {
            Some(Vec::with_capacity(pixel_count))
        } else {
            None
        };
        for s in &dst_samples {
            rgb_out.push(Colour::new(s.r, s.g, s.b));
            if let Some(ref mut a) = alpha_out {
                a.push(s.a);
            }
        }
        let pic_out = Picture::with_alpha(width_u32, height_u32, rgb_out, alpha_out)
            .map_err(|e| e.to_string())?;
        let pts_ns = (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
            / u128::from(fps.0.max(1))) as u64;

        match &mut active_sink {
            HighDepthSink::Mp4 { writer, hevc, .. } => match codec_kind {
                HighDepthCodec::Rgba16 => {
                    let packed = pack_b64a(&pic_out);
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::Yuv16 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                    let (_, packed) = pack_yuv16(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::V210 => {
                    let yuv =
                        YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                    let packed = pack_v210(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::HevcIntra => {
                    let yuv =
                        YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                    let sample = hevc
                        .as_ref()
                        .expect("HEVC intra encoder")
                        .encode_idr_hvcc(&yuv)?;
                    writer.write_video_sample(&sample, true)?;
                }
            },
            HighDepthSink::Mkv { sink, hevc } => {
                let packet = match codec_kind {
                    HighDepthCodec::Rgba16 => pack_b64a(&pic_out),
                    HighDepthCodec::Yuv16 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        packed
                    }
                    HighDepthCodec::V210 => {
                        let yuv = YuvPicture::from_picture(
                            &pic_out,
                            10,
                            ChromaSubsampling::Yuv422,
                            color,
                        );
                        pack_v210(&yuv)?
                    }
                    HighDepthCodec::HevcIntra => {
                        let yuv =
                            YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                        hevc.as_ref()
                            .expect("HEVC intra encoder")
                            .encode_idr_hvcc(&yuv)?
                    }
                };
                sink.write_video_packet(TimedPacket {
                    data: &packet,
                    pts_ns,
                    duration_ns: frame_dur_ns,
                    keyframe: true,
                })?;
            }
        }
    }

    match active_sink {
        HighDepthSink::Mp4 {
            mut writer,
            audio_encoders,
            ..
        } => {
            if use_compressed_audio {
                if let Some(tracks) = compressed_audio {
                    for (index, track) in tracks.iter().enumerate() {
                        for (sample, duration) in track.samples.iter().zip(&track.durations) {
                            let mut sample = sample.clone();
                            mp4::clean_aac_sample(&mut sample)?;
                            writer.write_audio_sample_with_duration(index, &sample, *duration)?;
                        }
                    }
                }
            } else {
                for ((track, enc), sound) in audio_encoders.iter().zip(&decoded_audio) {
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
                    for sample in enc.encode_pcm(&pcm, 0) {
                        writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
                        writer.write_audio_sample(*track, &sample.data)?;
                    }
                }
            }
            writer.finish()?;
        }
        HighDepthSink::Mkv { mut sink, .. } => {
            if !decoded_audio.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = decoded_audio
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    crate::queue::publish(&staged_path, output)
        .map_err(|e| format!("Cannot publish {} without overwriting: {e}", output.display()))?;

    let mut result = json!({
        "output": output,
        "width": width_u32,
        "height": height_u32,
        "frames": frame_count,
        "format": "video",
        "container": container,
        "codec": codec_label,
        "bit_depth": target_depth,
        "alpha": out_alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(mut report) = blur_report {
        report.max_cached_frames = reader_cache_capacity;
        result["motion_blur"] = report.to_json(settings);
    }
    Ok(result)
}

/// Detect, track, inspect, and recover faces in photos (8/16-bit PPM/PNG/BMP/JPEG)
/// and video (8-bit and high-depth/HDR MP4/MOV/MKV) while preserving audio,
/// timing, resolution, and playback metadata only.
fn face_recovery_operation(x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or("The face_recovery request must be a JSON object")?;
    crate::face_recovery::validate_request_object(fields)?;
    let policy = crate::memory_budget::shared_system_policy();
    let bitrate_kbps = crate::chroma_key::parse_bitrate_kbps(x)?;
    let settings = crate::face_recovery::Settings::from_json(x)?;

    let source_str = x
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("Face recovery requires a source path")?;
    let source = Path::new(source_str);
    if !source.is_file() {
        return Err(format!(
            "Face recovery source file does not exist: {}",
            source.display()
        ));
    }

    let output_opt = x
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Path::new);

    if settings.action == crate::face_recovery::Action::Recover && output_opt.is_none() {
        return Err("Face recovery requires an output path when action is recover".into());
    }
    if let Some(output) = output_opt {
        if output == source {
            return Err("Face recovery output path must differ from source".into());
        }
        refuse_key_destination(output)?;
    }

    let out_ext = output_opt.and_then(|o| {
        o.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
    });
    let inspect_only = settings.action == crate::face_recovery::Action::Inspect;

    if is_still_source(source) {
        let format = if output_opt.is_some() {
            match out_ext.as_deref() {
                Some("png") => Some("png"),
                Some("ppm") => Some("ppm"),
                other => {
                    return Err(format!(
                        "Face recovery picture output must be a PNG or PPM file, not {}",
                        other.unwrap_or("a file without an extension")
                    ))
                }
            }
        } else {
            None
        };

        let is_ppm_source = source
            .extension()
            .is_none_or(|e| e.eq_ignore_ascii_case("ppm"));
        if is_ppm_source {
            use std::io::Read;
            let (w, h, mut reader) = open_ppm_stream(source)?;
            let width = w as usize;
            let height = h as usize;
            let count = width
                .checked_mul(height)
                .ok_or("Picture dimensions overflow")?;
            let rgba_bytes = count
                .checked_mul(4)
                .ok_or("RGBA picture byte count overflows")?;
            let row_bytes = width.checked_mul(3).ok_or("PPM row width overflows")?;
            let total_bytes = u64::try_from(
                rgba_bytes
                    .checked_add(row_bytes)
                    .ok_or("Picture buffer byte count overflows")?,
            )
            .map_err(|_| "Picture buffer byte count overflows")?;
            let _frame_lease = reserve_picture_memory(
                "Face recovery",
                &policy,
                total_bytes,
                "decoded RGBA picture buffer",
            )?;
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_bytes)
                .map_err(|e| format!("Face recovery could not allocate RGBA picture: {e}"))?;
            rgba.resize(rgba_bytes, 0);
            let mut row_rgb = Vec::new();
            row_rgb
                .try_reserve_exact(row_bytes)
                .map_err(|e| format!("Face recovery could not allocate PPM row buffer: {e}"))?;
            row_rgb.resize(row_bytes, 0);
            for y in 0..height {
                reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
                let dst_row = &mut rgba[y * width * 4..(y + 1) * width * 4];
                for (src, dst) in row_rgb.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            let mut tracker = crate::face_recovery::FaceTracker::new();
            let report = crate::face_recovery::recover_bytes(
                &mut rgba,
                width,
                height,
                &settings,
                &mut tracker,
                &policy,
            )?;
            if let (Some(output), Some(fmt)) = (output_opt, format) {
                if inspect_only {
                    crate::face_recovery::draw_region_overlays_rgba8(
                        &mut rgba,
                        width,
                        height,
                        &report.regions,
                    );
                }
                if fmt == "png" {
                    let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                    write_new(output, &png_bytes)?;
                    return Ok(json!({
                        "source": source,
                        "output": output,
                        "width": w,
                        "height": h,
                        "format": "png",
                        "bit_depth": 8,
                        "frames": 1,
                        "alpha": true,
                        "face_recovery": report.to_json(&settings),
                    }));
                }
                write_rgba_as_ppm_streaming(output, w, h, &rgba, &mut row_rgb)?;
                let mut result = ppm_result(output, w, h);
                result["source"] = json!(source);
                result["bit_depth"] = json!(8);
                result["alpha"] = json!(false);
                result["face_recovery"] = report.to_json(&settings);
                return Ok(result);
            }
            return Ok(json!({
                "source": source,
                "width": w,
                "height": h,
                "format": "ppm",
                "bit_depth": 8,
                "frames": 1,
                "face_recovery": report.to_json(&settings),
            }));
        }

        // Non-PPM still (PNG, BMP, JPEG): preserve 8-bit or 16-bit precision,
        // alpha, and colorimetry.
        let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
        let (w, h, source_depth, has_alpha, primaries, transfer, mut samples, samples_lease) = {
            let _file_lease = reserve_picture_memory(
                "Face recovery",
                &policy,
                file_len,
                "source picture file",
            )?;
            let bytes = fs::read(source).map_err(|e| e.to_string())?;
            let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
            drop(bytes);
            drop(_file_lease);
            let w =
                u32::try_from(frame.width).map_err(|_| "Picture width exceeds renderer range")?;
            let h =
                u32::try_from(frame.height).map_err(|_| "Picture height exceeds renderer range")?;
            let source_depth = frame.depth;
            let has_alpha = frame.alpha.is_some();
            let primaries = frame.primaries;
            let transfer = frame.transfer;
            let count = frame
                .width
                .checked_mul(frame.height)
                .ok_or("Picture dimensions overflow")?;
            let samples_bytes = u64::try_from(
                count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit picture byte count overflows")?,
            )
            .map_err(|_| "16-bit picture byte count overflows")?;
            let samples_lease = reserve_picture_memory(
                "Face recovery",
                &policy,
                samples_bytes,
                "16-bit still picture buffer",
            )?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(count)
                .map_err(|e| format!("Face recovery could not allocate 16-bit picture: {e}"))?;
            for i in 0..count {
                samples.push(crate::video_filters::Sample16 {
                    r: frame.red[i],
                    g: frame.green[i],
                    b: frame.blue[i],
                    a: frame.alpha.as_ref().map_or(65535, |plane| plane[i]),
                });
            }
            (
                w,
                h,
                source_depth,
                has_alpha,
                primaries,
                transfer,
                samples,
                samples_lease,
            )
        };

        let mut tracker = crate::face_recovery::FaceTracker::new();
        let report = crate::face_recovery::recover_samples(
            &mut samples,
            w as usize,
            h as usize,
            &settings,
            &mut tracker,
            &policy,
        )?;

        if let (Some(output), Some(fmt)) = (output_opt, format) {
            if inspect_only {
                crate::face_recovery::draw_region_overlays_samples16(
                    &mut samples,
                    w as usize,
                    h as usize,
                    &report.regions,
                );
            }
            if fmt == "png" {
                if source_depth > 8 {
                    let png_bytes = crate::color_scopes::encode_samples16_png(
                        w,
                        h,
                        |i| {
                            let s = samples[i];
                            [s.r, s.g, s.b, s.a]
                        },
                        has_alpha,
                        primaries,
                        transfer,
                    )?;
                    drop(samples);
                    drop(samples_lease);
                    write_new(output, &png_bytes)?;
                    return Ok(json!({
                        "source": source,
                        "output": output,
                        "width": w,
                        "height": h,
                        "format": "png",
                        "bit_depth": 16,
                        "frames": 1,
                        "alpha": has_alpha,
                        "face_recovery": report.to_json(&settings),
                    }));
                }
                let count = (w as usize) * (h as usize);
                let rgba_bytes = count
                    .checked_mul(4)
                    .ok_or("RGBA8 output byte count overflows")?;
                let _rgba_lease = reserve_picture_memory(
                    "Face recovery",
                    &policy,
                    rgba_bytes as u64,
                    "RGBA8 PNG conversion buffer",
                )?;
                let mut rgba = Vec::new();
                rgba.try_reserve_exact(rgba_bytes)
                    .map_err(|e| format!("Face recovery could not allocate RGBA8 buffer: {e}"))?;
                for sample in &samples {
                    rgba.extend_from_slice(&sample.to_rgba8());
                }
                drop(samples);
                drop(samples_lease);
                let png_bytes = crate::color_scopes::encode_rgba8_png(w, h, &rgba)?;
                write_new(output, &png_bytes)?;
                return Ok(json!({
                    "source": source,
                    "output": output,
                    "width": w,
                    "height": h,
                    "format": "png",
                    "bit_depth": 8,
                    "frames": 1,
                    "alpha": true,
                    "face_recovery": report.to_json(&settings),
                }));
            }
            if source_depth > 8 {
                write_samples16_as_ppm_streaming("Face recovery", output, w, h, &samples, &policy)?;
            } else {
                write_samples_as_ppm_streaming("Face recovery", output, w, h, &samples, &policy)?;
            }
            drop(samples);
            drop(samples_lease);
            let mut result = ppm_result(output, w, h);
            result["source"] = json!(source);
            result["bit_depth"] = json!(if source_depth > 8 { 16 } else { 8 });
            result["alpha"] = json!(false);
            result["face_recovery"] = report.to_json(&settings);
            return Ok(result);
        }

        drop(samples);
        drop(samples_lease);
        return Ok(json!({
            "source": source,
            "width": w,
            "height": h,
            "format": "still",
            "bit_depth": if source_depth > 8 { 16 } else { 8 },
            "frames": 1,
            "alpha": has_alpha,
            "face_recovery": report.to_json(&settings),
        }));
    }

    // Video path
    let container = if output_opt.is_some() {
        match out_ext.as_deref() {
            Some("mov") => Some("mov"),
            Some("mkv") => Some("mkv"),
            Some("mp4") => Some("mp4"),
            _ => return Err("Face recovery video output must be an MOV, MKV, or MP4 file".into()),
        }
    } else {
        None
    };

    use crate::media_pipeline::source::{detect, SourceKind};
    let compressed_audio = match detect(source) {
        Ok(SourceKind::Mp4) => crate::footage::mp4_compressed_audio(source)?,
        Ok(SourceKind::Matroska) => crate::legacy_footage::matroska_compressed_audio(source)?,
        _ => None,
    };
    if let Ok(mut reader) = crate::footage::PrecisionVideoReader::open(source, 2) {
        let header = reader.header().clone();
        if header.bit_depth > 8 || header.color.is_hdr() {
            if let (Some(output), Some(cont)) = (output_opt, container) {
                return face_recovery_high_depth_video(
                    reader,
                    source,
                    output,
                    cont,
                    bitrate_kbps,
                    &settings,
                    &policy,
                    compressed_audio.as_deref(),
                );
            }
            // Inspect-only on high-depth video without writing output.
            let pixel_count = header
                .width
                .checked_mul(header.height)
                .ok_or("Video frame dimensions overflow")?;
            let sample_bytes = u64::try_from(
                pixel_count
                    .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
                    .ok_or("16-bit video frame byte size overflows")?,
            )
            .map_err(|_| "16-bit video frame byte size overflows")?;
            let _frame_lease = reserve_picture_memory(
                "Face recovery",
                &policy,
                sample_bytes,
                "16-bit high-depth video inspect frame",
            )?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(pixel_count)
                .map_err(|e| format!("Face recovery could not allocate 16-bit frame: {e}"))?;
            let mut tracker = crate::face_recovery::FaceTracker::new();
            let mut aggregate: Option<crate::face_recovery::Report> = None;
            for frame_index in 0..header.frame_count {
                let pframe = reader.load_frame(frame_index)?;
                let pic_in = match pframe {
                    crate::footage::PrecisionFrame::Rgb16(pic) => pic,
                    crate::footage::PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
                };
                samples.clear();
                let src_rgb = pic_in.pixels();
                let src_alpha = pic_in.alpha();
                for i in 0..pixel_count {
                    let c = src_rgb[i];
                    samples.push(crate::video_filters::Sample16 {
                        r: c.r,
                        g: c.g,
                        b: c.b,
                        a: src_alpha.map_or(65535, |plane| plane[i]),
                    });
                }
                drop(pic_in);
                let measured = crate::face_recovery::recover_samples(
                    &mut samples,
                    header.width,
                    header.height,
                    &settings,
                    &mut tracker,
                    &policy,
                )?;
                aggregate = Some(match aggregate {
                    Some(mut into) => {
                        into.merge(&measured);
                        into
                    }
                    None => measured,
                });
            }
            let mut result = json!({
                "source": source,
                "width": header.width,
                "height": header.height,
                "frames": header.frame_count,
                "fps": [header.fps.0, header.fps.1],
                "format": "video",
                "bit_depth": header.bit_depth,
                "audio_preserved": header.audio_tracks > 0,
            });
            if let Some(report) = &aggregate {
                result["face_recovery"] = report.to_json(&settings);
            }
            return Ok(result);
        }
    }

    let mut rgba_clip = crate::footage::read_rgba(source, compressed_audio.is_none())?;
    if rgba_clip.width == 0 || rgba_clip.height == 0 || rgba_clip.frames.is_empty() {
        return Err("Source has no video frames".into());
    }
    let width =
        u32::try_from(rgba_clip.width).map_err(|_| "Video width exceeds renderer range")?;
    let height =
        u32::try_from(rgba_clip.height).map_err(|_| "Video height exceeds renderer range")?;
    let count = rgba_clip.frames.len();
    let fps = rgba_clip.fps;
    let clip_bytes = u64::try_from(
        rgba_clip
            .width
            .checked_mul(rgba_clip.height)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(count))
            .ok_or("Video RGBA clip size overflows")?,
    )
    .map_err(|_| "Video RGBA clip size overflows")?;
    let _clip_lease = reserve_picture_memory(
        "Face recovery",
        &policy,
        clip_bytes,
        "decoded RGBA video clip",
    )?;

    let mut tracker = crate::face_recovery::FaceTracker::new();
    let mut aggregate: Option<crate::face_recovery::Report> = None;
    for rgba_frame in &mut rgba_clip.frames {
        let measured = crate::face_recovery::recover_bytes(
            rgba_frame,
            rgba_clip.width,
            rgba_clip.height,
            &settings,
            &mut tracker,
            &policy,
        )?;
        if inspect_only && output_opt.is_some() {
            crate::face_recovery::draw_region_overlays_rgba8(
                rgba_frame,
                rgba_clip.width,
                rgba_clip.height,
                &measured.regions,
            );
        }
        aggregate = Some(match aggregate {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });
    }

    let audio_preserved = compressed_audio
        .as_ref()
        .is_some_and(|tracks| !tracks.is_empty())
        || !rgba_clip.audio.is_empty();

    if let (Some(output), Some(cont)) = (output_opt, container) {
        let (codec, alpha) = write_rgba_clip(
            output,
            cont,
            rgba_clip,
            bitrate_kbps,
            compressed_audio.as_deref(),
        )?;
        let mut result = json!({
            "source": source,
            "output": output,
            "width": width,
            "height": height,
            "frames": count,
            "fps": [fps.0, fps.1],
            "format": "video",
            "container": cont,
            "codec": codec,
            "bit_depth": 8,
            "alpha": alpha,
            "audio_preserved": audio_preserved,
            "bitrate_kbps": bitrate_kbps,
        });
        if let Some(report) = &aggregate {
            result["face_recovery"] = report.to_json(&settings);
        }
        return Ok(result);
    }

    let mut result = json!({
        "source": source,
        "width": width,
        "height": height,
        "frames": count,
        "fps": [fps.0, fps.1],
        "format": "video",
        "bit_depth": 8,
        "audio_preserved": audio_preserved,
    });
    if let Some(report) = &aggregate {
        result["face_recovery"] = report.to_json(&settings);
    }
    Ok(result)
}

/// Recover faces on a high-depth (10/12/16-bit) or HDR video clip at full
/// 16-bit precision, preserving audio, rational FPS timing, resolution, and
/// playback colorimetry metadata only, published atomically via staging.
#[allow(clippy::too_many_arguments)]
fn face_recovery_high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    source: &Path,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    settings: &crate::face_recovery::Settings,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
) -> R<Value> {
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    use crate::footage::{pack_b64a, pack_v210, pack_yuv16, yuv16_fourcc, PrecisionFrame};
    use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
    use crate::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    use disc_library::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighDepthCodec {
        Rgba16,
        Yuv16,
        V210,
        HevcIntra,
    }

    struct StagedOutput(std::path::PathBuf);
    impl Drop for StagedOutput {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let header = reader.header().clone();
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("Source has no video frames".into());
    }
    if header.fps.0 == 0 || header.fps.1 == 0 {
        return Err("Source has an invalid picture rate".into());
    }
    let width = header.width;
    let height = header.height;
    let width_u32 = u32::try_from(width).map_err(|_| "Video width exceeds renderer range")?;
    let height_u32 = u32::try_from(height).map_err(|_| "Video height exceeds renderer range")?;
    let frame_count = header.frame_count;
    let fps = header.fps;
    let color = header.color;

    let hevc_aligned = |chroma: ChromaSubsampling| -> bool {
        let (sw, sh) = match chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        width >= 2 && height >= 2 && width % sw == 0 && height % sh == 0
    };

    let (codec_kind, target_depth, target_chroma, out_alpha) = if header.has_alpha {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    } else if header.bit_depth >= 16 {
        if header.is_native_yuv {
            (HighDepthCodec::Yuv16, 16u8, header.chroma, false)
        } else {
            (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
        }
    } else if header.bit_depth == 10
        && header.chroma == ChromaSubsampling::Yuv422
        && width % 2 == 0
        && container != "mp4"
    {
        (HighDepthCodec::V210, 10u8, ChromaSubsampling::Yuv422, false)
    } else if hevc_aligned(header.chroma) {
        (
            HighDepthCodec::HevcIntra,
            header.bit_depth.clamp(8, 12),
            header.chroma,
            false,
        )
    } else {
        (HighDepthCodec::Rgba16, 16u8, ChromaSubsampling::Yuv444, true)
    };

    let codec_label = match codec_kind {
        HighDepthCodec::Rgba16 => "b64a",
        HighDepthCodec::Yuv16 => "yuv16",
        HighDepthCodec::V210 => "v210",
        HighDepthCodec::HevcIntra => "hevc_intra",
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("Video frame dimensions overflow")?;
    let sample_frame_bytes = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<crate::video_filters::Sample16>())
            .ok_or("16-bit video frame byte size overflows")?,
    )
    .map_err(|_| "16-bit video frame byte size overflows")?;
    let _frame_lease = reserve_picture_memory(
        "Face recovery",
        policy,
        sample_frame_bytes,
        "16-bit high-depth video working frame",
    )?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(pixel_count)
        .map_err(|e| format!("Face recovery could not allocate 16-bit video frame: {e}"))?;

    let use_compressed_audio = container != "mkv"
        && compressed_audio.is_some_and(|tracks| !tracks.is_empty());
    let decoded_audio = if !use_compressed_audio && header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = use_compressed_audio || !decoded_audio.is_empty();

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("face-recovery");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staged_path = parent.join(format!(
        ".{file_name}.face-recovery-stage-{}-{nanos}.{container}",
        std::process::id()
    ));
    let _staged_guard = StagedOutput(staged_path.clone());

    let fps_rounded =
        ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32;
    let frame_dur_ns = (u128::from(fps.1) * 1_000_000_000 / u128::from(fps.0.max(1))) as u64;

    enum HighDepthSink {
        Mp4 {
            writer: Mp4Writer,
            hevc: Option<HevcPrecisionIntraEncoder>,
            audio_encoders: Vec<(usize, AacEncoder)>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_sink = if container == "mkv" {
        let mut enc_opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width,
            height,
            fps,
            bitrate_kbps,
            decoded_audio.first().map(|a| (a.sample_rate, a.channels)),
        );
        enc_opts.video_bit_depth = target_depth;
        enc_opts.color_primaries = color.primaries;
        enc_opts.transfer_characteristics = color.transfer_characteristics;
        enc_opts.matrix_coefficients = color.matrix_coefficients;
        enc_opts.full_range = color.full_range;
        enc_opts.write_colr_nclx = true;
        enc_opts.audio_codec = RecordingAudioCodec::Aac;
        enc_opts.audio_bitrate_kbps = (bitrate_kbps / 8).max(64);
        let audio_meta: Vec<(u32, usize, [u8; 3], String)> = decoded_audio
            .iter()
            .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
            .collect();
        let mut hevc = None;
        let (fourcc, cfg): ([u8; 4], Vec<u8>) = match codec_kind {
            HighDepthCodec::Rgba16 => (*b"b64a", Vec::new()),
            HighDepthCodec::Yuv16 => (yuv16_fourcc(target_chroma), Vec::new()),
            HighDepthCodec::V210 => (*b"v210", Vec::new()),
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                let hvcc = enc.hvcc();
                hevc = Some(enc);
                (*b"hvc1", hvcc)
            }
        };
        let sink = PrecisionMatroskaSink::create(&staged_path, &enc_opts, fourcc, &cfg, &audio_meta)?;
        HighDepthSink::Mkv { sink, hevc }
    } else {
        let mut writer = Mp4Writer::create_exclusive(
            &staged_path,
            width_u32,
            height_u32,
            fps_rounded,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(policy.mode.is_yolo())?;
        writer.set_brand(if container == "mov" {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        });
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let mut hevc = None;
        match codec_kind {
            HighDepthCodec::Rgba16 => {
                writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                writer.set_video_sample_depth(0x0040);
            }
            HighDepthCodec::Yuv16 => {
                writer.set_video_codec(yuv16_fourcc(target_chroma), [0; 4], Vec::new());
            }
            HighDepthCodec::V210 => {
                writer.set_video_codec(*b"v210", [0; 4], Vec::new());
            }
            HighDepthCodec::HevcIntra => {
                let enc = HevcPrecisionIntraEncoder::new(
                    width,
                    height,
                    fps,
                    target_depth,
                    target_chroma,
                    color,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                hevc = Some(enc);
            }
        }
        let mut audio_encoders = Vec::new();
        if use_compressed_audio {
            if let Some(tracks) = compressed_audio {
                if let Some(first) = tracks.first() {
                    writer.set_video_delay_ms(first.video_delay_ms)?;
                }
                for track in tracks {
                    let index = writer.add_audio(track.spec.clone());
                    writer.set_audio_media_start(index, track.media_start)?;
                }
            }
        } else {
            for track in &decoded_audio {
                let rate = if matches!(
                    track.sample_rate,
                    32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
                ) {
                    track.sample_rate
                } else {
                    48_000
                };
                let enc = AacEncoder::new(rate, track.channels as u16, (bitrate_kbps / 8).max(64));
                let index = writer.add_audio(AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    enc.sample_rate,
                    enc.channels,
                    enc.audio_specific_config(),
                ));
                audio_encoders.push((index, enc));
            }
        }
        HighDepthSink::Mp4 {
            writer,
            hevc,
            audio_encoders,
        }
    };

    let mut tracker = crate::face_recovery::FaceTracker::new();
    let mut aggregate: Option<crate::face_recovery::Report> = None;
    let inspect_only = settings.action == crate::face_recovery::Action::Inspect;

    for frame_index in 0..frame_count {
        let pframe = reader.load_frame(frame_index)?;
        let pic_in = match pframe {
            PrecisionFrame::Rgb16(pic) => pic,
            PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
        };
        samples.clear();
        let src_rgb = pic_in.pixels();
        let src_alpha = pic_in.alpha();
        for i in 0..pixel_count {
            let c = src_rgb[i];
            samples.push(crate::video_filters::Sample16 {
                r: c.r,
                g: c.g,
                b: c.b,
                a: src_alpha.map_or(65535, |plane| plane[i]),
            });
        }
        drop(pic_in);

        let measured = crate::face_recovery::recover_samples(
            &mut samples,
            width,
            height,
            settings,
            &mut tracker,
            policy,
        )?;
        if inspect_only {
            crate::face_recovery::draw_region_overlays_samples16(
                &mut samples,
                width,
                height,
                &measured.regions,
            );
        }
        aggregate = Some(match aggregate {
            Some(mut into) => {
                into.merge(&measured);
                into
            }
            None => measured,
        });

        let mut rgb_out = Vec::with_capacity(pixel_count);
        let mut alpha_out = if out_alpha {
            Some(Vec::with_capacity(pixel_count))
        } else {
            None
        };
        for s in &samples {
            rgb_out.push(Colour::new(s.r, s.g, s.b));
            if let Some(ref mut a) = alpha_out {
                a.push(s.a);
            }
        }
        let pic_out = Picture::with_alpha(width_u32, height_u32, rgb_out, alpha_out)
            .map_err(|e| e.to_string())?;
        let pts_ns = (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
            / u128::from(fps.0.max(1))) as u64;

        match &mut active_sink {
            HighDepthSink::Mp4 { writer, hevc, .. } => match codec_kind {
                HighDepthCodec::Rgba16 => {
                    let packed = pack_b64a(&pic_out);
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::Yuv16 => {
                    let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                    let (_, packed) = pack_yuv16(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::V210 => {
                    let yuv =
                        YuvPicture::from_picture(&pic_out, 10, ChromaSubsampling::Yuv422, color);
                    let packed = pack_v210(&yuv)?;
                    writer.write_video_sample(&packed, true)?;
                }
                HighDepthCodec::HevcIntra => {
                    let yuv = YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                    let sample = hevc
                        .as_ref()
                        .expect("HEVC intra encoder")
                        .encode_idr_hvcc(&yuv)?;
                    writer.write_video_sample(&sample, true)?;
                }
            },
            HighDepthSink::Mkv { sink, hevc } => {
                let packet = match codec_kind {
                    HighDepthCodec::Rgba16 => pack_b64a(&pic_out),
                    HighDepthCodec::Yuv16 => {
                        let yuv = YuvPicture::from_picture(&pic_out, 16, target_chroma, color);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        packed
                    }
                    HighDepthCodec::V210 => {
                        let yuv = YuvPicture::from_picture(
                            &pic_out,
                            10,
                            ChromaSubsampling::Yuv422,
                            color,
                        );
                        pack_v210(&yuv)?
                    }
                    HighDepthCodec::HevcIntra => {
                        let yuv =
                            YuvPicture::from_picture(&pic_out, target_depth, target_chroma, color);
                        hevc.as_ref()
                            .expect("HEVC intra encoder")
                            .encode_idr_hvcc(&yuv)?
                    }
                };
                sink.write_video_packet(TimedPacket {
                    data: &packet,
                    pts_ns,
                    duration_ns: frame_dur_ns,
                    keyframe: true,
                })?;
            }
        }
    }

    match active_sink {
        HighDepthSink::Mp4 {
            mut writer,
            audio_encoders,
            ..
        } => {
            if use_compressed_audio {
                if let Some(tracks) = compressed_audio {
                    for (index, track) in tracks.iter().enumerate() {
                        for (sample, duration) in track.samples.iter().zip(&track.durations) {
                            let mut sample = sample.clone();
                            mp4::clean_aac_sample(&mut sample)?;
                            writer.write_audio_sample_with_duration(index, &sample, *duration)?;
                        }
                    }
                }
            } else {
                for ((track, enc), sound) in audio_encoders.iter().zip(&decoded_audio) {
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
                    for sample in enc.encode_pcm(&pcm, 0) {
                        writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
                        writer.write_audio_sample(*track, &sample.data)?;
                    }
                }
            }
            writer.finish()?;
        }
        HighDepthSink::Mkv { mut sink, .. } => {
            if !decoded_audio.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = decoded_audio
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    crate::queue::publish(&staged_path, output)
        .map_err(|e| format!("Cannot publish {} without overwriting: {e}", output.display()))?;

    let mut result = json!({
        "source": source,
        "output": output,
        "width": width_u32,
        "height": height_u32,
        "frames": frame_count,
        "fps": [fps.0, fps.1],
        "format": "video",
        "container": container,
        "codec": codec_label,
        "bit_depth": target_depth,
        "alpha": out_alpha,
        "audio_preserved": audio_preserved,
        "bitrate_kbps": bitrate_kbps,
    });
    if let Some(report) = &aggregate {
        result["face_recovery"] = report.to_json(settings);
    }
    Ok(result)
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
pub(crate) fn validate_interchange_forms(x: &Value) -> R<()> {
    let flat_ratio = crate::net::INTERCHANGE_FLAT_PIXEL_ASPECT_FIELDS
        .iter()
        .any(|key| x.get(*key).is_some());
    if x.get("pixel_aspect_ratio").is_some() && flat_ratio {
        return Err("Use either pixel_aspect_ratio or flat spacing fields".into());
    }
    let flat_timecode = crate::net::INTERCHANGE_FLAT_TIMECODE_FIELDS
        .iter()
        .any(|key| x.get(*key).is_some());
    if x.get("timecode").is_some() && flat_timecode {
        return Err("Use either timecode or flat timecode fields".into());
    }
    Ok(())
}

pub fn operation(name: &str, x: &Value) -> R<Value> {
    if name == "face_recovery" {
        return face_recovery_operation(x);
    }
    if name == "interchange_atoms" {
        validate_interchange_forms(x)?;
    }
    let (source, output) = paths(x)?;
    if name == "interchange_atoms" && output.extension().is_none_or(|e| e != "mp4") {
        return Err("Interchange output must be an MP4 file".into());
    }
    if name == "chroma_key" {
        return chroma_key_operation(source, output, x);
    }
    if name == "halftone_print" {
        return halftone_print_operation(source, output, x);
    }
    if name == "privacy_pixelation" {
        return privacy_pixelation_operation(source, output, x);
    }
    if name == crate::oil_paint::OPERATION {
        return oil_paint_effect_operation(source, output, x);
    }
    if name == "posterize_effect" {
        return posterize_effect_operation(source, output, x);
    }
    if name == "kaleidoscope" {
        return kaleidoscope_operation(source, output, x);
    }
    if name == "tilt_shift" {
        return tilt_shift_operation(source, output, x);
    }
    if name == "motion_blur" {
        return motion_blur_operation(source, output, x);
    }
    if name == "watercolor_effect" {
        return watercolor_effect_operation(source, output, x);
    }
    let source_is_ppm = source.extension().is_none_or(|e| e == "ppm");
    if name != "interchange_atoms" && !source_is_ppm {
        return video_operation(name, source, output, x);
    }
    if name != "interchange_atoms" && output.extension().is_none_or(|e| e != "ppm") {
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
        "interchange_atoms" => interchange(source, output, x),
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
        &crate::media_pipeline::types::MediaTags::default(), compressed_audio.as_deref(), None)?;
    Ok(
        json!({"output":output,"width":width,"height":height,"frames":count,"format":"video","audio_preserved":compressed_audio.as_ref().is_some_and(|tracks| !tracks.is_empty()) || !clip.audio.is_empty()}),
    )
}
fn interchange(source: &Path, output: &Path, x: &Value) -> R<Value> {
    validate_interchange_forms(x)?;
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
    let flat_ratio = crate::net::INTERCHANGE_FLAT_PIXEL_ASPECT_FIELDS
        .iter()
        .any(|key| x.get(*key).is_some());
    if flat_ratio || x.get("pixel_aspect_ratio").is_some() {
        let spacing = x.get("pixel_aspect_ratio").unwrap_or(x);
        let ratio = crate::interchange_atoms::PixelAspectRatio {
            h_spacing: integer(spacing, "horizontal", 1)?,
            v_spacing: integer(spacing, "vertical", 1)?,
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
    // The declaration names the aperture in whole pixels (crop_x, crop_y,
    // crop_width, crop_height); the numerator and denominator fields carry
    // the same aperture as a ratio. The whole-pixel form is a numerator over
    // a denominator of one, and the ratio form wins when both are present.
    let whole_pixels = ["crop_width", "crop_height", "crop_x", "crop_y"]
        .iter()
        .any(|key| x.get(key).is_some());
    if crop_keys.iter().any(|key| x.get(key).is_some()) || whole_pixels {
        let width_n = if x.get("crop_width_n").is_some() {
            integer(x, "crop_width_n", 1)?
        } else {
            integer(x, "crop_width", 1)?
        };
        let height_n = if x.get("crop_height_n").is_some() {
            integer(x, "crop_height_n", 1)?
        } else {
            integer(x, "crop_height", 1)?
        };
        let offset = |plain: &str, ratio: &str| -> R<i64> {
            for key in [ratio, plain] {
                if let Some(value) = x.get(key) {
                    return value.as_i64().ok_or_else(|| format!("Invalid {key}"));
                }
            }
            Ok(0)
        };
        let aperture = crate::interchange_atoms::CleanAperture {
            width: (width_n, integer(x, "crop_width_d", 1)?),
            height: (height_n, integer(x, "crop_height_d", 1)?),
            horizontal_offset: (
                offset("crop_x", "horizontal_offset_n")?
                    .try_into()
                    .map_err(|_| "Invalid horizontal_offset_n")?,
                integer(x, "horizontal_offset_d", 1)?,
            ),
            vertical_offset: (
                offset("crop_y", "vertical_offset_n")?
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
    // Both public forms use the same reader. An absent component has its
    // documented zero/false default; an explicitly invalid value does not.
    let flat_timecode = crate::net::INTERCHANGE_FLAT_TIMECODE_FIELDS
        .iter()
        .any(|key| x.get(*key).is_some());
    let timecode_request = if let Some(value) = x.get("timecode") {
        Some((value.as_object().ok_or("Invalid timecode")?, false))
    } else if flat_timecode {
        Some((x.as_object().ok_or("Invalid timecode")?, true))
    } else {
        None
    };
    if let Some((value, flat)) = timecode_request {
        use crate::interchange_atoms::{FrameRate, Timecode, TimecodeDescription};
        let get = |key: &str| -> Option<&Value> {
            if flat {
                value.get(&format!("timecode_{key}")).or_else(|| value.get(key))
            } else {
                value.get(key)
            }
        };
        let rate_value = get("rate").ok_or("Missing timecode rate")?;
        let rate_label = match rate_value {
            Value::String(label) => label.clone(),
            Value::Number(number) => number.as_f64().ok_or("Invalid timecode rate")?.to_string(),
            _ => return Err("Invalid timecode rate".into()),
        };
        let rate = match rate_label.as_str() {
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
            match get(key) {
                None => Ok(0),
                Some(value) => value.as_u64().and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| format!("Invalid timecode {key}")),
            }
        };
        let description = TimecodeDescription {
            timecode: Timecode {
                hours: component("hours")?,
                minutes: component("minutes")?,
                seconds: component("seconds")?,
                frames: component("frames")?,
                drop_frame: match get("drop_frame") {
                    None => false,
                    Some(value) => value.as_bool().ok_or("Invalid timecode drop_frame")?,
                },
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

#[cfg(test)]
mod interchange_form_tests {
    use super::*;

    #[test]
    fn mixed_interchange_forms_fail_before_media_work() {
        let missing = Path::new("definitely-missing-interchange-source.mp4");
        let output = Path::new("definitely-uncreated-interchange-output.mp4");
        for (flat_key, flat_value) in [
            ("timecode_rate", json!("29.97")),
            ("timecode_hours", json!(2)),
            ("timecode_minutes", json!(3)),
            ("timecode_seconds", json!(4)),
            ("timecode_frames", json!(5)),
            ("timecode_drop_frame", json!(true)),
            ("rate", json!("29.97")),
            ("drop_frame", json!(true)),
        ] {
            let err = operation(
                "interchange_atoms",
                &json!({
                    "source": missing,
                    "output": output,
                    "timecode": {"rate": "24", "hours": 1},
                    flat_key: flat_value
                }),
            )
            .unwrap_err();
            assert!(
                err.contains("Use either timecode or flat timecode fields"),
                "{flat_key}: {err}"
            );
            assert!(!output.exists());
        }
        let ratio_err = operation(
            "interchange_atoms",
            &json!({
                "source": missing,
                "output": output,
                "pixel_aspect_ratio": {"horizontal": 4, "vertical": 3},
                "horizontal": 16
            }),
        )
        .unwrap_err();
        assert!(
            ratio_err.contains("Use either pixel_aspect_ratio or flat spacing fields"),
            "{ratio_err}"
        );
        assert!(!output.exists());
    }
}

#[cfg(test)]
mod oil_paint_missing_source_tests {
    use super::*;

    #[test]
    fn read_ppm_and_open_ppm_stream_include_missing_path() {
        let missing = Path::new("definitely-missing-oil-paint-source.ppm");
        let read_err = read_ppm(missing).unwrap_err();
        assert!(
            read_err.contains("definitely-missing-oil-paint-source.ppm"),
            "read_ppm error must include the failing source path: {read_err}"
        );

        let stream_err = open_ppm_stream(missing).unwrap_err();
        assert!(
            stream_err.contains("definitely-missing-oil-paint-source.ppm"),
            "open_ppm_stream error must include the failing source path: {stream_err}"
        );
    }

    #[test]
    fn oil_paint_missing_sources_include_failing_path_across_media_kinds() {
        for (source_name, output_name) in [
            (
                "definitely-missing-oil-paint.ppm",
                "definitely-uncreated-oil-paint.ppm",
            ),
            (
                "definitely-missing-oil-paint.png",
                "definitely-uncreated-oil-paint.png",
            ),
            (
                "definitely-missing-oil-paint.mp4",
                "definitely-uncreated-oil-paint.mp4",
            ),
        ] {
            let missing = Path::new(source_name);
            let output = Path::new(output_name);
            let err = operation(
                crate::oil_paint::OPERATION,
                &json!({"source": missing, "output": output}),
            )
            .unwrap_err();
            assert!(
                err.contains(source_name),
                "missing-input error for {source_name} must include the source path: {err}"
            );
            assert!(
                !output.exists(),
                "missing-input refusal must not create {output_name}"
            );
        }
    }
}
