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

/// Open a binary P6 PPM file and parse only its header, verifying the exact
/// remaining pixel payload length without loading the file into RAM.
fn open_ppm_stream(path: &Path) -> R<(u32, u32, std::io::BufReader<fs::File>)> {
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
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
    output: &Path,
    w: u32,
    h: u32,
    samples: &[crate::video_filters::Sample16],
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<()> {
    let width = w as usize;
    let height = h as usize;
    let row_bytes = width.checked_mul(6).ok_or("16-bit PPM row width overflows")?;
    let _row_lease = reserve_picture_memory("Halftone", policy, row_bytes as u64, "16-bit PPM output row buffer")?;
    let mut row_rgb = Vec::new();
    row_rgb
        .try_reserve_exact(row_bytes)
        .map_err(|e| format!("Halftone could not allocate 16-bit PPM row buffer: {e}"))?;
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

fn is_still_source(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        None => true,
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "ppm" | "png" | "bmp" | "jpg" | "jpeg"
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

/// Read a still picture into memory for an operation.
///
/// A picture that holds eight bits per channel is read as eight bit pixels,
/// and a picture that holds more is read as sixteen bit samples, so every bit
/// the picture carries reaches the painting.
fn read_still_picture(
    source: &Path,
    policy: &crate::memory_budget::BudgetPolicy,
    label: &str,
) -> R<StillPicture> {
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
            reader.read_exact(&mut row_rgb).map_err(|e| e.to_string())?;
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

    // Non-PPM still (PNG, BMP, JPEG): reserve the raw file bytes before the
    // read, convert to 16-bit samples under a reserved lease, and drop the
    // source bytes and the decoded planes as soon as they are read.
    let file_len = fs::metadata(source).map_err(|e| e.to_string())?.len();
    let (w, h, depth, has_alpha, primaries, transfer, samples, lease) = {
        let _file_lease =
            reserve_picture_memory(label, policy, file_len, "source picture file")?;
        let bytes = fs::read(source).map_err(|e| e.to_string())?;
        let (frame, _) = crate::color_scopes::decode_still_picture(source, &bytes, true)?;
        drop(bytes);
        drop(_file_lease);
        let w = u32::try_from(frame.width)
            .map_err(|_| "Picture width exceeds renderer range")?;
        let h = u32::try_from(frame.height)
            .map_err(|_| "Picture height exceeds renderer range")?;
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
        let lease = reserve_picture_memory(
            label,
            policy,
            samples_bytes,
            "16-bit still picture buffer",
        )?;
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
        (w, h, depth, has_alpha, primaries, transfer, samples, lease)
    };
    Ok(StillPicture::Samples {
        width: w,
        height: h,
        depth,
        has_alpha,
        primaries,
        transfer,
        pixels: samples,
        _lease: lease,
    })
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
                    write_samples16_as_ppm_streaming(output, w, h, &samples, &policy)?;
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
                    write_samples16_as_ppm_streaming(output, w, h, &samples, &policy)?;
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
trait ClipPainter {
    /// How many frames on each side of the painted frame the painter reads.
    fn radius(&self) -> usize;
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
fn high_depth_video(
    mut reader: crate::footage::PrecisionVideoReader,
    output: &Path,
    container: &str,
    bitrate_kbps: u32,
    policy: &crate::memory_budget::BudgetPolicy,
    compressed_audio: Option<&[crate::footage::CompressedAudioTrack]>,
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

    let mut window: Vec<Vec<crate::video_filters::Sample16>> = Vec::new();
    let mut window_start = 0usize;
    let mut next_load = 0usize;
    for frame_index in 0..frame_count {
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
        "Halftone",
        &mut painter,
    )?;
    result["halftone"] = painter.report.to_json(settings);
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
            write_samples16_as_ppm_streaming(output, w, h, &samples, &policy)?;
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
                write_samples16_as_ppm_streaming(output, w, h, &samples, &policy)?;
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
            write_samples16_as_ppm_streaming(output, w, h, &dst_samples, &policy)?;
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
                write_samples16_as_ppm_streaming(output, w, h, &samples, &policy)?;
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
