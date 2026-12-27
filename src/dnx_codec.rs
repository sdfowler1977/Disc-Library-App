//! The `dnx_codec` operation: native SMPTE VC-3 encode, decode and probe.
//!
//! The codec itself lives in `disc_library::media_pipeline::dnx`. This module
//! is the product surface around it: it reads real pictures, codes them with
//! the in-house VC-3 writer, writes them into a bare VC-3 stream or a real
//! container through the in-house container writers, reads them back, and
//! reports what happened. Every operational setting arrives either in the
//! request or from the `dnx.*` settings registry, so nothing about the encode
//! is fixed at compile time.

use std::path::Path;

use disc_library::media_pipeline::dnx::{
    self, decode_dnx_frame, probe_dnx_frame, read_dnx_stream, write_dnx_access_units,
    DnxMezzanineEncoder, DnxPlaneComponent, DnxProfileSpec, DnxSettings, DnxFamily,
};
use serde_json::{json, Map, Value};

type R<T> = Result<T, String>;

/// Every field the `dnx_codec` operation accepts. A request that names anything
/// else is refused rather than silently ignored.
pub const DNX_OPERATION_FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "container",
    "frames",
    "reference",
    "family",
    "profile",
    "width",
    "height",
    "bitrate_mbps",
    "bit_depth",
    "chroma",
    "alpha",
    "interlaced",
    "frame_rate",
    "frame_rate_denominator",
    "quantisation_scale",
    "intra_quantisation_bias",
    "slice_count",
    "rate_control",
    "max_slice_bytes",
];

/// Read one VC-3 description out of an operation request.
///
/// A frame rate arrives either as a `[numerator, denominator]` pair or as a
/// numerator plus a `frame_rate_denominator`, because the settings registry
/// stores the two halves separately.
fn dnx_settings_from_request(map: &Map<String, Value>) -> R<DnxSettings> {
    let mut object = Map::new();
    for key in [
        "family",
        "profile",
        "width",
        "height",
        "bitrate_mbps",
        "bit_depth",
        "chroma",
        "alpha",
        "interlaced",
        "quantisation_scale",
        "intra_quantisation_bias",
        "slice_count",
        "rate_control",
        "max_slice_bytes",
    ] {
        if let Some(item) = map.get(key) {
            object.insert(key.to_owned(), item.clone());
        }
    }
    let numerator = map.get("frame_rate");
    let denominator = map.get("frame_rate_denominator");
    match (numerator, denominator) {
        (Some(Value::Number(_)), Some(Value::Number(_))) => {
            let pair = json!([numerator, denominator]);
            object.insert("frame_rate".to_owned(), pair);
        }
        (Some(item), None) => {
            object.insert("frame_rate".to_owned(), item.clone());
        }
        _ => {}
    }
    DnxSettings::from_json(&Value::Object(object))
}

/// The raw planar 8-bit 4:2:0 frames a `dnx_codec` encode reads, or a
/// deterministic gradient where the request names no source.
fn dnx_request_frames(
    source: Option<&str>,
    width: usize,
    height: usize,
    frames: usize,
) -> R<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>> {
    let luma_bytes = width * height;
    let cw = width / 2;
    let ch = height / 2;
    let chroma_bytes = cw * ch;
    let per_frame = luma_bytes + 2 * chroma_bytes;
    let Some(path) = source else {
        let mut out = Vec::with_capacity(frames);
        for index in 0..frames {
            let mut y = vec![0u8; luma_bytes];
            for row in 0..height {
                for col in 0..width {
                    let value = (col as u32 * 7 + row as u32 * 13 + index as u32 * 5) % 256;
                    y[row * width + col] = value as u8;
                }
            }
            let mut u = vec![0u8; chroma_bytes];
            let mut v = vec![0u8; chroma_bytes];
            for row in 0..ch {
                for col in 0..cw {
                    u[row * cw + col] = (col as u16 * 3 + row as u16) as u8;
                    v[row * cw + col] = (row as u16 * 5 + col as u16 * 2) as u8;
                }
            }
            out.push((y, u, v));
        }
        return Ok(out);
    };
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path:?}: {e}"))?;
    let available = bytes.len() / per_frame.max(1);
    let count = available.min(frames);
    if count == 0 {
        return Err(format!(
            "{path:?} holds {} bytes, short of one {width}x{height} 4:2:0 frame of {per_frame} bytes",
            bytes.len(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let base = index * per_frame;
        out.push((
            bytes[base..base + luma_bytes].to_vec(),
            bytes[base + luma_bytes..base + luma_bytes + chroma_bytes].to_vec(),
            bytes[base + luma_bytes + chroma_bytes..base + per_frame].to_vec(),
        ));
    }
    Ok(out)
}

/// Write the decoded planes of a VC-3 stream back out as raw 8-bit 4:2:0.
fn dnx_write_decoded_planes(path: &Path, frames: &[dnx::DecodedDnxFrame]) -> R<usize> {
    let mut out = Vec::new();
    for frame in frames {
        let width = frame.width as usize;
        let height = frame.height as usize;
        let cw = width / frame.chroma.horizontal_divisor();
        let shift = u32::from(frame.bit_depth.saturating_sub(8)).max(1);
        let mut plane = vec![0u8; width * height];
        for (index, sample) in frame.luma.iter().enumerate() {
            plane[index] = (*sample >> shift).min(255) as u8;
        }
        out.extend_from_slice(&plane);
        for chroma in [&frame.cb, &frame.cr] {
            let mut small = vec![0u8; cw * height];
            for (index, sample) in chroma.iter().enumerate() {
                small[index] = (*sample >> shift).min(255) as u8;
            }
            out.extend_from_slice(&small);
        }
    }
    std::fs::write(path, &out).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(out.len())
}

/// The container a file name asks for, read from its extension.
fn container_extension_of(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?;
    match extension.to_ascii_lowercase().as_str() {
        "mp4" => Some("mp4"),
        "mkv" => Some("mkv"),
        "mov" => Some("mov"),
        "ts" | "m2ts" | "mts" => Some("ts"),
        "flv" => Some("flv"),
        "fmp4" => Some("fmp4"),
        "webm" => Some("webm"),
        _ => None,
    }
}

/// Run one `dnx_codec` operation.
///
/// `profiles` lists the published points, `settings` echoes the resolved
/// description, `encode` codes real pictures into a VC-3 stream or a real
/// container, `decode` reads a VC-3 stream back out, and `probe` reports what a
/// stream holds without decoding its payload.
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or_else(|| "dnx_codec: expected a JSON object".to_string())?;
    for key in map.keys() {
        if !DNX_OPERATION_FIELDS.contains(&key.as_str()) {
            return Err(format!("dnx_codec: unknown field {key:?}"));
        }
    }
    let action = map.get("action").and_then(Value::as_str).unwrap_or("profiles");
    match action {
        "profiles" => Ok(json!({
            "operation": "dnx_codec",
            "action": "profiles",
            "profiles": dnx::published_dnx_profiles()
                .iter()
                .map(DnxProfileSpec::to_json)
                .collect::<Vec<_>>(),
        })),
        "settings" => {
            let settings = dnx_settings_from_request(map)?;
            Ok(json!({
                "operation": "dnx_codec",
                "action": "settings",
                "settings": settings.to_json(),
            }))
        }
        "encode" => dnx_encode_operation(map),
        "decode" => dnx_decode_operation(map),
        "probe" => dnx_probe_operation(map),
        other => Err(format!("dnx_codec: unknown action {other:?}")),
    }
}

/// Code real pictures into a VC-3 stream, or into a real container.
fn dnx_encode_operation(map: &Map<String, Value>) -> R<Value> {
    let settings = dnx_settings_from_request(map)?;
    let width = settings.width as usize;
    let height = settings.height as usize;
    let frames = map
        .get("frames")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let source = map.get("source").and_then(Value::as_str);
    let pictures = dnx_request_frames(source, width, height, frames)?;
    let output = map
        .get("output")
        .and_then(Value::as_str)
        .ok_or("dnx_codec encode needs an output path".to_string())?;
    let path = Path::new(output);
    let container = map
        .get("container")
        .and_then(Value::as_str)
        .or_else(|| container_extension_of(path));
    let started = std::time::Instant::now();
    let written;
    let mut infos = Vec::with_capacity(pictures.len());
    match container {
        None => {
            let mut encoder = DnxMezzanineEncoder::new(width, height, &settings)?;
            let mut units = Vec::with_capacity(pictures.len());
            for (y, u, v) in &pictures {
                units.push(encoder.encode_yuv420p_checked(y, u, v)?);
            }
            written = write_dnx_access_units(path, &units)?;
            for unit in &units {
                let mut info = probe_dnx_frame(unit)?;
                info.profile = dnx::dnx_profile_for(&info);
                infos.push(info);
            }
        }
        Some(name) => {
            written = dnx_write_container(path, name, &settings, &pictures)?;
            infos = dnx_container_frame_infos(path)?;
        }
    }
    let elapsed = started.elapsed().as_micros() as u64;
    Ok(json!({
        "operation": "dnx_codec",
        "action": "encode",
        "output": output,
        "bytes": written,
        "elapsed_us": elapsed,
        "report": dnx::dnx_encode_report(&infos, elapsed),
    }))
}

/// Write the pictures into a real container through the in-house writers.
fn dnx_write_container(
    path: &Path,
    container: &str,
    settings: &DnxSettings,
    pictures: &[(Vec<u8>, Vec<u8>, Vec<u8>)],
) -> R<usize> {
    let kind = crate::container_recording::RecordingContainer::parse(container)
        .ok_or_else(|| format!("dnx_codec: unsupported container {container:?}"))?;
    let mut options = crate::container_recording::ContainerEncodeOptions::basic_default(
        kind,
        settings.width as usize,
        settings.height as usize,
        settings.frame_rate,
        settings.bitrate_mbps.saturating_mul(1000).max(64),
        None,
    );
    options.video_codec = match settings.family {
        DnxFamily::Dnxhd => crate::container_recording::RecordingVideoCodec::Dnxhd,
        DnxFamily::Dnxhr => crate::container_recording::RecordingVideoCodec::Dnxhr,
    };
    options.dnx = Some(settings.clone());
    let mut sink = crate::container_recording::ContainerMediaSink::create(path, options)?;
    for (y, u, v) in pictures {
        sink.push_yuv420p(y, u, v)?;
    }
    sink.finish()?;
    std::fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))
        .map(|meta| meta.len() as usize)
}

/// The VC-3 access units inside a finished container.
///
/// A container carries its own framing, so the access units are recovered by
/// finding each frame magic inside the media data and reading the frame's own
/// slice table to learn where it ends.
fn dnx_magic_scan_units(bytes: &[u8]) -> Vec<Vec<u8>> {
    let magic = [b'V', b'C', b'3', b'\x01'];
    let mut units = Vec::new();
    let mut cursor = 0usize;
    while let Some(found) = find_bytes(bytes, &magic, cursor) {
        let end = match dnx::dnx_access_unit_length(&bytes[found..]) {
            Ok(length) => (found + length).min(bytes.len()),
            Err(_) => (found + magic.len()).min(bytes.len()),
        };
        units.push(bytes[found..end].to_vec());
        cursor = end;
        if units.len() >= 4096 {
            break;
        }
    }
    units
}

/// The VC-3 access units a file carries, whether it is a bare length-prefixed
/// stream or a real container whose media data holds the same units.
fn dnx_access_units_in(path: &Path) -> R<Vec<Vec<u8>>> {
    if container_extension_of(path).is_none() {
        return read_dnx_stream(path, 0);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(dnx_magic_scan_units(&bytes))
}

/// What each access unit inside a finished container holds.
fn dnx_container_frame_infos(path: &Path) -> R<Vec<dnx::DnxFrameInfo>> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut infos = Vec::new();
    for unit in &dnx_magic_scan_units(&bytes) {
        if let Ok(frame) = probe_dnx_frame(unit) {
            let mut info = frame;
            info.profile = dnx::dnx_profile_for(&info);
            infos.push(info);
        }
    }
    Ok(infos)
}

/// The first occurrence of `needle` at or after `from`.
fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (from..=(haystack.len() - needle.len())).find(|&start| &haystack[start..start + needle.len()] == needle)
}

/// Read a VC-3 stream back out into raw planes.
fn dnx_decode_operation(map: &Map<String, Value>) -> R<Value> {
    let source = map
        .get("source")
        .and_then(Value::as_str)
        .ok_or("dnx_codec decode needs a source VC-3 stream".to_string())?;
    let units = dnx_access_units_in(Path::new(source))?;
    let mut frames = Vec::with_capacity(units.len());
    for unit in &units {
        frames.push(decode_dnx_frame(unit)?);
    }
    let width = frames[0].width as usize;
    let height = frames[0].height as usize;
    // The reference is read before any decoded output is written, because the
    // output may be asked for at the reference's own path and would otherwise
    // clobber the media the comparison is measured against.
    let reference = map.get("reference").and_then(Value::as_str);
    let reference_bytes = match reference {
        Some(path) => {
            Some(std::fs::read(path).map_err(|e| format!("cannot read {path:?}: {e}"))?)
        }
        None => None,
    };
    let mut report = json!({
        "operation": "dnx_codec",
        "action": "decode",
        "source": source,
        "frames": frames.len(),
        "width": width,
        "height": height,
        "bit_depth": frames[0].bit_depth,
        "chroma": frames[0].chroma.label(),
        "alpha": frames[0].alpha,
    });
    if let Some(path) = map.get("output").and_then(Value::as_str) {
        let bytes = dnx_write_decoded_planes(Path::new(path), &frames)?;
        report["output"] = json!(path);
        report["bytes"] = json!(bytes);
    }
    if let (Some(reference), Some(bytes)) = (reference, reference_bytes) {
        // The reference is the raw 8-bit 4:2:0 media the encoder was given, so
        // every sample is lifted onto the frame's own depth and the chroma is
        // stretched to the frame's own sampling before either is compared.
        let depth_shift = u32::from(frames[0].bit_depth.saturating_sub(8));
        let luma_bytes = width * height;
        let reference_cw = width / 2;
        let reference_ch = height / 2;
        let per_frame = luma_bytes + 2 * reference_cw * reference_ch;
        let cw = width / frames[0].chroma.horizontal_divisor();
        let mut luma_worst = f64::INFINITY;
        let mut luma_sum = 0.0f64;
        let mut chroma_worst = f64::INFINITY;
        let mut measured = 0usize;
        for (index, frame) in frames.iter().enumerate() {
            let base = index * per_frame;
            if base + luma_bytes > bytes.len() {
                break;
            }
            let luma: Vec<u16> = bytes[base..base + luma_bytes]
                .iter()
                .map(|sample| u16::from(*sample) << depth_shift)
                .collect();
            let chroma: Vec<u16> = (0..cw * height)
                .map(|target| {
                    let row = target / cw;
                    let col = target % cw;
                    let sy = (row * reference_ch / height).min(reference_ch - 1);
                    let sx = (col * reference_cw / cw).min(reference_cw - 1);
                    let offset = base + luma_bytes + sy * reference_cw + sx;
                    u16::from(bytes.get(offset).copied().unwrap_or(0)) << depth_shift
                })
                .collect();
            luma_sum += frame.psnr(&luma, DnxPlaneComponent::Luma);
            luma_worst = luma_worst.min(frame.psnr(&luma, DnxPlaneComponent::Luma));
            chroma_worst = chroma_worst.min(frame.psnr(&chroma, DnxPlaneComponent::Cb));
            measured += 1;
        }
        if measured == 0 {
            return Err(format!(
                "{reference:?} holds no frame of {width}x{height} 4:2:0 media"
            ));
        }
        report["reference"] = json!(reference);
        report["reference_frames"] = json!(measured);
        report["psnr_luma_mean_db"] = json!(round3(luma_sum / measured as f64));
        report["psnr_luma_worst_db"] = json!(round3(luma_worst));
        report["psnr_cb_worst_db"] = json!(round3(chroma_worst));
    }
    Ok(report)
}

/// Round a measurement to a millibel so a report never carries binary noise.
fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// Report what a VC-3 stream holds without decoding its payload.
fn dnx_probe_operation(map: &Map<String, Value>) -> R<Value> {
    let source = map
        .get("source")
        .and_then(Value::as_str)
        .ok_or("dnx_codec probe needs a source VC-3 stream".to_string())?;
    let units = dnx_access_units_in(Path::new(source))?;
    let mut infos = Vec::with_capacity(units.len());
    for unit in &units {
        let mut info = probe_dnx_frame(unit)?;
        info.profile = dnx::dnx_profile_for(&info);
        infos.push(info);
    }
    Ok(json!({
        "operation": "dnx_codec",
        "action": "probe",
        "source": source,
        "frames": infos.len(),
        "report": dnx::dnx_encode_report(&infos, 0),
    }))
}
