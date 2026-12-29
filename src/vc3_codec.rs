//! The `vc3_codec` operation: pure-Rust SMPTE ST 2019-1 (VC-3) encode, decode, and probe.
//!
//! Reads real picture frames from disk, codes them with the in-house SMPTE VC-3
//! encoder, writes them to a bare SMPTE VC-3 elementary stream or a real
//! container (MOV, MKV, MP4), demuxes and decodes both product-authored and
//! external SMPTE VC-3 files, and reports measured results.

use std::path::Path;

use disc_library::media_pipeline::vc3_mezzanine::{
    self as vc3, decode_vc3_frame, probe_vc3_frame, read_vc3_stream, vc3_access_unit_length,
    write_vc3_access_units, DecodedVc3Frame, Vc3Chroma, Vc3Encoder, Vc3Family, Vc3FrameInfo,
    Vc3Picture, Vc3PlaneComponent, Vc3ProfileSpec, Vc3Settings,
};
use serde_json::{json, Map, Value};

type R<T> = Result<T, String>;

/// Every field the `vc3_codec` operation accepts.
pub const VC3_OPERATION_FIELDS: &[&str] = &[
    "action",
    "source",
    "alpha_source",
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

fn vc3_settings_from_request(map: &Map<String, Value>) -> R<Vc3Settings> {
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
            object.insert("frame_rate".to_owned(), json!([numerator, denominator]));
        }
        (Some(item), None) => {
            object.insert("frame_rate".to_owned(), item.clone());
        }
        (None, Some(item)) => {
            object.insert("frame_rate_denominator".to_owned(), item.clone());
        }
        (Some(n), Some(d)) => {
            object.insert("frame_rate".to_owned(), n.clone());
            object.insert("frame_rate_denominator".to_owned(), d.clone());
        }
        (None, None) => {}
    }
    Vc3Settings::from_json(&Value::Object(object))
}

fn lift_u8_plane(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, depth: u8) -> Vec<u16> {
    let shift = u32::from(depth.saturating_sub(8));
    let mut out = vec![0u16; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    for row in 0..dh {
        let sy = ((row * sh) / dh).min(sh - 1);
        let base = sy * sw;
        for col in 0..dw {
            let sx = ((col * sw) / dw).min(sw - 1);
            let s = u16::from(src[base + sx]);
            out[row * dw + col] = if shift >= 8 { (s << 8) | s } else { s << shift };
        }
    }
    out
}

/// Read real raw planar frames from `source` (plus optional `alpha_source`).
///
/// Refuses missing source with an explicit error (R5) and refuses `alpha=true`
/// when neither `alpha_source` nor a 4-plane source is supplied.
fn vc3_request_pictures(
    source: Option<&str>,
    alpha_source: Option<&str>,
    settings: &Vc3Settings,
    frames: usize,
) -> R<Vec<Vc3Picture>> {
    let path = source
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "vc3_codec encode requires a source file".to_string())?;
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path:?}: {e}"))?;

    let w = settings.width as usize;
    let h = settings.height as usize;
    let y_bytes = w * h;
    let cw420 = w / 2;
    let ch420 = h / 2;
    let c420 = cw420 * ch420;
    let cw422 = w / 2;
    let c422 = cw422 * h;
    let c444 = w * h;

    let per_420 = y_bytes + 2 * c420;
    let per_422 = y_bytes + 2 * c422;
    let per_444 = 3 * y_bytes;
    let per_420a = per_420 + y_bytes;
    let per_422a = per_422 + y_bytes;
    let per_444a = 4 * y_bytes;

    let alpha_file_bytes = match alpha_source.map(str::trim).filter(|s| !s.is_empty()) {
        Some(ap) => Some(std::fs::read(ap).map_err(|e| format!("cannot read alpha_source {ap:?}: {e}"))?),
        None => None,
    };

    // Detect source planar layout from byte count and requested chroma/alpha.
    #[derive(Clone, Copy)]
    enum SrcLayout {
        Yuv420,
        Yuv422,
        Yuv444,
        Yuva420,
        Yuva422,
        Yuva444,
    }

    let layout = if settings.alpha && alpha_file_bytes.is_none() {
        if bytes.len() >= frames * per_444a && (settings.chroma.is_wire_444() || bytes.len() % per_444a == 0) {
            SrcLayout::Yuva444
        } else if bytes.len() >= frames * per_422a && (settings.chroma == Vc3Chroma::Yuv422 || bytes.len() % per_422a == 0) {
            SrcLayout::Yuva422
        } else if bytes.len() >= frames * per_420a && bytes.len() % per_420a == 0 {
            SrcLayout::Yuva420
        } else if bytes.len() >= per_444a && frames == 1 && settings.chroma.is_wire_444() {
            SrcLayout::Yuva444
        } else if bytes.len() >= per_420a && frames == 1 {
            SrcLayout::Yuva420
        } else {
            return Err(format!(
                "vc3_codec: alpha=true requires an alpha_source file or a 4-plane source (got {} bytes for {w}x{h} x {frames} frames)",
                bytes.len()
            ));
        }
    } else if settings.chroma.is_wire_444() && bytes.len() >= frames * per_444 && bytes.len() % per_444 == 0 && bytes.len() != frames * per_420 {
        SrcLayout::Yuv444
    } else if settings.chroma == Vc3Chroma::Yuv422 && bytes.len() >= frames * per_422 && bytes.len() % per_422 == 0 && bytes.len() != frames * per_420 {
        SrcLayout::Yuv422
    } else {
        SrcLayout::Yuv420
    };

    let (per_frame, sw_c, sh_c, c_bytes, has_embedded_alpha) = match layout {
        SrcLayout::Yuv420 => (per_420, cw420, ch420, c420, false),
        SrcLayout::Yuv422 => (per_422, cw422, h, c422, false),
        SrcLayout::Yuv444 => (per_444, w, h, c444, false),
        SrcLayout::Yuva420 => (per_420a, cw420, ch420, c420, true),
        SrcLayout::Yuva422 => (per_422a, cw422, h, c422, true),
        SrcLayout::Yuva444 => (per_444a, w, h, c444, true),
    };

    let available = bytes.len() / per_frame.max(1);
    let count = available.min(frames);
    if count == 0 {
        return Err(format!(
            "{path:?} holds {} bytes, short of one {w}x{h} frame of {per_frame} bytes",
            bytes.len(),
        ));
    }

    let dst_cw = w / settings.chroma.horizontal_divisor();
    let dst_ch = h / settings.chroma.vertical_divisor();
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let base = idx * per_frame;
        let y_slice = &bytes[base..base + y_bytes];
        let u_slice = &bytes[base + y_bytes..base + y_bytes + c_bytes];
        let v_slice = &bytes[base + y_bytes + c_bytes..base + y_bytes + 2 * c_bytes];

        let luma = lift_u8_plane(y_slice, w, h, w, h, settings.bit_depth);
        let cb = lift_u8_plane(u_slice, sw_c, sh_c, dst_cw, dst_ch, settings.bit_depth);
        let cr = lift_u8_plane(v_slice, sw_c, sh_c, dst_cw, dst_ch, settings.bit_depth);

        let alpha = if settings.alpha {
            let a_slice: &[u8] = if let Some(ref abuf) = alpha_file_bytes {
                let a_off = idx * y_bytes;
                if a_off + y_bytes <= abuf.len() {
                    &abuf[a_off..a_off + y_bytes]
                } else if abuf.len() >= y_bytes {
                    &abuf[0..y_bytes]
                } else {
                    return Err(format!(
                        "alpha_source holds {} bytes, short of one {w}x{h} alpha plane ({y_bytes} bytes)",
                        abuf.len()
                    ));
                }
            } else if has_embedded_alpha {
                &bytes[base + y_bytes + 2 * c_bytes..base + per_frame]
            } else {
                return Err("vc3_codec: alpha=true requires an alpha plane".into());
            };
            Some(lift_u8_plane(a_slice, w, h, w, h, settings.bit_depth))
        } else {
            None
        };

        out.push(Vc3Picture::new(
            settings.width,
            settings.height,
            settings.bit_depth,
            luma,
            cb,
            cr,
            alpha,
        ));
    }
    Ok(out)
}

/// Write decoded planes (Y, Cb, Cr, and Alpha when present) as planar 8-bit bytes.
fn vc3_write_decoded_planes(path: &Path, frames: &[DecodedVc3Frame]) -> R<usize> {
    let mut out = Vec::new();
    for frame in frames {
        let shift = u32::from(frame.bit_depth.saturating_sub(8));
        let downscale = |plane: &[u16], dst: &mut Vec<u8>| {
            dst.reserve(plane.len());
            if shift == 0 {
                for &s in plane {
                    dst.push(s.min(255) as u8);
                }
            } else {
                let round = 1u32 << (shift - 1);
                for &s in plane {
                    dst.push(((u32::from(s) + round) >> shift).min(255) as u8);
                }
            }
        };
        downscale(&frame.luma, &mut out);
        downscale(&frame.cb, &mut out);
        downscale(&frame.cr, &mut out);
        if frame.alpha {
            let alpha = frame
                .alpha_plane
                .as_deref()
                .ok_or("decoded VC-3 frame flagged alpha=true but has no alpha plane")?;
            downscale(alpha, &mut out);
        }
    }
    std::fs::write(path, &out).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(out.len())
}

/// Map a file extension to its container key.
fn container_extension_of(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?;
    match extension.to_ascii_lowercase().as_str() {
        "mp4" => Some("mp4"),
        "mkv" => Some("mkv"),
        "mov" => Some("mov"),
        "vc3" | "dnxhd" | "dnxhr" => Some("vc3"),
        "ts" | "m2ts" | "mts" => Some("ts"),
        "flv" => Some("flv"),
        "fmp4" => Some("fmp4"),
        "webm" => Some("webm"),
        _ => None,
    }
}

/// Execute one `vc3_codec` operation.
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or_else(|| "vc3_codec: expected a JSON object".to_string())?;
    for key in map.keys() {
        if !VC3_OPERATION_FIELDS.contains(&key.as_str()) {
            return Err(format!("vc3_codec: unknown field {key:?}"));
        }
    }
    let action = map.get("action").and_then(Value::as_str).unwrap_or("profiles");
    match action {
        "profiles" => Ok(json!({
            "operation": "vc3_codec",
            "action": "profiles",
            "profiles": vc3::published_vc3_profiles()
                .iter()
                .map(Vc3ProfileSpec::to_json)
                .collect::<Vec<_>>(),
        })),
        "settings" => {
            let settings = vc3_settings_from_request(map)?;
            Ok(json!({
                "operation": "vc3_codec",
                "action": "settings",
                "settings": settings.to_json(),
            }))
        }
        "encode" => vc3_encode_operation(map),
        "decode" => vc3_decode_operation(map),
        "probe" => vc3_probe_operation(map),
        other => Err(format!("vc3_codec: unknown action {other:?}")),
    }
}

fn vc3_encode_operation(map: &Map<String, Value>) -> R<Value> {
    let settings = vc3_settings_from_request(map)?;
    let frames = match map.get("frames") {
        None | Some(Value::Null) => 1usize,
        Some(val) => {
            let raw = val
                .as_u64()
                .ok_or_else(|| format!("vc3_codec: invalid frames {val}"))?;
            let count = usize::try_from(raw)
                .map_err(|_| format!("vc3_codec: frames {raw} is out of range"))?;
            if count == 0 {
                return Err("vc3_codec: frames must be at least 1".into());
            }
            count
        }
    };
    let source = map.get("source").and_then(Value::as_str);
    let alpha_source = map.get("alpha_source").and_then(Value::as_str);
    let output = map
        .get("output")
        .and_then(Value::as_str)
        .ok_or("vc3_codec encode needs an output path".to_string())?;

    // Validate container before encoding so unsupported containers refuse cleanly.
    let path = Path::new(output);
    let container = map
        .get("container")
        .and_then(Value::as_str)
        .or_else(|| container_extension_of(path));
    if let Some(name) = container {
        if crate::container_recording::RecordingContainer::parse(name).is_none() {
            return Err(format!("vc3_codec: unsupported container {name:?}"));
        }
    }

    let pictures = vc3_request_pictures(source, alpha_source, &settings, frames)?;

    let started = std::time::Instant::now();
    let written;
    let infos: Vec<Vc3FrameInfo>;
    let active_slice_bands;
    match container {
        None | Some("vc3") => {
            let mut encoder = Vc3Encoder::new(&settings)?;
            let mut units = Vec::with_capacity(pictures.len());
            let mut coded_infos = Vec::with_capacity(pictures.len());
            for pic in &pictures {
                let encoded = encoder.encode_frame(pic)?;
                coded_infos.push(encoded.info);
                units.push(encoded.bytes);
            }
            written = write_vc3_access_units(path, &units)?;
            active_slice_bands = encoder.last_slice_bands();
            infos = coded_infos;
        }
        Some(name) => {
            let (bytes_written, coded_infos) = vc3_write_container(path, name, &settings, &pictures)?;
            written = bytes_written;
            active_slice_bands = settings.coding_unit_slice_bands().len();
            infos = coded_infos;
        }
    }
    let elapsed = started.elapsed().as_micros() as u64;
    Ok(json!({
        "operation": "vc3_codec",
        "action": "encode",
        "output": output,
        "bytes": written,
        "elapsed_us": elapsed,
        "slice_count": settings.slice_count,
        "slice_bands": active_slice_bands,
        "report": vc3::vc3_encode_report(&infos, elapsed),
    }))
}

fn vc3_write_container(
    path: &Path,
    container: &str,
    settings: &Vc3Settings,
    pictures: &[Vc3Picture],
) -> R<(usize, Vec<Vc3FrameInfo>)> {
    let kind = crate::container_recording::RecordingContainer::parse(container)
        .ok_or_else(|| format!("vc3_codec: unsupported container {container:?}"))?;
    let mut options = crate::container_recording::ContainerEncodeOptions::basic_default(
        kind,
        settings.width as usize,
        settings.height as usize,
        settings.frame_rate,
        settings.bitrate_mbps.saturating_mul(1000).max(64),
        None,
    );
    options.video_codec = match settings.effective_family() {
        Vc3Family::Hd => crate::container_recording::RecordingVideoCodec::Vc3Hd,
        Vc3Family::Hr => crate::container_recording::RecordingVideoCodec::Vc3Hr,
    };
    options.vc3 = Some(settings.clone());
    let mut sink = crate::container_recording::ContainerMediaSink::create(path, options)?;
    for pic in pictures {
        sink.push_vc3_picture(pic)?;
    }
    sink.finish()?;
    let size = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len() as usize;
    let units = vc3_access_units_in(path)?;
    let mut infos = Vec::with_capacity(units.len());
    for (idx, unit) in units.iter().enumerate() {
        let mut info = probe_vc3_frame(unit)?;
        info.frame_number = idx as u32;
        infos.push(info);
    }
    Ok((size, infos))
}

// ---------------------------------------------------------------------------
// Unbounded Container Demuxer (MOV / MP4 / MKV) & Elementary Stream Scanner
// ---------------------------------------------------------------------------

/// Extract every VC-3 access unit from a bare stream or container without any frame cap.
fn vc3_access_units_in(path: &Path) -> R<Vec<Vec<u8>>> {
    match container_extension_of(path) {
        None | Some("vc3") => read_vc3_stream(path, 0),
        Some("mov" | "mp4" | "fmp4") => {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let units = extract_isobmff_vc3_samples(&bytes)?;
            if !units.is_empty() {
                return Ok(units);
            }
            let scanned = scan_smpte_vc3_units(&bytes);
            if scanned.is_empty() {
                return Err(format!("{} contains no SMPTE VC-3 video frames", path.display()));
            }
            Ok(scanned)
        }
        Some("mkv" | "webm") => {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let units = extract_mkv_vc3_samples(&bytes);
            if !units.is_empty() {
                return Ok(units);
            }
            let scanned = scan_smpte_vc3_units(&bytes);
            if scanned.is_empty() {
                return Err(format!("{} contains no SMPTE VC-3 video frames", path.display()));
            }
            Ok(scanned)
        }
        Some(_) => {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let scanned = scan_smpte_vc3_units(&bytes);
            if scanned.is_empty() {
                return Err(format!("{} contains no SMPTE VC-3 video frames", path.display()));
            }
            Ok(scanned)
        }
    }
}

/// Parse QuickTime / ISO BMFF `moov/trak/mdia/minf/stbl` sample tables to extract
/// every VC-3 video frame cleanly (no artificial frame cap).
fn extract_isobmff_vc3_samples(bytes: &[u8]) -> R<Vec<Vec<u8>>> {
    let Some(moov) = find_box(bytes, *b"moov") else {
        return Ok(Vec::new());
    };
    let mut best_samples = Vec::new();
    for trak in iter_boxes(moov) {
        if trak.kind != *b"trak" {
            continue;
        }
        let Some(mdia) = find_box(trak.payload, *b"mdia") else {
            continue;
        };
        let Some(minf) = find_box(mdia, *b"minf") else {
            continue;
        };
        let Some(stbl) = find_box(minf, *b"stbl") else {
            continue;
        };
        // Identify video tracks carrying VC-3 sample entries (or validate first sample).
        let is_vc3_stsd = find_box(stbl, *b"stsd").is_some_and(|stsd| {
            stsd.windows(4)
                .any(|w| w == b"AVdn" || w == b"AVdh")
        });

        let sizes = match find_box(stbl, *b"stsz") {
            Some(stsz) => parse_stsz(stsz),
            None => Vec::new(),
        };
        if sizes.is_empty() {
            continue;
        }
        let chunk_offsets: Vec<u64> = if let Some(co64) = find_box(stbl, *b"co64") {
            parse_co64(co64)
        } else if let Some(stco) = find_box(stbl, *b"stco") {
            parse_stco(stco)
        } else {
            Vec::new()
        };
        if chunk_offsets.is_empty() {
            continue;
        }
        let stsc = match find_box(stbl, *b"stsc") {
            Some(b) => parse_stsc(b),
            None => vec![(1u32, 1u32)],
        };

        let mut samples = Vec::with_capacity(sizes.len());
        let mut sample_idx = 0usize;
        let num_chunks = chunk_offsets.len();
        for (chunk_zero_idx, &chunk_off) in chunk_offsets.iter().enumerate() {
            let chunk_one_idx = (chunk_zero_idx + 1) as u32;
            let spc = samples_per_chunk(&stsc, chunk_one_idx) as usize;
            let mut pos = chunk_off as usize;
            for _ in 0..spc {
                if sample_idx >= sizes.len() {
                    break;
                }
                let sz = sizes[sample_idx] as usize;
                sample_idx += 1;
                if pos.saturating_add(sz) > bytes.len() {
                    return Err(format!(
                        "MOV/MP4 sample {sample_idx} at offset {pos} length {sz} exceeds file size {}",
                        bytes.len()
                    ));
                }
                samples.push(bytes[pos..pos + sz].to_vec());
                pos += sz;
            }
            if sample_idx >= sizes.len() {
                break;
            }
        }
        let _ = num_chunks;
        if !samples.is_empty() && (is_vc3_stsd || probe_vc3_frame(&samples[0]).is_ok()) {
            best_samples = samples;
            break;
        }
    }
    Ok(best_samples)
}

struct IsoBox<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
}

fn iter_boxes(data: &[u8]) -> Vec<IsoBox<'_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as u64;
        let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr, total) = if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let size64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            (16usize, size64 as usize)
        } else if size32 == 0 {
            (8usize, data.len() - pos)
        } else {
            (8usize, size32 as usize)
        };
        if total < hdr || pos.saturating_add(total) > data.len() {
            break;
        }
        out.push(IsoBox {
            kind,
            payload: &data[pos + hdr..pos + total],
        });
        pos += total;
    }
    out
}

fn find_box(data: &[u8], target: [u8; 4]) -> Option<&[u8]> {
    iter_boxes(data)
        .into_iter()
        .find(|b| b.kind == target)
        .map(|b| b.payload)
}

fn parse_stsz(payload: &[u8]) -> Vec<u32> {
    if payload.len() < 12 {
        return Vec::new();
    }
    let uniform = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let count = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]) as usize;
    if uniform != 0 {
        return vec![uniform; count];
    }
    let mut out = Vec::with_capacity(count);
    let mut pos = 12usize;
    for _ in 0..count {
        if pos + 4 > payload.len() {
            break;
        }
        out.push(u32::from_be_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]));
        pos += 4;
    }
    out
}

fn parse_stco(payload: &[u8]) -> Vec<u64> {
    if payload.len() < 8 {
        return Vec::new();
    }
    let count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let mut out = Vec::with_capacity(count);
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 4 > payload.len() {
            break;
        }
        out.push(u64::from(u32::from_be_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ])));
        pos += 4;
    }
    out
}

fn parse_co64(payload: &[u8]) -> Vec<u64> {
    if payload.len() < 8 {
        return Vec::new();
    }
    let count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let mut out = Vec::with_capacity(count);
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 8 > payload.len() {
            break;
        }
        out.push(u64::from_be_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
            payload[pos + 4],
            payload[pos + 5],
            payload[pos + 6],
            payload[pos + 7],
        ]));
        pos += 8;
    }
    out
}

fn parse_stsc(payload: &[u8]) -> Vec<(u32, u32)> {
    if payload.len() < 8 {
        return Vec::new();
    }
    let count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let mut out = Vec::with_capacity(count);
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 12 > payload.len() {
            break;
        }
        let first_chunk = u32::from_be_bytes([payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]]);
        let spc = u32::from_be_bytes([payload[pos + 4], payload[pos + 5], payload[pos + 6], payload[pos + 7]]);
        out.push((first_chunk, spc));
        pos += 12;
    }
    out
}

fn samples_per_chunk(stsc: &[(u32, u32)], chunk_one_idx: u32) -> u32 {
    let mut current = 1u32;
    for &(first_chunk, spc) in stsc {
        if first_chunk <= chunk_one_idx {
            current = spc.max(1);
        } else {
            break;
        }
    }
    current
}

/// Extract VC-3 video packets from EBML/Matroska `SimpleBlock` / `Block` elements (no frame cap).
fn extract_mkv_vc3_samples(bytes: &[u8]) -> Vec<Vec<u8>> {
    fn read_vint_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
        let first = *data.get(pos)?;
        if first == 0 {
            return None;
        }
        let len = first.leading_zeros() as usize + 1;
        if len > 4 || pos + len > data.len() {
            return None;
        }
        let mut id = 0u32;
        for i in 0..len {
            id = (id << 8) | u32::from(data[pos + i]);
        }
        Some((id, len))
    }

    fn read_vint_size(data: &[u8], pos: usize) -> Option<(u64, usize)> {
        let first = *data.get(pos)?;
        if first == 0 {
            return None;
        }
        let len = first.leading_zeros() as usize + 1;
        if len > 8 || pos + len > data.len() {
            return None;
        }
        let mask = if len >= 8 { 0 } else { 0xFFu8 >> len };
        let mut val = u64::from(first & mask);
        for i in 1..len {
            val = (val << 8) | u64::from(data[pos + i]);
        }
        let all_ones = (1u64 << (7 * len)) - 1;
        if val == all_ones {
            return Some((u64::MAX, len));
        }
        Some((val, len))
    }

    fn walk(data: &[u8], out: &mut Vec<Vec<u8>>) {
        let mut pos = 0usize;
        while pos < data.len() {
            let Some((id, id_len)) = read_vint_id(data, pos) else {
                break;
            };
            let Some((size, sz_len)) = read_vint_size(data, pos + id_len) else {
                break;
            };
            let body_start = pos + id_len + sz_len;
            let body_end = if size == u64::MAX {
                data.len()
            } else {
                body_start.saturating_add(size as usize).min(data.len())
            };
            let body = &data[body_start..body_end];
            match id {
                0x1853_8067 | 0x1F43_B675 | 0xA0 => {
                    // Segment, Cluster, BlockGroup: recurse
                    walk(body, out);
                }
                0xA3 | 0xA1 => {
                    // SimpleBlock or Block: [track_vint][timecode: i16][flags: u8][payload...]
                    if let Some((_, track_len)) = read_vint_size(body, 0) {
                        let pay_start = track_len + 3;
                        if pay_start < body.len() {
                            let payload = &body[pay_start..];
                            if probe_vc3_frame(payload).is_ok() {
                                out.push(payload.to_vec());
                            }
                        }
                    }
                }
                _ => {}
            }
            if body_end <= pos {
                break;
            }
            pos = body_end;
        }
    }

    let mut out = Vec::new();
    walk(bytes, &mut out);
    out
}

/// Unbounded fallback scanner for SMPTE VC-3 access units inside raw byte buffers.
fn scan_smpte_vc3_units(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut pos = 0usize;
    while pos + 0x280 <= bytes.len() {
        // Quick prefix check: bytes[pos..pos+8] matches 00 00 xx xx (01|02|03) (01|02|03) 80 a0
        if bytes[pos] == 0x00
            && bytes[pos + 1] == 0x00
            && matches!(bytes[pos + 4], 0x01 | 0x02 | 0x03)
            && matches!(bytes[pos + 5], 0x01 | 0x02 | 0x03)
            && bytes[pos + 6] == 0x80
            && (bytes[pos + 7] & 0xF8) == 0xA0
        {
            if let Ok(len) = vc3_access_unit_length(&bytes[pos..]) {
                if len >= 0x280 && pos + len <= bytes.len() {
                    units.push(bytes[pos..pos + len].to_vec());
                    pos += len;
                    continue;
                }
            }
        }
        pos += 1;
    }
    units
}

fn vc3_decode_operation(map: &Map<String, Value>) -> R<Value> {
    let source = map
        .get("source")
        .and_then(Value::as_str)
        .ok_or("vc3_codec decode needs a source VC-3 stream".to_string())?;
    let units = vc3_access_units_in(Path::new(source))?;
    if units.is_empty() {
        return Err(format!("vc3_codec decode: {source:?} contains no VC-3 frames"));
    }
    let mut frames = Vec::with_capacity(units.len());
    for (idx, unit) in units.iter().enumerate() {
        let mut frame = decode_vc3_frame(unit)?;
        frame.frame_number = idx as u32;
        frames.push(frame);
    }
    let width = frames[0].width as usize;
    let height = frames[0].height as usize;

    // Read reference before writing output so same-path output does not clobber reference.
    let reference = map.get("reference").and_then(Value::as_str);
    let reference_bytes = match reference {
        Some(path) => Some(std::fs::read(path).map_err(|e| format!("cannot read {path:?}: {e}"))?),
        None => None,
    };
    let alpha_ref = map.get("alpha_source").and_then(Value::as_str);
    let alpha_ref_bytes = match alpha_ref {
        Some(path) => Some(std::fs::read(path).map_err(|e| format!("cannot read {path:?}: {e}"))?),
        None => None,
    };

    let mut report = json!({
        "operation": "vc3_codec",
        "action": "decode",
        "source": source,
        "frames": frames.len(),
        "width": width,
        "height": height,
        "bit_depth": frames[0].bit_depth,
        "cid": frames[0].cid,
        "chroma": frames[0].chroma.label(),
        "alpha": frames[0].alpha,
        "interlaced": frames[0].interlaced,
    });
    if let Some(path) = map.get("output").and_then(Value::as_str) {
        let bytes = vc3_write_decoded_planes(Path::new(path), &frames)?;
        report["output"] = json!(path);
        report["bytes"] = json!(bytes);
    }
    if let (Some(reference), Some(bytes)) = (reference, reference_bytes) {
        let depth = frames[0].bit_depth;
        let luma_bytes = width * height;
        let ref_geom = detect_reference_planar_geometry(
            bytes.len(),
            width,
            height,
            frames.len(),
            frames[0].chroma,
            frames[0].alpha,
            alpha_ref_bytes.is_some(),
        );
        let dst_cw = width / frames[0].chroma.horizontal_divisor();
        let dst_ch = height / frames[0].chroma.vertical_divisor();

        let mut luma_worst = f64::INFINITY;
        let mut luma_sum = 0.0f64;
        let mut chroma_worst = f64::INFINITY;
        let mut chroma_measured = false;
        let mut alpha_worst = f64::INFINITY;
        let mut alpha_measured = false;
        let mut measured = 0usize;

        for (idx, frame) in frames.iter().enumerate() {
            let base = idx * ref_geom.per_frame;
            if base + luma_bytes > bytes.len() {
                break;
            }
            let luma = lift_u8_plane(&bytes[base..base + luma_bytes], width, height, width, height, depth);
            let lp = frame.psnr(&luma, Vc3PlaneComponent::Luma);
            luma_sum += lp;
            luma_worst = luma_worst.min(lp);

            let u_start = base + luma_bytes;
            let u_end = u_start + ref_geom.chroma_bytes;
            if u_end <= bytes.len() {
                let cb_ref = lift_u8_plane(
                    &bytes[u_start..u_end],
                    ref_geom.chroma_w,
                    ref_geom.chroma_h,
                    dst_cw,
                    dst_ch,
                    depth,
                );
                chroma_worst = chroma_worst.min(frame.psnr(&cb_ref, Vc3PlaneComponent::Cb));
                chroma_measured = true;
            }

            if frame.alpha {
                if let Some(ref abuf) = alpha_ref_bytes {
                    let a_off = idx * luma_bytes;
                    let a_slice = if a_off + luma_bytes <= abuf.len() {
                        &abuf[a_off..a_off + luma_bytes]
                    } else {
                        &abuf[0..luma_bytes.min(abuf.len())]
                    };
                    if a_slice.len() == luma_bytes {
                        let a_ref = lift_u8_plane(a_slice, width, height, width, height, depth);
                        alpha_worst = alpha_worst.min(frame.psnr(&a_ref, Vc3PlaneComponent::Alpha));
                        alpha_measured = true;
                    }
                } else if ref_geom.has_embedded_alpha {
                    let a_start = base + luma_bytes + 2 * ref_geom.chroma_bytes;
                    let a_end = a_start + luma_bytes;
                    if a_end <= bytes.len() {
                        let a_ref = lift_u8_plane(
                            &bytes[a_start..a_end],
                            width,
                            height,
                            width,
                            height,
                            depth,
                        );
                        alpha_worst = alpha_worst.min(frame.psnr(&a_ref, Vc3PlaneComponent::Alpha));
                        alpha_measured = true;
                    }
                }
            }
            measured += 1;
        }
        if measured == 0 {
            return Err(format!(
                "{reference:?} holds no frame of {width}x{height} media"
            ));
        }
        report["reference"] = json!(reference);
        report["reference_frames"] = json!(measured);
        report["psnr_luma_mean_db"] = json!(round3(luma_sum / measured as f64));
        report["psnr_luma_worst_db"] = json!(round3(luma_worst));
        if chroma_measured {
            report["psnr_cb_worst_db"] = json!(round3(chroma_worst));
        }
        if alpha_measured {
            report["psnr_alpha_worst_db"] = json!(round3(alpha_worst));
        }
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanarLayout {
    Yuv420,
    Yuv422,
    Yuv444,
    Yuva420,
    Yuva422,
    Yuva444,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanarFrameGeometry {
    layout: PlanarLayout,
    per_frame: usize,
    chroma_w: usize,
    chroma_h: usize,
    chroma_bytes: usize,
    has_embedded_alpha: bool,
}

impl PlanarFrameGeometry {
    fn for_layout(layout: PlanarLayout, width: usize, height: usize) -> Self {
        let y_bytes = width.saturating_mul(height);
        let cw420 = width / 2;
        let ch420 = height / 2;
        let c420 = cw420.saturating_mul(ch420);
        let cw422 = width / 2;
        let c422 = cw422.saturating_mul(height);
        match layout {
            PlanarLayout::Yuv420 => Self {
                layout,
                per_frame: y_bytes + 2 * c420,
                chroma_w: cw420,
                chroma_h: ch420,
                chroma_bytes: c420,
                has_embedded_alpha: false,
            },
            PlanarLayout::Yuv422 => Self {
                layout,
                per_frame: y_bytes + 2 * c422,
                chroma_w: cw422,
                chroma_h: height,
                chroma_bytes: c422,
                has_embedded_alpha: false,
            },
            PlanarLayout::Yuv444 => Self {
                layout,
                per_frame: 3 * y_bytes,
                chroma_w: width,
                chroma_h: height,
                chroma_bytes: y_bytes,
                has_embedded_alpha: false,
            },
            PlanarLayout::Yuva420 => Self {
                layout,
                per_frame: y_bytes + 2 * c420 + y_bytes,
                chroma_w: cw420,
                chroma_h: ch420,
                chroma_bytes: c420,
                has_embedded_alpha: true,
            },
            PlanarLayout::Yuva422 => Self {
                layout,
                per_frame: y_bytes + 2 * c422 + y_bytes,
                chroma_w: cw422,
                chroma_h: height,
                chroma_bytes: c422,
                has_embedded_alpha: true,
            },
            PlanarLayout::Yuva444 => Self {
                layout,
                per_frame: 4 * y_bytes,
                chroma_w: width,
                chroma_h: height,
                chroma_bytes: y_bytes,
                has_embedded_alpha: true,
            },
        }
    }
}

fn detect_reference_planar_geometry(
    bytes_len: usize,
    width: usize,
    height: usize,
    frames: usize,
    chroma: Vc3Chroma,
    alpha: bool,
    has_separate_alpha: bool,
) -> PlanarFrameGeometry {
    let g420 = PlanarFrameGeometry::for_layout(PlanarLayout::Yuv420, width, height);
    let g422 = PlanarFrameGeometry::for_layout(PlanarLayout::Yuv422, width, height);
    let g444 = PlanarFrameGeometry::for_layout(PlanarLayout::Yuv444, width, height);
    let g420a = PlanarFrameGeometry::for_layout(PlanarLayout::Yuva420, width, height);
    let g422a = PlanarFrameGeometry::for_layout(PlanarLayout::Yuva422, width, height);
    let g444a = PlanarFrameGeometry::for_layout(PlanarLayout::Yuva444, width, height);

    let native_3 = match chroma {
        Vc3Chroma::Yuv420 => g420,
        Vc3Chroma::Yuv422 => g422,
        Vc3Chroma::Yuv444 | Vc3Chroma::Rgb => g444,
    };
    let native_4 = match chroma {
        Vc3Chroma::Yuv420 => g420a,
        Vc3Chroma::Yuv422 => g422a,
        Vc3Chroma::Yuv444 | Vc3Chroma::Rgb => g444a,
    };

    let mut candidates = Vec::with_capacity(8);
    let mut push_unique = |geom: PlanarFrameGeometry| {
        if !candidates
            .iter()
            .any(|existing: &PlanarFrameGeometry| existing.layout == geom.layout)
        {
            candidates.push(geom);
        }
    };

    if alpha && !has_separate_alpha {
        push_unique(native_4);
        push_unique(g444a);
        push_unique(g422a);
        push_unique(g420a);
        push_unique(native_3);
        push_unique(g420);
        push_unique(g422);
        push_unique(g444);
    } else {
        push_unique(native_3);
        push_unique(g420);
        push_unique(g422);
        push_unique(g444);
    }

    if let Some(&geom) = candidates
        .iter()
        .find(|g| g.per_frame > 0 && bytes_len == frames.saturating_mul(g.per_frame))
    {
        return geom;
    }

    if let Some(&geom) = candidates.iter().find(|g| {
        g.per_frame > 0
            && bytes_len >= frames.saturating_mul(g.per_frame)
            && bytes_len % g.per_frame == 0
    }) {
        return geom;
    }

    if let Some(&geom) = candidates
        .iter()
        .find(|g| g.per_frame > 0 && bytes_len >= g.per_frame && bytes_len % g.per_frame == 0)
    {
        return geom;
    }

    if alpha && !has_separate_alpha && bytes_len >= native_4.per_frame {
        native_4
    } else if bytes_len >= native_3.per_frame {
        native_3
    } else {
        g420
    }
}

fn round3(value: f64) -> f64 {
    if !value.is_finite() {
        return 999.0;
    }
    (value * 1000.0).round() / 1000.0
}

fn vc3_probe_operation(map: &Map<String, Value>) -> R<Value> {
    let source = map
        .get("source")
        .and_then(Value::as_str)
        .ok_or("vc3_codec probe needs a source VC-3 stream".to_string())?;
    let units = vc3_access_units_in(Path::new(source))?;
    let mut infos = Vec::with_capacity(units.len());
    for (idx, unit) in units.iter().enumerate() {
        let mut info = probe_vc3_frame(unit)?;
        info.frame_number = idx as u32;
        infos.push(info);
    }
    Ok(json!({
        "operation": "vc3_codec",
        "action": "probe",
        "source": source,
        "frames": infos.len(),
        "report": vc3::vc3_encode_report(&infos, 0),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_planar_geometry_is_format_aware_across_chroma_and_alpha() {
        let w = 320usize;
        let h = 240usize;
        let y = w * h;
        let f420 = y + 2 * (w / 2) * (h / 2);
        let f422 = y + 2 * (w / 2) * h;
        let f444 = 3 * y;
        let f420a = f420 + y;
        let f422a = f422 + y;
        let f444a = 4 * y;

        // 2-frame 4:2:2 reference for a 4:2:2 decoded stream.
        let g = detect_reference_planar_geometry(2 * f422, w, h, 2, Vc3Chroma::Yuv422, false, false);
        assert_eq!(g.layout, PlanarLayout::Yuv422);
        assert_eq!(g.per_frame, f422);
        assert_eq!((g.chroma_w, g.chroma_h, g.chroma_bytes), (w / 2, h, (w / 2) * h));
        assert!(!g.has_embedded_alpha);

        // 2-frame 4:2:0 reference for a 4:2:2 decoded stream (cross-chroma source).
        let g = detect_reference_planar_geometry(2 * f420, w, h, 2, Vc3Chroma::Yuv422, false, false);
        assert_eq!(g.layout, PlanarLayout::Yuv420);
        assert_eq!(g.per_frame, f420);
        assert_eq!((g.chroma_w, g.chroma_h), (w / 2, h / 2));

        // 2-frame 4:4:4 and RGB references without alpha.
        for chroma in [Vc3Chroma::Yuv444, Vc3Chroma::Rgb] {
            let g = detect_reference_planar_geometry(2 * f444, w, h, 2, chroma, false, false);
            assert_eq!(g.layout, PlanarLayout::Yuv444);
            assert_eq!(g.per_frame, f444);
            assert_eq!((g.chroma_w, g.chroma_h, g.chroma_bytes), (w, h, y));
            assert!(!g.has_embedded_alpha);

            // 4:2:0 reference for 4:4:4/RGB decoded stream still resolves to 4:2:0.
            let g = detect_reference_planar_geometry(2 * f420, w, h, 2, chroma, false, false);
            assert_eq!(g.layout, PlanarLayout::Yuv420);
            assert_eq!(g.per_frame, f420);
        }

        // Embedded alpha 4-plane references (4:2:2+a, 4:4:4+a, 4:2:0+a).
        let g = detect_reference_planar_geometry(2 * f422a, w, h, 2, Vc3Chroma::Yuv422, true, false);
        assert_eq!(g.layout, PlanarLayout::Yuva422);
        assert_eq!(g.per_frame, f422a);
        assert!(g.has_embedded_alpha);

        let g = detect_reference_planar_geometry(2 * f444a, w, h, 2, Vc3Chroma::Yuv444, true, false);
        assert_eq!(g.layout, PlanarLayout::Yuva444);
        assert_eq!(g.per_frame, f444a);
        assert!(g.has_embedded_alpha);

        let g = detect_reference_planar_geometry(2 * f420a, w, h, 2, Vc3Chroma::Yuv420, true, false);
        assert_eq!(g.layout, PlanarLayout::Yuva420);
        assert_eq!(g.per_frame, f420a);
        assert!(g.has_embedded_alpha);

        // Separate alpha_source keeps reference as 3-plane native chroma.
        let g = detect_reference_planar_geometry(2 * f422, w, h, 2, Vc3Chroma::Yuv422, true, true);
        assert_eq!(g.layout, PlanarLayout::Yuv422);
        assert_eq!(g.per_frame, f422);
        assert!(!g.has_embedded_alpha);

        let g = detect_reference_planar_geometry(2 * f444, w, h, 2, Vc3Chroma::Yuv444, true, true);
        assert_eq!(g.layout, PlanarLayout::Yuv444);
        assert_eq!(g.per_frame, f444);
        assert!(!g.has_embedded_alpha);
    }
}
