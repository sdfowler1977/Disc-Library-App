//! The `vc3_codec` operation: pure-Rust SMPTE ST 2019-1 (VC-3) encode, decode, and probe.
//!
//! Reads real picture frames from disk, codes them with the in-house SMPTE VC-3
//! encoder, writes them to a bare SMPTE VC-3 elementary stream or a real
//! container (MOV, MKV, MP4), demuxes and decodes both product-authored and
//! external SMPTE VC-3 files, and reports measured results.

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer, RecordingVideoCodec,
};
use disc_library::media_pipeline::vc3_mezzanine::{
    self as vc3, probe_vc3_frame, DecodedVc3Frame, Vc3Chroma, Vc3Encoder, Vc3Family, Vc3FrameInfo,
    Vc3Picture, Vc3PlaneComponent, Vc3ProfileSpec, Vc3Settings,
};
use disc_library::media_pipeline::{mkv, mp4};
use disc_library::memory_budget::BudgetLease;
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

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
    "raw_layout",
    "family",
    "profile",
    "width",
    "height",
    "bitrate_mbps",
    "bit_depth",
    "chroma",
    "alpha",
    "alpha_bit_depth",
    "lossless_alpha",
    "interlaced",
    "frame_rate",
    "frame_rate_denominator",
    "quantisation_scale",
    "intra_quantisation_bias",
    "slice_count",
    "workers",
    "rate_control",
    "max_slice_bytes",
    "color_primaries",
    "color_transfer",
    "color_matrix",
    "full_range",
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
        "alpha_bit_depth",
        "lossless_alpha",
        "interlaced",
        "quantisation_scale",
        "intra_quantisation_bias",
        "slice_count",
        "workers",
        "rate_control",
        "max_slice_bytes",
        "color_primaries",
        "color_transfer",
        "color_matrix",
        "full_range",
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

/// Planar samples are either bytes or right-aligned little-endian words.
/// Auto keeps byte sources usable when the encoder profile has a higher depth.
#[derive(Clone, Copy, PartialEq)]
enum RawLayout {
    Auto,
    Bytes,
    Words,
}

impl RawLayout {
    fn from_request(map: &Map<String, Value>) -> R<Self> {
        match map.get("raw_layout").map(Value::as_str) {
            None | Some(Some("auto")) => Ok(Self::Auto),
            Some(Some("u8")) => Ok(Self::Bytes),
            Some(Some("u16le")) => Ok(Self::Words),
            _ => Err("VC-3 raw_layout must be auto, u8 or u16le".into()),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bytes => "u8",
            Self::Words => "u16le",
        }
    }

    fn bytes(self) -> usize {
        if self == Self::Words {
            2
        } else {
            1
        }
    }
}

fn check_cancel(stop: Option<&AtomicBool>) -> R<()> {
    if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
        Err("VC-3 operation cancelled".into())
    } else {
        Ok(())
    }
}

fn open_source(path: &str) -> R<File> {
    File::open(path).map_err(|e| format!("Cannot read {path:?}: {e}"))
}

fn file_len(file: &File) -> R<usize> {
    let bytes = file.metadata().map_err(|e| e.to_string())?.len();
    usize::try_from(bytes).map_err(|_| "VC-3 file exceeds addressable size".into())
}

fn read_bytes(file: &mut File, count: usize, stop: Option<&AtomicBool>) -> R<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|e| e.to_string())?;
    out.resize(count, 0);
    for chunk in out.chunks_mut(64 * 1024) {
        check_cancel(stop)?;
        file.read_exact(chunk)
            .map_err(|e| format!("Cannot read VC-3 plane: {e}"))?;
    }
    Ok(out)
}

struct PlanarSource {
    file: File,
    alpha: Option<File>,
    layout: RawLayout,
    alpha_layout: RawLayout,
    geometry: PlanarFrameGeometry,
    count: usize,
    _lease: BudgetLease,
}

impl PlanarSource {
    fn open(
        path: &str,
        alpha_path: Option<&str>,
        requested_layout: RawLayout,
        settings: &Vc3Settings,
        frames: usize,
        reference: bool,
    ) -> R<Self> {
        let file = open_source(path)?;
        let len = file_len(&file)?;
        let w = settings.width as usize;
        let h = settings.height as usize;
        let alpha = alpha_path
            .filter(|s| !s.trim().is_empty())
            .map(open_source)
            .transpose()?;
        let embedded = settings.alpha && alpha.is_none();
        let alpha_depth = settings.effective_alpha_bit_depth();
        let pixels = w * h;
        let native = pixels * (1 + usize::from(embedded))
            + 2 * (w / settings.chroma.horizontal_divisor())
                * (h / settings.chroma.vertical_divisor());
        let needs_words = settings.bit_depth > 8 || (embedded && alpha_depth > 8);
        let layout = match requested_layout {
            RawLayout::Auto
                if needs_words
                    && len >= frames.saturating_mul(native * 2)
                    && len % (native * 2) == 0 =>
            {
                RawLayout::Words
            }
            RawLayout::Auto => RawLayout::Bytes,
            explicit => explicit,
        };
        let step = layout.bytes();
        let mut geometry = detect_reference_planar_geometry(
            len / step,
            w,
            h,
            frames,
            settings.chroma,
            settings.alpha,
            alpha.is_some(),
        );
        if reference && len == frames.saturating_mul(pixels * step) {
            // A luma-only reference is sufficient for luma metrics.
            geometry.per_frame = pixels;
            geometry.chroma_bytes = 0;
            geometry.has_embedded_alpha = false;
        }
        let frame_size = geometry.per_frame * step;
        if !reference && embedded && !geometry.has_embedded_alpha {
            return Err(
                "VC-3 alpha=true requires an alpha_source file or a four-plane source".into(),
            );
        }
        if len < frame_size || len % frame_size != 0 {
            return Err(format!("{path:?} holds no complete sequence of {w}x{h} frames ({len} bytes, {frame_size} per frame)"));
        }
        let count = frames.min(len / frame_size);
        let alpha_layout = if let Some(a) = &alpha {
            let n = file_len(a)?;
            let a_layout = match requested_layout {
                RawLayout::Auto
                    if alpha_depth > 8
                        && ((n >= count * pixels * 2 && n % (pixels * 2) == 0)
                            || (n == pixels * 2 && (count == 1 || layout == RawLayout::Words))) =>
                {
                    RawLayout::Words
                }
                RawLayout::Auto => RawLayout::Bytes,
                explicit => explicit,
            };
            let plane = pixels * a_layout.bytes();
            if n != plane && (n < count * plane || n % plane != 0) {
                return Err(format!("VC-3 alpha_source needs one complete plane or one per frame ({plane} bytes each)"));
            }
            a_layout
        } else {
            layout
        };
        let yolo = disc_library::memory_budget::shared_mode().is_yolo();
        let lease = BudgetLease::reserve(
            "VC-3 planar input",
            (frame_size
                + pixels
                    * (8 + if alpha.is_some() {
                        alpha_layout.bytes()
                    } else {
                        0
                    })) as u64,
            yolo,
        )?;
        Ok(Self {
            file,
            alpha,
            layout,
            alpha_layout,
            geometry,
            count,
            _lease: lease,
        })
    }

    fn picture(&mut self, settings: &Vc3Settings, stop: Option<&AtomicBool>) -> R<Vc3Picture> {
        let w = settings.width as usize;
        let h = settings.height as usize;
        let depth = settings.bit_depth;
        let alpha_depth = settings.effective_alpha_bit_depth();
        let step = self.layout.bytes();
        let alpha_step = self.alpha_layout.bytes();
        let geom = self.geometry;
        let data = read_bytes(&mut self.file, step * geom.per_frame, stop)?;
        let read_plane = |src: &[u8],
                          sw: usize,
                          sh: usize,
                          dw: usize,
                          dh: usize,
                          sample_step: usize,
                          sample_depth: u8|
         -> R<Vec<u16>> {
            let mut out = Vec::new();
            out.try_reserve_exact(dw * dh).map_err(|e| e.to_string())?;
            for row in 0..dh {
                check_cancel(stop)?;
                let base = row * sh / dh * sw;
                for col in 0..dw {
                    let i = (base + col * sw / dw) * sample_step;
                    let sample = if sample_step == 2 {
                        let value = u16::from_le_bytes([src[i], src[i + 1]]);
                        if u32::from(value) >= 1u32 << sample_depth {
                            return Err(format!(
                                "VC-3 sample {value} exceeds {sample_depth}-bit range"
                            ));
                        }
                        value
                    } else if sample_depth == 16 {
                        u16::from(src[i]) * 257
                    } else {
                        u16::from(src[i]) << (sample_depth - 8)
                    };
                    out.push(sample);
                }
            }
            Ok(out)
        };
        let y = w * h * step;
        let c = geom.chroma_bytes * step;
        let luma = read_plane(&data[..y], w, h, w, h, step, depth)?;
        let chroma = |start| {
            if c == 0 {
                return Ok(Vec::new());
            }
            read_plane(
                &data[start..start + c],
                geom.chroma_w,
                geom.chroma_h,
                w / settings.chroma.horizontal_divisor(),
                h / settings.chroma.vertical_divisor(),
                step,
                depth,
            )
        };
        let cb = chroma(y)?;
        let cr = chroma(y + c)?;
        let alpha = if let Some(file) = &mut self.alpha {
            let a_bytes = w * h * alpha_step;
            if file_len(file)? == a_bytes {
                file.rewind().map_err(|e| e.to_string())?;
            }
            Some(read_plane(
                &read_bytes(file, a_bytes, stop)?,
                w,
                h,
                w,
                h,
                alpha_step,
                alpha_depth,
            )?)
        } else if geom.has_embedded_alpha {
            Some(read_plane(
                &data[y + 2 * c..],
                w,
                h,
                w,
                h,
                step,
                alpha_depth,
            )?)
        } else {
            None
        };
        let mut pic = Vc3Picture::new(settings.width, settings.height, depth, luma, cb, cr, alpha);
        if settings.alpha {
            pic = pic.with_alpha_bit_depth(alpha_depth);
        }
        Ok(pic)
    }
}

fn write_planes(
    file: &mut File,
    frame: &DecodedVc3Frame,
    layout: RawLayout,
    stop: Option<&AtomicBool>,
) -> R<()> {
    let mut buf = [0; 8192];
    let alpha_depth = frame.alpha_bit_depth.unwrap_or(frame.bit_depth);
    let planes: Vec<(&Vec<u16>, u8)> = [
        (&frame.luma, frame.bit_depth),
        (&frame.cb, frame.bit_depth),
        (&frame.cr, frame.bit_depth),
    ]
    .into_iter()
    .chain(frame.alpha_plane.iter().map(|p| (p, alpha_depth)))
    .collect();
    for (plane, depth) in planes {
        let shift = depth.saturating_sub(8);
        let round = if shift > 0 { 1u32 << (shift - 1) } else { 0 };
        for samples in plane.chunks(buf.len() / layout.bytes()) {
            check_cancel(stop)?;
            if layout == RawLayout::Words {
                for (out, v) in buf.chunks_exact_mut(2).zip(samples) {
                    out.copy_from_slice(&v.to_le_bytes());
                }
            } else {
                for (out, &v) in buf.iter_mut().zip(samples) {
                    *out = ((u32::from(v) + round) >> shift).min(255) as u8;
                }
            }
            file.write_all(&buf[..samples.len() * layout.bytes()])
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// The destination is replaced once, after all frames, references, container
/// finalization, and cancellation checks have succeeded.
struct Publication {
    path: PathBuf,
    destination: PathBuf,
}

impl Publication {
    fn stage(destination: &Path) -> R<(Self, File)> {
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let path =
            destination.with_file_name(format!(".vc3-{}-{time}.partial", std::process::id()));
        let file = File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("Cannot stage {}: {e}", destination.display()))?;
        Ok((
            Self {
                path,
                destination: destination.into(),
            },
            file,
        ))
    }

    fn publish(mut self, file: File, stop: Option<&AtomicBool>) -> R<usize> {
        let len = file_len(&file)?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        check_cancel(stop)?;
        std::fs::rename(&self.path, &self.destination)
            .map_err(|e| format!("Cannot publish {}: {e}", self.destination.display()))?;
        self.path.clear();
        Ok(len)
    }
}

impl Drop for Publication {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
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
    let token = crate::net::operation_token();
    operation_with_cancel(input, token.as_deref())
}

pub fn operation_with_cancel(input: &Value, stop: Option<&AtomicBool>) -> R<Value> {
    check_cancel(stop)?;
    let map = input
        .as_object()
        .ok_or_else(|| "vc3_codec: expected a JSON object".to_string())?;
    for key in map.keys() {
        if !VC3_OPERATION_FIELDS.contains(&key.as_str()) {
            return Err(format!("vc3_codec: unknown field {key:?}"));
        }
    }
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("profiles");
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
                "raw_layout": RawLayout::from_request(map)?.label(),
            }))
        }
        "encode" => vc3_encode_operation(map, stop),
        "decode" => vc3_decode_operation(map, stop),
        "probe" => vc3_probe_operation(map, stop),
        other => Err(format!("vc3_codec: unknown action {other:?}")),
    }
}

fn vc3_encode_operation(map: &Map<String, Value>, stop: Option<&AtomicBool>) -> R<Value> {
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

    let path = Path::new(output);
    let kind = map
        .get("container")
        .and_then(Value::as_str)
        .or_else(|| container_extension_of(path))
        .unwrap_or("vc3");
    let kind = RecordingContainer::parse(kind)
        .ok_or_else(|| format!("vc3_codec: unsupported container {kind:?}"))?;
    let source = source
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("vc3_codec encode requires a source file")?;
    let mut input = PlanarSource::open(
        source,
        alpha_source,
        RawLayout::from_request(map)?,
        &settings,
        frames,
        false,
    )?;
    let (_report, mut infos) = report_storage(input.count)?;
    check_cancel(stop)?;
    let started = std::time::Instant::now();
    let (stage, mut file) = Publication::stage(path)?;
    let active_slice_bands;
    let active_workers;
    if kind == RecordingContainer::Vc3 {
        let mut encoder = Vc3Encoder::new(&settings)?;
        for _ in 0..input.count {
            let picture = input.picture(&settings, stop)?;
            let frame = encoder.encode_frame_with_cancel(&picture, stop)?;
            file.write_all(&frame.bytes).map_err(|e| e.to_string())?;
            infos.push(frame.info);
        }
        active_slice_bands = encoder.last_slice_bands();
        active_workers = encoder.last_workers_used();
    } else {
        let mut options = ContainerEncodeOptions::basic_default(
            kind,
            settings.width as usize,
            settings.height as usize,
            settings.frame_rate,
            settings.bitrate_mbps.saturating_mul(1000),
            None,
        );
        options.video_codec = match settings.effective_family() {
            Vc3Family::Hd => RecordingVideoCodec::Vc3Hd,
            Vc3Family::Hr => RecordingVideoCodec::Vc3Hr,
        };
        if let Some(p) = settings.color_primaries {
            options.color_primaries = u16::from(p);
        }
        if let Some(t) = settings.color_transfer {
            options.transfer_characteristics = u16::from(t);
        }
        if let Some(m) = settings.color_matrix {
            options.matrix_coefficients = u16::from(m);
        }
        if let Some(fr) = settings.full_range {
            options.full_range = fr;
        }
        options.vc3 = Some(settings.clone());
        let mut sink = ContainerMediaSink::create_with_file(&stage.path, file, options)?;
        for _ in 0..input.count {
            let picture = input.picture(&settings, stop)?;
            infos.push(sink.push_vc3_picture_with_info(&picture, stop)?);
        }
        active_slice_bands = sink.last_vc3_slice_bands();
        active_workers = sink.last_vc3_workers_used();
        check_cancel(stop)?;
        sink.finish()?;
        file = File::options()
            .read(true)
            .write(true)
            .open(&stage.path)
            .map_err(|e| e.to_string())?;
    }
    let layout = input.layout;
    drop(input);
    let elapsed = started.elapsed().as_micros() as u64;
    let report = vc3::vc3_encode_report(&infos, elapsed);
    let written = stage.publish(file, stop)?;
    Ok(json!({
        "operation": "vc3_codec",
        "action": "encode",
        "output": output,
        "raw_layout": layout.label(),
        "bytes": written,
        "elapsed_us": elapsed,
        "slice_count": settings.effective_slice_count(),
        "slice_bands": active_slice_bands,
        "workers": active_workers,
        "resource_mode": disc_library::memory_budget::shared_mode().key(),
        "report": report,
    }))
}

// Per-frame details, JSON object storage and mux sample tables live longer than
// the picture. Reserve those separately and never collect a sequence of planes.
fn report_storage(count: usize) -> R<(BudgetLease, Vec<Vc3FrameInfo>)> {
    let yolo = disc_library::memory_budget::shared_mode().is_yolo();
    let lease = BudgetLease::reserve("VC-3 report", (count as u64).saturating_mul(8192), yolo)?;
    let mut infos = Vec::new();
    infos.try_reserve_exact(count).map_err(|e| e.to_string())?;
    Ok((lease, infos))
}

enum Index {
    Raw(vc3::Vc3StreamIndex),
    Movie(mp4::BudgetedMp4Tracks, usize),
    Matroska(mkv::BudgetedMkvVideoStreamIndex),
}

struct Stream {
    file: File,
    index: Index,
    packet_lease: BudgetLease,
}

impl Stream {
    fn open(source: &str, stop: Option<&AtomicBool>) -> R<Self> {
        check_cancel(stop)?;
        let mut file = open_source(source)?;
        let path = Path::new(source);
        let ext = container_extension_of(path);
        let yolo = disc_library::memory_budget::shared_mode().is_yolo();
        let index = match ext {
            Some("mov" | "mp4" | "fmp4") => {
                let tracks = mp4::read_tracks_budgeted(path, yolo)?;
                if let Some(i) = tracks.iter().position(|t| {
                    matches!(t.codec.as_str(), "AVdn" | "AVdh") && !t.sizes.is_empty()
                }) {
                    Index::Movie(tracks, i)
                } else {
                    // Fragmented tracks may carry the sample lengths only in moof.
                    Index::Raw(vc3::Vc3StreamIndex::read(&mut file, true, 0, stop)?)
                }
            }
            Some("mkv" | "webm") => {
                let index = mkv::index_mkv_video_streaming_budgeted(path, yolo)?
                    .ok_or("Container holds no VC-3 video track")?;
                Index::Matroska(index)
            }
            _ => Index::Raw(vc3::Vc3StreamIndex::read(
                &mut file,
                !matches!(ext, None | Some("vc3")),
                0,
                stop,
            )?),
        };
        let stream = Self {
            file,
            index,
            packet_lease: BudgetLease::empty(),
        };
        if stream.len() == 0 {
            return Err("Source contains no VC-3 frames".into());
        }
        Ok(stream)
    }

    fn len(&self) -> usize {
        match &self.index {
            Index::Raw(index) => index.len(),
            Index::Movie(tracks, i) => tracks[*i].sizes.len(),
            Index::Matroska(index) => index.track().packets.len(),
        }
    }

    fn rate(&self, frame: usize) -> Option<(u32, u32)> {
        match &self.index {
            Index::Raw(_) => None,
            Index::Movie(tracks, i) => {
                let track = &tracks[*i];
                let ticks = track
                    .sample_durations
                    .get(frame)
                    .copied()
                    .unwrap_or(track.sample_delta);
                (ticks != 0 && track.timescale != 0).then_some((track.timescale, ticks))
            }
            Index::Matroska(index) => index.measured_rate(),
        }
    }

    fn sample(&mut self, frame: usize, stop: Option<&AtomicBool>) -> R<Vec<u8>> {
        check_cancel(stop)?;
        let yolo = disc_library::memory_budget::shared_mode().is_yolo();
        let bytes = match &self.index {
            Index::Raw(index) => index.sample_size(frame) as u64,
            Index::Movie(tracks, i) => u64::from(tracks[*i].sizes[frame]),
            Index::Matroska(index) => index.track().packets[frame].byte_len.saturating_mul(2),
        };
        self.packet_lease.resize("VC-3 video packet", bytes, yolo)?;
        match &self.index {
            Index::Raw(index) => index.sample(&mut self.file, frame),
            Index::Movie(tracks, i) => mp4::read_sample(&mut self.file, &tracks[*i], frame),
            Index::Matroska(index) => mkv::read_mkv_video_packet_budgeted(
                &mut self.file,
                index.track(),
                frame,
                Some(bytes),
            ),
        }
    }
}

fn vc3_decode_operation(map: &Map<String, Value>, stop: Option<&AtomicBool>) -> R<Value> {
    let explicit_workers = match map.get("workers") {
        None | Some(Value::Null) => None,
        Some(val) => {
            let raw = val.as_u64().ok_or_else(|| {
                format!("invalid VC-3 workers {val}: expected non-negative integer")
            })?;
            let count =
                usize::try_from(raw).map_err(|_| format!("VC-3 workers {raw} is out of range"))?;
            (count > 0).then_some(count)
        }
    };
    let source = map
        .get("source")
        .and_then(Value::as_str)
        .ok_or("vc3_codec decode needs a source VC-3 stream")?;
    let mut stream = Stream::open(source, stop)?;
    let count = stream.len();
    let first = probe_vc3_frame(&stream.sample(0, stop)?)?;
    let settings = Vc3Settings {
        width: first.width,
        height: first.height,
        bit_depth: first.bit_depth,
        chroma: first.chroma,
        alpha: first.alpha,
        alpha_bit_depth: first.alpha_bit_depth,
        lossless_alpha: first.lossless_alpha,
        ..Vc3Settings::default()
    };
    let layout = match RawLayout::from_request(map)? {
        RawLayout::Auto if first.bit_depth > 8 || first.alpha_bit_depth.unwrap_or(8) > 8 => {
            RawLayout::Words
        }
        RawLayout::Auto => RawLayout::Bytes,
        layout => layout,
    };
    let reference = map.get("reference").and_then(Value::as_str);
    let alpha = map.get("alpha_source").and_then(Value::as_str);
    let mut comparison = reference
        .map(|path| PlanarSource::open(path, alpha, RawLayout::Auto, &settings, count, true))
        .transpose()?;
    if comparison.is_none() {
        if let Some(path) = alpha {
            open_source(path)?;
        }
    }
    let output = map.get("output").and_then(Value::as_str);
    let mut staged = output
        .map(|s| Publication::stage(Path::new(s)))
        .transpose()?;
    let mut sum = 0.0;
    let mut worst = [f64::INFINITY; 4];
    let mut measured = [0; 4];
    let mut retained = BudgetLease::empty();
    let mut active_workers = 0usize;
    let yolo = disc_library::memory_budget::shared_mode().is_yolo();
    for index in 0..count {
        let sample = stream.sample(index, stop)?;
        let info = probe_vc3_frame(&sample)?;
        if comparison.is_some()
            && (
                info.width,
                info.height,
                info.bit_depth,
                info.chroma,
                info.alpha,
            ) != (
                first.width,
                first.height,
                first.bit_depth,
                first.chroma,
                first.alpha,
            )
        {
            return Err(format!(
                "VC-3 frame {index} differs from the reference layout"
            ));
        }
        retained.resize(
            "VC-3 decoded planes",
            u64::from(info.width) * u64::from(info.height) * 8,
            yolo,
        )?;
        let frame = vc3::decode_vc3_frame_with_workers(&sample, explicit_workers, stop)?;
        active_workers = frame.workers_used;
        if let Some(reader) = comparison.as_mut().filter(|r| index < r.count) {
            let pic = reader.picture(&settings, stop)?;
            for (i, (plane, component)) in [
                (pic.luma.as_slice(), Vc3PlaneComponent::Luma),
                (&pic.cb, Vc3PlaneComponent::Cb),
                (&pic.cr, Vc3PlaneComponent::Cr),
                (
                    pic.alpha.as_deref().unwrap_or_default(),
                    Vc3PlaneComponent::Alpha,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                if !plane.is_empty() {
                    let psnr = frame.psnr(plane, component);
                    if i == 0 {
                        sum += psnr;
                    }
                    worst[i] = worst[i].min(psnr);
                    measured[i] += 1;
                }
            }
        }
        if let Some((_, file)) = &mut staged {
            write_planes(file, &frame, layout, stop)?;
        }
    }
    drop(stream);
    drop(comparison);
    let mut report = json!({
        "operation": "vc3_codec", "action": "decode", "source": source,
        "frames": count, "width": first.width, "height": first.height,
        "bit_depth": first.bit_depth, "wire_bit_depth": first.wire_bit_depth,
        "raw_layout": layout.label(), "cid": first.cid, "chroma": first.chroma.label(),
        "alpha": first.alpha, "alpha_bit_depth": first.alpha_bit_depth,
        "lossless_alpha": first.lossless_alpha, "interlaced": first.interlaced,
        "color_primaries": first.color_primaries, "color_transfer": first.color_transfer,
        "color_matrix": first.color_matrix, "full_range": first.full_range,
        "workers": active_workers,
        "resource_mode": disc_library::memory_budget::shared_mode().key(),
    });
    if let Some(reference) = reference {
        report["reference"] = json!(reference);
        report["reference_frames"] = json!(measured[0]);
        report["psnr_luma_mean_db"] = json!(round3(sum / measured[0] as f64));
        for (i, name) in ["luma", "cb", "cr", "alpha"].into_iter().enumerate() {
            if measured[i] > 0 {
                report[format!("psnr_{name}_worst_db")] = json!(round3(worst[i]));
            }
        }
    }
    check_cancel(stop)?;
    if let Some((stage, file)) = staged {
        report["bytes"] = json!(stage.publish(file, stop)?);
        report["output"] = json!(output);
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

    let allow_420 = width % 2 == 0 && height % 2 == 0;
    let allow_422 = width % 2 == 0;
    let mut candidates = Vec::with_capacity(8);
    let mut push_unique = |geom: PlanarFrameGeometry| {
        let valid_parity = match geom.layout {
            PlanarLayout::Yuv420 | PlanarLayout::Yuva420 => allow_420,
            PlanarLayout::Yuv422 | PlanarLayout::Yuva422 => allow_422,
            PlanarLayout::Yuv444 | PlanarLayout::Yuva444 => true,
        };
        if valid_parity
            && !candidates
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
    // RFC 8259 Section 6 prohibits IEEE 754 Infinity in JSON numbers; report a
    // finite lossless sentinel when MSE == 0 (PSNR == +inf) without clamping finite values.
    if !value.is_finite() {
        return 999.0;
    }
    (value * 1000.0).round() / 1000.0
}

fn vc3_probe_operation(map: &Map<String, Value>, stop: Option<&AtomicBool>) -> R<Value> {
    let source = map
        .get("source")
        .and_then(Value::as_str)
        .ok_or("vc3_codec probe needs a source VC-3 stream".to_string())?;
    let mut stream = Stream::open(source, stop)?;
    let rate = if map.get("frame_rate").is_some_and(|v| !v.is_null()) {
        let mut clock = Map::new();
        for key in ["frame_rate", "frame_rate_denominator"] {
            if let Some(v) = map.get(key) {
                clock.insert(key.into(), v.clone());
            }
        }
        Some(vc3_settings_from_request(&clock)?.frame_rate)
    } else {
        None
    };
    let (_report, mut infos) = report_storage(stream.len())?;
    for idx in 0..stream.len() {
        let mut info = probe_vc3_frame(&stream.sample(idx, stop)?)?;
        info.frame_number = idx as u32;
        info.set_frame_rate(stream.rate(idx).or(rate));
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
    fn vc3_movies_reach_footage_and_keep_precision_and_alpha_on_seek() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("vc3-footage");
        let raw = dir.path.join("motion.raw");
        let movie = dir.path.join("motion.mov");
        let mut bytes = Vec::new();
        for y in [333u16, 701] {
            for (sample, count) in [(y, 4096), (512, 4096), (255, 4096)] {
                bytes.extend(sample.to_le_bytes().repeat(count));
            }
        }
        std::fs::write(&raw, bytes).unwrap();
        operation(&json!({"action":"encode", "source":raw, "output":movie,
            "width":64, "height":64, "frames":2, "frame_rate":50,
            "bit_depth":10, "alpha":true,"chroma":"422","raw_layout":"u16le"}))
        .unwrap();
        let clip = crate::footage::read_picture_only(&movie).unwrap();
        assert_eq!(clip.frames.len(), 2);
        assert!(clip.frames[0][0] < clip.frames[1][0]);
        let rgba = crate::footage::read_rgba(&movie, false).unwrap();
        assert!(rgba.frames[0][3].abs_diff(64) <= 1);
        let full = crate::footage::read_precision(&movie).unwrap();
        assert_eq!(full.bit_depth, 10);
        assert!(full.has_alpha);
        let mut reader = crate::footage::PrecisionVideoReader::open(&movie, 2).unwrap();
        for (index, level) in [(1, 701), (0, 333)] {
            let crate::footage::PrecisionFrame::Yuv(frame) = reader.load_frame(index).unwrap()
            else {
                panic!("VC-3 footage lost its source planes");
            };
            assert_eq!(frame.bit_depth(), 10);
            assert_eq!(frame.y()[0], level);
            assert_eq!(frame.alpha().unwrap()[0], 255);
        }
    }

    #[test]
    fn vc3_publication_refuses_late_cancellation() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("vc3-publication");
        let dest = dir.path.join("output.raw");
        std::fs::write(&dest, b"prior").unwrap();
        let (stage, mut file) = Publication::stage(&dest).unwrap();
        file.write_all(b"replacement").unwrap();
        let stop = AtomicBool::new(true);
        assert!(stage
            .publish(file, Some(&stop))
            .unwrap_err()
            .contains("cancel"));
        assert_eq!(std::fs::read(dest).unwrap(), b"prior");
    }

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
        let g =
            detect_reference_planar_geometry(2 * f422, w, h, 2, Vc3Chroma::Yuv422, false, false);
        assert_eq!(g.layout, PlanarLayout::Yuv422);
        assert_eq!(g.per_frame, f422);
        assert_eq!(
            (g.chroma_w, g.chroma_h, g.chroma_bytes),
            (w / 2, h, (w / 2) * h)
        );
        assert!(!g.has_embedded_alpha);

        // 2-frame 4:2:0 reference for a 4:2:2 decoded stream (cross-chroma source).
        let g =
            detect_reference_planar_geometry(2 * f420, w, h, 2, Vc3Chroma::Yuv422, false, false);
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
        let g =
            detect_reference_planar_geometry(2 * f422a, w, h, 2, Vc3Chroma::Yuv422, true, false);
        assert_eq!(g.layout, PlanarLayout::Yuva422);
        assert_eq!(g.per_frame, f422a);
        assert!(g.has_embedded_alpha);

        let g =
            detect_reference_planar_geometry(2 * f444a, w, h, 2, Vc3Chroma::Yuv444, true, false);
        assert_eq!(g.layout, PlanarLayout::Yuva444);
        assert_eq!(g.per_frame, f444a);
        assert!(g.has_embedded_alpha);

        let g =
            detect_reference_planar_geometry(2 * f420a, w, h, 2, Vc3Chroma::Yuv420, true, false);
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
