//! File and preview adapters for the linear-light bloom renderer.
use super::scope_movie;
use crate::bloom_effect::{self, Settings, Signal};
use crate::color_scopes::{self, Frame};
use crate::footage::{self, PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    mp4::{Mp4Brand, Mp4Writer},
    source::{detect, SourceKind},
};
use crate::memory_budget::{self, reserve_host_memory, HostMemoryLease};
use crate::radiance_hdr;
use crate::time_remap::{Colour, Picture, YuvPicture};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;
type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);

pub(super) fn settings(input: &Value) -> R<Settings> {
    let mut s = Settings::default();
    let fields = input.as_object().ok_or("Bloom needs an argument object")?;
    for (name, value) in fields {
        let number = || {
            value
                .as_f64()
                .ok_or_else(|| format!("Bloom {name} must be a number"))
        };
        match name.as_str() {
            "source" | "output" => (),
            "threshold" => s.threshold = number()?,
            "softness" => s.softness = number()?,
            "radius" => s.radius = number()?,
            "intensity" => s.intensity = number()?,
            "blend" => s.blend = number()?,
            "tint" => {
                let text = value.as_str().ok_or("Bloom tint must be #RRGGBB")?;
                let hex = text.strip_prefix('#').unwrap_or(text);
                if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err("Bloom tint must be #RRGGBB".into());
                }
                let rgb = u32::from_str_radix(hex, 16).map_err(|_| "Invalid bloom tint")?;
                let [_, r, g, b] = rgb.to_be_bytes();
                s.tint = [r, g, b];
            }
            "workers" => {
                s.workers = value
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or("Bloom workers must be a nonnegative integer")?
            }
            _ => return Err(format!("Unknown bloom field {name}")),
        }
    }
    s.validate()?;
    Ok(s)
}

fn path<'a>(input: &'a Value, key: &str) -> R<&'a Path> {
    input[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(Path::new)
        .ok_or_else(|| format!("Bloom requires a {key} path"))
}

fn check(cancel: Cancel<'_>) -> R<()> {
    if cancel() {
        Err("Bloom cancelled".into())
    } else {
        Ok(())
    }
}

#[derive(Default)]
struct Stats {
    highlights: u64,
    changed: u64,
    workers: usize,
}

impl Stats {
    fn record(&mut self, f: &bloom_effect::Frame) {
        self.highlights += f.highlights as u64;
        self.changed += f.changed as u64;
        self.workers = f.workers;
    }

    fn report(&self, s: &Settings) -> Value {
        let [r, g, b] = s.tint;
        json!({
            "threshold":s.threshold,"softness":s.softness,"radius":s.radius,
            "intensity":s.intensity,"tint":format!("#{r:02x}{g:02x}{b:02x}"),"blend":s.blend,
            "workers":self.workers,"requested_workers":s.workers,
            "radii":[s.radius/4.0,s.radius/2.0,s.radius],
            "highlight_pixels":self.highlights,"affected_pixels":self.changed
        })
    }
}

fn unit(rgb: [u16; 3]) -> [f64; 3] {
    rgb.map(|v| f64::from(v) / 65535.0)
}

fn coded(rgb: [f64; 3]) -> [u16; 3] {
    rgb.map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
}

fn paint_frame(frame: &mut Frame, s: &Settings, stats: &mut Stats, cancel: Cancel<'_>) -> R<()> {
    let rendered = bloom_effect::render(
        frame.width,
        frame.height,
        Signal::Coded(frame.transfer.unwrap_or(13)),
        s,
        |i| {
            (
                unit([frame.red[i], frame.green[i], frame.blue[i]]),
                frame.alpha.as_ref().map_or(65535, |a| a[i]),
            )
        },
        cancel,
    )?;
    stats.record(&rendered);
    for (i, &p) in rendered.pixels.iter().enumerate() {
        [frame.red[i], frame.green[i], frame.blue[i]] = coded(p);
    }
    Ok(())
}

enum Input {
    Photo(Frame, HostMemoryLease),
    Hdr(radiance_hdr::DecodedHdr),
    Video(PrecisionVideoReader, HostMemoryLease),
}

fn open(source: &Path) -> R<Input> {
    let mut f =
        File::open(source).map_err(|e| format!("Cannot open source {}: {e}", source.display()))?;
    let metadata = f.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err("Bloom source must be a nonempty file".into());
    }
    let mut head = [0; 12];
    let n = f.read(&mut head).map_err(|e| e.to_string())?;
    let head = &head[..n];
    let hdr = head.starts_with(b"#?RADIANCE") || head.starts_with(b"#?RGBE");
    if hdr
        || head.starts_with(b"P6")
        || head.starts_with(b"BM")
        || head.starts_with(b"\x89PNG")
        || head.starts_with(&[0xff, 0xd8])
    {
        let _file = reserve_host_memory(metadata.len(), 0)?;
        let bytes = fs::read(source).map_err(|e| e.to_string())?;
        if hdr {
            return radiance_hdr::decode(&bytes).map(Input::Hdr);
        }
        let (frame, _) = color_scopes::decode_still_picture(source, &bytes, true)?;
        let lease = reserve_host_memory(color_scopes::frame_resident_bytes(&frame), 0)?;
        return Ok(Input::Photo(frame, lease));
    }
    let h = footage::probe_precision_header(source)?;
    if h.width == 0 || h.height == 0 || h.frame_count == 0 || h.fps.0 == 0 || h.fps.1 == 0 {
        return Err("Invalid bloom video geometry or timing".into());
    }
    // Two cached pictures, the decoded picture, RGB conversion and encoder
    // planes. Non-streaming readers must also keep the entire source resident.
    let pixels = (h.width as u64)
        .checked_mul(h.height as u64)
        .ok_or("Video size overflow")?;
    let resident = if h.supports_streaming {
        0
    } else {
        pixels
            .saturating_mul(8)
            .saturating_mul(h.frame_count as u64)
            .saturating_add(h.estimated_audio_bytes)
    };
    let lease = reserve_host_memory(resident.saturating_add(pixels.saturating_mul(64)), 0)?;
    let reader = PrecisionVideoReader::open(source, 2)?;
    Ok(Input::Video(reader, lease))
}

fn hdr_frame(
    hdr: &radiance_hdr::DecodedHdr,
    s: &Settings,
    cancel: Cancel<'_>,
) -> R<bloom_effect::Frame> {
    let (w, h) = (hdr.width as usize, hdr.height as usize);
    bloom_effect::render(
        w,
        h,
        Signal::Linear,
        s,
        |i| {
            // The decoder supplies stored rows. The encoder accepts top-down RGB.
            let index = if hdr.top_down {
                i
            } else {
                (h - 1 - i / w) * w + i % w
            };
            (hdr.pixels[index], 65535)
        },
        cancel,
    )
}

fn decode(reader: &mut PrecisionVideoReader, index: usize) -> R<Picture> {
    let pic = match reader.load_frame(index)? {
        PrecisionFrame::Rgb16(pic) => pic,
        PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
    };
    let h = reader.header();
    if pic.width() as usize != h.width || pic.height() as usize != h.height {
        return Err("Video picture geometry changed during bloom".into());
    }
    Ok(pic)
}

fn paint_video(
    pic: &Picture,
    header: &PrecisionHeader,
    s: &Settings,
    stats: &mut Stats,
    cancel: Cancel<'_>,
) -> R<Picture> {
    let rendered = bloom_effect::render(
        header.width,
        header.height,
        Signal::Coded(header.color.transfer_characteristics),
        s,
        |i| {
            let p = pic.pixels()[i];
            (unit([p.r, p.g, p.b]), pic.alpha().map_or(65535, |a| a[i]))
        },
        cancel,
    )?;
    stats.record(&rendered);
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(rendered.pixels.len())
        .map_err(|e| e.to_string())?;
    for &pixel in &rendered.pixels {
        let [r, g, b] = coded(pixel);
        rgb.push(Colour::new(r, g, b));
    }
    Picture::with_alpha(
        pic.width(),
        pic.height(),
        rgb,
        pic.alpha().map(<[_]>::to_vec),
    )
    .map_err(|e| e.to_string())
}

pub(crate) struct Preview {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub lease: memory_budget::DispatchLease,
}

fn display(frame: &Frame) -> R<Preview> {
    let (r, g, b) = frame.display_rgb();
    preview_pixels(frame.width, frame.height, |i| {
        [
            r[i],
            g[i],
            b[i],
            frame
                .alpha
                .as_ref()
                .map_or(255, |a| ((u32::from(a[i]) + 128) / 257) as u8),
        ]
    })
}

fn preview_pixels(width: usize, height: usize, pixel: impl Fn(usize) -> [u8; 4]) -> R<Preview> {
    let bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Preview size overflow")?;
    let lease = memory_budget::reserve_dispatch(
        &memory_budget::shared_system_policy(),
        bytes as u64,
        None,
    )?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(bytes).map_err(|e| e.to_string())?;
    for i in 0..width * height {
        rgba.extend_from_slice(&pixel(i));
    }
    Ok(Preview {
        width,
        height,
        rgba,
        lease,
    })
}

pub(super) fn preview(input: &Value) -> R<Preview> {
    let s = settings(input)?;
    let mut stats = Stats::default();
    let cancel = &disc_os_ffi::fs::shutdown_requested;
    match open(path(input, "source")?)? {
        Input::Photo(mut frame, _lease) => {
            paint_frame(&mut frame, &s, &mut stats, cancel)?;
            display(&frame)
        }
        Input::Hdr(hdr) => {
            let image = hdr_frame(&hdr, &s, cancel)?;
            preview_pixels(hdr.width as usize, hdr.height as usize, |i| {
                let [r, g, b] = image.pixels[i]
                    .map(|v| (255.0 * (v / (1.0 + v)).powf(1.0 / 2.2)).round() as u8);
                [r, g, b, 255]
            })
        }
        Input::Video(mut reader, _lease) => {
            let _group = reserve_host_memory(reader.decode_group_bytes()?, 0)?;
            let input = decode(&mut reader, 0)?;
            let h = reader.header();
            let pic = paint_video(&input, h, &s, &mut stats, cancel)?;
            let mut frame = Frame::new(h.width, h.height)?;
            frame.transfer = Some(h.color.transfer_characteristics);
            frame.primaries = Some(h.color.primaries);
            frame.alpha = pic.alpha().map(<[_]>::to_vec);
            for (i, p) in pic.pixels().iter().enumerate() {
                [frame.red[i], frame.green[i], frame.blue[i]] = [p.r, p.g, p.b];
            }
            display(&frame)
        }
    }
}

pub(super) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    process(input, &|| {
        disc_os_ffi::fs::shutdown_requested()
            || cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
    })
}

fn process(input: &Value, cancel: Cancel<'_>) -> R<Value> {
    check(cancel)?;
    let s = settings(input)?;
    let source = path(input, "source")?;
    let output = path(input, "output")?;
    if source == output || output.symlink_metadata().is_ok() {
        return Err(format!(
            "Bloom needs a new output file: {}",
            output.display()
        ));
    }
    let ext = output
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut stats = Stats::default();
    let mut result = Value::Null;
    let material = open(source)?;
    check(cancel)?;
    let stage = color_scopes::Staged::new(output, "bloom output", |out| {
        result = match material {
            Input::Photo(mut frame, _lease) => {
                if ext == "ppm"
                    && (frame.alpha.is_some() || matches!(frame.transfer, Some(16 | 18)))
                {
                    return Err("Use PNG to retain transparency and HDR signalling".into());
                }
                paint_frame(&mut frame, &s, &mut stats, cancel)?;
                check(cancel)?;
                let _encoding = reserve_host_memory(
                    color_scopes::frame_resident_bytes(&frame)
                        .saturating_mul(6)
                        .saturating_add(color_scopes::PNG_WORKSPACE),
                    0,
                )?;
                let bytes = match ext.as_str() {
                    "png" => color_scopes::media::encode_png(&frame)?,
                    "ppm" => color_scopes::media::encode_ppm(&frame)?,
                    _ => return Err("Bloom photo output must be PNG or PPM".into()),
                };
                out.write_all(&bytes).map_err(|e| e.to_string())?;
                json!({"width":frame.width,"height":frame.height,"format":ext,"frames":1,
                    "alpha":frame.alpha.is_some(),"bit_depth":if frame.depth>8 {16} else {8},
                    "primaries":frame.primaries,"transfer":frame.transfer})
            }
            Input::Hdr(hdr) => {
                if !matches!(ext.as_str(), "hdr" | "rgbe") {
                    return Err("Use .hdr or .rgbe output for unbounded light values".into());
                }
                let image = hdr_frame(&hdr, &s, cancel)?;
                stats.record(&image);
                check(cancel)?;
                let bytes = radiance_hdr::try_encode_frame(
                    &image.pixels,
                    hdr.width,
                    hdr.height,
                    hdr.rle,
                    hdr.exposure,
                    hdr.top_down,
                    hdr.primaries,
                )?;
                if hdr.gamma != 1.0 {
                    let (magic, body) = bytes.split_at(b"#?RADIANCE\n".len());
                    out.write_all(magic)
                        .and_then(|_| writeln!(out, "GAMMA={}", hdr.gamma))
                        .and_then(|_| out.write_all(body))
                        .map_err(|e| e.to_string())?;
                } else {
                    out.write_all(&bytes).map_err(|e| e.to_string())?;
                }
                json!({"width":hdr.width,"height":hdr.height,"format":"rgbe","frames":1,
                    "alpha":false,"exposure":hdr.exposure,"transfer":"linear"})
            }
            Input::Video(mut reader, _lease) => movie(
                source,
                output,
                out,
                &ext,
                &mut reader,
                &s,
                &mut stats,
                cancel,
            )?,
        };
        check(cancel)
    })?;
    result["output"] = json!(output);
    result["bloom_effect"] = stats.report(&s);
    check(cancel)?;
    stage.publish()?;
    Ok(result)
}

/// An intra picture can be delivered as soon as it is ready. The working
/// set is independent of movie length for indexed, streaming sources.
struct Video {
    header: PrecisionHeader,
    encoder: Option<HevcPrecisionIntraEncoder>,
    codec: [u8; 4],
    depth: u8,
    config: Vec<u8>,
}

impl Video {
    fn new(h: PrecisionHeader) -> R<Self> {
        let hevc = h.is_native_yuv
            && !h.has_alpha
            && matches!(h.bit_depth, 8 | 10 | 12)
            && h.width >= 2
            && h.height >= 2;
        if hevc {
            let enc = HevcPrecisionIntraEncoder::new(
                h.width,
                h.height,
                h.fps,
                h.bit_depth,
                h.chroma,
                h.color,
            )?;
            Ok(Self {
                depth: h.bit_depth,
                codec: *b"hvc1",
                config: enc.hvcc(),
                encoder: Some(enc),
                header: h,
            })
        } else {
            Ok(Self {
                depth: 16,
                codec: *b"b64a",
                config: Vec::new(),
                encoder: None,
                header: h,
            })
        }
    }

    fn entry(&self) -> scope_movie::IntraFormat {
        let h = &self.header;
        let mut colr = b"nclx".to_vec();
        for value in [
            h.color.primaries,
            h.color.transfer_characteristics,
            h.color.matrix_coefficients,
        ] {
            colr.extend(value.to_be_bytes());
        }
        colr.push(if h.color.full_range { 128 } else { 0 });
        let mut extensions = vec![(*b"colr", colr)];
        if let Some(icc) = &h.icc_profile {
            let mut profile = b"rICC".to_vec();
            profile.extend(icc);
            extensions.push((*b"colr", profile));
        }
        if self.encoder.is_some() {
            extensions.push((*b"hvcC", self.config.clone()));
        }
        scope_movie::IntraFormat {
            dimensions: (
                h.width as u32,
                h.height as u32,
                if self.encoder.is_some() { 24 } else { 64 },
            ),
            codec: self.codec,
            config: None,
            color: None,
            extensions,
        }
    }

    fn frames(
        &self,
        reader: &mut PrecisionVideoReader,
        s: &Settings,
        stats: &mut Stats,
        cancel: Cancel<'_>,
        mut emit: impl FnMut(usize, &[u8]) -> R<()>,
    ) -> R<()> {
        let h = &self.header;
        for index in 0..h.frame_count {
            check(cancel)?;
            let original = reader.load_frame(index)?;
            let rgb = match &original {
                PrecisionFrame::Rgb16(pic) => pic,
                PrecisionFrame::Yuv(yuv) => &yuv.to_picture16(),
            };
            if rgb.width() as usize != h.width || rgb.height() as usize != h.height {
                return Err("Video picture geometry changed during bloom".into());
            }
            let before = stats.changed;
            let pic = paint_video(rgb, h, s, stats, cancel)?;
            check(cancel)?;
            let bytes = if let Some(encoder) = &self.encoder {
                // For a bypass or dark frame keep even out-of-gamut YUV codes
                // intact, without a needless trip through the RGB matrix.
                let planes = match &original {
                    PrecisionFrame::Yuv(yuv) if stats.changed == before => yuv,
                    _ => &YuvPicture::from_picture(&pic, h.bit_depth, h.chroma, h.color),
                };
                encoder.encode_idr_hvcc(planes)?
            } else {
                footage::pack_b64a(&pic)
            };
            emit(index, &bytes)?;
        }
        Ok(())
    }
}

fn movie(
    source: &Path,
    output: &Path,
    out: &mut File,
    ext: &str,
    reader: &mut PrecisionVideoReader,
    s: &Settings,
    stats: &mut Stats,
    cancel: Cancel<'_>,
) -> R<Value> {
    if !matches!(ext, "mov" | "mp4" | "mkv") {
        return Err("Bloom video output must be MOV, MP4 or MKV".into());
    }
    let _group = reserve_host_memory(reader.decode_group_bytes()?, 0)?;
    let video = Video::new(reader.header().clone())?;
    let h = &video.header;
    let kind = detect(source)?;
    if kind == SourceKind::Mp4 && ext != "mkv" {
        scope_movie::render_iso(source, out, ext == "mp4", cancel, |_, count, emit| {
            if count != h.frame_count {
                return Err("Source frame count changed".into());
            }
            video.frames(reader, s, stats, cancel, |_, sample| emit(sample))?;
            Ok(video.entry())
        })?;
    } else {
        let _audio = reserve_host_memory(
            h.estimated_audio_bytes.saturating_mul(3).saturating_add(
                h.audio_track_compressed_bytes
                    .iter()
                    .copied()
                    .fold(0u64, u64::saturating_add),
            ),
            0,
        )?;
        let tracks = match kind {
            SourceKind::Mp4 => footage::mp4_compressed_audio(source)?,
            SourceKind::Matroska => crate::legacy_footage::matroska_timed_audio(source)?,
            _ => None,
        };
        let tracks = tracks.unwrap_or_default();
        let decoded = if h.audio_tracks > 0 && tracks.is_empty() {
            reader.read_audio_tracks()?
        } else {
            Vec::new()
        };
        if tracks.len() + decoded.len() != h.audio_tracks {
            return Err("Cannot preserve all source audio tracks".into());
        }
        if ext == "mkv" {
            matroska(out, reader, &video, s, stats, &tracks, decoded, cancel)?;
        } else {
            let mut writer = Mp4Writer::create_with_file(
                output,
                out.try_clone().map_err(|e| e.to_string())?,
                h.width as u32,
                h.height as u32,
                h.fps.0.div_ceil(h.fps.1),
                &Default::default(),
                &[],
            )?;
            writer.set_yolo(memory_budget::shared_system_policy().mode.is_yolo())?;
            writer.set_brand(if ext == "mov" {
                Mp4Brand::QuickTime
            } else {
                Mp4Brand::Isom
            });
            writer.set_color_info(
                h.color.primaries,
                h.color.transfer_characteristics,
                h.color.matrix_coefficients,
                h.color.full_range,
            );
            writer.set_video_codec(
                video.codec,
                if video.encoder.is_some() {
                    *b"hvcC"
                } else {
                    [0; 4]
                },
                video.config.clone(),
            );
            writer.set_video_sample_depth(video.entry().dimensions.2);
            if let Some(profile) = &h.icc_profile {
                writer.set_color_icc(profile.clone());
            }
            writer.set_picture_rate(h.fps.0, h.fps.1)?;
            video.frames(reader, s, stats, cancel, |_, bytes| {
                writer.write_video_sample(bytes, true)
            })?;
            if let Some(times) = h.presentation_ns() {
                let durations = durations_ns(times, h.frame_count)?;
                let mut tick = 1_000_000;
                for &span in &durations {
                    let mut rem = span;
                    while rem != 0 {
                        (tick, rem) = (rem, tick % rem);
                    }
                }
                let ticks = durations
                    .iter()
                    .map(|n| {
                        u32::try_from(n / tick).map_err(|_| "Video interval exceeds media clock")
                    })
                    .collect::<Result<Vec<u32>, _>>()?;
                writer.set_picture_rate((1_000_000_000 / tick) as u32, ticks[0])?;
                writer.set_video_durations(&ticks)?;
            }
            let delay = tracks.iter().map(|t| t.video_delay_ms).max().unwrap_or(0);
            writer.set_video_delay_ms(delay)?;
            for t in tracks {
                let id = writer.add_audio(t.spec);
                writer.set_audio_media_start(id, t.media_start)?;
                writer.set_audio_lead_ms(
                    id,
                    (delay - t.video_delay_ms)
                        .checked_add(t.audio_delay_ms)
                        .ok_or("Audio delay overflow")?,
                );
                if t.samples.len() != t.durations.len() {
                    return Err("Audio timing count mismatch".into());
                }
                for (sample, duration) in t.samples.iter().zip(t.durations) {
                    check(cancel)?;
                    writer.write_audio_sample_with_duration(id, sample, duration)?;
                }
            }
            scope_movie::write_sound(&mut writer, &decoded, cancel)?;
            check(cancel)?;
            writer.finish()?;
        }
    }
    Ok(
        json!({"format":"video","container":ext,"codec":std::str::from_utf8(&video.codec).unwrap(),
        "width":h.width,"height":h.height,"frames":h.frame_count,"bit_depth":video.depth,
        "primaries":h.color.primaries,"transfer":h.color.transfer_characteristics,"hdr":h.color.is_hdr(),
        "alpha":video.encoder.is_none(),"audio_tracks":h.audio_tracks,"audio_preserved":h.audio_tracks>0,
        "fps":h.fps}),
    )
}

fn durations_ns(times: &[u64], count: usize) -> R<Vec<u64>> {
    if times.len() != count + 1 {
        return Err("Video timing count mismatch".into());
    }
    times
        .windows(2)
        .map(|p| {
            p[1].checked_sub(p[0])
                .filter(|n| *n > 0)
                .ok_or_else(|| "Non-increasing video timing".into())
        })
        .collect()
}

fn matroska(
    out: &File,
    reader: &mut PrecisionVideoReader,
    video: &Video,
    s: &Settings,
    stats: &mut Stats,
    tracks: &[footage::CompressedAudioTrack],
    decoded: Vec<crate::audio_mastering::Soundtrack>,
    cancel: Cancel<'_>,
) -> R<()> {
    use crate::container_recording::{
        ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
        TimedPacket,
    };
    let h = &video.header;
    let mut options = ContainerEncodeOptions::basic_default(
        RecordingContainer::Matroska,
        h.width,
        h.height,
        h.fps,
        0,
        None,
    );
    options.video_bit_depth = video.depth;
    options.color_primaries = h.color.primaries;
    options.transfer_characteristics = h.color.transfer_characteristics;
    options.matrix_coefficients = h.color.matrix_coefficients;
    options.full_range = h.color.full_range;
    options.write_colr_nclx = true;
    options.audio_codec = if tracks.is_empty() {
        RecordingAudioCodec::Pcm
    } else {
        RecordingAudioCodec::Aac
    };
    options.audio_bit_depth = if decoded.iter().all(|t| t.source_pcm_bits == Some(16)) {
        16
    } else {
        24
    };
    let meta: Vec<_> = tracks
        .iter()
        .map(|t| {
            (
                t.spec.sample_rate,
                usize::from(t.spec.channels),
                t.spec.language_iso639_2,
                t.spec.name.clone(),
            )
        })
        .chain(
            decoded
                .iter()
                .map(|t| (t.sample_rate, t.channels, t.language, t.name.clone())),
        )
        .collect();
    let mut sink = PrecisionMatroskaSink::create_with_file(
        out.try_clone().map_err(|e| e.to_string())?,
        &options,
        video.codec,
        &video.config,
        &meta,
    )?;
    let times = if let Some(times) = h.presentation_ns() {
        times.to_vec()
    } else {
        (0..=h.frame_count)
            .map(|i| (i as u128 * 1_000_000_000 * u128::from(h.fps.1) / u128::from(h.fps.0)) as u64)
            .collect()
    };
    let spans = durations_ns(&times, h.frame_count)?;
    let delay = tracks.iter().map(|t| t.video_delay_ms).max().unwrap_or(0);
    // Merge the packet clocks in presentation order. Each audio cursor
    // holds just its next packet, even for long movies with multiple tracks.
    use std::cmp::Reverse;
    let mut next = std::collections::BinaryHeap::new();
    for (index, t) in tracks.iter().enumerate() {
        if t.samples.is_empty() || t.samples.len() != t.durations.len() || t.spec.sample_rate == 0 {
            return Err("Audio timing count mismatch".into());
        }
        if t.media_start != 0 {
            return Err("Use MOV or MP4 to retain the source audio edit list".into());
        }
        let start = (delay - t.video_delay_ms)
            .checked_add(t.audio_delay_ms)
            .and_then(|n| n.checked_mul(1_000_000))
            .ok_or("Audio delay overflow")?;
        next.push(Reverse((start, index, 0usize, 0u64)));
    }
    for (index, t) in decoded.iter().enumerate() {
        if t.channels == 0
            || t.sample_rate == 0
            || t.samples.is_empty()
            || t.samples.len() % t.channels != 0
        {
            return Err("Invalid soundtrack geometry".into());
        }
        next.push(Reverse((0, index, 0, 0)));
    }
    let mut sound_until = |sink: &mut PrecisionMatroskaSink, limit: u64| -> R<()> {
        while let Some(&Reverse((pts_ns, index, pos, ticks))) = next.peek() {
            if pts_ns > limit {
                break;
            }
            check(cancel)?;
            next.pop();
            let pcm;
            let (data, rate, count, end, more) = if let Some(t) = tracks.get(index) {
                (
                    t.samples[pos].as_slice(),
                    t.spec.sample_rate,
                    u64::from(t.durations[pos]),
                    pos + 1,
                    pos + 1 < t.samples.len(),
                )
            } else {
                let t = &decoded[index];
                let end = (pos + 1024 * t.channels).min(t.samples.len());
                pcm = crate::container_recording::pcm_le_packet(
                    &t.samples[pos..end],
                    options.audio_bit_depth,
                );
                (
                    pcm.as_slice(),
                    t.sample_rate,
                    ((end - pos) / t.channels) as u64,
                    end,
                    end < t.samples.len(),
                )
            };
            // Subtract absolute times so fractional sample periods do not
            // accumulate an error across many packets.
            let timestamp = |n: u64| u128::from(n) * 1_000_000_000 / u128::from(rate);
            let elapsed = ticks.checked_add(count).ok_or("Audio length overflow")?;
            let duration_ns = u64::try_from(timestamp(elapsed) - timestamp(ticks))
                .map_err(|_| "Audio interval overflow")?;
            sink.write_audio_packet(
                index,
                TimedPacket {
                    data,
                    pts_ns,
                    duration_ns,
                    keyframe: true,
                },
            )?;
            if more {
                let pts = pts_ns
                    .checked_add(duration_ns)
                    .ok_or("Audio timestamp overflow")?;
                next.push(Reverse((pts, index, end, elapsed)));
            }
        }
        Ok(())
    };
    let offset = delay.checked_mul(1_000_000).ok_or("Video delay overflow")?;
    video.frames(reader, s, stats, cancel, |i, bytes| {
        let pts_ns = (times[i] - times[0])
            .checked_add(offset)
            .ok_or("Video timestamp overflow")?;
        sound_until(&mut sink, pts_ns)?;
        sink.write_video_packet(TimedPacket {
            data: bytes,
            pts_ns,
            duration_ns: spans[i],
            keyframe: true,
        })
    })?;
    sound_until(&mut sink, u64::MAX)?;
    check(cancel)?;
    sink.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_effect_bitfield_photo_preserves_ten_bit_colour_and_coverage() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bloom-bitmap");
        let source = data.path.join("light.bmp");
        let output = data.path.join("light.png");
        let mut bmp = vec![0u8; 70];
        bmp[..2].copy_from_slice(b"BM");
        for (at, value) in [
            (2, 82u32),
            (10, 70),
            (14, 56),
            (18, 3),
            (22, 1),
            (26, 1 | 32 << 16),
            (30, 3),
            (34, 12),
            (54, 1023 << 20),
            (58, 1023 << 10),
            (62, 1023),
            (66, 3 << 30),
        ] {
            bmp[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (alpha, red, green) in [(0u32, 800, 10), (3, 1023, 11), (1, 0, 12)] {
            bmp.extend((alpha << 30 | red << 20 | green << 10).to_le_bytes());
        }
        fs::write(&source, bmp).unwrap();
        operation(
            &json!({"source":source,"output":output,"tint":"#ff0000","workers":1}),
            None,
        )
        .unwrap();
        let (frame, _) =
            color_scopes::decode_still_picture(&output, &fs::read(&output).unwrap(), true).unwrap();
        assert_eq!(frame.depth, 16);
        assert_eq!(frame.alpha.unwrap(), [0, 65535, 21845]);
        assert_eq!(
            frame.green,
            [10u32, 11, 12].map(|v| ((v * 65535 + 511) / 1023) as u16)
        );
        assert!(frame.red[2] > 0);
    }

    #[test]
    fn bloom_effect_keeps_all_alpha_bits_and_the_hdr_transfer_in_png() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bloom-alpha");
        let source = data.path.join("light.png");
        let output = data.path.join("bloom.png");
        let values = [
            [65535, 65535, 65535, 0],
            [12345, 11111, 10101, 1],
            [55001, 50001, 45678, 32321],
            [15322, 14561, 12345, 65535],
        ];
        let png = color_scopes::encode_samples16_png(4, 1, |i| values[i], true, Some(9), Some(16))
            .unwrap();
        fs::write(&source, png).unwrap();
        let request =
            json!({"source":source,"output":output,"radius":2,"tint":"#FF0000","workers":2});
        operation(&request, None).unwrap();
        let (frame, _) =
            color_scopes::decode_still_picture(&output, &fs::read(&output).unwrap(), true).unwrap();
        assert_eq!(
            (frame.primaries, frame.transfer, frame.depth),
            (Some(9), Some(16), 16)
        );
        assert_eq!(frame.alpha.unwrap(), values.map(|p| p[3]));
        assert_eq!(frame.green, values.map(|p| p[1]));
        assert_eq!(frame.blue, values.map(|p| p[2]));
        assert_eq!(frame.red[0], 65535);
        assert!(frame.red[3] > values[3][0]);
        let ppm = data.path.join("loss.ppm");
        assert!(operation(&json!({"source":source,"output":ppm}), None).is_err());
        assert!(!ppm.exists());
    }

    #[test]
    fn bloom_effect_png_movie_uses_embedded_hdr_when_the_track_has_no_colour_tag() {
        use crate::media_pipeline::mp4;
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bloom-png-movie");
        let source = data.path.join("frames.mov");
        let output = data.path.join("light.mov");
        let sample = color_scopes::encode_samples16_png(
            24,
            16,
            |i| {
                if i == 120 {
                    [53000, 42000, 41000, 41001]
                } else {
                    [5001, 5002, 5003, 65535]
                }
            },
            true,
            Some(9),
            Some(16),
        )
        .unwrap();
        let mut writer = Mp4Writer::create(&source, 24, 16, 24, &Default::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"png ", [0; 4], Vec::new());
        writer.set_video_sample_depth(64);
        for _ in 0..2 {
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
        assert_eq!(mp4::read_tracks(&source).unwrap()[0].color_nclx, None);
        let report = operation(
            &json!({"source":source,"output":output,"workers":2,"threshold":1.0,
                "softness":0.0,"radius":3,"tint":"#ff0000"}),
            None,
        )
        .unwrap();
        assert_eq!(report["bloom_effect"]["highlight_pixels"], 2);
        let video = mp4::read_tracks(&output).unwrap().remove(0);
        assert_eq!(video.color_nclx, Some((9, 16, 0, true)));
        let mut reader = PrecisionVideoReader::open(&output, 1).unwrap();
        let pic = decode(&mut reader, 1).unwrap();
        assert_eq!(pic.alpha().unwrap()[120], 41001);
        assert_eq!(pic.pixels()[120].g, 42000);
        assert!(pic.pixels()[121].r > 5001);
    }

    #[test]
    fn bloom_effect_cancelled_after_encoding_and_publication_race_leave_no_partial_output() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bloom-cancel");
        let source = data.path.join("source.ppm");
        let output = data.path.join("out.png");
        fs::write(&source, b"P6\n2 1\n255\n\xff\xff\xff\0\0\0").unwrap();
        let request = json!({"source":source,"output":output,"workers":1});
        let staged = || {
            fs::read_dir(&data.path).unwrap().flatten().any(|p| {
                p.path() != source && p.path() != output && p.metadata().unwrap().len() > 0
            })
        };
        let err = process(&request, &staged).unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(!staged() && !output.exists());

        let err = process(&request, &|| {
            if staged() && !output.exists() {
                fs::write(&output, b"existing picture").unwrap();
            }
            false
        })
        .unwrap_err();
        assert!(err.contains("publish"), "{err}");
        assert_eq!(fs::read(&output).unwrap(), b"existing picture");
        assert!(!staged());
        let err = crate::engine_cli::operation_cancellable(
            "bloom_effect",
            &request.to_string(),
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(fs::read(&output).unwrap(), b"existing picture");
    }
}
