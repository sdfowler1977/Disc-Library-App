//! Bounded decode, parallel projection and ordered movie publication.
use super::*;
use crate::footage::{PrecisionFrame, PrecisionHeader, PrecisionVideoReader};
use crate::media_pipeline::{
    color, compute,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::MediaTags,
};
use std::{
    fs::{self, File},
    io::Write,
    sync::Mutex,
};

pub(super) fn duration(h: &PrecisionHeader) -> f64 {
    h.presentation_ns().and_then(|ts| ts.last()).map_or_else(
        || h.frame_count as f64 * f64::from(h.fps.1) / f64::from(h.fps.0),
        |&ns| ns as f64 / 1e9,
    )
}

fn source_index(h: &PrecisionHeader, seconds: f64) -> usize {
    let idx = if let Some(times) = h.presentation_ns() {
        let ns = (seconds * 1e9).round() as u64;
        times.partition_point(|&t| t <= ns).saturating_sub(1)
    } else {
        (seconds * f64::from(h.fps.0) / f64::from(h.fps.1) + 1e-9).floor() as usize
    };
    idx.min(h.frame_count - 1)
}

fn rate(value: f64, source: (u32, u32)) -> Result<(u32, u32), String> {
    if value == 0.0 {
        return Ok(source);
    }
    if value > f64::from(u32::MAX) {
        return Err("Frame rate exceeds the movie clock".into());
    }
    let scale = (f64::from(u32::MAX) / value.max(1.0)).floor() as u32;
    // Prefer exact common fractional rates and compact decimal clocks.
    for den in [1, 1001, 10, 100, 1000, 10000, 100000, 1000000, scale] {
        let ticks = value * f64::from(den);
        if ticks.round() >= 1.0
            && ticks.round() <= f64::from(u32::MAX)
            && ((ticks - ticks.round()).abs() < 1e-8 || den == scale)
        {
            return Ok((ticks.round() as u32, den));
        }
    }
    Err("Frame rate is too small for the movie clock".into())
}

fn graphic(settings: &Settings) -> Result<(Option<overlay::Overlay>, BudgetLease), String> {
    let mut bytes = Vec::new();
    let mut pixels = 0;
    let mut lease = BudgetLease::empty();
    if !settings.overlay_image.trim().is_empty() {
        let mut file = File::open(settings.overlay_image.trim())
            .map_err(|e| format!("Cannot read overlay: {e}"))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        lease = reserve(len.saturating_mul(4))?;
        bytes = zeroed(usize::try_from(len).map_err(|_| "Image file too large")?)?;
        std::io::Read::read_exact(&mut file, &mut bytes).map_err(|e| e.to_string())?;
        let (w, h) = if bytes.starts_with(b"\x89PNG") && bytes.len() >= 24 {
            (
                u32::from_be_bytes(bytes[16..20].try_into().unwrap()) as usize,
                u32::from_be_bytes(bytes[20..24].try_into().unwrap()) as usize,
            )
        } else {
            let (_, w, h, _, _) = image_io::ppm_header(&bytes)?;
            (w, h)
        };
        pixels = w.checked_mul(h).ok_or("Overlay dimensions overflow")?;
    } else if !settings.overlay_text.is_empty() {
        pixels = overlay::TITLE_PIXELS;
    }
    let raster = reserve(
        (pixels as u64)
            .checked_mul(32)
            .ok_or("Overlay dimensions overflow")?,
    )?;
    let layer = overlay::build(
        &settings.overlay_text,
        &settings.overlay_color,
        settings.overlay_yaw,
        settings.overlay_pitch,
        settings.overlay_scale,
        settings.overlay_opacity,
        (!settings.overlay_image.trim().is_empty()).then_some(bytes.as_slice()),
    )?;
    drop(bytes);
    drop(lease);
    Ok((layer, raster))
}

/// Reserve the presentation index before opening the decoder. The MP4 reader
/// materializes sample tables and sorts display times. HEVC can additionally
/// retain a whole group of pictures while decoding a non-sync sample.
pub(super) fn index_budget(path: &Path, decode: bool) -> Result<BudgetLease, String> {
    let tracks = match mp4::read_tracks_budgeted(path, false) {
        Ok(t) => t,
        Err(e) if e == "Not an MP4 file" => return Ok(BudgetLease::empty()),
        Err(e) => return Err(e),
    };
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The source contains no video")?;
    // PTS / decode pairs, sort scratch, display-to-decode and inverse maps,
    // and both copies of the presentation clock.
    let mut bytes = tracks
        .reserved_bytes()
        .saturating_add((video.sizes.len() as u64).saturating_mul(128));
    if decode {
        let mut largest = u64::from(video.sizes.iter().copied().max().unwrap_or(0));
        if matches!(video.codec.as_str(), "hvc1" | "hev1") {
            let decoded = u64::from(video.width) * u64::from(video.height) * 8;
            let mut group = 0u64;
            for (i, &size) in video.sizes.iter().enumerate() {
                if video.sync_samples.binary_search(&(i as u32 + 1)).is_ok() {
                    group = 0;
                }
                group = group
                    .saturating_add(decoded)
                    .saturating_add(u64::from(size));
                largest = largest.max(group);
            }
        }
        bytes = bytes.saturating_add(largest);
    }
    drop(tracks);
    reserve(bytes)
}

// Per-frame workspace includes the precision decoder, its two cached frames,
// RGB conversion, codec reference surfaces, sample buffers and PNG assembly.
// Only input/output RGB and one horizon grid are replicated per in-flight frame.
fn batch_budget(
    h: &PrecisionHeader,
    output: u64,
    wanted: usize,
    stabilize: bool,
    source_len: u64,
) -> Result<(BudgetLease, usize), String> {
    let input = (h.width as u64)
        .checked_mul(h.height as u64)
        .ok_or("Source dimensions overflow")?;
    let fixed = input
        .saturating_mul(64)
        .saturating_add(output.saturating_mul(48))
        .saturating_add(256 * 1024) // PNG blocks and codec scratch
        .saturating_add(if stabilize { 128 * 64 * 8 } else { 0 })
        .saturating_add(if h.supports_streaming {
            0
        } else {
            input
                .saturating_mul(h.frame_count as u64)
                .saturating_mul(16)
                .saturating_add(source_len.saturating_mul(2))
                .saturating_add(h.estimated_audio_bytes.saturating_mul(2))
        });
    // The luma grid, reference rays and candidate scores are temporary
    // for each parallel measurement.
    let per = input
        .saturating_add(output)
        .saturating_mul(3)
        .saturating_add(if stabilize {
            128 * 64 * 48 + 32 * 1024
        } else {
            0
        });
    let mut n = wanted;
    loop {
        let bytes = fixed
            .checked_add(per.saturating_mul(n as u64))
            .ok_or("Render size overflow")?;
        match reserve(bytes) {
            Ok(lease) => return Ok((lease, n)),
            Err(_) if n > 1 => n = n.div_ceil(2),
            Err(e) => return Err(e),
        }
    }
}

struct Frame {
    rgb: Vec<u8>,
    view: View,
    correction: f64,
}

struct Render<'a> {
    mapping: &'a metadata::Mapping,
    settings: &'a Settings,
    source_width: usize,
    input: [EyeRect; 2],
    output: [EyeRect; 2],
    width: usize,
    height: usize,
    flat: bool,
    graphic: Option<&'a overlay::Overlay>,
}

impl Render<'_> {
    fn sample(&self, rgb: &[u8], eye: EyeRect, u: f64, v: f64, pixel: &mut [u8]) {
        let wrap = self.mapping.wraps();
        let sx = u * eye.width as f64 - 0.5;
        let sy = v * eye.height as f64 - 0.5;
        let column = |x: isize| {
            if wrap {
                x.rem_euclid(eye.width as isize) as usize
            } else {
                x.clamp(0, eye.width as isize - 1) as usize
            }
        };
        let row = |y: isize| y.clamp(0, eye.height as isize - 1) as usize;
        let (x, y) = (sx.floor() as isize, sy.floor() as isize);
        let (fx, fy) = (sx - sx.floor(), sy - sy.floor());
        let offset = |x, y| ((eye.y + row(y)) * self.source_width + eye.x + column(x)) * 3;
        let (a, b, c, d) = (
            offset(x, y),
            offset(x + 1, y),
            offset(x, y + 1),
            offset(x + 1, y + 1),
        );
        for i in 0..3 {
            let top = f64::from(rgb[a + i]) * (1.0 - fx) + f64::from(rgb[b + i]) * fx;
            let bottom = f64::from(rgb[c + i]) * (1.0 - fx) + f64::from(rgb[d + i]) * fx;
            pixel[i] = (top * (1.0 - fy) + bottom * fy).round() as u8;
        }
    }

    fn stripe(&self, frame: &Frame, first: usize, rows: &mut [u8]) {
        for (j, line) in rows.chunks_exact_mut(self.width * 3).enumerate() {
            let y = first + j;
            for right in [false, true] {
                if right && (self.flat || !self.settings.stereo.is_stereo()) {
                    break;
                }
                let eye = self.input[right as usize];
                let rect = self.output[right as usize];
                if y < rect.y || y >= rect.y + rect.height {
                    continue;
                }
                let v = ((y - rect.y) as f64 + 0.5) / rect.height as f64;
                for x in rect.x..rect.x + rect.width {
                    let u = ((x - rect.x) as f64 + 0.5) / rect.width as f64;
                    let ray = if self.flat {
                        frame.view.ray(x, y, self.width, self.height)
                    } else if matches!(
                        self.settings.projection,
                        Projection::Cubemap | Projection::Mesh
                    ) {
                        projection::cube_direction(u, v)
                    } else {
                        let (yaw, pitch) = self.settings.projection.angle(u, v);
                        projection::direction(yaw, pitch)
                    };
                    let direction = if frame.correction == 0.0 {
                        ray
                    } else {
                        projection::rotate_roll(ray, frame.correction)
                    };
                    let pixel = &mut line[x * 3..x * 3 + 3];
                    if let Some((su, sv)) =
                        self.mapping.point(direction, right, eye.width, eye.height)
                    {
                        self.sample(&frame.rgb, eye, su, sv, pixel);
                    }
                    if !self.flat {
                        if let Some(layer) = self.graphic {
                            layer.blend(ray, pixel);
                        }
                    }
                }
            }
        }
        if self.flat {
            if let Some(layer) = self.graphic {
                overlay::composite(rows, self.width, self.height, first, frame.view, layer);
            }
        }
    }

    fn batch(&self, frames: &[Frame], workers: usize) -> Result<(Vec<Vec<u8>>, usize), String> {
        let mut pictures = (0..frames.len())
            .map(|_| zeroed(self.width * self.height * 3))
            .collect::<Result<Vec<Vec<u8>>, _>>()?;
        // Split short batches (including stills) into independent row bands.
        // Each task owns a disjoint slice. Assembly always follows source time.
        let bands = workers.div_ceil(frames.len()).min(self.height);
        let lines = self.height.div_ceil(bands);
        let mut tasks = Vec::new();
        for (picture, frame) in pictures.iter_mut().zip(frames) {
            for (i, rows) in picture.chunks_mut(lines * self.width * 3).enumerate() {
                tasks.push((frame, i * lines, Mutex::new(rows)));
            }
        }
        let slots = workers.min(tasks.len());
        let actual = compute::parallel_for_measured(slots, |worker| {
            for idx in (worker..tasks.len()).step_by(slots) {
                let (frame, first, band) = &tasks[idx];
                self.stripe(frame, *first, &mut band.lock().unwrap());
            }
        });
        drop(tasks);
        Ok((pictures, actual))
    }
}

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct Movie {
    writer: Mp4Writer,
    encoder: RealH264Encoder,
    topology: compute::ComputeTopology,
    width: usize,
    height: usize,
    fps: (u32, u32),
}

impl Movie {
    fn push(&mut self, index: usize, rgb: &[u8]) -> Result<(), String> {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, self.width, self.height)?;
        let pts =
            (index as u128 * 1_000_000 * u128::from(self.fps.1) / u128::from(self.fps.0)) as u64;
        let (sample, _) = self
            .encoder
            .encode_yuv420p(&self.topology, &y, &u, &v, pts, index == 0);
        self.writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
    }
}

fn audio(
    writer: &mut Mp4Writer,
    reader: &mut PrecisionVideoReader,
    path: &Path,
    start: f64,
    end: f64,
) -> Result<(), String> {
    use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
    if reader.header().audio_tracks == 0 {
        return Ok(());
    }
    // Preserve AAC packet bytes, channel configuration, declared order and
    // clock. Trim the first packet via an edit and the last via its duration.
    let tracks = match mp4::read_tracks_budgeted(path, false) {
        Ok(tracks) => Some(tracks),
        Err(error) if error == "Not an MP4 file" => None,
        Err(error) => return Err(error),
    };
    if let Some(tracks) = tracks {
        let sounds: Vec<_> = tracks.tracks().iter().filter(|t| t.is_audio()).collect();
        if !sounds.is_empty()
            && sounds.iter().all(|t| {
                t.codec == "mp4a" && t.timescale > 0 && t.sizes.len() == t.sample_durations.len()
            })
        {
            let mut file = File::open(path).map_err(|e| e.to_string())?;
            for t in sounds {
                if t.sizes.is_empty() {
                    continue;
                }
                let (rate, ch) =
                    crate::media_pipeline::aac_lc::validate_aac_lc_config(t.aac_config())?;
                if rate != t.timescale {
                    return Err("Unexpected audio sample clock".into());
                }
                let origin = t.start_delay_ms as f64 / 1000.0;
                if origin >= end {
                    continue;
                }
                let ticks = |s: f64| {
                    t.media_start
                        .saturating_add(((s - origin).max(0.0) * f64::from(rate)).round() as u64)
                };
                let (lo, hi) = (ticks(start), ticks(end));
                let mut tick = 0u64;
                let mut track = None;
                let _packet = reserve(u64::from(t.sizes.iter().copied().max().unwrap_or(0)) * 2)?;
                for (i, &delta) in t.sample_durations.iter().enumerate() {
                    let next = tick + u64::from(delta);
                    if tick >= hi {
                        break;
                    }
                    if next > lo && hi > lo {
                        let idx = match track {
                            Some(idx) => idx,
                            None => {
                                let idx = writer.add_audio(AudioTrackSpec::aac(
                                    &t.name,
                                    t.language,
                                    rate,
                                    ch,
                                    t.audio_specific_config,
                                ));
                                writer.set_audio_media_start(idx, lo - tick)?;
                                writer.set_audio_lead_ms(
                                    idx,
                                    ((origin - start).max(0.0) * 1000.0).round() as u64,
                                );
                                track = Some(idx);
                                idx
                            }
                        };
                        let mut sample = mp4::read_sample(&mut file, t, i)?;
                        mp4::clean_aac_sample(&mut sample)?;
                        writer.write_audio_sample_with_duration(
                            idx,
                            &sample,
                            (next.min(hi) - tick) as u32,
                        )?;
                    }
                    tick = next;
                }
            }
            return Ok(());
        }
    }
    // Other formats decode one track at a time under a preflight lease.
    for i in 0..reader.header().audio_tracks {
        let peak = reader.header().audio_track_decode_peak_bytes[i].saturating_mul(2);
        let _lease = reserve(peak)?;
        let limit = (!crate::memory_budget::shared_mode().is_yolo()).then_some(peak);
        let (sound, _) = reader.read_audio_track(i, limit)?;
        if !matches!(sound.channels, 1 | 2 | 6) || sound.sample_rate == 0 {
            return Err("Unsupported soundtrack layout".into());
        }
        let index = |s: f64| {
            ((s * f64::from(sound.sample_rate)).round() as usize)
                .min(sound.samples.len() / sound.channels)
                * sound.channels
        };
        let samples = &sound.samples[index(start)..index(end)];
        if samples.is_empty() {
            continue;
        }
        let rate = match sound.sample_rate {
            32000 | 44100 | 48000 | 64000 | 88200 | 96000 => sound.sample_rate,
            _ => 48000,
        };
        let enc = AacEncoder::new(rate, sound.channels as u16, 64 * sound.channels as u32);
        let track = writer.add_audio(AudioTrackSpec::aac(
            &sound.name,
            sound.language,
            rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        let mut stream = AacPcmStream::new(enc);
        for chunk in samples.chunks(sound.channels * 1024) {
            let mut pcm: Vec<_> = chunk
                .iter()
                .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect();
            if rate != sound.sample_rate {
                pcm = crate::media_pipeline::aac::resample_pcm_i16(
                    &pcm,
                    sound.channels,
                    sound.sample_rate,
                    rate,
                );
            }
            for sample in stream.push(&pcm) {
                writer.write_audio_sample_with_duration(
                    track,
                    &sample.data,
                    sample.samples_per_channel as u32,
                )?;
            }
        }
        for sample in stream.finish() {
            writer.write_audio_sample_with_duration(
                track,
                &sample.data,
                sample.samples_per_channel as u32,
            )?;
        }
    }
    Ok(())
}

pub(super) fn render(options: &Options, shape: Shape) -> Result<Value, String> {
    let settings = &options.settings;
    let source = Path::new(&options.source_path);
    let mapping = metadata::read(source)
        .map_err(|e| format!("spherical_video: cannot read {}: {e}", source.display()))?
        .unwrap_or_else(|| settings.fallback());
    let index_lease = index_budget(source, true)?;
    let probe = crate::footage::probe_precision_header(source)?;
    let flat = matches!(shape, Shape::Still | Shape::Preview | Shape::Reframe);
    let still = matches!(shape, Shape::Still);
    let (suffix, extension) = match shape {
        Shape::Still => ("-still", "png"),
        Shape::Preview => ("-preview", "mp4"),
        Shape::Reframe => ("-reframed", "mp4"),
        Shape::Stabilize => ("-stabilized", "mp4"),
        Shape::Convert => ("-converted", "mp4"),
    };
    let path = output_path(options, suffix, extension);
    if !path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(extension))
    {
        return Err(format!("Output must be a {extension} file"));
    }
    if path.exists()
        && path.canonicalize().map_err(|e| e.to_string())?
            == source.canonicalize().map_err(|e| e.to_string())?
    {
        return Err("The output would overwrite the source".into());
    }
    let width = if settings.width == 0 {
        probe.width
    } else {
        settings.width as usize
    };
    let height = if settings.height == 0 {
        probe.height
    } else {
        settings.height as usize
    };
    if probe.fps.0 == 0 || probe.fps.1 == 0 {
        return Err("Invalid source clock".into());
    }
    if width == 0 || height == 0 || probe.width == 0 || probe.height == 0 {
        return Err("Empty video dimensions".into());
    }
    if !still {
        check_size("width", width as u64)?;
        check_size("height", height as u64)?;
    }
    let pixels = width.checked_mul(height).ok_or("Output size overflow")?;
    let fps = if still {
        probe.fps
    } else {
        rate(settings.fps, probe.fps)?
    };
    let bitrate = if still {
        0
    } else if settings.bitrate_kbps == 0 {
        // Proportional target shared with the slate renderer, 1/4 bit per pixel per frame.
        u32::try_from((pixels as u128 * u128::from(fps.0) / (4000 * u128::from(fps.1))).max(1))
            .map_err(|_| "Automatic bitrate exceeds the encoder range")?
    } else {
        settings.bitrate_kbps as u32
    };
    let (layer, _layer_budget) = graphic(settings)?;
    let pool = compute::pool_workers();
    let workers = if settings.workers == 0 {
        pool
    } else {
        (settings.workers as usize).min(pool)
    };
    let wanted = if still {
        1
    } else {
        workers.min(probe.frame_count.max(1))
    };
    let (budget, batch) = batch_budget(
        &probe,
        pixels as u64,
        wanted,
        matches!(shape, Shape::Stabilize),
        fs::metadata(source).map_err(|e| e.to_string())?.len(),
    )?;
    drop(probe);
    let mut reader = PrecisionVideoReader::open(source, 2)?;
    let h = reader.header();
    if h.frame_count == 0 || h.fps.0 == 0 || h.fps.1 == 0 {
        return Err("Empty video timeline".into());
    }
    let start = settings.start_seconds;
    let total = duration(h);
    if start >= total {
        return Err("start_seconds is beyond the source".into());
    }
    let end = if settings.duration_seconds == 0.0 {
        total
    } else {
        (start + settings.duration_seconds).min(total)
    };
    let count = if still {
        1
    } else if start == 0.0 && end == total && settings.fps == 0.0 {
        h.frame_count
    } else {
        ((end - start) * f64::from(fps.0) / f64::from(fps.1))
            .round()
            .max(1.0) as usize
    };
    if count > u32::MAX as usize {
        return Err("Frame count exceeds the MP4 sample table".into());
    }
    let layout = mapping.layout;
    let input = [false, true].map(|right| {
        EyeRect::of(
            h.width,
            h.height,
            if mapping.meshes.len() == 2 {
                StereoLayout::Monoscopic
            } else {
                layout.stereo
            },
            layout.stereo_half,
            right ^ layout.swapped_eyes,
        )
    });
    if input[0].width == 0
        || input[0].height == 0
        || mapping.padding as u64 * 6 >= input[0].width as u64
        || mapping.padding as u64 * 4 >= input[0].height as u64
    {
        return Err("Invalid eye dimensions or cubemap padding".into());
    }
    let output = [false, true].map(|right| {
        EyeRect::of(
            width,
            height,
            if flat {
                StereoLayout::Monoscopic
            } else {
                settings.stereo
            },
            settings.stereo_half_size,
            right ^ settings.swapped_eyes,
        )
    });
    let scene = Render {
        mapping: &mapping,
        settings,
        source_width: h.width,
        input,
        output,
        width,
        height,
        flat,
        graphic: layer.as_ref(),
    };
    let static_view = View {
        yaw: settings.view_yaw,
        pitch: settings.view_pitch,
        roll: settings.view_roll,
        fov: settings.view_fov,
    };
    let keys = if matches!(shape, Shape::Reframe) && !settings.view_keyframes.is_empty() {
        Some(projection::view_tracks(&settings.view_keyframes)?)
    } else {
        None
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let (stage, file) = mp4::open_unique_scratch_file(&path, extension)?;
    let stage = Stage(stage);
    let mut png = None;
    let mut movie = if still {
        png = Some(file);
        None
    } else {
        let nominal = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32;
        let encoder = RealH264Encoder::new(width, height, nominal, bitrate);
        let mut writer = Mp4Writer::create_with_file(
            &stage.0,
            file,
            width as u32,
            height as u32,
            nominal,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(crate::memory_budget::shared_mode().is_yolo())?;
        writer.set_picture_rate(fps.0, fps.1)?;
        writer.set_video_config(encoder.avcc_record());
        if !flat && settings.write_metadata {
            let meta = metadata::SphericalMeta::new(
                settings.projection,
                settings.stereo,
                settings.stereo_half_size,
                settings.swapped_eyes,
            );
            writer.set_spherical_boxes(metadata::visual_boxes(&meta, width, height));
            if meta.stereo_half || meta.swapped_eyes {
                writer.set_xmp(metadata::build_xmp(&meta).into_bytes());
            }
        }
        Some(Movie {
            writer,
            encoder,
            topology: crate::media_pipeline::active_topology(
                crate::overrides::accelerators_enabled(),
            ),
            width,
            height,
            fps,
        })
    };
    let mut level = horizon::Stabilizer::default();
    let mut measured = 0;
    for first in (0..count).step_by(batch) {
        let mut frames = Vec::with_capacity(batch);
        for idx in first..count.min(first + batch) {
            let time = start + idx as f64 * f64::from(fps.1) / f64::from(fps.0);
            let index = source_index(reader.header(), time);
            let rgb = match reader.load_frame(index)? {
                PrecisionFrame::Yuv(picture) => picture.to_rgb24(),
                PrecisionFrame::Rgb16(picture) => picture.to_rgb24(),
            };
            if rgb.len() != reader.header().width * reader.header().height * 3 {
                return Err("Decoded frame size changed".into());
            }
            let view = match &keys {
                Some((angles, field)) => {
                    projection::view_at(angles, field, time).ok_or("Invalid view keyframe track")?
                }
                None => static_view,
            };
            if !(view.fov > 0.0 && view.fov < 180.0) {
                return Err("Invalid interpolated field of view".into());
            }
            frames.push(Frame {
                rgb,
                view,
                correction: 0.0,
            });
        }
        if matches!(shape, Shape::Stabilize) {
            let eye = scene.input[0];
            let corrections = level.roll_track(
                frames.len(),
                horizon::grid_cells(eye.width, eye.height),
                settings.horizon_strength,
                settings.horizon_smoothing,
                settings.horizon_max_roll,
                |i, ray| {
                    let mut rgb = [0; 3];
                    if let Some((u, v)) = mapping.point(ray, false, eye.width, eye.height) {
                        scene.sample(&frames[i].rgb, eye, u, v, &mut rgb);
                    }
                    rgb
                },
            );
            for (frame, correction) in frames.iter_mut().zip(corrections) {
                frame.correction = correction;
            }
        }
        let (pictures, threads) = scene.batch(&frames, workers)?;
        measured = measured.max(threads);
        drop(frames);
        for (j, picture) in pictures.into_iter().enumerate() {
            if let Some(movie) = movie.as_mut() {
                movie.push(first + j, &picture)?;
            } else if let Some(file) = png.as_mut() {
                image_io::write_png(file, width, height, &picture)
                    .and_then(|_| file.flush())
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    drop(png);
    if let Some(mut movie) = movie {
        audio(&mut movie.writer, &mut reader, source, start, end)?;
        movie.writer.finish()?;
    }
    fs::rename(&stage.0, &path).map_err(|e| format!("Cannot publish {}: {e}", path.display()))?;
    let report = matches!(shape, Shape::Stabilize).then(|| {
        json!({
            "measured_max_degrees":level.peak,"final_degrees":level.last,"corrections":level.count
        })
    });
    let mut result = result_json(options, &shape, &path, width, height, fps, count, report);
    result["render_threads"] = json!(measured);
    result["batch_frames"] = json!(batch.min(count));
    result["workspace_reserved_bytes"] = json!(
        budget.reserved_bytes() + index_lease.reserved_bytes() + _layer_budget.reserved_bytes()
    );
    result["streaming_decode"] = json!(reader.is_streaming());
    if !still {
        result["bitrate_kbps"] = json!(bitrate);
    }
    Ok(result)
}
