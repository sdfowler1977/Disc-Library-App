//! File-backed time remapping. Source time is measured in seconds, and the
//! same duration curve drives picture selection and every soundtrack.
use super::{active_topology, media_rate, media_source, output_samples, parallel_map, save};
use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;
use crate::time_remap::{
    render_samples, sample_frames, Colour, Direction, FrameSample, Interpolation, MotionSettings,
    Picture, RampLayout, RampSegment, RampShape, SpeedProfile, SpeedRamp,
};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Map, Value};

struct Options {
    speed: f64,
    points: Vec<(f64, f64)>,
    method: Interpolation,
    refinements: Option<u32>,
    search_radius: Option<u32>,
    window_radius: Option<u32>,
    format: Option<AudioFormat>,
}

/// Check saved settings and pipeline steps without opening a source or
/// inventing a duration. Only actual execution can check the final timestamp.
pub(crate) fn validate_remap_options(fields: &Map<String, Value>) -> Result<(), String> {
    Options::parse(fields).map(|_| ())
}

impl Options {
    fn parse(fields: &Map<String, Value>) -> Result<Self, String> {
        for key in fields.keys() {
            match key.as_str() {
                "source" | "output" | "speed" | "speed_points" | "interpolation"
                | "refinements" | "search_radius" | "window_radius" | "media" | "format"
                | "bitrate_kbps" => {}
                _ => return Err(format!("Unknown time_remap field {key:?}")),
            }
        }
        let uint = |key: &str| {
            fields
                .get(key)
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| format!("Invalid {key}"))
                })
                .transpose()
        };
        uint("bitrate_kbps")?;
        if fields.get("media").is_some_and(|value| !value.is_boolean()) {
            return Err("Invalid media".into());
        }
        let format = match fields.get("format") {
            Some(value) => AudioFormat::parse_option(value.as_str().ok_or("Invalid format")?)?,
            None => None,
        };
        let method = match fields.get("interpolation").map(Value::as_str) {
            None | Some(Some("motion")) => Interpolation::Motion,
            Some(Some("blend")) => Interpolation::Blend,
            _ => return Err("Unknown interpolation method".into()),
        };
        let speed = fields
            .get("speed")
            .map_or(Some(1.0), Value::as_f64)
            .filter(|v| v.is_finite())
            .ok_or("Invalid speed")?;
        if speed <= 0.0 {
            return Err("speed must be positive".into());
        }
        let mut points = Vec::new();
        if let Some(value) = fields.get("speed_points") {
            let rows = value.as_array().ok_or("speed_points must be an array")?;
            if rows.is_empty() {
                return Err("speed_points must not be empty".into());
            }
            for row in rows {
                let point = row.as_object().ok_or("Invalid speed point")?;
                if point.len() != 2 {
                    return Err("Invalid speed point: provide at_seconds and speed".into());
                }
                let at = row["at_seconds"]
                    .as_f64()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .ok_or("Invalid speed point: at_seconds")?;
                let ratio = row["speed"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or("Invalid speed point: speed")?;
                if points.is_empty() && at != 0.0 {
                    return Err("First speed point must start at zero".into());
                }
                if points.last().is_some_and(|&(previous, _)| at <= previous) {
                    return Err("Speed points must increase".into());
                }
                points.push((at, ratio));
            }
        }
        Ok(Self {
            speed,
            points,
            method,
            format,
            refinements: uint("refinements")?,
            search_radius: uint("search_radius")?,
            window_radius: uint("window_radius")?,
        })
    }

    fn layout(&self, duration: f64) -> Result<RampLayout, String> {
        if self.points.is_empty() {
            return SpeedRamp::constant(duration, self.speed)
                .map(|ramp| ramp.layout())
                .map_err(|e| e.to_string());
        }
        if self.points.last().is_some_and(|&(at, _)| at >= duration) {
            return Err(
                "Invalid speed point: at_seconds must precede the end of the source".into(),
            );
        }
        let mut ramp = SpeedRamp::new();
        for (index, &(start, from)) in self.points.iter().enumerate() {
            let (end, to) = self
                .points
                .get(index + 1)
                .copied()
                .unwrap_or((duration, from));
            ramp.push(RampSegment::Play {
                start,
                end,
                direction: Direction::Forward,
                profile: SpeedProfile::Ramp {
                    from,
                    to,
                    shape: RampShape::Linear,
                },
            })
            .map_err(|e| e.to_string())?;
        }
        Ok(ramp.layout())
    }
}

fn frame_count(layout: &RampLayout, rate: f64) -> Result<usize, String> {
    let count = (layout.output_duration() * rate).ceil();
    if !count.is_finite() || count < 1.0 || count >= usize::MAX as f64 {
        return Err("Output duration overflow".into());
    }
    Ok(count as usize)
}

fn soundtrack(mut input: Soundtrack, layout: &RampLayout) -> Result<Soundtrack, String> {
    let rate = f64::from(input.sample_rate);
    let frames = frame_count(layout, rate)?;
    if input.channels == 0 {
        return Err("Empty soundtrack".into());
    }
    let last = input.frames().checked_sub(1).ok_or("Empty soundtrack")?;
    let bytes = frames
        .checked_mul(input.channels)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or("Audio duration overflow")?;
    let topology = active_topology(false);
    if !topology.memory.allows(bytes as u64) {
        return Err("Retimed audio exceeds the current memory budget".into());
    }
    let mut samples = output_samples(frames, input.channels)?;
    // The shared pool takes immutable task handles. Each worker owns one
    // disjoint output slice and acquires it once, outside the sample loop.
    let block = frames.div_ceil(topology.active_workers(frames));
    let slices: Vec<_> = samples
        .chunks_mut(block * input.channels)
        .enumerate()
        .map(|(index, slice)| (index * block, std::sync::Mutex::new(slice)))
        .collect();
    let (results, _) = parallel_map(&topology, "time_remap_audio", &slices, |(start, slice)| {
        let mut output = slice.lock().map_err(|_| "Audio processing stopped")?;
        for (offset, frame) in output.chunks_exact_mut(input.channels).enumerate() {
            let moment = layout
                .source_at((start + offset) as f64 / rate)
                .ok_or("No audio source moment")?;
            let position = (moment.source_time * rate).clamp(0.0, last as f64);
            let lo = position.floor() as usize;
            let hi = (lo + 1).min(last);
            let fraction = (position - lo as f64) as f32;
            for (channel, sample) in frame.iter_mut().enumerate() {
                *sample = input.samples[lo * input.channels + channel] * (1.0 - fraction)
                    + input.samples[hi * input.channels + channel] * fraction;
            }
        }
        Ok::<_, &str>(())
    });
    for result in results {
        result?;
    }
    input.samples = samples;
    Ok(input)
}

pub(super) fn audio(x: &Value, input: Soundtrack) -> Result<Value, String> {
    let options = Options::parse(x.as_object().ok_or("Expected a JSON object")?)?;
    let layout = options.layout(input.duration())?;
    let detail = if options.points.is_empty() {
        json!({"speed":options.speed})
    } else {
        json!({"speed_points":x["speed_points"]})
    };
    save(x, &soundtrack(input, &layout)?, detail)
}

pub(super) fn video(x: &Value, path: &str) -> Result<Clip, String> {
    let options = Options::parse(x.as_object().ok_or("Expected a JSON object")?)?;
    if options
        .format
        .is_some_and(|format| format != AudioFormat::Mp4)
    {
        return Err("Time remap video output requires MP4".into());
    }
    let mut clip = media_source(path)?;
    if clip.frames.is_empty() {
        return Err("Time remap requires video".into());
    }
    let rate = media_rate(&clip)?;
    let layout = options.layout(clip.frames.len() as f64 / rate)?;
    let count = frame_count(&layout, rate)?;
    let width = u32::try_from(clip.width).map_err(|_| "Picture width overflow")?;
    let height = u32::try_from(clip.height).map_err(|_| "Picture height overflow")?;
    let pixels = clip
        .width
        .checked_mul(clip.height)
        .filter(|&n| n > 0)
        .ok_or("Invalid source dimensions")?;
    let mut topology = active_topology(false);
    // Include the decoded source, 16-bit working pictures, output and timeline.
    // Limit concurrent motion pyramids to the remaining host budget.
    let resident = pixels as u128 * (9 * clip.frames.len() as u128 + 9 * count as u128)
        + count as u128 * size_of::<FrameSample>() as u128;
    let ceiling = u128::from(topology.memory.resident_ceiling_bytes);
    if resident > ceiling {
        return Err("Retimed video exceeds the current memory budget".into());
    }
    let mut motion = MotionSettings::for_picture(width, height);
    motion.refinements = options.refinements.unwrap_or(motion.refinements);
    motion.search_radius = options.search_radius.unwrap_or(motion.search_radius);
    motion.window_radius = options.window_radius.unwrap_or(motion.window_radius);
    let samples =
        sample_frames(&layout, clip.frames.len() as u64, rate, rate).map_err(|e| e.to_string())?;
    if options.method == Interpolation::Motion && samples.iter().any(|s| s.fraction > 0.0) {
        let workers = (ceiling - resident) / (pixels as u128 * 128);
        if workers == 0 {
            return Err("Motion estimation exceeds the current memory budget".into());
        }
        topology.default_workers = topology.default_workers.min(workers as usize);
    }
    let mut pictures = Vec::with_capacity(clip.frames.len());
    for frame in std::mem::take(&mut clip.frames) {
        if frame.len() != pixels.checked_mul(3).ok_or("Picture size overflow")? {
            return Err("Invalid source frame".into());
        }
        let mut picture = Picture::new(width, height);
        for (index, rgb) in frame.chunks_exact(3).enumerate() {
            let colour = Colour::new(
                u16::from(rgb[0]) * 257,
                u16::from(rgb[1]) * 257,
                u16::from(rgb[2]) * 257,
            );
            picture.set(
                (index % clip.width) as u32,
                (index / clip.width) as u32,
                colour,
            );
        }
        pictures.push(picture);
    }
    // Each pair is measured once, regardless of how many intermediate frames
    // it contributes. The shared pool returns the groups in timeline order.
    let groups: Vec<_> = samples
        .chunk_by(|a, b| a.source_frame == b.source_frame)
        .collect();
    let (rendered, _) = parallel_map(&topology, "time_remap", &groups, |group| {
        render_samples(&pictures, group, options.method, motion)
    });
    drop(pictures);
    clip.frames
        .try_reserve_exact(samples.len())
        .map_err(|_| "Output allocation failed")?;
    for group in rendered {
        for picture in group.map_err(|e| e.to_string())? {
            let rgb = picture
                .pixels()
                .iter()
                .flat_map(|colour| {
                    [colour.r, colour.g, colour.b]
                        .map(|sample| ((u32::from(sample) * 255 + 32768) / 65535) as u8)
                })
                .collect();
            clip.frames.push(rgb);
        }
    }
    clip.audio = clip
        .audio
        .into_iter()
        .map(|track| soundtrack(track, &layout))
        .collect::<Result<_, _>>()?;
    Ok(clip)
}
