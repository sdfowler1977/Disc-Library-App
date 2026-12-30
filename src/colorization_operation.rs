//! File and presentation-timeline handling for video colorization.
use crate::color_scopes::{
    frame_resident_bytes, media, read_source, refuse_existing_destination, reserve_budget,
    stage_picture, still_source, Frame, Staged, VideoSelection, MOVIE_WRITER,
};
use crate::video_colorization::{checkpoint, Colorizer, Reference, Settings};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::AtomicBool;

type R<T> = Result<T, String>;

fn path<'a>(value: &'a Value, key: &str) -> R<&'a Path> {
    value[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(Path::new)
        .ok_or_else(|| format!("A {key} path is required"))
}

fn index(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("{key} must be a nonnegative integer within this system's range"))
}

fn settings(input: &Value) -> R<Settings> {
    let number = |key: &str| input[key].as_f64().ok_or_else(|| format!("Invalid {key}"));
    let settings = Settings {
        saturation: number("saturation")?,
        reference_strength: number("reference_strength")?,
        propagation: number("propagation")?,
        scene_threshold: number("scene_threshold")?,
        tolerance: number("tolerance")?,
        search_radius: index(input, "search_radius")?,
        patch_radius: index(input, "patch_radius")?,
        workers: index(input, "workers")?,
    };
    settings.validate()?;
    Ok(settings)
}

struct Keyframe<'a> {
    at: usize,
    path: &'a Path,
    frame: usize,
}

struct Timeline<'a> {
    source: &'a Path,
    selection: &'a str,
    keys: Vec<Keyframe<'a>>,
    // Only the active pair of guides is resident, even for a long edit.
    loaded: Vec<(usize, Reference)>,
    settings: Settings,
    colorizer: Colorizer,
}

impl<'a> Timeline<'a> {
    fn new(input: &'a Value) -> R<Self> {
        let source = path(input, "source")?;
        let settings = settings(input)?;
        let selection = input["reference_selection"]
            .as_str()
            .ok_or("Missing reference_selection")?;
        let mut keys = Vec::new();
        if input.get("reference").is_some() {
            keys.push(Keyframe {
                at: 0,
                path: path(input, "reference")?,
                frame: if input.get("reference_frame").is_some() {
                    index(input, "reference_frame")?
                } else {
                    0
                },
            });
        } else if input.get("reference_frame").is_some() {
            return Err("reference_frame requires a reference path".into());
        }
        if let Some(list) = input["references"].as_array() {
            for row in list {
                keys.push(Keyframe {
                    at: index(row, "at")?,
                    path: path(row, "path")?,
                    frame: if row.get("frame").is_some() {
                        index(row, "frame")?
                    } else {
                        0
                    },
                });
            }
        }
        keys.sort_unstable_by_key(|k| k.at);
        if let Some(pair) = keys.windows(2).find(|p| p[0].at == p[1].at) {
            return Err(format!(
                "Multiple references assigned to source frame {}",
                pair[0].at
            ));
        }
        Ok(Self {
            source,
            selection,
            keys,
            loaded: Vec::new(),
            settings,
            colorizer: Colorizer::new(settings)?,
        })
    }

    fn active(&self, frame: usize) -> Vec<(usize, f64)> {
        if self.keys.is_empty() {
            return Vec::new();
        }
        let next = self.keys.partition_point(|k| k.at <= frame);
        if next == 0 {
            return vec![(0, 1.0)];
        }
        let left = next - 1;
        let from = self.keys[left].at;
        if next == self.keys.len() || from == frame || self.selection == "previous" {
            return vec![(left, 1.0)];
        }
        let to = self.keys[next].at;
        if self.selection == "nearest" {
            return vec![(
                if frame - from <= to - frame {
                    left
                } else {
                    next
                },
                1.0,
            )];
        }
        let t = (frame - from) as f64 / (to - from) as f64;
        vec![(left, 1.0 - t), (next, t)]
    }

    fn process(&mut self, frame: &mut Frame, stop: &AtomicBool) -> R<()> {
        checkpoint(stop)?;
        let ordinal = self.colorizer.stats.frames;
        let active = self.active(ordinal);
        self.loaded
            .retain(|(i, _)| active.iter().any(|(k, _)| k == i));
        for &(i, _) in &active {
            if self.loaded.iter().any(|(k, _)| *k == i) {
                continue;
            }
            let key = &self.keys[i];
            let painted =
                read_source(key.path, VideoSelection::Frame(key.frame), true).map_err(|e| {
                    format!("Reference {} frame {}: {e}", key.path.display(), key.frame)
                })?;
            let _paint = reserve_budget(frame_resident_bytes(&painted.frame))?;
            checkpoint(stop)?;
            let original;
            let anchor = if ordinal == key.at {
                frame as &Frame
            } else {
                original = read_source(self.source, VideoSelection::Frame(key.at), true)
                    .map_err(|e| format!("Reference position {}: {e}", key.at))?;
                &original.frame
            };
            let _anchor = reserve_budget(frame_resident_bytes(anchor))?;
            let reference =
                Reference::new(anchor, &painted.frame, self.settings, stop).map_err(|e| {
                    format!("Reference {} frame {}: {e}", key.path.display(), key.frame)
                })?;
            self.loaded.push((i, reference));
        }
        let hints: Vec<_> = active
            .iter()
            .map(|&(i, w)| {
                let guide = self
                    .loaded
                    .iter()
                    .find(|(k, _)| *k == i)
                    .expect("loaded active reference");
                (&guide.1, w)
            })
            .collect();
        let locked = active.iter().any(|&(i, _)| self.keys[i].at == ordinal);
        self.colorizer.apply(frame, &hints, locked, stop)
    }
}

pub fn preview(input: &Value) -> R<(Frame, Frame)> {
    let mut timeline = Timeline::new(input)?;
    let source = read_source(timeline.source, VideoSelection::Default, true)?.frame;
    let _memory = reserve_budget(frame_resident_bytes(&source).saturating_mul(2))?;
    let mut color = source.clone();
    timeline.process(&mut color, &AtomicBool::new(false))?;
    Ok((source, color))
}

pub fn operation(input: &Value, stop: &AtomicBool) -> R<Value> {
    checkpoint(stop)?;
    let mut timeline = Timeline::new(input)?;
    let source = timeline.source;
    let output = crate::color_scopes::required_write_path(input, "output")?;
    let output = output.as_path();
    refuse_existing_destination(output, "output")?;
    let format = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut signal = None;
    let mut process = |picture: &mut Frame| {
        timeline.process(picture, stop)?;
        signal = Some((
            picture.width,
            picture.height,
            picture.depth,
            picture.alpha.is_some(),
        ));
        checkpoint(stop)
    };
    let stage = if still_source(source)? {
        if !matches!(format.as_str(), "png" | "ppm") {
            return Err("Choose PNG or PPM for image output".into());
        }
        let mut picture = read_source(source, VideoSelection::Default, true)?.frame;
        if picture.alpha.is_some() && format != "png" {
            return Err("An image with alpha needs PNG output".into());
        }
        let _memory = reserve_budget(frame_resident_bytes(&picture))?;
        process(&mut picture)?;
        stage_picture(output, &picture)?.0
    } else {
        if format != "mov" {
            return Err("Choose MOV for lossless video with source timing and audio".into());
        }
        let writer = MOVIE_WRITER
            .get()
            .ok_or("Movie export requires the video runtime")?;
        Staged::new(output, "output", |file| {
            writer(
                source,
                output,
                file,
                true,
                &|| checkpoint(stop).is_err(),
                &mut |mut frame| {
                    let _memory = reserve_budget(frame_resident_bytes(&frame).saturating_mul(6))?;
                    process(&mut frame)?;
                    media::encode_png(&frame)
                },
            )?;
            Ok(())
        })?
    };
    let (width, height, depth, alpha) = signal.ok_or("No pictures in source")?;
    let stats = &timeline.colorizer.stats;
    if let Some(last) = timeline.keys.last().filter(|key| key.at >= stats.frames) {
        return Err(format!(
            "Reference position {} exceeds the source length of {} frames",
            last.at, stats.frames
        ));
    }
    let result = json!({
        "source":source, "output":output, "format":format,
        "width":width, "height":height, "bit_depth":depth, "alpha":alpha,
        "frames":stats.frames, "workers":timeline.settings.worker_count(),
        "mode":if timeline.keys.is_empty() {"automatic"} else {"reference"},
        "reference_frames":timeline.keys.iter().map(|key| json!({"at":key.at,"frame":key.frame})).collect::<Vec<_>>(),
        "reference_selection":timeline.selection, "reference_strength":timeline.settings.reference_strength,
        "saturation":timeline.settings.saturation, "propagation":timeline.settings.propagation,
        "patch_radius":timeline.settings.patch_radius, "search_radius":timeline.settings.search_radius,
        "tolerance":timeline.settings.tolerance, "scene_threshold":timeline.settings.scene_threshold,
        "scene_cuts":stats.cuts, "propagated_pixels":stats.propagated_pixels,
        "max_luma_error":stats.max_luma_error
    });
    checkpoint(stop)?;
    stage.publish()?;
    Ok(result)
}

/// A JSON document or positional paths followed by named controls. Timeline
/// rows use the same structured array in both forms.
pub fn arguments(args: &[String]) -> R<String> {
    if let [document] = args {
        if document.trim_start().starts_with('{') {
            return Ok(document.clone());
        }
    }
    let [source, output, tail @ ..] = args else {
        return Err("Use --video-colorization SOURCE OUTPUT [--reference PATH] [--saturation NUMBER] or a JSON object".into());
    };
    let mut request = json!({"source":source,"output":output});
    for pair in tail.chunks(2) {
        let [flag, value] = pair else {
            return Err(format!("Missing value for {}", pair[0]));
        };
        let key = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("Expected a flag, got {flag}"))?
            .replace('-', "_");
        if request.get(&key).is_some() {
            return Err(format!("Duplicate field {key}"));
        }
        request[&key] = match key.as_str() {
            "reference" | "reference_selection" => json!(value),
            "references" => {
                serde_json::from_str(value).map_err(|e| format!("Invalid references: {e}"))?
            }
            "workers" | "reference_frame" | "search_radius" | "patch_radius" => {
                json!(value.parse::<u64>().map_err(|_| format!("Invalid {key}"))?)
            }
            "saturation" | "propagation" | "reference_strength" | "scene_threshold"
            | "tolerance" => json!(value
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("Invalid {key}"))?),
            _ => return Err(format!("Unknown video colorization option {flag}")),
        };
    }
    Ok(request.to_string())
}
