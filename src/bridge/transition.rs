//! Resolve a take once, before changing Program. The recorder and standby
//! monitor share immutable video frames and use the same presentation clock.
use super::{Scene, R};
use crate::capture_studio_widgets::SceneTransition;
use crate::scene_transitions::{
    AudioPlan, AudioShape, Color, Direction, LumaMatte, Picture, StingerClip, StingerSettings,
    Transition, TransitionKind,
};
use crate::settings_registry::{Origin, SettingValue, SettingsRegistry};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

pub type Prepared = Arc<Transition>;
pub const PREFIX: &str = "video.transition_";

/// Registry descriptors supply the types and limits for global settings,
/// destination overrides and one-shot values alike.
pub fn apply(settings: &mut SettingsRegistry, options: &Value) -> R<()> {
    for (field, value) in options
        .as_object()
        .ok_or("Expected a transition settings object")?
    {
        let key = format!("{PREFIX}{field}");
        let descriptor = settings
            .descriptor(&key)
            .ok_or_else(|| format!("Unknown transition parameter {field}"))?;
        let parsed = if field == "kind" {
            let label = value.as_str().ok_or("Transition kind must be text")?;
            let kind = SceneTransition::parse(&label.to_ascii_lowercase())
                .ok_or_else(|| format!("Unknown transition {label:?}"))?;
            SettingValue::Text(kind.label().into())
        } else {
            SettingValue::from_json(value, descriptor.kind).map_err(|e| format!("{field}: {e}"))?
        };
        settings
            .set_session(&key, parsed)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn parameters(request: &Value) -> R<Value> {
    let mut options = json!({});
    for (key, value) in request.as_object().ok_or("Expected a transition request")? {
        match key.as_str() {
            "scene" | "from" | "elapsed_ms" | "clear" => {}
            "transition" => options["kind"] = value.clone(),
            "kind" => return Err("Use transition to select the effect".into()),
            _ => options[key] = value.clone(),
        }
    }
    Ok(options)
}

pub fn prepare(global: &SettingsRegistry, scene: &Scene, options: &Value) -> R<Prepared> {
    let mut settings = global.clone();
    if let Some(local) = &scene.transition_override {
        apply(&mut settings, local)?;
    }
    apply(&mut settings, options)?;
    let int = |name: &str| {
        settings
            .get_int(&format!("{PREFIX}{name}"))
            .map_err(|e| e.to_string())
    };
    let text = |name: &str| {
        settings
            .get_text(&format!("{PREFIX}{name}"))
            .map_err(|e| e.to_string())
    };
    let duration = int("duration_ms")? as u64;
    let direction = Direction::parse(&text("direction")?).ok_or("Unknown transition direction")?;
    let automatic_edge = (scene.width / 16).max(2);
    let softness = u32::try_from(int("softness_px")?).ok();
    let kind = match SceneTransition::parse(&text("kind")?).ok_or("Unknown transition kind")? {
        SceneTransition::Cut => TransitionKind::Cut,
        SceneTransition::Fade => TransitionKind::CrossFade,
        SceneTransition::FadeToColor => {
            let value = text("color")?;
            let hex = value.strip_prefix('#').unwrap_or(&value);
            let mut rgba = [255; 4];
            if !matches!(hex.len(), 6 | 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err("Fade color must be RRGGBB or RRGGBBAA".into());
            }
            for (i, channel) in rgba.iter_mut().take(hex.len() / 2).enumerate() {
                *channel =
                    u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|e| e.to_string())?;
            }
            TransitionKind::FadeToColor {
                color: Color::from_rgba8(rgba),
            }
        }
        SceneTransition::Swipe => TransitionKind::Swipe {
            direction,
            softness_px: softness.unwrap_or(automatic_edge),
        },
        SceneTransition::Slide => TransitionKind::Slide { direction },
        SceneTransition::LumaWipe => {
            let path = text("luma_path")?;
            let invert = settings
                .get_bool("video.transition_invert")
                .map_err(|e| e.to_string())?;
            let matte = if path.is_empty() {
                LumaMatte::Ramp(if invert {
                    match direction {
                        Direction::Left => Direction::Right,
                        Direction::Right => Direction::Left,
                        Direction::Down => Direction::Up,
                        Direction::Up => Direction::Down,
                    }
                } else {
                    direction
                })
            } else {
                let mut image = crate::output_projector::decode_picture_for_feed(Path::new(&path))?;
                if invert {
                    for pixel in image.rgba.chunks_exact_mut(4) {
                        for channel in &mut pixel[..3] {
                            *channel = 255 - *channel;
                        }
                    }
                }
                LumaMatte::Pattern(Picture::from_packed(image.width, image.height, image.rgba)?)
            };
            TransitionKind::LumaWipe {
                matte,
                softness_px: softness.unwrap_or(automatic_edge * 2),
            }
        }
        SceneTransition::Stinger => {
            let path = text("stinger_path")?;
            if path.trim().is_empty() {
                return Err("Choose a stinger video first".into());
            }
            let mut media = video(Path::new(&path), &text("matte")?)?;
            let (_, origin) = settings
                .get_with_origin("video.transition_duration_ms")
                .map_err(|e| e.to_string())?;
            if !matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) {
                if duration == 0 {
                    return Ok(Arc::new(Transition::new(TransitionKind::Cut, 0)));
                }
                media.set_duration(duration)?;
            }
            let length = media.duration_ms();
            let point = u64::try_from(int("point_ms")?).unwrap_or(length / 2);
            let shape = AudioShape::parse(&text("audio_shape")?).ok_or("Unknown audio curve")?;
            let audio = match text("audio")?.as_str() {
                "none" => AudioPlan::Switch { point_ms: point },
                "crossfade" => AudioPlan::CrossFade(shape),
                "fade_out_in" => {
                    let fade_out_ms = u64::try_from(int("audio_fade_out_ms")?).unwrap_or(point);
                    let fade_in_ms = u64::try_from(int("audio_fade_in_ms")?)
                        .unwrap_or(length.saturating_sub(fade_out_ms));
                    if fade_out_ms > length || fade_in_ms > length - fade_out_ms {
                        return Err("Audio fades exceed the stinger duration".into());
                    }
                    AudioPlan::FadeOutFadeIn {
                        shape,
                        fade_out_ms,
                        fade_in_ms,
                    }
                }
                _ => return Err("Unknown stinger audio style".into()),
            };
            TransitionKind::Stinger {
                stinger: StingerSettings::new(
                    media,
                    point,
                    int("media_fade_in_ms")? as u64,
                    int("media_fade_out_ms")? as u64,
                    audio,
                )?,
            }
        }
    };
    Ok(Arc::new(Transition::new(kind, duration)))
}

pub fn label(transition: &Transition) -> &'static str {
    match transition.kind {
        TransitionKind::CrossFade => "fade",
        _ => transition.kind.name(),
    }
}

pub fn automatic(scene: &Scene, selected: &str) -> R<Prepared> {
    let mut settings = crate::engine_cli::runtime_settings()?;
    if !selected.is_empty() {
        apply(&mut settings, &json!({"kind": selected}))?;
    }
    prepare(&settings, scene, &json!({}))
}

/// Split paired video without discarding the matte. White is opaque. Existing
/// picture decoders keep their normal codec, container and timing support.
fn video(path: &Path, layout: &str) -> R<StingerClip> {
    if layout == "embedded" {
        let clip = crate::legacy_footage::alpha_video(path)?;
        let frames = clip
            .frames
            .into_iter()
            .map(|rgba| Picture::from_packed(clip.width, clip.height, rgba))
            .collect::<R<Vec<_>>>()?;
        return StingerClip::video(frames, clip.fps);
    }
    let clip = crate::footage::read_picture_only(path)?;
    let size = clip
        .width
        .checked_mul(clip.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Stinger size overflow")?;
    let (w, h, shift) = match layout {
        "side_by_side" if clip.width % 2 == 0 => (clip.width / 2, clip.height, clip.width / 2),
        "top_bottom" if clip.height % 2 == 0 => {
            (clip.width, clip.height / 2, clip.width * (clip.height / 2))
        }
        _ => return Err("The color and matte halves must be equal in size".into()),
    };
    if w == 0 || h == 0 || w > u32::MAX as usize || h > u32::MAX as usize {
        return Err("Stinger has invalid picture dimensions".into());
    }
    let mut frames = Vec::new();
    for frame in clip.frames {
        if frame.len() != size {
            return Err("Incomplete stinger picture".into());
        }
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(w * h * 4)
            .map_err(|e| format!("Stinger picture allocation: {e}"))?;
        for y in 0..h {
            for x in 0..w {
                let i = (y * clip.width + x) * 3;
                let m = i + shift * 3;
                rgba.extend_from_slice(&frame[i..i + 3]);
                let luma = 2126 * u32::from(frame[m])
                    + 7152 * u32::from(frame[m + 1])
                    + 722 * u32::from(frame[m + 2]);
                rgba.push(((luma + 5000) / 10000) as u8);
            }
        }
        frames.push(Picture::from_packed(w as u32, h as u32, rgba)?);
    }
    StingerClip::video(frames, clip.fps)
}
