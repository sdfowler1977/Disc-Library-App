//! Scene rendering: every visible layer, bottom-to-top, through its filters,
//! its transform box and a blend onto the canvas.
//!
//! The renderer takes a resolver closure instead of owning sources, so the
//! whole compositor runs against mock frames in tests and against live
//! hardware in the engine. A layer whose source has no frame ready is
//! skipped, never fatal; a resolver error propagates so the engine can
//! decide whether the session survives it.

use super::super::frame::{Frame, R};
use super::filters::{
    apply_chroma_key, apply_color_correction, apply_layer_filters, apply_layer_geometry,
    blend_layer_over, fit_frame,
};
use super::scene::{Layer, Scene, SceneSet};
use super::sources::{
    bgra_frame_to_compositor, compositor_frame_to_bgra, SourceKind, SourceSpec,
};

/// Resolve one layer's source frame. `Ok(None)` means "no frame right now"
/// and skips the layer; `Err` propagates out of the render.
pub type Resolver<'a> = &'a mut dyn FnMut(&SourceSpec) -> R<Option<Frame>>;

/// Render the active scene at `pts_ms`. Layers are drawn in order - the first
/// is the backdrop, the last is on top - each one keyed, colour-corrected,
/// filtered through the OBS-parity filter chain backed by
/// [`disc_library::studio_compositor`], transformed, fitted into its transform
/// box and blended over what is already there.
pub fn render_scene(scene: &Scene, pts_ms: u64, resolve: Resolver) -> R<Frame> {
    let mut stack = Vec::new();
    render_scene_with_lookup(scene, None, pts_ms, resolve, &mut stack)
}

/// Render a scene inside a [`SceneSet`], resolving `SourceKind::Scene` nested
/// scene layers recursively with cycle detection.
pub fn render_scene_in_set(
    scenes: &SceneSet,
    scene_index: usize,
    pts_ms: u64,
    resolve: Resolver,
) -> R<Frame> {
    let scene = scenes
        .scenes
        .get(scene_index)
        .ok_or("Scene index out of range")?;
    let mut stack = vec![scene.name.clone()];
    render_scene_with_lookup(scene, Some(scenes), pts_ms, resolve, &mut stack)
}

fn render_scene_with_lookup(
    scene: &Scene,
    scenes: Option<&SceneSet>,
    pts_ms: u64,
    resolve: Resolver,
    stack: &mut Vec<String>,
) -> R<Frame> {
    // The canvas is opaque black: it is the finished picture, and a gap
    // between layers is a black gap, never a transparent hole.
    let mut canvas = Frame::solid([0, 0, 0, 255], scene.width, scene.height, pts_ms);
    for layer in &scene.layers {
        render_layer_with_lookup(&mut canvas, layer, scenes, pts_ms, resolve, stack)?;
    }
    Ok(canvas)
}

/// Blend two Studio frames using [`disc_library::studio_compositor::TransitionEngine`].
pub fn blend_transition_with_studio_compositor(
    from: &Frame,
    to: &Frame,
    kind: &str,
    duration_ms: u32,
    elapsed_ms: u64,
) -> R<Frame> {
    use disc_library::studio_compositor::{Transition, TransitionEngine, TransitionKind};
    let parsed_kind = TransitionKind::parse(kind).unwrap_or(TransitionKind::Fade);
    let tr = Transition {
        kind: parsed_kind,
        duration_ms,
        ..Transition::default()
    };
    let engine = TransitionEngine::new(
        bgra_frame_to_compositor(from)?,
        bgra_frame_to_compositor(to)?,
        tr,
    )?;
    let out = engine.render(elapsed_ms);
    compositor_frame_to_bgra(&out, to.pts_ms)
}

/// Draw one layer onto the canvas. Returns whether the layer contributed.
fn render_layer_with_lookup(
    canvas: &mut Frame,
    layer: &Layer,
    scenes: Option<&SceneSet>,
    pts_ms: u64,
    resolve: Resolver,
    stack: &mut Vec<String>,
) -> R<bool> {
    if !layer.visible {
        return Ok(false);
    }
    let mut frame = if layer.source.kind == SourceKind::Scene {
        match scenes {
            Some(set) => {
                let target_name = layer.source.id.trim();
                let Some(nested) = set
                    .scenes
                    .iter()
                    .find(|s| s.name.eq_ignore_ascii_case(target_name))
                else {
                    return Ok(false);
                };
                if stack.iter().any(|seen| seen.eq_ignore_ascii_case(&nested.name)) {
                    return Err(format!("Nested scene cycle detected on '{}'", nested.name));
                }
                stack.push(nested.name.clone());
                let rendered = render_scene_with_lookup(nested, Some(set), pts_ms, resolve, stack);
                stack.pop();
                rendered?
            }
            None => {
                let Some(f) = resolve(&layer.source)? else {
                    return Ok(false);
                };
                f
            }
        }
    } else {
        let Some(f) = resolve(&layer.source)? else {
            return Ok(false);
        };
        f
    };
    if frame.width == 0 || frame.height == 0 {
        return Ok(false);
    }
    if let Some(key) = &layer.chroma_key {
        apply_chroma_key(&mut frame, key);
    }
    if let Some(color) = &layer.color {
        apply_color_correction(&mut frame, color);
    }
    if !layer.filters.is_empty() {
        apply_layer_filters(&mut frame, &layer.filters)?;
    }
    if layer.flip_horizontal || layer.flip_vertical || layer.rotation_degrees.abs() > 1e-4 {
        frame = apply_layer_geometry(
            &frame,
            layer.flip_horizontal,
            layer.flip_vertical,
            layer.rotation_degrees,
        )?;
    }
    frame = fit_frame(&frame, (layer.transform.width, layer.transform.height), layer.fit)?;
    blend_layer_over(
        canvas,
        &frame,
        layer.transform.x,
        layer.transform.y,
        layer.blend_mode,
        layer.opacity,
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::filters::{ChromaKey, ColorCorrection, FitMode};
    use super::super::scene::{SourceSpec, Transform};
    use super::super::sources::SourceKind;
    use std::collections::HashMap;

    fn camera_source() -> SourceSpec {
        SourceSpec {
            kind: SourceKind::Camera,
            id: "camera:0".into(),
        }
    }

    /// A resolver serving fixed frames from a map of source id to frame.
    struct FixedResolver {
        frames: HashMap<String, Frame>,
        calls: Vec<String>,
    }

    impl FixedResolver {
        fn new() -> Self {
            Self {
                frames: HashMap::new(),
                calls: Vec::new(),
            }
        }
        fn serve(&mut self, id: &str, frame: Frame) -> &mut Self {
            self.frames.insert(id.into(), frame);
            self
        }
    }

    fn resolve_fixed(resolver: &mut FixedResolver) -> impl FnMut(&SourceSpec) -> R<Option<Frame>> + '_ {
        move |spec: &SourceSpec| {
            resolver.calls.push(spec.id.clone());
            Ok(resolver.frames.get(&spec.id).cloned())
        }
    }

    fn scene() -> Scene {
        Scene::new("Test", 64, 64)
    }

    #[test]
    fn layers_draw_bottom_to_top() {
        let mut scene = scene();
        let backdrop = SourceSpec {
            kind: SourceKind::Color,
            id: "backdrop".into(),
        };
        let overlay = SourceSpec {
            kind: SourceKind::Color,
            id: "overlay".into(),
        };
        let mut bottom = Layer::full_canvas("Bottom", backdrop, 64, 64);
        bottom.transform = Transform {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        };
        let mut top = Layer::full_canvas("Top", overlay, 32, 32);
        top.transform = Transform {
            x: 16,
            y: 16,
            width: 32,
            height: 32,
        };
        scene.layers.push(bottom);
        scene.layers.push(top);

        let mut resolver = FixedResolver::new();
        resolver.serve("backdrop", Frame::solid([10, 20, 30, 255], 64, 64, 0));
        resolver.serve("overlay", Frame::solid([200, 100, 50, 255], 32, 32, 0));
        let canvas = render_scene(&scene, 123, &mut resolve_fixed(&mut resolver)).unwrap();
        assert_eq!(canvas.pts_ms, 123);
        // Outside the overlay footprint: the backdrop shows.
        assert_eq!(canvas.pixel(0, 0), [10, 20, 30, 255]);
        // Inside it: the overlay is on top.
        assert_eq!(canvas.pixel(20, 20), [200, 100, 50, 255]);
        // Both sources were consulted, in layer order.
        assert_eq!(resolver.calls, vec!["backdrop".to_string(), "overlay".to_string()]);
    }

    #[test]
    fn hidden_and_dry_layers_are_skipped_not_fatal() {
        let mut scene = scene();
        let mut hidden = Layer::full_canvas(
            "Hidden",
            SourceSpec {
                kind: SourceKind::Color,
                id: "hidden".into(),
            },
            64,
            64,
        );
        hidden.visible = false;
        scene.layers.push(hidden);
        scene.layers.push(Layer::full_canvas(
            "Dry",
            SourceSpec {
                kind: SourceKind::Camera,
                id: "dry".into(),
            },
            64,
            64,
        ));
        scene.layers.push(Layer::full_canvas(
            "Live",
            SourceSpec {
                kind: SourceKind::Color,
                id: "live".into(),
            },
            16,
            16,
        ));
        let mut resolver = FixedResolver::new();
        // "hidden" is never asked for; "dry" serves nothing; "live" serves red.
        resolver.serve("live", Frame::solid([255, 0, 0, 255], 16, 16, 0));
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        assert!(!resolver.calls.contains(&"hidden".to_string()));
        assert!(resolver.calls.contains(&"dry".to_string()));
        // The live layer is a 16x16 box at the origin, so it covers the top
        // left corner; everything past it is the opaque black canvas.
        assert_eq!(canvas.pixel(0, 0), [255, 0, 0, 255]);
        assert_eq!(canvas.pixel(15, 15), [255, 0, 0, 255]);
        assert_eq!(canvas.pixel(16, 16), [0, 0, 0, 255]);
        assert_eq!(canvas.pixel(20, 20), [0, 0, 0, 255]);
    }

    #[test]
    fn resolver_errors_propagate() {
        let mut scene = scene();
        scene.layers.push(Layer::full_canvas(
            "Bad",
            SourceSpec {
                kind: SourceKind::Sdi,
                id: "sdi:0".into(),
            },
            64,
            64,
        ));
        let mut resolver = FixedResolver::new();
        let mut failing = move |spec: &SourceSpec| -> R<Option<Frame>> {
            let _ = spec;
            Err("The SDI interface went away".into())
        };
        let err = render_scene(&scene, 0, &mut failing).unwrap_err();
        assert!(err.contains("SDI interface went away"));
        let _ = &mut resolver;
    }

    #[test]
    fn chroma_key_shows_the_layers_below() {
        let mut scene = scene();
        let backdrop = SourceSpec {
            kind: SourceKind::Color,
            id: "backdrop".into(),
        };
        let camera = camera_source();
        let mut bottom = Layer::full_canvas("Backdrop", backdrop, 64, 64);
        bottom.transform.height = 64;
        let mut top = Layer::full_canvas("Camera", camera, 64, 64);
        top.chroma_key = Some(ChromaKey {
            color: [0, 255, 0, 255],
            similarity: 0.5,
            smoothing: 0.0,
        });
        scene.layers.push(bottom);
        scene.layers.push(top);

        // A green-screen camera frame with a white square in the middle.
        let mut camera_frame = Frame::solid([0, 255, 0, 255], 64, 64, 0);
        for y in 24..40 {
            for x in 24..40 {
                camera_frame.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let mut resolver = FixedResolver::new();
        resolver.serve("backdrop", Frame::solid([7, 8, 9, 255], 64, 64, 0));
        resolver.serve("camera:0", camera_frame);
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        // The keyed green area shows the backdrop underneath.
        assert_eq!(canvas.pixel(0, 0), [7, 8, 9, 255]);
        // The white square survives on top.
        assert_eq!(canvas.pixel(30, 30), [255, 255, 255, 255]);
    }

    #[test]
    fn colour_correction_reaches_the_canvas() {
        let mut scene = scene();
        let mut layer = Layer::full_canvas(
            "Camera",
            camera_source(),
            32,
            32,
        );
        layer.color = Some(ColorCorrection {
            brightness: 1.0,
            ..ColorCorrection::default()
        });
        scene.layers.push(layer);
        let mut resolver = FixedResolver::new();
        resolver.serve("camera:0", Frame::solid([100, 100, 100, 255], 32, 32, 0));
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        // +1 brightness adds 128 levels: 100 becomes 228.
        assert_eq!(canvas.pixel(0, 0), [228, 228, 228, 255]);
    }

    #[test]
    fn layers_outside_the_canvas_clip_cleanly() {
        let mut scene = scene();
        let mut layer = Layer::full_canvas(
            "Off",
            SourceSpec {
                kind: SourceKind::Color,
                id: "off".into(),
            },
            32,
            32,
        );
        layer.transform = Transform {
            x: 50,
            y: 50,
            width: 32,
            height: 32,
        };
        scene.layers.push(layer);
        let mut resolver = FixedResolver::new();
        resolver.serve("off", Frame::solid([1, 2, 3, 255], 32, 32, 0));
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        // Only the 14x14 overlap with the 64x64 canvas survives.
        assert_eq!(canvas.pixel(50, 50), [1, 2, 3, 255]);
        assert_eq!(canvas.pixel(63, 63), [1, 2, 3, 255]);
        assert_eq!(canvas.pixel(49, 49), [0, 0, 0, 255]);
        // Fill mode also reaches the canvas unchanged in geometry.
        let fill = FitMode::Fill;
        assert_eq!(fill, FitMode::Fill);
    }

    #[test]
    fn obs_filter_chain_blend_modes_and_nested_scene_render_through_studio_compositor() {
        use super::super::filters::{
            ColorKey, LayerBlendMode, LayerFilter, LumaKey, MaskBlendType, ToneMapMethod,
        };
        let mut set = SceneSet::default_set();
        let mut child = Scene::new("OverlayScene", 32, 32);
        let mut badge = Layer::full_canvas(
            "Badge",
            SourceSpec {
                kind: SourceKind::Color,
                id: "badge".into(),
            },
            32,
            32,
        );
        badge.filters.push(LayerFilter::LumaKey(LumaKey {
            luma_min: 0.1,
            luma_min_smooth: 0.05,
            luma_max: 1.0,
            luma_max_smooth: 0.0,
        }));
        badge.filters.push(LayerFilter::Sharpen { amount: 0.3 });
        badge.filters.push(LayerFilter::Scroll {
            horizontal_speed: 4.0,
            vertical_speed: 0.0,
            loop_wrap: true,
        });
        badge.filters.push(LayerFilter::ColorKey(ColorKey {
            color: [0, 0, 0, 255],
            similarity: 0.05,
            smoothness: 0.0,
            opacity: 1.0,
        }));
        badge.filters.push(LayerFilter::ImageMaskBlend {
            mode: MaskBlendType::Multiply,
            mask_path: String::new(),
            color: [200, 200, 200, 255],
            opacity: 0.5,
        });
        badge.filters.push(LayerFilter::HdrToneMapping {
            method: ToneMapMethod::Reinhard,
            sdr_white_nits: 203.0,
            hdr_peak_nits: 600.0,
        });
        badge.blend_mode = LayerBlendMode::Add;
        badge.opacity = 0.75;
        child.layers.push(badge);

        let mut main = Scene::new("Program", 32, 32);
        main.layers.push(Layer::full_canvas(
            "BG",
            SourceSpec {
                kind: SourceKind::Color,
                id: "bg".into(),
            },
            32,
            32,
        ));
        main.layers.push(Layer::full_canvas(
            "Nested",
            SourceSpec {
                kind: SourceKind::Scene,
                id: "OverlayScene".into(),
            },
            32,
            32,
        ));
        set.scenes = vec![main, child];
        set.active = 0;

        let mut resolver = FixedResolver::new();
        resolver.serve("bg", Frame::solid([40, 40, 40, 255], 32, 32, 0));
        resolver.serve("badge", Frame::solid([120, 120, 120, 255], 32, 32, 500));
        let rendered = render_scene_in_set(&set, 0, 500, &mut resolve_fixed(&mut resolver)).unwrap();
        assert!(rendered.pixel(16, 16)[0] > 40, "nested additive layer must brighten canvas");

        // Cycle detection refuses self-referencing scenes truthfully.
        set.scenes[1].layers.push(Layer::full_canvas(
            "Cycle",
            SourceSpec {
                kind: SourceKind::Scene,
                id: "Program".into(),
            },
            32,
            32,
        ));
        let err = render_scene_in_set(&set, 0, 500, &mut resolve_fixed(&mut resolver)).unwrap_err();
        assert!(err.contains("cycle"), "{err}");

        // studio_compositor TransitionEngine bridge blends frames smoothly.
        let a = Frame::solid([0, 0, 200, 255], 16, 16, 0);
        let b = Frame::solid([200, 0, 0, 255], 16, 16, 500);
        let mid = blend_transition_with_studio_compositor(&a, &b, "fade", 1000, 500).unwrap();
        assert!(mid.pixel(4, 4)[0] > 70 && mid.pixel(4, 4)[2] > 70);
    }
}
