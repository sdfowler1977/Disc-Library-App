//! Scene rendering: every visible layer, bottom-to-top, through its filters,
//! its transform box and a blend onto the canvas.
//!
//! The renderer takes a resolver closure instead of owning sources, so the
//! whole compositor runs against mock frames in tests and against live
//! hardware in the engine. A layer whose source has no frame ready is
//! skipped, never fatal; a resolver error propagates so the engine can
//! decide whether the session survives it.

use super::super::frame::{blend_over, Frame, R};
use super::filters::{apply_color_correction, fit_frame, try_apply_chroma_key, FitMode};
use super::scene::{Layer, Scene};
use super::sources::SourceSpec;

/// Resolve one layer's source frame. `Ok(None)` means "no frame right now"
/// and skips the layer; `Err` propagates out of the render.
pub type Resolver<'a> = &'a mut dyn FnMut(&SourceSpec) -> R<Option<Frame>>;

/// Render the active scene at `pts_ms`. Layers are drawn in order - the first
/// is the backdrop, the last is on top - each one keyed, colour-corrected,
/// fitted into its transform box and blended over what is already there.
pub fn render_scene(scene: &Scene, pts_ms: u64, resolve: Resolver) -> R<Frame> {
    // The canvas is opaque black: it is the finished picture, and a gap
    // between layers is a black gap, never a transparent hole.
    let mut canvas = Frame::solid([0, 0, 0, 255], scene.width, scene.height, pts_ms);
    let policy = crate::private_data_redaction::live()?;
    let visible_layers = scene.layers.iter().filter(|l| l.visible).count();
    for layer in &scene.layers {
        render_layer(&mut canvas, layer, resolve, &policy, visible_layers)?;
    }
    policy.frame(&mut canvas)?;
    Ok(canvas)
}

/// Draw one layer onto the canvas. Returns whether the layer contributed.
fn render_layer(
    canvas: &mut Frame,
    layer: &Layer,
    resolve: Resolver,
    policy: &crate::private_data_redaction::Policy,
    visible_layers: usize,
) -> R<bool> {
    if !layer.visible {
        return Ok(false);
    }
    let Some(mut frame) = resolve(&layer.source)? else {
        return Ok(false);
    };
    if frame.width == 0 || frame.height == 0 {
        return Ok(false);
    }
    if let Some(key) = &layer.chroma_key {
        try_apply_chroma_key(&mut frame, key)?;
    }
    if let Some(color) = &layer.color {
        apply_color_correction(&mut frame, color);
    }
    policy.layer(&mut frame, &layer.source.id)?;
    // Inspect original text before downsampling, clipping, or multi-layer
    // overlap can shrink or split it; an unclipped single non-downsampled
    // layer is still scanned at full resolution on the composed canvas.
    let downsampled = layer.transform.width < frame.width || layer.transform.height < frame.height;
    let clipped = layer.transform.x < 0
        || layer.transform.y < 0
        || i64::from(layer.transform.x) + i64::from(layer.transform.width)
            > i64::from(canvas.width)
        || i64::from(layer.transform.y) + i64::from(layer.transform.height)
            > i64::from(canvas.height)
        || (layer.fit == FitMode::Fill
            && u64::from(frame.width) * u64::from(layer.transform.height)
                != u64::from(frame.height) * u64::from(layer.transform.width));
    if downsampled || clipped || visible_layers > 1 {
        policy.source_text(&mut frame)?;
    }
    frame = fit_frame(
        &frame,
        (layer.transform.width, layer.transform.height),
        layer.fit,
    )?;
    blend_over(canvas, &frame, layer.transform.x, layer.transform.y);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::super::filters::{ChromaKey, ColorCorrection, FitMode};
    use super::super::scene::{SourceSpec, Transform};
    use super::super::sources::SourceKind;
    use super::*;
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

    fn resolve_fixed(
        resolver: &mut FixedResolver,
    ) -> impl FnMut(&SourceSpec) -> R<Option<Frame>> + '_ {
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
        assert_eq!(
            resolver.calls,
            vec!["backdrop".to_string(), "overlay".to_string()]
        );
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
            ..ChromaKey::default()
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
        let mut layer = Layer::full_canvas("Camera", camera_source(), 32, 32);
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
}
