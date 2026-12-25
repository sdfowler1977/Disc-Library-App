//! The live picture a projector shows.
//!
//! The feed reads the studio's persisted scene collection (`capture-scenes`,
//! `SceneSet`), renders scenes and layers through the product's own studio
//! compositor (`screen_capture::studio::compositor::render_scene`), and
//! returns the frame the chosen target names: the program, the preview, a
//! scene, a source or the multiview. Screen and window layers capture live
//! pixels from the display; color layers render their configured color; media
//! layers decode their picture or video file.

use crate::disc::R;
use crate::projector_window::ProjectorPicture;
use crate::screen_capture::frame::Frame as StudioFrame;
use crate::screen_capture::studio::compositor::render_scene;
use crate::screen_capture::studio::recorder::DisplaySource;
use crate::screen_capture::studio::scene::{Layer, Scene, SceneSet, SourceSpec};
use crate::screen_capture::studio::sources::{FrameSource, SourceKind};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

/// Parse a studio color source id (`#rrggbb`, `#rrggbbaa`, or named color)
/// into BGRA bytes matching `capture/studio/recorder.rs`.
fn parse_color_source_bgra(id: &str) -> [u8; 4] {
    let trimmed = id.trim();
    if let Some(hex) = trimmed.strip_prefix('#') {
        if hex.len() == 6 {
            if let (Ok(r), Ok(g), Ok(b)) = (
                u8::from_str_radix(&hex[0..2], 16),
                u8::from_str_radix(&hex[2..4], 16),
                u8::from_str_radix(&hex[4..6], 16),
            ) {
                return [b, g, r, 255];
            }
        } else if hex.len() == 8 {
            if let (Ok(r), Ok(g), Ok(b), Ok(a)) = (
                u8::from_str_radix(&hex[0..2], 16),
                u8::from_str_radix(&hex[2..4], 16),
                u8::from_str_radix(&hex[4..6], 16),
                u8::from_str_radix(&hex[6..8], 16),
            ) {
                return [b, g, r, a];
            }
        }
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "red" => [32, 32, 220, 255],
        "green" => [48, 196, 48, 255],
        "blue" => [220, 96, 32, 255],
        "cyan" => [220, 200, 32, 255],
        "amber" | "yellow" => [32, 190, 240, 255],
        "white" => [235, 235, 235, 255],
        "black" => [12, 12, 12, 255],
        _ => [32, 40, 56, 255],
    }
}

/// Convert a studio BGRA frame into RGBA bytes.
fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(bgra.len());
    for px in bgra.chunks_exact(4) {
        rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    rgba
}

/// Resize an RGBA buffer to `(dst_w, dst_h)` using nearest sampling.
fn resize_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> R<Vec<u8>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err("projector frame dimensions must be positive".to_owned());
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let area = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| "projector resize dimensions overflow".to_owned())?;
    let mut out = vec![0u8; area];
    for y in 0..dst_h {
        let sy = ((u64::from(y) * u64::from(src_h)) / u64::from(dst_h)) as usize;
        let sy = sy.min(src_h as usize - 1);
        let src_row = sy * src_w as usize * 4;
        let dst_row = y as usize * dst_w as usize * 4;
        for x in 0..dst_w {
            let sx = ((u64::from(x) * u64::from(src_w)) / u64::from(dst_w)) as usize;
            let sx = sx.min(src_w as usize - 1);
            let s = src_row + sx * 4;
            let d = dst_row + x as usize * 4;
            out[d..d + 4].copy_from_slice(&src[s..s + 4]);
        }
    }
    Ok(out)
}

/// The live picture a projector shows, backed by the studio's `SceneSet`.
pub struct ProjectorFeed {
    scenes: SceneSet,
    live_screen: Option<StudioFrame>,
    media_cache: HashMap<String, StudioFrame>,
}

impl ProjectorFeed {
    /// Load the studio's persisted `SceneSet` (`capture-scenes`).
    pub fn load() -> R<ProjectorFeed> {
        let scenes = SceneSet::load()?;
        Ok(ProjectorFeed {
            scenes,
            live_screen: None,
            media_cache: HashMap::new(),
        })
    }

    /// Whether the studio keeps a scene collection the feed can draw.
    pub fn show_exists() -> bool {
        SceneSet::path().is_file()
    }

    /// Content length and 64-bit FNV-1a digest of the persisted studio scene file,
    /// used by the live projector refresh loop to detect scene edits and switches
    /// reliably even when two switches happen inside a single coarse mtime tick.
    pub fn scene_file_stamp() -> Option<(u64, u64)> {
        let bytes = fs::read(SceneSet::path()).ok()?;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in &bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Some((bytes.len() as u64, hash))
    }

    /// Whether any visible layer in the loaded scenes uses a live capture source
    /// that should be polled continuously even when `capture-scenes` has not changed.
    pub fn has_live_capture_sources(&self) -> bool {
        self.scenes.scenes.iter().any(|scene| {
            scene.layers.iter().any(|layer| {
                layer.visible
                    && matches!(
                        layer.source.kind,
                        SourceKind::Screen
                            | SourceKind::Window
                            | SourceKind::Camera
                            | SourceKind::Sdi
                            | SourceKind::Srt
                            | SourceKind::NetworkStream
                    )
            })
        })
    }

    /// The names of the scenes in the studio scene collection.
    pub fn scene_names(&self) -> Vec<String> {
        self.scenes
            .scenes
            .iter()
            .map(|scene| scene.name.clone())
            .collect()
    }

    /// Capture one fresh live display frame when any scene references a screen or window source.
    pub fn refresh_live(&mut self) {
        if !self.has_live_capture_sources() {
            return;
        }
        let Ok(rect) = DisplaySource::primary_display() else {
            return;
        };
        let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
        let mut source = DisplaySource::new(rect, clock);
        if let Ok(Some(frame)) = source.read_frame() {
            self.live_screen = Some(frame);
        }
    }

    /// Render the requested target into an RGBA `ProjectorPicture` at the scene's
    /// native resolution so callers can apply aspect-preserving framing, safe guides,
    /// and badges consistently between live windows and rendered frames.
    pub fn raw_picture_for(&mut self, target: &str) -> R<ProjectorPicture> {
        let bgra_frame = self.frame_for(target)?;
        let rgba = bgra_to_rgba(&bgra_frame.bgra);
        Ok(ProjectorPicture {
            width: bgra_frame.width,
            height: bgra_frame.height,
            rgba,
        })
    }

    /// Render one studio target (`program`, `preview`, `multiview`, `scene:<name>`, `source:<name>`).
    fn frame_for(&mut self, target: &str) -> R<StudioFrame> {
        match target {
            "program" => {
                let scene = self
                    .scenes
                    .active_scene()
                    .cloned()
                    .ok_or_else(|| "the studio holds no active scene".to_owned())?;
                self.render_one_scene(&scene)
            }
            "preview" => {
                if self.scenes.scenes.is_empty() {
                    return Err("the studio holds no preview scene".to_owned());
                }
                let idx = if self.scenes.scenes.len() > 1 {
                    (self.scenes.active + 1) % self.scenes.scenes.len()
                } else {
                    self.scenes.active
                };
                let scene = self.scenes.scenes[idx].clone();
                self.render_one_scene(&scene)
            }
            "multiview" => self.multiview(),
            other => {
                if let Some(name) = other.strip_prefix("scene:") {
                    let scene = self
                        .scenes
                        .scenes
                        .iter()
                        .find(|scene| scene.name == name)
                        .cloned()
                        .ok_or_else(|| format!("the studio holds no scene named '{name}'"))?;
                    self.render_one_scene(&scene)
                } else if let Some(name) = other.strip_prefix("source:") {
                    self.source_frame(name)
                } else {
                    Err(format!("the projector target '{other}' names nothing"))
                }
            }
        }
    }

    fn resolve_source(&mut self, spec: &SourceSpec, canvas_w: u32, canvas_h: u32) -> R<Option<StudioFrame>> {
        match spec.kind {
            SourceKind::Color => Ok(Some(StudioFrame::solid(
                parse_color_source_bgra(&spec.id),
                canvas_w,
                canvas_h,
                0,
            ))),
            SourceKind::Screen | SourceKind::Window => {
                if self.live_screen.is_none() {
                    if let Ok(rect) = DisplaySource::primary_display() {
                        let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                        let mut src = DisplaySource::new(rect, clock);
                        if let Ok(Some(frame)) = src.read_frame() {
                            self.live_screen = Some(frame);
                        }
                    }
                }
                Ok(self.live_screen.clone())
            }
            SourceKind::MediaFile => {
                if let Some(cached) = self.media_cache.get(&spec.id) {
                    return Ok(Some(cached.clone()));
                }
                let path = Path::new(&spec.id);
                if !path.is_file() {
                    return Ok(None);
                }
                if let Ok(picture) = crate::output_projector::decode_picture_for_feed(path) {
                    let mut bgra = Vec::with_capacity(picture.rgba.len());
                    for px in picture.rgba.chunks_exact(4) {
                        bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                    }
                    if let Ok(frame) = StudioFrame::from_bgra(picture.width, picture.height, 0, bgra) {
                        self.media_cache.insert(spec.id.clone(), frame.clone());
                        return Ok(Some(frame));
                    }
                }
                if let Ok(clip) = crate::footage::read(path) {
                    if let Some(rgb) = clip.frames.first() {
                        let mut bgra = Vec::with_capacity(clip.width * clip.height * 4);
                        for px in rgb.chunks_exact(3) {
                            bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
                        }
                        if let Ok(frame) =
                            StudioFrame::from_bgra(clip.width as u32, clip.height as u32, 0, bgra)
                        {
                            self.media_cache.insert(spec.id.clone(), frame.clone());
                            return Ok(Some(frame));
                        }
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn render_one_scene(&mut self, scene: &Scene) -> R<StudioFrame> {
        let w = scene.width.max(2);
        let h = scene.height.max(2);
        let mut resolver = |spec: &SourceSpec| self.resolve_source(spec, w, h);
        render_scene(scene, 0, &mut resolver)
    }

    fn source_frame(&mut self, name: &str) -> R<StudioFrame> {
        let found: Option<(u32, u32, Layer)> = self.scenes.scenes.iter().find_map(|scene| {
            scene
                .layers
                .iter()
                .find(|layer| layer.name == name || layer.source.id == name)
                .cloned()
                .map(|layer| (scene.width, scene.height, layer))
        });
        let (w, h, mut layer) =
            found.ok_or_else(|| format!("the studio holds no source named '{name}'"))?;
        layer.visible = true;
        layer.transform.x = 0;
        layer.transform.y = 0;
        layer.transform.width = w;
        layer.transform.height = h;
        let mut solo = Scene::new(name, w, h);
        solo.layers.push(layer);
        self.render_one_scene(&solo)
    }

    fn multiview(&mut self) -> R<StudioFrame> {
        let scenes = self.scenes.scenes.clone();
        if scenes.is_empty() {
            return Err("the studio holds no scene to show side by side".to_owned());
        }
        let canvas_w = scenes[0].width.max(2);
        let canvas_h = scenes[0].height.max(2);
        let count = scenes.len() as u32;
        let columns = (count as f32).sqrt().ceil() as u32;
        let rows = count.div_ceil(columns);
        let cell_w = (canvas_w / columns).max(1);
        let cell_h = (canvas_h / rows).max(1);
        let mut canvas = StudioFrame::solid([0, 0, 0, 255], canvas_w, canvas_h, 0);
        for (index, scene) in scenes.iter().enumerate() {
            let rendered = self.render_one_scene(scene)?;
            let rgba = bgra_to_rgba(&rendered.bgra);
            let cell_rgba = resize_rgba(&rgba, rendered.width, rendered.height, cell_w, cell_h)?;
            let col = index as u32 % columns;
            let row = index as u32 / columns;
            let left = col * cell_w;
            let top = row * cell_h;
            for line in 0..cell_h as usize {
                for x in 0..cell_w as usize {
                    let s = (line * cell_w as usize + x) * 4;
                    let d = ((top as usize + line) * canvas_w as usize + left as usize + x) * 4;
                    if d + 4 <= canvas.bgra.len() {
                        canvas.bgra[d] = cell_rgba[s + 2];
                        canvas.bgra[d + 1] = cell_rgba[s + 1];
                        canvas.bgra[d + 2] = cell_rgba[s];
                        canvas.bgra[d + 3] = cell_rgba[s + 3];
                    }
                }
            }
        }
        Ok(canvas)
    }
}
