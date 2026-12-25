//! The live picture a projector shows.
//!
//! The feed reads the show the studio keeps, hands its scenes to the
//! product's compositor and returns the frame the chosen target names:
//! the program, the preview, a scene, a source or the multiview. The
//! sources the show names as external are drawn from the live capture the
//! product makes of the screen, so a projector shows what the studio shows
//! rather than a picture of it.

use crate::screen_capture::studio::recorder::DisplaySource;
use crate::screen_capture::studio::sources::FrameSource;
use crate::disc::R;
use crate::projector_window::ProjectorPicture;
use crate::studio_compositor::{
    resize_pixels, Compositor, Frame, PixelFormat, SceneCollection, SourceContent, StaticFrames,
};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

/// The file the show a projector renders from is kept under.
pub const SHOW_FILE_NAME: &str = "projector-show.json";

/// The canvas a show is drawn on.
const CANVAS_WIDTH: u32 = 1_920;
/// The canvas a show is drawn on.
const CANVAS_HEIGHT: u32 = 1_080;

/// The file the show a projector renders from is kept in.
pub fn show_path() -> PathBuf {
    crate::queue::home().join(SHOW_FILE_NAME)
}

/// The live picture a projector shows.
pub struct ProjectorFeed {
    /// The show the feed renders.
    collection: SceneCollection,
    /// The compositor that draws the show.
    compositor: Compositor,
    /// The live frames of the sources the show names as external.
    frames: StaticFrames,
}

impl ProjectorFeed {
    /// Reads the show the studio keeps and prepares the feed.
    ///
    /// The feed fails when the studio keeps no show: a projector with no
    /// show has nothing to show, and that is worth saying plainly.
    pub fn load() -> R<ProjectorFeed> {
        let collection = SceneCollection::load(&show_path())?;
        let mut compositor = Compositor::new(CANVAS_WIDTH, CANVAS_HEIGHT);
        for scene in &collection.scenes {
            compositor.add_scene(scene.clone());
        }
        if let Some(program) = collection.scenes.first() {
            compositor.set_program(&program.id)?;
            let preview = collection
                .scenes
                .get(1)
                .map(|scene| scene.id.clone())
                .unwrap_or_else(|| program.id.clone());
            compositor.set_preview(&preview)?;
        }
        Ok(ProjectorFeed {
            collection,
            compositor,
            frames: StaticFrames::new(),
        })
    }

    /// Whether the studio keeps a show the feed can draw.
    pub fn show_exists() -> bool {
        show_path().is_file()
    }

    /// The names of the scenes the show holds.
    pub fn scene_names(&self) -> Vec<String> {
        self.collection
            .scenes
            .iter()
            .map(|scene| scene.name.clone())
            .collect()
    }

    /// The frame the target names: the program, the preview, a scene, a
    /// source or the multiview.
    pub fn frame_for(&mut self, target: &str) -> R<Frame> {
        match target {
            "program" => self.compositor.render_program(&mut self.frames),
            "preview" => self.compositor.render_preview(&mut self.frames),
            "multiview" => self.multiview(),
            other => {
                if let Some(name) = other.strip_prefix("scene:") {
                    self.compositor.render_scene(name, &mut self.frames)
                } else if let Some(name) = other.strip_prefix("source:") {
                    self.source_frame(name)
                } else {
                    Err(format!("the projector target '{other}' names nothing"))
                }
            }
        }
    }

    /// The picture the window of the given size shows.
    pub fn picture_for(&mut self, target: &str, width: u32, height: u32) -> R<ProjectorPicture> {
        let frame = self.frame_for(target)?;
        let rgba = match frame.format {
            PixelFormat::Rgba8 => frame.data.clone(),
            _ => frame.to_rgba(),
        };
        let pixels = if frame.width == width && frame.height == height {
            rgba
        } else {
            resize_pixels(&rgba, frame.width, frame.height, width, height)?
        };
        Ok(ProjectorPicture {
            width,
            height,
            rgba: pixels,
        })
    }

    /// Reads the screen the studio records and keeps it for the sources the
    /// show names as external.
    ///
    /// The capture is the live one the product makes for the studio, so a
    /// projector shows the screen as it is now. A host that cannot be
    /// captured leaves the external sources undrawn rather than failing the
    /// projector.
    pub fn refresh_live(&mut self) {
        let Ok(rect) = DisplaySource::primary_display() else {
            return;
        };
        let clock: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
        let mut source = DisplaySource::new(rect, clock);
        let Ok(Some(frame)) = source.read_frame() else {
            return;
        };
        for id in self.external_sources() {
            // The capture reads a pixel as blue, green, red and alpha, the
            // layout the compositor takes as it is.
            let live = Frame {
                width: frame.width,
                height: frame.height,
                format: PixelFormat::Bgra8,
                data: frame.bgra.clone(),
            };
            self.frames.insert(&id, live);
        }
    }

    /// The names of the sources the show names as external.
    fn external_sources(&self) -> Vec<String> {
        let mut names = Vec::new();
        for scene in &self.collection.scenes {
            for source in &scene.sources {
                if matches!(source.content, SourceContent::External) && !names.contains(&source.id)
                {
                    names.push(source.id.clone());
                }
            }
        }
        names
    }

    /// The frame of one source of the show.
    fn source_frame(&mut self, name: &str) -> R<Frame> {
        let source = self
            .collection
            .scenes
            .iter()
            .flat_map(|scene| scene.sources.iter())
            .find(|source| source.id == name || source.name == name)
            .cloned()
            .ok_or_else(|| format!("the show holds no source named '{name}'"))?;
        match &source.content {
            SourceContent::Color(colour) => Ok(Frame::solid(
                self.compositor.width,
                self.compositor.height,
                PixelFormat::Rgba8,
                *colour,
            )),
            SourceContent::Scene(scene) => self.compositor.render_scene(scene, &mut self.frames),
            SourceContent::External => self
                .frames
                .get(&source.id)
                .cloned()
                .ok_or_else(|| format!("the source '{name}' has no live frame to show")),
        }
    }

    /// The scenes of the show side by side in one picture.
    fn multiview(&mut self) -> R<Frame> {
        let scenes = self.collection.scenes.clone();
        if scenes.is_empty() {
            return Err("the show holds no scene to show side by side".to_owned());
        }
        let count = scenes.len() as u32;
        let columns = (count as f32).sqrt().ceil() as u32;
        let rows = count.div_ceil(columns);
        let cell_width = (self.compositor.width / columns).max(1);
        let cell_height = (self.compositor.height / rows).max(1);
        let mut canvas = Frame::new(self.compositor.width, self.compositor.height, PixelFormat::Rgba8);
        for (index, scene) in scenes.iter().enumerate() {
            let frame = self.compositor.render_scene(&scene.id, &mut self.frames)?;
            let rgba = match frame.format {
                PixelFormat::Rgba8 => frame.data.clone(),
                _ => frame.to_rgba(),
            };
            let cell = resize_pixels(&rgba, frame.width, frame.height, cell_width, cell_height)?;
            let column = index as u32 % columns;
            let row = index as u32 / columns;
            let left = column * cell_width;
            let top = row * cell_height;
            for line in 0..cell_height as usize {
                let source = line * cell_width as usize * 4;
                let target = ((top as usize + line) * canvas.width as usize + left as usize) * 4;
                let end = target + cell_width as usize * 4;
                if end <= canvas.data.len() {
                    canvas.data[target..end].copy_from_slice(&cell[source..source + cell_width as usize * 4]);
                }
            }
        }
        Ok(canvas)
    }
}
