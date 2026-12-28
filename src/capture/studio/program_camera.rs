//! One camera owner per Studio. The live path hands off a reference to the
//! already composed monitor image. A stalled reader never queues old frames.
use crate::screen_capture::{
    config::EngineSettings,
    frame::{Frame, R},
    studio::{
        recorder,
        scene::{Scene, SceneSet},
        StudioSession,
    },
};
use disc_library::memory_budget;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// The producer owns two publication slots. The monitor Arc already belongs
// to capture. Account for shared pages once, independent of reader count.
struct CameraMemory {
    _lease: memory_budget::BudgetLease,
}

impl CameraMemory {
    fn acquire(w: u32, h: u32) -> R<Self> {
        let bytes = u64::from(w.max(64))
            .saturating_mul(u64::from(h.max(64)))
            .saturating_mul(if cfg!(windows) { 8 } else { 4 })
            .saturating_add(64);
        Ok(Self {
            _lease: memory_budget::BudgetLease::reserve("studio.program_camera", bytes, false)?,
        })
    }
}

/// Which Studio bus feeds the virtual camera producer, matching
/// `output.virtual_camera_source` (`program`, `preview`, `scene`).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum FeedSource {
    #[default]
    Program,
    Preview,
    Scene(String),
}

impl FeedSource {
    pub fn from_settings(source: &str, scene: &str) -> Self {
        match source.trim().to_ascii_lowercase().as_str() {
            "preview" => Self::Preview,
            "scene" => Self::Scene(scene.trim().to_owned()),
            _ => Self::Program,
        }
    }

    pub fn as_key(&self) -> &'static str {
        match self {
            Self::Program => "program",
            Self::Preview => "preview",
            Self::Scene(_) => "scene",
        }
    }

    /// Resolve which scene index in `scenes` this virtual camera source should
    /// publish. Returns an error when an explicitly requested scene does not exist.
    pub fn resolve_scene_index(&self, scenes: &SceneSet, preview_scene: Option<&str>) -> R<usize> {
        if scenes.scenes.is_empty() {
            return Err("No scenes are available for virtual camera output".into());
        }
        let find_named = |target: &str| -> Option<usize> {
            let trimmed = target.trim();
            if let Ok(idx) = trimmed.parse::<usize>() {
                if idx < scenes.scenes.len() {
                    return Some(idx);
                }
            }
            scenes
                .scenes
                .iter()
                .position(|s| s.name == trimmed)
                .or_else(|| {
                    scenes
                        .scenes
                        .iter()
                        .position(|s| s.name.eq_ignore_ascii_case(trimmed))
                })
        };
        match self {
            Self::Program => Ok(scenes.active.min(scenes.scenes.len() - 1)),
            Self::Preview => {
                if let Some(target) = preview_scene.map(str::trim).filter(|s| !s.is_empty()) {
                    return find_named(target)
                        .ok_or_else(|| format!("Preview scene '{target}' does not exist"));
                }
                let active = scenes.active.min(scenes.scenes.len() - 1);
                Ok(scenes
                    .scenes
                    .iter()
                    .enumerate()
                    .find(|(idx, s)| *idx != active && !s.layers.is_empty())
                    .or_else(|| {
                        scenes
                            .scenes
                            .iter()
                            .enumerate()
                            .find(|(idx, _)| *idx != active)
                    })
                    .map(|(idx, _)| idx)
                    .unwrap_or(active))
            }
            Self::Scene(name) => {
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    Ok(0)
                } else {
                    find_named(trimmed)
                        .ok_or_else(|| format!("Virtual camera scene '{trimmed}' does not exist"))
                }
            }
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct Status {
    pub frames: u64,
    pub ipc_frames: u64,
    pub ring_frames: u64,
    pub ring_depth: usize,
    pub ring_error: Option<String>,
    pub active: bool,
    pub detail: String,
    pub resolved_scene: String,
}

pub enum Picture {
    Composed(Arc<Frame>, String),
    // Open a preview-only input on the camera thread. A receiver waiting for
    // a peer must never stall the program or its audio timeline.
    Separate(Scene),
}

#[derive(Default)]
struct Input {
    latest: Option<(Picture, u32)>,
    revision: u64,
    cancelled: Arc<AtomicBool>,
    transition: Option<super::PreparedTransition>,
    producers: usize,
    ring_capacity: Option<usize>,
    feed_source: FeedSource,
    preview_scene: Option<String>,
}

impl Input {
    fn invalidate(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.cancelled = Arc::new(AtomicBool::new(false));
        self.revision = self.revision.wrapping_add(1);
        self.latest = None;
        self.transition = None;
    }
}

#[derive(Default)]
pub struct Camera {
    input: Arc<Mutex<Input>>,
    status: Arc<Mutex<Status>>,
    worker: Option<(Arc<AtomicBool>, JoinHandle<()>)>,
    standalone: bool,
}

impl Camera {
    pub fn set_ring_capacity(&self, settings: &disc_library::settings_registry::SettingsRegistry) {
        use disc_library::streaming_outputs::{OperationState, StreamingLimits, VcamRecord};
        let saved = settings
            .get_text("streaming_outputs")
            .ok()
            .and_then(|raw| {
                OperationState::from_text_with_limits(&raw, StreamingLimits::uncapped()).ok()
            })
            .map_or_else(
                || VcamRecord::default().buffer_frames,
                |state| state.vcam.buffer_frames,
            );
        let limit = StreamingLimits::from_registry(settings).effective_max_buffer_frames();
        self.input
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ring_capacity = Some(limit.map_or(saved, |max| saved.min(max as usize)));
    }

    pub fn status(&self) -> Status {
        self.status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn is_running(&self) -> bool {
        self.worker
            .as_ref()
            .is_some_and(|(_, worker)| !worker.is_finished())
    }

    pub fn set_feed_source(&self, source: FeedSource, preview_scene: Option<String>) {
        let mut input = self.input.lock().unwrap_or_else(|e| e.into_inner());
        if input.feed_source != source || input.preview_scene != preview_scene {
            input.feed_source = source;
            input.preview_scene = preview_scene;
            input.invalidate();
            self.status
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .resolved_scene
                .clear();
            if let Some((_, worker)) = &self.worker {
                worker.thread().unpark();
            }
        }
    }

    pub fn set_preview_scene(&self, preview_scene: Option<String>) {
        let mut input = self.input.lock().unwrap_or_else(|e| e.into_inner());
        if input.preview_scene != preview_scene {
            input.preview_scene = preview_scene;
            if input.feed_source == FeedSource::Preview {
                input.invalidate();
                self.status
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .resolved_scene
                    .clear();
                if let Some((_, worker)) = &self.worker {
                    worker.thread().unpark();
                }
            }
        }
    }

    pub fn feed_source(&self) -> (FeedSource, Option<String>, u64) {
        let input = self.input.lock().unwrap_or_else(|e| e.into_inner());
        (
            input.feed_source.clone(),
            input.preview_scene.clone(),
            input.revision,
        )
    }

    pub fn report_source_error(&self, message: String) {
        let mut state = self.status.lock().unwrap_or_else(|e| e.into_inner());
        state.active = false;
        state.detail = format!("Camera unavailable. {message}");
        state.resolved_scene.clear();
    }

    pub fn configure(&mut self, enabled: bool, settings: &EngineSettings, standalone: bool) {
        if !enabled {
            self.stop();
            return;
        }
        if self
            .worker
            .as_ref()
            .is_some_and(|(_, worker)| !worker.is_finished())
            && (!standalone || self.standalone)
        {
            return;
        }
        self.stop();
        self.standalone = standalone;
        let input = self.input.clone();
        let status = Arc::new(Mutex::new(Status {
            detail: "Starting camera".into(),
            ..Default::default()
        }));
        self.status = status.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        let settings = settings.clone();
        let result = thread::Builder::new()
            .name("Program camera".into())
            .spawn(move || {
                if let Err(e) = run(&settings, &input, &status, &cancel, standalone) {
                    let mut state = status.lock().unwrap_or_else(|e| e.into_inner());
                    state.detail = format!("Camera unavailable. {e}");
                    state.active = false;
                }
            });
        match result {
            Ok(worker) => self.worker = Some((stop, worker)),
            Err(e) => self.status.lock().unwrap().detail = format!("Camera unavailable. {e}"),
        }
    }

    fn stop(&mut self) {
        if let Some((stop, worker)) = self.worker.take() {
            stop.store(true, Ordering::Release);
            self.input
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .invalidate();
            worker.thread().unpark();
            // No worker acquires the Studio state or capture control locks.
            let _ = worker.join();
            let mut status = self.status.lock().unwrap_or_else(|e| e.into_inner());
            status.active = false;
            status.ring_depth = 0;
            status.ring_error = None;
            status.detail.clear();
            status.resolved_scene.clear();
        }
        self.standalone = false;
    }

    pub fn scene(&self, transition: Option<super::PreparedTransition>) {
        let mut input = self.input.lock().unwrap();
        input.invalidate();
        // Attached recorders blend the program themselves. Only an active
        // camera-only session needs to retain the prepared media until take.
        input.transition =
            transition.filter(|_| self.standalone && input.producers == 0 && self.is_running());
        if let Some((_, worker)) = &self.worker {
            worker.thread().unpark();
        }
    }

    pub fn attach(&mut self, enabled: bool, settings: &EngineSettings) {
        {
            let mut input = self.input.lock().unwrap();
            if input.producers == 0 {
                input.invalidate();
            }
            input.producers += 1;
        }
        if enabled
            && self
                .worker
                .as_ref()
                .is_none_or(|(_, worker)| worker.is_finished())
        {
            self.configure(true, settings, false);
        }
    }

    pub fn detach(&mut self) {
        let remaining = {
            let mut input = self.input.lock().unwrap();
            input.producers = input.producers.saturating_sub(1);
            if input.producers == 0 {
                input.invalidate();
            }
            input.producers
        };
        if remaining == 0 && !self.standalone {
            self.stop();
        }
    }

    pub fn publish(&self, picture: R<Picture>, fps: u32, revision: u64) {
        if let Some((_, worker)) = &self.worker {
            if worker.is_finished() {
                return;
            }
            let mut input = self.input.lock().unwrap();
            if input.revision != revision {
                return;
            }
            match picture {
                Ok(picture) => input.latest = Some((picture, fps)),
                Err(message) => {
                    input.latest = None;
                    self.report_source_error(message);
                }
            }
            worker.thread().unpark();
        }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run(
    settings: &EngineSettings,
    input: &Mutex<Input>,
    status: &Mutex<Status>,
    stop: &Arc<AtomicBool>,
    standalone: bool,
) -> R<()> {
    #[cfg(windows)]
    let _mf = disc_os_ffi::capture_win::MfSession::start()?;
    let _device_lease = disc_library::streaming_outputs::ProgramCameraLease::acquire();
    let start = Instant::now();
    let clock = Arc::new(AtomicU64::new(0));
    let mut session: Option<StudioSession> = None;
    let mut separate: Option<(Scene, StudioSession)> = None;
    let mut revision = 0;
    let mut sequence = 0;
    let mut output: Option<(u32, u32, u32, Device, CameraMemory)> = None;
    while !stop.load(Ordering::Acquire) {
        let tick = Instant::now();
        let (live, producers, change, feed_source, preview_scene, cancelled, ring_capacity) = {
            let mut slot = input.lock().unwrap();
            let change =
                (slot.revision != revision).then(|| (slot.revision, slot.transition.take()));
            (
                slot.latest.take(),
                slot.producers,
                change,
                slot.feed_source.clone(),
                slot.preview_scene.clone(),
                slot.cancelled.clone(),
                slot.ring_capacity,
            )
        };
        let pts = start.elapsed().as_millis() as u64;
        let (frame, fps, resolved_scene) = if producers != 0 || !standalone {
            session = None;
            if let Some((rev, _)) = change {
                revision = rev;
                separate = None;
            }
            let Some((picture, fps)) = live else {
                thread::park_timeout(Duration::from_millis(100));
                continue;
            };
            match picture {
                Picture::Composed(frame, name) => {
                    separate = None;
                    (frame, fps, name)
                }
                Picture::Separate(scene) => {
                    clock.store(pts, Ordering::Relaxed);
                    let result = (|| -> R<Frame> {
                        if separate
                            .as_ref()
                            .is_none_or(|(previous, _)| previous != &scene)
                        {
                            separate = None;
                            let scenes = SceneSet {
                                active: 0,
                                scenes: vec![scene.clone()],
                            };
                            let mut next = StudioSession::load_with_scenes(settings, scenes)?;
                            let runtime_reg = crate::engine_cli::runtime_settings().ok();
                            recorder::register_scene_sources(
                                &mut next,
                                settings,
                                &clock,
                                None,
                                &cancelled,
                                runtime_reg.as_ref(),
                            )?;
                            separate = Some((scene.clone(), next));
                        }
                        Ok(separate.as_mut().unwrap().1.step(pts, None)?.canvas)
                    })();
                    match result {
                        Ok(frame) => (Arc::new(frame), fps, scene.name),
                        Err(_) if cancelled.load(Ordering::Acquire) => continue,
                        Err(error) => {
                            let mut state = status.lock().unwrap_or_else(|e| e.into_inner());
                            state.active = false;
                            state.resolved_scene.clear();
                            state.detail = format!("Camera unavailable. {error}");
                            continue;
                        }
                    }
                }
            }
        } else {
            separate = None;
            // Camera-only operation uses the same source registry, filters,
            // transitions and output scaling, with no audio or file encoder.
            clock.store(pts, Ordering::Relaxed);
            if session.is_none() || change.is_some() {
                let previous = session.as_ref().and_then(|s| s.scenes().active_scene());
                let mut scenes = SceneSet::load_or_default()?;
                let from = previous.and_then(|scene| {
                    scenes
                        .scenes
                        .iter()
                        .position(|candidate| candidate.name == scene.name)
                });
                // Register the selected camera bus, including inputs that are
                // opened only on the active scene (e.g. network receivers).
                scenes.active =
                    feed_source.resolve_scene_index(&scenes, preview_scene.as_deref())?;
                let mut next = StudioSession::load_with_scenes(settings, scenes)?;
                if matches!(&change, Some((_, Some(_)))) && from.is_some() {
                    // Retain outgoing file and receiver inputs for the blend.
                    if let Some(previous) = session.as_mut() {
                        next.registry = std::mem::take(&mut previous.registry);
                    }
                }
                let runtime_reg = crate::engine_cli::runtime_settings().ok();
                if let Err(error) = recorder::register_scene_sources(
                    &mut next,
                    settings,
                    &clock,
                    None,
                    &cancelled,
                    runtime_reg.as_ref(),
                ) {
                    if cancelled.load(Ordering::Acquire) {
                        continue;
                    }
                    return Err(error);
                }
                if let Some((rev, transition)) = change {
                    revision = rev;
                    if feed_source == FeedSource::Program {
                        if let (Some(index), Some(effect)) = (from, transition) {
                            next.begin_transition(index, effect, pts);
                        }
                    }
                }
                session = Some(next);
            }
            let active_session = session.as_mut().unwrap();
            let scene_name = active_session
                .scenes()
                .active_scene()
                .ok_or("Missing camera scene")?
                .name
                .clone();
            let frame = active_session.step(pts, None)?.canvas;
            (Arc::new(frame), settings.studio.fps.max(1), scene_name)
        };
        // A slow source can finish opening after the operator switches buses.
        // Do not publish its stale picture under the new selection.
        if stop.load(Ordering::Acquire) || cancelled.load(Ordering::Acquire) {
            continue;
        }
        let (w, h) = (frame.width, frame.height);
        // The recording ring is an independent consumer of the selected
        // picture. The lease ensures it cannot open a second device. Neither
        // ring pressure nor a failed conversion may suppress device delivery.
        if producers != 0 {
            let receipt = match ring_capacity {
                Some(capacity) => crate::streaming_backend::publish_recorder_frame(
                    sequence,
                    w,
                    h,
                    fps,
                    pts,
                    &frame.bgra,
                    capacity,
                ),
                None => crate::streaming_backend::publish_live_recorder_vcam_frame(
                    sequence,
                    w,
                    h,
                    fps,
                    pts,
                    &frame.bgra,
                ),
            };
            sequence = sequence.wrapping_add(1);
            if cancelled.load(Ordering::Acquire) || stop.load(Ordering::Acquire) {
                continue;
            }
            let mut state = status.lock().unwrap_or_else(|e| e.into_inner());
            match receipt {
                Ok(receipt) => {
                    state.ring_depth = receipt.ring_depth;
                    state.ring_frames += u64::from(receipt.accepted);
                    state.ring_error = None;
                }
                Err(error) => state.ring_error = Some(error),
            }
        }
        if output
            .as_ref()
            .is_none_or(|(width, height, rate, ..)| (*width, *height, *rate) != (w, h, fps))
        {
            drop(output.take());
            let residency = CameraMemory::acquire(w, h)?;
            output = Some((w, h, fps, Device::open(w, h)?, residency));
        }
        let device = &mut output.as_mut().unwrap().3;
        let active = device.write(&frame, fps, pts)?;
        {
            let mut state = status.lock().unwrap();
            if cancelled.load(Ordering::Acquire) {
                continue;
            }
            let label = device.label();
            if state.active != active
                || state.frames + state.ipc_frames == 0
                || state.detail != label
            {
                state.detail = label;
            }
            state.active = active;
            state.frames += u64::from(active);
            state.ipc_frames += u64::from(cfg!(windows));
            if !resolved_scene.is_empty() {
                state.resolved_scene = resolved_scene;
            }
        }
        if !active && producers == 0 && input.lock().unwrap().producers == 0 {
            // An unregistered device must not keep capturing the desktop.
            break;
        }
        if producers == 0 {
            thread::park_timeout(
                Duration::from_secs_f64(1.0 / fps as f64).saturating_sub(tick.elapsed()),
            );
        }
    }
    Ok(())
}

#[cfg(windows)]
struct Device(disc_os_ffi::vcam_win::WindowsVirtualCamera);
#[cfg(windows)]
impl Device {
    fn open(w: u32, h: u32) -> R<Self> {
        disc_os_ffi::vcam_win::WindowsVirtualCamera::open(w, h).map(Self)
    }
    fn write(&mut self, frame: &Frame, fps: u32, pts: u64) -> R<bool> {
        self.0
            .publish_bgra(frame.width, frame.height, fps, pts, &frame.bgra)?;
        Ok(self.0.device_active())
    }
    fn label(&self) -> String {
        self.0.status_label()
    }
}

#[cfg(target_os = "linux")]
struct Device(std::fs::File, std::path::PathBuf);
#[cfg(target_os = "linux")]
impl Device {
    fn open(w: u32, h: u32) -> R<Self> {
        let path = recorder::detect_linux_v4l2_loopback().ok_or("No video output device")?;
        let file = disc_os_ffi::camera_output::open(&path, w, h)?;
        Ok(Self(file, path))
    }
    fn write(&mut self, frame: &Frame, _fps: u32, _pts: u64) -> R<bool> {
        use std::io::Write;
        let n = self.0.write(&frame.bgra).map_err(|e| e.to_string())?;
        if n != frame.bgra.len() {
            return Err("Incomplete video output frame".into());
        }
        Ok(true)
    }
    fn label(&self) -> String {
        format!("Program camera on {}", self.1.display())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screen_capture::studio::{
        scene::{Layer, Scene, SourceSpec},
        sources::SourceKind,
    };

    fn two_scene_set() -> SceneSet {
        let mut front = Scene::new("Front", 128, 96);
        front.layers.push(Layer::full_canvas(
            "Backdrop",
            SourceSpec {
                kind: SourceKind::Color,
                id: "FF0000".into(),
            },
            128,
            96,
        ));
        let mut side = Scene::new("Side", 128, 96);
        side.layers.push(Layer::full_canvas(
            "Backdrop",
            SourceSpec {
                kind: SourceKind::Color,
                id: "0000FF".into(),
            },
            128,
            96,
        ));
        SceneSet {
            active: 0,
            scenes: vec![front, side],
        }
    }

    #[test]
    fn feed_source_resolves_program_preview_and_pinned_scene() {
        let mut set = two_scene_set();
        assert_eq!(
            FeedSource::Program.resolve_scene_index(&set, None).unwrap(),
            0
        );
        // Default preview picks a non-active scene when multiple scenes exist.
        assert_eq!(
            FeedSource::Preview.resolve_scene_index(&set, None).unwrap(),
            1
        );
        // Explicit preview scene overrides the default.
        assert_eq!(
            FeedSource::Preview
                .resolve_scene_index(&set, Some("Front"))
                .unwrap(),
            0
        );
        // Pinned scene stays on "Front" even when Program switches to "Side".
        set.active = 1;
        assert_eq!(
            FeedSource::Program.resolve_scene_index(&set, None).unwrap(),
            1
        );
        assert_eq!(
            FeedSource::Scene("Front".into())
                .resolve_scene_index(&set, None)
                .unwrap(),
            0
        );
        // Empty pinned scene pins to scene 0 rather than following Program.
        assert_eq!(
            FeedSource::Scene(String::new())
                .resolve_scene_index(&set, None)
                .unwrap(),
            0
        );
        // Unknown pinned or preview scene fails truthfully.
        assert!(FeedSource::Scene("Missing".into())
            .resolve_scene_index(&set, None)
            .is_err());
        assert!(FeedSource::Preview
            .resolve_scene_index(&set, Some("Missing"))
            .is_err());
    }
}
