//! One camera owner per Studio. The live path hands off a reference to the
//! already composed monitor image. A stalled reader never queues old frames.
use crate::screen_capture::{
    config::EngineSettings,
    frame::{Frame, R},
    studio::{recorder, StudioSession},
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
struct CameraMemory;

impl CameraMemory {
    fn acquire(w: u32, h: u32) -> R<Self> {
        let bytes = u64::from(w.max(64))
            .saturating_mul(u64::from(h.max(64)))
            .saturating_mul(if cfg!(windows) { 8 } else { 4 })
            .saturating_add(64);
        memory_budget::load_shared("studio.program_camera", bytes, 0).map_err(|e| {
            format!(
                "Camera needs {bytes} bytes under the current {} byte budget",
                e.ceiling
            )
        })?;
        Ok(Self)
    }
}

impl Drop for CameraMemory {
    fn drop(&mut self) {
        memory_budget::unload_shared("studio.program_camera");
    }
}

#[derive(Default, Clone, Debug)]
pub struct Status {
    pub frames: u64,
    pub ipc_frames: u64,
    pub active: bool,
    pub detail: String,
}

#[derive(Default)]
struct Input {
    latest: Option<(Arc<Frame>, u32)>,
    revision: u64,
    transition: Option<(String, u64)>,
    producers: usize,
}

#[derive(Default)]
pub struct Camera {
    input: Arc<Mutex<Input>>,
    status: Arc<Mutex<Status>>,
    worker: Option<(Arc<AtomicBool>, JoinHandle<()>)>,
    standalone: bool,
}

impl Camera {
    pub fn status(&self) -> Status {
        self.status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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
            worker.thread().unpark();
            // No worker acquires the Studio state or capture control locks.
            let _ = worker.join();
            self.input.lock().unwrap().latest = None;
            let mut status = self.status.lock().unwrap_or_else(|e| e.into_inner());
            status.active = false;
            status.detail.clear();
        }
        self.standalone = false;
    }

    pub fn scene(&self, transition: Option<(String, u64)>) {
        let mut input = self.input.lock().unwrap();
        input.revision = input.revision.wrapping_add(1);
        input.transition = transition;
    }

    pub fn attach(&mut self, enabled: bool, settings: &EngineSettings) {
        self.input.lock().unwrap().producers += 1;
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
            input.producers
        };
        if remaining == 0 && !self.standalone {
            self.stop();
        }
    }

    pub fn publish(&self, frame: &Arc<Frame>, fps: u32) {
        if let Some((_, worker)) = &self.worker {
            if worker.is_finished() {
                return;
            }
            self.input.lock().unwrap().latest = Some((frame.clone(), fps));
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
    let start = Instant::now();
    let clock = Arc::new(AtomicU64::new(0));
    let mut session: Option<StudioSession> = None;
    let mut revision = 0;
    let mut output: Option<(u32, u32, u32, Device, CameraMemory)> = None;
    while !stop.load(Ordering::Acquire) {
        let tick = Instant::now();
        let (live, producers, change) = {
            let mut slot = input.lock().unwrap();
            let change =
                (slot.revision != revision).then(|| (slot.revision, slot.transition.clone()));
            (slot.latest.take(), slot.producers, change)
        };
        let pts = start.elapsed().as_millis() as u64;
        let (frame, fps) = if producers != 0 || !standalone {
            session = None;
            let Some(frame) = live else {
                thread::park_timeout(Duration::from_millis(100));
                continue;
            };
            frame
        } else {
            // Camera-only operation uses the same source registry, filters,
            // transitions and output scaling, with no audio or file encoder.
            clock.store(pts, Ordering::Relaxed);
            if session.is_none() || change.is_some() {
                let previous = session.as_ref().map(|s| s.scenes().active);
                let mut next = StudioSession::load(settings)?;
                recorder::register_scene_sources(&mut next, settings, &clock, None, stop)?;
                if let Some((rev, transition)) = change {
                    revision = rev;
                    if let (Some(index), Some((kind, ms))) = (previous, transition) {
                        next.begin_transition(index, &kind, ms, Some(pts));
                    }
                }
                session = Some(next);
            }
            let frame = session.as_mut().unwrap().step(pts, None)?.canvas;
            (Arc::new(frame), settings.studio.fps.max(1))
        };
        let (w, h) = (frame.width, frame.height);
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
            if state.active != active || state.frames + state.ipc_frames == 0 {
                state.detail = device.label();
            }
            state.active = active;
            state.frames += u64::from(active);
            state.ipc_frames += u64::from(cfg!(windows));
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
