//! A monitor attaches to one running output, even when a recording and a
//! stream coexist. The recorder shares its immutable canvas. All picture
//! conversion, detection and disk work runs off the capture thread.
use super::*;
use crate::media_pipeline::{color, mp4::PcmDepth};
use std::sync::{Arc, Mutex, Weak, mpsc};
use std::thread::JoinHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    Capture,
    Stream,
}

pub trait Canvas: Send + Sync {
    fn size(&self) -> (usize, usize);
    fn bgra(&self) -> &[u8];
}

#[derive(Clone, Debug)]
pub struct Status {
    pub state: &'static str,
    pub feed: Option<Feed>,
    pub report: Report,
    pub error: Option<String>,
}

#[derive(Clone, Copy)]
struct Clock {
    fps: u32,
    rate: u32,
    channels: u16,
}

struct Packet {
    pts: u64,
    picture: Option<Arc<dyn Canvas>>,
    audio_pts: u64,
    samples: Vec<i16>,
    _lease: BudgetLease,
}

struct Port {
    feed: Feed,
    clock: Clock,
    sender: Mutex<Option<(mpsc::Sender<R<Packet>>, bool)>>,
}

struct Job {
    port: Weak<Port>,
    status: Arc<Mutex<Status>>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

static PORTS: Mutex<Vec<Weak<Port>>> = Mutex::new(Vec::new());
static JOB: Mutex<Option<Job>> = Mutex::new(None);

pub struct Program(Arc<Port>);

impl Program {
    pub fn new(feed: Feed, fps: u32, rate: u32, channels: u16) -> Self {
        let port = Arc::new(Port {
            feed,
            clock: Clock {
                fps,
                rate,
                channels,
            },
            sender: Mutex::new(None),
        });
        PORTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(&port));
        Self(port)
    }

    pub fn attached(&self) -> bool {
        self.0
            .sender
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn picture<T: Canvas + 'static>(
        &self,
        pts: u64,
        picture: &Arc<T>,
        audio_pts: u64,
        samples: &[i16],
    ) {
        self.send(pts, Some(picture.clone()), audio_pts, samples);
    }

    pub fn audio_tail(&self, pts: u64, samples: &[i16]) {
        self.send(pts, None, pts, samples);
    }

    fn send(&self, pts: u64, picture: Option<Arc<dyn Canvas>>, audio_pts: u64, samples: &[i16]) {
        let mut guard = self.0.sender.lock().unwrap_or_else(|e| e.into_inner());
        let Some((tx, yolo)) = guard.as_ref() else {
            return;
        };
        let bytes = picture
            .as_ref()
            .map_or(0, |p| p.bgra().len())
            .saturating_add(size_of_val(samples));
        let packet = BudgetLease::reserve("live_highlight_clips:queue", bytes as u64, *yolo)
            .and_then(|lease| {
                let mut audio = Vec::new();
                audio
                    .try_reserve_exact(samples.len())
                    .map_err(|e| e.to_string())?;
                audio.extend_from_slice(samples);
                Ok(Packet {
                    pts,
                    picture,
                    audio_pts,
                    samples: audio,
                    _lease: lease,
                })
            });
        let failed = packet.is_err();
        if tx.send(packet).is_err() || failed {
            *guard = None;
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        PORTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|p| !p.ptr_eq(&Arc::downgrade(&self.0)));
        let _ = end(false, Some(&self.0));
    }
}

pub fn status() -> Status {
    let guard = JOB.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = guard.as_ref() {
        return job.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
    }
    Status {
        state: "idle",
        feed: None,
        report: Report::default(),
        error: None,
    }
}

pub fn start(feed: Feed, dir: &Path, settings: Settings) -> R<Status> {
    settings.validate()?;
    if !dir.is_dir() {
        return Err(format!("Missing output folder {}", dir.display()));
    }
    let mut slot = JOB.lock().unwrap_or_else(|e| e.into_inner());
    if slot
        .as_ref()
        .is_some_and(|j| j.thread.as_ref().is_some_and(|t| !t.is_finished()))
    {
        return Err("Highlight clipping is already running".into());
    }
    let ports = PORTS.lock().unwrap_or_else(|e| e.into_inner());
    let port = ports
        .iter()
        .rev()
        .filter_map(Weak::upgrade)
        .find(|p| p.feed == feed)
        .ok_or("Start the selected capture or stream before attaching highlights")?;
    let clock = port.clock;
    if clock.fps == 0 || clock.channels == 0 || clock.rate == 0 {
        return Err("The live feed has an invalid media clock".into());
    }
    let schedule = settings.schedule()?;
    let initial = Status {
        state: "running",
        feed: Some(feed),
        error: None,
        report: Report {
            timescale: 1000,
            workers: schedule.workers,
            ..Report::default()
        },
    };
    let status = Arc::new(Mutex::new(initial.clone()));
    let cancel = Arc::new(AtomicBool::new(false));
    let view = status.clone();
    let stop = cancel.clone();
    let dir = dir.to_owned();
    let budget = settings.budget();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::Builder::new()
        .name("highlights".into())
        .spawn(move || {
            let _budget = memory_budget::enter_local_config(budget);
            let result =
                schedule.run(|| run(rx, &dir, settings, clock, schedule.clone(), &view, &stop));
            let mut status = view.lock().unwrap_or_else(|e| e.into_inner());
            status.report.pending = false;
            match result {
                Ok(Some(report)) => {
                    status.report = report;
                    status.state = "stopped";
                }
                Ok(None) => status.state = "stopped",
                Err(_) if stop.load(Ordering::Acquire) => status.state = "cancelled",
                Err(e) => {
                    status.error = Some(e);
                    status.state = "failed";
                }
            }
        })
        .map_err(|e| format!("Cannot start highlight clipping: {e}"))?;
    *port.sender.lock().unwrap_or_else(|e| e.into_inner()) = Some((tx, budget.mode.is_yolo()));
    *slot = Some(Job {
        port: Arc::downgrade(&port),
        status,
        cancel,
        thread: Some(thread),
    });
    Ok(initial)
}

pub fn stop() -> R<Status> {
    end(false, None)
}
pub fn cancel() -> R<Status> {
    end(true, None)
}

fn end(abort: bool, owner: Option<&Arc<Port>>) -> R<Status> {
    let mut slot = JOB.lock().unwrap_or_else(|e| e.into_inner());
    let job = slot.as_mut().ok_or("No live highlight session")?;
    if owner.is_some_and(|p| !job.port.ptr_eq(&Arc::downgrade(p))) {
        return Err("Different live feed".into());
    }
    if abort {
        job.cancel.store(true, Ordering::Release);
    }
    if let Some(port) = job.port.upgrade() {
        port.sender.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
    if let Some(thread) = job.thread.take() {
        if thread.join().is_err() {
            let mut view = job.status.lock().unwrap_or_else(|e| e.into_inner());
            view.state = "failed";
            view.error = Some("Highlight worker stopped unexpectedly".into());
        }
    }
    let result = job.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match &result.error {
        Some(e) => Err(e.clone()),
        None => Ok(result),
    }
}

struct Audio {
    cursor: Option<u64>,
    blocks: VecDeque<(u64, Vec<i16>, BudgetLease)>,
}

impl Audio {
    fn push(&mut self, clock: Clock, pts: u64, samples: Vec<i16>) -> R<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let ch = clock.channels as usize;
        if samples.len() % ch != 0 {
            return Err("Incomplete program audio frame".into());
        }
        // Recorder timestamps are integral milliseconds. Keep the exact
        // running sample clock between adjacent, rounded packet timestamps.
        let at = rescale(pts, 1000, clock.rate);
        let start = self
            .cursor
            .filter(|s| s.abs_diff(at) <= u64::from(clock.rate).div_ceil(1000))
            .unwrap_or(at);
        self.cursor = Some(start.saturating_add((samples.len() / ch) as u64));
        let lease = BudgetLease::reserve(
            "live_highlight_clips:audio",
            size_of_val(&*samples) as u64,
            false,
        )?;
        self.blocks.push_back((start, samples, lease));
        Ok(())
    }

    fn span(&mut self, clock: Clock, start: u64, end: u64) -> R<Vec<f64>> {
        let ch = clock.channels as usize;
        let from = rescale(start, 1000, clock.rate);
        let until = rescale(end, 1000, clock.rate);
        let len = usize::try_from(until - from)
            .ok()
            .and_then(|n| n.checked_mul(ch))
            .ok_or("Audio interval overflow")?;
        let mut result = Vec::new();
        result.try_reserve_exact(len).map_err(|e| e.to_string())?;
        result.resize(len, 0.0);
        while let Some((at, samples, _)) = self.blocks.front() {
            if *at >= until {
                break;
            }
            let stop = at.saturating_add((samples.len() / ch) as u64);
            let a = from.max(*at);
            let b = until.min(stop);
            if b > a {
                let dest = (a - from) as usize * ch;
                let src = (a - *at) as usize * ch;
                for (dst, &s) in result[dest..]
                    .iter_mut()
                    .zip(&samples[src..])
                    .take((b - a) as usize * ch)
                {
                    *dst = f64::from(s) / 32768.0;
                }
            }
            if stop > until {
                break;
            }
            self.blocks.pop_front();
        }
        Ok(result)
    }
}

fn run(
    rx: mpsc::Receiver<R<Packet>>,
    dir: &Path,
    settings: Settings,
    clock: Clock,
    schedule: ConversionSchedule,
    view: &Mutex<Status>,
    cancel: &AtomicBool,
) -> R<Option<Report>> {
    let mut session = None;
    let mut previous: Option<Packet> = None;
    let mut sound = Audio {
        cursor: None,
        blocks: VecDeque::new(),
    };
    loop {
        let mut incoming = rx.recv().ok().transpose()?;
        check_cancel(cancel)?;
        if let Some(packet) = &mut incoming {
            sound.push(clock, packet.audio_pts, std::mem::take(&mut packet.samples))?;
            if packet.picture.is_none() {
                continue;
            }
        }
        if let Some(packet) = previous.take() {
            let canvas = packet.picture.unwrap();
            let (width, height) = canvas.size();
            let start = packet.pts;
            // Live timestamps use a 1000 Hz (1 ms) timescale; ISO/IEC 14496-12 §8.6.1.2
            // stts requires a positive sample_delta of at least 1 tick.
            let delta = (1000.0 / clock.fps as f64).round().max(1.0) as u32;
            let end = incoming
                .as_ref()
                .map_or_else(|| start.saturating_add(delta as u64), |p| p.pts);
            if session.is_none() {
                let spec = AudioTrackSpec::pcm(
                    "Program mix",
                    *b"und",
                    clock.rate,
                    clock.channels,
                    PcmDepth::Bits16,
                );
                let format = Format {
                    width,
                    height,
                    bit_depth: 8,
                    chroma: YuvChromaFormat::Yuv420,
                    scale: 1000,
                    delta,
                    audio: vec![SoundFormat {
                        spec,
                        enabled: true,
                    }],
                    color: Some((1, 1, 1, false)),
                    icc: None,
                    hdr: Vec::new(),
                    chapters: Vec::new(),
                };
                session = Some(Session::new(
                    settings.clone(),
                    dir,
                    format,
                    schedule.clone(),
                    true,
                )?);
            }
            let current = session.as_mut().unwrap();
            if (width, height) != (current.format.width, current.format.height)
                || canvas.bgra().len() != width * height * 4
                || end <= start
            {
                return Err(
                    "Program changed its picture format or clock during highlight clipping".into(),
                );
            }
            let count = (rescale(end, 1000, clock.rate) - rescale(start, 1000, clock.rate))
                .checked_mul(clock.channels as u64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("Audio size overflow")?;
            let plane_bytes = Planes::byte_len(width, height, 8, YuvChromaFormat::Yuv420);
            let lease = Picture::reserve(plane_bytes, count, settings.yolo)?;
            let _rgb = BudgetLease::reserve(
                "live_highlight_clips:rgb",
                (width * height * 3) as u64,
                settings.yolo,
            )?;
            let mut rgb = Vec::with_capacity(width * height * 3);
            for pixel in canvas.bgra().chunks_exact(4) {
                rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
            let (y, u, v) = color::rgb24_to_yuv420p_bt709(&rgb, width, height)?;
            let audio = vec![sound.span(clock, start, end)?];
            current.push(
                Picture {
                    start,
                    end,
                    planes: Planes::U8 { y, u, v },
                    audio,
                    _lease: lease,
                },
                cancel,
            )?;
            let mut status = view.lock().unwrap_or_else(|e| e.into_inner());
            if status.report.clips.len() != current.report.clips.len() {
                status.report.clips.clone_from(&current.report.clips);
            }
            status.report.frames = current.report.frames;
            status.report.events = current.report.events;
            status.report.pending = current.report.pending;
            status.report.workers_used = current.report.workers_used;
        }
        if incoming.is_none() {
            break;
        }
        previous = incoming;
    }
    session.map(|s| s.finish(cancel)).transpose()
}
