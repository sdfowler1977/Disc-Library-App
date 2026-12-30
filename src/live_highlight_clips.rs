//! Automatic highlights on a presentation clock. The recorder and a file
//! reader supply the same ordered pictures and sound. Only pre-roll and
//! undecided gaps stay in memory. An open clip consumes frames as they arrive.
mod live;
mod media;

use crate::media_pipeline::{compute::ConversionSchedule, mp4::AudioTrackSpec, MarkerSpan};
use crate::memory_budget::{self, BudgetLease};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub use live::{cancel, start, status, stop, Canvas, Feed, Program, Status};
pub use media::process;

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Orientation {
    Source,
    Landscape,
    Portrait,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub prefix: String,
    pub sensitivity: f64,
    pub audio_weight: f64,
    pub visual_weight: f64,
    pub baseline_ms: u64,
    pub pre_roll_ms: u64,
    pub post_roll_ms: u64,
    pub merge_gap_ms: u64,
    pub orientation: Orientation,
    pub focus_x: f64,
    pub focus_y: f64,
    pub workers: usize,
    pub yolo: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            prefix: "Highlight".into(),
            sensitivity: 0.75,
            audio_weight: 1.0,
            visual_weight: 1.0,
            baseline_ms: 3000,
            pre_roll_ms: 5000,
            post_roll_ms: 3000,
            merge_gap_ms: 2000,
            orientation: Orientation::Source,
            focus_x: 0.5,
            focus_y: 0.5,
            workers: 0,
            yolo: false,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        if self.prefix.trim().is_empty()
            || matches!(self.prefix.as_str(), "." | "..")
            || self.prefix.contains(['/', '\\', ':'])
            || self.prefix.chars().any(char::is_control)
        {
            return Err("Clip prefix must be a single file name without path separators".into());
        }
        for (name, value) in [
            ("sensitivity", self.sensitivity),
            ("focus_x", self.focus_x),
            ("focus_y", self.focus_y),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} must be between zero and one"));
            }
        }
        if [self.audio_weight, self.visual_weight]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || self.audio_weight.max(self.visual_weight) == 0.0
        {
            return Err("Use nonnegative cue weights with at least one positive weight".into());
        }
        if self.baseline_ms == 0 {
            return Err("baseline_ms must be positive".into());
        }
        Ok(())
    }

    fn schedule(&self) -> R<ConversionSchedule> {
        let count = if self.workers == 0 {
            memory_budget::host_cpu_cores()
        } else {
            self.workers
        };
        // Check addressability before the pool allocates its thread handles.
        Vec::<std::thread::JoinHandle<()>>::new()
            .try_reserve_exact(count)
            .map_err(|e| format!("Cannot allocate {count} highlight workers: {e}"))?;
        Ok(ConversionSchedule::new(
            count,
            self.budget()
                .to_policy(memory_budget::measure_system())
                .runtime_limits()
                .io_chunk_bytes,
        ))
    }

    fn budget(&self) -> memory_budget::BudgetConfig {
        if self.yolo {
            memory_budget::BudgetConfig::new(memory_budget::ResourceMode::Yolo)
        } else {
            memory_budget::effective_config()
        }
    }
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub path: PathBuf,
    pub start: u64,
    pub end: u64,
    pub first_event: u64,
    pub last_event: u64,
    pub events: u64,
    pub peak_audio: f64,
    pub peak_visual: f64,
    pub width: usize,
    pub height: usize,
    pub frames: u64,
    pub audio_frames: Vec<u64>,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub timescale: u32,
    pub workers: usize,
    pub workers_used: usize,
    pub frames: u64,
    pub events: u64,
    pub pending: bool,
    pub clips: Vec<Clip>,
}

struct Format {
    width: usize,
    height: usize,
    scale: u32,
    delta: u32,
    audio: Vec<AudioTrackSpec>,
    color: Option<(u16, u16, u16, bool)>,
    icc: Option<Vec<u8>>,
    hdr: Vec<([u8; 4], Vec<u8>)>,
    chapters: Vec<MarkerSpan>,
}

struct Picture {
    start: u64,
    end: u64,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    audio: Vec<Vec<f64>>,
    _lease: BudgetLease,
}

impl Picture {
    fn reserve(pixels: usize, samples: usize, yolo: bool) -> R<BudgetLease> {
        let bytes = pixels.saturating_mul(3) / 2;
        BudgetLease::reserve(
            "live_highlight_clips:picture",
            bytes.saturating_add(samples.saturating_mul(size_of::<f64>())) as u64,
            yolo,
        )
    }
}

fn ticks(ms: u64, scale: u32) -> u64 {
    u64::try_from((u128::from(ms) * u128::from(scale)).div_ceil(1000)).unwrap_or(u64::MAX)
}

fn rescale(value: u64, from: u32, to: u32) -> u64 {
    ((u128::from(value) * u128::from(to) + u128::from(from / 2)) / u128::from(from))
        .try_into()
        .unwrap_or(u64::MAX)
}

fn check_cancel(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
        Err("Highlight clipping cancelled".into())
    } else {
        Ok(())
    }
}

#[derive(Default)]
struct Detector {
    background_audio: Option<f64>,
    background_motion: f64,
    was_hot: bool,
}

struct Cue {
    audio: f64,
    visual: f64,
    hot: bool,
    onset: bool,
}

impl Detector {
    fn measure(
        &mut self,
        picture: &Picture,
        previous: Option<&Picture>,
        settings: &Settings,
        scale: u32,
        schedule: &ConversionSchedule,
    ) -> Cue {
        // Sum squared differences in integer stripes. The same samples enter
        // the RMS reduction in every worker configuration. Include chroma so
        // a change between equally bright colours can still trigger a clip.
        let motion = previous.map_or(0.0, |prev| {
            let count = schedule.workers.min(picture.y.len());
            let sums = schedule.ordered(count, |lane| {
                let mut sum = 0u64;
                for (a, b) in [
                    (&picture.y, &prev.y),
                    (&picture.u, &prev.u),
                    (&picture.v, &prev.v),
                ] {
                    let range = lane * a.len() / count..(lane + 1) * a.len() / count;
                    for (&x, &y) in a[range.clone()].iter().zip(&b[range]) {
                        let d = i32::from(x) - i32::from(y);
                        sum += (d * d) as u64;
                    }
                }
                sum
            });
            let samples = picture.y.len() + picture.u.len() + picture.v.len();
            (sums.iter().sum::<u64>() as f64 / samples as f64).sqrt() / 255.0
        });
        // Measure each track independently. Opposite-phase stereo and quiet
        // auxiliary channels must not cancel a real sound transient.
        let level = picture
            .audio
            .iter()
            .filter(|track| !track.is_empty())
            .map(|track| {
                let (energy, peak) = track.iter().fold((0.0, 0.0_f64), |(sum, peak), &s| {
                    (sum + s * s, peak.max(s.abs()))
                });
                ((energy / track.len() as f64).sqrt() * peak).sqrt()
            })
            .reduce(f64::max);
        let dt = (picture.end - picture.start) as f64 * 1000.0 / f64::from(scale);
        let gain = -(-dt / settings.baseline_ms as f64).exp_m1();
        let audio = level.map_or(0.0, |level| {
            let base = self.background_audio.get_or_insert(level);
            let rise = (level - *base).max(0.0);
            *base += gain * (level - *base);
            rise
        });
        let visual = (motion - self.background_motion).max(0.0);
        self.background_motion += gain * (motion - self.background_motion);
        let score = (audio * settings.audio_weight).hypot(visual * settings.visual_weight);
        let hot = score > 1.0 - settings.sensitivity;
        let onset = hot && !self.was_hot;
        self.was_hot = hot;
        Cue {
            audio,
            visual,
            hot,
            onset,
        }
    }
}

struct Session {
    settings: Settings,
    output: PathBuf,
    format: Format,
    schedule: ConversionSchedule,
    detector: Detector,
    ring: VecDeque<Picture>,
    active: Option<media::Writer>,
    report: Report,
    // File conversion is a batch. A live clip is committed independently as
    // soon as both the post-roll and the event merge interval have passed.
    staged: Option<Vec<media::Stage>>,
}

impl Session {
    fn new(
        settings: Settings,
        output: &Path,
        format: Format,
        schedule: ConversionSchedule,
        live: bool,
    ) -> R<Self> {
        media::crop(&settings, &format)?;
        if format.scale == 0 || format.delta == 0 {
            return Err("Missing highlight picture clock".into());
        }
        let report = Report {
            timescale: format.scale,
            workers: schedule.workers,
            ..Report::default()
        };
        Ok(Self {
            settings,
            output: output.into(),
            format,
            schedule,
            detector: Detector::default(),
            ring: VecDeque::new(),
            active: None,
            report,
            staged: (!live).then(Vec::new),
        })
    }

    fn push(&mut self, picture: Picture, cancel: &AtomicBool) -> R<()> {
        check_cancel(cancel)?;
        let scale = self.format.scale;
        let pixels = self.format.width * self.format.height;
        if picture.end <= picture.start
            || self.ring.back().is_some_and(|p| p.end != picture.start)
            || picture.y.len() != pixels
            || picture.u.len() != pixels / 4
            || picture.v.len() != pixels / 4
            || picture.audio.len() != self.format.audio.len()
        {
            return Err("Discontinuous or malformed highlight frame".into());
        }
        let cue = self.detector.measure(
            &picture,
            self.ring.back(),
            &self.settings,
            scale,
            &self.schedule,
        );
        let start = picture.start;
        let end = picture.end;
        let pre = ticks(self.settings.pre_roll_ms, scale);
        let post = ticks(self.settings.post_roll_ms, scale);
        // Even distinct bursts belong to one movie when their padded
        // intervals overlap. Wait until the next pre-roll can no longer
        // touch this movie, without appending that lookahead to the output.
        let hold = post
            .saturating_add(pre)
            .max(ticks(self.settings.merge_gap_ms, scale));
        if self
            .active
            .as_ref()
            .is_some_and(|w| start > w.clip.last_event.saturating_add(hold))
        {
            self.close(cancel)?;
        }
        self.ring.push_back(picture);
        let mut keep_from = start.saturating_sub(pre);
        if let Some(w) = &self.active {
            keep_from = keep_from.min(w.clip.end);
        }
        while self.ring.len() > 1 && self.ring.front().unwrap().end <= keep_from {
            self.ring.pop_front();
        }
        if cue.hot {
            if self.active.is_none() {
                let first = self.ring.front().unwrap().start;
                self.active = Some(media::Writer::open(
                    &self.output,
                    &self.settings,
                    &self.format,
                    first,
                    start,
                )?);
            }
            let clip = &mut self.active.as_mut().unwrap().clip;
            clip.last_event = end;
            clip.peak_audio = clip.peak_audio.max(cue.audio);
            clip.peak_visual = clip.peak_visual.max(cue.visual);
            if cue.onset {
                clip.events += 1;
                self.report.events += 1;
            }
        }
        if let Some(w) = &mut self.active {
            let until = w.clip.last_event.saturating_add(post);
            let next = self.ring.partition_point(|p| p.end <= w.clip.end);
            for p in self.ring.iter().skip(next).take_while(|p| p.start < until) {
                check_cancel(cancel)?;
                w.append(&self.format, p)?;
            }
            if !cue.hot && end > w.clip.last_event.saturating_add(hold) {
                self.close(cancel)?;
            }
        }
        self.report.pending = self.active.is_some();
        self.report.frames += 1;
        self.report.workers_used = self.schedule.observed_workers();
        Ok(())
    }

    fn close(&mut self, cancel: &AtomicBool) -> R<()> {
        if let Some(writer) = self.active.take() {
            check_cancel(cancel)?;
            let (clip, stage) = writer.finish(&self.format)?;
            if let Some(batch) = &mut self.staged {
                batch.push(stage);
            } else {
                check_cancel(cancel)?;
                stage.publish(&clip.path)?;
            }
            self.report.clips.push(clip);
            self.report.pending = false;
        }
        Ok(())
    }

    fn finish(mut self, cancel: &AtomicBool) -> R<Report> {
        check_cancel(cancel)?;
        self.close(cancel)?;
        if let Some(staged) = self.staged {
            for (index, (stage, clip)) in staged.iter().zip(&self.report.clips).enumerate() {
                if let Err(e) = check_cancel(cancel).and_then(|()| stage.publish(&clip.path)) {
                    for (owned, output) in staged.iter().zip(&self.report.clips).take(index) {
                        owned.rollback(&output.path);
                    }
                    return Err(e);
                }
            }
        }
        Ok(self.report)
    }
}

#[cfg(test)]
mod tests;
