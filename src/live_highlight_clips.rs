//! Automatic highlights on a presentation clock. The recorder and a file
//! reader supply the same ordered pictures and sound. Only pre-roll and
//! undecided gaps stay in memory. An open clip consumes frames as they arrive.
mod live;
mod media;

use crate::media_pipeline::{
    MarkerSpan, compute::ConversionSchedule, h264::YuvChromaFormat, mp4::AudioTrackSpec,
};
use crate::memory_budget::{self, BudgetLease};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub use live::{Canvas, Feed, Program, Status, cancel, start, status, stop};
pub use media::process;

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    Source,
    Landscape,
    Portrait,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Mov,
    Mp4,
    Mkv,
}

impl Container {
    pub fn key(self) -> &'static str {
        match self {
            Self::Mov => "mov",
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
        }
    }

    pub fn extension(self) -> &'static str {
        self.key()
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mov" => Ok(Self::Mov),
            "mp4" => Ok(Self::Mp4),
            "mkv" => Ok(Self::Mkv),
            _ => Err("Choose mov, mp4 or mkv for container".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    Hevc,
    Av1,
    ProRes,
    Dnxhr,
    Ffv1,
}

impl VideoCodec {
    pub fn key(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::ProRes => "prores",
            Self::Dnxhr => "dnxhr",
            Self::Ffv1 => "ffv1",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "h264" | "avc" => Ok(Self::H264),
            "hevc" | "h265" => Ok(Self::Hevc),
            "av1" => Ok(Self::Av1),
            "prores" => Ok(Self::ProRes),
            "dnxhr" | "vc3" => Ok(Self::Dnxhr),
            "ffv1" => Ok(Self::Ffv1),
            _ => Err("Choose h264, hevc, av1, prores, dnxhr or ffv1 for video_codec".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateControl {
    Lossless,
    Crf,
    Cqp,
    Vbr,
    Cbr,
}

impl RateControl {
    pub fn key(self) -> &'static str {
        match self {
            Self::Lossless => "lossless",
            Self::Crf => "crf",
            Self::Cqp => "cqp",
            Self::Vbr => "vbr",
            Self::Cbr => "cbr",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "lossless" => Ok(Self::Lossless),
            "crf" => Ok(Self::Crf),
            "cqp" => Ok(Self::Cqp),
            "vbr" => Ok(Self::Vbr),
            "cbr" => Ok(Self::Cbr),
            _ => Err("Choose lossless, crf, cqp, vbr or cbr for rate_control".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputDepth {
    Source,
    Bits8,
    Bits10,
    Bits12,
}

impl OutputDepth {
    pub fn key(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Bits8 => "8",
            Self::Bits10 => "10",
            Self::Bits12 => "12",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "source" | "auto" => Ok(Self::Source),
            "8" | "8bit" => Ok(Self::Bits8),
            "10" | "10bit" => Ok(Self::Bits10),
            "12" | "12bit" => Ok(Self::Bits12),
            _ => Err("Choose source, 8, 10 or 12 for output_depth".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFormat {
    Pcm,
    Pcm16,
    Pcm24,
    PcmF32,
    Alac,
    Aac,
    Ac3,
}

impl AudioFormat {
    pub fn key(self) -> &'static str {
        match self {
            Self::Pcm => "pcm",
            Self::Pcm16 => "pcm_16",
            Self::Pcm24 => "pcm_24",
            Self::PcmF32 => "pcm_f32",
            Self::Alac => "alac",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "pcm" => Ok(Self::Pcm),
            "pcm_16" | "pcm16" => Ok(Self::Pcm16),
            "pcm_24" | "pcm24" => Ok(Self::Pcm24),
            "pcm_f32" | "pcmf32" => Ok(Self::PcmF32),
            "alac" => Ok(Self::Alac),
            "aac" | "aac_lc" => Ok(Self::Aac),
            "ac3" | "ac-3" => Ok(Self::Ac3),
            _ => {
                Err("Choose pcm, pcm_16, pcm_24, pcm_f32, alac, aac or ac3 for audio_codec".into())
            }
        }
    }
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
    pub container: Container,
    pub video_codec: VideoCodec,
    pub rate_control: RateControl,
    pub quality: f64,
    pub video_bitrate_kbps: u32,
    pub max_bitrate_kbps: u32,
    pub keyframe_interval: u32,
    pub output_depth: OutputDepth,
    pub audio_codec: AudioFormat,
    pub audio_bitrate_kbps: u32,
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
            container: Container::Mov,
            video_codec: VideoCodec::H264,
            rate_control: RateControl::Lossless,
            quality: 18.0,
            video_bitrate_kbps: 8000,
            max_bitrate_kbps: 0,
            keyframe_interval: 1,
            output_depth: OutputDepth::Source,
            audio_codec: AudioFormat::Pcm,
            audio_bitrate_kbps: 192,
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
        // Normalized unit-interval [0, 1] parameters for detection threshold
        // and crop anchor coordinates.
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
        // ITU-T H.264 §7.4.2.2 / H.265 §7.4.3.2.2 8-bit QP scale 0..=51.
        if !self.quality.is_finite() || !(0.0..=51.0).contains(&self.quality) {
            return Err("quality must be between 0 and 51".into());
        }
        if self.keyframe_interval == 0 {
            return Err("keyframe_interval must be positive".into());
        }
        if matches!(self.rate_control, RateControl::Vbr | RateControl::Cbr)
            && self.video_bitrate_kbps == 0
        {
            return Err("video_bitrate_kbps must be positive for vbr or cbr rate control".into());
        }
        if matches!(self.rate_control, RateControl::Vbr | RateControl::Cbr)
            && self.max_bitrate_kbps > 0
            && self.max_bitrate_kbps < self.video_bitrate_kbps
        {
            return Err("max_bitrate_kbps must be at least video_bitrate_kbps".into());
        }
        if matches!(self.audio_codec, AudioFormat::Aac | AudioFormat::Ac3)
            && self.audio_bitrate_kbps == 0
        {
            return Err("audio_bitrate_kbps must be positive for aac or ac3 audio".into());
        }
        match (self.video_codec, self.container) {
            (VideoCodec::ProRes, Container::Mov) => {}
            (VideoCodec::ProRes, _) => {
                return Err("ProRes video requires the mov container".into());
            }
            (VideoCodec::Dnxhr, Container::Mov | Container::Mp4) => {}
            (VideoCodec::Dnxhr, _) => {
                return Err("DNxHR video requires the mov or mp4 container".into());
            }
            (VideoCodec::Ffv1, Container::Mov | Container::Mkv) => {}
            (VideoCodec::Ffv1, _) => {
                return Err("FFV1 video requires the mov or mkv container".into());
            }
            (VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Av1, _) => {}
        }
        match self.video_codec {
            VideoCodec::Av1
                if matches!(
                    self.rate_control,
                    RateControl::Crf | RateControl::Vbr | RateControl::Cbr
                ) =>
            {
                return Err(
                    "AV1 output currently supports lossless and cqp rate control; its encoder has no crf, vbr or cbr controller".into(),
                );
            }
            VideoCodec::ProRes | VideoCodec::Dnxhr if self.rate_control != RateControl::Cqp => {
                return Err(
                    "ProRes and DNxHR output support cqp only; their encoders do not provide lossless, crf, vbr or cbr control".into(),
                );
            }
            VideoCodec::Ffv1 if self.rate_control != RateControl::Lossless => {
                return Err(
                    "FFV1 output is mathematically lossless and requires lossless rate control"
                        .into(),
                );
            }
            _ => {}
        }
        if self.max_bitrate_kbps > 0
            && !matches!(self.video_codec, VideoCodec::H264 | VideoCodec::Hevc)
        {
            return Err("max_bitrate_kbps requires the H.264 or HEVC bitrate controller".into());
        }
        // Codec bit-depth capabilities: ITU-T H.264 encoder (8-bit),
        // ITU-T H.265 Main/Main10/Main12 (8/10/12-bit), AV1 §6.4.1 (8/10-bit),
        // SMPTE RDD 36 §6 ProRes (10-bit), SMPTE ST 2019-1 DNxHR (8/10-bit),
        // and FFV1 (8/10-bit).
        match (self.video_codec, self.output_depth) {
            (VideoCodec::H264, OutputDepth::Bits10 | OutputDepth::Bits12) => {
                return Err(
                    "H.264 output supports 8-bit; choose hevc, av1, prores, dnxhr or ffv1 for higher bit depths".into(),
                );
            }
            (VideoCodec::ProRes, OutputDepth::Bits8 | OutputDepth::Bits12) => {
                return Err("ProRes output uses 10-bit precision".into());
            }
            (VideoCodec::Av1 | VideoCodec::Dnxhr | VideoCodec::Ffv1, OutputDepth::Bits12) => {
                return Err(
                    "12-bit output is supported by hevc; choose source, 8 or 10 for this codec"
                        .into(),
                );
            }
            _ => {}
        }
        Ok(())
    }

    pub fn resolve_output_depth(&self, source_depth: u8) -> u8 {
        match self.output_depth {
            OutputDepth::Bits8 => 8,
            OutputDepth::Bits10 => 10,
            OutputDepth::Bits12 => 12,
            OutputDepth::Source => {
                match self.video_codec {
                    VideoCodec::H264 => 8,
                    VideoCodec::Hevc => {
                        if source_depth >= 12 {
                            12
                        } else if source_depth >= 10 {
                            10
                        } else {
                            8
                        }
                    }
                    VideoCodec::Av1 | VideoCodec::Dnxhr | VideoCodec::Ffv1 => {
                        if source_depth >= 10 { 10 } else { 8 }
                    }
                    VideoCodec::ProRes => 10,
                }
            }
        }
    }

    fn schedule(&self) -> R<ConversionSchedule> {
        let count = if self.workers == 0 {
            memory_budget::host_cpu_cores()
        } else {
            self.workers
        };
        let schedule = ConversionSchedule::new(
            count,
            self.budget()
                .to_policy(memory_budget::measure_system())
                .runtime_limits()
                .io_chunk_bytes,
        );
        schedule.prepare_workers()?;
        Ok(schedule)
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
    pub container: Container,
    pub video_codec: VideoCodec,
    pub rate_control: RateControl,
    pub audio_codec: AudioFormat,
    pub bit_depth: u8,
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
    bit_depth: u8,
    chroma: YuvChromaFormat,
    scale: u32,
    delta: u32,
    audio: Vec<SoundFormat>,
    color: Option<(u16, u16, u16, bool)>,
    icc: Option<Vec<u8>>,
    hdr: Vec<([u8; 4], Vec<u8>)>,
    chapters: Vec<MarkerSpan>,
}

struct SoundFormat {
    spec: AudioTrackSpec,
    enabled: bool,
}

enum Planes {
    U8 {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    U16 {
        y: Vec<u16>,
        u: Vec<u16>,
        v: Vec<u16>,
    },
}

impl Planes {
    fn sample_lengths(&self) -> (usize, usize, usize) {
        match self {
            Self::U8 { y, u, v } => (y.len(), u.len(), v.len()),
            Self::U16 { y, u, v } => (y.len(), u.len(), v.len()),
        }
    }

    fn byte_len(width: usize, height: usize, bit_depth: u8, chroma: YuvChromaFormat) -> usize {
        let (cw, ch) = chroma.chroma_dimensions(width, height);
        let samples = width
            .saturating_mul(height)
            .saturating_add(cw.saturating_mul(ch).saturating_mul(2));
        let elem_bytes = if bit_depth > 8 { 2 } else { 1 };
        samples.saturating_mul(elem_bytes)
    }
}

struct Picture {
    start: u64,
    end: u64,
    planes: Planes,
    audio: Vec<Vec<f64>>,
    _lease: BudgetLease,
}

impl Picture {
    fn reserve(plane_bytes: usize, samples: usize, yolo: bool) -> R<BudgetLease> {
        BudgetLease::reserve(
            "live_highlight_clips:picture",
            plane_bytes.saturating_add(samples.saturating_mul(size_of::<f64>())) as u64,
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
        bit_depth: u8,
        scale: u32,
        schedule: &ConversionSchedule,
    ) -> Cue {
        // Sum squared differences in integer stripes across native sample bit
        // depth and all active planes. The same samples enter the RMS
        // reduction in every worker configuration.
        let motion = previous.map_or(0.0, |prev| {
            let count = schedule.workers;
            // Session::new validates format.bit_depth in 8..=16 (u8 / u16 sample domain).
            let max_sample = ((1u32 << bit_depth) - 1) as f64;
            match (&picture.planes, &prev.planes) {
                (
                    Planes::U8 { y, u, v },
                    Planes::U8 {
                        y: py,
                        u: pu,
                        v: pv,
                    },
                ) => {
                    let sums = schedule.ordered(count, |lane| {
                        let mut sum = 0u64;
                        for (a, b) in [(y, py), (u, pu), (v, pv)] {
                            if a.is_empty() {
                                continue;
                            }
                            let range = lane * a.len() / count..(lane + 1) * a.len() / count;
                            for (&x, &p) in a[range.clone()].iter().zip(&b[range]) {
                                let d = i32::from(x) - i32::from(p);
                                sum += (d * d) as u64;
                            }
                        }
                        sum
                    });
                    let samples = y.len() + u.len() + v.len();
                    if samples == 0 {
                        0.0
                    } else {
                        (sums.iter().sum::<u64>() as f64 / samples as f64).sqrt() / max_sample
                    }
                }
                (
                    Planes::U16 { y, u, v },
                    Planes::U16 {
                        y: py,
                        u: pu,
                        v: pv,
                    },
                ) => {
                    let sums = schedule.ordered(count, |lane| {
                        let mut sum = 0u128;
                        for (a, b) in [(y, py), (u, pu), (v, pv)] {
                            if a.is_empty() {
                                continue;
                            }
                            let range = lane * a.len() / count..(lane + 1) * a.len() / count;
                            for (&x, &p) in a[range.clone()].iter().zip(&b[range]) {
                                let d = i64::from(x) - i64::from(p);
                                sum += (d * d) as u128;
                            }
                        }
                        sum
                    });
                    let samples = y.len() + u.len() + v.len();
                    if samples == 0 {
                        0.0
                    } else {
                        (sums.iter().sum::<u128>() as f64 / samples as f64).sqrt() / max_sample
                    }
                }
                _ => 0.0,
            }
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
        // Integer picture samples are stored in u8 (8-bit) or u16 (9..=16-bit).
        if !(8..=16).contains(&format.bit_depth) {
            return Err(format!(
                "Unsupported highlight picture bit depth {}; expected 8 to 16 bits",
                format.bit_depth
            ));
        }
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
        let (cw, ch) = self
            .format
            .chroma
            .chroma_dimensions(self.format.width, self.format.height);
        let chroma_pixels = cw * ch;
        let (y_len, u_len, v_len) = picture.planes.sample_lengths();
        let depth_matches = match (&picture.planes, self.format.bit_depth > 8) {
            (Planes::U8 { .. }, false) | (Planes::U16 { .. }, true) => true,
            _ => false,
        };
        if picture.end <= picture.start
            || self.ring.back().is_some_and(|p| p.end != picture.start)
            || !depth_matches
            || y_len != pixels
            || u_len != chroma_pixels
            || v_len != chroma_pixels
            || picture.audio.len() != self.format.audio.len()
        {
            return Err("Discontinuous or malformed highlight frame".into());
        }
        let cue = self.detector.measure(
            &picture,
            self.ring.back(),
            &self.settings,
            self.format.bit_depth,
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
