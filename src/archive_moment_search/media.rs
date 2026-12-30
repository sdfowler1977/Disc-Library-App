use super::{check, extension, semantic, speech, vision, Document, Event, Options, Schedule, R};
use crate::{
    audio_mastering::Soundtrack,
    footage::{PrecisionFrame, PrecisionVideoReader},
    media_pipeline::{
        mp4,
        source::{detect, SourceKind},
    },
    memory_budget::{self, BudgetLease},
};
use disc_library::preview_media_io::{read_source_frame, FrameSelector};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub fn audio_only(path: &Path) -> bool {
    match detect(path) {
        Ok(SourceKind::Mp4) => mp4::inspect_tracks_streaming(path).is_ok_and(|tracks| {
            !tracks.iter().any(|t| t.is_video()) && tracks.iter().any(|t| t.is_audio())
        }),
        _ => matches!(
            extension(path).as_str(),
            "wav"
                | "wave"
                | "flac"
                | "aif"
                | "aiff"
                | "aifc"
                | "mp2"
                | "mp3"
                | "ogg"
                | "opus"
                | "oga"
                | "mka"
                | "ac3"
                | "aac"
                | "m4a"
                | "m4b"
                | "alac"
        ),
    }
}

pub(super) fn audio(path: &Path) -> R<Vec<Soundtrack>> {
    match detect(path) {
        Ok(SourceKind::Mp4) => crate::footage::read_mp4_audio_only(path),
        Ok(SourceKind::Matroska) => crate::legacy_footage::read_matroska_audio_only(path),
        Ok(SourceKind::Avi) => crate::legacy_footage::read_avi_audio_only(path),
        _ => crate::audio_io::read_media(path).map(|p| p.audio),
    }
}

fn millis(track: &Soundtrack) -> u64 {
    (track.frames() as u128 * 1000).div_ceil(u128::from(track.sample_rate.max(1))) as u64
}

pub fn audio_track(path: &Path, at: u64) -> R<Soundtrack> {
    audio(path)?
        .into_iter()
        .filter(|t| t.sample_rate != 0 && t.channels != 0 && at < millis(t))
        .max_by_key(millis)
        .ok_or("Timestamp outside audio duration".into())
}

struct Frame {
    at: u64,
    rgb: Vec<u8>,
    _lease: BudgetLease,
}

struct Pictures<'a> {
    options: &'a Options,
    scenes: &'a [vision::Example],
    schedule: &'a Schedule,
    cancel: &'a AtomicBool,
    workers: usize,
    keep_keyframes: bool,
    pending: Vec<Frame>,
    timeline: vision::Timeline,
}

impl Pictures<'_> {
    fn flush(&mut self, w: usize, h: usize) -> R<()> {
        let keep = self.keep_keyframes;
        let process = |frame: &Frame| {
            let mut s = vision::sample_with_capture(
                &frame.rgb,
                w,
                h,
                frame.at,
                self.options,
                keep,
                self.cancel,
            )?;
            s.compare(self.scenes, self.options.visual_confidence);
            Ok(s)
        };
        if self.pending.len() == 1 {
            self.timeline.push(process(&self.pending[0])?, self.options);
        } else if !self.pending.is_empty() {
            for sample in self.schedule.map(&self.pending, process)? {
                self.timeline.push(sample, self.options);
            }
        }
        self.pending.clear();
        Ok(())
    }

    fn read(&mut self, reader: &mut PrecisionVideoReader) -> R<u64> {
        let header = reader.header().clone();
        let (w, h) = (header.width, header.height);
        if w == 0 || h == 0 || header.frame_count == 0 || header.fps.0 == 0 || header.fps.1 == 0 {
            return Err("Missing picture timing or geometry".into());
        }
        let time = |index: usize| {
            header
                .presentation_ns()
                .and_then(|ns| ns.get(index))
                .map(|ns| ns / 1_000_000)
                .unwrap_or_else(|| {
                    (index as u128 * 1000 * u128::from(header.fps.1) / u128::from(header.fps.0))
                        as u64
                })
        };
        let duration = time(header.frame_count).max(time(header.frame_count - 1).saturating_add(1));
        let pixels = (w as u64)
            .checked_mul(h as u64)
            .ok_or("Geometry overflow")?;
        let yolo = memory_budget::effective_config().mode.is_yolo();
        let _decode = BudgetLease::reserve(
            "moments:decode",
            reader
                .decode_group_bytes()?
                .saturating_add(pixels.saturating_mul(32)),
            yolo,
        )?;
        let mut next = 0;
        for i in 0..header.frame_count {
            check(self.cancel)?;
            let at = time(i);
            if at < next {
                continue;
            }
            // A speech-only request still validates that the source can be opened.
            let reserve = || {
                BudgetLease::reserve(
                    "moments:pictures",
                    pixels.saturating_mul(if self.options.ocr { 16 } else { 3 }),
                    yolo,
                )
            };
            let lease = match reserve() {
                Err(_) if !self.pending.is_empty() => {
                    self.flush(w, h)?;
                    reserve()?
                }
                result => result?,
            };
            let rgb = match reader.load_frame(i)? {
                PrecisionFrame::Yuv(p) => p.to_rgb24(),
                PrecisionFrame::Rgb16(p) => p.to_rgb24(),
            };
            if !self.options.visual && !self.options.ocr {
                break;
            }
            self.pending.push(Frame {
                at,
                rgb,
                _lease: lease,
            });
            if self.pending.len() >= self.workers {
                self.flush(w, h)?;
            }
            next = at.saturating_add(self.options.interval);
        }
        self.flush(w, h)?;
        Ok(duration)
    }

    fn indexed(&mut self, path: &Path) -> R<u64> {
        let first = read_source_frame(path, &FrameSelector::default(), 0)?;
        let (w, h) = (first.width as usize, first.height as usize);
        let duration = first.media.duration_ms.max(1);
        if !self.options.visual && !self.options.ocr {
            return Ok(duration);
        }
        let count = first.media.frame_count;
        let mut next = 0;
        let mut initial = Some(first);
        for frame in 0..count {
            check(self.cancel)?;
            let picture = match initial.take() {
                Some(f) => f,
                None => read_source_frame(
                    path,
                    &FrameSelector {
                        frame: Some(frame),
                        ..Default::default()
                    },
                    0,
                )?,
            };
            let at = picture.media.time_ms;
            if at < next {
                continue;
            }
            let lease = BudgetLease::reserve(
                "moments:display",
                (w * h) as u64 * if self.options.ocr { 16 } else { 3 },
                memory_budget::effective_config().mode.is_yolo(),
            )?;
            self.pending.push(Frame {
                at,
                rgb: picture.rgb,
                _lease: lease,
            });
            if self.pending.len() >= self.workers {
                self.flush(w, h)?;
            }
            next = at.saturating_add(self.options.interval);
        }
        self.flush(w, h)?;
        Ok(duration)
    }
}

/// Decode a search-time reference video clip into compact visual frame descriptors.
pub(super) fn reference_video_frames(
    path: &Path,
    opts: &Options,
    schedule: &Schedule,
    cancel: &AtomicBool,
) -> R<(String, Vec<vision::VisualFrame>)> {
    check(cancel)?;
    let query_opts = Options {
        visual: true,
        ocr: false,
        speech: false,
        captions: false,
        interval: opts.interval,
        threshold: opts.threshold,
        visual_confidence: opts.visual_confidence,
        ocr_confidence: opts.ocr_confidence,
        ocr_language: opts.ocr_language.clone(),
        language_confidence: opts.language_confidence,
        speech_confidence: opts.speech_confidence,
        semantic_threshold: opts.semantic_threshold,
        phonetic_confidence: opts.phonetic_confidence,
        ai_assist: "off".into(),
        pause: opts.pause,
        workers: opts.workers,
        recursive: false,
        extensions: Vec::new(),
        start: 0,
        end: 0,
        gap: 0,
        order: opts.order.clone(),
        limit: 0,
        offset: 0,
        vocabulary: None,
    };
    let mut pictures = Pictures {
        options: &query_opts,
        scenes: &[],
        schedule,
        cancel,
        workers: schedule.workers.max(1),
        keep_keyframes: false,
        pending: vec![],
        timeline: Default::default(),
    };
    let duration = if matches!(
        detect(path),
        Ok(SourceKind::Mp4 | SourceKind::Matroska | SourceKind::Avi)
    ) {
        match PrecisionVideoReader::open(path, 2) {
            Ok(mut reader) => pictures.read(&mut reader)?,
            Err(_) => pictures.indexed(path)?,
        }
    } else {
        pictures.indexed(path)?
    };
    let mut dummy = Vec::new();
    let (frames, _) = pictures.timeline.finish(duration, &mut dummy);
    if frames.is_empty() {
        return Err(format!("No video frames in {}", path.display()));
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video query")
        .replace('_', " ");
    Ok((name, frames))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn analyze(
    path: &Path,
    opts: &Options,
    schedule: &Schedule,
    single: bool,
    examples: &[speech::Example],
    scenes: &[vision::Example],
    sidecars: &[PathBuf],
    peers: &semantic::PeerContext,
    cancel: &AtomicBool,
) -> R<(Document, Option<semantic::AiStatus>)> {
    let workers = if single { schedule.workers } else { 1 };
    let mut events = Vec::new();
    let mut visual_frames = Vec::new();
    let mut acoustic_frames = Vec::new();
    let mut duration = 0;
    let only_audio = audio_only(path);
    let mut has_audio = only_audio;
    let mut ai_status: Option<semantic::AiStatus> = None;
    let keep_keyframes = opts.visual && peers.has_vision(&opts.ai_assist);
    if !only_audio {
        let mut pictures = Pictures {
            options: opts,
            scenes,
            schedule,
            cancel,
            workers,
            keep_keyframes,
            pending: vec![],
            timeline: Default::default(),
        };
        if matches!(
            detect(path),
            Ok(SourceKind::Mp4 | SourceKind::Matroska | SourceKind::Avi)
        ) {
            match PrecisionVideoReader::open(path, 2) {
                Ok(mut reader) => {
                    has_audio = reader.header().audio_tracks > 0;
                    duration = pictures.read(&mut reader)?;
                }
                Err(_) => {
                    duration = pictures.indexed(path)?;
                    has_audio = match detect(path) {
                        Ok(SourceKind::Mp4) => mp4::inspect_tracks_streaming(path)?
                            .iter()
                            .any(|t| t.is_audio()),
                        _ => crate::media_pipeline::probe(path).is_ok_and(|p| p.audio > 0),
                    };
                }
            }
        } else {
            duration = pictures.indexed(path)?;
            has_audio = crate::media_pipeline::probe(path).is_ok_and(|p| p.audio > 0);
        }
        let (vframes, keyframes) = pictures.timeline.finish(duration, &mut events);
        visual_frames = vframes;
        if keep_keyframes && !keyframes.is_empty() {
            for kf in keyframes {
                check(cancel)?;
                let (caption, status) = peers.describe_frame(
                    &opts.ai_assist,
                    kf.width,
                    kf.height,
                    &kf.rgb,
                    &kf.hint,
                    cancel,
                )?;
                if let Some((text, conf)) = caption {
                    events.push(Event::new(
                        kf.start,
                        kf.end,
                        "visual",
                        "ai vision",
                        text,
                        conf,
                    ));
                }
                if status.used || ai_status.is_none() {
                    ai_status = Some(status);
                }
            }
        }
    }
    check(cancel)?;
    if has_audio && (opts.speech || only_audio) {
        let tracks = audio(path)?;
        if tracks.is_empty() {
            return Err("No decodable audio track".into());
        }
        for track in tracks {
            duration = duration.max(millis(&track));
            if !opts.speech {
                continue;
            }
            // Mono conversion, resampling and the time-aligned mel measurements.
            let bytes = (track.samples.len() as u64)
                .saturating_mul(4)
                .saturating_add(millis(&track).saturating_mul(512));
            let _lease = BudgetLease::reserve(
                "moments:speech",
                bytes,
                memory_budget::effective_config().mode.is_yolo(),
            )?;
            let (active, aframes) =
                speech::analyze(&track, examples, opts, workers, &mut events, cancel)?;
            if acoustic_frames.is_empty() {
                acoustic_frames = aframes;
            }
            schedule
                .peak
                .fetch_max(active, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if duration == 0 {
        return Err("Source has no playable duration".into());
    }
    if opts.speech && opts.captions {
        speech::transcripts(path, sidecars, duration, &mut events, cancel)?;
    }
    events.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.channel.cmp(&b.channel))
            .then_with(|| a.text.cmp(&b.text))
    });
    events.dedup_by(|a, b| {
        a.start == b.start && a.end == b.end && a.channel == b.channel && a.text == b.text
    });
    Ok((
        Document {
            stamp: String::new(),
            analysis: String::new(),
            captions: opts.speech && opts.captions,
            duration,
            events,
            visual_frames,
            acoustic_frames,
        },
        ai_status,
    ))
}

pub struct Location {
    pub path: String,
    pub time: u64,
    pub duration: u64,
    pub frame: Option<u64>,
    pub width: u32,
    pub height: u32,
    pub sample: Option<usize>,
    pub rate: Option<u32>,
    pub description: String,
}

/// Decode the requested source position for headless callers. The UI uses
/// the same original path and clock directly on its playback transport.
pub fn jump(path: &Path, at: u64, opts: &Options, cancel: &AtomicBool) -> R<Location> {
    check(cancel)?;
    let source = super::file_path(path)?;
    if audio_only(path) {
        let track = audio_track(path, at)?;
        let index = (at as u128 * u128::from(track.sample_rate) / 1000) as usize;
        let pcm = track
            .samples
            .get(index * track.channels..(index + 1) * track.channels)
            .ok_or("Missing audio sample")?;
        let peak = pcm.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
        return Ok(Location {
            path: source,
            time: at,
            duration: millis(&track),
            frame: None,
            width: 0,
            height: 0,
            sample: Some(index),
            rate: Some(track.sample_rate),
            description: format!("Audio sample peak {peak}"),
        });
    }
    let pic = read_source_frame(
        path,
        &FrameSelector {
            time_ms: Some(at),
            ..Default::default()
        },
        0,
    )?;
    if at >= pic.media.duration_ms.max(1) {
        return Err("Timestamp outside picture duration".into());
    }
    let mut line = vision::Timeline::default();
    line.push(
        vision::sample(
            &pic.rgb,
            pic.width as usize,
            pic.height as usize,
            0,
            opts,
            cancel,
        )?,
        opts,
    );
    let mut events = Vec::<Event>::new();
    let _ = line.finish(1, &mut events);
    Ok(Location {
        path: source,
        time: pic.media.time_ms,
        duration: pic.media.duration_ms,
        frame: Some(pic.media.frame_index),
        width: pic.width,
        height: pic.height,
        sample: None,
        rate: None,
        description: events
            .into_iter()
            .map(|e| e.text)
            .collect::<Vec<_>>()
            .join(" · "),
    })
}
