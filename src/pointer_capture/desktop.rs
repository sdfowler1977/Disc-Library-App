//! Live capture samples input independently of video encoding. The screen
//! grab always excludes the system cursor, so it cannot appear twice.
use super::{
    motion::Sample, movie::desktop_clock, pixels::Source, File, Follow, Job, Movie, Path, Rect,
    Value, R,
};
use crate::desktop_audio_loopback::{self, CaptureSource, SourceTargetKind};
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    mp4::AudioTrackSpec,
};
use disc_os_ffi::capture_devices as devices;
use serde_json::json;
use std::sync::{atomic::Ordering, mpsc};
use std::time::{Duration, Instant};

pub(super) fn displays() -> R<Value> {
    devices::set_dpi_awareness();
    let list: Vec<_> = devices::enumerate_monitors().into_iter().map(|monitor| {
        let r = monitor.bounds;
        json!({"id":monitor.id,"primary":monitor.primary,"x":r.x,"y":r.y,"width":r.width,"height":r.height})
    }).collect();
    if list.is_empty() {
        return Err("No readable desktop displays".into());
    }
    Ok(json!({"operation":super::NAME,"action":"displays","displays":list}))
}

struct Desktop {
    #[cfg(target_os = "linux")]
    session: devices::X11CaptureSession,
}

impl Desktop {
    fn open() -> R<Self> {
        #[cfg(target_os = "linux")]
        return Ok(Self {
            session: devices::X11CaptureSession::open_with_options(
                devices::WindowCaptureOptions {
                    method: devices::WindowCaptureMethod::X11XImage,
                    capture_cursor: false,
                },
            )?,
        });
        #[cfg(windows)]
        return Ok(Self {});
        #[cfg(not(any(target_os = "linux", windows)))]
        Err("No desktop pointer capture on this system".into())
    }

    fn pointer(&mut self) -> R<(i32, i32, u8)> {
        #[cfg(target_os = "linux")]
        let state = self.session.pointer_state();
        #[cfg(windows)]
        let state = devices::pointer_state();
        #[cfg(not(any(target_os = "linux", windows)))]
        let state = None;
        state.ok_or_else(|| "The desktop cannot report the pointer".into())
    }

    fn pixels(&mut self, rect: Rect) -> R<Vec<u8>> {
        #[cfg(target_os = "linux")]
        return self.session.exact_region(rect);
        #[cfg(windows)]
        return devices::exact_region(rect);
        #[cfg(not(any(target_os = "linux", windows)))]
        Err("No screen capture available".into())
    }
}

struct Sound {
    source: Box<dyn CaptureSource>,
    encoder: AacPcmStream,
    track: usize,
    received: u64,
}

impl Sound {
    fn open(job: &Job, movie: &mut Movie) -> R<Self> {
        let source = desktop_audio_loopback::open_source_with_budget(
            job.options.audio_device.as_deref(),
            None,
            SourceTargetKind::Monitor,
            None,
            None,
        )?;
        let (rate, channels) = (source.sample_rate(), source.channels());
        let enc = AacEncoder::new(rate, channels, job.options.audio_bitrate_kbps);
        if enc.channels != channels
            || (rate != 7350 && AacEncoder::nearest_sample_rate(rate) != rate)
        {
            return Err("Desktop audio format cannot be preserved in AAC".into());
        }
        let track = movie.writer.add_audio(AudioTrackSpec::aac(
            "Desktop audio",
            *b"und",
            rate,
            channels,
            enc.audio_specific_config(),
        ));
        movie.sound_tracks += 1;
        Ok(Self {
            source,
            encoder: AacPcmStream::new(enc),
            track,
            received: 0,
        })
    }

    fn drain(&mut self, movie: &mut Movie, end: Option<Duration>) -> R<()> {
        let mut pcm = self.source.read()?;
        let channels = usize::from(self.source.channels());
        if pcm.len() % channels != 0 || (!self.source.is_running() && end.is_none()) {
            return Err("Desktop audio stream interrupted".into());
        }
        if let Some(time) = end {
            let frames = time.as_nanos() * u128::from(self.source.sample_rate()) / 1_000_000_000;
            let remaining = frames.saturating_sub(self.received.into());
            pcm.truncate(usize::try_from(remaining * channels as u128).unwrap_or(usize::MAX));
        }
        self.received += (pcm.len() / channels) as u64;
        for frame in self.encoder.push_f32(&pcm) {
            movie.writer.write_audio_sample_with_duration(
                self.track,
                &frame.data,
                frame.samples_per_channel,
            )?;
        }
        if end.is_some() {
            if self.received == 0 {
                return Err("Desktop audio returned no samples".into());
            }
            for frame in self.encoder.finish() {
                movie.writer.write_audio_sample_with_duration(
                    self.track,
                    &frame.data,
                    (self.received % 1024) as u32,
                )?;
            }
        }
        Ok(())
    }
}

pub(super) fn record(job: &Job, part: &Path, file: File, follow: &mut Follow) -> R<Movie> {
    devices::set_dpi_awareness();
    let s = job.options;
    let displays: Vec<_> = devices::enumerate_monitors()
        .into_iter()
        .map(|m| m.bounds)
        .collect();
    if displays.is_empty() {
        return Err("No readable desktop displays for cursor follow capture".into());
    }
    let mut screen = Desktop::open()?;
    let mut pointer = Desktop::open()?;
    let mut movie = Movie::open(job, part, file, None)?;
    let poll = Duration::from_millis(s.poll_ms);
    let duration = Duration::from_millis(s.duration_ms);
    let scale = desktop_clock(s.fps);
    let tick = |time: Duration| {
        u64::try_from(time.as_nanos() * u128::from(scale) / 1_000_000_000)
            .map_err(|_| "Recording exceeds the movie clock".to_string())
    };
    let mut sound = if s.desktop_audio {
        Some(Sound::open(job, &mut movie)?)
    } else {
        None
    };
    let (x, y, buttons) = pointer.pointer()?;
    follow.sample(
        Sample {
            time_ms: 0.0,
            x,
            y,
            buttons,
        },
        s,
    );
    let start = Instant::now();
    std::thread::scope(|scope| -> R<()> {
        let (send, events) = mpsc::channel();
        let (stop, done) = mpsc::channel::<()>();
        let sampler = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                let mut last = (x, y, buttons);
                while let Err(mpsc::RecvTimeoutError::Timeout) = done.recv_timeout(poll) {
                    let state = match pointer.pointer() {
                        Ok(p) => p,
                        Err(e) => {
                            let _ = send.send(Err(e));
                            break;
                        }
                    };
                    if state != last {
                        last = state;
                        let (x, y, buttons) = state;
                        let sample = Sample {
                            time_ms: start.elapsed().as_secs_f64() * 1000.0,
                            x,
                            y,
                            buttons,
                        };
                        if send.send(Ok(sample)).is_err() {
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("Cannot start pointer sampling: {e}"))?;
        let mut previous = None;
        let mut next = Duration::ZERO;
        let end = loop {
            job.check()?;
            let elapsed = start.elapsed();
            if previous.is_some()
                && (elapsed >= duration
                    || job
                        .progress
                        .is_some_and(|p| p.finish.load(Ordering::Acquire)))
            {
                break elapsed.min(duration);
            }
            if elapsed < next {
                std::thread::sleep((next - elapsed).min(poll).min(duration - elapsed));
                continue;
            }
            for event in events.try_iter() {
                follow.sample(event?, s);
            }
            let now = if previous.is_some() {
                start.elapsed().min(duration)
            } else {
                Duration::ZERO
            };
            let pts = tick(now)?;
            if let Some(prev) = previous {
                if pts >= tick(duration)? {
                    break duration;
                }
                if pts <= prev {
                    continue;
                }
                movie.duration(pts - prev)?;
            }
            let time_ms = now.as_secs_f64() * 1000.0;
            let rect = follow.frame(time_ms, &displays, s)?;
            let bytes = screen.pixels(rect)?;
            movie.frame(job, Source::Desktop(&bytes), rect, follow, time_ms)?;
            if let Some(audio) = &mut sound {
                if start.elapsed() < duration {
                    audio.drain(&mut movie, None)?;
                }
            }
            previous = Some(pts);
            // Skip missed capture instants, never shorten playback. The last
            // delivered picture stays on screen until the next actual grab.
            let elapsed_ns = start.elapsed().as_nanos();
            let fps = u128::from(s.fps);
            let index = elapsed_ns * fps / 1_000_000_000 + 1;
            let ns = (index * 1_000_000_000).div_ceil(fps);
            next = Duration::new((ns / 1_000_000_000) as u64, (ns % 1_000_000_000) as u32);
        };
        drop(stop);
        sampler.join().map_err(|_| "Pointer sampling interrupted")?;
        for event in events.try_iter() {
            event?;
        }
        movie.duration(tick(end)? - previous.ok_or("No screen frames")?)?;
        if let Some(audio) = &mut sound {
            audio.drain(&mut movie, Some(end))?;
        }
        Ok(())
    })?;
    Ok(movie)
}
