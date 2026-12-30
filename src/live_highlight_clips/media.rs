//! Streaming reads and independent, sample-accurate movie publication.
use super::*;
use crate::audio_codecs::alac::AlacStreamDecoder;
use crate::media_pipeline::{
    aac_lc::AacLcStreamDecoder,
    ac3::Ac3StreamDecoder,
    analysis,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, Mp4Track, Mp4Writer, PcmDepth},
    types::MemoryPolicy,
    video_track, MediaTags,
};
use std::fs::{self, File};
use std::sync::atomic::AtomicU64;

pub(super) struct Stage(PathBuf);

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl Stage {
    fn create(output: &Path) -> R<(Self, File)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = output.join(format!(".highlight-{}-{id}.mov", std::process::id()));
            match File::create_new(&path) {
                Ok(file) => return Ok((Self(path), file)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage clip in {}: {e}", output.display())),
            }
        }
    }

    pub(super) fn publish(&self, output: &Path) -> R<()> {
        // Link only a fully closed movie. The filesystem checks for an
        // existing destination atomically, including a dangling symlink.
        fs::hard_link(&self.0, output).map_err(|e| {
            format!(
                "Cannot publish {} without overwriting: {e}",
                output.display()
            )
        })
    }

    pub(super) fn rollback(&self, output: &Path) {
        if disc_os_ffi::fs::same_file_identity(&self.0, output) {
            let _ = fs::remove_file(output);
        }
    }
}

pub(super) struct Crop {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

pub(super) fn crop(settings: &Settings, format: &Format) -> R<Crop> {
    let (width, height) = (format.width, format.height);
    if width % 2 != 0 || height % 2 != 0 || width > u16::MAX as usize || height > u16::MAX as usize
    {
        return Err(
            "Clips require even picture dimensions representable by the movie track".into(),
        );
    }
    let (w, h) = match settings.orientation {
        Orientation::Portrait if width >= height => ((height * 9 / 16) & !1, height),
        Orientation::Landscape if height >= width => (width, (width * 9 / 16) & !1),
        _ => (width, height),
    };
    if w < 16 || h < 16 {
        return Err("The requested crop is smaller than an encoder macroblock".into());
    }
    let origin = |focus: f64, size: usize, span: usize| {
        ((focus * size as f64 - span as f64 * 0.5).round() as usize).min(size - span) & !1
    };
    Ok(Crop {
        x: origin(settings.focus_x, width, w),
        y: origin(settings.focus_y, height, h),
        w,
        h,
    })
}

impl Crop {
    fn plane<'a>(&self, data: &'a [u8], stride: usize, sub: usize) -> std::borrow::Cow<'a, [u8]> {
        let width = self.w / sub;
        let height = self.h / sub;
        let first = self.y / sub * stride + self.x / sub;
        if width == stride {
            return (&data[first..first + width * height]).into();
        }
        let mut result = Vec::with_capacity(width * height);
        for row in 0..height {
            let offset = first + row * stride;
            result.extend_from_slice(&data[offset..offset + width]);
        }
        result.into()
    }
}

pub(super) struct Writer {
    pub clip: Clip,
    writer: Mp4Writer,
    stage: Stage,
    crop: Crop,
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    durations: memory_budget::AccountedVec<u32>,
    _workspace: BudgetLease,
}

impl Writer {
    pub fn open(
        dir: &Path,
        settings: &Settings,
        format: &Format,
        start: u64,
        event: u64,
    ) -> R<Self> {
        let crop = crop(settings, format)?;
        let (width, height) = (crop.w, crop.h);
        let path = dir.join(format!("{}-{start}.mov", settings.prefix));
        let (stage, file) = Stage::create(dir)?;
        let mut cfg = H264EncoderConfig::new_rational(width, height, format.scale, format.delta, 0);
        cfg.rate_control = RateControlMode::Lossless;
        if let Some((prim, transfer, matrix, full)) = format.color {
            cfg.color_primaries = prim.try_into().ok();
            cfg.transfer_characteristics = transfer.try_into().ok();
            cfg.matrix_coefficients = matrix.try_into().ok();
            cfg.full_range = full;
        }
        let topology = ComputeTopology::discover(
            if settings.yolo {
                MemoryPolicy::Yolo
            } else {
                crate::media_pipeline::active_memory_policy()
            },
            false,
        );
        let workspace = BudgetLease::reserve(
            "live_highlight_clips:encoder",
            RealH264Encoder::streaming_working_bytes(&cfg, &topology)?,
            settings.yolo,
        )?;
        let mut writer = Mp4Writer::create_with_file(
            &stage.0,
            file,
            width as u32,
            height as u32,
            cfg.fps,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_yolo(settings.yolo)?;
        writer.set_picture_rate(format.scale, format.delta)?;
        let encoder = RealH264Encoder::with_config(cfg);
        writer.set_video_config(encoder.avcc_record());
        if let Some((p, t, m, r)) = format.color {
            writer.set_color_info(p, t, m, r);
        }
        if let Some(icc) = &format.icc {
            writer.set_color_icc(icc.clone());
        }
        writer.set_hdr_boxes(format.hdr.clone());
        for sound in &format.audio {
            let track = writer.add_audio(sound.spec.clone());
            writer.set_audio_default(track, sound.enabled);
        }
        let clip = Clip {
            path,
            start,
            end: start,
            first_event: event,
            last_event: event,
            events: 0,
            peak_audio: 0.0,
            peak_visual: 0.0,
            width,
            height,
            frames: 0,
            audio_frames: vec![0; format.audio.len()],
            bytes: 0,
        };
        Ok(Self {
            clip,
            writer,
            stage,
            crop,
            encoder,
            topology,
            durations: memory_budget::AccountedVec::new(
                "live_highlight_clips:durations",
                settings.yolo,
            ),
            _workspace: workspace,
        })
    }

    pub fn append(&mut self, format: &Format, p: &Picture) -> R<()> {
        if p.start != self.clip.end {
            return Err("Missing picture in highlight interval".into());
        }
        let pts = rescale(p.start - self.clip.start, format.scale, 1_000_000);
        let (encoded, _) = self.encoder.try_encode_yuv420p(
            &self.topology,
            &self.crop.plane(&p.y, format.width, 1),
            &self.crop.plane(&p.u, format.width / 2, 2),
            &self.crop.plane(&p.v, format.width / 2, 2),
            pts,
            true,
        )?;
        self.writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
        self.durations.push(
            (p.end - p.start)
                .try_into()
                .map_err(|_| "Picture duration overflow")?,
        )?;
        for (i, samples) in p.audio.iter().enumerate() {
            self.writer.write_pcm_samples_f64(i, samples)?;
            self.clip.audio_frames[i] +=
                samples.len() as u64 / u64::from(format.audio[i].spec.channels);
        }
        self.clip.frames += 1;
        self.clip.end = p.end;
        Ok(())
    }

    pub fn finish(mut self, format: &Format) -> R<(Clip, Stage)> {
        let start = rescale(self.clip.start, format.scale, 1000);
        let end = rescale(self.clip.end, format.scale, 1000);
        let chapters = format
            .chapters
            .iter()
            .filter(|c| c.start_ms < end && c.end_ms > start)
            .cloned()
            .map(|mut c| {
                c.start_ms = c.start_ms.saturating_sub(start);
                c.end_ms = c.end_ms.min(end) - start;
                c
            })
            .collect();
        self.writer.set_chapters(chapters);
        self.writer.set_video_durations(&self.durations)?;
        self.writer.finish()?;
        let tracks = mp4::read_tracks_budgeted(
            &self.stage.0,
            self.topology.memory.policy == MemoryPolicy::Yolo,
        )?;
        let video = tracks
            .tracks()
            .iter()
            .find(|t| t.is_video())
            .ok_or("Missing clip picture track")?;
        let audio = tracks
            .tracks()
            .iter()
            .filter(|t| t.is_audio())
            .collect::<Vec<_>>();
        if video.width as usize != self.clip.width
            || video.height as usize != self.clip.height
            || video.sample_durations.as_slice() != &*self.durations
            || video.timescale != format.scale
            || audio.len() != format.audio.len()
            || audio.iter().enumerate().any(|(i, t)| {
                t.duration_ticks != self.clip.audio_frames[i]
                    || t.channels != format.audio[i].spec.channels
                    || t.sample_rate != format.audio[i].spec.sample_rate
                    || t.enabled != format.audio[i].enabled
            })
        {
            return Err("Highlight playback tracks differ from the selected interval".into());
        }
        self.clip.bytes = fs::metadata(&self.stage.0)
            .map_err(|e| e.to_string())?
            .len();
        Ok((self.clip, self.stage))
    }
}

enum Decoder {
    Pcm(mp4::PcmFormat),
    Aac(Box<AacLcStreamDecoder>),
    Ac3(Box<Ac3StreamDecoder>),
    Alac(AlacStreamDecoder),
}

// Keep only the current decoded sound packet. Boundaries use absolute sample
// indices so fractional frame rates cannot accumulate rounding errors.
struct Sound<'a> {
    track: &'a Mp4Track,
    decoder: Decoder,
    packet: usize,
    offset: u64,
    data: Vec<f64>,
    delay: i128,
}

fn delay(track: &Mp4Track, rate: u32) -> i128 {
    if track.start_delay_timescale != 0 {
        rescale(track.start_delay_ticks, track.start_delay_timescale, rate).into()
    } else {
        rescale(track.start_delay_ms, 1000, rate).into()
    }
}

impl<'a> Sound<'a> {
    fn new(t: &'a Mp4Track, video: &Mp4Track) -> R<(Self, SoundFormat)> {
        let (rate, channels) = (t.sample_rate, t.channels as usize);
        if channels == 0 || rate == 0 || t.timescale == 0 {
            return Err("Invalid highlight audio clock or channels".into());
        }
        let (decoder, depth) = if let Some(pcm) = t.pcm {
            (Decoder::Pcm(pcm), pcm.depth)
        } else {
            let dec = match t.codec.as_str() {
                "mp4a" => {
                    let (hz, ch) =
                        crate::media_pipeline::aac_lc::validate_aac_lc_config(t.aac_config())?;
                    if (hz, ch) != (rate, t.channels) {
                        return Err("Inconsistent AAC configuration".into());
                    }
                    Decoder::Aac(Box::new(AacLcStreamDecoder::new(channels, rate)?))
                }
                "ac-3" => Decoder::Ac3(Box::new(Ac3StreamDecoder::new())),
                "alac" => {
                    let dec = AlacStreamDecoder::new(&t.alac_cookie)?;
                    if (dec.sample_rate(), dec.channels()) != (rate, channels) {
                        return Err("Inconsistent lossless audio configuration".into());
                    }
                    Decoder::Alac(dec)
                }
                other => return Err(format!("Unsupported highlight audio codec {other}")),
            };
            (dec, PcmDepth::Float32)
        };
        let spec = AudioTrackSpec::pcm(t.name.clone(), t.language, rate, t.channels, depth);
        let delay = delay(t, rate)
            - delay(video, rate)
            - i128::from(rescale(t.media_start, t.timescale, rate));
        Ok((
            Self {
                track: t,
                decoder,
                packet: 0,
                offset: 0,
                data: Vec::new(),
                delay,
            },
            SoundFormat {
                spec,
                enabled: t.enabled,
            },
        ))
    }

    fn read(
        &mut self,
        file: &mut File,
        start: u64,
        end: u64,
        scale: u32,
        cancel: &AtomicBool,
    ) -> R<Vec<f64>> {
        let t = self.track;
        let ch = t.channels as usize;
        let from = rescale(start, scale, t.sample_rate);
        let until = rescale(end, scale, t.sample_rate);
        let count = usize::try_from(until - from)
            .ok()
            .and_then(|n| n.checked_mul(ch))
            .ok_or("Audio size overflow")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|e| e.to_string())?;
        samples.resize(count, 0.0);
        let mut pos = i128::from(from) - self.delay;
        let stop = i128::from(until) - self.delay;
        while pos < stop {
            check_cancel(cancel)?;
            let current = i128::from(self.offset);
            let next = current + (self.data.len() / ch) as i128;
            if pos < current {
                pos = current;
                continue;
            }
            if pos < next {
                let first = (pos - current) as usize * ch;
                let dst = (pos + self.delay - i128::from(from)) as usize * ch;
                let n = (next.min(stop) - pos) as usize * ch;
                samples[dst..dst + n].copy_from_slice(&self.data[first..first + n]);
                pos = next;
                continue;
            }
            if self.packet == t.sizes.len() {
                break;
            }
            self.offset = next.try_into().map_err(|_| "Audio timestamp overflow")?;
            self.data.clear();
            let bytes = mp4::read_sample(file, t, self.packet)?;
            self.packet += 1;
            let mut pcm = Vec::new();
            match &mut self.decoder {
                Decoder::Pcm(format) => format.decode_f64(&bytes, ch, &mut self.data)?,
                Decoder::Aac(d) => d.decode_frame(&bytes, &mut pcm)?,
                Decoder::Ac3(d) => {
                    d.decode_chunk(&bytes, &mut pcm)?;
                    if d.sample_rate() != Some(t.sample_rate) || d.channels() != Some(ch) {
                        return Err("Inconsistent AC-3 configuration".into());
                    }
                }
                Decoder::Alac(d) => d.decode_packet(&bytes, &mut pcm)?,
            }
            self.data.extend(pcm.into_iter().map(f64::from));
            if self.data.is_empty()
                || self.data.len() % ch != 0
                || self.data.iter().any(|s| !s.is_finite())
            {
                return Err("Invalid audio packet in recording".into());
            }
        }
        Ok(samples)
    }
}

/// Replay a saved program through the same clock and detector as a live feed.
pub fn process(source: &Path, output: &Path, settings: Settings, cancel: &AtomicBool) -> R<Report> {
    settings.validate()?;
    check_cancel(cancel)?;
    if !source.is_file() {
        return Err(format!("Missing recording file {}", source.display()));
    }
    if !output.is_dir() {
        return Err(format!("Missing output folder {}", output.display()));
    }
    let _budget = memory_budget::enter_local_config(settings.budget());
    let tracks = mp4::read_tracks_budgeted(source, settings.yolo)?;
    let tracks = tracks.tracks();
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Recording has no picture track")?;
    if video.sizes.is_empty() || video.timescale == 0 {
        return Err("Recording has no timed pictures".into());
    }
    let mut pictures = File::open(source).map_err(|e| e.to_string())?;
    let mut audio_file = File::open(source).map_err(|e| e.to_string())?;
    let (mut sound, audio) = tracks
        .iter()
        .filter(|t| t.is_audio())
        .map(|t| Sound::new(t, video))
        .collect::<R<Vec<_>>>()?
        .into_iter()
        .unzip::<_, _, Vec<_>, Vec<_>>();
    let clock = video.presentation_timeline()?;
    let mut chapters = mp4::read_chapters(source)?;
    // The chapter list stores starts only. Its final entry runs to the
    // end of the movie and can also cover the beginning of a later clip.
    if let Some(last) = chapters.last_mut() {
        last.end_ms = rescale(clock.duration_ticks, video.timescale, 1000);
    }
    let format = Format {
        width: video.width as usize,
        height: video.height as usize,
        scale: video.timescale,
        delta: video.sample_delta,
        audio,
        color: video.color_nclx,
        icc: video.color_icc.clone(),
        hdr: video.hdr_boxes.clone(),
        chapters,
    };
    let yolo = settings.yolo;
    let schedule = settings.schedule()?;
    let mut session = Session::new(settings, output, format, schedule.clone(), false)?;
    let on_frame = |index: usize, frame: crate::media_pipeline::h264::DecodedYuvFrame| {
        check_cancel(cancel)?;
        let stamp = clock
            .samples
            .get(index)
            .ok_or("Missing picture timestamp")?;
        let start = stamp.pts;
        let end = start
            .checked_add(stamp.duration)
            .ok_or("Picture timestamp overflow")?;
        if frame.bit_depth() != 8
            || (frame.width, frame.height) != (video.width as usize, video.height as usize)
        {
            return Err("Highlight input requires a consistent 8-bit picture format".into());
        }
        let count = sound
            .iter()
            .try_fold(0usize, |n, s| {
                let frames = rescale(end, video.timescale, s.track.sample_rate)
                    - rescale(start, video.timescale, s.track.sample_rate);
                usize::try_from(frames)
                    .ok()?
                    .checked_mul(s.track.channels as usize)?
                    .checked_add(n)
            })
            .ok_or("Highlight audio size overflow")?;
        let lease = Picture::reserve(frame.y.len(), count, yolo)?;
        let audio = sound
            .iter_mut()
            .map(|s| s.read(&mut audio_file, start, end, video.timescale, cancel))
            .collect::<R<_>>()?;
        session.push(
            Picture {
                start,
                end,
                y: frame.y,
                u: frame.u,
                v: frame.v,
                audio,
                _lease: lease,
            },
            cancel,
        )?;
        Ok(true)
    };
    schedule.run(|| match video.codec.as_str() {
        "avc1" | "avc3" => {
            analysis::stream_ordered_avc_frames_from_software(&mut pictures, video, 0, on_frame)
        }
        "hev1" | "hvc1" => {
            video_track::stream_ordered_hevc_frames_from_software(&mut pictures, video, 0, on_frame)
        }
        "av01" => {
            video_track::stream_ordered_av1_frames_from_software(&mut pictures, video, 0, on_frame)
        }
        codec => Err(format!("Unsupported highlight video codec {codec}")),
    })?;
    if session.report.frames != clock.samples.len() as u64 {
        return Err("Incomplete recording picture track".into());
    }
    session.finish(cancel)
}
