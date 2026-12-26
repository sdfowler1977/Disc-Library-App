use super::{
    analysis::{self, Visual},
    retained_time, Cut, Thresholds, R,
};
use crate::audio_mastering::Soundtrack;
use crate::footage::{self, Clip};
use crate::interchange_atoms::Chapter;
use crate::media_pipeline::{
    self,
    compute::parallel_map,
    ffv1::Ffv1Encoder,
    h264::BaselineH264Decoder,
    mkv, mp4,
    mpeg2::{DecodedFrame, Mpeg2Reader},
    source,
    types::{MarkerKind, MarkerSpan},
};
use crate::scene_qc::Picture;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

enum Media {
    Movie(Vec<mp4::Mp4Track>),
    Native(crate::vhs_restore::Container),
    Wave,
    Tape(Clip),
    Decoded(Clip),
}

pub(super) struct Recording {
    pub duration: u64,
    pub pictures: Vec<(u64, Visual)>,
    sound: Option<Soundtrack>,
    delay: u64,
    media: Media,
    // Display times suitable for a splice, in source order.
    starts: Vec<u64>,
    resumes: Vec<u64>,
}

fn ms(samples: u64, rate: u32) -> u64 {
    ((samples as u128 * 1000 + u128::from(rate) / 2) / u128::from(rate)) as u64
}

fn clock(track: &mp4::Mp4Track) -> R<Vec<u64>> {
    if track.timescale == 0
        || track.sizes.len() != track.sample_durations.len()
        || track.sample_durations.contains(&0)
        || track.sizes.is_empty()
    {
        return Err("Incomplete sample timing".into());
    }
    let mut ticks = 0u64;
    let mut times = Vec::with_capacity(track.sizes.len());
    for &d in &track.sample_durations {
        times.push(
            ms(ticks.saturating_sub(track.media_start), track.timescale) + track.start_delay_ms,
        );
        ticks += u64::from(d);
    }
    Ok(times)
}

const W: usize = 80;
const H: usize = 48;

fn plane(data: &[u8], width: usize, height: usize, step: usize) -> Vec<u8> {
    let (w, h) = (W / step, H / step);
    (0..w * h)
        .map(|i| data[(i / w * height / h) * width + (i % w * width / w)])
        .collect()
}

fn rgb(frame: &[u8], width: usize, height: usize) -> Picture {
    let mut p = Picture::solid(W as u32, H as u32, 0);
    for i in 0..W * H {
        let pos = ((i / W * height / H) * width + (i % W * width / W)) * 3;
        let (r, g, b) = (
            frame[pos] as i32,
            frame[pos + 1] as i32,
            frame[pos + 2] as i32,
        );
        p.luma[i] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
        if i % 2 == 0 && (i / W) % 2 == 0 {
            let c = (i / W / 2) * (W / 2) + (i % W) / 2;
            p.cb[c] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128) as u8;
            p.cr[c] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128) as u8;
        }
    }
    p
}

fn thumbnail(w: usize, h: usize, y: &[u8], u: &[u8], v: &[u8]) -> R<Picture> {
    if w < 2 || h < 2 || y.len() < w * h || u.len() < w / 2 * (h / 2) || v.len() < w / 2 * (h / 2) {
        return Err("Truncated picture plane".into());
    }
    Picture::new(
        W as u32,
        H as u32,
        plane(y, w, h, 1),
        plane(u, w / 2, h / 2, 2),
        plane(v, w / 2, h / 2, 2),
    )
}

// The MPEG reader maintains prediction state across input chunks. Run it a
// second time for export so the first pass retains only the small observations.
fn tape_batches(path: &Path, mut visit: impl FnMut(&[DecodedFrame]) -> R<()>) -> R<()> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut reader = Mpeg2Reader::new();
    let mut bytes = vec![0; 256 * 1024];
    loop {
        let n = file.read(&mut bytes).map_err(|e| e.to_string())?;
        if n == 0 {
            reader.finish();
        } else {
            reader.push(&bytes[..n]);
        }
        loop {
            let frames = reader.next_pictures()?;
            if frames.is_empty() {
                break;
            }
            visit(&frames)?;
        }
        if n == 0 {
            break;
        }
    }
    Ok(())
}

fn movie_pictures(
    file: &mut File,
    track: &mp4::Mp4Track,
    cfg: &Thresholds,
) -> R<Vec<(u64, Visual)>> {
    let mut decoder = BaselineH264Decoder::from_avcc(&track.avcc_record)?;
    let mut result = Vec::new();
    let mut ticks = 0i128;
    let mut buf = Vec::new();
    let mut batch = Vec::new();
    let mut times = Vec::new();
    for (i, &duration) in track.sample_durations.iter().enumerate() {
        mp4::read_sample_into(file, track, i, &mut buf)?;
        let frame = decoder.decode_avcc_sample(&buf)?;
        batch.push(thumbnail(
            frame.width,
            frame.height,
            &frame.y,
            &frame.u,
            &frame.v,
        )?);
        let pts = ticks + i128::from(track.composition_offsets.get(i).copied().unwrap_or(0))
            - i128::from(track.media_start);
        times.push(ms(pts.max(0) as u64, track.timescale) + track.start_delay_ms);
        ticks += duration as i128;
        if batch.len() == 256 || i + 1 == track.sizes.len() {
            result.extend(times.drain(..).zip(analysis::pictures(&batch, cfg)));
            batch.clear();
        }
    }
    result.sort_by_key(|(ms, _)| *ms);
    Ok(result)
}

fn clip_pictures(clip: &Clip, times: &[u64], cfg: &Thresholds) -> R<Vec<(u64, Visual)>> {
    let mut pictures = Vec::new();
    if times.len() != clip.frames.len() {
        return Err("Picture clock does not match the decoded recording".into());
    }
    let area = clip
        .width
        .checked_mul(clip.height)
        .and_then(|v| v.checked_mul(3))
        .ok_or("Picture size overflow")?;
    if clip.frames.iter().any(|f| f.len() != area || area == 0) {
        return Err("Truncated source picture".into());
    }
    let topology = media_pipeline::active_topology(false);
    for batch in clip.frames.chunks(256) {
        let (reduced, _) = parallel_map(&topology, "Chapter thumbnails", batch, |f| {
            rgb(f, clip.width, clip.height)
        });
        pictures.extend(analysis::pictures(&reduced, cfg));
    }
    Ok(times.iter().copied().zip(pictures).collect())
}

impl Recording {
    pub fn read(path: &Path, cfg: &Thresholds) -> R<Self> {
        let mut file = File::open(path).map_err(|e| format!("Cannot open recording: {e}"))?;
        let mut head = [0u8; 12];
        file.read_exact(&mut head)
            .map_err(|e| format!("Truncated recording: {e}"))?;
        let mut recording = Self {
            duration: 0,
            pictures: Vec::new(),
            sound: None,
            delay: 0,
            media: Media::Wave,
            starts: Vec::new(),
            resumes: Vec::new(),
        };
        let kind = source::detect(path).ok();
        if &head[..4] == b"RIFF" && &head[8..] == b"WAVE" {
            recording.sound = Some(crate::audio_mastering::read_wave(path)?);
        } else if head.starts_with(&crate::vhs_restore::CONTAINER_MAGIC) {
            // Version one uses the tape loader's 30000/1001 picture clock.
            let mut tape = crate::vhs_restore::read_container(path)?;
            let topology = media_pipeline::active_topology(false);
            let time = |i: usize| ms(i as u64 * 1001, 30000);
            for batch in tape.frames.chunks(256) {
                let (small, _) = parallel_map(&topology, "Capture thumbnails", batch, |f| {
                    thumbnail(f.width, f.height, &f.luma, &f.cb, &f.cr)
                });
                for v in analysis::pictures(&small.into_iter().collect::<R<Vec<_>>>()?, cfg) {
                    let at = time(recording.starts.len());
                    recording.starts.push(at);
                    recording.pictures.push((at, v));
                }
            }
            recording.duration = time(tape.frames.len());
            recording.resumes = recording.starts.clone();
            if !tape.samples.is_empty() {
                if tape.channels == 0 || tape.sample_rate == 0 {
                    return Err("Invalid capture audio clock".into());
                }
                recording.sound = Some(Soundtrack::new(
                    tape.sample_rate,
                    tape.channels,
                    std::mem::take(&mut tape.samples),
                ));
            }
            recording.media = Media::Native(tape);
        } else if matches!(
            kind,
            Some(source::SourceKind::ProgramStream | source::SourceKind::Mpeg2Elementary)
        ) {
            let info = source::probe(path)?;
            let (num, den) = info.fps;
            if num == 0 || den == 0 {
                return Err("Invalid tape picture rate".into());
            }
            let (width, height) = (info.size.0 as usize, info.size.1 as usize);
            let time = |i: usize| ms(i as u64 * den as u64, num);
            let topology = media_pipeline::active_topology(false);
            tape_batches(path, |frames| {
                let (reduced, _) = parallel_map(&topology, "Tape thumbnails", frames, |f| {
                    if (f.width, f.height) != (width, height) || width % 2 != 0 || height % 2 != 0 {
                        return Err("Tape picture geometry changes or is not aligned".into());
                    }
                    thumbnail(width, height, &f.y, &f.cb, &f.cr)
                });
                for v in analysis::pictures(&reduced.into_iter().collect::<R<Vec<_>>>()?, cfg) {
                    let at = time(recording.starts.len());
                    recording.starts.push(at);
                    recording.pictures.push((at, v));
                }
                Ok(())
            })?;
            if recording.starts.is_empty() {
                return Err("No tape pictures decoded".into());
            }
            recording.duration = time(recording.starts.len());
            recording.resumes = recording.starts.clone();
            let mut audio = if kind == Some(source::SourceKind::ProgramStream) {
                footage::program_tracks(path, None)?
            } else {
                Vec::new()
            };
            if !audio.is_empty() {
                recording.sound = Some(audio.remove(0));
            }
            recording.media = Media::Tape(Clip {
                width,
                height,
                fps: info.fps,
                frames: Vec::new(),
                audio,
            });
        } else if &head[4..8] == b"ftyp" || kind == Some(source::SourceKind::Mp4) {
            let tracks = mp4::read_tracks(path)?;
            if let Some(v) = tracks.iter().find(|t| t.is_video()) {
                let times = clock(v)?;
                let sync: Vec<_> = times
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        v.sync_samples.is_empty()
                            || v.sync_samples.binary_search(&(*i as u32 + 1)).is_ok()
                    })
                    .map(|(_, &t)| t)
                    .collect();
                recording.duration =
                    ms(v.duration_ticks.saturating_sub(v.media_start), v.timescale)
                        + v.start_delay_ms;
                recording.pictures = if matches!(v.codec.as_str(), "avc1" | "avc3") {
                    movie_pictures(&mut file, v, cfg)?
                } else {
                    let mut display = times.clone();
                    for (time, &offset) in display.iter_mut().zip(&v.composition_offsets) {
                        *time = time.saturating_add_signed(
                            i64::from(offset) * 1000 / i64::from(v.timescale),
                        );
                    }
                    display.sort_unstable();
                    clip_pictures(&footage::read_picture_only(path)?, &display, cfg)?
                };
                recording.starts = if v.composition_offsets.iter().any(|&v| v != 0) {
                    sync.clone()
                } else {
                    times
                };
                recording.resumes = sync;
            }
            if let Some(a) = tracks
                .iter()
                .filter(|t| t.is_audio())
                .min_by_key(|t| !t.enabled)
            {
                let times = clock(a)?;
                let mut sound = footage::mp4_sound(&mut file, a)?;
                let skip = (a.media_start as u128 * u128::from(sound.sample_rate)
                    / u128::from(a.timescale)) as usize;
                if skip >= sound.frames() {
                    return Err("Audio edit exceeds the decoded recording".into());
                }
                sound.samples.drain(..skip * sound.channels);
                recording.delay = a.start_delay_ms;
                recording.sound = Some(sound);
                if recording.pictures.is_empty() {
                    recording.starts = times.clone();
                    recording.resumes = times;
                }
            }
            recording.media = Media::Movie(tracks);
        } else {
            let mut clip = footage::read(path)?;
            if !clip.frames.is_empty() {
                let (num, den) = clip.fps;
                if num == 0 || den == 0 {
                    return Err("Invalid picture rate".into());
                }
                let time = |i: usize| ms(i as u64 * den as u64, num);
                recording.duration = time(clip.frames.len());
                recording.starts = (0..clip.frames.len()).map(time).collect();
                recording.resumes = recording.starts.clone();
                recording.pictures = clip_pictures(&clip, &recording.starts, cfg)?;
            } else if clip.audio.len() != 1 {
                return Err("Choose a single audio recording for wave export".into());
            }
            if !clip.audio.is_empty() {
                recording.sound = Some(clip.audio.remove(0));
            }
            recording.media = Media::Decoded(clip);
        }
        if let Some(s) = &recording.sound {
            if s.frames() == 0
                || s.samples.len() % s.channels != 0
                || s.samples.iter().any(|v| !v.is_finite())
            {
                return Err("Invalid audio samples".into());
            }
            if recording.duration == 0 {
                recording.duration = ms(s.frames() as u64, s.sample_rate) + recording.delay;
            }
        }
        if recording.duration == 0 || recording.duration.div_ceil(analysis::BIN) > u32::MAX as u64 {
            return Err("Invalid recording duration".into());
        }
        Ok(recording)
    }

    pub fn audio(&self) -> Option<(&Soundtrack, u64)> {
        self.sound.as_ref().map(|s| (s, self.delay))
    }

    pub fn extension(&self, source: &Path) -> String {
        match &self.media {
            Media::Native(_) => "disctape".into(),
            Media::Movie(_) => source
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("mp4")
                .to_lowercase(),
            Media::Tape(_) => "mkv".into(),
            Media::Decoded(clip) if !clip.frames.is_empty() => "mkv".into(),
            _ => "wav".into(),
        }
    }

    pub fn align(&self, cuts: &mut [Cut], gaps: &[analysis::Gap], cfg: &Thresholds) -> R<()> {
        let nearest = |times: &[u64], target: u64, start: bool| -> R<u64> {
            if times.is_empty() || target == 0 || target == self.duration {
                return Ok(target);
            }
            // A keyframe outside a detected gap can discard the start of the
            // returning program. Snap inwards when there is no safe padding.
            let gap = gaps.iter().find(|g| g.split_ms == target);
            let lower = gap.map_or(target, |g| g.start_ms);
            let upper = gap.map_or(target, |g| g.end_ms);
            let i = times.partition_point(|&v| v < target);
            let value = times[i.saturating_sub(1)..(i + 1).min(times.len())]
                .iter()
                .filter(|&&v| if start { v >= lower } else { v <= upper })
                .min_by_key(|&&v| v.abs_diff(target))
                .copied()
                .filter(|&v| v.abs_diff(target) <= cfg.snap_ms)
                .ok_or_else(|| format!("No safe sample within {} ms of {target} ms. Adjust the break or export chapters.",cfg.snap_ms))?;
            Ok(value)
        };
        for cut in cuts {
            cut.start_ms = nearest(&self.starts, cut.start_ms, true)?;
            cut.end_ms = nearest(&self.resumes, cut.end_ms, false)?;
        }
        Ok(())
    }

    pub fn write(
        self,
        source: &Path,
        path: &Path,
        cuts: &[Cut],
        chapters: &[Chapter],
        duration: u64,
    ) -> R<()> {
        match self.media {
            Media::Native(mut tape) => {
                let mut times = self.starts.into_iter();
                tape.frames.retain(|_| {
                    times
                        .next()
                        .is_some_and(|ms| retained_time(ms, cuts).is_some())
                });
                if let Some(sound) = self.sound {
                    for range in ranges(&sound, cuts) {
                        tape.samples.extend_from_slice(&sound.samples[range]);
                    }
                }
                crate::vhs_restore::write_container(path, &tape)
            }
            Media::Movie(ref tracks) => {
                if tracks.iter().filter(|t| t.is_video()).count() > 1
                    || tracks.iter().any(|t| !t.is_audio() && !t.is_video())
                {
                    return Err("Sample copying requires one picture angle and audio tracks only. Chapter export remains available.".into());
                }
                let mut selection = Vec::new();
                for t in tracks {
                    let times = clock(t)?;
                    let mut kept = Vec::new();
                    let mut start = 0;
                    // Round the cumulative removed time on each audio clock, so
                    // fractional packet differences do not accumulate at joins.
                    let mut error = 0i64;
                    for cut in cuts {
                        let a = times.partition_point(|&v| v < cut.start_ms);
                        let target = cut.end_ms.saturating_add_signed(error);
                        let mut b = times.partition_point(|&v| v < target);
                        if cut.end_ms == self.duration {
                            b = times.len();
                        } else if t.is_audio()
                            && b > a
                            && b < times.len()
                            && times[b - 1].abs_diff(target) < times[b].abs_diff(target)
                        {
                            b -= 1;
                        }
                        if b < a || a < start {
                            return Err("Cuts overlap on the sample clock".into());
                        }
                        kept.extend(start..a);
                        if t.is_audio() && b < times.len() && a < times.len() {
                            error +=
                                (cut.end_ms - cut.start_ms) as i64 - (times[b] - times[a]) as i64;
                        }
                        start = b;
                    }
                    kept.extend(start..t.sizes.len());
                    selection.push(kept);
                }
                let output = File::create(path).map_err(|e| e.to_string())?;
                mp4::sample_edits::copy_selection(source, output, tracks, &selection, chapters)?;
                let delivered = mp4::read_tracks(path)?;
                if delivered.len() != tracks.len()
                    || delivered
                        .iter()
                        .zip(&selection)
                        .any(|(t, k)| t.sizes.len() != k.len())
                {
                    return Err("Incomplete copied movie".into());
                }
                Ok(())
            }
            Media::Wave => wave(
                source,
                path,
                self.sound.as_ref().ok_or("Missing wave audio")?,
                cuts,
            ),
            Media::Decoded(ref clip) if clip.frames.is_empty() => {
                let s = self.sound.as_ref().ok_or("Missing sound")?;
                let mut samples = Vec::new();
                for range in ranges(s, cuts) {
                    samples.extend_from_slice(&s.samples[range]);
                }
                let audio = Soundtrack::new(s.sample_rate, s.channels, samples);
                crate::audio_mastering::write_wave(
                    path,
                    &audio,
                    crate::audio_mastering::WaveFormat::Float32,
                )
            }
            Media::Tape(ref clip) => {
                self.lossless_clip(clip, Some(source), path, cuts, chapters, duration)
            }
            Media::Decoded(ref clip) => {
                self.lossless_clip(clip, None, path, cuts, chapters, duration)
            }
        }
    }

    // Decoded legacy sources have no general packet splice contract. Store every
    // decoded RGB byte in bottom-up DIB rows and all PCM channels as float.
    fn lossless_clip(
        &self,
        clip: &Clip,
        tape: Option<&Path>,
        path: &Path,
        cuts: &[Cut],
        chapters: &[Chapter],
        duration: u64,
    ) -> R<()> {
        let mut bitmap = vec![0u8; 40];
        let stride = (3 * clip.width).next_multiple_of(4);
        for (at, value) in [
            (0, 40),
            (4, clip.width),
            (8, clip.height),
            (20, stride * clip.height),
        ] {
            bitmap[at..at + 4].copy_from_slice(
                &u32::try_from(value)
                    .map_err(|_| "Picture too large")?
                    .to_le_bytes(),
            );
        }
        bitmap[12] = 1;
        bitmap[14] = 24;
        let (codec_id, codec_private) = if tape.is_some() {
            (
                "V_FFV1",
                Ffv1Encoder::new(clip.width, clip.height).codec_private,
            )
        } else {
            ("V_MS/VFW/FOURCC", bitmap)
        };
        let mut tracks = vec![mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: codec_id.into(),
            codec_private,
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: clip.width as u32,
                height: clip.height as u32,
                default_duration_ns: 1_000_000_000 * u64::from(clip.fps.1) / u64::from(clip.fps.0),
                colour: Default::default(),
                bits_per_channel: 8,
            },
        }];
        let audio: Vec<_> = self.sound.iter().chain(&clip.audio).collect();
        for (i, s) in audio.iter().enumerate() {
            tracks.push(mkv::MkvTrackSpec {
                track_number: i as u64 + 2,
                codec_id: "A_PCM/FLOAT/IEEE".into(),
                codec_private: vec![],
                language: s.language,
                name: s.name.clone(),
                default_track: i == 0,
                kind: mkv::MkvTrackKind::Audio {
                    sample_rate: s.sample_rate,
                    channels: s.channels as u16,
                },
            });
        }
        let mut writer = mkv::MkvWriter::create(path, "", &tracks)?;
        let mut block = |i: usize, pts: u64, pixels: &[u8]| -> R<()> {
            let start = self.starts[i];
            let end = self.starts.get(i + 1).copied().unwrap_or(self.duration);
            writer.write_block(1, pts, true, pixels)?;
            for (j, s) in audio.iter().enumerate() {
                let a = sample_at(s, start);
                let b = if end == self.duration {
                    s.samples.len()
                } else {
                    sample_at(s, end)
                };
                if a < b {
                    let data: Vec<u8> = s.samples[a..b]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    writer.write_block(j as u64 + 2, pts, true, &data)?;
                }
            }
            Ok(())
        };
        if let Some(source) = tape {
            let mut offset = 0;
            let topology = media_pipeline::active_topology(false);
            tape_batches(source, |frames| {
                if offset + frames.len() > self.starts.len()
                    || frames
                        .iter()
                        .any(|f| (f.width, f.height) != (clip.width, clip.height))
                {
                    return Err("Tape geometry or length changed during analysis".into());
                }
                let retained: Vec<_> = frames
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| {
                        retained_time(self.starts[offset + i], cuts).map(|pts| (offset + i, pts, f))
                    })
                    .collect();
                let (packets, _) = parallel_map(
                    &topology,
                    "Lossless tape pictures",
                    &retained,
                    |(_, _, f)| {
                        Ffv1Encoder::new(f.width, f.height).encode_yuv420p(&f.y, &f.cb, &f.cr)
                    },
                );
                for ((i, pts, _), packet) in retained.into_iter().zip(packets) {
                    block(i, pts, &packet)?;
                }
                offset += frames.len();
                Ok(())
            })?;
            if offset != self.starts.len() {
                return Err("Incomplete tape on export".into());
            }
        } else {
            let mut pixels = vec![0u8; stride * clip.height];
            for (i, frame) in clip.frames.iter().enumerate() {
                let Some(pts) = retained_time(self.starts[i], cuts) else {
                    continue;
                };
                for (dst, row) in pixels
                    .chunks_exact_mut(stride)
                    .zip(frame.rchunks_exact(3 * clip.width))
                {
                    for (out, p) in dst.chunks_exact_mut(3).zip(row.chunks_exact(3)) {
                        out.copy_from_slice(&[p[2], p[1], p[0]]);
                    }
                }
                block(i, pts, &pixels)?;
            }
        }
        let marks: Vec<_> = chapters
            .iter()
            .enumerate()
            .map(|(i, c)| MarkerSpan {
                start_ms: c.start_ms,
                end_ms: chapters.get(i + 1).map_or(duration, |c| c.start_ms),
                kind: MarkerKind::Chapter,
                label: c.label.clone(),
            })
            .collect();
        writer.finish_with_chapters(Some(duration), &marks)
    }
}

fn sample_at(sound: &Soundtrack, time: u64) -> usize {
    (((time * u64::from(sound.sample_rate) + 500) / 1000) as usize).min(sound.frames())
        * sound.channels
}

fn ranges(sound: &Soundtrack, cuts: &[Cut]) -> Vec<std::ops::Range<usize>> {
    let mut kept = Vec::new();
    let mut start = 0;
    for c in cuts {
        kept.push(start..sample_at(sound, c.start_ms));
        start = sample_at(sound, c.end_ms);
    }
    kept.push(start..sound.samples.len());
    kept
}

// Preserve native integer or floating-point sample words even at 24/32/64 bits.
fn wave(source: &Path, path: &Path, s: &Soundtrack, cuts: &[Cut]) -> R<()> {
    let bytes = fs::read(source).map_err(|e| e.to_string())?;
    let mut pos = 12;
    let (mut format, mut data) = (None, None);
    while let Some(header) = bytes.get(pos..pos + 8) {
        let len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        let body = bytes
            .get(pos + 8..pos + 8 + len)
            .ok_or("Truncated wave chunk")?;
        match &header[..4] {
            b"fmt " => format = Some(body),
            b"data" if data.is_none() => data = Some(body),
            b"data" => return Err("Multiple wave data chunks".into()),
            _ => {}
        }
        pos += 8 + len + len % 2;
    }
    let fmt = format.ok_or("Missing wave format")?;
    let data = data.ok_or("Missing wave data")?;
    let stride = usize::from(u16::from_le_bytes(
        fmt.get(12..14)
            .ok_or("Invalid wave format")?
            .try_into()
            .unwrap(),
    ));
    if stride == 0 || stride % s.channels != 0 || data.len() != s.frames() * stride {
        return Err("Wave sample alignment mismatch".into());
    }
    let word = stride / s.channels;
    let ranges = ranges(s, cuts);
    let size: usize = ranges.iter().map(|r| r.len() * word).sum();
    let length = 20 + fmt.len().next_multiple_of(2) + size.next_multiple_of(2);
    let mut file = File::create(path).map_err(|e| e.to_string())?;
    let mut write = |b: &[u8]| file.write_all(b).map_err(|e| e.to_string());
    write(b"RIFF")?;
    write(
        &u32::try_from(length)
            .map_err(|_| "Wave exceeds RIFF size")?
            .to_le_bytes(),
    )?;
    write(b"WAVEfmt ")?;
    write(&(fmt.len() as u32).to_le_bytes())?;
    write(fmt)?;
    if fmt.len() % 2 == 1 {
        write(&[0])?;
    }
    write(b"data")?;
    write(&(size as u32).to_le_bytes())?;
    for range in ranges {
        write(&data[range.start * word..range.end * word])?;
    }
    if size % 2 == 1 {
        write(&[0])?;
    }
    Ok(())
}
