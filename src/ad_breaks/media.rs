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
    mkv,
    mp4::{
        self,
        sample_edits::{SampleEntry, TrackEdit},
    },
    mpeg2::{DecodedFrame, Mpeg2Reader},
    source,
    types::{MarkerKind, MarkerSpan},
};
use crate::scene_qc::Picture;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

struct SubtitleStream {
    codec_id: String,
    codec_private: Vec<u8>,
    language: [u8; 3],
    name: String,
    blocks: Vec<mkv::MkvBlock>,
}

struct OutSubtitleBlock {
    track_number: u64,
    pts_ms: u64,
    duration_ms: Option<u64>,
    data: Vec<u8>,
}

enum Media {
    Movie {
        tracks: Vec<mp4::Mp4Track>,
        movie_clock: u64,
        edits: Vec<(u64, u64)>,
    },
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
    subtitles: Vec<SubtitleStream>,
    // Display times suitable for a splice, in source order.
    starts: Vec<u64>,
    resumes: Vec<u64>,
}

fn ms(samples: u64, rate: u32) -> u64 {
    ((samples as u128 * 1000 + u128::from(rate) / 2) / u128::from(rate)) as u64
}

fn scale_round(value: u64, num: u64, den: u64) -> R<u64> {
    if den == 0 {
        return Err("Invalid clock denominator".into());
    }
    u64::try_from((u128::from(value) * u128::from(num) + u128::from(den) / 2) / u128::from(den))
        .map_err(|_| "Timestamp scaling overflow".into())
}

fn map_ms(t: u64, cuts: &[Cut]) -> u64 {
    let mut removed = 0u64;
    for c in cuts {
        if t <= c.start_ms {
            break;
        }
        removed += t.min(c.end_ms) - c.start_ms;
    }
    t - removed
}

fn map_ticks(t: u64, cuts: &[(u64, u64)]) -> u64 {
    let mut removed = 0u64;
    for &(start, end) in cuts {
        if t <= start {
            break;
        }
        removed += t.min(end) - start;
    }
    t - removed
}

fn has_reordering(track: &mp4::Mp4Track) -> bool {
    let Some(&first) = track.composition_offsets.first() else {
        return false;
    };
    track.composition_offsets.iter().any(|&v| v != first)
}

fn track_clock(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
) -> R<(Vec<u64>, Vec<u64>)> {
    if track.timescale == 0
        || track.sizes.len() != track.sample_durations.len()
        || track.sample_durations.contains(&0)
        || track.sizes.is_empty()
    {
        return Err("Incomplete sample timing".into());
    }
    let delay_ms = scale_round(orig_delay_movie, 1000, movie_clock)?;
    let mut ticks = 0u64;
    let mut decode_ticks = Vec::with_capacity(track.sizes.len());
    let mut times = Vec::with_capacity(track.sizes.len());
    for (i, &d) in track.sample_durations.iter().enumerate() {
        decode_ticks.push(ticks);
        let ctts = i128::from(track.composition_offsets.get(i).copied().unwrap_or(0));
        let pts = i128::from(ticks) + ctts - i128::from(orig_media_start);
        times.push(ms(pts.max(0) as u64, track.timescale) + delay_ms);
        ticks = ticks
            .checked_add(u64::from(d))
            .ok_or("Track duration overflow")?;
    }
    Ok((decode_ticks, times))
}

fn track_duration_ms(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
) -> R<u64> {
    let delay_ms = scale_round(orig_delay_movie, 1000, movie_clock)?;
    if track.composition_offsets.is_empty() {
        return Ok(ms(
            track.duration_ticks.saturating_sub(orig_media_start),
            track.timescale,
        ) + delay_ms);
    }
    let mut ticks = 0u64;
    let mut max_end = 0u64;
    for (i, &d) in track.sample_durations.iter().enumerate() {
        let ctts = i128::from(track.composition_offsets.get(i).copied().unwrap_or(0));
        let end = i128::from(ticks) + i128::from(d) + ctts - i128::from(orig_media_start);
        if end > 0 {
            max_end = max_end.max(end as u64);
        }
        ticks = ticks
            .checked_add(u64::from(d))
            .ok_or("Track duration overflow")?;
    }
    Ok(ms(max_end, track.timescale) + delay_ms)
}

fn sample_index_at(track: &mp4::Mp4Track, times: &[u64], target_ms: u64, min_idx: usize) -> usize {
    if track.is_video() && has_reordering(track) && !track.sync_samples.is_empty() {
        if target_ms == 0 && min_idx == 0 {
            return 0;
        }
        for &sync_one_based in &track.sync_samples {
            let idx = (sync_one_based as usize).saturating_sub(1);
            if idx >= min_idx && idx < times.len() && times[idx] >= target_ms {
                return idx;
            }
        }
        return times.len();
    }
    min_idx + times[min_idx..].partition_point(|&v| v < target_ms)
}

fn recompute_track_elst(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
    first_kept: usize,
    first_decode_tick: u64,
    cuts_before_first: &[Cut],
) -> R<(u64, u64)> {
    if cuts_before_first.is_empty() && first_kept == 0 {
        return Ok((orig_media_start, orig_delay_movie));
    }
    let scale = u64::from(track.timescale);
    let c0 = i128::from(
        track
            .composition_offsets
            .get(first_kept)
            .copied()
            .unwrap_or(0),
    );
    let orig_delay_track = i128::from(scale_round(orig_delay_movie, scale, movie_clock)?);
    let orig_pts_track =
        orig_delay_track + i128::from(first_decode_tick) + c0 - i128::from(orig_media_start);

    let removed_ms: u64 = cuts_before_first.iter().map(|c| c.end_ms - c.start_ms).sum();
    let removed_track = i128::from(scale_round(removed_ms, scale, 1000)?);

    if let Some(last_cut) = cuts_before_first.last() {
        let cut_end_track = i128::from(scale_round(last_cut.end_ms, scale, 1000)?);
        if orig_pts_track < cut_end_track {
            let trim_track = cut_end_track - orig_pts_track;
            let resume_ms = last_cut.end_ms.saturating_sub(removed_ms);
            let new_delay_movie = scale_round(resume_ms, movie_clock, 1000)?;
            let media_start = c0 + trim_track;
            if media_start >= 0 {
                return Ok((
                    u64::try_from(media_start).map_err(|_| "Media start overflow")?,
                    new_delay_movie,
                ));
            }
            let extra_delay = scale_round(
                u64::try_from(-media_start).map_err(|_| "Delay overflow")?,
                movie_clock,
                scale,
            )?;
            return Ok((
                0,
                new_delay_movie
                    .checked_add(extra_delay)
                    .ok_or("Track delay overflow")?,
            ));
        }
    }

    let target_pts_track = orig_pts_track - removed_track;
    if target_pts_track >= 0 && c0 >= 0 {
        let new_delay_movie = scale_round(
            u64::try_from(target_pts_track).map_err(|_| "Delay overflow")?,
            movie_clock,
            scale,
        )?;
        let new_media_start = u64::try_from(c0).map_err(|_| "Media start overflow")?;
        Ok((new_media_start, new_delay_movie))
    } else {
        let offset = target_pts_track - c0;
        if offset >= 0 {
            let new_delay_movie = scale_round(
                u64::try_from(offset).map_err(|_| "Delay overflow")?,
                movie_clock,
                scale,
            )?;
            Ok((0, new_delay_movie))
        } else {
            let new_media_start =
                u64::try_from(-offset).map_err(|_| "Media start overflow")?;
            Ok((new_media_start, 0))
        }
    }
}

fn is_pgs_clear(data: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + 3 <= data.len() {
        let seg_type = data[pos];
        let seg_len = u16::from_be_bytes([data[pos + 1], data[pos + 2]]) as usize;
        let body_start = pos + 3;
        let body_end = body_start + seg_len;
        if body_end > data.len() {
            break;
        }
        if seg_type == 0x16 && seg_len >= 11 {
            return data[body_start + 10] == 0;
        }
        pos = body_end;
    }
    false
}

fn trim_mkv_subtitles(
    track_number: u64,
    stream: &SubtitleStream,
    cuts: &[Cut],
    source_duration: u64,
) -> Vec<OutSubtitleBlock> {
    let mut blocks = stream.blocks.clone();
    blocks.sort_by_key(|b| b.pts_ms);
    let mut out = Vec::new();
    let is_pgs = stream.codec_id == "S_HDMV/PGS";
    let mut pgs_active = false;

    for (idx, blk) in blocks.iter().enumerate() {
        if let Some(dur) = blk.duration_ms {
            let out_start = map_ms(blk.pts_ms, cuts);
            let out_end = map_ms(blk.pts_ms.saturating_add(dur), cuts);
            if out_end > out_start {
                out.push(OutSubtitleBlock {
                    track_number,
                    pts_ms: out_start,
                    duration_ms: Some(out_end - out_start),
                    data: blk.data.clone(),
                });
            }
        } else if is_pgs {
            let next_pts = blocks
                .get(idx + 1)
                .map_or(source_duration.max(blk.pts_ms.saturating_add(1)), |b| {
                    b.pts_ms.max(blk.pts_ms)
                });
            let out_start = map_ms(blk.pts_ms, cuts);
            let out_end = map_ms(next_pts, cuts);
            let visible = out_end > out_start
                || (idx + 1 == blocks.len() && retained_time(blk.pts_ms, cuts).is_some());
            if !visible {
                continue;
            }
            let clear = is_pgs_clear(&blk.data);
            if clear {
                if !pgs_active {
                    continue;
                }
                pgs_active = false;
            } else {
                pgs_active = true;
            }
            out.push(OutSubtitleBlock {
                track_number,
                pts_ms: out_start,
                duration_ms: None,
                data: blk.data.clone(),
            });
        } else if let Some(out_pts) = retained_time(blk.pts_ms, cuts) {
            out.push(OutSubtitleBlock {
                track_number,
                pts_ms: out_pts,
                duration_ms: None,
                data: blk.data.clone(),
            });
        }
    }
    out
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
    orig_media_start: u64,
    elst_delay_ms: u64,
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
        let pts = ticks + i128::from(track.composition_offsets.get(i).copied().unwrap_or(0))
            - i128::from(orig_media_start);
        if pts + i128::from(duration) > 0 {
            batch.push(thumbnail(
                frame.width,
                frame.height,
                &frame.y,
                &frame.u,
                &frame.v,
            )?);
            times.push(ms(pts.max(0) as u64, track.timescale) + elst_delay_ms);
        }
        ticks += i128::from(duration);
        if batch.len() == 256 || (i + 1 == track.sizes.len() && !batch.is_empty()) {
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
            subtitles: Vec::new(),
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
            let (movie_clock, edits) = mp4::read_track_edits(path)?;
            if tracks.len() != edits.len() {
                return Err("Track edit list count mismatch".into());
            }
            if let Some((v_idx, v)) = tracks.iter().enumerate().find(|(_, t)| t.is_video()) {
                let (v_media_start, v_delay_movie) = edits[v_idx];
                let v_delay_ms = scale_round(v_delay_movie, 1000, movie_clock)?;
                let (_, times) = track_clock(v, v_media_start, v_delay_movie, movie_clock)?;
                let sync: Vec<_> = times
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        v.sync_samples.is_empty()
                            || v.sync_samples.binary_search(&(*i as u32 + 1)).is_ok()
                    })
                    .map(|(_, &t)| t)
                    .collect();
                recording.duration = track_duration_ms(v, v_media_start, v_delay_movie, movie_clock)?;
                recording.pictures = if matches!(v.codec.as_str(), "avc1" | "avc3") {
                    movie_pictures(&mut file, v, v_media_start, v_delay_ms, cfg)?
                } else {
                    let mut display = times.clone();
                    display.sort_unstable();
                    clip_pictures(&footage::read_picture_only(path)?, &display, cfg)?
                };
                recording.starts = if has_reordering(v) {
                    sync.clone()
                } else {
                    times
                };
                recording.resumes = sync;
            }
            if let Some((a_idx, a)) = tracks
                .iter()
                .enumerate()
                .filter(|(_, t)| t.is_audio())
                .min_by_key(|(_, t)| !t.enabled)
            {
                let (a_media_start, a_delay_movie) = edits[a_idx];
                let (_, times) = track_clock(a, a_media_start, a_delay_movie, movie_clock)?;
                let mut sound = footage::mp4_sound(&mut file, a)?;
                let skip = (a_media_start as u128 * u128::from(sound.sample_rate)
                    / u128::from(a.timescale)) as usize;
                if skip >= sound.frames() {
                    return Err("Audio edit exceeds the decoded recording".into());
                }
                sound.samples.drain(..skip * sound.channels);
                recording.delay = scale_round(a_delay_movie, 1000, movie_clock)?;
                recording.sound = Some(sound);
                if recording.pictures.is_empty() {
                    recording.starts = times.clone();
                    recording.resumes = times;
                }
            }
            recording.media = Media::Movie {
                tracks,
                movie_clock,
                edits,
            };
        } else {
            let mut clip = footage::read(path)?;
            if kind == Some(source::SourceKind::Matroska) {
                if let Ok(demux) = mkv::read_mkv_media(path) {
                    for tr in demux.tracks.into_iter().filter(|t| t.track_type == 17) {
                        let blocks: Vec<mkv::MkvBlock> = demux
                            .blocks
                            .iter()
                            .filter(|b| b.track_number == tr.track_number)
                            .cloned()
                            .collect();
                        recording.subtitles.push(SubtitleStream {
                            codec_id: tr.codec_id,
                            codec_private: tr.codec_private,
                            language: tr.language,
                            name: tr.name,
                            blocks,
                        });
                    }
                }
            } else if kind == Some(source::SourceKind::TransportStream) {
                if let Ok(subs) = mkv::read_transport_subtitles(path) {
                    for (tr, blocks) in subs {
                        recording.subtitles.push(SubtitleStream {
                            codec_id: tr.codec_id,
                            codec_private: tr.codec_private,
                            language: tr.language,
                            name: tr.name,
                            blocks,
                        });
                    }
                }
            }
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
            Media::Movie { .. } => source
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
            Media::Movie {
                ref tracks,
                movie_clock,
                ref edits,
            } => {
                if tracks.iter().filter(|t| t.is_video()).count() > 1
                    || tracks
                        .iter()
                        .any(|t| !t.is_audio() && !t.is_video() && !t.is_subtitle())
                {
                    return Err("Sample copying requires one picture angle, audio, and subtitle tracks only. Chapter export remains available.".into());
                }
                let mut track_edits = Vec::with_capacity(tracks.len());
                for (track_idx, t) in tracks.iter().enumerate() {
                    let (orig_media_start, orig_delay_movie) = edits[track_idx];
                    if t.is_subtitle() {
                        track_edits.push(build_subtitle_track_edit(
                            t,
                            orig_media_start,
                            orig_delay_movie,
                            movie_clock,
                            cuts,
                            duration,
                        )?);
                        continue;
                    }
                    let (decode_ticks, times) =
                        track_clock(t, orig_media_start, orig_delay_movie, movie_clock)?;
                    let mut kept = Vec::new();
                    let mut cuts_before_first: Vec<Cut> = Vec::new();
                    let mut start = 0usize;
                    let mut out_ticks_written = 0u64;
                    let mut first_elst: Option<(u64, u64)> = None;
                    let mut removed_ms_so_far = 0u64;
                    for &cut in cuts {
                        let a = sample_index_at(t, &times, cut.start_ms, start);
                        if a < start {
                            return Err("Cuts overlap on the sample clock".into());
                        }
                        if a > start {
                            if kept.is_empty() {
                                first_elst = Some(recompute_track_elst(
                                    t,
                                    orig_media_start,
                                    orig_delay_movie,
                                    movie_clock,
                                    start,
                                    decode_ticks[start],
                                    &cuts_before_first,
                                )?);
                            }
                            for idx in start..a {
                                kept.push(idx);
                                out_ticks_written += u64::from(t.sample_durations[idx]);
                            }
                        }
                        if kept.is_empty() {
                            cuts_before_first.push(cut);
                        }
                        removed_ms_so_far += cut.end_ms - cut.start_ms;
                        let target_ms = if t.is_audio() && !kept.is_empty() {
                            let (ms_start, d_movie) = first_elst.unwrap();
                            let delay_track =
                                scale_round(d_movie, u64::from(t.timescale), movie_clock)?;
                            let out_end_track = i128::from(delay_track)
                                + i128::from(out_ticks_written)
                                - i128::from(ms_start);
                            let out_end_ms = if out_end_track <= 0 {
                                0i64
                            } else {
                                ms(out_end_track as u64, t.timescale) as i64
                            };
                            let desired_out_ms = (cut.end_ms - removed_ms_so_far) as i64;
                            let drift_ms = out_end_ms - desired_out_ms;
                            cut.end_ms.saturating_add_signed(drift_ms)
                        } else {
                            cut.end_ms
                        };
                        let mut b = if cut.end_ms == self.duration {
                            times.len()
                        } else {
                            sample_index_at(t, &times, target_ms, a)
                        };
                        if cut.end_ms != self.duration
                            && t.is_audio()
                            && b > a
                            && b < times.len()
                            && times[b - 1].abs_diff(target_ms) < times[b].abs_diff(target_ms)
                        {
                            b -= 1;
                        }
                        if b < a {
                            return Err("Cuts overlap on the sample clock".into());
                        }
                        start = b;
                    }
                    if start < t.sizes.len() {
                        if kept.is_empty() {
                            first_elst = Some(recompute_track_elst(
                                t,
                                orig_media_start,
                                orig_delay_movie,
                                movie_clock,
                                start,
                                decode_ticks[start],
                                &cuts_before_first,
                            )?);
                        }
                        kept.extend(start..t.sizes.len());
                    }
                    let (media_start, delay_movie) =
                        first_elst.unwrap_or((orig_media_start, orig_delay_movie));
                    track_edits.push(TrackEdit {
                        samples: kept
                            .into_iter()
                            .map(|index| SampleEntry::Copy {
                                index,
                                duration: None,
                            })
                            .collect(),
                        media_start,
                        delay_movie,
                    });
                }
                let expected_counts: Vec<usize> = tracks
                    .iter()
                    .zip(&track_edits)
                    .filter(|(t, e)| !(t.is_subtitle() && e.samples.is_empty()))
                    .map(|(_, e)| e.samples.len())
                    .collect();
                let output = File::create(path).map_err(|e| e.to_string())?;
                mp4::sample_edits::copy_selection(source, output, tracks, &track_edits, chapters)?;
                let delivered = mp4::read_tracks(path)?;
                if delivered.len() != expected_counts.len()
                    || delivered
                        .iter()
                        .zip(&expected_counts)
                        .any(|(t, &count)| t.sizes.len() != count)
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
        let first_sub_track = audio.len() as u64 + 2;
        let mut sub_events = Vec::new();
        for (i, sub) in self.subtitles.iter().enumerate() {
            let track_number = first_sub_track + i as u64;
            tracks.push(mkv::MkvTrackSpec {
                track_number,
                codec_id: sub.codec_id.clone(),
                codec_private: sub.codec_private.clone(),
                language: sub.language,
                name: sub.name.clone(),
                default_track: false,
                kind: mkv::MkvTrackKind::Subtitle,
            });
            sub_events.extend(trim_mkv_subtitles(track_number, sub, cuts, self.duration));
        }
        sub_events.sort_by_key(|e| (e.pts_ms, e.track_number));
        let mut sub_cursor = 0usize;

        let mut writer = mkv::MkvWriter::create(path, "", &tracks)?;
        let mut block = |i: usize, pts: u64, pixels: &[u8]| -> R<()> {
            while let Some(ev) = sub_events.get(sub_cursor) {
                if ev.pts_ms > pts {
                    break;
                }
                writer.write_block_with_duration(
                    ev.track_number,
                    ev.pts_ms,
                    ev.duration_ms,
                    true,
                    &ev.data,
                )?;
                sub_cursor += 1;
            }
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
        while let Some(ev) = sub_events.get(sub_cursor) {
            writer.write_block_with_duration(
                ev.track_number,
                ev.pts_ms,
                ev.duration_ms,
                true,
                &ev.data,
            )?;
            sub_cursor += 1;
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

fn build_subtitle_track_edit(
    track: &mp4::Mp4Track,
    orig_media_start: u64,
    orig_delay_movie: u64,
    movie_clock: u64,
    cuts: &[Cut],
    retained_duration_ms: u64,
) -> R<TrackEdit> {
    if track.timescale == 0 || track.sizes.len() != track.sample_durations.len() {
        return Err("Incomplete subtitle sample timing".into());
    }
    let scale = u64::from(track.timescale);
    let mut cut_ticks = Vec::with_capacity(cuts.len());
    for c in cuts {
        cut_ticks.push((
            scale_round(c.start_ms, scale, 1000)?,
            scale_round(c.end_ms, scale, 1000)?,
        ));
    }
    let orig_delay_track = i128::from(scale_round(orig_delay_movie, scale, movie_clock)?);
    let mut samples = Vec::new();
    let mut first_out_start: Option<u64> = None;
    let mut decode_tick = 0u64;
    for (i, &dur) in track.sample_durations.iter().enumerate() {
        let d_start = decode_tick;
        let d_end = decode_tick
            .checked_add(u64::from(dur))
            .ok_or("Subtitle track duration overflow")?;
        decode_tick = d_end;
        if dur == 0 {
            continue;
        }
        let p_start = orig_delay_track + i128::from(d_start) - i128::from(orig_media_start);
        let p_end = orig_delay_track + i128::from(d_end) - i128::from(orig_media_start);
        if p_end <= 0 {
            continue;
        }
        let vis_start = p_start.max(0) as u64;
        let vis_end = p_end as u64;
        let out_start = map_ticks(vis_start, &cut_ticks);
        let out_end = map_ticks(vis_end, &cut_ticks);
        if out_end <= out_start {
            continue;
        }
        let new_dur =
            u32::try_from(out_end - out_start).map_err(|_| "Subtitle duration overflow")?;
        first_out_start.get_or_insert(out_start);
        samples.push(SampleEntry::Copy {
            index: i,
            duration: Some(new_dur),
        });
    }
    if samples.is_empty() {
        if matches!(track.codec.as_str(), "tx3g" | "mp4s" | "text") {
            let retained_ticks = scale_round(retained_duration_ms, scale, 1000)?
                .clamp(1, u64::from(u32::MAX)) as u32;
            samples.push(SampleEntry::Synthetic {
                data: vec![0x00, 0x00],
                duration: retained_ticks,
            });
        }
        return Ok(TrackEdit {
            samples,
            media_start: 0,
            delay_movie: 0,
        });
    }
    let delay_movie = if cuts.is_empty() && orig_media_start == 0 {
        orig_delay_movie
    } else {
        scale_round(first_out_start.unwrap_or(0), movie_clock, scale)?
    };
    Ok(TrackEdit {
        samples,
        media_start: 0,
        delay_movie,
    })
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
