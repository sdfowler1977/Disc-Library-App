use super::{
    ingest::{self, Clock, Kind, Marker, Sequence, Track},
    *,
};
use crate::{
    audio_mastering::Soundtrack,
    container_recording::{ContainerMediaSink, ExtraAudioTrackConfig},
    media_pipeline::{analysis, audio_sync, color, ffv1, mp4, mpeg2, prores, source},
};
use std::io::Write;

enum Pictures {
    Movie(mp4::Mp4Track),
    Mpeg(Vec<u8>),
    Packed(Vec<Vec<u8>>),
}
enum Picture<'a> {
    Planar(&'a [u8], &'a [u8], &'a [u8]),
    ProRes(&'a prores::DecodedProResFrame),
}
struct Source {
    video: Pictures,
    width: usize,
    height: usize,
    rate: (u32, u32),
    scale: u32,
    // Presentation boundaries, in the original integer clock.
    ends: Vec<u64>,
    audio: Vec<Soundtrack>,
    delays: Vec<i64>,
}

fn read_source(path: &Path, export: bool) -> R<Source> {
    let kind = source::detect(path)?;
    if matches!(
        kind,
        source::SourceKind::Mpeg2Elementary | source::SourceKind::ProgramStream
    ) {
        let info = source::probe(path)?;
        let (video, audio) =
            crate::footage::mpeg_streams(path, kind == source::SourceKind::ProgramStream)?;
        let ends = (1..=mpeg2::picture_starts(&video).len())
            .map(|n| n as u64 * u64::from(info.fps.1))
            .collect();
        return Ok(Source {
            video: Pictures::Mpeg(video),
            width: info.size.0 as usize,
            height: info.size.1 as usize,
            scale: info.fps.0,
            rate: info.fps,
            ends,
            delays: vec![0; audio.len()],
            audio,
        });
    }
    if kind == source::SourceKind::Mp4 {
        let mut tracks = mp4::read_tracks(path)?;
        let pos = tracks
            .iter()
            .position(|t| t.is_video())
            .ok_or("No video track")?;
        let v = tracks.remove(pos);
        if v.timescale == 0
            || v.sizes.is_empty()
            || v.sample_durations.len() != v.sizes.len()
            || v.sample_durations.contains(&0)
        {
            return Err("Missing or inconsistent picture timing".into());
        }
        let mut pts = Vec::with_capacity(v.sizes.len());
        let mut tick = 0i128;
        for (i, d) in v.sample_durations.iter().enumerate() {
            pts.push((
                tick + i128::from(v.composition_offsets.get(i).copied().unwrap_or(0)),
                *d,
            ));
            tick += i128::from(*d);
        }
        pts.sort_by_key(|p| p.0);
        let first = pts[0].0.max(i128::from(v.media_start));
        let mut ends: Vec<u64> = pts
            .windows(2)
            .map(|pair| (pair[1].0 - first).max(0) as u64)
            .collect();
        let &(last, d) = pts.last().unwrap();
        ends.push((last + i128::from(d) - first).max(0) as u64);
        let sound: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
        let delays = sound
            .iter()
            .map(|t| t.start_delay_ms as i64 - v.start_delay_ms as i64)
            .collect();
        let audio = if export {
            sound
                .iter()
                .map(|t| {
                    let mut s = Soundtrack::new(t.sample_rate, t.channels as usize, vec![]);
                    s.name = t.name.clone();
                    s
                })
                .collect()
        } else {
            let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
            let mut tracks = crate::audio_io::decode_movie_audio(&mut file, sound.clone())?;
            for (track, t) in tracks.iter_mut().zip(sound) {
                let skip = (u128::from(t.media_start) * u128::from(track.sample_rate)
                    / u128::from(t.timescale.max(1))) as usize;
                if skip > track.frames() {
                    return Err("Audio edit starts beyond its media".into());
                }
                track.samples.drain(..skip * track.channels);
            }
            tracks
        };
        return Ok(Source {
            width: v.width as usize,
            height: v.height as usize,
            rate: ingest::source_rate(v.timescale, &v.sample_durations)?,
            scale: v.timescale,
            ends,
            video: Pictures::Movie(v),
            audio,
            delays,
        });
    }
    let clip = crate::footage::read(path)?;
    let ends = (1..=clip.frames.len())
        .map(|n| n as u64 * u64::from(clip.fps.1))
        .collect();
    Ok(Source {
        width: clip.width,
        height: clip.height,
        rate: clip.fps,
        scale: clip.fps.0,
        ends,
        video: Pictures::Packed(clip.frames),
        delays: vec![0; clip.audio.len()],
        audio: clip.audio,
    })
}

impl Source {
    fn pictures(&self, path: &Path, mut emit: impl FnMut(usize, Picture<'_>) -> R<()>) -> R<()> {
        match &self.video {
            Pictures::Mpeg(bytes) => {
                let mut decoder = mpeg2::Mpeg2Reader::new();
                let mut index = 0;
                for chunk in bytes.chunks(1024 * 1024).chain(std::iter::once(&[][..])) {
                    if chunk.is_empty() {
                        decoder.finish();
                    } else {
                        decoder.push(chunk);
                    }
                    loop {
                        let pictures = decoder.next_pictures()?;
                        if pictures.is_empty() {
                            break;
                        }
                        for f in pictures {
                            if (f.width, f.height) != (self.width, self.height) {
                                return Err("MPEG picture size changed during conversion".into());
                            }
                            emit(index, Picture::Planar(&f.y, &f.cb, &f.cr))?;
                            index += 1;
                        }
                    }
                }
                Ok(())
            }
            Pictures::Movie(v) => {
                let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
                match v.codec.as_str() {
                    "avc1" | "avc3" => analysis::stream_ordered_avc_frames(&mut file, v, |i, f| {
                        if (f.width, f.height) != (self.width, self.height) {
                            return Err("Picture size differs from video track".into());
                        }
                        emit(i, Picture::Planar(&f.y, &f.u, &f.v))?;
                        Ok(true)
                    }),
                    "hvc1" | "hev1" => {
                        self.rgb(&crate::footage::read_picture_only(path)?.frames, emit)
                    }
                    "apco" | "apcs" | "apcn" | "apch" | "FFV1" => {
                        for i in 0..v.sizes.len() {
                            let sample = mp4::read_sample(&mut file, v, i)?;
                            if v.codec == "FFV1" {
                                let (y, u, w) = ffv1::decode_ffv1_frame(
                                    &v.avcc_record,
                                    &sample,
                                    self.width,
                                    self.height,
                                )?;
                                emit(i, Picture::Planar(&y, &u, &w))?;
                            } else {
                                let picture = prores::decode_prores_frame(&sample)?;
                                if (picture.width, picture.height) != (self.width, self.height) {
                                    return Err("ProRes picture size differs from track".into());
                                }
                                emit(i, Picture::ProRes(&picture))?;
                            }
                        }
                        Ok(())
                    }
                    other => Err(format!("Cannot decode video track {other}")),
                }
            }
            Pictures::Packed(frames) => self.rgb(frames, emit),
        }
    }
    fn rgb(&self, frames: &[Vec<u8>], mut emit: impl FnMut(usize, Picture<'_>) -> R<()>) -> R<()> {
        for (i, rgb) in frames.iter().enumerate() {
            let (y, u, v) = color::rgb24_to_yuv420p(rgb, self.width, self.height)?;
            emit(i, Picture::Planar(&y, &u, &v))?;
        }
        Ok(())
    }
}

fn routes(s: &Source, p: &Profile, offset: i64, export: bool) -> R<Vec<Track>> {
    let mut result = vec![];
    let mut route = |i: usize, name: &str, channels: &[usize], delay: i64| -> R<()> {
        let audio = s
            .audio
            .get(i - 1)
            .ok_or_else(|| format!("Missing source audio track {i}"))?;
        let channels = if channels.is_empty() {
            (1..=audio.channels).collect()
        } else {
            channels.to_vec()
        };
        if channels.is_empty()
            || channels.iter().any(|&c| c == 0 || c > audio.channels)
            || (!export && channels.len() > p.max_channels())
        {
            return Err(format!(
                "Invalid channel map on track {i} ({} channels)",
                audio.channels
            ));
        }
        if !export
            && (audio.frames() == 0
                || audio.sample_rate == 0
                || audio.samples.len() % audio.channels != 0)
        {
            return Err(format!("Empty or incomplete audio on track {i}"));
        }
        let rate = if export
            || matches!(
                audio.sample_rate,
                8000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000
            ) {
            audio.sample_rate
        } else {
            48000
        };
        result.push(Track {
            name: if check_text(name).is_err() {
                format!("Track {i}")
            } else {
                name.into()
            },
            channels: channels.len(),
            source_track: i,
            source_channels: channels,
            sample_rate: rate,
            offset_ms: offset + delay + s.delays[i - 1],
        });
        Ok(())
    };
    if p.stems.is_empty() {
        for (i, t) in s.audio.iter().enumerate() {
            route(i + 1, &t.name, &[], 0)?;
        }
    } else {
        for t in &p.stems {
            route(t.track, &t.name, &t.channels, t.offset_ms)?;
        }
    }
    Ok(result)
}

// Evaluate on the destination sample grid. Positive offsets insert silence,
// negative offsets trim pre-roll. The clock ratio changes duration without
// rounding at packet boundaries. Integer positions copy samples exactly.
fn audio(
    s: &Source,
    seq: &Sequence,
    drift: f64,
    sink: &mut ContainerMediaSink,
    frame: u64,
) -> R<()> {
    for (i, t) in seq.tracks.iter().enumerate() {
        let input = &s.audio[t.source_track - 1];
        let (n, d) = seq.clock.fps;
        let boundary = |frame: u64| {
            usize::try_from(
                (u128::from(frame) * u128::from(d) * u128::from(t.sample_rate) + u128::from(n / 2))
                    / u128::from(n),
            )
            .map_err(|_| "Audio duration overflow")
        };
        let start = boundary(frame)?;
        let end = boundary(frame + 1)?;
        let delay = (t.offset_ms as f64 * f64::from(t.sample_rate) / 1000.).round();
        let slope =
            f64::from(input.sample_rate) / (f64::from(t.sample_rate) * (1. + drift / 1_000_000.));
        let mut block = Vec::with_capacity((end - start).min(4096) * t.channels);
        for j in start..end {
            let pos = (j as f64 - delay) * slope;
            if pos < 0. || pos >= input.frames() as f64 {
                block.resize(block.len() + t.channels, 0.);
            } else {
                let at = pos as usize;
                let next = (at + 1).min(input.frames() - 1);
                let f = (pos - at as f64) as f32;
                for &ch in &t.source_channels {
                    let a = input.samples[at * input.channels + ch - 1];
                    let b = input.samples[next * input.channels + ch - 1];
                    block.push(a + (b - a) * f);
                }
            }
            if block.len() == 4096 * t.channels || j + 1 == end {
                if i == 0 {
                    sink.push_audio(&block)?;
                } else {
                    sink.push_extra_audio(i - 1, &block)?;
                }
                block.clear();
            }
        }
    }
    Ok(())
}

/// Own only files created by this job. An existing movie or either companion
/// is never replaced, even when two jobs race for the same name.
#[derive(Default)]
struct Publication {
    created: Vec<PathBuf>,
}
impl Publication {
    fn write(&mut self, path: &Path, data: &str) -> R<()> {
        let mut file =
            fs::File::create_new(path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        self.created.push(path.to_owned());
        file.write_all(data.as_bytes())
            .and_then(|_| file.sync_all())
            .map_err(|e| e.to_string())
    }
}
impl Drop for Publication {
    fn drop(&mut self) {
        for path in self.created.iter().rev() {
            let _ = fs::remove_file(path);
        }
    }
}

pub(super) fn run(
    src: &Path,
    out: &Path,
    p: &Profile,
    req: &Request,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<Value> {
    let export = req.action == "export";
    let media = if export { src } else { out };
    let xml = out.with_extension("xml");
    let manifest = out.with_extension("ingest.json");
    if !export
        && !out
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(&p.container))
    {
        return Err(format!("Expected .{} output for {}", p.container, p.codec));
    }
    let sidecars = export || p.sidecars;
    if !export {
        crate::container_recording::validate_safe_new_output_path(out)?;
    }
    if !sidecars && req.markers.iter().any(|m| m.kind != Kind::Chapter) {
        return Err("Cut and scene markers require sidecars".into());
    }
    if sidecars {
        for path in [&xml, &manifest] {
            crate::container_recording::validate_safe_new_output_path(path)?;
        }
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    progress(0.)?;
    let source = read_source(src, export)?;
    let (w, h) = (source.width, source.height);
    if w == 0 || h == 0 || source.ends.is_empty() {
        return Err("No video pictures in source".into());
    }
    let clock = Clock::new(p.cfr.unwrap_or(source.rate), p.drop_frame)?;
    let frames = clock
        .frame(*source.ends.last().unwrap(), source.scale)?
        .max(1);
    if frames > u64::from(u32::MAX)
        || req.start_frame.checked_add(frames).is_none()
        || req.start_frame > u64::from(u32::MAX)
    {
        return Err("Timeline exceeds XML frame range".into());
    }
    let markers = ingest::markers(
        src,
        &crate::file_convert::read_source_chapters(src),
        clock,
        &req.markers,
        frames,
    )?;
    let estimate = req
        .reference
        .as_deref()
        .map(|path| audio_sync::estimate_sync_against_reference(src, path))
        .transpose()?;
    let offset = p.audio_offset_ms + estimate.as_ref().map_or(0, |a| a.offset_ms);
    let drift = f64::from(p.drift_ppm) + estimate.as_ref().map_or(0., |a| a.drift_ppm);
    if drift.abs() > 100000. || !drift.is_finite() {
        return Err("Audio drift out of range".into());
    }
    let tracks = routes(&source, p, offset, export)?;
    let mut seq = Sequence {
        clock,
        frames,
        start: req.start_frame,
        width: w,
        height: h,
        markers,
        tracks,
    };
    let mut publication = Publication::default();
    let mut sink = if export {
        None
    } else {
        let mut opts = p.options(w, h, clock)?;
        opts.chapters = ingest::chapters(&seq.markers, clock);
        for (i, track) in seq.tracks.iter().enumerate() {
            let lang = source.audio[track.source_track - 1].language;
            if i == 0 {
                opts.audio_format = Some((track.sample_rate, track.channels));
                opts.primary_audio_name = track.name.clone();
                opts.primary_audio_language = lang;
            } else {
                opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
                    name: track.name.clone(),
                    language: lang,
                    sample_rate: track.sample_rate,
                    channels: track.channels,
                });
            }
        }
        let sink = ContainerMediaSink::create(out, opts)?;
        publication.created.push(out.to_owned());
        Some(sink)
    };
    let mut previous = Vec::<u8>::new();
    let mut emitted = 0;
    let detect = p.detect_scenes
        && sidecars
        && !matches!(&source.video,Pictures::Movie(t) if t.codec=="AVdh");
    let two_pass = !export && p.rate_control == "vbr_2pass";
    let picture_progress = if two_pass { 0.48 } else { 0.96 };
    if sink.is_some() || detect {
        let mut decoded = 0;
        source.pictures(src, |i, picture| {
            decoded += 1;
            let end = *source.ends.get(i).ok_or("More pictures than timestamps")?;
            let boundary = if i + 1 == source.ends.len() {
                frames
            } else {
                clock.frame(end, source.scale)?.min(frames)
            };
            let converted;
            let picture = match picture {
                Picture::ProRes(f) if !p.codec.starts_with("prores") && !export => {
                    converted = f.to_yuv420p_8bit();
                    Picture::Planar(&converted.0, &converted.1, &converted.2)
                }
                original => original,
            };
            let first_frame = emitted;
            while emitted < boundary {
                if let Some(sink) = &mut sink {
                    match picture {
                        Picture::Planar(y, u, v) => sink.push_yuv420p(y, u, v)?,
                        Picture::ProRes(f) => sink.push_prores_422(&f.y10, &f.cb10, &f.cr10)?,
                    }
                    if !two_pass {
                        audio(&source, &seq, drift, sink, emitted)?;
                    }
                }
                emitted += 1;
            }
            if first_frame < boundary && detect {
                let luma;
                let y = match picture {
                    Picture::Planar(y, _, _) => y,
                    Picture::ProRes(f) => {
                        luma = f.y10.iter().map(|&v| (v >> 2) as u8).collect::<Vec<_>>();
                        &luma
                    }
                };
                let gray = analysis::gray_plane(y, w, h, 32, 18);
                if !previous.is_empty() {
                    let change: usize = previous
                        .iter()
                        .zip(&gray)
                        .map(|(a, b)| a.abs_diff(*b) as usize)
                        .sum();
                    if change > gray.len() * 45 {
                        seq.markers.push(Marker {
                            frame: first_frame,
                            end_frame: None,
                            kind: Kind::Scene,
                            label: format!("Scene at frame {first_frame}"),
                        });
                    }
                }
                previous = gray;
            }
            progress(picture_progress * (i + 1) as f32 / source.ends.len() as f32)
        })?;
        if decoded != source.ends.len() || emitted != frames {
            return Err("Decoder did not complete the timeline".into());
        }
    }
    seq.markers.sort_by_key(|m| m.frame);
    let mut receipt = json!({"media":media,"frames":frames,"rate":clock.fps,"source_frames":source.ends.len(),
        "source_clock":source.scale,"source_ticks":source.ends.last(),"marker_count":seq.markers.len(),"stems":seq.tracks,
        "audio_offset_ms":offset,"drift_ppm":drift,"sync":estimate.map(|e|e.to_json()),
        "scene_detection_applied":detect});
    if let Some(sink) = sink {
        let measured = sink.finish_interleaved(|writer, frame| {
            audio(&source, &seq, drift, writer, frame)?;
            progress(0.48 + 0.48 * (frame + 1) as f32 / frames as f32)
        })?;
        receipt["profile"] = json!(p);
        receipt["passes_executed"] = json!(measured.passes_executed);
        receipt["pass1_frames_analyzed"] = json!(measured.pass1_frames_analyzed);
        receipt["achieved_kbps"] = json!(measured.achieved_bitrate_kbps);
    }
    if sidecars {
        let (doc, json) = seq.render(media, &receipt)?;
        publication.write(&xml, &doc)?;
        publication.write(&manifest, &json)?;
        receipt["xml"] = json!(xml);
        receipt["manifest"] = json!(manifest);
    }
    progress(1.)?;
    publication.created.clear();
    Ok(receipt)
}
