//! Movie adapter shared by the operations panel, CLI and served tools.
use super::video_stabilizer_media::DiscLibraryStabilizerHost;
use crate::legacy_footage::avi_sound::AudioLayout;
use disc_library::{
    audio_codecs::alac::AlacStreamDecoder,
    lip_sync::{self, Analysis, Audio, Lag, MouthTracker, Region},
    media_pipeline::{
        aac_lc, ac3,
        mp4::{self, sample_edits, BudgetedMp4Tracks, Mp4Track},
    },
    memory_budget::{self, AccountedVec, BudgetLease},
    settings_registry::LIP_SYNC_DEFAULTS,
    video_stabilizer::StreamingHost,
};
use serde_json::{json, Map, Value};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

type R<T> = Result<T, String>;

pub(super) fn arguments(args: &[String]) -> R<String> {
    let defaults: Value = serde_json::from_str(LIP_SYNC_DEFAULTS).map_err(|e| e.to_string())?;
    let mut values = Map::new();
    for pair in args.chunks(2) {
        let flag = &pair[0];
        let key = flag
            .strip_prefix("--")
            .ok_or("Expected an option name")?
            .replace('-', "_");
        let arg = pair
            .get(1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        let value = if matches!(key.as_str(), "source" | "output") || defaults[&key].is_string() {
            Value::String(arg.clone())
        } else {
            serde_json::from_str(arg).map_err(|_| format!("Invalid value for {flag}"))?
        };
        if values.insert(key, value).is_some() {
            return Err(format!("Duplicate option {flag}"));
        }
    }
    Ok(Value::Object(values).to_string())
}

pub(super) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    if values.contains_key("overwrite") {
        return Err("Choose overwrite for an individual destination".into());
    }
    crate::operation_contract::check("lip_sync_correction", &Value::Object(values.clone()), true)?;
    let mut defaults: Map<String, Value> =
        serde_json::from_str(LIP_SYNC_DEFAULTS).map_err(|e| e.to_string())?;
    defaults.extend(values.clone());
    Options::parse(&Value::Object(defaults)).map(|_| ())
}

struct Options {
    analysis: Analysis,
    region: Option<Region>,
    analysis_width: usize,
    track: usize,
    manual: Option<Lag>,
    target: f64,
    grain: f64,
    search: f64,
}

impl Options {
    fn parse(x: &Value) -> R<Self> {
        let number = |key: &str| {
            x[key]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("Invalid {key}"))
        };
        let count = |key: &str| {
            x[key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("Invalid {key}"))
        };
        let analysis = Analysis {
            sensitivity: number("sensitivity")?,
            max_offset_ms: number("max_offset_ms")?,
            step_ms: number("step_ms")?,
            window_ms: number("window_ms")?,
            min_confidence: number("min_confidence")?,
            speech_low_hz: number("speech_low_hz")?,
            speech_high_hz: number("speech_high_hz")?,
            workers: count("workers")?,
        };
        analysis.validate()?;
        let region = Region {
            x: number("mouth_x")?,
            y: number("mouth_y")?,
            width: number("mouth_width")?,
            height: number("mouth_height")?,
        };
        region.validate()?;
        let lag = Lag {
            offset_ms: number("offset_ms")?,
            drift_ppm: number("drift_ppm")?,
        };
        if lag.drift_ppm <= -1e6 {
            return Err("drift_ppm must preserve a forward audio clock".into());
        }
        let grain = number("grain_ms")?;
        let search = number("search_ms")?;
        if grain <= 0. || search < 0. {
            return Err("Use positive grain_ms and non-negative search_ms".into());
        }
        Ok(Self {
            analysis,
            region: (x["mouth_mode"] == "region").then_some(region),
            analysis_width: count("analysis_width")?,
            track: count("audio_track")?,
            manual: (x["offset_mode"] == "manual").then_some(lag),
            target: number("target_ms")?,
            grain,
            search,
        })
    }
}

fn io(e: std::io::Error) -> String {
    format!("Lip-sync movie: {e}")
}

enum Container {
    Iso {
        tracks: BudgetedMp4Tracks,
        selected: usize,
    },
    Avi(AudioLayout),
}

struct Movie {
    container: Container,
    rate: u32,
    channels: usize,
    audio_start: f64,
    video_origin: f64,
    video_start: f64,
    video_end: Option<f64>,
    samples: Vec<f64>,
    _memory: BudgetLease,
}

fn samples_for(frames: usize, channels: usize) -> R<(usize, BudgetLease)> {
    let count = frames
        .checked_mul(channels)
        .ok_or("Audio sample count overflow")?;
    let bytes = (count as u64)
        .checked_mul(16)
        .ok_or("Audio storage overflow")?;
    Ok((count, BudgetLease::reserve("lip_sync:audio", bytes, false)?))
}

fn audio_packets(
    file: &mut File,
    track: &Mp4Track,
    pcm: &mut Vec<f64>,
    expected: usize,
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    let channels = track.channels as usize;
    let rate = track.sample_rate;
    let mut aac = None;
    let mut alac = None;
    let mut ac3 = None;
    if track.pcm.is_none() {
        match track.codec.as_str() {
            "mp4a" => {
                if aac_lc::validate_aac_lc_config(track.aac_config())? != (rate, track.channels) {
                    return Err("AAC configuration disagrees with movie clock or layout".into());
                }
                aac = Some(aac_lc::AacLcStreamDecoder::new(channels, rate)?);
            }
            "alac" => {
                let decoder = AlacStreamDecoder::new(&track.alac_cookie)?;
                if decoder.channels() != channels || decoder.sample_rate() != rate {
                    return Err("Inconsistent lossless audio format".into());
                }
                alac = Some(decoder);
            }
            "ac-3" => ac3 = Some(ac3::Ac3StreamDecoder::new()),
            other => return Err(format!("Unsupported movie audio codec {other}")),
        }
    }
    let mut packet = Vec::new();
    let mut decoded = Vec::new();
    let max = track.sizes.iter().copied().max().unwrap_or_default();
    let _packet = BudgetLease::reserve("lip_sync:packet", u64::from(max), false)?;
    packet
        .try_reserve_exact(max as usize)
        .map_err(|_| "Audio packet allocation failed")?;
    for i in 0..track.sizes.len() {
        if i % 128 == 0 {
            check()?;
        }
        mp4::read_sample_into(file, track, i, &mut packet)?;
        decoded.clear();
        if let Some(format) = track.pcm {
            if packet.len() / usize::from(format.depth.bits() / 8) > expected - pcm.len() {
                return Err("PCM data exceeds its declared duration".into());
            }
            format.decode_f64(&packet, channels, pcm)?;
        } else if let Some(decoder) = &mut aac {
            decoder.decode_frame(&packet, &mut decoded)?;
        } else if let Some(decoder) = &mut alac {
            decoder.decode_packet(&packet, &mut decoded)?;
        } else if let Some(decoder) = &mut ac3 {
            decoder.decode_chunk(&packet, &mut decoded)?;
        }
        // A partial final access unit can include padding. A clock that
        // discards whole packets would silently lose part of the dialogue.
        let remaining = expected - pcm.len();
        if !decoded.is_empty()
            && (remaining == 0 || (decoded.len() > remaining && i + 1 != track.sizes.len()))
        {
            return Err("Audio packet timing exceeds its declared duration".into());
        }
        pcm.extend(decoded.iter().take(remaining).map(|&v| v as f64));
    }
    if let Some(mut decoder) = ac3 {
        decoder.finish()?;
        if decoder.channels() != Some(channels) || decoder.sample_rate() != Some(rate) {
            return Err("Inconsistent AC-3 layout".into());
        }
    }
    Ok(())
}

impl Movie {
    fn open(source: &Path, index: usize, check: &dyn Fn() -> R<()>) -> R<Self> {
        let mut file =
            File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
        let mut header = [0; 12];
        file.read_exact(&mut header).map_err(io)?;
        if &header[..4] == b"RIFF" && &header[8..] == b"AVI " {
            let layout = AudioLayout::open(&mut file, index)?;
            let (_, memory) = samples_for(layout.frames(), layout.channels)?;
            let samples = layout.decode(&mut file, check)?;
            return Ok(Self {
                video_origin: layout.video_start,
                video_start: layout.video_start,
                video_end: None,
                audio_start: layout.audio_start,
                rate: layout.rate,
                channels: layout.channels,
                container: Container::Avi(layout),
                samples,
                _memory: memory,
            });
        }
        let yolo = memory_budget::effective_config().mode.is_yolo();
        let moov = mp4::top_level_box_budgeted(source, b"moov", yolo)?;
        let tracks = mp4::tracks_from_header_budgeted(&moov, yolo)?;
        let file_size = file.metadata().map_err(io)?.len();
        for track in tracks.iter() {
            if track.sizes.len() != track.offsets.len()
                || track
                    .offsets
                    .iter()
                    .zip(&track.sizes)
                    .any(|(&offset, &size)| {
                        offset > file_size || u64::from(size) > file_size - offset
                    })
            {
                return Err("Movie sample extends outside the source file".into());
            }
        }
        let (vi, video) = tracks
            .iter()
            .enumerate()
            .find(|(_, t)| t.is_video())
            .ok_or("Missing movie video track")?;
        let (selected, sound) = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_audio())
            .nth(index)
            .ok_or_else(|| format!("Movie audio track {index} does not exist"))?;
        let (video_start, video_end) = sample_edits::presentation_span(&moov, vi, video)?;
        let (delay, audio_end) = sample_edits::presentation_span(&moov, selected, sound)?;
        let mut dts = 0i128;
        let mut first = i128::MAX;
        for (i, &duration) in video.sample_durations.iter().enumerate() {
            first = first.min(dts + video.composition_offsets.get(i).copied().unwrap_or(0) as i128);
            dts += duration as i128;
        }
        if first == i128::MAX {
            return Err("Empty movie video track".into());
        }
        let video_origin = video_start
            + 1000. * (first - video.media_start as i128) as f64 / video.timescale as f64;
        let rate = sound.sample_rate;
        let channels = sound.channels as usize;
        if rate == 0 || channels == 0 {
            return Err("Invalid sound sample rate or channels".into());
        }
        let sample_at = |ticks: u64| -> R<usize> {
            usize::try_from(
                (ticks as u128 * rate as u128 + sound.timescale as u128 / 2)
                    / sound.timescale as u128,
            )
            .map_err(|_| "Sound duration overflow".into())
        };
        let raw_frames = sample_at(sound.duration_ticks)?;
        let lead = (delay * rate as f64 / 1000.).round() as usize;
        let skip = sample_at(sound.media_start)?;
        let (count, memory) = samples_for(
            raw_frames.checked_add(lead).ok_or("Audio delay overflow")?,
            channels,
        )?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| "Soundtrack allocation failed")?;
        audio_packets(&mut file, sound, &mut samples, raw_frames * channels, check)?;
        if samples.len() < raw_frames * channels || skip >= raw_frames {
            return Err("Movie audio does not cover its declared duration".into());
        }
        // Flatten only the selected track's playback edit into PCM. This
        // makes a correction into a leading empty edit possible.
        let mut frames = raw_frames - skip + lead;
        if let Some(end) = audio_end {
            frames = frames.min((end * rate as f64 / 1000.).round() as usize);
        }
        samples.resize(count, 0.);
        samples.copy_within(skip * channels..raw_frames * channels, lead * channels);
        samples[..lead * channels].fill(0.);
        samples.truncate(frames * channels);
        Ok(Self {
            container: Container::Iso { tracks, selected },
            rate,
            channels,
            audio_start: 0.,
            video_origin,
            video_start,
            video_end,
            samples,
            _memory: memory,
        })
    }

    fn audio(&self) -> Audio<'_> {
        Audio {
            samples: &self.samples,
            channels: self.channels,
            rate: self.rate,
            start_ms: self.audio_start,
        }
    }

    fn write(
        &self,
        source: &Path,
        file: File,
        stage: &Path,
        pcm: &[f64],
        check: &dyn Fn() -> R<()>,
    ) -> R<String> {
        match &self.container {
            Container::Iso { tracks, selected } => {
                sample_edits::replace_soundtrack(source, file, tracks, *selected, pcm, check)?;
                check()?;
                let delivered = mp4::read_tracks_budgeted(stage, false)?;
                if delivered.len() != tracks.len() {
                    return Err("Movie track count changed".into());
                }
                for (index, (a, b)) in tracks.iter().zip(delivered.iter()).enumerate() {
                    if a.handler != b.handler
                        || a.language != b.language
                        || a.enabled != b.enabled
                        || a.channels != b.channels
                        || a.sample_rate != b.sample_rate
                        || a.width != b.width
                        || a.height != b.height
                        || (index != *selected
                            && (a.timescale != b.timescale
                                || a.sample_durations != b.sample_durations
                                || a.composition_offsets != b.composition_offsets
                                || a.codec != b.codec
                                || a.media_start != b.media_start
                                || a.edit_delay_ticks != b.edit_delay_ticks
                                || a.sync_samples != b.sync_samples))
                    {
                        return Err(format!("Playback metadata changed on movie track {index}"));
                    }
                }
                let result = &delivered[*selected];
                if result.duration_ticks != (pcm.len() / self.channels) as u64
                    || result.timescale != self.rate
                {
                    return Err("Replacement soundtrack duration changed".into());
                }
                Ok(result.codec.clone())
            }
            Container::Avi(layout) => {
                layout.write(&mut File::open(source).map_err(io)?, file, pcm, check)?;
                if fs::metadata(source).map_err(io)?.len() != fs::metadata(stage).map_err(io)?.len()
                {
                    return Err("AVI output size changed".into());
                }
                Ok("pcm".into())
            }
        }
    }
}

struct Staged(PathBuf);

impl Staged {
    fn publish(self, output: &Path, overwrite: bool, cancel: &AtomicBool) -> R<()> {
        if cancel.load(Ordering::Acquire) {
            return Err("Lip-sync correction cancelled".into());
        }
        if overwrite {
            fs::rename(&self.0, output).map_err(io)
        } else {
            fs::hard_link(&self.0, output).map_err(io)
        }
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn destination(x: &Value, source: &Path, avi: bool) -> R<PathBuf> {
    let path = PathBuf::from(
        x["output"]
            .as_str()
            .filter(|v| !v.trim().is_empty())
            .ok_or("Correction needs an output movie")?,
    );
    let ext = path
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if if avi {
        ext != "avi"
    } else {
        !matches!(ext.as_str(), "mp4" | "mov" | "m4v")
    } {
        return Err("Choose a matching AVI or MP4/MOV output container".into());
    }
    if let Ok(m) = fs::symlink_metadata(&path) {
        if !m.is_file() || source.canonicalize().map_err(io)? == path.canonicalize().map_err(io)? {
            return Err("Choose a regular destination distinct from the source".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let src = fs::metadata(source).map_err(io)?;
            if m.ino() == src.ino() && m.dev() == src.dev() {
                return Err("Output aliases the source movie".into());
            }
        }
        if x["overwrite"] != true {
            return Err("Output exists. Choose another destination or enable overwrite".into());
        }
    }
    Ok(path)
}

pub(super) fn operation(x: &Value, cancel: &AtomicBool) -> R<Value> {
    let check = || {
        if cancel.load(Ordering::Acquire) {
            Err("Lip-sync correction cancelled".to_string())
        } else {
            Ok(())
        }
    };
    check()?;
    let opts = Options::parse(x)?;
    let source = Path::new(
        x["source"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or("Provide a source movie")?,
    );
    let movie = Movie::open(source, opts.track, &check)?;
    let analyze = x["mode"] == "analyze";
    let output = if analyze {
        None
    } else {
        Some(destination(
            x,
            source,
            matches!(movie.container, Container::Avi(_)),
        )?)
    };
    let host = DiscLibraryStabilizerHost;
    let info = host.probe(source)?;
    let mut reader = host.open_reader(source)?;
    let bytes = (info.width as u64)
        .checked_mul(info.height as u64)
        .and_then(|v| v.checked_mul(24))
        .ok_or("Picture storage overflow")?;
    let _frames = BudgetLease::reserve("lip_sync:picture", bytes, false)?;
    let mut tracker = MouthTracker::new(info.width, info.height, opts.analysis_width, opts.region)?;
    let mut pictures = AccountedVec::new("lip_sync:presentation", false);
    let mut ticks = 0u128;
    let mut frames = 0;
    let time = |ticks: u128| movie.video_origin + 1000. * ticks as f64 / info.timescale as f64;
    loop {
        check()?;
        let Some(rgb) = reader.next_frame()? else {
            break;
        };
        let start = time(ticks).max(movie.video_start);
        ticks += info
            .sample_durations
            .get(frames)
            .copied()
            .unwrap_or(info.default_duration) as u128;
        let end = time(ticks).min(movie.video_end.unwrap_or(f64::INFINITY));
        if end > start {
            pictures.push(tracker.measure(&rgb, start, end)?)?;
        }
        frames += 1;
    }
    if frames == 0
        || pictures.is_empty()
        || reader.picture_count_hint().is_some_and(|n| n != frames)
    {
        return Err("Video has no complete presentation timeline".into());
    }
    drop(reader);
    let region = tracker.region();
    drop(tracker);
    drop(_frames);
    let audio = movie.audio();
    if audio.samples.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite sample in soundtrack".into());
    }
    let measurement = lip_sync::measure(pictures.as_slice(), audio, opts.analysis, cancel)?;
    let (measured, note) = match measurement {
        lip_sync::Measurement::Match(e) => (Some(e), None),
        lip_sync::Measurement::Inconclusive(reason) if opts.manual.is_some() && !analyze => {
            (None, Some(reason))
        }
        lip_sync::Measurement::Inconclusive(reason) => return Err(reason),
    };
    check()?;
    let detected = measured.as_ref();
    let observations: Vec<_> = detected
        .into_iter()
        .flat_map(|e| e.observations.iter())
        .map(|p| json!({"time_ms":p.time_ms,"lag_ms":p.lag_ms,"confidence":p.confidence}))
        .collect();
    let mut report = json!({
        "source":source,"mode":x["mode"],"offset_mode":x["offset_mode"],"target_ms":opts.target,
        "offset_ms":detected.map(|e|e.lag.offset_ms),"constant_ms":detected.map(|e|e.constant_ms),
        "drift_ppm":detected.map(|e|e.lag.drift_ppm),"confidence":detected.map(|e|e.confidence),
        "observations":observations,"analysis_note":note,"audio_track":opts.track,
        "sample_rate":audio.rate,"channels":audio.channels,"audio_frames":audio.samples.len()/audio.channels,
        "frames":frames,"analyzed_frames":pictures.len(),"width":info.width,"height":info.height,
        "duration_ms":time(ticks)-movie.video_origin,"workers":detected.map(|e|e.workers),"requested_workers":opts.analysis.workers,
        "mouth":{"x":region.x,"y":region.y,"width":region.width,"height":region.height}
    });
    if let Some(output) = output {
        let mut lag = match opts.manual {
            Some(lag) => lag,
            None => {
                let estimate = detected.ok_or("Missing timing estimate")?;
                if x["mode"] == "constant" {
                    Lag {
                        offset_ms: estimate.constant_ms,
                        drift_ppm: 0.,
                    }
                } else {
                    estimate.lag
                }
            }
        };
        if x["mode"] == "constant" {
            lag.drift_ppm = 0.;
        }
        let lag = lag.correction(opts.target);
        let corrected = lip_sync::correct(audio, lag, opts.grain, opts.search, cancel)?;
        check()?;
        let (path, file) = mp4::open_unique_scratch_file(&output, "movie")?;
        let stage = Staged(path);
        let codec = movie.write(source, file, &stage.0, &corrected, &check)?;
        report["output"] = json!(output);
        report["audio_codec"] = json!(codec);
        report["applied_offset_ms"] = json!(lag.offset_ms);
        report["applied_drift_ppm"] = json!(lag.drift_ppm);
        // No fallible post-publication work. A failed, conflicting or
        // cancelled render drops only the exclusively created sibling.
        stage.publish(&output, x["overwrite"] == true, cancel)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        audio_mastering::Soundtrack,
        legacy_footage::{write_avi, AviVideoCodec},
    };

    #[test]
    fn lip_sync_avi_keeps_unselected_track_and_pcm_precision() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("speech-avi");
        let source = data.path.join("speech.avi");
        let output = data.path.join("timed.avi");
        let pcm: Vec<_> = (0..16000)
            .map(|i| ((i % 207) - 103) as f32 / 8_388_608.)
            .collect();
        let voice = Soundtrack::new(16000, 1, pcm.clone());
        let ambient = Soundtrack::new(16000, 1, vec![-0.25; 16000]);
        write_avi(
            &source,
            32,
            24,
            (25, 1),
            AviVideoCodec::Rgb24,
            &vec![vec![172; 32 * 24 * 3]; 25],
            &[(&ambient, 16), (&voice, 24)],
        )
        .unwrap();
        let mut fields: Value = serde_json::from_str(LIP_SYNC_DEFAULTS).unwrap();
        fields["source"] = json!(source);
        fields["output"] = json!(output);
        fields["audio_track"] = json!(1);
        fields["offset_mode"] = json!("manual");
        fields["offset_ms"] = json!(25);
        let report = operation(&fields, &AtomicBool::new(false)).unwrap();
        assert_eq!(report["frames"], 25);
        let read = |path: &Path, index| {
            let mut f = File::open(path).unwrap();
            AudioLayout::open(&mut f, index)
                .unwrap()
                .decode(&mut f, &|| Ok(()))
                .unwrap()
        };
        assert_eq!(read(&source, 0), read(&output, 0));
        let corrected = read(&output, 1);
        assert!(corrected[..15600]
            .iter()
            .zip(&pcm[400..])
            .all(|(&a, &b)| a == b as f64));
        assert!(corrected[15600..].iter().all(|&x| x == 0.));
        assert_eq!(
            fs::metadata(&source).unwrap().len(),
            fs::metadata(&output).unwrap().len()
        );
    }
    #[test]
    fn lip_sync_staged_file_is_discarded_on_cancel_or_publication_conflict() {
        use std::io::Write;
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("speech-publication");
        let output = data.path.join("playback.mov");
        for cancel in [true, false] {
            let (path, mut file) = mp4::open_unique_scratch_file(&output, "movie").unwrap();
            let staged = Staged(path.clone());
            file.write_all(b"replacement").unwrap();
            drop(file);
            fs::write(&output, b"existing").unwrap();
            let flag = AtomicBool::new(cancel);
            let error = staged.publish(&output, cancel, &flag).unwrap_err();
            assert_eq!(error.contains("cancelled"), cancel);
            assert!(!path.exists());
            assert_eq!(fs::read(&output).unwrap(), b"existing");
        }
    }
}
