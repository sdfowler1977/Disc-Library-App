//! One-click entry points. Disc and tape jobs use the existing intake and
//! restoration paths. Live inputs stay on the Studio recorder and stop handle.
use crate::{
    disc::{self, Drive, Io, R},
    queue::{self, Config, Job},
    screen_capture::{
        basic::plan_output_path,
        config::{EngineSettings, GuidedInput, MonitorFocus},
        engine::{self, CaptureHandle, EngineMode},
        settings,
        studio::guidance,
        upscale,
    },
    settings_registry::SettingsRegistry,
    tape_media,
    unified_pipeline::Intermediate,
    vhs_restore,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Workflow {
    Digitize,
    Record,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub workflow: Workflow,
    pub source: Option<PathBuf>,
    pub directory: Option<PathBuf>,
}

impl Request {
    /// Parse a guided workflow request directly from a validated JSON object.
    pub fn from_value(value: &Value) -> R<Self> {
        let map = value
            .as_object()
            .ok_or_else(|| "expected a JSON object".to_owned())?;
        for key in map.keys() {
            if !matches!(key.as_str(), "workflow" | "source" | "directory") {
                return Err(format!(
                    "unknown field `{key}`, expected one of `workflow`, `source`, `directory`"
                ));
            }
        }
        let workflow_str = map
            .get("workflow")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing field `workflow`".to_owned())?;
        let workflow = match workflow_str {
            "digitize" => Workflow::Digitize,
            "record" => Workflow::Record,
            other => {
                return Err(format!(
                    "unknown variant `{other}`, expected `digitize` or `record`"
                ));
            }
        };
        let opt_path = |key: &str| -> R<Option<PathBuf>> {
            match map.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(text)) => Ok(Some(PathBuf::from(text))),
                Some(_) => Err(format!("invalid type for `{key}`, expected a string")),
            }
        };
        Ok(Self {
            workflow,
            source: opt_path("source")?,
            directory: opt_path("directory")?,
        })
    }
}

pub enum Input {
    Disc(PathBuf, Option<Drive>),
    Tape(PathBuf),
    Live(GuidedInput, Option<u64>),
}

pub struct Plan {
    pub input: Input,
    pub directory: PathBuf,
    registry: SettingsRegistry,
}

fn discover(watch: &str) -> R<Input> {
    let mut discs = disc::drives().into_iter().filter(|d| d.kind == "DVD");
    if let Some(disc) = discs.next() {
        if discs.next().is_some() {
            return Err("Choose which DVD to save.".into());
        }
        return Ok(Input::Disc(disc.root.clone(), Some(disc)));
    }
    if !watch.trim().is_empty() && Path::new(watch).is_dir() {
        let mut tapes = fs::read_dir(watch)
            .msg()?
            .filter_map(Result::ok)
            .filter(|entry| entry.file_type().is_ok_and(|t| t.is_file()))
            .map(|entry| entry.path())
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "tape"
                            | "disctape"
                            | "dv"
                            | "avi"
                            | "vob"
                            | "mts"
                            | "m2ts"
                            | "mpg"
                            | "mp4"
                            | "mov"
                    )
                })
            });
        if let Some(path) = tapes.next() {
            if tapes.next().is_some() {
                return Err("Choose a recording from your intake folder.".into());
            }
            return Ok(Input::Tape(path));
        }
    }
    if let Some(id) = guidance::window(true) {
        return Ok(Input::Live(GuidedInput::Tape, Some(id)));
    }
    #[cfg(windows)]
    if let Some(deck) = crate::screen_capture::studio::deck::identify(
        &disc_os_ffi::capture_devices::list_cameras(),
    )? {
        return Ok(Input::Live(deck, None));
    }
    Err("Insert a DVD, connect your tape adapter or choose a recording.".into())
}

impl Request {
    pub fn resolve(self, registry: SettingsRegistry) -> R<Plan> {
        let cfg = Config::load();
        let source = self
            .source
            .map(|path| {
                if path.as_os_str().is_empty() || !path.exists() {
                    return Err("The selected source is unavailable.".to_string());
                }
                std::path::absolute(path).msg()
            })
            .transpose()?;
        let input = match (self.workflow, source) {
            (Workflow::Digitize, None) => discover(&cfg.watch)?,
            (Workflow::Digitize, Some(path)) if path.is_dir() => {
                let root = if path
                    .file_name()
                    .is_some_and(|s| s.eq_ignore_ascii_case("VIDEO_TS"))
                {
                    path.parent().ok_or("Choose a DVD folder.")?.to_owned()
                } else {
                    path
                };
                if !root.join("VIDEO_TS").is_dir() {
                    return Err("Choose a DVD folder containing VIDEO_TS.".into());
                }
                Input::Disc(root, None)
            }
            (Workflow::Digitize, Some(path)) => Input::Tape(path),
            (Workflow::Record, None) => Input::Live(GuidedInput::Screen, None),
            (Workflow::Record, Some(path)) if path.is_file() => {
                Input::Live(GuidedInput::Media(path), None)
            }
            _ => return Err("Choose a playable recording.".into()),
        };
        let directory = self
            .directory
            .or_else(|| {
                registry
                    .get_text("output.directory")
                    .ok()
                    .filter(|d| !d.trim().is_empty())
                    .map(PathBuf::from)
            })
            .unwrap_or_else(|| {
                if cfg.dest.is_empty() {
                    queue::home().join("captures")
                } else {
                    PathBuf::from(cfg.dest)
                }
            });
        if directory.as_os_str().is_empty() {
            return Err("Choose a folder for the finished recording.".into());
        }
        let directory = std::path::absolute(directory).msg()?;
        Ok(Plan {
            input,
            directory,
            registry,
        })
    }
}

impl Plan {
    pub fn live(&self) -> bool {
        matches!(self.input, Input::Live(..))
    }

    pub fn start(&self) -> R<CaptureHandle> {
        let Input::Live(input, window) = &self.input else {
            return Err("Select a live source.".into());
        };
        let mut engine = EngineSettings::load();
        engine.guided = Some(input.clone());
        settings::promote_extra(&mut engine, &Config::load().extra);
        settings::apply_studio(&mut engine, &self.registry)?;
        settings::apply_overrides(&mut engine);
        if let Some(id) = window {
            engine.basic.focus = MonitorFocus::Window(*id);
            engine.basic.capture_region = None;
            engine.basic.region_mode = "manual".into();
        }
        engine.studio.stream_endpoint.clear();
        fs::create_dir_all(&self.directory).msg()?;
        engine::start_capture(EngineMode::Studio, &engine, &self.directory, "Recording")
    }

    pub fn archive(&self) -> R<Value> {
        let auto = |key| self.registry.get_bool(key).map_err(|e| e.to_string());
        let mut cfg = Config::load();
        let target = if auto("capture.auto_upscale")? {
            cfg.height.max(1080)
        } else if self.registry.mode() == crate::settings_registry::Mode::Professional {
            cfg.height
        } else {
            0
        };
        let calculate = auto("capture.auto_calculate")?;
        if calculate {
            cfg.quality = crate::quality::Quality::parse("maximum", "balanced")?;
        }
        fs::create_dir_all(&self.directory).msg()?;
        match &self.input {
            Input::Live(..) => Err("Select a recording or DVD.".into()),
            Input::Disc(root, drive) => {
                cfg.dest = self.directory.to_string_lossy().into_owned();
                cfg.height = target;
                cfg.queen = false;
                cfg.remote = false;
                cfg.eject = false;
                let mut job = Job::new(root.clone(), drive.clone());
                job.trigger = "guided_digitize";
                job.options = disc::scan(root)?;
                // The disc scanner orders feature candidates, including the
                // preferred aspect ratio and main-title selection.
                if job.options.is_empty() {
                    return Err("No playable title on this DVD.".into());
                }
                if job.name.is_empty() {
                    job.name = "Home movie".into();
                }
                let (tx, rx) = std::sync::mpsc::channel();
                job.spawn(tx, cfg, true);
                let done = rx
                    .into_iter()
                    .last()
                    .ok_or("DVD reading was interrupted.")?;
                if done.phase != "Saved" || !done.saved.is_file() {
                    return Err(done.note);
                }
                Ok(json!({"workflow":"digitize", "source_kind":"dvd", "output":done.saved}))
            }
            Input::Tape(path) => {
                let mut media = tape_media::load_media(
                    path.to_str().ok_or("Invalid source path.")?,
                    None,
                    tape_media::MediaFieldOrder::Unknown,
                )?;
                let mut frames: Vec<_> = media
                    .frames
                    .drain(..)
                    .map(|f| vhs_restore::Clip {
                        width: f.width,
                        height: f.height,
                        luma: f.luma,
                        cb: f.cb,
                        cr: f.cr,
                        field_order: vhs_restore::map_media_order(f.field_order),
                    })
                    .collect();
                let mut settings = vhs_restore::Settings::default();
                settings.picture.tbc = true;
                let report = vhs_restore::restore(&mut frames, &settings, None)?;
                let cleaned = vhs_restore::clean_preserved_audio_tracks_for_mp4(
                    &mut media.audio_tracks,
                    &settings.sound,
                    settings.workers,
                )?;
                let (w, h) = (media.width as u32, media.height as u32);
                let (ow, oh) = upscale::plan_dimensions(w, h, Some(target))?.unwrap_or((w, h));
                let refs: Vec<_> = frames
                    .iter()
                    .map(|f| (&f.luma[..], &f.cb[..], &f.cr[..]))
                    .collect();
                let output = plan_output_path(
                    &self.directory,
                    path.file_stem().and_then(|s| s.to_str()),
                    SystemTime::now(),
                    "mp4",
                );
                let work = Intermediate::new(&output)?;
                let part = work.path("mp4");
                let tracks = tape_media::write_scaled_mp4_output(
                    &part,
                    (media.width, media.height),
                    (ow as usize, oh as usize),
                    media.fps,
                    &refs,
                    &media.audio_tracks,
                    Some(cfg.quality.kbps(oh, false)),
                )?;
                let probe = crate::mp4_mux::probe_mp4(&part)?;
                if !probe.has_mdat
                    || !probe.has_moov
                    || !probe
                        .tracks
                        .iter()
                        .any(|t| t.handler == *b"vide" && (t.width, t.height) == (ow, oh))
                    || probe
                        .tracks
                        .iter()
                        .filter(|t| t.handler == *b"soun")
                        .count()
                        != tracks.len()
                {
                    return Err("The saved picture or sound could not be verified.".into());
                }
                queue::publish(&part, &output)?;
                Ok(
                    json!({"workflow":"digitize","source_kind":media.format,"output":output,
                    "frames":report.frames,"width":ow,"height":oh,"audio_tracks":tracks.len(),
                    "sound_cleaned":cleaned.is_some(),"time_base_corrected":report.tbc.is_some()}),
                )
            }
        }
    }
}

/// A disc has a digital time base. Use MPEG field flags and per-picture
/// comb detection. The analog line lock is reserved for tapes.
pub(crate) fn encode_dvd(
    request: &mut crate::media_pipeline::EncodeRequest<'_>,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    use crate::media_pipeline::{deinterlace::Parity, encode_program_stream, DvdSound};
    request.deinterlace = Some(Parity::Auto);
    encode_program_stream(
        request,
        pool,
        Some(DvdSound {
            ac3: save_dvd_tracks,
            pcm: clean_dvd_sound,
        }),
    )
}

fn clean_dvd_sound(pcm: &mut [f32], rate: u32, channels: usize) -> R<()> {
    vhs_restore::clean_sound(
        pcm,
        rate,
        channels,
        &vhs_restore::SoundSettings::default(),
        0,
    )?;
    Ok(())
}

/// Keep the synchronized disc track and add a cleaned listening track.
/// Decode one previous syncframe for overlap so packet boundaries do not
/// reset the AC-3 transform. Only a few seconds of PCM are held at a time.
fn save_dvd_tracks(
    writer: &mut crate::media_pipeline::mp4::Mp4Writer,
    frames: &[Vec<u8>],
) -> R<()> {
    use crate::media_pipeline::{
        aac::{AacEncoder, AacPcmStream},
        ac3,
        mp4::AudioTrackSpec,
    };
    let header = frames
        .first()
        .and_then(|f| ac3::parse_frame_header(f))
        .ok_or("No readable sound on the DVD.")?;
    let rate = header.sample_rate;
    let channels = header.channels;
    let mut encoder = AacPcmStream::new(AacEncoder::new(rate, channels, 320));
    let cleaned = writer.add_audio(AudioTrackSpec::aac(
        "Restored",
        *b"und",
        rate,
        channels,
        encoder.audio_specific_config(),
    ));
    let original = writer.add_audio(AudioTrackSpec::ac3("Original", *b"und", rate, channels));
    writer.set_audio_frame_samples(original, 1536);
    for frame in frames {
        writer.write_audio_sample(original, frame)?;
    }
    let mut remaining = frames.len() as u64 * 1536;
    let mut write = |packet: crate::media_pipeline::aac::EncodedAudioFrame| -> R<()> {
        let duration = remaining.min(u64::from(packet.samples_per_channel));
        remaining -= duration;
        writer.write_audio_sample_with_duration(cleaned, &packet.data, duration as u32)
    };
    for start in (0..frames.len()).step_by(128) {
        let end = (start + 128).min(frames.len());
        let from = start.saturating_sub(1);
        let decoded = ac3::decode_pcm(&frames[from..end].concat())?;
        let count = (end - from) * 1536;
        if decoded.channels != channels as usize
            || decoded.sample_rate != rate
            || decoded.planes.len() != decoded.channels
            || decoded.planes.iter().any(|p| p.len() != count)
        {
            return Err("DVD sound changed during playback.".into());
        }
        let mut pcm = Vec::with_capacity(count * decoded.channels);
        for i in (start - from) * 1536..count {
            for channel in &decoded.planes {
                pcm.push(f32::from(channel[i]) / 32768.0);
            }
        }
        clean_dvd_sound(&mut pcm, rate, decoded.channels)?;
        let samples = pcm
            .into_iter()
            .map(|v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect::<Vec<_>>();
        for packet in encoder.push(&samples) {
            write(packet)?;
        }
    }
    for packet in encoder.finish() {
        write(packet)?;
    }
    if remaining != 0 {
        return Err("The restored soundtrack is incomplete.".into());
    }
    Ok(())
}

pub fn cli(args: &[String]) -> R<String> {
    let workflow = match args.first().map(String::as_str) {
        Some("digitize") => Workflow::Digitize,
        Some("record") => Workflow::Record,
        _ => return Err("Use --guided digitize or --guided record.".into()),
    };
    let mut request = Request {
        workflow,
        source: None,
        directory: None,
    };
    let mut duration = None;
    for pair in args[1..].chunks(2) {
        let value = pair
            .get(1)
            .ok_or_else(|| format!("Missing value for {}", pair[0]))?;
        match pair[0].as_str() {
            "--source" => request.source = Some(value.into()),
            "--directory" => request.directory = Some(value.into()),
            "--duration-ms" => {
                duration = Some(Duration::from_millis(
                    value
                        .parse::<u64>()
                        .ok()
                        .filter(|v| *v > 0)
                        .ok_or("Use a positive duration.")?,
                ))
            }
            other => return Err(format!("Unknown guided option {other}")),
        }
    }
    let plan = request.resolve(crate::engine_cli::runtime_settings()?)?;
    if !plan.live() {
        return plan.archive().map(|v| v.to_string());
    }
    let handle = plan.start()?;
    let (tx, rx) = std::sync::mpsc::channel();
    if duration.is_none() {
        eprintln!("Press Enter to stop.");
        std::thread::spawn(move || {
            let _ = std::io::stdin().read_line(&mut String::new());
            let _ = tx.send(());
        });
    }
    let started = Instant::now();
    while !handle.finished()
        && !duration.is_some_and(|d| started.elapsed() >= d)
        && rx.try_recv().is_err()
    {
        std::thread::sleep(Duration::from_millis(20));
    }
    let saved = handle.stop()?;
    Ok(
        json!({"output":saved.output,"frames":saved.frames,"duration_ms":saved.duration_ms})
            .to_string(),
    )
}
