//! Named Studio compositions and what each one delivers its picture to.
//!
//! A composition is a named, separately addressable picture. Every composition
//! carries its own streaming destination, its own recording destination, its
//! own preview sink and its own resource budget, so one show can be delivered
//! to several places at once from the same sources. Starting, stopping or
//! restarting one composition touches that composition alone: the others keep
//! delivering and the shared preview and the shared program output stay
//! available throughout.

use crate::studio_compositor::{Compositor, Rgb, Scene, Source, SourceContent, SourceKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

type R<T> = Result<T, String>;

/// The name the operation is filed under.
pub const NAME: &str = "composition_outputs";

/// The name of the persisted document.
pub const FORMAT: &str = "composition-outputs";

/// The id a composition may never take: it belongs to the shared program.
pub const PROGRAM: &str = "program";

/// The actions the operation answers to.
pub const ACTIONS: &[&str] = &[
    "status",
    "list",
    "add",
    "remove",
    "rename",
    "enable",
    "disable",
    "bind",
    "unbind",
    "budget",
    "start",
    "stop",
    "restart",
    "check",
];

/// The actions that change nothing and write nothing.
pub const READ_ONLY_ACTIONS: &[&str] = &["status", "list", "check"];

/// The kinds of destination a composition can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestinationKind {
    /// A streaming ingest.
    Streaming,
    /// A recorded file.
    Recording,
    /// A preview sink.
    Preview,
}

impl DestinationKind {
    /// Every kind, in the order the report lists them.
    pub const ALL: [DestinationKind; 3] = [
        DestinationKind::Streaming,
        DestinationKind::Recording,
        DestinationKind::Preview,
    ];

    /// The name the operation and the store use.
    pub fn name(self) -> &'static str {
        match self {
            DestinationKind::Streaming => "streaming",
            DestinationKind::Recording => "recording",
            DestinationKind::Preview => "preview",
        }
    }

    /// The kind a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<DestinationKind> {
        Some(match name {
            "streaming" => DestinationKind::Streaming,
            "recording" => DestinationKind::Recording,
            "preview" => DestinationKind::Preview,
            _ => return None,
        })
    }
}

/// The preview sinks a composition can be shown in. The shared program is one
/// of them: a composition may put its picture on the program without owning it.
pub const PREVIEW_SINKS: &[&str] = &["viewport", "multiview", "virtual_camera", "monitor", PROGRAM];

/// The recordings a composition can be written to.
pub const RECORDING_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "ts", "mxf"];

/// The ingest schemes a streaming destination may use.
pub const STREAMING_SCHEMES: &[&str] = &["rtmp", "rtmps", "srt", "rist", "rist+udp"];

/// The rates an audio path can run at. Zero carries no audio at all.
pub const SAMPLE_RATES: &[u32] = &[0, 22_050, 32_000, 44_100, 48_000, 88_200, 96_000];

/// One destination of one composition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Destination {
    /// What kind of place the picture goes to.
    pub kind: DestinationKind,
    /// Where the picture goes: an ingest, a file or a sink.
    pub target: String,
}

/// What one composition spends on its own picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceBudget {
    /// The encoding workers the composition may hold. Zero asks for the whole
    /// host, so the composition is spread over every core the process may use
    /// and an explicit count is honoured as it stands.
    pub workers: usize,
    /// The width of the canvas the composition renders, in pixels.
    pub width: u32,
    /// The height of the canvas the composition renders, in pixels.
    pub height: u32,
    /// The rate the composition renders at, in frames per second.
    pub frame_rate: u32,
    /// The picture bitrate the composition is allowed, in kilobits per second.
    pub video_bitrate_kbps: u64,
    /// The sound bitrate the composition is allowed, in kilobits per second.
    pub audio_bitrate_kbps: u64,
    /// The rate of the sound the composition carries, in hertz. Zero is silent.
    pub sample_rate: u32,
    /// How many frames the composition may hold between the show and its
    /// destinations.
    pub buffer_frames: u32,
}

impl Default for ResourceBudget {
    fn default() -> ResourceBudget {
        ResourceBudget {
            workers: 0,
            width: 1_920,
            height: 1_080,
            frame_rate: 30,
            video_bitrate_kbps: 6_000,
            audio_bitrate_kbps: 160,
            sample_rate: 48_000,
            buffer_frames: 4,
        }
    }
}

impl ResourceBudget {
    /// The budget of a composition of the given canvas.
    pub fn for_canvas(width: u32, height: u32) -> ResourceBudget {
        ResourceBudget {
            width,
            height,
            ..ResourceBudget::default()
        }
    }

    /// The encoding workers the composition actually holds. A budget that asks
    /// for the whole host resolves to every core this process may use, and a
    /// budget that names a count is honoured as it stands.
    pub fn worker_count(&self) -> usize {
        match self.workers {
            0 => std::thread::available_parallelism().map_or(1, |cores| cores.get()),
            held => held,
        }
    }

    /// The pixels the composition renders in one frame.
    pub fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// The bytes the composition may hold between the show and its
    /// destinations, at its own canvas, at four bytes a pixel.
    pub fn buffer_bytes(&self) -> u64 {
        self.pixels() * 4 * u64::from(self.buffer_frames)
    }

    /// The bits per second the composition is allowed to spend, sound included.
    pub fn bitrate_bps(&self) -> u64 {
        (self.video_bitrate_kbps + self.audio_bitrate_kbps) * 1_000
    }

    /// True when every figure of the budget sits inside the ranges the
    /// operation accepts.
    pub fn valid(&self) -> bool {
        (0..=64).contains(&self.workers)
            && (16..=7_680).contains(&self.width)
            && (16..=7_680).contains(&self.height)
            && self.width % 2 == 0
            && self.height % 2 == 0
            && (1..=240).contains(&self.frame_rate)
            && self.video_bitrate_kbps <= 200_000
            && self.audio_bitrate_kbps <= 1_536
            && SAMPLE_RATES.contains(&self.sample_rate)
            && (1..=900).contains(&self.buffer_frames)
    }
}

/// One named composition and where it delivers its picture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompositionOutput {
    /// The name the store keeps the composition under.
    pub id: String,
    /// The name shown for the composition.
    pub name: String,
    /// The scene of the show the composition renders. Without one the
    /// composition renders the shared program.
    pub scene: Option<String>,
    /// Whether the composition is delivered at all.
    pub enabled: bool,
    /// Where the live picture of the composition goes.
    pub streaming: Option<Destination>,
    /// Where the recorded picture of the composition goes.
    pub recording: Option<Destination>,
    /// Where the composition is shown while it is prepared.
    pub preview: Option<Destination>,
    /// What the composition spends on its own picture.
    pub budget: ResourceBudget,
}

/// Whether a composition is delivering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompositionState {
    /// The composition is not delivering.
    #[default]
    Stopped,
    /// The composition is delivering.
    Running,
}

impl CompositionState {
    /// The name the report uses.
    pub fn name(self) -> &'static str {
        match self {
            CompositionState::Stopped => "stopped",
            CompositionState::Running => "running",
        }
    }
}

/// One composition as the report renders it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OutputStatus {
    /// The name the store keeps the composition under.
    pub id: String,
    /// The name shown for the composition.
    pub name: String,
    /// The scene of the show the composition renders.
    pub scene: Option<String>,
    /// Whether the composition is delivered at all.
    pub enabled: bool,
    /// Whether the composition is delivering.
    pub state: CompositionState,
    /// How many times the composition has been started.
    pub runs: u64,
    /// Where the live picture of the composition goes.
    pub streaming: Option<Destination>,
    /// Where the recorded picture of the composition goes.
    pub recording: Option<Destination>,
    /// Where the composition is shown while it is prepared.
    pub preview: Option<Destination>,
    /// What the composition spends on its own picture.
    pub budget: ResourceBudget,
    /// The encoding workers the composition holds once its own budget is
    /// resolved, so a budget that asks for the whole host is reported as the
    /// core count it resolves to rather than as a bare zero.
    pub workers: usize,
    /// What is wrong with this composition.
    pub warnings: Vec<String>,
}

/// The shared outputs, which no composition owns.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SharedStatus {
    /// The shared preview and the shared program are available whatever any
    /// one composition does, because no composition owns them.
    pub available: bool,
    /// The sink the shared preview is shown in.
    pub preview: Option<String>,
    /// The scene the shared program shows.
    pub program: Option<String>,
}

/// One composition together with its state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Composition {
    /// What the composition is and where it delivers.
    output: CompositionOutput,
    /// Whether it is delivering.
    state: CompositionState,
    /// How many times it has been started.
    runs: u64,
}

/// What one composition changed, and what was left alone beside it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Receipt {
    /// The composition that was started or stopped.
    pub id: String,
    /// What it is doing now.
    pub state: CompositionState,
    /// How many times it has been started.
    pub runs: u64,
    /// Every other composition, and what it kept doing.
    pub untouched: Vec<String>,
    /// The shared outputs, which stayed available.
    pub shared: SharedStatus,
}

/// The named compositions of a show, and the shared outputs beside them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompositionOutputs {
    /// The name of this document.
    format: String,
    /// The sink the shared preview is shown in. No composition takes it.
    shared_preview: Option<String>,
    /// The scene the shared program shows. No composition takes it.
    shared_program: Option<String>,
    /// The named compositions, in id order.
    compositions: BTreeMap<String, Composition>,
}

impl Default for CompositionOutputs {
    fn default() -> CompositionOutputs {
        CompositionOutputs {
            format: FORMAT.to_owned(),
            shared_preview: Some("viewport".to_owned()),
            shared_program: None,
            compositions: BTreeMap::new(),
        }
    }
}

impl CompositionOutputs {
    /// A document with no compositions. The shared preview and the shared
    /// program start out as the Studio leaves them.
    pub fn new() -> CompositionOutputs {
        CompositionOutputs::default()
    }

    /// The file the compositions of a running Studio are kept in.
    pub fn state_path() -> PathBuf {
        crate::overrides::data_home().join(format!("{FORMAT}.json"))
    }

    /// The document at the given path. A missing document is an empty show.
    pub fn open(file: &Path) -> R<Self> {
        match fs::symlink_metadata(file) {
            Ok(meta) if !meta.is_file() => Err("Expected a regular composition document".into()),
            Ok(_) => {
                let data = fs::read(file).map_err(|e| e.to_string())?;
                let outputs: Self = serde_json::from_slice(&data)
                    .map_err(|e| format!("Cannot read composition outputs: {e}"))?;
                if outputs.format != FORMAT {
                    return Err("Unknown or invalid composition document".into());
                }
                for composition in outputs.compositions.values() {
                    validate_output(&composition.output)?;
                }
                Ok(outputs)
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Writes the document to the given path. The previous document is never
    /// truncated: a staged copy is flushed, synced and renamed over it.
    pub fn save(&self, file: &Path, cancel: Option<&AtomicBool>) -> R<()> {
        check(cancel)?;
        let staged = file.with_extension(format!("{}.tmp", staged_id()));
        let mut output = File::create_new(&staged).map_err(|e| e.to_string())?;
        let write = (|| {
            let mut buffer = std::io::BufWriter::new(&mut output);
            serde_json::to_writer(&mut buffer, self).map_err(|e| e.to_string())?;
            buffer.flush().map_err(|e| e.to_string())
        })();
        let result = write.and_then(|_| output.sync_all().map_err(|e| e.to_string()));
        drop(output);
        let result = result
            .and_then(|_| check(cancel))
            .and_then(|_| fs::rename(&staged, file).map_err(|e| e.to_string()));
        if result.is_err() {
            let _ = fs::remove_file(&staged);
        }
        result
    }

    /// True when an action changes nothing and writes nothing.
    pub fn is_read_only(action: &str) -> bool {
        READ_ONLY_ACTIONS.contains(&action)
    }

    /// The composition with the given id.
    pub fn composition(&self, id: &str) -> Option<&CompositionOutput> {
        Some(&self.compositions.get(id)?.output)
    }

    /// Whether a composition is delivering. A composition the show does not
    /// hold is stopped.
    pub fn composition_state(&self, id: &str) -> CompositionState {
        self.compositions.get(id).map(|held| held.state).unwrap_or_default()
    }

    /// The composition with the given id, for change.
    fn composition_mut(&mut self, id: &str) -> R<&mut Composition> {
        self.compositions
            .get_mut(id)
            .ok_or_else(|| format!("the show holds no composition named {id}"))
    }

    /// Puts a named composition in the show.
    pub fn add(&mut self, id: &str, name: &str, scene: Option<String>) -> R<()> {
        validate_id(id)?;
        validate_name(name)?;
        if scene.as_deref().is_some_and(|scene| scene.trim().is_empty()) {
            return Err("the scene of a composition is named or left out".into());
        }
        if self.compositions.contains_key(id) {
            return Err(format!("the show already holds a composition named {id}"));
        }
        self.compositions.insert(
            id.to_owned(),
            Composition {
                output: CompositionOutput {
                    id: id.to_owned(),
                    name: name.to_owned(),
                    scene,
                    enabled: true,
                    streaming: None,
                    recording: None,
                    preview: None,
                    budget: ResourceBudget::default(),
                },
                state: CompositionState::Stopped,
                runs: 0,
            },
        );
        Ok(())
    }

    /// Takes a composition out of the show. Its state and its destinations go
    /// with it; no other composition is touched.
    pub fn remove(&mut self, id: &str) -> R<CompositionOutput> {
        let composition = self
            .compositions
            .remove(id)
            .ok_or_else(|| format!("the show holds no composition named {id}"))?;
        Ok(composition.output)
    }

    /// Renames a composition. Its id, its destinations and its state stay.
    pub fn rename(&mut self, id: &str, name: &str) -> R<()> {
        validate_name(name)?;
        self.composition_mut(id)?.output.name = name.to_owned();
        Ok(())
    }

    /// Turns the delivery of a composition on or off. Its state is left alone:
    /// a disabled composition that is running keeps running until it is
    /// stopped, and a stopped composition may be disabled.
    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> R<()> {
        let composition = self.composition_mut(id)?;
        if composition.output.enabled == enabled {
            return Err(format!(
                "composition {id} is already {}",
                if enabled { "enabled" } else { "disabled" }
            ));
        }
        composition.output.enabled = enabled;
        Ok(())
    }

    /// Puts a destination on a composition, replacing whatever the composition
    /// already delivers to that kind.
    pub fn bind(&mut self, id: &str, kind: DestinationKind, target: &str) -> R<()> {
        let target = target.trim().to_owned();
        validate_target(kind, &target)?;
        let composition = self.composition_mut(id)?;
        let slot = destination_slot(&mut composition.output, kind);
        if slot.as_ref().is_some_and(|held| held.target == target) {
            return Err(format!("composition {id} already delivers to {target}"));
        }
        *slot = Some(Destination { kind, target });
        Ok(())
    }

    /// Takes the destination of one kind off a composition. The other
    /// destinations of that composition, and every other composition, stay.
    pub fn unbind(&mut self, id: &str, kind: DestinationKind) -> R<()> {
        let held = self.composition_mut(id)?;
        let slot = destination_slot(&mut held.output, kind);
        if slot.take().is_none() {
            return Err(format!(
                "composition {id} delivers to no {} destination",
                kind.name()
            ));
        }
        Ok(())
    }

    /// Sets the budget of one composition. The other compositions keep theirs.
    pub fn set_budget(&mut self, id: &str, budget: ResourceBudget) -> R<()> {
        if !budget.valid() {
            return Err("the resource budget of a composition is out of range".into());
        }
        self.composition_mut(id)?.output.budget = budget;
        Ok(())
    }

    /// Starts one composition. The others keep delivering, and the shared
    /// preview and the shared program stay available.
    pub fn start(&mut self, id: &str) -> R<Receipt> {
        {
            let composition = self.composition_mut(id)?;
            if composition.state == CompositionState::Running {
                return Err(format!("composition {id} is already running"));
            }
            if !composition.output.enabled {
                return Err(format!("composition {id} is disabled"));
            }
            composition.state = CompositionState::Running;
            composition.runs += 1;
        }
        let held = self
            .compositions
            .get(id)
            .ok_or_else(|| format!("the show holds no composition named {id}"))?;
        Ok(self.receipt(id, held))
    }

    /// Stops one composition. The others keep delivering, and the shared
    /// preview and the shared program stay available.
    pub fn stop(&mut self, id: &str) -> R<Receipt> {
        {
            let composition = self.composition_mut(id)?;
            if composition.state == CompositionState::Stopped {
                return Err(format!("composition {id} is already stopped"));
            }
            composition.state = CompositionState::Stopped;
        }
        let held = self
            .compositions
            .get(id)
            .ok_or_else(|| format!("the show holds no composition named {id}"))?;
        Ok(self.receipt(id, held))
    }

    /// Stops one composition and starts it again, under the same destinations
    /// and the same budget. The others keep delivering, and the shared preview
    /// and the shared program stay available.
    pub fn restart(&mut self, id: &str) -> R<Receipt> {
        {
            let composition = self.composition_mut(id)?;
            if !composition.output.enabled {
                return Err(format!("composition {id} is disabled"));
            }
            composition.state = CompositionState::Running;
            composition.runs += 1;
        }
        let held = self
            .compositions
            .get(id)
            .ok_or_else(|| format!("the show holds no composition named {id}"))?;
        Ok(self.receipt(id, held))
    }

    /// What one composition changed and what was left alone beside it.
    fn receipt(&self, id: &str, composition: &Composition) -> Receipt {
        let untouched = self
            .compositions
            .iter()
            .filter(|(other, _)| other.as_str() != id)
            .map(|(other, held)| format!("{other}:{}", held.state.name()))
            .collect();
        Receipt {
            id: id.to_owned(),
            state: composition.state,
            runs: composition.runs,
            untouched,
            shared: self.shared_status(),
        }
    }

    /// The shared outputs. They are available whatever any one composition
    /// does, because no composition owns them.
    pub fn shared_status(&self) -> SharedStatus {
        SharedStatus {
            available: true,
            preview: self.shared_preview.clone(),
            program: self.shared_program.clone(),
        }
    }

    /// Points the shared preview and the shared program somewhere else. The
    /// compositions keep their own sinks.
    pub fn set_shared(&mut self, preview: Option<&str>, program: Option<&str>) -> R<()> {
        if let Some(preview) = preview {
            validate_name(preview)?;
            if !PREVIEW_SINKS.contains(&preview) {
                return Err(format!(
                    "{preview} is not a preview sink; one of {} is",
                    PREVIEW_SINKS.join(", ")
                ));
            }
            self.shared_preview = Some(preview.to_owned());
        }
        if let Some(program) = program {
            validate_name(program)?;
            self.shared_program = Some(program.to_owned());
        }
        Ok(())
    }

    /// One composition as the report renders it, with what is wrong with it.
    /// `show` names the scenes the Studio holds, when the caller knows them.
    pub fn statuses(&self, show: Option<&[String]>, only: Option<&str>) -> Vec<OutputStatus> {
        let conflicts = self.conflicts();
        self.compositions
            .values()
            .filter(|composition| only.is_none_or(|id| composition.output.id == id))
            .map(|composition| {
                let output = &composition.output;
                let mut warnings = conflicts
                    .iter()
                    .filter(|(_, held)| held == &output.id)
                    .map(|(warning, _)| warning.clone())
                    .collect::<Vec<_>>();
                if output.enabled
                    && composition.state == CompositionState::Running
                    && output.streaming.is_none()
                    && output.recording.is_none()
                {
                    warnings.push(format!(
                        "{} is running but delivers to no destination",
                        output.id
                    ));
                }
                if let Some(scene) = &output.scene {
                    if let Some(show) = show {
                        if !show.iter().any(|held| held == scene) {
                            warnings.push(format!(
                                "{} renders {scene}, which the show holds no scene named",
                                output.id
                            ));
                        }
                    }
                }
                OutputStatus {
                    id: output.id.clone(),
                    name: output.name.clone(),
                    scene: output.scene.clone(),
                    enabled: output.enabled,
                    state: composition.state,
                    runs: composition.runs,
                    streaming: output.streaming.clone(),
                    recording: output.recording.clone(),
                    preview: output.preview.clone(),
                    budget: output.budget,
                    workers: output.budget.worker_count(),
                    warnings,
                }
            })
            .collect()
    }

    /// The destination of one kind that more than one composition holds. Two
    /// compositions on one destination would fight over the encoder, so each of
    /// them is told.
    fn conflicts(&self) -> Vec<(String, String)> {
        let mut found = Vec::new();
        for kind in DestinationKind::ALL {
            let mut held: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for composition in self.compositions.values() {
                if let Some(destination) = destination_of(&composition.output, kind) {
                    held.entry(destination.target.as_str())
                        .or_default()
                        .push(composition.output.id.as_str());
                }
            }
            for (target, mut ids) in held {
                if ids.len() < 2 {
                    continue;
                }
                ids.sort();
                for id in ids {
                    found.push((
                        format!("composition {id} shares its {} destination {target}", kind.name()),
                        id.to_owned(),
                    ));
                }
            }
        }
        found
    }

    /// The whole report of the show. `only` narrows it to one composition.
    pub fn report(&self, action: &str, show: Option<&[String]>, only: Option<&str>) -> Value {
        let statuses = self.statuses(show, only);
        let warnings: Vec<String> = statuses
            .iter()
            .flat_map(|status| status.warnings.iter().cloned())
            .collect();
        json!({
            "action": action,
            "format": FORMAT,
            "count": statuses.len(),
            "shared": self.shared_status(),
            "compositions": statuses,
            "warnings": warnings,
        })
    }

    /// One named composition per scene of an existing show. The canvas of the
    /// show becomes the default budget of every composition, and the program of
    /// the show becomes the shared program.
    pub fn from_compositor(compositor: &Compositor) -> CompositionOutputs {
        let mut outputs = CompositionOutputs::new();
        outputs.shared_program = compositor.program.clone();
        for scene in &compositor.scenes {
            let id = composition_id_for(&scene.id);
            let name = if scene.name.is_empty() {
                scene.id.clone()
            } else {
                scene.name.clone()
            };
            let budget = ResourceBudget::for_canvas(compositor.width, compositor.height);
            if outputs.add(&id, &name, Some(scene.id.clone())).is_ok() {
                if let Ok(composition) = outputs.composition_mut(&id) {
                    composition.output.budget = budget;
                }
            }
        }
        outputs
    }

    /// Puts a scene in the show for every composition that renders one the show
    /// does not hold yet, and leaves the shared preview and the shared program
    /// where they are. Returns the ids of the scenes that were added.
    pub fn sync_compositor(&self, compositor: &mut Compositor) -> R<Vec<String>> {
        let mut added = Vec::new();
        for composition in self.compositions.values() {
            let Some(scene) = composition.output.scene.as_deref() else {
                continue;
            };
            if compositor.scene(scene).is_some() {
                continue;
            }
            let mut fresh = Scene::new(scene, &composition.output.name);
            let source_id = format!("{scene}-colour");
            fresh.add_source(Source::new(
                &source_id,
                "Colour",
                SourceKind::Color,
                SourceContent::Color(Rgb::new(0.125, 0.25, 0.5)),
            ));
            compositor.add_scene(fresh);
            added.push(scene.to_owned());
        }
        Ok(added)
    }

    /// The scenes the compositions of the show render, in id order.
    pub fn scenes(&self) -> Vec<String> {
        self.compositions
            .values()
            .filter_map(|composition| composition.output.scene.clone())
            .collect()
    }
}

/// The destination slot of one kind inside a composition.
fn destination_slot(
    output: &mut CompositionOutput,
    kind: DestinationKind,
) -> &mut Option<Destination> {
    match kind {
        DestinationKind::Streaming => &mut output.streaming,
        DestinationKind::Recording => &mut output.recording,
        DestinationKind::Preview => &mut output.preview,
    }
}

/// The destination of one kind, if the composition holds one.
fn destination_of(output: &CompositionOutput, kind: DestinationKind) -> Option<&Destination> {
    match kind {
        DestinationKind::Streaming => output.streaming.as_ref(),
        DestinationKind::Recording => output.recording.as_ref(),
        DestinationKind::Preview => output.preview.as_ref(),
    }
}

/// The composition id a scene of the show is kept under. Every character a
/// composition id may not hold becomes an underscore, so a scene always has a
/// composition to belong to.
fn composition_id_for(scene: &str) -> String {
    let mut id: String = scene
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    while id.starts_with('.') {
        id.remove(0);
    }
    while id.ends_with('.') {
        id.pop();
    }
    if id.is_empty() {
        id = "composition".to_owned();
    }
    if id == PROGRAM {
        id = format!("{PROGRAM}-composition");
    }
    id
}

/// The name of the staged copy a save writes before it is renamed over the
/// previous document. The clock and the process separate two saves that reach
/// the same file at the same instant.
fn staged_id() -> String {
    format!(
        "{}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        std::process::id()
    )
}

fn check(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        Err("Composition outputs cancelled".into())
    } else {
        Ok(())
    }
}

fn validate_id(id: &str) -> R<()> {
    let ok = !id.is_empty()
        && id.chars().count() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        && !id.starts_with('.')
        && !id.ends_with('.')
        && id != PROGRAM;
    if !ok {
        return Err(format!(
            "A composition id is 1 to 64 letters, digits, dots, underscores or hyphens and is \
             not {PROGRAM}: {id}"
        ));
    }
    Ok(())
}

fn validate_name(name: &str) -> R<()> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 120 {
        return Err(format!(
            "A composition name is 1 to 120 characters: {name}"
        ));
    }
    Ok(())
}

fn validate_target(kind: DestinationKind, target: &str) -> R<()> {
    if target.is_empty() {
        return Err(format!("A {} destination needs a target", kind.name()));
    }
    if target.chars().count() > 2_048 {
        return Err(format!(
            "The {} destination is too long: {target}",
            kind.name()
        ));
    }
    match kind {
        DestinationKind::Streaming => {
            let (scheme, host) = target
                .split_once("://")
                .ok_or_else(|| format!("A streaming destination is an ingest URL: {target}"))?;
            if !STREAMING_SCHEMES.contains(&scheme) {
                return Err(format!(
                    "A streaming destination is one of {} and names a host: {target}",
                    STREAMING_SCHEMES
                        .iter()
                        .map(|scheme| format!("{scheme}://"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            if host.is_empty() {
                return Err(format!("A streaming destination names a host: {target}"));
            }
        }
        DestinationKind::Recording => {
            let extension = Path::new(target)
                .extension()
                .and_then(|extension| extension.to_str())
                .map(str::to_ascii_lowercase);
            match extension {
                Some(extension) if RECORDING_EXTENSIONS.contains(&extension.as_str()) => {}
                _ => {
                    return Err(format!(
                        "A recording destination ends in one of .{}: {target}",
                        RECORDING_EXTENSIONS.join(", .")
                    ));
                }
            }
        }
        DestinationKind::Preview => {
            if !PREVIEW_SINKS.contains(&target) {
                return Err(format!(
                    "{target} is not a preview sink; one of {} is",
                    PREVIEW_SINKS.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// True when a composition holds a valid id, name, budget and destinations.
fn validate_output(output: &CompositionOutput) -> R<()> {
    validate_id(&output.id)?;
    validate_name(&output.name)?;
    if !output.budget.valid() {
        return Err(format!(
            "the budget of composition {} is out of range",
            output.id
        ));
    }
    for kind in DestinationKind::ALL {
        if let Some(destination) = destination_of(output, kind) {
            if destination.kind != kind {
                return Err(format!(
                    "composition {} holds a {} destination in its {} slot",
                    output.id,
                    destination.kind.name(),
                    kind.name()
                ));
            }
            validate_target(kind, &destination.target)?;
        }
    }
    Ok(())
}

/// One budget figure of a request, or nothing when the request leaves it out.
fn requested_figure(fields: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            format!("The budget figure {key} has to be a whole number, not {value}")
        }),
    }
}

fn figure(name: &str, value: u64) -> R<u32> {
    u32::try_from(value)
        .map_err(|_| format!("The budget figure {name} is too large: {value}"))
}

/// The budget the request asks for, over the budget the composition holds.
fn requested_budget(fields: &Map<String, Value>, held: ResourceBudget) -> R<ResourceBudget> {
    let mut budget = held;
    if let Some(workers) = requested_figure(fields, "workers")? {
        budget.workers =
            usize::try_from(workers).map_err(|_| format!("Too many workers: {workers}"))?;
    }
    for (key, width) in [
        ("width", &mut budget.width),
        ("height", &mut budget.height),
        ("frame_rate", &mut budget.frame_rate),
        ("sample_rate", &mut budget.sample_rate),
        ("buffer_frames", &mut budget.buffer_frames),
    ] {
        if let Some(value) = requested_figure(fields, key)? {
            *width = figure(key, value)?;
        }
    }
    if let Some(value) = requested_figure(fields, "video_bitrate_kbps")? {
        budget.video_bitrate_kbps = value;
    }
    if let Some(value) = requested_figure(fields, "audio_bitrate_kbps")? {
        budget.audio_bitrate_kbps = value;
    }
    Ok(budget)
}

/// The fields one action of the operation reads. A saved default is a standing
/// document, so a field the action does not read is dropped before the saved
/// settings are merged in rather than carried into a request the action would
/// refuse.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    Ok(match action {
        "status" | "list" | "check" => &[
            "action",
            "id",
            "scene",
            "shared_preview",
            "shared_program",
        ],
        "add" => &["action", "id", "name", "scene"],
        "remove" | "enable" | "disable" | "start" | "stop" | "restart" => &["action", "id"],
        "rename" => &["action", "id", "name"],
        "bind" | "unbind" => &["action", "id", "kind", "target"],
        "budget" => &[
            "action",
            "id",
            "workers",
            "width",
            "height",
            "frame_rate",
            "video_bitrate_kbps",
            "audio_bitrate_kbps",
            "sample_rate",
            "buffer_frames",
        ],
        other => return Err(format!("Unknown composition_outputs action {other}")),
    })
}

/// Refuse a field the action does not read before anything is changed.
pub fn validate(fields: &Map<String, Value>, defaults: bool) -> R<()> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    if defaults {
        for key in fields.keys() {
            if !allowed_fields_for_action(action)?.contains(&key.as_str()) {
                return Err(format!("Unexpected composition output field {key} for defaults"));
            }
        }
        return Ok(());
    }
    let allowed = allowed_fields_for_action(action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Unexpected composition_outputs field {key} for {action}"
            ));
        }
    }
    match action {
        "add" => {
            validate_id(
                fields
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or("A new composition needs an id")?,
            )?;
            validate_name(
                fields
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("A new composition needs a name")?,
            )?;
        }
        "rename" => {
            validate_name(
                fields
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("A composition needs a name")?,
            )?;
        }
        "bind" | "unbind" => {
            let kind = fields
                .get("kind")
                .and_then(Value::as_str)
                .ok_or("A destination needs a kind")?;
            let kind =
                DestinationKind::parse(kind).ok_or_else(|| format!("Unknown destination {kind}"))?;
            if action == "bind" {
                validate_target(
                    kind,
                    fields
                        .get("target")
                        .and_then(Value::as_str)
                        .ok_or("A destination needs a target")?,
                )?;
            }
        }
        "status" | "list" | "check" => {
            for key in ["shared_preview", "shared_program"] {
                if let Some(value) = fields.get(key) {
                    validate_name(value.as_str().ok_or("A shared output must be text")?)?;
                }
            }
        }
        _ => {}
    }
    if let Some(scene) = fields.get("scene") {
        validate_name(scene.as_str().ok_or("A scene must be text")?)?;
    }
    if let Some(id) = fields.get("id") {
        validate_id(id.as_str().ok_or("A composition id must be text")?)?;
    }
    Ok(())
}

/// The id the request asks about. Every action but a read-only one addresses
/// one composition, and an action that does is refused before the persisted
/// show is opened rather than reported on an empty id.
fn wanted(id: Option<&str>) -> R<&str> {
    match id {
        Some(id) => Ok(id),
        None => Err(String::from(
            "A composition_outputs action needs the id of a composition",
        )),
    }
}

/// Read one action of the operation over the persisted document and report the
/// result. A read-only action changes nothing unless it is asked to point the
/// shared outputs somewhere else.
pub fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check(cancel)?;
    let fields = input
        .as_object()
        .ok_or("Expected an argument object")?
        .clone();
    validate(&fields, false)?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status")
        .to_owned();
    let id = fields
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned);
    let text = |key: &str| -> R<String> {
        fields
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| format!("A composition_outputs {key} is missing"))
    };
    let file = CompositionOutputs::state_path();
    let mut outputs = CompositionOutputs::open(&file)?;
    let mut receipt: Option<Receipt> = None;
    let mut shared_changed = false;
    match action.as_str() {
        "add" => {
            let scene = fields
                .get("scene")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|scene| !scene.is_empty())
                .map(str::to_owned);
            outputs.add(wanted(id.as_deref())?, &text("name")?, scene)?;
        }
        "remove" => {
            outputs.remove(wanted(id.as_deref())?)?;
        }
        "rename" => {
            outputs.rename(wanted(id.as_deref())?, &text("name")?)?;
        }
        "enable" => {
            outputs.set_enabled(wanted(id.as_deref())?, true)?;
        }
        "disable" => {
            outputs.set_enabled(wanted(id.as_deref())?, false)?;
        }
        "bind" => {
            let kind = DestinationKind::parse(&text("kind")?)
                .ok_or_else(|| format!("Unknown destination {}", text("kind").unwrap_or_default()))?;
            outputs.bind(wanted(id.as_deref())?, kind, &text("target")?)?;
        }
        "unbind" => {
            let kind = DestinationKind::parse(&text("kind")?)
                .ok_or_else(|| format!("Unknown destination {}", text("kind").unwrap_or_default()))?;
            outputs.unbind(wanted(id.as_deref())?, kind)?;
        }
        "budget" => {
            let id = wanted(id.as_deref())?.to_owned();
            let held = outputs
                .composition(&id)
                .ok_or_else(|| format!("the show holds no composition named {id}"))?
                .budget;
            outputs.set_budget(&id, requested_budget(&fields, held)?)?;
        }
        "start" => {
            receipt = Some(outputs.start(wanted(id.as_deref())?)?);
        }
        "stop" => {
            receipt = Some(outputs.stop(wanted(id.as_deref())?)?);
        }
        "restart" => {
            receipt = Some(outputs.restart(wanted(id.as_deref())?)?);
        }
        "status" | "list" | "check" => {
            let preview = fields
                .get("shared_preview")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let program = fields
                .get("shared_program")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            if preview.is_some() || program.is_some() {
                outputs.set_shared(preview, program)?;
                shared_changed = true;
            }
        }
        other => return Err(format!("Unknown composition_outputs action {other}")),
    }
    if !CompositionOutputs::is_read_only(&action) || shared_changed {
        check(cancel)?;
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        outputs.save(&file, cancel)?;
    }
    let mut report = outputs.report(&action, None, id.as_deref());
    if action == "list" {
        report["compositions"] = json!(report["compositions"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|status| json!({
                "id": status["id"],
                "name": status["name"],
                "scene": status["scene"],
                "enabled": status["enabled"],
                "state": status["state"],
            }))
            .collect::<Vec<_>>());
    }
    if let Some(receipt) = receipt {
        report["receipt"] = json!({
            "id": receipt.id,
            "state": receipt.state,
            "runs": receipt.runs,
            "untouched": receipt.untouched,
            "shared": receipt.shared,
        });
    }
    check(cancel)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outputs() -> CompositionOutputs {
        let mut outputs = CompositionOutputs::new();
        outputs.add("main", "Main delivery", Some("Main".into())).unwrap();
        outputs.add("backup", "Backup delivery", Some("Main".into())).unwrap();
        outputs
    }

    #[test]
    fn a_composition_id_and_a_name_are_checked_before_they_are_kept() {
        let mut outputs = CompositionOutputs::new();
        assert!(outputs.add("", "Empty", None).is_err());
        assert!(outputs.add("two words", "Fine", None).is_err());
        assert!(outputs.add("main", "   ", None).is_err());
        assert!(outputs.add(PROGRAM, "The program", None).is_err());
        assert!(outputs.add("main", "Main delivery", Some(" ".into())).is_err());
        outputs.add("main", "Main delivery", None).unwrap();
        assert!(outputs.add("main", "Twice", None).is_err());
        assert!(outputs.rename("main", "").is_err());
        assert!(outputs.rename("missing", "Anywhere").is_err());
        outputs.rename("main", "The main delivery").unwrap();
        assert_eq!(outputs.composition("main").unwrap().name, "The main delivery");
        assert!(outputs.composition("missing").is_none());
        assert_eq!(outputs.remove("main").unwrap().id, "main");
        assert!(outputs.remove("main").is_err());
    }

    #[test]
    fn every_destination_kind_accepts_only_the_target_it_can_reach() {
        validate_target(DestinationKind::Streaming, "rtmp://live.example/show").unwrap();
        validate_target(DestinationKind::Streaming, "srt://host:9000").unwrap();
        validate_target(DestinationKind::Streaming, "rist+udp://host").unwrap();
        assert!(validate_target(DestinationKind::Streaming, "host").is_err());
        assert!(validate_target(DestinationKind::Streaming, "file:///show").is_err());
        assert!(validate_target(DestinationKind::Streaming, "rtmp://").is_err());
        validate_target(DestinationKind::Recording, "C:\\Shows\\main.mp4").unwrap();
        validate_target(DestinationKind::Recording, "/var/shows/main.mkv").unwrap();
        assert!(validate_target(DestinationKind::Recording, "C:\\Shows\\main").is_err());
        assert!(validate_target(DestinationKind::Recording, "C:\\Shows\\main.avi").is_err());
        validate_target(DestinationKind::Preview, "viewport").unwrap();
        validate_target(DestinationKind::Preview, PROGRAM).unwrap();
        assert!(validate_target(DestinationKind::Preview, "somewhere").is_err());
        assert!(validate_target(DestinationKind::Streaming, "").is_err());
    }

    #[test]
    fn a_budget_is_refused_when_a_figure_leaves_its_range() {
        assert!(ResourceBudget::default().valid());
        let mut budget = ResourceBudget::default();
        budget.workers = 65;
        assert!(!budget.valid());
        budget.workers = 64;
        assert!(budget.valid());
        budget = ResourceBudget::default();
        budget.width = 1_919;
        assert!(!budget.valid());
        budget = ResourceBudget::default();
        budget.frame_rate = 241;
        assert!(!budget.valid());
        budget = ResourceBudget::default();
        budget.sample_rate = 44_000;
        assert!(!budget.valid());
        assert_eq!(ResourceBudget::for_canvas(1_280, 720).width, 1_280);
        assert_eq!(ResourceBudget::default().buffer_bytes(), 1_920 * 1_080 * 4 * 4);
        assert_eq!(ResourceBudget::default().bitrate_bps(), 6_160 * 1_000);
        let mut outputs = outputs();
        assert!(outputs.set_budget("main", ResourceBudget::default()).is_ok());
        let mut out_of_range = ResourceBudget::default();
        out_of_range.buffer_frames = 0;
        assert!(outputs.set_budget("main", out_of_range).unwrap_err().contains("out of range"));
    }

    #[test]
    fn the_default_budget_holds_the_whole_host_and_an_explicit_count_is_honoured() {
        let cores = std::thread::available_parallelism().map_or(1, |count| count.get());
        assert_eq!(
            ResourceBudget::default().workers,
            0,
            "an untouched composition asks for the whole host rather than one core"
        );
        assert_eq!(ResourceBudget::default().worker_count(), cores);
        assert!(ResourceBudget::default().valid());

        let held = ResourceBudget {
            workers: 3,
            ..ResourceBudget::default()
        };
        assert_eq!(held.worker_count(), 3, "an explicit worker count is honoured");
        assert!(held.valid());

        let mut outputs = outputs();
        outputs
            .set_budget("main", ResourceBudget {
                workers: 2,
                ..ResourceBudget::default()
            })
            .unwrap();
        let statuses = outputs.statuses(None, None);
        let main = statuses
            .iter()
            .find(|status| status.id == "main")
            .expect("the main composition is reported");
        let backup = statuses
            .iter()
            .find(|status| status.id == "backup")
            .expect("the backup composition is reported");
        assert_eq!(main.workers, 2);
        assert_eq!(
            backup.workers, cores,
            "the untouched composition reports the cores it resolves to"
        );
    }

    #[test]
    fn one_composition_starts_and_stops_without_touching_the_other() {
        let mut outputs = outputs();
        outputs
            .bind("main", DestinationKind::Streaming, "rtmp://live.example/main")
            .unwrap();
        outputs
            .bind("backup", DestinationKind::Streaming, "srt://host:9000")
            .unwrap();
        outputs.start("main").unwrap();
        let receipt = outputs.start("backup").unwrap();
        assert_eq!(receipt.untouched, vec!["main:running"]);
        assert!(receipt.shared.available);
        assert_eq!(receipt.shared.preview.as_deref(), Some("viewport"));
        assert_eq!(outputs.composition_state("main"), CompositionState::Running);
        let stopped = outputs.stop("main").unwrap();
        assert_eq!(stopped.untouched, vec!["backup:running"]);
        assert_eq!(outputs.composition_state("backup"), CompositionState::Running);
        assert!(outputs.shared_status().available);
        let restarted = outputs.restart("backup").unwrap();
        assert_eq!(restarted.runs, 2);
        outputs.start("main").unwrap();
        assert!(outputs.start("main").is_err());
        assert!(outputs.stop("main").is_ok());
        assert!(outputs.stop("main").unwrap_err().contains("already stopped"));
        assert_eq!(outputs.composition_state("absent"), CompositionState::Stopped);
    }

    #[test]
    fn two_compositions_on_one_destination_are_each_told() {
        let mut outputs = outputs();
        outputs
            .bind(
                "main",
                DestinationKind::Streaming,
                "rtmp://live.example/show",
            )
            .unwrap();
        outputs
            .bind(
                "backup",
                DestinationKind::Streaming,
                "rtmp://live.example/show",
            )
            .unwrap();
        let report = outputs.report("status", None, None);
        let warnings = report["warnings"].as_array().unwrap();
        assert_eq!(warnings.len(), 2, "{report}");
        assert!(report["compositions"][0]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|warning| warning
                .as_str()
                .unwrap()
                .contains("shares its streaming destination")));
        // The shared outputs are beside the conflict, not part of it.
        assert_eq!(report["shared"]["available"], json!(true));
        assert_eq!(report["count"], json!(2));
        // One composition on its own destination is not a conflict.
        outputs.unbind("backup", DestinationKind::Streaming).unwrap();
        assert!(outputs.report("status", None, None)["warnings"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_disabled_composition_is_refused_a_start() {
        let mut outputs = outputs();
        outputs.set_enabled("main", false).unwrap();
        assert!(outputs.start("main").unwrap_err().contains("disabled"));
        assert!(outputs.restart("main").unwrap_err().contains("disabled"));
        assert!(outputs.set_enabled("main", false).unwrap_err().contains("already"));
        outputs.set_enabled("main", true).unwrap();
        outputs.start("main").unwrap();
        assert!(outputs.stop("main").is_ok());
        assert!(outputs.stop("main").unwrap_err().contains("already stopped"));
    }

    #[test]
    fn a_document_survives_a_restart_and_refuses_a_stranger() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("composition-outputs");
        let file = data.path.join(format!("{FORMAT}.json"));
        let mut outputs = outputs();
        outputs
            .bind("main", DestinationKind::Recording, "C:\\Shows\\main.mp4")
            .unwrap();
        outputs
            .set_budget("main", ResourceBudget::for_canvas(1_280, 720))
            .unwrap();
        outputs.save(&file, None).unwrap();
        let reopened = CompositionOutputs::open(&file).unwrap();
        assert_eq!(reopened, outputs);
        assert_eq!(reopened.composition("main").unwrap().budget.width, 1_280);
        assert_eq!(
            reopened.composition("main").unwrap().recording.as_ref().unwrap().target,
            "C:\\Shows\\main.mp4"
        );
        // A stranger is refused rather than trusted.
        for stranger in [
            r#"{"format":"something-else"}"#.to_owned(),
            "{".to_owned(),
            r#"{"format":"composition-outputs","compositions":{"main":{"output":{"id":"Main Two","name":"x","enabled":true,"budget":{"workers":0,"width":1920,"height":1080,"frame_rate":30,"video_bitrate_kbps":1,"audio_bitrate_kbps":1,"sample_rate":48000,"buffer_frames":1}}}}}"#
                .to_owned(),
        ] {
            fs::write(&file, stranger.as_bytes()).unwrap();
            assert!(
                CompositionOutputs::open(&file).is_err(),
                "accepted {stranger}"
            );
        }
        // A missing document is an empty show, and a directory is not one.
        assert_eq!(
            CompositionOutputs::open(&data.path.join("absent.json")).unwrap(),
            CompositionOutputs::new()
        );
        assert!(CompositionOutputs::open(&data.path).is_err());
        // A cancellation before publication leaves the previous document whole.
        fs::write(&file, serde_json::to_vec(&outputs).unwrap()).unwrap();
        let before = fs::read_to_string(&file).unwrap();
        let cancelled = AtomicBool::new(true);
        assert!(outputs
            .save(&file, Some(&cancelled))
            .unwrap_err()
            .contains("cancelled"));
        assert_eq!(fs::read_to_string(&file).unwrap(), before);
        assert_eq!(fs::read_dir(&data.path).unwrap().count(), 1);
    }

    #[test]
    fn the_scenes_of_a_show_become_compositions_and_back_again() {
        let mut compositor = Compositor::new(1_280, 720);
        compositor.add_scene(Scene::new("Main", "Main"));
        compositor.add_scene(Scene::new("Interview", "Interview"));
        compositor.set_preview("Main").unwrap();
        compositor.set_program("Interview").unwrap();
        let outputs = CompositionOutputs::from_compositor(&compositor);
        assert_eq!(outputs.scenes(), vec!["Interview", "Main"]);
        assert_eq!(outputs.composition("Main").unwrap().budget.height, 720);
        assert_eq!(outputs.shared_status().program.as_deref(), Some("Interview"));
        let mut live = Compositor::new(1_280, 720);
        let added = outputs.sync_compositor(&mut live).unwrap();
        assert_eq!(added, vec!["Interview", "Main"]);
        // The shared outputs are untouched by a composition starting or
        // stopping, and the show keeps its own preview and program.
        let mut outputs = outputs;
        outputs.start("Main").unwrap();
        outputs.stop("Main").unwrap();
        outputs.sync_compositor(&mut live).unwrap();
        assert_eq!(live.program.as_deref(), None);
        assert_eq!(live.preview.as_deref(), None);
        assert_eq!(live.scenes.len(), 2);
        assert!(outputs.sync_compositor(&mut live).unwrap().is_empty());
    }

    #[test]
    fn a_scene_id_always_has_a_composition_id_to_belong_to() {
        assert_eq!(composition_id_for("Main"), "Main");
        assert_eq!(composition_id_for("a b/c"), "a_b_c");
        assert_eq!(composition_id_for("..."), "composition");
        assert_eq!(composition_id_for(PROGRAM), "program-composition");
        assert_eq!(composition_id_for(&"x".repeat(80)).chars().count(), 64);
    }

    #[test]
    fn every_action_reads_only_the_fields_it_uses() {
        for action in ACTIONS {
            let allowed = allowed_fields_for_action(action).unwrap();
            assert_eq!(allowed.first(), Some(&"action"), "{action}");
        }
        assert!(allowed_fields_for_action("nonsense").is_err());
        let mut fields: Map<String, Value> = Map::new();
        fields.insert("action".into(), json!("add"));
        fields.insert("id".into(), json!("main"));
        fields.insert("name".into(), json!("Main"));
        assert!(validate(&fields, false).is_ok());
        fields.insert("target".into(), json!("rtmp://live.example/main"));
        assert!(validate(&fields, false).unwrap_err().contains("Unexpected"));
        fields.remove("target");
        fields.insert("kind".into(), json!("streaming"));
        assert!(validate(&fields, false).unwrap_err().contains("Unexpected"));
        // A read-only action refuses a field an editing action needs.
        fields.clear();
        fields.insert("action".into(), json!("status"));
        fields.insert("id".into(), json!("main"));
        assert!(validate(&fields, false).is_ok());
        fields.insert("name".into(), json!("Main"));
        assert!(validate(&fields, false).unwrap_err().contains("Unexpected"));
        // An id the operation cannot keep is refused before anything is saved.
        fields.clear();
        fields.insert("action".into(), json!("add"));
        fields.insert("id".into(), json!("two words"));
        fields.insert("name".into(), json!("Main"));
        assert!(validate(&fields, false).unwrap_err().contains("composition id"));
    }

    #[test]
    fn the_operation_reports_a_show_and_keeps_it_across_calls() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("composition-outputs-operation");
        let add = |id: &str, name: &str| {
            operation(
                &json!({"action":"add","id":id,"name":name}),
                None,
            )
        };
        add("main", "Main delivery").unwrap();
        add("backup", "Backup delivery").unwrap();
        let report = operation(&json!({"action":"status"}), None).unwrap();
        assert_eq!(report["count"], json!(2));
        assert_eq!(report["format"], FORMAT);
        assert_eq!(report["shared"]["available"], json!(true));
        operation(
            &json!({
                "action":"bind","id":"main","kind":"streaming",
                "target":"rtmp://live.example/main"
            }),
            None,
        )
        .unwrap();
        let started = operation(&json!({"action":"start","id":"main"}), None).unwrap();
        assert_eq!(started["receipt"]["state"], "running");
        assert_eq!(started["receipt"]["untouched"], json!(["backup:stopped"]));
        let list = operation(&json!({"action":"list"}), None).unwrap();
        let listed = list["compositions"].as_array().unwrap();
        assert_eq!(listed.len(), 2);
        let main = listed
            .iter()
            .find(|row| row["id"] == "main")
            .expect("the main composition is listed");
        assert_eq!(main["state"], "running");
        assert_eq!(main["name"], "Main delivery");
        assert!(
            main.get("budget").is_none(),
            "the compact list reports the whole budget of a composition"
        );
        let status = operation(&json!({"action":"status"}), None).unwrap();
        let reported_main = status["compositions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == "main")
            .expect("the main composition is reported");
        assert_eq!(reported_main["streaming"]["target"], "rtmp://live.example/main");
        assert_eq!(reported_main["warnings"].as_array().unwrap().len(), 0);
        let scoped = operation(&json!({"action":"status","id":"backup"}), None).unwrap();
        assert_eq!(scoped["count"], json!(1));
        assert_eq!(scoped["compositions"][0]["id"], "backup");
        // The document is on disk, so a later call sees the same show.
        let reopened = CompositionOutputs::open(&CompositionOutputs::state_path()).unwrap();
        assert_eq!(reopened.composition("main").unwrap().id, "main");
        assert_eq!(reopened.composition_state("main"), CompositionState::Running);
        // A read-only action writes nothing.
        let home = crate::overrides::data_home();
        let before = fs::read_dir(&home).unwrap().count();
        operation(&json!({"action":"check"}), None).unwrap();
        assert_eq!(fs::read_dir(&home).unwrap().count(), before);
        // A field the action does not read is refused before anything changes.
        assert!(operation(&json!({"action":"status","workers":2}), None).is_err());
        assert!(operation(&json!({"action":"bind","id":"main","kind":"streaming"}), None)
            .is_err());
    }
}
