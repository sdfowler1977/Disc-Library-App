pub(crate) mod transition;
use crate::queue::{home, Job};
use crate::screen_capture::engine::EngineMode;
use std::{
    fs,
    ops::{Deref, DerefMut},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc::{self, Receiver},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
pub fn watch(root: String, live: Arc<AtomicBool>) -> Receiver<PathBuf> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        use crate::media_organizer::{
            HdrFormat, IngestScheduler, ObservedFile, Preset, VideoCodec, WatchFolder, WatchPolicy,
        };
        let settings = crate::engine_cli::runtime_settings().unwrap_or_default();
        let poll_secs = settings
            .get_int("organizer.watch_poll_seconds")
            .ok()
            .and_then(|v| u64::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(5);
        let stability_secs = settings
            .get_int("organizer.watch_stability_seconds")
            .ok()
            .and_then(|v| u64::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(15);
        let folder = WatchFolder {
            root: PathBuf::from(&root),
            policy: WatchPolicy {
                poll_interval: Duration::from_secs(poll_secs),
                stability_window: Duration::from_secs(stability_secs),
                target: Preset {
                    name: "watch-ingest".to_owned(),
                    height: 1080,
                    video_codec: VideoCodec::H264,
                    bitrate_kbps: 8000,
                    audio_channels: 2,
                    hdr: HdrFormat::Sdr,
                },
            },
        };
        let Ok(mut scheduler) = IngestScheduler::new(vec![folder]) else {
            return;
        };
        let started = Instant::now();
        let mut first = true;
        loop {
            if !live.load(Ordering::Relaxed) {
                break;
            }
            let extensions = crate::library::configured_extensions();
            let probe_content = crate::library::configured_probe_content();
            let mut observed = Vec::new();
            if let Ok(dir) = fs::read_dir(&root) {
                for e in dir.flatten() {
                    let p = e.path();
                    let Ok(m) = p.symlink_metadata() else {
                        continue;
                    };
                    if !m.file_type().is_file() || m.len() <= 1024 {
                        continue;
                    }
                    if !crate::media_organizer::is_media_or_probe_with(
                        &p,
                        &extensions,
                        probe_content,
                    ) {
                        continue;
                    }
                    let modified_ns = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0);
                    observed.push(ObservedFile {
                        path: p,
                        size_bytes: m.len(),
                        modified_ns,
                    });
                }
                if first {
                    let _ = scheduler.observe(0, 0, &observed);
                    let warm = stability_secs.max(poll_secs).saturating_mul(1_000_000_000);
                    if let Ok(report) = scheduler.observe(0, warm, &observed) {
                        for item in report.enqueued {
                            scheduler.mark_ingested(&item.path);
                        }
                    }
                    first = false;
                } else {
                    let offset = stability_secs
                        .max(poll_secs)
                        .saturating_add(1)
                        .saturating_mul(1_000_000_000);
                    let now_ns = offset.saturating_add(started.elapsed().as_nanos() as u64);
                    if let Ok(report) = scheduler.observe(0, now_ns, &observed) {
                        for item in report.enqueued {
                            let unlocked = {
                                let mut o = fs::File::options();
                                o.read(true);
                                #[cfg(windows)]
                                std::os::windows::fs::OpenOptionsExt::share_mode(&mut o, 0);
                                o.open(&item.path).is_ok_and(|f| {
                                    #[cfg(unix)]
                                    {
                                        f.try_lock().is_ok()
                                    }
                                    #[cfg(windows)]
                                    {
                                        let _ = f;
                                        true
                                    }
                                })
                            };
                            if unlocked {
                                if tx.send(item.path.clone()).is_err() {
                                    return;
                                }
                                scheduler.mark_ingested(&item.path);
                            }
                        }
                    }
                }
            }
            thread::sleep(Duration::from_secs(poll_secs.min(3)))
        }
    });
    rx
}

use crate::{
    disc::{self, R},
    media,
    net::{self, field, number, tool, App, Io},
    queue::Config,
};
use serde_json::{json, Value as V};
use std::path::Path;

use crate::{capture_playbooks, replay_buffer};

use crate::screen_capture::{
    config::{EngineSettings, EncoderPreference},
    engine as capture_engine,
    studio::{
        scene::{Layer, Scene, SceneSet, SourceSpec},
        blend_transition_frames,
        sources::SourceKind,
    },
};
use capture_playbooks::{
    Action, ActionExecutor, Playbook, VariableTable, Value as PlaybookValue,
};
use replay_buffer::{CaptureMode, FlushedClip, PacketKind, ReplayBuffer, ReplayConfig, ReplayPacket};
use sha2::{Digest, Sha256};


/// The codec names the encode profile accepts.
const CODECS: [&str; 3] = ["h264", "hevc", "av1"];

/// One structured studio event: what happened, when, and the bounded detail.
#[derive(Clone, Debug)]
struct StudioEvent {
    seq: u64,
    at_ms: u64,
    kind: String,
    detail: String,
}

impl StudioEvent {
    fn to_json(&self) -> V {
        json!({"seq":self.seq,"at_ms":self.at_ms,"kind":self.kind,"detail":self.detail})
    }
}

/// The mixer state of one audio track.
#[derive(Clone, Debug)]
struct AudioTrackState {
    muted: bool,
    gain_db: f64,
    solo: bool,
    balance: f64,
    pan_law: disc_library::studio_audio_mixer::PanLaw,
    mono_downmix: bool,
    sync_offset_ms: f64,
    smoothing_ms: f64,
}

impl Default for AudioTrackState {
    fn default() -> Self {
        Self {
            muted: false,
            gain_db: 0.0,
            solo: false,
            balance: 0.0,
            pan_law: disc_library::studio_audio_mixer::PanLaw::Balance,
            mono_downmix: false,
            sync_offset_ms: 0.0,
            smoothing_ms: 10.0,
        }
    }
}

impl AudioTrackState {
    fn to_balance_sync(&self) -> disc_library::studio_audio_mixer::SourceBalanceSyncConfig {
        disc_library::studio_audio_mixer::SourceBalanceSyncConfig {
            balance: self.balance,
            pan_law: self.pan_law,
            mono_downmix: self.mono_downmix,
            sync_offset_ms: self.sync_offset_ms,
            smoothing_ms: self.smoothing_ms,
        }
    }
}

/// The encode profile the studio records with.
#[derive(Clone, Debug)]
struct EncodeProfile {
    codec: String,
    codec_explicit: bool,
    preference: String,
}

/// A capture the studio is running.
struct RunningCapture {
    id: u64,
    handle: crate::capture::ActiveCapture,
    name: String,
    mode: String,
    /// Last valid active audio source count for this running session so an
    /// unreadable scene file mid-capture never undercounts final deliverables.
    audio_source_count: usize,
}

/// Snapshot of the active capture stored in the shared studio state.
#[derive(Clone, Debug)]
pub(crate) struct CaptureSnapshot {
    pub id: u64,
    pub frames: u64,
    pub elapsed: Duration,
    pub finished: bool,
    pub is_engine: bool,
    pub pause: Option<crate::recording_pause::PauseStatus>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureStopFilter {
    /// Explicit user or RPC stop: stop whichever capture is currently stored.
    Any,
    /// Completion reconciliation: atomically take the capture under the
    /// studio state lock only when it has finished, matches `expected_id`
    /// when supplied, and is an engine capture when `engine_only` is true.
    Finished {
        expected_id: Option<u64>,
        engine_only: bool,
    },
}

enum CaptureStopOutcome {
    NoCapture,
    Stopped {
        receipt: V,
        summary: capture_engine::CaptureSummary,
    },
}

/// The live state of the capture studio: scenes, the running capture, the
/// audio mixer, the encode profile, the replay ring and the event log.
struct StudioState {
    limits: crate::settings_registry::SettingsRegistry,
    // A broken scene collection must leave settings, recovery and live controls usable.
    scenes: R<SceneSet>,
    scene_stamp: Option<(std::time::SystemTime, u64)>,
    settings: EngineSettings,
    capture: Option<RunningCapture>,
    stream: Option<RunningCapture>,
    pending_stream: Option<Arc<AtomicBool>>,
    audio: std::collections::BTreeMap<u64, AudioTrackState>,
    application_inputs: Vec<disc_library::studio_audio_mixer::ApplicationInput>,
    track_count: u64,
    profile: EncodeProfile,
    transition: String,
    mode: String,
    selected_playbook: Option<String>,
    pad_grid: (usize, usize),
    replay_resource_mode: Option<crate::memory_budget::ResourceMode>,
    configured_replay_retention_ms: (u64, crate::settings_registry::Origin),
    configured_replay_budget_bytes: (u64, crate::settings_registry::Origin),
    replay_config: ReplayConfig,
    replay: Arc<Mutex<ReplayBuffer>>,
    tray_replay: Arc<Mutex<crate::capture_tray_replay::TrayReplayController>>,
    tray_drainer: Option<crate::capture_tray_replay::ReplayTapDrainer>,
    control: Arc<Mutex<crate::screen_capture::studio::recorder::LiveCaptureControl>>,
    preview_scene: Option<String>,
    hotkeys: Option<crate::hotkey_macros::Engine>,
    hotkey_profile_path: Option<PathBuf>,
    events: std::collections::VecDeque<StudioEvent>,
    next_seq: u64,
    next_capture_id: u64,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn profile_path() -> PathBuf {
    home().join("capture-profile")
}

fn playbook_dir_for(limits: &crate::settings_registry::SettingsRegistry) -> PathBuf {
    limits
        .get_text("automation.playbook_dir")
        .ok()
        .filter(|path| !path.trim().is_empty())
        .or_else(|| {
            limits
                .get_text("playbooks.directory")
                .ok()
                .filter(|path| !path.trim().is_empty())
        })
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("capture-playbooks"))
}

fn default_hotkey_profile_path(limits: &crate::settings_registry::SettingsRegistry) -> PathBuf {
    limits
        .get_text("hotkeys.profile_path")
        .ok()
        .filter(|path| !path.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("hotkey-profile.json"))
}

fn sync_auto_switcher(
    control: &Arc<Mutex<crate::screen_capture::studio::recorder::LiveCaptureControl>>,
    engine: Option<&crate::hotkey_macros::Engine>,
    enabled: bool,
) {
    let switcher = if enabled {
        engine.and_then(|e| crate::hotkey_macros::SceneSwitcher::new(e.profile().rules.clone()).ok())
    } else {
        None
    };
    if let Ok(mut ctrl) = control.lock() {
        ctrl.automatic_job = Default::default();
        ctrl.auto_switcher = switcher.map(|rules| (rules, transition::automatic as _));
    }
}

/// The encode profile selection on disk: one line, codec then preference.
fn load_profile() -> EncodeProfile {
    let Ok(text) = fs::read_to_string(profile_path()) else {
        return EncodeProfile {
            codec: "h264".into(),
            codec_explicit: false,
            preference: "auto".into(),
        };
    };
    let mut words = text.split_whitespace();
    let codec = words.next().unwrap_or("h264");
    let preference = words.next().unwrap_or("auto");
    let codec = if CODECS.contains(&codec) { codec } else { "h264" };
    let preference =
        if matches!(preference, "auto" | "software" | "hardware") { preference } else { "auto" };
    EncodeProfile {
        codec: codec.to_string(),
        codec_explicit: true,
        preference: preference.to_string(),
    }
}

fn save_profile(profile: &EncodeProfile) -> R<()> {
    fs::write(profile_path(), format!("{} {}\n", profile.codec, profile.preference)).s()?;
    Ok(())
}

fn configured_replay_retention_ms(
    limits: &crate::settings_registry::SettingsRegistry,
) -> R<(u64, crate::settings_registry::Origin)> {
    use crate::settings_registry::Origin;
    let (ms_val, ms_origin) = limits
        .get_with_origin("replay.retention_ms")
        .map_err(|e| format!("replay.retention_ms: {e}"))?;
    let (sec_val, sec_origin) = limits
        .get_with_origin("replay.retention_seconds")
        .map_err(|e| format!("replay.retention_seconds: {e}"))?;
    let ms = u64::try_from(
        ms_val
            .as_int()
            .ok_or_else(|| "replay.retention_ms: expected a whole number".to_owned())?,
    )
    .map_err(|_| "replay.retention_ms: expected a whole number".to_owned())?;
    let secs = u64::try_from(
        sec_val
            .as_int()
            .ok_or_else(|| "replay.retention_seconds: expected a whole number".to_owned())?,
    )
    .map_err(|_| "replay.retention_seconds: expected a whole number".to_owned())?;
    let secs_ms = secs
        .checked_mul(1000)
        .ok_or_else(|| "replay.retention_seconds: overflows milliseconds".to_owned())?;
    if ms_origin == Origin::BuiltInDefault && sec_origin != Origin::BuiltInDefault {
        Ok((secs_ms, sec_origin))
    } else {
        Ok((ms, ms_origin))
    }
}

fn configured_replay_budget_bytes(
    limits: &crate::settings_registry::SettingsRegistry,
) -> R<(u64, crate::settings_registry::Origin)> {
    let (budget_val, origin) = limits
        .get_with_origin("replay.budget_bytes")
        .map_err(|e| format!("replay.budget_bytes: {e}"))?;
    let budget = u64::try_from(
        budget_val
            .as_int()
            .ok_or_else(|| "replay.budget_bytes: expected a whole number".to_owned())?,
    )
    .map_err(|_| "replay.budget_bytes: expected a whole number".to_owned())?;
    Ok((budget, origin))
}

fn replay_mode_for(mode: &str) -> CaptureMode {
    if mode.eq_ignore_ascii_case("standard") || mode.eq_ignore_ascii_case("basic") {
        CaptureMode::Standard
    } else {
        CaptureMode::Professional
    }
}

impl StudioState {
    fn transition_settings(&self) -> R<crate::settings_registry::SettingsRegistry> {
        let mut settings = self.limits.clone();
        settings.set_session("video.transition_kind", crate::settings_registry::SettingValue::Text(self.transition.clone()))
            .map_err(|e| e.to_string())?;
        Ok(settings)
    }

    /// Keep channel numbers and labels fixed until the active file closes.
    /// Refreshes of unrelated settings must not reset a live fader.
    fn sync_application_inputs(&mut self, limits: &crate::settings_registry::SettingsRegistry) -> R<()> {
        if self.capture_running() || self.stream_running() {
            return Ok(());
        }
        let inputs = disc_library::studio_audio_mixer::application_inputs(
            &limits.get_text("capture.app_audio_inputs").map_err(|e| e.to_string())?,
        )?;
        if inputs == self.application_inputs {
            return Ok(());
        }
        let mut control = self.control.lock().map_err(|_| "Capture control lock failed")?;
        // Scene faders move when the number of applications changes: without
        // application inputs, tracks 1..=3 are Program Mix, Microphone and
        // Desktop and scene sources start at FIRST_SCENE_SOURCE_TRACK_ID (4);
        // with N applications, tracks 3..3+N are the application feeds and
        // scene sources start at 3 + N.
        let old_first = if self.application_inputs.is_empty() {
            crate::screen_capture::studio::recorder::FIRST_SCENE_SOURCE_TRACK_ID
        } else {
            3 + self.application_inputs.len() as u64
        };
        let new_first = if inputs.is_empty() {
            crate::screen_capture::studio::recorder::FIRST_SCENE_SOURCE_TRACK_ID
        } else {
            3 + inputs.len() as u64
        };
        let previous = self.audio.split_off(&old_first);
        self.audio.retain(|&id, _| id < 3);
        for (i, input) in inputs.iter().enumerate() {
            self.audio.insert(i as u64 + 3, AudioTrackState {
                muted: input.mute,
                gain_db: input.gain_db,
                solo: input.solo,
                balance: input.balance,
                pan_law: input.pan_law,
                mono_downmix: input.mono_downmix,
                sync_offset_ms: input.sync_offset_ms,
                smoothing_ms: limits
                    .get_float("audio.transition_smoothing_ms")
                    .unwrap_or(10.0)
                    .max(0.0),
            });
        }
        for (id, state) in previous {
            if let Some(new_id) = (id - old_first).checked_add(new_first) {
                self.audio.insert(new_id, state);
            }
        }
        control.tracks = self.audio.iter().map(|(&id, s)| (id, (s.muted, s.gain_db))).collect();
        control.solo_tracks = self.audio.iter().filter_map(|(&id, s)| s.solo.then_some(id)).collect();
        control.track_balance = self
            .audio
            .iter()
            .map(|(&id, s)| (id, s.to_balance_sync()))
            .collect();
        self.application_inputs = inputs;
        Ok(())
    }

    /// Mixer input labels starting at track 2 (track 1 is always Program Mix).
    /// Matches the recorder's mixer track ID space in every configuration:
    /// - No application inputs: track 2 = Microphone, track 3 = Desktop,
    ///   tracks 4+ = scene audio sources (`FIRST_SCENE_SOURCE_TRACK_ID = 4`).
    /// - With N application inputs: track 2 = Microphone, tracks 3..3+N =
    ///   application labels, tracks 3+N.. = scene audio sources.
    fn mixer_sources(&self) -> Vec<String> {
        let mut names = vec!["Microphone".to_owned()];
        if self.application_inputs.is_empty() {
            names.push("Desktop".to_owned());
        } else {
            names.extend(self.application_inputs.iter().map(|a| a.label.clone()));
        }
        if let Ok(scenes) = &self.scenes {
            names.extend(crate::screen_capture::studio::recorder::audio_sources(scenes));
        }
        names
    }

    fn scene_stamp() -> Option<(std::time::SystemTime, u64)> {
        let metadata = fs::metadata(SceneSet::path()).ok()?;
        Some((metadata.modified().ok()?, metadata.len()))
    }

    // Explicit collection switches and settings polling can observe the same
    // write in either order. Publish on the first actual scene change only.
    fn reload_scene_set(&mut self, stamp: Option<(std::time::SystemTime, u64)>) {
        let next = SceneSet::load_or_default();
        self.scene_stamp = stamp;
        if next == self.scenes {
            return;
        }
        self.scenes = next;
        let Ok(scenes) = &self.scenes else { return };
        if self.preview_scene.as_ref().is_some_and(|name| find_scene(scenes, name).is_none()) {
            self.preview_scene = None;
        }
        let count = self.source_count();
        for running in self.capture.iter_mut().chain(self.stream.iter_mut()) {
            running.audio_source_count = count;
        }
        let mut ctrl = self.control.lock().unwrap_or_else(|p| p.into_inner());
        ctrl.camera.set_preview_scene(self.preview_scene.clone());
        ctrl.publish_scenes(scenes, None);
    }

    fn scene_set(&self) -> R<&SceneSet> {
        self.scenes.as_ref().map_err(Clone::clone)
    }

    fn scene_set_mut(&mut self) -> R<&mut SceneSet> {
        self.scenes.as_mut().map_err(|error| error.clone())
    }

    fn source_count(&self) -> usize {
        self.scenes.as_ref().map_or(0, |set| {
            crate::screen_capture::studio::recorder::audio_sources(set).len()
        })
    }

    fn capture_running(&self) -> bool {
        self.capture.as_ref().is_some_and(|c| !c.handle.finished())
    }

    fn stream_running(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| !s.handle.finished())
    }

    fn replay_policy(&self) -> crate::memory_budget::BudgetPolicy {
        match self.replay_resource_mode {
            Some(mode) => crate::memory_budget::system_policy_for(mode),
            None => crate::memory_budget::shared_system_policy(),
        }
    }

    fn tray_tap_stats(&self) -> crate::capture_tray_replay::ReplayTapStats {
        self.tray_drainer
            .as_ref()
            .map(crate::capture_tray_replay::ReplayTapDrainer::stats)
            .unwrap_or_default()
    }

    fn sync_replay_budget(&mut self) {
        // The ring's byte budget starts from the user's saved
        // replay.budget_bytes and is then bounded by the memory budget policy.
        let target_budget = crate::memory_budget::capture_ring_budget(
            &self.replay_policy(),
            self.configured_replay_budget_bytes.0,
        );
        if self.replay_config.budget_bytes() != target_budget {
            if let Ok(config) = ReplayConfig::new(
                self.replay_config.mode(),
                self.replay_config.retention_ms(),
                target_budget,
            ) {
                // Reconfigure in place so retained packets, timeline anchor,
                // and any waiting decoder configuration (`pending_config`) are preserved.
                self.replay
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .reconfigure(config);
                self.replay_config = config;
            }
        }
        if let Ok(mut tray) = self.tray_replay.lock() {
            let _ = tray.set_budget_bytes(self.replay_config.budget_bytes());
        }
        if let Some(drainer) = self.tray_drainer.as_ref() {
            drainer.set_budget_bytes(self.replay_config.budget_bytes());
        }
    }

    fn load(limits: crate::settings_registry::SettingsRegistry) -> R<Self> {
        crate::engine_cli::sync_memory_budget_settings()?;
        crate::engine_cli::sync_hardware_decode_settings()?;
        // The replay ring is seeded from the saved replay settings and the
        // active capture mode: these are the product's readers for the window,
        // the memory budget, and the Basic/Professional mode. The shared
        // memory budget policy still bounds the ring's byte budget.
        let configured_replay_retention_ms = configured_replay_retention_ms(&limits)?;
        let configured_replay_budget_bytes = configured_replay_budget_bytes(&limits)?;
        let mut mode = limits.mode().key().to_owned();
        let budget = crate::memory_budget::capture_ring_budget(
            &crate::memory_budget::shared_system_policy(),
            configured_replay_budget_bytes.0,
        );
        let config = ReplayConfig::new(
            replay_mode_for(&mode),
            configured_replay_retention_ms.0,
            budget,
        )
        .map_err(|e| e.to_string())?;
        let track_count = limits.get_int("studio.audio_tracks").unwrap() as u64;
        let mut settings = EngineSettings::load();
        let mut profile = load_profile();
        let mut transition = limits
            .get_text("video.transition_kind")
            .unwrap_or_else(|_| "fade".to_owned());
        let mut selected_playbook = None;
        let mut pad_grid = (3usize, 5usize);
        let mut replay_config = config;
        let (widget_val, origin) = limits
            .get_with_origin("capture_studio_widgets")
            .map_err(|e| e.to_string())?;
        if origin != crate::settings_registry::Origin::BuiltInDefault {
            let raw = widget_val
                .as_text()
                .ok_or_else(|| "studio.json: capture_studio_widgets: expected text".to_owned())?;
            let doc: V = serde_json::from_str(raw)
                .map_err(|e| format!("studio.json: capture_studio_widgets: {e}"))?;
            let (studio_widget, pad_widget) =
                crate::capture_studio_widgets::validate_persisted_document(&doc)
                    .map_err(|e| format!("studio.json: capture_studio_widgets: {e}"))?;
            settings.studio.fps = studio_widget.frame_rate();
            settings.basic.fps = studio_widget.frame_rate();
            if let Ok(kbps) = u32::try_from(studio_widget.bitrate_kbps()) {
                settings.studio.video_bitrate_kbps = kbps;
                settings.basic.video_bitrate_kbps = kbps;
            }
            let codec = studio_widget.codec().label().to_owned();
            settings.studio.video_codec = codec.clone();
            settings.studio.video_codec_explicit = true;
            settings.basic.video_codec = codec.clone();
            settings.basic.video_codec_explicit = true;
            if !profile_path().exists() {
                profile.codec = codec;
                profile.codec_explicit = true;
            }
            let timing = if studio_widget.constant_frame_rate() {
                "cfr"
            } else {
                "vfr"
            };
            settings.studio.timing = timing.to_owned();
            settings.basic.timing = timing.to_owned();
            if studio_widget.multi_track_audio() {
                let two = vec![
                    crate::screen_capture::config::default_audio_track(),
                    crate::screen_capture::config::default_audio_track(),
                ];
                settings.studio.audio_tracks = two.clone();
                settings.basic.audio_tracks = two;
            }
            if limits.get_with_origin("video.transition_kind").is_ok_and(|(_, o)| o == crate::settings_registry::Origin::BuiltInDefault) {
                transition = studio_widget.transition().label().to_owned();
            }
            // Keep `limits.mode()` (`capture.mode` in `studio.json`) authoritative
            // over any older cached widget snapshot.
            mode = limits.mode().key().to_owned();
            let replay_mode = replay_mode_for(&mode);
            if let Ok(cfg) = ReplayConfig::new(
                replay_mode,
                replay_config.retention_ms(),
                replay_config.budget_bytes(),
            ) {
                replay_config = cfg;
            }
            selected_playbook = pad_widget.selected_playbook().map(str::to_owned);
            pad_grid = pad_widget.grid_size();
        }
        crate::screen_capture::settings::apply_studio(&mut settings, &limits)?;
        if let Ok((crate::settings_registry::SettingValue::Text(v), origin)) =
            limits.get_with_origin("output.video_encoder")
        {
            if matches!(
                origin,
                crate::settings_registry::Origin::UserOverride
                    | crate::settings_registry::Origin::Profile
                    | crate::settings_registry::Origin::CliOrServeSession
            ) {
                let trimmed = v.trim();
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                    profile.codec = settings.studio.video_codec.clone();
                    profile.codec_explicit = false;
                } else {
                    profile.codec = trimmed.to_owned();
                    profile.codec_explicit = true;
                }
            } else if !profile.codec_explicit {
                profile.codec = settings.studio.video_codec.clone();
            }
        } else if !profile.codec_explicit {
            profile.codec = settings.studio.video_codec.clone();
        }
        let control = Arc::new(Mutex::new(
            crate::screen_capture::studio::recorder::LiveCaptureControl::default(),
        ));
        {
            let vcam_source = limits
                .get_text("output.virtual_camera_source")
                .unwrap_or_else(|_| "program".to_owned());
            let vcam_scene = limits
                .get_text("output.virtual_camera_scene")
                .unwrap_or_default();
            let feed = crate::program_camera::FeedSource::from_settings(&vcam_source, &vcam_scene);
            control
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .camera
                .set_feed_source(feed, None);
        }
        let profile_file = default_hotkey_profile_path(&limits);
        let (hotkeys, hotkey_profile_path) = if profile_file.is_file() {
            match crate::hotkey_macros::Engine::load(&profile_file) {
                Ok(engine) => (Some(engine), Some(profile_file)),
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        };
        let auto_rules = limits.get_bool("hotkeys.auto_scene_rules").unwrap_or(true);
        sync_auto_switcher(&control, hotkeys.as_ref(), auto_rules);
        let mut tray_replay =
            crate::capture_tray_replay::TrayReplayController::new(replay_config.mode());
        let _ = tray_replay.set_retention(replay_config.retention_ms());
        let _ = tray_replay.set_budget_bytes(replay_config.budget_bytes());
        let configured_dir = limits
            .get_text("output.replay_directory")
            .unwrap_or_default();
        tray_replay.set_save_directory(replay_output_directory(
            None,
            &configured_dir,
            &home().join("replay-clips"),
        ));
        control.lock().unwrap_or_else(|p| p.into_inner()).selected_transition = transition.clone();
        let mut state = Self {
            scene_stamp: Self::scene_stamp(),
            scenes: SceneSet::load_or_default(),
            settings,
            capture: None,
            stream: None,
            pending_stream: None,
            audio: Default::default(),
            application_inputs: Vec::new(),
            track_count,
            limits,
            profile,
            transition,
            mode,
            selected_playbook,
            pad_grid,
            replay_resource_mode: None,
            configured_replay_retention_ms,
            configured_replay_budget_bytes,
            replay_config,
            replay: Arc::new(Mutex::new(ReplayBuffer::new(replay_config))),
            tray_replay: Arc::new(Mutex::new(tray_replay)),
            tray_drainer: None,
            control,
            preview_scene: None,
            hotkeys,
            hotkey_profile_path,
            events: std::collections::VecDeque::new(),
            next_seq: 1,
            next_capture_id: 0,
        };
        state.sync_application_inputs(&state.limits.clone())?;
        if state.track_count == 0
            || !state.application_inputs.is_empty()
            || state.source_count() > 0
        {
            state.track_count = state.track_count.max(1 + state.mixer_sources().len() as u64);
        }
        Ok(state)
    }

    fn alloc_capture_id(&mut self) -> u64 {
        self.next_capture_id = self.next_capture_id.saturating_add(1);
        self.next_capture_id
    }
}

/// The capture studio behind the RPC surface: one bounded state, every
/// command logged, no command starting an external program.
struct Studio {
    state: Mutex<Option<StudioState>>,
    auto_evaluating: AtomicBool,
    macro_depth: std::sync::atomic::AtomicUsize,
    deferred_events: Mutex<Vec<StudioEvent>>,
}

impl Default for Studio {
    fn default() -> Self {
        Self {
            state: Mutex::new(None),
            auto_evaluating: AtomicBool::new(false),
            macro_depth: std::sync::atomic::AtomicUsize::new(0),
            deferred_events: Mutex::new(Vec::new()),
        }
    }
}

/// The studio behind the request surface drives the control surface the
/// same way it drives a keystroke.
impl disc_library::midi_control::StudioActions for Studio {
    fn run(
        &self,
        operation: &crate::hotkey_macros::Operation,
        context: &V,
    ) -> Result<V, String> {
        self.run_surface_action(operation, context)
    }
}

/// A name safe to use as a file name: letters, digits, dashes and underscores.
fn sanitize_name(name: &str) -> R<String> {
    if name.is_empty()
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("The name may carry letters, digits, dashes and underscores only".into());
    }
    Ok(name.to_string())
}

/// Resolve the directory a replay clip saves into: an explicit request path
/// wins, then the `output.replay_directory` setting, then the product default.
fn replay_output_directory(requested: Option<&str>, configured: &str, default: &Path) -> PathBuf {
    let chosen = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let configured = configured.trim();
            (!configured.is_empty()).then_some(configured)
        });
    chosen.map(PathBuf::from).unwrap_or_else(|| default.to_path_buf())
}

/// The container extension one replay clip saves into. An explicit request
/// value wins and is validated strictly; otherwise a replay-compatible
/// `output.container` setting (`mp4`, `mkv`, `mov`) is honored, falling back
/// to the default ISO BMFF `mp4`.
fn replay_container_extension(requested: Option<&str>, configured: Option<&str>) -> R<String> {
    if let Some(explicit) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        let value = explicit.to_ascii_lowercase();
        return match value.as_str() {
            "mp4" | "mkv" | "mov" => Ok(value),
            other => Err(format!(
                "The replay container '{other}' is not supported. It accepts mp4, mkv or mov"
            )),
        };
    }
    if let Some(default_container) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        let value = default_container.to_ascii_lowercase();
        if matches!(value.as_str(), "mp4" | "mkv" | "mov") {
            return Ok(value);
        }
    }
    Ok("mp4".to_owned())
}

/// Render one replay clip file name from a `{token}` pattern. The product
/// tokens are `name`, `prefix`, `date`, `time` and `timestamp`; an unknown
/// token is refused so a typo surfaces as a failure instead of a literal brace
/// group inside the file name.
fn format_replay_clip_name(
    pattern: &str,
    name: Option<&str>,
    prefix: &str,
    now: u64,
) -> R<String> {
    let seconds = i64::try_from(now / 1000).unwrap_or(i64::MAX);
    let (year, month, day, hour, minute, second) = civil_utc_components(seconds);
    let prefix = prefix.trim();
    let prefix = if prefix.is_empty() { "Replay" } else { prefix };
    let mut rendered = String::with_capacity(pattern.len());
    let mut rest = pattern;
    while let Some(open) = rest.find('{') {
        rendered.push_str(&rest[..open]);
        let tail = &rest[open + 1..];
        let close = tail.find('}').ok_or_else(|| {
            format!("The replay name pattern '{pattern}' carries an unclosed token")
        })?;
        let replacement = match &tail[..close] {
            "name" => match name {
                Some(name) => sanitize_name(name)?,
                None => "Replay".to_owned(),
            },
            "prefix" => prefix.to_owned(),
            "date" => format!("{year:04}-{month:02}-{day:02}"),
            "time" => format!("{hour:02}-{minute:02}-{second:02}"),
            "timestamp" => now.to_string(),
            other => {
                return Err(format!(
                    "The replay name pattern carries an unknown token '{{{other}}}'. It accepts name, prefix, date, time or timestamp"
                ));
            }
        };
        rendered.push_str(&replacement);
        rest = &tail[close + 1..];
    }
    rendered.push_str(rest);
    let safe: String = rendered
        .trim()
        .trim_matches('.')
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect();
    if safe.is_empty() {
        return Err("The replay name pattern renders an empty clip name".into());
    }
    Ok(safe)
}

/// Generate a six-letter lowercase collision disambiguator containing only
/// safe letters (no digits, no `a`/`A`, no `v`/`V`) so staging and same-name
/// saves are unique without sequence numbers or prohibited patterns.
fn non_sequential_replay_tag(salt: u64) -> String {
    const ALPHABET: &[u8] = b"bcdfghjkmnpqrstwxyz";
    static MIX: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let prev = MIX.fetch_add(0xBF58_476D_1CE4_E5B9, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or_else(|_| now_ms());
    let mut state = nanos
        ^ prev.rotate_left(19)
        ^ u64::from(std::process::id()).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let mut tag = String::with_capacity(6);
    for _ in 0..6 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        tag.push(ALPHABET[(z as usize) % ALPHABET.len()] as char);
    }
    tag
}

/// RAII cleanup guard for a sibling replay staging file. Removes the staging
/// file on drop unless explicitly disarmed after atomic publication; never
/// touches any final destination path.
struct ReplayStagingGuard {
    path: PathBuf,
    armed: bool,
}

impl ReplayStagingGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ReplayStagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn replay_parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Create a unique sibling staging file in `parent` using `create_new(true)`,
/// preserving `.{extension}` so container writers that inspect the extension
/// (such as QuickTime `.mov` branding) keep identical container metadata.
fn create_replay_staging_file(
    parent: &Path,
    label: &str,
    extension: &str,
) -> std::io::Result<(fs::File, ReplayStagingGuard)> {
    static STAGING_SALT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let clean_label: String = label
        .trim_start_matches('.')
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(48)
        .collect();
    let prefix = if clean_label.is_empty() {
        "replay"
    } else {
        clean_label.as_str()
    };
    for attempt in 0..32u64 {
        let salt = STAGING_SALT
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(31)
            .wrapping_add(attempt);
        let nonce = non_sequential_replay_tag(salt);
        let candidate = parent.join(format!(".{prefix}.{nonce}.staging.{extension}"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, ReplayStagingGuard::new(candidate))),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "Could not allocate a unique replay staging file in {}",
            parent.display()
        ),
    ))
}

fn sync_staged_replay_file(path: &Path) -> std::io::Result<()> {
    let file = fs::OpenOptions::new().write(true).open(path)?;
    file.sync_data()
}

fn refuse_existing_replay_target(path: &Path) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => Err(format!(
            "Cannot save replay clip: target {} is a directory",
            path.display()
        )),
        Ok(_) => Err(format!(
            "Cannot save replay clip: target {} already exists",
            path.display()
        )),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "Cannot inspect replay target {}: {err}",
            path.display()
        )),
    }
}

/// Publish a completed sibling staging file to `destination` atomically
/// without replacing an existing file and without ever writing directly into
/// `destination`.
///
/// Uses the platform's atomic no-replace move (`renameat2(RENAME_NOREPLACE)` on
/// Linux, `MoveFileW` on Windows, `renamex_np(RENAME_EXCL)` on macOS), falling
/// back to atomic `hard_link` plus staging unlink only when the kernel or
/// filesystem reports `ErrorKind::Unsupported`.
fn publish_replay_staged_with<M, L>(
    staging: &mut ReplayStagingGuard,
    destination: &Path,
    try_atomic_move: M,
    try_hard_link: L,
) -> std::io::Result<()>
where
    M: FnOnce(&Path, &Path) -> std::io::Result<()>,
    L: FnOnce(&Path, &Path) -> std::io::Result<()>,
{
    match try_atomic_move(staging.path(), destination) {
        Ok(()) => {
            staging.disarm();
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(err),
        Err(err) if err.kind() == std::io::ErrorKind::Unsupported => {
            try_hard_link(staging.path(), destination)?;
            let _ = fs::remove_file(staging.path());
            staging.disarm();
            Ok(())
        }
        Err(err) => Err(err),
    }
}

fn publish_replay_staged(
    staging: &mut ReplayStagingGuard,
    destination: &Path,
) -> std::io::Result<()> {
    publish_replay_staged_with(
        staging,
        destination,
        disc_os_ffi::fs::atomic_move_no_replace,
        |src, dst| fs::hard_link(src, dst),
    )
}

/// Choose a free file name for one replay clip: the plain name while it is
/// free on attempt 0, then a non-sequential collision tag so a repeated or
/// concurrent save never replaces an existing clip and never appends sequence
/// numbers.
fn unique_replay_output_attempt(
    dir: &Path,
    stem: &str,
    extension: &str,
    attempt: u64,
) -> R<PathBuf> {
    if attempt == 0 {
        let candidate = dir.join(format!("{stem}.{extension}"));
        if !candidate.try_exists().s()? {
            return Ok(candidate);
        }
    }
    for retry in 0..128u64 {
        let tag = non_sequential_replay_tag(attempt.wrapping_mul(257).wrapping_add(retry + 1));
        let next = dir.join(format!("{stem}-{tag}.{extension}"));
        if !next.try_exists().s()? {
            return Ok(next);
        }
    }
    Err(format!(
        "Could not allocate a unique replay clip path for '{stem}.{extension}'"
    ))
}

/// Atomically publish a completed sibling staging file to the first free
/// destination under `dir`, retrying with a fresh non-sequential tag if a
/// concurrent writer claims a candidate name first.
fn publish_unique_replay_with<M, L>(
    staging: &mut ReplayStagingGuard,
    dir: &Path,
    stem: &str,
    extension: &str,
    mut try_atomic_move: M,
    mut try_hard_link: L,
) -> R<PathBuf>
where
    M: FnMut(&Path, &Path) -> std::io::Result<()>,
    L: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    for attempt in 0..64u64 {
        let candidate = unique_replay_output_attempt(dir, stem, extension, attempt)?;
        match publish_replay_staged_with(
            staging,
            &candidate,
            |src, dst| try_atomic_move(src, dst),
            |src, dst| try_hard_link(src, dst),
        ) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "Cannot publish replay clip to {}: {err}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "Could not publish a unique replay clip for '{stem}.{extension}' in {}",
        dir.display()
    ))
}

fn publish_unique_replay(
    staging: &mut ReplayStagingGuard,
    dir: &Path,
    stem: &str,
    extension: &str,
) -> R<PathBuf> {
    publish_unique_replay_with(
        staging,
        dir,
        stem,
        extension,
        disc_os_ffi::fs::atomic_move_no_replace,
        |src, dst| fs::hard_link(src, dst),
    )
}

/// One encoded replay video sample with its capture timestamp.
struct ReplayVideoSample {
    pts_ms: u64,
    keyframe: bool,
    bytes: Vec<u8>,
}

/// One encoded replay audio track with capture-referenced AAC frames.
struct ReplayAudioTrack {
    label: String,
    language: [u8; 3],
    sample_rate: u64,
    channels: u8,
    configuration: [u8; 2],
    first_pts_ms: Option<u64>,
    frames: Vec<(u64, Vec<u8>)>,
}

fn replay_audio_track_start_ms(track: &ReplayAudioTrack, video_fallback_pts: u64) -> Option<u64> {
    let base = track.first_pts_ms.unwrap_or(video_fallback_pts);
    track
        .frames
        .iter()
        .map(|(pts_us, _)| base.saturating_add((pts_us.saturating_add(500)) / 1000))
        .min()
}

fn replay_origin_ms(
    video: &[ReplayVideoSample],
    audio: &std::collections::BTreeMap<u32, ReplayAudioTrack>,
) -> u64 {
    let video_fallback_pts = video.first().map(|s| s.pts_ms).unwrap_or(0);
    let min_video_pts = video.iter().map(|sample| sample.pts_ms).min();
    let min_audio_pts = audio
        .values()
        .filter_map(|track| replay_audio_track_start_ms(track, video_fallback_pts))
        .min();
    match (min_video_pts, min_audio_pts) {
        (Some(v), Some(a)) => v.min(a),
        (Some(v), None) => v,
        (None, Some(a)) => a,
        (None, None) => 0,
    }
}

/// Encode one collected replay flush as verified playback-only Matroska bytes
/// and write/sync them into an already-created private sibling staging file.
fn write_replay_mkv_to_file(
    mut file: fs::File,
    width: u32,
    height: u32,
    fps: u32,
    nominal_frame_ms: u64,
    video_config: &[u8],
    video: Vec<ReplayVideoSample>,
    audio: std::collections::BTreeMap<u32, ReplayAudioTrack>,
) -> R<()> {
    use crate::media_pipeline::mkv::{MkvAudioTrack, MkvPacket, MkvVideoTrack, encode_mkv_bytes};
    use std::io::Write;
    let video_fallback_pts = video.first().map(|s| s.pts_ms).unwrap_or(0);
    let origin_ms = replay_origin_ms(&video, &audio);
    let tail_video_dur = nominal_frame_ms.max(1);
    let video_pts: Vec<u64> = video.iter().map(|s| s.pts_ms).collect();
    let video_packets: Vec<MkvPacket> = video
        .into_iter()
        .enumerate()
        .map(|(idx, sample)| {
            let duration_ms = match video_pts.get(idx + 1) {
                Some(&next) => next.saturating_sub(sample.pts_ms).max(1),
                None => tail_video_dur,
            };
            MkvPacket {
                timestamp_ms: sample.pts_ms.saturating_sub(origin_ms),
                duration_ms,
                keyframe: sample.keyframe,
                data: sample.bytes,
            }
        })
        .collect();
    let video_track = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        codec_private: video_config.to_vec(),
        width,
        height,
        fps: (fps, 1),
        packets: video_packets,
    };
    let audio_tracks: Vec<MkvAudioTrack> = audio
        .into_values()
        .enumerate()
        .map(|(track_idx, track)| {
            let rate = track.sample_rate.max(1);
            let base = track.first_pts_ms.unwrap_or(video_fallback_pts);
            let tail_audio_dur = ((1024u64 * 1000).saturating_add(rate / 2) / rate).max(1);
            let abs_times: Vec<u64> = track
                .frames
                .iter()
                .map(|(pts_us, _)| base.saturating_add((pts_us.saturating_add(500)) / 1000))
                .collect();
            let packets = track
                .frames
                .into_iter()
                .enumerate()
                .map(|(idx, (_, data))| {
                    let abs_ts = abs_times[idx];
                    let duration_ms = match abs_times.get(idx + 1) {
                        Some(&next_ts) => next_ts.saturating_sub(abs_ts).max(1),
                        None => tail_audio_dur,
                    };
                    MkvPacket {
                        timestamp_ms: abs_ts.saturating_sub(origin_ms),
                        duration_ms,
                        keyframe: true,
                        data,
                    }
                })
                .collect();
            MkvAudioTrack {
                codec_id: "A_AAC".to_owned(),
                codec_private: track.configuration.to_vec(),
                sample_rate: rate as u32,
                channels: track.channels as usize,
                bit_depth: 16,
                language: track.language,
                name: track.label,
                default_track: track_idx == 0,
                codec_delay_ns: 0,
                packets,
            }
        })
        .collect();
    let file_bytes = encode_mkv_bytes(Some(&video_track), &audio_tracks)
        .map_err(|error| format!("Cannot write the replay MKV: {error}"))?;
    file.write_all(&file_bytes)
        .and_then(|_| file.flush())
        .and_then(|_| file.sync_data())
        .map_err(|error| format!("Cannot write the replay MKV staging file: {error}"))
}

/// Package one collected replay flush as an MKV via sibling staging and atomic
/// no-replace publication. Every track is rebased to epoch origin 0 by
/// subtracting the earliest presentation timestamp across all selected video
/// and audio tracks (preserving A/V sync offset), and every packet receives an
/// accurate per-frame duration derived from consecutive presentation
/// timestamps. Never writes directly into `path` and never replaces an
/// existing file.
#[allow(dead_code)]
fn write_replay_mkv(
    path: &Path,
    width: u32,
    height: u32,
    fps: u32,
    nominal_frame_ms: u64,
    video_config: &[u8],
    video: Vec<ReplayVideoSample>,
    audio: std::collections::BTreeMap<u32, ReplayAudioTrack>,
) -> R<()> {
    refuse_existing_replay_target(path)?;
    let parent = replay_parent_dir(path);
    let label = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "replay".to_owned());
    let (file, mut staging) = create_replay_staging_file(parent, &label, "mkv")
        .map_err(|e| format!("Cannot create replay MKV staging file: {e}"))?;
    write_replay_mkv_to_file(
        file,
        width,
        height,
        fps,
        nominal_frame_ms,
        video_config,
        video,
        audio,
    )?;
    publish_replay_staged(&mut staging, path)
        .map_err(|e| format!("Cannot publish replay MKV to {}: {e}", path.display()))
}

/// Write one collected replay flush as an MP4 or MOV into an already-created
/// private sibling staging file (QuickTime brand is selected automatically by
/// `Mp4Writer` when `staging_path` carries a `.mov` extension).
fn write_replay_mp4_to_file(
    staging_path: &Path,
    file: fs::File,
    width: u32,
    height: u32,
    fps: u32,
    nominal_ms: u32,
    video_config: &[u8],
    video: &[ReplayVideoSample],
    audio: &std::collections::BTreeMap<u32, ReplayAudioTrack>,
    yolo: bool,
) -> R<()> {
    use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    let origin_ms = replay_origin_ms(video, audio);
    let video_fallback_pts = video.first().map(|s| s.pts_ms).unwrap_or(origin_ms);
    let video_delay_ms = video
        .first()
        .map_or(0, |s| s.pts_ms.saturating_sub(origin_ms));

    let mut writer =
        Mp4Writer::create_with_file(staging_path, file, width, height, fps, &Default::default(), &[])?;
    writer.set_yolo(yolo)?;
    writer.set_video_config(video_config.to_vec());
    writer.set_picture_rate(1000, nominal_ms)?;
    if video_delay_ms > 0 {
        writer.set_video_delay_ms(video_delay_ms)?;
    }

    let mut track_of: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for (tid, track) in audio.iter() {
        let index = writer.add_audio(AudioTrackSpec::aac(
            &track.label,
            track.language,
            track.sample_rate as u32,
            u16::from(track.channels),
            track.configuration,
        ));
        if let Some(audio_start_ms) = replay_audio_track_start_ms(track, video_fallback_pts) {
            let lead_ms = audio_start_ms.saturating_sub(origin_ms);
            if lead_ms > 0 {
                writer.set_audio_lead_ms(index, lead_ms);
            }
        }
        track_of.insert(*tid, index);
    }

    for sample in video {
        writer.write_video_sample(&sample.bytes, sample.keyframe)?;
    }
    for (tid, track) in audio.iter() {
        let index = track_of[tid];
        for frame in &track.frames {
            writer.set_audio_frame_samples(index, 1024);
            writer.write_audio_sample(index, &frame.1)?;
        }
    }

    let mut durations = video
        .windows(2)
        .map(|pair| {
            u32::try_from(pair[1].pts_ms.saturating_sub(pair[0].pts_ms).max(1))
                .map_err(|_| "Replay picture interval exceeds the media clock")
        })
        .collect::<Result<Vec<_>, _>>()?;
    durations.push(nominal_ms);
    writer.set_video_durations(&durations)?;
    writer.finish()?;
    sync_staged_replay_file(staging_path)
        .map_err(|e| format!("Cannot sync replay staging file {}: {e}", staging_path.display()))
}

/// Package one collected replay flush as an MP4 or MOV via sibling staging and
/// atomic no-replace publication. Never writes directly into `path` and never
/// replaces an existing file.
#[allow(dead_code)]
fn write_replay_mp4(
    path: &Path,
    width: u32,
    height: u32,
    fps: u32,
    nominal_ms: u32,
    video_config: &[u8],
    video: &[ReplayVideoSample],
    audio: &std::collections::BTreeMap<u32, ReplayAudioTrack>,
) -> R<()> {
    refuse_existing_replay_target(path)?;
    let parent = replay_parent_dir(path);
    let label = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "replay".to_owned());
    let extension = if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
    {
        "mov"
    } else {
        "mp4"
    };
    let (file, mut staging) = create_replay_staging_file(parent, &label, extension)
        .map_err(|e| format!("Cannot create replay staging file: {e}"))?;
    write_replay_mp4_to_file(
        staging.path(),
        file,
        width,
        height,
        fps,
        nominal_ms,
        video_config,
        video,
        audio,
        crate::memory_budget::shared_policy().mode.is_yolo(),
    )?;
    publish_replay_staged(&mut staging, path)
        .map_err(|e| format!("Cannot publish replay clip to {}: {e}", path.display()))
}

fn find_scene(scenes: &SceneSet, target: &str) -> Option<usize> {
    scenes.scenes.iter().position(|s| s.name == target)
}

fn validate_live_track_sync_budget(
    st: &StudioState,
    policy: &disc_library::memory_budget::BudgetPolicy,
    track: u64,
    sync_offset_ms: f64,
) -> R<()> {
    let sample_rate = st
        .limits
        .get_int("audio.sample_rate_hz")
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(48_000);
    let channels = match st.limits.get_text("audio.channels").ok().as_deref() {
        Some("mono") => 1,
        Some("surround_2_1") => 3,
        Some("surround_4_0") => 4,
        Some("surround_5_1") => 6,
        Some("surround_7_1") => 8,
        _ => 2,
    };
    let global_sync_ms = st.limits.get_int("audio.sync_offset_ms").unwrap_or(0) as f64;
    let master_track_ms = if track == 1 {
        sync_offset_ms
    } else {
        st.audio.get(&1).map_or(0.0, |s| s.sync_offset_ms)
    };
    let mut source_offsets: Vec<f64> = Vec::new();
    let mut saw_target = track == 1;
    for (&tid, state) in &st.audio {
        if tid <= 1 {
            continue;
        }
        if tid == track {
            source_offsets.push(sync_offset_ms);
            saw_target = true;
        } else {
            source_offsets.push(state.sync_offset_ms);
        }
    }
    if !saw_target {
        source_offsets.push(sync_offset_ms);
    }
    if source_offsets.iter().any(|&off| off < 0.0)
        && !source_offsets.iter().any(|&off| off >= 0.0)
    {
        source_offsets.push(0.0);
    }
    disc_library::studio_audio_mixer::validate_sync_delay_group_against_budget(
        &source_offsets,
        global_sync_ms + master_track_ms,
        sample_rate,
        channels,
        policy,
    )?;
    Ok(())
}

fn audio_track(st: &mut StudioState, track: u64) -> R<&mut AudioTrackState> {
    let configured = st.limits.get_int("studio.audio_tracks").map_err(|e| e.to_string())?;
    if track == 0 || (configured > 0 && track > st.track_count) {
        return Err(format!("The studio carries {} audio tracks numbered from 1", st.track_count));
    }
    if configured == 0 { st.track_count = st.track_count.max(track); }
    let default_smoothing = st
        .limits
        .get_float("audio.transition_smoothing_ms")
        .unwrap_or(10.0)
        .max(0.0);
    Ok(st.audio.entry(track).or_insert(AudioTrackState {
        smoothing_ms: default_smoothing,
        ..AudioTrackState::default()
    }))
}

fn scenes_json(scenes: &SceneSet) -> Vec<V> {
    scenes
        .scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            json!({
                "name": scene.name,
                "width": scene.width,
                "height": scene.height,
                "active": index == scenes.active,
                "transition_override": scene.transition_override,
                "layers": scene.layers.iter().map(|layer| json!({
                    "name": layer.name,
                    "source": layer.source.id,
                    "kind": layer.source.kind.name(),
                    "x": layer.transform.x,
                    "y": layer.transform.y,
                    "width": layer.transform.width,
                    "height": layer.transform.height,
                    "visible": layer.visible,
                })).collect::<Vec<_>>(),
            })
        })
        .collect()
}

fn audio_json(st: &StudioState, offset: u64) -> Vec<V> {
    let page = st.limits.get_int("studio.track_page").unwrap() as u64;
    let end = st.track_count.min(offset.saturating_add(page));
    let (levels, loudness) = st.control.lock()
        .map(|c| (c.track_levels.clone(), c.loudness_meters.clone()))
        .unwrap_or_default();
    let any_solo = st.audio.values().any(|s| s.solo);
    let sources = st.mixer_sources();
    (offset..end)
        .map(|index| {
            let track = index + 1;
            let state = st.audio.get(&track);
            let muted = state.is_some_and(|s| s.muted);
            let solo = state.is_some_and(|s| s.solo);
            let gain_db = state.map_or(0.0, |s| s.gain_db);
            let balance = state.map_or(0.0, |s| s.balance);
            let pan_law = state
                .map(|s| s.pan_law)
                .unwrap_or(disc_library::studio_audio_mixer::PanLaw::Balance);
            let mono_downmix = state.is_some_and(|s| s.mono_downmix);
            let sync_offset_ms = state.map_or(0.0, |s| s.sync_offset_ms);
            let smoothing_ms = state.map_or(10.0, |s| s.smoothing_ms);
            let (lvl, pk) = if muted || (any_solo && !solo && track >= 2) {
                (0.0f32, 0.0f32)
            } else {
                levels.get(&track).copied().unwrap_or((0.0, 0.0))
            };
            let loudness_reading = loudness.get(&track).cloned();
            json!({
                "track": track,
                "label": if track == 1 { Some("Program Mix") } else {
                    sources.get((track - 2) as usize).map(String::as_str)
                },
                "muted": muted,
                "solo": solo,
                "gain_db": gain_db,
                "balance": balance,
                "pan_law": pan_law.as_str(),
                "mono_downmix": mono_downmix,
                "sync_offset_ms": sync_offset_ms,
                "smoothing_ms": smoothing_ms,
                "level": lvl,
                "peak": pk,
                "loudness": loudness_reading.map(|reading| json!({
                    "active": !reading.bypass,
                    "bypass": reading.bypass,
                    "target_lufs": reading.target_lufs,
                    "input_lufs": reading.input_lufs,
                    "output_lufs": reading.output_lufs,
                    "input_peak_dbtp": reading.input_peak_dbtp,
                    "output_peak_dbtp": reading.output_peak_dbtp,
                    "render_context": reading.render_context,
                })),
            })
        })
        .collect()
}

fn drain_tray_replay(st: &mut StudioState) {
    if let Some(drainer) = st.tray_drainer.as_ref() {
        drainer.drain_now();
    }
}

fn tray_replay_json(st: &StudioState) -> V {
    let tap = st.tray_tap_stats();
    let tray = st.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
    let status = tray.status();
    let acct = *tray.accounting();
    let feed = match status.feed {
        crate::capture_tray_replay::FeedState::Running => "running",
        crate::capture_tray_replay::FeedState::Stopped => "stopped",
    };
    let tier = match status.tier {
        crate::capture_tray_replay::EncodeTier::Full => "full",
        crate::capture_tray_replay::EncodeTier::Reduced => "reduced",
        crate::capture_tray_replay::EncodeTier::Minimal => "minimal",
    };
    json!({
        "available": crate::capture_tray_replay::tray_available(),
        "shown": tray.tray_shown(),
        "mode": status.mode.label(),
        "feed": feed,
        "tier": tier,
        "retention_ms": status.retention_ms,
        "budget_bytes": status.window.budget_bytes,
        "tooltip": tray.tooltip(),
        "save_directory": tray.save_directory().map(|p| p.display().to_string()),
        "saves": status.saves,
        "tier_changes": status.tier_changes,
        "packet_count": status.window.packet_count,
        "resident_bytes": status.window.resident_bytes,
        "queued_packets": tap.queued_packets,
        "queued_observations": tap.queued_observations,
        "queued_bytes": tap.queued_bytes,
        "tap_budget_bytes": tap.budget_bytes,
        "tap_dropped_packets": tap.dropped_packets,
        "tap_dropped_observations": tap.dropped_observations,
        "span_ms": status.window.span_ms,
        "oldest_pts_ms": status.window.oldest_pts_ms,
        "newest_pts_ms": status.window.newest_pts_ms,
        "accounting": {
            "config_packets": acct.config_packets,
            "config_bytes": acct.config_bytes,
            "key_frames": acct.key_frames,
            "key_frame_bytes": acct.key_frame_bytes,
            "delta_frames": acct.delta_frames,
            "delta_frame_bytes": acct.delta_frame_bytes,
            "audio_blocks": acct.audio_blocks,
            "audio_bytes": acct.audio_bytes,
            "total_packets": acct.total_packets(),
            "total_bytes": acct.total_bytes(),
        },
        "last_save": tray.last_save().map(|saved| json!({
            "path": saved.path.display().to_string(),
            "packet_count": saved.clip.packet_count,
            "byte_count": saved.clip.byte_count,
            "video_packet_count": saved.clip.video_packet_count,
            "audio_packet_count": saved.clip.audio_packet_count,
            "starts_at_keyframe": saved.clip.starts_at_keyframe,
            "front_trimmed": saved.clip.front_trimmed,
        })),
        "last_error": tray.last_error().map(|e| e.to_string()),
    })
}

fn replay_json(st: &StudioState) -> V {
    let window = st.replay.lock().unwrap_or_else(|p| p.into_inner()).inspect();
    let (last_error, dropped_packets) = st
        .control
        .lock()
        .map(|ctrl| (ctrl.replay_error.clone(), ctrl.replay_dropped_packets))
        .unwrap_or((None, 0));
    json!({
        "mode": window.mode.label(),
        "resource_mode": st.replay_policy().mode.label(),
        "retention_ms": st.replay_config.retention_ms(),
        "retention_seconds": st.replay_config.retention_ms().div_ceil(1000),
        "budget_bytes": st.replay_config.budget_bytes(),
        "packet_count": window.packet_count,
        "resident_bytes": window.resident_bytes,
        "headroom": window.headroom,
        "oldest_pts_ms": window.oldest_pts_ms,
        "newest_pts_ms": window.newest_pts_ms,
        "span_ms": window.span_ms,
        "pending_configuration": window.pending_configuration,
        "dropped_packets": dropped_packets,
        "last_error": last_error,
    })
}

fn playbooks_json(dir: &Path, limit: usize) -> Vec<V> {
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".md") {
                names.push(json!({"name": name}));
            }
        }
    }
    names.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    if limit != 0 {
        names.truncate(limit);
    }
    names
}

fn has_template_placeholder(value: &str) -> bool {
    let bytes = value.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'.')
            {
                j += 1;
            }
            if j > start && j < bytes.len() && bytes[j] == b'}' {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn validate_studio_action_schema(action: &Action) -> R<()> {
    let find = |key: &str| {
        action
            .arguments
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    };
    let require_non_empty = |key: &str| -> R<&str> {
        find(key)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("line {}: command '{}' requires {key}", action.line, action.command))
    };
    let require_static_u64 = |key: &str, positive: bool| -> R<()> {
        let val = require_non_empty(key)?;
        if !has_template_placeholder(val) {
            let parsed = val.parse::<u64>().map_err(|_| {
                format!(
                    "line {}: '{}' argument {key}='{val}' must be a non-negative integer",
                    action.line, action.command
                )
            })?;
            if positive && parsed == 0 {
                return Err(format!(
                    "line {}: '{}' argument {key} must be at least 1",
                    action.line, action.command
                ));
            }
        }
        Ok(())
    };
    let check_allowed_keys = |allowed: &[&str]| -> R<()> {
        for (k, _) in &action.arguments {
            if !allowed.contains(&k.as_str()) {
                return Err(format!(
                    "line {}: '{}' does not accept argument '{k}'",
                    action.line, action.command
                ));
            }
        }
        Ok(())
    };

    match action.command.as_str() {
        "capture_start" => {
            check_allowed_keys(&["name", "scene", "ad_skip_enter_frames", "ad_skip_resume_frames"])?;
            if let Some(name) = find("name").filter(|n| !n.is_empty() && !has_template_placeholder(n)) {
                sanitize_name(name).map_err(|e| format!("line {}: {e}", action.line))?;
            }
            for key in ["ad_skip_enter_frames", "ad_skip_resume_frames"] {
                if let Some(val) = find(key).filter(|v| !v.is_empty() && !has_template_placeholder(v)) {
                    let n = val.parse::<u64>().map_err(|_| {
                        format!("line {}: 'capture_start' {key} must be a positive whole number", action.line)
                    })?;
                    if n == 0 {
                        return Err(format!(
                            "line {}: 'capture_start' {key} must be a positive whole number",
                            action.line
                        ));
                    }
                }
            }
            Ok(())
        }
        "capture_stop" | "stream_stop" | "rescan_sources" | "studio_export" | "studio_status" => {
            check_allowed_keys(&[])
        }
        "stream_start" | "stream_toggle" => check_allowed_keys(&["endpoint"]),
        "scene_switch" => {
            check_allowed_keys(&["scene", "transition", "duration_ms"])?;
            let _ = require_non_empty("scene")?;
            Ok(())
        }
        "scene_new" => {
            check_allowed_keys(&["name", "width", "height"])?;
            let name = require_non_empty("name")?;
            if !has_template_placeholder(name) {
                sanitize_name(name).map_err(|e| format!("line {}: {e}", action.line))?;
            }
            let w = find("width");
            let h = find("height");
            if w.is_some() != h.is_some() {
                return Err(format!(
                    "line {}: 'scene_new' requires both width and height or neither",
                    action.line
                ));
            }
            for key in ["width", "height"] {
                if let Some(val) = find(key).filter(|v| !has_template_placeholder(v)) {
                    let n = val.parse::<u64>().map_err(|_| {
                        format!("line {}: 'scene_new' {key} must be a positive even integer", action.line)
                    })?;
                    if n == 0 || n % 2 != 0 {
                        return Err(format!(
                            "line {}: 'scene_new' {key} must be a positive even integer",
                            action.line
                        ));
                    }
                }
            }
            Ok(())
        }
        "source_switch" => {
            check_allowed_keys(&["kind", "id", "layer", "scene"])?;
            let kind = require_non_empty("kind")?;
            if !has_template_placeholder(kind) && SourceKind::parse(kind).is_none() {
                return Err(format!(
                    "line {}: unknown source kind '{kind}'",
                    action.line
                ));
            }
            Ok(())
        }
        "set_mode" => {
            check_allowed_keys(&["mode"])?;
            let mode = require_non_empty("mode")?;
            if !has_template_placeholder(mode)
                && !matches!(mode, "standard" | "basic" | "professional")
            {
                return Err(format!("line {}: unknown studio mode '{mode}'", action.line));
            }
            Ok(())
        }
        "set_frame_rate" => {
            check_allowed_keys(&["frame_rate"])?;
            require_static_u64("frame_rate", true)
        }
        "set_bitrate_kbps" => {
            check_allowed_keys(&["bitrate_kbps"])?;
            require_static_u64("bitrate_kbps", true)
        }
        "set_constant_frame_rate" | "set_multi_track_audio" => {
            check_allowed_keys(&["on"])?;
            let on = require_non_empty("on")?;
            if !has_template_placeholder(on) && !matches!(on, "true" | "on" | "false" | "off") {
                return Err(format!(
                    "line {}: '{}' argument on='{on}' must be true or false",
                    action.line, action.command
                ));
            }
            Ok(())
        }
        "select_transition" => {
            check_allowed_keys(&["transition"])?;
            let tr = require_non_empty("transition")?;
            if !has_template_placeholder(tr)
                && crate::capture_studio_widgets::SceneTransition::parse(tr).is_none()
            {
                return Err(format!(
                    "line {}: unknown transition '{tr}'",
                    action.line
                ));
            }
            Ok(())
        }
        "audio_mute" => {
            check_allowed_keys(&["track", "mute"])?;
            require_static_u64("track", true)?;
            if let Some(m) = find("mute").filter(|v| !has_template_placeholder(v)) {
                if !matches!(m, "true" | "false") {
                    return Err(format!(
                        "line {}: 'audio_mute' mute='{m}' must be true or false",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "audio_solo" => {
            check_allowed_keys(&["track", "solo"])?;
            require_static_u64("track", true)?;
            if let Some(s) = find("solo").filter(|v| !has_template_placeholder(v)) {
                if !matches!(s, "true" | "false") {
                    return Err(format!(
                        "line {}: 'audio_solo' solo='{s}' must be true or false",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "audio_gain" => {
            check_allowed_keys(&["track", "gain_db"])?;
            require_static_u64("track", true)?;
            let gain = require_non_empty("gain_db")?;
            if !has_template_placeholder(gain) {
                let parsed = gain.parse::<f64>().map_err(|_| {
                    format!(
                        "line {}: 'audio_gain' gain_db='{gain}' must be a finite number",
                        action.line
                    )
                })?;
                if !parsed.is_finite() {
                    return Err(format!(
                        "line {}: 'audio_gain' gain_db must be finite",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "audio_balance" => {
            check_allowed_keys(&["track", "balance", "pan_law", "smoothing_ms"])?;
            require_static_u64("track", true)?;
            let bal = require_non_empty("balance")?;
            if !has_template_placeholder(bal) {
                let parsed = bal.parse::<f64>().map_err(|_| {
                    format!("line {}: 'audio_balance' balance='{bal}' must be a number", action.line)
                })?;
                if !parsed.is_finite() || !(-1.0..=1.0).contains(&parsed) {
                    return Err(format!(
                        "line {}: 'audio_balance' balance must be between -1.0 and 1.0",
                        action.line
                    ));
                }
            }
            if let Some(law) = find("pan_law").filter(|v| !has_template_placeholder(v)) {
                if disc_library::studio_audio_mixer::PanLaw::parse(law).is_none() {
                    return Err(format!(
                        "line {}: 'audio_balance' unknown pan_law '{law}'",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "audio_mono_downmix" => {
            check_allowed_keys(&["track", "mono_downmix", "smoothing_ms"])?;
            require_static_u64("track", true)?;
            if let Some(m) = find("mono_downmix").filter(|v| !has_template_placeholder(v)) {
                if !matches!(m, "true" | "false") {
                    return Err(format!(
                        "line {}: 'audio_mono_downmix' mono_downmix='{m}' must be true or false",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "audio_sync_offset" => {
            check_allowed_keys(&["track", "sync_offset_ms", "smoothing_ms"])?;
            require_static_u64("track", true)?;
            let offset = require_non_empty("sync_offset_ms")?;
            if !has_template_placeholder(offset) {
                let parsed = offset.parse::<f64>().map_err(|_| {
                    format!(
                        "line {}: 'audio_sync_offset' sync_offset_ms='{offset}' must be a finite number",
                        action.line
                    )
                })?;
                if !parsed.is_finite() {
                    return Err(format!(
                        "line {}: 'audio_sync_offset' sync_offset_ms must be finite",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "encode_profile" => {
            check_allowed_keys(&["codec", "preference"])?;
            let codec = require_non_empty("codec")?;
            if !has_template_placeholder(codec) {
                let lower = codec.to_ascii_lowercase();
                if !CODECS.contains(&lower.as_str()) {
                    return Err(format!(
                        "line {}: unknown codec '{codec}' (expected h264, hevc or av1)",
                        action.line
                    ));
                }
            }
            if let Some(pref) = find("preference").filter(|v| !has_template_placeholder(v)) {
                if !matches!(pref, "auto" | "software" | "hardware") {
                    return Err(format!(
                        "line {}: unknown encoder preference '{pref}'",
                        action.line
                    ));
                }
            }
            Ok(())
        }
        "replay_save" => {
            check_allowed_keys(&[
                "duration_seconds",
                "width",
                "height",
                "name",
                "source_wav",
                "resource_mode",
                "container",
                "output_dir",
                "name_pattern",
            ])?;
            require_static_u64("duration_seconds", true)?;
            if find("width").is_some() != find("height").is_some() {
                return Err(format!(
                    "line {}: 'replay_save' requires both width and height or neither",
                    action.line
                ));
            }
            Ok(())
        }
        "playbook_run" => {
            check_allowed_keys(&["name"])?;
            let _ = require_non_empty("name")?;
            Ok(())
        }
        "studio_events" => {
            check_allowed_keys(&["after", "limit"])?;
            for key in ["after", "limit"] {
                if let Some(val) = find(key).filter(|v| !has_template_placeholder(v)) {
                    val.parse::<u64>().map_err(|_| {
                        format!("line {}: 'studio_events' {key} must be an integer", action.line)
                    })?;
                }
            }
            Ok(())
        }
        other => Err(format!(
            "line {}: unknown studio command '{other}'",
            action.line
        )),
    }
}

fn playbook_has_heading(text: &str) -> bool {
    let mut in_fence = false;
    for raw in text.lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && trimmed.starts_with('#') && !trimmed.trim_start_matches('#').trim().is_empty() {
            return true;
        }
    }
    false
}

fn validate_studio_playbook(text: &str, pb: &Playbook) -> R<()> {
    if text.trim().is_empty() {
        return Err("the playbook file is empty".into());
    }
    if !playbook_has_heading(text)
        && pb.base_actions.is_empty()
        && pb.triggers.is_empty()
        && pb.variables.is_empty()
    {
        return Err("the playbook carries no heading, variables, triggers or actions".into());
    }
    for action in &pb.base_actions {
        validate_studio_action_schema(action)?;
    }
    for trigger in &pb.triggers {
        let label = trigger
            .name
            .as_deref()
            .unwrap_or("unnamed trigger");
        trigger
            .when
            .validate_condition()
            .map_err(|e| format!("line {} ({label}): {e}", trigger.line))?;
        if trigger.actions.is_empty() {
            return Err(format!(
                "line {}: trigger '{label}' has no action block",
                trigger.line
            ));
        }
        for action in &trigger.actions {
            validate_studio_action_schema(action)?;
        }
    }
    Ok(())
}

fn playbooks_detailed_json(
    dir: &Path,
    limit: usize,
    limits: &capture_playbooks::PlaybookLimits,
) -> Vec<V> {
    let mut files = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path.is_file() && name.ends_with(".md") {
                files.push((name, path));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    if limit != 0 {
        files.truncate(limit);
    }
    files
        .into_iter()
        .map(|(name, path)| {
            let stem = name.strip_suffix(".md").unwrap_or(&name).to_owned();
            match fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|text| {
                let pb = capture_playbooks::with_limits(limits, || Playbook::parse(&text))
                    .map_err(|e| e.to_string())?;
                validate_studio_playbook(&text, &pb)?;
                Ok(pb)
            }) {
                Ok(pb) => json!({
                    "name": name,
                    "stem": stem,
                    "title": pb.name,
                    "valid": true,
                    "triggers": pb.triggers.len(),
                    "base_actions": pb.base_actions.len(),
                    "variables": pb.variables.len(),
                }),
                Err(error) => json!({
                    "name": name,
                    "stem": stem,
                    "valid": false,
                    "error": error,
                }),
            }
        })
        .collect()
}

/// Recompute a clip receipt after trimming packets to the requested window.
fn rebuild_flushed_clip(
    mode: CaptureMode,
    packets: Vec<ReplayPacket>,
    requested_start_ms: u64,
    requested_end_ms: u64,
) -> FlushedClip {
    let start_ms = packets
        .iter()
        .find(|p| p.kind != PacketKind::Config)
        .or_else(|| packets.first())
        .map(|p| p.pts_ms)
        .unwrap_or(requested_start_ms);
    let end_ms = if packets.is_empty() {
        requested_end_ms
    } else {
        packets
            .iter()
            .map(|p| p.pts_ms)
            .max()
            .unwrap_or(requested_end_ms)
    };
    let duration_ms = if packets.is_empty() {
        0
    } else {
        end_ms.saturating_sub(start_ms)
    };
    let byte_count: u64 = packets.iter().map(|p| p.bytes.len() as u64).sum();
    let mut video_packet_count = 0u64;
    let mut audio_packet_count = 0u64;
    for packet in &packets {
        match packet.kind {
            PacketKind::Config => {}
            PacketKind::KeyFrame | PacketKind::DeltaFrame => video_packet_count += 1,
            PacketKind::Audio | PacketKind::AudioAux(_) => audio_packet_count += 1,
        }
    }
    let starts_at_keyframe = match packets
        .iter()
        .find(|p| matches!(p.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame))
    {
        Some(packet) => packet.kind == PacketKind::KeyFrame,
        None => true,
    };
    let front_trimmed = !packets.is_empty() && start_ms > requested_start_ms;
    let extended_by_ms = if packets.is_empty() {
        0
    } else {
        requested_start_ms.saturating_sub(start_ms)
    };
    let packet_count = packets.len();
    FlushedClip {
        mode,
        packets,
        start_ms,
        end_ms,
        requested_start_ms,
        requested_end_ms,
        duration_ms,
        byte_count,
        packet_count,
        video_packet_count,
        audio_packet_count,
        starts_at_keyframe,
        front_trimmed,
        extended_by_ms,
    }
}

/// Align a flushed replay clip tightly to its requested window without
/// doubling the clip duration when the governing key frame sits far before
/// `requested_start_ms`.
///
/// If the first picture at or after `requested_start_ms` is already a key
/// frame, the clip slices cleanly from there without re-encoding. Otherwise
/// the leading partial group of pictures is decoded from its governing key
/// frame and re-encoded starting with a fresh IDR key frame right at the
/// window boundary, while every subsequent group of pictures is copied whole.
fn trim_clip_to_window(clip: FlushedClip, fps: u32, bitrate_kbps: u32) -> R<FlushedClip> {
    let target = clip.requested_start_ms;
    if clip.packets.is_empty() || clip.start_ms >= target {
        return Ok(clip);
    }
    let Some(first_in_idx) = clip.packets.iter().position(|p| {
        matches!(p.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame) && p.pts_ms >= target
    }) else {
        return Ok(clip);
    };
    let first_in_pts = clip.packets[first_in_idx].pts_ms;
    let Some(gov_config) = clip.packets[..=first_in_idx]
        .iter()
        .rev()
        .find(|p| p.kind == PacketKind::Config)
        .cloned()
    else {
        return Ok(clip);
    };
    if clip.packets[first_in_idx].kind == PacketKind::KeyFrame {
        let mut out = Vec::with_capacity(clip.packets.len().saturating_sub(first_in_idx) + 1);
        out.push(ReplayPacket {
            kind: PacketKind::Config,
            pts_ms: first_in_pts,
            bytes: gov_config.bytes,
        });
        for packet in clip.packets.into_iter().skip(first_in_idx) {
            if packet.kind.is_audio() && packet.pts_ms < first_in_pts {
                continue;
            }
            out.push(packet);
        }
        return Ok(rebuild_flushed_clip(
            clip.mode,
            out,
            clip.requested_start_ms,
            clip.requested_end_ms,
        ));
    }
    let Some(gov_key_idx) = clip.packets[..first_in_idx]
        .iter()
        .rposition(|p| p.kind == PacketKind::KeyFrame)
    else {
        return Ok(clip);
    };
    let next_key_idx = clip.packets[first_in_idx + 1..]
        .iter()
        .position(|p| p.kind == PacketKind::KeyFrame)
        .map(|off| first_in_idx + 1 + off);
    let boundary = next_key_idx.unwrap_or(clip.packets.len());

    use crate::media_pipeline::h264::{BaselineH264Decoder, DecodedYuvFrame, RealH264Encoder};
    let mut decoder = BaselineH264Decoder::from_avcc(&gov_config.bytes)?;
    let mut dims: Option<(usize, usize)> = None;
    let mut leading_frames: Vec<(u64, DecodedYuvFrame)> = Vec::new();
    for (off, packet) in clip.packets[gov_key_idx..boundary].iter().enumerate() {
        let abs_idx = gov_key_idx + off;
        if !matches!(packet.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame) {
            continue;
        }
        let decoded = decoder.decode_avcc_sample(&packet.bytes)?;
        dims = Some((decoded.width, decoded.height));
        if abs_idx >= first_in_idx {
            leading_frames.push((packet.pts_ms, decoded));
        }
    }
    let Some((width, height)) = dims else {
        return Ok(clip);
    };
    if leading_frames.is_empty() {
        return Ok(clip);
    }

    let safe_fps = fps.max(1);
    let safe_br = bitrate_kbps.max(128);
    let mut encoder = RealH264Encoder::new(width, height, safe_fps, safe_br);
    let encoder_avcc = encoder.avcc_record();
    let stream_copy_tail = encoder_avcc == gov_config.bytes;
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());

    if !stream_copy_tail {
        for packet in &clip.packets[boundary..] {
            if packet.kind == PacketKind::Config && packet.bytes != gov_config.bytes {
                return Err("Video format changed inside the replay".into());
            }
            if !matches!(packet.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame) {
                continue;
            }
            let decoded = decoder.decode_avcc_sample(&packet.bytes)?;
            leading_frames.push((packet.pts_ms, decoded));
        }
    }

    let mut reencoded_video: Vec<ReplayPacket> = Vec::with_capacity(leading_frames.len());
    for (idx, (pts_ms, frame)) in leading_frames.into_iter().enumerate() {
        let force_key = idx == 0;
        let (compressed, _) = encoder.encode_yuv420p(
            &topology,
            &frame.y,
            &frame.u,
            &frame.v,
            pts_ms.saturating_mul(1000),
            force_key,
        );
        reencoded_video.push(ReplayPacket {
            kind: if compressed.keyframe {
                PacketKind::KeyFrame
            } else {
                PacketKind::DeltaFrame
            },
            pts_ms,
            bytes: compressed.avcc_sample,
        });
    }

    let audio_end = if stream_copy_tail {
        boundary
    } else {
        clip.packets.len()
    };
    let mut all_packets = clip.packets;
    let tail_packets = if stream_copy_tail {
        all_packets.split_off(boundary)
    } else {
        Vec::new()
    };
    let mut kept_audio: Vec<ReplayPacket> = all_packets
        .into_iter()
        .take(audio_end)
        .filter(|p| p.kind.is_audio() && p.pts_ms >= first_in_pts)
        .collect();
    kept_audio.sort_by_key(|p| p.pts_ms);

    let mut out = Vec::with_capacity(
        1 + reencoded_video.len() + kept_audio.len() + tail_packets.len(),
    );
    out.push(ReplayPacket {
        kind: PacketKind::Config,
        pts_ms: first_in_pts,
        bytes: encoder_avcc,
    });
    let mut v_iter = reencoded_video.into_iter().peekable();
    let mut a_iter = kept_audio.into_iter().peekable();
    while v_iter.peek().is_some() || a_iter.peek().is_some() {
        let take_video = match (v_iter.peek(), a_iter.peek()) {
            (Some(v), Some(a)) => v.pts_ms <= a.pts_ms,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_video {
            out.push(v_iter.next().unwrap());
        } else {
            out.push(a_iter.next().unwrap());
        }
    }
    for packet in tail_packets {
        if packet.kind.is_audio() && packet.pts_ms < first_in_pts {
            continue;
        }
        out.push(packet);
    }
    Ok(rebuild_flushed_clip(
        clip.mode,
        out,
        clip.requested_start_ms,
        clip.requested_end_ms,
    ))
}

/// The receipt of one saved clip: what was asked for and what arrived.
fn clip_receipt(
    clip: &FlushedClip,
    duration_seconds: u64,
    canvas: Option<(u64, u64)>,
    grown: bool,
    audio_format: Option<(u32, usize)>,
    container: &str,
    output_directory: &Path,
) -> V {
    json!({
        "format": container,
        "output_directory": output_directory.display().to_string(),
        "mode": clip.mode.label(),
        "requested_duration_seconds": duration_seconds,
        "canvas_width": canvas.map(|c| c.0),
        "canvas_height": canvas.map(|c| c.1),
        "retention_grown": grown,
        "start_ms": clip.start_ms,
        "end_ms": clip.end_ms,
        "requested_start_ms": clip.requested_start_ms,
        "requested_end_ms": clip.requested_end_ms,
        "duration_ms": clip.duration_ms,
        "byte_count": clip.byte_count,
        "packet_count": clip.packet_count,
        "video_packet_count": clip.video_packet_count,
        "audio_packet_count": clip.audio_packet_count,
        "audio_track_count": clip.audio_track_indices().len(),
        "audio_tracks": clip
            .audio_track_indices()
            .into_iter()
            .map(PacketKind::audio_track_label)
            .collect::<Vec<_>>(),
        "audio_encoding": audio_format.map(|_| "pcm_f32le"),
        "audio_sample_rate": audio_format.map(|f| f.0),
        "audio_channels": audio_format.map(|f| f.1),
        "starts_at_keyframe": clip.starts_at_keyframe,
        "front_trimmed": clip.front_trimmed,
        "extended_by_ms": clip.extended_by_ms,
    })
}

fn write_wave_movie_to_file(
    path: &Path,
    output_file: fs::File,
    track: &crate::audio_mastering::Soundtrack,
    canvas: Option<(u64, u64)>,
    bitrate: u32,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<(usize, usize)> {
    use crate::media_pipeline::{aac::{AacEncoder,AacPcmStream}, mp4::{AudioTrackSpec,Mp4Writer}};
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::types::MemoryPolicy;
    use crate::media_pipeline::h264::RealH264Encoder;
    let channels=u16::try_from(track.channels).map_err(|_|"Too many sound channels")?;
    if !matches!(channels,1|2|6) { return Err("This soundtrack layout cannot be encoded in AAC".into()); }
    if track.frames()==0 { return Err("The wave source contains no audio frames".into()); }
    let duration_ms=(track.frames() as u128 * 1000).div_ceil(u128::from(track.sample_rate));
    let picture_duration=u32::try_from(duration_ms).map_err(|_|"Wave duration exceeds media clock")?;
    let (width,height)=canvas.unwrap_or((64,64));
    // The H.264 encoder rounds smaller dimensions to 16, while the MP4 track
    // header stores pixel extents in 16.16 fixed-point fields.
    if width<16 || height<16 || width>u16::MAX as u64 || height>u16::MAX as u64 || width%2!=0 || height%2!=0 {
        return Err("Replay canvas cannot be represented by the video encoder and MP4 track".into());
    }
    let pixels=usize::try_from(width).ok().and_then(|w|usize::try_from(height).ok().and_then(|h|w.checked_mul(h)))
        .ok_or("Replay canvas area overflows address space")?;
    let needed=pixels.checked_mul(64).ok_or("Replay canvas memory estimate overflows address space")?;
    let capacity = policy.capacity;
    if capacity.system_total==0 || capacity.system_available==0 {
        return Err("Available system memory cannot be measured for replay encoding".into());
    }
    let ceiling = policy.system_ceiling();
    if !policy.mode.is_yolo()
        && (needed as u128) > u128::from(ceiling.min(capacity.system_available))
    {
        return Err(format!(
            "Replay canvas exceeds measured available memory or the {} memory budget ({needed} bytes needed, {} allowed)",
            policy.mode.label(),
            ceiling.min(capacity.system_available)
        ));
    }
    let mut y=Vec::new();
    y.try_reserve_exact(pixels).map_err(|_|"Replay picture allocation failed")?;
    y.resize(pixels,24);
    let mut uv=Vec::new();
    uv.try_reserve_exact(pixels/4).map_err(|_|"Replay chroma allocation failed")?;
    uv.resize(pixels/4,128);
    let w=width as usize;
    let h=height as usize;
    let mid=h/2;
    for column in 0..w {
        let start=(column as u128 * track.frames() as u128 / w as u128) as usize;
        let end=(((column+1) as u128 * track.frames() as u128).div_ceil(w as u128) as usize).min(track.frames());
        let peak=track.samples[start*track.channels..end.max(start+1)*track.channels]
            .iter().fold(0.0f32,|peak,sample|peak.max(sample.abs().min(1.0)));
        let radius=(peak*(mid.saturating_sub(2)) as f32).round() as usize;
        y[mid*w+column]=68;
        for row in mid.saturating_sub(radius)..=(mid+radius).min(h-1) {
            y[row*w+column]=220;
        }
    }
    let topology = ComputeTopology::discover(
        match policy.mode {
            crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
            crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
            crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
        },
        false,
    );
    let mut video=RealH264Encoder::new(w,h,1,500);
    let mut movie=Mp4Writer::create_with_file(path,output_file,width as u32,height as u32,1,&Default::default(),&[])?;
    movie.set_yolo(policy.mode.is_yolo())?;
    movie.set_video_config(video.avcc_record());
    let (frame,_)=video.encode_yuv420p(&topology,&y,&uv,&uv,0,true);
    movie.write_video_sample(&frame.avcc_sample,true)?;
    let mut encoded_bytes=frame.avcc_sample.len();
    movie.set_video_durations(&[picture_duration])?;
    let rate=48_000u32;
    let encoder=AacEncoder::new(rate,channels,bitrate);
    let audio=movie.add_audio(AudioTrackSpec::aac(&track.name,track.language,rate,channels,encoder.audio_specific_config()));
    let mut stream=AacPcmStream::new(encoder);
    let mut packets=0usize;
    let output_frames=(track.frames() as u128 * u128::from(rate)).div_ceil(u128::from(track.sample_rate)) as usize;
    for start in (0..output_frames).step_by(4096) {
        let mut pcm=Vec::with_capacity((output_frames-start).min(4096)*track.channels);
        for frame in start..(start+4096).min(output_frames) {
            let source=frame as f64 * f64::from(track.sample_rate) / f64::from(rate);
            let left=source.floor() as usize;
            let right=(left+1).min(track.frames()-1);
            let fraction=(source-left as f64) as f32;
            for channel in 0..track.channels {
                let a=track.samples[left*track.channels+channel];
                let b=track.samples[right*track.channels+channel];
                pcm.push(((a+(b-a)*fraction).clamp(-1.0,1.0)*32767.0).round() as i16);
            }
        }
        for coded in stream.push(&pcm) { movie.set_audio_frame_samples(audio,coded.samples_per_channel as u32); movie.write_audio_sample(audio,&coded.data)?; packets+=1; encoded_bytes+=coded.data.len(); }
    }
    for coded in stream.finish() { movie.set_audio_frame_samples(audio,coded.samples_per_channel as u32); movie.write_audio_sample(audio,&coded.data)?; packets+=1; encoded_bytes+=coded.data.len(); }
    movie.finish()?;
    Ok((packets,encoded_bytes))
}

#[cfg(test)]
fn write_wave_movie(
    path: &Path,
    track: &crate::audio_mastering::Soundtrack,
    canvas: Option<(u64, u64)>,
    bitrate: u32,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<(usize, usize)> {
    refuse_existing_replay_target(path)?;
    let parent = replay_parent_dir(path);
    let label = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "wave".to_owned());
    let ext = if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
    {
        "mov"
    } else {
        "mp4"
    };
    let (file, mut staging) = create_replay_staging_file(parent, &label, ext)
        .map_err(|e| format!("Cannot create wave movie staging file: {e}"))?;
    let produced = write_wave_movie_to_file(staging.path(), file, track, canvas, bitrate, policy)?;
    sync_staged_replay_file(staging.path())
        .map_err(|e| format!("Cannot sync wave movie staging file: {e}"))?;
    publish_replay_staged(&mut staging, path)
        .map_err(|e| format!("Cannot publish wave movie to {}: {e}", path.display()))?;
    Ok(produced)
}


struct StudioGuard<'a>(std::sync::MutexGuard<'a, Option<StudioState>>);

impl Deref for StudioGuard<'_> {
    type Target = StudioState;
    fn deref(&self) -> &Self::Target { self.0.as_ref().expect("Studio settings must be loaded before use") }
}

impl DerefMut for StudioGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target { self.0.as_mut().expect("Studio settings must be loaded before use") }
}

/// The family and the name of the source the widget state carries, looked up
/// by name. The state's source list carries each source's family, so the
/// studio's source switch receives the family the widget discovered rather
/// than a guessed one.
fn widget_source(state: &V, name: &str) -> Option<(String, String)> {
    let sources = state.get("sources")?.as_array()?;
    sources.iter().find_map(|source| {
        let entry_name = source.get("name")?.as_str()?;
        let kind = source.get("kind")?.as_str()?;
        (entry_name == name).then(|| (kind.to_string(), entry_name.to_string()))
    })
}

/// Normalize a widget source label into an identifier safe for scene layers.
fn safe_source_token(text: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

impl Studio {
    fn resolve_preview_scene_in(st: &StudioState, target: Option<&str>) -> R<Option<String>> {
        match target.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => {
                let scenes = st.scene_set()?;
                let idx = match name.parse::<usize>() {
                    Ok(i) if i < scenes.scenes.len() => i,
                    Ok(_) => return Err(format!("The scene set holds {} scenes", scenes.scenes.len())),
                    Err(_) => find_scene(scenes, name)
                        .ok_or_else(|| format!("The scene '{name}' does not exist"))?,
                };
                Ok(Some(scenes.scenes[idx].name.clone()))
            }
            None => Ok(None),
        }
    }

    fn preview_scene(&self) -> Option<String> {
        self.lock().preview_scene.clone()
    }

    fn apply_preview_scene(&self, resolved: Option<String>) {
        let mut st = self.lock();
        st.preview_scene = resolved.clone();
        st.control
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .camera
            .set_preview_scene(resolved);
    }

    fn validate_camera_settings(
        &self,
        reg: &crate::settings_registry::SettingsRegistry,
        preview_override: Option<Option<&str>>,
    ) -> R<Option<Option<String>>> {
        self.refresh_settings()?;
        let st = self.lock();
        let enabled = reg
            .get_bool("output.virtual_camera_enabled")
            .map_err(|e| e.to_string())?;
        let resolved_preview = match preview_override {
            Some(target) => Some(Self::resolve_preview_scene_in(&st, target)?),
            None => None,
        };
        let effective_preview = match &resolved_preview {
            Some(opt) => opt.as_deref(),
            None => st.preview_scene.as_deref(),
        };
        if enabled {
            let scenes = st.scene_set()?;
            crate::engine_cli::validate_virtual_camera_settings_against_scenes(
                reg,
                scenes,
                effective_preview,
            )?;
        }
        Ok(resolved_preview)
    }

    fn configure_camera(&self) -> R<()> {
        let st = self.lock();
        let enabled = st.limits.get_bool("output.virtual_camera_enabled").map_err(|e| e.to_string())?;
        let source = st
            .limits
            .get_text("output.virtual_camera_source")
            .unwrap_or_else(|_| "program".to_owned());
        let scene = st
            .limits
            .get_text("output.virtual_camera_scene")
            .unwrap_or_default();
        let feed_source = crate::program_camera::FeedSource::from_settings(&source, &scene);
        if enabled {
            let scenes = st.scene_set()?;
            feed_source.resolve_scene_index(scenes, st.preview_scene.as_deref())?;
        }
        let standalone = st.capture.is_none() && st.stream.is_none();
        let mut ctrl = st.control.lock().map_err(|_| "Camera control unavailable")?;
        ctrl.camera.set_ring_capacity(&st.limits);
        ctrl.camera.set_feed_source(feed_source, st.preview_scene.clone());
        ctrl.camera.configure(enabled, &st.settings, standalone);
        Ok(())
    }

    fn set_preview_scene(&self, target: Option<&str>) -> R<Option<String>> {
        let mut st = self.lock();
        let resolved = Self::resolve_preview_scene_in(&st, target)?;
        st.preview_scene = resolved.clone();
        st.control
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .camera
            .set_preview_scene(resolved.clone());
        Ok(resolved)
    }
    fn refresh_settings(&self) -> R<()> {
        let limits = crate::engine_cli::runtime_settings()?;
        crate::engine_cli::sync_memory_budget_settings()?;
        crate::engine_cli::sync_hardware_decode_settings()?;
        let tracks = limits.get_int("studio.audio_tracks").map_err(|e| e.to_string())?;
        if tracks < 0 { return Err("Studio audio track count cannot be negative".into()); }
        let mut guard = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            let startup_pb = limits
                .get_text("automation.startup_playbook")
                .unwrap_or_default();
            *guard = Some(StudioState::load(limits)?);
            drop(guard);
            if !startup_pb.trim().is_empty() {
                let _ = self.run_playbook(startup_pb.trim());
            }
            return Ok(());
        }
        let st = guard.as_mut().unwrap();
        // Notice external repairs and edits without parsing the file on every UI frame.
        let stamp = StudioState::scene_stamp();
        if stamp != st.scene_stamp {
            st.reload_scene_set(stamp);
        }
        let new_mode = limits.mode().key().to_owned();
        let new_configured_retention = configured_replay_retention_ms(&limits)?;
        let new_configured_budget = configured_replay_budget_bytes(&limits)?;
        let target_mode = if st.mode != new_mode {
            replay_mode_for(&new_mode)
        } else {
            st.replay_config.mode()
        };
        let target_retention_ms = if st.configured_replay_retention_ms != new_configured_retention {
            new_configured_retention.0
        } else {
            st.replay_config.retention_ms()
        };
        let target_budget_bytes = if st.configured_replay_budget_bytes != new_configured_budget {
            new_configured_budget.0
        } else {
            st.replay_config.budget_bytes()
        };
        st.mode = new_mode;
        st.configured_replay_retention_ms = new_configured_retention;
        st.configured_replay_budget_bytes = new_configured_budget;
        let next_replay = ReplayConfig::new(target_mode, target_retention_ms, target_budget_bytes)
            .map_err(|e| e.to_string())?;
        if next_replay != st.replay_config {
            st.replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .reconfigure(next_replay);
            st.replay_config = next_replay;
        }
        st.sync_application_inputs(&limits)?;
        st.track_count = if tracks == 0 {
            let inputs = st.mixer_sources();
            st.audio.keys().next_back().copied().unwrap_or(0).max(1 + inputs.len() as u64)
        } else if st.application_inputs.is_empty() && st.source_count() == 0 {
            tracks as u64
        } else {
            (tracks as u64).max(1 + st.mixer_sources().len() as u64)
        };
        let configured_profile = limits
            .get_text("hotkeys.profile_path")
            .ok()
            .filter(|p| !p.trim().is_empty())
            .map(PathBuf::from);
        let candidate = configured_profile
            .clone()
            .unwrap_or_else(|| home().join("hotkey-profile.json"));
        let should_reload = candidate.is_file()
            && (st.hotkeys.is_none()
                || (configured_profile.is_some()
                    && st.hotkey_profile_path.as_deref() != Some(candidate.as_path())));
        if should_reload {
            if let Ok(engine) = crate::hotkey_macros::Engine::load(&candidate) {
                st.hotkeys = Some(engine);
                st.hotkey_profile_path = Some(candidate);
            }
        }
        let auto_rules = limits.get_bool("hotkeys.auto_scene_rules").unwrap_or(true);
        // Status polling must not reset a rule's hold timer or re-arm a fired rule.
        if should_reload || st.limits.get_bool("hotkeys.auto_scene_rules").unwrap_or(true) != auto_rules {
            sync_auto_switcher(&st.control, st.hotkeys.as_ref(), auto_rules);
        }
        // A recording that is already running picks up the marker settings the
        // operator just changed, so a persisted choice takes effect without
        // stopping the recording.
        if let Some(session) = crate::live_chapter_markers::current() {
            if let Ok(mut held) = session.lock() {
                held.set_settings(crate::live_chapter_markers::LiveSettings::from_registry(
                    &limits,
                ));
            }
        }
        let enabled = limits.get_bool("output.virtual_camera_enabled").unwrap_or(false);
        let source = limits
            .get_text("output.virtual_camera_source")
            .unwrap_or_else(|_| "program".to_owned());
        let scene = limits
            .get_text("output.virtual_camera_scene")
            .unwrap_or_default();
        let feed_source = crate::program_camera::FeedSource::from_settings(&source, &scene);
        let filter_key = "audio.source_filters_json";
        let filters = if limits.get_with_origin(filter_key).ok() != st.limits.get_with_origin(filter_key).ok() {
            let raw = limits.get_text(filter_key).map_err(|e| e.to_string())?;
            Some(Arc::new(crate::screen_capture::studio::recorder::parse_source_filters(&raw)?))
        } else {
            None
        };
        {
            let mut ctrl = st.control.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(filters) = filters {
                ctrl.source_filters = Some(filters);
            }
            if ["streaming_outputs", "stream.max_buffer_frames", "memory_budget.mode"].iter()
                .any(|key| limits.get_with_origin(key).ok() != st.limits.get_with_origin(key).ok())
            {
                ctrl.camera.set_ring_capacity(&limits);
            }
            ctrl.camera.set_feed_source(feed_source, st.preview_scene.clone());
            if enabled != st.limits.get_bool("output.virtual_camera_enabled").unwrap_or(false)
                && (!enabled || st.capture.is_some() || st.stream.is_some())
            {
                ctrl.camera.configure(enabled, &st.settings, false);
            }
        }
        if limits.get_with_origin("video.transition_kind").ok() != st.limits.get_with_origin("video.transition_kind").ok() {
            st.transition = limits.get_text("video.transition_kind").map_err(|e| e.to_string())?;
            st.control.lock().unwrap_or_else(|p| p.into_inner()).selected_transition = st.transition.clone();
        }
        let container_changed =
            limits.get_with_origin("output.container").ok()
                != st.limits.get_with_origin("output.container").ok();
        let encoder_changed =
            limits.get_with_origin("output.video_encoder").ok()
                != st.limits.get_with_origin("output.video_encoder").ok();
        if container_changed || encoder_changed {
            if encoder_changed {
                if let Ok((crate::settings_registry::SettingValue::Text(v), origin)) =
                    limits.get_with_origin("output.video_encoder")
                {
                    let explicit_origin = matches!(
                        origin,
                        crate::settings_registry::Origin::UserOverride
                            | crate::settings_registry::Origin::Profile
                            | crate::settings_registry::Origin::CliOrServeSession
                    );
                    let trimmed = v.trim();
                    if !explicit_origin {
                        st.settings.studio.video_codec_explicit = false;
                        st.settings.basic.video_codec_explicit = false;
                    } else if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                        st.profile.codec_explicit = false;
                        st.settings.studio.video_codec_explicit = false;
                        st.settings.basic.video_codec_explicit = false;
                    } else {
                        st.profile.codec = trimmed.to_owned();
                        st.profile.codec_explicit = true;
                    }
                }
            }
            crate::screen_capture::settings::apply_studio(&mut st.settings, &limits)?;
            if !st.profile.codec_explicit {
                st.profile.codec = st.settings.studio.video_codec.clone();
            }
        }
        st.limits = limits;
        st.sync_replay_budget();
        let configured_dir = st
            .limits
            .get_text("output.replay_directory")
            .unwrap_or_default();
        if let Ok(mut tray) = st.tray_replay.lock() {
            let _ = tray.set_mode(st.replay_config.mode());
            let _ = tray.set_retention(st.replay_config.retention_ms());
            let _ = tray.set_budget_bytes(st.replay_config.budget_bytes());
            if !configured_dir.trim().is_empty() || tray.save_directory().is_none() {
                tray.set_save_directory(replay_output_directory(
                    None,
                    &configured_dir,
                    &home().join("replay-clips"),
                ));
            }
        }
        Ok(())
    }

    fn set_replay_retention_ms(&self, retention_ms: u64) -> R<()> {
        let mut st = self.lock();
        let config = ReplayConfig::new(
            st.replay_config.mode(),
            retention_ms,
            st.replay_config.budget_bytes(),
        )
        .map_err(|e| e.to_string())?;
        if config != st.replay_config {
            st.replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .reconfigure(config);
            st.replay_config = config;
        }
        if let Ok(mut tray) = st.tray_replay.lock() {
            let _ = tray.set_retention(retention_ms);
        }
        Ok(())
    }

    fn set_replay_budget_bytes(&self, budget_bytes: u64) -> R<()> {
        let mut st = self.lock();
        let target_budget =
            crate::memory_budget::capture_ring_budget(&st.replay_policy(), budget_bytes);
        let config = ReplayConfig::new(
            st.replay_config.mode(),
            st.replay_config.retention_ms(),
            target_budget,
        )
        .map_err(|e| e.to_string())?;
        if config != st.replay_config {
            st.replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .reconfigure(config);
            st.replay_config = config;
        }
        if let Ok(mut tray) = st.tray_replay.lock() {
            let _ = tray.set_budget_bytes(target_budget);
        }
        if let Some(drainer) = st.tray_drainer.as_ref() {
            drainer.set_budget_bytes(target_budget);
        }
        Ok(())
    }

    fn clear_replay_mode_override(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(st) = guard.as_mut() {
            st.replay_resource_mode = None;
            st.sync_replay_budget();
        }
    }

    fn lock(&self) -> StudioGuard<'_> {
        StudioGuard(self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    /// Reload the studio scene set from its persisted file after a scene
    /// collection switch, import or rename wrote it.
    fn reload_scenes_from_disk(&self) -> R<()> {
        let mut st = self.lock();
        st.reload_scene_set(StudioState::scene_stamp());
        st.scene_set()?;
        crate::output_projector::notify_live_refresh();
        Ok(())
    }

    /// Synchronize live studio capture/encoder settings from persisted
    /// `studio.json` limits (for example after applying a profile or switching
    /// to a scene collection with an active profile).
    fn sync_studio_settings(&self) -> R<()> {
        let mut st = self.lock();
        let limits = st.limits.clone();
        crate::screen_capture::settings::apply_studio(&mut st.settings, &limits)?;
        crate::screen_capture::settings::apply_overrides(&mut st.settings);
        st.settings.studio.ad_skip_enter_frames_explicit = false;
        st.settings.studio.ad_skip_resume_frames_explicit = false;
        st.settings.studio.ad_skip_analysis_explicit = false;
        if let Ok((crate::settings_registry::SettingValue::Text(v), origin)) =
            limits.get_with_origin("output.video_encoder")
        {
            if matches!(
                origin,
                crate::settings_registry::Origin::UserOverride
                    | crate::settings_registry::Origin::Profile
                    | crate::settings_registry::Origin::CliOrServeSession
            ) {
                let trimmed = v.trim();
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                    st.profile.codec = st.settings.studio.video_codec.clone();
                    st.profile.codec_explicit = false;
                } else {
                    st.profile.codec = trimmed.to_owned();
                    st.profile.codec_explicit = true;
                }
            } else if !st.profile.codec_explicit {
                st.profile.codec = st.settings.studio.video_codec.clone();
            }
        } else if !st.profile.codec_explicit {
            st.profile.codec = st.settings.studio.video_codec.clone();
        }
        Ok(())
    }

    fn log(&self, st: &mut StudioState, kind: &str, detail: &str) -> StudioEvent {
        let event = StudioEvent {
            seq: st.next_seq,
            at_ms: now_ms(),
            kind: kind.to_string(),
            detail: detail.to_string(),
        };
        st.events.push_back(event.clone());
        st.next_seq += 1;
        let history = st.limits.get_int("studio.event_history").unwrap() as usize;
        while history != 0 && st.events.len() > history {
            st.events.pop_front();
        }
        event
    }

    fn sync_capture_switches(&self) {
        let switches = {
            let st = self.lock();
            let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut ctrl.pending_scene_switches)
        };
        for switch in switches {
            let logged = {
                let mut st = self.lock();
                let ev = self.log(
                    &mut st,
                    "scene_rule_triggered",
                    &format!("rule={} scene={}", switch.rule_id, switch.scene),
                );
                let switched = st.scenes.as_mut().ok().and_then(|scenes| {
                    let idx = find_scene(scenes, &switch.scene)?;
                    scenes.active = idx;
                    scenes.save().ok()?;
                    Some(idx)
                }).map(|idx| {
                    let count = st.source_count();
                    if let Some(cap) = st.capture.as_mut() {
                        cap.audio_source_count = count;
                    }
                    if let Some(stream) = st.stream.as_mut() {
                        stream.audio_source_count = count;
                    }
                    self.log(
                        &mut st,
                        "scene_switched",
                        &format!("index={idx} name={}", switch.scene),
                    )
                });
                (ev, switched)
            };
            self.evaluate_event_playbooks(&logged.0);
            if let Some(ev) = logged.1 {
                self.evaluate_event_playbooks(&ev);
            }
        }
    }

    fn runtime_variables(&self, event: Option<&StudioEvent>) -> VariableTable {
        let st = self.lock();
        let (cap_running, cap_name, cap_frames, cap_elapsed_ms) = match &st.capture {
            Some(running) => (
                !running.handle.finished(),
                running.name.clone(),
                running.handle.frames(),
                running.handle.elapsed().as_millis() as u64,
            ),
            None => (false, String::new(), 0, 0),
        };
        let stream_running = st.stream_running();
        let track1 = st.audio.get(&1);
        let audio_muted = track1.is_some_and(|t| t.muted);
        let audio_gain_db = track1.map_or(0.0, |t| t.gain_db);
        let audio_balance = track1.map_or(0.0, |t| t.balance);
        let audio_pan_law = track1
            .map(|t| t.pan_law.as_str())
            .unwrap_or("balance")
            .to_owned();
        let audio_mono_downmix = track1.is_some_and(|t| t.mono_downmix);
        let audio_sync_offset_ms = track1.map_or(0.0, |t| t.sync_offset_ms);
        let replay = st.replay.lock().unwrap_or_else(|p| p.into_inner()).inspect();
        let metrics = st
            .control
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest_metrics
            .clone();
        let latest_event = event.cloned().or_else(|| st.events.back().cloned());
        let container = if st.settings.basic.container.trim().is_empty() {
            "mp4".to_owned()
        } else {
            st.settings.basic.container.trim().to_ascii_lowercase()
        };
        let mut variables = VariableTable::new();
        if let Ok(scenes) = &st.scenes {
            if let Some(scene) = scenes.active_scene() {
                let _ = variables.insert("scene", PlaybookValue::Str(scene.name.clone()));
                let _ = variables.insert("scene.active", PlaybookValue::Num(scenes.active as f64));
                let _ = variables.insert("scene.count", PlaybookValue::Num(scenes.scenes.len() as f64));
                let _ = variables.insert("scene.width", PlaybookValue::Num(f64::from(scene.width)));
                let _ = variables.insert("scene.height", PlaybookValue::Num(f64::from(scene.height)));
            }
        }
        let _ = variables.insert("capture.running", PlaybookValue::Bool(cap_running));
        let _ = variables.insert("capture.name", PlaybookValue::Str(cap_name));
        let _ = variables.insert("capture.frames", PlaybookValue::Num(cap_frames as f64));
        let _ = variables.insert(
            "capture.elapsed_ms",
            PlaybookValue::Num(cap_elapsed_ms as f64),
        );
        let _ = variables.insert("capture.container", PlaybookValue::Str(container.clone()));
        let _ = variables.insert("container", PlaybookValue::Str(container));
        let _ = variables.insert("stream.running", PlaybookValue::Bool(stream_running));
        let _ = variables.insert("encoder.codec", PlaybookValue::Str(st.profile.codec.clone()));
        let _ = variables.insert(
            "encoder.preference",
            PlaybookValue::Str(st.profile.preference.clone()),
        );
        let _ = variables.insert(
            "encoder.fps",
            PlaybookValue::Num(f64::from(st.settings.studio.fps)),
        );
        let _ = variables.insert(
            "encoder.bitrate_kbps",
            PlaybookValue::Num(f64::from(st.settings.studio.video_bitrate_kbps)),
        );
        let _ = variables.insert(
            "encoder.audio_bitrate_kbps",
            PlaybookValue::Num(f64::from(st.settings.studio.audio_bitrate_kbps)),
        );
        let _ = variables.insert(
            "audio.track_count",
            PlaybookValue::Num(st.track_count as f64),
        );
        let _ = variables.insert("audio.muted", PlaybookValue::Bool(audio_muted));
        let _ = variables.insert("audio.gain_db", PlaybookValue::Num(audio_gain_db));
        let _ = variables.insert("audio.balance", PlaybookValue::Num(audio_balance));
        let _ = variables.insert("audio.pan_law", PlaybookValue::Str(audio_pan_law));
        let _ = variables.insert(
            "audio.mono_downmix",
            PlaybookValue::Bool(audio_mono_downmix),
        );
        let _ = variables.insert(
            "audio.sync_offset_ms",
            PlaybookValue::Num(audio_sync_offset_ms),
        );
        if let Some(m) = metrics {
            let _ = variables.insert("audio.active", PlaybookValue::Bool(m.audio_active));
            let _ = variables.insert(
                "audio.level_dbfs",
                PlaybookValue::Num(f64::from(m.audio_rms_dbfs_tenths) / 10.0),
            );
            let _ = variables.insert("audio.level", PlaybookValue::Num(m.audio_level));
            let _ = variables.insert("video.visual", PlaybookValue::Str(m.visual.to_owned()));
            let _ = variables.insert("video.mean_luma", PlaybookValue::Num(f64::from(m.mean_luma)));
            let _ = variables.insert(
                "video.motion_energy",
                PlaybookValue::Num(f64::from(m.motion_energy)),
            );
            let _ = variables.insert(
                "video.chroma_saturation",
                PlaybookValue::Num(f64::from(m.chroma_saturation)),
            );
            let _ = variables.insert("video.dark_pct", PlaybookValue::Num(f64::from(m.dark_pct)));
            let _ = variables.insert(
                "video.bright_pct",
                PlaybookValue::Num(f64::from(m.bright_pct)),
            );
            let _ = variables.insert("video.idle_ms", PlaybookValue::Num(m.idle_ms as f64));
        } else {
            let _ = variables.insert("audio.active", PlaybookValue::Bool(false));
            let _ = variables.insert("audio.level_dbfs", PlaybookValue::Num(-200.0));
            let _ = variables.insert("audio.level", PlaybookValue::Num(0.0));
            let _ = variables.insert("video.visual", PlaybookValue::Str("idle".to_owned()));
            let _ = variables.insert("video.mean_luma", PlaybookValue::Num(0.0));
            let _ = variables.insert("video.motion_energy", PlaybookValue::Num(0.0));
            let _ = variables.insert("video.chroma_saturation", PlaybookValue::Num(0.0));
            let _ = variables.insert("video.dark_pct", PlaybookValue::Num(0.0));
            let _ = variables.insert("video.bright_pct", PlaybookValue::Num(0.0));
            let _ = variables.insert("video.idle_ms", PlaybookValue::Num(0.0));
        }
        let _ = variables.insert(
            "replay.retention_ms",
            PlaybookValue::Num(st.replay_config.retention_ms() as f64),
        );
        let _ = variables.insert(
            "replay.packet_count",
            PlaybookValue::Num(replay.packet_count as f64),
        );
        let _ = variables.insert(
            "replay.resident_bytes",
            PlaybookValue::Num(replay.resident_bytes as f64),
        );
        if let Some(ev) = latest_event {
            let _ = variables.insert("event.kind", PlaybookValue::Str(ev.kind));
            let _ = variables.insert("event.detail", PlaybookValue::Str(ev.detail));
            let _ = variables.insert("event.seq", PlaybookValue::Num(ev.seq as f64));
        } else {
            let _ = variables.insert("event.kind", PlaybookValue::Str(String::new()));
            let _ = variables.insert("event.detail", PlaybookValue::Str(String::new()));
            let _ = variables.insert("event.seq", PlaybookValue::Num(0.0));
        }
        variables
    }

    fn evaluate_event_playbooks(&self, event: &StudioEvent) {
        if matches!(event.kind.as_str(), "playbook_ran" | "playbook_auto_ran") {
            return;
        }
        if self.macro_depth.load(Ordering::Acquire) > 0 {
            self.deferred_events
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(event.clone());
            return;
        }
        if self.auto_evaluating.swap(true, Ordering::AcqRel) {
            return;
        }
        struct Reset<'a>(&'a AtomicBool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = Reset(&self.auto_evaluating);

        let (enabled, dir, listing_limit, limits) = {
            let st = self.lock();
            let enabled = st.limits.get_bool("playbooks.auto_trigger").unwrap_or(true);
            let dir = playbook_dir_for(&st.limits);
            let listing_limit = st
                .limits
                .get_int("studio.playbook_listing")
                .unwrap_or(0)
                .max(0) as usize;
            let limits = st
                .limits
                .get_text("capture_playbooks")
                .ok()
                .and_then(|raw| serde_json::from_str::<V>(&raw).ok())
                .and_then(|opts| crate::engine_cli::playbook_limits(&opts).ok())
                .unwrap_or_default();
            (enabled, dir, listing_limit, limits)
        };
        if !enabled {
            return;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            return;
        };
        let mut files: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                (path.is_file() && name.ends_with(".md")).then_some((name, path))
            })
            .collect();
        if files.is_empty() {
            return;
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));
        if listing_limit != 0 {
            files.truncate(listing_limit);
        }
        let variables = self.runtime_variables(Some(event));
        capture_playbooks::with_limits(&limits, || {
            for (name, path) in files {
                let Ok(text) = fs::read_to_string(&path) else {
                    continue;
                };
                let Ok(playbook) = Playbook::parse(&text) else {
                    continue;
                };
                if playbook.triggers.is_empty() {
                    continue;
                }
                if let Ok(report) = capture_playbooks::run_triggers(&playbook, &variables, self) {
                    if !report.triggers_fired.is_empty() || !report.failures.is_empty() {
                        let stem = name.strip_suffix(".md").unwrap_or(&name);
                        let mut st = self.lock();
                        self.log(
                            &mut st,
                            "playbook_auto_ran",
                            &format!(
                                "name={stem} event={} actions={} triggers={} failures={}",
                                event.kind,
                                report.actions_run,
                                report.triggers_fired.len(),
                                report.failures.len()
                            ),
                        );
                    }
                }
            }
        });
    }

    fn status(&self, offset: u64) -> R<V> {
        self.sync_capture_switches();
        let mut st = self.lock();
        drain_tray_replay(&mut st);
        let scenes = st.scene_set()?;
        let (capture, pause) = match &st.capture {
            Some(running) => {
                let pause_status = running.handle.pause_status()?;
                let pause = crate::recording_pause::status_json(&pause_status, None);
                let frames = running.handle.frames();
                let finished = running.handle.finished();
                (
                    json!({
                        "running": !finished,
                        "name": running.name,
                        "mode": running.mode,
                        "elapsed_ms": running.handle.elapsed().as_millis() as u64,
                        "frames": frames,
                        "state": if finished { "finished" }
                            else if frames == 0 { "waiting" }
                            else { pause_status.state.as_str() },
                        "paused": pause_status.state == crate::recording_pause::PauseState::Paused,
                        "pause_count": pause_status.pause_count,
                        "paused_duration_ms": pause_status.paused_ms(),
                        "recorded_duration_ms": if frames == 0 { 0 } else { pause_status.recorded_ms() },
                        "pause": pause.clone(),
                    }),
                    pause,
                )
            }
            None => (json!({"running": false}), V::Null),
        };
        let dir = playbook_dir_for(&st.limits);
        let listing = st.limits.get_int("studio.playbook_listing").unwrap() as usize;
        let hk_enabled = st.limits.get_bool("hotkeys.enabled").unwrap_or(true);
        let hk_focus_policy = st
            .limits
            .get_text("hotkeys.focus_policy")
            .unwrap_or_else(|_| "always".to_owned());
        let hk_suppress = st
            .limits
            .get_bool("hotkeys.suppress_from_source")
            .unwrap_or(true);
        let hotkeys = st.hotkeys.as_ref().map(|engine| json!({
            "loaded": true,
            "enabled": hk_enabled,
            "focus_policy": hk_focus_policy,
            "suppress_from_source": hk_suppress,
            "path": st.hotkey_profile_path.as_ref().map(|p| p.display().to_string()),
            "bindings": engine.profile().bindings.len(),
            "macros": engine.profile().macros.len(),
            "rules": engine.profile().rules.len(),
        })).unwrap_or_else(|| json!({
            "loaded": false,
            "enabled": hk_enabled,
            "focus_policy": hk_focus_policy,
            "suppress_from_source": hk_suppress,
            "bindings": 0,
            "macros": 0,
            "rules": 0,
        }));
        let (latest_metrics, fg_title, fg_process, camera, transition_error) = {
            let ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
            (
                ctrl.latest_metrics.clone(),
                ctrl.window_title.clone(),
                ctrl.window_process.clone(),
                ctrl.camera.status(),
                ctrl.transition_error.clone(),
            )
        };
        let vcam_enabled = st
            .limits
            .get_bool("output.virtual_camera_enabled")
            .unwrap_or(false);
        let vcam_source = st
            .limits
            .get_text("output.virtual_camera_source")
            .unwrap_or_else(|_| "program".into());
        let vcam_scene = st
            .limits
            .get_text("output.virtual_camera_scene")
            .unwrap_or_default();
        let vcam_feed = crate::program_camera::FeedSource::from_settings(&vcam_source, &vcam_scene);
        let vcam_preview_scene = crate::program_camera::FeedSource::Preview
            .resolve_scene_index(scenes, st.preview_scene.as_deref())
            .ok()
            .and_then(|idx| scenes.scenes.get(idx))
            .map(|s| s.name.clone())
            .unwrap_or_default();
        let vcam_resolved_scene = if !camera.resolved_scene.is_empty() {
            camera.resolved_scene.clone()
        } else {
            vcam_feed
                .resolve_scene_index(scenes, st.preview_scene.as_deref())
                .ok()
                .and_then(|idx| scenes.scenes.get(idx))
                .map(|s| s.name.clone())
                .unwrap_or_default()
        };
        let vcam_dev = crate::screen_capture::studio::recorder::detect_linux_v4l2_loopback()
            .map(|p| p.display().to_string());
        let metrics = latest_metrics.map(|m| json!({
            "pts_ms": m.pts_ms,
            "visual": m.visual,
            "mean_luma": m.mean_luma,
            "motion_energy": m.motion_energy,
            "chroma_saturation": m.chroma_saturation,
            "audio_active": m.audio_active,
            "audio_level": m.audio_level,
            "audio_level_dbfs": f64::from(m.audio_rms_dbfs_tenths) / 10.0,
            "idle_ms": m.idle_ms,
            "window_title": fg_title,
            "window_process": fg_process,
            "scope_luma": m.scope_luma,
            "scope_chroma": m.scope_chroma,
            "scope_audio": m.scope_audio,
        }));
        let cap_source_is_window = st
            .limits
            .get_text(crate::capture_select::SOURCE_KEY)
            .ok()
            .and_then(|s| crate::capture_select::SourceSelection::parse(&s).ok())
            .map(|sel| sel.is_window())
            .unwrap_or_else(|| {
                matches!(
                    st.settings.basic.focus,
                    crate::screen_capture::config::MonitorFocus::Window(_)
                )
            });
        let cap_window_method_raw = st
            .limits
            .get_text("capture.window_method")
            .unwrap_or_else(|_| st.settings.basic.window_method.clone());
        let cap_window_method =
            disc_os_ffi::capture_devices::WindowCaptureMethod::parse(&cap_window_method_raw)
                .unwrap_or_default();
        let (effective_window_method, window_method_fallback_reason) =
            cap_window_method.resolve_for_target(cap_source_is_window);
        let loudness_meters = st.control.lock()
            .map(|c| c.loudness_meters.clone()).unwrap_or_default();
        Ok(json!({
            "capture": capture,
            "loudness_meters": loudness_meters,
            "stream": st.stream.as_ref().map(|running| {
                let finished = running.handle.finished();
                json!({
                    "running": !finished,
                    "name": running.name,
                    "frames": running.handle.frames(),
                    "state": if finished { "finished" } else { "running" },
                })
            }).unwrap_or_else(|| json!({"running": false, "starting": st.pending_stream.is_some()})),
            "scene": {
                "active": scenes.active,
                "name": scenes.active_scene().map(|s| s.name.clone()).unwrap_or_default(),
                "count": scenes.scenes.len(),
                "scenes": scenes_json(scenes),
                "transition": st.transition,
                "duration_ms": st.limits.get_int("video.transition_duration_ms").map_err(|e| e.to_string())?,
                "transition_error": transition_error,
            },
            "audio_tracks": audio_json(&st, offset),
            "source_tracks": st.mixer_sources()
                .into_iter().enumerate().map(|(i, id)| json!({"track":i+2,"source":id})).collect::<Vec<_>>(),
            "track_count": st.track_count,
            "track_offset": offset,
            "encoder": {
                "codec": st.profile.codec,
                "preference": st.profile.preference,
            },
            "capture_settings": {
                "mode": st.mode,
                "fps": st.settings.studio.fps,
                "bitrate_kbps": st.settings.studio.video_bitrate_kbps,
                "codec": st.settings.studio.video_codec,
                "timing": st.settings.studio.timing,
                "constant_frame_rate": !st.settings.studio.timing.eq_ignore_ascii_case("vfr"),
                "multi_track_audio": st.settings.studio.audio_tracks.len() > 1 || st.application_inputs.iter().any(|s| s.isolated),
                "transition": st.transition,
                "auto_skip_ads": st.limits.get_bool("capture.auto_skip_ads").unwrap_or(false),
                "ad_skip_enter_frames": crate::screen_capture::studio::recorder::AdSkipDebounceConfig::resolve(&st.settings.studio, Some(&st.limits)).enter_frames,
                "ad_skip_resume_frames": crate::screen_capture::studio::recorder::AdSkipDebounceConfig::resolve(&st.settings.studio, Some(&st.limits)).resume_frames,
                "ad_skip_thresholds": crate::screen_capture::analysis::FrameAnalysisConfig::resolve(&st.settings.studio, Some(&st.limits)).to_json(),
                "ad_skip_offline_thresholds": crate::ad_breaks::thresholds_from_registry(Some(&st.limits)),
                "window_method": cap_window_method.as_str(),
                "effective_window_method": effective_window_method.as_str(),
                "window_method_fallback_reason": window_method_fallback_reason,
                "capture_cursor": st.limits.get_bool("capture.capture_cursor").unwrap_or(st.settings.basic.capture_cursor),
                "speech_boost_track_enabled": st.limits.get_bool("speech_boost.enabled").unwrap_or(false),
                "speech_boost_notice": st.limits.container_notice("speech_boost.enabled"),
            },
            "workspace": {
                "mode": st.limits.mode().key(),
                "collection": st.limits.get_text("scene_collections.active_collection").unwrap_or_default(),
                "profile": st.limits.get_text("scene_collections.active_profile").unwrap_or_default(),
                "layout": st.limits.get_text("pro.layout").unwrap_or_else(|_| "broadcast".into()),
                "studio_mode": st.limits.get_bool("studio.studio_mode").unwrap_or(false),
                "container": st.limits.get_text("output.container").unwrap_or_else(|_| "mp4".into()),
                "nle_frame_timing": st.limits.get_text("nle.frame_timing").unwrap_or_else(|_| "cfr".into()),
                "color_space": st.limits.get_text("video.color_space").unwrap_or_else(|_| "rec709".into()),
                "registered_settings": st.limits.descriptors().len(),
                "override_count": st.limits.override_count(),
                "virtual_camera": {
                    "enabled": vcam_enabled,
                    "source": vcam_source,
                    "scene": vcam_scene,
                    "preview_scene": vcam_preview_scene,
                    "resolved_scene": vcam_resolved_scene,
                    "frames_published": camera.frames,
                    "ipc_frames": camera.ipc_frames,
                    "ring_frames": camera.ring_frames,
                    "ring_depth": camera.ring_depth,
                    "ring_error": camera.ring_error,
                    "os_sink_active": vcam_enabled && camera.active,
                    "os_loopback_device": vcam_dev,
                    "status": if !vcam_enabled {
                        "disabled".to_owned()
                    } else if !camera.detail.is_empty() {
                        camera.detail
                    } else {
                        "Armed for Studio capture".to_owned()
                    },
                },
            },
            "replay": replay_json(&st),
            "tray_replay": tray_replay_json(&st),
            "pause": pause,
            "playbooks": playbooks_json(&dir, listing),
            "hotkeys": hotkeys,
            "metrics": metrics,
            "events": {"count": st.events.len(), "next_seq": st.next_seq},
        }))
    }

    fn guided_start(&self, args: &V) -> R<V> {
        let request: crate::guided::Request = serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
        let plan = request.resolve(crate::engine_cli::runtime_settings()?)?;
        if !plan.live() {
            return plan.archive();
        }
        self.start_guided_plan(&plan)
    }

    fn reap_finished_capture(&self, st: &mut StudioState) {
        if let Some(previous) = st.capture.take_if(|c| c.handle.finished()) {
            let detail = match previous.handle.stop() {
                Ok(saved) => format!("Saved {}", saved.output.display()),
                Err(error) => format!("Recording interrupted: {error}"),
            };
            if let Some(drainer) = st.tray_drainer.take() {
                drainer.stop();
            }
            st.tray_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .stop_feed();
            self.log(st, "capture_stopped", &detail);
        }
    }

    fn start_guided_plan(&self, plan: &crate::guided::Plan) -> R<V> {
        let (result, event) = {
            let mut st = self.lock();
            // Reap a failed launch atomically. Dropping the state lock here
            // could otherwise let a concurrent retry stop a different session.
            self.reap_finished_capture(&mut st);
            if st.capture.is_some() {
                return Err("A capture is already running".into());
            }
            let handle = plan.start()?;
            let audio_source_count = st.source_count();
            let id = st.alloc_capture_id();
            st.capture = Some(RunningCapture {
                id,
                handle: crate::capture::ActiveCapture::Engine(handle),
                name: "Recording".into(),
                mode: "Studio".into(),
                audio_source_count,
            });
            let event = self.log(&mut st, "capture_started", "Guided recording requested");
            (
                json!({"running":true,"state":"starting","output_directory":plan.directory}),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn start_engine_capture_custom(
        &self,
        engine_mode: EngineMode,
        mode_label: &str,
        settings: &EngineSettings,
        out_dir: &Path,
        base_name: &str,
    ) -> R<V> {
        let (result, event) = {
            let mut st = self.lock();
            self.reap_finished_capture(&mut st);
            if st.capture.is_some() {
                return Err("A capture is already running".into());
            }
            fs::create_dir_all(out_dir).s()?;
            let scene_name = st
                .scenes
                .as_ref()
                .ok()
                .and_then(|s| s.active_scene())
                .map(|s| s.name.clone())
                .unwrap_or_default();
            st.settings.studio.fps = settings.studio.fps;
            st.settings.studio.audio_bitrate_kbps = settings.studio.audio_bitrate_kbps;
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                ctrl.transition_error = None;
                ctrl.solo_tracks = st
                    .audio
                    .iter()
                    .filter_map(|(&tid, s)| s.solo.then_some(tid))
                    .collect();
            }
            let replay_enabled = st
                .limits
                .get_bool("output.replay_buffer_enabled")
                .unwrap_or(true);
            let replay_handle = replay_enabled.then(|| st.replay.clone());
            let tap_budget = {
                let mut tray = st.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
                tray.start_feed();
                tray.status().window.budget_bytes
            };
            let (drainer, tap) = crate::capture_tray_replay::ReplayTapDrainer::start(
                st.tray_replay.clone(),
                tap_budget,
            )?;
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                ctrl.replay_taps.push(tap);
            }
            let handle = match capture_engine::start_capture_with_replay(
                engine_mode,
                settings,
                out_dir,
                base_name,
                replay_handle,
                Some(st.control.clone()),
            ) {
                Ok(handle) => handle,
                Err(err) => {
                    drainer.stop();
                    st.tray_replay
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .stop_feed();
                    return Err(err);
                }
            };
            st.tray_drainer = Some(drainer);
            let audio_source_count = st.source_count();
            let id = st.alloc_capture_id();
            st.capture = Some(RunningCapture {
                id,
                handle: crate::capture::ActiveCapture::Engine(handle),
                name: base_name.to_owned(),
                mode: mode_label.to_owned(),
                audio_source_count,
            });
            let event = self.log(
                &mut st,
                "capture_started",
                &format!("name={base_name} mode={mode_label} scene={scene_name}"),
            );
            (
                json!({
                    "running": true,
                    "name": base_name,
                    "mode": mode_label,
                    "scene": scene_name,
                    "output_directory": out_dir.display().to_string(),
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn start_window_capture_custom(
        &self,
        base_name: &str,
        start: impl FnOnce() -> R<crate::capture::CaptureHandle>,
    ) -> R<V> {
        let (result, event) = {
            let mut st = self.lock();
            self.reap_finished_capture(&mut st);
            if st.capture.is_some() {
                return Err("A capture is already running".into());
            }
            let handle = start()?;
            let audio_source_count = st.source_count();
            let id = st.alloc_capture_id();
            st.capture = Some(RunningCapture {
                id,
                handle: crate::capture::ActiveCapture::Window(handle),
                name: base_name.to_owned(),
                mode: "Window".into(),
                audio_source_count,
            });
            let event = self.log(
                &mut st,
                "capture_started",
                &format!("name={base_name} mode=Window"),
            );
            (
                json!({
                    "running": true,
                    "name": base_name,
                    "mode": "Window",
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn capture_start(&self, name: Option<&str>, scene: Option<&str>) -> R<V> {
        self.start_recording(name, scene, None)
    }

    fn start_recording(
        &self,
        name: Option<&str>,
        scene: Option<&str>,
        desktop: Option<(&EngineSettings, &Path)>,
    ) -> R<V> {
        self.start_recording_with_ad_skip(name, scene, desktop, None, None, None)
    }

    fn capture_start_with_debounce(
        &self,
        name: Option<&str>,
        scene: Option<&str>,
        ad_skip_enter_frames: Option<u64>,
        ad_skip_resume_frames: Option<u64>,
    ) -> R<V> {
        self.capture_start_with_ad_skip(
            name,
            scene,
            ad_skip_enter_frames,
            ad_skip_resume_frames,
            None,
        )
    }

    fn capture_start_with_ad_skip(
        &self,
        name: Option<&str>,
        scene: Option<&str>,
        ad_skip_enter_frames: Option<u64>,
        ad_skip_resume_frames: Option<u64>,
        ad_skip_thresholds: Option<&serde_json::Map<String, V>>,
    ) -> R<V> {
        self.start_recording_with_ad_skip(
            name,
            scene,
            None,
            ad_skip_enter_frames,
            ad_skip_resume_frames,
            ad_skip_thresholds,
        )
    }

    fn start_recording_with_ad_skip(
        &self,
        name: Option<&str>,
        scene: Option<&str>,
        desktop: Option<(&EngineSettings, &Path)>,
        ad_skip_enter_frames: Option<u64>,
        ad_skip_resume_frames: Option<u64>,
        ad_skip_thresholds: Option<&serde_json::Map<String, V>>,
    ) -> R<V> {
        if ad_skip_enter_frames == Some(0) {
            return Err("ad_skip_enter_frames must be a positive whole number".into());
        }
        if ad_skip_resume_frames == Some(0) {
            return Err("ad_skip_resume_frames must be a positive whole number".into());
        }
        let mut parsed_thresholds: Vec<(String, i64)> = Vec::new();
        if let Some(map) = ad_skip_thresholds {
            for (raw_k, raw_v) in map {
                let setting_key = if raw_k.starts_with("capture.") {
                    raw_k.clone()
                } else {
                    format!("capture.{raw_k}")
                };
                let n = raw_v
                    .as_i64()
                    .ok_or_else(|| format!("ad_skip_thresholds.{raw_k} must be an integer"))?;
                let mut probe = crate::screen_capture::analysis::FrameAnalysisConfig::default();
                probe.set_field(&setting_key, n)?;
                parsed_thresholds.push((setting_key, n));
            }
        }
        let (result, event) = {
            let mut st = self.lock();
            self.reap_finished_capture(&mut st);
            if st.capture.is_some() {
                return Err("A capture is already running".into());
            }
            let scenes = st.scene_set_mut()?;
            if let Some(target) = scene {
                let index = find_scene(scenes, target)
                    .ok_or_else(|| format!("The scene '{target}' does not exist"))?;
                scenes.active = index;
                scenes.save()?;
            }
            let name = match name {
                Some(name) if desktop.is_some() => name.to_owned(),
                Some(name) => sanitize_name(name)?,
                None => {
                    let tpl = st
                        .limits
                        .get_text("output.filename_template")
                        .unwrap_or_else(|_| "%Y-%m-%d_%H-%M-%S".into());
                    format_recording_template(&tpl, st.next_seq)
                }
            };
            let scene_name = st
                .scene_set()?
                .active_scene()
                .map(|s| s.name.clone())
                .unwrap_or_default();
            let out_dir = st
                .limits
                .get_text("output.directory")
                .ok()
                .map(|text| text.trim().to_owned())
                .filter(|text| !text.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home().join("captures"));
            let out_dir = desktop.map_or(out_dir, |(_, path)| path.to_owned());
            fs::create_dir_all(&out_dir).s()?;
            let mut settings = st.settings.clone();
            settings.basic.focus = crate::screen_capture::config::MonitorFocus::AutoDetect;
            settings.basic.capture_region = None;
            settings.basic.region_mode = "manual".to_owned();
            settings.basic.dpi_framing = true;
            settings.basic.window_method = "auto".to_owned();
            settings.basic.capture_cursor = true;
            settings.studio.encoder = match st.profile.preference.as_str() {
                "software" => EncoderPreference::Software,
                "hardware" => EncoderPreference::Hardware,
                _ => EncoderPreference::Auto,
            };
            if st.profile.codec_explicit {
                settings.studio.video_codec = st.profile.codec.clone();
                settings.studio.video_codec_explicit = true;
            }
            crate::screen_capture::settings::apply_studio(&mut settings, &st.limits)?;
            crate::screen_capture::settings::apply_overrides(&mut settings);
            if let Some((configured, _)) = desktop {
                settings = configured.clone();
            }
            if let Some(enter) = ad_skip_enter_frames {
                settings.studio.ad_skip_enter_frames = enter;
                settings.studio.ad_skip_enter_frames_explicit = true;
            }
            if let Some(resume) = ad_skip_resume_frames {
                settings.studio.ad_skip_resume_frames = resume;
                settings.studio.ad_skip_resume_frames_explicit = true;
            }
            let ad_skip_debounce =
                crate::screen_capture::studio::recorder::AdSkipDebounceConfig::resolve(
                    &settings.studio,
                    Some(&st.limits),
                );
            let mut ad_skip_analysis =
                crate::screen_capture::analysis::FrameAnalysisConfig::resolve(
                    &settings.studio,
                    Some(&st.limits),
                );
            if !parsed_thresholds.is_empty() {
                for (setting_key, n) in &parsed_thresholds {
                    ad_skip_analysis.set_field(setting_key, *n)?;
                }
                settings.studio.ad_skip_analysis = ad_skip_analysis;
                settings.studio.ad_skip_analysis_explicit = true;
            }
            let ad_skip_offline = crate::ad_breaks::thresholds_from_registry(Some(&st.limits));
            st.settings.studio.fps = settings.studio.fps;
            st.settings.studio.audio_bitrate_kbps = settings.studio.audio_bitrate_kbps;
            st.settings.studio.ad_skip_enter_frames = ad_skip_debounce.enter_frames;
            st.settings.studio.ad_skip_resume_frames = ad_skip_debounce.resume_frames;
            st.settings.studio.ad_skip_analysis = ad_skip_analysis;
            // Scene changes made before start are already in the saved scene set.
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                if scene.is_some() { ctrl.publish_scenes(st.scene_set()?, None); }
                ctrl.transition_error = None;
                ctrl.ad_skip_debounce = Some(ad_skip_debounce);
                ctrl.ad_skip_analysis = Some(ad_skip_analysis);
                ctrl.ad_skip_offline_thresholds = Some(ad_skip_offline);
                ctrl.solo_tracks = st
                    .audio
                    .iter()
                    .filter_map(|(&tid, s)| s.solo.then_some(tid))
                    .collect();
            }
            let replay_enabled = st
                .limits
                .get_bool("output.replay_buffer_enabled")
                .unwrap_or(true);
            let replay_handle = replay_enabled.then(|| st.replay.clone());
            // Preserve the explicit combined capture/stream CLI contract.
            // A saved destination alone does not start a broadcast.
            let role = if st.stream.is_none() && st.pending_stream.is_none() && std::env::var("DISC_CAPTURE_STREAM")
                .is_ok_and(|s| !s.trim().is_empty()) {
                crate::screen_capture::studio::recorder::Output::Combined
            } else {
                crate::screen_capture::studio::recorder::Output::Recording
            };
            // Start the continuous byte-accounted replay tap drainer before
            // starting the recorder so every packet and observation is drained
            // immediately without waiting for client calls.
            st.tray_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .start_feed();
            let (drainer, tap) = crate::capture_tray_replay::ReplayTapDrainer::start(
                st.tray_replay.clone(),
                st.replay_config.budget_bytes(),
            )?;
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                ctrl.replay_taps.push(tap);
            }
            let handle = match capture_engine::CaptureHandle::studio_output(
                &settings, &out_dir, &name, replay_handle, st.control.clone(), role, None,
            ) {
                Ok(handle) => handle,
                Err(err) => {
                    drainer.stop();
                    st.tray_replay
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .stop_feed();
                    return Err(err);
                }
            };
            st.tray_drainer = Some(drainer);
            let audio_source_count = st.source_count();
            let id = st.alloc_capture_id();
            st.capture = Some(RunningCapture {
                id,
                handle: crate::capture::ActiveCapture::Engine(handle),
                name: name.clone(),
                mode: "Studio".into(),
                audio_source_count,
            });
            let event = self.log(
                &mut st,
                "capture_started",
                &format!("name={name} mode=Studio scene={scene_name}"),
            );
            (
                json!({
                    "running": true,
                    "name": name,
                    "mode": "Studio",
                    "scene": scene_name,
                    "output_directory": out_dir.display().to_string(),
                    "ad_skip_enter_frames": ad_skip_debounce.enter_frames,
                    "ad_skip_resume_frames": ad_skip_debounce.resume_frames,
                    "ad_skip_thresholds": ad_skip_analysis.to_json(),
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn update_live_ad_skip_debounce(&self, reg: &crate::settings_registry::SettingsRegistry) {
        let mut st = self.lock();
        st.settings.studio.ad_skip_enter_frames_explicit = false;
        st.settings.studio.ad_skip_resume_frames_explicit = false;
        st.settings.studio.ad_skip_analysis_explicit = false;
        let resolved = crate::screen_capture::studio::recorder::AdSkipDebounceConfig::resolve(
            &st.settings.studio,
            Some(reg),
        );
        let resolved_analysis = crate::screen_capture::analysis::FrameAnalysisConfig::resolve(
            &st.settings.studio,
            Some(reg),
        );
        let resolved_offline = crate::ad_breaks::thresholds_from_registry(Some(reg));
        st.settings.studio.ad_skip_enter_frames = resolved.enter_frames;
        st.settings.studio.ad_skip_resume_frames = resolved.resume_frames;
        st.settings.studio.ad_skip_analysis = resolved_analysis;
        let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
        ctrl.ad_skip_debounce = Some(resolved);
        ctrl.ad_skip_analysis = Some(resolved_analysis);
        ctrl.ad_skip_offline_thresholds = Some(resolved_offline);
    }

    fn capture_pause_action(
        &self,
        action: crate::recording_pause::PauseAction,
    ) -> R<(crate::recording_pause::PauseStatus, V, u64)> {
        self.refresh_settings()?;
        let (controller, enabled, name, frames) = {
            let st = self.lock();
            let running = st
                .capture
                .as_ref()
                .filter(|c| !c.handle.finished())
                .ok_or("No recording is active")?;
            (
                running.handle.pause_controller(),
                st.limits
                    .get_bool("recording.pause_enabled")
                    .unwrap_or(true),
                running.name.clone(),
                running.handle.frames(),
            )
        };
        let status = crate::recording_pause::perform_action(&controller, action, enabled)?;
        let mut receipt = crate::recording_pause::status_json(&status, Some(action));
        receipt["name"] = json!(name);
        let detail = format!(
            "name={} action={} state={} pause_count={} paused_ms={} recorded_ms={}",
            receipt["name"].as_str().unwrap_or_default(),
            action.as_str(),
            status.state.as_str(),
            status.pause_count,
            status.paused_ms(),
            status.recorded_ms()
        );
        let event = {
            let mut st = self.lock();
            let kind = crate::recording_pause::event_kind(action, status.state);
            self.log(&mut st, kind, &detail)
        };
        self.evaluate_event_playbooks(&event);
        Ok((status, receipt, frames))
    }

    fn capture_pause_control(&self, action: crate::recording_pause::PauseAction) -> R<V> {
        self.capture_pause_action(action).map(|(_, receipt, _)| receipt)
    }

    fn capture_pause(&self) -> R<V> {
        self.capture_pause_control(crate::recording_pause::PauseAction::Pause)
    }

    fn capture_resume(&self) -> R<V> {
        self.capture_pause_control(crate::recording_pause::PauseAction::Resume)
    }

    fn capture_pause_toggle(&self) -> R<V> {
        self.capture_pause_control(crate::recording_pause::PauseAction::Toggle)
    }

    fn stop_receipt(name: &str, summary: &capture_engine::CaptureSummary) -> (V, String) {
        let mut detail = format!(
            "name={name} frames={} duration_ms={} output={}",
            summary.frames,
            summary.duration_ms,
            summary.output.display()
        );
        let mut receipt = json!({
            "stopped": true,
            "name": name,
            "output": summary.output.display().to_string(),
            "frames": summary.frames,
            "duration_ms": summary.duration_ms,
            "backend": summary.backend,
        });
        if let Some(sidecar) = &summary.chapters_sidecar {
            detail.push_str(&format!(" chapters={}", sidecar.display()));
            receipt["chapters_sidecar"] = json!(sidecar.display().to_string());
        }
        if !summary.warnings.is_empty() {
            for warning in &summary.warnings {
                detail.push_str(&format!("; {warning}"));
            }
            receipt["warnings"] = json!(summary.warnings);
        }
        (receipt, detail)
    }

    fn stop_active_capture(&self) -> R<CaptureStopOutcome> {
        self.stop_active_capture_if(CaptureStopFilter::Any)
    }

    fn stop_finished_capture(
        &self,
        expected_id: Option<u64>,
        engine_only: bool,
    ) -> R<CaptureStopOutcome> {
        self.stop_active_capture_if(CaptureStopFilter::Finished {
            expected_id,
            engine_only,
        })
    }

    fn stop_active_capture_if(&self, filter: CaptureStopFilter) -> R<CaptureStopOutcome> {
        self.sync_capture_switches();
        let outcome = {
            let mut st = self.lock();
            let Some(running) = st.capture.take_if(|running| match filter {
                CaptureStopFilter::Any => true,
                CaptureStopFilter::Finished {
                    expected_id,
                    engine_only,
                } => {
                    running.handle.finished()
                        && (!engine_only || running.handle.is_engine())
                        && expected_id.is_none_or(|id| running.id == id)
                }
            }) else {
                return Ok(CaptureStopOutcome::NoCapture);
            };
            let stopped_res = running.handle.stop();
            if let Some(drainer) = st.tray_drainer.take() {
                drainer.stop();
            }
            st.tray_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .stop_feed();
            match stopped_res {
                Ok(summary) => {
                    let started_at_ms = st
                        .events
                        .iter()
                        .rev()
                        .find(|e| e.kind == "capture_started")
                        .map(|e| e.at_ms)
                        .unwrap_or(0);
                    let session_events: Vec<(String, u64, String)> = st
                        .events
                        .iter()
                        .filter(|e| e.at_ms >= started_at_ms)
                        .map(|e| (e.kind.clone(), e.at_ms.saturating_sub(started_at_ms), e.detail.clone()))
                        .collect();
                    let configured_tracks = usize::try_from(
                        st.limits.get_int("studio.audio_tracks").unwrap_or(0).max(0),
                    )
                    .unwrap_or(0);
                    let recording_labels = st.control.lock().unwrap_or_else(|p| p.into_inner()).recording_labels.clone();
                    let live_audio_sources = if st.scenes.is_ok() {
                        st.source_count()
                    } else {
                        running.audio_source_count
                    };
                    let active_audio_sources = if recording_labels.is_empty() {
                        (1 + live_audio_sources).max(configured_tracks)
                    } else {
                        recording_labels.len()
                    };
                    let post = finalize_recording_deliverables(
                        &summary.output,
                        summary.frames,
                        st.settings.studio.fps.max(1),
                        &st.limits,
                        &session_events,
                        active_audio_sources.max(1),
                    );
                    let (mut receipt, detail) = Self::stop_receipt(&running.name, &summary);
                    if !recording_labels.is_empty() {
                        receipt["recording_tracks"] = json!(recording_labels);
                    }
                    let event = self.log(&mut st, "capture_stopped", &detail);
                    if !post.interchange_files.is_empty() {
                        receipt["interchange_files"] = json!(post.interchange_files);
                    }
                    if let Some(proxy) = post.proxy_output {
                        receipt["proxy_output"] = json!(proxy);
                    }
                    if let Some(remux) = post.remuxed_mp4 {
                        receipt["remuxed_mp4"] = json!(remux);
                    }
                    if !post.split_tracks.is_empty() {
                        receipt["split_tracks"] = json!(post.split_tracks);
                    }
                    Ok((receipt, summary, event))
                }
                Err(e) => {
                    let event = self.log(
                        &mut st,
                        "capture_stopped",
                        &format!("name={} result=failed: {e}", running.name),
                    );
                    Err((e, event))
                }
            }
        };
        match outcome {
            Ok((receipt, summary, event)) => {
                self.evaluate_event_playbooks(&event);
                Ok(CaptureStopOutcome::Stopped { receipt, summary })
            }
            Err((err, event)) => {
                self.evaluate_event_playbooks(&event);
                Err(err)
            }
        }
    }

    fn capture_stop(&self) -> R<V> {
        match self.stop_active_capture()? {
            CaptureStopOutcome::NoCapture => Err("No capture is running".into()),
            CaptureStopOutcome::Stopped { mut receipt, .. } => {
                let clean_copy = self
                    .lock()
                    .limits
                    .get_bool("capture.clean_copy")
                    .unwrap_or(false);
                if clean_copy {
                    let path = PathBuf::from(
                        receipt["output"].as_str().ok_or("Missing capture path")?,
                    );
                    receipt["clean_copy"] = crate::ad_breaks::capture_copy(&path)
                        .unwrap_or_else(|error| json!({"error": error}));
                }
                Ok(receipt)
            }
        }
    }

    /// Drop a chapter marker on the recording running in this process.
    fn add_chapter_marker(
        &self,
        label: Option<&str>,
        source: crate::live_chapter_markers::MarkerSource,
    ) -> R<V> {
        let mut input = serde_json::Map::new();
        input.insert("action".into(), json!("add_marker"));
        input.insert("source".into(), json!(source.as_str()));
        if let Some(label) = label.filter(|label| !label.trim().is_empty()) {
            input.insert("label".into(), json!(label));
        }
        crate::engine_cli::operation(
            crate::live_chapter_markers::OPERATION,
            &V::Object(input).to_string(),
        )
    }

    /// Split the recording running in this process at the current position.
    fn split_recording(&self) -> R<V> {
        crate::engine_cli::operation(
            crate::live_chapter_markers::OPERATION,
            &json!({"action": "split_now"}).to_string(),
        )
    }

    fn stream_start(&self, endpoint: Option<&str>) -> R<V> {
        let (mut result, event, auto_record) = {
            let mut st = self.lock();
            if let Some(previous) = st.stream.take_if(|s| s.handle.finished()) {
                let detail = match previous.handle.stop() {
                    Ok(saved) => format!("Saved {}", saved.output.display()),
                    Err(error) => format!("Stream interrupted: {error}"),
                };
                self.log(&mut st, "stream_stopped", &detail);
            }
            if st.stream.is_some() || st.pending_stream.is_some() {
                return Err("A stream is already running".into());
            }
            st.scene_set()?;
            let mut settings = st.settings.clone();
            settings.basic.focus = crate::screen_capture::config::MonitorFocus::AutoDetect;
            settings.basic.capture_region = None;
            settings.basic.region_mode = "manual".to_owned();
            settings.basic.dpi_framing = true;
            settings.basic.window_method = "auto".to_owned();
            settings.basic.capture_cursor = true;
            settings.studio.encoder = match st.profile.preference.as_str() {
                "software" => EncoderPreference::Software,
                "hardware" => EncoderPreference::Hardware,
                _ => EncoderPreference::Auto,
            };
            if st.profile.codec_explicit {
                settings.studio.video_codec = st.profile.codec.clone();
                settings.studio.video_codec_explicit = true;
            }
            crate::screen_capture::settings::apply_studio(&mut settings, &st.limits)?;
            crate::screen_capture::settings::apply_overrides(&mut settings);
            if let Some(endpoint) = endpoint.filter(|e| !e.trim().is_empty()) {
                settings.studio.stream_endpoint = endpoint.to_string();
            }
            if settings.studio.stream_endpoint.trim().is_empty() {
                return Err("Configure a stream endpoint before starting streaming".into());
            }
            crate::screen_capture::studio::stream::Endpoint::parse(&settings.studio.stream_endpoint)
                .map_err(|_| "Invalid stream endpoint")?;
            let name = format!("stream-{}", now_ms());
            let cancel = Arc::new(AtomicBool::new(false));
            st.pending_stream = Some(cancel.clone());
            let control = st.control.clone();
            // Network setup and a source waiting for its first picture must
            // leave the status, scene and recording controls responsive.
            drop(st);
            let opened = capture_engine::CaptureHandle::studio_output(
                &settings, Path::new(""), &name, None, control,
                crate::screen_capture::studio::recorder::Output::Stream,
                Some(cancel.clone()),
            );
            let mut st = self.lock();
            st.pending_stream = None;
            let handle = opened?;
            if cancel.load(Ordering::Acquire) {
                drop(st);
                let _ = handle.stop();
                return Err("Stream start cancelled".into());
            }
            let audio_source_count = st.source_count();
            let id = st.alloc_capture_id();
            st.stream = Some(RunningCapture {
                id,
                handle: crate::capture::ActiveCapture::Engine(handle),
                name: name.clone(),
                mode: "Studio".into(),
                audio_source_count,
            });
            let auto_record = st
                .limits
                .get_bool("studio.auto_record_when_streaming")
                .unwrap_or(false)
                && !st.capture_running();
            let event = self.log(&mut st, "stream_started", &format!("name={name}"));
            (json!({"running": true, "name": name, "auto_record": auto_record}), event, auto_record)
        };
        self.evaluate_event_playbooks(&event);
        if auto_record {
            match self.capture_start(None, None) {
                Ok(cap) => result["recording"] = cap,
                Err(err) => result["recording_error"] = json!(err),
            }
        }
        Ok(result)
    }

    fn stream_stop(&self) -> R<V> {
        let (mut result, event, stop_rec) = {
            let mut st = self.lock();
            if let Some(cancel) = &st.pending_stream {
                cancel.store(true, Ordering::Release);
                return Ok(json!({"running":false,"cancelling":true}));
            }
            let running = st.stream.take().ok_or("No stream is running")?;
            let summary = running.handle.stop()?;
            let keep_rec = st
                .limits
                .get_bool("studio.keep_recording_when_stream_stops")
                .unwrap_or(true);
            let stop_rec = !keep_rec && st.capture_running();
            let (mut receipt, detail) = Self::stop_receipt(&running.name, &summary);
            receipt["running"] = json!(false);
            if summary.output.as_os_str().is_empty() {
                receipt["output"] = V::Null;
            }
            let event = self.log(&mut st, "stream_stopped", &detail);
            (receipt, event, stop_rec)
        };
        self.evaluate_event_playbooks(&event);
        if stop_rec {
            match self.capture_stop() {
                Ok(stopped_cap) => result["recording_stopped"] = stopped_cap,
                Err(err) => result["recording_error"] = json!(err),
            }
        }
        Ok(result)
    }

    fn stream_toggle(&self, endpoint: Option<&str>) -> R<V> {
        let running = {
            let st = self.lock();
            st.pending_stream.is_some() || st.stream_running()
        };
        if running {
            self.stream_stop()
        } else {
            self.stream_start(endpoint)
        }
    }

    fn scene_switch(&self, target: &str) -> R<V> {
        self.take_scene(target, &json!({})).map(|(value, _)| value)
    }

    fn scene_index(scenes: &SceneSet, target: &str) -> R<usize> {
        match target.parse::<usize>() {
            Ok(i) if i < scenes.scenes.len() => Ok(i),
            Ok(_) => Err(format!("The scene set holds {} scenes", scenes.scenes.len())),
            Err(_) => find_scene(scenes, target)
                .ok_or_else(|| format!("The scene '{target}' does not exist")),
        }
    }

    fn take_scene(&self, target: &str, options: &V) -> R<(V, transition::Prepared)> {
        // Decode before publishing. An invalid point or unreadable clip leaves
        // the active scene, running outputs and global selection unchanged.
        let (index, scene, settings) = {
            let st = self.lock();
            let scenes = st.scene_set()?;
            let index = Self::scene_index(scenes, target)?;
            (index, scenes.scenes[index].clone(), st.transition_settings()?)
        };
        let effect = transition::prepare(&settings, &scene, options)?;
        let tr_kind = transition::label(&effect);
        let tr_dur = effect.duration_of();
        let name = scene.name.clone();
        let (result, event) = {
            let mut st = self.lock();
            let scenes = st.scene_set()?;
            if scenes.scenes.get(index) != Some(&scene) {
                return Err("The destination scene changed while its media was loading".into());
            }
            let mut next = scenes.clone();
            next.active = index;
            let count = next.scenes.len();
            next.save()?;
            st.scenes = Ok(next);
            let switched_sources = st.source_count();
            if let Some(cap) = st.capture.as_mut() {
                cap.audio_source_count = switched_sources;
            }
            if let Some(stream) = st.stream.as_mut() {
                stream.audio_source_count = switched_sources;
            }
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                if let Ok(scenes) = &st.scenes {
                    ctrl.publish_scenes(scenes, Some(effect.clone()));
                }
                ctrl.transition_error = None;
            }
            crate::output_projector::notify_live_refresh();
            let event = self.log(
                &mut st,
                "scene_switched",
                &format!("index={index} name={name} transition={tr_kind} duration_ms={tr_dur}"),
            );
            (
                json!({
                    "active": index,
                    "name": name,
                    "count": count,
                    "transition": tr_kind,
                    "duration_ms": tr_dur,
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok((result, effect))
    }

    fn transition_override(&self, target: &str, options: Option<V>) -> R<V> {
        let mut st = self.lock();
        let index = Self::scene_index(st.scene_set()?, target)?;
        if let Some(values) = &options {
            if values.as_object().is_some_and(|obj| obj.is_empty()) {
                return Err("Supply transition parameters or clear the override".into());
            }
            transition::apply(&mut st.limits.clone(), values)?;
        }
        let mut next = st.scene_set()?.clone();
        next.scenes[index].transition_override = options;
        next.save()?;
        let scene_name = next.scenes[index].name.clone();
        let override_val = next.scenes[index].transition_override.clone();
        st.scenes = Ok(next);
        Ok(json!({"scene":scene_name, "transition_override":override_val}))
    }

    fn transition_frame(&self, request: &V) -> R<V> {
        use base64::Engine;
        let elapsed = request["elapsed_ms"].as_u64().ok_or("Provide elapsed_ms")?;
        let (scenes, settings) = {
            let st = self.lock();
            (st.scene_set()?.clone(), st.transition_settings()?)
        };
        let source = match request.get("from") {
            Some(value) => Self::scene_index(&scenes, value.as_str().ok_or("Expected a source scene")?)?,
            None => scenes.active,
        };
        let target = Self::scene_index(&scenes, field(request, "scene")?)?;
        let effect = transition::prepare(&settings, &scenes.scenes[target], &transition::parameters(request)?)?;
        let from = format!("scene:{}", scenes.scenes[source].name);
        let to = format!("scene:{}", scenes.scenes[target].name);
        let mut feed = crate::projector_feed::ProjectorFeed::from_scenes(scenes, None);
        let mut frame = blend_transition_frames(&feed.frame_for(&from)?, &feed.frame_for(&to)?, &effect, elapsed)?;
        for pixel in frame.bgra.chunks_exact_mut(4) { pixel.swap(0,2); }
        let gains = effect.scene_audio().gains(elapsed, effect.duration_of());
        Ok(json!({
            "width":frame.width, "height":frame.height, "elapsed_ms":elapsed,
            "transition":transition::label(&effect), "duration_ms":effect.duration_of(),
            "rgba_base64":base64::engine::general_purpose::STANDARD.encode(&frame.bgra),
            "audio_gains":gains,
        }))
    }

    fn scene_new(&self, name: &str, width: Option<u64>, height: Option<u64>) -> R<V> {
        let (result, event) = {
            let mut st = self.lock();
            let scenes = st.scene_set()?;
            let name = sanitize_name(name)?;
            let (width, height) = match (width, height) {
                (Some(w), Some(h)) => (w, h),
                (None, None) => {
                    use crate::settings_registry::Origin;
                    let explicit_cw = st.limits.get_with_origin("video.canvas_width").ok().and_then(|(v, o)| {
                        matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
                            .then(|| v.as_int())
                            .flatten()
                    });
                    let explicit_ch = st.limits.get_with_origin("video.canvas_height").ok().and_then(|(v, o)| {
                        matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
                            .then(|| v.as_int())
                            .flatten()
                    });
                    if let (Some(cw), Some(ch)) = (explicit_cw, explicit_ch) {
                        (cw.max(2) as u64, ch.max(2) as u64)
                    } else {
                        let scene =
                            scenes.active_scene().ok_or("The scene set holds no active scene")?;
                        (scene.width as u64, scene.height as u64)
                    }
                }
                _ => return Err("Provide both a width and a height, or neither".into()),
            };
            if width == 0 || height == 0 || width > u32::MAX as u64 || height > u32::MAX as u64 {
                return Err("The canvas extents must be positive and fit the scene format".into());
            }
            if width % 2 != 0 || height % 2 != 0 {
                return Err("The canvas extents must be even".into());
            }
            if scenes.scenes.iter().any(|s| s.name == name) {
                return Err(format!("The scene '{name}' already exists"));
            }
            let mut scene = Scene::new(&name, width as u32, height as u32);
            scene.layers.push(Layer::full_canvas(
                "Backdrop",
                SourceSpec {
                    kind: SourceKind::Color,
                    id: "color".into(),
                },
                width as u32,
                height as u32,
            ));
            scene.validate()?;
            let scenes = st.scene_set_mut()?;
            let active = scenes.scenes.len();
            scenes.scenes.push(scene);
            scenes.active = active;
            scenes.save()?;
            let published = scenes.clone();
            st.control.lock().unwrap_or_else(|e| e.into_inner()).publish_scenes(&published, None);
            crate::output_projector::notify_live_refresh();
            let event = self.log(
                &mut st,
                "scene_created",
                &format!("name={name} {width}x{height}"),
            );
            (
                json!({"active": active, "name": name, "width": width, "height": height}),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn source_switch(
        &self,
        kind: &str,
        id: Option<&str>,
        layer_name: Option<&str>,
        scene: Option<&str>,
    ) -> R<V> {
        self.source_switch_with_options(kind, id, layer_name, scene, false)
    }

    fn source_switch_with_options(
        &self,
        kind: &str,
        id: Option<&str>,
        layer_name: Option<&str>,
        scene: Option<&str>,
        hide_existing_layers: bool,
    ) -> R<V> {
        let kind = SourceKind::parse(kind).ok_or_else(|| {
            format!(
                "The source kind '{kind}' is not one of screen, window, game_capture, camera, microphone, audio_output, app_audio, media, image, text, browser, srt, rist, network_stream, whep_stream, sdi, color or web_page"
            )
        })?;
        let (result, event) = {
            let mut st = self.lock();
            let (index, canvas, scene_name, is_active) = {
                let scenes = st.scene_set_mut()?;
                let index = match scene {
                    Some(target) => find_scene(scenes, target)
                        .ok_or_else(|| format!("The scene '{target}' does not exist"))?,
                    None => scenes.active,
                };
                let canvas = (scenes.scenes[index].width, scenes.scenes[index].height);
                let scene_name = scenes.scenes[index].name.clone();
                let is_active = index == scenes.active;
                (index, canvas, scene_name, is_active)
            };
            let id = match (kind, id) {
                (SourceKind::MediaFile, Some(path)) if Path::new(path).is_file() => path.to_string(),
                (SourceKind::MediaFile, _) => return Err("Media source needs an existing file path".into()),
                (SourceKind::Image | SourceKind::ImageSlideshow, Some(spec)) => {
                    let clean = spec.trim();
                    if clean.is_empty() {
                        return Err("Image source needs a file path or directory".into());
                    }
                    clean.to_string()
                }
                (SourceKind::Image | SourceKind::ImageSlideshow, None) => return Err("Image source needs a file path or directory".into()),
                (SourceKind::NetworkStream, Some(url)) => {
                    disc_library::stream_ingest::StreamProtocol::detect(url.trim())?;
                    url.trim().to_owned()
                }
                (SourceKind::WhepStream, Some(target)) => {
                    crate::screen_capture::studio::whep::parse_source_target(target)?;
                    target.trim().to_owned()
                }
                (SourceKind::NetworkStream | SourceKind::WhepStream, None) => {
                    return Err("Stream source needs an endpoint".into());
                }
                (SourceKind::Text, Some(spec)) => spec.trim().to_string(),
                (SourceKind::Text, None) => "text:Live".to_string(),
                (SourceKind::Browser, Some(spec)) => {
                    let clean = spec.trim();
                    if clean.is_empty() {
                        return Err("Browser source needs an http(s):// URL, HTML file, or html:<markup>".into());
                    }
                    clean.to_string()
                }
                (SourceKind::Browser, None) => return Err("Browser source needs a URL, HTML file, or markup".into()),
                (SourceKind::GameCapture, Some(spec)) => spec.trim().to_string(),
                (SourceKind::GameCapture, None) => "game_capture:any_fullscreen".to_string(),
                (SourceKind::NetworkStream, Some(url)) if !url.trim().is_empty() => url.trim().to_string(),
                (SourceKind::WhepStream, Some(target)) if !target.trim().is_empty() => target.trim().to_string(),
                (SourceKind::Srt, Some(endpoint)) => {
                    if !matches!(crate::screen_capture::studio::stream::Endpoint::parse(endpoint)?, crate::screen_capture::studio::stream::Endpoint::Srt { .. }) {
                        return Err("SRT source needs an srt endpoint".into());
                    }
                    endpoint.to_string()
                }
                (SourceKind::Srt, None) => return Err("SRT source needs an endpoint".into()),
                (SourceKind::WebPage, Some(spec)) => {
                    let trimmed = spec.trim();
                    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("web_page") {
                        let fallback = st.limits.get_text("web_page.url").unwrap_or_default();
                        if fallback.trim().is_empty() {
                            return Err(
                                "Web page source requires a URL or local document path".into(),
                            );
                        }
                        crate::web_page::scene_source_request(
                            fallback.trim(),
                            canvas.0,
                            canvas.1,
                            Some(&st.limits),
                        )?;
                        fallback.trim().to_string()
                    } else {
                        crate::web_page::scene_source_request(
                            trimmed,
                            canvas.0,
                            canvas.1,
                            Some(&st.limits),
                        )?;
                        trimmed.to_string()
                    }
                }
                (SourceKind::WebPage, None) => {
                    let fallback = st.limits.get_text("web_page.url").unwrap_or_default();
                    if fallback.trim().is_empty() {
                        return Err(
                            "Web page source requires a URL or local document path".into(),
                        );
                    }
                    crate::web_page::scene_source_request(
                        fallback.trim(),
                        canvas.0,
                        canvas.1,
                        Some(&st.limits),
                    )?;
                    fallback.trim().to_string()
                }
                (SourceKind::ApplicationAudio, None) => {
                    return Err("Application audio needs a process identifier or application name".into());
                }
                (SourceKind::AudioOutput | SourceKind::ApplicationAudio, Some(raw)) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
                        return Err("Desktop or application audio source id must be a non-empty printable identifier".into());
                    }
                    trimmed.to_string()
                }
                (SourceKind::Rist, Some(endpoint)) => {
                    if !matches!(
                        crate::screen_capture::studio::stream::Endpoint::parse(endpoint)?,
                        crate::screen_capture::studio::stream::Endpoint::Rist { .. }
                    ) {
                        return Err("RIST source needs a rist:// endpoint".into());
                    }
                    endpoint.to_string()
                }
                (SourceKind::Rist, None) => return Err("RIST source needs an endpoint".into()),
                (_, Some(id)) => sanitize_name(id)?,
                (_, None) => kind.name().to_string(),
            };
            let layer_name = match layer_name {
                Some(name) => sanitize_name(name)?,
                None => kind.name().to_string(),
            };
            let published_scenes = {
                let scenes = st.scene_set_mut()?;
                if hide_existing_layers {
                    for layer in &mut scenes.scenes[index].layers {
                        layer.visible = false;
                    }
                }
                scenes.scenes[index].layers.push(Layer::full_canvas(
                    &layer_name,
                    SourceSpec {
                        kind,
                        id: id.clone(),
                    },
                    canvas.0,
                    canvas.1,
                ));
                scenes.save()?;
                if is_active {
                    Some(scenes.clone())
                } else {
                    None
                }
            };
            crate::output_projector::notify_live_refresh();
            // Preview and pinned camera feeds can use a non-program scene.
            let published = st.scene_set()?.clone();
            st.control.lock().unwrap_or_else(|p| p.into_inner()).publish_scenes(&published, None);
            let configured_tracks = st.limits.get_int("studio.audio_tracks").unwrap_or(0);
            if configured_tracks == 0 || st.source_count() > 0 {
                st.track_count = st.track_count.max(1 + st.mixer_sources().len() as u64);
            }
            let event = self.log(
                &mut st,
                "source_switched",
                &format!(
                    "scene={scene_name} kind={} id={id} layer={layer_name}",
                    kind.name()
                ),
            );
            let layers: Vec<V> = st.scene_set()?.scenes[index]
                .layers
                .iter()
                .map(|layer| {
                    json!({"name": layer.name, "source": layer.source.id, "kind": layer.source.kind.name()})
                })
                .collect();
            (json!({"scene": scene_name, "layers": layers}), event)
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn layer_transform(
        &self,
        scene: Option<&str>,
        layer_name: &str,
        raw_x: i32,
        raw_y: i32,
        width: Option<u32>,
        height: Option<u32>,
    ) -> R<V> {
        let mut st = self.lock();
        let scenes = st.scene_set()?;
        let index = match scene {
            Some(target) => find_scene(scenes, target)
                .ok_or_else(|| format!("The scene '{target}' does not exist"))?,
            None => scenes.active,
        };
        let canvas_w = scenes.scenes[index].width as i32;
        let canvas_h = scenes.scenes[index].height as i32;
        let snapping = st
            .limits
            .get_bool("studio.snapping_enabled")
            .unwrap_or(true);
        let snap_px = st
            .limits
            .get_int("studio.snap_distance_px")
            .unwrap_or(10)
            .max(0) as i32;
        let scenes = st.scene_set_mut()?;
        let layer = scenes.scenes[index]
            .layers
            .iter_mut()
            .find(|l| l.name == layer_name)
            .ok_or_else(|| format!("The layer '{layer_name}' does not exist"))?;
        let lw = width.unwrap_or(layer.transform.width).max(1);
        let lh = height.unwrap_or(layer.transform.height).max(1);
        let snap_coord = |pos: i32, extent: i32, canvas_ext: i32| -> (i32, bool) {
            if !snapping || snap_px == 0 {
                return (pos, false);
            }
            let candidates = [0, (canvas_ext - extent) / 2, canvas_ext - extent];
            for guide in candidates {
                if (pos - guide).abs() <= snap_px {
                    return (guide, pos != guide);
                }
            }
            (pos, false)
        };
        let (sx, snapped_x) = snap_coord(raw_x, lw as i32, canvas_w);
        let (sy, snapped_y) = snap_coord(raw_y, lh as i32, canvas_h);
        layer.transform.x = sx;
        layer.transform.y = sy;
        layer.transform.width = lw;
        layer.transform.height = lh;
        scenes.scenes[index].validate()?;
        let scene_name = scenes.scenes[index].name.clone();
        scenes.save()?;
        let published = scenes.clone();
        st.control.lock().unwrap_or_else(|p| p.into_inner()).publish_scenes(&published, None);
        Ok(json!({
            "scene": scene_name,
            "layer": layer_name,
            "x": sx,
            "y": sy,
            "width": lw,
            "height": lh,
            "snapped": snapped_x || snapped_y,
            "snapping_enabled": snapping,
            "snap_distance_px": snap_px,
        }))
    }

    fn audio_mute(&self, track: u64, mute: Option<bool>) -> R<V> {
        let (result, event) = {
            let mut st = self.lock();
            let state = audio_track(&mut st, track)?;
            state.muted = mute.unwrap_or(!state.muted);
            let (muted, gain_db, solo) = (state.muted, state.gain_db, state.solo);
            st.control.lock().unwrap_or_else(|p| p.into_inner()).tracks.insert(track, (muted, gain_db));
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!("track={track} muted={muted} solo={solo} gain_db={gain_db}"),
            );
            (json!({"track": track, "muted": muted, "solo": solo, "gain_db": gain_db}), event)
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn audio_solo(&self, track: u64, solo: Option<bool>) -> R<V> {
        let (result, event) = {
            let mut st = self.lock();
            let state = audio_track(&mut st, track)?;
            state.solo = solo.unwrap_or(!state.solo);
            let (muted, gain_db, now_solo) = (state.muted, state.gain_db, state.solo);
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                if now_solo {
                    ctrl.solo_tracks.insert(track);
                } else {
                    ctrl.solo_tracks.remove(&track);
                }
            }
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!("track={track} solo={now_solo} muted={muted} gain_db={gain_db}"),
            );
            (
                json!({"track": track, "solo": now_solo, "muted": muted, "gain_db": gain_db}),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn audio_gain(&self, track: u64, gain_db: f64) -> R<V> {
        if !gain_db.is_finite() {
            return Err("The track gain must be a finite number of decibels".into());
        }
        let (result, event) = {
            let mut st = self.lock();
            let defaults = st.limits.get_text("studio_audio_mixer").map_err(|e| e.to_string())?;
            let options = serde_json::from_str(&defaults).map_err(|e| format!("studio.json: studio_audio_mixer: {e}"))?;
            crate::sound::check_gain(&options, gain_db)?;
            let state = audio_track(&mut st, track)?;
            state.gain_db = gain_db;
            let (muted, gain_db) = (state.muted, state.gain_db);
            st.control.lock().unwrap_or_else(|p| p.into_inner()).tracks.insert(track, (muted, gain_db));
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!("track={track} muted={muted} gain_db={gain_db}"),
            );
            (json!({"track": track, "muted": muted, "gain_db": gain_db}), event)
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn audio_balance(
        &self,
        track: u64,
        balance: f64,
        pan_law: Option<&str>,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        if !balance.is_finite() || !(-1.0..=1.0).contains(&balance) {
            return Err("The track balance must be a finite number between -1.0 and 1.0".into());
        }
        let parsed_law = match pan_law {
            None => None,
            Some(raw) => Some(
                disc_library::studio_audio_mixer::PanLaw::parse(raw).ok_or_else(|| {
                    format!(
                        "Unknown pan_law '{raw}'; use one of: balance, constant_power, equal_power_balance"
                    )
                })?,
            ),
        };
        if let Some(ms) = smoothing_ms {
            if !ms.is_finite() || ms < 0.0 {
                return Err("smoothing_ms must be a finite non-negative number".into());
            }
        }
        let (result, event) = {
            let mut st = self.lock();
            let state = audio_track(&mut st, track)?;
            state.balance = balance;
            if let Some(law) = parsed_law {
                state.pan_law = law;
            }
            if let Some(ms) = smoothing_ms {
                state.smoothing_ms = ms;
            }
            let cfg = state.to_balance_sync();
            let (muted, solo, gain_db) = (state.muted, state.solo, state.gain_db);
            st.control
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .track_balance
                .insert(track, cfg);
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!(
                    "track={track} balance={} pan_law={} mono_downmix={} sync_offset_ms={}",
                    cfg.balance,
                    cfg.pan_law.as_str(),
                    cfg.mono_downmix,
                    cfg.sync_offset_ms
                ),
            );
            (
                json!({
                    "track": track,
                    "muted": muted,
                    "solo": solo,
                    "gain_db": gain_db,
                    "balance": cfg.balance,
                    "pan_law": cfg.pan_law.as_str(),
                    "mono_downmix": cfg.mono_downmix,
                    "sync_offset_ms": cfg.sync_offset_ms,
                    "smoothing_ms": cfg.smoothing_ms,
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn audio_mono_downmix(
        &self,
        track: u64,
        mono_downmix: Option<bool>,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        if let Some(ms) = smoothing_ms {
            if !ms.is_finite() || ms < 0.0 {
                return Err("smoothing_ms must be a finite non-negative number".into());
            }
        }
        let (result, event) = {
            let mut st = self.lock();
            let state = audio_track(&mut st, track)?;
            state.mono_downmix = mono_downmix.unwrap_or(!state.mono_downmix);
            if let Some(ms) = smoothing_ms {
                state.smoothing_ms = ms;
            }
            let cfg = state.to_balance_sync();
            let (muted, solo, gain_db) = (state.muted, state.solo, state.gain_db);
            st.control
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .track_balance
                .insert(track, cfg);
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!(
                    "track={track} mono_downmix={} balance={} pan_law={} sync_offset_ms={}",
                    cfg.mono_downmix,
                    cfg.balance,
                    cfg.pan_law.as_str(),
                    cfg.sync_offset_ms
                ),
            );
            (
                json!({
                    "track": track,
                    "muted": muted,
                    "solo": solo,
                    "gain_db": gain_db,
                    "balance": cfg.balance,
                    "pan_law": cfg.pan_law.as_str(),
                    "mono_downmix": cfg.mono_downmix,
                    "sync_offset_ms": cfg.sync_offset_ms,
                    "smoothing_ms": cfg.smoothing_ms,
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn audio_sync_offset(
        &self,
        track: u64,
        sync_offset_ms: f64,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        if !sync_offset_ms.is_finite() {
            return Err("sync_offset_ms must be a finite number of milliseconds".into());
        }
        if let Some(ms) = smoothing_ms {
            if !ms.is_finite() || ms < 0.0 {
                return Err("smoothing_ms must be a finite non-negative number".into());
            }
        }
        let policy = crate::engine_cli::effective_memory_budget_policy()
            .unwrap_or_else(|_| disc_library::memory_budget::shared_system_policy());
        let (result, event) = {
            let mut st = self.lock();
            let configured = st.limits.get_int("studio.audio_tracks").map_err(|e| e.to_string())?;
            if track == 0 || (configured > 0 && track > st.track_count) {
                return Err(format!("The studio carries {} audio tracks numbered from 1", st.track_count));
            }
            validate_live_track_sync_budget(&st, &policy, track, sync_offset_ms)?;
            let state = audio_track(&mut st, track)?;
            state.sync_offset_ms = sync_offset_ms;
            if let Some(ms) = smoothing_ms {
                state.smoothing_ms = ms;
            }
            let cfg = state.to_balance_sync();
            let (muted, solo, gain_db) = (state.muted, state.solo, state.gain_db);
            st.control
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .track_balance
                .insert(track, cfg);
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!(
                    "track={track} sync_offset_ms={} balance={} pan_law={} mono_downmix={}",
                    cfg.sync_offset_ms,
                    cfg.balance,
                    cfg.pan_law.as_str(),
                    cfg.mono_downmix
                ),
            );
            (
                json!({
                    "track": track,
                    "muted": muted,
                    "solo": solo,
                    "gain_db": gain_db,
                    "balance": cfg.balance,
                    "pan_law": cfg.pan_law.as_str(),
                    "mono_downmix": cfg.mono_downmix,
                    "sync_offset_ms": cfg.sync_offset_ms,
                    "smoothing_ms": cfg.smoothing_ms,
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn audio_source_mix(
        &self,
        track: u64,
        gain_db: Option<f64>,
        mute: Option<bool>,
        solo: Option<bool>,
        balance: Option<f64>,
        pan_law: Option<&str>,
        mono_downmix: Option<bool>,
        sync_offset_ms: Option<f64>,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        if let Some(g) = gain_db {
            if !g.is_finite() {
                return Err("The track gain must be a finite number of decibels".into());
            }
        }
        if let Some(b) = balance {
            if !b.is_finite() || !(-1.0..=1.0).contains(&b) {
                return Err("The track balance must be a finite number between -1.0 and 1.0".into());
            }
        }
        let parsed_law = match pan_law {
            None => None,
            Some(raw) => Some(
                disc_library::studio_audio_mixer::PanLaw::parse(raw).ok_or_else(|| {
                    format!(
                        "Unknown pan_law '{raw}'; use one of: balance, constant_power, equal_power_balance"
                    )
                })?,
            ),
        };
        if let Some(off) = sync_offset_ms {
            if !off.is_finite() {
                return Err("sync_offset_ms must be a finite number of milliseconds".into());
            }
        }
        if let Some(ms) = smoothing_ms {
            if !ms.is_finite() || ms < 0.0 {
                return Err("smoothing_ms must be a finite non-negative number".into());
            }
        }
        let policy = if sync_offset_ms.is_some() {
            Some(
                crate::engine_cli::effective_memory_budget_policy()
                    .unwrap_or_else(|_| disc_library::memory_budget::shared_system_policy()),
            )
        } else {
            None
        };
        let (result, event) = {
            let mut st = self.lock();
            if let Some(g) = gain_db {
                let defaults = st.limits.get_text("studio_audio_mixer").map_err(|e| e.to_string())?;
                let options = serde_json::from_str(&defaults)
                    .map_err(|e| format!("studio.json: studio_audio_mixer: {e}"))?;
                crate::sound::check_gain(&options, g)?;
            }
            if let (Some(off), Some(policy)) = (sync_offset_ms, policy.as_ref()) {
                let configured = st.limits.get_int("studio.audio_tracks").map_err(|e| e.to_string())?;
                if track == 0 || (configured > 0 && track > st.track_count) {
                    return Err(format!("The studio carries {} audio tracks numbered from 1", st.track_count));
                }
                validate_live_track_sync_budget(&st, policy, track, off)?;
            }
            let state = audio_track(&mut st, track)?;
            if let Some(g) = gain_db {
                state.gain_db = g;
            }
            if let Some(m) = mute {
                state.muted = m;
            }
            if let Some(s) = solo {
                state.solo = s;
            }
            if let Some(b) = balance {
                state.balance = b;
            }
            if let Some(l) = parsed_law {
                state.pan_law = l;
            }
            if let Some(md) = mono_downmix {
                state.mono_downmix = md;
            }
            if let Some(off) = sync_offset_ms {
                state.sync_offset_ms = off;
            }
            if let Some(ms) = smoothing_ms {
                state.smoothing_ms = ms;
            }
            let cfg = state.to_balance_sync();
            let (muted, now_solo, cur_gain) = (state.muted, state.solo, state.gain_db);
            {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                ctrl.tracks.insert(track, (muted, cur_gain));
                if now_solo {
                    ctrl.solo_tracks.insert(track);
                } else {
                    ctrl.solo_tracks.remove(&track);
                }
                ctrl.track_balance.insert(track, cfg);
            }
            let event = self.log(
                &mut st,
                "audio_track_changed",
                &format!(
                    "track={track} muted={muted} solo={now_solo} gain_db={cur_gain} balance={} pan_law={} mono_downmix={} sync_offset_ms={}",
                    cfg.balance,
                    cfg.pan_law.as_str(),
                    cfg.mono_downmix,
                    cfg.sync_offset_ms
                ),
            );
            (
                json!({
                    "track": track,
                    "muted": muted,
                    "solo": now_solo,
                    "gain_db": cur_gain,
                    "balance": cfg.balance,
                    "pan_law": cfg.pan_law.as_str(),
                    "mono_downmix": cfg.mono_downmix,
                    "sync_offset_ms": cfg.sync_offset_ms,
                    "smoothing_ms": cfg.smoothing_ms,
                }),
                event,
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn encode_profile_select(&self, codec: &str, preference: Option<&str>) -> R<V> {
        let codec = codec.to_ascii_lowercase();
        if !CODECS.contains(&codec.as_str()) {
            return Err(format!("The codec '{codec}' is not one of h264, hevc or av1"));
        }
        let (result, event) = {
            let mut st = self.lock();
            let preference = match preference.unwrap_or(st.profile.preference.as_str()) {
                p @ ("auto" | "software" | "hardware") => p.to_string(),
                other => {
                    return Err(format!(
                        "The encoder preference '{other}' is not one of auto, software or hardware"
                    ))
                }
            };
            st.profile = EncodeProfile {
                codec: codec.clone(),
                codec_explicit: true,
                preference: preference.clone(),
            };
            st.settings.studio.video_codec = codec.clone();
            st.settings.studio.video_codec_explicit = true;
            st.settings.basic.video_codec = codec.clone();
            st.settings.basic.video_codec_explicit = true;
            save_profile(&st.profile)?;
            let event = self.log(
                &mut st,
                "encode_profile_selected",
                &format!("codec={codec} preference={preference}"),
            );
            (json!({"codec": codec, "preference": preference}), event)
        };
        self.evaluate_event_playbooks(&event);
        Ok(result)
    }

    fn replay_save(
        &self,
        duration_seconds: u64,
        width: Option<u64>,
        height: Option<u64>,
        name: Option<&str>,
        source_wav: Option<&str>,
        resource_mode: Option<&str>,
        container: Option<&str>,
        output_dir: Option<&str>,
        name_pattern: Option<&str>,
    ) -> R<V> {
        let mut st = self.lock();
        let configured_container = st.limits.get_text("output.container").ok();
        let extension = replay_container_extension(container, configured_container.as_deref())?;
        if let Some(raw_mode) = resource_mode {
            let parsed = crate::memory_budget::ResourceMode::parse_strict(raw_mode)
                .ok_or_else(|| format!("Unknown memory budget mode {raw_mode}"))?;
            st.replay_resource_mode = Some(parsed);
        }
        st.sync_replay_budget();
        let policy = st.replay_policy();
        let minimum = st.limits.get_int("studio.replay_min_seconds").unwrap() as u64;
        let maximum = st.limits.get_int("studio.replay_max_seconds").unwrap() as u64;
        if duration_seconds < minimum {
            return Err(format!("Replay duration must be at least {minimum} seconds"));
        }
        if maximum != 0 && duration_seconds > maximum {
            return Err(format!("A replay clip holds at most {maximum} seconds"));
        }
        let canvas = match (width, height) {
            (Some(w), Some(h)) => {
                if w % 2 != 0 || h % 2 != 0 {
                    return Err("The clip canvas must have even extents".into());
                }
                if w == 0 || h == 0 || w > u32::MAX as u64 || h > u32::MAX as u64 {
                    return Err("The clip canvas extents must be positive and fit the scene format".into());
                }
                Some((w, h))
            }
            (None, None) => None,
            _ => return Err("Provide both a width and a height, or neither".into()),
        };
        if let Some(name) = name { sanitize_name(name)?; }
        let window_ms = duration_seconds.checked_mul(1000).ok_or("Replay duration overflows milliseconds")?;
        // A clip longer than the ring's window grows the window first while
        // preserving the user's configured memory budget and current capture
        // mode (Basic or Professional).
        let grown = if st.replay_config.retention_ms() < window_ms {
            let config = ReplayConfig::new(
                st.replay_config.mode(),
                window_ms,
                st.replay_config.budget_bytes(),
            )
            .map_err(|e| e.to_string())?;
            st.replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .reconfigure(config);
            st.replay_config = config;
            true
        } else {
            false
        };
        // One output location and one name decide every replay save: the
        // request may carry them, the settings registry supplies the defaults,
        // and the product default folder is the last resort.
        let replay_prefix = st
            .limits
            .get_text("output.replay_prefix")
            .ok()
            .and_then(|p| sanitize_name(p.trim()).ok())
            .unwrap_or_else(|| "replay".to_owned());
        let configured_directory = st
            .limits
            .get_text("output.replay_directory")
            .unwrap_or_default();
        let configured_pattern = st
            .limits
            .get_text("output.replay_name_pattern")
            .unwrap_or_default();
        let dir = replay_output_directory(
            output_dir,
            &configured_directory,
            &home().join("replay-clips"),
        );
        fs::create_dir_all(&dir).s()?;
        let now = now_ms();
        let configured_pattern = configured_pattern.trim();
        // An explicit name_pattern in the request wins; otherwise an explicit
        // name in the request keeps the historical behaviour of naming the
        // clip after it; a saved pattern is only the default when the request
        // names neither.
        let pattern = match name_pattern
            .map(str::trim)
            .filter(|token| !token.is_empty())
        {
            Some(explicit) => explicit.to_owned(),
            None if name.is_some() => "{name}".to_owned(),
            None if !configured_pattern.is_empty() => configured_pattern.to_owned(),
            None => "{prefix}-{timestamp}".to_owned(),
        };
        let stem = format_replay_clip_name(&pattern, name, &replay_prefix, now)?;
        if let Some(source) = source_wav {
            let mut track = crate::audio_mastering::read_wave(Path::new(source))?;
            if track.frames() == 0 { return Err("The wave source contains no audio frames".into()); }
            let retain_frames=(u128::from(duration_seconds)*u128::from(track.sample_rate)).min(track.frames() as u128) as usize;
            let discard=track.frames()-retain_frames;
            if discard>0 { track.samples.drain(..discard*track.channels); }
            let (path, (audio_packets, encoded_bytes)) = if extension == "mkv" {
                // Stage the wave movie into a private sibling MP4, remux into
                // a private sibling MKV, sync, and publish atomically with no
                // replace so the final destination is never written directly.
                let (mp4_file, mp4_staging) = create_replay_staging_file(&dir, &stem, "mp4")
                    .map_err(|e| format!("Cannot create replay staging file: {e}"))?;
                let produced = write_wave_movie_to_file(
                    mp4_staging.path(),
                    mp4_file,
                    &track,
                    canvas,
                    st.settings.studio.audio_bitrate_kbps,
                    &policy,
                )?;
                let (mkv_file, mut mkv_staging) = create_replay_staging_file(&dir, &stem, "mkv")
                    .map_err(|e| format!("Cannot create replay MKV staging file: {e}"))?;
                drop(mkv_file);
                crate::media_pipeline::mkv::remux_mp4_to_mkv(
                    mp4_staging.path(),
                    mkv_staging.path(),
                    "Replay clip",
                    &crate::media_pipeline::profile::Colour::default(),
                    &mut |_| Ok(()),
                )?;
                sync_staged_replay_file(mkv_staging.path())
                    .map_err(|e| format!("Cannot sync replay MKV staging file: {e}"))?;
                drop(mp4_staging);
                let published = publish_unique_replay(&mut mkv_staging, &dir, &stem, &extension)?;
                (published, produced)
            } else {
                let (out_file, mut out_staging) =
                    create_replay_staging_file(&dir, &stem, &extension)
                        .map_err(|e| format!("Cannot create replay staging file: {e}"))?;
                let produced = write_wave_movie_to_file(
                    out_staging.path(),
                    out_file,
                    &track,
                    canvas,
                    st.settings.studio.audio_bitrate_kbps,
                    &policy,
                )?;
                sync_staged_replay_file(out_staging.path())
                    .map_err(|e| format!("Cannot sync replay staging file: {e}"))?;
                let published = publish_unique_replay(&mut out_staging, &dir, &stem, &extension)?;
                (published, produced)
            };
            let measured_canvas=canvas.unwrap_or((64,64));
            let receipt=json!({"format":extension.as_str(),"mode":st.replay_config.mode().label(),"saved":path.display().to_string(),"output_directory":dir.display().to_string(),"requested_duration_seconds":duration_seconds,"canvas_width":measured_canvas.0,"canvas_height":measured_canvas.1,"retention_grown":grown,"audio_encoding":"aac","audio_sample_rate":48_000,"audio_channels":track.channels,"duration_ms":(track.frames() as u128 * 1000 / track.sample_rate as u128) as u64,"packet_count":audio_packets+1,"byte_count":encoded_bytes,"video_packet_count":1,"audio_packet_count":audio_packets});
            let event = self.log(&mut st, "replay_saved", &format!("path={} frames={}",path.display(),track.frames()));
            drop(st);
            self.evaluate_event_playbooks(&event);
            return Ok(receipt);
        }
        // Snapshot ONLY the requested window directly (avoiding cloning the
        // entire ring) and account for the transient snapshot copy against the
        // active memory budget policy (YOLO lifts the software ceiling).
        let (clip, snapshot_copy_bytes, recording_labels) = {
            let ring = st.replay.lock().unwrap_or_else(|p| p.into_inner());
            if ring.is_empty() {
                return Err("The replay buffer contains no media packets".into());
            }
            let end_ms = ring.newest_pts_ms();
            let copy_bytes = ring
                .snapshot_copy_bytes(end_ms, window_ms)
                .map_err(|e| e.to_string())?;
            if copy_bytes > 0 && policy.bounded() {
                let ring_resident = ring.resident_bytes();
                let tap_queued = st.tray_tap_stats().queued_bytes;
                let required = ring_resident
                    .saturating_add(tap_queued)
                    .saturating_add(copy_bytes);
                let ceiling = policy.system_ceiling();
                if required > ceiling {
                    return Err(format!(
                        "Replay save snapshot requires {required} bytes ({ring_resident} resident + {tap_queued} queued + {copy_bytes} snapshot copy), exceeding the active memory ceiling ({ceiling} allowed)"
                    ));
                }
            }
            let recording_labels = ring.recording_labels.clone();
            let clip = ring.snapshot(end_ms, window_ms).map_err(|e| e.to_string())?;
            (clip, copy_bytes, recording_labels)
        };
        let clip = trim_clip_to_window(
            clip,
            st.settings.studio.fps,
            st.settings.studio.video_bitrate_kbps,
        )?;
        if clip.packets.is_empty() { return Err("The replay window contains no media packets".into()); }
        let config_bytes = clip
            .packets
            .iter()
            .find(|p| p.kind == PacketKind::Config)
            .ok_or("Waiting for a video configuration and keyframe")?
            .bytes
            .clone();
        let measured = {
            let first = clip
                .packets
                .iter()
                .find(|p| p.kind == PacketKind::KeyFrame)
                .ok_or("Waiting for a video keyframe")?;
            let mut decoder = crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&config_bytes)?;
            let picture = decoder.decode_avcc_sample(&first.bytes)?;
            (picture.width as u64, picture.height as u64)
        };
        if canvas.is_some_and(|requested| requested != measured) {
            return Err("Replay canvas does not match the recorded program".into());
        }
        // The capture clock includes missed or delayed ticks. Replaying at
        // the requested frame rate alone would shorten the picture track.
        let nominal_ms = (1000.0 / f64::from(st.settings.studio.fps)).round().max(1.0) as u32;
        let audio_track_ids = clip.audio_track_indices();
        let has_audio = !audio_track_ids.is_empty();
        // Build the receipt metadata before consuming `clip.packets` by value
        // so video payloads move straight into mux samples without cloning.
        let clip_start_ms = clip.start_ms;
        let clip_duration_ms = clip.duration_ms;
        let mut receipt = clip_receipt(
            &clip,
            duration_seconds,
            Some(measured),
            grown,
            None,
            &extension,
            &dir,
        );
        receipt["snapshot_copy_bytes"] = json!(snapshot_copy_bytes);
        use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
        // The program is encoded once; the selected container then packages
        // the same samples, capture timestamps and keyframe flags.
        let mut video_samples: Vec<ReplayVideoSample> = Vec::new();
        let mut audio_tracks: std::collections::BTreeMap<u32, ReplayAudioTrack> =
            std::collections::BTreeMap::new();
        let mut audio_streams: std::collections::BTreeMap<u32, AacPcmStream> =
            std::collections::BTreeMap::new();
        let audio_bitrate = if recording_labels.is_empty() {
            st.settings.studio.audio_bitrate_kbps
        } else {
            u32::try_from(
                st.limits
                    .get_int("output.audio_bitrate_kbps")
                    .map_err(|e| e.to_string())?
                    .max(192),
            )
            .map_err(|_| "Invalid replay audio bitrate")?
        };
        let mut labels = Vec::new();
        // Pre-create every declared audio track entry before processing
        // packets so short audio (< 1 AAC frame, emitted only on finish())
        // or empty/odd-tailed audio chunks never fail a video replay save.
        for &tid in &audio_track_ids {
            let encoder = AacEncoder::new(48_000, 2, audio_bitrate);
            let label = if let Some(label) = recording_labels.get(tid as usize) {
                label.clone()
            } else if audio_track_ids.len() == 1 && tid == 0 {
                "Sound".to_owned()
            } else {
                PacketKind::audio_track_label(tid).into_owned()
            };
            labels.push(label.clone());
            let configuration = encoder.audio_specific_config();
            audio_streams.insert(tid, AacPcmStream::new(encoder));
            audio_tracks.insert(
                tid,
                ReplayAudioTrack {
                    label,
                    language: *b"und",
                    sample_rate: 48_000,
                    channels: 2,
                    configuration,
                    first_pts_ms: None,
                    frames: Vec::new(),
                },
            );
        }
        for packet in clip.packets {
            match packet.kind {
                PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                    video_samples.push(ReplayVideoSample {
                        pts_ms: packet.pts_ms,
                        keyframe: packet.kind == PacketKind::KeyFrame,
                        bytes: packet.bytes,
                    });
                }
                PacketKind::Audio | PacketKind::AudioAux(_) => {
                    let tid = packet
                        .kind
                        .try_audio_track_index()
                        .map_err(|e| e.to_string())?
                        .ok_or("Invalid audio track in replay clip")?;
                    let track = audio_tracks.entry(tid).or_insert_with(|| {
                        let encoder = AacEncoder::new(48_000, 2, audio_bitrate);
                        let configuration = encoder.audio_specific_config();
                        audio_streams
                            .entry(tid)
                            .or_insert_with(|| AacPcmStream::new(encoder));
                        let label = if let Some(label) = recording_labels.get(tid as usize) {
                            label.clone()
                        } else if audio_track_ids.len() == 1 && tid == 0 {
                            "Sound".to_owned()
                        } else {
                            PacketKind::audio_track_label(tid).into_owned()
                        };
                        ReplayAudioTrack {
                            label,
                            language: *b"und",
                            sample_rate: 48_000,
                            channels: 2,
                            configuration,
                            first_pts_ms: None,
                            frames: Vec::new(),
                        }
                    });
                    if track.first_pts_ms.is_none() {
                        track.first_pts_ms = Some(packet.pts_ms);
                    }
                    let stream = audio_streams
                        .entry(tid)
                        .or_insert_with(|| AacPcmStream::new(AacEncoder::new(48_000, 2, audio_bitrate)));
                    // Trim any trailing incomplete stereo sample bytes so
                    // audio framing edge cases never fail a video replay save.
                    let aligned_len = packet.bytes.len() - (packet.bytes.len() % 4);
                    if aligned_len > 0 {
                        let samples = packet.bytes[..aligned_len]
                            .chunks_exact(2)
                            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                            .collect::<Vec<_>>();
                        for frame in stream.push(&samples) {
                            track.frames.push((frame.pts_us, frame.data));
                        }
                    }
                }
                PacketKind::Config if packet.bytes != config_bytes => return Err("Video format changed inside the replay".into()),
                PacketKind::Config => {}
            }
        }
        let fallback_audio_pts_ms = video_samples
            .first()
            .map(|s| s.pts_ms)
            .unwrap_or(clip_start_ms);
        for (tid, mut stream) in audio_streams {
            let track = audio_tracks.entry(tid).or_insert_with(|| {
                let configuration = stream.audio_specific_config();
                let label = if audio_track_ids.len() == 1 && tid == 0 {
                    "Sound".to_owned()
                } else {
                    PacketKind::audio_track_label(tid).into_owned()
                };
                ReplayAudioTrack {
                    label,
                    language: *b"und",
                    sample_rate: 48_000,
                    channels: 2,
                    configuration,
                    first_pts_ms: Some(fallback_audio_pts_ms),
                    frames: Vec::new(),
                }
            });
            if track.first_pts_ms.is_none() {
                track.first_pts_ms = Some(fallback_audio_pts_ms);
            }
            for frame in stream.finish() {
                track.frames.push((frame.pts_us, frame.data));
            }
            // If a declared audio track carried zero complete PCM samples
            // (for example empty or sub-sample packets), emit one silent AAC
            // frame so the track stays valid and never fails the replay save.
            if track.frames.is_empty() {
                let silence = vec![0i16; 1024 * usize::from(track.channels)];
                for frame in stream.push(&silence) {
                    track.frames.push((frame.pts_us, frame.data));
                }
            }
        }
        let path = if extension == "mkv" {
            let (mkv_file, mut mkv_staging) = create_replay_staging_file(&dir, &stem, "mkv")
                .map_err(|e| format!("Cannot create replay MKV staging file: {e}"))?;
            write_replay_mkv_to_file(
                mkv_file,
                measured.0 as u32,
                measured.1 as u32,
                st.settings.studio.fps,
                u64::from(nominal_ms),
                &config_bytes,
                video_samples,
                audio_tracks,
            )?;
            publish_unique_replay(&mut mkv_staging, &dir, &stem, &extension)?
        } else {
            let (out_file, mut out_staging) =
                create_replay_staging_file(&dir, &stem, &extension)
                    .map_err(|e| format!("Cannot create replay staging file: {e}"))?;
            write_replay_mp4_to_file(
                out_staging.path(),
                out_file,
                measured.0 as u32,
                measured.1 as u32,
                st.settings.studio.fps,
                nominal_ms,
                &config_bytes,
                &video_samples,
                &audio_tracks,
                policy.mode.is_yolo(),
            )?;
            publish_unique_replay(&mut out_staging, &dir, &stem, &extension)?
        };
        if has_audio {
            if !recording_labels.is_empty() {
                receipt["audio_tracks"] = json!(labels);
            }
            receipt["audio_encoding"] = json!("aac");
            receipt["audio_sample_rate"] = json!(48_000);
            receipt["audio_channels"] = json!(2);
        }
        receipt["saved"] = json!(path.display().to_string());
        let detail = format!(
            "path={} packets={} bytes={} duration_ms={} grown={grown}",
            path.display(),
            receipt["packet_count"],
            receipt["byte_count"],
            clip_duration_ms
        );
        let event = self.log(&mut st, "replay_saved", &detail);
        drop(st);
        self.evaluate_event_playbooks(&event);
        Ok(receipt)
    }

    fn tray_replay(
        &self,
        action: &str,
        retention_ms: Option<u64>,
        menu_id: Option<u32>,
        output_dir: Option<&str>,
    ) -> R<V> {
        let mut st = self.lock();
        drain_tray_replay(&mut st);
        let mut saved_receipt: Option<V> = None;
        let mut owner_actions: Vec<&'static str> = Vec::new();
        {
            let mut tray = st.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(dir) = output_dir.map(str::trim).filter(|s| !s.is_empty()) {
                tray.set_save_directory(PathBuf::from(dir));
            }
            match action.trim().to_ascii_lowercase().as_str() {
                "" | "status" => {}
                "start_feed" => tray.start_feed(),
                "stop_feed" => tray.stop_feed(),
                "toggle_feed" => tray.toggle_feed(),
                "set_save_directory" => {
                    let dir = output_dir
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("Provide output_dir for set_save_directory")?;
                    tray.set_save_directory(PathBuf::from(dir));
                }
                "set_retention" => {
                    let requested = retention_ms.ok_or("Provide retention_ms for set_retention")?;
                    tray.set_retention(requested).map_err(|e| e.to_string())?;
                }
                "save" => {
                    if let Some(dir) = tray.save_directory().map(Path::to_path_buf) {
                        if output_dir.is_none() {
                            let _ = fs::create_dir_all(&dir);
                        }
                    }
                    let saved = tray.save_replay().map_err(|e| e.to_string())?;
                    saved_receipt = Some(json!({
                        "path": saved.path.display().to_string(),
                        "packet_count": saved.clip.packet_count,
                        "byte_count": saved.clip.byte_count,
                        "video_packet_count": saved.clip.video_packet_count,
                        "audio_packet_count": saved.clip.audio_packet_count,
                        "starts_at_keyframe": saved.clip.starts_at_keyframe,
                        "front_trimmed": saved.clip.front_trimmed,
                    }));
                }
                "dispatch_menu" => {
                    let id = menu_id.ok_or("Provide menu_id for dispatch_menu")?;
                    if id == crate::capture_tray_replay::MENU_SAVE_REPLAY {
                        if let Some(dir) = tray.save_directory().map(Path::to_path_buf) {
                            if output_dir.is_none() {
                                let _ = fs::create_dir_all(&dir);
                            }
                        }
                    }
                    tray.dispatch_tray_event(disc_os_ffi::tray_win::TrayEvent::Menu(id));
                    for act in tray.drain_owner_actions() {
                        owner_actions.push(match act {
                            crate::capture_tray_replay::OwnerAction::OpenWindow => "open_window",
                            crate::capture_tray_replay::OwnerAction::Quit => "quit",
                        });
                    }
                    if id == crate::capture_tray_replay::MENU_SAVE_REPLAY {
                        if let Some(err) = tray.last_error() {
                            return Err(err.to_string());
                        }
                        if let Some(saved) = tray.last_save() {
                            saved_receipt = Some(json!({
                                "path": saved.path.display().to_string(),
                                "packet_count": saved.clip.packet_count,
                                "byte_count": saved.clip.byte_count,
                                "video_packet_count": saved.clip.video_packet_count,
                                "audio_packet_count": saved.clip.audio_packet_count,
                                "starts_at_keyframe": saved.clip.starts_at_keyframe,
                                "front_trimmed": saved.clip.front_trimmed,
                            }));
                        }
                    }
                }
                other => return Err(format!("Unknown tray_replay action '{other}'")),
            }
        }
        let mut out = tray_replay_json(&st);
        if let Some(saved) = saved_receipt {
            out["saved"] = saved;
        }
        if !owner_actions.is_empty() {
            out["owner_actions"] = json!(owner_actions);
        }
        Ok(out)
    }

    fn export(&self) -> R<V> {
        let bundle = {
            let st = self.lock();
            let dir = playbook_dir_for(&st.limits);
            json!({
                "format": "studio-export 1",
                "scenes": scenes_json(st.scene_set()?),
                "audio_tracks": audio_json(&st, 0),
                "track_count": st.track_count,
                "track_defaults": {"muted":false,"gain_db":0.0},
                "track_overrides": st.audio.iter().map(|(track,s)|json!({"track":track,"muted":s.muted,"gain_db":s.gain_db})).collect::<Vec<_>>(),
                "encoder": {"codec": st.profile.codec, "preference": st.profile.preference},
                "replay": replay_json(&st),
                "playbooks": playbooks_json(&dir, st.limits.get_int("studio.playbook_listing").unwrap() as usize),
            })
        };
        let text = serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?;
        let dir = home().join("studio-exports");
        fs::create_dir_all(&dir).s()?;
        let path = dir.join(format!("studio-export-{}.json", now_ms()));
        fs::write(&path, &text).s()?;
        let sha = format!("{:x}", Sha256::digest(text.as_bytes()));
        let event = {
            let mut st = self.lock();
            self.log(
                &mut st,
                "studio_exported",
                &format!("path={} sha256={sha}", path.display()),
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(json!({"exported": path.display().to_string(), "sha256": sha, "bytes": text.len()}))
    }

    fn playbook_list(&self) -> R<V> {
        let (dir, listing, limits) = {
            let st = self.lock();
            let settings = st
                .limits
                .get_text("capture_playbooks")
                .map_err(|e| e.to_string())?;
            let options = serde_json::from_str(&settings)
                .map_err(|e| format!("studio.json: capture_playbooks: {e}"))?;
            let limits = crate::engine_cli::playbook_limits(&options)?;
            (
                playbook_dir_for(&st.limits),
                st.limits.get_int("studio.playbook_listing").unwrap() as usize,
                limits,
            )
        };
        let playbooks = playbooks_detailed_json(&dir, listing, &limits);
        Ok(json!({
            "directory": dir.display().to_string(),
            "count": playbooks.len(),
            "playbooks": playbooks,
        }))
    }

    fn run_playbook(&self, name: &str) -> R<V> {
        self.run_playbook_with_vars(name, &[], false)
    }

    fn run_playbook_with_vars(
        &self,
        name: &str,
        extra_vars: &[(String, String)],
        allow_path: bool,
    ) -> R<V> {
        let settings = self
            .lock()
            .limits
            .get_text("capture_playbooks")
            .map_err(|e| e.to_string())?;
        let options = serde_json::from_str(&settings)
            .map_err(|e| format!("studio.json: capture_playbooks: {e}"))?;
        let limits = crate::engine_cli::playbook_limits(&options)?;
        capture_playbooks::with_limits(&limits, || {
            self.execute_playbook(name, extra_vars, allow_path)
        })
    }

    fn execute_playbook(
        &self,
        name: &str,
        extra_vars: &[(String, String)],
        allow_path: bool,
    ) -> R<V> {
        let (stem, path) = if allow_path && Path::new(name).is_file() {
            let p = PathBuf::from(name);
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("playbook")
                .to_owned();
            (stem, p)
        } else {
            let stem = name.strip_suffix(".md").unwrap_or(name);
            let stem = sanitize_name(stem)?;
            let dir = {
                let st = self.lock();
                playbook_dir_for(&st.limits)
            };
            (stem.clone(), dir.join(format!("{stem}.md")))
        };
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("The playbook '{stem}' was not found: {e}"))?;
        let playbook = Playbook::parse(&text).map_err(|e| e.to_string())?;
        validate_studio_playbook(&text, &playbook)?;
        let mut variables = self.runtime_variables(None);
        for (k, v) in extra_vars {
            let val = if v == "true" {
                PlaybookValue::Bool(true)
            } else if v == "false" {
                PlaybookValue::Bool(false)
            } else if let Ok(n) = v.parse::<f64>() {
                PlaybookValue::Num(n)
            } else {
                PlaybookValue::Str(v.clone())
            };
            variables.insert(k, val).map_err(|e| e.to_string())?;
        }
        let report =
            capture_playbooks::run(&playbook, &variables, self).map_err(|e| e.to_string())?;
        {
            let mut st = self.lock();
            self.log(
                &mut st,
                "playbook_ran",
                &format!(
                    "name={stem} actions={} triggers={} failures={}",
                    report.actions_run,
                    report.triggers_fired.len(),
                    report.failures.len()
                ),
            );
        }
        if !report.failures.is_empty() {
            let details = report
                .failures
                .iter()
                .map(|f| format!("line {} ({}): {}", f.line, f.command, f.error))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!(
                "Playbook '{}' failed ({} error(s)): {}",
                report.playbook,
                report.failures.len(),
                details
            ));
        }
        let value = json!({
            "playbook": report.playbook,
            "triggers_fired": report.triggers_fired,
            "actions_run": report.actions_run,
            "failures": [],
        });
        Ok(value)
    }

    fn run_atomic_sequence<T>(&self, run_steps: impl FnOnce(&mut Vec<PathBuf>) -> R<T>) -> R<T> {
        struct StudioSnapshot {
            scenes: R<SceneSet>,
            audio: std::collections::BTreeMap<u64, AudioTrackState>,
            profile: EncodeProfile,
            settings: EngineSettings,
            transition: String,
            mode: String,
            selected_playbook: Option<String>,
            pad_grid: (usize, usize),
            track_count: u64,
            events_len: usize,
            next_seq: u64,
            was_capturing: bool,
            was_streaming: bool,
            ctrl_tracks: std::collections::BTreeMap<u64, (bool, f64)>,
            ctrl_track_balance: std::collections::BTreeMap<
                u64,
                disc_library::studio_audio_mixer::SourceBalanceSyncConfig,
            >,
        }
        struct MacroDepthGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for MacroDepthGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let snapshot = {
            let st = self.lock();
            let ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
            StudioSnapshot {
                scenes: st.scenes.clone(),
                audio: st.audio.clone(),
                profile: st.profile.clone(),
                settings: st.settings.clone(),
                transition: st.transition.clone(),
                mode: st.mode.clone(),
                selected_playbook: st.selected_playbook.clone(),
                pad_grid: st.pad_grid,
                track_count: st.track_count,
                events_len: st.events.len(),
                next_seq: st.next_seq,
                was_capturing: st.capture_running(),
                was_streaming: st.stream_running(),
                ctrl_tracks: ctrl.tracks.clone(),
                ctrl_track_balance: ctrl.track_balance.clone(),
            }
        };
        let deferred_start = self
            .deferred_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        self.macro_depth.fetch_add(1, Ordering::AcqRel);
        let depth_guard = MacroDepthGuard(&self.macro_depth);
        let mut created_files: Vec<PathBuf> = Vec::new();
        let outcome = run_steps(&mut created_files);
        drop(depth_guard);

        match outcome {
            Ok(value) => {
                if self.macro_depth.load(Ordering::Acquire) == 0 {
                    let committed = std::mem::take(
                        &mut *self.deferred_events.lock().unwrap_or_else(|p| p.into_inner()),
                    );
                    for ev in &committed {
                        self.evaluate_event_playbooks(ev);
                    }
                }
                Ok(value)
            }
            Err(error) => {
                self.deferred_events
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .truncate(deferred_start);
                if !snapshot.was_capturing {
                    let (started, drainer, tray) = {
                        let mut st = self.lock();
                        (
                            st.capture.take(),
                            st.tray_drainer.take(),
                            st.tray_replay.clone(),
                        )
                    };
                    if let Some(running) = started {
                        if let Ok(summary) = running.handle.stop() {
                            let _ = fs::remove_file(summary.output);
                        }
                        if let Some(drainer) = drainer {
                            drainer.stop();
                        }
                        tray.lock().unwrap_or_else(|p| p.into_inner()).stop_feed();
                    }
                }
                if !snapshot.was_streaming {
                    let started = self.lock().stream.take();
                    if let Some(running) = started {
                        if let Ok(summary) = running.handle.stop() {
                            let _ = fs::remove_file(summary.output);
                        }
                    }
                }
                for path in created_files {
                    let _ = fs::remove_file(path);
                }
                {
                    let mut st = self.lock();
                    st.scenes = snapshot.scenes;
                    if let Ok(scenes) = &st.scenes {
                        let _ = scenes.save();
                    }
                    st.audio = snapshot.audio;
                    st.profile = snapshot.profile;
                    let _ = save_profile(&st.profile);
                    st.settings = snapshot.settings;
                    st.transition = snapshot.transition;
                    st.mode = snapshot.mode;
                    st.selected_playbook = snapshot.selected_playbook;
                    st.pad_grid = snapshot.pad_grid;
                    st.track_count = snapshot.track_count;
                    st.events.truncate(snapshot.events_len);
                    st.next_seq = snapshot.next_seq;
                    let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                    if let Ok(scenes) = &st.scenes {
                        ctrl.publish_scenes(scenes, None);
                    }
                    ctrl.selected_transition = st.transition.clone();
                    ctrl.tracks = snapshot.ctrl_tracks;
                    ctrl.track_balance = snapshot.ctrl_track_balance;
                }
                Err(error)
            }
        }
    }

    fn execute_expanded_action(
        &self,
        operation: crate::hotkey_macros::ExpandedAction,
        context: &V,
    ) -> R<V> {
        use crate::hotkey_macros::ExpandedAction as Operation;
        match operation {
            Operation::SwitchScene { scene } => self.scene_switch(&scene),
            Operation::ToggleSourceMute => {
                let muted = self.lock().audio.get(&1).is_some_and(|track| track.muted);
                self.audio_mute(1, Some(!muted))
            }
            Operation::FlushReplayBuffer => {
                let default_secs = (self.lock().replay_config.retention_ms() / 1000).max(1);
                self.replay_save(
                    context["duration_seconds"].as_u64().unwrap_or(default_secs),
                    None,
                    None,
                    context["name"].as_str(),
                    context["source_wav"].as_str(),
                    context["resource_mode"].as_str(),
                    context["container"].as_str(),
                    context["output_dir"].as_str(),
                    context["name_pattern"].as_str(),
                )
            }
            Operation::ToggleRecording => {
                if self.lock().capture_running() {
                    self.capture_stop()
                } else {
                    self.capture_start(context["name"].as_str(), context["scene"].as_str())
                }
            }
            Operation::ToggleStreaming => self.stream_toggle(context["endpoint"].as_str()),
            Operation::AddChapterMarker { label } => {
                self.add_chapter_marker(
                    Some(label.as_str()),
                    crate::live_chapter_markers::MarkerSource::Hotkey,
                )
            }
            Operation::SplitRecording => self.split_recording(),
        }
    }

    /// Runs the studio action a control surface fired.
    ///
    /// The mapping carries the same operation vocabulary a keystroke
    /// carries, so a pad reaches the same scene switch, mute, recording and
    /// streaming controls a keystroke reaches.
    fn run_surface_action(
        &self,
        operation: &crate::hotkey_macros::Operation,
        context: &V,
    ) -> R<V> {
        use crate::hotkey_macros::{ExpandedAction, Operation as MacroOperation};
        match ExpandedAction::try_from(operation.clone()) {
            Ok(expanded) => self.execute_expanded_action(expanded, context),
            Err(error) => match operation {
                MacroOperation::RunMacro { name } => self.run_macro(name, None, context),
                _ => Err(error),
            },
        }
    }

    fn load_hotkey_profile(&self, args: &V) -> R<V> {
        use crate::hotkey_macros::{Engine, Profile, FORMAT_MARKER};
        let persist = args.get("persist").and_then(V::as_bool).unwrap_or(true);
        let (profile, mut source_path) = if let Some(path_str) = args["path"].as_str().filter(|s| !s.is_empty()) {
            let p = std::path::absolute(path_str).unwrap_or_else(|_| PathBuf::from(path_str));
            (Profile::load(&p)?, Some(p))
        } else if let Some(doc) = args.get("profile").filter(|v| v.is_object()) {
            (Profile::from_json(doc)?, None)
        } else if args.get("format").is_some()
            || args.get("bindings").is_some()
            || args.get("macros").is_some()
            || args.get("rules").is_some()
        {
            let mut doc = args.clone();
            if doc.get("format").is_none() {
                doc["format"] = json!(FORMAT_MARKER);
            }
            if doc.get("bindings").is_none() {
                doc["bindings"] = json!([]);
            }
            if doc.get("macros").is_none() {
                doc["macros"] = json!([]);
            }
            if doc.get("rules").is_none() {
                doc["rules"] = json!([]);
            }
            (Profile::from_json(&doc)?, None)
        } else {
            let default_path = {
                let st = self.lock();
                default_hotkey_profile_path(&st.limits)
            };
            (Profile::load(&default_path)?, Some(default_path))
        };
        if let Some(save_str) = args["save_path"].as_str().filter(|s| !s.is_empty()) {
            let dest = std::path::absolute(save_str).unwrap_or_else(|_| PathBuf::from(save_str));
            if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent).s()?;
            }
            profile.save(&dest)?;
            if source_path.is_none() {
                source_path = Some(dest);
            }
        }
        if persist {
            let target_path = match &source_path {
                Some(p) => p.clone(),
                None => {
                    let default_dest = {
                        let st = self.lock();
                        default_hotkey_profile_path(&st.limits)
                    };
                    if let Some(parent) = default_dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                        fs::create_dir_all(parent).s()?;
                    }
                    profile.save(&default_dest)?;
                    source_path = Some(default_dest.clone());
                    default_dest
                }
            };
            let target_str = target_path.display().to_string();
            crate::engine_cli::settings_command(&[
                "--settings-set".to_owned(),
                format!("hotkeys.profile_path={target_str}"),
            ])?;
        }
        let engine = Engine::new(profile.clone())?;
        let summary = json!({
            "loaded": true,
            "persisted": persist,
            "format": FORMAT_MARKER,
            "path": source_path.as_ref().map(|p| p.display().to_string()),
            "bindings_count": profile.bindings.len(),
            "macros_count": profile.macros.len(),
            "rules_count": profile.rules.len(),
            "profile": profile.to_json(),
        });
        let updated_limits = crate::engine_cli::runtime_settings().ok();
        let event = {
            let mut st = self.lock();
            if let Some(limits) = updated_limits {
                let container_changed =
            limits.get_with_origin("output.container").ok()
                != st.limits.get_with_origin("output.container").ok();
        let encoder_changed =
            limits.get_with_origin("output.video_encoder").ok()
                != st.limits.get_with_origin("output.video_encoder").ok();
        if container_changed || encoder_changed {
            if encoder_changed {
                if let Ok((crate::settings_registry::SettingValue::Text(v), origin)) =
                    limits.get_with_origin("output.video_encoder")
                {
                    let explicit_origin = matches!(
                        origin,
                        crate::settings_registry::Origin::UserOverride
                            | crate::settings_registry::Origin::Profile
                            | crate::settings_registry::Origin::CliOrServeSession
                    );
                    let trimmed = v.trim();
                    if !explicit_origin {
                        st.settings.studio.video_codec_explicit = false;
                        st.settings.basic.video_codec_explicit = false;
                    } else if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                        st.profile.codec_explicit = false;
                        st.settings.studio.video_codec_explicit = false;
                        st.settings.basic.video_codec_explicit = false;
                    } else {
                        st.profile.codec = trimmed.to_owned();
                        st.profile.codec_explicit = true;
                    }
                }
            }
            crate::screen_capture::settings::apply_studio(&mut st.settings, &limits)?;
            if !st.profile.codec_explicit {
                st.profile.codec = st.settings.studio.video_codec.clone();
            }
        }
        st.limits = limits;
            }
            let auto_rules = st.limits.get_bool("hotkeys.auto_scene_rules").unwrap_or(true);
            sync_auto_switcher(&st.control, Some(&engine), auto_rules);
            st.hotkeys = Some(engine);
            st.hotkey_profile_path = source_path;
            self.log(
                &mut st,
                "hotkey_profile_loaded",
                &format!(
                    "bindings={} macros={} rules={}",
                    profile.bindings.len(),
                    profile.macros.len(),
                    profile.rules.len()
                ),
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(summary)
    }

    fn run_macro(&self, name: &str, profile_path: Option<&Path>, context: &V) -> R<V> {
        use crate::hotkey_macros::{Engine, ExpandedAction, Profile};
        let profile = if let Some(path) = profile_path {
            Profile::load(path)?
        } else if let Some(inline) = context.get("profile").filter(|v| v.is_object()) {
            Profile::from_json(inline)?
        } else {
            let loaded = {
                let st = self.lock();
                st.hotkeys.as_ref().map(|e| e.profile().clone())
            };
            match loaded {
                Some(p) => p,
                None => {
                    let default_path = {
                        let st = self.lock();
                        default_hotkey_profile_path(&st.limits)
                    };
                    if default_path.is_file() {
                        Profile::load(&default_path)?
                    } else {
                        return Err(
                            "No hotkey profile is loaded; load one with hotkey_profile_load or pass profile"
                                .into(),
                        );
                    }
                }
            }
        };
        let engine = Engine::new(profile)?;
        let results = self.run_atomic_sequence(|created_files| {
            let mut step_results = Vec::new();
            let mut failure = None;
            let stopped = std::cell::Cell::new(false);
            engine.run_macro(
                name,
                &mut |operation| {
                    if !stopped.get() {
                        match ExpandedAction::try_from(operation)
                            .and_then(|op| self.execute_expanded_action(op, context))
                        {
                            Ok(result) => {
                                if let Some(saved) = result.get("saved").and_then(V::as_str) {
                                    created_files.push(PathBuf::from(saved));
                                }
                                step_results.push(result);
                            }
                            Err(error) => {
                                stopped.set(true);
                                failure = Some(error);
                            }
                        }
                    }
                },
                &mut |delay| {
                    if !stopped.get() {
                        thread::sleep(Duration::from_millis(delay));
                    }
                },
            )?;
            if let Some(error) = failure {
                return Err(error);
            }
            Ok(step_results)
        })?;
        let event = {
            let mut st = self.lock();
            self.log(
                &mut st,
                "macro_ran",
                &format!("name={name} actions={}", results.len()),
            )
        };
        self.evaluate_event_playbooks(&event);
        Ok(json!({
            "macro": name,
            "actions_run": results.len(),
            "results": results,
        }))
    }

    fn dispatch_key_event(&self, event: &crate::hotkey_macros::KeyEvent, context: &V) -> R<V> {
        use crate::hotkey_macros::{Engine, ExpandedAction};
        let (enabled, focus_policy, focus_behavior, builtin_hotkeys, profile) = {
            let st = self.lock();
            let enabled = st.limits.get_bool("hotkeys.enabled").unwrap_or(true);
            let focus_policy = st
                .limits
                .get_text("hotkeys.focus_policy")
                .unwrap_or_else(|_| "always".to_owned());
            let focus_behavior = st
                .limits
                .get_text("hotkeys.focus_behavior")
                .unwrap_or_else(|_| "never_disable".to_owned());
            let mut builtin: Vec<(&str, String)> = crate::hotkey_macros::STUDIO_BINDINGS.iter()
                .map(|&action| (action, st.limits.get_text(&format!("hotkeys.{action}")).unwrap_or_default()))
                .collect();
            // The two live recording operations bind the settings the marker
            // module names, so the stroke a user edits and the operation the
            // stroke runs cannot drift apart.
            builtin.extend(
                crate::live_chapter_markers::HOTKEY_SETTING_KEYS
                    .iter()
                    .map(|(operation, key)| {
                        (*operation, st.limits.get_text(key).unwrap_or_default())
                    }),
            );
            (
                enabled,
                focus_policy,
                focus_behavior,
                builtin,
                st.hotkeys.as_ref().map(|e| e.profile().clone()),
            )
        };
        if !enabled {
            return Ok(json!({"matched": false, "enabled": false, "actions_run": 0, "results": []}));
        }
        if let Some(focused) = context.get("focused").and_then(V::as_bool) {
            let allowed_policy = match focus_policy.as_str() {
                "focused" => focused,
                "unfocused" => !focused,
                _ => true,
            };
            let allowed_behavior = match focus_behavior.as_str() {
                "disable_when_not_focused" => focused,
                "disable_when_focused" => !focused,
                _ => true,
            };
            if !allowed_policy || !allowed_behavior {
                return Ok(json!({
                    "matched": false,
                    "focus_blocked": true,
                    "blocked_by_focus_policy": true,
                    "focus_policy": focus_policy,
                    "focus_behavior": focus_behavior,
                    "actions_run": 0,
                    "results": [],
                }));
            }
        }
        if event.pressed && !profile.as_ref().is_some_and(|p| p.bindings.iter().any(|b| b.stroke == event.stroke)) {
            for (action_id, stroke_text) in &builtin_hotkeys {
                if !stroke_text.trim().is_empty() {
                    if let Ok(parsed_stroke) = crate::hotkey_macros::KeyStroke::parse(stroke_text) {
                        if parsed_stroke == event.stroke {
                            let res = match *action_id {
                                "studio_status" => self.status(0)?,
                                "start_record" => self.capture_start(None, None)?,
                                "stop_record" => self.capture_stop()?,
                                "pause_record" => self.capture_pause()?,
                                "resume_record" => self.capture_resume()?,
                                "toggle_record_pause" => self.capture_pause_toggle()?,
                                "start_stream" => self.stream_start(None)?,
                                "stop_stream" => self.stream_stop()?,
                                "save_replay" => {
                                    let default_secs =
                                        (self.lock().replay_config.retention_ms() / 1000).max(1);
                                    self.replay_save(
                                        default_secs,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                    )?
                                }
                                "studio_transition" => {
                                    let next = {
                                        let st = self.lock();
                                        let scenes = st.scene_set()?;
                                        (scenes.active + 1) % scenes.scenes.len().max(1)
                                    };
                                    self.scene_switch(&next.to_string())?
                                }
                                "mute_master" => self.audio_mute(1, None)?,
                                "add_chapter_marker" => self.add_chapter_marker(
                                    None,
                                    crate::live_chapter_markers::MarkerSource::Hotkey,
                                )?,
                                "split_recording" => self.split_recording()?,
                                _ => continue,
                            };
                            return Ok(json!({
                                "matched": true,
                                "stroke": event.stroke.to_string(),
                                "builtin_action": action_id,
                                "actions_run": 1,
                                "results": [res],
                            }));
                        }
                    }
                }
            }
        }
        let Some(profile) = profile else {
            return Ok(json!({"matched": false, "actions_run": 0, "results": []}));
        };
        let engine = Engine::new(profile)?;
        let (hit, results) = self.run_atomic_sequence(|created_files| {
            let mut step_results = Vec::new();
            let mut failure = None;
            let stopped = std::cell::Cell::new(false);
            let hit = engine.dispatch(
                event,
                &mut |operation| {
                    if !stopped.get() {
                        match ExpandedAction::try_from(operation)
                            .and_then(|op| self.execute_expanded_action(op, context))
                        {
                            Ok(result) => {
                                if let Some(saved) = result.get("saved").and_then(V::as_str) {
                                    created_files.push(PathBuf::from(saved));
                                }
                                step_results.push(result);
                            }
                            Err(error) => {
                                stopped.set(true);
                                failure = Some(error);
                            }
                        }
                    }
                },
                &mut |delay| {
                    if !stopped.get() {
                        thread::sleep(Duration::from_millis(delay));
                    }
                },
            )?;
            if let Some(error) = failure {
                return Err(error);
            }
            Ok((hit, step_results))
        })?;
        if let Some(hit) = hit {
            let ev = {
                let mut st = self.lock();
                self.log(
                    &mut st,
                    "hotkey_dispatched",
                    &format!("stroke={} actions={}", hit.stroke, results.len()),
                )
            };
            self.evaluate_event_playbooks(&ev);
            return Ok(json!({
                "matched": true,
                "stroke": hit.stroke.to_string(),
                "actions_run": results.len(),
                "results": results,
            }));
        }
        Ok(json!({"matched": false, "actions_run": 0, "results": []}))
    }

    fn observe_scene(&self, args: &V) -> R<V> {
        use crate::hotkey_macros::SceneObservation;
        use crate::screen_capture::analysis::{FrameAnalysis, VisualKind, AUDIO_GATE_DBFS_TENTHS};
        use crate::screen_capture::studio::recorder::LiveCaptureMetrics;

        let now = args["now_ms"].as_u64().unwrap_or_else(now_ms);
        let idle_ms = args["idle_ms"].as_u64().unwrap_or(0);
        let time_of_day_ms = args["time_of_day_ms"]
            .as_u64()
            .unwrap_or_else(|| now % 86_400_000);
        let window_title = args["window_title"].as_str().unwrap_or("").to_owned();
        let window_process = args["window_process"].as_str().unwrap_or("").to_owned();

        let metrics = if args.get("mean_luma").is_some()
            || args.get("motion_energy").is_some()
            || args.get("audio_rms_dbfs_tenths").is_some()
            || args.get("visual").is_some()
        {
            let rms_tenths = args["audio_rms_dbfs_tenths"]
                .as_i64()
                .map(|v| v as i32)
                .unwrap_or_else(|| {
                    let level = args["audio_level"].as_f64().unwrap_or(0.0);
                    if level <= 0.0 {
                        -2000
                    } else {
                        (200.0 * level.clamp(0.0, 1.0).log10()) as i32
                    }
                });
            let visual = match args["visual"].as_str().unwrap_or("active_video") {
                "black" => VisualKind::Black,
                "static" => VisualKind::Static,
                "scrolling_credits" => VisualKind::ScrollingCredits,
                "commercial_ad" => VisualKind::CommercialAd,
                _ => VisualKind::ActiveVideo,
            };
            let analysis = FrameAnalysis {
                visual,
                mean_luma: args["mean_luma"].as_u64().unwrap_or(0).min(255) as u8,
                motion_energy: args["motion_energy"].as_u64().unwrap_or(0) as u32,
                chroma_saturation: args["chroma_saturation"].as_u64().unwrap_or(0) as u32,
                dark_pct: args["dark_pct"].as_u64().unwrap_or(0) as u32,
                bright_pct: args["bright_pct"].as_u64().unwrap_or(0) as u32,
                audio_active: args["audio_active"]
                    .as_bool()
                    .unwrap_or(rms_tenths > AUDIO_GATE_DBFS_TENTHS),
                audio_rms_dbfs_tenths: rms_tenths,
            };
            Some(LiveCaptureMetrics::from_analysis(now, &analysis, idle_ms))
        } else {
            None
        };

        let obs = if let Some(ref m) = metrics {
            let mut obs = m.to_observation(&window_title, &window_process, time_of_day_ms);
            if let Some(level) = args["audio_level"].as_f64() {
                obs.audio_level = level;
            }
            obs
        } else {
            SceneObservation {
                now_ms: now,
                window_title: window_title.clone(),
                window_process: window_process.clone(),
                audio_level: args["audio_level"].as_f64().unwrap_or(0.0),
                idle_ms,
                time_of_day_ms,
            }
        };

        let switch = {
            let mut st = self.lock();
            if let Some(ref m) = metrics {
                let mut ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
                ctrl.latest_metrics = Some(m.clone());
                if !window_title.is_empty() {
                    ctrl.window_title = window_title.clone();
                }
                if !window_process.is_empty() {
                    ctrl.window_process = window_process.clone();
                }
            }
            let auto_rules = st.limits.get_bool("hotkeys.auto_scene_rules").unwrap_or(true);
            if auto_rules {
                st.hotkeys.as_mut().and_then(|engine| engine.evaluate(&obs))
            } else {
                None
            }
        };

        let obs_json = json!({
            "now_ms": obs.now_ms,
            "window_title": obs.window_title,
            "window_process": obs.window_process,
            "audio_level": obs.audio_level,
            "idle_ms": obs.idle_ms,
            "time_of_day_ms": obs.time_of_day_ms,
        });

        if let Some(sw) = switch {
            let ev = {
                let mut st = self.lock();
                self.log(
                    &mut st,
                    "scene_rule_triggered",
                    &format!("rule={} scene={}", sw.rule_id, sw.scene),
                )
            };
            self.evaluate_event_playbooks(&ev);
            let scene_result = self.scene_switch(&sw.scene);
            return Ok(json!({
                "switched": true,
                "rule_id": sw.rule_id,
                "scene": sw.scene,
                "scene_applied": scene_result.is_ok(),
                "scene_result": scene_result.ok(),
                "observation": obs_json,
            }));
        }

        Ok(json!({
            "switched": false,
            "observation": obs_json,
        }))
    }

    fn events(&self) -> V {
        if let Err(error) = self.refresh_settings() { return json!({"error": error}); }
        self.sync_capture_switches();
        let st = self.lock();
        json!({
            "events": st.events.iter().map(|e| e.to_json()).collect::<Vec<_>>(),
            "count": st.events.len(),
            "next_seq": st.next_seq,
        })
    }

    fn events_after(&self, after: Option<u64>, limit: Option<u64>) -> R<V> {
        self.sync_capture_switches();
        let st = self.lock();
        let after = after.unwrap_or(0);
        let limit = limit.and_then(|n| usize::try_from(n).ok()).unwrap_or(st.events.len());
        let events: Vec<V> = st
            .events
            .iter()
            .filter(|e| e.seq > after)
            .take(limit)
            .map(|e| e.to_json())
            .collect();
        Ok(json!({"events": events, "count": st.events.len(), "next_seq": st.next_seq}))
    }

    fn live_runtime_state(&self) -> crate::capture_studio_widgets::LiveRuntimeState {
        let st = self.lock();
        let window = st.replay.lock().unwrap_or_else(|p| p.into_inner()).inspect();
        crate::capture_studio_widgets::LiveRuntimeState {
            recording: st.capture_running(),
            streaming: st.stream_running(),
            retained_packets: window.packet_count as u64,
            retained_bytes: window.resident_bytes,
        }
    }

    fn playbook_stems(&self) -> Vec<String> {
        let dir = self
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|st| playbook_dir_for(&st.limits))
            .unwrap_or_else(|| home().join("capture-playbooks"));
        let mut names = Vec::new();
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(stem) = name.strip_suffix(".md") {
                    names.push(stem.to_owned());
                }
            }
        }
        names.sort();
        names
    }

    fn set_mode(&self, mode: &str) -> R<V> {
        let trimmed = mode.trim().to_ascii_lowercase();
        let (replay_mode, product_mode) = match trimmed.as_str() {
            "standard" | "basic" => (
                CaptureMode::Standard,
                crate::settings_registry::Mode::Standard,
            ),
            "professional" | "advanced" => (
                CaptureMode::Professional,
                crate::settings_registry::Mode::Professional,
            ),
            other => return Err(format!("The studio holds no mode named '{other}'")),
        };
        let normalized = product_mode.key().to_owned();
        let (container, event) = {
            let mut st = self.lock();
            st.mode = normalized.clone();
            st.limits.set_mode(product_mode);
            // Keep any persisted widget document aligned with the global product mode.
            if let Ok((w_val, origin)) = st.limits.get_with_origin("capture_studio_widgets") {
                if origin != crate::settings_registry::Origin::BuiltInDefault {
                    if let Some(raw) = w_val.as_text() {
                        if let Ok(mut doc) = serde_json::from_str::<V>(raw) {
                            if let Some(state) = doc.get_mut("state").and_then(V::as_object_mut) {
                                use crate::capture_studio_widgets::{
                                    legacy_compat::LEGACY_MACRO_PAD_WIDGET,
                                    CAPTURE_STUDIO_WIDGET, MACRO_PAD_WIDGET,
                                };
                                for id in [CAPTURE_STUDIO_WIDGET, MACRO_PAD_WIDGET, LEGACY_MACRO_PAD_WIDGET] {
                                    if let Some(widget) = state.get_mut(id).and_then(V::as_object_mut) {
                                        widget.insert("mode".into(), json!(normalized.as_str()));
                                    }
                                }
                                st.limits.set_user(
                                    "capture_studio_widgets",
                                    crate::settings_registry::SettingValue::Text(doc.to_string()),
                                ).map_err(|e| e.to_string())?;
                            }
                        }
                    }
                }
            }
            crate::engine_cli::save_runtime_settings(&st.limits)?;
            let mut cfg = Config::load();
            cfg.extra.capture_mode = normalized.clone();
            let _ = crate::queue::save(&home().join("settings"), &cfg.data());
            if st.replay_config.mode() != replay_mode {
                let config = ReplayConfig::new(
                    replay_mode,
                    st.replay_config.retention_ms(),
                    st.replay_config.budget_bytes(),
                )
                .map_err(|e| e.to_string())?;
                st.replay
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .reconfigure(config);
                st.replay_config = config;
            }
            let container = st
                .limits
                .get_text("output.container")
                .unwrap_or_else(|_| "mp4".to_owned());
            let event = self.log(&mut st, "mode_set", &format!("mode={normalized} container={container}"));
            (container, event)
        };
        self.evaluate_event_playbooks(&event);
        Ok(json!({
            "mode": normalized,
            "container": container,
        }))
    }

    fn set_frame_rate(&self, fps: u32) -> R<V> {
        if fps == 0 {
            return Err("Frame rate must be at least one frame per second".into());
        }
        let mut st = self.lock();
        st.settings.studio.fps = fps;
        st.settings.basic.fps = fps;
        self.log(&mut st, "frame_rate_set", &format!("fps={fps}"));
        Ok(json!({"frame_rate": fps}))
    }

    fn set_bitrate_kbps(&self, kbps: u64) -> R<V> {
        if kbps == 0 {
            return Err("Bitrate must be at least one kilobit per second".into());
        }
        let kbps_u32 =
            u32::try_from(kbps).map_err(|_| "Bitrate exceeds the encoder field range".to_owned())?;
        let mut st = self.lock();
        st.settings.studio.video_bitrate_kbps = kbps_u32;
        st.settings.basic.video_bitrate_kbps = kbps_u32;
        self.log(&mut st, "bitrate_set", &format!("bitrate_kbps={kbps_u32}"));
        Ok(json!({"bitrate_kbps": kbps_u32}))
    }

    fn set_constant_frame_rate(&self, on: bool) -> R<V> {
        let timing = if on { "cfr" } else { "vfr" };
        let mut st = self.lock();
        st.settings.studio.timing = timing.to_owned();
        st.settings.basic.timing = timing.to_owned();
        self.log(
            &mut st,
            "constant_frame_rate_set",
            &format!("on={on} timing={timing}"),
        );
        Ok(json!({"constant_frame_rate": on, "timing": timing}))
    }

    fn set_multi_track_audio(&self, on: bool) -> R<V> {
        let tracks = if on {
            vec![
                crate::screen_capture::config::default_audio_track(),
                crate::screen_capture::config::default_audio_track(),
            ]
        } else {
            vec![crate::screen_capture::config::default_audio_track()]
        };
        let mut st = self.lock();
        st.settings.studio.audio_tracks = tracks.clone();
        st.settings.basic.audio_tracks = tracks;
        if on && st.track_count < 2 {
            st.track_count = 2;
        }
        let track_len = st.settings.studio.audio_tracks.len();
        self.log(
            &mut st,
            "multi_track_audio_set",
            &format!("on={on} tracks={track_len}"),
        );
        Ok(json!({
            "multi_track_audio": on,
            "audio_tracks": track_len,
        }))
    }

    fn select_transition(&self, transition: &str) -> R<V> {
        let transition = crate::capture_studio_widgets::SceneTransition::parse(transition)
            .ok_or_else(|| format!("Unknown transition {transition:?}"))?.label();
        let mut st = self.lock();
        st.transition = transition.to_owned();
        st.control.lock().unwrap_or_else(|p| p.into_inner()).selected_transition = transition.to_owned();
        self.log(
            &mut st,
            "transition_selected",
            &format!("transition={transition}"),
        );
        Ok(json!({"transition": transition}))
    }

    fn rescan_sources(&self) -> R<V> {
        let discovered = crate::capture::list_sources();
        let sources: Vec<V> = discovered
            .iter()
            .map(|src| json!({"id": src.id, "label": src.label}))
            .collect();
        let mut st = self.lock();
        self.log(
            &mut st,
            "sources_rescanned",
            &format!("count={}", sources.len()),
        );
        Ok(json!({"count": sources.len(), "sources": sources}))
    }

    fn select_widget_source_with_target(
        &self,
        kind: &str,
        name: &str,
        target: Option<&str>,
    ) -> R<V> {
        let id_arg = if kind == "media" {
            if Path::new(name).is_file() {
                Some(name.to_owned())
            } else {
                None
            }
        } else if kind == "srt" || kind == "rist" {
            Some(name.to_owned())
        } else if kind == "web_page" {
            let chosen = target
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            chosen.or_else(|| Some(safe_source_token(name, kind)))
        } else {
            Some(safe_source_token(name, kind))
        };
        let layer_arg = Some(safe_source_token(name, kind));
        // Hide previously active layers only after source validation succeeds so a
        // scoped failure (such as web_page without a URL) never mutates the scene.
        self.source_switch_with_options(kind, id_arg.as_deref(), layer_arg.as_deref(), None, true)
    }

    fn select_playbook(&self, name: &str) -> R<V> {
        let mut st = self.lock();
        st.selected_playbook = Some(name.to_owned());
        self.log(&mut st, "playbook_selected", &format!("name={name}"));
        Ok(json!({"selected_playbook": name}))
    }

    fn configure_pad_grid(&self, rows: usize, columns: usize) -> R<V> {
        if rows == 0 || columns == 0 {
            return Err("Grid requires at least one row and one column".into());
        }
        let mut st = self.lock();
        st.pad_grid = (rows, columns);
        self.log(
            &mut st,
            "pad_grid_configured",
            &format!("rows={rows} columns={columns}"),
        );
        Ok(json!({"rows": rows, "columns": columns}))
    }

    fn assign_pad_key(&self, index: usize, label: &str, runs: &str) -> R<V> {
        let mut st = self.lock();
        self.log(
            &mut st,
            "pad_key_assigned",
            &format!("index={index} label={label} runs={runs}"),
        );
        Ok(json!({"index": index, "label": label, "runs": runs}))
    }

    fn apply_widget_settings(
        &self,
        studio: &crate::capture_studio_widgets::CaptureStudioState,
    ) -> R<()> {
        self.refresh_settings()?;
        self.set_mode(&studio.mode().label().to_ascii_lowercase())?;
        self.set_frame_rate(studio.frame_rate())?;
        self.set_bitrate_kbps(studio.bitrate_kbps())?;
        self.encode_profile_select(studio.codec().label(), None)?;
        self.set_constant_frame_rate(studio.constant_frame_rate())?;
        self.set_multi_track_audio(studio.multi_track_audio())?;
        self.select_transition(studio.transition().label())?;
        Ok(())
    }

    /// Bind the widget operation to the live studio. Every outcome the
    /// widgets left behind runs against the real studio, and any failed or
    /// unbound outcome fails the operation so callers receive `isError: true`.
    fn sync_widget_studio(&self, result: &V) -> R<V> {
        let state = result
            .get("state")
            .and_then(|state| {
                state.get(crate::capture_studio_widgets::CAPTURE_STUDIO_WIDGET)
            })
            .cloned()
            .unwrap_or(V::Null);
        let mut bound = Vec::new();
        if let Some(outcomes) = result.get("outcomes").and_then(|v| v.as_array()) {
            for entry in outcomes {
                let Some(outcome) = entry.get("outcome") else {
                    continue;
                };
                let name = outcome
                    .get("outcome")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let applied = self
                    .bind_widget_outcome(&state, &name, outcome)
                    .map_err(|error| format!("{name}: {error}"))?;
                bound.push(json!({
                    "outcome": name,
                    "studio": {"applied": true, "result": applied}
                }));
            }
        }
        Ok(json!({"bound": bound}))
    }

    /// Run one widget outcome against the real studio and return the applied
    /// result or an explicit error.
    fn bind_widget_outcome(&self, state: &V, name: &str, outcome: &V) -> R<V> {
        match name {
            "mode_set" => {
                let mode = outcome["mode"].as_str().unwrap_or_default();
                self.set_mode(mode)
            }
            "frame_rate_set" => {
                let fps = outcome["frame_rate"]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or("Missing or invalid frame_rate")?;
                self.set_frame_rate(fps)
            }
            "bitrate_set" => {
                let kbps = outcome["bitrate_kbps"]
                    .as_u64()
                    .ok_or("Missing or invalid bitrate_kbps")?;
                self.set_bitrate_kbps(kbps)
            }
            "recording_started" => self.command("capture_start", &[]),
            "recording_stopped" => self.command("capture_stop", &[]),
            "streaming_started" => {
                let endpoint = outcome.get("endpoint").and_then(|v| v.as_str());
                self.stream_start(endpoint)
            }
            "streaming_stopped" => self.stream_stop(),
            "clip_saved" => {
                let seconds = outcome["receipt"]["requested_seconds"]
                    .as_u64()
                    .ok_or("Missing requested_seconds")?;
                self.command(
                    "replay_save",
                    &[("duration_seconds".to_string(), seconds.to_string())],
                )
            }
            "playbook_registered" => {
                let playbook = outcome["name"].as_str().unwrap_or_default();
                Ok(json!({"registered": playbook}))
            }
            "playbook_selected" => {
                let playbook = outcome["name"].as_str().unwrap_or_default();
                self.select_playbook(playbook)
            }
            "playbook_run" => {
                let playbook = outcome["receipt"]["name"].as_str().unwrap_or_default();
                self.command(
                    "playbook_run",
                    &[("name".to_string(), playbook.to_string())],
                )
            }
            "clip_window_set" => {
                let seconds = outcome["clip_window_seconds"]
                    .as_u64()
                    .ok_or("Missing clip_window_seconds")?;
                Ok(json!({"clip_window_seconds": seconds}))
            }
            "grid_configured" => {
                let rows = outcome["rows"].as_u64().ok_or("Missing rows")? as usize;
                let columns = outcome["columns"].as_u64().ok_or("Missing columns")? as usize;
                self.configure_pad_grid(rows, columns)
            }
            "key_assigned" => {
                let index = outcome["index"].as_u64().ok_or("Missing index")? as usize;
                let label = outcome["label"].as_str().unwrap_or_default();
                let runs = outcome["runs"].as_str().unwrap_or_default();
                self.assign_pad_key(index, label, runs)
            }
            "source_selected" => {
                let source = outcome["source"].as_str().unwrap_or_default();
                let (kind, id) = widget_source(state, source).ok_or_else(|| {
                    format!("the widget carries no source named {source:?}")
                })?;
                let target = (kind == "web_page")
                    .then(|| state.get("web_page_url").and_then(|v| v.as_str()))
                    .flatten();
                self.select_widget_source_with_target(&kind, &id, target)
            }
            "web_page_url_set" => {
                let url = outcome["url"].as_str().unwrap_or_default();
                if !url.trim().is_empty() {
                    let source = state
                        .get("source")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Web Page");
                    if widget_source(state, source)
                        .is_some_and(|(kind, _)| kind == "web_page")
                    {
                        return self.select_widget_source_with_target("web_page", source, Some(url));
                    }
                }
                Ok(json!({"web_page_url": url}))
            }
            "web_page_configured" => {
                let source = outcome["source"].as_str().unwrap_or("Web Page");
                let url = outcome["url"].as_str().unwrap_or_default();
                self.select_widget_source_with_target("web_page", source, Some(url))
            }
            "sources_rescanned" => self.rescan_sources(),
            "codec_selected" => {
                let codec = outcome["codec"].as_str().unwrap_or_default();
                self.command(
                    "encode_profile",
                    &[("codec".to_string(), codec.to_string())],
                )
            }
            "constant_frame_rate_set" => {
                let on = outcome["on"]
                    .as_bool()
                    .ok_or("Missing constant_frame_rate flag")?;
                self.set_constant_frame_rate(on)
            }
            "multi_track_audio_set" => {
                let on = outcome["on"]
                    .as_bool()
                    .ok_or("Missing multi_track_audio flag")?;
                self.set_multi_track_audio(on)
            }
            "transition_selected" => {
                let transition = outcome["transition"].as_str().unwrap_or_default();
                self.select_transition(transition)
            }
            "command_forwarded" => {
                let command = outcome
                    .get("forwarded_command")
                    .and_then(|v| v.as_str())
                    .or_else(|| outcome.get("command").and_then(|v| v.as_str()))
                    .unwrap_or_default();
                match command {
                    "start_capture" => self.command("capture_start", &[]),
                    "stop_capture" => self.command("capture_stop", &[]),
                    "start_stream" => {
                        let endpoint = outcome.get("endpoint").and_then(|v| v.as_str());
                        self.stream_start(endpoint)
                    }
                    "stop_stream" => self.stream_stop(),
                    "select_source" | "select_previous_source" | "select_next_source" => {
                        let source = state
                            .get("source")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let (kind, id) = widget_source(state, source).ok_or_else(|| {
                            format!("the widget carries no source named {source:?}")
                        })?;
                        let target = (kind == "web_page")
                            .then(|| state.get("web_page_url").and_then(|v| v.as_str()))
                            .flatten();
                        self.select_widget_source_with_target(&kind, &id, target)
                    }
                    "rescan_sources" => self.rescan_sources(),
                    "select_codec" => {
                        let codec = state
                            .get("codec")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        self.command(
                            "encode_profile",
                            &[("codec".to_string(), codec.to_string())],
                        )
                    }
                    "set_constant_frame_rate" => {
                        let on = state
                            .get("constant_frame_rate")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        self.set_constant_frame_rate(on)
                    }
                    "set_multi_track_audio" => {
                        let on = state
                            .get("multi_track_audio")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        self.set_multi_track_audio(on)
                    }
                    "select_transition" => {
                        let transition = state
                            .get("transition")
                            .and_then(|v| v.as_str())
                            .unwrap_or("cut");
                        self.select_transition(transition)
                    }
                    other => self.command(other, &[]),
                }
            }
            other => Err(format!(
                "the studio holds no binding for outcome {other:?}"
            )),
        }
    }

    /// Run one studio command by name. The RPC dispatch surface and the
    /// playbook runner share this router, so a playbook drives the product
    /// exactly as a controller does.
    fn command(&self, name: &str, arguments: &[(String, String)]) -> R<V> {
        self.refresh_settings()?;
        let find = |key: &str| {
            arguments
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        let required = |key: &str| {
            find(key)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| format!("Provide {key}"))
        };
        let count = |key: &str| {
            find(key)
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(|| format!("Provide {key}"))
        };
        match name {
            "capture_start" => {
                let parse_opt_pos = |key: &str| -> R<Option<u64>> {
                    match find(key).filter(|v| !v.is_empty()) {
                        None => Ok(None),
                        Some(raw) => raw
                            .trim()
                            .parse::<u64>()
                            .ok()
                            .filter(|&n| n >= 1)
                            .map(Some)
                            .ok_or_else(|| format!("{key} must be a positive whole number")),
                    }
                };
                self.capture_start_with_debounce(
                    find("name"),
                    find("scene"),
                    parse_opt_pos("ad_skip_enter_frames")?,
                    parse_opt_pos("ad_skip_resume_frames")?,
                )
            }
            "capture_pause" => self.capture_pause(),
            "capture_resume" => self.capture_resume(),
            "capture_stop" => self.capture_stop(),
            "stream_start" => self.stream_start(find("endpoint")),
            "stream_stop" => self.stream_stop(),
            "stream_toggle" => self.stream_toggle(find("endpoint")),
            "scene_switch" => {
                let mut options = json!({});
                if let Some(kind) = find("transition") { options["kind"] = json!(kind); }
                if let Some(ms) = find("duration_ms") {
                    options["duration_ms"] = json!(ms.parse::<u64>().map_err(|_| "Invalid duration_ms")?);
                }
                self.take_scene(required("scene")?, &options).map(|(value, _)| value)
            }
            "scene_new" => self.scene_new(
                required("name")?,
                find("width").and_then(|v| v.parse().ok()),
                find("height").and_then(|v| v.parse().ok()),
            ),
            "source_switch" => self.source_switch(required("kind")?, find("id"), find("layer"), find("scene")),
            "rescan_sources" => self.rescan_sources(),
            "set_mode" => self.set_mode(required("mode")?),
            "set_frame_rate" => {
                let fps = u32::try_from(count("frame_rate")?)
                    .map_err(|_| "Frame rate exceeds the encoder field range".to_owned())?;
                self.set_frame_rate(fps)
            }
            "set_bitrate_kbps" => self.set_bitrate_kbps(count("bitrate_kbps")?),
            "set_constant_frame_rate" => {
                let on = match required("on")? {
                    "true" | "on" => true,
                    "false" | "off" => false,
                    other => return Err(format!("The CFR flag '{other}' is not true or false")),
                };
                self.set_constant_frame_rate(on)
            }
            "set_multi_track_audio" => {
                let on = match required("on")? {
                    "true" | "on" => true,
                    "false" | "off" => false,
                    other => return Err(format!("The multi-track flag '{other}' is not true or false")),
                };
                self.set_multi_track_audio(on)
            }
            "select_transition" => self.select_transition(required("transition")?),
            "audio_mute" => {
                let mute = match find("mute") {
                    None => None,
                    Some("true") => Some(true),
                    Some("false") => Some(false),
                    Some(other) => {
                        return Err(format!("The mute flag '{other}' is not true or false"))
                    }
                };
                self.audio_mute(count("track")?, mute)
            }
            "audio_solo" => {
                let solo = match find("solo") {
                    None => None,
                    Some("true") => Some(true),
                    Some("false") => Some(false),
                    Some(other) => {
                        return Err(format!("The solo flag '{other}' is not true or false"))
                    }
                };
                self.audio_solo(count("track")?, solo)
            }
            "audio_gain" => {
                let gain = find("gain_db")
                    .and_then(|v| v.parse::<f64>().ok())
                    .ok_or("Provide gain_db")?;
                self.audio_gain(count("track")?, gain)
            }
            "audio_balance" => {
                let bal = find("balance")
                    .and_then(|v| v.parse::<f64>().ok())
                    .ok_or("Provide balance")?;
                let smoothing = find("smoothing_ms").and_then(|v| v.parse::<f64>().ok());
                self.audio_balance(count("track")?, bal, find("pan_law"), smoothing)
            }
            "audio_mono_downmix" => {
                let mono = match find("mono_downmix") {
                    None => None,
                    Some("true") => Some(true),
                    Some("false") => Some(false),
                    Some(other) => {
                        return Err(format!("The mono_downmix flag '{other}' is not true or false"))
                    }
                };
                let smoothing = find("smoothing_ms").and_then(|v| v.parse::<f64>().ok());
                self.audio_mono_downmix(count("track")?, mono, smoothing)
            }
            "audio_sync_offset" => {
                let offset = find("sync_offset_ms")
                    .and_then(|v| v.parse::<f64>().ok())
                    .ok_or("Provide sync_offset_ms")?;
                let smoothing = find("smoothing_ms").and_then(|v| v.parse::<f64>().ok());
                self.audio_sync_offset(count("track")?, offset, smoothing)
            }
            "encode_profile" => self.encode_profile_select(required("codec")?, find("preference")),
            "replay_save" => self.replay_save(
                count("duration_seconds")?,
                find("width").and_then(|v| v.parse().ok()),
                find("height").and_then(|v| v.parse().ok()),
                find("name"),
                find("source_wav"),
                find("resource_mode"),
                find("container"),
                find("output_dir"),
                find("name_pattern"),
            ),
            "playbook_run" => self.run_playbook(required("name")?),
            "studio_export" => self.export(),
            "studio_status" => self.status(0),
            "studio_events" => self.events_after(
                find("after").and_then(|v| v.parse().ok()),
                find("limit").and_then(|v| v.parse().ok()),
            ),
            other => Err(format!("The studio does not know the command '{other}'")),
        }
    }
}

impl ActionExecutor for Studio {
    fn execute(&self, action: &Action, _variables: &VariableTable) -> Result<(), String> {
        self.command(&action.command, &action.arguments).map(|_| ())
    }
}

impl crate::streaming_backend::LiveStudioBridge for Studio {
    fn latest_program_frame(&self) -> Option<crate::screen_capture::frame::Frame> {
        let ctrl = {
            let st = self.lock();
            st.control.clone()
        };
        let frame = ctrl
            .lock()
            .ok()
            .and_then(|guard| guard.protected_program());
        frame
    }

    fn live_audio_feed(&self) -> Option<crate::streaming_backend::LiveStudioAudioFeed> {
        let st = self.lock();
        Some(crate::streaming_backend::LiveStudioAudioFeed {
            control: st.control.clone(),
            replay: st.replay.clone(),
        })
    }

    fn camera_status(&self) -> crate::program_camera::Status {
        let ctrl = match self.state.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            Some(st) => st.control.clone(),
            None => return crate::program_camera::Status::default(),
        };
        let status = ctrl.lock().unwrap_or_else(|e| e.into_inner()).camera.status();
        status
    }

    fn dispatch_hotkey_live(
        &self,
        action: crate::streaming_outputs::HotkeyAction,
        phase: crate::streaming_outputs::DispatchPhase,
    ) -> R<Option<(String, V)>> {
        use crate::streaming_outputs::{DispatchPhase, HotkeyAction};
        match action {
            HotkeyAction::ToggleRecord => {
                let active = self.lock().capture_running();
                if active {
                    let res = self.capture_stop()?;
                    Ok(Some(("Live studio recording stopped".into(), res)))
                } else {
                    let res = self.capture_start(None, None)?;
                    Ok(Some(("Live studio recording started".into(), res)))
                }
            }
            HotkeyAction::ToggleStream => {
                let (streaming, has_endpoint) = {
                    let st = self.lock();
                    let ep = st
                        .limits
                        .get_text("stream.endpoint")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| {
                            st.limits
                                .get_text("stream.server_url")
                                .ok()
                                .filter(|s| !s.trim().is_empty())
                        });
                    (
                        st.pending_stream.is_some() || st.stream_running(),
                        ep.is_some(),
                    )
                };
                if streaming {
                    let res = self.stream_stop()?;
                    let message = if res["cancelling"] == true {
                        "Cancelling stream startup"
                    } else {
                        "Live studio stream stopped"
                    };
                    Ok(Some((message.into(), res)))
                } else if has_endpoint {
                    let res = self.stream_start(None)?;
                    Ok(Some(("Live studio stream started".into(), res)))
                } else {
                    Ok(None)
                }
            }
            HotkeyAction::ToggleScene => {
                let next_scene = {
                    let st = self.lock();
                    let scenes = st.scene_set()?;
                    if scenes.scenes.is_empty() {
                        None
                    } else {
                        let next_idx = (scenes.active + 1) % scenes.scenes.len();
                        Some(scenes.scenes[next_idx].name.clone())
                    }
                };
                match next_scene {
                    Some(name) => {
                        let res = self.scene_switch(&name)?;
                        Ok(Some((format!("Live studio switched scene to {name}"), res)))
                    }
                    None => Err("No scene is available to switch to".into()),
                }
            }
            HotkeyAction::ToggleSource => {
                let muted = self.lock().audio.get(&1).is_some_and(|t| t.muted);
                let res = self.audio_mute(1, Some(!muted))?;
                Ok(Some((
                    if !muted {
                        "Live studio audio track 1 muted".into()
                    } else {
                        "Live studio audio track 1 unmuted".into()
                    },
                    res,
                )))
            }
            HotkeyAction::ToggleReplay => {
                let has_packets = self.live_runtime_state().retained_packets > 0;
                if has_packets {
                    let default_secs = (self.lock().replay_config.retention_ms() / 1000).max(1);
                    let res = self.replay_save(
                        default_secs,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )?;
                    Ok(Some(("Live studio replay clip saved".into(), res)))
                } else {
                    Err("No replay packets are available to save".into())
                }
            }
            HotkeyAction::PushToTalk => {
                let muted = phase != DispatchPhase::Pressed;
                let res = self.audio_mute(1, Some(muted))?;
                Ok(Some((
                    if muted {
                        "Live studio push-to-talk released".into()
                    } else {
                        "Live studio push-to-talk engaged".into()
                    },
                    res,
                )))
            }
            HotkeyAction::PushToMute => {
                let muted = phase == DispatchPhase::Pressed;
                let res = self.audio_mute(1, Some(muted))?;
                Ok(Some((
                    if muted {
                        "Live studio push-to-mute engaged".into()
                    } else {
                        "Live studio push-to-mute released".into()
                    },
                    res,
                )))
            }
        }
    }
}

#[derive(Default)]
pub struct State {
    pub key: String,
    remote: Option<net::Server>,
    server: Option<net::Server>,
    shared: Arc<Desktop>,
    bind: String,
    /// Port chosen for the headless server (--serve [port] or the Connections Serve button).
    bind_port: Option<u16>,
    /// Live per-endpoint bitmask shared with the running HTTP listener so toggling
    /// MCP / ACP / A2A routes updates in place without tearing down the socket.
    endpoints: Arc<AtomicU8>,
    /// Address the running listener is bound to.
    bound_host: Option<std::net::Ipv4Addr>,
    /// Configured port the running listener was started for.
    bound_configured_port: Option<u16>,
    /// Whether the running listener announces itself over mDNS.
    bound_advertise: bool,
    /// Local runtime connection file (`runtime_server.connection`) written while
    /// the MCP listener is running so one-shot CLI live commands can route here.
    runtime_connection: Option<(PathBuf, String)>,
    /// Unattended background radio/podcast recording scheduler running with the server.
    radio_scheduler: Option<crate::radio_podcast::SchedulerGuard>,
}

impl Drop for State {
    fn drop(&mut self) {
        self.clear_runtime_connection();
    }
}
struct Desktop {
    remote_port: std::sync::atomic::AtomicU16,
    remote_max_connections: std::sync::atomic::AtomicU64,
    remote_max_command_bytes: std::sync::atomic::AtomicU64,
    jobs: Mutex<Vec<Job>>,
    cfg: Mutex<Option<Config>>,
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    changed: Mutex<Option<Config>>,
    studio: Studio,
}

// Background recordings share the running studio. Keep weak handles only,
// including when the desktop hosts a separate Connections listener.
static OUTPUTS: Mutex<Vec<std::sync::Weak<Desktop>>> = Mutex::new(Vec::new());

pub(crate) fn stop_completion_outputs() -> R<V> {
    let hosts: Vec<_> = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner())
        .iter().filter_map(std::sync::Weak::upgrade).collect();
    let mut receipts = Vec::new();
    for host in &hosts {
        let studio = &host.studio;
        let (capture, stream) = {
            let state = studio.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(st) = state.as_ref() else { continue };
            (st.capture.is_some(), st.stream.is_some() || st.pending_stream.is_some())
        };
        if capture {
            receipts.push(studio.capture_stop()?);
        }
        if stream {
            receipts.push(studio.stream_stop()?);
        }
    }
    // A one-shot CLI can also finalize live outputs on the local listener.
    let connection = home().join(RUNTIME_CONNECTION_FILE);
    if hosts.is_empty() && connection.is_file() {
        if connection.is_symlink() {
            return Err("Invalid local studio connection".into());
        }
        let client = crate::net::Client::load(&connection)?;
        if !client.addr.ip().is_loopback() {
            return Err("Output control requires the local studio".into());
        }
        client.rpc("initialize", json!({"protocolVersion":crate::net::VERSION,"capabilities":{},"clientInfo":{"name":"Studio","version":crate::net::VERSION}}))?;
        client.rpc("notifications/initialized", json!({}))?;
        let status = client.call("studio_status", json!({}))?;
        for (key, method) in [("capture","capture_stop"), ("stream","stream_stop")] {
            let output = &status[key];
            if output["running"] == true || output["starting"] == true || output["state"] == "finished" {
                receipts.push(client.call(method, json!({}))?);
            }
        }
    }
    if receipts.iter().any(|r| r["cancelling"] == true) {
        return Err("Stream startup cancellation is still pending".into());
    }
    Ok(json!({"stopped": receipts.len(), "receipts":receipts}))
}

impl Default for Desktop {
    fn default() -> Self {
        Self {
            remote_port: std::sync::atomic::AtomicU16::new(0),
            remote_max_connections: std::sync::atomic::AtomicU64::new(24),
            remote_max_command_bytes: std::sync::atomic::AtomicU64::new(
                crate::studio_remote::DEFAULT_MAX_COMMAND_BYTES as u64,
            ),
            jobs: Mutex::new(Vec::new()),
            cfg: Mutex::new(None),
            tx: Mutex::new(None),
            changed: Mutex::new(None),
            studio: Studio::default(),
        }
    }
}
impl State {
    pub(crate) fn attach_completion_outputs(&self) {
        let mut outputs = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner());
        outputs.retain(|host| host.strong_count() > 0);
        let host = Arc::downgrade(&self.shared);
        if !outputs.iter().any(|existing| existing.ptr_eq(&host)) {
            outputs.push(host);
        }
    }

    fn bind_remote(&mut self, port: u16) -> R<u16> {
        let key = load_or_create_server_key(&home())?;
        let server = net::listen_with_endpoints(
            self.shared.clone(),
            &key,
            port,
            None,
            false,
            Arc::new(AtomicU8::new(net::ENDPOINT_STUDIO)),
        )?;
        let bound = server.port();
        self.remote = Some(server);
        self.shared.remote_port.store(bound, Ordering::Release);
        Ok(bound)
    }

    pub(crate) fn sync_remote(
        &mut self,
        settings: &crate::settings_registry::SettingsRegistry,
    ) -> R<()> {
        let enabled = settings
            .get_bool("studio.remote_enabled")
            .map_err(|e| e.to_string())?;
        let port = settings
            .get_int("studio.remote_port")
            .map_err(|e| e.to_string())? as u16;
        let max_cmd = settings
            .get_int("studio.remote_max_command_bytes")
            .unwrap_or(crate::studio_remote::DEFAULT_MAX_COMMAND_BYTES as i64)
            .max(0) as u64;
        let connections = settings
            .get_int("studio.remote_max_connections")
            .map_err(|e| e.to_string())?;
        if !enabled {
            self.remote = None;
            self.shared.remote_port.store(0, Ordering::Release);
        } else if self.remote.as_ref().is_none_or(|s| s.port() != port) {
            // Keep the previous authenticated endpoint alive if binding the
            // requested replacement fails.
            self.bind_remote(port)
                .map_err(|e| format!("Studio control unavailable on port {port}. {e}"))?;
        }
        self.shared
            .remote_max_connections
            .store(connections as u64, Ordering::Release);
        self.shared
            .remote_max_command_bytes
            .store(max_cmd, Ordering::Release);
        Ok(())
    }

    pub(crate) fn rotate_pairing_key(
        &mut self,
        settings: &crate::settings_registry::SettingsRegistry,
    ) -> R<()> {
        self.remote = None;
        self.shared.remote_port.store(0, Ordering::Release);
        rotate_server_key(&home())?;
        self.sync_remote(settings)
    }

    pub(crate) fn validate_camera_settings(
        &self,
        settings: &crate::settings_registry::SettingsRegistry,
    ) -> R<()> {
        self.shared
            .studio
            .validate_camera_settings(settings, None)
            .map(|_| ())
    }

    pub(crate) fn sync_camera(&self) -> R<()> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.configure_camera()
    }

    pub(crate) fn studio_camera(&self, request: V) -> R<V> {
        self.shared.dispatch("studio_camera", &request)
    }

    pub(crate) fn set_preview_scene(&self, target: Option<&str>) -> R<()> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.set_preview_scene(target).map(|_| ())
    }

    pub(crate) fn preview_index(&self) -> Option<usize> {
        let state = self.shared.studio.state.lock().ok()?;
        let studio = state.as_ref()?;
        crate::program_camera::FeedSource::Preview
            .resolve_scene_index(studio.scene_set().ok()?, studio.preview_scene.as_deref())
            .ok()
    }

    pub(crate) fn camera_status(&self) -> crate::program_camera::Status {
        use crate::streaming_backend::LiveStudioBridge;
        self.shared.studio.camera_status()
    }

    pub(crate) fn shutdown_studio(&mut self) -> R<()> {
        self.remote = None;
        self.shared.remote_port.store(0, Ordering::Release);
        self.server = None;
        self.finish_studio()
    }

    fn finish_studio(&self) -> R<()> {
        let studio = &self.shared.studio;
        let (stream, capture) = {
            let state = studio.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(st) = state.as_ref() else {
                return Ok(());
            };
            (
                st.stream.is_some() || st.pending_stream.is_some(),
                st.capture.is_some(),
            )
        };
        let recording = capture.then(|| studio.capture_stop()).transpose();
        let streaming = stream.then(|| studio.stream_stop()).transpose();
        recording.and(streaming).map(|_| ())
    }

    pub(crate) fn studio_capture_snapshot(&self) -> Option<CaptureSnapshot> {
        let guard = self
            .shared
            .studio
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let running = guard.as_ref()?.capture.as_ref()?;
        Some(CaptureSnapshot {
            id: running.id,
            frames: running.handle.frames(),
            elapsed: running.handle.elapsed(),
            finished: running.handle.finished(),
            is_engine: running.handle.is_engine(),
            pause: running.handle.pause_status().ok(),
        })
    }
    pub(crate) fn studio_finished_capture_id(&self) -> Option<u64> {
        self.shared
            .studio
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(|st| st.capture.as_ref())
            .filter(|c| c.handle.finished())
            .map(|c| c.id)
    }
    pub(crate) fn studio_capture_finished(&self) -> bool {
        self.studio_finished_capture_id().is_some()
    }
    pub(crate) fn studio_start_engine_capture(
        &self,
        engine_mode: EngineMode,
        mode_label: &str,
        settings: &EngineSettings,
        out_dir: &Path,
        base_name: &str,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.start_engine_capture_custom(
            engine_mode,
            mode_label,
            settings,
            out_dir,
            base_name,
        )
    }
    pub(crate) fn studio_start_window_capture(
        &self,
        base_name: &str,
        start: impl FnOnce() -> R<crate::capture::CaptureHandle>,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .start_window_capture_custom(base_name, start)
    }
    pub(crate) fn studio_start_guided_plan(&self, plan: &crate::guided::Plan) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.start_guided_plan(plan)
    }
    pub(crate) fn studio_capture_stop(&self) -> R<Option<capture_engine::CaptureSummary>> {
        let _ = self.shared.studio.refresh_settings();
        match self.shared.studio.stop_active_capture()? {
            CaptureStopOutcome::NoCapture => Ok(None),
            CaptureStopOutcome::Stopped { summary, .. } => Ok(Some(summary)),
        }
    }
    pub(crate) fn studio_capture_stop_finished(
        &self,
        expected_id: Option<u64>,
        engine_only: bool,
    ) -> R<Option<capture_engine::CaptureSummary>> {
        let matches = {
            let guard = self
                .shared
                .studio
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            guard
                .as_ref()
                .and_then(|st| st.capture.as_ref())
                .is_some_and(|c| {
                    c.handle.finished()
                        && (!engine_only || c.handle.is_engine())
                        && expected_id.is_none_or(|id| c.id == id)
                })
        };
        if !matches {
            return Ok(None);
        }
        let _ = self.shared.studio.refresh_settings();
        match self
            .shared
            .studio
            .stop_finished_capture(expected_id, engine_only)?
        {
            CaptureStopOutcome::NoCapture => Ok(None),
            CaptureStopOutcome::Stopped { summary, .. } => Ok(Some(summary)),
        }
    }
    pub(crate) fn studio_capture_pause_toggle(
        &self,
    ) -> R<(crate::recording_pause::PauseStatus, u64)> {
        self.shared
            .studio
            .capture_pause_action(crate::recording_pause::PauseAction::Toggle)
            .map(|(status, _, frames)| (status, frames))
    }
    pub(crate) fn studio_tray_replay(
        &self,
    ) -> Arc<Mutex<crate::capture_tray_replay::TrayReplayController>> {
        self.shared.studio.lock().tray_replay.clone()
    }
    pub(crate) fn studio_tray_drain_now(&self) {
        let guard = self
            .shared
            .studio
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(drainer) = guard.as_ref().and_then(|st| st.tray_drainer.as_ref()) {
            drainer.drain_now();
        }
    }
    pub(crate) fn studio_tray_set_budget_bytes(&self, bytes: u64) {
        let guard = self
            .shared
            .studio
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(drainer) = guard.as_ref().and_then(|st| st.tray_drainer.as_ref()) {
            drainer.set_budget_bytes(bytes);
        }
    }
    pub(crate) fn replay_stats(&self) -> R<(u64, u64)> {
        self.shared.studio.refresh_settings()?;
        let live = self.shared.studio.live_runtime_state();
        Ok((live.retained_packets, live.retained_bytes))
    }
    pub(crate) fn replay_save(&self, duration_seconds: u64, name: Option<&str>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.replay_save(
            duration_seconds,
            None,
            None,
            name,
            None,
            None,
            None,
            None,
            None,
        )
    }
    pub(crate) fn studio_stream_start(&self, endpoint: Option<&str>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.stream_start(endpoint)
    }
    pub(crate) fn studio_stream_stop(&self) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.stream_stop()
    }
    pub(crate) fn studio_streaming(&self) -> bool {
        self.shared
            .studio
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .is_some_and(StudioState::stream_running)
    }
    pub(crate) fn studio_playbook_run(&self, name: &str) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.run_playbook(name)
    }
    pub(crate) fn studio_playbooks(&self) -> Vec<String> {
        let _ = self.shared.studio.refresh_settings();
        self.shared.studio.playbook_stems()
    }
    pub(crate) fn studio_apply_widget_settings(
        &self,
        studio: &crate::capture_studio_widgets::CaptureStudioState,
    ) -> R<()> {
        self.shared.studio.apply_widget_settings(studio)
    }
    pub(crate) fn studio_select_widget_source_with_target(
        &self,
        kind: &str,
        name: &str,
        target: Option<&str>,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .select_widget_source_with_target(kind, name, target)
    }
    pub(crate) fn studio_scenes_snapshot(
        &self,
    ) -> R<(Vec<(String, u32, u32, usize)>, usize, Vec<(String, String, bool)>)> {
        self.shared.studio.refresh_settings()?;
        let st = self.shared.studio.lock();
        let set = st.scene_set()?;
        let scenes = set
            .scenes
            .iter()
            .map(|s| (s.name.clone(), s.width, s.height, s.layers.len()))
            .collect();
        let layers = set
            .active_scene()
            .map(|s| {
                s.layers
                    .iter()
                    .map(|l| (l.name.clone(), l.source.id.clone(), l.visible))
                    .collect()
            })
            .unwrap_or_default();
        Ok((scenes, set.active, layers))
    }
    pub(crate) fn studio_reload_scenes(&self) -> R<()> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.sync_studio_settings()?;
        self.shared.studio.reload_scenes_from_disk()
    }
    pub(crate) fn studio_scene_transition(&self, target: &str) -> R<(V, transition::Prepared)> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.take_scene(target, &json!({}))
    }
    pub(crate) fn studio_transition_options(&self, target: &str) -> R<Option<V>> {
        self.shared.studio.refresh_settings()?;
        let st = self.shared.studio.lock();
        let scenes = st.scene_set()?;
        let index = Studio::scene_index(scenes, target)?;
        Ok(scenes.scenes[index].transition_override.clone())
    }
    pub(crate) fn studio_transition_override(&self, target: &str, options: Option<V>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.transition_override(target, options)
    }
    pub(crate) fn transition_command(&self, method: &str, request: &V) -> R<V> {
        self.shared.dispatch(method, request)
    }
    pub(crate) fn studio_scene_new(
        &self,
        name: &str,
        width: Option<u64>,
        height: Option<u64>,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.scene_new(name, width, height)
    }
    pub(crate) fn studio_toggle_layer_visible(&self, layer_index: usize) -> R<bool> {
        self.shared.studio.refresh_settings()?;
        let mut st = self.shared.studio.lock();
        let scenes = st.scene_set_mut()?;
        let scene = scenes
            .active_scene_mut()
            .ok_or("No active scene")?;
        let layer = scene
            .layers
            .get_mut(layer_index)
            .ok_or("Layer index out of range")?;
        layer.visible = !layer.visible;
        let now = layer.visible;
        scenes.save()?;
        let published = scenes.clone();
        st.control.lock().unwrap_or_else(|p| p.into_inner()).publish_scenes(&published, None);
        crate::output_projector::notify_live_refresh();
        Ok(now)
    }
    pub(crate) fn studio_add_layer(&self, name: &str, kind_str: &str, source_id: &str) -> R<V> {
        self.shared.studio.refresh_settings()?;
        let kind = crate::screen_capture::studio::sources::SourceKind::parse(kind_str)
            .ok_or_else(|| format!("Unknown studio source kind '{kind_str}'"))?;
        let clean_name = if name.trim().is_empty() {
            kind.name().to_owned()
        } else {
            name.trim().to_owned()
        };
        let clean_id = if source_id.trim().is_empty() {
            kind.name().to_owned()
        } else {
            source_id.trim().to_owned()
        };
        let mut st = self.shared.studio.lock();
        let scenes = st.scene_set_mut()?;
        let scene = scenes.active_scene_mut().ok_or("No active scene")?;
        let (cw, ch) = (scene.width, scene.height);
        let layer = crate::screen_capture::studio::scene::Layer::full_canvas(
            &clean_name,
            crate::screen_capture::studio::scene::SourceSpec {
                kind,
                id: clean_id.clone(),
            },
            cw,
            ch,
        );
        scene.layers.push(layer);
        let total = scene.layers.len();
        scenes.save()?;
        Ok(json!({
            "added": clean_name,
            "kind": kind.name(),
            "id": clean_id,
            "layer_count": total,
        }))
    }
    pub(crate) fn studio_remove_layer(&self, layer_index: usize) -> R<usize> {
        self.shared.studio.refresh_settings()?;
        let mut st = self.shared.studio.lock();
        let scenes = st.scene_set_mut()?;
        let scene = scenes.active_scene_mut().ok_or("No active scene")?;
        if layer_index >= scene.layers.len() {
            return Err("Layer index out of range".into());
        }
        scene.layers.remove(layer_index);
        let remaining = scene.layers.len();
        scenes.save()?;
        Ok(remaining)
    }
    pub(crate) fn studio_audio_snapshot(&self) -> (u64, Vec<(u64, bool, f64)>) {
        if self.shared.studio.refresh_settings().is_err() {
            return Default::default();
        }
        let st = self.shared.studio.lock();
        // The Studio dock starts with four visible slots (Program Mix,
        // Microphone, Desktop or first application, and first source / Aux).
        // mixer_sources() lists every input track starting at track 2.
        let count = st.track_count.max(4).max(1 + st.mixer_sources().len() as u64);
        let visible = count;
        let mut tracks = Vec::with_capacity(visible as usize);
        for t in 1..=visible {
            let (muted, gain_db) = st
                .audio
                .get(&t)
                .map(|s| (s.muted, s.gain_db))
                .unwrap_or((false, 0.0));
            tracks.push((t, muted, gain_db));
        }
        (count, tracks)
    }
    pub(crate) fn studio_audio_labels(&self) -> Vec<String> {
        let st = self.shared.studio.lock();
        let mut labels = vec!["Program Mix".to_owned()];
        labels.extend(st.mixer_sources());
        labels
    }
    pub(crate) fn studio_filter_key(&self, track: u64) -> String {
        let st = self.shared.studio.lock();
        match track {
            2 => "mic".into(),
            3 if st.application_inputs.is_empty() => "desktop".into(),
            _ => track
                .checked_sub(2)
                .and_then(|index| st.mixer_sources().get(index as usize).cloned())
                .unwrap_or_else(|| format!("track:{track}")),
        }
    }
    pub(crate) fn studio_audio_solo(&self, track: u64, solo: Option<bool>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.audio_solo(track, solo)
    }
    pub(crate) fn studio_solo_tracks_snapshot(&self) -> std::collections::BTreeSet<u64> {
        if self.shared.studio.refresh_settings().is_err() {
            return Default::default();
        }
        let st = self.shared.studio.lock();
        st.audio
            .iter()
            .filter_map(|(&t, s)| s.solo.then_some(t))
            .collect()
    }
    pub(crate) fn studio_live_telemetry(
        &self,
    ) -> (
        std::collections::BTreeMap<u64, (f32, f32)>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<crate::screen_capture::frame::Frame>,
        String,
        std::collections::BTreeMap<u64, crate::planner::LiveLoudnessReading>,
    ) {
        if self.shared.studio.refresh_settings().is_err() {
            return Default::default();
        }
        let st = self.shared.studio.lock();
        let ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
        let (sl, sc, sa) = ctrl
            .latest_metrics
            .as_ref()
            .map(|m| (m.scope_luma.clone(), m.scope_chroma.clone(), m.scope_audio.clone()))
            .unwrap_or_default();
        (
            ctrl.track_levels.clone(),
            sl,
            sc,
            sa,
            ctrl.protected_program(),
            ctrl.camera.status().detail,
            ctrl.loudness_meters.clone(),
        )
    }
    pub(crate) fn studio_audio_mute(&self, track: u64, mute: Option<bool>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.audio_mute(track, mute)
    }
    pub(crate) fn studio_audio_gain(&self, track: u64, gain_db: f64) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.audio_gain(track, gain_db)
    }
    pub(crate) fn studio_audio_balance(
        &self,
        track: u64,
        balance: f64,
        pan_law: Option<&str>,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .audio_balance(track, balance, pan_law, smoothing_ms)
    }
    pub(crate) fn studio_audio_mono_downmix(
        &self,
        track: u64,
        mono_downmix: Option<bool>,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .audio_mono_downmix(track, mono_downmix, smoothing_ms)
    }
    pub(crate) fn studio_audio_sync_offset(
        &self,
        track: u64,
        sync_offset_ms: f64,
        smoothing_ms: Option<f64>,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .audio_sync_offset(track, sync_offset_ms, smoothing_ms)
    }
    pub(crate) fn studio_audio_balance_snapshot(
        &self,
    ) -> std::collections::BTreeMap<u64, disc_library::studio_audio_mixer::SourceBalanceSyncConfig>
    {
        if self.shared.studio.refresh_settings().is_err() {
            return Default::default();
        }
        let st = self.shared.studio.lock();
        st.audio
            .iter()
            .map(|(&t, s)| (t, s.to_balance_sync()))
            .collect()
    }
    pub(crate) fn studio_set_mode(&self, mode: &str) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.set_mode(mode)
    }
    pub(crate) fn studio_export_bundle(&self) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.export()
    }
    pub(crate) fn studio_update_ad_skip_debounce(&self, reg: &crate::settings_registry::SettingsRegistry) {
        self.shared.studio.update_live_ad_skip_debounce(reg);
    }
    #[cfg(test)]
    pub(crate) fn studio_ad_skip_analysis_snapshot(
        &self,
    ) -> Option<crate::screen_capture::analysis::FrameAnalysisConfig> {
        let st = self.shared.studio.lock();
        let ctrl = st.control.lock().unwrap_or_else(|p| p.into_inner());
        ctrl.ad_skip_analysis
    }
    /// Drop a chapter marker on the recording running in this process.
    pub(crate) fn studio_add_chapter_marker(&self, label: Option<&str>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .add_chapter_marker(label, crate::live_chapter_markers::MarkerSource::Button)
    }
    /// Split the recording running in this process at the current position.
    pub(crate) fn studio_split_recording(&self) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.split_recording()
    }
    /// The markers the recording running in this process carries, so the
    /// Controls dock can show the count while it runs.
    pub(crate) fn studio_chapter_marker_count(&self) -> usize {
        let Some(session) = crate::live_chapter_markers::current() else {
            return 0;
        };
        let Ok(held) = session.lock() else {
            return 0;
        };
        held.status()["marker_count"].as_u64().unwrap_or(0) as usize
    }
    /// Whether the recording running in this process is paused.
    pub(crate) fn studio_recording_paused(&self) -> bool {
        let Some(session) = crate::live_chapter_markers::current() else {
            return false;
        };
        let Ok(held) = session.lock() else {
            return false;
        };
        held.is_paused()
    }
    pub(crate) fn studio_action(&self, name: String, input: V, result: mpsc::Sender<R<V>>) {
        let shared = self.shared.clone();
        thread::spawn(move || {
            let _ = result.send(shared.dispatch(&name, &input));
        });
    }
    pub(crate) fn dispatch_hotkey_event_with_focus(
        &self,
        event: &crate::hotkey_macros::KeyEvent,
        focused: bool,
    ) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared
            .studio
            .dispatch_key_event(event, &json!({"focused": focused}))
    }
    pub(crate) fn list_studio_playbooks(&self) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.playbook_list()
    }
    pub(crate) fn run_studio_playbook(&self, name: &str) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.run_playbook(name)
    }
    pub(crate) fn load_studio_hotkey_profile(&self, args: &V) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.load_hotkey_profile(args)
    }
    /// Runs one control-surface operation against the live studio, so a pad
    /// the user binds in the window drives the same studio the rest of the
    /// window drives.
    pub(crate) fn run_midi_control(&self, args: &V) -> R<V> {
        self.shared.studio.refresh_settings()?;
        let request = crate::engine_cli::operation_input(
            "midi_control",
            &serde_json::to_string(args).unwrap_or_else(|_| "{}".to_owned()),
            true,
        )?;
        let result = crate::engine_cli::midi_control_operation_with_studio(
            &request,
            Some(&self.shared.studio),
        )?;
        self.shared.studio.refresh_settings()?;
        Ok(result)
    }

    /// Starts a background MIDI listener against the live studio so GUI Learn
    /// captures the next incoming message without blocking the window loop.
    pub(crate) fn start_midi_learn_listen(
        &self,
        input_device: Option<String>,
        duration_ms: u64,
    ) -> R<(Arc<AtomicBool>, mpsc::Receiver<R<V>>)> {
        if duration_ms == 0 {
            return Err("MIDI learn timeout must be greater than zero milliseconds.".into());
        }
        self.shared.studio.refresh_settings()?;
        let mut args = json!({
            "action": "listen",
            "duration_ms": duration_ms,
        });
        if let Some(device) = input_device.filter(|d| !d.trim().is_empty()) {
            args["input_device"] = json!(device);
        }
        let request = crate::engine_cli::operation_input(
            "midi_control",
            &args.to_string(),
            true,
        )?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);
        let shared = Arc::clone(&self.shared);
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("midi-learn-listen".into())
            .spawn(move || {
                let result = crate::midi_control_operation::listen_with_stop(
                    &request,
                    Duration::from_millis(duration_ms),
                    Some(&shared.studio),
                    Some(&stop_worker),
                    true,
                );
                let _ = shared.studio.refresh_settings();
                let _ = tx.send(result);
            })
            .map_err(|error| format!("Cannot start MIDI learn listener: {error}"))?;
        Ok((stop, rx))
    }
    pub(crate) fn run_studio_macro(&self, name: &str, profile: Option<&Path>) -> R<V> {
        self.shared.studio.refresh_settings()?;
        self.shared.studio.run_macro(name, profile, &json!({}))
    }
    /// Start the headless server on the given port (None keeps 18767) and return its state and job channel.
    /// Uses the same setup as --serve; dropping the returned state stops the server.
    pub fn start_headless(port: Option<u16>) -> R<(State, mpsc::Receiver<Job>)> {
        // Ensure baseline OS system environment variables (such as Windows
        // SystemRoot for Winsock provider expansion) are present even when
        // launched under a cleared environment.
        disc_os_ffi::fs::ensure_system_env();
        // Individual widget operations own their input validation. Local
        // protocol listeners depend on configured endpoints, never on optional
        // design files on disk.
        let _ = disc_os_ffi::capture_devices::set_dpi_awareness();
        let c = Config::load();
        if !(c.mcp || c.extra.serve_acp || c.extra.serve_a2a) {
            return Err("Enable MCP, ACP or A2A in Connections first".into());
        }
        let mut s = State::default();
        s.attach_completion_outputs();
        s.bind_port = port;
        s.update(&crate::queue::history());
        let (tx, rx) = mpsc::channel();
        let address = s.configure(&c, tx);
        if !address.starts_with("http") {
            return Err(address);
        }
        s.radio_scheduler = Some(crate::radio_podcast::SchedulerGuard::start(
            crate::queue::home(),
            crate::radio_podcast::DEFAULT_SCHEDULER_POLL_MS,
        ));
        let poll_ms = configured_broadcast_schedule_poll_ms();
        let mode = crate::engine_cli::effective_memory_budget_policy()
            .map(|p| p.mode)
            .unwrap_or(crate::memory_budget::ResourceMode::Standard);
        let _ = disc_library::broadcast_capture::ensure_schedule_runner(&home(), poll_ms, mode);
        Ok((s, rx))
    }
}

pub(crate) fn configured_broadcast_schedule_poll_ms() -> u64 {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|reg| reg.get_int("broadcast_capture.poll_interval_ms").ok())
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v >= 50)
        .unwrap_or(1_000)
}

/// Neutral local runtime connection file published while the MCP listener
/// is running so one-shot CLI live commands route directly to this process.
pub const RUNTIME_CONNECTION_FILE: &str = "runtime_server.connection";

impl State {
    fn publish_runtime_connection(&mut self, host: std::net::Ipv4Addr, port: u16, mcp_enabled: bool) {
        if !mcp_enabled || self.key.is_empty() {
            self.clear_runtime_connection();
            return;
        }
        let dir = home();
        if fs::create_dir_all(&dir).is_err() {
            return;
        }
        let path = dir.join(RUNTIME_CONNECTION_FILE);
        if fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return;
        }
        let url = format!("http://{host}:{port}/mcp");
        let body = format!("{url}\n{}\n", self.key);
        let part = path.with_file_name(format!(
            ".runtime-server-conn-{}-{}.part",
            std::process::id(),
            port
        ));
        let mut opts = fs::File::options();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut file) = opts.open(&part) {
            if std::io::Write::write_all(&mut file, body.as_bytes()).is_ok()
                && file.sync_all().is_ok()
                && fs::rename(&part, &path).is_ok()
            {
                self.runtime_connection = Some((path, url));
                return;
            }
            let _ = fs::remove_file(&part);
        }
    }

    fn clear_runtime_connection(&mut self) {
        let Some((path, expected_url)) = self.runtime_connection.take() else {
            return;
        };
        if fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return;
        }
        if let Ok(text) = fs::read_to_string(&path) {
            if text.lines().next().map(str::trim) == Some(expected_url.as_str()) {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

/// Neutral server pairing key filename under the application data folder.
pub const SERVER_KEY_FILE: &str = "server.key";
/// Bounded legacy migration filename read only when `server.key` is absent.
const LEGACY_SERVER_KEY_FILE: &str = "harness-v2.key";

/// Load the server pairing key from `server.key`, migrating a pre-existing
/// legacy key file once if present, or generate a fresh `server.key`.
pub fn load_or_create_server_key(dir: &Path) -> R<String> {
    fs::create_dir_all(dir).s()?;
    let primary = dir.join(SERVER_KEY_FILE);
    if !primary.exists() {
        let legacy = dir.join(LEGACY_SERVER_KEY_FILE);
        if legacy.is_file() {
            let migrated = net::secret(&legacy)?;
            let mut opts = fs::File::options();
            opts.create_new(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut file = opts.open(&primary).s()?;
            std::io::Write::write_all(&mut file, migrated.as_bytes()).s()?;
            file.sync_all().s()?;
            return Ok(migrated);
        }
    }
    net::secret(&primary)
}

/// Rotate the server pairing key, writing only the neutral `server.key` and
/// removing any legacy key file so old credentials cannot persist.
pub fn rotate_server_key(dir: &Path) -> R<String> {
    fs::create_dir_all(dir).s()?;
    let primary = dir.join(SERVER_KEY_FILE);
    let key = net::random();
    crate::queue::save(&primary, &key)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&primary, fs::Permissions::from_mode(0o600));
    }
    let legacy = dir.join(LEGACY_SERVER_KEY_FILE);
    if legacy.exists() {
        let _ = fs::remove_file(&legacy);
    }
    Ok(key)
}

fn primary_endpoint_path(on: [bool; 3]) -> &'static str {
    use crate::serve_controls::Endpoint;
    if on[0] {
        Endpoint::Mcp.path()
    } else if on[1] {
        Endpoint::Acp.path()
    } else {
        Endpoint::A2a.path()
    }
}

fn enabled_endpoint_urls(host: std::net::Ipv4Addr, port: u16, on: [bool; 3]) -> Vec<String> {
    use crate::serve_controls::Endpoint;
    let origin = format!("http://{host}:{port}");
    let mut urls = Vec::new();
    for (index, endpoint) in Endpoint::ALL.iter().enumerate() {
        if on[index] {
            urls.push(endpoint.url(&origin));
        }
    }
    urls
}

impl State {
    pub fn address(&self) -> String {
        if self.server.is_none() {
            return String::new();
        }
        self.bind.split(' ').next().unwrap_or("").to_owned()
    }
    /// Every enabled endpoint URL currently served by this listener, in
    /// MCP, ACP and A2A order. Never claims a route whose endpoint is off.
    pub fn addresses(&self) -> Vec<String> {
        if self.server.is_none() {
            return Vec::new();
        }
        let primary = self.address();
        if primary.is_empty() {
            return Vec::new();
        }
        let origin = primary
            .strip_suffix("/mcp")
            .or_else(|| primary.strip_suffix("/acp"))
            .or_else(|| primary.strip_suffix("/a2a"))
            .unwrap_or(&primary);
        let on = crate::net::endpoint_flags(self.endpoints.load(Ordering::Relaxed));
        let mut out = Vec::new();
        for (index, endpoint) in crate::serve_controls::Endpoint::ALL.iter().enumerate() {
            if on[index] {
                out.push(endpoint.url(origin));
            }
        }
        out
    }
    pub fn busy(&self) -> bool {
        self.shared.jobs.lock().unwrap().iter().any(Job::active)
    }
    pub fn update(&self, jobs: &[Job]) {
        *self.shared.jobs.lock().unwrap() = jobs.to_vec()
    }
    pub fn changed(&self) -> Option<Config> {
        self.shared.changed.lock().unwrap().take()
    }
    #[cfg(test)]
    pub fn inject_remote_config_for_test(&self, cfg: Config) {
        *self.shared.cfg.lock().unwrap() = Some(cfg.clone());
        *self.shared.changed.lock().unwrap() = Some(cfg);
    }
    /// Updates the shared configuration and job channel without stopping or
    /// restarting the live listener.
    pub fn set_config(&mut self, cfg: &Config, tx: mpsc::Sender<Job>) {
        *self.shared.tx.lock().unwrap() = Some(tx);
        *self.shared.cfg.lock().unwrap() = Some(cfg.clone());
    }
    pub fn configure(&mut self, cfg: &Config, tx: mpsc::Sender<Job>) -> String {
        self.set_config(cfg, tx);
        self.set_endpoints([cfg.mcp, cfg.extra.serve_acp, cfg.extra.serve_a2a])
    }
    /// Apply a complete serve plan (endpoints, port, overlay sharing, and mDNS
    /// advertisement) and start or stop the listener accordingly.
    pub fn apply_serve_plan(
        &mut self,
        on: [bool; 3],
        port: u16,
        share: bool,
        advertise: bool,
    ) -> String {
        {
            let mut slot = self.shared.cfg.lock().unwrap();
            let cfg = slot.get_or_insert_with(Config::load);
            cfg.mcp = on[0];
            cfg.extra.serve_acp = on[1];
            cfg.extra.serve_a2a = on[2];
            cfg.share = share;
            cfg.advertise = advertise;
            cfg.extra.serve_port = (port != crate::serve_controls::SERVE_PORT).then_some(port);
        }
        self.set_endpoints(on)
    }
    /// Start or stop the headless server for the three interoperability
    /// endpoints, in MCP, ACP and A2A order. The listener runs while at least
    /// one endpoint is on, and each route refuses its own request when its
    /// endpoint is off, so one switched-off endpoint never takes the others
    /// down with it.
    ///
    /// The live endpoint bitmask is shared with the running listener, so
    /// switching an endpoint on or off updates the routes in place without
    /// dropping or rebinding the TCP socket.
    pub fn set_endpoints(&mut self, on: [bool; 3]) -> String {
        {
            let mut slot = self.shared.cfg.lock().unwrap();
            let cfg = slot.get_or_insert_with(Config::load);
            cfg.mcp = on[0];
            cfg.extra.serve_acp = on[1];
            cfg.extra.serve_a2a = on[2];
        }
        let mut mask = 0u8;
        if on[0] {
            mask |= net::ENDPOINT_MCP;
        }
        if on[1] {
            mask |= net::ENDPOINT_ACP;
        }
        if on[2] {
            mask |= net::ENDPOINT_A2A;
        }
        let any = on.iter().any(|on| *on);
        let cfg = self
            .shared
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        if !any {
            self.endpoints.store(0, Ordering::Relaxed);
            self.clear_runtime_connection();
            self.server = None;
            self.bind.clear();
            self.key.clear();
            self.bound_host = None;
            self.bound_configured_port = None;
            self.bound_advertise = false;
            return "Off   /   Enable an endpoint and apply to start".into();
        }
        let ip = if cfg.share {
            match net::overlay() {
                Some(i) => Some(i),
                None => {
                    self.endpoints.store(0, Ordering::Relaxed);
                    self.clear_runtime_connection();
                    self.server = None;
                    self.bind.clear();
                    self.key.clear();
                    self.bound_host = None;
                    self.bound_configured_port = None;
                    self.bound_advertise = false;
                    return "Private network unavailable. Disable remote access and retry.".into();
                }
            }
        } else {
            None
        };
        let host = ip.unwrap_or(std::net::Ipv4Addr::LOCALHOST);
        let configured_port = self
            .bind_port
            .or_else(|| crate::overrides::resolve_serve_port(&cfg.extra).value);
        let requested_port = match configured_port {
            Some(port) => port,
            None if cfg!(test) => 0,
            None => crate::serve_controls::SERVE_PORT,
        };
        let primary_path = primary_endpoint_path(on);
        // The running listener keeps its socket when only the endpoint set
        // changes: the routes follow the live bitmask instead of a rebind.
        let running_port = self.server.as_ref().map(net::Server::port);
        if let Some(port) = running_port {
            let port_matches = if requested_port != 0 {
                port == requested_port
            } else {
                self.bound_configured_port.is_none()
            };
            if self.bound_host == Some(host)
                && self.bound_configured_port == configured_port
                && self.bound_advertise == cfg.advertise
                && port_matches
            {
                self.endpoints.store(mask, Ordering::Relaxed);
                self.publish_runtime_connection(host, port, on[0]);
                let urls = enabled_endpoint_urls(host, port, on);
                let address = urls
                    .first()
                    .cloned()
                    .unwrap_or_else(|| format!("http://{host}:{port}{primary_path}"));
                self.bind = format!("{address} {}", cfg.advertise);
                return address;
            }
        }
        self.clear_runtime_connection();
        self.server = None;
        self.bind.clear();
        self.bound_host = None;
        self.bound_configured_port = None;
        self.bound_advertise = false;
        self.endpoints.store(mask, Ordering::Relaxed);
        if let Err(e) = fs::create_dir_all(home()) {
            return e.to_string();
        }
        match load_or_create_server_key(&home()).and_then(|key| {
            self.key = key;
            net::listen_with_endpoints(
                self.shared.clone(),
                &self.key,
                requested_port,
                ip,
                cfg.advertise && cfg.share,
                self.endpoints.clone(),
            )
        }) {
            Ok(s) => {
                let bound_port = s.port();
                let urls = enabled_endpoint_urls(host, bound_port, on);
                let address = urls
                    .first()
                    .cloned()
                    .unwrap_or_else(|| format!("http://{host}:{bound_port}{primary_path}"));
                self.server = Some(s);
                self.bind = format!("{address} {}", cfg.advertise);
                self.bound_host = Some(host);
                self.bound_configured_port = configured_port;
                self.bound_advertise = cfg.advertise;
                self.publish_runtime_connection(host, bound_port, on[0]);
                address
            }
            Err(e) => format!("Serve unavailable. {e}"),
        }
    }
    #[cfg(test)]
    pub(crate) fn bound_port(&self) -> Option<u16> {
        self.server.as_ref().map(net::Server::port)
    }
    #[cfg(test)]
    pub(crate) fn endpoint_mask(&self) -> u8 {
        self.endpoints.load(Ordering::Relaxed)
    }
}
fn inspect(p: &Path) -> R<V> {
    let i = match media::probe(p) {
        Ok(i)=>i,
        Err(e)=>return crate::queue::source_metadata(p).map_err(|_|e),
    };
    Ok(
        json!({"width":i.size.0,"height":i.size.1,"duration":i.ticks as f64/1e7,"frame_rate":[i.fps.0,i.fps.1],"pixel_aspect":[i.par.0,i.par.1],"video":if i.video==0x34363248{"h264".into()}else{format!("{:08x}",i.video)},"audio":if i.audio==0x1610{"aac".into()}else{format!("{:08x}",i.audio)}}),
    )
}
fn denoise_frame(args: &V) -> R<V> {
    let width = usize::try_from(args["width"].as_u64().ok_or("Missing width")?)
        .map_err(|_| "Invalid width")?;
    let height = usize::try_from(args["height"].as_u64().ok_or("Missing height")?)
        .map_err(|_| "Invalid height")?;
    let expected = width.checked_mul(height).and_then(|n| n.checked_mul(4))
        .ok_or("Frame dimensions overflow")?;
    let encoded = args["rgba"].as_str().ok_or("Missing RGBA frame")?;
    if encoded.len() != expected.checked_mul(2).ok_or("Frame dimensions overflow")? {
        return Err("RGBA frame length does not match dimensions".into());
    }
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(expected).map_err(|e| e.to_string())?;
    for pair in encoded.as_bytes().chunks_exact(2) {
        let digit = |byte: u8| (byte as char).to_digit(16).ok_or("Invalid RGBA hex") ;
        rgba.push(((digit(pair[0])? << 4) | digit(pair[1])?) as u8);
    }
    let mode = crate::denoise_grain::Mode::parse(args["mode"].as_str().ok_or("Missing mode")?)?;
    crate::denoise_grain::process_rgba(width, height, &mut rgba, mode)?;
    let mut output = String::with_capacity(encoded.len());
    for byte in rgba {
        use std::fmt::Write;
        write!(&mut output, "{byte:02x}").map_err(|e| e.to_string())?;
    }
    Ok(json!({"width":width,"height":height,"rgba":output,"mode":args["mode"]}))
}

fn settings(c: &Config) -> V {
    json!({"movie_folder_selected":!c.dest.is_empty(),"height":c.height,"bitrate":c.quality.rate(),"cleanup":c.quality.texture(),"hardware":c.hw,"auto_start":c.auto,"eject":c.eject,"engine":if c.queen{"queen"}else if c.remote{if c.ai=="@paired"{"realesrgan"}else{"exchange"}}else if c.detail{"adaptive"}else{"standard"},"device":c.device,"intake":!c.watch.is_empty(),"tailscale":c.share,"discovery":c.advertise,"worker_paired":home().join("worker.peer").is_file()})
}
fn device_ids() -> Vec<V> {
    crate::accelerator::devices().into_iter()
        .filter(|device| device["available"] == true)
        .map(|device| device["id"].clone())
        .collect()
}

fn change(c: &mut Config, x: &V) -> R<()> {
    c.quality = crate::quality::Quality::parse(
        x["bitrate"].as_str().unwrap_or(c.quality.rate()),
        x["cleanup"].as_str().unwrap_or(c.quality.texture()),
    )?;
    if !x["height"].is_null() {
        c.height = match number(x, "height")? {
            0 => 0,
            1080 => 1080,
            2160 => 2160,
            _ => return Err("Height must be 0, 1080 or 2160".into()),
        }
    }
    if let Some(v) = x["hardware"].as_bool() {
        c.hw = v
    }
    if let Some(mode) = x["engine"].as_str() {
        if !matches!(mode, "queen" | "standard" | "adaptive" | "exchange" | "realesrgan") {
            return Err("Unknown processing mode".into());
        }
        c.queen = mode == "queen";
        if c.queen && x["height"].is_null() && c.height == 0 {
            c.height = 1080;
        }
        c.detail = mode == "adaptive";
        c.remote = matches!(mode, "realesrgan" | "exchange");
        if mode == "realesrgan" {
            net::Client::load(&home().join("worker.peer"))?;
            c.ai = "@paired".into()
        }
        if mode == "exchange" && (c.ai.is_empty() || c.ai == "@paired") {
            return Err("Choose an exchange folder in Connections".into());
        }
    }
    if let Some(device) = x["device"].as_str() {
        if !matches!(device, "cpu" | "auto") {
            let peer_path = home().join("worker.peer");
            if peer_path.is_file() {
                let peer = net::Client::load(&peer_path)?;
                let capabilities = peer.negotiate()?;
                net::peer_device(&capabilities, device)?;
            } else if !device_ids().iter().any(|id| id == device) {
                return Err("Choose an available device from accelerator.probe".into());
            }
        }
        c.device = device.into()
    }
    c.validate()
}
fn drive(x: &V) -> R<disc::Drive> {
    let id = field(x, "drive_id")?;
    disc::drives()
        .into_iter()
        .find(|d| d.root.to_string_lossy() == id && !d.key.is_empty())
        .ok_or("Drive has no recognized movie".into())
}
fn record(j: &Job) -> V {
    json!({"job_id":j.id,"name":j.title(),"phase":j.phase,"paused":j.paused.load(Ordering::Relaxed),"progress":j.pct,"message":j.note,"feature_count":j.options.len(),"feature":j.pick+1,"exchange_job":j.remote_id,"output_available":j.phase=="Saved","recovery_preview":j.recovery_preview().is_some()})
}

/// The fields the music video rip tool accepts on the wire.
///
/// The list is written one field at a time, so the tool may grow a field
/// without the shape of the schema changing around it.
fn music_video_rip_properties() -> V {
    let mut properties = serde_json::Map::new();
    for (name, schema) in [
        (
            "action",
            json!({
                "type": "string",
                "enum": ["status", "detect", "rip", "identify", "lyrics"]
            }),
        ),
        ("input", json!({"type": ["string", "object"], "minLength": 1})),
        ("output_dir", json!({"type": "string", "minLength": 1})),
        ("output", json!({"type": "string", "minLength": 1})),
        ("catalog_dir", json!({"type": "string", "minLength": 1})),
        ("cover_path", json!({"type": "string", "minLength": 1})),
        (
            "container",
            json!({
                "type": "string",
                "enum": crate::music_video_rip::CONTAINERS
            }),
        ),
        (
            "cut_mode",
            json!({
                "type": "string",
                "enum": crate::music_video_rip::CUT_MODES
            }),
        ),
        (
            "lyrics_source",
            json!({
                "type": "string",
                "enum": crate::music_video_rip::LYRICS_SOURCES
            }),
        ),
        ("name_template", json!({"type": "string", "minLength": 1})),
        ("write_tags", json!({"type": "boolean"})),
        ("write_cover", json!({"type": "boolean"})),
        ("write_lyrics_sidecar", json!({"type": "boolean"})),
        ("overwrite", json!({"type": "boolean"})),
        ("video_bitrate_kbps", json!({"type": "integer", "minimum": 0})),
        ("audio_bitrate_kbps", json!({"type": "integer", "minimum": 0})),
        ("workers", json!({"type": "integer", "minimum": 0})),
        ("sensitivity", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("min_clip_ms", json!({"type": "integer", "minimum": 0})),
        ("max_clip_ms", json!({"type": "integer", "minimum": 0})),
        (
            "silence_db",
            json!({"type": "number", "minimum": -120.0, "maximum": 0.0}),
        ),
        ("min_silence_ms", json!({"type": "integer", "minimum": 0})),
        ("boundary_window_ms", json!({"type": "integer", "minimum": 0})),
        (
            "confidence_floor",
            json!({"type": "number", "minimum": 0.0, "maximum": 1.0}),
        ),
        (
            "confidence_span",
            json!({"type": "number", "minimum": 0.0, "maximum": 1.0}),
        ),
        ("level_window_ms", json!({"type": "integer", "minimum": 1})),
        ("level_hop_ms", json!({"type": "integer", "minimum": 1})),
        ("fft_size", json!({"type": "integer", "minimum": 16})),
        ("frame_hop_ms", json!({"type": "integer", "minimum": 1})),
        ("peak_floor_percent", json!({"type": "integer", "minimum": 0, "maximum": 100})),
        ("peaks_per_frame", json!({"type": "integer", "minimum": 1})),
        ("peak_tolerance", json!({"type": "integer", "minimum": 0, "maximum": 255})),
        ("spectral_change_percent", json!({"type": "integer", "minimum": 0, "maximum": 100})),
        ("onset_match_ms", json!({"type": "integer", "minimum": 0})),
        ("tempo_min_bpm", json!({"type": "number", "exclusiveMinimum": 0.0})),
        ("tempo_max_bpm", json!({"type": "number", "exclusiveMinimum": 0.0})),
        ("grid_size", json!({"type": "integer", "minimum": 2})),
        ("black_luma", json!({"type": "integer", "minimum": 0, "maximum": 255})),
        ("shot_change_level", json!({"type": "integer", "minimum": 0, "maximum": 255})),
        ("still_level", json!({"type": "integer", "minimum": 0, "maximum": 255})),
        ("title_card_frames", json!({"type": "integer", "minimum": 1})),
        ("title_card_extreme_percent", json!({"type": "integer", "minimum": 0, "maximum": 100})),
        ("overlay_change_level", json!({"type": "integer", "minimum": 0, "maximum": 255})),
        ("silence_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("spectral_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("onset_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("shot_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("title_card_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("letterbox_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
        ("overlay_weight", json!({"type": "number", "minimum": 0.0, "maximum": 1.0})),
    ] {
        properties.insert(name.to_owned(), schema);
    }
    V::Object(properties)
}
impl Desktop {
    fn start(&self, mut job: Job, c: Config, approved: bool) -> R<V> {
        c.validate()?;
        let tx = self
            .tx
            .lock()
            .unwrap()
            .clone()
            .ok_or("Open Disc Library to process movies")?;
        let mut jobs = self.jobs.lock().unwrap();
        if jobs.iter().filter(|j| j.active()).count() >= 24 {
            return Err("Queue full".into());
        }
        if jobs
            .iter()
            .any(|j| j.active() && j.source == job.source && j.ready.as_os_str().is_empty())
        {
            return Err("Source already queued".into());
        }
          job.trigger=if approved {"harness_retry"} else {"harness"};
        job.manual = Arc::new(AtomicBool::new(false));
        job.stop = Arc::new(AtomicBool::new(false));
        job.paused = Arc::new(AtomicBool::new(false));
        job.phase = "Scanning".into();
        job.note = "Requested through MCP".into();
        let result = record(&job);
        jobs.retain(|j| j.id != job.id);
        jobs.insert(0, job.clone());
        tx.send(job.clone()).s()?;
        job.spawn(tx, c, approved);
        Ok(result)
    }

    fn build_tools(&self, include_discovered_devices: bool, method: Option<&str>) -> Vec<V> {
        let discovered = include_discovered_devices.then(device_ids);
        let fallback_cpu = || vec![json!("cpu")];
        let transition_fields = "scene transition?:cut|fade|cross_fade|fade_to_color|swipe|slide|luma_wipe|stinger duration_ms?:n direction?:right|left|down|up color? softness_px?:n luma_path? invert?:b stinger_path? matte?:embedded|side_by_side|top_bottom point_ms?:n media_fade_in_ms?:n media_fade_out_ms?:n audio?:none|fade_out_in|crossfade audio_shape?:linear|equal_power|smooth audio_fade_out_ms?:n audio_fade_in_ms?:n";
        let mut tools = vec![tool("movie_queue","Read totals and IDs of pending exchange jobs.",""),
 tool("moved_media_status","Read the moved-media recovery ledger: the search policy in force, the state counts, and every tracked item with its content identity, candidate matches, duplicate groups, and resolution.",""),
 tool("moved_media_scan","Scan every repair job and queued job, refresh the recovery ledger, and report which saved sources are present, missing, or relinked. A missing source is searched for in the configured recovery folders.",""),
 tool("moved_media_relink","Point one tracked item at a replacement file or repair donor folder, preserving its queue position, priority, and every setting. Force relinks even when the replacement does not match the recorded identity.","id path force?:b"),
 tool("moved_media_retry","Retry one tracked item: refresh its identity when the source is back and return it to the queue, or search again for a moved copy while it is still missing.","id"),
 tool("moved_media_skip","Park one tracked item out of the way without touching its media.","id"),
 tool("moved_media_remove","Remove one tracked item from its queue. The ledger keeps the record as an audit trail and no user media is deleted unless delete_file is set.","id delete_file?:b"),
 tool("list_drives","List optical drives and recognized movie labels.",""),
 tool("scan_disc","Read DVD program chains or Blu-ray playlists. Features are numbered from one.","drive_id"),
 tool("start_conversion","Give exactly one upload_id or drive_id. Optional 1-based feature for known disc layouts. Height 0, 1080 or 2160. Saves only inside the user's chosen movie folder.","upload_id? drive_id? title? feature?:n height?:n engine? bitrate?:normal|high|maximum cleanup?:off|balanced|grain device? hardware?:b"),
 tool("request_upscale","Render a finalized upload via the paired RealESRGAN worker or local adaptive scaling. Height 1080 or 2160.","upload_id height:n title? engine? device? bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("disc_programs","List programs for a DVD set, names, chapter counts and verified output IDs for validate_output and download_video.","job_id"),
 tool("review_job","Confirm or retry a job. For multi-title AI DVD review, pass programs as a JSON string with tv (boolean), show, season, first, and items in order. Each item specifies title (listed number), name for a film, optional ranges such as 1-3,4-6. Omitted titles are skipped.","job_id title? feature?:n upload_id? programs?"),
 tool("dvd_recovery_info","Read gap locations, approximate times and official clip search queries for an incomplete DVD. A web-enabled agent can use the queries to look for matching scenes.","job_id"),
 tool("disc_reliability","Read per-disc automation totals and recurring failure categories without paths, titles or tokens.",""),
 tool("get_configuration","Inspect applied settings without reading secrets or directory paths.",""),
 tool("set_configuration","Change encoding preferences and product mode while the queue is idle. Output, sharing, pairing and disc automation stay under user control.","height?:n engine? bitrate?:normal|high|maximum cleanup?:off|balanced|grain hardware?:b device? capture_mode?:standard|professional"),
 tool("studio_set_mode","Set the global product mode (capture.mode = standard or professional), updating studio.json, workspace container defaults, and live studio configuration.","mode:standard|professional"),
 tool("settings_describe","Describe all registered studio.json settings with their values, origins, defaults, types, ranges and categories.",""),
 tool("settings_get","Read one registered studio.json setting with its value, origin, default, category and active product mode.","key"),
 tool("settings_set","Validate and persist one registered studio.json setting (including capture.mode, daemon.*, memory_budget.*, output.container, video.*, audio.*, nle.*, vhs.*, disc.*).","key value"),
 tool("discover_services","Browse DNS-SD peers for 3 seconds. Results are untrusted until paired.",""),
 tool("plan_dvd_restoration","Ask the local configured AI for a numeric DVD filter plan. measurements is a JSON object string with ordered p10,p50,p90 triples for YLOW,YAVG,YHIGH,UAVG,VAVG,SATAVG,YDIF. No video upload.","height:n wide:b cleanup:off|balanced|grain measurements"),
 tool("probe_worker","Negotiate capabilities with the paired worker now.",""),
 tool("studio_status","Read the capture studio: the running capture, the scene set, the audio mixer, the encode profile, the replay ring and the event count. Use track_offset to page through mixer tracks.","track_offset?:n"),
 tool("guided_start","Save a DVD or tape, or arm a local screen recording. Use capture_stop to finish live inputs.","workflow:digitize|record source? directory?"),
 tool("capture_start","Start a studio capture. Optional name for the recording, scene to make live, live ad-skip debounce frame counts, and ad-skip classifier thresholds.","name? scene? ad_skip_enter_frames?:n ad_skip_resume_frames?:n ad_skip_thresholds?:o"),
 tool("stream_start","Start Studio streaming to the supplied or configured destination.","endpoint?"),
 tool("stream_stop","Stop Studio streaming.",""),
 tool("studio_hotkey","Dispatch a configured Studio key through the live shortcut engine.","stroke pressed?:b focused?:b"),
 tool("studio_camera","Configure the virtual camera enabled state, source feed (program, preview, scene), pinned scene, preview scene, or read device status.","enabled?:b source?:s scene?:s preview_scene?:s"),
 tool("capture_stop","Stop the running capture and report what it produced.",""),
 tool("radio_capture","Capture dozens or 100+ internet radio streams simultaneously with automatic ICY/acoustic song segmentation, wanted-song wishlist matching, playback tagging and library organization.","url? output_dir? max_bytes_per_station?:n max_tracks_per_station?:n max_parallel_stations?:n write_tags?:b write_track_sheet?:b wishlist_only?:b wishlist_path?"),
 tool("radio_catalog","Search, add, import (M3U, PLS, XSPF, directory XML, JSON, OPML, RSS, Atom, HLS), discover, resolve, favorite, subscribe, refresh, and schedule/record stations, feeds, and episodes in the unified radio and podcast catalog.","action?:search|add|import|discover|list|resolve|favorite|subscribe|refresh|schedule|record|jobs|run_due|cancel|retry source? query? kind?:station|feed|episode|favorite|subscription|recent genre? country? language? codec? min_bitrate_kbps?:n favorites_only?:b title? name? file? url? text? id? favorite?:b enabled?:b bitrate_kbps?:n homepage? start?:n duration?:n repeat_seconds?:n timeout_ms?:n folder? offset?:n limit?:n online?:b catalog_path?"),
 tool("radio_wishlist","List, add, or remove wanted-song radio wishlist rules with cross-station deduplication.","action?:list|add|remove id? artist? title? genre? query? match_mode?:contains|exact|prefix max_captures?:n wishlist_path?"),
 tool("podcast_subscriptions","Subscribe to RSS/Atom podcast feeds, refresh new episodes, download and tag episodes, and search across subscribed shows.","action?:list|subscribe|unsubscribe|refresh|download|search url? id? feed? output_dir? query? show? max_episodes?:n write_tags?:b auto_download?:b limit?:n store_path?"),
 tool("capture_pause","Pause the running studio recording without stopping capture, preview, streaming, virtual camera or replay.",""),
 tool("capture_resume","Resume a paused studio recording into the same file with contiguous timestamps.",""),
 tool("scene_switch","Take a scene by name or index using its transition or one-shot parameters.",transition_fields),
 tool("studio_transition","Run a scene transition on Program.",transition_fields),
 tool("studio_transition_override","Replace the destination override or clear it to inherit global settings.",&format!("{transition_fields} clear?:b")),
 tool("studio_transition_frame","Render a scene transition at elapsed_ms without changing Program. Returns RGBA pixels and 16-bit audio gains.",&format!("{transition_fields} from? elapsed_ms:n")),
 tool("scene_new","Create a scene and make it live. Width and height are positive even pixel counts; omit both to reuse the live canvas.","name width?:n height?:n"),
 tool("source_switch","Add a layer reading one source kind on top of a scene, making it the live picture or audio source. A game layer follows the window its identity names. Optional x/y/width/height position the layer with canvas guide snapping.","kind:screen|window|game_capture|camera|microphone|audio_output|app_audio|media|image|slideshow|text|browser|srt|rist|network_stream|whep_stream|sdi|color|web_page id? layer? scene? x?:n y?:n width?:n height?:n"),
 tool("layer_transform","Position and resize an existing scene layer, snapping to canvas edges and center guides when studio.snapping_enabled is active.","layer x:n y:n width?:n height?:n scene?"),
 tool("audio_mute","Mute or unmute one audio track. Tracks are numbered from 1.","track:n mute?:b"),
 tool("audio_solo","Solo or unsolo one audio track in the live mixer, gating non-soloed input tracks in recorded and streamed output.","track:n solo?:b"),
 tool("audio_gain","Set one audio track's gain in finite decibels.","track:n gain_db"),
 tool("audio_balance","Set one audio track's left/right balance (-1.0 to 1.0) and optional pan_law (balance, constant_power, or equal_power_balance) with smooth runtime transitions.","track:n balance pan_law?:balance|constant_power|equal_power_balance smoothing_ms?"),
 tool("audio_mono_downmix","Toggle or set stereo and multichannel-to-mono downmix on one live audio track with smooth transitions.","track:n mono_downmix?:b smoothing_ms?"),
 tool("audio_sync_offset","Set one audio track's positive or negative synchronization offset in milliseconds consistently across preview monitoring, recording, and streaming.","track:n sync_offset_ms smoothing_ms?"),
 tool("audio_source_mix","Atomically update gain, mute, solo, balance, pan_law, mono_downmix, and sync_offset_ms for one live audio track.","track:n gain_db? mute?:b solo?:b balance? pan_law?:balance|constant_power|equal_power_balance mono_downmix?:b sync_offset_ms? smoothing_ms?"),
 tool("recover_recording","Inspect or recover an interrupted crash-safe Hybrid MP4 recording in place.","path recover?:b"),
 tool("encode_profile","Select the encode profile: the codec and the encoder preference the next capture records with.","codec:h264|hevc|av1 preference?:auto|software|hardware"),
 tool("replay_save","Save retained media as a clip. source_wav reads and packs a wave file when supplied; an empty replay cannot be saved. Width and height describe the clip canvas. container selects mp4, mkv or mov; output_dir and name_pattern override the configured replay folder and file name pattern.","duration_seconds:n width?:n height?:n name? source_wav? resource_mode?:standard|performance|yolo container?:mp4|mkv|mov output_dir? name_pattern?"),
 tool("tray_replay","Control the headless tray replay controller, feed lifecycle, retention presets, menu dispatch, and clip save adapter.","action?:status|start_feed|stop_feed|toggle_feed|save|set_retention|set_save_directory|dispatch_menu retention_ms?:n menu_id?:n output_dir?"),
 tool("studio_export","Write the studio configuration - scenes, mixer, profile, ring and playbook list - to a file.",""),
 tool("playbook_run","Run a capture playbook by file name from the playbooks folder with optional variable overrides.","name vars? variables?"),
 tool("playbook_list","List capture playbooks from the playbooks folder with parsed titles and trigger counts.",""),
 tool("hotkey_profile_load","Load, validate, persist and activate a hotkey, macro and scene-rule profile.","path? profile? save_path? persist?:b"),
 tool("macro_run","Run a named macro through the live studio command router.","name profile? scene? track?:n mute?:b duration_seconds?:n endpoint?"),
 tool("scene_observe","Feed a scene observation or capture analysis sample into automatic scene rules.","now_ms?:n window_title? window_process? audio_level?:f audio_rms_dbfs_tenths?:n idle_ms?:n time_of_day_ms?:n mean_luma?:n motion_energy?:n visual?"),
 tool("organizer_scan","Scan a directory with configured media extensions and content signature probing, saving a media-catalog.","directory extensions? catalog_path? probe_content?:b"),
 tool("organizer_organize","Organize a media directory recursively using auto-tagging, canonical names, DVD-Video/BDMV protection, signature probing, undo journaling, catalog persistence and duplicate ranking.","directory extensions? catalog_path? probe_content?:b apply?:b undo?:b"),
 tool("organizer_undo","Reverse the most recently applied batch of media organizer renames for a directory.","directory catalog_path?"),
 tool("organizer_ingest","Evaluate watch-folder file stability recursively using IngestScheduler.","directory extensions? poll_seconds?:n stability_seconds?:n elapsed_seconds?:n probe_content?:b"),
 tool("studio_events","Read recent structured studio events. After filters by sequence number.","after?:n limit?:n"),
 tool("display_list","List every display the desktop reports: position in the virtual desktop, reported and physical size, scale, density and the primary flag. A layout path reads a described desktop instead of the live one.","layout?"),
 tool("window_list","List every window the desktop reports with bounds, title, owning display index and visibility.",""),
 tool("capture_select_source","Choose the capture source: auto, primary, all, a display index or a comma list, monitor:N, monitor:ID, monitors:N,M or window:ID. Optional region x,y,w,h, window_method, and capture_cursor persist with the choice.","source region? window_method? capture_cursor?:b layout?"),
 tool("capture_region_detect","Measure the content region the selection carries. The measured crop removes black borders and stands on its own; with ai standing the adviser tightens it and the proposal stays advisory.","source? ai?:b layout?"),
 tool("capture_region_set","Set the manual capture region as x,y,w,h in physical pixels. An empty region clears it and the selection frames itself.","region layout?"),
 tool("capture_settings","Read the capture settings the product runs with - source, region, region mode, DPI-aware framing, window capture method, and cursor capture on/off - and the layer each came from.",""),
 tool("capture_display","Capture the selected display, monitor set, or window to an output file using the saved or overridden source, region, region mode, DPI-aware framing, window_method, and capture_cursor. Output format strictly matches the file extension.","out source? region? ai?:b dpi_framing?:b window_method? capture_cursor?:b layout?"),
 tool("accelerator.probe","Inspect current accelerator selection and device availability.",""),
 tool("accelerator.select","Select an accelerator and processing budget.","accelerator tile?:n halo?:n budget_ms?:f"),
 tool("accelerator.bench","Process a PPM frame and save a new output frame.","input out scale?:n backend?:s accelerator?:s tile?:n halo?:n budget_ms?:f"),
 tool("accelerator.decode","Decode an encoded video media file (H.264, HEVC 8/10-bit, or AV1 8/10-bit MP4/MOV) through the hardware or CPU software video decoder and return decoded frame digests, optional PPM outputs, and measured decode telemetry.","input out? accelerator?:s backend?:s start_frame?:n max_frames?:n include_frame_stats?:b"),
 tool("denoise_grain.process","Process an RGBA frame with grain control.","width:n height:n rgba:hex mode:off|remove|preserve|synthesize")
 ];
        for entry in &mut tools {
            if entry["name"] == "settings_set" {
                entry["inputSchema"]["properties"]["value"] =
                    json!({"type": ["string", "integer", "number", "boolean"]});
            }
            if entry["name"] == "scene_observe" {
                let props = &mut entry["inputSchema"]["properties"];
                props["audio_rms_dbfs_tenths"] = json!({"type":"integer"});
                props["audio_level"] = json!({"type":"number"});
                props["audio_active"] = json!({"type":"boolean"});
                props["chroma_saturation"] = json!({"type":"integer","minimum":0});
                props["dark_pct"] = json!({"type":"integer","minimum":0});
                props["bright_pct"] = json!({"type":"integer","minimum":0});
            }
            if entry["name"] == "settings_set" {
                entry["inputSchema"]["properties"]["value"] =
                    json!({"type":["string","boolean","number","object"],"minLength":0});
            }
            if entry["name"] == "radio_catalog" {
                entry["inputSchema"]["properties"]["completion"] = crate::completion_actions::plan_schema();
                entry["inputSchema"]["properties"]["workers"] = json!({"type":"integer","minimum":0});
                entry["inputSchema"]["properties"]["id"] =
                    json!({"type":["integer","string"]});
                entry["inputSchema"]["properties"]["timeout_ms"] =
                    json!({"type":"integer","minimum":1});
            }
            if entry["name"] == "hotkey_profile_load" {
                entry["inputSchema"]["properties"]["profile"] = json!({"type":["object","string"]});
            }
            if entry["name"] == "playbook_run" {
                let props = &mut entry["inputSchema"]["properties"];
                props["vars"] = json!({"type":["object","array"]});
                props["variables"] = json!({"type":["object","array"]});
            }
            if entry["name"] == "accelerator.decode" {
                entry["inputSchema"]["properties"]["max_frames"]["minimum"] = json!(1);
            }
            if entry["name"] == "accelerator.select" {
                let mut routes = vec![
                    json!("auto"),
                    json!("cpu"),
                    json!("gpu"),
                    json!("npu"),
                    json!("dsp"),
                ];
                if let Some(ids) = &discovered {
                    for id in ids {
                        if !routes.contains(id) {
                            routes.push(id.clone());
                        }
                    }
                }
                entry["inputSchema"]["properties"]["accelerator"]["enum"] = V::Array(routes);
            }
            if matches!(
                entry["name"].as_str(),
                Some("capture_region_set" | "capture_select_source" | "capture_display")
            ) {
                entry["inputSchema"]["properties"]["region"] =
                    json!({"type":"string","minLength":0});
            }
            if matches!(
                entry["name"].as_str(),
                Some("capture_select_source" | "capture_display")
            ) {
                entry["inputSchema"]["properties"]["window_method"] = json!({
                    "type": "string",
                    "enum": disc_os_ffi::capture_devices::WindowCaptureMethod::ALL_NAMES
                });
            }
            if entry["name"] == "settings_set" {
                entry["inputSchema"]["properties"]["value"] =
                    json!({"type":["string","boolean","number","object"],"minLength":0});
            }
            if entry["name"] == "radio_catalog" {
                entry["inputSchema"]["properties"]["id"] =
                    json!({"type":["integer","string"]});
                entry["inputSchema"]["properties"]["timeout_ms"] =
                    json!({"type":"integer","minimum":1});
            }
            if let Some(device) = entry["inputSchema"]["properties"].get_mut("device") {
                if !home().join("worker.peer").is_file() {
                    device["enum"] = V::Array(
                        discovered
                            .clone()
                            .unwrap_or_else(fallback_cpu),
                    );
                }
                entry["inputSchema"]["properties"]["engine"]["enum"] = if entry["name"] == "request_upscale" {
                    json!(["adaptive", "realesrgan", "exchange"])
                } else {
                    json!(["standard", "adaptive", "queen", "realesrgan", "exchange"])
                };
            }
        }
        for &(name, description, defaults) in crate::settings_registry::OPERATIONS {
            if method.is_some_and(|k| k != name && k != "get_capabilities") { continue; }
            tools.push(crate::operation_contract::tool(name, description, defaults));
        }
        tools
    }
}

#[inline(never)]
fn operation_tool_autopilot(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::autopilot::input_properties();

}

#[inline(never)]
fn operation_tool_network_delivery(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string"},
                    "source": {"type": "string"},
                    "output": {"type": "string"},
                    "file_name": {"type": "string"},
                    "chunk_bytes": {"type": "integer"},
                    "max_attempts": {"type": "integer"},
                    "retry_backoff_ms": {"type": "integer"},
                    "reserve_bytes": {"type": "integer"}
                });

}

#[inline(never)]
fn operation_tool_memory_budget(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string"},
                    "mode": {"type": "string"},
                    "ceiling_bytes": {"type": ["integer", "null"]},
                    "reserve_bytes": {"type": "integer"},
                    "name": {"type": "string"},
                    "system_bytes": {"type": "integer"},
                    "accelerator_bytes": {"type": "integer"}
                });

}

#[inline(never)]
fn operation_tool_library_catalog(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["scan", "report", "save", "recover", "status", "collections", "create_collection", "rename_collection", "order_collections", "order_items", "delete_collection", "assign_items", "remove_items", "auto_group_franchises"]},
                    "root": {"type": "string"},
                    "source": {"type": "string"},
                    "destination": {"type": "string"},
                    "file_name": {"type": "string"},
                    "directory": {"type": "string"},
                    "digest": {"type": ["boolean", "null"]},
                    "name": {"type": "string"},
                    "collection": {"type": "string"},
                    "new_name": {"type": "string"},
                    "names": {"type": "array", "items": {"type": "string"}},
                    "items": {"type": "array", "items": {"type": "string"}}
                });

}

#[inline(never)]
fn operation_tool_library_search(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    let mut props = serde_json::Map::new();
    for (k, v) in [
        ("input", json!({"type": ["object", "string"]})),
        ("action", json!({"type": "string", "enum": ["search", "save", "list_saved", "delete_saved", "index", "reindex"]})),
        ("root", json!({"type": "string"})),
        ("directory", json!({"type": "string"})),
        ("digest", json!({"type": ["boolean", "null"]})),
        ("workers", json!({"type": "integer", "minimum": 0})),
        ("query", json!({"type": "string"})),
        ("text", json!({"type": "string"})),
        ("q", json!({"type": "string"})),
        ("filters", json!({"type": "object"})),
        ("format", json!({"type": "string"})),
        ("year_min", json!({"type": "integer"})),
        ("year_max", json!({"type": "integer"})),
        ("resolution", json!({"type": "string"})),
        ("codec", json!({"type": "string"})),
        ("audio_language", json!({"type": "string"})),
        ("subtitle_language", json!({"type": "string"})),
        ("genre", json!({"type": "string"})),
        ("collection", json!({"type": "string"})),
        ("person", json!({"type": "string"})),
        ("actor", json!({"type": "string"})),
        ("director", json!({"type": "string"})),
        ("artist", json!({"type": "string"})),
        ("album_artist", json!({"type": "string"})),
        ("album", json!({"type": "string"})),
        ("composer", json!({"type": "string"})),
        ("track_number", json!({"type": "integer", "minimum": 0})),
        ("disc_number", json!({"type": "integer", "minimum": 0})),
        ("min_bitrate_bps", json!({"type": "integer", "minimum": 0})),
        ("max_bitrate_bps", json!({"type": "integer", "minimum": 0})),
        ("has_chapters", json!({"type": "boolean"})),
        ("has_cover_art", json!({"type": "boolean"})),
        ("min_duration_seconds", json!({"type": "integer", "minimum": 0})),
        ("max_duration_seconds", json!({"type": "integer", "minimum": 0})),
        ("has_duplicate", json!({"type": "boolean"})),
        (
            "include_nfo",
            json!({
                "type": ["boolean", "null"],
                "description": crate::library_search::INCLUDE_NFO_DESCRIPTION
            }),
        ),
        ("refresh", json!({"type": ["string", "boolean"]})),
        ("fields", json!({"type": "string"})),
        ("sort", json!({"type": ["string", "array", "object"]})),
        ("limit", json!({"type": "integer", "minimum": 0})),
        ("offset", json!({"type": "integer", "minimum": 0})),
        ("saved", json!({"type": "string"})),
        ("name", json!({"type": "string"})),
    ] {
        props.insert(k.to_owned(), v);
    }
    entry["inputSchema"]["properties"] = V::Object(props);
}

#[inline(never)]
fn operation_tool_actor_director_tag_search(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    let mut props = serde_json::Map::new();
    for (k, v) in [
        ("input", json!({"type": ["object", "string"]})),
        ("action", json!({"type": "string", "enum": crate::actor_director_tag_search::ACTIONS})),
        ("root", json!({"type": "string"})),
        ("directory", json!({"type": "string"})),
        ("digest", json!({"type": ["boolean", "null"]})),
        ("workers", json!({"type": "integer", "minimum": 0})),
        (
            "source_workers",
            json!({
                "type": "integer",
                "minimum": 0,
                "description": "0 for automatic source worker count (falls back to library.credits.source_workers, then library.credits.workers, then the multicore default)"
            }),
        ),
        ("refresh", json!({"type": ["string", "boolean"]})),
        (
            "include_nfo",
            json!({
                "type": "boolean",
                "description": crate::library_search::INCLUDE_NFO_DESCRIPTION
            }),
        ),
        ("write_nfo", json!({"type": "boolean"})),
        ("actor", json!({"type": "string"})),
        ("director", json!({"type": "string"})),
        ("query", json!({"type": "string"})),
        ("text", json!({"type": "string"})),
        ("q", json!({"type": "string"})),
        ("title", json!({"type": "string"})),
        ("role", json!({"type": "string", "enum": crate::actor_director_tag_search::ROLES})),
        ("match_mode", json!({"type": "string", "enum": crate::actor_director_tag_search::MATCH_MODES})),
        ("year_min", json!({"type": "integer"})),
        ("year_max", json!({"type": "integer"})),
        ("sort", json!({"type": "string"})),
        ("limit", json!({"type": "integer", "minimum": 0})),
        ("offset", json!({"type": "integer", "minimum": 0})),
        ("online", json!({"type": "boolean"})),
        ("metadata_source", json!({"type": "string"})),
        ("metadata_sources", json!({"type": ["array", "string"]})),
        ("source_url", json!({"type": "string"})),
        ("source_format", json!({"type": "string", "enum": crate::actor_director_tag_search::SOURCE_FORMATS})),
        ("source_auth_header", json!({"type": "string"})),
        ("source_auth_token", json!({"type": "string", "writeOnly": true})),
        ("clear_auth_token", json!({"type": "boolean"})),
        ("timeout_ms", json!({"type": "integer", "minimum": 1})),
        ("stream", json!({"type": "boolean"})),
        ("item", json!({"type": "string"})),
        ("path", json!({"type": "string"})),
        ("actors", json!({"type": ["array", "string"]})),
        ("directors", json!({"type": ["array", "string"]})),
        ("actor_credits", json!({"type": "array"})),
        ("source_name", json!({"type": "string"})),
        ("conflict_policy", json!({"type": "string", "enum": crate::actor_director_tag_search::CONFLICT_POLICIES})),
        ("confirm_overwrite", json!({"type": "boolean"})),
        ("source_action", json!({"type": "string", "enum": ["list", "add", "upsert", "remove", "delete"]})),
        ("name", json!({"type": "string"})),
        ("url_template", json!({"type": "string"})),
        ("format", json!({"type": "string", "enum": crate::actor_director_tag_search::SOURCE_FORMATS})),
        ("auth_header", json!({"type": "string"})),
        ("auth_token", json!({"type": "string", "writeOnly": true})),
        ("enabled", json!({"type": "boolean"})),
    ] {
        props.insert(k.to_owned(), v);
    }
    entry["inputSchema"]["properties"] = V::Object(props);
}

#[inline(never)]
fn operation_tool_media_metadata(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "path": {"type": "string"},
                    "root": {"type": "string"},
                    "fields": {"type": "string"},
                    "workers": {"type": "integer", "minimum": 0}
                });

}

#[inline(never)]
fn operation_tool_workload_scheduler(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "channels": {"type": "integer"},
                    "preferred": {"type": "string"}
                });

}

#[inline(never)]
fn operation_tool_accel_kernels(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "kernel": {"type": "string"},
                    "tile_width": {"type": "integer"},
                    "receipt_offset": {"type": "integer"},
                    "job_id": {"type": "integer"},
                    "tile_height": {"type": "integer"}
                });

}

#[inline(never)]
fn operation_tool_legacy_intake(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["probe", "inspect", "demux", "convert", "remux"]},
                    "source": {"type": "string"},
                    "sources": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                    "source_path": {"type": "string"},
                    "path": {"type": "string"},
                    "file": {"type": "string"},
                    "output": {"type": "string"},
                    "output_path": {"type": "string"},
                    "destination": {"type": "string"},
                    "out": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "directory": {"type": "string"},
                    "dir": {"type": "string"},
                    "out_dir": {"type": "string"},
                    "container": {"type": "string", "enum": ["mp4", "hybrid_mp4", "mkv", "mov", "webm", "wav", "flac"]},
                    "output_container": {"type": "string", "enum": ["mp4", "hybrid_mp4", "mkv", "mov", "webm", "wav", "flac"]},
                    "format": {"type": "string", "enum": ["mp4", "hybrid_mp4", "mkv", "mov", "webm", "wav", "flac"]},
                    "codec_container": {"type": "string", "enum": ["mp4", "hybrid_mp4", "mkv", "mov", "webm", "wav", "flac"]},
                    "tv_system": {"type": "string", "enum": ["auto", "ntsc", "pal"]},
                    "default_output_container": {"type": "string", "enum": ["mp4", "hybrid_mp4", "mkv", "mov", "webm", "wav", "flac"]},
                    "default_tv_system": {"type": "string", "enum": ["auto", "ntsc", "pal"]},
                    "preserve_timecode": {"type": "boolean"},
                    "strict_header_validation": {"type": "boolean"},
                    "demux_extract_audio": {"type": "boolean"},
                    "video_codec": {"type": "string", "enum": ["copy", "h264", "h264_intra", "vp8", "prores_proxy", "prores_lt", "prores_422", "prores_hq", "dnxhr_lb", "dnxhr_sq", "dnxhr_hq"]},
                    "audio_codec": {"type": "string", "enum": ["copy", "pcm", "aac", "vorbis"]},
                    "rate_control": {"type": "string", "enum": ["cbr", "vbr", "vbr_1pass", "vbr_2pass", "crf", "cqp", "lossless"]},
                    "bitrate_kbps": {"type": "integer", "minimum": 1},
                    "max_bitrate_kbps": {"type": "integer", "minimum": 1},
                    "vbr_passes": {"type": "integer", "enum": [1, 2]},
                    "qp": {"type": "integer", "minimum": 0, "maximum": 51},
                    "crf": {"type": "integer", "minimum": 0, "maximum": 51},
                    "cfr": {"type": "boolean"},
                    "target_fps": {"type": "string"},
                    "fps": {"type": "string"},
                    "fallback_fps": {"type": "string"},
                    "workers": {"type": "integer", "minimum": 0},
                    "audio_resync_ms": {"type": "integer"}
                });

}

#[inline(never)]
fn operation_tool_radio_podcast(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": [
                        "status",
                        "catalog_search",
                        "catalog_genres",
                        "catalog_add",
                        "catalog_remove",
                        "catalog_import",
                        "catalog_probe",
                        "capture_station",
                        "capture_parallel",
                        "wishlist_add",
                        "wishlist_list",
                        "wishlist_remove",
                        "podcast_probe",
                        "podcast_download",
                        "schedule_add",
                        "schedule_list",
                        "schedule_remove",
                        "schedule_run",
                        "scheduler_start",
                        "scheduler_stop",
                        "scheduler_status"
                    ]},
                    "url": {"type": "string"},
                    "path": {"type": "string"},
                    "playlist_text": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "station": {"type": "string"},
                    "station_id": {"type": "string"},
                    "name": {"type": "string"},
                    "query": {"type": "string"},
                    "genre": {"type": "string"},
                    "country": {"type": "string"},
                    "language": {"type": "string"},
                    "codec": {"type": "string"},
                    "bitrate_kbps": {"type": "integer", "minimum": 1},
                    "min_bitrate_kbps": {"type": "integer", "minimum": 1},
                    "tags": {"type": ["array", "string"]},
                    "homepage": {"type": "string"},
                    "favorite": {"type": "boolean"},
                    "favorites_only": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                    "offset": {"type": "integer", "minimum": 0}
                });
                let extra_props = json!({
                    "stations": {"type": "array", "items": {"type": "object"}},
                    "split_on_metadata": {"type": "boolean"},
                    "write_tags": {"type": "boolean"},
                    "wishlist_only": {"type": "boolean"},
                    "max_bytes": {"type": "integer", "minimum": 1},
                    "max_tracks": {"type": "integer", "minimum": 1},
                    "max_episodes": {"type": "integer", "minimum": 1},
                    "timeout_ms": {"type": "integer", "minimum": 100},
                    "poll_interval_ms": {"type": "integer", "minimum": 100, "maximum": 60000},
                    "artist": {"type": "string"},
                    "title": {"type": "string"},
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "kind": {"type": "string", "enum": ["radio", "podcast"]},
                    "start_epoch_secs": {"type": "integer", "minimum": 0},
                    "interval_minutes": {"type": "integer", "minimum": 0},
                    "enabled": {"type": "boolean"},
                    "now_epoch_secs": {"type": "integer", "minimum": 0}
                });
                if let (Some(dst), Some(src)) = (props.as_object_mut(), extra_props.as_object()) {
                    for (k, v) in src {
                        dst.insert(k.clone(), v.clone());
                    }
                }
                let extra = crate::radio_subscriptions::mcp_input_properties();
                for (key, schema) in extra.as_object().unwrap() {
                    if key == "action" {
                        let actions = props[key]["enum"].as_array_mut().unwrap();
                        for action in schema["enum"].as_array().unwrap() {
                            if !actions.contains(action) {
                                actions.push(action.clone());
                            }
                        }
                    } else if props.get(key).is_none() {
                        props[key] = schema.clone();
                    }
                }
                entry["inputSchema"]["properties"] = props;

}

#[inline(never)]
fn operation_tool_crash_safe_recover(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "path": {"type": "string", "minLength": 1}
                });

}

#[inline(never)]
fn operation_tool_recording_recovery_prompt(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": crate::recording_recovery_prompt::ACTIONS},
                    "path": {"type": "string", "minLength": 1}
                });

}

#[inline(never)]
fn operation_tool_radio_recorder(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                if let Some(m) = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": [
                        "status", "stations_list", "station_add", "station_remove",
                        "record_station", "record", "record_multi",
                        "wishlist_list", "wishlist_add", "wishlist_remove",
                        "schedule_list", "schedule_add", "schedule_remove",
                        "schedule_due", "schedule_run_due",
                        "scheduler_status", "scheduler_start", "scheduler_stop",
                        "history"
                    ]},
                    "id": {"type": ["string", "integer"]},
                    "station_id": {"type": "string"},
                    "station_ids": {"type": "array", "items": {"type": "string"}},
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                    "genre": {"type": "string"},
                    "country": {"type": "string"},
                    "language": {"type": "string"},
                    "bitrate_kbps": {"type": "integer", "minimum": 0},
                    "codec": {"type": "string"},
                    "notes": {"type": "string"},
                    "query": {"type": "string"},
                    "artist": {"type": "string"},
                    "title": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "output_format": {"type": "string", "enum": crate::radio_podcast::AUDIO_OUTPUT_FORMATS},
                    "duration_seconds": {"type": "integer", "minimum": 1, "maximum": 86400},
                    "duration_secs": {"type": "integer", "minimum": 1}
                }).as_object() {
                    props.extend(m.clone());
                }
                if let Some(m) = json!({
                    "max_bytes": {"type": "integer", "minimum": 1024},
                    "max_tracks": {"type": "integer", "minimum": 1},
                    "split_on_metadata": {"type": "boolean"},
                    "split_on_silence": {"type": "boolean"},
                    "split_songs": {"type": "boolean"},
                    "wishlist_only": {"type": "boolean"},
                    "write_tags": {"type": "boolean"},
                    "max_parallel_stations": {"type": "integer", "minimum": 1},
                    "max_concurrent": {"type": "integer", "minimum": 1},
                    "poll_interval_ms": {"type": "integer", "minimum": 1},
                    "store_path": {"type": "string"},
                    "stream_url": {"type": "string"},
                    "station_name": {"type": "string"},
                    "start_utc": {"type": "string"},
                    "now_utc": {"type": "string"},
                    "start_epoch_secs": {"type": "integer", "minimum": 0},
                    "now_epoch_secs": {"type": "integer", "minimum": 0},
                    "recurrence": {"type": "string", "enum": crate::radio_podcast::SCHEDULE_RECURRENCES},
                    "repeat": {"type": "string", "enum": ["once", "daily", "weekly"]},
                    "days_of_week": {"type": "array", "items": {"type": "string"}},
                    "stations": {"type": "array", "items": {"type": "object"}},
                    "enabled": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": u64::MIN,
                        "description": "History entries to return. Omit or use 0 for all entries."},
                    "resource_mode": {"type": "string", "enum": ["standard", "performance", "yolo"]}
                }).as_object() {
                    props.extend(m.clone());
                }
                entry["inputSchema"]["properties"] = serde_json::Value::Object(props);

}

#[inline(never)]
fn operation_tool_radio_song_history(entry: &mut V) {
    // History IDs, epoch seconds, durations and counts are unsigned (u64::MIN = 0).
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"] = json!({
        "input": {"type": ["object", "string"]},
        "action": {"type": "string", "enum": crate::radio_song_history::RADIO_SONG_HISTORY_ACTIONS,
            "description": "status, record, list, search, filter, export, save_audio, prune, remove or clear"},
        "entry_id": {"type": "integer", "minimum": u64::MIN,
            "description": "History entry number to save, remove or replace audio for"},
        "station_id": {"type": "string",
            "description": "Station id to record the song for or to filter by"},
        "station_name": {"type": "string",
            "description": "Station name to record the song for or to filter by"},
        "url": {"type": "string",
            "description": "Stream URL to record with the song. Use query to search or filter by URL."},
        "title": {"type": "string", "description": "Song title"},
        "artist": {"type": "string", "description": "Performing artist"},
        "album": {"type": "string", "description": "Album name"},
        "genre": {"type": "string", "description": "Station or song genre to record or filter by"},
        "source": {"type": "string",
            "description": "Where the entry came from, for example a recording or a live capture"},
        "wishlist_matched": {"type": "boolean",
            "description": "Set or restrict by the wishlist match of the song"},
        "query": {"type": "string",
            "description": "Text matched against title, artist, album, station name, genre and stream URL"},
        "started_epoch_secs": {"type": "integer", "minimum": u64::MIN,
            "description": "Playback start time in Unix seconds"},
        "ended_epoch_secs": {"type": "integer", "minimum": u64::MIN,
            "description": "Playback end time in Unix seconds"},
        "duration_seconds": {"type": "integer", "minimum": u64::MIN,
            "description": "Playback length in seconds"},
        "from_epoch_secs": {"type": "integer", "minimum": u64::MIN,
            "description": "Lower time bound of a filter in Unix seconds"},
        "to_epoch_secs": {"type": "integer", "minimum": u64::MIN,
            "description": "Upper time bound of a filter in Unix seconds"},
        "now_epoch_secs": {"type": "integer", "minimum": u64::MIN,
            "description": "Reference time in Unix seconds for pruning"},
        "audio_path": {"type": "string",
            "description": "Recording or buffer file to attach to the entry"},
        "output": {"type": "string", "description": "Export file path"},
        "offset": {"type": "integer", "minimum": u64::MIN,
            "description": "Number of entries to skip"},
        "limit": {"type": "integer", "minimum": u64::MIN,
            "description": "Largest number of entries to return; 0 or omitted returns all matching entries"},
        "has_audio": {"type": "boolean",
            "description": "Restrict to entries that carry audio"},
        "audio_saved": {"type": "boolean",
            "description": "Restrict to entries whose audio is saved"},
        "keep_audio": {"type": "boolean",
            "description": "Copy the supplied audio into history. Automatic entries otherwise link to the recording."},
        "retention_seconds": {"type": "integer", "minimum": u64::MIN,
            "description": "Keep entries for this many seconds; 0 keeps every entry"},
        "overwrite": {"type": "boolean", "description": "Replace an existing export file"},
        "remove_audio": {"type": "boolean",
            "description": "Delete the saved audio along with the entry"},
        "move": {"type": "boolean",
            "description": "Move the audio file into the history folder"},
        "replace": {"type": "boolean",
            "description": "Replace an owned copy or recording link. Linked recordings are left intact."},
        "workers": {"type": "integer", "minimum": u64::MIN,
            "description": "Parallel workers for the history scans, audio copies and pruning; 0 uses the saved count or automatic multicore count"}
    });
}

#[inline(never)]
fn operation_tool_podcast_manager(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": crate::radio_podcast::PODCAST_ACTIONS},
                    "id": {"type": "string"},
                    "subscription_id": {"type": "string"},
                    "feed_url": {"type": "string"},
                    "url": {"type": "string"},
                    "guid": {"type": "string"},
                    "episode_index": {"type": "integer", "minimum": 0},
                    "output_dir": {"type": "string"},
                    "output_format": {"type": "string", "enum": crate::radio_podcast::AUDIO_OUTPUT_FORMATS},
                    "write_tags": {"type": "boolean"},
                    "poll_interval_minutes": {"type": "integer", "minimum": 5, "maximum": 43200},
                    "auto_download": {"type": "boolean"},
                    "auto_download_limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    "max_episodes_retained": {"type": "integer", "minimum": 1, "maximum": 1000},
                    "schedule_enabled": {"type": "boolean"},
                    "now_utc": {"type": "string"},
                    "downloaded_only": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
                    "resource_mode": {"type": "string", "enum": ["standard", "performance", "yolo"]}
                });

}

#[inline(never)]
fn operation_tool_per_app_audio(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["list_sessions", "start", "stop", "status"]},
                    "pid": {"type": "integer", "minimum": 1, "maximum": 4294967295u64},
                    "window": {"type": "string", "minLength": 1},
                    "executable": {"type": "string", "minLength": 1},
                    "label": {"type": "string", "minLength": 1},
                    "match_priority": {"type": "string", "enum": ["class", "executable", "title"]},
                    "mode": {"type": "string", "enum": ["single_pid", "include_tree", "exclude_from_system_mix", "exclude_tree"]},
                    "audio_source": {"type": "string", "enum": ["system_loopback", "per_application"]},
                    "format": {"type": "string", "enum": ["wav", "flac", "aac"]},
                    "output": {"type": "string", "minLength": 1},
                    "overwrite": {"type": "boolean"},
                    "sample_rate": {"type": "integer", "minimum": 1, "maximum": 4294967295u64},
                    "channels": {"type": "integer", "minimum": 1, "maximum": 64},
                    "channel_layout": {"type": "string", "enum": ["source", "mono", "stereo", "surround_2_1", "surround_3_0", "surround_4_0", "surround_5_0", "surround_5_1", "surround_7_1"]},
                    "channel_map": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1, "maxItems": 64},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 4608},
                    "bit_depth": {"type": "integer", "enum": [16, 24, 32]},
                    "mute_speakers": {"type": "boolean"},
                    "duration_ms": {"type": "integer", "minimum": 1}
                });

}

#[inline(never)]
fn operation_tool_game_capture(entry: &mut V) {

                let max_edge = disc_library::projector_limits::MAX_PICTURE_EDGE;
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["list_targets", "status", "capture"]},
                    "target": {"type": "string", "minLength": 1},
                    "method": {"type": "string", "enum": ["auto", "graphics", "hook", "window"]},
                    "cursor": {"type": "boolean"},
                    "fallback": {"type": "boolean"},
                    "follow": {"type": "boolean"},
                    "poll_ms": {"type": "integer", "minimum": 1},
                    "output": {"type": "string", "minLength": 1},
                    "width": {"type": "integer", "minimum": 1, "maximum": max_edge},
                    "height": {"type": "integer", "minimum": 1, "maximum": max_edge}
                });

}

#[inline(never)]
fn operation_tool_output_projector(entry: &mut V) {

                // The bounds a projector request carries are the bounds the
                // host and the renderer impose: a window edge is the edge
                // the renderer draws, and a monitor index names one of the
                // displays this host reports.
                let edge = disc_library::projector_limits::MAX_PICTURE_EDGE;
                let monitor = disc_library::projector_limits::live_display_count()
                    .saturating_sub(1) as i64;
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["targets", "open", "render_frame", "configure", "close", "close_all", "status"]},
                    "mode": {"type": "string", "enum": ["fullscreen", "windowed"]},
                    "source": {"type": "string"},
                    "monitor": {"type": ["string", "integer"]},
                    "style": {"type": "string", "enum": ["borderless", "exclusive"]},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "width": {"type": "integer", "minimum": 1, "maximum": edge},
                    "height": {"type": "integer", "minimum": 1, "maximum": edge},
                    "always_on_top": {"type": "boolean"},
                    "hide_cursor": {"type": "boolean"},
                    "save_on_exit": {"type": "boolean"},
                    "resizable": {"type": "boolean"},
                    "aspect_locked": {"type": "boolean"},
                    "projector": {"type": "string"},
                    "source_path": {"type": "string"},
                    "output": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "safe_guides": {"type": "boolean"},
                    "badge": {"type": "string", "minLength": 0, "maxLength": disc_library::projector_limits::MAX_BADGE_LEN},
                    "default_mode": {"type": "string", "enum": ["fullscreen", "windowed"]},
                    "default_monitor": {"type": "integer", "minimum": 0, "maximum": monitor},
                    "default_window_width": {"type": "integer", "minimum": 1, "maximum": edge},
                    "default_window_height": {"type": "integer", "minimum": 1, "maximum": edge},
                    "save_projectors_on_exit": {"type": "boolean"},
                    "preserve_aspect_ratio": {"type": "boolean"}
                });

}

#[inline(never)]
fn operation_tool_restore_presets(entry: &mut V) {

                let containers = crate::restore_presets::containers();
                let recipe_schema = json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "block": {"type": "integer", "minimum": 0, "maximum": 3},
                        "denoise_luma": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                        "denoise_chroma": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                        "denoise_temporal": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                        "deband": {"type": "number", "minimum": 0.0, "maximum": 0.02},
                        "sharpen": {"type": "number", "minimum": 0.0, "maximum": 0.5},
                        "grain_preserved": {"type": "boolean"},
                        "resampler": {
                            "type": "string",
                            "enum": ["cubic", "bicubic", "lanczos3"]
                        },
                        "field_policy": {
                            "type": "string",
                            "enum": ["progressive", "adaptive", "weave", "bob"]
                        }
                    }
                });
                let tags_schema = json!({
                    "type": "array",
                    "maxItems": crate::restore_presets::MAX_TAGS,
                    "items": {"type": "string", "minLength": 1, "maxLength": 32}
                });
                let bound_pair = json!({
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2
                });
                let bounds_schema = json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "block": bound_pair,
                        "denoise_luma": bound_pair,
                        "denoise_chroma": bound_pair,
                        "denoise_temporal": bound_pair,
                        "deband": bound_pair,
                        "sharpen": bound_pair
                    }
                });
                let preset_item_schema = json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                        },
                        "label": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": crate::restore_presets::MAX_LABEL_LEN
                        },
                        "description": {
                            "type": "string",
                            "minLength": 0,
                            "maxLength": crate::restore_presets::MAX_DESCRIPTION_LEN
                        },
                        "class": {
                            "type": "string",
                            "enum": ["dvd", "hd", "uhd", "tape", "film", "animation"],
                            "minLength": 1,
                            "maxLength": 32
                        },
                        "source_height": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": crate::restore_presets::MAX_SOURCE_HEIGHT
                        },
                        "default_height": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": crate::restore_presets::MAX_TARGET_HEIGHT
                        },
                        "max_height": {
                            "type": "integer",
                            "minimum": crate::restore_presets::MIN_DIM,
                            "maximum": crate::restore_presets::MAX_TARGET_HEIGHT
                        },
                        "recipe": recipe_schema,
                        "tags": tags_schema,
                        "based_on": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                        },
                        "custom": {"type": "boolean"},
                        "bounds": bounds_schema
                    }
                });
                let preset_data_schema = json!({
                    "type": ["object", "array"],
                    "oneOf": [
                        preset_item_schema,
                        {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": crate::restore_presets::MAX_IMPORT_PRESETS,
                            "items": preset_item_schema
                        },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["presets"],
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": ["restore_presets_collection"]
                                },
                                "presets": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": crate::restore_presets::MAX_IMPORT_PRESETS,
                                    "items": preset_item_schema
                                }
                            }
                        }
                    ]
                });
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {
                        "type": ["object", "string"],
                        "maxLength": crate::restore_presets::MAX_INPUT_LEN
                    },
                    "action": {
                        "type": "string",
                        "enum": crate::restore_presets::ACTIONS,
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_ACTION_LEN
                    },
                    "id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                    },
                    "preset": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                    },
                    "new_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                    },
                    "based_on": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                    },
                    "label": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_LABEL_LEN
                    },
                    "description": {
                        "type": "string",
                        "minLength": 0,
                        "maxLength": crate::restore_presets::MAX_DESCRIPTION_LEN
                    },
                    "class": {
                        "type": "string",
                        "enum": ["dvd", "hd", "uhd", "tape", "film", "animation"],
                        "minLength": 1,
                        "maxLength": 32
                    },
                    "source_height": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": crate::restore_presets::MAX_SOURCE_HEIGHT
                    },
                    "default_height": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": crate::restore_presets::MAX_TARGET_HEIGHT
                    },
                    "max_height": {
                        "type": "integer",
                        "minimum": crate::restore_presets::MIN_DIM,
                        "maximum": crate::restore_presets::MAX_TARGET_HEIGHT
                    },
                    "recipe": recipe_schema,
                    "tags": tags_schema,
                    "overwrite": {"type": "boolean"},
                    "preset_data": preset_data_schema,
                    "source": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PATH_LEN
                    },
                    "output": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PATH_LEN
                    },
                    "target_height": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": crate::restore_presets::MAX_TARGET_HEIGHT
                    },
                    "container": {
                        "type": "string",
                        "enum": containers,
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_CONTAINER_LEN
                    },
                    "default_preset": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": crate::restore_presets::MAX_PRESET_ID_LEN
                    },
                    "ai_refine": {"type": "boolean"},
                    "width": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": crate::restore_presets::MAX_DIM
                    },
                    "height": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": crate::restore_presets::MAX_SOURCE_HEIGHT
                    },
                    "target": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": crate::restore_presets::MAX_TARGET_HEIGHT
                    },
                    "ask": {"type": "boolean"},
                    "field_order": {
                        "type": "string",
                        "enum": ["auto", "progressive", "tff", "bff"],
                        "minLength": 1,
                        "maxLength": 16
                    },
                    "frame_index": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 10000000
                    }
                });

}

#[inline(never)]
fn operation_tool_layout_scaling(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {
                        "type": "string",
                        "enum": [
                            "profile",
                            "restore_default_scale",
                            "fit_window_to_screen",
                            "focus_order"
                        ]
                    },
                    "scale_preference": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": "^([aA][uU][tT][oO]|[0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?)$"
                    },
                    "display_dpi": {"type": "number", "minimum": 48.0, "maximum": 384.0},
                    "window_width": {"type": "integer", "minimum": 640, "maximum": 16384},
                    "window_height": {"type": "integer", "minimum": 480, "maximum": 16384},
                    "screen_width": {"type": "integer", "minimum": 640, "maximum": 16384},
                    "screen_height": {"type": "integer", "minimum": 480, "maximum": 16384},
                    "margin": {"type": "integer", "minimum": 1, "maximum": 512},
                    "displays": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "width": {"type": "integer", "minimum": 640, "maximum": 16384},
                                "height": {"type": "integer", "minimum": 480, "maximum": 16384},
                                "dpi": {"type": "number", "minimum": 48.0, "maximum": 384.0}
                            },
                            "required": ["width", "height", "dpi"],
                            "additionalProperties": false
                        }
                    }
                });

}

#[inline(never)]
fn operation_tool_studio_compositor(entry: &mut V) {
    entry["inputSchema"] = crate::engine_cli::studio_compositor_input_schema();
}

#[inline(never)]
fn operation_tool_scene_collections(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {
                        "type": "string",
                        "enum": [
                            "list",
                            "create",
                            "show",
                            "export",
                            "import",
                            "duplicate",
                            "rename",
                            "delete",
                            "switch",
                            "detect_missing",
                            "relink",
                            "profiles_list",
                            "profiles_create",
                            "profiles_duplicate",
                            "profiles_rename",
                            "profiles_delete",
                            "profiles_export",
                            "profiles_import",
                            "profiles_apply",
                            "profiles_switch"
                        ]
                    },
                    "directory": {"type": "string", "minLength": 1},
                    "collection": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "new_name": {"type": "string", "minLength": 1},
                    "profile": {"type": "string", "minLength": 1},
                    "path": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": ["studio_json", "interchange_json"]},
                    "search_folder": {"type": "string", "minLength": 1},
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Allow replacing an existing file, collection, or profile on export, import, profiles_export, or profiles_import (default false)"
                    },
                    "dry_run": {"type": "boolean"},
                    "active_collection": {"type": "string", "minLength": 1},
                    "active_profile": {"type": "string", "minLength": 1},
                    "export_format": {"type": "string", "enum": ["studio_json", "interchange_json"]},
                    "relink_search_folder": {"type": "string", "minLength": 1},
                    "replacements": {"type": "object"}
                });

}

#[inline(never)]
fn operation_tool_scene_cut(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["analyze", "export", "cut"]},
                    "source": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "overwrite": {"type": "boolean"},
                    "cut_mode": {"type": "string", "enum": ["segments", "chaptered"]},
                    "bitrate_kbps": {
                        "type": "integer",
                        "minimum": crate::scene_cut::MIN_BITRATE_KBPS,
                        "maximum": crate::scene_cut::MAX_BITRATE_KBPS
                    },
                    "stream_copy": {"type": "boolean"},
                    "workers": {"type": "integer", "minimum": 0},
                    "max_frames": {"type": "integer", "minimum": 0},
                    "histogram_bins": {
                        "type": "integer",
                        "minimum": crate::scene_cut::MIN_HISTOGRAM_BINS,
                        "maximum": crate::scene_cut::MAX_HISTOGRAM_BINS
                    },
                    "block_size": {
                        "type": "integer",
                        "minimum": crate::scene_cut::MIN_BLOCK_EDGE
                    },
                    "block_delta": {"type": "integer", "minimum": 0, "maximum": 255},
                    "block_change_percent": {"type": "integer", "minimum": 0, "maximum": 100},
                    "adaptive_window": {
                        "type": "integer",
                        "minimum": crate::scene_cut::MIN_ADAPTIVE_WINDOW
                    },
                    "cut_margin_percent": {"type": "integer", "minimum": 0},
                    "cut_gap_frames": {"type": "integer", "minimum": 0},
                    "black_threshold": {"type": "integer", "minimum": 0, "maximum": 255},
                    "black_spread": {"type": "integer", "minimum": 0, "maximum": 255},
                    "black_min_frames": {"type": "integer", "minimum": 0},
                    "freeze_threshold": {"type": "integer", "minimum": 0, "maximum": 255},
                    "freeze_min_frames": {"type": "integer", "minimum": 0}
                });
                entry["inputSchema"]["allOf"] = crate::net::scene_cut_constraints();

}

#[inline(never)]
fn operation_tool_intro_credits_markers(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["analyze", "markers", "export"]},
                    "action_value": {"type": "string", "enum": ["list", "add", "edit", "remove"]},
                    "source": {"type": "string"},
                    "sources": {"type": ["array", "string"], "items": {"type": "string", "minLength": 1}},
                    "output": {"type": "string"},
                    "sidecar": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "save": {"type": "boolean"},
                    "marker": {"type": ["object", "null"]},
                    "index": {"type": ["integer", "null"], "minimum": 0},
                    "kind": {"type": "string", "enum": ["intro", "recap", "preview", "end_credits"]},
                    "start_ms": {"type": ["integer", "null"], "minimum": 0},
                    "end_ms": {"type": ["integer", "null"], "minimum": 0},
                    "note": {"type": "string"},
                    "formats": {"type": ["array", "string"], "items": {"type": "string", "enum": ["chapters", "sidecar"]}},
                    "duration_ms": {"type": ["integer", "null"], "minimum": 0},
                    "sample_fps": {"type": "number", "minimum": 0.25, "maximum": 10.0},
                    "black_threshold": {"type": "integer", "minimum": 0, "maximum": 255},
                    "black_spread": {"type": "integer", "minimum": 0, "maximum": 255},
                    "black_min_ms": {"type": "integer", "minimum": 0, "maximum": 600000},
                    "silence_threshold_db": {"type": "number", "minimum": -90.0, "maximum": 0.0},
                    "silence_min_ms": {"type": "integer", "minimum": 0, "maximum": 600000},
                    "audio_block_ms": {"type": "integer", "minimum": 50, "maximum": 2000},
                    "match_threshold": {"type": "number", "minimum": 0.5, "maximum": 0.99},
                    "match_min_ms": {"type": "integer", "minimum": 500, "maximum": 60000},
                    "match_step_ms": {"type": "integer", "minimum": 100, "maximum": 10000},
                    "repeat_search_seconds": {"type": "integer", "minimum": 10, "maximum": 1800},
                    "intro_min_ms": {"type": "integer", "minimum": 0, "maximum": 300000},
                    "credits_edge_density": {"type": "number", "minimum": 0.0, "maximum": 255.0},
                    "credits_min_ms": {"type": "integer", "minimum": 500, "maximum": 120000},
                    "credits_tail_share": {"type": "number", "minimum": 0.05, "maximum": 0.9},
                    "min_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "max_frames": {"type": "integer", "minimum": 0},
                    "workers": {"type": "integer", "minimum": 0},
                    "auto_skip": {"type": "boolean"}
                });

}

#[inline(never)]
fn operation_tool_beat_analysis(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {"type": "string", "enum": ["analyze", "export", "split"]},
                    "input": {"type": ["string", "object"], "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "overwrite": {"type": "boolean"},
                    "sensitivity": {"type": "number", "exclusiveMinimum": 0.0},
                    "tempo_min_bpm": {
                        "type": "integer",
                        "minimum": crate::beat_analysis::MIN_TEMPO_BPM,
                        "maximum": crate::beat_analysis::MAX_TEMPO_BPM
                    },
                    "tempo_max_bpm": {
                        "type": "integer",
                        "minimum": crate::beat_analysis::MIN_TEMPO_BPM,
                        "maximum": crate::beat_analysis::MAX_TEMPO_BPM
                    },
                    "window_ms": {
                        "type": "number",
                        "minimum": crate::beat_analysis::MIN_WINDOW_MS,
                        "maximum": crate::beat_analysis::MAX_WINDOW_MS
                    },
                    "beats_per_bar": {
                        "type": "integer",
                        "minimum": crate::beat_analysis::MIN_BEATS_PER_BAR,
                        "maximum": crate::beat_analysis::MAX_BEATS_PER_BAR
                    },
                    "tempo_window_seconds": {
                        "type": "number",
                        "minimum": crate::beat_analysis::MIN_TEMPO_WINDOW_SECONDS,
                        "maximum": crate::beat_analysis::MAX_TEMPO_WINDOW_SECONDS
                    },
                    "tempo_change_tolerance_percent": {
                        "type": "integer",
                        "minimum": crate::beat_analysis::MIN_TOLERANCE_PERCENT,
                        "maximum": crate::beat_analysis::MAX_TOLERANCE_PERCENT
                    },
                    "split_mode": {
                        "type": "string",
                        "enum": crate::beat_analysis::SPLIT_MODES
                    },
                    "split_format": {
                        "type": "string",
                        "enum": crate::beat_analysis::SPLIT_FORMATS
                    },
                    "write_bpm_tag": {"type": "boolean"},
                    "workers": {"type": "integer", "minimum": 0}
                });
                entry["inputSchema"]["allOf"] = crate::net::beat_analysis_constraints();

}

#[inline(never)]
fn operation_tool_vhs_calibration(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"]["input"] = json!({"type":["object","string"]});

}

#[inline(never)]
fn operation_tool_auto_reframe(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["source", "output"]);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert("source".into(), json!({"type": "string", "minLength": 1}));
                props.insert("output".into(), json!({"type": "string", "minLength": 1}));
                props.insert("aspect".into(), json!({"type": "string", "enum": crate::auto_reframe::ASPECT_CHOICES}));
                props.insert("fill".into(), json!({"type": "string", "enum": crate::auto_reframe::FILL_CHOICES}));
                props.insert("container".into(), json!({"type": "string", "enum": crate::auto_reframe::CONTAINER_CHOICES}));
                props.insert("tracking_speed".into(), json!({"type": "number", "minimum": 0.0, "maximum": 1.0}));
                props.insert("smoothing".into(), json!({"type": "number", "minimum": 0.0, "maximum": 1.0}));
                props.insert("safe_margin".into(), json!({"type": "number", "minimum": 0.0, "maximum": 0.45}));
                props.insert("output_width".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("output_height".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("bitrate_kbps".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("blur_radius".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("tightest_share".into(), json!({"type": "number", "minimum": 0.05, "maximum": 1.0}));
                props.insert("subject_share".into(), json!({"type": "number", "minimum": 0.05, "maximum": 1.0}));
                props.insert("grid_columns".into(), json!({"type": "integer", "minimum": 2}));
                props.insert("grid_cell_min".into(), json!({"type": "integer", "minimum": 2}));
                props.insert("grid_cell_max".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("skin_cb_min".into(), json!({"type": "integer", "minimum": 0, "maximum": 255}));
                props.insert("skin_cb_max".into(), json!({"type": "integer", "minimum": 0, "maximum": 255}));
                props.insert("skin_cr_min".into(), json!({"type": "integer", "minimum": 0, "maximum": 255}));
                props.insert("skin_cr_max".into(), json!({"type": "integer", "minimum": 0, "maximum": 255}));
                props.insert("histogram_bins".into(), json!({"type": "integer", "minimum": 2, "maximum": 256}));
                props.insert("histogram_sample_limit".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("motion_weight".into(), json!({"type": "number", "minimum": 0.0}));
                props.insert("saliency_weight".into(), json!({"type": "number", "minimum": 0.0}));
                props.insert("person_weight".into(), json!({"type": "number", "minimum": 0.0}));
                props.insert("center_prior".into(), json!({"type": "number", "minimum": 0.0, "maximum": 1.0}));
                props.insert("cut_distance_percent".into(), json!({"type": "integer", "minimum": 0, "maximum": 100}));
                props.insert("cut_change_percent".into(), json!({"type": "integer", "minimum": 0, "maximum": 100}));
                props.insert("cut_block_level".into(), json!({"type": "integer", "minimum": 0, "maximum": 255}));
                props.insert(
                    "keyframes".into(),
                    json!({
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["time_ms", "center_x", "center_y", "width", "height"],
                            "properties": {
                                "time_ms": {"type": "integer", "minimum": 0},
                                "center_x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "center_y": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "width": {"type": "number", "minimum": 0.01, "maximum": 1.0},
                                "height": {"type": "number", "minimum": 0.01, "maximum": 1.0}
                            }
                        }
                    }),
                );
                entry["inputSchema"]["properties"] = serde_json::Value::Object(props);

}

#[inline(never)]
fn operation_tool_emboss_effect(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["source", "output"]);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert("source".into(), json!({"type": "string", "minLength": 1}));
                props.insert("output".into(), json!({"type": "string", "minLength": 1}));
                props.insert("angle".into(), json!({"type": "number", "minimum": 0.0}));
                for key in ["strength", "depth", "contrast", "blend"] {
                    props.insert(key.into(), json!({"type": "number", "minimum": 0.0}));
                }
                props.insert("grayscale".into(), json!({"type": "boolean"}));
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("bitrate_kbps".into(), json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}));
                props.insert("time_range_start".into(), json!({"type": "number", "minimum": 0.0}));
                props.insert("time_range_end".into(), json!({"type": "number", "minimum": 0.0}));
                props.insert(
                    "keyframes".into(),
                    json!({
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["time"],
                            "properties": {
                                "time": {"type": "number", "minimum": 0.0},
                                "angle": {"type": "number", "minimum": 0.0},
                                "strength": {"type": "number", "minimum": 0.0},
                                "depth": {"type": "number", "minimum": 0.0},
                                "contrast": {"type": "number", "minimum": 0.0},
                                "blend": {"type": "number", "minimum": 0.0},
                                "grayscale": {"type": "boolean"}
                            }
                        }
                    }),
                );
                entry["inputSchema"]["properties"] = serde_json::Value::Object(props);

}

#[inline(never)]
fn operation_tool_recording_pause(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["pause", "resume", "toggle", "status"]},
                    "connection": {
                        "type": "string",
                        "maxLength": crate::recording_pause::MAX_CONNECTION_PATH_BYTES
                    }
                });

}

#[inline(never)]
fn operation_tool_ab_compare(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "source": {"type": "string", "minLength": 1},
                    "second": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "reference": {"type":"string","enum":["first","second"]},
                    "alignment": {"type":"string","enum":["frame","time"]},
                    "mode": {"type": "string", "enum": ["side_by_side", "split_horizontal", "split_vertical", "difference", "heatmap"]},
                    "split_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "difference_gain": {"type": "number", "exclusiveMinimum": 0.0},
                    "metrics": {"type": "boolean"},
                    "video_codec": {"type": "string", "enum": ["auto", "h264", "h264_intra", "hevc", "prores", "prores_hq", "prores_lt", "prores_proxy"]},
                    "rate_control": {"type": "string", "enum": ["vbr", "cbr", "crf", "cqp", "lossless", "abr"]},
                    "multipass": {"type": "string", "enum": ["single", "quarter_res", "full_res"]},
                    "video_bitrate_kbps": {"type": "integer", "minimum": 1},
                    "max_bitrate_kbps": {"type": "integer", "minimum": 0},
                    "qp_crf": {"type": "integer", "minimum": 0, "maximum": 51},
                    "cfr": {"type": "boolean"},
                    "output_fps": {
                        "description": "Rational output video frame rate (e.g. \"30000/1001\", \"60\", \"29.97\", [30000, 1001], or \"auto\"/empty to keep video source cadence and 25 fps for stills)",
                        "oneOf": [
                            {
                                "type": "string",
                                "pattern": "^(\\s*|\\s*([aA][uU][tT][oO]|[sS][oO][uU][rR][cC][eE])\\s*|\\s*[1-9][0-9]*\\s*/\\s*[1-9][0-9]*\\s*|\\s*([1-9][0-9]*(\\.[0-9]+)?|0\\.[0-9]*[1-9][0-9]*)\\s*)$"
                            },
                            {
                                "type": "number",
                                "exclusiveMinimum": 0.0
                            },
                            {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {
                                    "type": "integer",
                                    "minimum": 1
                                }
                            }
                        ]
                    },
                    "keyframe_interval": {"type": "integer", "minimum": 0},
                    "preset": {"type": "string", "enum": ["ultrafast", "fast", "balanced", "quality", "max_quality", "low_latency"]},
                    "profile": {"type": "string", "enum": ["baseline", "main", "high"]}
                });
                entry["inputSchema"]["required"] = json!(["source", "second", "output"]);

}

#[inline(never)]
fn operation_tool_color_scopes(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let curve_points_schema = json!({
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["channel", "position", "value"],
                        "properties": {
                            "channel": {"type": "string", "enum": ["luma", "red", "green", "blue"]},
                            "position": {"type": "number", "minimum": 0, "maximum": 1},
                            "value": {"type": "number"}
                        }
                    }
                });
                let keys_schema = json!({
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "hue_low": {"type": "number"},
                            "hue_high": {"type": "number"},
                            "hue_softness": {"type": "number", "minimum": 0},
                            "saturation_low": {"type": "number", "minimum": 0, "maximum": 1},
                            "saturation_high": {"type": "number", "minimum": 0, "maximum": 1},
                            "saturation_softness": {"type": "number", "minimum": 0},
                            "luminance_low": {"type": "number", "minimum": 0, "maximum": 1},
                            "luminance_high": {"type": "number", "minimum": 0, "maximum": 1},
                            "luminance_softness": {"type": "number", "minimum": 0},
                            "hue_turn": {"type": "number"},
                            "saturation": {"type": "number", "minimum": 0},
                            "luminance": {"type": "number", "minimum": 0}
                        }
                    }
                });
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert("action".into(), json!({"type": "string", "enum": ["measure", "grade", "export_lut"]}));
                for path_key in ["source", "output", "report", "lut"] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert("frame".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("timestamp_ms".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("timestamp_seconds".into(), json!({"type": "number", "minimum": 0}));
                props.insert("scopes".into(), json!({"type": "string", "enum": ["all", "parade", "waveform", "vectorscope", "histogram"]}));
                props.insert(
                    "vectorscope_cells".into(),
                    json!({
                        "type": "integer",
                        "minimum": 1,
                        "maximum": crate::color_scopes::MAX_VECTORSCOPE_CELLS
                    }),
                );
                props.insert(
                    "histogram_bins".into(),
                    json!({
                        "type": "integer",
                        "minimum": 1,
                        "maximum": crate::color_scopes::MAX_HISTOGRAM_BINS
                    }),
                );
                props.insert(
                    "lut_edge".into(),
                    json!({
                        "type": "integer",
                        "minimum": 2
                    }),
                );
                props.insert("lut_intensity".into(), json!({"type": "number", "minimum": 0, "maximum": 1}));
                props.insert("workers".into(), json!({"type":"integer","minimum":0}));
                props.insert("alpha".into(), json!({"type":"string","enum":["black","preserve"]}));
                props.insert("output_depth".into(), json!({"type":"integer","enum":[8,16]}));
                for wheel_key in [
                    "shadow_red",
                    "shadow_green",
                    "shadow_blue",
                    "midtone_red",
                    "midtone_green",
                    "midtone_blue",
                    "highlight_red",
                    "highlight_green",
                    "highlight_blue",
                ] {
                    props.insert(wheel_key.into(), json!({"type": "number"}));
                }
                props.insert("pivot".into(), json!({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}));
                props.insert("curve_points".into(), curve_points_schema);
                props.insert("keys".into(), keys_schema);
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_motion_tracking_masks(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert(
                    "action".into(),
                    json!({"type": "string", "enum": ["status", "track", "save_masks", "load_masks", "apply"]}),
                );
                for path_key in [
                    "source",
                    "source_path",
                    "output",
                    "report",
                    "path",
                    "masks_file",
                    "track_file",
                ] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                for list_key in ["points", "regions", "masks"] {
                    props.insert(list_key.into(), json!({"type": ["array", "object"]}));
                }
                props.insert("track".into(), json!({"type": "object"}));
                props.insert("frame".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("step".into(), json!({"type": "integer", "minimum": 1}));
                props.insert(
                    "direction".into(),
                    json!({"type": "string", "enum": ["forward", "backward", "both"]}),
                );
                props.insert("pyramid_levels".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("window".into(), json!({"type": "integer", "minimum": 3}));
                props.insert("search_radius".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("max_iterations".into(), json!({"type": "integer", "minimum": 1}));
                props.insert(
                    "confidence_floor".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert("feather".into(), json!({"type": "number", "minimum": 0}));
                props.insert("expansion".into(), json!({"type": "number"}));
                props.insert(
                    "opacity".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert("blur_radius".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("sharpen_amount".into(), json!({"type": "number", "minimum": 0}));
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("bitrate_kbps".into(), json!({"type": "integer", "minimum": 1}));
                props.insert(
                    "output_depth".into(),
                    json!({"oneOf": [
                        {"type": "string", "enum": ["source", "8", "10", "12", "16"]},
                        {"type": "integer", "enum": [8, 10, 12, 16]}
                    ]}),
                );
                props.insert(
                    "alpha".into(),
                    json!({"type": "string", "enum": ["preserve", "discard", "black"]}),
                );
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_caption_burn_in(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert(
                    "action".into(),
                    json!({
                        "type": "string",
                        "enum": [
                            "report", "preview", "burn", "inject", "decode_cea",
                            "live_start", "live_ingest", "live_status", "live_stop"
                        ]
                    }),
                );
                for path_key in [
                    "source",
                    "video",
                    "output",
                    "embedded_output",
                    "burned_output",
                    "sidecar_dir",
                    "connection",
                ] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert(
                    "cea_channel".into(),
                    json!({"type": "string", "enum": ["cc1", "cc2", "cc3", "cc4", "708"]}),
                );
                props.insert(
                    "format".into(),
                    json!({"type": "string", "enum": ["srt", "vtt", "ass", "ttml", "mp4"]}),
                );
                props.insert(
                    "sidecars".into(),
                    json!({
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "array",
                                "items": {"type": "string", "enum": ["srt", "vtt", "ass", "ttml"]}
                            }
                        ]
                    }),
                );
                for text_key in ["packet_hex", "sei_hex", "text"] {
                    props.insert(text_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert(
                    "packets".into(),
                    json!({
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "timestamp_ms": {"type": "integer", "minimum": 0},
                                "duration_ms": {"type": "integer", "minimum": 1},
                                "cea_channel": {"type": "string", "enum": ["cc1", "cc2", "cc3", "cc4", "708"]},
                                "service": {"type": "integer", "minimum": 1, "maximum": 63},
                                "packet_hex": {"type": "string", "minLength": 1},
                                "sei_hex": {"type": "string", "minLength": 1},
                                "text": {"type": "string", "minLength": 1}
                            }
                        }
                    }),
                );
                props.insert("frame".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("timestamp_ms".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("duration_ms".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("service".into(), json!({"type": "integer", "minimum": 1, "maximum": 63}));
                props.insert(
                    "output_depth".into(),
                    json!({
                        "oneOf": [
                            {"type": "string", "enum": ["source", "8", "10", "12", "16"]},
                            {"type": "integer", "enum": [8, 10, 12, 16]}
                        ]
                    }),
                );
                props.insert(
                    "codec".into(),
                    json!({"type": "string", "enum": crate::caption_burn_in::VIDEO_CODECS}),
                );
                props.insert("bitrate_kbps".into(), json!({"type": "integer", "minimum": 0}));
                props.insert(
                    "rate_control".into(),
                    json!({"type": "string", "enum": crate::caption_burn_in::RATE_CONTROLS}),
                );
                props.insert("quality".into(), json!({"type": "integer", "minimum": 0, "maximum": 51}));
                props.insert("gop".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                for unsigned_key in [
                    "width",
                    "height",
                    "font_size",
                    "line_spacing",
                    "margin_x",
                    "margin_y",
                    "wrap_chars",
                    "edge_width",
                    "box_padding_x",
                    "box_padding_y",
                ] {
                    props.insert(unsigned_key.into(), json!({"type": "integer", "minimum": 0}));
                }
                for signed_key in ["offset_x", "offset_y"] {
                    props.insert(signed_key.into(), json!({"type": "integer"}));
                }
                for opacity_key in ["fill_opacity", "edge_opacity", "background_opacity"] {
                    props.insert(
                        opacity_key.into(),
                        json!({"type": "number", "minimum": 0, "maximum": 1}),
                    );
                }
                for color_key in ["fill_color", "edge_color", "background_color", "canvas_color"] {
                    props.insert(
                        color_key.into(),
                        json!({"type": "string", "pattern": "^#?[0-9A-Fa-f]{6}$"}),
                    );
                }
                props.insert(
                    "position".into(),
                    json!({"type": "string", "enum": ["top", "middle", "bottom"]}),
                );
                props.insert(
                    "anchor".into(),
                    json!({"type": "string", "enum": ["left", "center", "right"]}),
                );
                for bool_key in [
                    "background_box",
                    "strip_metadata",
                    "overwrite",
                    "yolo",
                    "embed_subtitle",
                    "burn_in",
                ] {
                    props.insert(bool_key.into(), json!({"type": "boolean"}));
                }
                entry["inputSchema"]["properties"] = V::Object(props);
}

#[inline(never)]
fn operation_tool_replay_gain_tagging(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"] = crate::replay_gain_tagging::properties();
}

#[inline(never)]
fn operation_tool_loudness_normalizer(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                for path_key in ["source", "output", "output_directory", "report"] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert(
                    "sources".into(),
                    json!({"type": "array", "items": {"type": "string", "minLength": 1}}),
                );
                props.insert("name_template".into(), json!({"type": "string", "minLength": 1}));
                props.insert(
                    "profile".into(),
                    json!({"type": "string", "enum": crate::loudness_normalizer::PROFILES}),
                );
                props.insert("track".into(), json!({"type": "integer", "minimum": 0}));
                for flag_key in ["downmix", "overwrite", "strip_metadata", "limit", "shape_range", "yolo"]
                {
                    props.insert(flag_key.into(), json!({"type": "boolean"}));
                }
                props.insert(
                    "format".into(),
                    json!({"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES}),
                );
                props.insert(
                    "bitrate_kbps".into(),
                    json!({"type": "integer", "minimum": 0, "maximum": u32::MAX}),
                );
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("target_lufs".into(), json!({"type": "number"}));
                props.insert("ceiling_db".into(), json!({"type": "number"}));
                props.insert("target_range_lu".into(), json!({"type": "number", "minimum": 0}));
                props.insert("tolerance_lu".into(), json!({"type": "number", "minimum": 0}));
                props.insert("max_passes".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("oversample".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("peak_kernel_half".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("peak_kernel_window".into(), json!({"type": "number", "minimum": 0}));
                props.insert("momentary_ms".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("short_term_ms".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("hop_ms".into(), json!({"type": "integer", "minimum": 1}));
                props.insert("absolute_gate_lu".into(), json!({"type": "number"}));
                props.insert("relative_gate_lu".into(), json!({"type": "number", "minimum": 0}));
                props.insert(
                    "range_relative_gate_lu".into(),
                    json!({"type": "number", "minimum": 0}),
                );
                for percentile_key in ["range_low_percentile", "range_high_percentile"] {
                    props.insert(
                        percentile_key.into(),
                        json!({"type": "number", "minimum": 0, "maximum": 100}),
                    );
                }
                for timing_key in ["attack_ms", "release_ms", "lookahead_ms"] {
                    props.insert(timing_key.into(), json!({"type": "number", "minimum": 0}));
                }
                props.insert("dynamics_ratio".into(), json!({"type": "number", "minimum": 1}));
                entry["inputSchema"]["properties"] = V::Object(props);
}

#[inline(never)]
fn operation_tool_audio_declipping(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type":"string","enum":["render","analyze"]},
                    "source": {"type":"string","minLength":1},
                    "output": {"type":"string","minLength":1},
                    "track": {"type":"integer","minimum":0},
                    "threshold": {"type":"number","exclusiveMinimum":0},
                    "negative_threshold": {"type":"number","exclusiveMinimum":0},
                    "sensitivity": {"type":"number","minimum":0,"maximum":1},
                    "min_run": {"type":"integer","minimum":1},
                    "max_lift_db": {"type":"number","exclusiveMinimum":0},
                    "headroom_db": {"type":"number","minimum":0},
                    "workers": {"type":"integer","minimum":0},
                    "resource_mode": {"type":"string","enum":["auto","standard","performance","yolo"]},
                    "overwrite": {"type":"boolean"}
                });
}

#[inline(never)]
fn operation_tool_audio_dereverberation(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::dereverberation::properties();
}

#[inline(never)]
fn operation_tool_audio_vibrato(entry: &mut V) {
    entry["inputSchema"] = crate::vibrato::schema();
}

#[inline(never)]
fn operation_tool_audio_stereo_widening(entry: &mut V) {
    entry["inputSchema"] = crate::stereo_media::schema();
}

#[inline(never)]
fn operation_tool_ircam_audio_import(entry: &mut V) {
    entry["inputSchema"] = crate::ircam_audio_import::schema();
}

#[inline(never)]
fn operation_tool_au_import(entry: &mut V) {
    entry["inputSchema"] = crate::au_import::schema();
}

#[inline(never)]
fn operation_tool_audio_phaser(entry: &mut V) {
                entry["inputSchema"] = json!({
                    "type":"object", "additionalProperties":false,
                    "required":["source", "output"],
                    "properties":{
                        "source":{"type":"string","minLength":1},
                        "output":{"type":"string","minLength":1},
                        "stages":{"type":"integer","minimum":1},
                        "rate_hz":{"type":"number","minimum":0,"description":"Sweep rate below track Nyquist, zero holds the initial phase"},
                        "depth":{"type":"number","minimum":0,"maximum":1},
                        "center_hz":{"type":"number","exclusiveMinimum":0,"description":"All-pass center below track Nyquist"},
                        "feedback":{"type":"number","exclusiveMinimum":-1,"exclusiveMaximum":1},
                        "stereo_phase_deg":{"type":"number","description":"Right speaker modulation offset in degrees"},
                        "mix":{"type":"number","minimum":0,"maximum":1,"description":"0 is dry, 1 is wet"},
                        "track":{"type":"integer","minimum":0,"description":"Zero-based physical audio track, omitted for all"},
                        "bitrate_kbps":{"type":"integer","minimum":0,"maximum":4294967295u64,"description":"Lossy audio export bitrate, zero for automatic or lossless output"},
                        "workers":{"type":"integer","minimum":0,"description":"0 for automatic multicore scheduling"},
                        "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
                        "overwrite":{"type":"boolean"}
                    }
                });
}


#[inline(never)]
fn operation_tool_audio_reverb(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert(
                    "action".into(),
                    json!({"type": "string", "enum": ["render", "monitor"]}),
                );
                for path_key in [
                    "source",
                    "output",
                    "output_directory",
                    "report",
                    "impulse_response",
                ] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert(
                    "sources".into(),
                    json!({"type": "array", "items": {"type": "string", "minLength": 1}}),
                );
                props.insert("name_template".into(), json!({"type": "string", "minLength": 1}));
                props.insert(
                    "engine".into(),
                    json!({"type": "string", "enum": ["algorithmic", "convolution"]}),
                );
                props.insert(
                    "room".into(),
                    json!({
                        "type": "string",
                        "enum": [
                            "studio",
                            "room",
                            "chamber",
                            "hall",
                            "cathedral",
                            "plate",
                            "spring"
                        ]
                    }),
                );
                props.insert("room_size".into(), json!({"type": "number", "minimum": 0, "maximum": 1}));
                props.insert("decay_s".into(), json!({"type": "number", "minimum": 0.1, "maximum": 20}));
                props.insert("damping".into(), json!({"type": "number", "minimum": 0, "maximum": 1}));
                props.insert("diffusion".into(), json!({"type": "number", "minimum": 0, "maximum": 1}));
                props.insert(
                    "predelay_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 500}),
                );
                props.insert("mix".into(), json!({"type": "number", "minimum": 0, "maximum": 1}));
                props.insert(
                    "reverb_gain_db".into(),
                    json!({"type": "number", "minimum": -60, "maximum": 24}),
                );
                props.insert(
                    "low_cut_hz".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 20000}),
                );
                props.insert(
                    "stereo_width".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert("early_reflections".into(), json!({"type": "boolean"}));
                props.insert(
                    "peak_ceiling_db".into(),
                    json!({"type": "number", "minimum": -60, "maximum": 0}),
                );
                props.insert("track".into(), json!({"type": "integer", "minimum": 0}));
                for flag_key in ["downmix", "overwrite", "strip_metadata", "hardware"] {
                    props.insert(flag_key.into(), json!({"type": "boolean"}));
                }
                props.insert(
                    "format".into(),
                    json!({"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES}),
                );
                props.insert(
                    "bitrate_kbps".into(),
                    json!({"type": "integer", "minimum": 0, "maximum": u32::MAX}),
                );
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                props.insert(
                    "resource_mode".into(),
                    json!({"type": "string", "enum": ["auto", "standard", "performance", "yolo"]}),
                );
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_surround_upmix(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                for path_key in ["source", "output", "output_directory", "report"] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert(
                    "sources".into(),
                    json!({"type": "array", "items": {"type": "string", "minLength": 1}}),
                );
                props.insert("name_template".into(), json!({"type": "string", "minLength": 1}));
                props.insert(
                    "layout".into(),
                    json!({"type": "string", "enum": [
                        "5.1",
                        "7.1",
                        "2.0",
                        "3.0",
                        "4.0",
                        "5.0",
                        "6.0",
                        "6.1",
                        "7.0",
                        "2.1",
                        "4.1",
                        "5.1.2",
                        "5.1.4",
                        "5.1.6",
                        "7.1.2",
                        "7.1.4",
                        "7.1.6"
                    ]}),
                );
                props.insert(
                    "mode".into(),
                    json!({"type": "string", "enum": ["dpl", "matrix", "passthrough"]}),
                );
                props.insert(
                    "lfe_source".into(),
                    json!({"type": "string", "enum": ["extract", "off", "synthesize"]}),
                );
                props.insert(
                    "center_extract".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "center_gain_db".into(),
                    json!({"type": "number", "minimum": -60, "maximum": 12}),
                );
                props.insert(
                    "correlation_window_ms".into(),
                    json!({"type": "number", "minimum": 1, "maximum": 1000}),
                );
                props.insert(
                    "correlation_smooth_ms".into(),
                    json!({"type": "number", "minimum": 0.1, "maximum": 1000}),
                );
                props.insert(
                    "surround_level".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 2}),
                );
                props.insert(
                    "surround_width".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "surround_delay_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 120}),
                );
                props.insert(
                    "surround_side_gain".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 4}),
                );
                props.insert(
                    "surround_crossfeed".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "ambience".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "modulation_depth_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 100}),
                );
                props.insert(
                    "modulation_hz".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 20}),
                );
                props.insert(
                    "surround_side_offset_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 100}),
                );
                props.insert(
                    "back_delay_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 250}),
                );
                props.insert(
                    "back_share".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 2}),
                );
                props.insert(
                    "height_delay_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 250}),
                );
                props.insert(
                    "height_corner_hz".into(),
                    json!({"type": "number", "minimum": 20, "maximum": 20000}),
                );
                props.insert(
                    "height_front_share".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 2}),
                );
                props.insert(
                    "height_middle_share".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 2}),
                );
                props.insert(
                    "height_rear_share".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 2}),
                );
                props.insert(
                    "crossover_hz".into(),
                    json!({"type": "number", "minimum": 20, "maximum": 1000}),
                );
                props.insert(
                    "lfe_gain_db".into(),
                    json!({"type": "number", "minimum": -60, "maximum": 12}),
                );
                props.insert(
                    "sub_amount".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "sub_fundamental_min_hz".into(),
                    json!({"type": "number", "minimum": 15, "maximum": 500}),
                );
                props.insert(
                    "sub_fundamental_max_hz".into(),
                    json!({"type": "number", "minimum": 20, "maximum": 1000}),
                );
                props.insert(
                    "sub_envelope_ms".into(),
                    json!({"type": "number", "minimum": 1, "maximum": 1000}),
                );
                props.insert(
                    "bass_rolloff_hz".into(),
                    json!({"type": "number", "minimum": 20, "maximum": 1000}),
                );
                for gain_key in [
                    "front_left_gain_db",
                    "front_right_gain_db",
                    "front_center_gain_db",
                    "surround_left_gain_db",
                    "surround_right_gain_db",
                    "back_gain_db",
                    "height_gain_db",
                ] {
                    props.insert(
                        gain_key.into(),
                        json!({"type": "number", "minimum": -60, "maximum": 12}),
                    );
                }
                props.insert(
                    "binaural_distance".into(),
                    json!({"type": "number", "minimum": 0.25, "maximum": 2}),
                );
                props.insert(
                    "binaural_notch_depth".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "peak_ceiling_db".into(),
                    json!({"type": "number", "minimum": -24, "maximum": 0}),
                );
                props.insert(
                    "limiter_lookahead_ms".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 100}),
                );
                props.insert(
                    "limiter_release_ms".into(),
                    json!({"type": "number", "minimum": 1, "maximum": 5000}),
                );
                for flag_key in ["bass_management", "binaural", "limiter", "overwrite", "strip_metadata"] {
                    props.insert(flag_key.into(), json!({"type": "boolean"}));
                }
                props.insert("track".into(), json!({"type": "integer", "minimum": 0}));
                props.insert(
                    "format".into(),
                    json!({"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES}),
                );
                props.insert(
                    "bitrate_kbps".into(),
                    json!({"type": "integer", "minimum": 0, "maximum": u32::MAX}),
                );
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                props.insert(
                    "resource_mode".into(),
                    json!({"type": "string", "enum": ["auto", "standard", "performance", "yolo"]}),
                );
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_flanger_effect(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    let mut props = serde_json::Map::new();
    props.insert("input".into(), json!({"type": ["object", "string"]}));
    props.insert(
        "action".into(),
        json!({"type": "string", "enum": ["render", "monitor"]}),
    );
    for path_key in ["source", "output", "output_directory", "report"] {
        props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
    }
    props.insert(
        "sources".into(),
        json!({"type": "array", "items": {"type": "string", "minLength": 1}}),
    );
    props.insert("name_template".into(), json!({"type": "string", "minLength": 1}));
    props.insert(
        "rate_hz".into(),
        json!({"type": "number", "minimum": 0, "description": "Sweep rate in hertz, zero is the floor and every nonnegative rate is read"}),
    );
    props.insert(
        "depth_ms".into(),
        json!({"type": "number", "minimum": 0, "description": "Sweep depth in milliseconds, zero is no depth"}),
    );
    props.insert(
        "base_delay_ms".into(),
        json!({"type": "number", "minimum": 0, "description": "Base delay in milliseconds, zero is no base delay"}),
    );
    props.insert(
        "feedback".into(),
        json!({"type": "number", "minimum": 0, "description": "Comb feedback, zero is no feedback and no value is capped"}),
    );
    props.insert(
        "mix".into(),
        json!({"type": "number", "minimum": 0, "maximum": 1, "description": "0 is dry, 1 is wet"}),
    );
    props.insert(
        "waveform".into(),
        json!({"type": "string", "enum": ["sine", "triangle"]}),
    );
    props.insert(
        "phase".into(),
        json!({"type": "number", "minimum": 0, "maximum": 1, "description": "Starting position in the oscillator's one turn"}),
    );
    props.insert("link_channels".into(), json!({"type": "boolean"}));
    props.insert(
        "stereo_spread".into(),
        json!({"type": "number", "minimum": 0, "maximum": 1, "description": "0 is one oscillator, 1 is half a turn (180 degrees) apart"}),
    );
    props.insert(
        "output_gain_db".into(),
        json!({"type": "number", "description": "Output trim in decibels, the whole finite range is read"}),
    );
    props.insert(
        "peak_ceiling_db".into(),
        json!({"type": "number", "maximum": 0, "description": "Peak ceiling in dBFS, 0 dBFS is full scale"}),
    );
    props.insert(
        "smoothing_ms".into(),
        json!({"type": "number", "minimum": 0, "description": "Smoothing time in milliseconds, zero moves the figures at once"}),
    );
    props.insert(
        "track".into(),
        json!({"type": "integer", "minimum": 0, "description": "Zero-based physical audio track, omitted for all"}),
    );
    for flag_key in ["downmix", "overwrite", "strip_metadata", "hardware"] {
        props.insert(flag_key.into(), json!({"type": "boolean"}));
    }
    props.insert(
        "format".into(),
        json!({"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES}),
    );
    props.insert(
        "bitrate_kbps".into(),
        json!({"type": "integer", "minimum": 0, "maximum": u32::MAX}),
    );
    props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
    props.insert(
        "resource_mode".into(),
        json!({"type": "string", "enum": ["auto", "standard", "performance", "yolo"]}),
    );
    entry["inputSchema"]["properties"] = V::Object(props);
}

#[inline(never)]
fn operation_tool_clip_color_match(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert(
                    "action".into(),
                    json!({"type": "string", "enum": crate::clip_color_match::ACTIONS}),
                );
                for path_key in ["reference", "output", "output_dir", "report"] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert(
                    "targets".into(),
                    json!({"type": "array", "items": {"oneOf": [
                        {"type": "string", "minLength": 1},
                        {"type": "object", "required": ["path"], "additionalProperties": false,
                         "properties": {"path": {"type": "string", "minLength": 1}}}
                    ]}}),
                );
                props.insert("frame".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("timestamp_ms".into(), json!({"type": "integer", "minimum": 0}));
                props.insert("timestamp_seconds".into(), json!({"type": "number", "minimum": 0}));
                props.insert(
                    "match_strength".into(),
                    json!({"type": "number", "minimum": 0, "maximum": 1}),
                );
                props.insert(
                    "attributes".into(),
                    json!({
                        "type": ["array", "string"],
                        "items": {"type": "string", "enum": crate::clip_color_match::ATTRIBUTES}
                    }),
                );
                props.insert(
                    "consistency".into(),
                    json!({"type": "string", "enum": crate::clip_color_match::CONSISTENCY_MODES}),
                );
                props.insert("consistency_window".into(), json!({"type": "integer", "minimum": 1}));
                for field in ["distribution_bins", "lut_edge"] {
                    props.insert(field.into(), json!({"type":"integer","minimum":2}));
                }
                for field in ["analysis_frames", "iterations"] {
                    props.insert(field.into(), json!({"type":"integer","minimum":1}));
                }
                for field in ["damping", "contrast_damping"] {
                    props.insert(field.into(), json!({"type":"number","exclusiveMinimum":0,"maximum":1}));
                }
                props.insert("workers".into(), json!({"type":"integer","minimum":0}));
                props.insert("alpha".into(), json!({"type":"string","enum":["black","preserve"]}));
                props.insert("output_depth".into(), json!({"type":"integer","enum":[8,16]}));
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_radio_hub(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": [
                            "status", "catalog_list", "catalog_search", "station_add",
                            "station_remove", "station_favorite", "record_stream",
                            "record_parallel", "wishlist_list", "wishlist_add",
                            "wishlist_remove", "schedule_list", "schedule_add",
                            "schedule_remove", "schedule_run"
                        ]
                    },
                    "data_dir": {"type": "string"},
                    "id": {"type": "string"},
                    "station_id": {"type": "string"},
                    "station_name": {"type": "string"},
                    "stations": {"type": "array", "items": {
                        "type": "object", "additionalProperties": false,
                        "properties": {
                            "station_id": {"type": "string"},
                            "station_name": {"type": "string"},
                            "stream_url": {"type": "string"},
                            "genre": {"type": "string", "minLength": 0}
                        }
                    }},
                    "name": {"type": "string"},
                    "stream_url": {"type": "string"},
                    "genre": {"type": "string", "minLength": 0},
                    "country": {"type": "string", "minLength": 0},
                    "language": {"type": "string", "minLength": 0},
                    "codec": {"type": "string"},
                    "query": {"type": "string", "minLength": 0},
                    "bitrate_kbps": {"type": "integer", "minimum": 0},
                    "min_bitrate_kbps": {"type": "integer", "minimum": 0},
                    "favorite": {"type": "boolean"},
                    "favorites_only": {"type": "boolean"},
                    "output_dir": {"type": "string"},
                    "output_format": {"type": "string", "enum": crate::media_hub::MEDIA_HUB_OUTPUT_FORMATS},
                    "max_bytes": {"type": "integer", "minimum": 0},
                    "min_track_bytes": {"type": "integer", "minimum": 0},
                    "duration_seconds": {"type": "integer", "minimum": 0},
                    "ad_keywords": {"type": "array", "items": {"type": "string"}},
                    "artist": {"type": "string", "minLength": 0},
                    "title": {"type": "string", "minLength": 0},
                    "wishlist_dir": {"type": "string"},
                    "max_matches": {"type": "integer", "minimum": 0},
                    "start_epoch_secs": {"type": "integer", "minimum": 0},
                    "now_epoch_secs": {"type": "integer", "minimum": 0},
                    "recurrence": {"type": "string", "enum": ["once", "daily", "weekly"]},
                    "enabled": {"type": "boolean"},
                    "split_songs": {"type": "boolean"},
                    "skip_ads": {"type": "boolean"}
                });

}

#[inline(never)]
fn operation_tool_podcast_hub(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": [
                            "status", "list", "subscribe", "unsubscribe", "refresh",
                            "episodes", "search", "download", "scheduled_sync"
                        ]
                    },
                    "data_dir": {"type": "string"},
                    "id": {"type": "string"},
                    "feed_url": {"type": "string"},
                    "guid": {"type": "string"},
                    "query": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "output_format": {"type": "string", "enum": crate::media_hub::MEDIA_HUB_OUTPUT_FORMATS},
                    "auto_download": {"type": "boolean"},
                    "refresh_interval_minutes": {"type": "integer", "minimum": 0},
                    "now_epoch_secs": {"type": "integer", "minimum": 0},
                    "force": {"type": "boolean"},
                    "keep_latest": {"type": "integer", "minimum": 1}
                });

}

#[inline(never)]
fn operation_tool_audiobook_hub(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": ["status", "analyze_chapters", "split", "package_m4b"]
                    },
                    "data_dir": {"type": "string"},
                    "source": {"type": "string"},
                    "output": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "output_format": {"type": "string"},
                    "book_title": {"type": "string"},
                    "album": {"type": "string"},
                    "author": {"type": "string"},
                    "artist": {"type": "string"},
                    "narrator": {"type": "string"},
                    "chapters": {"type": "array", "items": {
                        "type": "object", "additionalProperties": false,
                        "properties": {
                            "title": {"type": "string", "minLength": 0},
                            "start_ms": {"type": "integer", "minimum": 0},
                            "end_ms": {"type": ["integer", "null"], "minimum": 0}
                        }
                    }},
                    "silence_threshold_db": {"type": "number"},
                    "min_silence_seconds": {"type": "number"}
                });

}

#[inline(never)]
fn operation_tool_dlna(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": ["status", "start", "stop", "discover", "renderers",
                                 "browse", "search", "send", "control"]
                    },
                    "renderer": {"type": "string", "minLength": 1},
                    "source": {"type": "string", "minLength": 1},
                    "object_id": {"type": "string", "minLength": 1},
                    "filter": {"type": "string", "minLength": 1},
                    "command": {
                        "type": "string",
                        "enum": ["play", "pause", "stop", "next", "previous", "seek",
                                 "volume", "transport_info", "position_info"]
                    },
                    "position": {"type": "string", "minLength": 1},
                    "volume": {"type": "integer", "minimum": 0, "maximum": 100},
                    "timeout_ms": {"type": "integer", "minimum": 1},
                    "title": {"type": "string"}
                });

}

#[inline(never)]
fn operation_tool_delivery_presets(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"], "format": "multiline"},
                    "action": {
                        "type": "string",
                        "enum": [
                            "list",
                            "catalog",
                            "plan",
                            "add",
                            "replace",
                            "remove",
                            "import",
                            "export"
                        ]
                    },
                    "preset": {"type": ["string", "object"], "format": "multiline"},
                    "duration_seconds": {"type": "number", "exclusiveMinimum": 0.0},
                    "file": {"type": "string"},
                    "output": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "catalog": {"type": ["string", "object"], "minLength": 0, "format": "multiline"},
                    "overrides": {
                        "type": ["array", "string"],
                        "minLength": 0,
                        "format": "multiline",
                        "items": {"type": "string"}
                    }
                });
}

#[inline(never)]
fn operation_tool_audio_track_splitter(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": ["analyze", "split", "tag", "status"]
                    },
                    "input": {"type": ["string", "object"], "minLength": 1},
                    "output_dir": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "output_format": {
                        "type": "string",
                        "enum": crate::audio_track_splitter::OUTPUT_FORMAT_CHOICES
                    },
                    "silence_threshold_db": {
                        "type": "number",
                        "minimum": -120.0,
                        "maximum": 0.0
                    },
                    "min_silence_seconds": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 30.0
                    },
                    "detect_fades": {"type": "boolean"},
                    "padding_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 10000
                    },
                    "name_template": {"type": "string", "minLength": 1},
                    "write_tags": {"type": "boolean"},
                    "track_sheet": {"type": "boolean"},
                    "manual_splits": {
                        "type": "array",
                        "items": {
                            "oneOf": [
                                {"type": "number", "minimum": 0.0, "maximum": 86400.0},
                                {
                                    "type": "object",
                                    "required": ["seconds"],
                                    "additionalProperties": false,
                                    "properties": {
                                        "seconds": {
                                            "type": "number",
                                            "minimum": 0.0,
                                            "maximum": 86400.0
                                        }
                                    }
                                }
                            ]
                        }
                    },
                    "tags": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "title": {"type": "string", "minLength": 0},
                            "artist": {"type": "string", "minLength": 0},
                            "album_artist": {"type": "string", "minLength": 0},
                            "album": {"type": "string", "minLength": 0},
                            "track_number": {"type": "integer", "minimum": 0, "maximum": 65535},
                            "track_total": {"type": "integer", "minimum": 0, "maximum": 65535},
                            "disc_number": {"type": "integer", "minimum": 0, "maximum": 65535},
                            "disc_total": {"type": "integer", "minimum": 0, "maximum": 65535},
                            "year": {"type": "integer", "minimum": 0, "maximum": 65535},
                            "genre": {"type": "string", "minLength": 0},
                            "comment": {"type": "string", "minLength": 0}
                        }
                    }
                });

}

#[inline(never)]
fn operation_tool_music_video_rip(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = music_video_rip_properties();

}

#[inline(never)]
fn operation_tool_spectral_audio_editor(entry: &mut V) {

                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": [
                            "analyze", "select", "attenuate", "remove", "heal",
                            "undo", "redo", "preview", "export", "status", "reset",
                        ],
                    },
                    "source": {"type": "string", "minLength": 1},
                    "track": {"type": "integer", "minimum": 0},
                    "start_ms": {"type": "number"},
                    "end_ms": {"type": "number"},
                    "low_hz": {"type": "number", "minimum": 0},
                    "high_hz": {"type": "number", "exclusiveMinimum": 0},
                    "channel": {"type": "integer", "minimum": 0},
                    "gain_db": {"type": "number"},
                    "fft_size": {"type": "integer", "minimum": 64},
                    "hop_size": {"type": "integer", "minimum": 1},
                    "fade_ms": {"type": "number", "minimum": 0},
                    "history_limit": {"type": "integer", "minimum": 1},
                    "spectrogram_columns": {"type": "integer", "minimum": 0},
                    "spectrogram_rows": {"type": "integer", "minimum": 0},
                    "hardware": {"type": "boolean"},
                    "output": {"type": "string", "minLength": 1},
                    "format": {"type": "string"},
                    "bitrate_kbps": {"type": "integer", "minimum": 0},
                    "input": {"type": ["object", "string"]},
                });
                entry["inputSchema"]["required"] = json!(["source"]);
                entry["inputSchema"]["additionalProperties"] = json!(false);

}

#[inline(never)]
fn operation_tool_audio_fingerprint(entry: &mut V) {

                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": ["status", "fingerprint", "scan", "match", "index"],
                    },
                    "source": {"type": "string", "minLength": 1},
                    "audio_track": {
                        "description": "Source track for fingerprint, scan or match query. Use primary (default), all or a one-based number in container order. Matching searches all reference tracks.",
                        "default": "primary",
                        "oneOf": [
                            {"type": "integer", "minimum": 1},
                            {"type": "string", "pattern": "^(primary|all|[1-9][0-9]*)$"}
                        ]
                    },
                    "sources": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "minLength": 1}
                    },
                    "index_path": {"type": "string", "minLength": 1},
                    "threshold_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "min_match_seconds": {"type": "number", "minimum": 0},
                    "analysis_sample_rate": {"type": "integer", "minimum": 1},
                    "fft_size": {"type": "integer", "minimum": 256},
                    "hop_samples": {"type": "integer", "minimum": 1},
                    "max_peaks_per_frame": {"type": "integer", "minimum": 0},
                    "max_times_per_hash": {"type": "integer", "minimum": 0},
                    "min_freq_hz": {"type": "number", "minimum": 0},
                    "max_freq_fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    "relative_floor": {"type": "number", "minimum": 0},
                    "frame_dynamic_floor": {"type": "number", "minimum": 0, "maximum": 1},
                    "peak_neighbours": {"type": "integer", "minimum": 1},
                    "floor_window_bins": {"type": "integer", "minimum": 1},
                    "pair_frame_distances": {
                        "oneOf": [
                            {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "integer", "minimum": 1}
                            },
                            {
                                "type": "string",
                                "minLength": 1
                            }
                        ]
                    },
                    "max_pair_frame_distance": {"type": "integer", "minimum": 0},
                    "frequency_bins_per_bucket": {"type": "integer", "minimum": 1},
                    "hash_dt_hz": {"type": "number", "exclusiveMinimum": 0},
                    "offset_hz": {"type": "number", "exclusiveMinimum": 0},
                    "workers": {"type": "integer", "minimum": 0},
                    "recursive": {"type": "boolean"},
                    "prune": {"type": "boolean"},
                    "reindex": {"type": "boolean"},
                    "input": {"type": ["object", "string"]},
                });
                entry["inputSchema"]["required"] = json!([]);
                entry["inputSchema"]["additionalProperties"] = json!(false);

}

#[inline(never)]
fn operation_tool_cd_rip(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": ["status", "drives", "inspect", "cdtext", "rip"]
                    },
                    "source": {"type": "string", "minLength": 1},
                    "output_dir": {"type": "string", "minLength": 1},
                    "tracks": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 255}
                    },
                    "output_format": {
                        "type": "string",
                        "enum": crate::cd_rip::OUTPUT_FORMAT_CHOICES
                    },
                    "name_template": {"type": "string", "minLength": 1},
                    "write_tags": {"type": "boolean"},
                    "write_track_sheet": {"type": "boolean"},
                    "include_pregap": {"type": "boolean"},
                    "overwrite": {"type": "boolean"},
                    "bitrate_kbps": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 2304
                    },
                    "extraction_mode": {
                        "type": "string",
                        "enum": crate::cd_rip::EXTRACTION_MODES
                    },
                    "verify_reads": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "max_rereads": {
                        "type": "integer",
                        "minimum": 0
                    },
                    "jitter_correction": {"type": "boolean"},
                    "overlap_frames": {
                        "type": "integer",
                        "minimum": 0
                    },
                    "read_offset_samples": {"type": "integer"},
                    "abort_on_unrecoverable": {"type": "boolean"},
                    "block_frames": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "transfer_frames": {
                        "type": "integer",
                        "minimum": 1
                    },
                    "album": {"type": "string"},
                    "artist": {"type": "string"},
                    "genre": {"type": "string"},
                    "year": {"type": "string"}
                });

}

#[inline(never)]
fn operation_tool_premiere_ingest(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::premiere_ingest::IngestRequest::properties();

}

#[inline(never)]
fn operation_tool_audials_autotag(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": crate::audials_autotag::ACTIONS
                    },
                    "source": {"type": "string", "minLength": 1},
                    "output_dir": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "metadata": {"type": "string", "minLength": 1},
                    "cover": {"type": "string", "minLength": 1},
                    "output_format": {
                        "type": "string",
                        "enum": crate::audio_track_splitter::OUTPUT_FORMAT_CHOICES
                    },
                    "silence_threshold_db": {
                        "type": "number",
                        "minimum": -120.0,
                        "maximum": 0.0
                    },
                    "min_silence_seconds": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 30.0
                    },
                    "detect_fades": {"type": "boolean"},
                    "padding_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 20000
                    },
                    "min_track_seconds": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 600.0
                    },
                    "write_tags": {"type": "boolean"},
                    "embed_cover": {"type": "boolean"},
                    "name_template": {"type": "string", "minLength": 1},
                    "album": {"type": "string", "minLength": 0},
                    "artist": {"type": "string", "minLength": 0},
                    "genre": {"type": "string", "minLength": 0},
                    "match_genre": {"type": "boolean"},
                    "wishlist_dir": {"type": "string", "minLength": 1}
                });

}

#[inline(never)]
fn operation_tool_captions(entry: &mut V) {

                // The captions tool is strict on the wire: the shipped DZV3
                // widget injects its typed field properties into this schema
                // and the engine refuses fields and actions it does not
                // declare.
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"]["input"] = json!({"type":["object","string"]});

}

#[inline(never)]
fn operation_tool_timecode_slate(entry: &mut V) {

                // The timecode tool is strict on the wire the same way: the
                // shipped DZV3 widget injects its typed field properties into
                // this schema and the engine refuses fields and actions it
                // does not declare.
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"]["input"] = json!({"type":["object","string"]});

}

#[inline(never)]
fn operation_tool_render_delay(entry: &mut V) {

                // The render delay tool is strict on the wire the same way:
                // the shipped DZV3 widget injects its typed field properties
                // into this schema and the engine refuses fields and actions
                // it does not declare.
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"]["input"] = json!({"type":["object","string"]});
}

#[inline(never)]
fn operation_tool_source_scroll(entry: &mut V) {
    // The source scroll tool is strict on the wire the same way:
    // the shipped DZV3 widget injects its typed field properties
    // into this schema and the engine refuses fields and actions
    // it does not declare.
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"]["input"] = json!({"type":["object","string"]});
}


#[inline(never)]
fn operation_tool_streaming_outputs(entry: &mut V) {

                let streaming_limits = crate::engine_cli::active_streaming_limits();
                let frames_schema = match streaming_limits.effective_max_fanout_frames() {
                    Some(max) => json!({"type": "integer", "minimum": 1, "maximum": max}),
                    None => json!({"type": "integer", "minimum": 1}),
                };
                let buffer_frames_schema = match streaming_limits.effective_max_buffer_frames() {
                    Some(max) => json!({"type": "integer", "minimum": 1, "maximum": max}),
                    None => json!({"type": "integer", "minimum": 1}),
                };
                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                props.insert(
                    "action".into(),
                    json!({"type": "string", "enum": crate::streaming_outputs::ACTIONS}),
                );
                for (field_name, schema) in [
                    ("id", json!({"type": "string", "minLength": 1})),
                    ("name", json!({"type": "string", "minLength": 1})),
                    ("url", json!({"type": "string", "minLength": 1})),
                    ("enabled", json!({"type": "boolean"})),
                    (
                        "bitrate_kbps",
                        json!({"type": "integer", "minimum": 1, "maximum": crate::streaming_outputs::MAX_BITRATE_KBPS}),
                    ),
                    (
                        "width",
                        json!({"type": "integer", "minimum": 2, "maximum": crate::streaming_outputs::MAX_DIMENSION}),
                    ),
                    (
                        "height",
                        json!({"type": "integer", "minimum": 2, "maximum": crate::streaming_outputs::MAX_DIMENSION}),
                    ),
                    (
                        "frame_rate",
                        json!({"type": "integer", "minimum": 1, "maximum": crate::streaming_outputs::MAX_FRAME_RATE}),
                    ),
                    (
                        "codec",
                        json!({"type": "string", "enum": ["h264", "hevc", "av1"]}),
                    ),
                    (
                        "keyframe_interval_seconds",
                        json!({"type": "integer", "minimum": 1, "maximum": crate::streaming_outputs::MAX_KEYFRAME_INTERVAL_SECONDS}),
                    ),
                    (
                        "audio_tracks",
                        json!({"type": "integer", "minimum": 0, "maximum": crate::streaming_outputs::MAX_AUDIO_TRACKS}),
                    ),
                    ("frames", frames_schema),
                    ("max_frames", json!({"type": "integer", "minimum": 0})),
                    ("yolo", json!({"type": "boolean"})),
                    ("source", json!({"type": "string", "minLength": 1})),
                    ("test_pattern", json!({"type": "boolean"})),
                    ("rung", json!({"type": "integer", "minimum": 0})),
                    ("rtt_ms", json!({"type": "integer", "minimum": 0})),
                    (
                        "packet_loss_percent",
                        json!({"type": "number", "minimum": 0.0, "maximum": 100.0}),
                    ),
                    (
                        "send_buffer_percent",
                        json!({"type": "number", "minimum": 0.0, "maximum": 100.0}),
                    ),
                    ("now_ms", json!({"type": "integer", "minimum": 0})),
                    ("pattern", json!({"type": "string", "minLength": 1})),
                    ("remove", json!({"type": "boolean"})),
                    ("render", json!({"type": "boolean"})),
                    (
                        "ext",
                        json!({"type": "string", "enum": crate::streaming_outputs::RECORDING_EXTENSIONS}),
                    ),
                    ("buffer_frames", buffer_frames_schema),
                    ("publish", json!({"type": "boolean"})),
                    ("chord", json!({"type": "string", "minLength": 1})),
                    (
                        "binding",
                        json!({"type": "string", "enum": ["toggle-scene", "toggle-source", "toggle-replay", "toggle-stream", "toggle-record", "push-to-talk", "push-to-mute"]}),
                    ),
                    ("trigger", json!({"type": "boolean"})),
                    ("focused", json!({"type": "boolean"})),
                    ("pressed", json!({"type": "boolean"})),
                ] {
                    props.insert(field_name.into(), schema);
                }
                for empty_ok in ["date", "time", "scene_name", "profile", "title"] {
                    props.insert(empty_ok.into(), json!({"type": "string", "minLength": 0}));
                }
                props.insert(
                    "stream_key".into(),
                    json!({"type": "string", "writeOnly": true, "minLength": 0}),
                );
                props.insert(
                    "protocol".into(),
                    json!({"type": "string", "enum": ["rtmp", "rtmps", "srt", "whip", "rist"]}),
                );
                props.insert(
                    "direction".into(),
                    json!({"type": "string", "enum": ["up", "down"]}),
                );
                props.insert(
                    "outcome".into(),
                    json!({"type": "string", "enum": ["success", "failure"]}),
                );
                props.insert(
                    "preferred_format".into(),
                    json!({"type": "string", "enum": ["rgba", "nv12", "i420"]}),
                );
                props.insert(
                    "focus".into(),
                    json!({"type": "string", "enum": ["always", "focused", "unfocused"]}),
                );
                props.insert(
                    "backup_url".into(),
                    json!({"type": "string", "minLength": 1}),
                );
                props.insert(
                    "backup_stream_key".into(),
                    json!({"type": "string", "writeOnly": true, "minLength": 0}),
                );
                props.insert(
                    "failback".into(),
                    json!({"type": "string", "enum": crate::simulcast_failover::FAILBACK_POLICIES}),
                );
                props.insert(
                    "promote_after_failures".into(),
                    json!({
                        "type": "integer",
                        "minimum": 1
                    }),
                );
                props.insert(
                    "hold_ms".into(),
                    json!({
                        "type": "integer",
                        "minimum": 0
                    }),
                );
                props.insert(
                    "command".into(),
                    json!({"type": "string", "enum": crate::simulcast_failover::FAILOVER_COMMANDS}),
                );
                props.insert(
                    "source".into(),
                    json!({"type": "string", "minLength": 1}),
                );
                props.insert(
                    "test_pattern".into(),
                    json!({"type": "boolean"}),
                );
                props.insert(
                    "media_source".into(),
                    json!({"type": "string", "enum": ["live_studio", "media_file", "test_pattern"]}),
                );
                props.insert(
                    "targets".into(),
                    json!({
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": ["string", "object"],
                            "additionalProperties": false,
                            "properties": {"id": {"type": "string", "minLength": 1}}
                        }
                    }),
                );
                props.insert(
                    "supported_formats".into(),
                    json!({
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": ["string", "object"],
                            "additionalProperties": false,
                            "properties": {"format": {"type": "string", "enum": ["rgba", "nv12", "i420"]}}
                        }
                    }),
                );
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_transport_rist(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                for (k, v) in [
                    ("input", json!({"type": ["object", "string"]})),
                    ("action", json!({"type": "string", "enum": crate::transport_rist::ACTIONS})),
                    ("role", json!({"type": "string", "enum": ["caller", "listener", "rendezvous"]})),
                    ("url", json!({"type": "string"})),
                    ("source", json!({"type": "string"})),
                    ("output", json!({"type": "string"})),
                    ("peer", json!({"type": "string"})),
                    ("bind", json!({"type": "string"})),
                    ("profile", json!({"type": "string", "enum": ["simple", "main"]})),
                    ("encryption", json!({"type": "string", "enum": ["none", "aes128", "aes256"]})),
                    ("passphrase", json!({"type": "string", "writeOnly": true})),
                    ("pbkdf2_iterations", json!({"type": "integer", "minimum": 1})),
                    ("key_rotation_packets", json!({"type": "integer", "minimum": 0})),
                    ("tunnel_mode", json!({"type": "string", "enum": ["reduced_overhead", "ipv4_udp"]})),
                    ("tunnel_src_ip", json!({"type": "string"})),
                    ("tunnel_dst_ip", json!({"type": "string"})),
                    ("nack_mode", json!({"type": "string", "enum": ["range", "bitmask", "both"]})),
                    ("buffer_ms", json!({"type": "integer", "minimum": 0})),
                    ("latency_ms", json!({"type": "integer", "minimum": 0})),
                    ("mtu", json!({"type": "integer", "minimum": 16})),
                    ("reorder_window_packets", json!({"type": "integer", "minimum": 0})),
                    ("nack_interval_ms", json!({"type": "integer", "minimum": 1})),
                    ("max_retransmits", json!({"type": "integer", "minimum": 0})),
                    ("rtcp_interval_ms", json!({"type": "integer", "minimum": 1, "maximum": 100})),
                    ("keepalive_ms", json!({"type": "integer", "minimum": 1000, "maximum": 10000})),
                    ("keepalive_startup_burst", json!({"type": "integer", "minimum": 3, "maximum": 10})),
                    ("keepalive_startup_interval_ms", json!({"type": "integer", "minimum": 0})),
                    ("peer_idle_timeout_ms", json!({"type": "integer", "minimum": 0})),
                    ("reassembly_max_bytes", json!({"type": "integer", "minimum": 0})),
                    ("reassembly_timeout_ms", json!({"type": "integer", "minimum": 0})),
                    ("drain_ms", json!({"type": "integer", "minimum": 0})),
                    ("timeout_ms", json!({"type": "integer", "minimum": 1})),
                    ("virt_src_port", json!({"type": "integer", "minimum": 1, "maximum": 65534})),
                    ("virt_dst_port", json!({"type": "integer", "minimum": 1, "maximum": 65534})),
                    ("bandwidth_kbps", json!({"type": "integer", "minimum": 0})),
                    ("cname", json!({"type": "string"})),
                    ("payload_type", json!({"type": "integer", "minimum": 0, "maximum": 127})),
                    ("count", json!({"type": "integer", "minimum": 1})),
                    (
                        "packets",
                        json!({
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "properties": {
                                    "kind": {"type": "integer", "minimum": 0, "maximum": 255},
                                    "pts_ms": {"type": "integer", "minimum": 0},
                                    "payload_base64": {"type": "string"}
                                },
                                "required": ["kind", "pts_ms", "payload_base64"]
                            }
                        }),
                    ),
                ] {
                    props.insert(k.into(), v);
                }
                entry["inputSchema"]["properties"] = V::Object(props);

}

#[inline(never)]
fn operation_tool_disc_mastering(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] =
                    crate::disc_mastering::mcp_input_properties();

}

#[inline(never)]
fn operation_tool_ad_breaks(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::ad_breaks::properties();

}

#[inline(never)]
fn operation_tool_crate_post_save_verification_operation(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::post_save_verification::properties();

}

#[inline(never)]
fn operation_tool_crate_iso_archive_operation(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::iso_archive::mcp_input_properties();
}

#[inline(never)]
fn operation_tool_scheduled_completion_actions(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"] = crate::completion_actions::properties();
}

#[inline(never)]
fn operation_tool_conversion_profiles(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = crate::conversion_profiles::properties();

}

#[inline(never)]
fn operation_tool_crate_live_chapter_markers_operation(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": [
                        "add_marker", "list_markers", "rename_marker", "remove_marker",
                        "split_now", "pause", "resume", "status", "embed_chapters", "recover"
                    ]},
                    "label": {"type": "string"},
                    "id": {"type": "integer", "minimum": 0},
                    "metadata": {"type": "object"},
                    "source": {"type": "string"},
                    "output": {"type": "string"},
                    "directory": {"type": "string"},
                    "markers": {"type": "array", "items": {"type": "object"}},
                    "journal": {"type": "string"},
                    "finalize": {"type": "boolean"}
                });

}

#[inline(never)]
fn operation_tool_live_voice_chain(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["source", "output"]);
                entry["inputSchema"]["not"] = json!({
                    "type":"object", "required":["track","downmix"], "properties":{"downmix":{"const":true}}
                });
                let mut props = json!({
                    "source": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "track": {"type": "integer", "minimum": 0},
                    "downmix": {"type": "boolean"},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 2304}
                });
                for &field in disc_library::live_voice_chain::FIELD_NAMES {
                    props[field] = match field {
                        "voice_preset" => json!({"type":"string","enum":disc_library::settings_registry::VOICE_PRESET_CHOICES}),
                        "voice_suppression_quality" => json!({"type":"string","enum":disc_library::settings_registry::VOICE_QUALITY_CHOICES}),
                        // Match the engine's listener coordinates: a full turn
                        // spans ±180° and elevation ends at the poles (±90°).
                        "voice_loudness_channel_positions" => json!({
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["azimuth_degrees", "elevation_degrees"],
                                "properties": {
                                    "azimuth_degrees": {"type":"number","minimum":-180,"maximum":180},
                                    "elevation_degrees": {"type":"number","minimum":-90,"maximum":90},
                                    "low_frequency_effect": {"type":"boolean"}
                                }
                            }
                        }),
                        "voice_suppression_enabled" | "voice_suppression_speech_presence"
                        | "voice_de_esser_enabled" | "voice_loudness_enabled" => json!({"type":"boolean"}),
                        "voice_suppression_strength" | "voice_suppression_adaptation" | "voice_de_esser_mix" =>
                            json!({"type":"number","minimum":0.0,"maximum":1.0}),
                        "voice_target_lufs" | "voice_ceiling_dbtp" | "voice_de_esser_threshold_db" =>
                            json!({"type":"number","minimum":-70.0,"maximum":0.0}),
                        "voice_de_esser_split_hz" | "voice_de_esser_attack_ms" | "voice_de_esser_release_ms"
                        | "voice_limiter_attack_ms" | "voice_limiter_release_ms" | "voice_ride_ms" =>
                            json!({"type":"number","exclusiveMinimum":0.0}),
                        _ => json!({"type":"number","minimum":0.0}),
                    };
                }
                entry["inputSchema"]["properties"] = props;

}

#[inline(never)]
fn operation_tool_audio_loudness(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["source", "output"]);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "source": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "track": {"type": "integer", "minimum": 0},
                    "downmix": {"type": "boolean"},
                    "target_lufs": {"type": "number", "minimum": -70.0, "maximum": 0.0},
                    "ceiling_db": {"type": "number", "minimum": -70.0, "maximum": 0.0},
                    "dialogue": {"type": "boolean"},
                    "limit": {"type": "boolean"},
                    "attack_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
                    "release_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5000.0},
                    "lookahead_ms": {"type": "number", "minimum": 0.0, "maximum": 250.0},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 2304}
                });

}

#[inline(never)]
fn operation_tool_audio_mastering(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["source", "output"]);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "source": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "track": {"type": "integer", "minimum": 0},
                    "downmix": {"type": "boolean"},
                    "target_lufs": {"type": "number", "minimum": -70.0, "maximum": 0.0},
                    "ceiling_db": {"type": "number", "minimum": -70.0, "maximum": 0.0},
                    "limit": {"type": "boolean"},
                    "cleanup": {"type": "boolean"},
                    "arrangement": {"type": "string", "enum": ["source", "mono", "stereo", "surround_five", "surround_seven"]},
                    "low_frequency": {"type": "string", "enum": ["drop", "to_surround", "to_front"]},
                    "rumble_cutoff_hz": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 500.0},
                    "hum_frequency_hz": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 500.0},
                    "presence_frequency_hz": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 20000.0},
                    "presence_gain_db": {"type": "number", "minimum": -24.0, "maximum": 24.0},
                    "click_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "gate_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "gate_ratio": {"type": "number", "minimum": 1.0, "maximum": 100.0},
                    "gate_attack_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
                    "gate_release_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5000.0},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 2304}
                });

}

#[inline(never)]
fn operation_tool_audio_route(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["sources", "output"]);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "sources": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string", "minLength": 1},
                                "track": {"type": "integer", "minimum": 0},
                                "bus": {"type": "integer", "minimum": 0},
                                "gain_db": {"type": "number", "minimum": -24.0, "maximum": 24.0},
                                "pan": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                                "mute": {"type": "boolean"}
                            },
                            "required": ["source"],
                            "additionalProperties": false
                        }
                    },
                    "buses": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "minLength": 1},
                                "channels": {"type": "integer", "minimum": 1, "maximum": 8},
                                "destination": {"type": "string", "enum": ["output", "monitor"]},
                                "gain_db": {"type": "number", "minimum": -24.0, "maximum": 24.0},
                                "mute": {"type": "boolean"}
                            },
                            "additionalProperties": false
                        }
                    },
                    "output": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "stem_format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "track": {"type": "integer", "minimum": 0},
                    "downmix": {"type": "boolean"},
                    "stems_dir": {"type": "string", "minLength": 1},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 2304}
                });

}

#[inline(never)]
fn operation_tool_speech_boost(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["required"] = json!(["source", "output"]);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "source": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "track": {"type": "integer", "minimum": 0},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 2304},
                    "enabled": {"type": "boolean"},
                    "name": {"type": "string"},
                    "language": {"type": "string"},
                    "boost_db": {"type": "number", "minimum": -32.0, "maximum": 32.0},
                    "band_center_hz": {"type": "number", "exclusiveMinimum": 0.0},
                    "band_width_hz": {"type": "number", "exclusiveMinimum": 0.0},
                    "reduction_db": {"type": "number", "minimum": 0.0},
                    "band_low_hz": {"type": "number", "minimum": 0.0},
                    "band_high_hz": {"type": "number", "minimum": 0.0},
                    "gate_floor_db": {"type": "number", "minimum": -32.0, "maximum": 32.0},
                    "gate_ceiling_db": {"type": "number", "minimum": -32.0, "maximum": 32.0},
                    "analysis_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
                    "modulation_window_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5000.0},
                    "modulation_floor": {"type": "number", "minimum": 0.0},
                    "modulation_ceiling": {"type": "number", "exclusiveMinimum": 0.0},
                    "attack_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
                    "release_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5000.0},
                    "rumble_cutoff_hz": {"type": "number", "minimum": 0.0},
                    "hum_frequency_hz": {"type": "number", "minimum": 0.0},
                    "hum_harmonics": {"type": "integer", "minimum": 1},
                    "hum_resonance": {"type": "number", "exclusiveMinimum": 0.0},
                    "presence_frequency_hz": {"type": "number", "minimum": 0.0},
                    "presence_gain_db": {"type": "number", "minimum": -32.0, "maximum": 32.0},
                    "trim_db": {"type": "number", "minimum": -32.0, "maximum": 32.0},
                    "limit": {"type": "boolean"},
                    "ceiling_db": {"type": "number", "minimum": -70.0, "maximum": 0.0},
                    "limiter_attack_ms": {"type": "number", "exclusiveMinimum": 0.0},
                    "limiter_release_ms": {"type": "number", "exclusiveMinimum": 0.0},
                    "limiter_lookahead_ms": {"type": "number", "minimum": 0.0}
                });

}

#[inline(never)]
fn operation_tool_spoken_language(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "source": {"type": "string", "minLength": 1},
                    "sources": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1}
                    },
                    "track": {"type": "integer", "minimum": 0},
                    "report": {"type": "string"},
                    "minimum_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "analysis_seconds": {"type": "number", "minimum": 0.0},
                    "window_seconds": {"type": "number", "exclusiveMinimum": 0.0},
                    "window_hop_seconds": {"type": "number", "exclusiveMinimum": 0.0},
                    "min_speech_seconds": {"type": "number", "exclusiveMinimum": 0.0},
                    "min_speech_share": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "workers": {"type": "integer", "minimum": 0},
                    "resource_mode": {
                        "type": "string",
                        "enum": ["auto", "standard", "performance", "yolo"]
                    },
                    "preferred_languages": {"type": "string"},
                    "mismatch_policy": {
                        "type": "string",
                        "enum": ["preserve_all", "prefer_detected", "keep_tagged"]
                    }
                });

}

#[inline(never)]
fn operation_tool_audio_ducking(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": ["duck", "route", "status"]},
                    "sources": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string", "minLength": 1},
                                "role": {"type": "string", "enum": ["key", "ducked"]},
                                "track": {"type": "integer", "minimum": 1},
                                "monitor": {"type": "boolean"},
                                "gain_db": {"type": "number", "minimum": -24.0, "maximum": 24.0},
                                "mute": {"type": "boolean"},
                                "audio_track": {"type": "integer", "minimum": 0}
                            },
                            "required": ["source"],
                            "additionalProperties": false
                        }
                    },
                    "output": {"type": "string", "minLength": 1},
                    "tracks_dir": {"type": "string", "minLength": 1},
                    "monitor": {"type": "string", "minLength": 1},
                    "format": {"type": "string", "enum": disc_library::audio_codecs::FORMAT_CHOICES},
                    "bitrate_kbps": {"type": "integer", "minimum": 16, "maximum": 2304},
                    "threshold_db": {"type": "number", "minimum": -70.0, "maximum": 0.0},
                    "ratio": {"type": "number", "minimum": 1.0, "maximum": 20.0},
                    "amount_db": {"type": "number", "minimum": 0.0, "maximum": 40.0},
                    "attack_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
                    "release_ms": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5000.0},
                    "hold_ms": {"type": "number", "minimum": 0.0, "maximum": 5000.0},
                    "max_output_tracks": {"type": "integer", "minimum": 1}
                });

}

#[inline(never)]
fn operation_tool_whep_studio(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {
                        "type": "string",
                        "enum": ["start", "stop", "status", "sessions", "connect", "disconnect"]
                    },
                    "name": {"type": "string", "minLength": 1},
                    "url": {"type": "string", "minLength": 1},
                    "http_port": {"type": "integer", "minimum": 0, "maximum": 65535},
                    "bind": {"type": "string", "minLength": 1},
                    "token": {"type": "string"},
                    "yolo": {"type": "boolean"}
                });

}

#[inline(never)]
fn operation_tool_sdi_input(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {
                        "type": "string",
                        "enum": ["probe", "status", "configure", "capture_frame", "record", "create_fixture", "register_scene"]
                    },
                    "device": {"type": "string", "minLength": 0},
                    "key_device": {"type": "string", "minLength": 0},
                    "input_format": {"type": "string"},
                    "key_fill_mode": {
                        "type": "string",
                        "enum": ["off", "internal_key", "external_key_fill", "external_key_inverted", "premultiplied_key_fill"]
                    },
                    "audio_channels": {"type": "string"},
                    "timecode_source": {
                        "type": "string",
                        "enum": ["auto", "rp188_vitc", "rp188_ltc", "ltc", "free_run", "record_run", "off"]
                    },
                    "timecode_drop_frame": {
                        "type": "string",
                        "enum": ["auto", "drop_frame", "non_drop_frame"]
                    },
                    "start_timecode": {"type": "string"},
                    "fixture_path": {"type": "string", "minLength": 0},
                    "key_fixture_path": {"type": "string", "minLength": 0},
                    "loop_fixture": {"type": "boolean"},
                    "backdrop_color": {"type": "string"},
                    "output": {"type": "string"},
                    "key_output": {"type": "string"},
                    "audio_output": {"type": "string"},
                    "width": {"type": "integer", "minimum": 2},
                    "height": {"type": "integer", "minimum": 2},
                    "fps_num": {"type": "integer", "minimum": 1},
                    "fps_den": {"type": "integer", "minimum": 1},
                    "frames": {"type": "integer", "minimum": 1},
                    "bitrate_kbps": {"type": "integer", "minimum": 1},
                    "pixel_format": {
                        "type": "string",
                        "enum": ["bgra8", "uyvy8", "v210", "r210", "y210", "y212", "bgra16"]
                    },
                    "include_key": {"type": "boolean"},
                    "embedded_audio_channels": {"type": "integer", "minimum": 1, "maximum": 16},
                    "scene": {"type": "string"},
                    "layer": {"type": "string"},
                    "source_id": {"type": "string"},
                    "workers": {"type": "integer", "minimum": 0},
                    "yolo": {"type": "boolean"},
                    "key_fill_max_skew_ms": {"type": "integer", "minimum": 0},
                    "key_fill_sync_policy": {
                        "type": "string",
                        "enum": ["align", "strict", "nearest"]
                    },
                    "key_pts_offset_ms": {"type": "integer"},
                    "key_pts_drift_ms_per_frame": {"type": "integer"}
                });

}

#[inline(never)]
fn operation_tool_crate_chroma_key_operation(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut props = serde_json::Map::new();
                props.insert("input".into(), json!({"type": ["object", "string"]}));
                for path_key in ["source", "output"] {
                    props.insert(path_key.into(), json!({"type": "string", "minLength": 1}));
                }
                props.insert("enabled".into(), json!({"type": "boolean"}));
                props.insert(
                    "space".into(),
                    json!({"type": "string", "enum": crate::chroma_key::KEY_SPACES}),
                );
                props.insert(
                    "key_color".into(),
                    json!({"type": "string", "minLength": 1, "maxLength": 7}),
                );
                props.insert(
                    "key_colors".into(),
                    json!({
                        "type": "array",
                        "items": {"type": "string", "minLength": 1, "maxLength": 7}
                    }),
                );
                for share_key in [
                    "similarity",
                    "smoothness",
                    "clip_black",
                    "clip_white",
                    "shadow",
                    "highlight",
                    "spill",
                    "spill_strength",
                ] {
                    props.insert(
                        share_key.into(),
                        json!({"type": "number", "minimum": 0, "maximum": 1}),
                    );
                }
                for pixel_key in ["choke", "feather"] {
                    props.insert(pixel_key.into(), json!({"type": "number", "minimum": 0}));
                }
                props.insert("invert".into(), json!({"type": "boolean"}));
                props.insert(
                    "spill_mode".into(),
                    json!({"type": "string", "enum": crate::chroma_key::SPILL_MODES}),
                );
                props.insert(
                    "preview".into(),
                    json!({"type": "string", "enum": crate::chroma_key::MATTE_PREVIEWS}),
                );
                props.insert("workers".into(), json!({"type": "integer", "minimum": 0}));
                props.insert(
                    "bitrate_kbps".into(),
                    json!({"type": "integer", "minimum": 1}),
                );
                entry["inputSchema"]["properties"] = V::Object(props);
}

#[inline(never)]
fn operation_tool_media_version_grouping(entry: &mut V) {
    let percent = json!({"type":"number","minimum":0,"maximum":100});
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"] = json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":crate::media_version_grouping::ACTIONS},
        "root":{"type":"string","minLength":1},
        "members":{"type":"array","items":{"type":"string","minLength":1},"minItems":1},
        "samples":{"type":"integer","minimum":1},
        "similarity_percent":percent, "tagged_percent":percent,
        "tolerance_ms":{"type":"integer","minimum":0},
        "workers":{"type":"integer","minimum":0}, "recursive":{"type":"boolean"}
    });
}

#[inline(never)]
fn operation_tool_library_tag_naming(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    // Config::default uses 0 workers for automatic selection and empty templates.
    // Explicit minLength 0 permits empty overrides in net::matches_schema_type.
    // net::matches_schema_type defaults to 1 byte for a nonempty path, preset or rule ID.
    entry["inputSchema"]["properties"] = json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":crate::library_tag_naming::ACTIONS},
        "root":{"type":"string","minLength":1},
        "rules":{"type":["array","string"],"items":{"type":"string","minLength":1}},
        "folders":{"type":"string","enum":crate::library_tag_naming::FOLDERS},
        "collision":{"type":"string","enum":crate::library_tag_naming::COLLISIONS},
        "case":{"type":"string","enum":crate::library_tag_naming::CASES},
        "separator":{"type":"string","minLength":0},
        "recursive":{"type":"boolean"},
        "workers":{"type":"integer","minimum":0},
        "template":{"type":"string","minLength":0},
        "folder_template":{"type":"string","minLength":0},
        "preset":{"type":"string","minLength":1}
    });
}

#[inline(never)]
fn operation_tool_portable_device_transfer(entry: &mut V) {
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"] = json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":crate::portable_device_transfer::ACTIONS},
        "root":{"type":"string","minLength":1},
        "items":{"type":"array","items":{"type":"string","minLength":1},"minItems":1},
        "playlist":{"type":"string"},
        "collection":{"type":"string"},
        "profile":{"type":"string"},
        "name":{"type":"string"},
        "destination":{"type":"string","minLength":1},
        "format":{"type":"string","enum":crate::portable_device_transfer::FORMATS},
        // `file_convert::ConvertRequest::height` is `u32` (ISO/IEC 14496-12 / Matroska 32-bit picture height).
        "height":{"type":"integer","minimum":0,"maximum":u32::MAX},
        "folder_template":{"type":"string"},
        "file_template":{"type":"string"},
        "include_subtitles":{"type":"boolean"},
        "include_artwork":{"type":"boolean"},
        "collision":{"type":"string","enum":crate::portable_device_transfer::COLLISIONS},
        "verify":{"type":"boolean"},
        "restart":{"type":"boolean"},
        "workers":{"type":"integer","minimum":0},
        "reserve_bytes":{"type":"integer","minimum":0}
    });
}

#[inline(never)]
fn operation_tool_library_export(entry: &mut V) {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "input": {"type": ["object", "string"]},
                    "action": {"type": "string", "enum": crate::library_export::ACTIONS},
                    "root": {"type": "string", "minLength": 1},
                    "source": {"type": "string", "minLength": 1},
                    "art": {"type": "string", "minLength": 1},
                    "output": {"type": "string", "minLength": 1},
                    "target": {"type": "string", "enum": crate::library_export::TARGETS},
                    "kinds": {"type": ["array", "string"], "items": {"type": "string", "enum": crate::library_export::KINDS}},
                    "workers": {"type": "integer", "minimum": 0},
                    "collision": {"type": "string", "enum": crate::library_export::COLLISIONS},
                    "dry_run": {"type": "boolean"},
                    "embed": {"type": "boolean"},
                    "xml_indent": {"type": "boolean"},
                    "title": {"type": "string"},
                    "year": {"type": "integer", "minimum": 0, "maximum": u32::MAX},
                    "plot": {"type": "string"},
                    "genre": {"type": "string"},
                    "studio": {"type": "string"},
                    "director": {"type": "string"},
                    "actors": {"type": "string"},
                    "rating": {"type": "number"},
                    "showtitle": {"type": "string"},
                    "season": {"type": "integer", "minimum": 0, "maximum": u32::MAX},
                    "episode": {"type": "integer", "minimum": 0, "maximum": u32::MAX},
                    "movie_folder_template": {"type": "string"},
                    "show_folder_template": {"type": "string"},
                    "season_folder_template": {"type": "string"},
                    "movie_nfo_template": {"type": "string"},
                    "show_nfo_template": {"type": "string"},
                    "episode_nfo_template": {"type": "string"},
                    "poster_name": {"type": "string"},
                    "fanart_name": {"type": "string"},
                    "banner_name": {"type": "string"}
                });

}

#[inline(never)]
fn operation_tool_broadcast_capture(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                let mut bc_props = serde_json::Map::new();
                for (k, v) in [
                    ("input", json!({"type": ["object", "string"]})),
                    ("action", json!({"type": "string", "enum": disc_library::broadcast_capture::ACTIONS})),
                    ("id", json!({"type": "string", "minLength": 1})),
                    ("name", json!({"type": "string", "minLength": 1})),
                    ("url", json!({"type": "string", "minLength": 1})),
                    ("stream_url", json!({"type": "string", "minLength": 1})),
                    ("directory_url", json!({"type": "string", "minLength": 1})),
                    ("feed_url", json!({"type": "string", "minLength": 1})),
                    ("enclosure_url", json!({"type": "string", "minLength": 1})),
                    ("station_id", json!({"type": "string", "minLength": 1})),
                    ("station_ids", json!({"type": "array", "items": {"type": "string", "minLength": 1}})),
                    ("stations", json!({"type": "array", "items": {"type": "object"}})),
                    ("podcast_id", json!({"type": "string", "minLength": 1})),
                    ("episode_guid", json!({"type": "string", "minLength": 1})),
                    ("episode_index", json!({"type": "integer", "minimum": 0})),
                    ("query", json!({"type": "string"})),
                    ("artist", json!({"type": "string"})),
                    ("title", json!({"type": "string"})),
                    ("genre", json!({"type": "string"})),
                    ("country", json!({"type": "string"})),
                    ("language", json!({"type": "string"})),
                    ("codec", json!({"type": "string"})),
                    ("min_bitrate_kbps", json!({"type": "integer", "minimum": 0})),
                    ("bitrate_kbps", json!({"type": "integer", "minimum": 0})),
                    ("limit", json!({"type": "integer", "minimum": 1})),
                    ("max_episodes", json!({"type": "integer", "minimum": 1})),
                    ("save_results", json!({"type": "boolean"})),
                    ("output_dir", json!({"type": "string", "minLength": 1})),
                    ("output_format", json!({"type": "string", "enum": ["source", "wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "alac", "aiff"]})),
                    ("duration_seconds", json!({"type": "integer", "minimum": 1})),
                    ("max_bytes", json!({"type": "integer", "minimum": 1})),
                    ("auto_split", json!({"type": "boolean"})),
                    ("acoustic_split", json!({"type": "boolean"})),
                    ("write_tags", json!({"type": "boolean"})),
                    ("track_sheet", json!({"type": "boolean"})),
                    ("apply_wishlist", json!({"type": "boolean"})),
                    ("deduplicate", json!({"type": "boolean"})),
                    ("enabled", json!({"type": "boolean"})),
                    ("schedule_kind", json!({"type": "string", "enum": ["once", "one_time", "weekly"]})),
                    ("start_utc", json!({"type": "string", "minLength": 1})),
                    ("start_epoch_sec", json!({"type": "integer", "minimum": 0})),
                    ("weekdays", json!({"type": "array", "items": {"type": "string", "minLength": 1}})),
                    ("time_of_day", json!({"type": "string", "minLength": 1})),
                    ("now_epoch_sec", json!({"type": "integer", "minimum": 0})),
                    ("poll_interval_ms", json!({"type": "integer", "minimum": 50, "maximum": 60000})),
                    ("timeout_ms", json!({"type": "integer", "minimum": 1})),
                    ("data_dir", json!({"type": "string", "minLength": 1})),
                ] {
                    bc_props.insert(k.to_owned(), v);
                }
                entry["inputSchema"]["properties"] = V::Object(bc_props);

}

#[inline(never)]
fn operation_tool_stream_health(entry: &mut V) {

                // The stream health tool is strict on the wire: the engine
                // refuses a field or an action this schema does not declare,
                // and every level the adaptive bitrate ladder moves against
                // is a number an operator sets, not a cap this tool hides.
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": crate::stream_health::ACTIONS
                            .iter()
                            .map(|action| json!(action.to_string()))
                            .collect::<Vec<_>>()
                    },
                    "destination": {"type": "string", "minLength": 1},
                    "protocol": {"type": "string", "enum": ["rtmp", "rtmps", "srt", "whip"]},
                    "url": {"type": "string"},
                    "rungs": {
                        "oneOf": [
                            {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1},
                            {"type": "string", "minLength": 1}
                        ]
                    },
                    "rungs_per_step": {"type": "integer", "minimum": 1},
                    "ring_capacity": {"type": "integer", "minimum": 0},
                    "decision_capacity": {"type": "integer", "minimum": 0},
                    "yolo": {"type": "boolean"},
                    "window": {"type": "integer", "minimum": 0},
                    "thresholds": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "rtt_step_down_ms": {"type": "number", "minimum": 0},
                            "rtt_step_up_ms": {"type": "number", "minimum": 0},
                            "jitter_step_down_ms": {"type": "number", "minimum": 0},
                            "jitter_step_up_ms": {"type": "number", "minimum": 0},
                            "packet_loss_step_down_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "packet_loss_step_up_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "dropped_frames_step_down": {"type": "integer", "minimum": 0},
                            "dropped_frames_step_up": {"type": "integer", "minimum": 0},
                            "send_buffer_step_down_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "send_buffer_step_up_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "stable_samples_before_step_up": {"type": "integer", "minimum": 0}
                        }
                    },
                    "rtt_ms": {"type": "number", "minimum": 0},
                    "jitter_ms": {"type": "number", "minimum": 0},
                    "packet_loss_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "bitrate_kbps": {"type": "number", "minimum": 0},
                    "dropped_frames": {"type": "integer", "minimum": 0},
                    "send_buffer_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "frames_sent": {"type": "integer", "minimum": 0},
                    "bytes_sent": {"type": "integer", "minimum": 0},
                    "measurement_sources": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "rtt_ms": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]},
                            "jitter_ms": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]},
                            "packet_loss_percent": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]},
                            "bitrate_kbps": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]},
                            "dropped_frames": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]},
                            "send_buffer_percent": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]},
                            "delivery": {"type": ["string", "null"], "enum": ["receiver_measured", "local_estimate", null]}
                        }
                    },
                    "recorded_at_ms": {"type": "integer", "minimum": 0},
                    "rtt_step_down_ms": {"type": "number", "minimum": 0},
                    "rtt_step_up_ms": {"type": "number", "minimum": 0},
                    "jitter_step_down_ms": {"type": "number", "minimum": 0},
                    "jitter_step_up_ms": {"type": "number", "minimum": 0},
                    "packet_loss_step_down_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "packet_loss_step_up_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "dropped_frames_step_down": {"type": "integer", "minimum": 0},
                    "dropped_frames_step_up": {"type": "integer", "minimum": 0},
                    "send_buffer_step_down_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "send_buffer_step_up_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "stable_samples_before_step_up": {"type": "integer", "minimum": 0}
                });
}

#[inline(never)]
fn operation_tool_jpeg2000(entry: &mut V) {

                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": crate::jpeg2000::ACTIONS
                            .iter()
                            .map(|action| json!(action.to_string()))
                            .collect::<Vec<_>>()
                    },
                    "source": {"type": "string", "minLength": 1},
                    "sources": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "oneOf": [
                                {"type": "string", "minLength": 1},
                                {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["source"],
                                    "properties": {
                                        "source": {"type": "string", "minLength": 1}
                                    }
                                }
                            ]
                        }
                    },
                    "output": {"type": "string", "minLength": 1},
                    "output_dir": {"type": "string", "minLength": 1},
                    "reference": {"type": "string", "minLength": 1},
                    "mode": {"type": "string", "enum": ["lossless", "lossy"]},
                    "container": {"type": "string", "enum": ["j2k", "jp2", "mp4", "mov", "mj2"]},
                    "decomposition_levels": {"type": "integer", "minimum": 0, "maximum": 32},
                    "codeblock_width": {"type": "integer", "minimum": 4, "maximum": 1024},
                    "codeblock_height": {"type": "integer", "minimum": 4, "maximum": 1024},
                    "tile_width": {"type": "integer", "minimum": 0},
                    "tile_height": {"type": "integer", "minimum": 0},
                    "progression_order": {"type": "string", "enum": ["lrcp", "rlcp", "rpcl", "pcrl", "cprl"]},
                    "quality_layers": {"type": "integer", "minimum": 1, "maximum": 65535},
                    "quantization_step": {"type": "number", "exclusiveMinimum": 0},
                    "compression_ratio": {"type": "number", "minimum": 0},
                    "color_transform": {"type": "string", "enum": ["auto", "rct", "ict", "none"]},
                    "guard_bits": {"type": "integer", "minimum": 0, "maximum": 7},
                    "workers": {"type": "integer", "minimum": 0},
                    "yolo": {"type": "boolean"},
                    "fps_num": {"type": "integer", "minimum": 1},
                    "fps_den": {"type": "integer", "minimum": 1},
                    "bit_depth": {"type": "integer", "minimum": 0, "maximum": 38},
                    "signed_components": {"type": "boolean"},
                    "frame_start": {"type": "integer", "minimum": 0},
                    "frame_count": {"type": "integer", "minimum": 1},
                    "output_format": {"type": "string", "enum": ["pam", "png", "ppm", "pgm"]}
                });

}

#[inline(never)]
fn operation_tool_capture_performance(entry: &mut V) {
// The capture performance tool is strict on the wire: the
                // engine refuses a field or an action this schema does not
                // declare, and every level a warning speaks against is a
                // number an operator sets, not a cap this tool hides. The
                // threshold levels travel either as the nested thresholds
                // object or as the flat fields the settings panel binds.
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"] = json!({
                    "action": {
                        "type": "string",
                        "enum": crate::capture_performance::ACTIONS
                            .iter()
                            .map(|action| json!(action.to_string()))
                            .collect::<Vec<_>>()
                    },
                    "yolo": {"type": "boolean"},
                    "thresholds": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "cpu_warn_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "cpu_critical_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "memory_warn_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "memory_critical_percent": {"type": "number", "minimum": 0, "maximum": 100},
                            "encoder_ms_warn": {"type": "number", "minimum": 0},
                            "encoder_ms_critical": {"type": "number", "minimum": 0},
                            "render_ms_warn": {"type": "number", "minimum": 0},
                            "render_ms_critical": {"type": "number", "minimum": 0},
                            "write_lag_ms_warn": {"type": "number", "minimum": 0},
                            "write_lag_ms_critical": {"type": "number", "minimum": 0},
                            "dropped_frames_warn": {"type": "integer", "minimum": 0},
                            "dropped_frames_critical": {"type": "integer", "minimum": 0},
                            "audio_underruns_warn": {"type": "integer", "minimum": 0},
                            "audio_underruns_critical": {"type": "integer", "minimum": 0},
                            "window_frames": {"type": "integer", "minimum": 1},
                            "ring_capacity": {"type": "integer", "minimum": 0}
                        }
                    },
                    "cpu_warn_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "cpu_critical_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "memory_warn_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "memory_critical_percent": {"type": "number", "minimum": 0, "maximum": 100},
                    "encoder_ms_warn": {"type": "number", "minimum": 0},
                    "encoder_ms_critical": {"type": "number", "minimum": 0},
                    "render_ms_warn": {"type": "number", "minimum": 0},
                    "render_ms_critical": {"type": "number", "minimum": 0},
                    "write_lag_ms_warn": {"type": "number", "minimum": 0},
                    "write_lag_ms_critical": {"type": "number", "minimum": 0},
                    "dropped_frames_warn": {"type": "integer", "minimum": 0},
                    "dropped_frames_critical": {"type": "integer", "minimum": 0},
                    "audio_underruns_warn": {"type": "integer", "minimum": 0},
                    "audio_underruns_critical": {"type": "integer", "minimum": 0},
                    "window_frames": {"type": "integer", "minimum": 1},
                    "ring_capacity": {"type": "integer", "minimum": 0}
                });
}

#[inline(never)]
fn operation_tool_composition_outputs(entry: &mut V) {
    let integer = json!({"type":"integer","minimum":0});
    entry["inputSchema"]["additionalProperties"] = json!(false);
    entry["inputSchema"]["properties"] = json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":crate::composition_outputs::ACTIONS},
        "id":{"type":"string","minLength":1},
        "name":{"type":"string","minLength":1},
        "scene":{"type":"string"},
        "kind":{"type":"string","enum":["streaming","recording","preview"]},
        "target":{"type":"string","minLength":1},
        "workers":integer,
        "width":integer,
        "height":integer,
        "frame_rate":integer,
        "video_bitrate_kbps":integer,
        "audio_bitrate_kbps":integer,
        "sample_rate":integer,
        "buffer_frames":integer,
        "shared_preview":{"type":"string","enum":crate::composition_outputs::PREVIEW_SINKS},
        "shared_program":{"type":"string","minLength":1},
    });
}

static OPERATION_TOOL_SCHEMAS: &[(&str, fn(&mut V))] = &[
    ("capture_performance", operation_tool_capture_performance),
    ("audio_vibrato", operation_tool_audio_vibrato),
    ("autopilot", operation_tool_autopilot),
    ("network_delivery", operation_tool_network_delivery),
    ("memory_budget", operation_tool_memory_budget),
    ("library_catalog", operation_tool_library_catalog),
    ("library_search", operation_tool_library_search),
    (crate::actor_director_tag_search::NAME, operation_tool_actor_director_tag_search),
    ("media_metadata", operation_tool_media_metadata),
    ("workload_scheduler", operation_tool_workload_scheduler),
    ("accel_kernels", operation_tool_accel_kernels),
    ("legacy_intake", operation_tool_legacy_intake),
    ("radio_podcast", operation_tool_radio_podcast),
    ("crash_safe_recover", operation_tool_crash_safe_recover),
    ("recording_recovery_prompt", operation_tool_recording_recovery_prompt),
    ("radio_recorder", operation_tool_radio_recorder),
    ("radio_song_history", operation_tool_radio_song_history),
    ("podcast_manager", operation_tool_podcast_manager),
    ("per_app_audio", operation_tool_per_app_audio),
    ("game_capture", operation_tool_game_capture),
    ("output_projector", operation_tool_output_projector),
    ("restore_presets", operation_tool_restore_presets),
    ("layout_scaling", operation_tool_layout_scaling),
    ("studio_compositor", operation_tool_studio_compositor),
    ("scene_collections", operation_tool_scene_collections),
    ("scene_cut", operation_tool_scene_cut),
    ("intro_credits_markers", operation_tool_intro_credits_markers),
    ("beat_analysis", operation_tool_beat_analysis),
    ("vhs_calibration", operation_tool_vhs_calibration),
    ("vhs_restore", operation_tool_vhs_calibration),
    ("auto_reframe", operation_tool_auto_reframe),
    ("emboss_effect", operation_tool_emboss_effect),
    ("recording_pause", operation_tool_recording_pause),
    ("ab_compare", operation_tool_ab_compare),
    ("color_scopes", operation_tool_color_scopes),
    ("motion_tracking_masks", operation_tool_motion_tracking_masks),
    ("caption_burn_in", operation_tool_caption_burn_in),
    ("replay_gain_tagging", operation_tool_replay_gain_tagging),
    ("loudness_normalizer", operation_tool_loudness_normalizer),
    ("audio_declipping", operation_tool_audio_declipping),
    ("audio_phaser", operation_tool_audio_phaser),
    ("audio_reverb", operation_tool_audio_reverb),
    ("audio_dereverberation", operation_tool_audio_dereverberation),
    ("audio_stereo_widening", operation_tool_audio_stereo_widening),
    ("ircam_audio_import", operation_tool_ircam_audio_import),
    ("au_import", operation_tool_au_import),
    ("surround_upmix", operation_tool_surround_upmix),
    ("flanger_effect", operation_tool_flanger_effect),
    ("clip_color_match", operation_tool_clip_color_match),
    ("radio_hub", operation_tool_radio_hub),
    ("podcast_hub", operation_tool_podcast_hub),
    ("audiobook_hub", operation_tool_audiobook_hub),
    ("dlna", operation_tool_dlna),
    ("delivery_presets", operation_tool_delivery_presets),
    ("audio_track_splitter", operation_tool_audio_track_splitter),
    ("music_video_rip", operation_tool_music_video_rip),
    ("spectral_audio_editor", operation_tool_spectral_audio_editor),
    ("audio_fingerprint", operation_tool_audio_fingerprint),
    ("cd_rip", operation_tool_cd_rip),
    ("premiere_ingest", operation_tool_premiere_ingest),
    ("audials_autotag", operation_tool_audials_autotag),
    ("captions", operation_tool_captions),
    ("timecode_slate", operation_tool_timecode_slate),
    ("render_delay", operation_tool_render_delay),
    ("source_scroll", operation_tool_source_scroll),
    ("streaming_outputs", operation_tool_streaming_outputs),
    (crate::composition_outputs::NAME, operation_tool_composition_outputs),
    ("transport_rist", operation_tool_transport_rist),
    ("disc_mastering", operation_tool_disc_mastering),
    ("ad_breaks", operation_tool_ad_breaks),
    (crate::post_save_verification::OPERATION, operation_tool_crate_post_save_verification_operation),
    (crate::iso_archive::OPERATION, operation_tool_crate_iso_archive_operation),
    ("scheduled_completion_actions", operation_tool_scheduled_completion_actions),
    ("conversion_profiles", operation_tool_conversion_profiles),
    (crate::live_chapter_markers::OPERATION, operation_tool_crate_live_chapter_markers_operation),
    ("live_voice_chain", operation_tool_live_voice_chain),
    ("audio_loudness", operation_tool_audio_loudness),
    ("audio_mastering", operation_tool_audio_mastering),
    ("audio_route", operation_tool_audio_route),
    ("speech_boost", operation_tool_speech_boost),
    ("spoken_language", operation_tool_spoken_language),
    ("audio_ducking", operation_tool_audio_ducking),
    ("whep_studio", operation_tool_whep_studio),
    ("sdi_input", operation_tool_sdi_input),
    (crate::chroma_key::OPERATION, operation_tool_crate_chroma_key_operation),
    (crate::media_version_grouping::NAME, operation_tool_media_version_grouping),
    (crate::library_tag_naming::NAME, operation_tool_library_tag_naming),
    (crate::portable_device_transfer::NAME, operation_tool_portable_device_transfer),
    ("library_export", operation_tool_library_export),
    ("broadcast_capture", operation_tool_broadcast_capture),
    ("stream_health", operation_tool_stream_health),
    ("jpeg2000", operation_tool_jpeg2000),
];

pub(crate) fn operation_tool(name: &str, description: &str, defaults: &str) -> V {
    let mut entry = tool(name, &format!("{description}. Pass input as a JSON object or text. Defaults {defaults}"), "input?");
    if let Some(&(_, build)) = OPERATION_TOOL_SCHEMAS.iter().find(|&&(k, _)| k == name) {
        build(&mut entry);
    } else {
                entry["inputSchema"]["additionalProperties"] = json!(false);
                entry["inputSchema"]["properties"]["input"] = json!({"type":["object","string"]});
            }
    entry
}
impl App for Desktop {
    fn studio_socket(&self, socket: std::net::TcpStream, nonce: &str, pending: &[u8], live: &AtomicBool) -> R<()> {
        crate::studio_remote::serve(self, socket, nonce, pending, live)
    }
    fn remote_max_command_bytes(&self) -> u64 {
        self.remote_max_command_bytes.load(Ordering::Acquire)
    }
    fn studio_connection_limit(&self) -> Option<usize> {
        let configured = self.remote_max_connections.load(Ordering::Acquire);
        if configured == 0 || crate::memory_budget::shared_config().mode.is_yolo() {
            None
        } else {
            usize::try_from(configured).ok()
        }
    }
    fn name(&self) -> &str {
        "disc-library"
    }
    fn root(&self) -> PathBuf {
        home().join("mcp")
    }
    fn queue(&self) -> V {
        let jobs = self.jobs.lock().unwrap();
        V::Array(jobs.iter().map(|j| {
            let mut value = record(j);
            value["needs_review"] = json!(j.needs_review(&jobs));
            if let Some(done) = j.resolved_menu(&jobs) { value["resolved_by"] = json!(done.id); }
            value
        }).collect())
    }
    fn events(&self) -> V {
        self.studio.events()
    }
    fn endpoints(&self) -> [bool; 3] {
        match self.cfg.lock().unwrap().as_ref() {
            Some(cfg) => [cfg.mcp, cfg.extra.serve_acp, cfg.extra.serve_a2a],
            None => [false; 3],
        }
    }
    fn ai_answer(&self, goal: &str, context: &str, image: Option<&str>) -> R<String> {
        let never = AtomicBool::new(false);
        self.ai_answer_cancellable(goal, context, image, &never)
    }
    fn ai_answer_cancellable(
        &self,
        goal: &str,
        context: &str,
        image: Option<&str>,
        cancel: &AtomicBool,
    ) -> R<String> {
        let path = crate::ai_providers::config_path(&crate::queue::home());
        let registry = crate::ai_providers::Registry::read(&path)?;
        crate::ai_providers::answer_cancellable(&registry, Some(&path), goal, context, image, cancel)
    }
    fn tools(&self) -> Vec<V> {
        self.build_tools(true, None)
    }
    fn tools_for_command(&self, method: &str, args: &V) -> Vec<V> {
        let needs_devices = match method {
            "accelerator.select" => args
                .get("accelerator")
                .and_then(V::as_str)
                .is_some_and(|s| s.contains(':')),
            "set_configuration" | "start_conversion" | "request_upscale" => args
                .get("device")
                .and_then(V::as_str)
                .is_some_and(|s| s != "cpu"),
            _ => false,
        };
        self.build_tools(needs_devices, Some(method))
    }
    fn output(&self, id: &str) -> R<PathBuf> {
        let (id,index)=if let Some((parent,k))=id.rsplit_once("-p"){
            (parent,Some(k.parse::<usize>().map_err(|_|"Invalid program number")?))
        }else{(id,None)};
        let list = self.jobs.lock().unwrap();
        let j = list
            .iter()
            .find(|j| j.id == id && j.phase == "Saved")
            .ok_or("Job has no published output")?;
        let p = if let Some(i)=index{j.program_output(i)?}else{j.saved.clone()};
        let cfg = self
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        let settings=crate::library::Settings::load(Path::new(&cfg.dest));
        let resolved=p.canonicalize().s()?;
        if cfg.dest.is_empty() || !p.is_file()
            || !(settings.movies.canonicalize().is_ok_and(|d|resolved.starts_with(d))
                || settings.tv.canonicalize().is_ok_and(|d|resolved.starts_with(d)))
        {
            return Err("Output is outside the currently authorized movie folder".into());
        }
        Ok(p)
    }
    fn operation_error(&self, name: &str, request: &V, error: String) -> String {
        crate::engine_cli::operation_error(name, request, error)
    }
    fn dispatch_streaming(
        &self,
        k: &str,
        x: &V,
        cancel: &std::sync::atomic::AtomicBool,
        on_event: &mut dyn FnMut(&V) -> R<()>,
    ) -> R<V> {
        if k == crate::actor_director_tag_search::NAME {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::actor_director_tag_search::operation_streaming(
                &merged,
                &crate::engine_cli::library_catalog_config(),
                Some(cancel),
                &mut |event| {
                    let value = serde_json::to_value(event).map_err(|e| e.to_string())?;
                    on_event(&value)
                },
            );
        }
        let result = self.dispatch_cancellable(k, x, cancel)?;
        on_event(&json!({"event": "summary", "payload": result}))?;
        Ok(result)
    }
    fn dispatch_cancellable(
        &self,
        k: &str,
        x: &V,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> R<V> {
        if k == "scheduled_completion_actions" || (k == "conversion_profiles" && x.get("completion").is_some()) {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            if k == "conversion_profiles" {
                return crate::completion_actions::convert(&merged, &mut |_, _| Ok(()), &|| cancel.load(Ordering::Acquire));
            }
            return crate::completion_actions::operation(&merged, Some(cancel));
        }
        if k == "faded_color_restoration" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::faded_color_media::operation(&merged, Some(cancel));
        }
        if k == "keyframe_restoration" {
            return crate::engine_cli::operation_cancellable(k, &x.to_string(), cancel);
        }
        if k == "teleprompter_overlay" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::engine_cli::teleprompter_operation(&merged, Some(cancel));
        }
        if k == "audio_bitcrusher" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::engine_cli::bitcrusher_operation(&merged, Some(cancel));
        }
        if k == "replay_gain_tagging" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::replay_gain_tagging::operation(&merged, cancel);
        }
        if k == "audio_declipping" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::audio_declipping_media::operation(&merged, Some(cancel));
        }
        if k == "vc3_codec" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::vc3_codec::operation_with_cancel(&merged, Some(cancel));
        }
        if k == crate::media_version_grouping::NAME {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::media_version_grouping::operation(&merged, Some(cancel));
        }
        if k == crate::actor_director_tag_search::NAME {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::actor_director_tag_search::operation_cancellable(
                &merged,
                &crate::engine_cli::library_catalog_config(),
                cancel,
            );
        }
        if k == crate::portable_device_transfer::NAME {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            let raw = crate::portable_device_transfer::operation_json(
                &merged.to_string(),
                Some(cancel),
            )?;
            return serde_json::from_str(&raw)
                .map_err(|e| format!("portable_device_transfer response: {e}"));
        }
        if k == "teletext_subtitles" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::engine_cli::teletext_operation(&merged, cancel);
        }
        if k == "generation_loss_detection" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::generation_loss_operation::operation(&merged, cancel, &Default::default());
        }
        if k == "combing_detection" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::combing_video::operation(&merged, cancel, None);
        }
        if k == "audio_tremolo" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::tremolo_media::operation(&merged, cancel);
        }
        if k == "audio_phaser" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::audio_phaser::operation(&merged, cancel);
        }
        if k == "silence_splitting" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::silence_splitting::operation(&merged, Some(cancel));
        }
        if k == "audio_vibrato" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::vibrato::operation(&merged, Some(cancel));
        }
        if k == "watch_folder_auto_convert" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::watch_folder_convert_live::operation_with_stop(&merged, Some(cancel));
        }
        if k == crate::queue_completion_actions::OPERATION {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::queue_completion_actions::operation(&merged, Some(cancel));
        }
        if k == "audio_stereo_widening" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::stereo_media::operation(&merged, cancel);
        }
        if k == "ircam_audio_import" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::ircam_audio_import::operation(&merged, cancel);
        }
        if k == "bloom_effect" {
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::engine_cli::bloom_operation(&merged, cancel);
        }
        if k == "tiff_sequence_export" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::tiff_sequence::operation_with_cancel(&merged, Some(cancel));
        }
        if k == "tga_sequence_export" {
            crate::engine_cli::sync_memory_budget_settings()?;
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            return crate::tga_sequence::operation_with_cancel(&merged, Some(cancel));
        }
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        self.dispatch(k, x)
    }
    fn dispatch(&self, k: &str, x: &V) -> R<V> {
        if crate::settings_registry::OPERATIONS.iter().any(|op| op.0 == k) {
            // The network layer has removed the envelope. Resolve and validate
            // the same typed fields as the CLI before touching live state.
            let merged = crate::engine_cli::operation_fields(k, x, false)?;
            if k == "hotkey_macros" && x.get("source_path").is_none() && x.get("source").is_none() {
                let x = &merged;
                self.studio.refresh_settings()?;
                if x.get("bindings").is_none()
                    && x.get("profile").is_none()
                    && x.get("shortcut").is_none()
                {
                    let has_loaded_profile = self.studio.lock().hotkeys.is_some();
                    if has_loaded_profile {
                        let stroke = crate::hotkey_macros::KeyStroke::parse(
                            x["stroke"].as_str().ok_or("Provide a stroke")?,
                        )?;
                        let pressed = x["pressed"].as_bool().unwrap_or(true);
                        return self.studio.dispatch_key_event(
                            &crate::hotkey_macros::KeyEvent { pressed, stroke },
                            x,
                        );
                    }
                }
                if let Some(focused) = x.get("focused").and_then(V::as_bool) {
                    let focus_policy = self
                        .studio
                        .lock()
                        .limits
                        .get_text("hotkeys.focus_policy")
                        .unwrap_or_else(|_| "always".to_owned());
                    let allowed = match focus_policy.as_str() {
                        "focused" => focused,
                        "unfocused" => !focused,
                        _ => true,
                    };
                    if !allowed {
                        return Ok(json!({
                            "matched": false,
                            "focus_blocked": true,
                            "blocked_by_focus_policy": true,
                            "focus_policy": focus_policy,
                            "actions_run": 0,
                            "results": [],
                        }));
                    }
                }
                let actions = self.studio.run_atomic_sequence(|created_files| {
                    crate::dispatch_shortcut(x, |operation| {
                        let result = self.studio.execute_expanded_action(operation, x)?;
                        if let Some(saved) = result.get("saved").and_then(V::as_str) {
                            created_files.push(PathBuf::from(saved));
                        }
                        Ok(result)
                    })
                })?;
                return Ok(json!({"matched":!actions.is_empty(),"actions_run":actions.len(),"results":actions}));
            }
            if k == "capture_studio_widgets" {
                self.studio.refresh_settings()?;
                let live = self.studio.live_runtime_state();
                let playbooks = self.studio.playbook_stems();
                let mut result = crate::capture_studio_widgets::operation_with_live(
                    &merged,
                    live,
                    &playbooks,
                )?;
                let sync = self.studio.sync_widget_studio(&result)?;
                let after = self.studio.live_runtime_state();
                // Rebuild tallies against actual post-apply live studio state.
                if let Ok((mut studio_state, mut pad_state)) =
                    crate::capture_studio_widgets::states_from_document(&result)
                {
                    studio_state.sync_live_state(
                        after.recording,
                        after.streaming,
                        after.retained_packets,
                        after.retained_bytes,
                    );
                    crate::capture_studio_widgets::sync_tallies(
                        &studio_state,
                        &mut pad_state,
                    );
                    result["state"] = json!({
                        crate::capture_studio_widgets::CAPTURE_STUDIO_WIDGET: studio_state.to_state(),
                        crate::capture_studio_widgets::STREAM_DECK_PAD_WIDGET: pad_state.to_state(),
                    });
                }
                result["live"] = json!({
                    "recording": after.recording,
                    "streaming": after.streaming,
                    "retained_packets": after.retained_packets,
                    "retained_bytes": after.retained_bytes,
                });
                result["studio_sync"] = sync;
                crate::engine_cli::persist_capture_studio_result(&result)?;
                let refreshed_cfg = Config::load();
                *self.cfg.lock().unwrap() = Some(refreshed_cfg.clone());
                *self.changed.lock().unwrap() = Some(refreshed_cfg);
                return Ok(result);
            }
            if k == "streaming_outputs" {
                self.studio.refresh_settings()?;
                let result = crate::engine_cli::streaming_outputs_operation_with_studio(
                    &merged,
                    Some(&self.studio),
                )?;
                self.studio.refresh_settings()?;
                return Ok(result);
            }
            if k == "midi_control" {
                self.studio.refresh_settings()?;
                let result = crate::engine_cli::midi_control_operation_with_studio(
                    &merged,
                    Some(&self.studio),
                )?;
                self.studio.refresh_settings()?;
                return Ok(result);
            }
            if k == "scene_collections" {
                self.studio.refresh_settings()?;
                let result = crate::engine_cli::run_operation(k, merged, x, None)?;
                if matches!(
                    result["action"].as_str().unwrap_or_default(),
                    "switch"
                        | "create"
                        | "import"
                        | "delete"
                        | "rename"
                        | "relink"
                        | "profiles_apply"
                        | "profiles_switch"
                        | "profiles_rename"
                        | "profiles_delete"
                ) {
                    self.studio.refresh_settings()?;
                    self.studio.sync_studio_settings()?;
                    if result["action"] == "switch" {
                        self.studio.reload_scenes_from_disk()?;
                    }
                }
                return Ok(result);
            }
            if k == "caption_burn_in" {
                return crate::engine_cli::run_operation_in_server(k, merged, x, None);
            }
            let out = crate::engine_cli::run_operation(k, merged, x, None)?;
            if k == "memory_budget" {
                if x.get("action").and_then(V::as_str) == Some("configure") && x.get("mode").is_some() {
                    self.studio.clear_replay_mode_override();
                }
                self.studio.refresh_settings()?;
            }
            if k == "restore_presets"
                && out.get("default_preset_reset").and_then(V::as_bool) == Some(true)
            {
                self.studio.refresh_settings()?;
            }
            return Ok(out);
        }
        if k.starts_with("studio_")
            || matches!(
                k,
                "capture_start"
                    | "stream_start"
                    | "stream_stop"
                    | "capture_stop"
                    | "capture_pause"
                    | "capture_resume"
                    | "scene_switch"
                    | "studio_transition"
                    | "scene_new"
                    | "source_switch"
                    | "audio_mute"
                    | "audio_solo"
                    | "audio_gain"
                    | "audio_balance"
                    | "audio_mono_downmix"
                    | "audio_sync_offset"
                    | "audio_source_mix"
                    | "encode_profile"
                    | "replay_save"
                    | "tray_replay"
                    | "playbook_run"
                    | "playbook_list"
                    | "hotkey_profile_load"
                    | "macro_run"
                    | "scene_observe"
                    | "set_mode"
                    | "settings_get"
                    | "settings_set"
                    | "settings.get"
                    | "settings.set"
                    | "recover_recording"
            )
        {
            self.studio.refresh_settings()?;
        }
        let mut c = self
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        match k {
            "accelerator.probe" | "accelerator.select" | "accelerator.bench" | "accelerator.decode" => {
                crate::engine_cli::sync_memory_budget_settings()?;
                crate::frame_bench::rpc(k, x)
            }
            "settings.describe" | "settings_describe" => {
                crate::engine_cli::settings_rpc("settings.describe", x)
            }
            "settings.get" => crate::engine_cli::settings_rpc(k, x),
            "settings.set" => {
                let key = x.get("key").and_then(V::as_str);
                let changing_encode_device = key == Some("enc.device");
                if changing_encode_device && self.jobs.lock().unwrap().iter().any(Job::active) {
                    return Err("Settings unlock when all jobs finish or stop.".into());
                }
                let changing_camera = key.is_some_and(|k| k.starts_with("output.virtual_camera_"));
                let previous_reg = if changing_camera {
                    Some(crate::engine_cli::runtime_settings()?)
                } else {
                    None
                };
                let result = crate::engine_cli::settings_rpc(k, x)?;
                if key == Some("studio.remote_max_connections") {
                    let limit = crate::engine_cli::runtime_settings()?
                        .get_int("studio.remote_max_connections").map_err(|e| e.to_string())?;
                    self.remote_max_connections.store(limit as u64, Ordering::Release);
                }
                if key == Some("studio.remote_max_command_bytes") {
                    let limit = crate::engine_cli::runtime_settings()?
                        .get_int("studio.remote_max_command_bytes").map_err(|e| e.to_string())?;
                    self.remote_max_command_bytes.store(limit as u64, Ordering::Release);
                }
                if key == Some("memory_budget.mode") {
                    self.studio.clear_replay_mode_override();
                }
                if changing_camera {
                    let apply_res = self
                        .studio
                        .refresh_settings()
                        .and_then(|()| self.studio.configure_camera());
                    if let Err(err) = apply_res {
                        if let Some(prev) = previous_reg {
                            let _ = crate::engine_cli::save_runtime_settings_and_encode_device(
                                &prev, None,
                            );
                        }
                        let _ = self.studio.refresh_settings();
                        let _ = self.studio.configure_camera();
                        return Err(err);
                    }
                    return Ok(result);
                }
                self.studio.refresh_settings()?;
                if changing_encode_device {
                    if let Some(device) = result.get("value").and_then(V::as_str) {
                        let mut guard = self.cfg.lock().unwrap();
                        if let Some(cfg) = guard.as_mut() {
                            cfg.device = device.to_owned();
                            *self.changed.lock().unwrap() = Some(cfg.clone());
                        }
                    }
                }
                if let Some(key) = x.get("key").and_then(V::as_str) {
                    if key.starts_with("capture.ad_skip_") || key.starts_with("ad_breaks.") {
                        if let Ok(reg) = crate::engine_cli::runtime_settings() {
                            self.studio.update_live_ad_skip_debounce(&reg);
                        }
                    }
                    if crate::engine_cli::is_daemon_endpoint_setting(key) {
                        let refreshed = Config::load();
                        let mut guard = self.cfg.lock().unwrap();
                        if let Some(cfg) = guard.as_mut() {
                            cfg.mcp = refreshed.mcp;
                            cfg.extra.serve_acp = refreshed.extra.serve_acp;
                            cfg.extra.serve_a2a = refreshed.extra.serve_a2a;
                            cfg.share = refreshed.share;
                            cfg.advertise = refreshed.advertise;
                            cfg.extra.serve_port = refreshed.extra.serve_port;
                            *self.changed.lock().unwrap() = Some(cfg.clone());
                        }
                    }
                }
                self.studio.refresh_settings()?;
                Ok(result)
            }
            "denoise_grain.process" => denoise_frame(x),
            "studio_layer_add" => {
                let kind_str = field(x, "kind")?;
                let kind = crate::screen_capture::studio::sources::SourceKind::parse(kind_str)
                    .ok_or_else(|| format!("Unknown studio source kind '{kind_str}'"))?;
                let name = x["name"].as_str().unwrap_or(kind.name()).trim().to_owned();
                let source_id = x["id"].as_str().unwrap_or(kind.name()).trim().to_owned();
                let mut st = self.studio.lock();
                let scenes = st.scene_set_mut()?;
                let scene = scenes.active_scene_mut().ok_or("No active scene")?;
                let (cw, ch) = (scene.width, scene.height);
                scene.layers.push(crate::screen_capture::studio::scene::Layer::full_canvas(
                    if name.is_empty() { kind.name() } else { &name },
                    crate::screen_capture::studio::scene::SourceSpec {
                        kind,
                        id: if source_id.is_empty() { kind.name().to_owned() } else { source_id.clone() },
                    },
                    cw,
                    ch,
                ));
                let count = scene.layers.len();
                scenes.save()?;
                Ok(json!({ "added": name, "kind": kind.name(), "id": source_id, "layer_count": count }))
            }
            "studio_layer_remove" => {
                let idx = x["index"].as_u64().ok_or("Missing layer index")? as usize;
                let mut st = self.studio.lock();
                let scenes = st.scene_set_mut()?;
                let scene = scenes.active_scene_mut().ok_or("No active scene")?;
                if idx >= scene.layers.len() {
                    return Err("Layer index out of range".into());
                }
                scene.layers.remove(idx);
                let count = scene.layers.len();
                scenes.save()?;
                Ok(json!({ "removed": idx, "layer_count": count }))
            }
            "radio_schedule" => {
                let lib_root = x["library_root"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(home);
                let action = x["action"].as_str().unwrap_or("list");
                let mut sched = disc_library::radio_podcast::RecordingSchedule::load_from_library(&lib_root);
                match action {
                    "add" => {
                        let url = field(x, "station_url")?;
                        let name = x["station_name"].as_str().unwrap_or(url);
                        let start = x["start_epoch_secs"].as_u64().unwrap_or(0);
                        let duration = x["duration_secs"].as_u64().unwrap_or(60);
                        let rec = disc_library::radio_podcast::ScheduleRecurrence::parse(
                            x["recurrence"].as_str().unwrap_or("once"),
                        );
                        let entry = sched.add(name, url, start, duration, rec, true);
                        sched.save_to_library(&lib_root)?;
                        Ok(json!({ "added": entry, "total": sched.entries.len() }))
                    }
                    "remove" => {
                        let id = field(x, "id")?;
                        let removed = sched.remove(id);
                        sched.save_to_library(&lib_root)?;
                        Ok(json!({ "removed": removed, "total": sched.entries.len() }))
                    }
                    _ => Ok(json!({ "count": sched.entries.len(), "entries": sched.entries })),
                }
            }
            "disc_programs"=>{
                let job=self.jobs.lock().unwrap().iter().find(|j|j.id==x["job_id"]).cloned().ok_or("Unknown job")?;
                job.disc_programs()
            }
            "dvd_recovery_info"=>{
                let job=self.jobs.lock().unwrap().iter().find(|j|j.id==x["job_id"]).cloned().ok_or("Unknown job")?;
                job.recovery_info()
            }
            "disc_reliability" => crate::reliability::summary(),
            "movie_queue" => {
                let jobs = self.jobs.lock().unwrap();
                let active = jobs.iter().filter(|j| j.active()).count();
                let saved = jobs.iter().filter(|j| j.phase == "Saved").count();
                Ok(
                    json!({"summary":format!("Active {active}, saved {saved}"),"active":active,"saved":saved,"pending":jobs.iter().filter(|j|j.phase=="Waiting"&&!j.remote_id.is_empty()).map(|j|&j.remote_id).collect::<Vec<_>>()}),
                )
            }
            "list_drives" => Ok(
                json!({"drives":disc::drives().into_iter().map(|d|json!({"drive_id":d.root,"kind":d.kind,"title":crate::queue::lookup(&d.label)})).collect::<Vec<_>>()}),
            ),
            "scan_disc" => {
                let d = drive(x)?;
                let list = disc::scan(&d.root)?;
                Ok(
                    json!({"title":crate::queue::lookup(&d.label),"review":disc::review(&list),"features":list.iter().enumerate().map(|(n,t)|json!({"number":n+1,"label":t.label,"seconds":t.secs,"bytes":t.len(),"manual":t.manual,"aspect":t.edition.as_ref().map(|e|e.aspect())})).collect::<Vec<_>>()}),
                )
            }
            "get_configuration" => {
                if home().join("settings").is_file() {
                    c.device = Config::load().device;
                }
                let mut v = settings(&c);
                v["devices"] = V::Array(crate::accelerator::devices());
                v["settings_locked"] = json!(self.jobs.lock().unwrap().iter().any(Job::active));
                if let Ok(reg) = crate::engine_cli::runtime_settings() {
                    v["capture_mode"] = json!(reg.mode().key());
                    v["workspace_layout"] = json!(reg.get_text("pro.layout").unwrap_or_else(|_| "broadcast".into()));
                }
                Ok(v)
            }
            "set_configuration" => {
                let jobs = self.jobs.lock().unwrap();
                if jobs.iter().any(Job::active) {
                    return Err("Settings unlock when all jobs finish or stop.".into());
                }
                if let Some(cm) = x["capture_mode"].as_str().filter(|s| !s.trim().is_empty()) {
                    self.studio.refresh_settings()?;
                    self.studio.set_mode(cm)?;
                }
                let mut guard = self.cfg.lock().unwrap();
                let mut c = guard.clone().ok_or("No settings")?;
                c.extra = Config::load().extra;
                change(&mut c, x)?;
                crate::queue::save(&home().join("settings"), &c.data())?;
                *guard = Some(c.clone());
                *self.changed.lock().unwrap() = Some(c.clone());
                let mut v = settings(&c);
                if let Ok(reg) = crate::engine_cli::runtime_settings() {
                    v["capture_mode"] = json!(reg.mode().key());
                    v["workspace_layout"] =
                        json!(reg.get_text("pro.layout").unwrap_or_else(|_| "broadcast".into()));
                }
                Ok(v)
            }
            "studio_set_mode" | "set_mode" => {
                let mode = field(x, "mode")?;
                let res = self.studio.set_mode(mode)?;
                let refreshed = Config::load();
                *self.cfg.lock().unwrap() = Some(refreshed.clone());
                *self.changed.lock().unwrap() = Some(refreshed);
                Ok(res)
            }
            "settings_get" => {
                let key = field(x, "key")?;
                let mut reg = crate::engine_cli::runtime_settings()?;
                if key == "enc.device" {
                    crate::engine_cli::sync_encode_device_from_settings(&mut reg);
                } else if crate::engine_cli::is_daemon_endpoint_setting(key) {
                    crate::engine_cli::sync_daemon_endpoints_from_settings(&mut reg);
                } else if matches!(
                    key,
                    "accelerator"
                        | "accelerator_tile"
                        | "accelerator_halo"
                        | "accelerator_budget_ms"
                        | "denoise_grain.mode"
                        | "media_recovery.folders"
                        | "media_recovery.search_depth"
                        | "media_recovery.verify_digest"
                        | "media_recovery.max_matches"
                        | "media_recovery.workers"
                ) {
                    crate::engine_cli::picture_settings(&mut reg, Some(key))?;
                }
                let desc = reg
                    .descriptor(key)
                    .ok_or_else(|| format!("Unknown setting key '{key}'"))?;
                let (val, origin) = reg.get_with_origin(key).map_err(|e| e.to_string())?;
                if crate::settings_registry::OPERATIONS.iter().any(|op| op.0 == key) {
                    let raw = reg.get_text(key).map_err(|e| e.to_string())?;
                    crate::engine_cli::operation_defaults(key, &raw).map_err(|e| {
                        let prefix = format!("{key}: ");
                        let clean = e.strip_prefix(&prefix).unwrap_or(&e);
                        format!("studio.json: {key}: {clean}")
                    })?;
                }
                let rendered_value = if desc.key == "streaming_outputs" {
                    val.as_text()
                        .map(|text| V::String(crate::streaming_outputs::sanitize_state_text(text)))
                        .unwrap_or_else(|| val.to_json())
                } else if desc.key == "library.credits.sources_json" {
                    val.as_text()
                        .map(|text| {
                            V::String(
                                disc_library::actor_director_search_core::sanitize_sources_json(
                                    text,
                                ),
                            )
                        })
                        .unwrap_or_else(|| val.to_json())
                } else {
                    val.to_json()
                };
                let effective_default = reg
                    .effective_default(desc.key)
                    .unwrap_or_else(|| desc.default.clone());
                let mut payload = json!({
                    "key": desc.key,
                    "label": desc.label,
                    "category": crate::settings_registry::setting_category(desc.key),
                    "mode": reg.mode().key(),
                    "origin": format!("{origin:?}"),
                    "default": effective_default.to_json(),
                    "value": rendered_value,
                });
                if let Some(notice) = reg.container_notice(desc.key) {
                    if let Some(map) = payload.as_object_mut() {
                        map.insert("notice".to_owned(), V::String(notice.to_owned()));
                    }
                }
                Ok(payload)
            }
            "settings_set" => {
                let key = field(x, "key")?;
                let raw_json = x
                    .get("value")
                    .ok_or_else(|| "Provide a value".to_owned())?;
                if key == crate::settings_registry::MODE_KEY {
                    let mode_str = raw_json
                        .as_str()
                        .ok_or_else(|| format!("Setting '{key}' expects text"))?;
                    let res = self.studio.set_mode(mode_str)?;
                    let refreshed = Config::load();
                    *self.cfg.lock().unwrap() = Some(refreshed.clone());
                    *self.changed.lock().unwrap() = Some(refreshed);
                    return Ok(json!({
                        "key": key,
                        "value": res["mode"],
                        "mode": res["mode"],
                        "container": res["container"],
                    }));
                }
                let changing_encode_device = key == "enc.device";
                if changing_encode_device && self.jobs.lock().unwrap().iter().any(Job::active) {
                    return Err("Settings unlock when all jobs finish or stop.".into());
                }
                let changing_camera = key.starts_with("output.virtual_camera_");
                let mut reg = crate::engine_cli::runtime_settings()?;
                let previous_reg = changing_camera.then(|| reg.clone());
                if crate::capture_select::is_capture_setting_key(key) {
                    reg = crate::capture_select::apply_capture_updates_live(
                        &reg,
                        &[(
                            key,
                            match raw_json {
                                V::String(s) => s.clone(),
                                V::Bool(b) => b.to_string(),
                                V::Number(n) => n.to_string(),
                                _ => {
                                    return Err(
                                        "Provide a string, boolean or numeric value".into()
                                    )
                                }
                            }
                            .as_str(),
                        )],
                        crate::settings_registry::Origin::UserOverride,
                    )?;
                } else {
                let desc = reg
                    .descriptor(key)
                    .ok_or_else(|| format!("Unknown setting key '{key}'"))?;
                let operation_object = raw_json.is_object()
                    && crate::settings_registry::OPERATIONS.iter().any(|op| op.0 == key);
                let parsed = if operation_object {
                    crate::settings_registry::SettingValue::Text(raw_json.to_string())
                } else if k == "settings.set" {
                    crate::settings_registry::SettingValue::from_json(raw_json, desc.kind)
                        .map_err(|e| e.to_string())?
                } else {
                    match desc.kind {
                        crate::settings_registry::ValueType::Text => match raw_json {
                            V::String(s) => {
                                crate::settings_registry::SettingValue::Text(s.clone())
                            }
                            _ => return Err(format!("Setting '{key}' expects text")),
                        },
                        crate::settings_registry::ValueType::Bool => match raw_json {
                            V::Bool(b) => crate::settings_registry::SettingValue::Bool(*b),
                            V::String(s) => match s.trim() {
                                "true" | "1" | "on" | "yes" => {
                                    crate::settings_registry::SettingValue::Bool(true)
                                }
                                "false" | "0" | "off" | "no" => {
                                    crate::settings_registry::SettingValue::Bool(false)
                                }
                                _ => {
                                    return Err(format!("Setting '{key}' expects true or false"));
                                }
                            },
                            _ => return Err(format!("Setting '{key}' expects true or false")),
                        },
                        crate::settings_registry::ValueType::Int => match raw_json {
                            V::Number(n) => {
                                let v = n.as_i64().ok_or_else(|| {
                                    format!("Setting '{key}' expects an integer")
                                })?;
                                crate::settings_registry::SettingValue::Int(i128::from(v))
                            }
                            V::String(s) => {
                                let v = s.trim().parse::<i64>().map_err(|_| {
                                    format!("Setting '{key}' expects an integer")
                                })?;
                                crate::settings_registry::SettingValue::Int(i128::from(v))
                            }
                            _ => return Err(format!("Setting '{key}' expects an integer")),
                        },
                        crate::settings_registry::ValueType::Float => match raw_json {
                            V::Number(n) => {
                                let f = n
                                    .as_f64()
                                    .filter(|v| v.is_finite())
                                    .ok_or_else(|| format!("Setting '{key}' expects a number"))?;
                                crate::settings_registry::SettingValue::Float(f)
                            }
                            V::String(s) => {
                                let f = s
                                    .trim()
                                    .parse::<f64>()
                                    .ok()
                                    .filter(|v| v.is_finite())
                                    .ok_or_else(|| format!("Setting '{key}' expects a number"))?;
                                crate::settings_registry::SettingValue::Float(f)
                            }
                            _ => return Err(format!("Setting '{key}' expects a number")),
                        },
                    }
                };
                if desc.kind == crate::settings_registry::ValueType::Text && key == "pipeline.steps" {
                    if let Some(raw) = parsed.as_text() {
                        crate::planner::pipeline_steps(Some(raw))?;
                    }
                }
                if crate::settings_registry::OPERATIONS.iter().any(|op| op.0 == key) {
                    let raw = parsed
                        .as_text()
                        .ok_or_else(|| format!("Setting '{key}' expects text"))?;
                    crate::engine_cli::validate_operation_defaults(key, raw)?;
                }
                crate::engine_cli::validate_dotted_operation_setting(key, &parsed)?;
                let raw_device = raw_json.as_str().unwrap_or("");
                if changing_encode_device
                    && !matches!(raw_device, "cpu" | "auto")
                    && crate::settings_registry::is_valid_compute_device_id(raw_device)
                {
                    reg.set_compute_devices(crate::engine_cli::compute_device_inventory_for(raw_device));
                }
                reg.set_user(key, parsed).map_err(|e| e.to_string())?;
                }
                if changing_camera {
                    self.studio.validate_camera_settings(&reg, None)?;
                }
                let (applied, _) = reg.get_with_origin(key).map_err(|e| e.to_string())?;
                if matches!(
                    key,
                    "accelerator"
                        | "accelerator_tile"
                        | "accelerator_halo"
                        | "accelerator_budget_ms"
                ) {
                    let text_val = match &applied {
                        crate::settings_registry::SettingValue::Text(s) => s.trim().to_owned(),
                        crate::settings_registry::SettingValue::Int(n) => n.to_string(),
                        crate::settings_registry::SettingValue::Float(f) => f.to_string(),
                        crate::settings_registry::SettingValue::Bool(b) => b.to_string(),
                    };
                    crate::overrides::save_accelerator_setting(&format!("adv.{key}"), &text_val)?;
                    if key == "accelerator" {
                        crate::overrides::remove_cli_override("accelerator");
                    }
                    let persisted = crate::overrides::load_extra_settings();
                    crate::accelerator::configure_from_settings(
                        &persisted.accelerator,
                        persisted.accelerator_tile,
                        persisted.accelerator_halo,
                        persisted.accelerator_budget_ms,
                    )?;
                    let mut guard = self.cfg.lock().unwrap();
                    if let Some(cfg) = guard.as_mut() {
                        cfg.extra.accelerator = persisted.accelerator.clone();
                        cfg.extra.accelerator_tile = persisted.accelerator_tile;
                        cfg.extra.accelerator_halo = persisted.accelerator_halo;
                        cfg.extra.accelerator_budget_ms = persisted.accelerator_budget_ms;
                        *self.changed.lock().unwrap() = Some(cfg.clone());
                    }
                    return Ok(json!({
                        "key": key,
                        "value": applied.to_json(),
                        "origin": "UserOverride",
                        "mode": reg.mode().key(),
                    }));
                }
                if key == "denoise_grain.mode" {
                    let mode = applied
                        .as_text()
                        .ok_or_else(|| "Expected grain mode".to_owned())?;
                    crate::overrides::save_grain_mode(mode)?;
                    let mut guard = self.cfg.lock().unwrap();
                    if let Some(cfg) = guard.as_mut() {
                        cfg.extra.denoise_grain_mode = mode.to_owned();
                        *self.changed.lock().unwrap() = Some(cfg.clone());
                    }
                    return Ok(json!({
                        "key": key,
                        "value": applied.to_json(),
                        "origin": "UserOverride",
                        "mode": reg.mode().key(),
                    }));
                }
                if matches!(
                    key,
                    "media_recovery.folders"
                        | "media_recovery.search_depth"
                        | "media_recovery.verify_digest"
                        | "media_recovery.max_matches"
                        | "media_recovery.workers"
                ) {
                    let text_val = match &applied {
                        crate::settings_registry::SettingValue::Text(s) => s.trim().to_owned(),
                        crate::settings_registry::SettingValue::Int(n) => n.to_string(),
                        crate::settings_registry::SettingValue::Float(f) => f.to_string(),
                        crate::settings_registry::SettingValue::Bool(b) => b.to_string(),
                    };
                    crate::overrides::save_accelerator_setting(
                        &format!("adv.{}", key.replace('.', "_")),
                        &text_val,
                    )?;
                    let persisted = crate::overrides::load_extra_settings();
                    let mut guard = self.cfg.lock().unwrap();
                    if let Some(cfg) = guard.as_mut() {
                        cfg.extra.recovery_folders = persisted.recovery_folders.clone();
                        cfg.extra.recovery_search_depth = persisted.recovery_search_depth;
                        cfg.extra.recovery_verify_digest = persisted.recovery_verify_digest;
                        cfg.extra.recovery_max_matches = persisted.recovery_max_matches;
                        cfg.extra.recovery_workers = persisted.recovery_workers;
                        *self.changed.lock().unwrap() = Some(cfg.clone());
                    }
                    return Ok(json!({
                        "key": key,
                        "value": applied.to_json(),
                        "origin": "UserOverride",
                        "mode": reg.mode().key(),
                    }));
                }
                let encode_device = changing_encode_device
                    .then(|| applied.as_text())
                    .flatten();
                crate::engine_cli::save_runtime_settings_and_encode_device(&reg, encode_device)?;
                if key == "streaming_outputs" {
                    if let Some(raw) = applied.as_text() {
                        crate::engine_cli::prune_streaming_outputs_secrets_for_text(raw)?;
                    }
                } else if key == "library.credits.sources_json" {
                    if let Some(raw) = applied.as_text() {
                        let _ = crate::engine_cli::prune_metadata_credentials_for_sources_json(raw);
                    }
                }
                if let Some(device) = encode_device {
                    let mut guard = self.cfg.lock().unwrap();
                    if let Some(cfg) = guard.as_mut() {
                        cfg.device = device.to_owned();
                        *self.changed.lock().unwrap() = Some(cfg.clone());
                    }
                }
                if crate::engine_cli::is_daemon_endpoint_setting(key) {
                    crate::engine_cli::save_daemon_setting_to_config(key, &applied)?;
                    let refreshed = Config::load();
                    let mut guard = self.cfg.lock().unwrap();
                    if let Some(cfg) = guard.as_mut() {
                        cfg.mcp = refreshed.mcp;
                        cfg.extra.serve_acp = refreshed.extra.serve_acp;
                        cfg.extra.serve_a2a = refreshed.extra.serve_a2a;
                        cfg.share = refreshed.share;
                        cfg.advertise = refreshed.advertise;
                        cfg.extra.serve_port = refreshed.extra.serve_port;
                        *self.changed.lock().unwrap() = Some(cfg.clone());
                    }
                }
                if key == "memory_budget.mode" {
                    crate::overrides::remove_cli_override("memory_budget_mode");
                }
                if key == "output.container" {
                    crate::overrides::remove_cli_override("capture_container");
                }
                if key == "compute.parallel_encodes" {
                    crate::overrides::remove_cli_override("parallel_encodes");
                }
                if key == "compute.io_chunk_bytes" {
                    crate::overrides::remove_cli_override("io_chunk_bytes");
                }
                if key == "stream.max_fanout_frames" {
                    crate::overrides::remove_cli_override("stream_max_fanout_frames");
                } else if key == "stream.max_buffer_frames" {
                    crate::overrides::remove_cli_override("stream_max_buffer_frames");
                }
                if key.starts_with("memory_budget.")
                    || matches!(key, "compute.parallel_encodes" | "compute.io_chunk_bytes")
                {
                    crate::engine_cli::sync_memory_budget_settings()?;
                    if key == "memory_budget.mode" {
                        self.studio.clear_replay_mode_override();
                    }
                }
                if key.starts_with("hardware_decode.") {
                    let cli_key = match key {
                        "hardware_decode.enabled" => Some("hardware_decode_enabled"),
                        "hardware_decode.av1_enabled" => Some("hardware_decode_av1_enabled"),
                        "hardware_decode.av1_verify_window_frames" => {
                            Some("hardware_decode_av1_verify_window_frames")
                        }
                        "hardware_decode.av1_verify_max_plane_mae" => {
                            Some("hardware_decode_av1_verify_max_plane_mae")
                        }
                        _ => None,
                    };
                    if let Some(cli_key) = cli_key {
                        crate::overrides::remove_cli_override(cli_key);
                    }
                    crate::engine_cli::sync_hardware_decode_settings()?;
                }
                if changing_camera {
                    let apply_res = self
                        .studio
                        .refresh_settings()
                        .and_then(|()| self.studio.configure_camera());
                    if let Err(err) = apply_res {
                        if let Some(prev) = previous_reg {
                            let _ = crate::engine_cli::save_runtime_settings_and_encode_device(
                                &prev, None,
                            );
                        }
                        let _ = self.studio.refresh_settings();
                        let _ = self.studio.configure_camera();
                        return Err(err);
                    }
                } else {
                    self.studio.refresh_settings()?;
                    if key == "studio.remote_max_connections" {
                        let limit = reg.get_int(key).map_err(|e| e.to_string())?;
                        self.remote_max_connections.store(limit as u64, Ordering::Release);
                    }
                    if key == "studio.remote_max_command_bytes" {
                        let max_cmd = reg
                            .get_int("studio.remote_max_command_bytes")
                            .unwrap_or(crate::studio_remote::DEFAULT_MAX_COMMAND_BYTES as i64)
                            .max(0) as u64;
                        self.remote_max_command_bytes
                            .store(max_cmd, Ordering::Release);
                    }
                }
                if key.starts_with("capture.ad_skip_") || key.starts_with("ad_breaks.") {
                    self.studio.update_live_ad_skip_debounce(&reg);
                }
                if matches!(key, "replay.retention_ms" | "replay.retention_seconds") {
                    let (retention_ms, _) = configured_replay_retention_ms(&reg)?;
                    self.studio.set_replay_retention_ms(retention_ms)?;
                } else if key == "replay.budget_bytes" {
                    let (budget_bytes, _) = configured_replay_budget_bytes(&reg)?;
                    self.studio.set_replay_budget_bytes(budget_bytes)?;
                }
                let refreshed = crate::engine_cli::runtime_settings()?;
                let (applied, origin) = refreshed.get_with_origin(key).map_err(|e| e.to_string())?;
                let rendered_value = if key == "streaming_outputs" {
                    applied
                        .as_text()
                        .map(|text| V::String(crate::streaming_outputs::sanitize_state_text(text)))
                        .unwrap_or_else(|| applied.to_json())
                } else if key == "library.credits.sources_json" {
                    applied
                        .as_text()
                        .map(|text| {
                            V::String(
                                disc_library::actor_director_search_core::sanitize_sources_json(
                                    text,
                                ),
                            )
                        })
                        .unwrap_or_else(|| applied.to_json())
                } else {
                    applied.to_json()
                };
                let mut response = json!({
                    "key": key,
                    "value": rendered_value,
                    "origin": format!("{origin:?}"),
                    "mode": refreshed.mode().key(),
                });
                if let Some(notice) = refreshed.container_notice(key) {
                    if let Some(map) = response.as_object_mut() {
                        map.insert("notice".to_owned(), V::String(notice.to_owned()));
                    }
                }
                Ok(response)
            }
            "discover_services" => net::discover(),
            "plan_dvd_restoration" => crate::planner::local_plan(x),
            "probe_worker" => net::Client::load(&home().join("worker.peer"))?.negotiate(),
            "list_upscalers" => Ok(
                json!({"devices":crate::accelerator::devices(),"local":["standard","adaptive"],"dvd_only":["queen"],"paired":home().join("worker.peer").is_file(),"exchange_configured":!c.ai.is_empty()&&c.ai!="@paired","check_availability":"probe_worker"}),
            ),
            "get_movie_info" => inspect(&net::input(&self.root(), field(x, "upload_id")?)?),
            "validate_output" => inspect(&self.output(field(x, "job_id")?)?),
            "pause_job" | "resume_job" | "cancel_job" => {
                let jobs = self.jobs.lock().unwrap();
                let j = jobs
                    .iter()
                    .find(|j| j.id == x["job_id"] && j.active())
                    .ok_or("No active job with this ID")?;
                j.control(k=="cancel_job",k=="pause_job")?;
                Ok(record(j))
            }
            "start_conversion" | "request_upscale" | "review_job" => {
                let mut x = x.clone();
                if k == "request_upscale" {
                    if x["engine"].is_null() {
                        x["engine"] = json!("realesrgan")
                    }
                    if x["height"] == 0 {
                        return Err("Select HD or 4K".into());
                    }
                }
                change(&mut c, &x)?;
                let mut j = if k == "review_job" {
                    self.jobs
                        .lock()
                        .unwrap()
                        .iter()
                        .find(|j| j.id == x["job_id"] && !j.active() && j.phase != "Saved")
                        .cloned()
                        .ok_or("Choose a review job")?
                } else if !x["drive_id"].is_null() && x["upload_id"].is_null() {
                    let d = drive(&x)?;
                    Job::new(d.root.clone(), Some(d))
                } else if x["drive_id"].is_null() {
                    let mut j = Job::new(net::input(&self.root(), field(&x, "upload_id")?)?, None);
                    j.name.clear();
                    j.label = "Uploaded video".into();
                    j
                } else {
                    return Err("Provide only one source".into());
                };
                if k == "review_job" && x["upload_id"].is_string() {
                    j.source = net::input(&self.root(), field(&x, "upload_id")?)?;
                    j.ready.clear();
                    j.drive = None;
                    j.options.clear();
                    j.pick = 0
                }
                if let Some(title) = x["title"].as_str() {
                    j.name = disc::clean(title);
                    if j.name.is_empty() {
                        return Err("Invalid title".into());
                    }
                }
                if let Some(feature) = x["feature"].as_u64() {
                    j.pick = feature.checked_sub(1).ok_or("First feature is 1")? as usize
                }
                let approved = !j.name.is_empty() && (k == "review_job" || !x["feature"].is_null());
                if c.queen && j.drive.as_ref().is_some_and(|d|d.kind=="DVD") && !x["feature"].is_null()
                {
                    return Err(
                        "The AI DVD mode follows Play on a mounted DVD. Omit the feature override.".into(),
                    );
                }
                if k=="review_job" && j.batch_file().is_file(){
                    if !c.queen||j.drive.is_none(){return Err("DVD sets require the AI DVD mode and the original drive.".into())}
                    if let Some(spec)=x["programs"].as_str(){j.review_programs(spec,&c)?}
                    else if j.pending_batch().is_some(){return Err("Use disc_programs first. Include programs when reviewing this disc.".into())}
                }
                self.start(j, c, approved)
            }
            "guided_start" => self.studio.guided_start(x),
            "studio_status" => {
                let mut status = self.studio.status(x["track_offset"].as_u64().unwrap_or(0))?;
                let port = self.remote_port.load(Ordering::Acquire);
                let configured_max = self.remote_max_command_bytes.load(Ordering::Acquire);
                let effective_max = crate::studio_remote::effective_max_command_bytes(
                    configured_max,
                    crate::memory_budget::shared_config().mode.is_yolo(),
                );
                status["remote"] = json!({
                    "listening": port != 0,
                    "port": port,
                    "path": "/studio",
                    "max_connections": self.remote_max_connections.load(Ordering::Acquire),
                    "effective_max_connections": self.studio_connection_limit(),
                    "max_command_bytes": configured_max,
                    "effective_max_command_bytes": effective_max,
                    "uncapped": effective_max.is_none(),
                });
                Ok(status)
            }
            "studio_camera" => {
                let preview_override = match x.get("preview_scene") {
                    Some(preview_scene) => Some(Some(
                        preview_scene
                            .as_str()
                            .ok_or_else(|| "studio_camera.preview_scene expects a string".to_owned())?,
                    )),
                    None => None,
                };
                let scene_update = match x.get("scene") {
                    Some(scene) => Some(crate::settings_registry::SettingValue::Text(
                        scene
                            .as_str()
                            .ok_or_else(|| "studio_camera.scene expects a string".to_owned())?
                            .to_owned(),
                    )),
                    None => None,
                };
                let source_update = match x.get("source") {
                    Some(source) => Some(crate::settings_registry::SettingValue::Text(
                        source
                            .as_str()
                            .ok_or_else(|| {
                                "Setting 'output.virtual_camera_source' expects text".to_owned()
                            })?
                            .to_owned(),
                    )),
                    None => None,
                };
                let enabled_update = match x.get("enabled") {
                    Some(V::Bool(b)) => Some(crate::settings_registry::SettingValue::Bool(*b)),
                    Some(V::String(s)) => Some(crate::settings_registry::SettingValue::Bool(
                        match s.trim() {
                            "true" | "1" | "on" | "yes" => true,
                            "false" | "0" | "off" | "no" => false,
                            _ => {
                                return Err(
                                    "Setting 'output.virtual_camera_enabled' expects true or false"
                                        .into(),
                                );
                            }
                        },
                    )),
                    Some(_) => {
                        return Err(
                            "Setting 'output.virtual_camera_enabled' expects true or false".into(),
                        );
                    }
                    None => None,
                };
                let mutating_settings =
                    scene_update.is_some() || source_update.is_some() || enabled_update.is_some();
                if preview_override.is_some() || mutating_settings {
                    let previous_reg = crate::engine_cli::runtime_settings()?;
                    let mut candidate_reg = previous_reg.clone();
                    if let Some(val) = scene_update {
                        candidate_reg
                            .set_user("output.virtual_camera_scene", val)
                            .map_err(|e| e.to_string())?;
                    }
                    if let Some(val) = source_update {
                        candidate_reg
                            .set_user("output.virtual_camera_source", val)
                            .map_err(|e| e.to_string())?;
                    }
                    if let Some(val) = enabled_update {
                        candidate_reg
                            .set_user("output.virtual_camera_enabled", val)
                            .map_err(|e| e.to_string())?;
                    }
                    let resolved_preview = self
                        .studio
                        .validate_camera_settings(&candidate_reg, preview_override)?;
                    let previous_preview = self.studio.preview_scene();
                    if mutating_settings {
                        crate::engine_cli::save_runtime_settings_and_encode_device(
                            &candidate_reg,
                            None,
                        )?;
                    }
                    if let Some(next_preview) = resolved_preview {
                        self.studio.apply_preview_scene(next_preview);
                    }
                    let apply_res = self
                        .studio
                        .refresh_settings()
                        .and_then(|()| self.studio.configure_camera());
                    if let Err(err) = apply_res {
                        if preview_override.is_some() {
                            self.studio.apply_preview_scene(previous_preview);
                        }
                        if mutating_settings {
                            let _ = crate::engine_cli::save_runtime_settings_and_encode_device(
                                &previous_reg,
                                None,
                            );
                        }
                        let _ = self.studio.refresh_settings();
                        let _ = self.studio.configure_camera();
                        return Err(err);
                    }
                }
                Ok(self.studio.status(0)?["workspace"]["virtual_camera"].take())
            }
            "studio_hotkey" => self.studio.dispatch_key_event(&crate::hotkey_macros::KeyEvent {
                pressed: x["pressed"].as_bool().unwrap_or(true),
                stroke: crate::hotkey_macros::KeyStroke::parse(field(x, "stroke")?)?,
            }, x),
            "stream_start" => self.studio.stream_start(x["endpoint"].as_str()),
            "stream_stop" => self.studio.stream_stop(),
            "capture_start" => {
                let parse_debounce = |field_name: &str| -> R<Option<u64>> {
                    match x.get(field_name) {
                        None | Some(V::Null) => Ok(None),
                        Some(V::Number(n)) => n
                            .as_u64()
                            .filter(|&v| v >= 1)
                            .map(Some)
                            .ok_or_else(|| format!("{field_name} must be a positive whole number")),
                        Some(V::String(s)) if s.trim().is_empty() => Ok(None),
                        Some(V::String(s)) => s
                            .trim()
                            .parse::<u64>()
                            .ok()
                            .filter(|&v| v >= 1)
                            .map(Some)
                            .ok_or_else(|| format!("{field_name} must be a positive whole number")),
                        Some(_) => Err(format!("{field_name} must be a positive whole number")),
                    }
                };
                let ad_skip_thresholds = match x.get("ad_skip_thresholds") {
                    None | Some(V::Null) => None,
                    Some(V::Object(map)) => Some(map),
                    Some(_) => return Err("ad_skip_thresholds must be an object".into()),
                };
                self.studio.capture_start_with_ad_skip(
                    x["name"].as_str().filter(|v| !v.is_empty()),
                    x["scene"].as_str().filter(|v| !v.is_empty()),
                    parse_debounce("ad_skip_enter_frames")?,
                    parse_debounce("ad_skip_resume_frames")?,
                    ad_skip_thresholds,
                )
            }
            "capture_pause" | "capture_resume" => {
                if let Some(object) = x.as_object() {
                    if let Some(key) = object.keys().next() {
                        return Err(format!(
                            "Unknown {} field {key:?}",
                            k
                        ));
                    }
                } else {
                    return Err("Studio arguments must be an object".into());
                }
                if k == "capture_pause" {
                    self.studio.capture_pause()
                } else {
                    self.studio.capture_resume()
                }
            }
            "capture_stop" => {
                if let Some(steps) = x.get("steps") {
                    if crate::planner::media_steps(steps)?.is_empty() { return Err("Choose a media step".into()); }
                    let path = Path::new(field(x,"output")?);
                    if path.try_exists().s()? { return Err("Edited output already exists".into()); }
                }
                let mut result = self.studio.capture_stop()?;
                if let Some(steps) = x.get("steps") {
                    let source = result["output"].as_str().ok_or("Capture returned no media path")?;
                    let output = field(x, "output")?;
                    let receipt = crate::unified_pipeline::studio(Path::new(source), Path::new(output), steps)?;
                    result["studio"] = receipt;
                }
                Ok(result)
            },
            "radio_capture" => {
                let reg = crate::engine_cli::runtime_settings()?;
                crate::stream_ingest::radio_capture_operation_with_settings(x, &reg)
            }
            "radio_catalog" => {
                crate::engine_cli::sync_memory_budget_settings()?;
                let reg = crate::engine_cli::runtime_settings()?;
                crate::stream_ingest::radio_catalog_operation_with_settings(x, &reg)
            }
            "radio_wishlist" => crate::stream_ingest::radio_wishlist_operation(x),
            "podcast_subscriptions" => {
                let reg = crate::engine_cli::runtime_settings()?;
                crate::stream_ingest::podcast_subscriptions_operation_with_settings(x, &reg)
            }
            "scene_switch" | "studio_transition" => self.studio.take_scene(
                field(x, "scene")?, &transition::parameters(x)?,
            ).map(|(value, _)| value),
            "studio_transition_frame" => self.studio.transition_frame(x),
            "studio_transition_override" => {
                let options = transition::parameters(x)?;
                let clear = x.get("clear").map(|v| v.as_bool().ok_or("clear must be boolean")).transpose()?.unwrap_or(false);
                if clear && options != json!({}) {
                    return Err("Cannot clear and set an override together".into());
                }
                self.studio.transition_override(field(x, "scene")?, (!clear).then_some(options))
            }
            "scene_new" => self.studio.scene_new(
                field(x, "name")?,
                x["width"].as_u64(),
                x["height"].as_u64(),
            ),
            "source_switch" => {
                let mut res = self.studio.source_switch(
                    field(x, "kind")?,
                    x["id"].as_str().filter(|v| !v.is_empty()),
                    x["layer"].as_str().filter(|v| !v.is_empty()),
                    x["scene"].as_str().filter(|v| !v.is_empty()),
                )?;
                if x.get("x").and_then(V::as_i64).is_some()
                    || x.get("y").and_then(V::as_i64).is_some()
                    || x.get("width").and_then(V::as_u64).is_some()
                    || x.get("height").and_then(V::as_u64).is_some()
                {
                    let lname = x["layer"]
                        .as_str()
                        .filter(|v| !v.is_empty())
                        .or_else(|| {
                            res["layers"]
                                .as_array()
                                .and_then(|a| a.last())
                                .and_then(|l| l["name"].as_str())
                        })
                        .unwrap_or("layer")
                        .to_owned();
                    let tr = self.studio.layer_transform(
                        x["scene"].as_str().filter(|v| !v.is_empty()),
                        &lname,
                        x["x"].as_i64().unwrap_or(0) as i32,
                        x["y"].as_i64().unwrap_or(0) as i32,
                        x["width"].as_u64().map(|n| n as u32),
                        x["height"].as_u64().map(|n| n as u32),
                    )?;
                    res["transform"] = tr;
                }
                Ok(res)
            }
            "layer_transform" | "source_transform" => self.studio.layer_transform(
                x["scene"].as_str().filter(|v| !v.is_empty()),
                field(x, "layer")?,
                x["x"]
                    .as_i64()
                    .ok_or("Provide integer x coordinate")? as i32,
                x["y"]
                    .as_i64()
                    .ok_or("Provide integer y coordinate")? as i32,
                x["width"].as_u64().map(|n| n as u32),
                x["height"].as_u64().map(|n| n as u32),
            ),
            "audio_mute" => self.studio.audio_mute(number(x, "track")?, x["mute"].as_bool()),
            "audio_solo" => self.studio.audio_solo(number(x, "track")?, x["solo"].as_bool()),
            "recover_recording" => {
                let path = Path::new(field(x, "path")?);
                let recover = x["recover"].as_bool().unwrap_or(true);
                if recover && crate::recording_recovery_prompt::is_active_recording(path) {
                    return Err(format!("{}: recording is still active", path.display()));
                }
                let before =
                    crate::container_recording::inspect_or_recover_hybrid_mp4(path, false)?;
                let had_fragments = before.fragments > 0;
                let had_samples = before.tracks.iter().any(|t| t.samples > 0);
                let (summary, did_recover, verified, journal_cleared) =
                    if recover && had_fragments && had_samples {
                        let summary =
                            crate::container_recording::inspect_or_recover_hybrid_mp4(path, true)?;
                        let (verified, journal_cleared) =
                            crate::recording_recovery_prompt::verify_and_reconcile_iso_recovery(
                                path,
                            )?;
                        (summary, verified, verified, journal_cleared)
                    } else {
                        (before, false, false, false)
                    };
                Ok(json!({
                    "path": path.display().to_string(),
                    "recovered": did_recover,
                    "verified": verified,
                    "journal_cleared": journal_cleared,
                    "fragments": summary.fragments,
                    "dropped_bytes": summary.dropped_bytes,
                    "tracks": summary.tracks.iter().map(|t| json!({
                        "samples": t.samples,
                        "keyframes": t.keyframes,
                        "duration_ms": t.duration_ms,
                    })).collect::<Vec<_>>(),
                }))
            }
            "audio_gain" => {
                let gain = x["gain_db"].as_f64().or_else(|| x["gain_db"].as_str().and_then(|v| v.parse::<f64>().ok()))
                    .ok_or("Provide the track gain")?;
                self.studio.audio_gain(number(x, "track")?, gain)
            }
            "audio_balance" => {
                let bal = x["balance"]
                    .as_f64()
                    .or_else(|| x["balance"].as_str().and_then(|v| v.parse::<f64>().ok()))
                    .or_else(|| x["pan"].as_f64())
                    .ok_or("Provide the track balance")?;
                let smoothing = x.get("smoothing_ms").and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
                });
                self.studio.audio_balance(
                    number(x, "track")?,
                    bal,
                    x["pan_law"].as_str(),
                    smoothing,
                )
            }
            "audio_mono_downmix" => {
                let smoothing = x.get("smoothing_ms").and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
                });
                self.studio.audio_mono_downmix(
                    number(x, "track")?,
                    x["mono_downmix"].as_bool(),
                    smoothing,
                )
            }
            "audio_sync_offset" => {
                let offset = x["sync_offset_ms"]
                    .as_f64()
                    .or_else(|| {
                        x["sync_offset_ms"]
                            .as_str()
                            .and_then(|v| v.parse::<f64>().ok())
                    })
                    .ok_or("Provide sync_offset_ms")?;
                let smoothing = x.get("smoothing_ms").and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
                });
                self.studio
                    .audio_sync_offset(number(x, "track")?, offset, smoothing)
            }
            "audio_source_mix" => {
                let opt_f64 = |key: &str| -> R<Option<f64>> {
                    match x.get(key) {
                        None | Some(V::Null) => Ok(None),
                        Some(v) => v
                            .as_f64()
                            .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
                            .map(Some)
                            .ok_or_else(|| format!("Invalid {key}")),
                    }
                };
                self.studio.audio_source_mix(
                    number(x, "track")?,
                    opt_f64("gain_db")?,
                    x["mute"].as_bool(),
                    x["solo"].as_bool(),
                    opt_f64("balance")?.or(opt_f64("pan")?),
                    x["pan_law"].as_str(),
                    x["mono_downmix"].as_bool(),
                    opt_f64("sync_offset_ms")?,
                    opt_f64("smoothing_ms")?,
                )
            }
            "encode_profile" => self
                .studio
                .encode_profile_select(field(x, "codec")?, x["preference"].as_str()),
            "replay_save" => self.studio.replay_save(
                number(x, "duration_seconds")?,
                x["width"].as_u64(),
                x["height"].as_u64(),
                x["name"].as_str().filter(|v| !v.is_empty()),
                x["source_wav"].as_str().filter(|v| !v.is_empty()),
                x["resource_mode"].as_str().filter(|v| !v.is_empty()),
                x["container"].as_str().filter(|v| !v.is_empty()),
                x["output_dir"].as_str().filter(|v| !v.is_empty()),
                x["name_pattern"].as_str().filter(|v| !v.is_empty()),
            ),
            "tray_replay" => self.studio.tray_replay(
                x["action"].as_str().unwrap_or("status"),
                x["retention_ms"].as_u64(),
                x["menu_id"].as_u64().and_then(|n| u32::try_from(n).ok()),
                x["output_dir"].as_str().filter(|v| !v.is_empty()),
            ),
            "studio_export" => self.studio.export(),
            "playbook_run" => {
                let extra_vars = parse_rpc_playbook_vars(x)?;
                self.studio.run_playbook_with_vars(field(x, "name")?, &extra_vars, false)
            }
            "playbook_list" => self.studio.playbook_list(),
            "hotkey_profile_load" => self.studio.load_hotkey_profile(x),
            "macro_run" => self.studio.run_macro(
                field(x, "name")?,
                x["profile"].as_str().filter(|s| !s.is_empty()).map(Path::new),
                x,
            ),
            "scene_observe" => self.studio.observe_scene(x),
            "organizer_scan" => {
                let dir = Path::new(field(x, "directory")?);
                let exts = x["extensions"]
                    .as_str()
                    .map(crate::media_organizer::parse_extensions);
                let catalog = x["catalog_path"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(Path::new);
                crate::library::organizer_catalog_scan(
                    dir,
                    exts.as_deref(),
                    catalog,
                    x["probe_content"].as_bool(),
                )
            }
            "organizer_organize" => {
                let dir = Path::new(field(x, "directory")?);
                let apply = x["apply"].as_bool().unwrap_or(false);
                let undo = x["undo"].as_bool().unwrap_or(false);
                if apply && undo {
                    return Err("organizer_organize cannot combine apply=true and undo=true".into());
                }
                let catalog = x["catalog_path"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(Path::new);
                if undo {
                    crate::library::organizer_undo_dir(dir, catalog)
                } else {
                    let exts = x["extensions"]
                        .as_str()
                        .map(crate::media_organizer::parse_extensions);
                    crate::library::organizer_organize_dir(
                        dir,
                        exts.as_deref(),
                        catalog,
                        x["probe_content"].as_bool(),
                        apply,
                    )
                }
            }
            "organizer_undo" => {
                let dir = Path::new(field(x, "directory")?);
                let catalog = x["catalog_path"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(Path::new);
                crate::library::organizer_undo_dir(dir, catalog)
            }
            "organizer_ingest" => {
                let dir = Path::new(field(x, "directory")?);
                let exts = x["extensions"]
                    .as_str()
                    .map(crate::media_organizer::parse_extensions);
                crate::library::organizer_ingest_check(
                    dir,
                    exts.as_deref(),
                    x["poll_seconds"].as_u64(),
                    x["stability_seconds"].as_u64(),
                    x["probe_content"].as_bool(),
                    x["elapsed_seconds"].as_u64(),
                )
            }
            "studio_events" => self.studio.events_after(x["after"].as_u64(), x["limit"].as_u64()),
            "display_list" => {
                let registry = crate::capture_select::load_registry()?;
                let dpi_framing = crate::capture_select::capture_setting(
                    &registry,
                    crate::capture_select::DPI_FRAMING_KEY,
                )
                .0
                .as_bool()
                .unwrap_or(true);
                let displays = match x["layout"].as_str().map(str::trim).filter(|v| !v.is_empty()) {
                    Some(path) => crate::capture_select::read_layout(std::path::Path::new(path))?,
                    None => crate::capture_select::list_displays(),
                };
                Ok(
                    json!({"displays":displays.iter().map(|d|d.to_json(dpi_framing)).collect::<Vec<_>>()}),
                )
            }
            "window_list" => Ok(
                json!({"windows":crate::capture_select::list_windows().iter().map(crate::capture_select::WindowRecord::to_json).collect::<Vec<_>>()}),
            ),
            "capture_select_source" => {
                let source_raw = field(x, "source")?;
                let mut registry = crate::capture_select::load_registry()?;
                let mut updates: Vec<(&str, &str)> =
                    vec![(crate::capture_select::SOURCE_KEY, source_raw)];
                let region_opt = x.get("region").and_then(V::as_str).map(str::trim);
                if let Some(region_raw) = region_opt {
                    updates.push((crate::capture_select::REGION_KEY, region_raw));
                }
                let method_opt = x.get("window_method").and_then(V::as_str).map(str::trim);
                if let Some(method_raw) = method_opt.filter(|v| !v.is_empty()) {
                    updates.push((crate::capture_select::WINDOW_METHOD_KEY, method_raw));
                }
                let cursor_str = x
                    .get("capture_cursor")
                    .and_then(V::as_bool)
                    .map(|b| if b { "true" } else { "false" });
                if let Some(cursor_raw) = cursor_str {
                    updates.push((crate::capture_select::CAPTURE_CURSOR_KEY, cursor_raw));
                }
                let updated = if let Some(layout_path) = x["layout"]
                    .as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                {
                    let displays =
                        crate::capture_select::read_layout(std::path::Path::new(layout_path))?;
                    let windows = crate::capture_select::list_windows();
                    crate::capture_select::apply_capture_updates_with_desktop(
                        &registry,
                        &updates,
                        crate::settings_registry::Origin::Profile,
                        &displays,
                        &windows,
                    )?
                } else {
                    crate::capture_select::apply_capture_updates_live(
                        &registry,
                        &updates,
                        crate::settings_registry::Origin::Profile,
                    )?
                };
                crate::capture_select::save_registry(&updated)?;
                self.studio.refresh_settings()?;
                registry = updated;
                Ok(crate::capture_select::load_capture_settings(&registry)?.to_json())
            }
            "capture_region_detect" => {
                let registry = crate::capture_select::load_registry()?;
                let settings = crate::capture_select::load_capture_settings(&registry)?;
                let selection = match x["source"].as_str().map(str::trim).filter(|v| !v.is_empty())
                {
                    Some(spec) => crate::capture_select::SourceSelection::parse(spec)?,
                    None => settings.source.clone(),
                };
                let assist = x["ai"].as_bool().unwrap_or(true);
                let layout_path = x["layout"].as_str().map(str::trim).filter(|v| !v.is_empty());
                let displays = match layout_path {
                    Some(path) => crate::capture_select::read_layout(std::path::Path::new(path))?,
                    None => crate::capture_select::list_displays(),
                };
                let windows = crate::capture_select::list_windows();
                let resolved = crate::capture_select::resolve_selection(
                    &selection,
                    &displays,
                    &windows,
                    settings.region,
                    settings.dpi_framing,
                )?;
                let frame = crate::capture_select::grab_frame_for_desktop(
                    &resolved.grab,
                    layout_path.is_some(),
                    selection.is_window(),
                )?;
                let detection = crate::capture_select::detect_region(&frame, assist)?;
                let mut value = detection.to_json();
                value["resolved"] = resolved.to_json();
                Ok(value)
            }
            "capture_region_set" => {
                let region = x["region"].as_str().unwrap_or("").trim();
                let mut registry = crate::capture_select::load_registry()?;
                if let Some(layout_path) = x["layout"]
                    .as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                {
                    let displays =
                        crate::capture_select::read_layout(std::path::Path::new(layout_path))?;
                    let windows = crate::capture_select::list_windows();
                    crate::capture_select::set_setting_with_desktop(
                        &mut registry,
                        crate::capture_select::REGION_KEY,
                        region,
                        &displays,
                        &windows,
                    )?;
                } else {
                    crate::capture_select::set_setting(
                        &mut registry,
                        crate::capture_select::REGION_KEY,
                        region,
                    )?;
                }
                self.studio.refresh_settings()?;
                Ok(crate::capture_select::load_capture_settings(&registry)?.to_json())
            }
            "capture_settings" => {
                let registry = crate::capture_select::load_registry()?;
                Ok(crate::capture_select::load_capture_settings(&registry)?.to_json())
            }
            "capture_display" => {
                let out = field(x, "out")?;
                let registry = crate::capture_select::load_registry()?;
                let settings = crate::capture_select::load_capture_settings(&registry)?;
                let selection = match x["source"].as_str().map(str::trim).filter(|v| !v.is_empty())
                {
                    Some(spec) => crate::capture_select::SourceSelection::parse(spec)?,
                    None => settings.source.clone(),
                };
                let explicit_region = x["region"].as_str().map(str::trim);
                let region = match explicit_region {
                    Some("") => None,
                    Some(spec) => Some(crate::capture_select::parse_region(spec)?),
                    None => settings.region,
                };
                let ai_region = match x["ai"].as_bool() {
                    Some(flag) => flag,
                    None if explicit_region.is_some_and(|s| !s.is_empty()) => false,
                    None => settings.region_mode == crate::capture_select::RegionMode::Ai,
                };
                let dpi_framing = x["dpi_framing"].as_bool().unwrap_or(settings.dpi_framing);
                let window_method = match x["window_method"]
                    .as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                {
                    Some(raw) => disc_os_ffi::capture_devices::WindowCaptureMethod::parse(raw)?,
                    None => settings.window_method,
                };
                let capture_cursor = x["capture_cursor"]
                    .as_bool()
                    .unwrap_or(settings.capture_cursor);
                let options = disc_os_ffi::capture_devices::WindowCaptureOptions {
                    method: window_method,
                    capture_cursor,
                };
                let layout = x["layout"]
                    .as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(std::path::Path::new);
                let outcome = crate::capture_select::capture_one_shot_with_options(
                    &selection,
                    region,
                    ai_region,
                    std::path::Path::new(out),
                    dpi_framing,
                    layout,
                    options,
                )?;
                Ok(json!({
                    "out": outcome.out.display().to_string(),
                    "format": outcome.format,
                    "width": outcome.resolved.width,
                    "height": outcome.resolved.height,
                    "dpi_framing": dpi_framing,
                    "method_requested": outcome.method_requested.as_str(),
                    "method_used": outcome.method_used.as_str(),
                    "capture_cursor": outcome.capture_cursor,
                    "fallback_reason": outcome.fallback_reason,
                    "resolved": outcome.resolved.to_json(),
                    "detection": outcome.detection.as_ref().map(|d| d.to_json()),
                }))
            }
            "moved_media_status"
            | "moved_media_scan"
            | "moved_media_relink"
            | "moved_media_retry"
            | "moved_media_skip"
            | "moved_media_remove" => crate::moved_media::dispatch(&Config::load(), k, x),
            _ => Err("Unknown action".into()),
        }
    }
}

fn parse_rpc_playbook_vars(x: &V) -> R<Vec<(String, String)>> {
    let mut out = Vec::new();
    for key in ["vars", "variables"] {
        let Some(raw) = x.get(key) else {
            continue;
        };
        if raw.is_null() {
            continue;
        }
        match raw {
            V::Object(map) => {
                for (k, val) in map {
                    let text = match val {
                        V::String(s) => s.clone(),
                        V::Bool(b) => b.to_string(),
                        V::Number(n) => n.to_string(),
                        _ => {
                            return Err(format!(
                                "Playbook variable '{k}' must be a string, number or boolean"
                            ))
                        }
                    };
                    out.push((k.clone(), text));
                }
            }
            V::Array(items) => {
                for item in items {
                    if let Some(pair) = item.as_str() {
                        let (k, v) = pair
                            .split_once('=')
                            .ok_or_else(|| format!("Playbook variable '{pair}' must be KEY=VALUE"))?;
                        if k.trim().is_empty() {
                            return Err("Playbook variable name cannot be empty".into());
                        }
                        out.push((k.trim().to_owned(), v.to_owned()));
                    } else if let Some(obj) = item.as_object() {
                        let k = obj
                            .get("key")
                            .or_else(|| obj.get("name"))
                            .and_then(V::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .ok_or("Playbook variable entry requires key/name")?;
                        let v = match obj.get("value") {
                            Some(V::String(s)) => s.clone(),
                            Some(V::Bool(b)) => b.to_string(),
                            Some(V::Number(n)) => n.to_string(),
                            _ => return Err("Playbook variable entry requires scalar value".into()),
                        };
                        out.push((k.to_owned(), v));
                    } else {
                        return Err("Playbook vars array entries must be KEY=VALUE strings".into());
                    }
                }
            }
            _ => return Err("Playbook vars must be an object or array of KEY=VALUE strings".into()),
        }
    }
    Ok(out)
}

pub fn cli_playbook_list() -> R<V> {
    let studio = Studio::default();
    studio.refresh_settings()?;
    studio.playbook_list()
}

pub fn cli_playbook_run(name: &str, extra_vars: &[(String, String)]) -> R<V> {
    let studio = Studio::default();
    studio.refresh_settings()?;
    studio.run_playbook_with_vars(name, extra_vars, true)
}

pub fn cli_hotkey_profile(path: &Path) -> R<V> {
    let studio = Studio::default();
    studio.refresh_settings()?;
    studio.load_hotkey_profile(&json!({"path": path.display().to_string()}))
}

pub fn cli_macro_run(name: &str, profile: Option<&Path>, context: &V) -> R<V> {
    let studio = Studio::default();
    studio.refresh_settings()?;
    studio.run_macro(name, profile, context)
}

pub fn studio_remote(args: &[String]) -> R<()> {
    let mut port_override: Option<u16> = None;
    let mut connections_override: Option<u64> = None;
    let mut max_cmd_override: Option<u64> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--max-connections" || arg.starts_with("--max-connections=") {
            let raw = if let Some(value) = arg.strip_prefix("--max-connections=") {
                value
            } else {
                i += 1;
                args.get(i).ok_or("Missing value for --max-connections")?
            };
            connections_override = Some(raw.trim().parse().map_err(|_| "Invalid --max-connections value")?);
            i += 1;
        } else if let Some(rest) = arg.strip_prefix("--max-command-bytes=") {
            max_cmd_override = Some(
                rest.trim()
                    .parse::<u64>()
                    .map_err(|_| "Invalid --max-command-bytes value (expected non-negative integer)")?,
            );
            i += 1;
        } else if arg == "--max-command-bytes" {
            let val = args
                .get(i + 1)
                .ok_or("Missing value for --max-command-bytes")?;
            max_cmd_override = Some(
                val.trim()
                    .parse::<u64>()
                    .map_err(|_| "Invalid --max-command-bytes value (expected non-negative integer)")?,
            );
            i += 2;
        } else if port_override.is_none() && !arg.starts_with("--") {
            port_override = Some(arg.parse::<u16>().map_err(|_| "Invalid Studio control port")?);
            i += 1;
        } else {
            return Err("Use --studio-remote [port] [--max-command-bytes BYTES] [--max-connections COUNT]".into());
        }
    }
    let settings = crate::engine_cli::runtime_settings()?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let port = match port_override {
        Some(p) => p,
        None => settings.get_int("studio.remote_port").map_err(|e| e.to_string())? as u16,
    };
    let max_cmd = match max_cmd_override {
        Some(bytes) => bytes,
        None => settings
            .get_int("studio.remote_max_command_bytes")
            .unwrap_or(crate::studio_remote::DEFAULT_MAX_COMMAND_BYTES as i64)
            .max(0) as u64,
    };
    disc_os_ffi::fs::install_shutdown_handler();
    let mut state = State::default();
    let max_connections = connections_override.unwrap_or(
        settings.get_int("studio.remote_max_connections").map_err(|e| e.to_string())? as u64
    );
    state.shared.remote_max_connections.store(max_connections, Ordering::Release);
    state
        .shared
        .remote_max_command_bytes
        .store(max_cmd, Ordering::Release);
    let bound = state.bind_remote(port)?;
    println!("ws://127.0.0.1:{bound}/studio");
    while !disc_os_ffi::fs::shutdown_requested() {
        thread::sleep(Duration::from_millis(100));
    }
    state.remote = None;
    state.finish_studio()
}

pub fn headless(port: Option<u64>) -> R<()> {
    disc_os_ffi::fs::ensure_system_env();
    let _ = disc_os_ffi::capture_devices::set_dpi_awareness();
    disc_os_ffi::fs::install_shutdown_handler();
    let _ = crate::engine_cli::sync_memory_budget_settings();
    crate::output_projector::restore_saved_layouts();
    let _radio_scheduler = crate::radio_recorder::attach_global_scheduler_default();
    let (mut s, rx) = State::start_headless(port.map(|p| p as u16))?;
    let reg = crate::engine_cli::runtime_settings().unwrap_or_default();
    let _stream_scheduler = if reg.get_bool("stream.scheduler_enabled").unwrap_or(true) {
        let poll_secs = reg.get_int("stream.scheduler_poll_secs").unwrap_or(15).max(1) as u64;
        Some(disc_library::stream_ingest::StreamSchedulerWorker::start(
            crate::queue::home(),
            Duration::from_secs(poll_secs),
        ))
    } else {
        None
    };
    let initial_stamp = crate::engine_cli::StudioSettingsStamp::current();
    if let Err(e) = crate::engine_cli::runtime_settings().and_then(|reg| s.sync_remote(&reg)) {
        eprintln!("{e}");
    }
    let mut stamp = Some(initial_stamp);
    let _schedule_worker = crate::radio_podcast::ScheduleWorker::start(
        "headless_server",
        crate::radio_podcast::default_schedule_poll_interval(),
    );
    let mut queue = crate::queue::history();
    {
        use std::io::Write as _;
        let mut out = std::io::stdout().lock();
        for url in s.addresses() {
            if writeln!(out, "{url}").is_err() {
                break;
            }
        }
        let _ = out.flush();
    }
    let mut sync=Instant::now();
    while !disc_os_ffi::fs::shutdown_requested() {
        if stamp.is_none() || sync.elapsed()>=Duration::from_secs(2){
            sync=Instant::now();
            if crate::queue::sync_saved(&mut queue){s.update(&queue)}
            let current = crate::engine_cli::StudioSettingsStamp::current();
            if stamp.as_ref() != Some(&current) {
                stamp = Some(current);
                if let Err(e) = crate::engine_cli::runtime_settings().and_then(|reg| s.sync_remote(&reg)) {
                    eprintln!("{e}");
                }
            }
        }
        if let Ok(j) = rx.recv_timeout(Duration::from_millis(100)) {
            if let Some(previous) = queue.iter_mut().find(|x| x.id == j.id) {
                *previous = j
            } else {
                queue.insert(0, j)
            }
            s.update(&queue)
        }
    }
    disc_library::broadcast_capture::stop_all_schedule_runners();
    s.remote = None;
    s.server = None;
    s.finish_studio()
}

pub(crate) fn civil_utc_components(unix_secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = unix_secs.div_euclid(86_400);
    let sec_of_day = unix_secs.rem_euclid(86_400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let hh = sec_of_day / 3_600;
    let mm = (sec_of_day % 3_600) / 60;
    let ss = sec_of_day % 60;
    (year, m, d, hh, mm, ss)
}

fn format_recording_template(template: &str, seq: u64) -> String {
    let unix_secs = (now_ms() / 1_000) as i64;
    let (year, month, day, hh, mm, ss) = civil_utc_components(unix_secs);
    let mut expanded = template
        .replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
        .replace("%d", &format!("{day:02}"))
        .replace("%H", &format!("{hh:02}"))
        .replace("%M", &format!("{mm:02}"))
        .replace("%S", &format!("{ss:02}"))
        .replace("%s", &unix_secs.to_string());
    if expanded.trim().is_empty() {
        expanded = format!("studio-capture-{seq}");
    }
    let clean = safe_source_token(&expanded, &format!("studio-capture-{seq}"));
    format!("{clean}-{seq}")
}

#[derive(Default)]
struct RecordingDeliverables {
    interchange_files: Vec<String>,
    proxy_output: Option<String>,
    remuxed_mp4: Option<String>,
    split_tracks: Vec<String>,
}

fn finalize_recording_deliverables(
    output: &Path,
    frames: u64,
    fps: u32,
    reg: &crate::settings_registry::SettingsRegistry,
    session_events: &[(String, u64, String)],
    active_audio_sources: usize,
) -> RecordingDeliverables {
    use crate::settings_registry::Origin;
    use disc_library::timeline_edl::{
        AudioChannel, Clip, Marker, MarkerColor, Rational, Timebase, Timecode, Timeline, TrackKind,
    };

    let mut out = RecordingDeliverables::default();
    if frames == 0 || !output.is_file() {
        return out;
    }
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("capture");
    let parent = output.parent().unwrap_or_else(|| Path::new("."));

    // 1. NLE timeline interchange sidecars (`nle.interchange_format` = `edl_cmx3600`, `fcpxml`, `aaf`, `all`).
    let interchange_explicit = reg.get_with_origin("nle.interchange_format").is_ok_and(|(_, o)| {
        matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
    });
    let interchange_fmt = reg
        .get_text("nle.interchange_format")
        .unwrap_or_else(|_| "none".into());
    if interchange_fmt != "none"
        && (interchange_explicit || reg.mode() == crate::settings_registry::Mode::Professional)
    {
        let fps_num = reg.get_int("video.fps_num").unwrap_or(i64::from(fps)).max(1);
        let fps_den = reg.get_int("video.fps_den").unwrap_or(1).max(1);
        let rate = Rational::checked_new(fps_num, fps_den).unwrap_or_else(|| Rational::from_int(30));
        let tb = Timebase::new(rate);
        let drop_frame = reg.get_bool("nle.timecode_drop_frame").unwrap_or(false);
        let tc_source = reg
            .get_text("nle.timecode_source")
            .unwrap_or_else(|_| "record_run".into());
        let tc_start_text = match tc_source.as_str() {
            "zero_start" => "00:00:00:00".to_owned(),
            "free_run" => {
                let unix_secs = (now_ms() / 1_000) as i64;
                let (_, _, _, hh, mm, ss) = civil_utc_components(unix_secs);
                let sep = if drop_frame { ';' } else { ':' };
                format!("{hh:02}:{mm:02}:{ss:02}{sep}00")
            }
            _ => reg
                .get_text("nle.timecode_start")
                .unwrap_or_else(|_| "01:00:00:00".into()),
        };
        let start_index = Timecode::parse(&tc_start_text)
            .ok()
            .and_then(|tc| tb.index_with(tc, drop_frame).ok())
            .unwrap_or(0);
        let tl_in = tb.seconds_of_index(start_index);
        let dur_sec = tb.seconds_of_index(frames as i64);

        let mut timeline = Timeline::new(stem, rate);
        let v_track = timeline.add_track(TrackKind::Video, "V1", tb);
        let _ = timeline.add_clip(
            v_track,
            Clip::new(stem, "AX", Rational::from_int(0), dur_sec, tl_in),
        );
        let audio_layout = reg
            .get_text("nle.audio_track_layout")
            .unwrap_or_else(|_| "split_stems".into());
        let audio_channels: Vec<AudioChannel> = match audio_layout.as_str() {
            "single_mix" => vec![AudioChannel::Stereo { group: 1, index: 1 }],
            "split_stems" => vec![
                AudioChannel::Mono { group: 1, index: 1 },
                AudioChannel::Mono { group: 1, index: 2 },
            ],
            "six_track_iso" => vec![
                AudioChannel::Mono { group: 1, index: 1 },
                AudioChannel::Mono { group: 1, index: 2 },
                AudioChannel::Mono { group: 1, index: 3 },
                AudioChannel::Mono { group: 1, index: 4 },
                AudioChannel::Mono { group: 2, index: 1 },
                AudioChannel::Mono { group: 2, index: 2 },
            ],
            "all_discrete" => (0..active_audio_sources.max(1))
                .map(|i| AudioChannel::Mono {
                    group: ((i / 4) + 1) as u32,
                    index: ((i % 4) + 1) as u8,
                })
                .collect(),
            _ => vec![AudioChannel::Stereo { group: 1, index: 1 }],
        };
        for (a_idx, ch) in audio_channels.into_iter().enumerate() {
            let a_label = format!("A{}", a_idx + 1);
            let a_track = timeline.add_track(TrackKind::Audio(ch), &a_label, tb);
            let _ = timeline.add_clip(
                a_track,
                Clip::new(stem, "AX", Rational::from_int(0), dur_sec, tl_in),
            );
        }
        if reg.get_bool("nle.chapter_markers").unwrap_or(true) {
            let chapter_source = reg
                .get_text("nle.chapter_source")
                .unwrap_or_else(|_| "all".into());
            timeline.add_marker(Marker::new("Start", tl_in, MarkerColor::Green));
            let include_scene_cuts = matches!(chapter_source.as_str(), "scene_cuts" | "all");
            let include_manual = matches!(chapter_source.as_str(), "manual_markers" | "all");
            for (kind, rel_ms, detail) in session_events {
                if (include_scene_cuts && kind == "scene_switched")
                    || (include_manual && kind != "scene_switched" && kind != "capture_started")
                {
                    let rel_frames = (((*rel_ms as i128) * i128::from(fps_num))
                        / (1_000 * i128::from(fps_den)))
                    .clamp(0, frames.saturating_sub(1) as i128)
                        as i64;
                    let at_sec = tb.seconds_of_index(start_index + rel_frames);
                    let label = if kind == "scene_switched" {
                        detail
                            .split_whitespace()
                            .find_map(|tok| tok.strip_prefix("name="))
                            .unwrap_or("Scene Cut")
                    } else {
                        kind.as_str()
                    };
                    timeline.add_marker(Marker::new(label, at_sec, MarkerColor::Blue));
                }
            }
        }

        let write_edl = matches!(interchange_fmt.as_str(), "edl_cmx3600" | "all");
        let write_xml = matches!(interchange_fmt.as_str(), "fcpxml" | "all");
        let write_aaf = matches!(interchange_fmt.as_str(), "aaf" | "all");
        let gop_aligned = reg.get_bool("nle.gop_aligned_render").unwrap_or(true);

        if write_edl {
            if let Ok(edl_text) = timeline.to_edl_text() {
                let edl_path = parent.join(format!("{stem}.edl"));
                if fs::write(&edl_path, edl_text).is_ok() {
                    out.interchange_files.push(edl_path.display().to_string());
                }
            }
        }
        if write_xml {
            if let Ok(xml_text) = timeline.to_xml() {
                let xml_path = parent.join(format!("{stem}.fcpxml"));
                if fs::write(&xml_path, xml_text).is_ok() {
                    out.interchange_files.push(xml_path.display().to_string());
                }
            }
        }
        if write_aaf {
            if let Ok(xml_text) = timeline.to_xml() {
                let aaf_doc = format!(
                    "<AAFInterchange media=\"{}\" fps=\"{}/{}\" frames=\"{frames}\" timecode_source=\"{tc_source}\" timecode_start=\"{tc_start_text}\" drop_frame=\"{drop_frame}\" audio_layout=\"{audio_layout}\" gop_aligned=\"{gop_aligned}\">\n{xml_text}\n</AAFInterchange>\n",
                    output.file_name().and_then(|s| s.to_str()).unwrap_or(stem),
                    rate.num(),
                    rate.den(),
                );
                let aaf_path = parent.join(format!("{stem}.aaf"));
                if fs::write(&aaf_path, aaf_doc).is_ok() {
                    out.interchange_files.push(aaf_path.display().to_string());
                }
            }
        }
    }

    // 2. Scaled edit-ready proxy generation (`nle.proxy_enabled` + `nle.proxy_resolution` + `nle.proxy_codec` + `nle.proxy_timecode_overlay`).
    if reg.get_bool("nle.proxy_enabled").unwrap_or(false) {
        if let Ok(clip) = crate::footage::read(output) {
            if !clip.frames.is_empty() {
                let res = reg.get_text("nle.proxy_resolution").unwrap_or_else(|_| "half".into());
                let (mut pw, mut ph) = match res.as_str() {
                    "quarter" => ((clip.width / 4).max(16), (clip.height / 4).max(16)),
                    "720p" => (1280, 720),
                    "1080p" => (1920, 1080),
                    _ => ((clip.width / 2).max(16), (clip.height / 2).max(16)),
                };
                pw &= !1;
                ph &= !1;
                let proxy_path = parent.join(format!("{stem}.proxy.mp4"));
                let proxy_codec = reg.get_text("nle.proxy_codec").unwrap_or_else(|_| "h264_intra".into());
                let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
                    crate::container_recording::RecordingContainer::Mp4,
                    pw,
                    ph,
                    clip.fps,
                    1_500,
                    None,
                );
                opts.keyframe_interval_frames = 1;
                if proxy_codec == "hevc_intra" {
                    opts.video_codec = crate::container_recording::RecordingVideoCodec::Hevc;
                }
                let overlay_tc = reg.get_bool("nle.proxy_timecode_overlay").unwrap_or(false);
                if let Ok(mut sink) = crate::container_recording::ContainerMediaSink::create(&proxy_path, opts) {
                    for (idx, rgb) in clip.frames.iter().enumerate() {
                        let mut bgra = Vec::with_capacity(clip.width * clip.height * 4);
                        for px in rgb.chunks_exact(3) {
                            bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
                        }
                        if let Ok(src_frame) = crate::screen_capture::frame::Frame::from_bgra(
                            clip.width as u32,
                            clip.height as u32,
                            idx as u64,
                            bgra,
                        ) {
                            if let Ok(mut scaled) = crate::screen_capture::studio::resize_bgra_frame(
                                &src_frame,
                                pw as u32,
                                ph as u32,
                                "bilinear",
                            ) {
                                if overlay_tc && pw >= 32 && ph >= 16 {
                                    // Burn visible timecode bar on top-left of proxy frame.
                                    let bar_w = (pw / 3).clamp(16, pw);
                                    let bar_h = 8.min(ph);
                                    for by in 0..bar_h {
                                        for bx in 0..bar_w {
                                            let p = (by * pw + bx) * 4;
                                            let on = ((bx / 4 + idx) % 2) == 0;
                                            let v = if on { 235 } else { 24 };
                                            scaled.bgra[p] = v;
                                            scaled.bgra[p + 1] = v;
                                            scaled.bgra[p + 2] = v;
                                        }
                                    }
                                }
                                let _ = sink.push_bgra(&scaled.bgra);
                            }
                        }
                    }
                    if sink.finish().is_ok() {
                        out.proxy_output = Some(proxy_path.display().to_string());
                    }
                }
            }
        }
    }

    // 3. Automatic companion MP4 remux (`output.auto_remux_mp4`).
    if reg.get_bool("output.auto_remux_mp4").unwrap_or(false) {
        let cur_container = reg.get_text("output.container").unwrap_or_else(|_| "mp4".into());
        if !matches!(cur_container.as_str(), "mp4" | "hybrid_mp4") {
            let remux_path = parent.join(format!("{stem}.remux.mp4"));
            if cur_container == "fmp4" {
                if fs::copy(output, &remux_path).is_ok() {
                    if crate::container_recording::inspect_or_recover_hybrid_mp4(&remux_path, true).is_ok() {
                        out.remuxed_mp4 = Some(remux_path.display().to_string());
                    }
                }
            } else if let Ok(clip) = crate::footage::read(output) {
                if !clip.frames.is_empty() {
                    let _ = fs::remove_file(&remux_path);
                    if let Ok(mut sink) = crate::footage::MovieSink::create(
                        &remux_path,
                        clip.width,
                        clip.height,
                        clip.fps,
                        4_000,
                        clip.audio.first().map(|a| (a.sample_rate, a.channels)),
                    ) {
                        for rgb in &clip.frames {
                            let mut bgra = Vec::with_capacity(clip.width * clip.height * 4);
                            for px in rgb.chunks_exact(3) {
                                bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
                            }
                            let _ = sink.push_bgra(&bgra);
                        }
                        if let Some(a) = clip.audio.first() {
                            let _ = sink.push_audio(&a.samples);
                        }
                        if sink.finish().is_ok() {
                            out.remuxed_mp4 = Some(remux_path.display().to_string());
                        }
                    }
                }
            }
        }
    }

    // 4. Automatic song segmentation & playback track tagging (`capture.auto_split_tracks`).
    if reg.get_bool("capture.auto_split_tracks").unwrap_or(false) {
        let tracks_dir = parent.join(format!("{stem}_tracks"));
        let _ = fs::create_dir_all(&tracks_dir);
        let split_req = json!({
            "action": "split",
            "input": output.display().to_string(),
            "output_dir": tracks_dir.display().to_string(),
            "output_format": "flac",
            "write_tags": true,
            "track_sheet": true,
            "tags": {
                "album": stem,
            }
        });
        if let Ok(resp) = crate::audio_track_splitter::operation(&split_req) {
            if let Some(arr) = resp.get("tracks").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(p) = item.get("output").and_then(|v| v.as_str()) {
                        out.split_tracks.push(p.to_owned());
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ad_breaks_rpc_review_export_and_local_error_isolation() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("break-rpc");
        let source = data.path.join("program.wav");
        crate::recorded_break::recording(&source, true);
        let backend = Desktop::default();
        let call = |method: &str, params: V| {
            net::rpc(&backend, &json!({"jsonrpc":"2.0","id":17,"method":method,"params":params})).unwrap()
        };
        let schema = backend.tools_for_command("ad_breaks", &json!({})).into_iter()
            .find(|v| v["name"] == "ad_breaks").unwrap();
        assert_eq!(schema["inputSchema"]["properties"]["score"]["maximum"], 100);
        for (field, default_val, min_val) in [
            ("silence_ms", 600, 100),
            ("black_ms", 300, 100),
            ("repeat_ms", 2500, 500),
            ("snap_ms", 2000, 0),
            ("stream_chunk_bytes", 0, 0),
            ("audio_working_bytes", 0, 0),
        ] {
            let prop = &schema["inputSchema"]["properties"][field];
            assert_eq!(prop["default"], default_val, "{field} default in MCP schema");
            assert_eq!(prop["minimum"], min_val, "{field} minimum in MCP schema");
            assert!(
                prop.get("maximum").is_none(),
                "{field} MCP schema must not carry a fixed maximum: {prop}"
            );
        }
        let uncapped = call(
            "tools/call",
            json!({
                "name": "ad_breaks",
                "arguments": {
                    "action": "analyze",
                    "source": source,
                    "silence_ms": 75000,
                    "black_ms": 75000,
                    "repeat_ms": 45000,
                    "snap_ms": 45000,
                    "stream_chunk_bytes": 16777216,
                    "audio_working_bytes": 4194304
                }
            }),
        );
        assert_eq!(uncapped["result"]["isError"], false, "{uncapped}");
        assert_eq!(uncapped["result"]["structuredContent"]["thresholds"]["silence_ms"], 75000);
        assert_eq!(uncapped["result"]["structuredContent"]["thresholds"]["black_ms"], 75000);
        assert_eq!(uncapped["result"]["structuredContent"]["thresholds"]["repeat_ms"], 45000);
        assert_eq!(uncapped["result"]["structuredContent"]["thresholds"]["snap_ms"], 45000);
        assert_eq!(uncapped["result"]["structuredContent"]["thresholds"]["stream_chunk_bytes"], 16777216);
        assert_eq!(uncapped["result"]["structuredContent"]["thresholds"]["audio_working_bytes"], 4194304);
        assert_eq!(uncapped["result"]["structuredContent"]["effective_stream_chunk_bytes"], 16777216);
        assert_eq!(uncapped["result"]["structuredContent"]["effective_audio_working_bytes"], 4194304);
        let bad_chunk = call(
            "tools/call",
            json!({
                "name": "ad_breaks",
                "arguments": {
                    "action": "analyze",
                    "source": source,
                    "stream_chunk_bytes": -1
                }
            }),
        );
        assert_eq!(bad_chunk["result"]["isError"], true, "negative stream_chunk_bytes must fail locally: {bad_chunk}");
        assert_eq!(call("ping", json!({}))["result"], json!({}));
        let first = call("ad_breaks", json!({"action":"analyze","source":source}));
        assert_eq!(first["result"]["breaks"][0]["start_ms"], 5500, "{first}");
        let output = data.path.join("rpc.wav");
        let invalid = call("ad_breaks", json!({"action":"export","source":source,"output":output,
            "cuts":[{"start_ms":80,"end_ms":20}]}));
        assert_eq!(invalid["error"]["code"], -32602);
        assert!(!output.exists());
        assert_eq!(call("ping", json!({}))["result"], json!({}));
        assert!(call("live_chapter_markers", json!({"action":"status"})).get("result").is_some());
        let result = call("tools/call", json!({"name":"ad_breaks","arguments":{"input":{
            "action":"export","source":source,"output":output,"cuts":[],
            "markers":[{"at_ms":4200,"label":"Intro"}]}}}));
        assert_eq!(result["result"]["isError"], false, "{result}");
        assert_eq!(result["result"]["structuredContent"]["markers"][1]["label"], "Intro");
        assert_eq!(fs::read(output).unwrap(),fs::read(source).unwrap());
    }

    #[test]
    fn the_iso_archive_tool_carries_a_closed_schema() {
        let desktop = Desktop::default();
        let tools = desktop.build_tools(false, None);
        let entry = tools
            .iter()
            .find(|entry| entry["name"] == crate::iso_archive::OPERATION)
            .expect("the archive is offered as a tool");
        assert_eq!(
            entry["inputSchema"]["additionalProperties"],
            json!(false),
            "the archive schema admits no field it does not name"
        );
        let properties = entry["inputSchema"]["properties"]
            .as_object()
            .expect("the archive schema carries properties");
        assert!(
            properties.contains_key("input"),
            "the wrapped operation contract exposes the input envelope"
        );
        assert_eq!(
            properties.len(),
            crate::iso_archive::REQUEST_FIELDS.len() + 1,
            "the schema names every field the archive accepts plus the input envelope"
        );
        let direct = entry["inputSchema"]["oneOf"][1]["properties"]["input"]["anyOf"][0]
            ["properties"]
            .as_object()
            .expect("the direct archive schema carries properties");
        assert_eq!(
            direct.len(),
            crate::iso_archive::REQUEST_FIELDS.len(),
            "the direct schema names every field the archive accepts and nothing else"
        );
        for field in crate::iso_archive::REQUEST_FIELDS {
            assert!(
                properties.contains_key(*field) && direct.contains_key(*field),
                "the archive schema carries the field {field}"
            );
        }
    }

    #[test]
    fn nle_all_discrete_audio_layout_is_uncapped_without_channel_collisions() {
        use disc_library::timeline_edl::{AudioChannel, Rational, Timeline, TrackKind};
        use std::collections::BTreeSet;

        let dir = std::env::temp_dir().join(format!(
            "dl-nle-all-discrete-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        let mut reg = crate::settings_registry::SettingsRegistry::new();
        reg.set_mode(crate::settings_registry::Mode::Professional);
        reg.set_user(
            "nle.interchange_format",
            crate::settings_registry::SettingValue::Text("all".into()),
        )
        .unwrap();
        reg.set_user(
            "nle.audio_track_layout",
            crate::settings_registry::SettingValue::Text("all_discrete".into()),
        )
        .unwrap();
        reg.set_user(
            "nle.timecode_source",
            crate::settings_registry::SettingValue::Text("zero_start".into()),
        )
        .unwrap();

        for (sources, expected) in [(0usize, 1usize), (12, 12), (80, 80)] {
            let media = dir.join(format!("discrete_{sources}.mp4"));
            fs::write(&media, b"placeholder").unwrap();
            let post = finalize_recording_deliverables(&media, 30, 30, &reg, &[], sources);
            assert_eq!(post.interchange_files.len(), 3);

            let xml_path = dir.join(format!("discrete_{sources}.fcpxml"));
            let edl_path = dir.join(format!("discrete_{sources}.edl"));
            let aaf_path = dir.join(format!("discrete_{sources}.aaf"));

            let xml_text = fs::read_to_string(&xml_path).unwrap();
            let parsed_xml = Timeline::from_xml(&xml_text).unwrap();
            let xml_audio: Vec<AudioChannel> = parsed_xml
                .tracks
                .iter()
                .filter_map(|t| match t.kind {
                    TrackKind::Audio(ch) => Some(ch),
                    _ => None,
                })
                .collect();
            assert_eq!(xml_audio.len(), expected, "fcpxml audio count for {sources}");
            let unique_channels: BTreeSet<AudioChannel> = xml_audio.iter().copied().collect();
            assert_eq!(
                unique_channels.len(),
                expected,
                "fcpxml must assign unique (group, index) per channel for {sources}"
            );
            let unique_desigs: BTreeSet<String> =
                xml_audio.iter().map(|c| c.designation()).collect();
            assert_eq!(
                unique_desigs.len(),
                expected,
                "fcpxml must assign unique channel designations for {sources}"
            );

            let edl_text = fs::read_to_string(&edl_path).unwrap();
            let parsed_edl = Timeline::from_edl_text(&edl_text, Rational::from_int(30)).unwrap();
            let edl_audio: Vec<AudioChannel> = parsed_edl
                .tracks
                .iter()
                .filter_map(|t| match t.kind {
                    TrackKind::Audio(ch) => Some(ch),
                    _ => None,
                })
                .collect();
            assert_eq!(edl_audio.len(), expected, "edl audio count for {sources}");
            assert_eq!(edl_audio, xml_audio, "edl and fcpxml channels must match");

            let aaf_text = fs::read_to_string(&aaf_path).unwrap();
            assert!(aaf_text.contains(&format!("name=\"A{expected}\"")));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "Needs dedicated DISC_LIBRARY_DATA for settings"]
    fn settings_grid() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        fs::create_dir_all(home()).unwrap();
        let mut base=Config::load();
        base.dest=home().join("Movies").display().to_string();
        base.ai=home().join("Exchange").display().to_string();
        base.watch=home().join("Inbox").display().to_string();
        let available = device_ids();
        assert!(available.iter().any(|id| id == "cpu"));
        let mut count=0;
        for engine in ["standard","adaptive","queen","exchange"] {
            for height in [0,1080,2160] {
                for bitrate in crate::quality::RATES {
                    for cleanup in crate::quality::TEXTURES {
                        for hardware in [true,false] {
                            // Each previously persisted device must be replaceable
                            // by every currently advertised device.
                            for previous in ["cpu","cuda:0","cuda:1"] {
                              let mut original = base.clone();
                              original.device = previous.into();
                              if !available.iter().any(|id| id == previous) {
                                  assert!(change(&mut original.clone(), &json!({"device":previous})).is_err());
                              }
                              for device in &available {
                                let mut c=original.clone();
                                let args=json!({ "engine":engine, "height":height, "bitrate":bitrate,
                                    "cleanup":cleanup, "hardware":hardware, "device":device });
                                let result=change(&mut c,&args);
                                if height==0 && matches!(engine,"queen"|"exchange"){
                                    assert!(result.is_err());
                                    continue;
                                }
                                result.unwrap();
                                for (key,value) in args.as_object().unwrap(){
                                    assert_eq!(&settings(&c)[key], value);
                                }
                              }
                              if height != 0 || !matches!(engine,"queen"|"exchange") {
                                  count+=1;
                              }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(count,540);
        for mask in 0..32 {
            let mut c=base.clone();
            c.auto=mask&1!=0;
            c.eject=mask&2!=0;
            c.mcp=mask&4!=0;
            c.share=mask&8!=0;
            c.advertise=mask&16!=0;
            crate::queue::save(&home().join("settings"), &c.data()).unwrap();
            assert_eq!(Config::load(),c);
        }
        crate::queue::save(&home().join("settings"),"").unwrap();
        for x in [json!({"height":720}),json!({"device":"gpu"}),json!({"engine":"other"}),
                  json!({"bitrate":"ultra"}),json!({"cleanup":"ultra"})] {
            assert!(change(&mut base.clone(),&x).is_err());
        }
        let d=Desktop::default();
        *d.cfg.lock().unwrap()=Some(base.clone());
        for phase in ["Queued","Scanning","Selecting","DVD menu","Reading","Recovering","Converting","Verifying","Saving","Sending","Checking","Waiting"] {
            *d.jobs.lock().unwrap()=vec![Job{phase:phase.into(),..Default::default()}];
            assert!(d.dispatch("set_configuration",&json!({"height":2160})).is_err());
            assert_eq!(d.cfg.lock().unwrap().as_ref(),Some(&base));
        }
    }

    #[test]
    fn trim_clip_to_window_cuts_single_long_gop_tightly_and_decodes_cleanly() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::{BaselineH264Decoder, RealH264Encoder},
            types::MemoryPolicy,
        };
        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut ring = ReplayBuffer::new(
            ReplayConfig::new(CaptureMode::Standard, 20_000, 16 << 20).unwrap(),
        );
        ring.push(ReplayPacket {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: avcc,
        })
        .unwrap();
        // Simulate a 9.5 s single-GOP stream (one keyframe at t=0, deltas every 200 ms).
        let uv = vec![128u8; (w / 2) * (h / 2)];
        for i in 0..=47u64 {
            let pts_ms = i * 200;
            let luma = (32 + (i * 4) % 180) as u8;
            let y = vec![luma; w * h];
            let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
            ring.push(ReplayPacket {
                kind: if frame.keyframe {
                    PacketKind::KeyFrame
                } else {
                    PacketKind::DeltaFrame
                },
                pts_ms,
                bytes: frame.avcc_sample,
            })
            .unwrap();
        }
        // Raw flush for 5 s covers the whole 9.4 s single GOP; trimming cuts it tightly to ~5 s.
        let flushed = ring.flush(9_400, 5_000).unwrap();
        assert_eq!(flushed.start_ms, 0);
        assert_eq!(flushed.duration_ms, 9_400);

        let trimmed = trim_clip_to_window(flushed, fps, br).unwrap();
        assert!(trimmed.starts_at_keyframe);
        assert!(
            trimmed.duration_ms <= 5_000 && trimmed.duration_ms >= 4_800,
            "expected ~5000 ms trimmed clip, got {} ms",
            trimmed.duration_ms
        );
        assert_eq!(trimmed.extended_by_ms, 0);

        // Every frame in the trimmed clip decodes cleanly from its fresh IDR keyframe.
        let cfg = trimmed
            .packets
            .iter()
            .find(|p| p.kind == PacketKind::Config)
            .expect("config packet");
        let mut dec = BaselineH264Decoder::from_avcc(&cfg.bytes).unwrap();
        let mut decoded_count = 0u64;
        for pkt in &trimmed.packets {
            if matches!(pkt.kind, PacketKind::KeyFrame | PacketKind::DeltaFrame) {
                let pic = dec.decode_avcc_sample(&pkt.bytes).unwrap();
                assert_eq!((pic.width, pic.height), (w, h));
                decoded_count += 1;
            }
        }
        assert_eq!(decoded_count, trimmed.video_packet_count);
        assert!(decoded_count >= 25);
    }

    #[test]
    fn multitrack_replay_save_writes_three_isolated_aac_tracks_into_mp4() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::RealH264Encoder,
            types::MemoryPolicy,
        };
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("multitrack-replay-save");
        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        {
            let st = studio.lock();
            let mut ring = st.replay.lock().unwrap();
            *ring = ReplayBuffer::new(
                ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
            );
            ring.push(ReplayPacket {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: avcc,
            })
            .unwrap();
            let uv = vec![128u8; (w / 2) * (h / 2)];
            // 1024 stereo i16 frames = 4096 bytes per AAC block (21.3 ms at 48 kHz)
            let make_tone = |freq: f64| -> Vec<u8> {
                let mut out = Vec::with_capacity(1024 * 4);
                for s in 0..1024 {
                    let v = ((2.0 * std::f64::consts::PI * freq * s as f64 / 48_000.0).sin()
                        * 12_000.0) as i16;
                    out.extend_from_slice(&v.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            };
            let prog_pcm = make_tone(440.0);
            let mic_pcm = make_tone(880.0);
            let vod_pcm = make_tone(220.0);
            for i in 0..6u64 {
                let pts_ms = i * 33;
                let y = vec![(40 + i * 20) as u8; w * h];
                let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
                ring.push(ReplayPacket {
                    kind: if frame.keyframe {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: frame.avcc_sample,
                })
                .unwrap();
                ring.push(ReplayPacket {
                    kind: PacketKind::Audio,
                    pts_ms,
                    bytes: prog_pcm.clone(),
                })
                .unwrap();
                ring.push(ReplayPacket {
                    kind: PacketKind::AudioAux(1),
                    pts_ms,
                    bytes: mic_pcm.clone(),
                })
                .unwrap();
                ring.push(ReplayPacket {
                    kind: PacketKind::AudioAux(2),
                    pts_ms,
                    bytes: vod_pcm.clone(),
                })
                .unwrap();
            }
        }
        let clip_name = format!("multitrack-replay-{}", now_ms());
        let receipt = studio
            .replay_save(5, None, None, Some(&clip_name), None, None, None, None, None)
            .expect("save multi-track replay MP4");
        assert_eq!(receipt["audio_track_count"], json!(3));
        assert_eq!(
            receipt["audio_tracks"],
            json!(["Program Mix", "Microphone", "VOD Clean"])
        );
        let saved_path = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        assert!(saved_path.is_file());
        let raw = fs::read(&saved_path).expect("read saved MP4");
        let soun_count = raw.windows(4).filter(|w| *w == b"soun").count();
        assert_eq!(soun_count, 3, "expected 3 distinct ISO BMFF soun tracks in replay MP4");
        assert!(raw.windows(b"Program Mix".len()).any(|w| w == b"Program Mix"));
        assert!(raw.windows(b"Microphone".len()).any(|w| w == b"Microphone"));
        assert!(raw.windows(b"VOD Clean".len()).any(|w| w == b"VOD Clean"));
        let _ = fs::remove_file(&saved_path);
    }

    /// A scratch folder inside the system temp directory, removed by the test.
    fn replay_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-library-replay-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Fill one studio replay ring with a real encoded program: a configuration
    /// packet, six H.264 pictures on a 33 ms cadence and one stereo audio packet
    /// per picture.
    fn push_replay_program(studio: &Studio) {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::RealH264Encoder,
            types::MemoryPolicy,
        };
        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let st = studio.lock();
        let mut ring = st.replay.lock().unwrap();
        *ring = ReplayBuffer::new(
            ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
        );
        ring.push(ReplayPacket {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: avcc,
        })
        .unwrap();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let pcm = {
            let mut out = Vec::with_capacity(1024 * 4);
            for s in 0..1024 {
                let v = ((2.0 * std::f64::consts::PI * 440.0 * s as f64 / 48_000.0).sin()
                    * 12_000.0) as i16;
                out.extend_from_slice(&v.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        for i in 0..6u64 {
            let pts_ms = i * 33;
            let y = vec![(40 + i * 20) as u8; w * h];
            let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
            ring.push(ReplayPacket {
                kind: if frame.keyframe {
                    PacketKind::KeyFrame
                } else {
                    PacketKind::DeltaFrame
                },
                pts_ms,
                bytes: frame.avcc_sample,
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms,
                bytes: pcm.clone(),
            })
            .unwrap();
        }
    }

    fn filled_replay_studio() -> Studio {
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        push_replay_program(&studio);
        studio
    }

    #[test]
    fn replay_save_writes_mkv_with_video_and_audio_tracks() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-mkv");
        let out = replay_test_dir("mkv");
        let studio = filled_replay_studio();
        let receipt = studio
            .replay_save(
                5,
                None,
                None,
                None,
                None,
                None,
                Some("mkv"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("save MKV replay clip");
        assert_eq!(receipt["format"], json!("mkv"));
        assert_eq!(receipt["output_directory"], json!(out.display().to_string()));
        let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        assert!(saved.is_file());
        let raw = fs::read(&saved).expect("read MKV");
        assert_eq!(&raw[..4], &[0x1A, 0x45, 0xDF, 0xA3], "EBML magic");
        let demuxed =
            crate::media_pipeline::mkv::read_mkv_media(&saved).expect("demux MKV");
        let video = demuxed
            .tracks
            .iter()
            .find(|t| t.track_type == 1)
            .expect("video track");
        assert_eq!(video.codec_id, "V_MPEG4/ISO/AVC");
        assert!(!video.codec_private.is_empty(), "video track carries its avcC record");
        let audio = demuxed
            .tracks
            .iter()
            .find(|t| t.track_type == 2)
            .expect("audio track");
        assert_eq!(audio.codec_id, "A_AAC");
        let video_blocks: Vec<_> = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == video.track_number)
            .collect();
        assert!(!video_blocks.is_empty());
        assert!(video_blocks.windows(2).all(|pair| pair[1].pts_ms >= pair[0].pts_ms));
        assert!(video_blocks.first().expect("first block").keyframe);
        let audio_blocks = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == audio.track_number)
            .count();
        assert!(audio_blocks > 0, "the audio track carries encoded frames");
        // The first video block decodes cleanly from the track's own configuration.
        let mut dec =
            crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.codec_private)
                .unwrap();
        let pic = dec
            .decode_avcc_sample(&video_blocks.first().expect("first block").data)
            .unwrap();
        assert_eq!((pic.width, pic.height), (64, 64));
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_writes_mov_with_quicktime_brand() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-mov");
        let out = replay_test_dir("mov");
        let studio = filled_replay_studio();
        let receipt = studio
            .replay_save(
                5,
                None,
                None,
                None,
                None,
                None,
                Some("MOV"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("save MOV replay clip");
        assert_eq!(receipt["format"], json!("mov"));
        let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        let raw = fs::read(&saved).expect("read MOV");
        assert!(raw.windows(4).any(|w| w == b"ftyp"));
        assert!(raw.windows(4).any(|w| w == b"qt  "), "QuickTime major brand");
        assert!(raw.windows(4).any(|w| w == b"moov"));
        assert!(raw.windows(4).any(|w| w == b"mdat"));
        let tracks = crate::media_pipeline::mp4::read_tracks(&saved).expect("read MOV tracks");
        assert!(tracks.iter().any(|t| t.is_video()));
        assert!(tracks.iter().any(|t| t.is_audio()));
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_honors_output_dir_and_name_pattern() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-naming");
        let out = replay_test_dir("naming");
        let studio = filled_replay_studio();
        let receipt = studio
            .replay_save(
                5,
                None,
                None,
                Some("Highlight"),
                None,
                None,
                None,
                Some(out.to_str().unwrap()),
                Some("{name}-{date}"),
            )
            .expect("save named replay clip");
        let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        assert_eq!(saved.parent(), Some(out.as_path()));
        let stem = saved.file_stem().unwrap().to_str().unwrap().to_owned();
        assert!(stem.starts_with("Highlight-"), "unexpected stem {stem}");
        // A second save with the same name must not replace the first clip.
        push_replay_program(&studio);
        let second = studio
            .replay_save(
                5,
                None,
                None,
                Some("Highlight"),
                None,
                None,
                None,
                Some(out.to_str().unwrap()),
                Some("{name}-{date}"),
            )
            .expect("save second replay clip");
        let second_path = PathBuf::from(second["saved"].as_str().expect("saved path"));
        assert_ne!(second_path, saved);
        assert!(saved.is_file(), "the first clip survives");
        assert!(second_path.is_file());
        let second_stem = second_path.file_stem().unwrap().to_str().unwrap();
        assert!(second_stem.starts_with("Highlight-"), "unexpected stem {second_stem}");
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_rejects_unknown_container() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-bad-container");
        let out = replay_test_dir("bad-container");
        let studio = filled_replay_studio();
        let error = studio
            .replay_save(
                5,
                None,
                None,
                None,
                None,
                None,
                Some("avi"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect_err("avi is not a replay container");
        assert!(error.contains("mp4, mkv or mov"), "{error}");
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_rejects_unknown_pattern_token() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-bad-token");
        let out = replay_test_dir("bad-token");
        let studio = filled_replay_studio();
        let error = studio
            .replay_save(
                5,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(out.to_str().unwrap()),
                Some("{timestmap}"),
            )
            .expect_err("a typo token is refused");
        assert!(error.contains("unknown token"), "{error}");
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_rebases_late_session_mkv_timestamps_and_preserves_av_offset() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::RealH264Encoder,
            types::MemoryPolicy,
        };
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-late-session-mkv");
        let out = replay_test_dir("late-session-mkv");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();

        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

        // Simulate a clip flushed 1 hour (3,600,000 ms) into a rolling session,
        // with irregular frame spacing (including a delayed 67 ms tick) and two
        // audio tracks starting at distinct A/V offsets (+20 ms and +5 ms).
        let base_pts: u64 = 3_600_000;
        let video_offsets: [u64; 5] = [0, 33, 100, 133, 200];
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let pcm_one_frame = {
            let mut buf = Vec::with_capacity(1024 * 4);
            for s in 0..1024 {
                let v = ((2.0 * std::f64::consts::PI * 440.0 * s as f64 / 48_000.0).sin()
                    * 12_000.0) as i16;
                buf.extend_from_slice(&v.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        };
        {
            let st = studio.lock();
            let mut ring = st.replay.lock().unwrap();
            *ring = ReplayBuffer::new(
                ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
            );
            ring.push(ReplayPacket {
                kind: PacketKind::Config,
                pts_ms: base_pts,
                bytes: avcc,
            })
            .unwrap();
            for (idx, &offset) in video_offsets.iter().enumerate() {
                let pts_ms = base_pts + offset;
                let y = vec![(40 + idx * 25) as u8; w * h];
                let (frame, _) =
                    enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, idx == 0);
                ring.push(ReplayPacket {
                    kind: if frame.keyframe {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: frame.avcc_sample,
                })
                .unwrap();
            }
            // Track 0 starts +20 ms after first video frame.
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms: base_pts + 20,
                bytes: pcm_one_frame.clone(),
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms: base_pts + 41,
                bytes: pcm_one_frame.clone(),
            })
            .unwrap();
            // Track 1 (Microphone) starts +5 ms after first video frame.
            ring.push(ReplayPacket {
                kind: PacketKind::AudioAux(1),
                pts_ms: base_pts + 5,
                bytes: pcm_one_frame,
            })
            .unwrap();
        }

        let receipt = studio
            .replay_save(
                5,
                None,
                None,
                Some("late-session"),
                None,
                None,
                Some("mkv"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("save late-session MKV replay clip");
        let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        let demuxed = crate::media_pipeline::mkv::read_mkv_media(&saved).expect("demux MKV");

        let min_pts = demuxed.blocks.iter().map(|b| b.pts_ms).min().expect("blocks");
        assert_eq!(min_pts, 0, "rebased MKV must start at epoch origin 0, got {min_pts}");
        assert_eq!(
            demuxed.duration_ms, 233,
            "MKV segment duration must reflect clip span (200 + 33 ms), not session clock"
        );

        let video_track = demuxed.tracks.iter().find(|t| t.track_type == 1).expect("video");
        let video_pts: Vec<u64> = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == video_track.track_number)
            .map(|b| b.pts_ms)
            .collect();
        assert_eq!(video_pts, vec![0, 33, 100, 133, 200]);

        let audio_tracks: Vec<_> = demuxed.tracks.iter().filter(|t| t.track_type == 2).collect();
        assert_eq!(audio_tracks.len(), 2, "both audio tracks preserved");
        let track0_first = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == audio_tracks[0].track_number)
            .map(|b| b.pts_ms)
            .min()
            .expect("track 0 blocks");
        let track1_first = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == audio_tracks[1].track_number)
            .map(|b| b.pts_ms)
            .min()
            .expect("track 1 blocks");
        assert_eq!(track0_first, 20, "track 0 +20 ms A/V offset preserved");
        assert_eq!(track1_first, 5, "track 1 +5 ms A/V offset preserved");

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_rebases_mkv_when_audio_leads_video() {
        use crate::media_pipeline::{
            aac::{AacEncoder, AacPcmStream},
            compute::ComputeTopology,
            h264::RealH264Encoder,
            types::MemoryPolicy,
        };
        let out = replay_test_dir("audio-leads-mkv");
        let saved = out.join("audio-leads.mkv");

        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];

        // Audio starts 15 ms earlier than video at 2 hours into session.
        let video_base: u64 = 7_200_000;
        let audio_base: u64 = 7_199_985;
        let mut video_samples = Vec::new();
        for i in 0..3u64 {
            let pts_ms = video_base + i * 33;
            let y = vec![(60 + i * 20) as u8; w * h];
            let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
            video_samples.push(ReplayVideoSample {
                pts_ms,
                keyframe: frame.keyframe,
                bytes: frame.avcc_sample,
            });
        }
        let aac = AacEncoder::new(48_000, 2, 128);
        let asc = aac.audio_specific_config();
        let mut aac_stream = AacPcmStream::new(aac);
        let frames: Vec<(u64, Vec<u8>)> = aac_stream
            .push(&vec![0i16; 1024 * 2])
            .into_iter()
            .map(|f| (f.pts_us, f.data))
            .collect();
        let mut audio_tracks = std::collections::BTreeMap::new();
        audio_tracks.insert(
            0u32,
            ReplayAudioTrack {
                label: "Sound".to_owned(),
                language: *b"und",
                sample_rate: 48_000,
                channels: 2,
                configuration: asc,
                first_pts_ms: Some(audio_base),
                frames,
            },
        );

        write_replay_mkv(
            &saved,
            w as u32,
            h as u32,
            fps,
            33,
            &avcc,
            video_samples,
            audio_tracks,
        )
        .expect("write audio-leading MKV");
        let demuxed = crate::media_pipeline::mkv::read_mkv_media(&saved).expect("demux MKV");

        let video_track = demuxed.tracks.iter().find(|t| t.track_type == 1).expect("video");
        let audio_track = demuxed.tracks.iter().find(|t| t.track_type == 2).expect("audio");
        let first_video = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == video_track.track_number)
            .map(|b| b.pts_ms)
            .min()
            .expect("video blocks");
        let first_audio = demuxed
            .blocks
            .iter()
            .filter(|b| b.track_number == audio_track.track_number)
            .map(|b| b.pts_ms)
            .min()
            .expect("audio blocks");
        assert_eq!(first_audio, 0, "earliest audio packet starts at 0");
        assert_eq!(first_video, 15, "video starts at +15 ms preserving audio lead");
        assert_eq!(
            demuxed.duration_ms, 114,
            "MKV duration must be rebased span (15 + 66 + 33 = 114 ms)"
        );

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn write_replay_mkv_uses_sibling_staging_and_refuses_existing_destination() {
        use crate::media_pipeline::{
            aac::{AacEncoder, AacPcmStream},
            compute::ComputeTopology,
            h264::{BaselineH264Decoder, RealH264Encoder},
            types::MemoryPolicy,
        };
        let out = replay_test_dir("mkv-no-replace-staging");
        let existing = out.join("existing-clip.mkv");
        let sentinel = b"EXISTING-MKV-CLIP-MUST-SURVIVE-UNMODIFIED";
        fs::write(&existing, sentinel).unwrap();

        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let build_samples = |enc: &mut RealH264Encoder| -> (Vec<ReplayVideoSample>, std::collections::BTreeMap<u32, ReplayAudioTrack>) {
            let mut video = Vec::new();
            for i in 0..3u64 {
                let pts_ms = i * 33;
                let y = vec![(50 + i * 30) as u8; w * h];
                let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
                video.push(ReplayVideoSample {
                    pts_ms,
                    keyframe: frame.keyframe,
                    bytes: frame.avcc_sample,
                });
            }
            let aac = AacEncoder::new(48_000, 2, 128);
            let asc = aac.audio_specific_config();
            let mut stream = AacPcmStream::new(aac);
            let mut frames: Vec<(u64, Vec<u8>)> = stream
                .push(&vec![1000i16; 1024 * 2])
                .into_iter()
                .map(|f| (f.pts_us, f.data))
                .collect();
            for f in stream.finish() {
                frames.push((f.pts_us, f.data));
            }
            let mut audio = std::collections::BTreeMap::new();
            audio.insert(
                0u32,
                ReplayAudioTrack {
                    label: "Sound".to_owned(),
                    language: *b"und",
                    sample_rate: 48_000,
                    channels: 2,
                    configuration: asc,
                    first_pts_ms: Some(0),
                    frames,
                },
            );
            (video, audio)
        };

        let (v1, a1) = build_samples(&mut enc);
        let err = write_replay_mkv(&existing, w as u32, h as u32, fps, 33, &avcc, v1, a1)
            .expect_err("write_replay_mkv must refuse to overwrite an existing file");
        assert!(err.contains("already exists"), "unexpected error: {err}");
        assert_eq!(
            fs::read(&existing).unwrap(),
            sentinel,
            "existing destination must remain byte-for-byte intact"
        );
        let staging_leftovers: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(staging_leftovers.is_empty(), "no staging files may remain");

        let fresh = out.join("fresh-clip.mkv");
        let (v2, a2) = build_samples(&mut enc);
        write_replay_mkv(&fresh, w as u32, h as u32, fps, 33, &avcc, v2, a2)
            .expect("write_replay_mkv publishes to free destination");
        let demuxed = crate::media_pipeline::mkv::read_mkv_media(&fresh).expect("demux fresh MKV");
        let vtrack = demuxed.tracks.iter().find(|t| t.track_type == 1).expect("video");
        let vblock = demuxed
            .blocks
            .iter()
            .find(|b| b.track_number == vtrack.track_number)
            .expect("video block");
        let mut dec = BaselineH264Decoder::from_avcc(&vtrack.codec_private).unwrap();
        let pic = dec.decode_avcc_sample(&vblock.data).unwrap();
        assert_eq!((pic.width, pic.height), (64, 64));
        let staging_leftovers: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(staging_leftovers.is_empty(), "no staging files may remain after publish");
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn publish_unique_replay_retries_on_atomic_race_and_supports_hard_link_fallback() {
        use std::io::Write;
        let out = replay_test_dir("mkv-race-and-fallback");
        let (mut file, mut staging) =
            create_replay_staging_file(&out, "Highlight", "mkv").unwrap();
        let payload = b"REAL-STAGED-MKV-PAYLOAD";
        file.write_all(payload).unwrap();
        file.flush().unwrap();
        file.sync_data().unwrap();
        drop(file);

        // Simulate a TOCTOU race where another writer creates `Highlight.mkv`
        // right before the atomic move executes on attempt 0.
        let racing_sentinel = b"RACED-CLIP-MUST-NOT-BE-REPLACED";
        let mut raced = false;
        let published = publish_unique_replay_with(
            &mut staging,
            &out,
            "Highlight",
            "mkv",
            |src, dst| {
                if !raced {
                    raced = true;
                    fs::write(dst, racing_sentinel)?;
                }
                disc_os_ffi::fs::atomic_move_no_replace(src, dst)
            },
            |src, dst| fs::hard_link(src, dst),
        )
        .expect("race retries onto a unique non-colliding path");
        let raced_path = out.join("Highlight.mkv");
        assert_ne!(published, raced_path);
        assert_eq!(fs::read(&raced_path).unwrap(), racing_sentinel);
        assert_eq!(fs::read(&published).unwrap(), payload);

        // Verify Unsupported -> hard_link fallback publishes cleanly and
        // unlinks the sibling staging file without replacing existing files.
        let (mut file2, mut staging2) =
            create_replay_staging_file(&out, "Fallback", "mkv").unwrap();
        let payload2 = b"HARD-LINK-FALLBACK-PAYLOAD";
        file2.write_all(payload2).unwrap();
        file2.flush().unwrap();
        file2.sync_data().unwrap();
        drop(file2);
        let fallback_dst = out.join("Fallback.mkv");
        publish_replay_staged_with(
            &mut staging2,
            &fallback_dst,
            |_src, _dst| Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "no renameat2")),
            |src, dst| fs::hard_link(src, dst),
        )
        .expect("hard_link fallback publishes cleanly");
        assert_eq!(fs::read(&fallback_dst).unwrap(), payload2);
        let leftovers: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(leftovers.is_empty(), "all staging siblings cleaned up");
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_mkv_stages_and_publishes_without_replacing_existing_clip() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-mkv-no-replace");
        let out = replay_test_dir("mkv-public-no-replace");
        let studio = filled_replay_studio();

        // 1. Live ring MKV replay save when `Protected.mkv` already exists.
        let existing_ring = out.join("Protected.mkv");
        let sentinel_ring = b"EXISTING-RING-MKV-SENTINEL";
        fs::write(&existing_ring, sentinel_ring).unwrap();
        let receipt = studio
            .replay_save(
                5,
                None,
                None,
                Some("Protected"),
                None,
                None,
                Some("mkv"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("ring MKV replay save succeeds without replacing existing clip");
        let saved_ring = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        assert_ne!(saved_ring, existing_ring);
        assert_eq!(fs::read(&existing_ring).unwrap(), sentinel_ring);
        let demux_ring = crate::media_pipeline::mkv::read_mkv_media(&saved_ring)
            .expect("demux newly published ring MKV");
        assert!(demux_ring.tracks.iter().any(|t| t.track_type == 1));
        assert!(demux_ring.tracks.iter().any(|t| t.track_type == 2));

        // 2. source_wav MKV replay save when `ProtectedWav.mkv` already exists.
        let wav_path = out.join("source-tone.wav");
        let mut wav = Vec::new();
        let sr: u32 = 48_000;
        let frames: u32 = 4_800;
        let data_bytes = frames * 4;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let s = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / f64::from(sr)).sin()
                * 10_000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
            wav.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(&wav_path, wav).unwrap();
        let existing_wav = out.join("ProtectedWav.mkv");
        let sentinel_wav = b"EXISTING-WAV-MKV-SENTINEL";
        fs::write(&existing_wav, sentinel_wav).unwrap();
        let wav_receipt = studio
            .replay_save(
                1,
                Some(64),
                Some(64),
                Some("ProtectedWav"),
                Some(wav_path.to_str().unwrap()),
                None,
                Some("mkv"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("source_wav MKV replay save succeeds without replacing existing clip");
        let saved_wav = PathBuf::from(wav_receipt["saved"].as_str().expect("saved wav path"));
        assert_ne!(saved_wav, existing_wav);
        assert_eq!(fs::read(&existing_wav).unwrap(), sentinel_wav);
        let demux_wav = crate::media_pipeline::mkv::read_mkv_media(&saved_wav)
            .expect("demux newly published source_wav MKV");
        assert!(demux_wav.tracks.iter().any(|t| t.track_type == 1));
        assert!(demux_wav.tracks.iter().any(|t| t.track_type == 2));

        let leftovers: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(leftovers.is_empty(), "no staging siblings left behind in {out:?}");
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_preserves_av_offsets_in_mp4_and_mov_when_video_leads() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::RealH264Encoder,
            mp4::read_tracks,
            types::MemoryPolicy,
        };
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-av-offsets-mp4-mov");
        let out = replay_test_dir("av-offsets-mp4-mov");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();

        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

        let base_pts: u64 = 3_600_000;
        let video_offsets: [u64; 5] = [0, 33, 100, 133, 200];
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let pcm_one_frame = {
            let mut buf = Vec::with_capacity(1024 * 4);
            for s in 0..1024 {
                let v = ((2.0 * std::f64::consts::PI * 440.0 * s as f64 / 48_000.0).sin()
                    * 12_000.0) as i16;
                buf.extend_from_slice(&v.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        };
        {
            let st = studio.lock();
            let mut ring = st.replay.lock().unwrap();
            *ring = ReplayBuffer::new(
                ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
            );
            ring.push(ReplayPacket {
                kind: PacketKind::Config,
                pts_ms: base_pts,
                bytes: avcc,
            })
            .unwrap();
            for (idx, &offset) in video_offsets.iter().enumerate() {
                let pts_ms = base_pts + offset;
                let y = vec![(40 + idx * 25) as u8; w * h];
                let (frame, _) =
                    enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, idx == 0);
                ring.push(ReplayPacket {
                    kind: if frame.keyframe {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: frame.avcc_sample,
                })
                .unwrap();
            }
            // Track 0 starts +20 ms after first video frame; Track 1 starts +5 ms after.
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms: base_pts + 20,
                bytes: pcm_one_frame.clone(),
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms: base_pts + 41,
                bytes: pcm_one_frame.clone(),
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::AudioAux(1),
                pts_ms: base_pts + 5,
                bytes: pcm_one_frame,
            })
            .unwrap();
        }

        for container in ["mp4", "mov"] {
            let receipt = studio
                .replay_save(
                    5,
                    None,
                    None,
                    Some(&format!("video-leads-{container}")),
                    None,
                    None,
                    Some(container),
                    Some(out.to_str().unwrap()),
                    None,
                )
                .unwrap_or_else(|e| panic!("save {container} replay clip: {e}"));
            let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
            assert_eq!(receipt["format"], json!(container));
            if container == "mov" {
                let raw = fs::read(&saved).expect("read mov");
                assert!(raw.windows(4).any(|w| w == b"qt  "), "MOV carries qt brand");
            }
            let tracks = read_tracks(&saved).expect("read saved MP4/MOV tracks");
            let video = tracks.iter().find(|t| t.is_video()).expect("video track");
            let audios: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(audios.len(), 2, "{container}: both audio tracks preserved");
            assert_eq!(
                video.start_delay_ms, 0,
                "{container}: video starts at origin 0"
            );
            assert_eq!(
                video.sample_durations,
                vec![33, 67, 33, 67, 33],
                "{container}: irregular capture video durations preserved"
            );
            assert_eq!(
                audios[0].start_delay_ms, 20,
                "{container}: track 0 +20 ms audio start offset must be preserved via elst"
            );
            assert_eq!(
                audios[1].start_delay_ms, 5,
                "{container}: track 1 +5 ms audio start offset must be preserved via elst"
            );
            for (idx, audio) in audios.iter().enumerate() {
                assert!(
                    audio.sample_durations.iter().all(|&d| d == 1024),
                    "{container}: audio track {idx} stts durations must remain 1024 ticks"
                );
            }
            let decoded = crate::footage::read(&saved)
                .unwrap_or_else(|e| panic!("{container}: saved file must decode cleanly: {e}"));
            assert_eq!(decoded.frames.len(), 5, "{container}: all 5 video frames decode");
        }

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_preserves_av_offsets_in_mp4_and_mov_when_audio_leads_video() {
        use crate::media_pipeline::{
            aac::{AacEncoder, AacPcmStream},
            compute::ComputeTopology,
            h264::RealH264Encoder,
            mp4::read_tracks,
            types::MemoryPolicy,
        };
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-audio-leads-mp4-mov");
        let out = replay_test_dir("audio-leads-mp4-mov");

        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];

        // 1) Direct write_replay_mp4 with two audio tracks starting BEFORE video:
        //    Audio 0 at t - 15 ms, Audio 1 at t - 5 ms, Video at t.
        let video_base: u64 = 7_200_000;
        let mut video_samples = Vec::new();
        for i in 0..3u64 {
            let pts_ms = video_base + i * 33;
            let y = vec![(60 + i * 20) as u8; w * h];
            let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
            video_samples.push(ReplayVideoSample {
                pts_ms,
                keyframe: frame.keyframe,
                bytes: frame.avcc_sample,
            });
        }
        let make_aac_track = |label: &str, first_pts_ms: u64| {
            let aac = AacEncoder::new(48_000, 2, 128);
            let asc = aac.audio_specific_config();
            let mut aac_stream = AacPcmStream::new(aac);
            let frames: Vec<(u64, Vec<u8>)> = aac_stream
                .push(&vec![0i16; 1024 * 2])
                .into_iter()
                .map(|f| (f.pts_us, f.data))
                .collect();
            ReplayAudioTrack {
                label: label.to_owned(),
                language: *b"und",
                sample_rate: 48_000,
                channels: 2,
                configuration: asc,
                first_pts_ms: Some(first_pts_ms),
                frames,
            }
        };
        let mut audio_tracks = std::collections::BTreeMap::new();
        audio_tracks.insert(0u32, make_aac_track("Program Mix", video_base - 15));
        audio_tracks.insert(1u32, make_aac_track("Microphone", video_base - 5));

        for ext in ["mp4", "mov"] {
            let saved = out.join(format!("audio-leads.{ext}"));
            write_replay_mp4(
                &saved,
                w as u32,
                h as u32,
                fps,
                33,
                &avcc,
                &video_samples,
                &audio_tracks,
            )
            .unwrap_or_else(|e| panic!("write audio-leading {ext}: {e}"));
            if ext == "mov" {
                let raw = fs::read(&saved).expect("read mov");
                assert!(raw.windows(4).any(|w| w == b"qt  "), "MOV carries qt brand");
            }
            let tracks = read_tracks(&saved).expect("read audio-leading MP4/MOV");
            let video = tracks.iter().find(|t| t.is_video()).expect("video track");
            let audios: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(audios.len(), 2, "{ext}: two audio tracks present");
            assert_eq!(audios[0].start_delay_ms, 0, "{ext}: earliest audio starts at 0");
            assert_eq!(
                audios[1].start_delay_ms, 10,
                "{ext}: second audio starts at +10 ms relative to earliest audio"
            );
            assert_eq!(
                video.start_delay_ms, 15,
                "{ext}: video delayed by +15 ms to preserve audio lead"
            );
            for (idx, audio) in audios.iter().enumerate() {
                assert!(
                    audio.sample_durations.iter().all(|&d| d == 1024),
                    "{ext}: audio track {idx} stts durations must remain 1024 ticks"
                );
            }
            let decoded = crate::footage::read(&saved)
                .unwrap_or_else(|e| panic!("{ext}: audio-leading file must decode cleanly: {e}"));
            assert_eq!(decoded.frames.len(), 3, "{ext}: all 3 video frames decode");
        }

        // 2) End-to-end Studio::replay_save with mixed zero and non-zero track
        //    offsets (Track 0 aligned with video at 0 ms, Track 1 offset +35 ms).
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        let pcm_one_frame = {
            let mut buf = Vec::with_capacity(1024 * 4);
            for s in 0..1024 {
                let v = ((2.0 * std::f64::consts::PI * 330.0 * s as f64 / 48_000.0).sin()
                    * 10_000.0) as i16;
                buf.extend_from_slice(&v.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        };
        {
            let st = studio.lock();
            let mut ring = st.replay.lock().unwrap();
            *ring = ReplayBuffer::new(
                ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
            );
            ring.push(ReplayPacket {
                kind: PacketKind::Config,
                pts_ms: video_base,
                bytes: avcc,
            })
            .unwrap();
            for sample in &video_samples {
                ring.push(ReplayPacket {
                    kind: if sample.keyframe {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms: sample.pts_ms,
                    bytes: sample.bytes.clone(),
                })
                .unwrap();
            }
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms: video_base,
                bytes: pcm_one_frame.clone(),
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::AudioAux(1),
                pts_ms: video_base + 35,
                bytes: pcm_one_frame,
            })
            .unwrap();
        }
        for container in ["mp4", "mov"] {
            let receipt = studio
                .replay_save(
                    5,
                    None,
                    None,
                    Some(&format!("studio-mixed-offsets-{container}")),
                    None,
                    None,
                    Some(container),
                    Some(out.to_str().unwrap()),
                    None,
                )
                .unwrap_or_else(|e| panic!("studio mixed-offset {container} save: {e}"));
            let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
            let tracks = read_tracks(&saved).expect("read studio mixed-offset MP4/MOV");
            let video = tracks.iter().find(|t| t.is_video()).expect("video");
            let audios: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(audios.len(), 2, "{container}: both audio tracks preserved");
            assert_eq!(video.start_delay_ms, 0, "{container}: video at 0 ms");
            assert_eq!(audios[0].start_delay_ms, 0, "{container}: aligned track 0 at 0 ms");
            assert_eq!(
                audios[1].start_delay_ms, 35,
                "{container}: auxiliary track 1 offset +35 ms preserved"
            );
        }

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_succeeds_with_short_audio_under_one_aac_frame() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::RealH264Encoder,
            types::MemoryPolicy,
        };
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-short-audio");
        let out = replay_test_dir("short-audio");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();

        let (w, h, fps, br) = (64usize, 64usize, 30u32, 500u32);
        let mut enc = RealH264Encoder::new(w, h, fps, br);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let base_pts: u64 = 900_000;

        // Track 0: 256 stereo samples (1024 bytes, strictly < 1024-sample AAC frame).
        let mut short_track0 = Vec::with_capacity(256 * 4);
        for s in 0..256 {
            let v = ((2.0 * std::f64::consts::PI * 440.0 * s as f64 / 48_000.0).sin()
                * 10_000.0) as i16;
            short_track0.extend_from_slice(&v.to_le_bytes());
            short_track0.extend_from_slice(&v.to_le_bytes());
        }
        // Track 1: 101 stereo samples + 2 trailing odd bytes (tests both <1 AAC frame and byte trim).
        let mut short_odd_track1 = vec![0u8; 101 * 4 + 2];
        short_odd_track1[0] = 0x34;
        short_odd_track1[1] = 0x12;
        // Track 2: empty audio packet (0 bytes, tests clean silence fallback).
        let empty_track2: Vec<u8> = Vec::new();

        {
            let st = studio.lock();
            let mut ring = st.replay.lock().unwrap();
            *ring = ReplayBuffer::new(
                ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
            );
            ring.push(ReplayPacket {
                kind: PacketKind::Config,
                pts_ms: base_pts,
                bytes: avcc,
            })
            .unwrap();
            for i in 0..4u64 {
                let pts_ms = base_pts + i * 33;
                let y = vec![(50 + i * 30) as u8; w * h];
                let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
                ring.push(ReplayPacket {
                    kind: if frame.keyframe {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: frame.avcc_sample,
                })
                .unwrap();
            }
            ring.push(ReplayPacket {
                kind: PacketKind::Audio,
                pts_ms: base_pts + 10,
                bytes: short_track0,
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::AudioAux(1),
                pts_ms: base_pts + 15,
                bytes: short_odd_track1,
            })
            .unwrap();
            ring.push(ReplayPacket {
                kind: PacketKind::AudioAux(2),
                pts_ms: base_pts + 20,
                bytes: empty_track2,
            })
            .unwrap();
        }

        for container in ["mkv", "mp4", "mov"] {
            let receipt = studio
                .replay_save(
                    5,
                    None,
                    None,
                    Some(&format!("short-{container}")),
                    None,
                    None,
                    Some(container),
                    Some(out.to_str().unwrap()),
                    None,
                )
                .unwrap_or_else(|e| panic!("short-audio {container} save must succeed: {e}"));
            assert_eq!(receipt["format"], json!(container));
            let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
            assert!(saved.is_file(), "{container} output exists");
            if container == "mkv" {
                let demuxed =
                    crate::media_pipeline::mkv::read_mkv_media(&saved).expect("demux short MKV");
                assert_eq!(
                    demuxed.blocks.iter().map(|b| b.pts_ms).min(),
                    Some(0),
                    "short-audio MKV starts at 0"
                );
                let audio_tracks: Vec<_> =
                    demuxed.tracks.iter().filter(|t| t.track_type == 2).collect();
                assert_eq!(audio_tracks.len(), 3, "all 3 short/empty audio tracks emitted");
                for at in &audio_tracks {
                    let count = demuxed
                        .blocks
                        .iter()
                        .filter(|b| b.track_number == at.track_number)
                        .count();
                    assert!(count >= 1, "audio track {} has at least one AAC frame", at.track_number);
                }
            } else {
                let tracks =
                    crate::media_pipeline::mp4::read_tracks(&saved).expect("demux short MP4/MOV");
                assert_eq!(tracks.iter().filter(|t| t.is_video()).count(), 1);
                assert_eq!(tracks.iter().filter(|t| t.is_audio()).count(), 3);
            }
        }

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn sync_replay_budget_preserves_pending_config_across_budget_changes() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sync-replay-budget-pending-cfg");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        let avcc = vec![0x01, 0x42, 0x00, 0x1E, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x42, 0x00, 0x1E];
        {
            let mut st = studio.lock();
            {
                let mut ring = st.replay.lock().unwrap();
                ring.push(ReplayPacket {
                    kind: PacketKind::Config,
                    pts_ms: 42,
                    bytes: avcc.clone(),
                })
                .unwrap();
                assert!(ring.inspect().pending_configuration);
            }
            // Trigger sync_replay_budget across resource mode transitions
            // (Standard -> YOLO -> Standard).
            st.replay_resource_mode = Some(crate::memory_budget::ResourceMode::Yolo);
            st.sync_replay_budget();
            {
                let ring = st.replay.lock().unwrap();
                assert_eq!(ring.config().budget_bytes(), crate::memory_budget::UNBOUNDED_CEILING);
                assert!(
                    ring.inspect().pending_configuration,
                    "sync_replay_budget to YOLO must preserve pending_config"
                );
            }
            st.replay_resource_mode = Some(crate::memory_budget::ResourceMode::Standard);
            st.sync_replay_budget();
            {
                let mut ring = st.replay.lock().unwrap();
                assert!(
                    ring.inspect().pending_configuration,
                    "sync_replay_budget back to Standard must preserve pending_config"
                );
                // The next KeyFrame pairs with the preserved pending Config.
                ring.push(ReplayPacket {
                    kind: PacketKind::KeyFrame,
                    pts_ms: 100,
                    bytes: vec![0, 0, 0, 2, 0x65, 0x88],
                })
                .unwrap();
                let clip = ring.snapshot(100, 5_000).unwrap();
                assert_eq!(clip.packets.len(), 2);
                assert_eq!(clip.packets[0].kind, PacketKind::Config);
                assert_eq!(clip.packets[0].bytes, avcc);
                assert_eq!(clip.packets[1].kind, PacketKind::KeyFrame);
            }
        }
    }

    #[test]
    fn replay_save_supports_more_than_six_audio_tracks_on_real_media() {
        use crate::media_pipeline::{compute::ComputeTopology, h264::RealH264Encoder};

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-multitrack-unbounded");
        let out = replay_test_dir("multitrack-8");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();

        let (w, h) = (64usize, 64usize);
        let mut enc = RealH264Encoder::new(w, h, 30, 800);
        let avcc = enc.avcc_record();
        let topo = ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tone_pcm = |hz: f64| -> Vec<u8> {
            let mut out = Vec::with_capacity(2048 * 4);
            for i in 0..2048usize {
                let s = ((i as f64 / 48_000.0) * hz * std::f64::consts::TAU).sin();
                let sample = (s * 12_000.0) as i16;
                out.extend_from_slice(&sample.to_le_bytes());
                out.extend_from_slice(&sample.to_le_bytes());
            }
            out
        };

        {
            let st = studio.lock();
            let mut ring = st.replay.lock().unwrap();
            *ring = ReplayBuffer::new(
                ReplayConfig::new(CaptureMode::Professional, 15_000, 16 << 20).unwrap(),
            );
            ring.push(ReplayPacket {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: avcc,
            })
            .unwrap();
            for i in 0..4u64 {
                let pts_ms = i * 33;
                let y = vec![(60 + i * 35) as u8; w * h];
                let (frame, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_ms * 1000, i == 0);
                ring.push(ReplayPacket {
                    kind: if frame.keyframe {
                        PacketKind::KeyFrame
                    } else {
                        PacketKind::DeltaFrame
                    },
                    pts_ms,
                    bytes: frame.avcc_sample,
                })
                .unwrap();
            }
            // Push 8 distinct audio tracks (tracks 0..=7, exceeding the old cap of 6).
            for track_idx in 0..8u32 {
                let kind = PacketKind::audio_for_track(track_idx).unwrap();
                ring.push(ReplayPacket {
                    kind,
                    pts_ms: 0,
                    bytes: tone_pcm(220.0 + f64::from(track_idx) * 110.0),
                })
                .unwrap();
            }
        }

        for container in ["mp4", "mov", "mkv"] {
            let receipt = studio
                .replay_save(
                    5,
                    None,
                    None,
                    Some(&format!("eight-tracks-{container}")),
                    None,
                    None,
                    Some(container),
                    Some(out.to_str().unwrap()),
                    None,
                )
                .unwrap_or_else(|e| panic!("8-track {container} replay_save failed: {e}"));
            assert_eq!(receipt["audio_track_count"], json!(8));
            assert!(receipt["snapshot_copy_bytes"].as_u64().unwrap_or(0) > 0);
            let saved = PathBuf::from(receipt["saved"].as_str().unwrap());
            assert!(saved.is_file());
            if container == "mkv" {
                let demuxed = crate::media_pipeline::mkv::read_mkv_media(&saved).unwrap();
                let audio_count = demuxed.tracks.iter().filter(|t| t.track_type == 2).count();
                assert_eq!(audio_count, 8, "MKV carries all 8 audio tracks");
            } else {
                let tracks = crate::media_pipeline::mp4::read_tracks(&saved).unwrap();
                let audio_count = tracks.iter().filter(|t| t.is_audio()).count();
                assert_eq!(audio_count, 8, "{container} carries all 8 audio tracks");
            }
        }

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_accounts_snapshot_copy_bytes_and_honors_yolo_uncapped() {
        let _lock = crate::overrides::test_env_lock();
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-copy-accounting");
        let out = replay_test_dir("copy-accounting");
        let studio = filled_replay_studio();

        let (ring_resident, copy_bytes) = {
            let st = studio.lock();
            let ring = st.replay.lock().unwrap();
            let end_ms = ring.newest_pts_ms();
            (
                ring.resident_bytes(),
                ring.snapshot_copy_bytes(end_ms, 5_000).unwrap(),
            )
        };
        assert!(ring_resident > 0 && copy_bytes > 0);

        // Set a memory ceiling that holds the ring itself, but NOT ring + snapshot copy.
        let tight_ceiling = ring_resident + (copy_bytes / 2).max(1);
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "memory_budget.mode=standard".to_owned(),
        ])
        .unwrap();
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("memory_budget.ceiling_bytes={tight_ceiling}"),
        ])
        .unwrap();
        studio.refresh_settings().unwrap();

        let blocked = studio
            .replay_save(
                5,
                None,
                None,
                Some("blocked-copy"),
                None,
                Some("standard"),
                Some("mp4"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect_err("snapshot copy exceeding bounded ceiling must be refused");
        assert!(
            blocked.contains("snapshot copy") && blocked.contains("allowed"),
            "unexpected budget refusal: {blocked}"
        );

        // YOLO mode lifts the software ceiling and saves cleanly on real media.
        let yolo = studio
            .replay_save(
                5,
                None,
                None,
                Some("yolo-copy"),
                None,
                Some("yolo"),
                Some("mp4"),
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("YOLO mode lifts snapshot copy ceiling");
        assert_eq!(yolo["snapshot_copy_bytes"], json!(copy_bytes));
        assert!(PathBuf::from(yolo["saved"].as_str().unwrap()).is_file());

        // Restore default automatic ceiling for subsequent in-process tests.
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "memory_budget.ceiling_bytes=0".to_owned(),
        ]);
        let _ = crate::engine_cli::sync_memory_budget_settings();
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn replay_save_honors_configured_output_container_setting() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("replay-save-configured-container");
        let out = replay_test_dir("configured-container");
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "output.container=mkv".to_owned(),
        ])
        .expect("set output.container=mkv");
        let studio = filled_replay_studio();
        let receipt = studio
            .replay_save(
                5,
                None,
                None,
                Some("configured-mkv"),
                None,
                None,
                None,
                Some(out.to_str().unwrap()),
                None,
            )
            .expect("save replay using configured container");
        assert_eq!(receipt["format"], json!("mkv"));
        let saved = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        assert_eq!(saved.extension().and_then(|s| s.to_str()), Some("mkv"));
        let raw = fs::read(&saved).expect("read configured MKV");
        assert_eq!(&raw[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
        let _ = fs::remove_dir_all(&out);
    }

    struct PairedPeerApp {
        root: PathBuf,
        devices: V,
    }

    impl net::App for PairedPeerApp {
        fn name(&self) -> &str {
            "paired-worker"
        }
        fn root(&self) -> PathBuf {
            self.root.clone()
        }
        fn queue(&self) -> V {
            json!([])
        }
        fn tools(&self) -> Vec<V> {
            vec![net::tool(
                "request_upscale",
                "Process an upload on the paired worker.",
                "upload_id height:n",
            )]
        }
        fn dispatch(&self, method: &str, _args: &V) -> R<V> {
            match method {
                "list_upscalers" => Ok(json!({
                    "devices": self.devices,
                    "local": ["standard", "adaptive"],
                })),
                _ => Err("Unsupported test method".into()),
            }
        }
        fn output(&self, id: &str) -> R<PathBuf> {
            net::input(&self.root, id)
        }
    }

    #[test]
    fn radio_catalog_rpc_import_failure_isolation_and_recording() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("radio-rpc");
        let desktop = Arc::new(Desktop::default());
        let mut config = Config::load();
        config.mcp = true;
        *desktop.cfg.lock().unwrap() = Some(config);
        let key = net::random();
        let server = net::listen(desktop, &key, 0, None, false).unwrap();
        let peer = data.path.join("local.peer");
        fs::write(&peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer).unwrap();
        let tools = client.rpc("tools/list", json!({})).unwrap();
        assert!(tools["tools"].as_array().unwrap().iter().any(|t| t["name"] == "radio_catalog"));
        let call = |input| client.call("radio_catalog", input);
        let list = data.path.join("station.m3u");
        fs::write(&list, "#EXTM3U\n#EXTINF:-1,Workshop\nclip.wav\n").unwrap();
        let bytes = b"RIFF&\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x02\0\0\0\0\0";
        fs::write(data.path.join("clip.wav"), bytes).unwrap();
        let entries = call(json!({"action":"import","source":list})).unwrap();
        let id = &entries["entries"][0]["id"];
        assert!(call(json!({"action":"resolve","id":9999})).is_err());
        assert_eq!(call(json!({"action":"search","query":"workshop"})).unwrap()["total"], 1);
        let inline_rss = call(json!({
            "action": "import",
            "text": "<rss version=\"2.0\"><channel><title>RPC Cast</title><item><guid>rpc-ep-1</guid><title>Studio Dispatch</title><pubDate>2026-08-22</pubDate><enclosure url=\"http://127.0.0.1:18130/rpc-ep1.mp3\" type=\"audio/mpeg\"/></item></channel></rss>"
        })).unwrap();
        assert_eq!(inline_rss["format"], "rss");
        let rpc_feed_id = inline_rss["entries"][0]["id"].as_u64().unwrap();
        let scoped = call(json!({
            "action": "search",
            "kind": "episode",
            "id": rpc_feed_id,
            "query": "2026-08-22 rpc-ep1.mp3"
        })).unwrap();
        assert_eq!(scoped["total"], 1);
        assert_eq!(scoped["total_matches"], 1);
        assert_eq!(scoped["entries"].as_array().unwrap().len(), 1);
        assert_eq!(scoped["results"].as_array().unwrap().len(), 1);
        assert_eq!(scoped["results"][0]["url"], "http://127.0.0.1:18130/rpc-ep1.mp3");
        let result = call(json!({"action":"record","id":id,"duration":30})).unwrap();
        assert_eq!(result["job"]["state"], "completed");
        let output_path = Path::new(result["job"]["output"]["path"].as_str().unwrap());
        assert_eq!(fs::read(output_path).unwrap(), bytes);
        assert!(client.rpc("tools/list", json!({})).is_ok());
    }

    #[test]
    fn radio_catalog_rpc_honors_configured_timeout_and_parses_itunes_rss() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::{Duration, Instant};

        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("radio-rpc-timeout");
        let desktop = Arc::new(Desktop::default());
        let mut config = Config::load();
        config.mcp = true;
        *desktop.cfg.lock().unwrap() = Some(config);
        let key = net::random();
        let server = net::listen(desktop, &key, 0, None, false).unwrap();
        let peer = data.path.join("local.peer");
        fs::write(&peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer).unwrap();

        // Confirm tool metadata exposes timeout_ms and avoids third-party streaming brand labels.
        let tools = client.rpc("tools/list", json!({})).unwrap();
        let radio_tool = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "radio_catalog")
            .expect("radio_catalog tool registered");
        let desc = radio_tool["description"].as_str().unwrap().to_ascii_lowercase();
        assert!(!desc.contains("icecast"), "tool description must stay brand-neutral: {desc}");
        assert!(!desc.contains("shoutcast"), "tool description must stay brand-neutral: {desc}");
        assert!(
            radio_tool["inputSchema"]["properties"].get("timeout_ms").is_some(),
            "radio_catalog RPC schema must expose timeout_ms"
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/rpc-slow.rss", listener.local_addr().unwrap());
        let feed_body = concat!(
            r#"<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">"#,
            r#"<channel><title>RPC Podcast</title>"#,
            r#"<item><guid>rpc-it-1</guid><title>Signal Lab</title>"#,
            r#"<itunes:duration>12:34</itunes:duration>"#,
            r#"<enclosure url="http://127.0.0.1:18141/signal-lab.mp3" type="audio/mpeg"/></item>"#,
            r#"</channel></rss>"#
        );
        let http = std::thread::spawn(move || {
            let mut workers = Vec::new();
            for _ in 0..3 {
                let Ok((mut socket, _)) = listener.accept() else {
                    break;
                };
                workers.push(std::thread::spawn(move || {
                    let _ = socket.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut req = [0u8; 1024];
                    let _ = socket.read(&mut req);
                    std::thread::sleep(Duration::from_millis(1500));
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\n\r\n{}",
                        feed_body.len(),
                        feed_body
                    );
                    let _ = socket.write_all(resp.as_bytes());
                }));
            }
            for w in workers {
                let _ = w.join();
            }
        });

        // 1. Short RPC timeout_ms times out promptly instead of waiting 15 s.
        let start = Instant::now();
        let err = client.call(
            "radio_catalog",
            json!({"action": "import", "source": url, "timeout_ms": 200}),
        );
        assert!(err.is_err(), "expected 200 ms RPC request to time out");
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "expected RPC timeout_ms=200 to fail promptly, took {:?}",
            start.elapsed()
        );

        // 2. Longer RPC timeout_ms succeeds and parses standard itunes:duration.
        let ok = client
            .call(
                "radio_catalog",
                json!({"action": "import", "source": url, "timeout_ms": 5000}),
            )
            .unwrap();
        assert_eq!(ok["format"], "rss");
        assert_eq!(ok["entries"][1]["title"], "Signal Lab");
        assert_eq!(ok["entries"][1]["duration"], "12:34");

        // 3. RPC respects radio.transport_timeout_ms from settings when timeout_ms is omitted.
        client
            .call(
                "settings_set",
                json!({"key": "radio.transport_timeout_ms", "value": 200}),
            )
            .unwrap();
        let start = Instant::now();
        let err_from_settings = client.call(
            "radio_catalog",
            json!({"action": "resolve", "source": url}),
        );
        assert!(err_from_settings.is_err(), "expected settings timeout to apply on RPC");
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "expected settings 200 ms timeout on RPC, took {:?}",
            start.elapsed()
        );

        // Connection remains healthy after scoped failures.
        assert!(client.rpc("tools/list", json!({})).is_ok());
        http.join().unwrap();
    }

    #[test]
    fn guided_rpc_failure_then_archive_on_the_same_connection() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("guided-rpc");
        let desktop = Arc::new(Desktop::default());
        let cfg = Config { mcp: true, ..Config::load() };
        fs::write(data.path.join("settings"), cfg.data()).unwrap();
        *desktop.cfg.lock().unwrap() = Some(cfg);
        let key = net::random();
        let server = net::listen(desktop.clone(), &key, 0, None, false).unwrap();
        let peer = data.path.join("local.peer");
        fs::write(&peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer).unwrap();
        let call = |name: &str, arguments: V| client.rpc(
            "tools/call", json!({"name":name,"arguments":arguments})).unwrap();
        let missing = call("guided_start",json!({"workflow":"digitize","source":data.path.join("missing.dv")}));
        assert_eq!(missing["isError"],true,"{missing}");
        let state = call("studio_status",json!({}));
        assert_eq!(state["structuredContent"]["capture"]["running"],false,"{state}");
        let toggle = call("settings_set",json!({"key":"capture.auto_upscale","value":"false"}));
        assert_eq!(toggle["isError"],false,"{toggle}");
        let source = crate::guided::tests::tape(&data.path);
        let result = call("guided_start",json!({"workflow":"digitize","source":source,"directory":data.path}));
        assert_eq!(result["isError"],false,"{result}");
        let saved = &result["structuredContent"];
        assert_eq!(saved["frames"],3);
        assert_eq!(saved["sound_cleaned"],true);
        assert_eq!(saved["time_base_corrected"],true);
        let movie = crate::footage::read(Path::new(saved["output"].as_str().unwrap())).unwrap();
        assert_eq!(movie.frames.len(),3);
        assert!(!movie.audio.is_empty());

        // A file can disappear or fail to decode after asynchronous start.
        // A subsequent start must release that worker without a server restart.
        let bad = data.path.join("damaged.mp4");
        fs::write(&bad, b"damaged movie").unwrap();
        let launched = call("guided_start", json!({
            "workflow":"record", "source":bad, "directory":data.path
        }));
        assert_eq!(launched["isError"], false, "{launched}");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        loop {
            let status = call("studio_status", json!({}));
            let capture = &status["structuredContent"]["capture"];
            if capture["state"] == "finished" {
                assert_eq!(capture["running"], false);
                break;
            }
            assert!(std::time::Instant::now() < deadline, "{capture}");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let source = crate::guided::tests::playback(&data.path, true);
        let live = call("guided_start", json!({
            "workflow":"record", "source":source, "directory":data.path
        }));
        assert_eq!(live["structuredContent"]["state"], "starting", "{live}");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let status = call("studio_status", json!({}));
            let capture = &status["structuredContent"]["capture"];
            if capture["frames"].as_u64().unwrap_or(0) >= 3 {
                break;
            }
            assert!(capture["running"] == true && std::time::Instant::now() < deadline, "{capture}");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let stopped = call("capture_stop", json!({}));
        assert_eq!(stopped["isError"],false,"{stopped}");
        let output = Path::new(stopped["structuredContent"]["output"].as_str().unwrap());
        let probe = crate::mp4_mux::probe_mp4(output).unwrap();
        assert!(probe.tracks.iter().any(|t| t.handler == *b"vide" && (t.width,t.height)==(160,96)));
        let status = call("studio_status", json!({}));
        assert_eq!(status["structuredContent"]["capture"]["running"],false);
    }

    #[test]
    fn mcp_settings_set_syncs_enc_device_cfg_job_lock_and_paired_peer() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mcp-enc-device");
        let movies = data.path.join("movies");
        fs::create_dir_all(&movies).unwrap();
        let settings_path = data.path.join("settings");
        fs::write(
            &settings_path,
            format!(
                "{}\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
                movies.display()
            ),
        )
        .unwrap();

        let desktop = Arc::new(Desktop::default());
        let initial_cfg = Config::load();
        assert_eq!(initial_cfg.device, "cpu");
        *desktop.cfg.lock().unwrap() = Some(initial_cfg);

        let key = net::random();
        let server = net::listen(desktop.clone(), &key, 0, None, false).unwrap();
        let client_peer = data.path.join("self.peer");
        fs::write(&client_peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&client_peer).unwrap();

        let read_line_13 = || -> String {
            fs::read_to_string(&settings_path)
                .unwrap()
                .lines()
                .nth(12)
                .unwrap()
                .trim()
                .to_owned()
        };
        let read_studio_device = || -> Option<String> {
            let text = fs::read_to_string(data.path.join("studio.json")).ok()?;
            let doc: V = serde_json::from_str(&text).ok()?;
            doc.pointer("/overrides/enc.device")
                .and_then(V::as_str)
                .map(str::to_owned)
        };

        // 1. tools/call settings_set updates studio.json, settings line 13, self.cfg, and self.changed.
        let set_auto = client
            .rpc(
                "tools/call",
                json!({"name": "settings_set", "arguments": {"key": "enc.device", "value": "auto"}}),
            )
            .unwrap();
        assert_eq!(set_auto["isError"], false, "{set_auto}");
        assert_eq!(set_auto["structuredContent"]["value"], "auto");
        assert_eq!(read_studio_device().as_deref(), Some("auto"));
        assert_eq!(read_line_13(), "auto");
        assert_eq!(desktop.cfg.lock().unwrap().as_ref().unwrap().device, "auto");
        assert_eq!(
            desktop.changed.lock().unwrap().take().unwrap().device,
            "auto"
        );

        let get_auto = client
            .rpc(
                "tools/call",
                json!({"name": "settings_get", "arguments": {"key": "enc.device"}}),
            )
            .unwrap();
        assert_eq!(get_auto["isError"], false, "{get_auto}");
        assert_eq!(get_auto["structuredContent"]["value"], "auto");

        // 2. Active jobs lock enc.device changes on tools/call settings_set.
        *desktop.jobs.lock().unwrap() = vec![Job {
            phase: "Converting".into(),
            ..Default::default()
        }];
        let locked = client
            .rpc(
                "tools/call",
                json!({"name": "settings_set", "arguments": {"key": "enc.device", "value": "cpu"}}),
            )
            .unwrap();
        assert_eq!(locked["isError"], true, "{locked}");
        assert!(
            locked["content"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .contains("Settings unlock when all jobs finish or stop."),
            "{locked}"
        );
        assert_eq!(read_studio_device().as_deref(), Some("auto"));
        assert_eq!(read_line_13(), "auto");
        assert_eq!(desktop.cfg.lock().unwrap().as_ref().unwrap().device, "auto");
        assert!(desktop.changed.lock().unwrap().is_none());
        desktop.jobs.lock().unwrap().clear();

        // 3. Paired peer device discovery allows available peer devices and rejects offline/unknown ones.
        let peer_root = data.path.join("peer");
        fs::create_dir_all(&peer_root).unwrap();
        let peer_key = net::random();
        let peer_app = Arc::new(PairedPeerApp {
            root: peer_root,
            devices: json!([
                {"id": "cpu", "name": "CPU", "backend": "cpu", "available": true},
                {"id": "npu:peer-htp", "name": "Peer NPU", "backend": "npu", "available": true},
                {"id": "npu:peer-offline", "name": "Offline Peer NPU", "backend": "npu", "available": false}
            ]),
        });
        let peer_server = net::listen(peer_app, &peer_key, 0, None, false).unwrap();
        fs::write(
            data.path.join("worker.peer"),
            format!("127.0.0.1:{}\n{peer_key}", peer_server.port()),
        )
        .unwrap();

        let set_peer = client
            .rpc(
                "tools/call",
                json!({"name": "settings_set", "arguments": {"key": "enc.device", "value": "npu:peer-htp"}}),
            )
            .unwrap();
        assert_eq!(set_peer["isError"], false, "{set_peer}");
        assert_eq!(set_peer["structuredContent"]["value"], "npu:peer-htp");
        assert_eq!(read_studio_device().as_deref(), Some("npu:peer-htp"));
        assert_eq!(read_line_13(), "npu:peer-htp");
        assert_eq!(
            desktop.cfg.lock().unwrap().as_ref().unwrap().device,
            "npu:peer-htp"
        );
        assert_eq!(
            desktop.changed.lock().unwrap().take().unwrap().device,
            "npu:peer-htp"
        );

        let get_peer = client
            .rpc(
                "tools/call",
                json!({"name": "settings_get", "arguments": {"key": "enc.device"}}),
            )
            .unwrap();
        assert_eq!(get_peer["isError"], false, "{get_peer}");
        assert_eq!(get_peer["structuredContent"]["value"], "npu:peer-htp");

        for bad in ["npu:peer-offline", "npu:absent", "gpu", "npu", "bogus"] {
            let rejected = client
                .rpc(
                    "tools/call",
                    json!({"name": "settings_set", "arguments": {"key": "enc.device", "value": bad}}),
                )
                .unwrap();
            assert_eq!(rejected["isError"], true, "bad={bad}: {rejected}");
            assert_eq!(read_studio_device().as_deref(), Some("npu:peer-htp"));
            assert_eq!(read_line_13(), "npu:peer-htp");
            assert_eq!(
                desktop.cfg.lock().unwrap().as_ref().unwrap().device,
                "npu:peer-htp"
            );
            assert!(desktop.changed.lock().unwrap().is_none());
        }

        // 4. Reverse sync: set_configuration updates settings line 13 + self.cfg,
        //    and tools/call settings_get immediately returns the updated device.
        let cfg_cpu = client
            .rpc(
                "tools/call",
                json!({"name": "set_configuration", "arguments": {"device": "cpu"}}),
            )
            .unwrap();
        assert_eq!(cfg_cpu["isError"], false, "{cfg_cpu}");
        assert_eq!(desktop.cfg.lock().unwrap().as_ref().unwrap().device, "cpu");
        let get_cpu = client
            .rpc(
                "tools/call",
                json!({"name": "settings_get", "arguments": {"key": "enc.device"}}),
            )
            .unwrap();
        assert_eq!(get_cpu["isError"], false, "{get_cpu}");
        assert_eq!(get_cpu["structuredContent"]["value"], "cpu");

        drop(peer_server);
        drop(server);
    }

    #[test]
    fn chapter_sidecar_results_reach_recording_and_stream_stop_events() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("chapter-stop");
        for (name, stream, obstruct) in [
            ("recording", false, true),
            ("stream", true, true),
            ("published", true, false),
        ] {
            let studio = Studio::default();
            studio.refresh_settings().unwrap();
            studio.scene_new(name, Some(160), Some(90)).unwrap();
            studio.capture_start(Some(name), Some(name)).unwrap();
            let scenes = studio.lock().scene_set().unwrap().clone();
            let control = studio.lock().control.clone();
            // Cue the saved scene without rewriting it while the worker starts up.
            control.lock().unwrap().publish_scenes(&scenes, None);
            let start = std::time::Instant::now();
            while control.lock().unwrap().chapter_markers.is_empty() {
                if start.elapsed() > std::time::Duration::from_secs(30) {
                    panic!("No scene marker was recorded: {:?}", studio.capture_stop());
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let output = crate::live_chapter_markers::current().unwrap()
                .lock().unwrap().output().unwrap().to_owned();
            let sidecar = output.with_extension("chapters.json");
            if obstruct {
                // A directory at the exact target fails writes even with elevated permissions.
                fs::create_dir(&sidecar).unwrap();
            }
            let (receipt, kind) = if stream {
                // Both slots hold a real Studio capture. Exercise the stream stop
                // path without requiring a network destination.
                {
                    let mut st = studio.lock();
                    st.stream = st.capture.take();
                }
                (studio.stream_stop().unwrap(), "stream_stopped")
            } else {
                (studio.capture_stop().unwrap(), "capture_stopped")
            };
            assert_eq!(receipt["stopped"], true);
            assert_eq!(receipt["output"], output.display().to_string());
            assert!(fs::metadata(&output).unwrap().len() > 0);
            let events = studio.events();
            let event = events["events"].as_array().unwrap().iter()
                .find(|event| event["kind"] == kind).unwrap();
            let detail = event["detail"].as_str().unwrap();
            if obstruct {
                let warning = receipt["warnings"][0].as_str().unwrap();
                assert!(warning.contains("chapter sidecar") && warning.contains("was not written"));
                assert!(detail.contains(warning));
                assert!(receipt.get("chapters_sidecar").is_none());
            } else {
                assert!(sidecar.is_file());
                assert_eq!(receipt["chapters_sidecar"], sidecar.display().to_string());
                assert!(detail.contains(&format!("chapters={}", sidecar.display())));
                assert!(receipt.get("warnings").is_none());
            }
        }
    }

    #[test]
    fn capture_pause_toggle_logs_paused_and_resumed_event_kinds_and_fires_playbooks() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("pause-toggle-events");
        let pb_dir = data.path.join("capture-playbooks");
        fs::create_dir_all(&pb_dir).unwrap();
        let pause_playbook = "\
# Pause Toggle Automation

```trigger
name: on-pause
when: event.kind == \"capture_paused\"
```

```action
audio_mute track=1 mute=true
```
";
        let resume_playbook = "\
# Resume Toggle Automation

```trigger
name: on-resume
when: event.kind == \"capture_resumed\"
```

```action
audio_mute track=1 mute=false
```
";
        fs::write(pb_dir.join("on_pause.md"), pause_playbook).unwrap();
        fs::write(pb_dir.join("on_resume.md"), resume_playbook).unwrap();

        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        studio.scene_new("toggle-scene", Some(160), Some(90)).unwrap();
        studio.scene_switch("toggle-scene").unwrap();
        studio
            .source_switch("color", Some("c1"), Some("backdrop"), Some("toggle-scene"))
            .unwrap();
        studio.capture_start(Some("toggle-test"), Some("toggle-scene")).unwrap();

        let stroke = crate::hotkey_macros::KeyStroke::parse("Ctrl+Alt+Shift+P").unwrap();
        let key_event = crate::hotkey_macros::KeyEvent {
            pressed: true,
            stroke,
        };

        // First toggle pauses the recording and must emit `capture_paused`, firing on_pause playbook.
        let before_pause_seq = studio.lock().events.back().map(|e| e.seq).unwrap_or(0);
        let first = studio
            .dispatch_key_event(&key_event, &json!({"focused": true}))
            .unwrap();
        assert_eq!(first["matched"], json!(true), "{first}");
        assert_eq!(first["builtin_action"], json!("toggle_record_pause"), "{first}");
        assert_eq!(first["results"][0]["state"], json!("paused"), "{first}");

        let pause_events: Vec<(String, String)> = studio
            .lock()
            .events
            .iter()
            .filter(|e| e.seq > before_pause_seq)
            .map(|e| (e.kind.clone(), e.detail.clone()))
            .collect();
        assert!(
            pause_events
                .iter()
                .any(|(kind, detail)| kind == "capture_paused"
                    && detail.contains("action=toggle")
                    && detail.contains("state=paused")),
            "expected capture_paused event on toggle-to-pause, got: {pause_events:?}"
        );
        assert!(
            !pause_events
                .iter()
                .any(|(kind, _)| kind == "capture_pause_status"),
            "toggle-to-pause must not log capture_pause_status: {pause_events:?}"
        );
        assert!(
            pause_events
                .iter()
                .any(|(kind, detail)| kind == "playbook_auto_ran"
                    && detail.contains("name=on_pause")
                    && detail.contains("event=capture_paused")),
            "expected on_pause playbook to fire on toggle-to-pause, got: {pause_events:?}"
        );
        assert!(
            studio.lock().audio.get(&1).is_some_and(|t| t.muted),
            "on_pause playbook should have muted track 1"
        );

        // Second toggle resumes the recording and must emit `capture_resumed`, firing on_resume playbook.
        let before_resume_seq = studio.lock().events.back().map(|e| e.seq).unwrap_or(0);
        let second = studio
            .dispatch_key_event(&key_event, &json!({"focused": true}))
            .unwrap();
        assert_eq!(second["matched"], json!(true), "{second}");
        assert_eq!(second["builtin_action"], json!("toggle_record_pause"), "{second}");
        assert_eq!(second["results"][0]["state"], json!("recording"), "{second}");

        let resume_events: Vec<(String, String)> = studio
            .lock()
            .events
            .iter()
            .filter(|e| e.seq > before_resume_seq)
            .map(|e| (e.kind.clone(), e.detail.clone()))
            .collect();
        assert!(
            resume_events
                .iter()
                .any(|(kind, detail)| kind == "capture_resumed"
                    && detail.contains("action=toggle")
                    && detail.contains("state=recording")),
            "expected capture_resumed event on toggle-to-resume, got: {resume_events:?}"
        );
        assert!(
            !resume_events
                .iter()
                .any(|(kind, _)| kind == "capture_pause_status"),
            "toggle-to-resume must not log capture_pause_status: {resume_events:?}"
        );
        assert!(
            resume_events
                .iter()
                .any(|(kind, detail)| kind == "playbook_auto_ran"
                    && detail.contains("name=on_resume")
                    && detail.contains("event=capture_resumed")),
            "expected on_resume playbook to fire on toggle-to-resume, got: {resume_events:?}"
        );
        assert!(
            studio.lock().audio.get(&1).is_some_and(|t| !t.muted),
            "on_resume playbook should have unmuted track 1"
        );

        // Read-only Status still logs `capture_pause_status`.
        let before_status_seq = studio.lock().events.back().map(|e| e.seq).unwrap_or(0);
        let status_receipt = studio
            .capture_pause_control(crate::recording_pause::PauseAction::Status)
            .unwrap();
        assert_eq!(status_receipt["state"], json!("recording"));
        let status_events: Vec<String> = studio
            .lock()
            .events
            .iter()
            .filter(|e| e.seq > before_status_seq)
            .map(|e| e.kind.clone())
            .collect();
        assert!(
            status_events.iter().any(|k| k == "capture_pause_status"),
            "status action should still log capture_pause_status: {status_events:?}"
        );

        let _ = studio.capture_stop();
    }

    #[test]
    fn builtin_chapter_marker_hotkey_attributes_hotkey_source() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("builtin-chapter-hotkey-source");
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "recording.chapter_marker_hotkey=Ctrl+Alt+M".to_owned(),
        ])
        .unwrap();
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        let dummy_rec = data.path.join("builtin-hk.mp4");
        let session = crate::live_chapter_markers::LiveMarkerSession::start(
            dummy_rec,
            crate::live_chapter_markers::LiveSettings::default(),
        )
        .unwrap();
        let journal_path = session.lock().unwrap().journal().unwrap().path().to_path_buf();
        crate::live_chapter_markers::register(session);

        let stroke = crate::hotkey_macros::KeyStroke::parse("Ctrl+Alt+M").unwrap();
        let key_event = crate::hotkey_macros::KeyEvent {
            pressed: true,
            stroke,
        };
        let res = studio
            .dispatch_key_event(&key_event, &json!({"focused": true}))
            .unwrap();
        crate::live_chapter_markers::clear();

        assert_eq!(res["matched"], json!(true), "{res}");
        assert_eq!(res["builtin_action"], json!("add_chapter_marker"), "{res}");
        assert_eq!(
            res["results"][0]["marker"]["source"],
            json!("hotkey"),
            "builtin chapter marker hotkey must attribute source=hotkey: {res}"
        );
        let journal_text = fs::read_to_string(&journal_path).unwrap();
        assert!(
            journal_text.contains("\"source\":\"hotkey\""),
            "journal must record source=hotkey: {journal_text}"
        );
    }

    #[test]
    fn unreadable_scene_file_mid_capture_preserves_all_discrete_audio_topology() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mid-capture-scene-corrupt");
        for setting in [
            "nle.interchange_format=fcpxml",
            "nle.audio_track_layout=all_discrete",
            "studio.audio_tracks=0",
            "output.container=mkv",
        ] {
            crate::engine_cli::settings_command(&[
                "--settings-set".to_owned(),
                setting.to_owned(),
            ])
            .unwrap();
        }
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        studio.scene_new("Topology", Some(160), Some(90)).unwrap();
        studio
            .source_switch("color", Some("backdrop_color"), Some("Backdrop"), Some("Topology"))
            .unwrap();
        let base_mp4 = data.path.join("audio_feed_base.mp4");
        let soundtrack = crate::audio_mastering::Soundtrack::new(
            48_000,
            2,
            vec![0.125_f32; 4_800 * 2],
        );
        write_wave_movie(
            &base_mp4,
            &soundtrack,
            Some((32, 32)),
            128,
            &crate::memory_budget::shared_policy(),
        )
        .unwrap();
        let decoded_clip = crate::footage::read(&base_mp4).expect("base mp4 decodes");
        assert!(!decoded_clip.frames.is_empty(), "base mp4 must have video frames");
        for idx in 1..=4u32 {
            let clip = data.path.join(format!("audio_feed_{idx}.mp4"));
            fs::copy(&base_mp4, &clip).unwrap();
            studio
                .source_switch(
                    "media",
                    Some(&clip.to_string_lossy()),
                    Some(&format!("AudioFeed{idx}")),
                    Some("Topology"),
                )
                .unwrap();
        }
        assert_eq!(studio.lock().source_count(), 4);

        studio
            .capture_start(Some("mid-corrupt"), Some("Topology"))
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while studio
            .lock()
            .capture
            .as_ref()
            .is_some_and(|c| c.handle.frames() < 2)
        {
            if std::time::Instant::now() >= deadline {
                panic!(
                    "timed out waiting for active capture frames: {:?}",
                    studio.capture_stop()
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }

        // Corrupt `capture-scenes` while capture is active and force a reload.
        fs::write(data.path.join("capture-scenes"), "{ unreadable scene json").unwrap();
        studio.refresh_settings().unwrap();
        assert!(
            studio.lock().scenes.is_err(),
            "corrupted scene file must surface as scoped scene error"
        );
        assert_eq!(
            studio.lock().source_count(),
            0,
            "broken scene result itself reports zero sources"
        );

        let receipt = studio.capture_stop().unwrap();
        let interchange = receipt["interchange_files"]
            .as_array()
            .expect("fcpxml deliverable must be generated on stop");
        let fcpxml_path = interchange
            .iter()
            .filter_map(V::as_str)
            .find(|p| p.ends_with(".fcpxml"))
            .expect("fcpxml path in interchange_files");
        let xml = fs::read_to_string(fcpxml_path).unwrap();
        // 1 master + 4 active scene audio sources = 5 discrete tracks (A1..A5).
        for track in ["A1", "A2", "A3", "A4", "A5"] {
            assert!(
                xml.contains(&format!("name=\"{track}\"")) || xml.contains(track),
                "mid-capture corrupted scene must preserve {track} in all_discrete deliverable: {xml}"
            );
        }
    }

    #[test]
    fn mcp_accelerator_decode_decodes_real_media_writes_clean_ppm_and_isolates_scoped_errors() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::{H264EncoderConfig, RealH264Encoder},
            mp4::Mp4Writer,
            types::{MediaTags, MemoryPolicy},
        };

        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mcp-accel-decode");

        // Build a real 6-frame H.264 MP4 on disk.
        let (w, h) = (64usize, 48usize);
        let mp4_path = data.path.join("real_h264_sample.mp4");
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(w, h, 30, 600);
        cfg.keyframe_interval = 3;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer =
            Mp4Writer::create(&mp4_path, w as u32, h as u32, 30, &MediaTags::default(), &[])
                .unwrap();
        writer.set_video_config(enc.avcc_record());
        for f in 0..6u64 {
            let mut y = vec![0u8; w * h];
            for r in 0..h {
                for c in 0..w {
                    y[r * w + c] = (((c * 3 + r * 5 + (f as usize) * 23) % 200) + 24) as u8;
                }
            }
            let u = vec![((100 + f * 7) % 220) as u8; (w / 2) * (h / 2)];
            let v = vec![((140 + f * 5) % 220) as u8; (w / 2) * (h / 2)];
            let (sample, _) = enc.encode_yuv420p(&topo, &y, &u, &v, f * 33_333, f % 3 == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        writer.finish().unwrap();

        let desktop = Arc::new(Desktop::default());
        *desktop.cfg.lock().unwrap() = Some(Config {
            mcp: true,
            device: "auto".into(),
            ..Config::load()
        });
        let key = net::random();
        let server = net::listen(desktop.clone(), &key, 0, None, false).unwrap();
        let peer_file = data.path.join("mcp-decode.peer");
        fs::write(&peer_file, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer_file).unwrap();

        // 1. tools/list advertises accelerator.decode with strict schema.
        let listed = client.rpc("tools/list", json!({})).unwrap();
        let decode_tool = listed["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "accelerator.decode")
            .expect("accelerator.decode must be advertised in MCP tools/list");
        assert_eq!(decode_tool["inputSchema"]["additionalProperties"], false);
        assert_eq!(decode_tool["inputSchema"]["properties"]["max_frames"]["minimum"], 1);

        // 2. tools/call accelerator.decode decodes real H.264 MP4 under CPU and auto policies.
        let out_dir = data.path.join("decoded_ppm");
        let cpu_reply = client
            .rpc(
                "tools/call",
                json!({
                    "name": "accelerator.decode",
                    "arguments": {
                        "input": mp4_path.display().to_string(),
                        "out": out_dir.display().to_string(),
                        "accelerator": "cpu"
                    }
                }),
            )
            .unwrap();
        assert_eq!(cpu_reply["isError"], false, "{cpu_reply}");
        let cpu_res = &cpu_reply["structuredContent"];
        assert_eq!(cpu_res["codec"], "h264");
        assert_eq!(cpu_res["fourcc"], "avc1");
        assert_eq!(cpu_res["width"], w as u64);
        assert_eq!(cpu_res["height"], h as u64);
        assert_eq!(cpu_res["bit_depth"], 8);
        assert_eq!(cpu_res["frames_decoded"], 6);
        assert_eq!(cpu_res["actual_decoder"], "software");
        assert_eq!(cpu_res["frames"].as_array().unwrap().len(), 6);
        assert_eq!(cpu_res["written_frames"].as_array().unwrap().len(), 6);
        let first_ppm = fs::read(out_dir.join("frame_000000.ppm")).unwrap();
        let expected_hdr = format!("P6\n{w} {h}\n255\n");
        assert!(
            first_ppm.starts_with(expected_hdr.as_bytes()),
            "PPM output must start with clean P6 header with zero comments/watermarks"
        );
        assert_eq!(first_ppm.len(), expected_hdr.len() + w * h * 3);

        // 3. Direct JSON-RPC accelerator.decode with auto policy + slicing (start_frame & max_frames).
        let auto_res = client
            .rpc(
                "accelerator.decode",
                json!({
                    "input": mp4_path.display().to_string(),
                    "accelerator": "auto",
                    "start_frame": 3,
                    "max_frames": 2
                }),
            )
            .unwrap();
        assert_eq!(auto_res["codec"], "h264");
        assert_eq!(auto_res["width"], w as u64);
        assert_eq!(auto_res["height"], h as u64);
        assert_eq!(auto_res["frames_decoded"], 2);
        assert_eq!(auto_res["start_frame"], 3);
        assert!(
            matches!(auto_res["actual_decoder"].as_str(), Some("hardware" | "software")),
            "actual_decoder must truthfully report hardware or software: {auto_res}"
        );

        // 4. accelerator.probe reflects measured decode execution telemetry.
        let probe = client.rpc("accelerator.probe", json!({})).unwrap();
        let measured = &probe["video_decode"]["measured_execution"];
        let total_sessions = measured["sessions_hardware"].as_u64().unwrap_or(0)
            + measured["sessions_software"].as_u64().unwrap_or(0);
        assert!(total_sessions >= 2, "probe must report measured decode sessions: {measured}");
        assert_eq!(measured["last"]["codec"], "h264");

        // 5. Scoped failures remain local and never break backend readiness or subsequent decodes.
        let missing = client
            .rpc(
                "tools/call",
                json!({
                    "name": "accelerator.decode",
                    "arguments": { "input": data.path.join("does_not_exist.mp4").display().to_string() }
                }),
            )
            .unwrap();
        assert_eq!(missing["isError"], true, "{missing}");

        let bad_accel = client
            .rpc(
                "tools/call",
                json!({
                    "name": "accelerator.decode",
                    "arguments": {
                        "input": mp4_path.display().to_string(),
                        "accelerator": "bogus_device"
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad_accel["isError"], true, "{bad_accel}");

        let corrupt_path = data.path.join("corrupt.mp4");
        fs::write(&corrupt_path, b"not a valid mp4 container").unwrap();
        let corrupt = client
            .rpc(
                "tools/call",
                json!({
                    "name": "accelerator.decode",
                    "arguments": { "input": corrupt_path.display().to_string() }
                }),
            )
            .unwrap();
        assert_eq!(corrupt["isError"], true, "{corrupt}");

        // Follow-up probe and valid decode succeed cleanly after scoped failures.
        let after_probe = client.rpc("accelerator.probe", json!({})).unwrap();
        assert!(after_probe["requested"].is_string(), "{after_probe}");
        let single_ppm = data.path.join("single.ppm");
        let after_decode = client
            .rpc(
                "tools/call",
                json!({
                    "name": "accelerator.decode",
                    "arguments": {
                        "input": mp4_path.display().to_string(),
                        "out": single_ppm.display().to_string(),
                        "max_frames": 1,
                        "accelerator": "cpu"
                    }
                }),
            )
            .unwrap();
        assert_eq!(after_decode["isError"], false, "{after_decode}");
        assert_eq!(after_decode["structuredContent"]["frames_decoded"], 1);
        assert!(single_ppm.is_file());

        drop(server);
    }

    #[test]
    fn mcp_ad_skip_debounce_settings_status_and_capture_start_validation() {
        let _guard = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let data = crate::overrides::TestDataDir::new("mcp-ad-skip-debounce");
        let desktop = Arc::new(Desktop::default());
        let cfg = Config { mcp: true, ..Config::load() };
        fs::write(data.path.join("settings"), cfg.data()).unwrap();
        *desktop.cfg.lock().unwrap() = Some(cfg);
        let key = net::random();
        let server = net::listen(desktop.clone(), &key, 0, None, false).unwrap();
        let peer = data.path.join("local.peer");
        fs::write(&peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer).unwrap();

        // 1. tools/list exposes ad_skip_enter_frames and ad_skip_resume_frames on capture_start.
        let list = client.rpc("tools/list", json!({})).expect("tools/list");
        let tools = list["tools"].as_array().expect("tools array");
        let cap_start_tool = tools
            .iter()
            .find(|t| t["name"] == "capture_start")
            .expect("capture_start tool");
        let props = &cap_start_tool["inputSchema"]["properties"];
        assert!(props.get("ad_skip_enter_frames").is_some());
        assert!(props.get("ad_skip_resume_frames").is_some());

        let call = |name: &str, args: V| -> V {
            client
                .rpc("tools/call", json!({"name": name, "arguments": args}))
                .unwrap_or_else(|e| panic!("rpc {name} failed: {e}"))
        };

        // 2. Default settings_get and studio_status report 6 and 4.
        let enter_def = call("settings_get", json!({"key": "capture.ad_skip_enter_frames"}));
        let resume_def = call("settings_get", json!({"key": "capture.ad_skip_resume_frames"}));
        assert_eq!(enter_def["structuredContent"]["value"], 6);
        assert_eq!(resume_def["structuredContent"]["value"], 4);

        let st0 = call("studio_status", json!({}));
        assert_eq!(st0["structuredContent"]["capture_settings"]["ad_skip_enter_frames"], 6);
        assert_eq!(st0["structuredContent"]["capture_settings"]["ad_skip_resume_frames"], 4);

        // 3. settings_set accepts custom and uncapped counts and updates live control + studio_status.
        let set_enter = call(
            "settings_set",
            json!({"key": "capture.ad_skip_enter_frames", "value": 25_000}),
        );
        assert_eq!(set_enter["isError"], false);
        assert_eq!(set_enter["structuredContent"]["value"], 25_000);
        let set_resume = call(
            "settings_set",
            json!({"key": "capture.ad_skip_resume_frames", "value": 12_000}),
        );
        assert_eq!(set_resume["isError"], false);
        assert_eq!(set_resume["structuredContent"]["value"], 12_000);

        let st1 = call("studio_status", json!({}));
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_enter_frames"], 25_000);
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_resume_frames"], 12_000);
        {
            let st_lock = desktop.studio.lock();
            let ctrl = st_lock.control.lock().unwrap();
            assert_eq!(
                ctrl.ad_skip_debounce,
                Some(crate::screen_capture::studio::recorder::AdSkipDebounceConfig::new(
                    25_000, 12_000
                ))
            );
        }

        // 4. Scoped failure on invalid counts (0 or negative) does not break studio_status or prior values.
        let bad_set = call(
            "settings_set",
            json!({"key": "capture.ad_skip_enter_frames", "value": 0}),
        );
        assert_eq!(bad_set["isError"], true);
        let bad_cap = call(
            "capture_start",
            json!({"name": "bad-debounce", "ad_skip_enter_frames": 0}),
        );
        assert_eq!(bad_cap["isError"], true);
        let st2 = call("studio_status", json!({}));
        assert_eq!(st2["structuredContent"]["capture_settings"]["ad_skip_enter_frames"], 25_000);
        assert_eq!(st2["structuredContent"]["capture_settings"]["ad_skip_resume_frames"], 12_000);
    }

    #[test]
    fn mcp_ad_skip_live_settings_update_preserves_cli_override_precedence() {
        let _guard = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        std::env::remove_var("DISC_CAPTURE_AD_SKIP_ENTER_FRAMES");
        std::env::remove_var("DISC_CAPTURE_AD_SKIP_RESUME_FRAMES");
        let data = crate::overrides::TestDataDir::new("mcp-ad-skip-cli-precedence");
        let desktop = Arc::new(Desktop::default());
        let cfg = Config { mcp: true, ..Config::load() };
        fs::write(data.path.join("settings"), cfg.data()).unwrap();
        *desktop.cfg.lock().unwrap() = Some(cfg);
        let key = net::random();
        let server = net::listen(desktop.clone(), &key, 0, None, false).unwrap();
        let peer = data.path.join("local.peer");
        fs::write(&peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer).unwrap();

        let call = |name: &str, args: V| -> V {
            client
                .rpc("tools/call", json!({"name": name, "arguments": args}))
                .unwrap_or_else(|e| panic!("rpc {name} failed: {e}"))
        };

        // Start with CLI override active for enter_frames (25,000) while resume_frames is unset on CLI.
        crate::overrides::set_cli_override(
            "capture_ad_skip_enter_frames",
            "--capture-ad-skip-enter-frames",
            "25000",
        );

        let st0 = call("studio_status", json!({}));
        assert_eq!(st0["structuredContent"]["capture_settings"]["ad_skip_enter_frames"], 25_000);
        assert_eq!(st0["structuredContent"]["capture_settings"]["ad_skip_resume_frames"], 4);

        // Live RPC settings_set to non-default values (11 and 7) must NOT clobber the CLI enter override,
        // while still applying the non-CLI-overridden resume setting (7).
        let set_enter = call(
            "settings_set",
            json!({"key": "capture.ad_skip_enter_frames", "value": 11}),
        );
        assert_eq!(set_enter["isError"], false);
        let set_resume = call(
            "settings_set",
            json!({"key": "capture.ad_skip_resume_frames", "value": 7}),
        );
        assert_eq!(set_resume["isError"], false);

        let st1 = call("studio_status", json!({}));
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_enter_frames"], 25_000);
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_resume_frames"], 7);
        {
            let st_lock = desktop.studio.lock();
            let ctrl = st_lock.control.lock().unwrap();
            assert_eq!(
                ctrl.ad_skip_debounce,
                Some(crate::screen_capture::studio::recorder::AdSkipDebounceConfig::new(
                    25_000, 7
                ))
            );
        }

        // Now add CLI override for resume_frames (15,000) and trigger a live GUI/registry update
        // with non-default values (9 and 5); both CLI overrides must win.
        crate::overrides::set_cli_override(
            "capture_ad_skip_resume_frames",
            "--capture-ad-skip-resume-frames",
            "15000",
        );
        let mut reg = crate::engine_cli::runtime_settings().unwrap();
        reg.set_user(
            "capture.ad_skip_enter_frames",
            crate::settings_registry::SettingValue::Int(9),
        )
        .unwrap();
        reg.set_user(
            "capture.ad_skip_resume_frames",
            crate::settings_registry::SettingValue::Int(5),
        )
        .unwrap();
        desktop.studio.update_live_ad_skip_debounce(&reg);

        let st2 = call("studio_status", json!({}));
        assert_eq!(st2["structuredContent"]["capture_settings"]["ad_skip_enter_frames"], 25_000);
        assert_eq!(st2["structuredContent"]["capture_settings"]["ad_skip_resume_frames"], 15_000);
        {
            let st_lock = desktop.studio.lock();
            let ctrl = st_lock.control.lock().unwrap();
            assert_eq!(
                ctrl.ad_skip_debounce,
                Some(crate::screen_capture::studio::recorder::AdSkipDebounceConfig::new(
                    25_000, 15_000
                ))
            );
        }

        crate::overrides::clear_cli_overrides();
    }

    #[test]
    fn mcp_ad_skip_classifier_thresholds_propagate_to_live_control_and_capture_start() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let data = crate::overrides::TestDataDir::new("mcp-ad-skip-thresholds");
        let desktop = Arc::new(Desktop::default());
        let cfg = Config { mcp: true, ..Config::load() };
        fs::write(data.path.join("settings"), cfg.data()).unwrap();
        *desktop.cfg.lock().unwrap() = Some(cfg);
        let key = net::random();
        let server = net::listen(desktop.clone(), &key, 0, None, false).unwrap();
        let peer = data.path.join("local.peer");
        fs::write(&peer, format!("127.0.0.1:{}\n{key}", server.port())).unwrap();
        let client = net::Client::load(&peer).unwrap();
        let call = |name: &str, args: V| -> V {
            client
                .rpc("tools/call", json!({"name": name, "arguments": args}))
                .unwrap_or_else(|e| panic!("rpc {name} failed: {e}"))
        };

        // 1. studio_status exposes live classifier thresholds and offline cue thresholds.
        let st0 = call("studio_status", json!({}));
        let cs0 = &st0["structuredContent"]["capture_settings"];
        assert_eq!(cs0["ad_skip_thresholds"]["ad_skip_chroma_min"], 125);
        assert_eq!(cs0["ad_skip_thresholds"]["ad_skip_audio_loud_dbfs_tenths"], -100);
        assert_eq!(cs0["ad_skip_thresholds"]["ad_skip_dark_scene_luma_max"], 72);
        assert_eq!(cs0["ad_skip_offline_thresholds"]["score"], 65);

        // 2. Updating capture.ad_skip_* and ad_breaks.* via settings_set immediately updates
        //    studio_status and live capture control.
        let r1 = call(
            "settings_set",
            json!({"key": "capture.ad_skip_chroma_min", "value": 95}),
        );
        assert_ne!(r1["isError"], json!(true), "{r1}");
        let r2 = call(
            "settings_set",
            json!({"key": "capture.ad_skip_audio_loud_dbfs_tenths", "value": -140}),
        );
        assert_ne!(r2["isError"], json!(true), "{r2}");
        let r3 = call(
            "settings_set",
            json!({"key": "ad_breaks.level_db", "value": 8}),
        );
        assert_ne!(r3["isError"], json!(true), "{r3}");

        let st1 = call("studio_status", json!({}));
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_thresholds"]["ad_skip_chroma_min"], 95);
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_thresholds"]["ad_skip_audio_loud_dbfs_tenths"], -140);
        assert_eq!(st1["structuredContent"]["capture_settings"]["ad_skip_offline_thresholds"]["level_db"], 8);
        {
            let st_lock = desktop.studio.lock();
            let ctrl = st_lock.control.lock().unwrap();
            let analysis = ctrl.ad_skip_analysis.expect("live control holds updated analysis config");
            assert_eq!(analysis.ad_chroma_min, 95);
            assert_eq!(analysis.audio_loud_dbfs_tenths, -140);
            let offline = ctrl.ad_skip_offline_thresholds.as_ref().expect("live control holds offline thresholds");
            assert_eq!(offline.level_db, 8);
        }

        // 3. Invalid ad_skip_thresholds on capture_start are rejected locally without disrupting status.
        let bad = call(
            "capture_start",
            json!({"name": "bad-thresh", "ad_skip_thresholds": {"ad_skip_chroma_min": 999}}),
        );
        assert_eq!(bad["isError"], json!(true), "out-of-range capture_start threshold must fail locally: {bad}");
        let st2 = call("studio_status", json!({}));
        assert_eq!(st2["structuredContent"]["capture_settings"]["ad_skip_thresholds"]["ad_skip_chroma_min"], 95);

        crate::overrides::clear_cli_overrides();
    }

    #[test]
    fn capture_start_and_studio_status_stay_consistent_across_placeholder_real_and_failed_media() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("capture-start-status-consistency");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        studio
            .encode_profile_select("hevc", Some("software"))
            .unwrap();

        // 1. Unbound `source_switch("media", None, ...)` is refused cleanly,
        // while a persisted unbound `"media"` slot alongside a live `"color"`
        // layer on the active scene still starts cleanly, keeps
        // `studio_status.capture.running == true`, blocks a second
        // `capture_start`, and produces a real playable MP4 on stop.
        assert!(
            studio
                .source_switch("media", None, None, Some("Untitled"))
                .unwrap_err()
                .contains("file path")
        );
        {
            let mut st = studio.lock();
            let scenes = st.scene_set_mut().unwrap();
            let w = scenes.scenes[0].width;
            let h = scenes.scenes[0].height;
            scenes.scenes[0].layers.push(
                crate::screen_capture::studio::scene::Layer::full_canvas(
                    "media",
                    crate::screen_capture::studio::scene::SourceSpec {
                        kind: SourceKind::MediaFile,
                        id: "media".into(),
                    },
                    w,
                    h,
                ),
            );
            scenes.save().unwrap();
        }
        studio
            .source_switch("color", Some("c1"), Some("backdrop"), Some("Untitled"))
            .unwrap();

        let started = studio.capture_start(Some("placeholder-cap"), None).unwrap();
        assert_eq!(started["running"], json!(true));
        assert_eq!(started["name"], "placeholder-cap");
        assert!(
            studio
                .capture_start(None, None)
                .unwrap_err()
                .contains("already")
        );
        let status = studio.status(0).unwrap();
        assert_eq!(status["capture"]["running"], json!(true), "{status}");
        assert_eq!(status["capture"]["name"], "placeholder-cap");
        assert!(studio.live_runtime_state().recording);

        let stopped = studio.capture_stop().unwrap();
        assert_eq!(stopped["stopped"], json!(true), "{stopped}");
        assert_eq!(stopped["name"], "placeholder-cap");
        let output = PathBuf::from(stopped["output"].as_str().unwrap());
        assert!(output.is_file(), "capture output must exist: {}", output.display());
        let probed = crate::mp4_mux::probe_mp4(&output).unwrap();
        assert!(probed.has_moov && probed.has_mdat);
        assert!(
            probed.tracks.iter().any(|t| t.handler == *b"vide"),
            "capture output must carry a video track"
        );
        let status_after = studio.status(0).unwrap();
        assert_eq!(status_after["capture"]["running"], json!(false));
        assert!(!studio.live_runtime_state().recording);

        // 2. Scoped failure on a corrupted bound media file: `capture_start`
        // must fail honestly instead of reporting `running == true` with a dead
        // worker, `studio_status` must stay `running == false`, no spurious
        // `capture_started` event may be logged, and an inactive broken scene
        // must not prevent capturing a valid active scene.
        let corrupt_media = data.path.join("corrupt.mp4");
        fs::write(&corrupt_media, b"not a valid mp4 container").unwrap();
        studio.scene_new("BrokenMedia", Some(160), Some(90)).unwrap();
        studio
            .source_switch(
                "media",
                Some(&corrupt_media.to_string_lossy()),
                Some("broken-clip"),
                Some("BrokenMedia"),
            )
            .unwrap();

        let before_events = studio.lock().events.len();
        let failed = studio.capture_start(Some("broken-cap"), Some("BrokenMedia"));
        assert!(
            failed.is_err(),
            "corrupted active media source must refuse capture_start honestly: {failed:?}"
        );
        let failed_status = studio.status(0).unwrap();
        assert_eq!(
            failed_status["capture"]["running"],
            json!(false),
            "studio_status must agree with failed capture_start: {failed_status}"
        );
        assert!(!studio.live_runtime_state().recording);
        assert!(
            studio
                .capture_stop()
                .unwrap_err()
                .contains("No capture")
        );
        assert!(
            !studio
                .lock()
                .events
                .iter()
                .skip(before_events)
                .any(|e| e.kind == "capture_started"),
            "a failed capture_start must not log capture_started"
        );

        // 3. Recovery & inactive-scene isolation: with `BrokenMedia` still
        // present as an inactive scene, starting capture on a valid real-media
        // scene succeeds immediately without needing a server reset.
        let real_media = crate::guided::tests::playback(&data.path, true);
        studio.scene_new("ValidMedia", Some(160), Some(96)).unwrap();
        studio
            .source_switch(
                "media",
                Some(&real_media.to_string_lossy()),
                Some("recorded-clip"),
                Some("ValidMedia"),
            )
            .unwrap();
        let recovered = studio
            .capture_start(Some("recovered-cap"), Some("ValidMedia"))
            .unwrap();
        assert_eq!(recovered["running"], json!(true));
        let live_status = studio.status(0).unwrap();
        assert_eq!(live_status["capture"]["running"], json!(true), "{live_status}");
        assert_eq!(live_status["capture"]["name"], "recovered-cap");
        let rec_stop = studio.capture_stop().unwrap();
        assert_eq!(rec_stop["stopped"], json!(true), "{rec_stop}");
        assert_eq!(studio.status(0).unwrap()["capture"]["running"], json!(false));
    }

    #[test]
    fn stop_finished_capture_respects_capture_generation_and_engine_filter() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("stop-finished-capture-generation");
        let studio = Studio::default();
        studio.refresh_settings().unwrap();
        let corrupt = data.path.join("corrupt.mp4");
        fs::write(&corrupt, b"invalid mp4").unwrap();
        let reg = crate::engine_cli::runtime_settings().unwrap();
        let guided_plan = crate::guided::Request {
            workflow: crate::guided::Workflow::Record,
            source: Some(corrupt),
            directory: Some(data.path.join("captures")),
        }
        .resolve(reg)
        .unwrap();

        // Start a first guided capture and wait for its worker to finish.
        studio.start_guided_plan(&guided_plan).unwrap();
        let first_id = studio.lock().capture.as_ref().unwrap().id;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !studio
            .lock()
            .capture
            .as_ref()
            .is_some_and(|c| c.handle.finished())
        {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }

        // Reap the first capture and start a second guided capture that also finishes.
        studio.start_guided_plan(&guided_plan).unwrap();
        let second_id = studio.lock().capture.as_ref().unwrap().id;
        assert!(second_id > first_id, "capture ids must increase monotonically");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !studio
            .lock()
            .capture
            .as_ref()
            .is_some_and(|c| c.handle.finished())
        {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }

        // Even when the newer capture is also finished, a stop targeting the stale
        // first_id must leave the second capture untouched.
        assert!(matches!(
            studio.stop_finished_capture(Some(first_id), true).unwrap(),
            CaptureStopOutcome::NoCapture
        ));
        assert_eq!(studio.lock().capture.as_ref().map(|c| c.id), Some(second_id));

        // Targeting the matching second_id reaps it cleanly (returning the worker's error).
        assert!(studio.stop_finished_capture(Some(second_id), true).is_err());
        assert!(studio.lock().capture.is_none());
    }

    #[test]
    fn start_headless_fills_served_banner_endpoint_address() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("headless-served-banner");
        let mut rows = vec!["127.0.0.1"; 11];
        rows[9] = "true";
        fs::write(data.path.join("settings"), rows.join("\n")).unwrap();
        let (state, _rx) = State::start_headless(Some(0)).expect("headless MCP listener starts");
        let addresses = state.addresses();
        assert!(
            !addresses.is_empty(),
            "headless server must emit at least one served banner endpoint"
        );
        let mcp = addresses
            .iter()
            .find(|url| url.ends_with("/mcp"))
            .expect("served banner includes the /mcp endpoint");
        assert!(
            mcp.starts_with("http://127.0.0.1:"),
            "served banner endpoint must target loopback: {mcp}"
        );
        let port = state.bound_port().expect("listener reports bound port");
        assert_eq!(mcp, &format!("http://127.0.0.1:{port}/mcp"));
    }

    #[test]
    fn mixer_track_ids_agree_across_status_labels_meters_gui_and_controls() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mixer-track-id-agreement");
        let clip = data.path.join("scene_source.mp4");
        fs::write(&clip, b"placeholder").unwrap();
        let clip_id = clip.to_string_lossy().to_string();
        let mut rows = vec!["127.0.0.1"; 11];
        rows[9] = "true";
        fs::write(data.path.join("settings"), rows.join("\n")).unwrap();

        let (state, _rx) = State::start_headless(Some(0)).expect("headless state starts");
        state.shared.studio.refresh_settings().unwrap();
        state.shared.studio.scene_new("Main", Some(64), Some(64)).unwrap();
        state
            .shared
            .studio
            .source_switch("media", Some(&clip_id), Some("MediaLayer"), Some("Main"))
            .unwrap();
        state.shared.studio.refresh_settings().unwrap();

        // 1. Without application inputs:
        //    Track 1 = Program Mix, Track 2 = Microphone, Track 3 = Desktop,
        //    Track 4 = scene source (FIRST_SCENE_SOURCE_TRACK_ID).
        {
            let st = state.shared.studio.lock();
            let mut ctrl = st.control.lock().unwrap();
            ctrl.loudness_meters.insert(
                4,
                crate::planner::LiveLoudnessReading {
                    target_lufs: -23.0,
                    input_lufs: Some(-30.0),
                    output_lufs: Some(-23.0),
                    input_peak_dbtp: Some(-24.0),
                    output_peak_dbtp: Some(-17.0),
                    bypass: false,
                    render_context: None,
                },
            );
            ctrl.track_levels.insert(4, (0.25, 0.5));
        }
        state.studio_audio_mute(2, Some(true)).unwrap();
        state.studio_audio_gain(4, -3.5).unwrap();
        state.studio_audio_solo(4, Some(true)).unwrap();

        let status = state.shared.studio.status(0).unwrap();
        let tracks = status["audio_tracks"].as_array().unwrap();
        assert_eq!(tracks.len(), 4, "{status}");
        assert_eq!(tracks[0]["track"], 1);
        assert_eq!(tracks[0]["label"], "Program Mix");
        assert_eq!(tracks[1]["track"], 2);
        assert_eq!(tracks[1]["label"], "Microphone");
        assert_eq!(tracks[1]["muted"], true);
        assert!(tracks[1]["loudness"].is_null());
        assert_eq!(tracks[2]["track"], 3);
        assert_eq!(tracks[2]["label"], "Desktop");
        assert!(tracks[2]["loudness"].is_null());
        assert_eq!(tracks[3]["track"], 4);
        assert_eq!(tracks[3]["label"], clip_id);
        assert_eq!(tracks[3]["gain_db"], -3.5);
        assert_eq!(tracks[3]["solo"], true);
        assert_eq!(tracks[3]["loudness"]["output_lufs"], -23.0);
        assert_eq!(status["loudness_meters"]["4"]["output_lufs"], -23.0);
        assert_eq!(
            status["source_tracks"],
            json!([
                {"track": 2, "source": "Microphone"},
                {"track": 3, "source": "Desktop"},
                {"track": 4, "source": clip_id},
            ])
        );

        let labels = state.studio_audio_labels();
        assert_eq!(
            labels,
            vec!["Program Mix", "Microphone", "Desktop", clip_id.as_str()]
        );
        let (snap_count, snap_tracks) = state.studio_audio_snapshot();
        assert_eq!(snap_count, 4);
        assert_eq!(snap_tracks[1], (2, true, 0.0));
        assert_eq!(snap_tracks[3], (4, false, -3.5));
        assert_eq!(state.studio_filter_key(2), "mic");
        assert_eq!(state.studio_filter_key(3), "desktop");
        assert_eq!(state.studio_filter_key(4), clip_id);

        // 2. With 2 application inputs ("Game" = 3, "Music" = 4):
        //    Scene source shifts to track 3 + 2 = 5 along with its fader state,
        //    while track 2 (Microphone) stays muted.
        let apps = json!([
            {"label": "Game", "window": "Game:Audio:Player", "gain_db": -6.0},
            {"label": "Music", "window": "Music:Audio:Player", "mute": true}
        ])
        .to_string();
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("capture.app_audio_inputs={apps}"),
        ])
        .unwrap();
        state.shared.studio.refresh_settings().unwrap();
        {
            let st = state.shared.studio.lock();
            let mut ctrl = st.control.lock().unwrap();
            ctrl.loudness_meters.clear();
            ctrl.loudness_meters.insert(
                3,
                crate::planner::LiveLoudnessReading {
                    target_lufs: -18.0,
                    input_lufs: Some(-25.0),
                    output_lufs: Some(-18.0),
                    ..Default::default()
                },
            );
            ctrl.loudness_meters.insert(
                5,
                crate::planner::LiveLoudnessReading {
                    target_lufs: -23.0,
                    input_lufs: Some(-30.0),
                    output_lufs: Some(-23.0),
                    ..Default::default()
                },
            );
        }
        let status = state.shared.studio.status(0).unwrap();
        let tracks = status["audio_tracks"].as_array().unwrap();
        assert_eq!(tracks.len(), 5, "{status}");
        assert_eq!(tracks[1]["track"], 2);
        assert_eq!(tracks[1]["label"], "Microphone");
        assert_eq!(tracks[1]["muted"], true);
        assert_eq!(tracks[2]["track"], 3);
        assert_eq!(tracks[2]["label"], "Game");
        assert_eq!(tracks[2]["gain_db"], -6.0);
        assert_eq!(tracks[2]["loudness"]["output_lufs"], -18.0);
        assert_eq!(status["loudness_meters"]["3"]["output_lufs"], -18.0);
        assert_eq!(tracks[3]["track"], 4);
        assert_eq!(tracks[3]["label"], "Music");
        assert_eq!(tracks[3]["muted"], true);
        assert_eq!(tracks[4]["track"], 5);
        assert_eq!(tracks[4]["label"], clip_id);
        assert_eq!(tracks[4]["gain_db"], -3.5);
        assert_eq!(tracks[4]["solo"], true);
        assert_eq!(tracks[4]["loudness"]["output_lufs"], -23.0);
        assert_eq!(status["loudness_meters"]["5"]["output_lufs"], -23.0);
        assert_eq!(
            status["source_tracks"],
            json!([
                {"track": 2, "source": "Microphone"},
                {"track": 3, "source": "Game"},
                {"track": 4, "source": "Music"},
                {"track": 5, "source": clip_id},
            ])
        );
        assert_eq!(
            state.studio_audio_labels(),
            vec!["Program Mix", "Microphone", "Game", "Music", clip_id.as_str()]
        );
        assert_eq!(state.studio_filter_key(2), "mic");
        assert_eq!(state.studio_filter_key(3), "Game");
        assert_eq!(state.studio_filter_key(4), "Music");
        assert_eq!(state.studio_filter_key(5), clip_id);

        // 3. Clearing application inputs shifts the scene source cleanly back to track 4.
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "capture.app_audio_inputs=[]".to_owned(),
        ])
        .unwrap();
        state.shared.studio.refresh_settings().unwrap();
        let status = state.shared.studio.status(0).unwrap();
        let tracks = status["audio_tracks"].as_array().unwrap();
        assert_eq!(tracks[1]["track"], 2);
        assert_eq!(tracks[1]["muted"], true);
        assert_eq!(tracks[2]["track"], 3);
        assert_eq!(tracks[2]["label"], "Desktop");
        assert_eq!(tracks[3]["track"], 4);
        assert_eq!(tracks[3]["label"], clip_id);
        assert_eq!(tracks[3]["gain_db"], -3.5);
        assert_eq!(tracks[3]["solo"], true);
    }
}
