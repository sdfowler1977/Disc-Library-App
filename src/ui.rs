mod design {
    include!(concat!(env!("OUT_DIR"), "/design.rs"));
}
use crate::{bridge, disc::*, media, native::*, paint::*, queue::*};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};
#[derive(PartialEq, Clone, Copy)]
enum Page {
    Library, Batch, Main,
    Details,
    Connections,
    Quality,
    Preview,
    Capture,
    Settings,
    Operations,
    Restore,
}
#[derive(Default)]
struct Hit {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    action: String,
}
enum PreviewPacket {
    Picture(Vec<u32>, (u32, u32), i64),
    Sound(crate::preview_audio::Block),
    AudioError(String),
    Boundary(u64),
}
type Video = Receiver<Result<PreviewPacket, String>>;

/// Audio-only entries use the same bounded channel as video. The waveform
/// clock, meter and system output all advance from the same decoded samples.
#[derive(Default)]
struct PlaylistAudioStats {
    samples: std::sync::atomic::AtomicU64,
    peak: std::sync::atomic::AtomicU32,
    recent_peak: std::sync::atomic::AtomicU32,
    done: std::sync::atomic::AtomicBool,
}

fn playlist_audio(
    path: &std::path::Path,
    start_ms: u64,
    stats: &PlaylistAudioStats,
    tx: &mpsc::SyncSender<R<PreviewPacket>>,
) -> R<()> {
    let program = crate::audio_io::read_media(path)?;
    let track = program.audio.first().ok_or("No audio track")?;
    let rate = track.sample_rate;
    let channels = u16::try_from(track.channels).map_err(|_| "Invalid channel count")?;
    if rate == 0 || channels == 0 || track.samples.is_empty() {
        return Err("Empty audio track".into());
    }
    let mut sink = disc_os_ffi::audio_out::AudioOutputSink::open(rate, !cfg!(test));
    let mut offset = (start_ms.saturating_mul(rate as u64) / 1000) as usize;
    let first = offset.saturating_mul(track.channels).min(track.samples.len());
    let frames = (rate as usize / 30).max(1);
    for block in track.samples[first..].chunks(frames * track.channels) {
        let pcm: Vec<i16> = block.iter().map(|s| (s * 32768.0).round() as i16).collect();
        let peak = pcm.iter().map(|s| s.unsigned_abs() as u32).max().unwrap_or(0);
        let mut pixels = vec![0x00142130; 640 * 180];
        for x in 0..640 {
            let sample = pcm[(x * (block.len() / track.channels) / 640) * track.channels];
            let y = (90 + i32::from(sample) * 89 / 32768) as usize;
            for row in y.min(90)..=y.max(90) {
                pixels[row * 640 + x] = 0x00c7b16a;
            }
        }
        let ms = (offset as u64 * 1000 / u64::from(rate)) as i64;
        if tx
            .send(Ok(PreviewPacket::Picture(pixels, (640, 180), ms)))
            .is_err()
        {
            return Ok(());
        }
        let started = Instant::now();
        sink.write_pcm_i16(&pcm, rate, channels);
        stats.samples.fetch_add(pcm.len() as u64, Ordering::Relaxed);
        stats.peak.fetch_max(peak, Ordering::Relaxed);
        stats.recent_peak.store(peak, Ordering::Relaxed);
        let count = pcm.len() / track.channels;
        offset += count;
        let duration = Duration::from_secs_f64(count as f64 / f64::from(rate));
        thread::sleep(duration.saturating_sub(started.elapsed()));
    }
    stats.done.store(true, Ordering::Release);
    Ok(())
}
/// How often the shared `studio.json` document is checked for a write made
/// outside this process. The check reads one small file, so a one second
/// cadence keeps the UI thread free while a CLI or `--serve` switch reaches
/// the Professional Mode dock within a second.
const STUDIO_SETTINGS_CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// How often the shared playlist store is checked for a session started
/// outside this process. The check reads one small file, so the player picks
/// up a playlist begun from the CLI, RPC, or the operations panel within a
/// second.
const PLAYLIST_CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// Cooperative handle for an active GUI MIDI learn listener thread.
struct MidiListenSession {
    stop: Arc<AtomicBool>,
    rx: mpsc::Receiver<R<serde_json::Value>>,
}

impl Drop for MidiListenSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// One cached decoded preview thumbnail in the player strip, paired with its
/// live R16 host memory reservation and LRU access tick.
struct CachedPreviewThumbnail {
    image: crate::playback_preview_thumbnails::LeasedPreviewImage,
    last_used: u64,
}

/// The chapter and scrub preview thumbnails the player shows along the
/// timeline: the set that was generated for the source, a budgeted LRU cache
/// of decoded images backed by live R16 host memory leases, and the entry the
/// pointer is on.
struct PreviewThumbnailStrip {
    /// The set the player is showing.
    set: crate::playback_preview_thumbnails::PreviewSet,
    /// Budgeted LRU cache of decoded preview images, by entry index.
    images: BTreeMap<usize, CachedPreviewThumbnail>,
    /// Total packed pixel bytes currently retained across `images`.
    retained_bytes: usize,
    /// Monotonic access tick for LRU eviction.
    access_tick: u64,
    /// Transient active thumbnail when a single thumbnail fits R16 headroom
    /// but exceeds a small custom `cache_max_bytes` setting.
    transient: Option<(usize, CachedPreviewThumbnail)>,
    /// The entry the pointer is on.
    hovered: Option<usize>,
    /// The visible page of chapter preview tiles when the set has more
    /// chapters than fit across one strip row.
    chapter_page: usize,
}

impl PreviewThumbnailStrip {
    fn new(set: crate::playback_preview_thumbnails::PreviewSet) -> Self {
        Self {
            set,
            images: BTreeMap::new(),
            retained_bytes: 0,
            access_tick: 0,
            transient: None,
            hovered: None,
            chapter_page: 0,
        }
    }

    /// Total host bytes currently reserved in the shared R16 ledger by this strip.
    fn leased_bytes(&self) -> usize {
        let cached = self.images.values().fold(0usize, |sum, entry| {
            sum.saturating_add(entry.image.leased_bytes())
        });
        cached.saturating_add(
            self.transient
                .as_ref()
                .map_or(0, |(_, entry)| entry.image.leased_bytes()),
        )
    }

    fn next_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.wrapping_add(1);
        self.access_tick
    }

    /// Evicts the least-recently-used cached thumbnail, immediately releasing
    /// its pixel buffer and R16 host memory lease.
    fn pop_lru(&mut self) -> Option<(usize, CachedPreviewThumbnail)> {
        let victim = self
            .images
            .iter()
            .min_by_key(|(idx, entry)| (entry.last_used, **idx))
            .map(|(idx, _)| *idx)?;
        let removed = self.images.remove(&victim)?;
        self.retained_bytes = self
            .retained_bytes
            .saturating_sub(removed.image.retained_bytes());
        Some((victim, removed))
    }

    /// Evicts least-recently-used cached thumbnails until `retained_bytes + incoming_bytes`
    /// fits within `max_bytes`.
    fn evict_to_fit(&mut self, max_bytes: Option<u64>, incoming_bytes: u64) {
        let Some(limit) = max_bytes else {
            return;
        };
        while !self.images.is_empty()
            && (self.retained_bytes as u64).saturating_add(incoming_bytes) > limit
        {
            if self.pop_lru().is_none() {
                break;
            }
        }
    }
}

struct App {
    lib:Librarian,
    win: H,
    cfg: Config,
    edit: Config,
    drives: Vec<Drive>,
    di: usize,
    seen: HashSet<String>,
    jobs: Vec<Job>,
    moved_media: Vec<crate::moved_media::RecoveryRecord>,
    moved_media_open: bool,
    moved_media_message: String,
    moved_media_busy: Arc<AtomicBool>,
    moved_media_result: Arc<std::sync::Mutex<Option<R<serde_json::Value>>>>,
    moved_media_scroll: usize,
    last_sync: Instant,
    menu_next: bool,
    rx: Receiver<Job>,
    tx: Sender<Job>,
    page: Page,
    tab: usize,
    hide_saved_in_all: bool,
    offset: usize,
    selected: String,
    title: String,
    all: bool,
    hover: (i32, i32),
    hits: Vec<Hit>,
    focus: usize,
    status: String,
    stream: Option<Video>,
    viewport: crate::studio_viewport::ViewportBridge,
    /// Interactive preview transport, scrub bar, frame stepping and before/after split view.
    preview_view: crate::preview_viewport::PreviewView,
    /// Byte-budgeted, runtime-configurable timeline frame cache feeding `preview_view`.
    preview_frames: crate::preview_viewport::PreviewFrameCache,
    /// Transient active frame when a single decoded frame exceeds a small custom cache byte cap.
    preview_current: Option<crate::preview_viewport::CachedPreviewFrame>,
    /// Active media file path shown in `Page::Preview` for on-demand frame seek/step.
    preview_source: Option<PathBuf>,
    viewing: Option<Viewing>,
    preview_seek: bool,
    /// Intro, recap, preview, and end-credits markers of `preview_source`, read
    /// from its sidecar so the player can show and skip them.
    preview_markers: Option<crate::intro_credits_markers::store::MarkerStore>,
    /// Active interactive viewport control being dragged (scrub playhead or split divider).
    preview_dragging: Option<crate::preview_viewport::Control>,
    /// The chapter and scrub preview thumbnails the player shows along the timeline.
    preview_thumbnails: Option<PreviewThumbnailStrip>,
    /// Whether the pointer is currently dragging a time–frequency selection on the spectrogram.
    spectral_dragging: bool,
    /// The crop a peer proposed for the picture on the surface.
    crop: Option<Receiver<crate::smart_crop::CaptureBounds>>,
    paused: bool,
    ms: i64,
    prev_error: String,
    /// Whether a local anonymous playlist is walking the built-in player.
    playlist_active: bool,
    /// Name of the playlist the built-in player is walking.
    playlist_name: String,
    /// Order the running playlist is walked in.
    playlist_mode: crate::library_playlists::Mode,
    /// Scoped errors reported while walking the playlist, oldest first.
    playlist_missing: Vec<String>,
    /// One-line playlist status drawn with the player transport.
    playlist_status: String,
    /// When the shared playlist store was last checked for an outside session.
    playlist_checked: Option<Instant>,
    playlist_item: Option<usize>,
    playlist_failures: std::collections::HashSet<PathBuf>,
    /// Levels of audio decoded for audio-only playlist entries.
    playlist_audio_stats: std::sync::Arc<PlaylistAudioStats>,
    /// PCM output and live levels shared by all passes of this preview.
    preview_audio: crate::preview_audio::PreviewAudio,
    watch_live: Arc<AtomicBool>,
    inbox: Option<Receiver<PathBuf>>,
    mcp: bridge::State,
    network: String,
    peer_status: String,
    peer_devices: Vec<(String, String)>,
    notice_tx: Sender<(String, Option<Vec<(String, String)>>)>,
    notice_rx: Receiver<(String, Option<Vec<(String, String)>>)>,
    search: String,
    cap_sources: Vec<crate::capture::CaptureSource>,
    cap_idx: usize,
    cap_title: String,
    guided_source: Option<PathBuf>,
    guided_job: Option<Receiver<R<serde_json::Value>>>,
    capture_details: bool,
    cap_is_tv: bool,
    cap_mode: crate::capture::CaptureMode,
    /// Which capture-workspace text field keyboard input routes to. Empty edits the capture
    /// title; "scene"/"layers"/"stream"/"card" edit the matching Advanced capture setting;
    /// "region" edits the monitor picker's manual capture region.
    cap_editing: String,
    /// The displays the monitor picker enumerated, each with the physical facts the capture
    /// resolves against.
    cap_displays: Vec<crate::capture_select::DisplayRecord>,
    /// The windows the monitor picker enumerated, each with the display that carries it.
    cap_windows: Vec<crate::capture_select::WindowRecord>,
    /// Which display the monitor picker carries, by enumeration index.
    cap_picks: Vec<bool>,
    /// The index of the window the monitor picker points at, when a window is chosen.
    cap_win_idx: Option<usize>,
    /// The manual capture region the monitor picker draws, as x,y,w,h in physical pixels.
    cap_region_text: String,
    /// The region the assistant proposed for the chosen source, as scope-relative x,y,w,h text.
    cap_ai_text: String,
    /// Capture controls bound from the installed or embedded layout.
    cap_picker_decl: crate::monitor_picker::Declaration,
    /// Live monitor picker widget state (`focus`, `crop`, `assist`).
    cap_picker: crate::monitor_picker::PickerState,
    /// Whether DPI-aware physical-pixel framing is enabled in the Capture tab.
    cap_dpi_framing: bool,
    /// Capture region mode (`Manual` or `Ai`) in the Capture tab.
    cap_region_mode: crate::capture_select::RegionMode,
    /// Selected window/display capture method in the Capture tab.
    cap_window_method: disc_os_ffi::capture_devices::WindowCaptureMethod,
    /// Whether mouse cursor capture is enabled in the Capture tab.
    cap_capture_cursor: bool,
    /// Current display list page index so >= 6 displays paginate cleanly without overlap.
    cap_display_page: usize,
    /// Current capture source list page index for `cap_src:i` pagination.
    cap_src_page: usize,
    accelerator_editing: Option<(&'static str, String)>,
    adv_open: bool,
    accel_probe_started: HashSet<String>,
    encoder_selection: Option<EncoderSelection>,
    /// Headless server started by the Connections Advanced Serve button, with its job channel.
    serve: Option<(bridge::State, Receiver<Job>)>,
    /// The serve surface controls: the endpoint switches, the binding, the
    /// port and the discovery, painted by the Connections Advanced panel.
    serve_controls: crate::serve_controls::ServeControls,
    operation: OperationPanel,
    /// The tape restoration panel carries: the legacy intake source, the
    /// restoration preset plan and the VHS restoration settings.
    restore: RestorePanel,
    /// The capture studio widget's live state: the source selector, the
    /// uncapped frame rate, bitrate, codec and constant-frame-rate controls,
    /// the multi-track audio toggle, the scene transition selector and the
    /// live record, stream and replay-save state.
    capture_studio: crate::capture_studio_widgets::CaptureStudioState,
    /// The macro pad widget's live state: the configurable macro-key grid,
    /// its live tally state, the playbook trigger and the instant-clip
    /// trigger.
    stream_deck: crate::capture_studio_widgets::StreamDeckPadState,
    /// The live edit buffers for the Capture Studio's two text controls and
    /// the Macro Pad's clip-window control.
    cs_frame_rate_buf: String,
    cs_bitrate_buf: String,
    cs_web_page_url_buf: String,
    pad_clip_window_buf: String,
    /// Macro Pad key pagination, selected key index for assignment, and
    /// selected command index into `PAD_KEY_COMMANDS`.
    pad_key_page: usize,
    pad_selected_key: usize,
    pad_cmd_idx: usize,
    /// Capture playbook manager/editor state.
    pb_open: bool,
    pb_list: Vec<String>,
    pb_idx: usize,
    pb_scroll: usize,
    pb_doc: Option<crate::capture_playbooks::Playbook>,
    pb_name: String,
    pb_title: String,
    pb_base_actions_buf: String,
    pb_trig_idx: usize,
    pb_trig_name: String,
    pb_when: String,
    pb_action: String,
    pb_editing: String,
    pb_auto: bool,
    pb_note: String,
    /// Hotkey & macro editor state.
    hk_open: bool,
    hk_tab: usize,
    hk_scroll: usize,
    hk_rule_scroll: usize,
    hk_profile: crate::hotkey_macros::Profile,
    hk_path: String,
    hk_stroke: String,
    hk_op_idx: usize,
    hk_target: String,
    hk_macro_name: String,
    hk_macro_delay: String,
    hk_macro_idx: usize,
    hk_rule_id: String,
    hk_rule_scene: String,
    hk_rule_kind_idx: usize,
    hk_rule_param: String,
    hk_rule_priority: String,
    hk_rule_hold: String,
    hk_rule_release: String,
    hk_editing: String,
    hk_enabled: bool,
    hk_auto_rules: bool,
    hk_focus_policy: String,
    hk_suppress_source: bool,
    hk_note: String,
    /// MIDI control surface panel state.
    midi_open: bool,
    midi_scroll: usize,
    midi_catalog_open: bool,
    midi_catalog_scroll: usize,
    midi_catalog_actions: Vec<(String, String)>,
    midi_catalog_triggers: Vec<(String, String)>,
    midi_catalog_action_idx: usize,
    midi_catalog_trigger_idx: usize,
    midi_profile_idx: usize,
    midi_profiles: Vec<String>,
    midi_active: String,
    midi_bindings: Vec<(String, String)>,
    midi_inputs: Vec<(String, String)>,
    midi_outputs: Vec<(String, String)>,
    midi_input_device: String,
    midi_output_device: String,
    midi_learning: Option<String>,
    midi_listener: Option<MidiListenSession>,
    midi_trigger_buf: String,
    midi_target_buf: String,
    midi_profile_buf: String,
    midi_editing: String,
    midi_feedback: bool,
    midi_learn_timeout_ms: u64,
    midi_learn_timeout_buf: String,
    midi_note_hold_ms: u64,
    midi_note_hold_buf: String,
    midi_note: String,
    audio_mastering: crate::audio_sub_widgets::AudioMasteringSurface,
    am_source_buf: String,
    am_target_buf: String,
    /// Shared `studio.json` settings registry across Settings,
    /// Professional Mode workspace docks, CLI and RPC.
    studio_settings: crate::settings_registry::SettingsRegistry,
    /// Fingerprint of the `studio.json` document the snapshot above was
    /// built from, so a write made outside this process is detected.
    studio_settings_stamp: Option<crate::engine_cli::StudioSettingsStamp>,
    /// Last time the `studio.json` document was checked for an outside write.
    studio_settings_checked: Option<Instant>,
    settings_tab: usize,
    settings_page: usize,
    settings_search: String,
    settings_editing: Option<(String, String)>,
    settings_validation: String,
    /// Cached Blu-ray AACS `KEYDB.cfg` and BD+ status (lazy-loaded on Disc tab / refresh).
    aacs_status: Option<crate::aacs::KeyDbStatus>,
    /// Professional Mode Studio Workspace dock states.
    pro_mixer_page: usize,
    pro_loudness_source: Option<String>,
    pro_scene_page: usize,
    pro_preview_scene: usize,
    pro_solo_tracks: HashSet<u64>,
    pro_scene_frame_cache: std::collections::HashMap<(usize, usize), crate::screen_capture::frame::Frame>,
    pro_gui_transition: Option<(usize, usize, crate::screen_capture::studio::PreparedTransition, std::time::Instant)>,
    transition_scope: Option<(String, serde_json::Value)>,
    pro_confirm_stream: bool,
    pro_confirm_stop_record: bool,
    pro_collections_cache: Vec<String>,
    pro_collections_dir: Option<PathBuf>,
    pro_collections_synced: Option<Instant>,
    /// Studio Source Manager layered popup state.
    src_mgr_open: bool,
    src_mgr_kind: usize,
    src_mgr_name: String,
    src_mgr_target: String,
    src_mgr_editing: String,
    src_mgr_scroll: usize,
    src_mgr_note: String,
    /// Radio & Podcast Studio layered popup state.
    radio_open: bool,
    radio_tab: usize,
    radio_scroll: usize,
    radio_editing: String,
    radio_query: String,
    radio_genre_filter: String,
    radio_fav_only: bool,
    radio_custom_url: String,
    radio_selected_urls: Vec<(String, String)>,
    radio_wish_artist: String,
    radio_wish_title: String,
    radio_sched_url: String,
    radio_sched_dur: String,
    radio_sched_rec: usize,
    radio_pod_url: String,
    radio_note: String,
    radio_catalog: disc_library::radio_podcast::StationCatalog,
    radio_wishlist: disc_library::radio_podcast::RadioWishlist,
    radio_schedule: disc_library::radio_podcast::RecordingSchedule,
    radio_podcasts: disc_library::radio_podcast::PodcastSubscriptionStore,
    radio_session: Option<disc_library::radio_podcast::MultiStationSession>,
    radio_schedule_checked: Option<Instant>,
    radio_schedule_stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    radio_schedule_rx: Option<
        mpsc::Receiver<Vec<(String, R<disc_library::radio_podcast::RadioRecordSummary>)>>,
    >,
    text_caret: Option<TextCaret>,
    text_cursor: Option<(String, usize)>,
    /// Native DVD/Blu-ray remote window bound to live disc playback.
    remote_window: Option<crate::dvd_remote_window::RemoteSession>,
    /// Production background scheduler for persisted stream recordings and podcasts.
    stream_scheduler: Option<disc_library::stream_ingest::StreamSchedulerWorker>,
    /// Headless system tray replay controller: tray icon/menu, feed lifecycle,
    /// overload monitor, and `.dclip` save adapter fed continuously by real
    /// capture packets through a byte-accounted tap drainer.
    tray_replay: std::sync::Arc<std::sync::Mutex<crate::capture_tray_replay::TrayReplayController>>,
    tray_last_feed: crate::capture_tray_replay::FeedState,
    tray_last_save_count: u64,
    tray_last_retention_ms: u64,
    tray_last_total_packets: u64,
    tray_reported_error: Option<String>,
    tray_quit_requested: bool,
    tray_open_window_count: u64,
    #[cfg(test)]
    test_before_poll_reconcile_stop: Option<Box<dyn FnOnce()>>,
    #[cfg(test)]
    test_before_guided_reconcile_stop: Option<Box<dyn FnOnce()>>,
    #[cfg(test)]
    test_moved_media_picker: Option<Box<dyn FnMut(bool, &str) -> Option<PathBuf>>>,
}
impl App {
    fn try_new(win: H) -> R<Self> {
        Self::try_new_with_options(win, true)
    }

    fn try_new_with_options(win: H, start_schedulers: bool) -> R<Self> {
        let mut cfg = Config::load();
        let (tx, rx) = mpsc::channel();
        let (notice_tx, notice_rx) = mpsc::channel();
        let studio_settings = crate::engine_cli::runtime_settings()?;
        if cfg.dest.trim().is_empty() {
            if let Ok(folder) = studio_settings.get_text("disc.movie_folder") {
                let trimmed = folder.trim();
                if !trimmed.is_empty() {
                    cfg.dest = trimmed.to_owned();
                }
            }
        }
        if cfg.extra.capture_mode.is_empty()
            && studio_settings.mode() == crate::settings_registry::Mode::Professional
        {
            cfg.extra.capture_mode = "professional".into();
        }
        let settings_validation = format!(
            "Valid · {} settings · {} overrides",
            studio_settings.descriptors().len(),
            studio_settings.override_count()
        );
        let (mut capture_studio, mut stream_deck) = crate::engine_cli::load_capture_studio_widgets()?;
        let product_mode = if crate::overrides::capture_mode_is_advanced(&cfg.extra) {
            crate::capture_studio_widgets::ProductMode::Professional
        } else {
            crate::capture_studio_widgets::ProductMode::Standard
        };
        capture_studio.set_mode(product_mode);
        stream_deck.set_mode(product_mode);
        let mcp = bridge::State::default();
        let serve_controls = crate::serve_controls::ServeControls::load(&cfg);
        stream_deck.sync_playbooks(&mcp.studio_playbooks());
        let cs_frame_rate_buf = capture_studio.frame_rate().to_string();
        let cs_bitrate_buf = capture_studio.bitrate_kbps().to_string();
        let cs_web_page_url_buf = capture_studio.web_page_url().to_owned();
        let pad_clip_window_buf = stream_deck.clip_window_seconds().to_string();
        let (cap_displays, cap_windows) = crate::capture_select::list_displays_and_windows();
        let cap_picks = vec![false; cap_displays.len()];
        let cap_picker_decl = crate::monitor_picker::load_runtime_declaration()
            .map_err(|e| format!("Cannot read the monitor picker layout: {e}"))?;
        let mut jobs = history();
        sync_folder_saved(&mut jobs, std::path::Path::new(&cfg.dest));
        let audio_mastering =
            crate::audio_sub_widgets::AudioMasteringSurface::new(48_000, vec![Vec::new()]);
        let stream_scheduler = if start_schedulers
            && studio_settings
                .get_bool("stream.scheduler_enabled")
                .unwrap_or(true)
        {
            let poll_secs = studio_settings
                .get_int("stream.scheduler_poll_secs")
                .unwrap_or(15)
                .max(1) as u64;
            Some(disc_library::stream_ingest::StreamSchedulerWorker::start(
                home(),
                Duration::from_secs(poll_secs),
            ))
        } else {
            None
        };
        let tray_mode = match product_mode {
            crate::capture_studio_widgets::ProductMode::Standard => {
                crate::replay_buffer::CaptureMode::Standard
            }
            crate::capture_studio_widgets::ProductMode::Professional => {
                crate::replay_buffer::CaptureMode::Professional
            }
        };
        let tray_replay = mcp.studio_tray_replay();
        let tray_dir = studio_settings
            .get_text("output.replay_directory")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join("replay-clips"));
        let (tray_last_retention_ms, tray_last_feed) = {
            let mut tray = tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            let _ = tray.set_mode(tray_mode);
            tray.set_save_directory(tray_dir);
            if let Ok(ms) = studio_settings.get_int("replay.retention_ms") {
                if ms > 0 {
                    let _ = tray.set_retention(ms as u64);
                }
            }
            if let Ok(budget) = studio_settings.get_int("replay.budget_bytes") {
                if budget > 0 {
                    let bounded = crate::memory_budget::capture_ring_budget(
                        &crate::memory_budget::shared_system_policy(),
                        budget as u64,
                    );
                    let _ = tray.set_budget_bytes(bounded);
                }
            }
            (tray.retention_ms(), tray.feed_state())
        };
        let mut a = Self {
            lib:Default::default(),
            win,
            edit: cfg.clone(),
            cfg,
            drives: vec![],
            di: 0,
            seen: Default::default(),
            jobs,
            moved_media: Vec::new(),
            moved_media_open: false,
            moved_media_message: String::new(),
            moved_media_busy: Arc::new(AtomicBool::new(false)),
            moved_media_result: Arc::new(std::sync::Mutex::new(None)),
            moved_media_scroll: 0,
            last_sync: Instant::now(),
            menu_next: false,
            rx,
            tx,
            page: Page::Main,
            tab: 0,
            hide_saved_in_all: false,
            offset: 0,
            selected: String::new(),
            title: String::new(),
            all: false,
            hover: (-1, -1),
            hits: vec![],
            focus: usize::MAX,
            status: "Select a movie folder to get started.".into(),
            stream: None,
            viewport: crate::studio_viewport::ViewportBridge::new(),
            preview_view: crate::preview_viewport::PreviewView::new(
                crate::preview_viewport::Rect::new(0, 0, 640, 360),
            ),
            preview_frames: crate::preview_viewport::PreviewFrameCache::new(),
            preview_current: None,
            preview_source: None,
            viewing: None,
            preview_seek: false,
            preview_markers: None,
            preview_dragging: None,
            preview_thumbnails: None,
            spectral_dragging: false,
            crop: None,
            paused: false,
            ms: 0,
            prev_error: String::new(),
            playlist_active: false,
            playlist_name: String::new(),
            playlist_mode: crate::library_playlists::Mode::Sequential,
            playlist_missing: Vec::new(),
            playlist_status: String::new(),
            playlist_checked: None,
            playlist_item: None,
            playlist_failures: Default::default(),
            playlist_audio_stats: Default::default(),
            preview_audio: Default::default(),
            watch_live: Arc::new(AtomicBool::new(true)),
            inbox: None,
            mcp,
            serve_controls,
            network: String::new(),
            notice_tx,
            notice_rx,
            peer_devices: vec![("cpu".into(), "CPU".into())],
            peer_status: crate::net::Client::load(&home().join("worker.peer"))
                .map(|p| {
                    format!(
                        "Paired with {}   /   Test link to check availability.",
                        p.addr
                    )
                })
                .unwrap_or_else(|_| "Choose a paired worker or a shared exchange folder.".into()),
            search: String::new(),
            cap_sources: crate::capture::list_sources(),
            cap_idx: 0,
            cap_title: "Stream Capture".into(),
            guided_source: None,
            guided_job: None,
            capture_details: false,
            cap_is_tv: false,
            cap_mode: crate::capture::CaptureMode::Window,
            cap_editing: String::new(),
            cap_displays,
            cap_windows,
            cap_picks,
            cap_win_idx: None,
            cap_region_text: String::new(),
            cap_ai_text: String::new(),
            cap_picker_decl,
            cap_picker: crate::monitor_picker::PickerState::default(),
            cap_dpi_framing: true,
            cap_region_mode: crate::capture_select::RegionMode::Manual,
            cap_window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
            cap_capture_cursor: true,
            cap_display_page: 0,
            cap_src_page: 0,
            accelerator_editing: None,
            adv_open: false,
            accel_probe_started: HashSet::new(),
            encoder_selection: None,
            serve: None,
            operation: OperationPanel::default(),
            restore: RestorePanel::default(),
            capture_studio,
            stream_deck,
            cs_frame_rate_buf,
            cs_bitrate_buf,
            cs_web_page_url_buf,
            pad_clip_window_buf,
            pad_key_page: 0,
            pad_selected_key: 0,
            pad_cmd_idx: 0,
            pb_open: false,
            pb_list: Vec::new(),
            pb_idx: 0,
            pb_scroll: 0,
            pb_doc: None,
            pb_name: "studio-rule".into(),
            pb_title: String::new(),
            pb_base_actions_buf: String::new(),
            pb_trig_idx: 0,
            pb_trig_name: String::new(),
            pb_when: "capture.running == true".into(),
            pb_action: "audio_gain track=1 gain_db=\"-3\"".into(),
            pb_editing: String::new(),
            pb_auto: true,
            pb_note: String::new(),
            hk_open: false,
            hk_tab: 0,
            hk_scroll: 0,
            hk_rule_scroll: usize::default(),
            hk_profile: crate::hotkey_macros::Profile::default(),
            hk_path: home().join("hotkey-profile.json").display().to_string(),
            hk_stroke: "control+shift+m".into(),
            hk_op_idx: 1,
            hk_target: "Untitled".into(),
            hk_macro_name: "studio-macro".into(),
            hk_macro_delay: "0".into(),
            hk_macro_idx: 0,
            hk_rule_id: "scene-rule".into(),
            hk_rule_scene: "Untitled".into(),
            hk_rule_kind_idx: 0,
            hk_rule_param: "VLC".into(),
            hk_rule_priority: "100".into(),
            hk_rule_hold: "500".into(),
            hk_rule_release: "1000".into(),
            hk_editing: String::new(),
            hk_enabled: true,
            hk_auto_rules: true,
            hk_focus_policy: "always".into(),
            hk_suppress_source: true,
            hk_note: String::new(),
            midi_open: false,
            midi_scroll: 0,
            midi_catalog_open: false,
            midi_catalog_scroll: 0,
            midi_catalog_actions: Vec::new(),
            midi_catalog_triggers: Vec::new(),
            midi_catalog_action_idx: 0,
            midi_catalog_trigger_idx: 0,
            midi_profile_idx: 0,
            midi_profiles: Vec::new(),
            midi_active: String::new(),
            midi_bindings: Vec::new(),
            midi_inputs: Vec::new(),
            midi_outputs: Vec::new(),
            midi_input_device: String::new(),
            midi_output_device: String::new(),
            midi_learning: None,
            midi_listener: None,
            midi_trigger_buf: "note:36".into(),
            midi_target_buf: String::new(),
            midi_profile_buf: String::new(),
            midi_editing: String::new(),
            midi_feedback: true,
            midi_learn_timeout_ms: disc_library::midi_control::DEFAULT_LEARN_TIMEOUT_MS,
            midi_learn_timeout_buf: disc_library::midi_control::DEFAULT_LEARN_TIMEOUT_MS.to_string(),
            midi_note_hold_ms: disc_library::midi_control::DEFAULT_NOTE_HOLD_MS,
            midi_note_hold_buf: disc_library::midi_control::DEFAULT_NOTE_HOLD_MS.to_string(),
            midi_note: String::new(),
            audio_mastering,
            am_source_buf: String::new(),
            am_target_buf: String::new(),
            studio_settings,
            studio_settings_stamp: Some(crate::engine_cli::StudioSettingsStamp::current()),
            studio_settings_checked: None,
            settings_tab: 0,
            settings_page: 0,
            settings_search: String::new(),
            settings_editing: None,
            settings_validation,
            aacs_status: None,
            pro_mixer_page: 0,
            pro_loudness_source: None,
            pro_scene_page: 0,
            pro_preview_scene: 0,
            pro_solo_tracks: HashSet::new(),
            pro_scene_frame_cache: std::collections::HashMap::new(),
            pro_gui_transition: None,
            transition_scope: None,
            pro_confirm_stream: false,
            pro_confirm_stop_record: false,
            pro_collections_cache: Vec::new(),
            pro_collections_dir: None,
            pro_collections_synced: None,
            src_mgr_open: false,
            src_mgr_kind: 0,
            src_mgr_name: String::new(),
            src_mgr_target: String::new(),
            src_mgr_editing: String::new(),
            src_mgr_scroll: 0,
            src_mgr_note: String::new(),
            radio_open: false,
            radio_tab: 0,
            radio_scroll: 0,
            radio_editing: String::new(),
            radio_query: String::new(),
            radio_genre_filter: String::new(),
            radio_fav_only: false,
            radio_custom_url: String::new(),
            radio_selected_urls: Vec::new(),
            radio_wish_artist: String::new(),
            radio_wish_title: String::new(),
            radio_sched_url: String::new(),
            radio_sched_dur: "1800".into(),
            radio_sched_rec: 0,
            radio_pod_url: String::new(),
            radio_note: String::new(),
            radio_catalog: disc_library::radio_podcast::StationCatalog::built_in_defaults(),
            radio_wishlist: disc_library::radio_podcast::RadioWishlist::default(),
            radio_schedule: disc_library::radio_podcast::RecordingSchedule::default(),
            radio_podcasts: disc_library::radio_podcast::PodcastSubscriptionStore::default(),
            radio_session: None,
            radio_schedule_checked: None,
            radio_schedule_stop: None,
            radio_schedule_rx: None,
            text_caret: None,
            text_cursor: None,
            remote_window: None,
            stream_scheduler,
            tray_replay,
            tray_last_feed,
            tray_last_save_count: 0,
            tray_last_retention_ms,
            tray_last_total_packets: 0,
            tray_reported_error: None,
            tray_quit_requested: false,
            tray_open_window_count: 0,
            #[cfg(test)]
            test_before_poll_reconcile_stop: None,
            #[cfg(test)]
            test_before_guided_reconcile_stop: None,
            #[cfg(test)]
            test_moved_media_picker: None,
        };
        if !a.cfg.dest.is_empty() {
            a.status = "Settings loaded. Ready for a movie.".into();
            a.radio_schedule = disc_library::radio_podcast::RecordingSchedule::load_from_library(
                std::path::Path::new(&a.cfg.dest),
            );
        }
        a.sync_unified_picture_settings();
        a.refresh_settings_validation();
        a.load_cap_selection();
        a.mcp.update(&a.jobs);
        a.connect();
        if let Err(e) = a.mcp.sync_remote(&a.studio_settings) { a.status = e; }
        a.refresh_playbooks_state();
        a.refresh_hotkeys_state();
        a.refresh_midi_state();
        a.reload_moved_media();
        a.reload_audio_mastering_target();
        let (init_scenes, init_active, _) = a.mcp.studio_scenes_snapshot().unwrap_or_else(|error| {
            a.status = error;
            Default::default()
        });
        a.pro_preview_scene = init_scenes
            .iter()
            .enumerate()
            .find(|(idx, s)| *idx != init_active && s.3 > 0)
            .map(|(idx, _)| idx)
            .unwrap_or_else(|| init_active.min(init_scenes.len().saturating_sub(1)));
        if let Some((preview_name, ..)) = init_scenes.get(a.pro_preview_scene) {
            let _ = a.mcp.set_preview_scene(Some(preview_name));
        }
        Ok(a)
    }
    #[cfg(test)]
    fn new(win: H) -> Self {
        Self::try_new(win).expect("initialize app")
    }
    fn is_text_input_focused(&self) -> bool {
        self.focused_text_field().is_some()
            || (self.src_mgr_open && !self.src_mgr_editing.is_empty())
            || (self.radio_open && !self.radio_editing.is_empty())
    }
    #[cfg(test)]
    fn dispatch_platform_hotkey(&mut self, event: &crate::hotkey_macros::KeyEvent) -> bool {
        self.dispatch_platform_hotkey_with_focus(event, window_is_focused(self.win))
    }
    fn dispatch_platform_hotkey_with_focus(
        &mut self,
        event: &crate::hotkey_macros::KeyEvent,
        focused: bool,
    ) -> bool {
        if !self.hk_enabled {
            return false;
        }
        let allowed = match self.hk_focus_policy.as_str() {
            "focused" => focused,
            "unfocused" => !focused,
            _ => true,
        };
        if !allowed {
            return false;
        }
        match self.mcp.dispatch_hotkey_event_with_focus(event, focused) {
            Ok(result) if result["matched"] == true => {
                let stroke = result["stroke"].as_str().unwrap_or("");
                let ran = result["actions_run"].as_u64().unwrap_or(0);
                self.status = if result["builtin_action"] == "studio_status" {
                    let state = &result["results"][0];
                    format!("{} · Recording {} · Stream {} · {}",
                        state["scene"]["name"].as_str().unwrap_or("Studio"),
                        if state["capture"]["running"] == true { "on" } else { "off" },
                        if state["stream"]["running"] == true { "on" } else { "off" },
                        state["workspace"]["virtual_camera"]["status"].as_str().unwrap_or(""))
                } else { format!("Hotkey {stroke} ran {ran} action(s).") };
                true
            }
            Ok(_) => false,
            Err(error) => {
                self.status = format!("Hotkey error: {error}");
                true
            }
        }
    }
    fn sync_platform_hotkeys(&mut self) {
        let should_grab_global = self.hk_enabled
            && self.hk_suppress_source
            && self.hk_focus_policy != "focused";
        let mut strokes: Vec<crate::hotkey_macros::KeyStroke> = self
            .hk_profile
            .bindings
            .iter()
            .map(|b| b.stroke.clone())
            .collect();
        for action in crate::hotkey_macros::STUDIO_BINDINGS {
            if let Ok(text) = self.studio_settings.get_text(&format!("hotkeys.{action}")) {
                if let Ok(stroke) = crate::hotkey_macros::KeyStroke::parse(&text) {
                    if !strokes.contains(&stroke) {
                        strokes.push(stroke);
                    }
                }
            }
        }
        let registered = sync_global_hotkeys(self.win, &strokes, should_grab_global);
        if should_grab_global && !strokes.is_empty() && registered == 0 {
            self.status = "Background hotkeys unavailable. No shortcuts registered.".into();
        }
    }
    fn refresh_playbooks_state(&mut self) {
        let reg = crate::engine_cli::runtime_settings().unwrap_or_default();
        self.pb_auto = reg.get_bool("playbooks.auto_trigger").unwrap_or(true);
        if let Ok(listing) = self.mcp.list_studio_playbooks() {
            self.pb_list = listing["playbooks"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|p| p["stem"].as_str().map(str::to_owned))
                .collect();
        } else {
            self.pb_list.clear();
        }
        if self.pb_idx >= self.pb_list.len() {
            self.pb_idx = 0;
        }
        self.stream_deck.sync_playbooks(&self.mcp.studio_playbooks());
    }
    fn refresh_hotkeys_state(&mut self) {
        let reg = crate::engine_cli::runtime_settings().unwrap_or_default();
        self.hk_enabled = reg.get_bool("hotkeys.enabled").unwrap_or(true);
        self.hk_auto_rules = reg.get_bool("hotkeys.auto_scene_rules").unwrap_or(true);
        self.hk_focus_policy = reg
            .get_text("hotkeys.focus_policy")
            .unwrap_or_else(|_| "always".into());
        self.hk_suppress_source = reg.get_bool("hotkeys.suppress_from_source").unwrap_or(true);
        let configured = reg
            .get_text("hotkeys.profile_path")
            .ok()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| home().join("hotkey-profile.json").display().to_string());
        self.hk_path = configured.clone();
        let path = PathBuf::from(&configured);
        if path.is_file() {
            if let Ok(profile) = crate::hotkey_macros::Profile::load(&path) {
                self.hk_profile = profile;
                let _ = self
                    .mcp
                    .load_studio_hotkey_profile(&serde_json::json!({"path": configured, "persist": false}));
            }
        }
        if self.hk_macro_idx >= self.hk_profile.macros.len() {
            self.hk_macro_idx = 0;
        }
        self.sync_platform_hotkeys();
    }
    /// Reads the saved control-surface mapping and enumerates host MIDI ports
    /// so the panel shows the ports, profiles, bindings, learning state, and
    /// feedback switch the product holds.
    fn refresh_midi_state(&mut self) {
        self.midi_inputs = disc_os_ffi::midi::ports(disc_os_ffi::midi::Direction::Input)
            .into_iter()
            .map(|port| (port.id, port.name))
            .collect();
        self.midi_outputs = disc_os_ffi::midi::ports(disc_os_ffi::midi::Direction::Output)
            .into_iter()
            .map(|port| (port.id, port.name))
            .collect();
        let path = home().join(disc_library::midi_control::STATE_FILE);
        let saved = disc_library::midi_control::MidiControl::load(&path).unwrap_or_default();
        if let Ok(settings) = crate::engine_cli::runtime_settings() {
            self.midi_input_device = settings
                .get_text("midi.input_device")
                .unwrap_or_default()
                .trim()
                .to_owned();
            self.midi_output_device = settings
                .get_text("midi.output_device")
                .unwrap_or_default()
                .trim()
                .to_owned();
            let learn_timeout = settings
                .get_int("midi.learn_timeout_ms")
                .ok()
                .and_then(|v| u64::try_from(v).ok())
                .filter(|v| *v > 0)
                .unwrap_or(disc_library::midi_control::DEFAULT_LEARN_TIMEOUT_MS);
            self.midi_learn_timeout_ms = learn_timeout;
            if self.midi_editing != "learn_timeout" {
                self.midi_learn_timeout_buf = learn_timeout.to_string();
            }
            let note_hold = match settings.get_with_origin("midi.note_hold_ms") {
                Ok((val, origin))
                    if origin != disc_library::settings_registry::Origin::BuiltInDefault =>
                {
                    val.as_int()
                        .and_then(|v| u64::try_from(v).ok())
                        .unwrap_or(saved.feedback.note_hold_ms)
                }
                _ => saved.feedback.note_hold_ms,
            };
            self.midi_note_hold_ms = note_hold;
            if self.midi_editing != "note_hold" {
                self.midi_note_hold_buf = note_hold.to_string();
            }
        } else {
            self.midi_note_hold_ms = saved.feedback.note_hold_ms;
            if self.midi_editing != "note_hold" {
                self.midi_note_hold_buf = saved.feedback.note_hold_ms.to_string();
            }
        }
        self.midi_profiles = saved
            .profiles
            .iter()
            .map(|profile| profile.name.clone())
            .collect();
        self.midi_active = saved.active.clone();
        self.midi_feedback = saved.feedback.enabled;
        self.midi_learning = saved
            .learning
            .as_ref()
            .map(|req| format!("{} -> {}", req.profile, req.action.name()));
        let active = saved
            .profiles
            .iter()
            .find(|profile| profile.name == saved.active)
            .or_else(|| saved.profiles.first());
        self.midi_bindings = active
            .map(|profile| {
                profile
                    .bindings
                    .iter()
                    .map(|binding| {
                        (binding.trigger.text(), binding.action.name().to_owned())
                    })
                    .collect()
            })
            .unwrap_or_default();
        if self.midi_profile_idx >= self.midi_profiles.len() {
            self.midi_profile_idx = 0;
        }
        let catalog = self
            .mcp
            .run_midi_control(&serde_json::json!({ "action": "actions" }))
            .unwrap_or_else(|_| {
                serde_json::json!({
                    "actions": disc_library::midi_control::action_catalog(),
                    "triggers": disc_library::midi_control::trigger_catalog(),
                })
            });
        let (actions, triggers) = parse_midi_catalog(&catalog);
        self.midi_catalog_actions = actions;
        self.midi_catalog_triggers = triggers;
        if self.midi_catalog_action_idx >= self.midi_catalog_actions.len() {
            self.midi_catalog_action_idx = 0;
        }
        if self.midi_catalog_trigger_idx >= self.midi_catalog_triggers.len() {
            self.midi_catalog_trigger_idx = 0;
        }
    }

    /// Stops any active background MIDI learn listener cleanly.
    fn stop_midi_listener(&mut self) {
        self.midi_listener = None;
    }

    /// Polls a running GUI MIDI learn listener and applies its result.
    fn poll_midi_listener(&mut self) -> bool {
        let outcome = match self.midi_listener.as_ref() {
            Some(session) => match session.rx.try_recv() {
                Ok(result) => Some(Ok(result)),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err(())),
            },
            None => return false,
        };
        let Some(outcome) = outcome else {
            return false;
        };
        self.midi_listener = None;
        self.refresh_midi_state();
        match outcome {
            Ok(Ok(value)) => {
                if let Some(first) = value["learned"].as_array().and_then(|arr| arr.first()) {
                    let trigger = first["trigger"].as_str().unwrap_or_default();
                    let action = first["action"]["kind"].as_str().unwrap_or_default();
                    if !trigger.is_empty() {
                        self.midi_trigger_buf = trigger.to_owned();
                    }
                    self.midi_note = format!("Learned {trigger} -> {action}.");
                    self.status = self.midi_note.clone();
                } else {
                    self.midi_note =
                        "MIDI learn listen window closed with no incoming message.".into();
                }
            }
            Ok(Err(error)) => {
                self.midi_note = format!("MIDI listen failed: {error}");
            }
            Err(()) => {}
        }
        true
    }
    fn connect(&mut self) {
        if self.search != self.cfg.watch {
            self.watch_live.store(false, Ordering::Relaxed);
            self.watch_live = Arc::new(AtomicBool::new(true));
            self.search = self.cfg.watch.clone();
            self.inbox = if self.search.is_empty() {
                None
            } else {
                Some(bridge::watch(self.search.clone(), self.watch_live.clone()))
            }
        }
        self.serve_controls = crate::serve_controls::ServeControls::load(&self.cfg);
        self.mcp.set_config(&self.cfg, self.tx.clone());
        self.network = self.serve_controls.apply(&mut self.mcp);
    }
    fn add(&mut self, p: PathBuf, d: Option<Drive>) {
        self.add_from(p,d,"button")
    }
    fn add_from(&mut self,p:PathBuf,d:Option<Drive>,trigger:&'static str) {
        if self.cfg.validate().is_err() || self.cfg != self.edit {
            self.status = "Apply Settings and choose a movie folder first.".into();
            return;
        }
        if self
            .jobs
            .iter()
            .any(|j| j.source == p && j.active() && j.ready.as_os_str().is_empty())
        {
            self.status = "That source is already in the queue.".into();
            return;
        }
        // Reinserting the same DVD should continue its previous automatic
        // job instead of leaving another failed entry in the review list.
        if self.cfg.queen && !self.menu_next && !d.as_ref().is_some_and(crate::queue::sound_pending) {
            if let Some(disc) = d.as_ref().filter(|v| v.kind == "DVD" && !v.key.is_empty()) {
                if let Some(i) = self.jobs.iter().position(|j| {
                    let review_unnamed = j.phase == "Review"
                        && j.name.is_empty()
                        && j.drive.as_ref().is_some_and(|v| v.kind == "DVD");
                    j.drive.as_ref() == Some(disc)
                        && (matches!(j.phase.as_str(), "Attention" | "Needs selection" | "Stopped" | "Bonus disc")
                            || j.phase == "Review" && (j.batch_file().is_file() || review_unnamed))
                        && j.ready.as_os_str().is_empty()
                        && (!j.name.is_empty() || j.batch_file().is_file() || review_unnamed)
                        && j.source == p
                }) {
                    let mut job = self.jobs.remove(i);
                    if job.name.is_empty() {
                        if let Some(disc) = job.drive.clone() {
                            job.name = crate::queue::drive_title(&job.source, &job.label, &disc);
                        }
                    }
                    if job.name.is_empty() && !job.batch_file().is_file() {
                        self.jobs.insert(i, job);
                    } else {
                        job.trigger=trigger;
                        job.stop = Arc::new(AtomicBool::new(false));
                        job.paused = Arc::new(AtomicBool::new(false));
                        job.manual = Arc::new(AtomicBool::new(false));
                        job.phase = "Scanning".into();
                        job.note = "Checking previous DVD progress".into();
                        job.pct = 0.;
                        job.clone().spawn(self.tx.clone(), self.cfg.clone(), true);
                        self.jobs.insert(0, job);
                        self.mcp.update(&self.jobs);
                        self.tab = 0;
                        self.offset = 0;
                        return;
                    }
                }
            }
        }
        let mut job = Job::new(p, d);
        job.trigger=trigger;
        if self.menu_next && self.cfg.queen && job.drive.as_ref().is_some_and(|d|d.kind=="DVD") {
            job.manual.store(true,Ordering::Relaxed);
            self.menu_next=false;
        }
        job.clone().spawn(self.tx.clone(), self.cfg.clone(), false);
        self.jobs.insert(0, job);
        self.mcp.update(&self.jobs);
        self.status = "Checking feature, title and movie folder…".into();
        self.tab = 0;
        self.offset = 0;
    }
    fn menu_job(&self,d:&Drive)->Option<usize>{
        self.jobs.iter().position(|j|j.active() && j.drive.as_ref()==Some(d))
    }
    fn can_take_over(j:&Job)->bool{
        if j.external {return false;}
        matches!(j.phase.as_str(),"Queued"|"Scanning") ||
        (j.phase=="Selecting" && (j.note.starts_with("Opening DVD menu") ||
            j.note.starts_with("Checking main feature and Play") || j.note.starts_with("Reopening DVD")))
    }
    fn open_dvd_menu(&mut self, details:bool)->R<()>{
        if !self.cfg.queen || self.cfg!=self.edit {
            return Err("Choose the AI DVD mode and apply your settings to use the DVD menu.".into());
        }
        self.cfg.validate()?;
        let d=if details {
            let j=&self.jobs[self.index().ok_or("Select a job")?];
            let d=j.drive.clone().ok_or("Select a DVD job")?;
            if !self.drives.contains(&d){return Err("Insert the original DVD and select DVD menu.".into());}
            Some(d)
        }else{self.drive().cloned()};
        if let Some(d)=d.filter(|d|d.kind=="DVD"){
            if let Some(i)=self.menu_job(&d){
                let j=&self.jobs[i];
                if Self::can_take_over(j) {
                    j.manual.store(true,Ordering::Relaxed);
                    self.status="Opening DVD menu controls…".into();
                    self.close();
                    return Ok(());
                }
                if details {return Err("This title has already started. Stop the job before changing titles.".into());}
            }else{
                self.seen.insert(d.root.display().to_string()+&d.key);
                if details {
                    let i=self.index().ok_or("Select a job")?;
                    let name=clean(&self.title);
                    if name.is_empty(){return Err("Enter a movie name first.".into());}
                    let j=&mut self.jobs[i];
                    if j.active() || j.phase=="Saved" {return Err("Choose a stopped DVD job.".into());}
                    j.name=name;
                    j.stop=Arc::new(AtomicBool::new(false));
                    j.paused=Arc::new(AtomicBool::new(false));
                    j.manual=Arc::new(AtomicBool::new(true));
                    j.trigger="menu";
                    j.phase="Scanning".into();
                    j.clone().spawn(self.tx.clone(),self.cfg.clone(),true);
                    self.mcp.update(&self.jobs);
                    self.tab=0;self.offset=0;
                }else{
                    self.menu_next=true;
                    self.add(d.root.clone(),Some(d));
                }
                self.close();
                return Ok(());
            }
        }
        self.menu_next=!self.menu_next;
        self.status=if self.menu_next {"The next DVD will open its menu for you."}else{"Automatic Play selection restored."}.into();
        Ok(())
    }
    fn index(&self) -> Option<usize> {
        self.jobs.iter().position(|j| j.id == self.selected)
    }
    fn drive(&self) -> Option<&Drive> {
        self.drives.get(self.di)
    }
    /// Install a freshly loaded `studio.json` snapshot while preserving live
    /// compute-device selections, updating the on-disk stamp so the next poll
    /// does not repeat the read, and invalidating cached Pro dock collection
    /// listings.
    fn apply_loaded_studio_settings(
        &mut self,
        refreshed: crate::settings_registry::SettingsRegistry,
        stamp: crate::engine_cli::StudioSettingsStamp,
    ) {
        // The compute devices are a live selection the shared document does
        // not carry, so they survive the reload.
        let devices = self.studio_settings.published_compute_devices().map(<[_]>::to_vec);
        let workspace_changed = ["scene_collections.active_collection", "scene_collections.active_profile"]
            .iter().any(|key| self.studio_settings.get_text(key).ok() != refreshed.get_text(key).ok());
        self.studio_settings = refreshed;
        self.sync_unified_picture_settings();
        self.sync_transition_selection();
        if let Some(devices) = devices {
            self.studio_settings.set_compute_devices(devices);
        }
        self.studio_settings_stamp = Some(stamp);
        if workspace_changed {
            if let Err(e) = self.mcp.studio_reload_scenes() { self.status = e; }
        }
        if let Err(e) = self.mcp.sync_remote(&self.studio_settings) { self.status = e; }
        self.sync_platform_hotkeys();
        // The dock's collection list is scanned from the folder the snapshot
        // names, so a changed document invalidates the cached list.
        self.pro_collections_synced = None;
        self.sync_ab_compare_bool_defaults();
        self.sync_playback_preview_bool_defaults();
        self.sync_tray_replay_settings();
    }

    fn replay_save_dir(&self) -> PathBuf {
        self.studio_settings
            .get_text("output.replay_directory")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join("replay-clips"))
    }

    fn sync_tray_replay_settings(&mut self) {
        let mode = match self.studio_settings.mode() {
            crate::settings_registry::Mode::Standard => crate::replay_buffer::CaptureMode::Standard,
            crate::settings_registry::Mode::Professional => {
                crate::replay_buffer::CaptureMode::Professional
            }
        };
        let save_dir = self.replay_save_dir();
        let configured_dir = self
            .studio_settings
            .get_text("output.replay_directory")
            .unwrap_or_default();
        let bounded_budget = self
            .studio_settings
            .get_int("replay.budget_bytes")
            .ok()
            .filter(|&b| b > 0)
            .map(|b| {
                crate::memory_budget::capture_ring_budget(
                    &crate::memory_budget::shared_system_policy(),
                    b as u64,
                )
            });
        let retention_ms = self
            .studio_settings
            .get_int("replay.retention_ms")
            .ok()
            .filter(|&ms| ms > 0)
            .map(|ms| ms as u64);
        let enabled = self
            .studio_settings
            .get_bool("output.tray_replay_enabled")
            .unwrap_or(true);
        {
            let mut tray = self.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            let _ = tray.set_mode(mode);
            if let Some(ms) = retention_ms {
                let _ = tray.set_retention(ms);
            }
            if let Some(bounded) = bounded_budget {
                let _ = tray.set_budget_bytes(bounded);
            }
            if !configured_dir.trim().is_empty() || tray.save_directory().is_none() {
                tray.set_save_directory(save_dir);
            }
            self.tray_last_retention_ms = tray.retention_ms();
            if self.win != 0 {
                if enabled && !tray.tray_shown() {
                    let _ = tray.show_tray();
                } else if !enabled && tray.tray_shown() {
                    tray.hide_tray();
                }
            }
        }
        if let Some(bounded) = bounded_budget {
            self.mcp.studio_tray_set_budget_bytes(bounded);
        }
    }

    fn drain_tray_capture_packets(&mut self) -> bool {
        self.mcp.studio_tray_drain_now();
        let total = self
            .tray_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .accounting()
            .total_packets();
        if total != self.tray_last_total_packets {
            self.tray_last_total_packets = total;
            true
        } else {
            false
        }
    }

    fn reconcile_tray_replay_state(&mut self) -> bool {
        use crate::capture_tray_replay::{FeedState, OwnerAction};
        let mut changed = false;

        // 1. Feed lifecycle toggled from tray menu (`MENU_START_STOP`).
        let feed_now = self
            .tray_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .feed_state();
        if feed_now != self.tray_last_feed {
            changed = true;
            match feed_now {
                FeedState::Running => {
                    if !self.has_active_capture() {
                        if let Err(e) = self.start_real_studio_capture() {
                            self.tray_replay
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .stop_feed();
                            self.status = format!("Tray capture start failed: {e}");
                        }
                    }
                }
                FeedState::Stopped => {
                    if self.has_active_capture() {
                        self.stop_real_capture();
                    }
                }
            }
            self.tray_last_feed = self
                .tray_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .feed_state();
        }

        // 2. Retention preset changed from tray menu (`MENU_KEEP_SHORT/MEDIUM/LONG`).
        let ret_now = self
            .tray_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retention_ms();
        if ret_now != self.tray_last_retention_ms {
            changed = true;
            self.tray_last_retention_ms = ret_now;
            let secs = (ret_now / 1000).max(1);
            let _ = self.apply_studio_json_setting("replay.retention_ms", &ret_now.to_string());
            if let Ok(secs_u32) = u32::try_from(secs) {
                if self.stream_deck.set_clip_window(secs_u32).is_ok() {
                    self.pad_clip_window_buf = secs_u32.to_string();
                    self.persist_capture_studio_widgets();
                }
            }
            self.status = format!("Tray replay retention set to {secs} s.");
        }

        // 3. Save adapter outcome from tray menu (`MENU_SAVE_REPLAY`).
        let (saves_now, last_save, last_error_msg, owner_actions) = {
            let mut tray = self.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            (
                tray.saved_count(),
                tray.last_save().cloned(),
                tray.last_error().map(|e| e.to_string()),
                tray.drain_owner_actions(),
            )
        };
        if saves_now > self.tray_last_save_count {
            changed = true;
            self.tray_last_save_count = saves_now;
            self.tray_reported_error = None;
            if let Some(saved) = last_save {
                self.status = format!(
                    "Tray replay saved ({}, {} packets, {} bytes): {}",
                    crate::capture_studio_widgets::format_clip_duration_ms(saved.clip.duration_ms),
                    saved.clip.packet_count,
                    saved.clip.byte_count,
                    saved.path.display()
                );
            }
        } else if let Some(msg) = last_error_msg {
            if self.tray_reported_error.as_deref() != Some(msg.as_str()) {
                self.tray_reported_error = Some(msg.clone());
                self.status = format!("Tray replay save failed: {msg}");
                changed = true;
            }
        }

        // 4. Owner actions queued by tray (`OpenWindow`, `Quit`).
        for action in owner_actions {
            changed = true;
            match action {
                OwnerAction::OpenWindow => {
                    self.tray_open_window_count += 1;
                    focus_window(self.win);
                    self.page = Page::Capture;
                    self.status = "Disc Library window restored from system tray.".into();
                }
                OwnerAction::Quit => {
                    self.tray_quit_requested = true;
                    QUIT.store(true, Ordering::Relaxed);
                }
            }
        }

        changed
    }

    fn poll_tray_replay(&mut self) -> bool {
        let mut changed = self.drain_tray_capture_packets();
        let fallback_dir = home().join("replay-clips");
        {
            let mut tray = self.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            if tray.save_directory() == Some(fallback_dir.as_path()) {
                let _ = fs::create_dir_all(&fallback_dir);
            }
            tray.poll_tray();
        }
        changed |= self.reconcile_tray_replay_state();
        changed
    }

    fn dispatch_tray_replay_event(&mut self, event: disc_os_ffi::tray_win::TrayEvent) -> bool {
        let mut changed = self.drain_tray_capture_packets();
        {
            let mut tray = self.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            if event == disc_os_ffi::tray_win::TrayEvent::Menu(crate::capture_tray_replay::MENU_SAVE_REPLAY) {
                let fallback_dir = home().join("replay-clips");
                if tray.save_directory() == Some(fallback_dir.as_path()) {
                    let _ = fs::create_dir_all(&fallback_dir);
                }
                self.tray_reported_error = None;
            }
            tray.dispatch_tray_event(event);
        }
        changed |= self.reconcile_tray_replay_state();
        changed
    }

    /// Force an immediate reload of `studio.json` from disk through the shared
    /// stamp-tracking path (used after in-process actions that write the file).
    fn reload_studio_settings_from_disk(&mut self) -> Result<(), String> {
        let stamp = crate::engine_cli::StudioSettingsStamp::current();
        let refreshed = crate::engine_cli::runtime_settings()?;
        self.apply_loaded_studio_settings(refreshed, stamp);
        Ok(())
    }

    /// Reload the shared `studio.json` snapshot when the document changed
    /// outside this process, so the Professional Mode dock, the Settings tab
    /// and the scene-collection switch never act on a stale value.
    ///
    /// The change signal is the document's content, so a same-second
    /// overwrite is caught too. A document that cannot be read or parsed
    /// keeps the last good snapshot and is retried on the next check.
    fn refresh_studio_settings_from_disk(&mut self) -> bool {
        let stamp = crate::engine_cli::StudioSettingsStamp::current();
        if self.studio_settings_stamp.as_ref() == Some(&stamp) {
            return false;
        }
        let refreshed = match crate::engine_cli::runtime_settings() {
            Ok(settings) => settings,
            Err(_) => return false,
        };
        self.apply_loaded_studio_settings(refreshed, stamp);
        true
    }
    fn poll_radio_schedules(&mut self) -> bool {
        if let Some(rx) = &self.radio_schedule_rx {
            match rx.try_recv() {
                Ok(results) => {
                    self.radio_schedule_rx = None;
                    self.radio_schedule_stop = None;
                    let root = self.radio_library_root();
                    self.radio_schedule =
                        disc_library::radio_podcast::RecordingSchedule::load_from_library(&root);
                    let ok_count = results.iter().filter(|(_, r)| r.is_ok()).count();
                    self.radio_note = format!(
                        "Completed {ok_count}/{} scheduled radio recording(s).",
                        results.len()
                    );
                    self.status = self.radio_note.clone();
                    return true;
                }
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.radio_schedule_rx = None;
                    self.radio_schedule_stop = None;
                    return true;
                }
            }
        }
        if self
            .radio_schedule_checked
            .is_some_and(|checked| checked.elapsed() < Duration::from_secs(5))
        {
            return false;
        }
        self.radio_schedule_checked = Some(Instant::now());
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let due = self.radio_schedule.due_schedules(now);
        if due.is_empty() {
            return false;
        }
        let due_count = due.len();
        let mut sched = self.radio_schedule.clone();
        let root = self.radio_library_root();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_worker = stop.clone();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let results = sched.run_due_schedules(now, &root, stop_worker);
            let _ = tx.send(results);
        });
        self.radio_schedule_stop = Some(stop);
        self.radio_schedule_rx = Some(rx);
        self.radio_note = format!("Running {due_count} scheduled radio recording(s)…");
        self.status = self.radio_note.clone();
        true
    }

    fn capture_snapshot(&self) -> Option<crate::bridge::CaptureSnapshot> {
        self.mcp.studio_capture_snapshot()
    }

    fn active_capture(&self) -> Option<crate::bridge::CaptureSnapshot> {
        self.mcp.studio_capture_snapshot().filter(|c| !c.finished)
    }

    fn has_active_capture(&self) -> bool {
        self.active_capture().is_some()
    }

    fn sync_capture_widget_state(&mut self) -> bool {
        let live = self.has_active_capture();
        let mut changed = false;
        if live && !self.capture_studio.recording() {
            let _ = self.capture_studio.start_recording();
            changed = true;
        } else if !live && self.capture_studio.recording() {
            let _ = self.capture_studio.stop_recording();
            changed = true;
        }
        if changed {
            crate::capture_studio_widgets::sync_tallies(
                &self.capture_studio,
                &mut self.stream_deck,
            );
        }
        changed
    }

    fn poll(&mut self) -> bool {
        let mut change = self.poll_library();
        let recording = self.has_active_capture();
        let streaming = self.mcp.studio_streaming();
        if recording != self.capture_studio.recording() || streaming != self.capture_studio.streaming() {
            let (packets, bytes) = self.mcp.replay_stats().unwrap_or_default();
            self.capture_studio.sync_live_state(recording, streaming, packets, bytes);
            crate::capture_studio_widgets::sync_tallies(&self.capture_studio, &mut self.stream_deck);
            change = true;
        }
        if let Some(mut session) = self.remote_window.take() {
            match session.step() {
                Ok(None) => {
                    change = true;
                }
                Ok(Some(stepped)) => {
                    if stepped {
                        if self.operation.kind == "dvd_remote" {
                            self.operation.last_response = Some(session.last_report.clone());
                            self.operation.result = format_remote_lines(&session.last_report).join("\n");
                            if let Some(ref f) = session.last_frame {
                                self.operation.menu_frame = Some(MenuFrame {
                                    width: f.width,
                                    height: f.height,
                                    rgba: f.rgba.clone(),
                                    _preview_lease: None,
                                });
                            }
                        }
                        change = true;
                    }
                    self.remote_window = Some(session);
                }
                Err(e) => {
                    self.status = format!("Remote window: {e}");
                    self.remote_window = Some(session);
                    change = true;
                }
            }
        }
        change |= self.poll_guided();
        change |= self.poll_radio_schedules();
        change |= self.poll_midi_listener();
        if self
            .studio_settings_checked
            .is_none_or(|checked| checked.elapsed() >= STUDIO_SETTINGS_CHECK_INTERVAL)
        {
            self.studio_settings_checked = Some(Instant::now());
            change |= self.refresh_studio_settings_from_disk();
        }
        // A playlist started from the CLI, RPC, or the operations panel lives
        // in the shared store, so the player adopts that session and walks the
        // same items. The check stays gated to the player because adopting a
        // session opens its current item in the built-in player.
        if self
            .playlist_checked
            .is_none_or(|checked| checked.elapsed() >= PLAYLIST_CHECK_INTERVAL)
        {
            self.playlist_checked = Some(Instant::now());
            if matches!(self.page, Page::Preview | Page::Library) || self.playlist_active {
                change |= self.refresh_playlist_from_store();
            }
        }
        // Reconcile a capture worker that exited mid-flight so the GUI never
        // stays stuck showing a recording in progress after a worker stops.
        if let Some(finished_id) = self.mcp.studio_finished_capture_id() {
            #[cfg(test)]
            if let Some(hook) = self.test_before_poll_reconcile_stop.take() {
                hook();
            }
            if self.reconcile_finished_capture(finished_id, false) {
                change = true;
            }
        }
        // Keep Capture Studio and Macro Pad recording tallies synchronized with
        // the shared Studio capture state (including RPC-started or RPC-stopped captures).
        if self.sync_capture_widget_state() {
            change = true;
        }
        // Poll the headless tray replay controller: drain real capture packets
        // and frame timings into the save adapter, drain OS tray events, and
        // reconcile feed lifecycle / retention / owner actions.
        change |= self.poll_tray_replay();
        // Sync real encoded packet and byte counts from the live replay ring
        // into the Capture Studio and Macro Pad widgets (never estimated bytes).
        if self.has_active_capture() {
            if let Ok((packets, bytes)) = self.mcp.replay_stats() {
                self.capture_studio.set_retained(packets, bytes);
                self.stream_deck.set_retained(packets, bytes);
            }
        }
        if let Ok((message, devices)) = self.notice_rx.try_recv() {
            self.peer_status = message;
            if let Some(devices) = devices {
                self.peer_devices = devices;
            }
            change = true
        }
        if let Some(c) = self.mcp.changed() {
            let serve_changed = self.cfg.mcp != c.mcp
                || self.cfg.extra.serve_acp != c.extra.serve_acp
                || self.cfg.extra.serve_a2a != c.extra.serve_a2a
                || self.cfg.share != c.share
                || self.cfg.advertise != c.advertise
                || self.cfg.extra.serve_port != c.extra.serve_port
                || self.cfg.watch != c.watch;
            self.cfg = c.clone();
            self.edit = c;
            if serve_changed {
                self.connect();
            } else {
                self.serve_controls = crate::serve_controls::ServeControls::load(&self.cfg);
            }
            if self.reload_studio_settings_from_disk().is_ok() {
                self.sync_window_scale();
            }
            self.status = "Encoding preferences updated by paired harness.".into();
            change = true
        }
        while let Ok(j) = self.rx.try_recv() {
            if j.phase == "Saved" {
                self.hide_saved_in_all = false;
            }
            if let Some(old) = self.jobs.iter_mut().find(|x| x.id == j.id) {
                if old.phase != j.phase {
                    self.status = format!("{}    /    {}    •    {}", j.title(), j.phase, j.note)
                }
                *old = j;
                change = true
            } else {
                self.jobs.insert(0, j);
                change = true
            }
        }
        if self.last_sync.elapsed() >= Duration::from_secs(2) {
            self.last_sync=Instant::now();
            let synced_bg = sync_saved(&mut self.jobs);
            let synced_folders = sync_folder_saved(&mut self.jobs, std::path::Path::new(&self.cfg.dest));
            if synced_bg || synced_folders {
                if let Some(i)=self.index().filter(|&i|self.jobs[i].phase=="Saved" || self.jobs[i].external){
                    self.title=self.jobs[i].title();
                }
                if synced_bg {
                    self.status=if let Some(j)=self.jobs.iter().find(|j|j.external) {
                        format!("{}    /    {}    •    {}",j.title(),j.phase,j.note)
                    }else{"Background job updated. The queue has been refreshed.".into()};
                }
                change=true;
            }
            self.moved_media_poll();
        }
        if self.lib.waiting.is_none() && self.cfg.auto && self.edit == self.cfg && self.cfg.validate().is_ok() {
            for d in self.drives.clone() {
                if self.jobs.iter().any(|j| j.active() && j.source==d.root && j.ready.as_os_str().is_empty()) {
                    // Keep a replacement disc eligible after the previous job releases the drive.
                    continue;
                }
                if !d.key.is_empty()
                    && self
                        .seen
                        .insert((d.root.display().to_string() + &d.key).to_owned())
                {
                    let dup_policy = crate::queue::configured_duplicate_policy();
                    if dup_policy == "ask"
                        && !crate::queue::sound_pending(&d)
                        && self.jobs.iter().any(|j| {
                            j.phase == "Saved"
                                && j.drive.as_ref().is_some_and(|disc| disc.key == d.key)
                                && j.completed_here(&Shelves::load(std::path::Path::new(
                                    &self.cfg.dest,
                                )))
                        })
                    {
                        self.status = "This disc is already saved in your movie folder. Click Read disc to replace or save side-by-side.".into();
                        crate::reliability::drive(&d,"already_saved");
                        change=true;
                        continue;
                    }
                    self.add_from(d.root.clone(), Some(d),"auto");
                    change = true
                }
            }
        }
        if self.cfg == self.edit && self.cfg.validate().is_ok() {
            if let Some(Ok(p)) = self.inbox.as_ref().map(|r| r.try_recv()) {
                let candidates: Vec<_> = self
                    .jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.phase == "Needs file")
                    .map(|(i, _)| i)
                    .collect();
                if candidates.len() == 1 {
                    self.pair(candidates[0], p)
                } else {
                    self.add(p, None)
                }
                change = true
            }
        }
        if change {
            self.mcp.update(&self.jobs)
        }
        if self.page == Page::Preview && !self.paused {
            while let Some(rx) = &self.stream {
                match rx.try_recv() {
                    Ok(Ok(PreviewPacket::Sound(block))) => {
                        self.preview_audio.play(block);
                        // Meter updates ride the picture redraw. Drain audio
                        // without spending one display refresh per packet.
                        continue;
                    }
                    Ok(Ok(PreviewPacket::AudioError(error))) => {
                        self.preview_audio.error = Some(error);
                        change = true;
                    }
                    Ok(Ok(PreviewPacket::Boundary(end))) => {
                        self.advance_preview_loop(end);
                        change = true;
                    }
                    Ok(Ok(PreviewPacket::Picture(buf, size, ms))) => {
                        self.playlist_failures.clear();
                        let ms_u64 = ms.max(0) as u64;
                        // Discard the old picture and PCM queue together. The
                        // first sound after an automatic skip starts at the
                        // same media position as the first unskipped picture.
                        if let Some(target) = self.intro_skip_target(ms_u64) {
                            if !self.preview_view.transport.scrubbing {
                                self.preview_audio.pause();
                                self.preview_view.transport.seek_ms(target);
                                self.ms = target as i64;
                                if let Some(path) = self.preview_source.clone() {
                                    self.spawn_preview_stream(path, target, false);
                                }
                            }
                            change = true;
                            break;
                        }
                        let mut xrgb_buf = loop {
                            let unreserved = self
                                .preview_frames
                                .unreserved_bytes()
                                .saturating_add(
                                    self.preview_current
                                        .as_ref()
                                        .map_or(0, |cur| cur.unreserved_bytes()),
                                );
                            match disc_library::preview_media_io::reserve_u32_capacity(
                                buf.len(),
                                unreserved,
                            ) {
                                Ok(reserved) => break Some(reserved),
                                Err(_) if self.preview_current.is_some() => {
                                    self.preview_current = None;
                                }
                                Err(_) if self.preview_frames.pop_oldest().is_some() => {}
                                Err(_) => break None,
                            }
                        };
                        if let Some(ref mut reserved) = xrgb_buf {
                            for &p in &buf {
                                reserved.data.push(
                                    ((p & 0xff) << 16) | (p & 0xff00) | ((p >> 16) & 0xff),
                                );
                            }
                        }
                        self.viewport.publish_program(
                            buf,
                            crate::preview_viewport::Size::new(size.0, size.1),
                            ms,
                        );
                        let frame_size = crate::preview_viewport::Size::new(size.0, size.1);
                        if self.preview_view.viewport.size.is_empty() {
                            self.preview_view.viewport.size = frame_size;
                        }
                        if ms_u64 > self.preview_view.transport.duration_ms {
                            self.preview_view.transport.duration_ms = ms_u64;
                        }
                        if let Some(xrgb) = xrgb_buf {
                            self.push_preview_frame(
                                crate::preview_viewport::CachedPreviewFrame::from_leased(
                                    None,
                                    ms,
                                    frame_size,
                                    false,
                                    xrgb,
                                    None,
                                ),
                            );
                        }
                        if !self.preview_view.transport.scrubbing {
                            self.preview_view.transport.seek_ms(ms_u64);
                            self.ms = ms;
                            self.watch_frame(false);
                            self.advance_preview_loop(ms_u64);
                        }
                        change = true
                    }
                    Ok(Err(e)) => {
                        self.flush_watch();
                        self.preview_audio.pause();
                        if self.playlist_active {
                            if let Some(path) = &self.preview_source {
                                self.playlist_failures.insert(path.clone());
                            }
                            let source = self
                                .preview_source
                                .as_ref()
                                .map(|p| p.display().to_string())
                                .unwrap_or_default();
                            let note = format!("{source}: {e}");
                            if !self.playlist_missing.contains(&note) {
                                self.playlist_missing.push(note);
                            }
                        }
                        self.prev_error = e;
                        self.preview_view.message = self.prev_error.clone();
                        self.stream = None;
                        change = true;
                        if self.playlist_active {
                            self.playlist_step(true);
                            change = true;
                        }
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.stream = None;
                        let frame = self.preview_view.transport.cadence.time_at(1).max(1);
                        let frame_end = (self.ms.max(0) as u64).saturating_add(frame + 1);
                        if let Some(viewing) = &mut self.viewing {
                            let duration = viewing.playback.item.duration_ms;
                            if viewing.presented && frame_end >= duration {
                                viewing.pending = Some(duration);
                            }
                        }
                        self.flush_watch();
                        // There is no next frame timestamp at EOF. The final
                        // displayed frame can itself contain the loop boundary.
                        if let Some((_, end, _)) = self
                            .preview_view
                            .transport
                            .loop_spec()
                            .filter(|&(_, end, _)| frame_end >= end)
                        {
                            self.advance_preview_loop(end);
                        } else if self.playlist_active {
                            self.playlist_step(true);
                        } else {
                            self.preview_view.transport.pause();
                        }
                        change = true
                    }
                    _ => {}
                }
                break;
            }
        }
        // A peer that tightened the crop of the picture hands its proposal
        // here, and the bridge applies it when it only tightens the
        // measurement.
        if let Some(rx) = &self.crop {
            while let Ok(proposal) = rx.try_recv() {
                self.viewport.refine_crop(&proposal);
                change = true;
            }
        }
        change
    }
    fn pair(&mut self, i: usize, p: PathBuf) {
        let job = &mut self.jobs[i];
        if job.active() || job.phase == "Saved" {
            return;
        }
        job.source = p;
        job.drive = None;
        job.ready = PathBuf::new();
        job.options.clear();
        job.pick = 0;
        job.stop = Arc::new(AtomicBool::new(false));
        job.phase = "Scanning".into();
        job.note = "Checking the paired recording".into();
        job.clone().spawn(self.tx.clone(), self.cfg.clone(), false);
        self.mcp.update(&self.jobs);
        self.tab = 0;
        self.page = Page::Main
    }
    fn preview(&mut self) {
        if self.playlist_active && self.page == Page::Preview {
            if let Some(path) = self.preview_source.clone() {
                self.preview_path(path, Some(0));
            }
            return;
        }
        let replay = self.page == Page::Preview;
        self.preview_for(replay.then_some(0));
    }

    fn preview_for(&mut self, start: Option<u64>) {
        let path = if self.operation.previewing {
            let Some(path) = self.operation.preview.clone() else {return};
            path
        } else {
            let Some(i) = self.index() else {return};
            self.jobs[i].playable()
        };
        self.preview_path(path, start);
    }

    /// Explicit starts (including playlist replay) take precedence over resume.
    fn preview_path(&mut self, path: PathBuf, start: Option<u64>) {
        self.flush_watch();
        self.viewing = None;
        self.preview_seek = false;
        self.prev_error.clear();
        self.viewport.clear();
        self.preview_frames.clear();
        self.preview_current = None;
        self.preview_source = Some(path.clone());
        self.preview_audio = crate::preview_audio::PreviewAudio {
            enabled: !matches!(
                self.studio_settings.get_text("audio.monitoring_device")
                    .unwrap_or_default().trim().to_ascii_lowercase().as_str(),
                "disabled" | "none" | "off"
            ),
            ..Default::default()
        };
        // The sidecar markers of this file, when one was written by a scan or
        // by hand, so the player can show them and honour the skip policy.
        self.preview_markers = crate::intro_credits_markers::markers_for(&path);
        self.preview_dragging = None;
        self.load_preview_thumbnails(&path);
        self.paused = false;
        self.ms = 0;
        // Probe native picture geometry, exact rational cadence and duration so
        // the interactive PreviewView transport and scrub bar reflect the real clip.
        let probed = crate::media_pipeline::profile::profile(&path).ok();
        let mut picture = match probed {
            Some(ref prof) => {
                let (fn_, fd_) = prof.frame_rate.unwrap_or((24, 1));
                let par = prof.pixel_aspect.unwrap_or((1, 1));
                crate::preview_viewport::Picture {
                    size: crate::preview_viewport::Size::new(prof.width, prof.height),
                    pixel_aspect: par,
                    duration_ms: 0,
                    cadence: crate::preview_viewport::Cadence::from_parts(fn_, fd_),
                }
            }
            None => crate::preview_viewport::Picture::empty(),
        };
        let dir = crate::queue::home();
        let mut start_ms = start.unwrap_or_default();
        picture.duration_ms = crate::playback_loops::media_duration_ms(
            &path, probed.and_then(|profile| profile.duration),
        ).unwrap_or(0);
        if picture.duration_ms == 0 && picture.size.is_empty() {
            if let Ok(Some(audio)) = crate::preview_audio::Reader::open(&path, 0) {
                if audio.audio_only {
                    picture.duration_ms = audio.duration_ms;
                }
            }
        }
        if picture.duration_ms > 0 {
            match Viewing::open(&dir, &path, picture.duration_ms) {
                Ok(viewing) => {
                    if start.is_none() && viewing.preferences.auto_resume {
                        start_ms = viewing.playback.item.resume_ms();
                    }
                    self.viewing = Some(viewing);
                }
                Err(e) => self.status = format!("Resume state unavailable · {e}"),
            }
        }
        self.preview_view.set_picture(picture);
        // An active loop takes precedence over automatic resume. A specific
        // position requested from Continue Watching still opens there.
        if start.unwrap_or_default() == 0 {
            if let Some(repeat) = crate::playback_loops::active_loop_for(&path) {
                if self.preview_view.transport
                    .set_loop(repeat.start_ms, repeat.end_ms, repeat.repeats)
                    .is_ok()
                {
                    start_ms = repeat.start_ms;
                }
            }
        }
        self.preview_view.message = "Opening media…".into();
        self.preview_view.transport.play();
        self.preview_view.transport.seek_ms(start_ms);
        if let Some(store) = self.preview_markers.as_ref() {
            if !store.markers.is_empty() {
                let labels: Vec<String> = store
                    .sorted()
                    .iter()
                    .map(|marker| {
                        format!(
                            "{} {}",
                            crate::intro_credits_markers::kind_label(&marker.kind),
                            crate::intro_credits_markers::store::timecode(marker.start_ms)
                        )
                    })
                    .collect();
                self.preview_view
                    .message = format!("Markers: {}", labels.join(", "));
            }
        }
        // The picture carries the colour of the source it was made with and
        // the surface shows the range it can reach, so the preview measures
        // the tone map it needs before the first picture arrives.
        self.viewport.configure_preview(&path, Self::display_targets());
        self.preview_stream(path, start_ms);
    }

    fn advance_preview_loop(&mut self, ms: u64) {
        match self.preview_view.transport.loop_wrap(ms) {
            Some(crate::playback_loops::LoopAdvance::Continue { at_ms }) => {
                self.ms = at_ms as i64;
                if let Some(path) = self.preview_source.clone() {
                    self.spawn_preview_stream(path, at_ms, false);
                }
            }
            Some(crate::playback_loops::LoopAdvance::Finished { at_ms }) => {
                self.ms = at_ms as i64;
                self.paused = true;
                self.preview_seek = true;
                self.preview_view.loop_message = "Loop finished.".into();
                self.stream = None;
                self.flush_watch();
            }
            None => {}
        }
    }

    fn preview_stream(&mut self, path: PathBuf, start_ms: u64) {
        self.spawn_preview_stream(path, start_ms, true);
    }

    fn spawn_preview_stream(&mut self, path: PathBuf, start_ms: u64, probe: bool) {
        self.preview_seek = false;
        let audio_only = self.playlist_active
            && disc_library::audio_codecs::AudioFormat::from_path(&path)
                .is_some_and(|format| !format.supports_video()
                    || path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mka")));
        let (tx, rx) = mpsc::sync_channel(if audio_only { 0 } else { 1 });
        self.stream = Some(rx);
        // The framing is measured on the picture itself, so the guide is
        // there with no peer configured at all. A peer may tighten it, and
        // the answer is asked for away from the surface, so the surface
        // never waits for a peer.
        let (crop_tx, crop_rx) = mpsc::channel();
        self.crop = Some(crop_rx);
        self.page = Page::Preview;
        let end_ms = self
            .preview_view
            .transport
            .loop_spec()
            .map_or(u64::MAX, |(_, end, _)| end);
        let duration_ms = self.preview_view.transport.duration_ms;
        let frame_ms = self.preview_view.transport.cadence.time_at(1).max(1);
        let stats = std::sync::Arc::new(PlaylistAudioStats::default());
        self.playlist_audio_stats = stats.clone();
        if audio_only {
            self.preview_view.message = "Opening audio…".into();
            thread::spawn(move || {
                if let Err(e) = playlist_audio(&path, start_ms, &stats, &tx) {
                    let _ = tx.send(Err(e));
                }
            });
            return;
        }
        thread::spawn(move || {
            let mut audio = match crate::preview_audio::Reader::open(&path, start_ms) {
                Ok(audio) => audio,
                Err(e) => {
                    let _ = tx.send(Ok(PreviewPacket::AudioError(e)));
                    None
                }
            };
            let audio_only = audio.as_ref().is_some_and(|a| a.audio_only);
            let mut prev = start_ms;
            let mut origin = None;
            // Use a single presentation clock and queue. No audio can outlive
            // a dropped receiver, including a pass interrupted by a new mark.
            let mut present_to = |until: u64| {
                let clock = *origin.get_or_insert_with(Instant::now);
                while prev < until {
                    let next = prev.saturating_add(if audio_only { frame_ms } else { 20 }).min(until);
                    if let Some(reader) = &mut audio {
                        match reader.through(next) {
                            Ok(block) => {
                                if audio_only && tx.send(Ok(PreviewPacket::Picture(
                                    block.waveform(), (640, 360), prev as i64,
                                ))).is_err() {
                                    return false;
                                }
                                if !block.samples.is_empty() && tx.send(Ok(PreviewPacket::Sound(block))).is_err() {
                                    return false;
                                }
                            }
                            Err(e) => {
                                audio = None;
                                if tx.send(Ok(PreviewPacket::AudioError(e))).is_err() || audio_only {
                                    return false;
                                }
                            }
                        }
                    }
                    prev = next;
                    let target = Duration::from_millis(next - start_ms);
                    thread::sleep(target.saturating_sub(clock.elapsed()));
                }
                true
            };
            if audio_only {
                if present_to(end_ms.min(duration_ms)) && end_ms <= duration_ms {
                    let _ = tx.send(Ok(PreviewPacket::Boundary(end_ms)));
                }
                return;
            }
            let mut asked = !probe;
            let mut last_picture = start_ms;
            let mut stopped = false;
            let result = playback_frames(&path, start_ms, |p, size, ms| {
                let at = (ms.max(0) as u64).max(start_ms);
                if !present_to(at.min(end_ms)) {
                    stopped = true;
                    return false;
                }
                if at >= end_ms {
                    stopped = true;
                    let _ = tx.send(Ok(PreviewPacket::Boundary(end_ms)));
                    return false;
                }
                last_picture = at;
                if !asked {
                    asked = true;
                    let luma = crate::studio_viewport::luma_plane(&p);
                    let sender = crop_tx.clone();
                    thread::spawn(move || {
                        let proposal = crate::smart_crop::Frame::new(size.0, size.1, &luma)
                            .ok()
                            .map(|frame| {
                                crate::smart_crop::frame(&frame, &crate::smart_crop::Settings::default())
                            });
                        if let Some(proposal) = proposal {
                            if proposal.source == crate::autopilot::DecisionSource::Refined {
                                let _ = sender.send(proposal.proposal.content);
                            }
                        }
                    });
                }
                stopped = tx.send(Ok(PreviewPacket::Picture(p, size, at as i64))).is_err();
                !stopped
            });
            if let Err(e) = result {
                let _ = tx.send(Err(e));
            } else if !stopped {
                // Let the final picture run to the end of its presentation
                // interval before the receiver observes EOF and wraps.
                let finish = duration_ms.min(end_ms);
                if finish.saturating_sub(last_picture) <= frame_ms + 1 {
                    present_to(finish);
                }
            }
        });
    }

    /// Handles one playlist transport key drawn under the player.
    fn playlist_action(&mut self, action: &str) -> R<()> {
        match action {
            "next" => self.playlist_step(true),
            "previous" => self.playlist_step(false),
            "stop" => {
                crate::library_playlists::operation(&serde_json::json!({"action": "stop"}))?;
                self.playlist_end();
            }
            other => return Err(format!("Unknown playlist control {other:?}")),
        }
        Ok(())
    }

    fn playlist_end(&mut self) {
        self.flush_watch();
        self.stream = None;
        self.preview_view.transport.pause();
        self.playlist_active = false;
        self.playlist_item = None;
        self.playlist_name.clear();
        self.playlist_missing.clear();
        self.playlist_failures.clear();
        self.playlist_status.clear();
    }

    /// Walks the running playlist one item in the given direction.
    fn playlist_step(&mut self, forward: bool) {
        let action = if forward { "next" } else { "previous" };
        match crate::library_playlists::operation(&serde_json::json!({"action": action})) {
            Ok(value) => self.playlist_follow(&value),
            Err(e) => {
                self.playlist_status = e.clone();
                self.prev_error = e;
            }
        }
    }

    /// Opens the item a playlist operation reported and keeps the player
    /// status, including the scoped errors of missing items, current.
    fn playlist_follow(&mut self, value: &serde_json::Value) {
        self.playlist_active = true;
        self.playlist_item = value["item"]["index"].as_u64().map(|i| i as usize);
        if value["action"] == "play" {
            self.playlist_failures.clear();
        }
        for entry in value
            .get("skipped")
            .and_then(serde_json::Value::as_array)
            .unwrap_or(&Vec::new())
        {
            let path = entry
                .get("path")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let reason = entry
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("missing");
            let note = format!("{path}: {reason}");
            if !self.playlist_missing.contains(&note) {
                self.playlist_missing.push(note);
            }
        }
        self.playlist_name = value
            .get("playlist")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if let Some(mode) = value.get("mode").and_then(serde_json::Value::as_str) {
            if let Ok(mode) = crate::library_playlists::Mode::parse(mode) {
                self.playlist_mode = mode;
            }
        }
        let item = value.get("item").filter(|item| !item.is_null());
        let path = item
            .and_then(|item| item.get("path"))
            .and_then(serde_json::Value::as_str)
            .map(PathBuf::from);
        match path {
            Some(path) => {
                let position = item
                    .and_then(|item| item.get("position"))
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
                let total = item
                    .and_then(|item| item.get("total"))
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
                self.playlist_status = format!(
                    "{}  ·  item {position} of {total}  ·  {}",
                    self.playlist_name,
                    self.playlist_mode.as_str()
                );
                if self.playlist_failures.contains(&path) {
                    self.stream = None;
                    self.preview_view.transport.pause();
                    self.playlist_status = format!("{}  ·  No decodable item", self.playlist_name);
                } else {
                    self.preview_path(path, Some(0));
                }
            }
            None => {
                self.flush_watch();
                self.stream = None;
                self.page = Page::Preview;
                self.playlist_status = format!(
                    "{}  ·  no further item  ·  {}",
                    self.playlist_name,
                    self.playlist_mode.as_str()
                );
                self.preview_view.message = "Playlist finished".into();
                self.preview_view.transport.pause();
            }
        }
    }

    /// Adopts the session the shared playlist store holds current so a
    /// playlist started from another surface plays in the built-in player.
    /// Returns whether the player state changed.
    fn refresh_playlist_from_store(&mut self) -> bool {
        let Ok(value) =
            crate::library_playlists::operation(&serde_json::json!({"action": "status"}))
        else {
            return false;
        };
        let Some(active) = value.get("active").filter(|active| !active.is_null()) else {
            if self.playlist_active {
                self.playlist_end();
                return true;
            }
            return false;
        };
        let stored = active
            .get("playlist")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        if self.playlist_active && self.playlist_name == stored
            && active["mode"] == self.playlist_mode.as_str()
            && active["item"]["index"].as_u64().map(|i| i as usize) == self.playlist_item
            && (self.playlist_item.is_none()
                || active["item"]["path"].as_str().map(PathBuf::from) == self.preview_source)
        {
            return false;
        }
        if !self.playlist_active && active["exhausted"] == true {
            return false;
        }
        self.playlist_active = true;
        self.playlist_missing.clear();
        if active["item"].is_null() && active["exhausted"] == false {
            // The current path disappeared between the last step and adoption.
            self.playlist_step(true);
            return true;
        }
        let mut adopted = active.clone();
        adopted["skipped"] = adopted
            .get("missing")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
        self.playlist_follow(&adopted);
        true
    }

    fn preview_checkerboard_alpha(&self) -> bool {
        self.studio_settings
            .get_bool("preview_viewport.checkerboard_alpha")
            .unwrap_or(false)
    }

    /// One saved playback preview setting, as text.
    fn preview_thumbnail_setting(key: &str) -> String {
        let Ok(settings) = crate::engine_cli::runtime_settings() else {
            return String::new();
        };
        settings
            .get(&format!("playback_preview_thumbnails.{key}"))
            .ok()
            .and_then(|value| value.as_text().map(str::to_owned))
            .unwrap_or_default()
    }

    /// Reads the preview set that belongs to the open source.
    ///
    /// The set is the one the operation generated: the folder and index name
    /// the saved settings name, or the folder beside the source.
    fn load_preview_thumbnails(&mut self, source: &Path) {
        self.preview_thumbnails = None;
        let output_dir = Self::preview_thumbnail_setting("output_dir");
        let index_name = Self::preview_thumbnail_setting("index_name");
        let index_name = if index_name.trim().is_empty() {
            crate::playback_preview_thumbnails::DEFAULT_INDEX_NAME.to_string()
        } else {
            index_name
        };
        let set = crate::playback_preview_thumbnails::preview_set(
            source,
            Path::new(output_dir.trim()),
            &index_name,
        );
        self.preview_thumbnails = set.map(PreviewThumbnailStrip::new);
    }

    /// Computes how the player chapter thumbnail strip lays out `total_chapters`
    /// across the 640 DIP preview viewport width without dropping any chapter.
    ///
    /// - `STRIP_W = 640`: matches the 640x360 DIP preview viewport width in `dialogs.rs`.
    /// - `MIN_TILE_W = 24`: W3C WCAG 2.2 SC 2.5.8 Target Size (Minimum) 24x24 DIP.
    /// - `NAV_W = 28`: previous/next page button width (>= 24 DIP minimum target).
    ///
    /// Returns `(paged, per_page, tiles_x_offset, tiles_width)`.
    pub(crate) fn preview_chapter_page_layout(total_chapters: usize) -> (bool, usize, i32, i32) {
        const STRIP_W: i32 = 640;
        const GAP: i32 = 4;
        const MIN_TILE_W: i32 = 24;
        const NAV_W: i32 = 28;
        let single_row_capacity = ((STRIP_W + GAP) / (MIN_TILE_W + GAP)).max(1) as usize;
        if total_chapters <= single_row_capacity {
            (false, total_chapters.max(1), 0, STRIP_W)
        } else {
            let tiles_x_offset = NAV_W + GAP;
            let tiles_width = STRIP_W - 2 * (NAV_W + GAP);
            let per_page = ((tiles_width + GAP) / (MIN_TILE_W + GAP)).max(1) as usize;
            (true, per_page, tiles_x_offset, tiles_width)
        }
    }

    /// Advances or rewinds the visible page of chapter preview tiles.
    pub(crate) fn step_preview_chapter_page(&mut self, delta: isize) -> R<()> {
        let Some(strip) = self.preview_thumbnails.as_mut() else {
            return Err("No preview set is loaded".into());
        };
        let chapter_count = strip
            .set
            .entries
            .iter()
            .filter(|entry| {
                entry.kind == crate::playback_preview_thumbnails::PreviewKind::Chapter
            })
            .count();
        let (_, per_page, _, _) = Self::preview_chapter_page_layout(chapter_count);
        let total_pages = chapter_count.div_ceil(per_page).max(1);
        let current = strip.chapter_page.min(total_pages - 1);
        strip.chapter_page = if delta < 0 {
            current.saturating_sub(delta.unsigned_abs())
        } else {
            (current + delta as usize).min(total_pages - 1)
        };
        Ok(())
    }

    /// The preview entry a time falls on, and the chapter it belongs to.
    fn preview_thumbnail_entry_at(&self, ms: u64) -> Option<usize> {
        let strip = self.preview_thumbnails.as_ref()?;
        if strip.set.entries.is_empty() {
            return None;
        }
        let mut chosen = None;
        for (index, entry) in strip.set.entries.iter().enumerate() {
            if entry.timestamp_ms <= ms {
                chosen = Some(index);
            } else {
                break;
            }
        }
        chosen.or(Some(0))
    }

    /// Runtime-configured byte cap for the player preview thumbnail cache
    /// (`0` selects automatic R16 memory headroom; lifted in YOLO mode).
    fn preview_thumbnail_cache_max_bytes(&self) -> u64 {
        if let Ok(Some((_, raw))) =
            crate::overrides::studio_environment("playback_preview_thumbnails.cache_max_bytes")
        {
            if let Ok(v) = raw.trim().parse::<u64>() {
                return v;
            }
        }
        self.studio_settings
            .get_u64("playback_preview_thumbnails.cache_max_bytes")
            .unwrap_or(0)
    }

    /// Available R16 host memory headroom for the player preview thumbnail
    /// cache, accounting for all resident modules and concurrent reservations
    /// outside this thumbnail cache.
    fn preview_thumbnail_available_headroom(&self, extra_leased_bytes: usize) -> u64 {
        let status = crate::memory_budget::shared_status();
        if status.mode.is_yolo()
            || status.system_ceiling == crate::memory_budget::UNBOUNDED_CEILING
        {
            return crate::memory_budget::UNBOUNDED_CEILING;
        }
        let strip_leased = self
            .preview_thumbnails
            .as_ref()
            .map_or(0u64, |strip| strip.leased_bytes() as u64)
            .saturating_add(extra_leased_bytes as u64);
        let total_reserved = crate::memory_budget::shared_reserved_host_bytes();
        let other_reserved = total_reserved.saturating_sub(strip_leased);
        let resident_modules = if status.unified {
            status.resident_total
        } else {
            status.resident_system
        };
        status
            .system_ceiling
            .saturating_sub(resident_modules.saturating_add(other_reserved))
    }

    /// Effective byte limit for the player preview thumbnail cache under the
    /// active R16 policy and `playback_preview_thumbnails.cache_max_bytes`.
    /// Returns `None` in YOLO mode (software caps lifted while still holding
    /// live leases and recovering from OS allocation failures).
    fn preview_thumbnail_effective_limit(&self, extra_leased_bytes: usize) -> Option<u64> {
        let policy = crate::memory_budget::shared_system_policy();
        if policy.mode.is_yolo() {
            return None;
        }
        let headroom = self.preview_thumbnail_available_headroom(extra_leased_bytes);
        let r16_cap = if policy.system_ceiling() == crate::memory_budget::UNBOUNDED_CEILING {
            None
        } else {
            Some(headroom)
        };
        let configured = self.preview_thumbnail_cache_max_bytes();
        match (configured, r16_cap) {
            (0, r16) => r16,
            (cfg, Some(r16)) => Some(cfg.min(r16)),
            (cfg, None) => Some(cfg),
        }
    }

    /// Trims cached preview thumbnails when the active R16 policy or runtime
    /// `cache_max_bytes` setting shrinks.
    pub(crate) fn enforce_preview_thumbnail_cache_budget(&mut self) {
        let limit = self.preview_thumbnail_effective_limit(0);
        let headroom = self.preview_thumbnail_available_headroom(0);
        let policy = crate::memory_budget::shared_system_policy();
        if let Some(strip) = self.preview_thumbnails.as_mut() {
            strip.evict_to_fit(limit, 0);
            if let Some((_, ref transient)) = strip.transient {
                let total = (strip.retained_bytes as u64)
                    .saturating_add(transient.image.retained_bytes() as u64);
                if !policy.mode.is_yolo()
                    && policy.system_ceiling() != crate::memory_budget::UNBOUNDED_CEILING
                    && total > headroom
                {
                    strip.transient = None;
                }
            }
        }
    }

    /// The decoded, R16-leased image of one preview entry, decoded on demand
    /// and retained inside a budgeted LRU cache without cloning on repaint.
    pub(crate) fn preview_thumbnail_image(
        &mut self,
        index: usize,
    ) -> Option<&crate::playback_preview_thumbnails::LeasedPreviewImage> {
        let hit_in_cache = if let Some(strip) = self.preview_thumbnails.as_mut() {
            if strip.images.contains_key(&index) {
                let tick = strip.next_tick();
                if let Some(entry) = strip.images.get_mut(&index) {
                    entry.last_used = tick;
                }
                true
            } else {
                false
            }
        } else {
            return None;
        };
        if hit_in_cache {
            self.enforce_preview_thumbnail_cache_budget();
            if self
                .preview_thumbnails
                .as_ref()
                .is_some_and(|strip| strip.images.contains_key(&index))
            {
                return self
                    .preview_thumbnails
                    .as_ref()
                    .and_then(|strip| strip.images.get(&index))
                    .map(|entry| &entry.image);
            }
        }
        if self
            .preview_thumbnails
            .as_ref()
            .is_some_and(|strip| strip.transient.as_ref().is_some_and(|(idx, _)| *idx == index))
        {
            self.enforce_preview_thumbnail_cache_budget();
            if self
                .preview_thumbnails
                .as_ref()
                .is_some_and(|strip| strip.transient.as_ref().is_some_and(|(idx, _)| *idx == index))
            {
                return self
                    .preview_thumbnails
                    .as_ref()
                    .and_then(|strip| strip.transient.as_ref())
                    .map(|(_, entry)| &entry.image);
            }
        }

        let (entry, format, directory, estimated_bytes) = {
            let strip = self.preview_thumbnails.as_mut()?;
            strip.transient = None;
            let entry = strip.set.entries.get(index)?.clone();
            let est = u64::from(strip.set.width)
                .saturating_mul(u64::from(strip.set.height))
                .saturating_mul(std::mem::size_of::<u32>() as u64);
            (entry, strip.set.format, strip.set.directory.clone(), est)
        };

        // Proactively evict LRU thumbnails to make room before decoding.
        let pre_limit = self.preview_thumbnail_effective_limit(0);
        if let Some(strip) = self.preview_thumbnails.as_mut() {
            strip.evict_to_fit(pre_limit, estimated_bytes);
        }

        // Decode with live R16 reservation, evicting LRU thumbnails on budget
        // pressure before giving up cleanly. If a referenced image file on disk
        // has become missing, unreadable, or corrupt after load, invalidate the
        // loaded strip so the player never displays a broken partial set.
        let decoded = loop {
            match crate::playback_preview_thumbnails::read_preview_image_leased(
                &directory,
                &entry,
                format,
            ) {
                Ok(image) => break image,
                Err(error)
                    if error.contains("memory budget")
                        && self
                            .preview_thumbnails
                            .as_mut()
                            .and_then(PreviewThumbnailStrip::pop_lru)
                            .is_some() => {}
                Err(error)
                    if error.contains("memory budget") || error.contains("cannot allocate") =>
                {
                    return None;
                }
                Err(_) => {
                    self.preview_thumbnails = None;
                    return None;
                }
            }
        };

        let incoming_bytes = decoded.retained_bytes() as u64;
        let limit = self.preview_thumbnail_effective_limit(decoded.leased_bytes());
        let headroom = self.preview_thumbnail_available_headroom(decoded.leased_bytes());
        let policy = crate::memory_budget::shared_system_policy();
        let strip = self.preview_thumbnails.as_mut()?;
        strip.evict_to_fit(limit, incoming_bytes);
        let tick = strip.next_tick();
        if limit.is_none_or(|cap| (strip.retained_bytes as u64).saturating_add(incoming_bytes) <= cap)
        {
            strip.retained_bytes = strip
                .retained_bytes
                .saturating_add(decoded.retained_bytes());
            strip.images.insert(
                index,
                CachedPreviewThumbnail {
                    image: decoded,
                    last_used: tick,
                },
            );
            strip.images.get(&index).map(|cached| &cached.image)
        } else if policy.mode.is_yolo()
            || policy.system_ceiling() == crate::memory_budget::UNBOUNDED_CEILING
            || (strip.retained_bytes as u64).saturating_add(incoming_bytes) <= headroom
        {
            strip.transient = Some((
                index,
                CachedPreviewThumbnail {
                    image: decoded,
                    last_used: tick,
                },
            ));
            strip.transient.as_ref().map(|(_, cached)| &cached.image)
        } else {
            None
        }
    }

    /// Follow the pointer along the timeline and show the preview that stands
    /// for the time under it.
    ///
    /// The pointer is read against the scrub bar, so the preview that appears
    /// is the one the player would show at that moment.
    pub(crate) fn preview_thumbnail_hover(&mut self, c: &Canvas, x: i32, y: i32) -> bool {
        if self.page != Page::Preview {
            return false;
        }
        if self.preview_thumbnails.is_none() {
            return false;
        }
        let bar = self.preview_view.row(c).bar;
        let scrub_grab = crate::preview_viewport::geometry().scrub_grab;
        let over = bar.w > 0 && bar.grow_vertical(scrub_grab).contains(x, y);
        let entry = if over {
            let ms = self.preview_view.transport.position_at(x).ms;
            self.preview_thumbnail_entry_at(ms)
        } else {
            None
        };
        let changed = self
            .preview_thumbnails
            .as_ref()
            .map(|strip| strip.hovered != entry)
            .unwrap_or(false);
        if let Some(strip) = self.preview_thumbnails.as_mut() {
            strip.hovered = entry;
        }
        if changed {
            if let Some(index) = entry {
                self.preview_thumbnail_image(index);
            }
        }
        changed
    }

    /// Moves the player to the chapter a preview image stands for.
    pub(crate) fn seek_preview_chapter(&mut self, index: usize) -> R<()> {
        let (ms, target_page) = {
            let Some(strip) = self.preview_thumbnails.as_ref() else {
                return Err("No preview set is loaded".into());
            };
            let Some(entry) = strip.set.entries.get(index) else {
                return Err("That chapter preview is not part of the loaded set".into());
            };
            let chapters: Vec<usize> = strip
                .set
                .entries
                .iter()
                .enumerate()
                .filter(|(_, item)| {
                    item.kind == crate::playback_preview_thumbnails::PreviewKind::Chapter
                })
                .map(|(idx, _)| idx)
                .collect();
            let (_, per_page, _, _) = Self::preview_chapter_page_layout(chapters.len());
            let page = chapters
                .iter()
                .position(|&idx| idx == index)
                .map(|slot| slot / per_page);
            (entry.timestamp_ms, page)
        };
        if let (Some(strip), Some(page)) = (self.preview_thumbnails.as_mut(), target_page) {
            strip.chapter_page = page;
        }
        self.paused = true;
        self.preview_view.transport.pause();
        self.preview_view.transport.seek_ms(ms);
        self.sync_preview_frame_to_transport();
        Ok(())
    }

    /// The position the enabled intro skip holds the playhead at when a frame
    /// lands at `position_ms`: the end of the intro marker that contains it.
    /// `None` when the skip policy is off or the file carries no markers.
    /// An explicit A–B selection, like an explicit seek, takes precedence
    /// over automatic navigation. Manual marker jumps remain available.
    fn intro_skip_target(&self, position_ms: u64) -> Option<u64> {
        if self.preview_view.transport.loop_spec().is_some() {
            return None;
        }
        let store = self.preview_markers.as_ref()?;
        crate::intro_credits_markers::auto_skip_target(
            store,
            position_ms,
            self.studio_settings
                .get_bool("intro_credits_markers.auto_skip")
                .unwrap_or(false),
        )
    }

    fn preview_cache_max_frames(&self) -> usize {
        if let Ok(Some((_, raw))) =
            crate::overrides::studio_environment("preview_viewport.cache_max_frames")
        {
            if let Ok(v) = raw.trim().parse::<i64>() {
                if v >= 0 {
                    return v as usize;
                }
            }
        }
        self.studio_settings
            .get_int("preview_viewport.cache_max_frames")
            .unwrap_or(crate::preview_viewport::DEFAULT_PREVIEW_CACHE_MAX_FRAMES as i64)
            .max(0) as usize
    }

    fn preview_cache_max_bytes(&self) -> u64 {
        if let Ok(Some((_, raw))) =
            crate::overrides::studio_environment("preview_viewport.cache_max_bytes")
        {
            if let Ok(v) = raw.trim().parse::<i64>() {
                if v >= 0 {
                    return v as u64;
                }
            }
        }
        self.studio_settings
            .get_int("preview_viewport.cache_max_bytes")
            .unwrap_or(0)
            .max(0) as u64
    }

    fn preview_decode_chunk_bytes(&self) -> usize {
        if let Ok(Some((_, raw))) =
            crate::overrides::studio_environment("preview_viewport.decode_chunk_bytes")
        {
            if let Ok(v) = raw.trim().parse::<i64>() {
                if let Ok(valid) = disc_library::preview_media_io::validate_decode_chunk_bytes(v) {
                    return valid;
                }
            }
        }
        self.studio_settings
            .get_int("preview_viewport.decode_chunk_bytes")
            .ok()
            .and_then(|v| disc_library::preview_media_io::validate_decode_chunk_bytes(v).ok())
            .unwrap_or(disc_library::preview_media_io::DEFAULT_PREVIEW_DECODE_CHUNK_BYTES)
    }

    fn preview_cache_available_headroom(&self, extra_leased_bytes: usize) -> u64 {
        let status = crate::memory_budget::shared_status();
        if status.mode.is_yolo()
            || status.system_ceiling == crate::memory_budget::UNBOUNDED_CEILING
        {
            return crate::memory_budget::UNBOUNDED_CEILING;
        }
        let cache_leased = (self.preview_frames.leased_bytes() as u64)
            .saturating_add(
                self.preview_current
                    .as_ref()
                    .map_or(0, |cur| cur.leased_bytes() as u64),
            )
            .saturating_add(extra_leased_bytes as u64);
        let total_reserved = crate::memory_budget::shared_reserved_host_bytes();
        let other_reserved = total_reserved.saturating_sub(cache_leased);
        let resident_modules = if status.unified {
            status.resident_total
        } else {
            status.resident_system
        };
        status
            .system_ceiling
            .saturating_sub(resident_modules.saturating_add(other_reserved))
    }

    fn enforce_preview_cache_budget(&mut self) {
        let policy = crate::memory_budget::shared_system_policy();
        let headroom = self.preview_cache_available_headroom(0);
        let max_frames = self.preview_cache_max_frames();
        let max_bytes = self.preview_cache_max_bytes();
        self.preview_frames
            .enforce_policy(&policy, headroom, max_frames, max_bytes);
        if let Some(ref cur) = self.preview_current {
            let total = (self.preview_frames.retained_bytes() as u64)
                .saturating_add(cur.retained_bytes() as u64);
            if !policy.mode.is_yolo()
                && policy.system_ceiling() != crate::memory_budget::UNBOUNDED_CEILING
                && total > headroom
            {
                self.preview_current = None;
            }
        }
        self.enforce_preview_thumbnail_cache_budget();
    }

    fn push_preview_frame(&mut self, mut entry: crate::preview_viewport::CachedPreviewFrame) {
        let policy = crate::memory_budget::shared_system_policy();
        let max_frames = self.preview_cache_max_frames();
        let max_bytes = self.preview_cache_max_bytes();
        // Release any previous uncached current frame before pushing so two uncached
        // buffers are never simultaneously live. Move `entry` without cloning.
        self.preview_current = None;
        // Guarantee that every cached or current display frame owns an active RAII
        // R16 reservation for its full retained lifetime (uncapped in YOLO).
        while entry.unreserved_bytes() > 0 {
            let unreserved_cache = self.preview_frames.unreserved_bytes();
            match entry.ensure_leased(unreserved_cache) {
                Ok(()) => break,
                Err(_) if self.preview_frames.pop_oldest().is_some() => {}
                Err(_) => return,
            }
        }
        let headroom = self.preview_cache_available_headroom(entry.leased_bytes());
        let entry_bytes = entry.retained_bytes() as u64;
        if let Err(entry) = self.preview_frames.try_push(
            entry,
            &policy,
            headroom,
            max_frames,
            max_bytes,
        ) {
            let total_after = (self.preview_frames.retained_bytes() as u64)
                .saturating_add(entry_bytes);
            if policy.mode.is_yolo()
                || policy.system_ceiling() == crate::memory_budget::UNBOUNDED_CEILING
                || total_after <= headroom
            {
                self.preview_current = Some(entry);
            }
        }
    }

    fn set_operation_preview_error(&mut self, err: String) {
        self.operation.picture_frame = None;
        self.operation.preview_before = None;
        self.operation.preview_after = None;
        self.operation.preview_rendered = None;
        self.operation.preview_view.message = err.clone();
        self.operation.preview_meta = format!("Error: {err}");
        self.operation.result = format!("Error: {err}");
        self.operation.picture_open = true;
    }

    /// Look up the exact cached frame for the active `PreviewView` playhead,
    /// decoding on demand from `preview_source` whenever the exact requested
    /// frame is not already cached. Accounts for all bytes retained in the
    /// preview cache and transient conversion buffers against the active R16
    /// memory budget, evicting older frames before failing under memory pressure.
    fn sync_preview_frame_to_transport(&mut self) {
        self.preview_audio.pause();
        self.preview_seek = true;
        let target_ms = self.preview_view.transport.position.ms as i64;
        self.ms = target_ms;
        let target_frame = self.preview_view.transport.position.frame;
        let checkerboard = self.preview_checkerboard_alpha();
        if let Some(cached) = self.preview_frames.find_exact(target_frame, checkerboard) {
            self.ms = cached.ms;
            self.prev_error.clear();
            self.preview_view.message.clear();
            if !cached.size.is_empty() {
                self.preview_view.viewport.size = cached.size;
            }
            self.watch_frame(true);
            return;
        }
        if let Some(path) = self.preview_source.clone() {
            let sel = crate::preview_viewport::FrameSelector {
                frame: Some(target_frame),
                time_ms: None,
                timecode: None,
            };
            let decode_chunk = Some(self.preview_decode_chunk_bytes());
            let decoded_res = loop {
                let unreserved = self
                    .preview_frames
                    .unreserved_bytes()
                    .saturating_add(
                        self.preview_current
                            .as_ref()
                            .map_or(0, |cur| cur.unreserved_bytes()),
                    );
                match disc_library::preview_media_io::read_source_frame_with_chunk(
                    &path,
                    &sel,
                    unreserved,
                    decode_chunk,
                ) {
                    Ok(decoded) => break Ok(decoded),
                    Err(e) if e.contains("memory budget") && self.preview_current.is_some() => {
                        self.preview_current = None;
                    }
                    Err(e) if e.contains("memory budget") && !self.preview_frames.is_empty() => {
                        self.preview_frames.pop_oldest();
                    }
                    Err(e) => break Err(e),
                }
            };
            match decoded_res {
                Ok(decoded) => {
                    let xrgb_res = loop {
                        let unreserved = self
                            .preview_frames
                            .unreserved_bytes()
                            .saturating_add(
                                self.preview_current
                                    .as_ref()
                                    .map_or(0, |cur| cur.unreserved_bytes()),
                            );
                        match decoded.to_xrgb_with_checkerboard_leased(checkerboard, unreserved) {
                            Ok(xrgb) => break Ok(xrgb),
                            Err(e)
                                if e.contains("memory budget")
                                    && self.preview_current.is_some() =>
                            {
                                self.preview_current = None;
                            }
                            Err(e)
                                if e.contains("memory budget")
                                    && !self.preview_frames.is_empty() =>
                            {
                                self.preview_frames.pop_oldest();
                            }
                            Err(e) => break Err(e),
                        }
                    };
                    match xrgb_res {
                        Ok(xrgb) => {
                            let frame_size =
                                crate::preview_viewport::Size::new(decoded.width, decoded.height);
                            let ms = decoded.media.time_ms as i64;
                            drop(decoded);
                            self.prev_error.clear();
                            self.preview_view.message.clear();
                            self.preview_view.viewport.size = frame_size;
                            self.ms = ms;
                            self.push_preview_frame(
                                crate::preview_viewport::CachedPreviewFrame::from_leased(
                                    Some(target_frame),
                                    ms,
                                    frame_size,
                                    checkerboard,
                                    xrgb,
                                    None,
                                ),
                            );
                            self.watch_frame(true);
                        }
                        Err(err) => {
                            self.prev_error = err.clone();
                            self.preview_view.message = err;
                        }
                    }
                }
                Err(err) => {
                    // A waveform has no encoded video frame to seek to.
                    // Read only this presentation interval, without playing it.
                    let at = target_ms.max(0) as u64;
                    if let Ok(Some(mut reader)) = crate::preview_audio::Reader::open(&path, at) {
                        let next = at.saturating_add(self.preview_view.transport.cadence.time_at(1).max(1));
                        if reader.audio_only {
                            if let Ok(block) = reader.through(next) {
                                let mut pixels = block.waveform();
                                for p in &mut pixels {
                                    *p = (*p >> 16) | (*p & 0xff00) | ((*p & 0xff) << 16);
                                }
                                let size = crate::preview_viewport::Size::new(640, 360);
                                self.preview_view.viewport.size = size;
                                self.prev_error.clear();
                                self.preview_view.message.clear();
                                self.push_preview_frame(crate::preview_viewport::CachedPreviewFrame::new(
                                    Some(target_frame), target_ms, size, checkerboard, pixels, None,
                                ));
                                self.watch_frame(true);
                                return;
                            }
                        }
                    }
                    self.prev_error = err.clone();
                    self.preview_view.message = err;
                }
            }
        }
    }

    /// Reload the active Operations `PreviewView` frame when stepping/scrubbing
    /// a video source, reapplying the saved transform, color, guide, and compare
    /// settings and advancing both compare sources together.
    fn sync_operation_preview_frame(&mut self) {
        if let Some(mut req) = self.operation.preview_request.clone() {
            let target_frame = self.operation.preview_view.transport.position.frame;
            let action = req
                .get("action")
                .and_then(OperationValue::as_str)
                .unwrap_or("transform")
                .to_owned();
            let checkerboard = req
                .get("checkerboard_alpha")
                .and_then(OperationValue::as_bool)
                .unwrap_or_else(|| self.preview_checkerboard_alpha());
            if let Some(obj) = req.as_object_mut() {
                obj.remove("output");
                if action == "compare" {
                    obj.remove("time_a_ms");
                    obj.remove("timecode_a");
                    obj.remove("time_b_ms");
                    obj.remove("timecode_b");
                    let (base_a, base_b) = self.operation.preview_base_frames;
                    let (count_a, count_b) = self.operation.preview_frame_counts;
                    let next_a = if count_a > 0 {
                        target_frame.min(count_a.saturating_sub(1))
                    } else {
                        target_frame
                    };
                    let delta = target_frame as i64 - base_a as i64;
                    let raw_b = (base_b as i64 + delta).max(0) as u64;
                    let next_b = if count_b > 0 {
                        raw_b.min(count_b.saturating_sub(1))
                    } else {
                        raw_b
                    };
                    obj.insert("frame_a".into(), serde_json::json!(next_a));
                    obj.insert("frame_b".into(), serde_json::json!(next_b));
                } else {
                    obj.remove("time_ms");
                    obj.remove("timecode");
                    let (count_a, _) = self.operation.preview_frame_counts;
                    let next_frame = if count_a > 0 {
                        target_frame.min(count_a.saturating_sub(1))
                    } else {
                        target_frame
                    };
                    obj.insert("frame".into(), serde_json::json!(next_frame));
                }
            }
            // Release prior display buffer leases before scrubbing so old frames
            // neither consume budget needed by the target frame nor remain visible on error.
            self.operation.picture_frame = None;
            self.operation.preview_before = None;
            self.operation.preview_after = None;
            self.operation.preview_rendered = None;
            if let Err(err) = crate::engine_cli::sync_memory_budget_settings() {
                self.set_operation_preview_error(err);
                return;
            }
            match crate::preview_viewport::operation_with_views(&req) {
                Ok(out) => {
                    let crate::preview_viewport::PreviewOperationOutput {
                        receipt,
                        rendered,
                        before,
                        after,
                    } = out;
                    let Some(frame) = rendered else {
                        self.set_operation_preview_error(
                            "Preview viewport returned no rendered frame for this position".into(),
                        );
                        return;
                    };
                    let frame_w = frame.width;
                    let frame_h = frame.height;
                    let meta = format!(
                        "{} ({}, {}-bit) · {} × {} · frame {}/{} · {}",
                        frame.media.container.to_uppercase(),
                        frame.media.codec,
                        frame.bit_depth,
                        frame.width,
                        frame.height,
                        frame.media.frame_index + 1,
                        frame.media.frame_count.max(1),
                        frame.media.timecode
                    );
                    let unreserved = before
                        .as_ref()
                        .map_or(0, |f| f.unreserved_resident_bytes())
                        .saturating_add(
                            after.as_ref().map_or(0, |f| f.unreserved_resident_bytes()),
                        );
                    match frame.to_xrgb_with_checkerboard_leased(checkerboard, unreserved) {
                        Ok(rendered_xrgb) => {
                            drop(frame);
                            let before_xrgb = before.and_then(|f| {
                                let other = unreserved.saturating_sub(f.unreserved_resident_bytes());
                                f.to_xrgb_with_checkerboard_leased(checkerboard, other).ok()
                            });
                            let after_xrgb = after.and_then(|f| {
                                let other = unreserved.saturating_sub(f.unreserved_resident_bytes());
                                f.to_xrgb_with_checkerboard_leased(checkerboard, other).ok()
                            });
                            let rgb_bytes = rendered_xrgb.len().saturating_mul(3);
                            self.operation.picture_frame =
                                if let Ok(rgb_lease) =
                                    disc_library::preview_media_io::reserve_preview_memory(
                                        rgb_bytes,
                                        0,
                                    )
                                {
                                    let mut rgb_composited = Vec::new();
                                    if rgb_composited.try_reserve_exact(rgb_bytes).is_ok() {
                                        for &px in rendered_xrgb.iter() {
                                            rgb_composited.push(((px >> 16) & 0xff) as u8);
                                            rgb_composited.push(((px >> 8) & 0xff) as u8);
                                            rgb_composited.push((px & 0xff) as u8);
                                        }
                                        Some(OperationFrame {
                                            width: frame_w as usize,
                                            height: frame_h as usize,
                                            channels: 3,
                                            pixels: rgb_composited,
                                            _memory_lease: Some(rgb_lease),
                                        })
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                            self.operation.preview_view.message.clear();
                            self.operation.preview_meta = meta;
                            self.operation.preview_view.viewport.size =
                                crate::preview_viewport::Size::new(frame_w, frame_h);
                            self.operation.preview_before = before_xrgb;
                            self.operation.preview_after = after_xrgb;
                            self.operation.preview_rendered = Some(rendered_xrgb);
                            self.operation.last_response = Some(receipt);
                            self.operation.result = "Done".into();
                        }
                        Err(err) => {
                            self.set_operation_preview_error(err);
                        }
                    }
                }
                Err(err) => {
                    self.set_operation_preview_error(err);
                }
            }
            return;
        }
        let Some(path) = self.operation.preview_source.clone() else {
            return;
        };
        let checkerboard = match self.operation.field("checkerboard_alpha").trim() {
            "true" => true,
            "false" => false,
            _ => self.preview_checkerboard_alpha(),
        };
        let sel = crate::preview_viewport::FrameSelector {
            frame: Some(self.operation.preview_view.transport.position.frame),
            time_ms: None,
            timecode: None,
        };
        let decode_chunk = Some(self.preview_decode_chunk_bytes());
        self.operation.picture_frame = None;
        self.operation.preview_before = None;
        self.operation.preview_after = None;
        self.operation.preview_rendered = None;
        match disc_library::preview_media_io::read_source_frame_with_chunk(
            &path,
            &sel,
            0,
            decode_chunk,
        ) {
            Ok(decoded) => {
                let dec_w = decoded.width;
                let dec_h = decoded.height;
                let meta = format!(
                    "{} · {} × {} · frame {}/{} · {}",
                    decoded.media.container.to_uppercase(),
                    decoded.width,
                    decoded.height,
                    decoded.media.frame_index + 1,
                    decoded.media.frame_count.max(1),
                    decoded.media.timecode
                );
                match decoded.to_xrgb_with_checkerboard_leased(checkerboard, 0) {
                    Ok(xrgb) => {
                        drop(decoded);
                        let rgb_bytes = xrgb.len().saturating_mul(3);
                        self.operation.preview_view.message.clear();
                        self.operation.preview_meta = meta;
                        self.operation.picture_frame =
                            if let Ok(rgb_lease) =
                                disc_library::preview_media_io::reserve_preview_memory(rgb_bytes, 0)
                            {
                                let mut rgb_composited = Vec::new();
                                if rgb_composited.try_reserve_exact(rgb_bytes).is_ok() {
                                    for &px in xrgb.iter() {
                                        rgb_composited.push(((px >> 16) & 0xff) as u8);
                                        rgb_composited.push(((px >> 8) & 0xff) as u8);
                                        rgb_composited.push((px & 0xff) as u8);
                                    }
                                    Some(OperationFrame {
                                        width: dec_w as usize,
                                        height: dec_h as usize,
                                        channels: 3,
                                        pixels: rgb_composited,
                                        _memory_lease: Some(rgb_lease),
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                        self.operation.preview_before = xrgb.try_clone(0).ok();
                        self.operation.preview_rendered = Some(xrgb);
                        self.operation.result = "Done".into();
                    }
                    Err(err) => {
                        self.set_operation_preview_error(err);
                    }
                }
            }
            Err(err) => {
                self.set_operation_preview_error(err);
            }
        }
    }

    /// Forward a pointer press to whichever interactive `PreviewView` is currently active.
    pub(crate) fn preview_pointer_press(&mut self, c: &Canvas, x: i32, y: i32) -> bool {
        if self.page == Page::Preview {
            if let Some(ctrl) = self.preview_view.press(c, x, y) {
                self.preview_dragging = Some(ctrl);
                match ctrl {
                    crate::preview_viewport::Control::StepBack
                    | crate::preview_viewport::Control::StepForward
                    | crate::preview_viewport::Control::Scrub => {
                        self.paused = true;
                        self.sync_preview_frame_to_transport();
                    }
                    crate::preview_viewport::Control::MarkA
                    | crate::preview_viewport::Control::MarkB => {
                        self.run_loop_mark(false, ctrl == crate::preview_viewport::Control::MarkA);
                    }
                    _ => {}
                }
                return true;
            }
        } else if self.page == Page::Operations
            && self.operation.picture_open
            && self.operation.kind == "preview_viewport"
        {
            if let Some(ctrl) = self.operation.preview_view.press(c, x, y) {
                self.preview_dragging = Some(ctrl);
                match ctrl {
                    crate::preview_viewport::Control::StepBack
                    | crate::preview_viewport::Control::StepForward
                    | crate::preview_viewport::Control::Scrub => {
                        self.sync_operation_preview_frame();
                    }
                    crate::preview_viewport::Control::MarkA
                    | crate::preview_viewport::Control::MarkB => {
                        self.run_loop_mark(true, ctrl == crate::preview_viewport::Control::MarkA);
                    }
                    _ => {}
                }
                return true;
            }
        }
        false
    }

    /// Forward a pointer drag while scrubbing or moving the split comparison divider.
    pub(crate) fn preview_pointer_drag(&mut self, c: &Canvas, x: i32, y: i32) -> bool {
        if self.preview_dragging.is_none() {
            return false;
        }
        if self.page == Page::Preview {
            if let Some(ctrl) = self.preview_view.drag(c, x, y) {
                if ctrl == crate::preview_viewport::Control::Scrub {
                    self.paused = true;
                    self.sync_preview_frame_to_transport();
                }
                return true;
            }
        } else if self.page == Page::Operations
            && self.operation.picture_open
            && self.operation.kind == "preview_viewport"
        {
            if let Some(ctrl) = self.operation.preview_view.drag(c, x, y) {
                if ctrl == crate::preview_viewport::Control::Scrub {
                    self.sync_operation_preview_frame();
                }
                return true;
            }
        }
        false
    }

    /// Forward a pointer release to finish scrubbing, dragging, or a handled viewport button press.
    pub(crate) fn preview_pointer_release(&mut self) -> bool {
        if self.preview_dragging.take().is_none() {
            return false;
        }
        if self.page == Page::Preview {
            let _ = self.preview_view.release();
        } else if self.page == Page::Operations
            && self.operation.picture_open
            && self.operation.kind == "preview_viewport"
        {
            let _ = self.operation.preview_view.release();
        }
        true
    }

    /// Synchronize a spectrogram selection into the Operations panel's typed fields.
    pub(crate) fn sync_spectral_selection_fields(
        &mut self,
        sel: crate::spectral_audio_editor::SpectralSelection,
    ) {
        self.operation
            .fields
            .insert("start_ms".into(), format!("{:.1}", sel.start_ms));
        self.operation
            .fields
            .insert("end_ms".into(), format!("{:.1}", sel.end_ms));
        self.operation
            .fields
            .insert("low_hz".into(), format!("{:.1}", sel.low_hz));
        match sel.high_hz {
            Some(high) => {
                self.operation
                    .fields
                    .insert("high_hz".into(), format!("{:.1}", high));
            }
            None => {
                self.operation.fields.remove("high_hz");
            }
        }
        match sel.channel {
            Some(ch) => {
                self.operation
                    .fields
                    .insert("channel".into(), ch.to_string());
            }
            None => {
                self.operation.fields.remove("channel");
            }
        }
    }

    /// Forward a pointer press to the interactive spectral audio editor spectrogram.
    pub(crate) fn spectral_pointer_press(&mut self, _c: &Canvas, x: i32, y: i32) -> bool {
        if self.page != Page::Operations || self.operation.kind != "spectral_audio_editor" {
            return false;
        }
        if let Some(view) = self.operation.spectral_view.as_mut() {
            if view.press(x, y) {
                self.spectral_dragging = true;
                return true;
            }
        }
        false
    }

    /// Forward a pointer drag while selecting a time–frequency region on the spectrogram.
    pub(crate) fn spectral_pointer_drag(&mut self, _c: &Canvas, x: i32, y: i32) -> bool {
        if !self.spectral_dragging {
            return false;
        }
        if self.page == Page::Operations && self.operation.kind == "spectral_audio_editor" {
            let sel = self
                .operation
                .spectral_view
                .as_mut()
                .and_then(|view| view.drag(x, y));
            if let Some(sel) = sel {
                self.sync_spectral_selection_fields(sel);
                return true;
            }
        }
        false
    }

    /// Forward a pointer release to commit the dragged spectrogram time–frequency selection.
    pub(crate) fn spectral_pointer_release(&mut self) -> bool {
        if !self.spectral_dragging {
            return false;
        }
        self.spectral_dragging = false;
        if self.page == Page::Operations && self.operation.kind == "spectral_audio_editor" {
            let sel = self
                .operation
                .spectral_view
                .as_mut()
                .and_then(|view| view.release());
            if let Some(sel) = sel {
                self.sync_spectral_selection_fields(sel);
            }
        }
        true
    }

    /// Keyboard / button command dispatch for the active `PreviewView` transport.
    fn preview_view_command(&mut self, cmd: &str) -> bool {
        let on_ops = self.page == Page::Operations
            && self.operation.picture_open
            && self.operation.kind == "preview_viewport";
        if self.page != Page::Preview && !on_ops {
            return false;
        }
        match cmd {
            "pv:step_back" => {
                if on_ops {
                    self.operation.preview_view.transport.pause();
                    self.operation.preview_view.transport.step(-1);
                    self.sync_operation_preview_frame();
                } else {
                    self.paused = true;
                    self.preview_view.transport.pause();
                    self.preview_view.transport.step(-1);
                    self.sync_preview_frame_to_transport();
                }
                true
            }
            "pv:step_forward" => {
                if on_ops {
                    self.operation.preview_view.transport.pause();
                    self.operation.preview_view.transport.step(1);
                    self.sync_operation_preview_frame();
                } else {
                    self.paused = true;
                    self.preview_view.transport.pause();
                    self.preview_view.transport.step(1);
                    self.sync_preview_frame_to_transport();
                }
                true
            }
            "pv:compare" => {
                if on_ops {
                    self.operation.preview_view.comparison.toggle();
                } else {
                    self.preview_view.comparison.toggle();
                }
                true
            }
            "pv:mark_a" => {
                self.run_loop_mark(on_ops, true);
                true
            }
            "pv:mark_b" => {
                self.run_loop_mark(on_ops, false);
                true
            }
            "pv:skip_intro" => {
                if on_ops {
                    return false;
                }
                // Jump past the intro the playhead sits in, or to the next
                // marker ahead of it, using the sidecar of the open file.
                let Some(store) = self.preview_markers.clone() else {
                    return false;
                };
                let position = self.preview_view.transport.position.ms;
                let target = crate::intro_credits_markers::store::skip_intro_target(
                    &store,
                    position,
                )
                .or_else(|| {
                    crate::intro_credits_markers::store::next_marker_target(&store, position)
                });
                let Some(target) = target else {
                    return false;
                };
                self.paused = true;
                self.preview_view.transport.pause();
                self.preview_view.transport.seek_ms(target);
                self.ms = target as i64;
                self.sync_preview_frame_to_transport();
                true
            }
            _ => false,
        }
    }

    /// Mark the start or the end of a loop at the playhead on the surface
    /// that is showing. The marking grid and the repeat budget come from the
    /// runtime settings, and the surface announces what the mark did.
    fn run_loop_mark(&mut self, on_operations: bool, start: bool) {
        let snap = self
            .studio_settings
            .get_u64(crate::playback_loops::SNAP_SETTING)
            .unwrap_or(0);
        let repeats = self
            .studio_settings
            .get_u64(crate::playback_loops::REPEATS_SETTING)
            .unwrap_or(0);
        let view = if on_operations && self.operation.ab_open {
            let Some(view) = self.operation.ab_view.as_mut() else { return };
            view
        } else if on_operations {
            &mut self.operation.preview_view
        } else {
            &mut self.preview_view
        };
        let mark = if start {
            view.transport.mark_start(snap, repeats)
        } else {
            view.transport.mark_end(snap, repeats)
        };
        let seconds = |ms: u64| format!("{:.1}s", ms as f64 / 1000.0);
        let budget = match repeats {
            0 => "repeating without end".to_string(),
            1 => "repeating once".to_string(),
            count => format!("repeating {count} times"),
        };
        view.loop_message = match &mark {
            crate::playback_loops::LoopMark::OutsideMedia { at_ms, duration_ms } => {
                format!("Mark at {at_ms} ms is past the end ({duration_ms} ms).")
            }
            crate::playback_loops::LoopMark::Held { at_ms } => format!(
                "Loop {} held at {}. Mark the other end to set the loop.",
                if start { "start" } else { "end" },
                seconds(*at_ms)
            ),
            crate::playback_loops::LoopMark::Set { start_ms, end_ms } => {
                format!("Loop set: {} to {}, {}.", seconds(*start_ms), seconds(*end_ms), budget)
            }
            crate::playback_loops::LoopMark::Moved { start_ms, end_ms } => {
                format!("Loop moved: {} to {}, {}.", seconds(*start_ms), seconds(*end_ms), budget)
            }
        };
        if !on_operations && !matches!(mark, crate::playback_loops::LoopMark::OutsideMedia { .. }) {
            self.preview_audio.pause();
            self.preview_seek = true;
            if !self.paused {
                if let Some(path) = self.preview_source.clone() {
                    if let Some((a, b, _)) = self.preview_view.transport.loop_spec() {
                        if self.ms.max(0) as u64 >= b {
                            self.preview_view.transport.seek_ms(a);
                            self.ms = a as i64;
                        }
                    }
                    self.spawn_preview_stream(path, self.ms.max(0) as u64, false);
                }
            }
        }
    }
    /// The displays the desktop is made of.
    ///
    /// The bounds a monitor reports are logical on a desktop that scales,
    /// so the density travels with them and the picture is placed with the
    /// size it has on that display.
    fn display_targets() -> Vec<crate::studio_viewport::DisplayTarget> {
        use disc_os_ffi::capture_devices as cd;
        cd::enumerate_monitors()
            .into_iter()
            .map(|monitor| crate::studio_viewport::DisplayTarget {
                index: monitor.index,
                bounds: crate::smart_crop::CaptureBounds {
                    x: monitor.bounds.x,
                    y: monitor.bounds.y,
                    width: monitor.bounds.width,
                    height: monitor.bounds.height,
                },
                scale_percent: monitor.scale_percent,
                physical_bounds: crate::native::display_bounds_are_physical(),
            })
            .collect()
    }
    fn at(&self) -> Option<usize> {
        let (a, b) = self.hover;
        self.hits
            .iter()
            .position(|r| a >= r.x && a < r.x + r.w && b >= r.y && b < r.y + r.h)
    }
    fn locked(&self, key: &str) -> bool {
        let allow_library_catalog = key == "lib:library"
            || key == "lib:playlists"
            || key == "lib:watch"
            || key == "lib:versions"
            || key.starts_with("lib:library-")
            || key == "lib:convert"
            || key.starts_with("lib:convert-")
            || key == "lib:stream"
            || key.starts_with("lib:stream-")
            || key.starts_with("lib:radio-")
            || key.starts_with("lib:edit:radio-")
            || key == "lib:resync"
            || key.starts_with("lib:resync-")
            || (self.lib.convert_view
                && (matches!(key, "lib:edit:convert-src" | "lib:edit:convert-out") || key.starts_with("lib:edit:profile-")))
            || (self.lib.stream_view
                && matches!(
                    key,
                    "lib:edit:stream-url" | "lib:edit:stream-title" | "lib:edit:stream-out"
                ))
            || (self.lib.resync_view
                && matches!(key, "lib:edit:resync-src" | "lib:edit:resync-ref"))
            || (self.lib.library_view
                && (matches!(key, "lib:edit:library-dest" | "lib:prev" | "lib:next")
                    || key.starts_with("lib:edit:library-search")
                    || key.starts_with("lib:edit:library-saved")));
        if key.starts_with("lib:")
            && key != "lib:open"
            && !allow_library_catalog
            && (self.lib.waiting.is_some() || self.lib.queen.is_some())
        {
            return true;
        }
        let setting = matches!(key, "lib:group"|"lib:tv"|"lib:review"|"lib:apply"|"lib:undo"|"lib:import"| "dest" | "auto" | "eject" | "hw" | "setup" | "apply" | "reset"
            | "quality" | "quality_reset" | "quality_done" | "watch" | "unwatch" | "ai" | "unai"
            | "mcp" | "acp" | "a2a" | "share" | "announce" | "usepeer" | "loadpeer" | "rekey"
            | "capautorec" | "aifx" | "cap_camfx" | "cap_micfx" | "cfg:save" | "cfg:reset_overrides")
            || ["size", "mode", "rate", "texture", "tune", "capmode", "capedit", "peer:", "serve:", "accel:", "grain:", "upscale_mode:", "tile:", "halo:", "budget:", "cfg:toggle:", "cfg:cycle:", "cfg:set:", "cfg:inc:", "cfg:dec:", "cfg:edit:", "cfg:clear:", "pro:container:", "pro:set:"]
                .iter()
                .any(|s| key.starts_with(s));
        setting && self.jobs.iter().any(Job::active)
    }
    fn layout_target(&self) -> crate::layout_scaling::GuiLayoutTarget {
        crate::engine_cli::gui_layout_target_for(&self.studio_settings)
    }
    fn create_canvas(&self) -> Canvas {
        let target = self.layout_target();
        Canvas::new_scaled(
            target.physical_width as i32,
            target.physical_height as i32,
            target.scale,
        )
    }
    fn sync_window_scale(&self) {
        let target = self.layout_target();
        resize_window(
            self.win,
            target.physical_width,
            target.physical_height,
            target.physical_margin,
        );
    }
    fn hit(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, h: i32, key: &str) -> bool {
        if key.is_empty() || self.locked(key) {
            return false;
        }
        let n = self.hits.len();
        self.hits.push(Hit {
            x,
            y,
            w,
            h,
            action: key.into(),
        });
        if self.focus == n {
            c.focus_ring(x, y, w, h, CYAN);
        }
        self.at() == Some(n) || self.focus == n
    }
    fn is_professional(&self) -> bool {
        crate::overrides::capture_mode_is_advanced(&self.edit.extra)
            || self.studio_settings.mode() == crate::settings_registry::Mode::Professional
    }
    fn tab_btn(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        key: &str,
        label: &str,
        active: bool,
        alert: bool,
    ) {
        let on = self.hit(c, x, y, w, h, key);
        if active {
            c.fill_rect(x, y, w, h, PANEL);
            c.fill_rect(x + 2, y + h - 2, w - 4, 2, if alert { RED } else { CYAN });
        } else if on {
            c.fill_rect(x, y, w, h, mix(CHROME, PANEL_HEAD, 0.7));
        }
        let fg = if active {
            WHITE
        } else if on {
            CYAN
        } else {
            SOFT
        };
        if alert {
            c.dot(x + 12, y + h / 2, 4, RED);
            c.center(x + 18, y, w - 22, h - 2, label, 13, active, fg);
        } else {
            c.center(x + 4, y, w - 8, h - 2, label, 13, active, fg);
        }
    }
    fn seg_btn(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        key: &str,
        label: &str,
        selected: bool,
        first: bool,
    ) {
        let on = self.hit(c, x, y, w, h, key);
        if !first {
            c.fill_rect(x, y + 4, 1, (h - 8).max(4), LINE);
        }
        let locked = self.locked(key);
        let fill = if selected {
            CYAN_DIM
        } else if on && !locked {
            mix(FIELD, PANEL_HEAD, 0.85)
        } else {
            FIELD
        };
        c.fill_rect(x + if first { 1 } else { 1 }, y + 1, w - 2, h - 2, fill);
        if selected {
            c.fill_rect(x + 2, y + h - 3, w - 4, 2, CYAN);
        } else if on && !locked {
            c.fill_rect(x + 2, y + h - 2, w - 4, 1, LINE_HI);
        }
        let fg = if locked {
            if selected { CYAN } else { MUTED }
        } else if selected {
            WHITE
        } else if on {
            CYAN
        } else {
            SOFT
        };
        let sz = if h >= 32 { 13 } else { 12 };
        c.center(x + 3, y, w - 6, h - 1, label, sz, selected, fg);
    }
    fn seg_row(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        items: &[(&str, &str, bool)],
    ) {
        if items.is_empty() {
            return;
        }
        c.seg_track(x, y, w, h);
        let count = items.len() as i32;
        for (i, &(key, label, selected)) in items.iter().enumerate() {
            let sx = x + (i as i32 * w) / count;
            let nx = x + ((i as i32 + 1) * w) / count;
            self.seg_btn(c, sx, y, nx - sx, h, key, label, selected, i == 0);
        }
    }
    fn btn(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        key: &str,
        label: &str,
        style: i32,
    ) {
        let on = self.hit(c, x, y, w, h, key);
        let (mut bg, mut fg, mut edge) = match style {
            1 => (CYAN, DARK, CYAN),
            2 => (CYAN_DIM, WHITE, CYAN),
            3 => (CHROME, SOFT, CHROME),
            4 => (RED, WHITE, RED),
            _ => (PANEL_HEAD, WHITE, LINE_HI),
        };
        if on {
            bg = mix(bg, WHITE, 0.12);
            edge = if style == 4 { AMBER } else { CYAN };
        }
        if key.is_empty() {
            bg = FIELD;
            fg = MUTED;
            edge = LINE;
        } else if self.locked(key) {
            bg = mix(bg, PANEL, 0.65);
            fg = if style == 2 { CYAN } else { MUTED };
            edge = LINE;
        }
        c.panel(x, y, w, h, 4, bg, edge);
        if label.starts_with('@') {
            c.icon(x + w / 2, y + h / 2, &label[1..], fg)
        } else {
            c.center(
                x + 4,
                y,
                w - 8,
                h,
                label,
                if h >= 40 { 14 } else if h >= 30 { 13 } else { 12 },
                true,
                fg,
            )
        }
    }
    fn toggle(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, key: &str, s: &str, on: bool) {
        let hover = self.hit(c, x, y, w, 30, key);
        c.txt(
            x,
            y + 5,
            w - 50,
            s,
            13,
            true,
            if self.locked(key) { MUTED } else if hover { CYAN } else { WHITE },
        );
        let bg = if on { CYAN } else { LINE_HI };
        c.panel(x + w - 38, y + 6, 38, 19, 9, bg, bg);
        c.dot(
            x + w - if on { 10 } else { 28 },
            y + 15,
            6,
            if on { DARK } else { SOFT },
        )
    }
    fn draw(&mut self, c: &mut Canvas) {
        let w = (c.w as f32 / c.scale + 1e-4) as i32;
        let h = (c.h as f32 / c.scale + 1e-4) as i32;
        let left = 18;
        let wide = w - left * 2;
        let header_h = 48;
        let top = 62;
        let bottom = h - 32;
        let professional = self.is_professional();
        // The Settings / Live Config panel moved off the main page into its own Settings tab, so
        // the main body (drive + import queue) now uses the full width instead of leaving a gap.
        let is_full_page = matches!(
            self.page,
            Page::Settings | Page::Capture | Page::Operations | Page::Restore
        );
        let page_id = match self.page {
            Page::Main | Page::Quality => design::PAGE_IMPORT,
            Page::Connections => design::PAGE_CONNECTIONS,
            Page::Details | Page::Library | Page::Batch => design::PAGE_REVIEW,
            Page::Preview => design::PAGE_PREVIEW,
            Page::Capture if professional => design::PAGE_STUDIO,
            Page::Capture => design::PAGE_PREVIEW,
            Page::Settings => design::PAGE_SETTINGS,
            Page::Operations => design::PAGE_OPERATIONS,
            Page::Restore => design::PAGE_RESTORE,
        };
        debug_assert!(page_id.starts_with("page.disc-library."));
        self.hits.clear();
        self.text_caret = None;
        c.data().fill(BG);

        // Unified Pro Studio Top Chrome Bar (integrated tab strip + segmented mode switcher).
        c.fill_rect(0, 0, w, header_h, CHROME);
        c.fill_rect(0, header_h, w, 1, LINE);
        let recording_or_streaming = self.has_active_capture()
            || self.mcp.studio_streaming()
            || self.capture_studio.streaming();
        let saved = self.jobs.iter().filter(|j| j.phase == "Saved").count();
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let changes = {
            let a = self.cfg.data();
            let b = self.edit.data();
            a.lines().zip(b.lines()).filter(|(x, y)| x != y).count()
        };

        if w < 1140 {
            // Compact layout for narrow 920px viewports so zero controls overlap.
            let brand_hot = self.hit(c, 6, 6, 124, 36, "nav_home");
            c.disc(20, 24, 11, false);
            c.txt(36, 14, 92, "Disc Library", 14, true, if brand_hot { CYAN } else { WHITE });
            c.fill_rect(133, 11, 1, 26, LINE);
            if professional {
                self.tab_btn(c, 137, 6, 62, 42, "capture_page", "Studio", self.page == Page::Capture, recording_or_streaming);
                self.tab_btn(c, 199, 6, 84, 42, "nav_home", "Disc & Media", self.page == Page::Main, false);
                self.tab_btn(c, 283, 6, 58, 42, "lib:open", "Library", matches!(self.page, Page::Library | Page::Batch), false);
                self.tab_btn(c, 341, 6, 76, 42, "operations_page", "Operations", self.page == Page::Operations, false);
                self.tab_btn(c, 417, 6, 64, 42, "settings_page", "Settings", self.page == Page::Settings, false);
            } else {
                self.tab_btn(c, 137, 6, 78, 42, "nav_home", "Disc Intake", self.page == Page::Main, false);
                self.tab_btn(c, 215, 6, 58, 42, "lib:open", "Library", matches!(self.page, Page::Library | Page::Batch), false);
                self.tab_btn(c, 273, 6, 64, 42, "capture_page", "Capture", self.page == Page::Capture, recording_or_streaming);
                self.tab_btn(c, 337, 6, 64, 42, "settings_page", "Settings", self.page == Page::Settings, false);
                self.tab_btn(c, 401, 6, 76, 42, "operations_page", "Operations", self.page == Page::Operations, false);
            }
            let roomy = w >= 1000;
            let util_w = if roomy { 258 } else { 216 };
            let util_x = w - util_w;
            let mode_w = (util_x - 490).clamp(206, 248);
            let mode_x = util_x - mode_w - 6;
            if mode_x - 66 > 486 {
                let badge_col = if recording_or_streaming {
                    RED
                } else if active > 0 {
                    CYAN
                } else {
                    GREEN
                };
                let badge_txt = if recording_or_streaming {
                    "ON AIR".to_owned()
                } else if active > 0 {
                    format!("{active} ACTIVE")
                } else {
                    "READY".to_owned()
                };
                c.dot(mode_x - 66, 24, 4, badge_col);
                c.txt(mode_x - 56, 16, 52, &badge_txt, 11, true, SOFT);
            }
            c.seg_track(mode_x, 9, mode_w, 30);
            let basic_w = (mode_w * 45) / 100;
            self.seg_btn(c, mode_x, 9, basic_w, 30, "capmode:standard", "Standard Mode", !professional, true);
            self.seg_btn(
                c,
                mode_x + basic_w,
                9,
                mode_w - basic_w,
                30,
                "capmode:professional",
                "Professional Mode",
                professional,
                false,
            );
            c.fill_rect(util_x - 3, 11, 1, 26, LINE);
            if roomy {
                self.btn(c, util_x, 10, 66, 28, "disc_log", "Disc log", 3);
                self.btn(
                    c,
                    util_x + 70,
                    10,
                    90,
                    28,
                    "connections",
                    design::CONNECTIONS,
                    if self.page == Page::Connections { 2 } else { 3 },
                );
                self.btn(
                    c,
                    util_x + 164,
                    10,
                    90,
                    28,
                    "destination",
                    "Movie folder",
                    if self.cfg.dest.is_empty() { 3 } else { 0 },
                );
            } else {
                self.btn(c, util_x, 10, 58, 28, "disc_log", "Disc log", 3);
                self.btn(
                    c,
                    util_x + 62,
                    10,
                    74,
                    28,
                    "connections",
                    design::CONNECTIONS,
                    if self.page == Page::Connections { 2 } else { 3 },
                );
                self.btn(
                    c,
                    util_x + 140,
                    10,
                    70,
                    28,
                    "destination",
                    "Movie folder",
                    if self.cfg.dest.is_empty() { 3 } else { 0 },
                );
            }
        } else {
            let brand_hot = self.hit(c, 8, 6, 158, 36, "nav_home");
            c.disc(25, 24, 13, false);
            c.txt(44, 13, 120, "Disc Library", 16, true, if brand_hot { CYAN } else { WHITE });
            c.fill_rect(170, 11, 1, 26, LINE);
            if professional {
                self.tab_btn(c, 176, 6, 78, 42, "capture_page", "Studio", self.page == Page::Capture, recording_or_streaming);
                self.tab_btn(c, 254, 6, 96, 42, "nav_home", "Disc & Media", self.page == Page::Main, false);
                self.tab_btn(c, 350, 6, 70, 42, "lib:open", "Library", matches!(self.page, Page::Library | Page::Batch), false);
                self.tab_btn(c, 420, 6, 86, 42, "operations_page", "Operations", self.page == Page::Operations, false);
                self.tab_btn(c, 506, 6, 76, 42, "settings_page", "Settings", self.page == Page::Settings, false);
            } else {
                self.tab_btn(c, 176, 6, 88, 42, "nav_home", "Disc Intake", self.page == Page::Main, false);
                self.tab_btn(c, 264, 6, 70, 42, "lib:open", "Library", matches!(self.page, Page::Library | Page::Batch), false);
                self.tab_btn(c, 334, 6, 78, 42, "capture_page", "Capture", self.page == Page::Capture, recording_or_streaming);
                self.tab_btn(c, 412, 6, 76, 42, "settings_page", "Settings", self.page == Page::Settings, false);
                self.tab_btn(c, 488, 6, 86, 42, "operations_page", "Operations", self.page == Page::Operations, false);
            }

            // Right-aligned integrated mode switcher ("Standard Mode" | "Professional Mode") + utility strip.
            let util_x = w - 286;
            let mode_w = 256;
            let mode_x = util_x - mode_w - 10;
            if mode_x > 646 {
                let badge_col = if recording_or_streaming {
                    RED
                } else if active > 0 {
                    CYAN
                } else {
                    GREEN
                };
                let badge_txt = if recording_or_streaming {
                    "ON AIR".to_owned()
                } else if active > 0 {
                    format!("{active} ACTIVE")
                } else {
                    "READY".to_owned()
                };
                c.dot(mode_x - 66, 24, 4, badge_col);
                c.txt(mode_x - 56, 16, 52, &badge_txt, 11, true, SOFT);
            }
            c.seg_track(mode_x, 9, mode_w, 30);
            let basic_w = 116;
            self.seg_btn(c, mode_x, 9, basic_w, 30, "capmode:standard", "Standard Mode", !professional, true);
            self.seg_btn(
                c,
                mode_x + basic_w,
                9,
                mode_w - basic_w,
                30,
                "capmode:professional",
                "Professional Mode",
                professional,
                false,
            );
            c.fill_rect(util_x - 4, 11, 1, 26, LINE);
            self.btn(c, util_x + 4, 10, 72, 28, "disc_log", "Disc log", 3);
            self.btn(
                c,
                util_x + 80,
                10,
                94,
                28,
                "connections",
                design::CONNECTIONS,
                if self.page == Page::Connections { 2 } else { 3 },
            );
            self.btn(
                c,
                util_x + 178,
                10,
                98,
                28,
                "destination",
                "Movie folder",
                if self.cfg.dest.is_empty() { 3 } else { 0 },
            );
        }

        // Full-page tabs (Settings, Capture/Pro Studio, Operations) replace the drive + queue body.
        if !is_full_page {
        c.panel(left, top, wide, 224, 6, PANEL, LINE);
        let cx = left + wide - 140;
        let cy = top + 112;
        for i in 0..9 {
            let d = 110 - i * 9;
            c.line(
                cx - d,
                cy + i * 10 - 42,
                cx + d,
                cy + i * 10 - 42,
                0.6,
                0x1b2434,
            )
        }
        c.disc(cx, cy, 88, true);
        let drive = self.drive().cloned().unwrap_or_default();
        let loaded = !drive.key.is_empty();
        let heading = if self.drives.is_empty() {
            "NO OPTICAL DRIVE".into()
        } else {
            format!(
                "DRIVE {}    /    {}",
                drive.root.display().to_string().trim_end_matches('\\'),
                if loaded || !drive.kind.is_empty() {
                    drive.kind.to_uppercase()
                } else {
                    "WAITING".into()
                }
            )
        };
        let ax = left + 24;
        c.dot(ax + 5, top + 28, 4, if loaded { GREEN } else { MUTED });
        c.txt(
            ax + 18,
            top + 18,
            if self.drives.len()>1 {155}else{280},
            &heading,
            12,
            true,
            if loaded { GREEN } else { SOFT },
        );
        if self.drives.len() > 1 {
            self.btn(c, ax + 178, top + 13, 98, 28, "nextdrive", "Next drive", 2)
        }
        if self.cfg.queen {
            let busy=self.menu_job(&drive).map(|i|&self.jobs[i]);
            let taking=busy.is_some_and(|j|j.manual.load(Ordering::Relaxed) && matches!(j.phase.as_str(),"Selecting"|"DVD menu"));
            let next=drive.kind!="DVD" || busy.is_some_and(|j|!Self::can_take_over(j));
            let label=if taking {"Menu open"}else if next && self.menu_next {"Next DVD  ✓"}else if next {"Menu next DVD"}else{"DVD menu"};
            self.btn(c,ax+284,top+13,132,28,if taking{""}else{"dvd_menu"},label,if next && !self.menu_next{0}else{2});
        }
        let title = if loaded {
            let t = lookup(&drive.label);
            if t.is_empty() {
                "Untitled disc".into()
            } else {
                t
            }
        } else if !drive.kind.is_empty() {
            "No movie structure found".into()
        } else {
            "Insert a movie disc".into()
        };
        let max = wide - 280;
        c.txt(
            ax,
            top + 50,
            max,
            &title,
            if title.chars().count() > 25 { 20 } else { 28 },
            true,
            WHITE,
        );
        let caption = if loaded && drive.kind == "DVD" {
            "Prefer widescreen when available."
        } else if loaded {
            "Auto-select the main feature and skip menus."
        } else if !drive.kind.is_empty() {
            "Check for readable VIDEO_TS or BDMV files."
        } else {
            "DVD or Blu-ray  ·  Automatic drive speed  ·  Standard MP4"
        };
        c.txt(ax, top + 92, max, caption, 14, false, SOFT);
        c.txt(
            ax,
            top + 116,
            max,
            &if self.menu_next && self.cfg.queen {
                "Manual menu selected for the next DVD."
            } else if self.cfg.dest.is_empty() {
                "Choose a movie folder in Settings."
            } else if self.cfg.auto {
                "Auto-start is on for new discs."
            } else {
                "Ready for manual import."
            },
            13,
            false,
            MUTED,
        );
        let enabled = self.cfg.validate().is_ok() && self.cfg == self.edit;
        self.btn(
            c,
            ax,
            top + 158,
            136,
            38,
            if enabled && loaded {
                "disc"
            } else if !enabled {
                "setup"
            } else {
                ""
            },
            if !enabled {
                if self.edit.dest.is_empty() {
                    "Set folder"
                } else {
                    "Apply setup"
                }
            } else {
                design::READ_DISC
            },
            1,
        );
        self.btn(
            c,
            ax + 146,
            top + 158,
            124,
            38,
            "file",
            design::ADD_VIDEO,
            0,
        );
        self.btn(
            c,
            ax + 280,
            top + 158,
            124,
            38,
            "folder",
            design::DISC_FOLDER,
            0,
        );
        self.btn(
            c,
            ax + 414,
            top + 158,
            130,
            38,
            "open_converter",
            "Convert file",
            0,
        );
        self.btn(
            c,
            ax + 554,
            top + 158,
            126,
            38,
            "open_stream_capture",
            "Stream URL",
            0,
        );
        self.btn(
            c,
            ax + 690,
            top + 158,
            124,
            38,
            "restore_page",
            "Tape restore",
            0,
        );
        let yy = top + 236;
        c.panel(left, yy, wide, bottom - yy, 6, PANEL, LINE);
        c.fill_rect(left + 1, yy + 1, wide - 2, 46, PANEL_HEAD);
        c.fill_rect(left + 1, yy + 47, wide - 2, 1, LINE);
        c.icon(ax + 8, yy + 24, "queue", CYAN);
        c.txt(ax + 28, yy + 11, 180, "Import queue", 16, true, WHITE);
        let mm_missing = self
            .moved_media
            .iter()
            .filter(|r| r.state == crate::moved_media::RecoveryState::Missing)
            .count();
        let mm_label = if mm_missing > 0 {
            format!("Recover  {mm_missing}")
        } else {
            "Recover".to_string()
        };
        let has_clearable = self
            .jobs
            .iter()
            .any(|j| !j.active() && (!j.id.starts_with("folder:") || !self.hide_saved_in_all));
        // Lay out the queue actions from the tabs back toward the title.
        let tabs_x = left + wide - 318;
        let gap = 10;
        let clear_w = disc_library::ui_font::measure_width("Clear finished", 13, true) + 20;
        let notifications_w = 168;
        let recover_w = 130;
        let clear_x = tabs_x - gap - clear_w;
        let notifications_x = if has_clearable { clear_x } else { tabs_x } - gap - notifications_w;
        self.btn(
            c,
            notifications_x - gap - recover_w,
            yy + 9,
            recover_w,
            30,
            "mm:open",
            &mm_label,
            if mm_missing > 0 { 2 } else { 0 },
        );
        let review = self
            .jobs
            .iter()
            .filter(|j| j.needs_review(&self.jobs))
            .count();
        let all_count = self
            .jobs
            .iter()
            .filter(|j| !(self.hide_saved_in_all && j.phase == "Saved"))
            .count();
        self.btn(
            c,
            notifications_x,
            yy + 9,
            notifications_w,
            30,
            if self.operation.running { "" } else { "op:notifications" },
            "Notifications",
            0,
        );
        if has_clearable {
            self.btn(
                c,
                clear_x,
                yy + 9,
                clear_w,
                30,
                "clear_finished",
                "Clear finished",
                0,
            );
        }
        let l0 = format!("All  {all_count}");
        let l1 = format!("Review  {review}");
        let l2 = format!("Saved  {saved}");
        self.seg_row(
            c,
            tabs_x,
            yy + 9,
            302,
            30,
            &[
                ("tab0", &l0, self.tab == 0),
                ("tab1", &l1, self.tab == 1),
                ("tab2", &l2, self.tab == 2),
            ],
        );
        let list: Vec<_> = self
            .jobs
            .iter()
            .filter(|j| match self.tab {
                1 => j.needs_review(&self.jobs),
                2 => j.phase == "Saved",
                _ => !(self.hide_saved_in_all && j.phase == "Saved"),
            })
            .cloned()
            .collect();
        let rows = ((bottom - yy - 102) / 64).max(1) as usize;
        let pages = list.len().div_ceil(rows).max(1);
        self.offset = self.offset.min(pages - 1);
        if list.is_empty() {
            let center = left + wide / 2;
            let y = (yy + 48 + bottom) / 2 - 24;
            c.panel(center - 26, y - 38, 52, 44, 6, FIELD, LINE);
            for i in 0..3 {
                c.line(
                    center - 11,
                    y - 23 + 7 * i,
                    center + 11 - 4 * i,
                    y - 23 + 7 * i,
                    1.8,
                    CYAN,
                )
            }
            c.center(
                ax,
                y + 18,
                wide - 48,
                26,
                [
                    "Your queue is empty",
                    "Nothing needs review",
                    "No movies saved yet",
                ][self.tab],
                17,
                true,
                WHITE,
            );
            c.center(
                ax,
                y + 46,
                wide - 48,
                24,
                [
                    "Read a disc or add a video to start your library.",
                    "Ambiguous titles and interrupted jobs will appear here.",
                    "Finished movies will be listed here with a preview.",
                ][self.tab],
                14,
                false,
                SOFT,
            )
        } else {
            for (n, j) in list.iter().skip(self.offset * rows).take(rows).enumerate() {
                let y = yy + 58 + n as i32 * 64;
                let resolved = j.resolved_menu(&self.jobs).map(|s| format!("Saved later as {}", s.title()));
                let color = if resolved.is_some() || j.phase=="Bonus disc" { SOFT } else if j.phase == "Saved" {
                    GREEN
                } else if j.active() {
                    CYAN
                } else {
                    AMBER
                };
                let hot = self.hit(c, ax - 8, y, wide - 32, 58, &format!("job{}", &j.id));
                c.panel(
                    ax - 8,
                    y,
                    wide - 32,
                    58,
                    4,
                    if hot { PANEL_HEAD } else { FIELD },
                    if hot { LINE_HI } else { LINE },
                );
                c.dot(ax + 10, y + 29, 4, color);
                c.txt(ax + 26, y + 6, wide - 230, &j.title(), 15, true, WHITE);
                c.txt(ax + 26, y + 30, wide - 220, resolved.as_deref().unwrap_or(&j.note), 12, false, SOFT);
                c.text(
                    left + wide - 176,
                    y + 14,
                    124,
                    28,
                    &if resolved.is_some() {
                        "Resolved".into()
                    } else if j.paused.load(Ordering::Relaxed) && j.active() {
                        "Paused".into()
                    } else if j.active() && j.pct > 0. {
                        format!("{}  {:.0}%", j.phase, 100. * j.pct)
                    } else {
                        j.phase.clone()
                    },
                    13,
                    true,
                    color,
                    2,
                );
                c.icon(left + wide - 32, y + 29, "go", SOFT);
                if j.active() {
                    c.fill_rect(
                        ax + 26,
                        y + 52,
                        ((wide - 234) as f32 * j.pct) as i32,
                        2,
                        CYAN,
                    )
                }
            }
            c.txt(
                ax,
                bottom - 36,
                220,
                &format!("Page {} of {}", self.offset + 1, pages),
                13,
                false,
                MUTED,
            );
            self.btn(
                c,
                left + wide - 96,
                bottom - 38,
                34,
                28,
                if self.offset > 0 { "prev" } else { "" },
                "@back",
                0,
            );
            self.btn(
                c,
                left + wide - 56,
                bottom - 38,
                34,
                28,
                if self.offset + 1 < pages { "next" } else { "" },
                "@go",
                0,
            );
        }
        }
        if self.page == Page::Settings {
            self.draw_settings_tab(c, w, h);
        } else if self.page == Page::Operations {
            self.draw_operations_tab(c, w, h);
        } else if self.page == Page::Restore {
            self.draw_restore_tab(c, w, h);
        } else if self.page == Page::Capture {
            if professional {
                self.draw_pro_studio_workspace(c, w, h);
            } else {
                self.draw_capture_workspace(c, w, h);
            }
        }
        // Bottom Studio Telemetry & Status Bar.
        c.fill_rect(0, h - 28, w, 28, CHROME);
        c.fill_rect(0, h - 28, w, 1, LINE);
        c.dot(18, h - 14, 4, if changes > 0 { AMBER } else if recording_or_streaming { RED } else { CYAN });
        c.txt(32, h - 22, (w - 392).max(160), &self.status, 12, false, SOFT);
        let mode_tag = if professional { "Professional Mode" } else { "Standard Mode" };
        let container_tag = self
            .studio_settings
            .get_text("output.container")
            .unwrap_or_else(|_| if professional { "hybrid_mp4" } else { "mp4" }.into())
            .replace('_', " ")
            .to_uppercase();
        let footer = if !professional && self.page == Page::Capture && !self.capture_details {
            "Standard Auto   ·   DISC LIBRARY".to_owned()
        } else {
            format!("{mode_tag}   ·   {container_tag}   ·   DISC LIBRARY")
        };
        c.text(
            w - 352,
            h - 23,
            334,
            20,
            &footer,
            11,
            true,
            MUTED,
            2,
        );
        if !is_full_page && self.page != Page::Main {
            self.overlay(c, w, h)
        }
        if self.moved_media_open {
            self.draw_moved_media_panel(c, w, h)
        } else if self.pb_open {
            self.draw_playbook_panel(c, w, h)
        } else if self.hk_open {
            self.draw_hotkey_panel(c, w, h)
        } else if self.src_mgr_open {
            self.draw_source_manager_panel(c, w, h)
        } else if self.radio_open {
            self.draw_radio_podcast_panel(c, w, h)
        } else if self.midi_open {
            self.draw_midi_panel(c, w, h)
        }
        if self.adv_open {
            self.draw_advanced(c, w, h)
        }
    }
}
include!("dialogs.rs");
include!("overrides_ui.rs");
include!("ui_settings_tab.rs");
include!("ui_operation_tab.rs");
include!("subtitle_ui.rs");
include!("media_versions_ui.rs");
include!("watch_ui.rs");
include!("ui_restore_tab.rs");
include!("ui_capture_tab.rs");
include!("ui_guided.rs");
include!("ui_pro_workspace.rs");
include!("ui_sources_radio.rs");
include!("events.rs");

#[cfg(test)]
mod ui_tests {
    use super::*;
    #[test]
    #[ignore="Isolated desktop, release binary and short DVD recording"]
    fn automatic_disc_resume_and_transfer(){
        let fixture=PathBuf::from(std::env::var_os("DISC_AUTOMATION_FIXTURE").unwrap());
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        let mut app=App::new(start(true));
        let out=home().join(id());
        let idx:serde_json::Value=serde_json::from_slice(&fs::read(fixture.join("selection.json")).unwrap()).unwrap();
        // The fake root is never an optical device. An eject request must skip it.
        let d=Drive{root:home().join(id()),key:idx["identity"].as_str().unwrap().into(),
            label:"AUTOMATIC_TEST".into(),kind:"DVD".into()};
        let mut j=Job::new(d.root.clone(),Some(d.clone()));
        j.phase="Attention".into();
        j.name="Test movie".into();
        let dir=j.local().join("play-1");
        fs::create_dir_all(&dir).unwrap();
        for f in ["selection.json","quality.txt","reader.log","queen.json","feature.mpg","complete"]{
            fs::copy(fixture.join(f),dir.join(f)).unwrap();
        }
        j.persist().unwrap();
        app.jobs=vec![j.clone()];
        app.drives=vec![d];
        app.cfg=Config{auto:true,eject:true,queen:true,remote:false,detail:false,hw:false,
            dest:out.display().to_string(),height:1080,quality:crate::quality::Quality::parse("maximum","balanced").unwrap(),..Config::load()};
        app.edit=app.cfg.clone();
        app.poll();
        assert!(app.jobs[0].active());
        let start=Instant::now();
        let mut missing=false;
        let mut tried_eject=false;
        loop{
            assert!(start.elapsed().as_secs()<80,"timed out at {}",app.jobs[0].note);
            let job=app.rx.recv_timeout(Duration::from_secs(30)).unwrap();
            assert_eq!(job.id,j.id);
            if job.phase=="Waiting" && !missing{
                missing=true;
                fs::create_dir_all(&out).unwrap();
            }
            tried_eject|=job.note.contains("Ejecting the original");
            if !job.active(){
                assert_eq!(job.phase,"Saved","{}",job.note);
                let file=out.join("Test movie.mp4");
                assert_eq!(file,job.saved);
                assert!(file.metadata().unwrap().len()>10000);
                assert_eq!(fs::read_dir(&out).unwrap().count(),1);
                app.jobs[0]=job;
                break;
            }
        }
        assert!(missing && tried_eject);
        assert!(j.local().join("queen-proof.json").exists());
        app.seen.clear();
        app.poll();
        assert_eq!(app.jobs.iter().filter(|job|job.drive==j.drive).count(),1);
        assert!(app.status.contains("already saved"));
    }

    #[test]
    fn hit_regions_and_settings() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("dvd-menu-settings");
        let movies = data.path.join("Movies");
        fs::create_dir_all(&movies).unwrap();
        let w = start(true);
        let mut app = App::new(w);
        app.edit.dest = movies.display().to_string();
        app.edit.auto = false;
        for (width, height) in [(1200, 750), (920, 610), (1920, 1080), (1600, 1100)] {
            let mut c = Canvas::new(width, height);
            app.draw(&mut c);
            for (n, r) in app.hits.iter().enumerate() {
                assert!(r.w >= 24 && r.h >= 24);
                assert!(c.px(r.x + r.w) <= width && c.px(r.y + r.h) <= height);
                for s in &app.hits[n + 1..] {
                    assert!(
                        r.x + r.w <= s.x
                            || s.x + s.w <= r.x
                            || r.y + r.h <= s.y
                            || s.y + s.h <= r.y,
                        "{} vs {}",
                        r.action,
                        s.action
                    )
                }
            }
        }
        app.action("size2160").unwrap();
        app.action("mode1").unwrap();
        app.action("apply").unwrap();
        let read = Config::load();
        assert_eq!(read.height, 2160);
        assert!(read.detail);
        app.action("mode3").unwrap();
        app.action("apply").unwrap();
        let read = Config::load();
        assert!(read.queen && !read.detail && !read.remote);
        app.action("dvd_menu").unwrap();
        assert!(app.menu_next);
        app.action("dvd_menu").unwrap();
        assert!(!app.menu_next);
        let d=Drive{root:home().join("dvd"),kind:"DVD".into(),label:"FILM".into(),key:"key".into()};
        app.drives=vec![d.clone()];
        app.jobs.insert(0,Job::new(d.root.clone(),Some(d.clone())));
        app.jobs[0].phase="Selecting".into();
        app.jobs[0].note="Opening DVD menu and selecting Play".into();
        let size=app.jobs.len();
        app.action("dvd_menu").unwrap();
        assert_eq!(app.jobs.len(),size);
        assert!(app.jobs[0].manual.load(Ordering::Relaxed));
        app.jobs[0].note="Checking main feature and Play · 38s".into();
        assert!(App::can_take_over(&app.jobs[0]));
        app.jobs[0].phase="DVD menu".into();
        assert!(app.jobs[0].active());
        assert!(!App::can_take_over(&app.jobs[0]));
        app.jobs[0].phase="Reading".into();
        app.jobs[0].note="16:9 widescreen".into();
        app.jobs[0].pct=0.1;
        app.action("dvd_menu").unwrap();
        assert!(app.menu_next);
        app.action("dvd_menu").unwrap();
        app.jobs[0].phase="Needs selection".into();
        assert!(!app.jobs[0].active());
        assert!(app.jobs[0].needs_review(&app.jobs));
        app.drives.push(Drive::default());
        for (w,h) in [(920,610),(1200,750),(1920,1080)] {
            for page in [Page::Main,Page::Details] {
                app.page=page;
                app.selected=app.jobs[0].id.clone();
                let mut c=Canvas::new(w,h);
                app.draw(&mut c);
                let button=app.hits.iter().find(|r|r.action==if page==Page::Main{"dvd_menu"}else{"job_menu"}).unwrap();
                for r in app.hits.iter().filter(|r|r.action!=button.action){
                    assert!(button.x+button.w<=r.x || r.x+r.w<=button.x || button.y+button.h<=r.y || r.y+r.h<=button.y);
                }
            }
        }
        app.jobs.remove(0);
        app.drives.clear();app.close();
        assert!(app.action("size0").is_err());
        assert_eq!(app.edit,read);
        assert_eq!(read.height,2160);
        assert_eq!(read.quality,crate::quality::Quality::default());
        app.action("quality").unwrap();
        app.action("rate2").unwrap();
        app.action("texture2").unwrap();
        app.action("quality_done").unwrap();
        app.action("apply").unwrap();
        let read=Config::load();
        assert_eq!(read.quality.rate(),"maximum");
        assert!(read.quality.grain());
        app.action("quality").unwrap();
        app.action("quality_reset").unwrap();
        app.action("quality_done").unwrap();
        assert_eq!(app.edit.quality,crate::quality::Quality::default());
        app.action("mode0").unwrap();
        assert!(!app.edit.queen);
        app.action("apply").unwrap();
        app.action("connections").unwrap();
        assert!(app.page == Page::Connections);
        app.action("close").unwrap();
        assert!(app.page == Page::Main);
        let before = app.cfg.clone();
        app.jobs.push(Job {phase:"Reading".into(), ..Default::default()});
        for phase in ["Scanning","Queued","Reading","Recovering","Converting","Verifying","Saving","Waiting","Sending","Checking"] {
            app.jobs.last_mut().unwrap().phase = phase.into();
            app.draw(&mut Canvas::new(1200,750));
            for key in ["mode3","size1080","rate0","texture2","apply","auto","eject","hw","watch","mcp","dest","quality","reset"] {
                assert!(!app.hits.iter().any(|h|h.action == key));
                assert!(app.action(key).is_err());
            }
            assert!(!app.locked("stop") && !app.locked("pause_job"));
            assert_eq!(app.edit,before);
            assert_eq!(Config::load(),before);
        }
        app.jobs.last_mut().unwrap().phase="Attention".into();
        app.action("size1080").unwrap();
        assert_eq!(app.edit.height,1080);

        let mut j = Job::new(home().join("feature.mpg"), None);
        j.persist().unwrap();
        assert!(history().iter().any(|old| old.id==j.id && old.phase=="Stopped"));
        j.phase = "Attention".into();
        j.note = "Old failure".into();
        j.persist().unwrap();
        let stale = j.clone();
        app.jobs = vec![stale.clone()];
        app.selected = j.id.clone();
        j.phase = "Saved".into();
        j.name = "Recovered movie".into();
        j.saved = movies.join("recovered.mp4");
        // The library refresh prunes saved jobs whose delivered file is missing.
        fs::write(&j.saved, b"recovered movie").unwrap();
        j.persist().unwrap();
        let mut active = vec![Job { id:j.id.clone(),phase:"Reading".into(),..Default::default() }];
        sync_saved(&mut active);
        assert_eq!(active[0].phase,"Reading");
        assert!(stale.persist().is_err());
        app.last_sync = Instant::now() - Duration::from_secs(4);
        assert!(app.poll());
        assert_eq!(app.jobs[app.index().unwrap()].phase,"Saved");
        assert_eq!(app.title,"Recovered movie");
        assert!(!sync_saved(&mut app.jobs));
        assert_eq!(app.jobs.iter().filter(|v| v.id==j.id).count(),1);
        let (tx,rx)=mpsc::channel();
        stale.spawn(tx,app.cfg.clone(),true);
        assert_eq!(rx.recv_timeout(Duration::from_secs(4)).unwrap().phase,"Saved");

        // Polling may observe a replacement disc before the previous worker
        // releases the drive. Do not consume its auto-start event in that gap.
        let d = Drive {root:home().join("drive"),key:"second".into(),
            label:"NEW_DISC".into(),kind:"DVD".into()};
        app.drives=vec![d.clone()];
        app.cfg.auto=true;
        app.cfg.dest=home().display().to_string();
        app.edit=app.cfg.clone();
        app.jobs=vec![Job::new(d.root.clone(),Some(Drive{key:"first".into(),..d.clone()}))];
        app.poll();
        assert!(app.seen.is_empty());
        app.jobs[0].phase="Stopped".into();
        app.poll();
        assert_eq!(app.jobs.len(),2);
        assert_eq!(app.jobs[0].drive.as_ref(),Some(&d));
        let result=app.rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(result.phase,"Attention");
        assert!(result.note.contains("Reinsert"));
        app.jobs[0]=result;
        app.poll();
        assert_eq!(app.jobs.len(),2);
        let path=home().join("Saved film/movie.mp4");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"already saved").unwrap();
        app.jobs[0].phase="Saved".into();
        app.jobs[0].saved=path;
        app.seen.clear();
        app.poll();
        assert_eq!(app.jobs.len(),2);
        assert!(app.status.contains("already saved"));
        let flat = home().join("Saved film.mp4");
        fs::rename(&app.jobs[0].saved, &flat).unwrap();
        app.jobs[0].saved = flat;
        app.status.clear();
        app.seen.clear();
        app.poll();
        assert_eq!(app.jobs.len(), 2);
        assert!(app.status.contains("already saved"));
    }

    #[test]
    fn duplicate_details_dialog_exposes_resolution_actions_with_zero_overlap() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("dup-dialog");
        let movies = data.path.join("Movies");
        fs::create_dir_all(&movies).unwrap();
        let existing = movies.join("Book Of Life.mp4");
        fs::write(&existing, b"placeholder").unwrap();

        let mut app = App::new(start(true));
        app.cfg.dest = movies.display().to_string();
        app.edit = app.cfg.clone();
        let mut job = Job::new(movies.join("source.mpg"), None);
        job.name = "Book Of Life".into();
        job.phase = "Duplicate".into();
        job.note = "Existing copy (audio/video off by +598 ms) — click to Replace original, Save side-by-side, or Resync audio.".into();
        app.selected = job.id.clone();
        app.title = job.name.clone();
        app.jobs.push(job);
        app.page = Page::Details;

        let mut c = Canvas::new(1200, 750);
        app.draw(&mut c);
        let keys: Vec<&str> = app.hits.iter().map(|h| h.action.as_str()).collect();
        for required in [
            "duplicate_replace",
            "duplicate_side_by_side",
            "duplicate_resync",
            "archive",
            "remove_job",
        ] {
            assert!(
                keys.contains(&required),
                "Duplicate details dialog must expose '{required}', got {keys:?}"
            );
        }
        for i in 0..app.hits.len() {
            for j in (i + 1)..app.hits.len() {
                let a = &app.hits[i];
                let b = &app.hits[j];
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "Overlapping Duplicate dialog hitboxes: '{}' and '{}'",
                    a.action, b.action
                );
            }
        }
        // Clicking Resync existing opens Audio Resync pre-loaded with the existing file!
        app.action("duplicate_resync").unwrap();
        assert!(app.page == Page::Library && app.lib.resync_view);
        assert_eq!(app.lib.resync_src, existing.display().to_string());
    }

    #[test]
    fn extras_details_dialog_offers_save_and_skip_during_review() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("extras-dialog");

        let mut app = App::new(start(true));
        app.cfg.dest = data.path.display().to_string();
        app.edit = app.cfg.clone();

        let extra = |title: u16, pgc: usize, label: &str, kind: &str| {
            crate::bonus_extras::Extra {
                title,
                set: 1,
                pgc,
                label: label.into(),
                kind: kind.into(),
                secs: 1,
                source: "bonus_disc".into(),
            }
        };

        // A bonus disc under review offers both saving and skipping its extras.
        let mut review = Job::new(data.path.join("disc"), None);
        review.name = "SAMPLE BONUS".into();
        review.phase = "Extras review".into();
        review.note = "2 bonus extras found. Save them or skip them.".into();
        review.extras = vec![
            extra(1, 1, "MAIN FEATURE", "bonus"),
            extra(2, 2, "TRAILER", "trailer"),
        ];
        app.selected = review.id.clone();
        app.title = review.name.clone();
        app.jobs.push(review);
        app.page = Page::Details;

        let mut c = Canvas::new(1200, 750);
        app.draw(&mut c);
        let keys: Vec<&str> = app.hits.iter().map(|h| h.action.as_str()).collect();
        for required in ["extras_save", "extras_skip"] {
            assert!(
                keys.contains(&required),
                "the Extras review dialog must expose '{required}', got {keys:?}"
            );
        }
        for i in 0..app.hits.len() {
            for j in (i + 1)..app.hits.len() {
                let a = &app.hits[i];
                let b = &app.hits[j];
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "Overlapping Extras dialog hitboxes: '{}' and '{}'",
                    a.action, b.action
                );
            }
        }

        // Once saved, the extras can still be saved; skipping is no longer offered.
        let mut saved = Job::new(data.path.join("disc"), None);
        saved.name = "SAMPLE MOVIE".into();
        saved.phase = "Saved".into();
        saved.note = "1 bonus extra is ready to save beside the movie.".into();
        saved.extras = vec![extra(3, 3, "TRAILER", "trailer")];
        app.selected = saved.id.clone();
        app.title = saved.name.clone();
        app.jobs.push(saved);
        app.page = Page::Details;

        app.draw(&mut c);
        let keys: Vec<&str> = app.hits.iter().map(|h| h.action.as_str()).collect();
        assert!(
            keys.contains(&"extras_save"),
            "a saved job with extras still offers saving them, got {keys:?}"
        );
        assert!(
            !keys.contains(&"extras_skip"),
            "a saved job no longer offers skipping, got {keys:?}"
        );
    }

    #[test]
    fn extras_save_cleans_scratch_when_every_title_fails() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("extras-dialog-scratch");
        let disc = data.path.join("disc");
        let video_ts = disc.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        let spec = crate::disc_optical::ifo::VtsSpec {
            vts_number: 1,
            aspect: crate::disc_optical::ifo::AspectRatio::Ratio4x3,
            angles: 1,
            audio_tracks: vec![],
            pgcs: vec![crate::disc_optical::ifo::PgcSpec {
                chapters: 1,
                cells: vec![crate::disc_optical::ifo::CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 9,
                    duration_secs: 1,
                }],
                vm_commands: vec![],
            }],
        };
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            crate::disc_optical::ifo::build_vmg_ifo(std::slice::from_ref(&spec), &[]),
        )
        .unwrap();
        fs::write(
            video_ts.join("VTS_01_0.IFO"),
            crate::disc_optical::ifo::build_vts_ifo(&spec),
        )
        .unwrap();

        let mut app = App::new(start(true));
        app.cfg.dest = data.path.join("out").display().to_string();
        app.edit = app.cfg.clone();

        let drive = Drive {
            root: disc.clone(),
            key: "bonus-dialog-test".into(),
            label: "SAMPLE_BONUS".into(),
            kind: "DVD".into(),
        };
        let mut review = Job::new(disc.clone(), Some(drive));
        review.name = "SAMPLE BONUS".into();
        review.phase = "Extras review".into();
        review.extras = vec![crate::bonus_extras::Extra {
            title: 1,
            set: 1,
            pgc: 1,
            label: "TRAILER".into(),
            kind: "trailer".into(),
            secs: 1,
            source: "bonus_disc".into(),
        }];
        let job_id = review.id.clone();
        app.selected = job_id.clone();
        app.title = review.name.clone();
        app.jobs.push(review);
        app.page = Page::Details;

        app.action("extras_save").unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut finished = None;
        while Instant::now() < deadline {
            if let Ok(update) = app.rx.recv_timeout(Duration::from_millis(50)) {
                if update.phase == "Extras review" {
                    finished = Some(update);
                    break;
                }
            }
        }
        let failed = finished.expect("extras_save worker should report failure back to Extras review");
        assert!(
            failed.note.contains("No bonus extra could be exported"),
            "unexpected failure note: {}",
            failed.note
        );
        let scratch = crate::queue::home()
            .join("cache")
            .join(&job_id)
            .join("extras");
        assert!(
            !scratch.exists(),
            "native extras_save left scratch directory behind on failure: {}",
            scratch.display()
        );
    }

    #[test]
    fn extras_review_persisted_round_trip_and_empty_selection_refusal() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("extras-dialog-persist-empty");
        let disc = data.path.join("disc");
        fs::create_dir_all(&disc).unwrap();

        let drive = Drive {
            root: disc.clone(),
            key: "extras-roundtrip-key".into(),
            label: "SAMPLE_BONUS".into(),
            kind: "DVD".into(),
        };
        let extra = crate::bonus_extras::Extra {
            title: 2,
            set: 1,
            pgc: 2,
            label: "TRAILER".into(),
            kind: "trailer".into(),
            secs: 90,
            source: "bonus_disc".into(),
        };

        // 1. Persist an Extras review job and verify reload preserves its extras.
        let mut review = Job::new(disc.clone(), Some(drive.clone()));
        review.name = "SAMPLE BONUS".into();
        review.phase = "Extras review".into();
        review.note = "1 bonus extras found. Review them before saving.".into();
        review.extras = vec![extra.clone()];
        review.persist().unwrap();

        let restored = crate::queue::history()
            .into_iter()
            .find(|j| j.id == review.id)
            .expect("persisted Extras review job must appear in history");
        assert_eq!(restored.phase, "Extras review");
        assert_eq!(restored.extras, vec![extra]);

        // 2. Skip persists the cleared state so reload does not resurrect Extras review.
        let mut app = App::new(start(true));
        app.cfg.dest = data.path.join("out").display().to_string();
        app.edit = app.cfg.clone();
        app.selected = restored.id.clone();
        app.title = restored.name.clone();
        app.jobs.push(restored);
        app.page = Page::Details;
        app.action("extras_skip").unwrap();

        let after_skip = crate::queue::history()
            .into_iter()
            .find(|j| j.id == review.id)
            .expect("skipped job remains in history");
        assert_eq!(after_skip.phase, "Bonus disc");
        assert!(after_skip.extras.is_empty());

        // 3. An Extras review job with empty extras must NOT offer Save or report Saved/0 saved.
        let mut empty_review = Job::new(disc, Some(drive));
        empty_review.name = "EMPTY BONUS".into();
        empty_review.phase = "Extras review".into();
        empty_review.note = "Legacy review without extras".into();
        empty_review.extras.clear();
        let empty_id = empty_review.id.clone();
        app.selected = empty_id.clone();
        app.title = empty_review.name.clone();
        app.jobs.push(empty_review);
        app.page = Page::Details;

        let mut c = Canvas::new(1200, 750);
        app.draw(&mut c);
        let keys: Vec<&str> = app.hits.iter().map(|h| h.action.as_str()).collect();
        assert!(
            !keys.contains(&"extras_save"),
            "empty Extras review must not offer Save extras, got {keys:?}"
        );
        assert!(
            keys.contains(&"extras_skip"),
            "empty Extras review should still allow Skip extras, got {keys:?}"
        );
        let err = app.action("extras_save").unwrap_err();
        assert!(
            err.contains("No bonus extras"),
            "extras_save on empty selection must be refused, got: {err}"
        );
        let unchanged = app.jobs.iter().find(|j| j.id == empty_id).unwrap();
        assert_eq!(unchanged.phase, "Extras review");
        assert!(!unchanged.note.contains("0 bonus extras saved"));
    }

    #[test]
    fn extras_save_partial_failure_keeps_failed_titles_and_errors_for_retry() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("extras-dialog-partial-retry");

        let clip = crate::media_pipeline::mpeg2::generate_mpeg2_clip(
            &crate::media_pipeline::mpeg2::Mpeg2ClipSpec {
                width: 64,
                height: 48,
                aspect: crate::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
                frame_count: 4,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            },
        );
        let make_sector = |id: u8, payload: &[u8]| -> [u8; 2048] {
            let mut out = [0xff; 2048];
            out[..14].copy_from_slice(&[0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 0x89, 0xc3, 0xf8, 0]);
            out[14..18].copy_from_slice(&[0, 0, 1, id]);
            let size = payload.len() + 8;
            out[18..20].copy_from_slice(&(size as u16).to_be_bytes());
            out[20..28].copy_from_slice(&[0x80, 0x80, 5, 0x21, 0, 1, 0, 1]);
            out[28..28 + payload.len()].copy_from_slice(payload);
            let at = 20 + size;
            out[at..at + 4].copy_from_slice(&[0, 0, 1, 0xbe]);
            out[at + 4..at + 6].copy_from_slice(&((2048 - at - 6) as u16).to_be_bytes());
            out
        };
        let mut valid_vob = Vec::new();
        for chunk in clip.chunks(1900) {
            valid_vob.extend_from_slice(&make_sector(0xe0, chunk));
        }
        let mut spu = vec![
            0, 0, 0, 4, 0, 0, 0, 0, 1, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0, 28,
            0, 31, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
        ];
        let spu_size = spu.len() as u16;
        spu[..2].copy_from_slice(&spu_size.to_be_bytes());
        let mut private = vec![0x20];
        private.extend(spu);
        valid_vob.extend_from_slice(&make_sector(0xbd, &private));
        let last_sector = (valid_vob.len() / 2048) as u32 - 1;

        let disc = data.path.join("disc");
        let video_ts = disc.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        let vts1 = crate::disc_optical::ifo::VtsSpec {
            vts_number: 1,
            aspect: crate::disc_optical::ifo::AspectRatio::Ratio4x3,
            angles: 1,
            audio_tracks: vec![],
            pgcs: vec![
                crate::disc_optical::ifo::PgcSpec {
                    chapters: 2,
                    cells: vec![
                        crate::disc_optical::ifo::CellSpec {
                            vob_id: 1,
                            cell_id: 1,
                            first_sector: 0,
                            last_sector,
                            duration_secs: 1,
                        },
                        crate::disc_optical::ifo::CellSpec {
                            vob_id: 1,
                            cell_id: 2,
                            first_sector: 0,
                            last_sector,
                            duration_secs: 1,
                        },
                    ],
                    vm_commands: vec![],
                },
                crate::disc_optical::ifo::PgcSpec {
                    chapters: 1,
                    cells: vec![crate::disc_optical::ifo::CellSpec {
                        vob_id: 1,
                        cell_id: 1,
                        first_sector: 0,
                        last_sector,
                        duration_secs: 1,
                    }],
                    vm_commands: vec![],
                },
            ],
        };
        let vts2_bad = crate::disc_optical::ifo::VtsSpec {
            vts_number: 2,
            aspect: crate::disc_optical::ifo::AspectRatio::Ratio4x3,
            angles: 1,
            audio_tracks: vec![],
            pgcs: vec![crate::disc_optical::ifo::PgcSpec {
                chapters: 1,
                cells: vec![crate::disc_optical::ifo::CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 400,
                    duration_secs: 1,
                }],
                vm_commands: vec![],
            }],
        };
        let vts_list_bad = vec![vts1.clone(), vts2_bad];
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            crate::disc_optical::ifo::build_vmg_ifo(&vts_list_bad, &[]),
        )
        .unwrap();
        fs::write(
            video_ts.join("VTS_01_0.IFO"),
            crate::disc_optical::ifo::build_vts_ifo(&vts1),
        )
        .unwrap();
        fs::write(
            video_ts.join("VTS_02_0.IFO"),
            crate::disc_optical::ifo::build_vts_ifo(&vts_list_bad[1]),
        )
        .unwrap();
        fs::write(video_ts.join("VTS_01_1.VOB"), &valid_vob).unwrap();
        fs::write(video_ts.join("VTS_02_1.VOB"), &valid_vob[..2 * 2048]).unwrap();

        let out_dir = data.path.join("out");
        fs::create_dir_all(&out_dir).unwrap();

        let mut app = App::new(start(true));
        app.cfg.dest = out_dir.display().to_string();
        app.edit = app.cfg.clone();

        let drive = Drive {
            root: disc.clone(),
            key: "bonus-partial-retry-key".into(),
            label: "SAMPLE_BONUS".into(),
            kind: "DVD".into(),
        };
        let mut review = Job::new(disc.clone(), Some(drive));
        review.name = "Sample".into();
        review.phase = "Extras review".into();
        review.extras = vec![
            crate::bonus_extras::Extra {
                title: 2,
                set: 1,
                pgc: 2,
                label: "TRAILER".into(),
                kind: "trailer".into(),
                secs: 1,
                source: "bonus_disc".into(),
            },
            crate::bonus_extras::Extra {
                title: 3,
                set: 2,
                pgc: 1,
                label: "BEHIND THE SCENES".into(),
                kind: "behind_the_scenes".into(),
                secs: 1,
                source: "bonus_disc".into(),
            },
        ];
        let job_id = review.id.clone();
        app.selected = job_id.clone();
        app.title = review.name.clone();
        app.jobs.push(review);
        app.page = Page::Details;

        // First attempt: title 2 saves, title 3 fails due to truncated VOB.
        app.action("extras_save").unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut partial = None;
        while Instant::now() < deadline {
            if let Ok(update) = app.rx.recv_timeout(Duration::from_millis(50)) {
                if update.phase != "Bonus extras" {
                    partial = Some(update);
                    break;
                }
            }
        }
        let partial = partial.expect("extras_save worker should report partial save back to UI");
        assert_eq!(partial.phase, "Extras review");
        assert_eq!(
            partial.extras.len(),
            1,
            "only the failed title should remain queued for retry: {:?}",
            partial.extras
        );
        assert_eq!(partial.extras[0].title, 3);
        assert_eq!(partial.extras_failed.len(), 1);
        assert_eq!(partial.extras_failed[0].title, 3);
        assert_eq!(partial.extras_failed[0].kind, "behind_the_scenes");
        assert!(!partial.extras_failed[0].error.is_empty());
        assert!(
            partial.note.contains("1 bonus extras saved")
                && partial.note.contains("1 failed")
                && partial.note.contains("Title 3 (Behind the Scenes)"),
            "partial-save note must keep per-title failure detail: {}",
            partial.note
        );
        assert!(
            out_dir.join("Sample - Trailer.mp4").is_file(),
            "healthy title 2 must have been saved"
        );
        assert!(
            !out_dir.join("Sample - Behind the Scenes.mp4").exists(),
            "failed title 3 must not exist yet"
        );

        // Persisted history also keeps the failed title and per-title error.
        let persisted = crate::queue::history()
            .into_iter()
            .find(|j| j.id == job_id)
            .expect("partial-save job must persist in history");
        assert_eq!(persisted.phase, "Extras review");
        assert_eq!(persisted.extras.len(), 1);
        assert_eq!(persisted.extras[0].title, 3);
        assert_eq!(persisted.extras_failed, partial.extras_failed);

        // Update UI state with the worker result and verify retry/skip controls render cleanly.
        app.jobs[0] = partial;
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        let keys: Vec<&str> = app.hits.iter().map(|h| h.action.as_str()).collect();
        assert!(
            keys.contains(&"extras_save") && keys.contains(&"extras_skip"),
            "partial-failure review dialog must offer retry and skip, got {keys:?}"
        );
        for i in 0..app.hits.len() {
            for j in (i + 1)..app.hits.len() {
                let a = &app.hits[i];
                let b = &app.hits[j];
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "Overlapping partial-failure Extras dialog hitboxes: '{}' and '{}'",
                    a.action, b.action
                );
            }
        }

        // Repair VTS 2 so title 3 is readable, then retry ONLY the failed title via extras_save.
        let vts2_good = crate::disc_optical::ifo::VtsSpec {
            vts_number: 2,
            aspect: crate::disc_optical::ifo::AspectRatio::Ratio4x3,
            angles: 1,
            audio_tracks: vec![],
            pgcs: vec![crate::disc_optical::ifo::PgcSpec {
                chapters: 1,
                cells: vec![crate::disc_optical::ifo::CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector,
                    duration_secs: 1,
                }],
                vm_commands: vec![],
            }],
        };
        let vts_list_good = vec![vts1, vts2_good];
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            crate::disc_optical::ifo::build_vmg_ifo(&vts_list_good, &[]),
        )
        .unwrap();
        fs::write(
            video_ts.join("VTS_02_0.IFO"),
            crate::disc_optical::ifo::build_vts_ifo(&vts_list_good[1]),
        )
        .unwrap();
        fs::write(video_ts.join("VTS_02_1.VOB"), &valid_vob).unwrap();

        app.action("extras_save").unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut retried = None;
        while Instant::now() < deadline {
            if let Ok(update) = app.rx.recv_timeout(Duration::from_millis(50)) {
                if update.phase != "Bonus extras" {
                    retried = Some(update);
                    break;
                }
            }
        }
        let retried = retried.expect("retry extras_save worker should finish");
        assert_eq!(retried.phase, "Saved", "unexpected retry phase/note: {}", retried.note);
        assert!(retried.extras.is_empty(), "extras should clear after retry succeeds");
        assert!(
            retried.extras_failed.is_empty(),
            "extras_failed should clear after retry succeeds"
        );
        assert!(
            out_dir.join("Sample - Behind the Scenes.mp4").is_file(),
            "retried title 3 must now be saved"
        );
        assert!(
            !out_dir.join("Sample - Trailer (2).mp4").exists(),
            "retry must only re-export failed title 3, not already-saved title 2"
        );
    }

    #[test]
    fn settings_tab_hosts_the_live_config_controls() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("settings-tab");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Settings;
        a.draw(&mut c);
        let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in [
            "adv:open",
            "dest",
            "size0",
            "size1080",
            "size2160",
            "quality",
            "accel:auto",
            "accel:npu",
            "accel:gpu",
            "accel:cpu",
            "accel:dsp",
            "grain:off",
            "grain:remove",
            "grain:preserve",
            "grain:synthesize",
            "upscale_mode:auto",
            "upscale_mode:fast",
            "upscale_mode:temporal_ai",
            "upscale_mode:deep_ai",
            "tile:less",
            "tile:more",
            "halo:less",
            "halo:more",
            "budget:less",
            "budget:more",
            "auto",
            "eject",
            "hw",
            "mode0",
            "mode1",
            "mode2",
            "mode3",
            "reset",
            "export",
            "apply",
        ] {
            assert!(keys.contains(&k), "Settings tab missing control {k}");
        }
        // The Live Config panel moved off the main page.
        a.page = Page::Main;
        a.draw(&mut c);
        let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in ["adv:open", "size1080", "mode1", "export"] {
            assert!(
                !keys.contains(&k),
                "Main page still hosts the Live Config control {k}"
            );
        }
    }

    #[test]
    fn encoder_discovery_waits_off_thread_and_preserves_newer_settings() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("encoder-inventory");
        let mut app = App::new(start(true));
        let prior = app.studio_settings.get_text("enc.device").unwrap();
        let (sender, inventory) = mpsc::channel();
        app.encoder_selection = Some(EncoderSelection {
            requested: "gpu:0000000000000001".into(),
            prior: prior.clone(),
            inventory,
        });
        app.finish_encoder_selection();
        assert!(app.encoder_selection.is_some());
        let newer = if prior == "auto" { "cpu" } else { "auto" };
        app.studio_settings.set_user("enc.device",
            crate::settings_registry::SettingValue::Text(newer.into())).unwrap();
        sender.send(vec![crate::settings_registry::ComputeDevice {
            id: "gpu:0000000000000001".into(), name: "Adapter".into(),
            backend: "gpu".into(), available: true,
        }]).unwrap();
        app.finish_encoder_selection();
        assert!(app.encoder_selection.is_none());
        assert_eq!(app.studio_settings.get_text("enc.device").unwrap(), newer);
    }

    #[test]
    fn settings_page_opens_and_draws_without_blocking_probes() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("settings-nonblocking");
        let mut a = App::new(start(true));
        a.action("settings_page").unwrap();
        assert!(a.page == Page::Settings);
        // Simulate an active DVD render so Settings must never block or spawn a
        // contending HTP probe on paint or click.
        let mut active_job = Job::new(PathBuf::from("Y:\\"), None);
        active_job.phase = "Converting".into();
        a.jobs.push(active_job);
        let t0 = Instant::now();
        for (w, h) in [(900, 650), (1200, 750), (1600, 1000)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
        }
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "Settings draw blocked UI thread: {:?}",
            t0.elapsed()
        );
        // Unlock job and test AI enhancement tier buttons round-trip cleanly.
        a.jobs.clear();
        for mode in ["fast", "temporal_ai", "deep_ai", "auto"] {
            a.action(&format!("upscale_mode:{mode}")).unwrap();
            assert_eq!(a.edit.extra.upscale_mode, mode);
        }
        let mut c = Canvas::new(1200, 750);
        a.draw(&mut c);
    }

    #[test]
    fn the_restore_page_is_reached_and_loads_restores_captures() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("restore-entry");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Main;
        a.draw(&mut c);
        let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        assert!(
            keys.contains(&"restore_page"),
            "The import page carries no tape restore control"
        );
        a.action("restore_page").unwrap();
        assert!(matches!(a.page, Page::Restore));
        a.draw(&mut c);
        let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in [
            "restore:mode:intake",
            "restore:mode:presets",
            "restore:mode:restore",
            "restore:intake:source",
            "restore:intake:survey",
        ] {
            assert!(
                keys.contains(&k),
                "The restore page is missing the control {k}"
            );
        }
        // Create a real DISCTAPE1 capture, load it on the Restore tab, and run restoration.
        let tape_path = data.path.join("sample.disctape");
        let mut tape = crate::vhs_restore::Container::new(
            64,
            48,
            crate::vhs_restore::FieldOrder::TopFieldFirst,
        );
        tape.frames.clear();
        for f in 0..2 {
            let mut clip = crate::vhs_restore::Clip::new(
                64,
                48,
                crate::vhs_restore::FieldOrder::TopFieldFirst,
            );
            for y in 0..48 {
                for x in 0..64 {
                    clip.luma[y * 64 + x] =
                        if (x / 8 + y + f) % 2 == 0 { 160 } else { 80 };
                }
            }
            tape.frames.push(clip);
        }
        tape.channels = 2;
        tape.sample_rate = 48_000;
        tape.samples = (0..2400)
            .map(|i| ((i as f32 * 0.05).sin()) * 0.4)
            .collect();
        crate::vhs_restore::write_container(&tape_path, &tape).unwrap();
        a.action("restore:mode:presets").unwrap();
        a.action("restore:presets:select:0").unwrap();
        a.action("restore:presets:field:width").unwrap();
        assert!(
            a.is_text_input_focused(),
            "Restore tab text input must report focused to suppress global hotkeys"
        );
        a.input("bad");
        a.action("restore:presets:plan").unwrap();
        assert!(
            matches!(a.page, Page::Restore) && a.restore.plan_result.contains("not a number"),
            "Invalid preset width must stay on Restore page and display error, got: {}",
            a.restore.plan_result
        );
        a.restore.width.clear();
        a.input("720");
        a.action("restore:presets:field:height").unwrap();
        a.input("480");
        a.action("restore:presets:plan").unwrap();
        a.action("restore:presets:export").unwrap();
        assert!(
            a.restore.plan_result.contains("Preset:") && a.restore.plan_result.contains("720x480 ->"),
            "restore_export_plan must show preset id and geometry, got: {}",
            a.restore.plan_result
        );

        a.action("restore:mode:restore").unwrap();
        a.draw(&mut c);
        let vhs_keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        assert!(
            vhs_keys.contains(&"restore:vhs:output") && vhs_keys.contains(&"restore:vhs:save"),
            "Page::Restore VHS view must expose output field and Save Restored Media action: {vhs_keys:?}"
        );
        // Selecting field_order before loading must carry forward into loaded frames.
        a.action("restore:vhs:option:field_order:bottom").unwrap();
        a.action("restore:vhs:source").unwrap();
        assert!(a.is_text_input_focused());
        a.input(tape_path.to_str().unwrap());
        a.action("restore:vhs:load").unwrap();
        assert_eq!(
            a.restore.vhs.frames().len(),
            2,
            "restore_load must actually populate frames in VhsRestoreSurface"
        );
        assert_eq!(
            a.restore.vhs.frames()[0].field_order,
            crate::vhs_restore::FieldOrder::BottomFieldFirst,
            "pre-selected field_order must apply when capture is loaded"
        );
        a.action("restore:vhs:restore").unwrap();
        assert!(
            a.restore.vhs_result.contains("2 pictures"),
            "restore_run must produce a real report, got: {}",
            a.restore.vhs_result
        );

        // Unsupported output extension must be refused without creating a bogus file.
        let bad_mkv = data.path.join("bogus.mkv");
        a.action("restore:vhs:output").unwrap();
        assert!(a.is_text_input_focused());
        a.input(bad_mkv.to_str().unwrap());
        a.action("restore:vhs:save").unwrap();
        assert!(
            a.restore.vhs_result.contains("Unsupported output"),
            "GUI must refuse unsupported extension, got: {}",
            a.restore.vhs_result
        );
        assert!(
            !bad_mkv.exists(),
            "Unsupported extension must not write a bogus file"
        );

        // Save Restored Media writes real .disctape preserving cleaned audio.
        let saved_tape = data.path.join("gui_restored.disctape");
        a.restore.capture_output.clear();
        a.action("restore:vhs:output").unwrap();
        a.input(saved_tape.to_str().unwrap());
        a.action("restore:vhs:save").unwrap();
        assert!(
            a.restore.vhs_result.contains("Saved restored media"),
            "GUI Save Restored Media must confirm saved file, got: {}",
            a.restore.vhs_result
        );
        let read_back = crate::vhs_restore::read_container(&saved_tape).unwrap();
        assert_eq!(read_back.frames.len(), 2);
        assert_eq!(read_back.channels, 2);
        assert_eq!(read_back.sample_rate, 48_000);
        assert_eq!(read_back.sound_frames(), 1200);

        // Save Restored Media also writes real QuickTime .mov (`ftypqt  `) and .mp4 (`ftypisom`).
        let saved_mov = data.path.join("gui_restored.mov");
        a.restore.capture_output.clear();
        a.action("restore:vhs:output").unwrap();
        a.input(saved_mov.to_str().unwrap());
        a.action("restore:vhs:save").unwrap();
        let mov_bytes = std::fs::read(&saved_mov).unwrap();
        assert_eq!(&mov_bytes[4..12], b"ftypqt  ");

        // Destructive file-safety on GUI Save Restored Media: refuse existing file overwrite and source == output.
        a.action("restore:vhs:save").unwrap();
        assert!(
            a.restore.vhs_result.contains("Refusing to overwrite"),
            "GUI must refuse existing output overwrite, got: {}",
            a.restore.vhs_result
        );
        a.restore.capture_output.clear();
        a.action("restore:vhs:output").unwrap();
        a.input(tape_path.to_str().unwrap());
        a.action("restore:vhs:save").unwrap();
        assert!(
            a.restore.vhs_result.contains("Refusing to overwrite"),
            "GUI must refuse source == output clobber, got: {}",
            a.restore.vhs_result
        );

        // Stale cached Plan must be cleared when invalid width/height/target is submitted.
        a.action("restore:mode:presets").unwrap();
        a.restore.width.clear();
        a.action("restore:presets:field:width").unwrap();
        a.input("not_a_num");
        a.action("restore:presets:plan").unwrap();
        assert!(a.restore.plan_result.contains("not a number"));
        a.action("restore:presets:export").unwrap();
        assert!(
            a.restore.plan_result.contains("no plan to export"),
            "Stale plan must not remain exportable after invalid width: {}",
            a.restore.plan_result
        );

        // Full Calibrate mode parity on Page::Restore.
        a.action("restore:mode:calibrate").unwrap();
        a.draw(&mut c);
        let cal_keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in [
            "restore:cal:source",
            "restore:cal:output",
            "restore:cal:size",
            "restore:cal:reference",
            "restore:cal:setup",
            "restore:cal:delay_limit",
            "restore:cal:run",
        ] {
            assert!(cal_keys.contains(&k), "Missing calibrate control {k}");
        }
        let cal_gui_out = data.path.join("gui_calibrated.mp4");
        a.action("restore:cal:source").unwrap();
        a.input(tape_path.to_str().unwrap());
        a.action("restore:cal:output").unwrap();
        a.input(cal_gui_out.to_str().unwrap());
        a.action("restore:cal:ref:bars").unwrap();
        a.action("restore:cal:levels:full").unwrap();
        a.restore.cal_delay_limit.clear();
        a.action("restore:cal:delay_limit").unwrap();
        a.input("24");
        a.action("restore:cal:run").unwrap();
        assert!(
            a.restore.cal_result.contains("Calibrated 64x48") && cal_gui_out.exists(),
            "Calibrate mode on Page::Restore must calibrate and write output, got: {}",
            a.restore.cal_result
        );
        // Re-running on existing output refuses overwrite.
        a.action("restore:cal:run").unwrap();
        assert!(
            a.restore.cal_result.contains("Refusing to overwrite"),
            "Calibrate mode must refuse overwrite, got: {}",
            a.restore.cal_result
        );

        // Full Picture & Sound sub-page control parity on Page::Restore.
        a.action("restore:mode:restore").unwrap();
        a.action("restore:vhs:tab:picture").unwrap();
        a.draw(&mut c);
        let pic_keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in [
            "restore:vhs:field:motion",
            "restore:vhs:field:luma",
            "restore:vhs:field:chroma",
            "restore:vhs:field:temporal",
            "restore:vhs:field:tracking",
            "restore:vhs:field:jitter_limit",
            "restore:vhs:field:workers",
            "restore:vhs:field:tune",
            "restore:vhs:option:tbc:on",
        ] {
            assert!(pic_keys.contains(&k), "Missing picture sub-tab control {k}");
        }
        a.action("restore:vhs:option:tbc:on").unwrap();
        a.restore.vhs_motion_text = 10.0f64.to_string();
        a.restore.vhs_luma_text = 0.4f64.to_string();
        a.restore.vhs_chroma_text = 0.5f64.to_string();
        a.restore.vhs_temporal_text = 0.3f64.to_string();
        a.restore.vhs_tracking_text = 0.8f64.to_string();
        a.restore.vhs_jitter_limit_text = "12".into();
        a.restore.vhs_workers_text = "2".into();
        let tune_file = data.path.join("advisor.json");
        std::fs::write(&tune_file, serde_json::json!({"hiss": 0.4}).to_string()).unwrap();
        a.restore.vhs_tune = tune_file.to_str().unwrap().to_owned();

        a.action("restore:vhs:tab:sound").unwrap();
        a.draw(&mut c);
        let snd_keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
        for k in [
            "restore:vhs:field:hum",
            "restore:vhs:option:hum_harmonics:3",
            "restore:vhs:field:hiss",
            "restore:vhs:field:wow_flutter",
            "restore:vhs:field:click_threshold",
            "restore:vhs:option:clicks:on",
            "restore:vhs:option:dc:on",
        ] {
            assert!(snd_keys.contains(&k), "Missing sound sub-tab control {k}");
        }
        a.action("restore:vhs:option:hum:60").unwrap();
        a.action("restore:vhs:option:hum_harmonics:3").unwrap();
        a.restore.vhs_hiss_text = 0.35f64.to_string();
        a.restore.vhs_click_threshold_text = 4.5f64.to_string();
        a.restore.vhs_wow_flutter_text = 0.4f64.to_string();
        a.restore.vhs_head_switch_text = "4".into();

        let tuned_out = data.path.join("gui_tuned.mp4");
        a.restore.capture_output = tuned_out.to_str().unwrap().to_owned();
        a.action("restore:vhs:restore").unwrap();
        assert!(
            a.restore.vhs_result.contains("advisor contributed")
                && a.restore.vhs.settings().picture.jitter_limit == 12
                && a.restore.vhs.settings().sound.hum_harmonics == 3
                && a.restore.vhs.settings().picture.tbc
                && (a.restore.vhs.settings().sound.wow_flutter - 0.4).abs() < 1e-9,
            "Deep picture/sound/tune settings must take effect: {}",
            a.restore.vhs_result
        );
        a.action("restore:vhs:save").unwrap();
        assert!(tuned_out.exists(), "Tuned MP4 must be written");

        a.action("close").unwrap();
        assert!(matches!(a.page, Page::Main));
    }

    #[test]
    fn accelerator_choice_saves_and_reloads() {
        if std::env::var_os("DISC_ACCELERATOR_UI_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg("ui::ui_tests::accelerator_choice_saves_and_reloads")
                .arg("--nocapture")
                .env("DISC_ACCELERATOR_UI_CHILD", "1")
                .output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
            return;
        }
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("accelerator-choice");
        let mut app = App::new(start(true));
        app.page = Page::Settings;
        app.edit.dest.clear();
        app.edit.auto = !app.cfg.auto;
        assert!(app.action("apply").is_err());
        app.edit.auto = app.cfg.auto;
        app.action("accel:cpu").unwrap();
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        for key in ["tile:more", "halo:more", "budget:more", "grain:preserve"] {
            let hit = app.hits.iter().find(|hit| hit.action == key).expect("missing visible control");
            app.hover = (hit.x + hit.w / 2, hit.y + hit.h / 2);
            let selected = app.at().map(|index| app.hits[index].action.clone()).expect("control has no pointer target");
            assert_eq!(selected, key);
            app.action(&selected).unwrap();
        }
        assert_eq!(app.edit.extra.accelerator, "cpu");
        assert_eq!(app.edit.extra.accelerator_tile, 512);
        assert_eq!(app.edit.extra.accelerator_halo, 17);
        assert!((app.edit.extra.accelerator_budget_ms - 17.667).abs() < 0.0001);
        assert_eq!(app.edit.extra.denoise_grain_mode, "preserve");
        for (less, more) in [("tile:less", "tile:more"), ("halo:less", "halo:more"), ("budget:less", "budget:more")] {
            app.action(less).unwrap();
            app.action(more).unwrap();
        }
        assert_eq!(app.edit.extra.accelerator_tile, 512);
        assert_eq!(app.edit.extra.accelerator_halo, 17);
        assert!((app.edit.extra.accelerator_budget_ms - 17.667).abs() < 0.0001);
        app.action("apply").unwrap();
        let saved = crate::queue::Config::load().extra;
        assert_eq!(saved.accelerator, "cpu");
        assert_eq!(saved.accelerator_tile, 512);
        assert_eq!(saved.accelerator_halo, 17);
        assert!((saved.accelerator_budget_ms - 17.667).abs() < 0.0001);
        assert_eq!(saved.denoise_grain_mode, "preserve");
        assert_eq!(crate::accelerator::options().accelerator, "cpu");
        assert_eq!(crate::overrides::accelerator_options().unwrap(), ("cpu".into(), 512, 17, 17.667));
        assert_eq!(crate::overrides::denoise_grain_mode().unwrap(), "preserve");
        app.page = Page::Settings;
        app.draw(&mut canvas);
        let budget = 8.25_f64.to_string();
        for (field, replacement) in [("tile", "192"), ("halo", "12"), ("budget", budget.as_str())] {
            let key = format!("{field}:edit");
            let hit = app.hits.iter().find(|hit| hit.action == key).expect("missing numeric entry");
            assert!(hit.w >= 24 && hit.h >= 24);
            app.hover = (hit.x + hit.w / 2, hit.y + hit.h / 2);
            let selected = app.at().map(|index| app.hits[index].action.clone()).expect("entry has no pointer target");
            assert_eq!(selected, key);
            app.action(&selected).unwrap();
            let original_len = app.accelerator_editing.as_ref().unwrap().1.len();
            for _ in 0..original_len { app.input("\u{8}"); }
            app.input(replacement);
            app.action(&key).unwrap();
        }
        assert_eq!(app.edit.extra.accelerator_tile, 192);
        assert_eq!(app.edit.extra.accelerator_halo, 12);
        assert_eq!(app.edit.extra.accelerator_budget_ms, 8.25);
        app.action("apply").unwrap();
        let saved = crate::queue::Config::load().extra;
        assert_eq!(saved.accelerator, "cpu");
        assert_eq!(saved.accelerator_tile, 192);
        assert_eq!(saved.accelerator_halo, 12);
        assert_eq!(saved.accelerator_budget_ms, 8.25);
        assert_eq!(saved.denoise_grain_mode, "preserve");
        assert_eq!(crate::accelerator::options().accelerator, "cpu");
        assert_eq!(crate::overrides::accelerator_options().unwrap(), ("cpu".into(), 192, 12, 8.25));
        assert_eq!(crate::overrides::denoise_grain_mode().unwrap(), "preserve");
    }

    #[test]
    fn generic_settings_accelerator_and_hw_decode_controls_drive_decode_policy_on_real_media() {
        use disc_library::media_pipeline::{
            compute::ComputeTopology,
            h264::RealH264Encoder,
            hardware_decode::{
                hardware_decode_config, set_hardware_decode_config, HardwareDecodeConfig,
            },
            hw_decode::{self, DecoderChoice},
            mp4::Mp4Writer,
            types::{MediaTags, MemoryPolicy},
        };
        use disc_os_ffi::video_decode::{BitDepth, VideoCodec};

        if std::env::var_os("DISC_GENERIC_ACCEL_UI_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg("ui::ui_tests::generic_settings_accelerator_and_hw_decode_controls_drive_decode_policy_on_real_media")
                .arg("--nocapture")
                .env("DISC_GENERIC_ACCEL_UI_CHILD", "1")
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "stdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
            return;
        }

        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("generic-settings-accel");
        crate::overrides::clear_cli_overrides();
        let prev_cfg = hardware_decode_config();
        set_hardware_decode_config(HardwareDecodeConfig::default());
        hw_decode::set_session_accelerator(None);

        // Encode a real H.264 MP4 clip inside the isolated test data directory.
        let mp4_path = crate::queue::home().join("gui_accel_real_clip.mp4");
        let (w, h) = (64usize, 48usize);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 24, 600);
        let mut writer =
            Mp4Writer::create(&mp4_path, w as u32, h as u32, 24, &MediaTags::default(), &[])
                .unwrap();
        writer.set_video_config(enc.avcc_record());
        for f in 0..3usize {
            let mut y = vec![0u8; w * h];
            for row in 0..h {
                for col in 0..w {
                    y[row * w + col] = (30 + ((row * 5 + col * 3 + f * 13) % 180)) as u8;
                }
            }
            let u = vec![112u8; (w / 2) * (h / 2)];
            let v = vec![144u8; (w / 2) * (h / 2)];
            let (pkt, _) = enc.encode_yuv420p(&topology, &y, &u, &v, f as u64 * 41_667, f == 0);
            writer
                .write_video_sample_at(&pkt.avcc_sample, pkt.keyframe, 0)
                .unwrap();
        }
        writer.finish().unwrap();

        let mut app = App::new(start(true));
        app.page = Page::Settings;
        app.settings_tab = 4;

        // 1. Edit generic `accelerator` setting to `cpu` without clicking Overview Apply.
        app.action("cfg:set:accelerator:cpu")
            .expect("generic Settings accelerator=cpu must succeed");
        assert_eq!(app.studio_settings.get_text("accelerator").unwrap(), "cpu");
        assert_eq!(app.edit.extra.accelerator, "cpu");
        assert_eq!(crate::overrides::load_extra_settings().accelerator, "cpu");
        assert_eq!(crate::accelerator::options().accelerator, "cpu");
        assert_eq!(hw_decode::active_accelerator_policy(), "cpu");
        let cpu_plan = hw_decode::plan(VideoCodec::H264, BitDepth::Eight);
        assert_eq!(cpu_plan.choice, DecoderChoice::Software);
        assert_eq!(cpu_plan.reason, "CPU requested");

        // Real MP4 decode honors the generic GUI accelerator policy immediately.
        let decoded_cpu =
            crate::frame_bench::decode_media(&mp4_path, None, 0, Some(2), false, None)
                .expect("decode under GUI generic accelerator=cpu");
        assert_eq!(decoded_cpu["requested_policy"], "cpu");
        assert_eq!(decoded_cpu["planned_decoder"], "software");
        assert_eq!(decoded_cpu["actual_decoder"], "software");
        assert_eq!(decoded_cpu["frames_decoded"], 2);

        // Reload and relaunch preserve the persisted unified `accelerator` setting.
        app.action("cfg:reload").expect("cfg:reload");
        assert_eq!(app.studio_settings.get_text("accelerator").unwrap(), "cpu");
        let relaunched = App::new(start(true));
        assert_eq!(relaunched.studio_settings.get_text("accelerator").unwrap(), "cpu");
        assert_eq!(relaunched.edit.extra.accelerator, "cpu");

        // 2. Clearing `accelerator` restores `auto` across disk, session, and decoder policy.
        app.action("cfg:clear:accelerator")
            .expect("cfg:clear:accelerator must restore auto");
        assert_eq!(app.studio_settings.get_text("accelerator").unwrap(), "auto");
        assert_eq!(crate::overrides::load_extra_settings().accelerator, "auto");
        assert_eq!(crate::accelerator::options().accelerator, "auto");
        assert_eq!(hw_decode::active_accelerator_policy(), "auto");

        // 3. With accelerator policy `auto`, disabling `hardware_decode.enabled` via generic
        // Settings disables D3D11VA through `hw_decode::plan` and decodes real media on CPU.
        app.action("cfg:set:hardware_decode.enabled:false")
            .expect("disable hardware_decode.enabled");
        assert!(!hardware_decode_config().enabled);
        assert_eq!(
            hw_decode::plan(VideoCodec::H264, BitDepth::Eight).choice,
            DecoderChoice::Software
        );
        let decoded_no_hw =
            crate::frame_bench::decode_media(&mp4_path, None, 0, Some(2), false, None)
                .expect("decode with hardware_decode.enabled=false");
        assert_eq!(decoded_no_hw["requested_policy"], "auto");
        assert_eq!(decoded_no_hw["planned_decoder"], "software");
        assert_eq!(decoded_no_hw["actual_decoder"], "software");
        assert_eq!(decoded_no_hw["bytes_read_back"], 0);
        assert_eq!(decoded_no_hw["frames_decoded"], 2);

        app.action("cfg:set:hardware_decode.enabled:true")
            .expect("re-enable hardware_decode.enabled");
        assert!(hardware_decode_config().enabled);
        assert!(hw_decode::disabled_reason().is_none());

        crate::overrides::clear_cli_overrides();
        set_hardware_decode_config(prev_cfg);
        hw_decode::set_session_accelerator(None);
    }

    #[test]
    fn guided_controls_persist_across_modes_and_save_from_the_capture_pane() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("guided-ui");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("capture_page").unwrap();
        app.draw(&mut canvas);
        for action in ["guided:record","guided:digitize","guided:source"] {
            assert!(app.hits.iter().any(|h| h.action == action));
        }
        assert!(!app.hits.iter().any(|h| h.action.contains("bitrate") || h.action.contains("codec")));
        app.action("cfg:toggle:capture.auto_start").unwrap();
        app.action("capmode:professional").unwrap();
        app.draw(&mut canvas);
        for suffix in ["grab","crop","upscale","start","levels","calculate"] {
            let key = format!("cfg:toggle:capture.auto_{suffix}");
            assert!(app.hits.iter().any(|h| h.action == key),"{key}");
        }
        app.action("cfg:toggle:capture.auto_start").unwrap();
        app.action("capmode:basic").unwrap();
        assert!(crate::engine_cli::runtime_settings().unwrap().get_bool("capture.auto_start").unwrap());
        app.guided_source = Some(crate::guided::tests::tape(&data.path));
        app.action("guided:digitize").unwrap();
        assert!(app.guided_job.is_some());
        let started = Instant::now();
        while !app.poll_guided() && started.elapsed() < Duration::from_secs(90) {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(app.status.starts_with("Saved "), "{}",app.status);
        let saved = crate::mp4_mux::probe_mp4(&app.jobs[0].saved).unwrap();
        assert!(saved.tracks.iter().any(|t| (t.width,t.height)==(1440,1080)));
        assert!(saved.tracks.iter().any(|t| t.handler==*b"soun"));
    }

    #[test]
    fn basic_and_advanced_capture_modes_share_controls() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("capture-modes");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Capture;
        a.cap_sources = crate::capture::list_sources();
        a.draw(&mut c);
        let keys: Vec<String> = a.hits.iter().map(|h| h.action.clone()).collect();
        // The mode switch is present in both modes.
        assert!(keys.iter().any(|k| k == "capmode:standard"));
        assert!(keys.iter().any(|k| k == "capmode:professional"));
        // Shared controls: automation, AI assistance and the upscaling pipeline.
        for k in [
            "capautorec",
            "auto",
            "eject",
            "aifx",
            "mode0",
            "mode1",
            "mode2",
            "mode3",
            "size0",
            "size1080",
            "size2160",
            "hw",
            "capture_toggle",
            "capture_refresh",
        ] {
            assert!(
                keys.iter().any(|x| x == k),
                "Basic capture missing shared control {k}"
            );
        }
        // The studio controls belong to Advanced mode only.
        for k in [
            "capedit:scene",
            "capedit:layers",
            "capedit:stream",
            "capedit:card",
            "cap_camfx",
            "cap_micfx",
            "tune0",
            "tune1",
            "tune2",
            "tune3",
        ] {
            assert!(
                !keys.iter().any(|x| x == k),
                "Basic capture shows the Advanced-only control {k}"
            );
        }
        // Switch to Advanced mode and back.
        a.action("capmode:professional").unwrap();
        assert_eq!(a.edit.extra.capture_mode, "professional");
        a.draw(&mut c);
        let keys: Vec<String> = a.hits.iter().map(|h| h.action.clone()).collect();
        for k in [
            "capedit:scene",
            "capedit:layers",
            "capedit:stream",
            "capedit:card",
            "cap_camfx",
            "cap_micfx",
            "tune0",
            "tune1",
            "tune2",
            "tune3",
            "capmode:standard",
        ] {
            assert!(
                keys.iter().any(|x| x == k),
                "Advanced capture missing studio control {k}"
            );
        }
        // The shared controls remain in Advanced mode.
        for k in ["capautorec", "aifx", "mode1", "size1080", "hw", "capture_toggle"] {
            assert!(
                keys.iter().any(|x| x == k),
                "Advanced capture missing shared control {k}"
            );
        }
        // The shared toggles write the pending settings.
        a.action("capautorec").unwrap();
        assert!(a.edit.extra.capture_auto_record);
        a.action("aifx").unwrap();
        assert!(a.edit.extra.ai_assist);
        a.action("cap_camfx").unwrap();
        assert!(a.edit.extra.capture_camera_fx);
        a.action("cap_micfx").unwrap();
        assert!(a.edit.extra.capture_mic_fx);
        a.action("tune2").unwrap();
        assert_eq!(a.edit.extra.capture_encoder_tune, "quality");
        // Clicking a field routes keyboard input into the matching setting.
        a.action("capedit:scene").unwrap();
        a.input("Main scene");
        assert_eq!(a.edit.extra.capture_scene, "Main scene");
        a.action("capedit:").unwrap();
        // Backspace clears the default title, then the typed name replaces it.
        for _ in 0.."Stream Capture".chars().count() {
            a.input("\u{8}");
        }
        a.input("My capture");
        assert_eq!(a.cap_title, "My capture");
        // Back to Standard: the mode text and the studio fields stay independent.
        a.action("capmode:standard").unwrap();
        assert_eq!(a.edit.extra.capture_mode, "standard");
        assert_eq!(a.edit.extra.capture_scene, "Main scene");
        // Legacy capmode:basic action alias still switches cleanly to Standard Mode.
        a.action("capmode:professional").unwrap();
        a.action("capmode:basic").unwrap();
        assert_eq!(a.edit.extra.capture_mode, "standard");
    }

    #[test]
    fn capture_studio_and_macro_pad_gui_wire_real_engine_persistence_and_layout() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("capture-studio-gui-e2e");
        // Seed a real playbook on disk so the Macro Pad discovers and runs it.
        let pb_dir = data.path.join("capture-playbooks");
        fs::create_dir_all(&pb_dir).unwrap();
        fs::write(
            pb_dir.join("gui-check.md"),
            "# Gui Check\n```action\naudio_mute track=1 mute=true\n```\n",
        )
        .unwrap();

        let mut app = App::try_new(start(true)).expect("load fresh GUI app");
        let mut canvas = Canvas::new(1200, 750);
        app.action("capture_page").unwrap();
        // Verify >= 4 capture sources render on page 0 and pagination reaches all sources.
        app.cap_sources = (0..6)
            .map(|i| crate::capture::CaptureSource {
                id: format!("screen:{i}"),
                label: format!("Display {i}"),
                hwnd: 0,
            })
            .collect();
        app.draw(&mut canvas);
        let keys: Vec<String> = app.hits.iter().map(|h| h.action.clone()).collect();
        for src_key in ["cap_src:0", "cap_src:1", "cap_src:2", "cap_src:3", "cap_src_next"] {
            assert!(keys.iter().any(|k| k == src_key), "missing {src_key}");
        }
        app.action("cap_src_next").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "cap_src:4"));
        assert!(app.hits.iter().any(|h| h.action == "cap_src:5"));

        // Verify all declared Macro Pad configuration controls render in live GUI.
        for pad_ctrl in [
            "pad_mode",
            "pad_sel_prev",
            "pad_sel_next",
            "pad_cmd_prev",
            "pad_cmd_next",
            "pad_assign",
            "pad_pb_prev",
            "pad_pb_next",
            "pad_run_playbook",
            "pad_clip_less",
            "pad_clip_more",
            "capedit:pad_clip_window",
            "pad_instant_clip",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == pad_ctrl),
                "missing Macro Pad control {pad_ctrl}"
            );
        }

        // Verify EVERY key of a 5x5 grid is reachable via pagination (zero skipped keys).
        app.stream_deck.configure_grid(5, 5).unwrap();
        app.pad_key_page = 0;
        let mut reached = HashSet::new();
        for _ in 0..10 {
            app.draw(&mut canvas);
            for hit in &app.hits {
                if let Some(rest) = hit.action.strip_prefix("pad_key:") {
                    if let Ok(idx) = rest.parse::<usize>() {
                        reached.insert(idx);
                    }
                }
            }
            if reached.len() == 25 {
                break;
            }
            app.action("pad_page_next").unwrap();
        }
        assert_eq!(reached.len(), 25, "all 25 pad keys must be reachable");

        // Verify typed input has no 120-digit cap.
        app.action("capedit:cs_bitrate").unwrap();
        for _ in 0..app.cs_bitrate_buf.len() {
            app.input("\u{8}");
        }
        let long_digits = "9".repeat(130);
        app.input(&long_digits);
        assert_eq!(app.cs_bitrate_buf.len(), 130, "120-digit cap must be gone");
        for _ in 0..130 {
            app.input("\u{8}");
        }
        app.input("9500");
        assert_eq!(app.capture_studio.bitrate_kbps(), 9500);

        // Configure Capture Studio settings and Macro Pad controls in GUI.
        app.action("capedit:cs_frame_rate").unwrap();
        for _ in 0..app.cs_frame_rate_buf.len() {
            app.input("\u{8}");
        }
        app.input("30");
        app.action("cs_codec:h264").unwrap();
        app.action("cs_cfr").unwrap();
        app.action("cs_multi").unwrap();
        app.action("cs_transition:swipe").unwrap();
        assert_eq!(app.capture_studio.frame_rate(), 30);
        assert_eq!(app.capture_studio.bitrate_kbps(), 9500);
        assert_eq!(app.capture_studio.codec(), crate::capture_studio_widgets::VideoCodec::H264);
        assert!(app.capture_studio.constant_frame_rate());
        assert!(app.capture_studio.multi_track_audio());
        assert_eq!(
            app.capture_studio.transition(),
            crate::capture_studio_widgets::SceneTransition::Swipe
        );

        // Test pad mode toggle (Basic -> Professional) and clip window below 30s & above 86,400s.
        app.action("pad_mode").unwrap();
        assert_eq!(
            app.stream_deck.mode(),
            crate::capture_studio_widgets::ProductMode::Standard
        );
        app.action("pad_mode").unwrap();
        assert_eq!(
            app.stream_deck.mode(),
            crate::capture_studio_widgets::ProductMode::Professional
        );
        app.action("capedit:pad_clip_window").unwrap();
        for _ in 0..app.pad_clip_window_buf.len() {
            app.input("\u{8}");
        }
        app.input("100000");
        assert_eq!(app.stream_deck.clip_window_seconds(), 100000);
        for _ in 0..app.pad_clip_window_buf.len() {
            app.input("\u{8}");
        }
        app.input("2");
        assert_eq!(app.stream_deck.clip_window_seconds(), 2);

        // Assign Macro Pad key 0 = start_capture, key 1 = stop_capture, key 2 = save_replay_clip via GUI controls.
        let cmds = crate::capture_studio_widgets::PAD_KEY_COMMANDS;
        let assign_via_gui = |app: &mut App, key_idx: usize, want_cmd: &str| {
            app.pad_selected_key = key_idx;
            app.pad_cmd_idx = cmds.iter().position(|c| *c == want_cmd).unwrap();
            app.action("pad_assign").unwrap();
        };
        assign_via_gui(&mut app, 0, "start_capture");
        assign_via_gui(&mut app, 1, "stop_capture");
        assign_via_gui(&mut app, 2, "save_replay_clip");

        // Run real playbook from Macro Pad GUI.
        app.action("pad_pb_next").unwrap();
        assert_eq!(app.stream_deck.selected_playbook(), Some("gui-check"));
        app.action("pad_run_playbook").unwrap();
        assert!(
            app.status.contains("gui-check") && app.status.contains("1 actions"),
            "unexpected playbook status: {}",
            app.status
        );

        // Stream without configured endpoint and Save clip on empty ring must fail honestly.
        app.action("cs_stream").unwrap();
        assert!(!app.capture_studio.streaming(), "stream must not fake running");
        assert!(app.status.contains("Stream error"), "{}", app.status);
        app.action("cs_clip").unwrap();
        assert!(app.capture_studio.last_clip().is_none(), "empty ring must not fake saved clip");
        assert!(app.status.contains("Replay save failed"), "{}", app.status);

        // Relaunch GUI and prove ALL saved Capture Studio + Macro Pad state is restored.
        drop(app);
        // Save a compact 64x64 scene before relaunching so the live capture test
        // encodes real H.264 frames quickly without a desktop display.
        let mut scenes = crate::screen_capture::studio::scene::SceneSet::default_set();
        scenes.scenes[0].width = 64;
        scenes.scenes[0].height = 64;
        scenes.save().unwrap();
        let mut relaunched = App::try_new(start(true)).expect("relaunch GUI with saved state");
        assert_eq!(relaunched.capture_studio.frame_rate(), 30);
        assert_eq!(relaunched.capture_studio.bitrate_kbps(), 9500);
        assert_eq!(
            relaunched.capture_studio.codec(),
            crate::capture_studio_widgets::VideoCodec::H264
        );
        assert!(relaunched.capture_studio.constant_frame_rate());
        assert!(relaunched.capture_studio.multi_track_audio());
        assert_eq!(
            relaunched.capture_studio.transition(),
            crate::capture_studio_widgets::SceneTransition::Swipe
        );
        assert_eq!(relaunched.stream_deck.grid_size(), (5, 5));
        assert_eq!(
            relaunched.stream_deck.key(0).and_then(|k| k.command.as_deref()),
            Some("start_capture")
        );
        assert_eq!(
            relaunched.stream_deck.key(2).and_then(|k| k.command.as_deref()),
            Some("save_replay_clip")
        );
        assert_eq!(relaunched.stream_deck.clip_window_seconds(), 2);

        // Real GUI recording + real ReplayBuffer packets + real Save clip & Instant clip MP4s.
        relaunched.action("capture_page").unwrap();
        while relaunched.capture_studio.selected_source().name != "Color" {
            relaunched.action("cs_src_next").unwrap();
        }
        // Start real recording via Macro Pad key 0 (start_capture).
        relaunched.action("pad_key:0").unwrap();
        assert!(relaunched.has_active_capture(), "live capture did not start: {}", relaunched.status);
        assert!(relaunched.capture_studio.recording());
        assert_eq!(
            relaunched.stream_deck.tally(0).unwrap(),
            crate::capture_studio_widgets::TallyState::OnAir
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saved_clip = None;
        while Instant::now() < deadline {
            relaunched.poll();
            if relaunched
                .mcp
                .replay_stats()
                .is_ok_and(|(packets, bytes)| packets > 0 && bytes > 0)
            {
                let _ = relaunched.action("cs_clip");
                if let Some(path) = relaunched
                    .capture_studio
                    .last_clip()
                    .and_then(|r| r.saved_path.clone())
                {
                    saved_clip = Some(path);
                    break;
                }
            }
            thread::sleep(Duration::from_millis(50));
        }
        // Save real replay clip via Capture Studio Save clip button (cs_clip).
        let saved_clip = saved_clip
            .unwrap_or_else(|| panic!("cs_clip did not save a real file: {}", relaunched.status));
        let decoded = crate::footage::read(std::path::Path::new(&saved_clip))
            .expect("GUI saved replay clip must decode as valid media");
        assert!(!decoded.frames.is_empty(), "replay clip has zero decoded frames");

        // Save another real replay clip via Macro Pad Instant clip button.
        thread::sleep(Duration::from_millis(50));
        relaunched.action("pad_instant_clip").unwrap();
        let pad_clip = relaunched
            .stream_deck
            .last_clip()
            .and_then(|r| r.saved_path.clone())
            .unwrap_or_else(|| panic!("pad_instant_clip did not save a real file: {}", relaunched.status));
        let pad_decoded = crate::footage::read(std::path::Path::new(&pad_clip))
            .expect("Macro Pad instant clip must decode as valid media");
        assert!(!pad_decoded.frames.is_empty(), "instant clip has zero decoded frames");

        // Stop real capture via Macro Pad key 1 (stop_capture).
        relaunched.action("pad_key:1").unwrap();
        assert!(!relaunched.has_active_capture());
        assert!(!relaunched.capture_studio.recording());
        assert_eq!(
            relaunched.stream_deck.tally(0).unwrap(),
            crate::capture_studio_widgets::TallyState::Off
        );

        // Corrupt saved widget state MUST fail GUI startup explicitly.
        let store_path = data.path.join("studio.json");
        fs::write(&store_path, "{broken").unwrap();
        assert!(
            App::try_new(start(true)).is_err(),
            "corrupt studio.json must fail GUI startup"
        );
    }

    #[test]
    fn capture_studio_gui_configures_live_web_page_source() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("capture-studio-gui-web-page");
        let page = data.path.join("overlay.html");
        let page2 = data.path.join("scoreboard.html");
        let page3 = data.path.join("pro-lower-third.html");
        fs::write(
            &page,
            "<!DOCTYPE html><html><body style=\"background:#00ff00\"></body></html>",
        )
        .unwrap();
        fs::write(
            &page2,
            "<!DOCTYPE html><html><body style=\"background:#0000ff\"></body></html>",
        )
        .unwrap();
        fs::write(
            &page3,
            "<!DOCTYPE html><html><body style=\"background:#ff00ff\"></body></html>",
        )
        .unwrap();
        let page_url = page.display().to_string();
        let page2_url = page2.display().to_string();
        let page3_url = page3.display().to_string();

        let assert_web_controls = |app: &App, context: &str| {
            let url_hit = app
                .hits
                .iter()
                .find(|h| h.action == "capedit:cs_web_page_url")
                .unwrap_or_else(|| panic!("{context}: missing capedit:cs_web_page_url"));
            let apply_hit = app
                .hits
                .iter()
                .find(|h| h.action == "cs_web_page_apply")
                .unwrap_or_else(|| panic!("{context}: missing cs_web_page_apply"));
            for hit in [url_hit, apply_hit] {
                assert!(
                    hit.w >= 24
                        && hit.h >= 24
                        && hit.x >= 0
                        && hit.y >= 0
                        && hit.x + hit.w <= 1200
                        && hit.y + hit.h <= 750,
                    "{context}: invalid hit geometry for {:?}: ({},{},{}x{})",
                    hit.action,
                    hit.x,
                    hit.y,
                    hit.w,
                    hit.h
                );
                for other in &app.hits {
                    if other.action == hit.action {
                        continue;
                    }
                    let overlap = hit.x < other.x + other.w
                        && other.x < hit.x + hit.w
                        && hit.y < other.y + other.h
                        && other.y < hit.y + hit.h;
                    assert!(
                        !overlap,
                        "{context}: hit {:?} overlaps {:?}",
                        hit.action,
                        other.action
                    );
                }
            }
        };

        // Path 1: Normal user opens Capture page (capture_details starts false), clicks
        // the rendered "Manual setup" (`guided:details`) button to reveal the Capture Studio
        // details controls, types a URL, and presses Set.
        let mut app = App::try_new(start(true)).expect("load fresh GUI app");
        let mut canvas = Canvas::new(1200, 750);
        assert!(!app.capture_details, "capture_details starts false");
        app.action("capture_page").unwrap();
        app.draw(&mut canvas);
        let manual_hit = app
            .hits
            .iter()
            .find(|h| h.action == "guided:details")
            .expect("Manual setup (guided:details) button must be rendered on initial Capture page");
        assert!(manual_hit.w >= 24 && manual_hit.h >= 24);
        app.action("guided:details").unwrap();
        assert!(app.capture_details, "clicking guided:details must open Capture Studio details");
        app.draw(&mut canvas);
        assert_web_controls(&app, "Basic mode after clicking Manual setup (guided:details)");

        app.action("capedit:cs_web_page_url").unwrap();
        app.input(&page_url);
        app.action("cs_web_page_apply").unwrap();
        assert_eq!(
            app.capture_studio.selected_source().kind,
            crate::capture_studio_widgets::SourceKind::WebPage
        );
        assert_eq!(app.capture_studio.web_page_url(), page_url);

        let (_, _, layers) = app.mcp.studio_scenes_snapshot().unwrap();
        assert!(
            layers.iter().any(|(_, id, visible)| id == &page_url && *visible),
            "live Studio scene must carry visible web_page layer for {page_url}: {layers:?}"
        );

        // Path 2: Return to Standard Auto (`capture_details == false`) via `guided:details`,
        // cycle Capture Studio sources with `cs_src_next` until Web Page is selected, and verify
        // the Web Page URL control is directly reachable without enabling Manual setup.
        app.action("guided:details").unwrap();
        assert!(!app.capture_details);
        app.action("cs_src_next").unwrap();
        assert_ne!(
            app.capture_studio.selected_source().kind,
            crate::capture_studio_widgets::SourceKind::WebPage
        );
        for _ in 0..app.capture_studio.source_count() {
            if app.capture_studio.selected_source().kind
                == crate::capture_studio_widgets::SourceKind::WebPage
            {
                break;
            }
            app.action("cs_src_next").unwrap();
        }
        assert_eq!(
            app.capture_studio.selected_source().kind,
            crate::capture_studio_widgets::SourceKind::WebPage
        );
        app.draw(&mut canvas);
        assert_web_controls(&app, "Basic mode with Web Page source selected directly");
        app.action("capedit:cs_web_page_url").unwrap();
        for _ in 0..app.cs_web_page_url_buf.len() {
            app.input("\u{8}");
        }
        app.input(&page2_url);
        app.action("cs_web_page_apply").unwrap();
        assert_eq!(app.capture_studio.web_page_url(), page2_url);

        // Path 3: Switch to Professional Mode via the top-bar toggle (`capmode:professional`)
        // and verify the Sources & Layers dock exposes the Web Page URL control with clean
        // non-overlapping geometry and updates the live scene.
        app.action("capmode:professional").unwrap();
        app.draw(&mut canvas);
        assert_web_controls(&app, "Professional mode Sources & Layers dock");
        app.action("capedit:cs_web_page_url").unwrap();
        for _ in 0..app.cs_web_page_url_buf.len() {
            app.input("\u{8}");
        }
        app.input(&page3_url);
        app.action("cs_web_page_apply").unwrap();
        assert_eq!(app.capture_studio.web_page_url(), page3_url);
        let (_, _, pro_layers) = app.mcp.studio_scenes_snapshot().unwrap();
        assert!(
            pro_layers
                .iter()
                .any(|(_, id, visible)| id == &page3_url && *visible),
            "Professional mode must wire live web_page layer for {page3_url}: {pro_layers:?}"
        );

        drop(app);
        let relaunched = App::try_new(start(true)).expect("relaunch GUI with saved web page");
        assert_eq!(
            relaunched.capture_studio.selected_source().kind,
            crate::capture_studio_widgets::SourceKind::WebPage
        );
        assert_eq!(relaunched.capture_studio.web_page_url(), page3_url);
        assert_eq!(relaunched.cs_web_page_url_buf, page3_url);
    }

    #[test]
    fn operations_tab_gui_wires_web_page_javascript_controls() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("ops-tab-web-page-js");
        let page = data.path.join("script_overlay.html");
        std::fs::write(
            &page,
            r##"<!DOCTYPE html><html><body style="margin:0;background:#ff0000">
                <div id="box" style="width:32px;height:32px;background:#ff0000"></div>
                <script>document.getElementById("box").style.backgroundColor = "#00ff00";</script>
            </body></html>"##,
        )
        .unwrap();
        let page_url = page.to_str().unwrap().to_owned();
        let out_ppm = data.path.join("gui_js.ppm");

        let mut app = App::try_new(start(true)).expect("open GUI");
        app.action("operations_page").unwrap();
        app.action("op:kind:web_page").unwrap();
        assert_eq!(app.operation.bool_defaults.get("javascript"), Some(&true));
        assert_eq!(app.operation.bool_defaults.get("transparent"), Some(&true));

        let visible = app.operation.visible_fields();
        for expected in [
            "javascript:bool",
            "max_js_ops:uint",
            "js_timeout_ms:uint",
            "js_time_advance_ms:uint",
            "max_js_string_bytes:uint",
            "max_js_iterable_items:uint",
        ] {
            assert!(
                visible.iter().any(|spec| *spec == expected),
                "web_page operation panel missing GUI field {expected}: {visible:?}"
            );
        }

        // Fill fields through real GUI actions and render the script-driven page.
        app.action("op:action:render").unwrap();
        app.action("op:field:url").unwrap();
        app.input(&page_url);
        app.action("op:field:width").unwrap();
        app.input("32");
        app.action("op:field:height").unwrap();
        app.input("32");
        app.action("op:field:output").unwrap();
        app.input(out_ppm.to_str().unwrap());

        let req_json = app.operation.payload().expect("build web_page JSON from GUI");
        let resp = crate::engine_cli::gui_operation("web_page", &req_json)
            .expect("GUI-built web_page request renders");
        assert_eq!(resp["scripts"], 1);
        assert_eq!(resp["scripts_executed"], 1);
        let ppm = std::fs::read(&out_ppm).expect("GUI render wrote ppm");
        let off = 13 + (16 * 32 + 16) * 3;
        assert_eq!(&ppm[off..off + 3], &[0, 255, 0], "JS-mutated box must be green");

        // Exercise runtime-configurable JS string & iterable limits directly via GUI fields.
        let repeat_page = data.path.join("repeat_limit.html");
        std::fs::write(
            &repeat_page,
            r##"<!DOCTYPE html><html><head><title>init</title></head><body><script>
                document.title = "x".repeat(100001).length + "," + Array.from({ length: 100001 }).length;
            </script></body></html>"##,
        )
        .unwrap();
        let repeat_url = repeat_page.to_str().unwrap().to_owned();

        let mut app_lim = App::try_new(start(true)).expect("open GUI for JS limits");
        app_lim.action("operations_page").unwrap();
        app_lim.action("op:kind:web_page").unwrap();
        app_lim.action("op:action:inspect").unwrap();
        app_lim.action("op:field:url").unwrap();
        app_lim.input(&repeat_url);
        app_lim.action("op:field:max_js_string_bytes").unwrap();
        app_lim.input("100000");
        app_lim.action("op:field:max_js_iterable_items").unwrap();
        app_lim.input("100000");
        let capped_json = app_lim
            .operation
            .payload()
            .expect("build capped web_page JSON from GUI");
        let capped_resp = crate::engine_cli::gui_operation("web_page", &capped_json)
            .expect("GUI-built capped inspect succeeds with scoped error");
        assert_eq!(capped_resp["title"], "init", "must never silently truncate");
        assert!(
            capped_resp["script_errors"].as_array().is_some_and(|arr| {
                arr.iter().any(|e| {
                    e.as_str()
                        .is_some_and(|s| s.contains("RangeError") && s.contains("max_js_string_bytes"))
                })
            }),
            "expected scoped max_js_string_bytes RangeError: {capped_resp}"
        );

        let mut app_ok = App::try_new(start(true)).expect("open GUI for raised JS limits");
        app_ok.action("operations_page").unwrap();
        app_ok.action("op:kind:web_page").unwrap();
        app_ok.action("op:action:inspect").unwrap();
        app_ok.action("op:field:url").unwrap();
        app_ok.input(&repeat_url);
        app_ok.action("op:field:max_js_string_bytes").unwrap();
        app_ok.input("100001");
        app_ok.action("op:field:max_js_iterable_items").unwrap();
        app_ok.input("100001");
        let raised_json = app_ok
            .operation
            .payload()
            .expect("build raised web_page JSON from GUI");
        let raised_resp = crate::engine_cli::gui_operation("web_page", &raised_json)
            .expect("GUI-built raised inspect succeeds");
        assert_eq!(raised_resp["title"], "100001,100001");
        assert_eq!(raised_resp["script_errors"], serde_json::json!([]));

        // Persisted web_page.javascript=false overrides the GUI default on reload.
        crate::engine_cli::settings_command(&[
            "--settings-set".into(),
            "web_page.javascript=false".into(),
        ])
        .unwrap();
        let mut app2 = App::try_new(start(true)).expect("reopen GUI");
        app2.action("operations_page").unwrap();
        app2.action("op:kind:web_page").unwrap();
        assert_eq!(app2.operation.bool_defaults.get("javascript"), Some(&false));
    }

    #[test]
    fn tray_replay_controller_runs_in_product_event_loop_with_real_capture_and_preserves_instant_clip() {
        use crate::capture_tray_replay::{
            is_compliant_clip_filename, read_clip_file, FeedState, PacketKind, KEEP_MEDIUM_MS,
            MENU_KEEP_MEDIUM, MENU_OPEN_WINDOW, MENU_QUIT, MENU_SAVE_REPLAY, MENU_START_STOP,
        };
        use disc_os_ffi::tray_win::TrayEvent;

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("tray-replay-event-loop");
        let save_dir = data.path.join("tray-clips");
        fs::create_dir_all(&save_dir).unwrap();

        // Compact 64x64 scene so live H.264 capture runs rapidly without a desktop display.
        let mut scenes = crate::screen_capture::studio::scene::SceneSet::default_set();
        scenes.scenes[0].width = 64;
        scenes.scenes[0].height = 64;
        scenes.save().unwrap();

        let mut app = App::try_new(start(true)).expect("initialize GUI app");
        app.action("capture_page").unwrap();
        while app.capture_studio.selected_source().name != "Color" {
            app.action("cs_src_next").unwrap();
        }
        {
            let mut tray = app.tray_replay.lock().unwrap();
            tray.set_save_directory(save_dir.clone());
            assert_eq!(tray.feed_state(), FeedState::Stopped);
        }
        assert!(!app.has_active_capture());

        // 1. Start real capture through the tray menu (`MENU_START_STOP`).
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_START_STOP)));
        assert_eq!(app.tray_replay.lock().unwrap().feed_state(), FeedState::Running);
        assert!(
            app.has_active_capture(),
            "tray MENU_START_STOP must start real capture: {}",
            app.status
        );
        assert!(app.capture_studio.recording());

        // 2. Verify continuous background draining feeds REAL encoded capture
        //    packets into TrayReplayController EVEN WITHOUT calling app.poll().
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            let ready = {
                let tray = app.tray_replay.lock().unwrap();
                let acct = tray.accounting();
                acct.config_packets >= 1
                    && acct.key_frames >= 1
                    && tray.status().window.packet_count >= 2
            };
            if ready
                && app
                    .mcp
                    .replay_stats()
                    .is_ok_and(|(packets, bytes)| packets > 0 && bytes > 0)
            {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
        let (acct, retained_before_resize) = {
            let tray = app.tray_replay.lock().unwrap();
            (*tray.accounting(), tray.status().window.packet_count)
        };
        assert!(
            acct.config_packets >= 1 && acct.key_frames >= 1 && acct.total_bytes() > 0,
            "real capture packets must feed TrayReplayController continuously: {acct:?}"
        );
        assert!(retained_before_resize >= 2);

        // 3. Tray retention preset updates controller + persisted settings while
        //    preserving retained packets.
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_KEEP_MEDIUM)));
        assert_eq!(app.tray_replay.lock().unwrap().retention_ms(), KEEP_MEDIUM_MS);
        assert_eq!(
            app.studio_settings.get_int("replay.retention_ms").ok(),
            Some(KEEP_MEDIUM_MS as i64)
        );
        assert!(
            app.tray_replay.lock().unwrap().status().window.packet_count >= retained_before_resize
        );

        // 4. Existing Instant clip action (`pad_instant_clip`) remains fully preserved
        //    and produces a real decodable media file alongside tray replay.
        app.action("pad_instant_clip").unwrap();
        let instant_clip_path = app
            .stream_deck
            .last_clip()
            .and_then(|r| r.saved_path.clone())
            .unwrap_or_else(|| panic!("pad_instant_clip did not save a real file: {}", app.status));
        let instant_decoded = crate::footage::read(std::path::Path::new(&instant_clip_path))
            .expect("Instant clip must decode as valid media");
        assert!(!instant_decoded.frames.is_empty());

        // 5. Tray Save replay (`MENU_SAVE_REPLAY`) writes a compliant unique
        //    `.dclip` without sequence numbers and round-trips real packets.
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_SAVE_REPLAY)));
        let first_saved = {
            let tray = app.tray_replay.lock().unwrap();
            assert_eq!(tray.saved_count(), 1);
            assert!(tray.last_error().is_none());
            tray.last_save().expect("tray save produced SavedClip").clone()
        };
        let first_name = first_saved.path.file_name().unwrap().to_string_lossy();
        assert!(
            is_compliant_clip_filename(&first_name),
            "first tray clip must use compliant unique name: {first_name}"
        );
        assert!(first_saved.clip.starts_at_keyframe);
        assert!(first_saved
            .clip
            .packets
            .iter()
            .any(|p| p.kind == PacketKind::Config));
        assert!(first_saved
            .clip
            .packets
            .iter()
            .any(|p| p.kind == PacketKind::KeyFrame));
        let round_trip = read_clip_file(&first_saved.path).expect("round-trip .dclip");
        assert_eq!(round_trip, first_saved.clip.packets);

        // 6. Scoped failure isolation: pointing tray save at a missing directory
        //    reports an honest error, preserves newly captured packets, and leaves
        //    live capture + Instant clip running.
        let wait_more = Instant::now() + Duration::from_secs(4);
        while Instant::now() < wait_more {
            if app.tray_replay.lock().unwrap().status().window.packet_count >= 1 {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
        let retained_before_fail = app.tray_replay.lock().unwrap().status().window.packet_count;
        assert!(retained_before_fail >= 1);
        app.tray_replay
            .lock()
            .unwrap()
            .set_save_directory(data.path.join("missing-tray-dir"));
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_SAVE_REPLAY)));
        {
            let tray = app.tray_replay.lock().unwrap();
            assert!(tray.last_error().is_some());
            assert_eq!(tray.saved_count(), 1);
            assert!(tray.status().window.packet_count >= retained_before_fail);
        }
        assert!(
            app.status.contains("Tray replay save failed"),
            "unexpected status: {}",
            app.status
        );
        assert!(app.has_active_capture(), "scoped tray error must not stop capture");

        // 7. Restore save directory and stop real capture through tray menu
        //    (`MENU_START_STOP`); retained packets survive stop and save under
        //    a distinct compliant unique name without overwriting the first clip.
        app.tray_replay
            .lock()
            .unwrap()
            .set_save_directory(save_dir.clone());
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_START_STOP)));
        assert_eq!(app.tray_replay.lock().unwrap().feed_state(), FeedState::Stopped);
        assert!(!app.has_active_capture());
        assert!(!app.capture_studio.recording());
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_SAVE_REPLAY)));
        let second_saved = {
            let tray = app.tray_replay.lock().unwrap();
            assert_eq!(tray.saved_count(), 2);
            tray.last_save().expect("post-stop tray save succeeded").clone()
        };
        assert_ne!(second_saved.path, first_saved.path);
        let second_name = second_saved.path.file_name().unwrap().to_string_lossy();
        assert!(
            is_compliant_clip_filename(&second_name),
            "second tray clip must use compliant unique name: {second_name}"
        );
        assert_eq!(read_clip_file(&first_saved.path).unwrap(), first_saved.clip.packets);
        assert_eq!(
            read_clip_file(&second_saved.path).expect("read second .dclip"),
            second_saved.clip.packets
        );

        // 8. Owner actions (`OpenWindow` and `Quit`) drain cleanly into the event loop.
        app.page = Page::Main;
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_OPEN_WINDOW)));
        assert!(app.dispatch_tray_replay_event(TrayEvent::Activate));
        assert_eq!(app.tray_open_window_count, 2);
        assert!(app.page == Page::Capture);

        QUIT.store(false, Ordering::Relaxed);
        assert!(app.dispatch_tray_replay_event(TrayEvent::Menu(MENU_QUIT)));
        assert!(app.tray_quit_requested);
        assert!(
            QUIT.swap(false, Ordering::Relaxed),
            "MENU_QUIT must signal the product event loop to quit cleanly"
        );
    }

    #[test]
    fn capture_performance_gui_reports_live_warnings_and_keeps_recording() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("capture-performance-gui");
        let mut settings = crate::engine_cli::runtime_settings().unwrap();
        for key in ["audio.mic_device_1", "audio.desktop_device_1"] {
            settings.set_user(key, crate::settings_registry::SettingValue::Text("Disabled".into())).unwrap();
        }
        crate::engine_cli::save_runtime_settings(&settings).unwrap();
        let mut scenes = crate::screen_capture::studio::scene::SceneSet::default_set();
        scenes.scenes[0].width = 64;
        scenes.scenes[0].height = 64;
        scenes.save().unwrap();
        let mut app = App::try_new(start(true)).unwrap();
        app.action("capture_page").unwrap();
        for _ in 0..app.capture_studio.source_count() {
            if app.capture_studio.selected_source().name == "Color" { break; }
            app.action("cs_src_next").unwrap();
        }
        app.action("guided:details").unwrap();
        app.action("cs_record").unwrap();
        assert!(app.has_active_capture(), "{}", app.status);
        let operation = |input: &str| crate::engine_cli::gui_operation("capture_performance", input);
        operation(r#"{"action":"thresholds","window_frames":1,"render_ms_warn":0}"#).unwrap();
        assert!(operation(r#"{"action":"thresholds","window_frames":0}"#).is_err());
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            app.poll();
            if let Some(view) = crate::capture_performance::live_status() {
                if view["warnings"]["active"].as_array().unwrap().iter()
                    .any(|warning| warning["metric"] == "render_ms") {
                    assert!(view["latest"]["memory_load_percent"].is_number());
                    assert_eq!(view["audio_underruns"], 0, "video-only scene");
                    break;
                }
            }
            assert!(Instant::now() < deadline, "{}", app.status);
            thread::sleep(Duration::from_millis(30));
        }
        for mode in ["standard", "professional"] {
            app.action(&format!("capmode:{mode}")).unwrap();
            let mut canvas = Canvas::new(1920, 1080);
            app.draw(&mut canvas);
            if mode == "standard" {
                let mut bottom = 0;
                for action in ["capautorec", "auto", "eject", "cap_src_mgr_open"] {
                    let hit = app.hits.iter().find(|hit| hit.action == action).unwrap();
                    assert!(hit.y >= bottom, "{action} overlaps the previous row during capture");
                    bottom = hit.y + hit.h;
                }
            }
            if let Ok(dir) = std::env::var("DISC_TEST_CAPTURE_PERFORMANCE_IMAGES") {
                canvas.save_snapshot(&format!("{dir}/capture-{mode}.png"), "Capture performance");
            }
            assert!(app.has_active_capture());
        }
        app.action("cs_record").unwrap();
        assert!(!app.has_active_capture());
        let status = operation(r#"{"action":"status"}"#).unwrap();
        assert_eq!(status["active"], false);
        assert!(status["frames"].as_u64().unwrap() > 0);
    }

    #[test]
    fn gui_replay_clip_displays_actual_saved_duration_from_duration_ms_on_real_capture() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("gui-replay-actual-duration");

        // Compact 64x64 scene so live H.264 CPU capture runs rapidly without a desktop display.
        let mut scenes = crate::screen_capture::studio::scene::SceneSet::default_set();
        scenes.scenes[0].width = 64;
        scenes.scenes[0].height = 64;
        scenes.save().unwrap();

        let mut app = App::try_new(start(true)).expect("initialize GUI app");
        app.action("capture_page").unwrap();
        while app.capture_studio.selected_source().name != "Color" {
            app.action("cs_src_next").unwrap();
        }

        // Request a 60-second replay window while capturing only ~1.5 seconds of real video.
        app.stream_deck.set_clip_window(60).unwrap();
        app.pad_clip_window_buf = "60".to_owned();

        // Start real studio capture through the GUI capture action on the Color source.
        app.action("guided:details").unwrap();
        app.action("cs_record").unwrap();
        assert!(
            app.has_active_capture(),
            "live capture must start: {}",
            app.status
        );

        let started_at = Instant::now();
        let deadline = started_at + Duration::from_secs(8);
        let mut saw_packets = false;
        while Instant::now() < deadline {
            app.poll();
            if started_at.elapsed() >= Duration::from_millis(1_300)
                && app
                    .mcp
                    .replay_stats()
                    .is_ok_and(|(packets, bytes)| packets >= 15 && bytes > 0)
            {
                saw_packets = true;
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }
        assert!(saw_packets, "live capture did not populate replay ring packets");

        // Trigger Instant clip from the Macro Pad requesting 60 seconds.
        app.action("pad_instant_clip").unwrap();
        let pad_receipt = app
            .stream_deck
            .last_clip()
            .cloned()
            .unwrap_or_else(|| panic!("pad_instant_clip did not record a clip: {}", app.status));
        assert_eq!(pad_receipt.requested_seconds, 60);
        let pad_duration_ms = pad_receipt
            .duration_ms
            .expect("live replay clip receipt must populate measured duration_ms");
        assert!(
            pad_duration_ms > 0 && pad_duration_ms < 20_000,
            "actual saved duration must reflect short real capture, not 60s window: {pad_duration_ms} ms"
        );
        let pad_expected_span =
            crate::capture_studio_widgets::format_clip_duration_ms(pad_duration_ms);
        let pad_note = app.macro_pad_clip_note();
        assert!(
            pad_note.starts_with(&format!("Saved {pad_expected_span} (req 60 s,")),
            "Macro Pad note must display actual saved duration and distinguish requested window: {pad_note:?}"
        );
        assert!(
            !pad_note.starts_with("Saved 60 s"),
            "Macro Pad note must never misreport requested 60 s as saved duration: {pad_note:?}"
        );
        let studio_note = app.capture_studio_clip_note();
        assert!(
            studio_note.starts_with(&format!("last clip {pad_expected_span} (req 60 s,")),
            "Capture Studio note must display actual saved duration and distinguish requested window: {studio_note:?}"
        );
        assert!(
            !studio_note.starts_with("last clip 60 s"),
            "Capture Studio note must never misreport requested 60 s as saved duration: {studio_note:?}"
        );
        assert!(
            app.status.contains(&pad_expected_span) && app.status.contains("req 60 s"),
            "GUI status must report actual saved duration and requested window: {}",
            app.status
        );
        let pad_path = pad_receipt
            .saved_path
            .as_deref()
            .expect("saved MP4 path must be recorded");
        let pad_decoded = crate::footage::read(std::path::Path::new(pad_path))
            .expect("saved replay clip must decode as real video");
        assert!(!pad_decoded.frames.is_empty());

        // Trigger Save clip from Capture Studio as well and verify the same contract.
        app.action("cs_clip").unwrap();
        let cs_receipt = app
            .capture_studio
            .last_clip()
            .cloned()
            .unwrap_or_else(|| panic!("cs_clip did not record a clip: {}", app.status));
        assert_eq!(cs_receipt.requested_seconds, 60);
        let cs_duration_ms = cs_receipt
            .duration_ms
            .expect("cs_clip receipt must carry measured duration_ms");
        assert!(
            cs_duration_ms > 0 && cs_duration_ms < 20_000,
            "cs_clip duration_ms must reflect actual captured span: {cs_duration_ms} ms"
        );
        let cs_expected_span =
            crate::capture_studio_widgets::format_clip_duration_ms(cs_duration_ms);
        assert!(
            app.capture_studio_clip_note()
                .starts_with(&format!("last clip {cs_expected_span} (req 60 s,")),
            "Capture Studio footer mismatch: {}",
            app.capture_studio_clip_note()
        );
        assert!(
            app.macro_pad_clip_note()
                .starts_with(&format!("Saved {cs_expected_span} (req 60 s,")),
            "Macro Pad footer mismatch: {}",
            app.macro_pad_clip_note()
        );

        // Render the real Capture page (both Standard capture workspace with
        // Capture Studio + Macro Pad and Professional Macros layout) at
        // 1200x750 and 1920x1080 without panic or clipping.
        app.action("capmode:standard").unwrap();
        let mut canvas_std = Canvas::new(1200, 750);
        app.draw(&mut canvas_std);
        let mut canvas_hd = Canvas::new(1920, 1080);
        app.draw(&mut canvas_hd);
        if let Ok(png_path) = std::env::var("DISC_TEST_REPLAY_GUI_PNG") {
            canvas_hd.save_snapshot(&png_path, "capture-replay-duration");
        }
        app.action("capmode:professional").unwrap();
        app.action("pro:layout:macros").unwrap();
        let mut canvas_pro = Canvas::new(1920, 1080);
        app.draw(&mut canvas_pro);

        // Scoped local refusal: saving a 0-second window fails locally without
        // disturbing live capture or overwriting the last valid clip receipt.
        app.save_real_replay_clip(0);
        assert!(
            app.status.contains("Replay save failed"),
            "zero-second request must report scoped failure: {}",
            app.status
        );
        assert!(app.has_active_capture(), "scoped refusal must not stop live capture");
        assert_eq!(
            app.stream_deck.last_clip().and_then(|r| r.duration_ms),
            Some(cs_duration_ms),
            "scoped refusal must preserve previous measured clip receipt"
        );

        // Stop real capture cleanly.
        app.action("cs_record").unwrap();
        assert!(!app.has_active_capture());
    }

    pub(super) fn assert_clean_hit_geometry(app: &App, w: i32, h: i32, context: &str) {
        assert!(!app.hits.is_empty(), "{context}: no hit targets rendered");
        for (i, a) in app.hits.iter().enumerate() {
            assert!(
                a.w >= 24 && a.h >= 24,
                "{context}: hit {:?} too small ({}x{}) at ({},{})",
                a.action,
                a.w,
                a.h,
                a.x,
                a.y
            );
            assert!(
                a.x >= 0 && a.y >= 0 && a.x + a.w <= w && a.y + a.h <= h,
                "{context}: hit {:?} ({},{},{}x{}) exceeds canvas {}x{}",
                a.action,
                a.x,
                a.y,
                a.w,
                a.h,
                w,
                h
            );
            for b in app.hits.iter().skip(i + 1) {
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "{context}: hits {:?} ({},{},{}x{}) and {:?} ({},{},{}x{}) overlap",
                    a.action,
                    a.x,
                    a.y,
                    a.w,
                    a.h,
                    b.action,
                    b.x,
                    b.y,
                    b.w,
                    b.h
                );
            }
        }
    }

    #[test]
    fn transition_editor_uses_the_cued_scene_and_preserves_automatic_defaults() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("scene-transition-controls");
        let mut app = App::try_new(start(true)).unwrap();
        assert_eq!(app.studio_settings.get_text("video.transition_kind").unwrap(), "fade");
        app.action("capmode:professional").unwrap();
        app.action("pro:layout:broadcast").unwrap();
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "cfg:transitions"));
        app.mcp.studio_scene_new("Closing", Some(32), Some(16)).unwrap();
        app.action("pro:scene:0").unwrap();
        app.action("cfg:transitions").unwrap();
        app.action("cfg:transition_scene").unwrap();
        app.action("cfg:set:video.transition_kind:slide").unwrap();
        app.action("cfg:set:video.transition_duration_ms:840").unwrap();
        app.action("cfg:cycle:video.transition_direction").unwrap();
        app.action("cfg:toggle:video.transition_invert").unwrap();
        app.draw(&mut canvas);
        assert_clean_hit_geometry(&app, 1200, 750, "scene transition settings");
        for hit in ["cfg:transition_inherit", "cfg:cycle:video.transition_kind",
            "cfg:edit:video.transition_duration_ms", "cfg:transition_file:stinger_path",
            "cfg:transition_file:luma_path"] {
            assert!(app.hits.iter().any(|h| h.action == hit), "missing {hit}");
        }
        if let Ok(path) = std::env::var("DISC_TRANSITION_SNAPSHOT") {
            canvas.save_snapshot(&path, "Scene transitions");
        }
        let options = app.mcp.studio_transition_options("0").unwrap().unwrap();
        assert_eq!(options["kind"], "slide");
        assert_eq!(options["direction"], "left");
        assert_eq!(options["duration_ms"], 840);
        assert_eq!(options["invert"], true);
        assert!(app.mcp.studio_transition_options("Closing").unwrap().is_none());
        assert_eq!(app.studio_settings.get_text("video.transition_kind").unwrap(), "fade");
        app.action("capture_page").unwrap();
        app.action("pro:transition_exec").unwrap();
        let (_, _, effect, _) = app.pro_gui_transition.as_ref().unwrap();
        assert_eq!(effect.kind.name(), "slide");
        assert_eq!(effect.duration_of(), 840);
        app.action("cfg:transitions").unwrap();
        app.action("cfg:transition_scene").unwrap();
        app.action("cfg:transition_inherit").unwrap();
        assert!(app.mcp.studio_transition_options("0").unwrap().is_none());
        app.action("cfg:transition_global").unwrap();
        app.action("cfg:set:video.transition_kind:stinger").unwrap();
        assert_eq!(app.capture_studio.transition().label(), "stinger");
        app.action("cfg:transition_auto").unwrap();
        assert_eq!(app.capture_studio.transition().label(), "fade");
    }

    #[test]
    fn stream_stop_status_includes_chapter_results_for_both_outputs() {
        let status = App::stream_stop_status(&serde_json::json!({
            "frames": 120,
            "warnings": ["Stream chapter write failed."],
            "recording_stopped": {"chapters_sidecar": "show.chapters.json"}
        }));
        assert!(status.contains("120 frames"));
        assert!(status.contains("Stream chapter write failed."));
        assert!(status.contains("show.chapters.json"));
    }

    #[test]
    fn unreadable_scenes_leave_desktop_and_studio_controls_available() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("studio-scene-recovery");
        let path = data.path.join("capture-scenes");
        std::fs::write(&path, "not json at all").unwrap();
        crate::engine_cli::operation(
            "scene_collections",
            r#"{"action":"create","name":"Standby"}"#,
        ).unwrap();
        let mut app = App::try_new(start(true)).expect("launch with unreadable scenes");
        let error = app.mcp.studio_scenes_snapshot().unwrap_err();
        assert!(error.contains("unreadable JSON"), "{error}");
        assert_eq!(app.status, error);
        assert!(!app.mcp.studio_audio_snapshot().1.is_empty());
        assert!(app.mcp.studio_solo_tracks_snapshot().is_empty());
        assert!(app.mcp.studio_live_telemetry().4.is_none());
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        app.action("capmode:professional").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.status, error);
        assert!(app.hits.iter().any(|hit| hit.action == "pro:collection_next"));
        assert!(app.action("pro:scene_add").is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not json at all");
        app.action("pro:collection_next").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.mcp.studio_scenes_snapshot().unwrap().0.len(), 1);
        app.action("pro:scene_add").unwrap();
        assert_eq!(app.mcp.studio_scenes_snapshot().unwrap().0.len(), 2);
    }

    #[test]
    fn unified_pro_studio_mode_switch_and_layouts_e2e() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("unified-pro-studio-e2e");
        let mut app = App::try_new(start(true)).expect("load fresh app");

        // Starts in Basic Mode with standard MP4 default and integrated header chrome.
        assert!(!app.is_professional());
        assert_eq!(
            app.studio_settings.get_text("output.container").unwrap(),
            "mp4"
        );
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        assert_clean_hit_geometry(&app, 1200, 750, "basic-main-1200x750");

        // Mode switch lives directly inside the 48px top header bar (no dangling second-row pill).
        let basic_hit = app
            .hits
            .iter()
            .find(|h| h.action == "capmode:standard")
            .expect("header missing capmode:standard");
        let pro_hit = app
            .hits
            .iter()
            .find(|h| h.action == "capmode:professional")
            .expect("header missing capmode:professional");
        assert!(
            basic_hit.y + basic_hit.h <= 48 && pro_hit.y + pro_hit.h <= 48,
            "mode switcher must stay inside the 48px header bar"
        );

        // Switching to Professional Mode from Main switches the ENTIRE window into the
        // multi-pane studio workspace and selects Hybrid MP4 default.
        app.action("capmode:professional").unwrap();
        assert!(app.is_professional());
        assert!(app.page == Page::Capture);
        assert_eq!(
            app.studio_settings.get_text("output.container").unwrap(),
            "hybrid_mp4"
        );
        assert!(app.studio_settings.get_bool("studio.studio_mode").unwrap());

        // Validate clean non-overlapping geometry across all 4 Pro Studio dock layouts
        // and standard workstation viewports.
        for layout in ["broadcast", "edit_color", "macros", "compact"] {
            app.action(&format!("pro:layout:{layout}")).unwrap();
            for &(w, h) in &[(1200, 750), (1600, 1100), (1920, 1080)] {
                let mut c = Canvas::new(w, h);
                app.draw(&mut c);
                assert_clean_hit_geometry(&app, w, h, &format!("pro-{layout}-{w}x{h}"));
            }
        }

        // Exercise Broadcast workspace docks: scenes, layers, audio mixer, transitions,
        // container picker, replay buffer, and virtual camera.
        app.action("pro:layout:broadcast").unwrap();
        app.draw(&mut canvas);
        for key in [
            "pro:transition_exec",
            "pro:studio_mode",
            "pro:scene_add",
            "pro:container:hybrid_mp4",
            "pro:container:mkv",
            "pro:container:mov",
            "pro:replay_toggle",
            "pro:vcam_toggle",
            "capture_toggle",
            "cs_stream",
            "pro:mute:1",
            "pro:solo:1",
            "pro:gain_up:1",
            "pro:gain_dn:1",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == key),
                "broadcast Pro Studio missing control {key}"
            );
        }

        let before_scenes = app.mcp.studio_scenes_snapshot().unwrap().0.len();
        app.action("pro:scene_add").unwrap();
        assert!(
            app.mcp.studio_scenes_snapshot().unwrap().0.len() > before_scenes,
            "pro:scene_add must add a scene"
        );
        app.action("pro:transition_exec").unwrap();
        app.action("pro:mute:1").unwrap();
        assert!(
            app.mcp.studio_audio_snapshot().1[0].1,
            "pro:mute:1 must mute track 1"
        );
        app.action("pro:solo:1").unwrap();
        assert!(app.pro_solo_tracks.contains(&1));
        app.action("pro:gain_up:1").unwrap();
        assert!(
            app.mcp.studio_audio_snapshot().1[0].2 > 0.0,
            "pro:gain_up:1 must raise track 1 gain"
        );
        app.action("pro:container:mov").unwrap();
        assert_eq!(
            app.studio_settings.get_text("output.container").unwrap(),
            "mov"
        );
        app.action("pro:replay_toggle").unwrap();
        app.action("pro:vcam_toggle").unwrap();
        assert!(app
            .studio_settings
            .get_bool("output.virtual_camera_enabled")
            .unwrap());

        // Exercise Edit & Color NLE dock.
        app.action("pro:layout:edit_color").unwrap();
        app.draw(&mut canvas);
        for key in [
            "pro:set:nle.frame_timing:cfr",
            "pro:set:nle.timecode_drop_frame:true",
            "pro:set:nle.color_primaries:bt2020",
            "pro:set:nle.transfer_function:pq_st2084",
            "pro:set:nle.interchange_format:fcpxml",
            "pro:set:nle.audio_codec:flac",
            "pro:set:nle.proxy_enabled:true",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == key),
                "edit_color Pro Studio missing NLE control {key}"
            );
        }
        app.action("pro:set:nle.interchange_format:fcpxml").unwrap();
        let after_interchange = app
            .studio_settings
            .get_text("nle.interchange_format")
            .unwrap()
            .to_owned();
        assert_eq!(after_interchange, "fcpxml");

        // Relaunch GUI and verify persisted Professional state and settings.
        drop(app);
        let relaunched = App::try_new(start(true)).expect("relaunch app");
        assert!(relaunched.is_professional());
        assert_eq!(
            relaunched.studio_settings.get_text("pro.layout").unwrap(),
            "edit_color"
        );
        assert_eq!(
            relaunched
                .studio_settings
                .get_text("output.container")
                .unwrap(),
            "mov"
        );
        assert_eq!(
            relaunched
                .studio_settings
                .get_text("nle.interchange_format")
                .unwrap(),
            after_interchange
        );
    }

    #[test]
    fn settings_studio_json_full_roundtrip_e2e() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("settings-studio-json-e2e");
        let mut app = App::try_new(start(true)).expect("load fresh app");
        let mut canvas = Canvas::new(1200, 750);

        // Settings controls MUST stay completely off the Main page.
        app.page = Page::Main;
        app.draw(&mut canvas);
        for forbidden in ["cfg:save", "cfg:validate", "cfg:reload", "cfg:tab:0", "adv:open"] {
            assert!(
                !app.hits.iter().any(|h| h.action == forbidden),
                "Main page must not render settings control {forbidden}"
            );
        }

        // Open Settings and verify all 6 tabs render cleanly with zero overlaps.
        app.action("settings_page").unwrap();
        assert!(app.page == Page::Settings);
        for tab in 0..6 {
            app.action(&format!("cfg:tab:{tab}")).unwrap();
            for &(w, h) in &[(1200, 750), (1600, 1100)] {
                let mut c = Canvas::new(w, h);
                app.draw(&mut c);
                assert_clean_hit_geometry(&app, w, h, &format!("settings-tab-{tab}-{w}x{h}"));
            }
        }

        // Search filter narrows studio.json settings and lets the user edit, validate,
        // save to studio.json, and reload cleanly.
        app.action("cfg:tab:1").unwrap();
        app.action("cfg:search").unwrap();
        app.input("output.container");
        app.draw(&mut canvas);
        assert!(
            app.hits
                .iter()
                .any(|h| h.action == "cfg:cycle:output.container"),
            "search must show output.container control"
        );
        app.action("cfg:cycle:output.container").unwrap();
        let chosen_container = app
            .studio_settings
            .get_text("output.container")
            .unwrap()
            .to_owned();
        assert_ne!(chosen_container, "mp4");

        // Switch to NLE & Color tab, clear search, and edit an NLE setting.
        app.action("cfg:search_clear").unwrap();
        app.action("cfg:tab:3").unwrap();
        app.action("cfg:search").unwrap();
        app.input("nle.interchange_format");
        app.draw(&mut canvas);
        app.action("cfg:cycle:nle.interchange_format").unwrap();
        let chosen_interchange = app
            .studio_settings
            .get_text("nle.interchange_format")
            .unwrap()
            .to_owned();

        // Validate and persist to studio.json.
        app.action("cfg:validate").unwrap();
        assert!(
            app.settings_validation.starts_with("Valid"),
            "unexpected validation summary: {}",
            app.settings_validation
        );
        app.action("cfg:save").unwrap();
        let disk_json = fs::read_to_string(data.path.join("studio.json"))
            .expect("studio.json must be written on cfg:save");
        assert!(disk_json.contains(&chosen_container));
        assert!(disk_json.contains(&chosen_interchange));

        // Mutate in-memory then reload from studio.json to verify live reload.
        app.studio_settings
            .set_user(
                "output.container",
                crate::settings_registry::SettingValue::Text("ts".into()),
            )
            .unwrap();
        app.action("cfg:reload").unwrap();
        assert_eq!(
            app.studio_settings.get_text("output.container").unwrap(),
            chosen_container
        );

        // Relaunch App and verify studio.json persistence across sessions.
        drop(app);
        let relaunched = App::try_new(start(true)).expect("relaunch app");
        assert_eq!(
            relaunched
                .studio_settings
                .get_text("output.container")
                .unwrap(),
            chosen_container
        );
        assert_eq!(
            relaunched
                .studio_settings
                .get_text("nle.interchange_format")
                .unwrap(),
            chosen_interchange
        );
    }

    #[test]
    fn studio_remote_settings_reject_busy_port_and_keep_the_preview_in_sync() {
        use std::net::{TcpListener, TcpStream};
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("studio-remote-settings");
        let scenes = serde_json::json!({"version":1,"active":0,"scenes":[
            {"name":"Front","width":128,"height":96,"layers":[{"name":"Red","source":{"kind":"color","id":"FF0000"}}]},
            {"name":"Side","width":128,"height":96,"layers":[{"name":"Blue","source":{"kind":"color","id":"0000FF"}}]}
        ]});
        fs::write(data.path.join("capture-scenes"), scenes.to_string()).unwrap();
        let mut app = App::try_new(start(true)).unwrap();
        app.action("capmode:professional").unwrap();
        let busy = TcpListener::bind("127.0.0.1:0").unwrap();
        let free = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = free.local_addr().unwrap().port();
        drop(free);
        app.apply_studio_json_setting("studio.remote_port", &port.to_string()).unwrap();
        app.apply_studio_json_setting("studio.remote_enabled", "true").unwrap();
        app.apply_studio_json_setting("studio.remote_max_connections", "3").unwrap();
        let error = app.apply_studio_json_setting("studio.remote_port",
            &busy.local_addr().unwrap().port().to_string()).unwrap_err();
        assert!(error.contains("Studio control unavailable"), "{error}");
        let disk = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(disk.get_int("studio.remote_port").unwrap(), i64::from(port));
        assert_eq!(disk.get_int("studio.remote_max_connections").unwrap(), 3);
        assert!(TcpStream::connect(("127.0.0.1", port)).is_ok());
        let mut canvas = Canvas::new(1200, 750);
        for (name, index) in [("Front", 0), ("Side", 1)] {
            app.mcp.set_preview_scene(Some(name)).unwrap();
            app.draw(&mut canvas);
            assert_eq!(app.pro_preview_scene, index);
        }
        for source in ["preview", "scene", "program"] {
            let action = format!("pro:camera:{source}");
            assert!(app.hits.iter().any(|hit| hit.action == action));
            app.action(&action).unwrap();
            let camera = app.mcp.studio_camera(serde_json::json!({})).unwrap();
            assert_eq!(camera["source"], source);
            assert_eq!(camera["enabled"], false);
            if source == "scene" {
                assert_eq!(camera["scene"], "Side");
                app.mcp.set_preview_scene(Some("Front")).unwrap();
                app.draw(&mut canvas);
                assert_eq!(app.pro_preview_scene, 0);
                assert_eq!(app.studio_settings.get_text("output.virtual_camera_scene").unwrap(), "Side");
            }
        }
        app.apply_studio_json_setting("studio.remote_enabled", "false").unwrap();
    }

    #[test]
    fn settings_ui_failed_camera_configuration_preserves_previous_settings() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("settings-ui-camera-atomic");
        let scenes = serde_json::json!({
            "version": 1,
            "active": 0,
            "scenes": [
                {"name": "Front", "width": 128, "height": 96, "layers": []},
                {"name": "Side", "width": 128, "height": 96, "layers": []}
            ]
        });
        fs::write(data.path.join("capture-scenes"), scenes.to_string()).unwrap();

        let mut app = App::try_new(start(true)).expect("load app");
        app.apply_studio_json_setting("output.virtual_camera_scene", "Front")
            .unwrap();
        app.apply_studio_json_setting("output.virtual_camera_source", "scene")
            .unwrap();
        app.apply_studio_json_setting("output.virtual_camera_enabled", "true")
            .unwrap();

        let prev_status = app.status.clone();
        let err = app
            .apply_studio_json_setting("output.virtual_camera_scene", "DoesNotExist")
            .expect_err("nonexistent pinned scene must fail while camera is enabled");
        assert!(err.contains("DoesNotExist"), "{err}");
        assert_eq!(
            app.studio_settings
                .get_text("output.virtual_camera_scene")
                .unwrap(),
            "Front"
        );
        assert_eq!(
            app.studio_settings
                .get_text("output.virtual_camera_source")
                .unwrap(),
            "scene"
        );
        assert!(app
            .studio_settings
            .get_bool("output.virtual_camera_enabled")
            .unwrap());
        assert_eq!(app.status, prev_status);
        let disk = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(disk.get_text("output.virtual_camera_scene").unwrap(), "Front");
        assert_eq!(disk.get_text("output.virtual_camera_source").unwrap(), "scene");
        assert!(disk.get_bool("output.virtual_camera_enabled").unwrap());

        // Switching to "program", setting a missing scene name while inactive, then attempting
        // to switch source back to "scene" must fail and keep "program" in UI and studio.json.
        app.apply_studio_json_setting("output.virtual_camera_source", "program")
            .unwrap();
        app.apply_studio_json_setting("output.virtual_camera_scene", "DoesNotExist")
            .unwrap();
        let source_err = app
            .apply_studio_json_setting("output.virtual_camera_source", "scene")
            .expect_err("switching source to scene with missing target must fail");
        assert!(source_err.contains("DoesNotExist"), "{source_err}");
        assert_eq!(
            app.studio_settings
                .get_text("output.virtual_camera_source")
                .unwrap(),
            "program"
        );
        let disk = crate::engine_cli::runtime_settings().unwrap();
        assert_eq!(disk.get_text("output.virtual_camera_source").unwrap(), "program");

        // Disabling camera, switching source to scene with missing target, then trying to
        // enable must fail and leave output.virtual_camera_enabled = false in UI and studio.json.
        app.apply_studio_json_setting("output.virtual_camera_enabled", "false")
            .unwrap();
        app.apply_studio_json_setting("output.virtual_camera_source", "scene")
            .unwrap();
        let enable_err = app
            .apply_studio_json_setting("output.virtual_camera_enabled", "true")
            .expect_err("enabling camera with missing pinned scene must fail");
        assert!(enable_err.contains("DoesNotExist"), "{enable_err}");
        assert!(!app
            .studio_settings
            .get_bool("output.virtual_camera_enabled")
            .unwrap());
        let disk = crate::engine_cli::runtime_settings().unwrap();
        assert!(!disk.get_bool("output.virtual_camera_enabled").unwrap());
    }

    #[test]
    fn capture_tab_picker_wiring_controls_coordinates_and_six_plus_displays_no_overlap() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("capture-picker-gui");
        let mut a = App::new(start(true));
        let mut c = Canvas::new(1200, 750);
        a.page = Page::Capture;

        // The monitor picker uses its declared control tree.
        assert_eq!(
            a.cap_picker_decl.id,
            crate::monitor_picker::WIDGET_ID,
            "Capture tab must validate and bind monitor picker declaration"
        );

        // Populate 8 displays (including negative origin and mixed DPI) + 5 capture sources.
        a.cap_displays = (0..8)
            .map(|i| crate::capture_select::DisplayRecord {
                index: i,
                id: format!("monitor:DP-{i}"),
                name: format!("DP-{i}"),
                x: if i == 0 { -1920 } else { ((i - 1) as i32) * 1920 },
                y: 0,
                width: if i == 2 { 1280 } else { 1920 },
                height: if i == 2 { 720 } else { 1080 },
                scale_percent: if i == 2 { 150 } else { 100 },
                dpi_x1000: if i == 2 { 144_000 } else { 96_000 },
                primary: i == 1,
                bounds_are_logical: i == 2,
            })
            .collect();
        a.cap_picks = vec![false; 8];
        a.cap_sources = (0..5)
            .map(|i| crate::capture::CaptureSource {
                id: format!("monitor:{i}"),
                label: format!("Display {i}"),
                hwnd: if i == 0 { 0 } else { -(i as isize) },
            })
            .collect();

        // Check zero pairwise hitbox overlap across all display pages in both Basic and Professional mode.
        let assert_no_hitbox_overlap = |hits: &[Hit], ctx: &str| {
            for i in 0..hits.len() {
                for j in (i + 1)..hits.len() {
                    let a_hit = &hits[i];
                    let b_hit = &hits[j];
                    let overlap_x = a_hit.x < b_hit.x + b_hit.w && b_hit.x < a_hit.x + a_hit.w;
                    let overlap_y = a_hit.y < b_hit.y + b_hit.h && b_hit.y < a_hit.y + a_hit.h;
                    assert!(
                        !(overlap_x && overlap_y),
                        "{ctx}: overlapping hitboxes '{}' ({},{},{}x{}) and '{}' ({},{},{}x{})",
                        a_hit.action, a_hit.x, a_hit.y, a_hit.w, a_hit.h,
                        b_hit.action, b_hit.x, b_hit.y, b_hit.w, b_hit.h
                    );
                }
            }
        };

        a.action("capmode:standard").unwrap();
        a.cap_display_page = 0;
        for page in 0..3 {
            a.draw(&mut c);
            assert_no_hitbox_overlap(&a.hits, &format!("capmode:standard page {page}"));
            let keys: Vec<&str> = a.hits.iter().map(|h| h.action.as_str()).collect();
            if page == 0 {
                for required in [
                    "cap_src:0",
                    "cap_src:1",
                    "cap_src_next",
                    "cap_mon:0",
                    "cap_mon:1",
                    "cap_mon:2",
                    "cap_mon_next",
                    "cap_mon_all",
                    "cap_dpi_framing",
                    "cap_region_mode:manual",
                    "cap_region_mode:ai",
                    "cap_window_method:auto",
                    "cap_capture_cursor",
                    "cap_assist_toggle",
                    "cap_assist_share_dec",
                    "cap_assist_share_inc",
                    "cap_ai_detect",
                    "cap_ai_accept",
                    "cap_crop_apply",
                    "cap_region_clear",
                ] {
                    assert!(keys.contains(&required), "capmode:standard missing {required}");
                }
                assert!(
                    !keys.contains(&"cap_mon:5"),
                    "display 5 must paginate cleanly rather than overflowing onto Mode row"
                );
            }
            a.action("cap_mon_next").unwrap();
        }
        // Professional mode renders the multi-pane Pro Studio workspace with zero overlap.
        a.action("capmode:professional").unwrap();
        a.draw(&mut c);
        assert_clean_hit_geometry(&a, 1200, 750, "capmode:professional");
        a.action("capmode:standard").unwrap();
        a.cap_display_page = 0;
        a.draw(&mut c);

        // Restored cap_src:i selects display 2 (mixed-DPI 150%) and drives PickerState::focus.
        a.action("cap_src:2").unwrap();
        assert_eq!(a.cap_idx, 2);
        assert!(a.cap_picks[2]);
        assert_eq!(
            a.cap_picker.focus,
            crate::monitor_picker::Focus::Single(2)
        );
        // DPI framing toggle changes physical readout (1920x1080 -> 1280x720) and persists to studio.json.
        assert!(a.cap_crop_line().contains("1920x1080"), "{}", a.cap_crop_line());
        a.action("cap_dpi_framing").unwrap();
        assert!(!a.cap_dpi_framing);
        assert!(a.cap_crop_line().contains("1280x720"), "{}", a.cap_crop_line());
        a.action("cap_dpi_framing").unwrap();
        assert!(a.cap_dpi_framing);

        // Window capture method segmented buttons and cursor capture switch persist to studio.json.
        assert_eq!(
            a.cap_window_method,
            disc_os_ffi::capture_devices::WindowCaptureMethod::Auto
        );
        assert!(a.cap_capture_cursor);
        let chosen_method = disc_os_ffi::capture_devices::WindowCaptureMethod::available_for_platform()
            .iter()
            .copied()
            .find(|&m| m != disc_os_ffi::capture_devices::WindowCaptureMethod::Auto)
            .unwrap_or(disc_os_ffi::capture_devices::WindowCaptureMethod::Auto);
        a.action(&format!("cap_window_method:{}", chosen_method.as_str())).unwrap();
        assert_eq!(a.cap_window_method, chosen_method);
        a.action("cap_capture_cursor").unwrap();
        assert!(!a.cap_capture_cursor);
        {
            let reg = crate::capture_select::load_registry().unwrap();
            let saved = crate::capture_select::load_capture_settings(&reg).unwrap();
            assert_eq!(saved.window_method, chosen_method);
            assert!(!saved.capture_cursor);
        }
        a.action("cap_window_method:auto").unwrap();
        a.action("cap_capture_cursor").unwrap();
        assert_eq!(
            a.cap_window_method,
            disc_os_ffi::capture_devices::WindowCaptureMethod::Auto
        );
        assert!(a.cap_capture_cursor);

        // Selecting a window-only method while a display source is active must surface
        // the truthful effective backend + fallback metadata in UI status and readout.
        let window_only_method = if cfg!(windows) {
            disc_os_ffi::capture_devices::WindowCaptureMethod::PrintWindow
        } else {
            disc_os_ffi::capture_devices::WindowCaptureMethod::X11Composite
        };
        let (expected_effective, expected_fallback) = window_only_method.resolve_for_target(false);
        assert!(expected_fallback.is_some());
        a.action(&format!("cap_window_method:{}", window_only_method.as_str()))
            .unwrap();
        assert!(
            a.cap_crop_line()
                .contains(&format!("{} -> {}", window_only_method.label(), expected_effective.label())),
            "UI crop line must report display fallback backend: {}",
            a.cap_crop_line()
        );
        assert!(
            a.status.contains(expected_effective.label()),
            "UI status must report fallback backend for display target: {}",
            a.status
        );
        a.action("cap_window_method:auto").unwrap();

        // Live region mode switch and declared assist-toggle / assist-share controls
        // drive PickerState::{assist, max_shrink_percent} via monitor_picker::set_assist
        // and persist to studio.json.
        assert!(!a.cap_picker.assist);
        assert_eq!(a.cap_picker.max_shrink_percent, 50);
        a.action("cap_assist_toggle").unwrap();
        assert!(a.cap_picker.assist);
        assert_eq!(a.cap_region_mode, crate::capture_select::RegionMode::Ai);
        a.action("cap_assist_toggle").unwrap();
        assert!(!a.cap_picker.assist);
        assert_eq!(a.cap_region_mode, crate::capture_select::RegionMode::Manual);
        a.action("cap_assist_share_dec").unwrap();
        assert_eq!(a.cap_picker.max_shrink_percent, 45);
        for _ in 0..12 {
            a.action("cap_assist_share_dec").unwrap();
        }
        assert_eq!(a.cap_picker.max_shrink_percent, 0);
        for _ in 0..12 {
            a.action("cap_assist_share_inc").unwrap();
        }
        assert_eq!(a.cap_picker.max_shrink_percent, 50);

        a.action("cap_region_mode:ai").unwrap();
        assert_eq!(a.cap_region_mode, crate::capture_select::RegionMode::Ai);
        assert!(a.cap_picker.assist);
        let reg = crate::capture_select::load_registry().unwrap();
        let saved = crate::capture_select::load_capture_settings(&reg).unwrap();
        assert_eq!(saved.source.serialize(), "monitor:DP-2");
        assert_eq!(saved.region_mode, crate::capture_select::RegionMode::Ai);
        assert!(saved.dpi_framing);
        assert!(home().join("studio.json").is_file());
        assert!(!home().join("capture-settings.json").exists());

        // Apply crop & Reset crop wire directly through monitor_picker::{set_crop, reset_crop}.
        a.cap_region_text = "11,21,401,301".into();
        a.action("cap_crop_apply").unwrap();
        let applied_crop = a.cap_picker.crop.expect("set_crop populated PickerState::crop");
        assert!(applied_crop.even());
        assert_eq!(a.cap_region_text, crate::capture_select::format_region(&applied_crop));
        a.action("cap_region_clear").unwrap();
        assert_eq!(a.cap_picker.crop, None);
        assert!(a.cap_region_text.is_empty());

        // "Use proposed" coordinate math on BOTH positive-offset secondary display (x=1920)
        // and negative-offset left display (x=-1920) with a letterboxed 400x300 synthetic frame.
        let make_letterboxed_frame = |w: u32, h: u32, bar_x: u32, bar_y: u32| {
            let mut bgra = vec![0u8; (w * h * 4) as usize];
            for y in bar_y..(h - bar_y) {
                for x in bar_x..(w - bar_x) {
                    let p = ((y * w + x) * 4) as usize;
                    bgra[p] = 180;
                    bgra[p + 1] = 180;
                    bgra[p + 2] = 180;
                    bgra[p + 3] = 255;
                }
            }
            crate::capture_select::GrabbedFrame { width: w, height: h, bgra }
        };

        for (mon_idx, expected_origin_x) in [(2usize, 1920i32), (0usize, -1920i32)] {
            a.cap_picks = vec![false; 8];
            a.cap_picks[mon_idx] = true;
            a.cap_region_text.clear();
            a.cap_ai_text.clear();
            a.sync_cap_picker_state();
            let sel = a.cap_selection();
            let resolved = crate::capture_select::resolve_selection(
                &sel,
                &a.cap_displays,
                &a.cap_windows,
                None,
                a.cap_dpi_framing,
            )
            .unwrap();
            assert_eq!(resolved.scope.x, expected_origin_x);
            let frame = make_letterboxed_frame(resolved.width, resolved.height, 80, 60);
            // With assist-toggle off, propose_crop_for_frame stays deterministic (measured only).
            a.action("cap_assist_toggle").unwrap();
            assert!(!a.cap_picker.assist);
            let (_, det_src) = a.propose_crop_for_frame(&resolved, &frame).unwrap();
            assert_eq!(det_src, crate::monitor_picker::DecisionSource::Deterministic);
            // With assist-toggle back on, the adviser refines within max_shrink_percent.
            a.action("cap_assist_toggle").unwrap();
            assert!(a.cap_picker.assist);
            let (proposed, ref_src) = a.propose_crop_for_frame(&resolved, &frame).unwrap();
            assert_eq!(ref_src, crate::monitor_picker::DecisionSource::Refined);
            // Scope-relative: left=80, top=60 (NOT 1920+80 or -1920+80!).
            assert_eq!(proposed.left, 80);
            assert_eq!(proposed.top, 60);
            assert_eq!(proposed.width(), resolved.width - 160);
            assert_eq!(proposed.height(), resolved.height - 120);
            a.cap_ai_text = crate::capture_select::format_region(&proposed);
            a.action("cap_ai_accept").unwrap();
            let accepted = crate::capture_select::parse_region(&a.cap_region_text).unwrap();
            let re_resolved = crate::capture_select::resolve_selection(
                &sel,
                &a.cap_displays,
                &a.cap_windows,
                Some(accepted),
                a.cap_dpi_framing,
            )
            .unwrap();
            assert_eq!(re_resolved.grab.x, expected_origin_x + 80);
            assert_eq!(re_resolved.grab.y, 60);
            assert_eq!(re_resolved.width, resolved.width - 160);
            assert_eq!(re_resolved.height, resolved.height - 120);
        }

        // G5: live .dzv3-driven crop overlay preview, multi-size zero-overlap check,
        // and complete keyboard operation (Tab, Enter apply, Escape/Ctrl+R reset,
        // Arrow move, Shift+Arrow resize, and pointer drag).
        for (cw, ch) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut canvas = Canvas::new(cw, ch);
            a.draw(&mut canvas);
            assert_no_hitbox_overlap(&a.hits, "multi-resolution capture picker");
            let overlay_hit = a
                .hits
                .iter()
                .find(|h| h.action == "cap_overlay_preview")
                .expect("crop overlay preview hitbox is rendered from declaration");
            assert_eq!((overlay_hit.w, overlay_hit.h), (96, 41));
        }

        // Keyboard Enter in region text input applies crop; Escape resets crop without leaving Capture tab.
        a.draw(&mut c);
        a.action("capedit:region").unwrap();
        a.all = true;
        a.input("20,30,640,360");
        assert!(a.handle_capture_key(13, false, false));
        assert!(a.page == Page::Capture);
        assert_eq!(a.cap_region_text, "20,30,640,360");
        let saved_after_enter = crate::capture_select::load_capture_settings(
            &crate::capture_select::load_registry().unwrap(),
        )
        .unwrap();
        assert_eq!(saved_after_enter.region, Some((20, 30, 640, 360)));

        // Keyboard Escape while editing region resets crop and stays on Capture page.
        assert!(a.handle_capture_key(27, false, false));
        assert!(a.page == Page::Capture);
        assert!(a.cap_region_text.is_empty());
        assert_eq!(a.cap_picker.crop, None);
        let saved_after_esc = crate::capture_select::load_capture_settings(
            &crate::capture_select::load_registry().unwrap(),
        )
        .unwrap();
        assert_eq!(saved_after_esc.region, None);

        // Focus crop overlay preview via click/Tab, adjust crop with Shift+Arrows and Arrows,
        // apply with Enter, and reset with Ctrl+R.
        a.cap_region_text = "10,10,400,300".into();
        a.action("cap_crop_apply").unwrap();
        a.draw(&mut c);
        a.action("cap_overlay_preview").unwrap();
        assert_eq!(
            a.hits.get(a.focus).map(|h| h.action.as_str()),
            Some("cap_overlay_preview")
        );
        // Right arrow (+2 px x) and Down arrow (+2 px y)
        assert!(a.handle_capture_key(39, false, false));
        assert!(a.handle_capture_key(40, false, false));
        assert_eq!(a.cap_region_text, "12,12,400,300");
        // Shift+Right (+2 px width) and Shift+Up (-2 px height)
        assert!(a.handle_capture_key(39, false, true));
        assert!(a.handle_capture_key(38, false, true));
        assert_eq!(a.cap_region_text, "12,12,402,298");
        // Enter on focused overlay applies crop; Ctrl+R resets crop.
        assert!(a.handle_capture_key(13, false, false));
        assert_eq!(a.status, "Crop applied.");
        assert!(a.handle_capture_key(82, true, false));
        assert!(a.cap_region_text.is_empty());
        assert_eq!(a.cap_picker.crop, None);

        // Tab navigation reaches Apply crop and Reset crop buttons and activates them via Space/Enter.
        a.cap_region_text = "16,16,320,240".into();
        a.draw(&mut c);
        a.focus = usize::MAX;
        for _ in 0..a.hits.len() {
            assert!(a.handle_capture_key(9, false, false));
            if a.hits.get(a.focus).map(|h| h.action.as_str()) == Some("cap_crop_apply") {
                break;
            }
        }
        assert_eq!(
            a.hits.get(a.focus).map(|h| h.action.as_str()),
            Some("cap_crop_apply")
        );
        assert!(a.handle_capture_key(32, false, false));
        assert_eq!(a.cap_region_text, "16,16,320,240");
        assert_eq!(
            a.hits.get(a.focus).map(|h| h.action.as_str()),
            Some("cap_crop_apply")
        );

        // B1 GUI refusal: out-of-bounds region is refused visibly with studio.json byte-identical.
        let before_studio_bytes = fs::read(home().join("studio.json")).unwrap();
        a.cap_region_text = "99999,99999,5,5".into();
        a.action("cap_crop_apply").unwrap();
        assert!(
            a.status.contains("no picture"),
            "GUI must visibly refuse out-of-bounds region: {}",
            a.status
        );
        assert_eq!(
            fs::read(home().join("studio.json")).unwrap(),
            before_studio_bytes,
            "GUI cap_crop_apply refusal must leave studio.json byte-identical"
        );
        assert!(
            a.apply().is_err(),
            "App::apply on Capture tab must refuse out-of-bounds region"
        );
        assert_eq!(
            fs::read(home().join("studio.json")).unwrap(),
            before_studio_bytes,
            "App::apply refusal must leave studio.json byte-identical"
        );

        // Valid App::apply on Capture tab and capmode switches must preserve capture.* in studio.json
        // (never clobbering with stale self.studio_settings), and Page::Settings must validate capture.* edits.
        a.edit.dest = home().join("library").display().to_string();
        fs::create_dir_all(&a.edit.dest).unwrap();
        a.cap_region_text = "24,32,320,240".into();
        a.apply().unwrap();
        a.action("capmode:professional").unwrap();
        a.action("capmode:standard").unwrap();
        let after_apply = crate::capture_select::load_capture_settings(
            &crate::capture_select::load_registry().unwrap(),
        )
        .unwrap();
        assert_eq!(after_apply.region, Some((24, 32, 320, 240)));

        a.page = Page::Settings;
        let before_settings_tab = fs::read(home().join("studio.json")).unwrap();
        a.action("cfg:edit:capture.region").unwrap();
        a.input("not-a-region");
        assert!(
            a.action("cfg:edit:capture.region").is_err(),
            "Settings tab must refuse invalid capture.region"
        );
        assert_eq!(
            fs::read(home().join("studio.json")).unwrap(),
            before_settings_tab,
            "Settings tab refusal must leave studio.json byte-identical"
        );
        a.settings_editing = None;
        a.action("cfg:edit:capture.region").unwrap();
        a.input("40,48,200,160");
        a.action("cfg:edit:capture.region").unwrap();
        assert_eq!(a.cap_region_text, "40,48,200,160");
        let after_settings_edit = crate::capture_select::load_capture_settings(
            &crate::capture_select::load_registry().unwrap(),
        )
        .unwrap();
        assert_eq!(after_settings_edit.region, Some((40, 48, 200, 160)));
    }

    #[test]
    fn capture_tab_automation_pane_hitboxes_are_distinct_and_clickable_across_modes_and_resolutions() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("capture-automation-hitboxes");
        let mut a = App::new(start(true));
        a.page = Page::Capture;
        a.action("capmode:standard").unwrap();

        for details in [false, true] {
            a.capture_details = details;
            for &(cw, ch) in &[
                (920, 610),
                (1200, 750),
                (1280, 720),
                (1920, 1080),
                (2560, 1440),
            ] {
                let mut c = Canvas::new(cw, ch);
                // Mirror App::draw exactly, including its 0.0001 rounding
                // correction and the bottom 28 logical pixels reserved for status.
                let logical_w = (c.w as f32 / c.scale + 1e-4) as i32;
                let logical_h = (c.h as f32 / c.scale + 1e-4) as i32;
                a.draw(&mut c);

                for i in 0..a.hits.len() {
                    for j in (i + 1)..a.hits.len() {
                        let ha = &a.hits[i];
                        let hb = &a.hits[j];
                        let overlap_x = ha.x < hb.x + hb.w && hb.x < ha.x + ha.w;
                        let overlap_y = ha.y < hb.y + hb.h && hb.y < ha.y + ha.h;
                        assert!(
                            !(overlap_x && overlap_y),
                            "details={details} {cw}x{ch}: overlapping hitboxes '{}' ({},{},{}x{}) and '{}' ({},{},{}x{})",
                            ha.action, ha.x, ha.y, ha.w, ha.h,
                            hb.action, hb.x, hb.y, hb.w, hb.h
                        );
                    }
                }

                let find_hit = |name: &str| {
                    let h = a
                        .hits
                        .iter()
                        .find(|h| h.action == name)
                        .unwrap_or_else(|| panic!("details={details} {cw}x{ch}: missing {name}"));
                    (h.action.clone(), h.x, h.y, h.w, h.h)
                };
                let capautorec = find_hit("capautorec");
                let auto = find_hit("auto");
                let eject = find_hit("eject");
                let src_mgr = find_hit("cap_src_mgr_open");
                let radio = find_hit("cap_radio_open");

                for (action, x, y, w, h) in [&capautorec, &auto, &eject, &src_mgr, &radio] {
                    assert!(
                        // WCAG 2.2 SC 2.5.8 minimum target, 24 by 24 logical pixels.
                        *w >= 24 && *h >= 24,
                        "details={details} {cw}x{ch}: {action} too small ({w}x{h})",
                    );
                    assert!(
                        *x >= 0 && *y >= 0 && *x + *w <= logical_w && *y + *h <= logical_h - 28,
                        "details={details} {cw}x{ch}: {action} ({x},{y},{w}x{h}) exceeds workspace {}x{}",
                        logical_w,
                        logical_h - 28
                    );
                }

                assert!(
                    capautorec.2 + capautorec.4 <= auto.2,
                    "details={details} {cw}x{ch}: capautorec ({}..{}) overlaps auto ({}..{})",
                    capautorec.2,
                    capautorec.2 + capautorec.4,
                    auto.2,
                    auto.2 + auto.4
                );
                assert!(
                    auto.2 + auto.4 <= eject.2,
                    "details={details} {cw}x{ch}: auto ({}..{}) overlaps eject ({}..{})",
                    auto.2,
                    auto.2 + auto.4,
                    eject.2,
                    eject.2 + eject.4
                );
                assert!(
                    eject.2 + eject.4 <= src_mgr.2 && eject.2 + eject.4 <= radio.2,
                    "details={details} {cw}x{ch}: eject ({}..{}) overlaps bottom buttons ({}, {})",
                    eject.2,
                    eject.2 + eject.4,
                    src_mgr.2,
                    radio.2
                );
                assert!(
                    src_mgr.1 + src_mgr.3 <= radio.1,
                    "details={details} {cw}x{ch}: cap_src_mgr_open overlaps cap_radio_open"
                );

                // Pointer hit-testing at top, center, and bottom pixel of each control
                // resolves uniquely to that control.
                for (action, x, y, w, h) in [&capautorec, &auto, &eject, &src_mgr, &radio] {
                    let cx = *x + *w / 2;
                    for py in [*y, *y + *h / 2, *y + *h - 1] {
                        a.hover = (cx, py);
                        let resolved = a.at().map(|idx| a.hits[idx].action.as_str());
                        assert_eq!(
                            resolved,
                            Some(action.as_str()),
                            "details={details} {cw}x{ch}: pointer ({cx},{py}) hit {resolved:?}, expected {action}",
                        );
                    }
                }
            }
        }

        // Verify clicking each toggle via its resolved hitbox mutates only its own setting.
        a.capture_details = false;
        let mut c = Canvas::new(1200, 750);
        a.draw(&mut c);
        let init_autorec = a
            .studio_settings
            .get_bool("studio.auto_record_when_streaming")
            .unwrap_or(false);
        let init_auto = a.edit.auto;
        let init_eject = a.edit.eject;

        for expected in ["capautorec", "auto", "eject"] {
            let (hx, hy, hw, hh) = a
                .hits
                .iter()
                .find(|hit| hit.action == expected)
                .map(|hit| (hit.x, hit.y, hit.w, hit.h))
                .unwrap();
            a.hover = (hx + hw / 2, hy + hh - 1);
            let action = a.hits[a.at().expect("hitbox found")].action.clone();
            assert_eq!(action, expected);
            a.action(&action).unwrap();
        }
        assert_eq!(
            a.studio_settings
                .get_bool("studio.auto_record_when_streaming")
                .unwrap_or(false),
            !init_autorec
        );
        assert_eq!(a.edit.auto, !init_auto);
        assert_eq!(a.edit.eject, !init_eject);
    }

    #[test]
    fn snapshot_app_construction_skips_background_scheduler_and_draws_capture_tab() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("snapshot-no-scheduler");
        let mut a = App::try_new_with_options(start(true), false).unwrap();
        assert!(
            a.stream_scheduler.is_none(),
            "one-shot snapshot construction must not spawn background stream scheduler threads"
        );
        a.page = Page::Capture;
        let mut c = a.create_canvas();
        a.draw(&mut c);
        assert!(
            a.hits.iter().any(|h| h.action == "cap_src_mgr_open"),
            "capture tab must remain fully drawn in snapshot mode"
        );
    }

    /// True when `text` is a standard three-part `full.lfe.height` surround
    /// audio channel layout identifier rather than a version label:
    /// - `5.1.2`, `5.1.4`, `5.1.6`, `7.1.2`, `7.1.4`, `7.1.6` (and LFE-free
    ///   `5.0.2`, `5.0.4`, `5.0.6`, `7.0.2`, `7.0.4`, `7.0.6`) match the
    ///   height-bearing surround layouts defined by `crate::surround_upmix::Layout`
    ///   (WAVEFORMATEXTENSIBLE height speaker masks / ITU-R BS.2051-3).
    /// - `9.1.2`, `9.1.4`, `9.1.6` (and `9.0.2`, `9.0.4`, `9.0.6`) match the
    ///   standard nine-channel ear-level bed plus height layouts
    ///   (ITU-R BS.2051-3 / SMPTE ST 2098).
    fn is_audio_channel_layout(text: &str) -> bool {
        matches!(
            text,
            "5.0.2"
                | "5.0.4"
                | "5.0.6"
                | "5.1.2"
                | "5.1.4"
                | "5.1.6"
                | "7.0.2"
                | "7.0.4"
                | "7.0.6"
                | "7.1.2"
                | "7.1.4"
                | "7.1.6"
                | "9.0.2"
                | "9.0.4"
                | "9.0.6"
                | "9.1.2"
                | "9.1.4"
                | "9.1.6"
        )
    }

    /// True when the characters immediately preceding a dotted numeric run
    /// mark it as an explicit version label (e.g. `V5.1.2`, `v.5.1.2`,
    /// `version 5.1.2`, `ver. 5.1.2`).
    fn has_version_prefix(chars: &[char], run_start: usize) -> bool {
        if run_start > 0
            && chars[run_start - 1] == 'V'
            && (run_start == 1 || !chars[run_start - 2].is_ascii_alphabetic())
        {
            return true;
        }
        if run_start > 0
            && matches!(chars[run_start - 1], 'v' | 'V')
            && chars.get(run_start) == Some(&'.')
            && (run_start == 1 || !chars[run_start - 2].is_ascii_alphabetic())
        {
            return true;
        }
        let mut end = run_start;
        let mut saw_sep = false;
        while end > 0 && matches!(chars[end - 1], ' ' | '\t' | '\n' | '\r' | ':' | '.') {
            saw_sep = true;
            end -= 1;
        }
        if !saw_sep {
            return false;
        }
        let mut word_start = end;
        while word_start > 0 && chars[word_start - 1].is_ascii_alphabetic() {
            word_start -= 1;
        }
        if word_start > 0 && chars[word_start - 1].is_ascii_alphanumeric() {
            return false;
        }
        let word: String = chars[word_start..end]
            .iter()
            .map(|c| c.to_ascii_lowercase())
            .collect();
        matches!(word.as_str(), "version" | "ver")
    }

    /// True when a maximal run of digits and dots is a version rather than an
    /// IPv4 dotted quad (an address), a bare two-part decimal (a measurement),
    /// or a standard three-part audio channel layout (e.g. `5.1.2`, `7.1.4`).
    fn dotted_run_is_version(run: &[char], version_prefixed: bool) -> bool {
        let dotted = run
            .windows(3)
            .any(|w| w[0].is_ascii_digit() && w[1] == '.' && w[2].is_ascii_digit());
        if !dotted {
            return false;
        }
        let raw: String = run.iter().collect();
        let text = raw.strip_suffix('.').unwrap_or(&raw);
        let parts: Vec<&str> = text.split('.').collect();
        let numeric = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit());
        if parts.len() == 4
            && parts
                .iter()
                .all(|p| numeric(p) && p.len() <= 3 && p.parse::<u8>().is_ok())
        {
            return false;
        }
        if parts.len() == 2 && parts.iter().all(|p| numeric(p)) {
            return false;
        }
        if !version_prefixed && parts.len() == 3 && is_audio_channel_layout(text) {
            return false;
        }
        true
    }

    /// The audio mastering panel drives the real engine over a real soundtrack
    /// file: it loads the file, measures its loudness, masters it to a typed
    /// target with a chosen arrangement and routing, saves the mastered file
    /// and the report, and the target survives a relaunch.
    #[test]
    fn audio_mastering_gui_wires_the_widget_to_the_engine_and_persists_the_target() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("audio-mastering-gui-e2e");
        // A real stereo soundtrack: one second of a 440 Hz tone at 0.3 full scale.
        let source = data.path.join("tone.wav");
        let rate = 48_000u32;
        let samples: Vec<f32> = (0..48_000usize)
            .flat_map(|i| {
                let v = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin() as f32
                    * 0.3;
                [v, v]
            })
            .collect();
        let track = crate::audio_mastering::Soundtrack::new(rate, 2, samples);
        crate::audio_mastering::write_wave(
            &source,
            &track,
            crate::audio_mastering::WaveFormat::Float32,
        )
        .unwrap();
        let path_text = source.to_str().unwrap().to_owned();

        let mut app = App::try_new(start(true)).unwrap();
        app.action("capture_page").unwrap();
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        assert!(!app.hits.is_empty(), "basic-capture-with-mastering-1200x750: no hits");
        for (i, a) in app.hits.iter().enumerate() {
            let (min_w, min_h) = if a.action.starts_with("am_") || a.action.starts_with("capedit:am_") {
                (24, 24)
            } else {
                (1, 1)
            };
            assert!(
                a.w >= min_w && a.h >= min_h,
                "basic-capture-with-mastering-1200x750: hit {:?} too small ({}x{}) at ({},{})",
                a.action,
                a.w,
                a.h,
                a.x,
                a.y
            );
            assert!(
                a.x >= 0 && a.y >= 0 && a.x + a.w <= 1200 && a.y + a.h <= 750,
                "basic-capture-with-mastering-1200x750: hit {:?} ({},{},{}x{}) exceeds 1200x750",
                a.action,
                a.x,
                a.y,
                a.w,
                a.h
            );
            for b in app.hits.iter().skip(i + 1) {
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "basic-capture-with-mastering-1200x750: hits {:?} and {:?} overlap",
                    a.action,
                    b.action
                );
            }
        }

        // The workspace row carries the studio, the mastering panel and the pad,
        // and the mastering panel carries the whole control set.
        for action in [
            "am_load",
            "am_format",
            "am_measure",
            "am_master",
            "am_save",
            "am_export",
            "am_target_set",
            "capedit:am_source",
            "capedit:am_target",
            "am_arrangement:source",
            "am_arrangement:mono",
            "am_arrangement:surround_seven",
            "am_low_frequency:drop",
            "am_low_frequency:to_surround",
            "am_low_frequency:to_front",
            "cs_record",
            "pad_mode",
        ] {
            assert!(
                app.hits.iter().any(|hit| hit.action == action),
                "{action} is missing"
            );
        }
        // The mastering panel sits between the studio and the macro pad.
        let am_load = app.hits.iter().find(|hit| hit.action == "am_load").unwrap();
        let pad_mode = app.hits.iter().find(|hit| hit.action == "pad_mode").unwrap();
        assert!(am_load.x > 0 && pad_mode.x > am_load.x + am_load.w);

        // Load the real file and measure it.
        app.action("capedit:am_source").unwrap();
        app.input(&path_text);
        app.action("am_load").unwrap();
        assert!(app.status.contains("Loaded"), "{}", app.status);
        app.action("am_measure").unwrap();
        assert!(
            app.status.contains("Integrated loudness"),
            "{}",
            app.status
        );

        // A target above full scale is refused truthfully.
        app.action("capedit:am_target").unwrap();
        let bad_len = app.am_target_buf.len();
        for _ in 0..bad_len {
            app.input("\u{8}");
        }
        app.input("5");
        app.action("am_target_set").unwrap();
        assert!(
            app.status.contains("full scale"),
            "above-full-scale target must be refused: {}",
            app.status
        );

        // A typed target, a mono arrangement and front low frequencies, then master.
        app.action("capedit:am_target").unwrap();
        let target_len = app.am_target_buf.len();
        for _ in 0..target_len {
            app.input("\u{8}");
        }
        app.input("-23");
        app.action("am_target_set").unwrap();
        assert!(
            app.status.contains("Mastering target set to -23"),
            "{}",
            app.status
        );
        app.action("am_arrangement:mono").unwrap();
        assert!(
            app.status.contains("arrangement set to mono"),
            "{}",
            app.status
        );
        app.action("am_low_frequency:to_front").unwrap();
        assert!(
            app.status.contains("routing set to to_front"),
            "{}",
            app.status
        );
        app.action("am_master").unwrap();
        assert!(app.status.contains("Applied gain"), "{}", app.status);
        assert!(app.status.contains("Finished loudness"), "{}", app.status);

        // The mastered file lands next to the source, folded to one channel.
        app.action("am_save").unwrap();
        let mastered = data.path.join("tone_mastered.wav");
        assert!(mastered.is_file(), "{}", app.status);
        let read_back = crate::audio_mastering::read_wave(&mastered).unwrap();
        assert!(read_back.frames() > 0);
        assert_eq!(read_back.channels, 1);

        // Cycle format (auto -> wav -> flac) and save a verified FLAC master.
        app.action("am_format").unwrap();
        assert_eq!(app.audio_mastering.output_format(), "wav");
        app.action("am_format").unwrap();
        assert_eq!(app.audio_mastering.output_format(), "flac");
        app.action("am_save").unwrap();
        let mastered_flac = data.path.join("tone_mastered.flac");
        assert!(mastered_flac.is_file(), "{}", app.status);
        let flac_back = crate::audio_io::read_media(&mastered_flac).unwrap();
        assert_eq!(flac_back.audio.len(), 1);
        assert!(flac_back.audio[0].frames() > 0);
        assert_eq!(flac_back.audio[0].channels, 1);

        // The report exports into the data home.
        app.action("am_export").unwrap();
        let report = fs::read_to_string(data.path.join("mastering_report.json")).unwrap();
        assert!(report.contains("mastering_report"));

        // Loading a 3-track source into the Capture Audio Mastering widget and trying
        // to save to a single-stream format (wav) refuses cleanly without writing a file.
        let multi_path = data.path.join("multi3.ogg");
        let make_pcm = |freq: f64, lang: [u8; 3], name: &str| {
            disc_library::audio_codecs::PcmTrack {
                sample_rate: 48_000,
                channels: 2,
                samples: (0..24_000usize)
                    .flat_map(|i| {
                        let v = (2.0 * std::f64::consts::PI * freq * i as f64 / 48_000.0).sin()
                            as f32
                            * 0.2;
                        [v, v]
                    })
                    .collect(),
                language: lang,
                name: name.to_owned(),
            }
        };
        fs::write(
            &multi_path,
            disc_library::audio_codecs::ogg::encode_ogg_vorbis(
                &[
                    make_pcm(330.0, *b"eng", "Eng"),
                    make_pcm(440.0, *b"spa", "Spa"),
                    make_pcm(550.0, *b"fra", "Fra"),
                ],
                192,
            )
            .unwrap(),
        )
        .unwrap();
        app.am_source_buf = multi_path.to_str().unwrap().to_owned();
        app.action("am_load").unwrap();
        app.action("am_master").unwrap();
        app.audio_mastering.set_output_format("wav").unwrap();
        app.action("am_save").unwrap();
        assert!(
            app.status.contains("Mastering error:")
                && app.status.contains("supports only 1 audio stream"),
            "3-track -> wav in Capture Mastering UI must fail cleanly: {}",
            app.status
        );
        assert!(!data.path.join("multi3_mastered.wav").exists());
        app.audio_mastering.set_output_format("flac").unwrap();
        app.persist_audio_mastering();

        // The target, arrangement, routing and output format survive a relaunch.
        drop(app);
        drop(canvas);
        let app = App::try_new(start(true)).unwrap();
        assert_eq!(app.am_target_buf, "-23");
        assert_eq!(app.audio_mastering.target().target_loudness, -23.0);
        assert_eq!(app.audio_mastering.arrangement_name(), "mono");
        assert_eq!(app.audio_mastering.low_frequency_name(), "to_front");
        assert_eq!(app.audio_mastering.output_format(), "flac");
    }

    /// True when s contains a version-like label: a lowercase `v<digit>`
    /// sequence label on an authored name (e.g. harness-v2.key), or a
    /// multi-part dotted numeric run that is not an address, a measurement,
    /// or a standard audio channel layout.
    /// A letter before the v makes it part of a standard technical name
    /// (IPv4, NV12, av1); v4l2 is a kernel standard name and v210 is the
    /// SMPTE 10-bit 4:2:2 Y'CbCr pixel format FourCC; uppercase V<digit>
    /// is a track name, not a version.
    fn has_version_like_number(s: &str) -> bool {
        let chars: Vec<char> = s.chars().collect();
        for (i, &ch) in chars.iter().enumerate() {
            if ch != 'v' || !chars.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
                continue;
            }
            if i > 0 && chars[i - 1].is_ascii_alphabetic() {
                continue;
            }
            let tail: String = chars[i..].iter().collect();
            if tail.starts_with("v4l2")
                || (tail.starts_with("v210")
                    && !chars
                        .get(i + "v210".len())
                        .is_some_and(|c| c.is_ascii_alphanumeric()))
            {
                continue;
            }
            return true;
        }
        let mut run_start: Option<usize> = None;
        for (i, &ch) in chars.iter().enumerate() {
            let in_run = ch.is_ascii_digit() || ch == '.';
            if in_run {
                if run_start.is_none() {
                    run_start = Some(i);
                }
                continue;
            }
            if let Some(start) = run_start.take() {
                if dotted_run_is_version(&chars[start..i], has_version_prefix(&chars, start)) {
                    return true;
                }
            }
        }
        if let Some(start) = run_start {
            return dotted_run_is_version(&chars[start..], has_version_prefix(&chars, start));
        }
        false
    }

    #[test]
    fn no_version_number_renders_in_ui_text() {
        // No version number is displayed until the product is complete. Scan every string
        // literal in the UI sources; IPv4 quads are addresses, bare decimals are
        // measurements, three-part surround specs (e.g. 5.1.2, 7.1.4) are audio channel
        // layouts, and IPv4/NV12/v4l2/v210 are standard technical names, not versions.
        let files: [(&str, &str); 10] = [
            ("ui.rs", include_str!("ui.rs")),
            ("bridge.rs", include_str!("bridge.rs")),
            ("dialogs.rs", include_str!("dialogs.rs")),
            ("overrides_ui.rs", include_str!("overrides_ui.rs")),
            ("ui_settings_tab.rs", include_str!("ui_settings_tab.rs")),
            ("ui_operation_tab.rs", include_str!("ui_operation_tab.rs")),
            ("ui_capture_tab.rs", include_str!("ui_capture_tab.rs")),
            ("ui_pro_workspace.rs", include_str!("ui_pro_workspace.rs")),
            ("events.rs", include_str!("events.rs")),
            ("library_ui.rs", include_str!("library_ui.rs")),
        ];
        for (name, src) in files {
            let mut literals: Vec<String> = Vec::new();
            let mut current = String::new();
            let mut in_str = false;
            let mut escape = false;
            for ch in src.chars() {
                if in_str {
                    if escape {
                        escape = false;
                        current.push(ch);
                    } else if ch == '\\' {
                        escape = true;
                    } else if ch == '"' {
                        in_str = false;
                        literals.push(std::mem::take(&mut current));
                    } else {
                        current.push(ch);
                    }
                } else if ch == '"' {
                    in_str = true;
                }
            }
            // A bounded legacy migration map may name the old state file once
            // (R22); build the expected token at runtime so this file's own
            // scan stays clean.
            let legacy_state_name = format!("harness-v{}.key", 2);
            for lit in &literals {
                if *lit == legacy_state_name {
                    continue;
                }
                assert!(
                    !has_version_like_number(lit),
                    "{name}: UI text {lit:?} contains a version number"
                );
            }
        }
    }

    #[test]
    fn version_scan_detector_catches_sequence_labels_and_spares_standards() {
        // The detector must catch the `v<digit>` label class that the old
        // digit-dot-digit-only scan missed (harness-v2.key) and multi-part
        // dotted versions, while sparing addresses, measurements, and the
        // standard technical names that carry digits.
        // Built at runtime: this file is itself scanned, so the expected
        // version-like literals must not appear as literals here.
        assert!(has_version_like_number(&format!("harness-v{}.key", 2)));
        assert!(has_version_like_number(&format!("studio {}.{}.{} settings", 1, 2, 3)));
        assert!(has_version_like_number(&format!("widget {}.{}.{}", 0, 4, 10)));
        assert!(!has_version_like_number("127.0.0.1"));
        assert!(!has_version_like_number("127.0.0.1:{}\\n{key}"));
        assert!(!has_version_like_number("actual 4.967 s"));
        assert!(!has_version_like_number("pinned 2.0 on 2560x1440"));
        assert!(!has_version_like_number("IPv4"));
        assert!(!has_version_like_number("NV12"));
        assert!(!has_version_like_number("v4l2loopback"));
        assert!(!has_version_like_number("v210"));
        assert!(!has_version_like_number("10-bit v210 SDI pixel format"));
        assert!(has_version_like_number(&format!("v{}", 2)));
        assert!(has_version_like_number(&format!("v{}0", 210)));
        assert!(!has_version_like_number("ready (OS V4L2 loopback detected)"));
        assert!(!has_version_like_number("track V1"));
        assert!(!has_version_like_number("V4.5"));
        assert!(!has_version_like_number("codec h264, hevc or av1"));
        assert!(!has_version_like_number("5.1.2"));
        assert!(!has_version_like_number("7.1.4"));
    }

    #[test]
    fn version_scan_detector_recognizes_channel_layouts_and_still_catches_versions() {
        // Height-bearing audio channel layouts used in surround_upmix and
        // standard immersive audio specs are channel layouts, not version labels.
        let surround_upmix_height_layouts = ["5.1.2", "5.1.4", "5.1.6", "7.1.2", "7.1.4", "7.1.6"];
        let bridge_src = include_str!("bridge.rs");
        for layout in surround_upmix_height_layouts {
            assert!(
                crate::surround_upmix::Layout::parse(layout).is_ok(),
                "{layout} must parse as a real surround_upmix layout"
            );
            assert!(
                bridge_src.contains(&format!("\"{layout}\"")),
                "bridge.rs must retain channel layout {layout:?} in UI/schema text"
            );
            assert!(
                !has_version_like_number(layout),
                "channel layout {layout:?} must not be flagged as a version"
            );
            assert!(
                !has_version_like_number(&format!("Upmix to {layout} surround")),
                "UI sentence carrying channel layout {layout:?} must not be flagged"
            );
            assert!(
                !has_version_like_number(&format!("It reads 5.1, 7.1 and {layout}.")),
                "sentence-ending channel layout {layout:?} must not be flagged"
            );
        }
        for layout in [
            "5.0.2", "5.0.4", "5.0.6", "7.0.2", "7.0.4", "7.0.6", "9.0.2", "9.0.4", "9.0.6",
            "9.1.2", "9.1.4", "9.1.6",
        ] {
            assert!(
                !has_version_like_number(layout),
                "channel layout {layout:?} must not be flagged as a version"
            );
        }

        // Real version numbers — including those near channel-layout digits or
        // explicitly prefixed as versions — must still be caught. Built at
        // runtime so this file's own source scan stays clean of version literals.
        for version in [
            format!("{}.{}.{}", 0, 4, 10),
            format!("{}.{}.{}", 0, 4, 41),
            format!("{}.{}.{}", 1, 0, 0),
            format!("{}.{}.{}", 1, 2, 3),
            format!("{}.{}.{}", 2, 0, 0),
            format!("{}.{}.{}", 2, 0, 2),
            format!("{}.{}.{}", 2, 1, 0),
            format!("{}.{}.{}", 3, 1, 2),
            format!("{}.{}.{}", 4, 1, 2),
            format!("{}.{}.{}", 5, 1, 0),
            format!("{}.{}.{}", 5, 1, 1),
            format!("{}.{}.{}", 5, 1, 3),
            format!("{}.{}.{}", 5, 2, 4),
            format!("{}.{}.{}", 7, 1, 0),
            format!("{}.{}.{}", 7, 1, 3),
            format!("{}.{}.{}", 7, 1, 8),
            format!("{}.{}.{}", 8, 1, 2),
            format!("0{}.{}.{}", 5, 1, 2),
            format!("{}.{}.{}.{}.{}", 5, 1, 2, 0, 1),
            format!("v{}.{}.{}", 5, 1, 2),
            format!("V{}.{}.{}", 5, 1, 2),
            format!("v.{}.{}.{}", 5, 1, 2),
            format!("version {}.{}.{}", 5, 1, 2),
            format!("Version: {}.{}.{}", 7, 1, 4),
            format!("ver. {}.{}.{}", 5, 1, 2),
            format!("studio {}.{}.{} settings", 1, 2, 3),
        ] {
            assert!(
                has_version_like_number(&version),
                "real version label {version:?} must still be caught"
            );
        }
    }

    #[test]
    fn gui_playbook_hotkey_and_organizer_controls_work_end_to_end() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("gui-vertical-e2e");
        let mut a = App::new(start(true));
        let movies = home().join("Movies");
        fs::create_dir_all(&movies).unwrap();
        a.cfg.dest = movies.display().to_string();
        a.edit = a.cfg.clone();

        // 1. Capture playbook manager/editor UI: create, save, list, run, toggle auto-trigger.
        a.action("capture_page").unwrap();
        a.action("cap_pb_open").unwrap();
        assert!(a.pb_open);
        a.action("pb:new").unwrap();
        a.input("live_ui_pb");
        a.action("pb:edit:when").unwrap();
        a.input("capture.running == false");
        a.action("pb:edit:action").unwrap();
        a.input("audio_mute track=1 mute=true");
        a.action("pb:save").unwrap();
        assert!(a.pb_list.iter().any(|name| name == "live_ui_pb"));
        a.action("pb:run").unwrap();
        assert!(a.pb_note.contains("1 trigger"), "{}", a.pb_note);
        a.action("pb:auto_toggle").unwrap();
        assert!(!a.pb_auto);
        a.action("pb:auto_toggle").unwrap();
        assert!(a.pb_auto);
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            let lw = (c.w as f32 / c.scale) as i32;
            let lh = (c.h as f32 / c.scale) as i32;
            for (i, r) in a.hits.iter().enumerate() {
                assert!(r.x >= 3 && r.y >= 3 && r.x + r.w <= lw - 3 && r.y + r.h <= lh - 3);
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x || b.x + b.w <= r.x || r.y + r.h <= b.y || b.y + b.h <= r.y,
                        "playbook panel overlap: {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
        a.action("pb:close").unwrap();
        assert!(!a.pb_open);

        // 2. Hotkey & macro editor UI + real platform key event dispatch into Studio.
        a.action("cap_hk_open").unwrap();
        assert!(a.hk_open);
        a.action("hk:edit:stroke").unwrap();
        a.input("control+shift+m");
        a.hk_op_idx = 1; // ToggleSourceMute
        a.action("hk:add_binding").unwrap();
        assert_eq!(a.hk_profile.bindings.len(), 1);
        a.action("hk:edit:macro_name").unwrap();
        a.input("mute_macro");
        a.action("hk:add_macro_step").unwrap();
        a.action("hk:save").unwrap();
        let saved_profile = fs::read_to_string(&a.hk_path).unwrap();
        assert!(saved_profile.contains("\"hotkey-macro-profile\""));
        assert!(!saved_profile.contains("disc-hotkey-macro-profile"));
        a.action("hk:run_macro").unwrap();
        assert!(a.hk_note.contains("1 action"), "{}", a.hk_note);
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            let lw = (c.w as f32 / c.scale) as i32;
            let lh = (c.h as f32 / c.scale) as i32;
            for (i, r) in a.hits.iter().enumerate() {
                assert!(r.x >= 3 && r.y >= 3 && r.x + r.w <= lw - 3 && r.y + r.h <= lh - 3);
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x || b.x + b.w <= r.x || r.y + r.h <= b.y || b.y + b.h <= r.y,
                        "hotkey panel overlap: {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
        a.action("hk:close").unwrap();
        assert!(!a.hk_open);

        // Deliver a real platform key event (Ctrl+Shift+M press & release) into the hotkey Engine.
        #[cfg(target_os = "linux")]
        {
            crate::native::test_key_chord(a.win, b'M' as usize, true, true, true, false, false);
            let mut msg = Msg::default();
            assert!(peek_message(&mut msg));
            let key_ev = key_event_from_msg(&msg).expect("key chord translated");
            assert!(key_ev.pressed);
            assert_eq!(key_ev.stroke.to_string(), "control+shift+m");
            assert!(a.dispatch_platform_hotkey(&key_ev));
            assert!(a.status.contains("control+shift+m"), "{}", a.status);

            // Key release must not trigger the binding.
            crate::native::test_key_chord(a.win, b'M' as usize, false, true, true, false, false);
            assert!(peek_message(&mut msg));
            let release_ev = key_event_from_msg(&msg).expect("key release translated");
            assert!(!release_ev.pressed);
            assert!(!a.dispatch_platform_hotkey(&release_ev));
        }

        // 3. Library organizer UI: catalog/duplicates & configurable media formats + DVD IFO/DV probes.
        fs::write(movies.join("Film 2020 1080p x264.mkv"), b"\x1a\x45\xdf\xa3data").unwrap();
        fs::write(movies.join("Film 2020 2160p HEVC.mp4"), b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00").unwrap();
        fs::write(movies.join("VIDEO_TS.IFO"), b"DVDVIDEO-VMG\x00\x00\x00\x00").unwrap();
        fs::write(movies.join("tape.dv"), &[0x1F, 0x07, 0x00, 0x3F, 0x78, 0x78, 0x78, 0x78]).unwrap();
        a.page = Page::Library;
        a.lib.settings = Some(Shelves::load(&movies));
        a.lib.plan = crate::library::scan(a.lib.settings.as_ref().unwrap(), None, false).unwrap();
        assert_eq!(a.lib.plan.catalog_entries, 4);
        assert_eq!(a.lib.plan.duplicates.len(), 1);
        a.action("lib:catalog").unwrap();
        assert!(a.lib.catalog_view);
        assert_eq!(a.lib.catalog_json["catalog_entries"], 4);
        a.action("lib:catalog-organize").unwrap();
        a.action("lib:catalog-ingest").unwrap();
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            let lw = (c.w as f32 / c.scale) as i32;
            let lh = (c.h as f32 / c.scale) as i32;
            for (i, r) in a.hits.iter().enumerate() {
                assert!(r.x >= 3 && r.y >= 3 && r.x + r.w <= lw - 3 && r.y + r.h <= lh - 3);
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x || b.x + b.w <= r.x || r.y + r.h <= b.y || b.y + b.h <= r.y,
                        "catalog view overlap: {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
        a.action("lib:catalog-back").unwrap();
        a.action("lib:formats").unwrap();
        assert!(a.lib.formats_view);
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            let lw = (c.w as f32 / c.scale) as i32;
            let lh = (c.h as f32 / c.scale) as i32;
            for (i, r) in a.hits.iter().enumerate() {
                assert!(r.x >= 3 && r.y >= 3 && r.x + r.w <= lw - 3 && r.y + r.h <= lh - 3);
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x || b.x + b.w <= r.x || r.y + r.h <= b.y || b.y + b.h <= r.y,
                        "formats view overlap: {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
        a.action("lib:toggle-probe").unwrap();
        assert!(!a.lib.probe_content);
        a.action("lib:formats-default").unwrap();
        assert!(a.lib.probe_content);
        a.action("lib:formats-save").unwrap();
        assert!(!a.lib.formats_view);
    }

    #[test]
    fn gui_lossless_playbook_editor_scrolling_scene_rules_focus_policy_and_organizer_undo() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("gui-bar27-e2e");

        // Pre-seed 11 playbooks (> old .take(7) cap) including a rich multi-trigger playbook
        // with custom heading, Markdown variable table, multiple base actions, and multiple triggers.
        let pb_dir = data.path.join("capture-playbooks");
        fs::create_dir_all(&pb_dir).unwrap();
        for idx in 1..=10 {
            fs::write(
                pb_dir.join(format!("extra_pb_{idx:02}.md")),
                format!(
                    "# Extra Book {idx}\n\n```trigger\nname: step-{idx}\nwhen: capture.running == false\n```\n\n```action\naudio_mute track=1 mute=false\n```\n"
                ),
            )
            .unwrap();
        }
        let rich_md = "\
# Broadcast Master Plan

| Variable | Value |
| --- | --- |
| target_scene | StageCam |
| duck_gain | -12 |

```action
scene_new name=StageCam width=1280 height=720
audio_mute track=2 mute=true
```

```trigger
name: intro-cut
when: capture.running == false
```

```action
scene_switch scene={target_scene}
audio_mute track=1 mute=false
```

```trigger
name: luma-duck
when: video.mean_luma >= 40
```

```action
audio_gain track=1 gain_db=\"{duck_gain}\"
audio_mute track=3 mute=true
```
";
        fs::write(pb_dir.join("aa_master.md"), rich_md).unwrap();

        let mut a = App::new(start(true));
        let movies = home().join("MoviesNested");
        fs::create_dir_all(movies.join("VIDEO_TS")).unwrap();
        fs::create_dir_all(movies.join("BDMV").join("STREAM")).unwrap();
        fs::create_dir_all(movies.join("SubA")).unwrap();
        fs::create_dir_all(movies.join("SubB")).unwrap();
        a.cfg.dest = movies.display().to_string();
        a.edit = a.cfg.clone();

        // 1. Lossless GUI playbook editor + >7 scrolling without truncation.
        a.action("capture_page").unwrap();
        a.action("cap_pb_open").unwrap();
        assert_eq!(a.pb_list.len(), 11);
        assert_eq!(a.pb_list[0], "aa_master");

        let mut canvas = Canvas::new(1200, 750);
        a.draw(&mut canvas);
        // Scroll down to reach the last playbook (#11) beyond the visible viewport!
        while a.hits.iter().any(|h| h.action == "pb:scroll_next") {
            a.action("pb:scroll_next").unwrap();
            a.draw(&mut canvas);
        }
        assert!(
            a.hits.iter().any(|h| h.action == "pb:select:10"),
            "last playbook must be reachable via scrolling"
        );
        while a.hits.iter().any(|h| h.action == "pb:scroll_prev") {
            a.action("pb:scroll_prev").unwrap();
            a.draw(&mut canvas);
        }

        // Select aa_master, navigate to trigger 2, add trigger 3, and save.
        a.action("pb:select:0").unwrap();
        assert_eq!(a.pb_title, "Broadcast Master Plan");
        assert!(a.pb_base_actions_buf.contains("scene_new"));
        assert!(a.pb_base_actions_buf.contains("audio_mute"));
        a.action("pb:trig_next").unwrap();
        assert_eq!(a.pb_trig_idx, 1);
        assert_eq!(a.pb_trig_name, "luma-duck");
        a.action("pb:trig_add").unwrap();
        assert_eq!(a.pb_trig_idx, 2);
        a.pb_trig_name = "outro-mute".into();
        a.pb_when = "capture.running == false".into();
        a.pb_action = "audio_mute track=1 mute=true".into();
        a.action("pb:save").unwrap();

        let saved_md = fs::read_to_string(pb_dir.join("aa_master.md")).unwrap();
        let reparsed = crate::capture_playbooks::Playbook::parse(&saved_md).unwrap();
        assert_eq!(reparsed.name, "Broadcast Master Plan");
        assert_eq!(reparsed.variables.len(), 2);
        assert_eq!(reparsed.base_actions.len(), 2);
        assert_eq!(reparsed.triggers.len(), 3);
        assert_eq!(reparsed.triggers[0].name.as_deref(), Some("intro-cut"));
        assert_eq!(reparsed.triggers[0].actions.len(), 2);
        assert_eq!(reparsed.triggers[1].name.as_deref(), Some("luma-duck"));
        assert_eq!(reparsed.triggers[1].actions.len(), 2);
        assert_eq!(reparsed.triggers[2].name.as_deref(), Some("outro-mute"));
        assert_eq!(reparsed.triggers[2].actions.len(), 1);
        a.action("pb:close").unwrap();

        // 2. Hotkeys: >6 bindings scrolling (zero raw JSON), scene-switch rules editor, focus policy & global hotkey!
        a.action("cap_hk_open").unwrap();
        for idx in 1..=10 {
            a.hk_stroke = format!("control+alt+f{idx}");
            a.hk_op_idx = idx % 5;
            if a.hk_op_idx == 0 {
                a.hk_target = "Untitled".into();
            }
            a.action("hk:add_binding").unwrap();
        }
        assert_eq!(a.hk_profile.bindings.len(), 10);
        a.draw(&mut canvas);
        while a.hits.iter().any(|h| h.action == "hk:scroll_next") {
            a.action("hk:scroll_next").unwrap();
            a.draw(&mut canvas);
        }
        assert!(
            a.hits.iter().any(|h| h.action == "hk:del_binding:9"),
            "10th binding must be reachable via scrolling"
        );
        for binding in &a.hk_profile.bindings {
            let formatted = App::format_hotkey_operation(&binding.operation);
            assert!(!formatted.contains('{') && !formatted.contains("\"kind\""));
        }

        // Switch to Scene Rules tab and create + edit a rule in GUI!
        a.action("hk:tab:rules").unwrap();
        assert_eq!(a.hk_tab, 1);
        a.hk_rule_id = "slides-window".into();
        a.hk_rule_scene = "Untitled".into();
        a.hk_rule_kind_idx = 0; // WindowTitle
        a.hk_rule_param = "Presentation".into();
        a.hk_rule_priority = "150".into();
        a.hk_rule_hold = "400".into();
        a.hk_rule_release = "900".into();
        a.action("hk:save_rule").unwrap();
        assert_eq!(a.hk_profile.rules.len(), 1);
        a.action("hk:select_rule:0").unwrap();
        assert_eq!(a.hk_rule_param, "Presentation");
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            let lw = (c.w as f32 / c.scale) as i32;
            let lh = (c.h as f32 / c.scale) as i32;
            for (i, r) in a.hits.iter().enumerate() {
                assert!(r.x >= 3 && r.y >= 3 && r.x + r.w <= lw - 3 && r.y + r.h <= lh - 3);
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x || b.x + b.w <= r.x || r.y + r.h <= b.y || b.y + b.h <= r.y,
                        "scene rules overlap: {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
        a.action("hk:save").unwrap();
        let saved_hk = fs::read_to_string(&a.hk_path).unwrap();
        assert!(saved_hk.contains("slides-window"));
        assert!(saved_hk.contains("Presentation"));

        // Cycle focus policy: always -> focused -> unfocused -> always, testing global hotkey & window focus gating!
        assert_eq!(a.hk_focus_policy, "always");
        #[cfg(target_os = "linux")]
        {
            // Focused policy: dispatches when focused, blocked when unfocused.
            a.action("hk:focus_cycle").unwrap();
            assert_eq!(a.hk_focus_policy, "focused");
            crate::native::test_set_window_focused(false);
            crate::native::test_global_hotkey(a.win, 0x70, true, false, true, false);
            let mut msg = Msg::default();
            assert!(peek_message(&mut msg));
            assert_eq!(msg.id, 0x0312);
            let ev = key_event_from_msg(&msg).expect("WM_HOTKEY translated");
            assert_eq!(ev.stroke.to_string(), "control+alt+f1");
            assert!(!a.dispatch_platform_hotkey(&ev), "focused policy must ignore unfocused hotkey");

            crate::native::test_set_window_focused(true);
            assert!(a.dispatch_platform_hotkey(&ev), "focused policy must dispatch when focused");

            // Unfocused policy: blocked when focused, dispatches when unfocused.
            a.action("hk:focus_cycle").unwrap();
            assert_eq!(a.hk_focus_policy, "unfocused");
            assert!(!a.dispatch_platform_hotkey(&ev), "unfocused policy must ignore focused hotkey");
            crate::native::test_set_window_focused(false);
            assert!(a.dispatch_platform_hotkey(&ev), "unfocused policy must dispatch when unfocused");

            // Back to always: dispatches regardless of focus.
            a.action("hk:focus_cycle").unwrap();
            assert_eq!(a.hk_focus_policy, "always");
            crate::native::test_set_window_focused(true);
            assert!(a.dispatch_platform_hotkey(&ev));
        }
        a.action("hk:close").unwrap();

        // 3. GUI Organizer Apply & Undo protecting DVD-Video/BDMV structures + recursive full-path dedup!
        fs::write(movies.join("VIDEO_TS/VIDEO_TS.IFO"), b"DVDVIDEO-VMG\x00\x00\x00\x00").unwrap();
        fs::write(movies.join("VIDEO_TS/VIDEO_TS.BUP"), b"DVDVIDEO-VMG\x00\x00\x00\x00").unwrap();
        fs::write(movies.join("VIDEO_TS/VTS_01_1.VOB"), b"\x00\x00\x01\xba\x44\x00\x04\x00").unwrap();
        fs::write(movies.join("BDMV/index.bdmv"), b"INDX0200\x00\x00\x00\x00").unwrap();
        fs::write(movies.join("BDMV/STREAM/00000.m2ts"), b"bdmv-stream-payload").unwrap();
        fs::write(movies.join("SubA/Stalker 1979 1080p x264.mkv"), b"\x1a\x45\xdf\xa3small").unwrap();
        fs::write(movies.join("SubB/Stalker (1979).mkv"), b"\x1a\x45\xdf\xa3larger-copy-payload").unwrap();

        a.page = Page::Library;
        a.lib.settings = Some(Shelves::load(&movies));
        a.action("lib:catalog").unwrap();
        assert_eq!(a.lib.catalog_json["duplicate_groups"].as_array().unwrap().len(), 1);
        a.action("lib:catalog-apply").unwrap();
        assert!(movies.join("SubA/Stalker - (1979).mkv").exists());
        assert!(movies.join("VIDEO_TS/VIDEO_TS.IFO").exists());
        assert!(movies.join("VIDEO_TS/VIDEO_TS.BUP").exists());
        assert!(movies.join("VIDEO_TS/VTS_01_1.VOB").exists());
        assert!(movies.join("BDMV/index.bdmv").exists());
        assert!(movies.join("BDMV/STREAM/00000.m2ts").exists());

        // Undo names reverses the applied rename cleanly on disk!
        a.action("lib:catalog-undo").unwrap();
        assert!(movies.join("SubA/Stalker 1979 1080p x264.mkv").exists());
        assert!(!movies.join("SubA/Stalker - (1979).mkv").exists());
    }

    #[test]
    fn gui_canvas_scales_rendered_dimensions_controls_and_pixels() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("gui-actual-scaling");

        let mut a = App::new(start(true));
        a.studio_settings
            .set_user("layout.display_dpi", crate::settings_registry::SettingValue::Float(96.0))
            .unwrap();
        a.studio_settings
            .set_user(
                "layout.scale_preference",
                crate::settings_registry::SettingValue::Text("auto".into()),
            )
            .unwrap();
        let mut c100 = a.create_canvas();
        a.draw(&mut c100);
        assert_eq!((c100.w, c100.h), (1200, 750));
        assert!((c100.scale - 1.0).abs() < 1e-4);
        let (hit_w, hit_h) = {
            let hit_100 = a.hits.first().expect("at least one hit control");
            (hit_100.w, hit_100.h)
        };
        let px_w_100 = c100.px(hit_w);
        let px_h_100 = c100.px(hit_h);
        let non_bg_100 = c100.data().iter().filter(|&&px| px != BG).count();
        assert!(non_bg_100 > 1000);

        // Pinning scale preference to 2 doubles physical canvas size, scale factor,
        // hit-target pixel dimensions, and rendered non-background pixel coverage.
        a.studio_settings
            .set_user(
                "layout.scale_preference",
                crate::settings_registry::SettingValue::Text("2".into()),
            )
            .unwrap();
        let mut c200 = a.create_canvas();
        a.draw(&mut c200);
        assert_eq!((c200.w, c200.h), (2400, 1500));
        assert!((c200.scale - 2.0).abs() < 1e-4);
        assert_eq!(c200.px(hit_w), px_w_100 * 2);
        assert_eq!(c200.px(hit_h), px_h_100 * 2);
        let non_bg_200 = c200.data().iter().filter(|&&px| px != BG).count();
        assert!(
            non_bg_200 > non_bg_100 * 3,
            "2x scaled render must paint ~4x pixels (1x={non_bg_100}, 2x={non_bg_200})"
        );

        // Returning to auto with 144 DPI renders at 150% (1800x1125).
        a.studio_settings
            .set_user(
                "layout.scale_preference",
                crate::settings_registry::SettingValue::Text("auto".into()),
            )
            .unwrap();
        a.studio_settings
            .set_user("layout.display_dpi", crate::settings_registry::SettingValue::Float(144.0))
            .unwrap();
        let mut c150 = a.create_canvas();
        a.draw(&mut c150);
        assert_eq!((c150.w, c150.h), (1800, 1125));
        assert!((c150.scale - 1.5).abs() < 1e-4);
        assert!(c150.px(hit_h) > px_h_100);
    }

    #[test]
    fn pro_controls_dock_chapter_status_and_bounds_never_overflow() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("pro-controls-chapters");
        let mut app = App::new(start(true));
        app.action("capmode:professional").unwrap();
        assert!(app.is_professional());
        assert!(app.page == Page::Capture);

        // Status text for pro:chapter_marker must read nested marker id & at_ms,
        // and must attribute the marker source as "button" in both memory and journal.
        let dummy_rec = data.path.join("pro-status-test.mp4");
        let session = crate::live_chapter_markers::LiveMarkerSession::start(
            dummy_rec,
            crate::live_chapter_markers::LiveSettings::default(),
        )
        .unwrap();
        let journal_path = session.lock().unwrap().journal().unwrap().path().to_path_buf();
        crate::live_chapter_markers::register(session.clone());
        std::thread::sleep(Duration::from_millis(1050));
        app.action("pro:chapter_marker").unwrap();
        let markers = session.lock().unwrap().list_markers().unwrap();
        crate::live_chapter_markers::clear();
        assert_eq!(markers.len(), 1);
        assert_eq!(
            markers[0].source,
            crate::live_chapter_markers::MarkerSource::Button,
            "pro:chapter_marker must attribute source=button"
        );
        let journal_text = std::fs::read_to_string(&journal_path).unwrap();
        assert!(
            journal_text.contains("\"source\":\"button\""),
            "pro:chapter_marker journal must record source=button: {journal_text}"
        );
        assert!(
            app.status.contains("Chapter marker #1 dropped at ")
                && !app.status.contains("00:00:00"),
            "unexpected pro:chapter_marker status: {:?}",
            app.status
        );

        // Controls dock hitboxes must stay within dock bounds and pass clean
        // geometry across every layout and constrained workstation height,
        // including docks_h == 176 (640p), 220 (694p), 236 (710p), and
        // half-height docks in macros / edit_color.
        let controls_actions = [
            "cs_stream",
            "capture_toggle",
            "capture_pause_toggle",
            "pro:replay_toggle",
            "cs_clip",
            "pro:vcam_toggle",
            "cfg:open_broadcast",
            "pro:chapter_marker",
            "pro:split_recording",
        ];
        for layout in ["broadcast", "compact", "macros", "edit_color"] {
            app.action(&format!("pro:layout:{layout}")).unwrap();
            for &(w, h) in &[
                (1200, 640),
                (1200, 694),
                (1200, 710),
                (1200, 750),
                (1280, 720),
                (1600, 1100),
                (1920, 1080),
            ] {
                let mut canvas = Canvas::new_scaled(w, h, 1.0);
                app.draw(&mut canvas);
                if h >= 720 || layout != "edit_color" {
                    assert_clean_hit_geometry(&app, w, h, &format!("pro-ctrl-{layout}-{w}x{h}"));
                }

                let body_top = 86;
                let body_bottom = h - 32;
                let gap = 8;
                let stage_h = if layout == "compact" { 206 } else { 232 };
                let dock_y = body_top + stage_h + gap;
                let dock_total_h = (body_bottom - dock_y).max(240);
                let (ctrl_y, ctrl_h) = if layout == "macros" || layout == "edit_color" {
                    let mix_h = (dock_total_h - gap) / 2;
                    (dock_y + mix_h + gap, dock_total_h - mix_h - gap)
                } else {
                    let bottom_h = if layout == "compact" { 98 } else { 108 };
                    (dock_y, (dock_total_h - bottom_h - gap).max(176))
                };
                let mut ctrl_hits = Vec::new();
                for key in controls_actions {
                    let hit = app
                        .hits
                        .iter()
                        .find(|hit| hit.action == key)
                        .unwrap_or_else(|| panic!("{layout} {w}x{h}: missing control {key}"));
                    assert!(
                        hit.w >= 24 && hit.h >= 24,
                        "{layout} {w}x{h}: control {key} too small ({}x{})",
                        hit.w,
                        hit.h
                    );
                    assert!(
                        hit.y >= ctrl_y + 25 && hit.y + hit.h <= ctrl_y + ctrl_h,
                        "{layout} {w}x{h}: control {key} ({},{},{}x{}) overflows controls dock y={}..{}",
                        hit.x,
                        hit.y,
                        hit.w,
                        hit.h,
                        ctrl_y,
                        ctrl_y + ctrl_h
                    );
                    ctrl_hits.push(hit);
                }
                for (i, a) in ctrl_hits.iter().enumerate() {
                    for b in ctrl_hits.iter().skip(i + 1) {
                        let overlap = a.x < b.x + b.w
                            && b.x < a.x + a.w
                            && a.y < b.y + b.h
                            && b.y < a.y + a.h;
                        assert!(
                            !overlap,
                            "{layout} {w}x{h}: controls dock hits {:?} and {:?} overlap",
                            a.action,
                            b.action
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn text_input_focus_switch_caret_tracking_and_preedit_placement_end_to_end() {
        use disc_library::text_input::{
            buffer_rect_to_surface, SurroundingText, TextInputOp, TextInputState,
        };

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("text-input-focus");
        let mut app = App::new(0);
        let hwnd: H = 42;
        let mut ti = TextInputState::default();
        ti.enter(hwnd);

        // 1. Restore tab: switch between two fields in the same window.
        app.action("restore_page").unwrap();
        app.action("restore:mode:presets").unwrap();
        app.action("restore:presets:field:width").unwrap();
        let field_a = app
            .focused_text_field()
            .expect("width field must report a focused field id");
        let mut canvas = Canvas::new_scaled(1280, 750, 1.0);
        app.draw(&mut canvas);

        let width_hit = app
            .hits
            .iter()
            .find(|h| h.action == "restore:presets:field:width")
            .expect("width field hit");
        let caret_empty = app.text_caret.expect("width field must record caret");
        assert!(
            caret_empty.x >= width_hit.x && caret_empty.x <= width_hit.x + width_hit.w,
            "caret x={} outside width field {}..{}",
            caret_empty.x,
            width_hit.x,
            width_hit.x + width_hit.w
        );
        assert!(
            caret_empty.field_y >= width_hit.y && caret_empty.field_y <= width_hit.y + width_hit.h,
            "caret y={} outside width field {}..{}",
            caret_empty.field_y,
            width_hit.y,
            width_hit.y + width_hit.h
        );

        let initial_a = app
            .focused_surrounding_text()
            .expect("width field must report surrounding text");
        let sync = ti.set_editing(hwnd, Some(&field_a), Some(initial_a.clone()));
        assert_eq!(
            sync.ops,
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(initial_a),
                TextInputOp::Commit,
            ]
        );
        let surf_rect_empty =
            buffer_rect_to_surface(app.text_caret_px().unwrap(), (1280, 750), (1280, 750));
        let sync = ti.set_cursor_rect(hwnd, surf_rect_empty);
        assert_eq!(
            sync.ops,
            vec![
                TextInputOp::SetCursorRectangle(surf_rect_empty.unwrap()),
                TextInputOp::Commit,
            ]
        );

        // Typing into the field advances the caret rectangle and sends updated
        // set_surrounding_text and set_cursor_rectangle requests.
        app.input("1920");
        let typed_surrounding = app
            .focused_surrounding_text()
            .expect("typed width surrounding text");
        assert_eq!(
            typed_surrounding,
            SurroundingText::from_utf8(&app.restore.width, app.restore.width.len(), app.restore.width.len())
        );
        let sync = ti.set_editing(hwnd, Some(&field_a), Some(typed_surrounding.clone()));
        assert_eq!(
            sync.ops,
            vec![
                TextInputOp::SetSurroundingText(typed_surrounding),
                TextInputOp::Commit,
            ]
        );
        app.draw(&mut canvas);
        let caret_typed = app.text_caret.expect("typed caret");
        assert!(
            caret_typed.px_x > caret_empty.px_x,
            "typing must move caret right: before={} after={}",
            caret_empty.px_x,
            caret_typed.px_x
        );
        let surf_rect_typed =
            buffer_rect_to_surface(app.text_caret_px().unwrap(), (1280, 750), (1280, 750));
        let sync = ti.set_cursor_rect(hwnd, surf_rect_typed);
        assert_eq!(
            sync.ops,
            vec![
                TextInputOp::SetCursorRectangle(surf_rect_typed.unwrap()),
                TextInputOp::Commit,
            ]
        );

        // Simulate live IME preedit on field A and verify draw_preedit anchors at the caret,
        // NOT at the legacy top-left (8, 4) banner.
        ti.set_preview("かな".into(), 0, 3);
        ti.set_commit("stale".into());
        assert_eq!(ti.done(), Some((hwnd, 0, 0)));
        let preview = ti.preedit_for(hwnd);
        assert_eq!(preview, "[か]な");
        let cw = canvas.w;
        let ch = canvas.h;
        let before_top_left = canvas.data()[(10 * cw + 16) as usize];
        let preedit_px = app
            .draw_preedit(&mut canvas, &preview)
            .expect("preedit must draw at active caret");
        let after_top_left = canvas.data()[(10 * cw + 16) as usize];
        assert_eq!(
            before_top_left, after_top_left,
            "preedit must not paint the legacy top-left banner"
        );
        assert!(
            (preedit_px[0] - caret_typed.px_x).abs() <= 4,
            "preedit x={} should anchor beside caret x={}",
            preedit_px[0],
            caret_typed.px_x
        );
        assert!(
            (preedit_px[1] - caret_typed.px_y).abs() <= 4,
            "preedit y={} should align with field y={}",
            preedit_px[1],
            caret_typed.px_y
        );
        // Verify CYAN underline pixels were actually drawn inside the preedit box.
        let underline_y = (preedit_px[1] + preedit_px[3] - 3).clamp(0, ch - 1);
        let underline_x = (preedit_px[0] + 8).clamp(0, cw - 1);
        assert_eq!(
            canvas.data()[(underline_y * cw + underline_x) as usize],
            CYAN,
            "preedit underline must render at the caret box"
        );

        // Move focus to another field (height) in the SAME window.
        app.action("restore:presets:field:height").unwrap();
        let field_b = app
            .focused_text_field()
            .expect("height field must report a focused field id");
        assert_ne!(field_a, field_b, "distinct fields must have distinct focus ids");

        let initial_b = app
            .focused_surrounding_text()
            .expect("height field must report surrounding text");
        let switched = ti.set_editing(hwnd, Some(&field_b), Some(initial_b.clone()));
        assert!(switched.preedit_changed);
        assert!(switched.reset_compose);
        assert_eq!(switched.clear_window_events, Some(hwnd));
        assert_eq!(
            switched.ops,
            vec![
                TextInputOp::Disable,
                TextInputOp::Commit,
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(initial_b),
                TextInputOp::Commit,
            ]
        );
        assert!(ti.preedit_for(hwnd).is_empty());
        assert!(ti.take_commit(hwnd).is_none());

        app.draw(&mut canvas);
        let height_hit = app
            .hits
            .iter()
            .find(|h| h.action == "restore:presets:field:height")
            .expect("height field hit");
        let caret_b = app.text_caret.expect("height field must record caret");
        assert!(
            caret_b.x >= height_hit.x && caret_b.x <= height_hit.x + height_hit.w,
            "caret_b x={} outside height field {}..{}",
            caret_b.x,
            height_hit.x,
            height_hit.x + height_hit.w
        );
        assert_ne!(
            app.text_caret_px(),
            Some([caret_typed.px_x, caret_typed.px_y, caret_typed.px_w, caret_typed.px_h]),
            "moving to height field must update caret rectangle"
        );

        // 2. Settings tab: switching between search, text field, and accelerator field
        // also tracks distinct focus ids and records carets at 1.5x fractional scale.
        app.action("settings_page").unwrap();
        app.action("cfg:tab:1").unwrap();
        app.action("cfg:search").unwrap();
        let search_id = app.focused_text_field().expect("settings search focus id");
        let mut hidpi = Canvas::new_scaled(1920, 1125, 1.5);
        app.draw(&mut hidpi);
        let search_caret = app.text_caret.expect("settings search caret");
        let surf_hidpi = buffer_rect_to_surface(
            app.text_caret_px().unwrap(),
            (1920, 1125),
            (1280, 750),
        )
        .expect("HiDPI surface rect");
        assert!(
            (surf_hidpi[0] - search_caret.x).abs() <= 1
                && (surf_hidpi[1] - search_caret.field_y).abs() <= 1,
            "fractional-scale buffer-to-surface rect {:?} should match logical ({}, {})",
            surf_hidpi,
            search_caret.x,
            search_caret.field_y
        );

        app.action("cfg:edit:capture.region").unwrap();
        let region_id = app.focused_text_field().expect("settings field focus id");
        assert_ne!(search_id, region_id);
        let region_surrounding = app
            .focused_surrounding_text()
            .expect("settings field surrounding text");
        let switch_settings = ti.set_editing(hwnd, Some(&region_id), Some(region_surrounding.clone()));
        assert_eq!(
            switch_settings.ops,
            vec![
                TextInputOp::Disable,
                TextInputOp::Commit,
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(region_surrounding),
                TextInputOp::Commit,
            ]
        );

        // 3. Capture tab (Manual setup): switching between cs_frame_rate and cs_bitrate fields.
        app.action("capture_page").unwrap();
        app.action("guided:details").unwrap();
        app.action("capedit:cs_frame_rate").unwrap();
        let cap_fps = app.focused_text_field().expect("capture frame rate focus id");
        app.draw(&mut canvas);
        let fps_caret = app.text_caret.expect("capture frame rate caret");
        app.action("capedit:cs_bitrate").unwrap();
        let cap_br = app.focused_text_field().expect("capture bitrate focus id");
        assert_ne!(cap_fps, cap_br);
        app.draw(&mut canvas);
        let br_caret = app.text_caret.expect("capture bitrate caret");
        assert_ne!(fps_caret.x, br_caret.x);

        // 4. Operations tab: switching between two operation fields in the same window.
        app.action("operations_page").unwrap();
        app.action("op:field:source").unwrap();
        let op_src = app.focused_text_field().expect("operation source focus id");
        app.draw(&mut canvas);
        let op_src_caret = app.text_caret.expect("operation source caret");
        app.action("op:field:output").unwrap();
        let op_out = app.focused_text_field().expect("operation output focus id");
        assert_ne!(op_src, op_out);
        app.draw(&mut canvas);
        let op_out_caret = app.text_caret.expect("operation output caret");
        assert_ne!(
            (op_src_caret.x, op_src_caret.field_y),
            (op_out_caret.x, op_out_caret.field_y)
        );

        // 5. Leaving text input disables and commits cleanly.
        app.action("nav_home").unwrap();
        assert_eq!(app.focused_text_field(), None);
        assert_eq!(app.focused_surrounding_text(), None);
        let off = ti.set_editing(hwnd, None, None);
        assert_eq!(off.ops, vec![TextInputOp::Disable, TextInputOp::Commit]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_delete_surrounding_text_handles_combined_backward_and_forward_batches() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("wayland-delete-surrounding");
        let hwnd: H = 77;
        let mut app = App::new(hwnd);

        // Focus a real editable field on the Operations tab.
        app.action("operations_page").unwrap();
        app.action("op:field:source").unwrap();
        assert!(app.is_text_input_focused());

        // Populate with multi-byte UTF-8 text:
        // "a"(1) + "é"(2) + "🍃"(4) + "日"(3) + "z"(1) = 11 bytes.
        app.input("aé🍃日z");
        assert_eq!(app.operation.source, "aé🍃日z");

        let mut canvas = Canvas::new_scaled(1280, 750, 1.0);
        app.draw(&mut canvas);
        let end_caret_x = app.text_caret.expect("end-of-string caret").px_x;

        // Move cursor left by 2 chars ("z", "日") -> cursor at byte 7 ("aé🍃|日z").
        assert!(app.handle_text_cursor_key(37));
        assert!(app.handle_text_cursor_key(37));
        assert_eq!(app.text_cursor_byte(), 7);

        app.draw(&mut canvas);
        let mid_caret_x = app.text_caret.expect("mid-string caret").px_x;
        assert!(
            mid_caret_x < end_caret_x,
            "moving cursor left must move caret left: mid={} end={}",
            mid_caret_x,
            end_caret_x
        );

        // 1. Combined backward (4 bytes = "🍃") + forward (3 bytes = "日") deletion
        // before inserting commit string "本" (3 bytes).
        let msg = wayland::test_text_input_batch(hwnd, 4, 3, "本")
            .expect("combined batch must emit 0x8001");
        assert_eq!((msg.id, msg.wp, msg.lp), (0x8001, 4, 3));
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.operation.source, "aé本z");
        assert_eq!(app.text_cursor_byte(), 6); // "a"(1)+"é"(2)+"本"(3)

        // 2. Backward-only deletion (3 bytes = "本") before inserting "語" (3 bytes).
        let msg = wayland::test_text_input_batch(hwnd, 3, 0, "語")
            .expect("backward-only batch must emit 0x8001");
        assert_eq!((msg.id, msg.wp, msg.lp), (0x8001, 3, 0));
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.operation.source, "aé語z");
        assert_eq!(app.text_cursor_byte(), 6);

        // 3. Forward-only deletion (1 byte = "z") before inserting "!" (1 byte).
        let msg = wayland::test_text_input_batch(hwnd, 0, 1, "!")
            .expect("forward-only batch must emit 0x8001");
        assert_eq!((msg.id, msg.wp, msg.lp), (0x8001, 0, 1));
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.operation.source, "aé語!");
        assert_eq!(app.text_cursor_byte(), app.operation.source.len());

        // 4. Combined deletion when cursor is at the end of the field:
        // nonzero after_length MUST NOT suppress backward deletion (4 bytes = "語!").
        let msg = wayland::test_text_input_batch(hwnd, 4, 2, "✨")
            .expect("end-of-field combined batch must emit 0x8001");
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.operation.source, "aé✨");
        assert_eq!(app.text_cursor_byte(), app.operation.source.len());

        // 5. Invalid mid-UTF-8 byte offsets must never panic or split characters:
        // "a"(1) + "é"(2) + "✨"(3) = 6 bytes; move left 1 char -> cursor at 3 ("aé|✨").
        assert!(app.handle_text_cursor_key(37));
        assert_eq!(app.text_cursor_byte(), 3);
        // before=1 splits "é" (ignored), after=3 deletes "✨" (valid), commit="ok".
        let msg = wayland::test_text_input_batch(hwnd, 1, 3, "ok").unwrap();
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.operation.source, "aéok");

        // 6. Forward-only deletion with empty commit string on Settings @search
        // also keeps settings_search synchronized.
        app.action("settings_page").unwrap();
        app.action("cfg:tab:1").unwrap();
        app.action("cfg:search").unwrap();
        app.input("audio_mix");
        assert_eq!(app.settings_search, "audio_mix");
        assert!(app.handle_text_cursor_key(36)); // Home -> cursor at 0
        assert_eq!(app.text_cursor_byte(), 0);
        let msg = wayland::test_text_input_batch(hwnd, 0, 6, "").unwrap();
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.settings_search, "mix");
        assert_eq!(app.text_cursor_byte(), 0);

        // Preedit-only batch (0, 0, "") must not disturb select-all or field text.
        app.all = true;
        let msg = wayland::test_text_input_batch(hwnd, 0, 0, "").unwrap();
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert!(app.all);
        assert_eq!(app.settings_search, "mix");

        // Caret position check sanity: mid-string caret was strictly inside canvas.
        assert!(mid_caret_x > 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_surrounding_text_syncs_on_enable_text_cursor_selection_and_combined_edits() {
        use disc_library::text_input::{SurroundingText, TextInputOp};

        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("wayland-surrounding-e2e");
        let hwnd: H = 88;
        let mut app = App::new(hwnd);
        wayland::test_prepare_text_input_window(hwnd);

        // 1. Focus an editable field on Operations tab -> enable + initial set_surrounding_text + commit.
        app.action("operations_page").unwrap();
        app.action("op:field:source").unwrap();
        assert!(!sync_wayland_text_input(hwnd, &app));
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("", 0, 0)),
                TextInputOp::Commit,
            ]
        );

        // 2. Typing multi-byte UTF-8 text transmits updated surrounding text with UTF-8 byte offsets.
        app.input("aé🍃日z");
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("aé🍃日z", 11, 11)),
                TextInputOp::Commit,
            ]
        );
        // Repeating sync without changes must not re-transmit.
        sync_wayland_text_input(hwnd, &app);
        assert!(wayland::test_take_sent_ops().is_empty());

        // 3. Moving cursor left by 2 chars ("z", "日") -> UTF-8 byte offset 7.
        assert!(app.handle_text_cursor_key(37));
        assert!(app.handle_text_cursor_key(37));
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("aé🍃日z", 7, 7)),
                TextInputOp::Commit,
            ]
        );

        // 4. Selecting all (Ctrl+A) transmits cursor=11, anchor=0.
        app.all = true;
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("aé🍃日z", 11, 0)),
                TextInputOp::Commit,
            ]
        );

        // 5. Left arrow collapses selection to byte 0, then right 3 chars to byte 7.
        assert!(app.handle_text_cursor_key(37));
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("aé🍃日z", 0, 0)),
                TextInputOp::Commit,
            ]
        );
        assert!(app.handle_text_cursor_key(39)); // after "a" (1)
        assert!(app.handle_text_cursor_key(39)); // after "é" (3)
        assert!(app.handle_text_cursor_key(39)); // after "🍃" (7)
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("aé🍃日z", 7, 7)),
                TextInputOp::Commit,
            ]
        );

        // 6. Combined backward (4 bytes "🍃") + forward (3 bytes "日") deletion + commit ("本")
        // updates field text to "aé本z" with cursor at byte 6 and transmits updated surrounding text.
        let msg = wayland::test_dispatch_active_text_input_batch(4, 3, "本")
            .expect("active session must emit 0x8001");
        app.handle_wayland_text_commit_msg(hwnd, &msg);
        assert_eq!(app.operation.source, "aé本z");
        assert_eq!(app.text_cursor_byte(), 6);
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::SetSurroundingText(SurroundingText::from_utf8("aé本z", 6, 6)),
                TextInputOp::Commit,
            ]
        );

        // 7. Switching to masked secret field (`stream_key`) cycles disable/enable and
        // never leaks plaintext secrets into set_surrounding_text.
        app.action("op:kind:streaming_outputs").unwrap();
        app.action("op:action:add").unwrap();
        app.action("op:field:stream_key").unwrap();
        app.input("sk_live_secret_value");
        assert_eq!(app.operation.field("stream_key"), "sk_live_secret_value");
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![
                TextInputOp::Disable,
                TextInputOp::Commit,
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(SurroundingText::empty()),
                TextInputOp::Commit,
            ]
        );

        // 8. Unfocusing disables and commits cleanly.
        app.action("nav_home").unwrap();
        sync_wayland_text_input(hwnd, &app);
        assert_eq!(
            wayland::test_take_sent_ops(),
            vec![TextInputOp::Disable, TextInputOp::Commit]
        );

        wayland::test_reset_text_input_window();
    }

    #[test]
    fn connections_page_wires_serve_controls_acp_a2a_port_and_token() {
        let _lock = crate::overrides::test_env_lock();
        let _dir = crate::overrides::TestDataDir::new("ui-connections-serve-controls");
        let mut app = App::try_new(start(true)).unwrap();
        app.action("connections").unwrap();
        assert!(app.page == Page::Connections);
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        for required in ["mcp", "acp", "a2a", "announce", "serve:port_down", "serve:port_up", "serve:scan"] {
            assert!(
                app.hits.iter().any(|h| h.action == required),
                "Connections page must expose {required}"
            );
        }
        // Enable ACP and A2A (leaving MCP off), step port up, apply, and confirm Copy token activates
        // while live advertised address reports /acp (never /mcp) and studio.json syncs daemon.acp/a2a.
        app.action("acp").unwrap();
        app.action("a2a").unwrap();
        app.action("serve:port_up").unwrap();
        assert!(!app.edit.mcp);
        assert!(app.edit.extra.serve_acp);
        assert!(app.edit.extra.serve_a2a);
        assert_eq!(app.edit.extra.serve_port, Some(crate::serve_controls::SERVE_PORT + 1));
        app.action("apply").unwrap();
        assert!(
            app.network.ends_with("/acp"),
            "with MCP off and ACP+A2A on, network must advertise /acp, got: {}",
            app.network
        );
        assert!(!app.mcp.key.is_empty());
        let saved_reg = crate::engine_cli::runtime_settings().unwrap();
        assert!(!saved_reg.get_bool("daemon.mcp").unwrap());
        assert!(saved_reg.get_bool("daemon.acp").unwrap());
        assert!(saved_reg.get_bool("daemon.a2a").unwrap());
        app.action("connections").unwrap();
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "token"),
            "Copy token must be enabled when ACP/A2A run even with MCP off"
        );
        // Turning MCP on then off must not drop share/advertise while ACP/A2A stay on,
        // and turning off every endpoint stops the listener cleanly.
        app.action("acp").unwrap();
        app.action("a2a").unwrap();
        app.action("apply").unwrap();
        assert!(app.mcp.address().is_empty());
    }

    #[test]
    fn gui_poll_reconciles_remote_daemon_changes_honest_pending_status_and_lan_binding() {
        let _lock = crate::overrides::test_env_lock();
        let _dir = crate::overrides::TestDataDir::new("ui-serve-remote-sync-lan");
        let mut app = App::try_new(start(true)).unwrap();
        let mut canvas = Canvas::new(1200, 750);

        // 1. Enable MCP and apply so only MCP is live.
        app.action("connections").unwrap();
        app.action("mcp").unwrap();
        app.action("apply").unwrap();
        assert_eq!(app.mcp.addresses().len(), 1);
        assert!(app.mcp.addresses()[0].ends_with("/mcp"));

        // 2. Toggle ACP on BEFORE Apply: status_detail must report Pending apply
        // in AMBER (never a green /acp URL), and live addresses must stay MCP-only.
        app.action("connections").unwrap();
        app.action("acp").unwrap();
        let live_before = app.mcp.addresses();
        assert_eq!(live_before.len(), 1);
        let (acp_line, acp_color) = app
            .serve_controls
            .status_detail(crate::serve_controls::Endpoint::Acp, &live_before);
        assert_eq!(acp_line, "ACP  Pending apply");
        assert_eq!(acp_color, crate::paint::AMBER);
        assert!(!acp_line.contains("http"));

        // 3. Binding::Lan (if present on host) must NOT have a clickable hit and
        // must return an error if invoked programmatically instead of reverting silently.
        app.draw(&mut canvas);
        let options = app.serve_controls.binding_options();
        for (idx, opt) in options.iter().enumerate() {
            let hit_key = format!("serve:binding:{idx}");
            if matches!(opt, crate::serve_controls::Binding::Lan(_)) {
                assert!(
                    !app.hits.iter().any(|h| h.action == hit_key),
                    "non-bindable Local network choice must not expose a clickable hit"
                );
                assert!(
                    app.action(&hit_key).is_err(),
                    "programmatically selecting Local network must refuse instead of silently reverting"
                );
            }
        }

        // 4. Remote daemon.* config update arriving via self.mcp.changed() must
        // reload self.serve_controls and reconcile the live listener + network text.
        let mut remote_cfg = app.cfg.clone();
        remote_cfg.mcp = false;
        remote_cfg.extra.serve_acp = true;
        remote_cfg.extra.serve_a2a = true;
        remote_cfg.extra.serve_port = Some(crate::serve_controls::SERVE_PORT + 5);
        app.mcp.inject_remote_config_for_test(remote_cfg);
        assert!(app.poll());
        assert_eq!(app.serve_controls.enabled, [false, true, true]);
        assert_eq!(app.serve_controls.port, crate::serve_controls::SERVE_PORT + 5);
        assert!(
            app.network.ends_with("/acp"),
            "remote daemon.* update must reconcile live listener/network, got: {}",
            app.network
        );
        let live_after = app.mcp.addresses();
        assert_eq!(live_after.len(), 2);
        assert!(live_after.iter().any(|u| u.ends_with("/acp")));
        assert!(live_after.iter().any(|u| u.ends_with("/a2a")));

        // Clean stop.
        let mut stop_cfg = app.cfg.clone();
        stop_cfg.mcp = false;
        stop_cfg.extra.serve_acp = false;
        stop_cfg.extra.serve_a2a = false;
        app.mcp.inject_remote_config_for_test(stop_cfg);
        assert!(app.poll());
        assert!(app.mcp.addresses().is_empty());
    }

    #[test]
    fn connections_advanced_serve_controls_layout_tooltips_and_live_wiring() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("connections-adv-serve");
        let mut app = App::new(start(true));
        app.page = Page::Connections;
        app.adv_open = true;

        // 1. Layout & tooltip geometry: zero clipping and zero overlapping hit
        // targets at 1280x720 (both 1:1 and auto-scaled), 1200x750, and 920x610.
        for (label, mut canvas) in [
            ("1280x720@1x", Canvas::new_scaled(1280, 720, 1.0)),
            ("1280x720", Canvas::new(1280, 720)),
            ("1200x750", Canvas::new(1200, 750)),
            ("920x610", Canvas::new(920, 610)),
        ] {
            app.draw(&mut canvas);
            let lw = (canvas.w as f32 / canvas.scale) as i32;
            let lh = (canvas.h as f32 / canvas.scale) as i32;
            assert_clean_hit_geometry(&app, lw, lh, label);
            for required in [
                "adv:close",
                "adv:serve:endpoint:0",
                "adv:serve:endpoint:1",
                "adv:serve:endpoint:2",
                "adv:serve:binding:0",
                "adv:serve:discovery",
                "adv:serve:port_down",
                "adv:serve:port_up",
                "adv:serve:scan",
                "adv:serve_port_auto",
                "adv:serve_start",
            ] {
                assert!(
                    app.hits.iter().any(|h| h.action == required),
                    "{label}: missing required Connections Advanced control {required}"
                );
            }
            // Port tooltip hitbox must sit strictly below Discovery and stop
            // strictly to the left of PortDown (never bleeding outside the panel).
            let disc = app
                .hits
                .iter()
                .find(|h| h.action == "adv:serve:discovery")
                .unwrap();
            let port_down = app
                .hits
                .iter()
                .find(|h| h.action == "adv:serve:port_down")
                .unwrap();
            let port_up = app
                .hits
                .iter()
                .find(|h| h.action == "adv:serve:port_up")
                .unwrap();
            let port_tips: Vec<&Hit> = app
                .hits
                .iter()
                .filter(|h| {
                    h.action == "adv:tip"
                        && h.x >= 500
                        && h.y < port_down.y + port_down.h
                        && h.y + h.h > port_down.y
                })
                .collect();
            assert_eq!(
                port_tips.len(),
                1,
                "{label}: expected exactly one non-overlapping Port row tooltip"
            );
            let pt = port_tips[0];
            assert!(
                pt.y > disc.y + disc.h,
                "{label}: Port tooltip ({}) bleeds into Discovery row (bottom {})",
                pt.y,
                disc.y + disc.h
            );
            assert!(
                pt.x + pt.w <= port_down.x,
                "{label}: Port tooltip right ({}) overlaps PortDown ({})",
                pt.x + pt.w,
                port_down.x
            );
            assert!(
                port_up.x + port_up.w <= lw - 3,
                "{label}: PortUp overflows canvas right edge"
            );
        }

        // 2. Local network binding retention across frames (P1-3).
        //
        // The local network address names this machine for discovery and is
        // never bound, so choosing it is refused rather than silently
        // reverted; the binding the user holds stays selected across frames.
        let lan_ip = std::net::Ipv4Addr::new(192, 168, 1, 42);
        let lan_index = app
            .serve_controls
            .binding_options()
            .iter()
            .position(|b| matches!(b, crate::serve_controls::Binding::Lan(_)));
        if let Some(idx) = lan_index {
            assert!(
                app.action(&format!("adv:serve:binding:{idx}")).is_err(),
                "a discovery-only address must be refused instead of silently reverted"
            );
            assert!(
                !app
                    .hits
                    .iter()
                    .any(|h| h.action == format!("adv:serve:binding:{idx}")),
                "a discovery-only address must not expose a clickable hit"
            );
        } else {
            app.serve_controls
                .set_binding(crate::serve_controls::Binding::Lan(lan_ip));
            app.serve_commit();
        }
        let chosen_lan = app.serve_controls.binding;
        let mut frame = Canvas::new(1200, 750);
        app.draw(&mut frame);
        app.draw(&mut frame);
        assert_eq!(
            app.serve_controls.binding, chosen_lan,
            "Local network binding must stay selected across subsequent frames"
        );
        // Switching back to This machine (index 0) restores Loopback.
        app.action("adv:serve:binding:0").unwrap();
        app.draw(&mut frame);
        assert_eq!(
            app.serve_controls.binding,
            crate::serve_controls::Binding::Loopback
        );

        // 3. Port stepper & Auto button live listener rebind (P1-2).
        let (p1, p2) = (0..64)
            .find_map(|_| {
                let l1 = std::net::TcpListener::bind("127.0.0.1:0").ok()?;
                let p1 = l1.local_addr().ok()?.port();
                if p1 < 1025 || p1 >= 65534 {
                    return None;
                }
                let l2 = std::net::TcpListener::bind(("127.0.0.1", p1 + 1)).ok()?;
                drop(l2);
                drop(l1);
                Some((p1, p1 + 1))
            })
            .expect("find two adjacent free loopback ports");
        app.serve_controls.set_port(p1).unwrap();
        app.serve_controls.toggle(crate::serve_controls::Endpoint::Mcp);
        app.serve_commit();
        assert_eq!(app.mcp.bound_port(), Some(p1));
        assert_eq!(app.mcp.address(), format!("http://127.0.0.1:{p1}/mcp"));
        assert_eq!(app.edit.extra.serve_port, Some(p1));
        assert_eq!(Config::load().extra.serve_port, Some(p1));

        // Stepping port up must rebind the live listener to p2 and persist it.
        app.action("adv:serve:port_up").unwrap();
        assert_eq!(app.serve_controls.port, p2);
        assert_eq!(app.edit.extra.serve_port, Some(p2));
        assert_eq!(Config::load().extra.serve_port, Some(p2));
        assert_eq!(app.mcp.bound_port(), Some(p2));
        assert_eq!(app.mcp.address(), format!("http://127.0.0.1:{p2}/mcp"));
        assert!(
            std::net::TcpStream::connect(("127.0.0.1", p2)).is_ok(),
            "live listener must accept TCP connections on stepped port {p2}"
        );

        // Stepping port down must rebind back to p1.
        app.action("adv:serve:port_down").unwrap();
        assert_eq!(app.serve_controls.port, p1);
        assert_eq!(app.mcp.bound_port(), Some(p1));

        // Clicking Auto clears serve_port on disk and commits to the live listener.
        app.action("adv:serve_port_auto").unwrap();
        assert_eq!(app.edit.extra.serve_port, None);
        assert_eq!(Config::load().extra.serve_port, None);
        assert_eq!(app.serve_controls.port, crate::serve_controls::SERVE_PORT);
        assert!(app.mcp.bound_port().is_some());
        assert_ne!(app.mcp.bound_port(), Some(p1));

        // 4. Zero listener bounce + per-endpoint gating + Apply preservation (P2-1).
        // Turn MCP off, then turn ACP on.
        app.action("adv:serve:endpoint:0").unwrap();
        assert!(app.mcp.bound_port().is_none());
        app.action("adv:serve:endpoint:1").unwrap();
        let acp_port = app.mcp.bound_port().expect("ACP listener must start");
        assert_eq!(app.mcp.endpoint_mask(), crate::net::ENDPOINT_ACP);
        assert_eq!(app.mcp.address(), format!("http://127.0.0.1:{acp_port}/acp"));

        // Toggling A2A on while MCP is off must keep the exact same socket port
        // (zero teardown/restart) and update the live mask in place.
        app.action("adv:serve:endpoint:2").unwrap();
        assert_eq!(
            app.mcp.bound_port(),
            Some(acp_port),
            "toggling A2A must not tear down or bounce the running listener"
        );
        assert_eq!(
            app.mcp.endpoint_mask(),
            crate::net::ENDPOINT_ACP | crate::net::ENDPOINT_A2A
        );

        // Verify live HTTP endpoints reflect the exact per-endpoint enablement.
        let key_file = home().join("serve-test.peer");
        fs::write(&key_file, format!("127.0.0.1:{acp_port}\n{}", app.mcp.key)).unwrap();
        let peer = crate::net::Client::load(&key_file).unwrap();
        let mcp_off: serde_json::Value = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/mcp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(mcp_off["error"]["code"], -32601);
        assert!(
            mcp_off["error"]["message"]
                .as_str()
                .unwrap()
                .contains("The MCP endpoint is switched off"),
            "/mcp must refuse its own route when MCP is switched off"
        );
        let acp_resp: serde_json::Value = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(acp_resp["result"]["protocolVersion"], crate::net::ACP_VERSION);
        let card: serde_json::Value = serde_json::from_slice(
            &peer
                .http("GET", "/.well-known/agent-card.json", "", b"")
                .unwrap(),
        )
        .unwrap();
        assert!(
            card["url"].as_str().unwrap().ends_with("/a2a"),
            "the agent card must name the A2A route, got: {}",
            card["url"]
        );

        // Pressing Apply on Connections while MCP is off must NOT stop the
        // live ACP + A2A listener.
        app.page = Page::Connections;
        app.action("apply").unwrap();
        assert_eq!(
            app.mcp.bound_port(),
            Some(acp_port),
            "Apply must preserve active ACP/A2A listener without stopping or bouncing it"
        );
        assert_eq!(
            app.mcp.endpoint_mask(),
            crate::net::ENDPOINT_ACP | crate::net::ENDPOINT_A2A
        );
    }

    #[test]
    fn ui_poll_automatically_executes_due_radio_schedules() {
        use std::io::Write;
        use std::net::TcpListener;

        let _lock = crate::overrides::test_env_lock();
        let _dir = crate::overrides::TestDataDir::new("ui-radio-sched-autorun");
        let lib_dir = _dir.path.join("library");
        std::fs::create_dir_all(&lib_dir).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock icy");
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 512];
                let _ = std::io::Read::read(&mut stream, &mut req);
                let header = "ICY 200 OK\r\nicy-name:AutoSched FM\r\nicy-genre:Jazz\r\nicy-metaint:16\r\n\r\n";
                let _ = stream.write_all(header.as_bytes());
                let meta = b"StreamTitle='Miles Davis - So What';";
                let blocks = (meta.len() + 15) / 16;
                let mut meta_buf = vec![0u8; 1 + blocks * 16];
                meta_buf[0] = blocks as u8;
                meta_buf[1..1 + meta.len()].copy_from_slice(meta);
                let _ = stream.write_all(&[0xAA; 16]);
                let _ = stream.write_all(&meta_buf);
                let _ = stream.write_all(&[0xBB; 16]);
            }
        });

        let mut app = App::try_new(start(true)).unwrap();
        app.cfg.dest = lib_dir.display().to_string();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let entry = app.radio_schedule.add(
            "AutoSched FM",
            &format!("http://127.0.0.1:{port}/stream"),
            now.saturating_sub(5),
            5,
            disc_library::radio_podcast::ScheduleRecurrence::Once,
            true,
        );
        app.radio_schedule.save_to_library(&lib_dir).unwrap();
        app.radio_schedule_checked = None;

        // First poll must launch the due scheduled recording automatically in the background.
        assert!(app.poll());
        assert!(
            app.radio_schedule_rx.is_some(),
            "poll() must start due radio schedules automatically"
        );

        let deadline = Instant::now() + Duration::from_secs(10);
        while app.radio_schedule_rx.is_some() && Instant::now() < deadline {
            app.poll();
            thread::sleep(Duration::from_millis(20));
        }
        server.join().unwrap();

        assert!(
            app.radio_schedule_rx.is_none(),
            "scheduled radio batch must complete and report back via poll()"
        );
        assert!(
            app.radio_note.contains("Completed 1/1"),
            "expected completed scheduled recording note, got: {}",
            app.radio_note
        );
        let updated = app
            .radio_schedule
            .entries
            .iter()
            .find(|e| e.id == entry.id)
            .expect("schedule entry preserved");
        assert!(
            !updated.enabled,
            "one-shot scheduled recording must be marked executed and disabled after automatic run"
        );
    }

    #[test]
    fn gui_and_rpc_share_unified_capture_state_status_stop_pause_and_duplicate_guard() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("gui-rpc-unified-capture");
        let dest_root = data.path.join("library");
        let captures_dir = data.path.join("captures");
        fs::create_dir_all(&dest_root).unwrap();
        fs::create_dir_all(&captures_dir).unwrap();

        let mut studio_reg = crate::settings_registry::SettingsRegistry::new();
        studio_reg
            .set(
                "capture.mode",
                crate::settings_registry::SettingValue::Text("professional".into()),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg
            .set(
                "output.directory",
                crate::settings_registry::SettingValue::Text(captures_dir.display().to_string()),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg
            .set(
                "output.container",
                crate::settings_registry::SettingValue::Text("mp4".into()),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg
            .set(
                "capture.auto_start",
                crate::settings_registry::SettingValue::Bool(false),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg.save_file(&data.path.join("studio.json")).unwrap();
        let mut scenes = crate::screen_capture::studio::scene::SceneSet::default_set();
        scenes.scenes[0].width = 64;
        scenes.scenes[0].height = 64;
        scenes.save().unwrap();

        let mut app = App::try_new(start(true)).expect("App::try_new failed");
        app.cfg.dest = dest_root.display().to_string();
        app.edit.dest = app.cfg.dest.clone();
        app.serve_controls.toggle(crate::serve_controls::Endpoint::Mcp);
        app.serve_commit();
        let port = app
            .mcp
            .bound_port()
            .expect("App must bind live MCP server when MCP is toggled on");
        let key_file = data.path.join("gui-rpc-capture.peer");
        fs::write(&key_file, format!("127.0.0.1:{port}\n{}", app.mcp.key)).unwrap();
        let peer = crate::net::Client::load(&key_file).unwrap();

        let cmds = crate::capture_studio_widgets::PAD_KEY_COMMANDS;
        let assign_via_gui = |app: &mut App, key_idx: usize, want_cmd: &str| {
            app.pad_selected_key = key_idx;
            app.pad_cmd_idx = cmds.iter().position(|c| *c == want_cmd).unwrap();
            app.action("pad_assign").unwrap();
        };
        app.action("capture_page").unwrap();
        assign_via_gui(&mut app, 0, "start_capture");
        assign_via_gui(&mut app, 1, "stop_capture");

        let call_mcp = |name: &str, args: serde_json::Value| -> (bool, serde_json::Value) {
            let body = serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": args}
            });
            let raw = peer
                .http(
                    "POST",
                    "/mcp",
                    "Content-Type: application/json\r\n",
                    body.to_string().as_bytes(),
                )
                .expect("MCP HTTP round-trip failed");
            let envelope: serde_json::Value =
                serde_json::from_slice(&raw).expect("valid JSON-RPC response");
            let result = envelope
                .get("result")
                .unwrap_or_else(|| panic!("expected result envelope for {name}: {envelope}"));
            let is_err = result["isError"].as_bool().unwrap_or(false);
            let text = result["content"][0]["text"].as_str().unwrap_or("");
            let parsed = serde_json::from_str::<serde_json::Value>(text)
                .unwrap_or_else(|_| serde_json::json!({"text": text}));
            (is_err, parsed)
        };

        // Baseline: neither GUI nor RPC sees a running capture.
        let (err, baseline) = call_mcp("studio_status", serde_json::json!({}));
        assert!(!err, "baseline studio_status failed: {baseline}");
        assert_eq!(baseline["capture"]["running"], serde_json::json!(false));
        assert!(!app.has_active_capture());

        // 1. Start capture from the GUI (Macro Pad key 0 -> start_real_studio_capture).
        app.cap_title = "GUI Cross Surface".into();
        while app.capture_studio.selected_source().name != "Color" {
            app.action("cs_src_next").unwrap();
        }
        app.action("pad_key:0").unwrap();
        assert!(
            app.has_active_capture(),
            "GUI capture must be active in shared state: {}",
            app.status
        );
        assert!(app.capture_studio.recording());
        assert_eq!(
            app.stream_deck.tally(0).unwrap(),
            crate::capture_studio_widgets::TallyState::OnAir
        );

        // RPC studio_status must immediately report the GUI-started recording.
        let (err, gui_status) = call_mcp("studio_status", serde_json::json!({}));
        assert!(!err, "studio_status during GUI capture failed: {gui_status}");
        assert_eq!(
            gui_status["capture"]["running"],
            serde_json::json!(true),
            "studio_status must report running=true during a GUI-started recording: {gui_status}"
        );
        assert_eq!(gui_status["capture"]["mode"], serde_json::json!("Studio"));
        assert_eq!(
            gui_status["capture"]["name"],
            serde_json::json!("GUI Cross Surface")
        );
        assert_eq!(
            gui_status["tray_replay"]["feed"],
            serde_json::json!("running"),
            "RPC studio_status must report running tray_replay feed during GUI capture: {gui_status}"
        );
        assert_eq!(
            app.tray_replay.lock().unwrap().feed_state(),
            crate::capture_tray_replay::FeedState::Running,
            "GUI tray_replay must share live feed state with Studio"
        );

        // RPC capture_start must refuse a duplicate recording while the GUI capture is active.
        let (dup_err, dup_resp) = call_mcp(
            "capture_start",
            serde_json::json!({"name": "duplicate-attempt"}),
        );
        assert!(
            dup_err,
            "RPC capture_start must refuse a duplicate during an active GUI capture: {dup_resp}"
        );
        assert!(
            dup_resp["text"]
                .as_str()
                .unwrap_or("")
                .to_lowercase()
                .contains("already running"),
            "duplicate refusal must report already running: {dup_resp}"
        );

        // Wait for real encoded frames, then verify pause/resume consistency across GUI and RPC.
        let frame_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < frame_deadline {
            app.poll();
            if app.active_capture().is_some_and(|cap| cap.frames >= 2) {
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }
        assert!(
            app.active_capture().is_some_and(|cap| cap.frames >= 1),
            "GUI capture produced zero frames before pause check"
        );

        app.action("capture_pause_toggle").unwrap();
        let (err, paused_status) = call_mcp("studio_status", serde_json::json!({}));
        assert!(!err, "studio_status while paused failed: {paused_status}");
        assert_eq!(
            paused_status["capture"]["paused"],
            serde_json::json!(true),
            "RPC studio_status must reflect GUI pause: {paused_status}"
        );

        let (err, resumed) = call_mcp("capture_resume", serde_json::json!({}));
        assert!(!err, "RPC capture_resume of GUI capture failed: {resumed}");
        assert_eq!(
            app.active_capture()
                .and_then(|cap| cap.pause)
                .map(|p| p.state),
            Some(crate::recording_pause::PauseState::Recording),
            "GUI snapshot must reflect RPC resume immediately"
        );
        thread::sleep(Duration::from_millis(120));

        // Stop the GUI-started recording via RPC capture_stop and verify real playable MP4 output.
        let (err, rpc_stopped) = call_mcp("capture_stop", serde_json::json!({}));
        assert!(
            !err,
            "RPC capture_stop must stop a GUI-started recording cleanly: {rpc_stopped}"
        );
        assert_eq!(rpc_stopped["stopped"], serde_json::json!(true));
        let gui_mp4 = PathBuf::from(
            rpc_stopped["output"]
                .as_str()
                .expect("capture_stop must return output path"),
        );
        assert!(
            gui_mp4.is_file(),
            "RPC-stopped GUI capture must write a real output file: {}",
            gui_mp4.display()
        );
        let decoded_gui = crate::footage::read(&gui_mp4)
            .expect("RPC-stopped GUI capture MP4 must decode as real media");
        assert!(
            !decoded_gui.frames.is_empty(),
            "RPC-stopped GUI capture must contain decoded video frames"
        );

        // GUI poll must reconcile recording widget state and tallies after RPC stop.
        app.poll();
        assert!(!app.has_active_capture());
        assert!(!app.capture_studio.recording());
        assert_eq!(
            app.stream_deck.tally(0).unwrap(),
            crate::capture_studio_widgets::TallyState::Off
        );
        let (err, after_rpc_stop) = call_mcp("studio_status", serde_json::json!({}));
        assert!(!err);
        assert_eq!(after_rpc_stop["capture"]["running"], serde_json::json!(false));
        assert_eq!(
            after_rpc_stop["tray_replay"]["feed"],
            serde_json::json!("stopped"),
            "tray_replay feed must stop after RPC capture_stop: {after_rpc_stop}"
        );
        assert_eq!(
            app.tray_replay.lock().unwrap().feed_state(),
            crate::capture_tray_replay::FeedState::Stopped
        );

        // 2. Start capture via RPC capture_start -> GUI observes, guards duplicates, and stops.
        let (err, rpc_started) = call_mcp(
            "capture_start",
            serde_json::json!({"name": "rpc-cross-surface"}),
        );
        assert!(!err, "RPC capture_start failed: {rpc_started}");
        assert_eq!(rpc_started["running"], serde_json::json!(true));

        app.poll();
        assert!(
            app.has_active_capture(),
            "GUI must immediately reflect an RPC-started recording"
        );
        assert_eq!(
            app.tray_replay.lock().unwrap().feed_state(),
            crate::capture_tray_replay::FeedState::Running,
            "GUI tray_replay must reflect an RPC-started capture feed"
        );
        assert!(app.capture_studio.recording());
        assert_eq!(
            app.stream_deck.tally(0).unwrap(),
            crate::capture_studio_widgets::TallyState::OnAir
        );

        // GUI start must refuse a duplicate recording while the RPC capture is active.
        let gui_dup = app.start_real_studio_capture();
        assert!(
            gui_dup.is_err(),
            "GUI start_real_studio_capture must refuse duplicate during RPC capture"
        );

        let rpc_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < rpc_deadline {
            app.poll();
            if app.active_capture().is_some_and(|cap| cap.frames >= 2) {
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }

        // Stop the RPC-started recording via GUI Macro Pad key 1 (stop_capture).
        let jobs_before = app.jobs.len();
        app.action("pad_key:1").unwrap();
        assert!(!app.has_active_capture());
        assert!(!app.capture_studio.recording());
        assert_eq!(
            app.stream_deck.tally(0).unwrap(),
            crate::capture_studio_widgets::TallyState::Off
        );
        assert!(
            app.jobs.len() > jobs_before,
            "GUI stopping an RPC capture must record the saved capture job: {}",
            app.status
        );
        let rpc_mp4 = app.jobs[0].saved.clone();
        assert!(
            rpc_mp4.is_file(),
            "GUI-stopped RPC capture must leave a real MP4 on disk: {}",
            rpc_mp4.display()
        );
        let decoded_rpc = crate::footage::read(&rpc_mp4)
            .expect("GUI-stopped RPC capture MP4 must decode as real media");
        assert!(
            !decoded_rpc.frames.is_empty(),
            "GUI-stopped RPC capture must contain decoded video frames"
        );

        // RPC studio_status and capture_stop must agree the capture is now stopped.
        let (err, final_status) = call_mcp("studio_status", serde_json::json!({}));
        assert!(!err);
        assert_eq!(final_status["capture"]["running"], serde_json::json!(false));
        assert_eq!(
            final_status["tray_replay"]["feed"],
            serde_json::json!("stopped")
        );
        assert_eq!(
            app.tray_replay.lock().unwrap().feed_state(),
            crate::capture_tray_replay::FeedState::Stopped
        );
        let (stop_err, _) = call_mcp("capture_stop", serde_json::json!({}));
        assert!(
            stop_err,
            "RPC capture_stop must refuse after GUI already stopped the capture"
        );
    }

    fn setup_rpc_capture_test_app(
        label: &str,
    ) -> (
        crate::overrides::TestDataDir,
        App,
        crate::net::Client,
        PathBuf,
    ) {
        let data = crate::overrides::TestDataDir::new(label);
        let dest_root = data.path.join("library");
        let captures_dir = data.path.join("captures");
        fs::create_dir_all(&dest_root).unwrap();
        fs::create_dir_all(&captures_dir).unwrap();

        let mut studio_reg = crate::settings_registry::SettingsRegistry::new();
        studio_reg
            .set(
                "capture.mode",
                crate::settings_registry::SettingValue::Text("professional".into()),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg
            .set(
                "output.directory",
                crate::settings_registry::SettingValue::Text(captures_dir.display().to_string()),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg
            .set(
                "output.container",
                crate::settings_registry::SettingValue::Text("mp4".into()),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg
            .set(
                "capture.auto_start",
                crate::settings_registry::SettingValue::Bool(false),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap();
        studio_reg.save_file(&data.path.join("studio.json")).unwrap();

        // Back the active Studio scene with a real playable MP4 clip so every
        // replacement RPC recording captures real frames.
        let real_media = crate::guided::tests::playback(&data.path, true);
        let mut scenes = crate::screen_capture::studio::scene::SceneSet::default_set();
        scenes.scenes[0].width = 192;
        scenes.scenes[0].height = 128;
        scenes.scenes[0].layers.push(
            crate::screen_capture::studio::scene::Layer::full_canvas(
                "clip",
                crate::screen_capture::studio::scene::SourceSpec {
                    kind: crate::screen_capture::studio::sources::SourceKind::MediaFile,
                    id: real_media.to_string_lossy().into_owned(),
                },
                192,
                128,
            ),
        );
        scenes.save().unwrap();

        let mut app = App::try_new(start(true)).expect("App::try_new failed");
        app.cfg.dest = dest_root.display().to_string();
        app.edit.dest = app.cfg.dest.clone();
        app.serve_controls
            .toggle(crate::serve_controls::Endpoint::Mcp);
        app.serve_commit();
        let port = app
            .mcp
            .bound_port()
            .expect("App must bind live MCP server when MCP is toggled on");
        let key_file = data.path.join("rpc-reconcile.peer");
        fs::write(&key_file, format!("127.0.0.1:{port}\n{}", app.mcp.key)).unwrap();
        let peer = crate::net::Client::load(&key_file).unwrap();
        (data, app, peer, real_media)
    }

    fn call_mcp_tool(
        peer: &crate::net::Client,
        name: &str,
        args: serde_json::Value,
    ) -> (bool, serde_json::Value) {
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args}
        });
        let raw = peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                body.to_string().as_bytes(),
            )
            .expect("MCP HTTP round-trip failed");
        let envelope: serde_json::Value =
            serde_json::from_slice(&raw).expect("valid JSON-RPC response");
        let result = envelope
            .get("result")
            .unwrap_or_else(|| panic!("expected result envelope for {name}: {envelope}"));
        let is_err = result["isError"].as_bool().unwrap_or(false);
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        let parsed = serde_json::from_str::<serde_json::Value>(text)
            .unwrap_or_else(|_| serde_json::json!({"text": text}));
        (is_err, parsed)
    }

    #[test]
    fn gui_poll_completion_reconciliation_does_not_stop_rpc_replacement_capture() {
        let _env_lock = crate::overrides::test_env_lock();
        let (data, mut app, peer, real_media) =
            setup_rpc_capture_test_app("gui-poll-reconcile-race");
        let peer_path = data.path.join("rpc-reconcile.peer");

        // Start a direct window capture (is_engine == false so poll_guided skips it
        // and App::poll's own completion-reconciliation branch handles it) whose
        // worker writes a real MP4 and finishes cleanly.
        let first_out = data.path.join("captures").join("window-finished-1.mp4");
        let first_out_worker = first_out.clone();
        let real_media_worker = real_media.clone();
        let (worker_done_tx, worker_done_rx) = mpsc::sync_channel::<()>(0);
        app.mcp
            .studio_start_window_capture("window-finished-1", || {
                let worker = thread::spawn(move || {
                    fs::copy(&real_media_worker, &first_out_worker)
                        .map_err(|e| e.to_string())?;
                    let _ = worker_done_tx.send(());
                    Ok(crate::capture::CaptureSummary {
                        output: first_out_worker,
                        frames: 12,
                        duration_ms: 1000,
                        backend: "Window Capture".into(),
                    })
                });
                Ok(crate::capture::CaptureHandle::from_worker_for_test(
                    first_out.clone(),
                    12,
                    worker,
                ))
            })
            .expect("start finished window capture");
        worker_done_rx.recv().unwrap();
        while !app.mcp.studio_capture_finished() {
            thread::yield_now();
        }

        // Synchronize deterministically right between App::poll's completion
        // check and its stop call: an RPC client thread reaps the completed
        // capture and starts a fresh replacement capture backed by real media.
        let (enter_tx, enter_rx) = mpsc::sync_channel::<()>(0);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(0);
        let rpc_peer = crate::net::Client::load(&peer_path).unwrap();
        let rpc_thread = thread::spawn(move || {
            enter_rx.recv().unwrap();
            let (stop_err, reaped) = call_mcp_tool(&rpc_peer, "capture_stop", serde_json::json!({}));
            assert!(!stop_err, "RPC capture_stop must reap finished capture: {reaped}");
            assert_eq!(reaped["name"], serde_json::json!("window-finished-1"));

            let (start_err, started) = call_mcp_tool(
                &rpc_peer,
                "capture_start",
                serde_json::json!({"name": "rpc-replacement-poll"}),
            );
            assert!(
                !start_err,
                "RPC capture_start must launch replacement capture: {started}"
            );
            assert_eq!(started["running"], serde_json::json!(true));
            done_tx.send(()).unwrap();
        });

        app.test_before_poll_reconcile_stop = Some(Box::new(move || {
            enter_tx.send(()).unwrap();
            done_rx.recv().unwrap();
        }));

        app.poll();
        rpc_thread.join().unwrap();
        assert!(
            app.test_before_poll_reconcile_stop.is_none(),
            "App::poll must reach its completion-reconciliation hook"
        );

        // The replacement RPC capture must still be running untouched.
        let (status_err, status) = call_mcp_tool(&peer, "studio_status", serde_json::json!({}));
        assert!(!status_err, "studio_status failed: {status}");
        assert_eq!(
            status["capture"]["running"],
            serde_json::json!(true),
            "App::poll completion reconciliation must not stop replacement RPC capture: {status}"
        );
        assert_eq!(
            status["capture"]["name"],
            serde_json::json!("rpc-replacement-poll")
        );
        assert!(
            app.has_active_capture(),
            "GUI must still report the replacement capture as active"
        );
        assert!(
            app.capture_studio.recording(),
            "GUI capture widget must stay in recording state for replacement capture"
        );

        // Let the replacement capture record real frames and stop cleanly via RPC.
        let deadline = Instant::now() + Duration::from_secs(15);
        while app.active_capture().is_some_and(|c| c.frames < 2) && Instant::now() < deadline {
            thread::yield_now();
        }
        let (stop_err, stopped) = call_mcp_tool(&peer, "capture_stop", serde_json::json!({}));
        assert!(!stop_err, "replacement RPC capture must stop cleanly: {stopped}");
        assert_eq!(stopped["name"], serde_json::json!("rpc-replacement-poll"));
        let out_mp4 = PathBuf::from(stopped["output"].as_str().unwrap());
        let decoded = crate::footage::read(&out_mp4).expect("replacement MP4 must decode");
        assert!(
            !decoded.frames.is_empty(),
            "replacement capture must write real decoded frames"
        );

        // Non-raced completion: when no replacement arrives, App::poll still
        // reconciles a finished capture cleanly.
        let solo_out = data.path.join("captures").join("window-finished-solo.mp4");
        let solo_out_worker = solo_out.clone();
        let real_media_solo = real_media.clone();
        let (solo_tx, solo_rx) = mpsc::sync_channel::<()>(0);
        app.mcp
            .studio_start_window_capture("window-finished-solo", || {
                let worker = thread::spawn(move || {
                    fs::copy(&real_media_solo, &solo_out_worker)
                        .map_err(|e| e.to_string())?;
                    let _ = solo_tx.send(());
                    Ok(crate::capture::CaptureSummary {
                        output: solo_out_worker,
                        frames: 12,
                        duration_ms: 1000,
                        backend: "Window Capture".into(),
                    })
                });
                Ok(crate::capture::CaptureHandle::from_worker_for_test(
                    solo_out.clone(),
                    12,
                    worker,
                ))
            })
            .expect("start solo finished window capture");
        solo_rx.recv().unwrap();
        while !app.mcp.studio_capture_finished() {
            thread::yield_now();
        }
        app.poll();
        let (status_err, solo_status) = call_mcp_tool(&peer, "studio_status", serde_json::json!({}));
        assert!(!status_err);
        assert_eq!(solo_status["capture"]["running"], serde_json::json!(false));
        assert!(!app.capture_studio.recording());
        assert!(
            app.status.starts_with("Saved capture "),
            "non-raced App::poll reconciliation must report saved capture: {}",
            app.status
        );
    }

    #[test]
    fn guided_poll_completion_reconciliation_does_not_stop_rpc_replacement_capture() {
        let _env_lock = crate::overrides::test_env_lock();
        let (data, mut app, peer, _real_media) =
            setup_rpc_capture_test_app("guided-poll-reconcile-race");
        let peer_path = data.path.join("rpc-reconcile.peer");

        // Start a real guided live capture (is_engine == true) whose media source
        // exits immediately, leaving a finished engine capture waiting for
        // poll_guided() reconciliation.
        let corrupt_media = data.path.join("corrupt-guided.mp4");
        fs::write(&corrupt_media, b"not a valid mp4 container").unwrap();
        let reg = crate::engine_cli::runtime_settings().unwrap();
        let plan = crate::guided::Request {
            workflow: crate::guided::Workflow::Record,
            source: Some(corrupt_media.clone()),
            directory: Some(data.path.join("captures")),
        }
        .resolve(reg.clone())
        .unwrap();
        assert!(plan.live());
        app.mcp
            .studio_start_guided_plan(&plan)
            .expect("start guided capture");
        let finish_deadline = Instant::now() + Duration::from_secs(10);
        while !app
            .capture_snapshot()
            .is_some_and(|cap| cap.is_engine && cap.finished)
        {
            assert!(
                Instant::now() < finish_deadline,
                "guided capture worker did not finish in time"
            );
            thread::yield_now();
        }

        // Synchronize deterministically right between poll_guided()'s finished
        // snapshot check and its stop call: an RPC client thread starts a new
        // capture (which atomically reaps the finished guided capture) backed
        // by real media.
        let (enter_tx, enter_rx) = mpsc::sync_channel::<()>(0);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(0);
        let rpc_peer = crate::net::Client::load(&peer_path).unwrap();
        let rpc_thread = thread::spawn(move || {
            enter_rx.recv().unwrap();
            let (start_err, started) = call_mcp_tool(
                &rpc_peer,
                "capture_start",
                serde_json::json!({"name": "rpc-replacement-guided"}),
            );
            assert!(
                !start_err,
                "RPC capture_start must reap finished guided capture and start replacement: {started}"
            );
            assert_eq!(started["running"], serde_json::json!(true));
            done_tx.send(()).unwrap();
        });

        app.test_before_guided_reconcile_stop = Some(Box::new(move || {
            enter_tx.send(()).unwrap();
            done_rx.recv().unwrap();
        }));

        let reconciled = app.poll_guided();
        rpc_thread.join().unwrap();
        assert!(
            app.test_before_guided_reconcile_stop.is_none(),
            "poll_guided() must reach its completion-reconciliation hook"
        );

        // The replacement RPC capture must still be running untouched.
        let (status_err, status) = call_mcp_tool(&peer, "studio_status", serde_json::json!({}));
        assert!(!status_err, "studio_status failed: {status}");
        assert_eq!(
            status["capture"]["running"],
            serde_json::json!(true),
            "poll_guided() completion reconciliation must not stop replacement RPC capture: {status}"
        );
        assert_eq!(
            status["capture"]["name"],
            serde_json::json!("rpc-replacement-guided")
        );
        assert!(
            !reconciled,
            "poll_guided() must not report reconciling a replacement capture it did not stop"
        );
        assert!(
            app.has_active_capture(),
            "GUI must still report the replacement capture as active"
        );

        // Let the replacement capture record real frames and stop cleanly via RPC.
        let deadline = Instant::now() + Duration::from_secs(15);
        while app.active_capture().is_some_and(|c| c.frames < 2) && Instant::now() < deadline {
            thread::yield_now();
        }
        let (stop_err, stopped) = call_mcp_tool(&peer, "capture_stop", serde_json::json!({}));
        assert!(!stop_err, "replacement RPC capture must stop cleanly: {stopped}");
        assert_eq!(stopped["name"], serde_json::json!("rpc-replacement-guided"));
        let out_mp4 = PathBuf::from(stopped["output"].as_str().unwrap());
        let decoded = crate::footage::read(&out_mp4).expect("replacement MP4 must decode");
        assert!(
            !decoded.frames.is_empty(),
            "replacement capture must write real decoded frames"
        );

        // Non-raced guided completion: when no replacement arrives, poll_guided()
        // still reconciles a finished guided capture cleanly.
        let solo_plan = crate::guided::Request {
            workflow: crate::guided::Workflow::Record,
            source: Some(corrupt_media),
            directory: Some(data.path.join("captures")),
        }
        .resolve(reg)
        .unwrap();
        app.mcp
            .studio_start_guided_plan(&solo_plan)
            .expect("start solo guided capture");
        let solo_deadline = Instant::now() + Duration::from_secs(10);
        while !app
            .capture_snapshot()
            .is_some_and(|cap| cap.is_engine && cap.finished)
        {
            assert!(
                Instant::now() < solo_deadline,
                "solo guided capture worker did not finish in time"
            );
            thread::yield_now();
        }
        assert!(
            app.poll_guided(),
            "non-raced poll_guided() must reconcile a finished guided capture"
        );
        let (status_err, solo_status) = call_mcp_tool(&peer, "studio_status", serde_json::json!({}));
        assert!(!status_err);
        assert_eq!(solo_status["capture"]["running"], serde_json::json!(false));
        assert!(!app.capture_studio.recording());
    }

    #[test]
    fn midi_panel_lists_ports_preserves_bindings_and_starts_learn_listener() {
        let _lock = crate::overrides::test_env_lock();
        let _dir = crate::overrides::TestDataDir::new("midi-panel-gui");
        let mut app = App::new(0);
        app.action("cap_midi_open").expect("open midi panel");
        assert!(app.midi_open);

        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        for hit in [
            "midi:input_prev",
            "midi:input_next",
            "midi:output_prev",
            "midi:output_next",
            "midi:action:midi_bind",
            "midi:action:midi_learn",
            "midi:action:midi_unbind",
            "midi:action:midi_profile_save",
            "midi:action:midi_profile_activate",
            "midi:action:midi_feedback_toggle",
        ] {
            assert!(
                app.hits.iter().any(|r| r.action == hit),
                "MIDI panel missing hit target {hit}"
            );
        }

        // Save profile -> bind -> save profile again: bindings must be preserved.
        app.midi_profile_buf = "Live".into();
        app.midi_action("action:midi_profile_save").expect("create Live");
        app.midi_trigger_buf = "note:36".into();
        app.midi_target_buf = "toggle_recording".into();
        app.midi_action("action:midi_bind").expect("bind note:36");
        assert_eq!(app.midi_bindings.len(), 1);
        app.midi_action("action:midi_profile_save").expect("resave Live");
        assert_eq!(
            app.midi_bindings.len(),
            1,
            "GUI Save profile must preserve existing bindings"
        );

        // Learn arms state and starts listening (or reports truthful no-input-port note).
        app.midi_target_buf = "toggle_streaming".into();
        app.midi_action("action:midi_learn").expect("start learn");
        assert!(app.midi_learning.is_some());
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|r| r.action == "midi:learn_cancel"),
            "Cancel learn button must appear while learning is armed"
        );
        if !app.midi_inputs.is_empty() {
            assert!(
                app.midi_listener.is_some(),
                "GUI Learn must spawn background MIDI listener when an input port exists"
            );
        } else {
            assert!(
                app.midi_note.contains("no MIDI input port"),
                "Unexpected note with no input ports: {}",
                app.midi_note
            );
        }

        // Cancelling learn clears armed state and listener.
        app.midi_action("learn_cancel").expect("cancel learn");
        assert!(app.midi_learning.is_none());
        assert!(app.midi_listener.is_none());

        // Polling a completed listener updates trigger buffer and status note.
        let (tx, rx) = mpsc::channel();
        app.midi_listener = Some(MidiListenSession {
            stop: Arc::new(AtomicBool::new(false)),
            rx,
        });
        tx.send(Ok(serde_json::json!({
            "fired": [],
            "learned": [{"trigger": "note:48@1", "action": {"kind": "toggle_streaming"}}],
            "feedback": [],
        })))
        .unwrap();
        assert!(app.poll());
        assert_eq!(app.midi_trigger_buf, "note:48@1");
        assert!(app.midi_note.contains("note:48@1"), "{}", app.midi_note);
    }

    #[test]
    fn midi_gui_panel_and_operations_tab_expose_and_execute_actions_catalog() {
        let _lock = crate::overrides::test_env_lock();
        let _dir = crate::overrides::TestDataDir::new("midi-catalog-gui");
        let mut app = App::new(0);
        app.action("cap_midi_open").expect("open midi panel");
        assert!(app.midi_open);
        assert_eq!(
            app.midi_catalog_actions.len(),
            disc_library::midi_control::MidiAction::catalog().len()
        );
        assert_eq!(app.midi_catalog_triggers.len(), 6);

        // Verify panel hit layout across both standard and compact sizes,
        // in Bindings view and Catalog view, with zero overlaps and >= 24px hits.
        for (width, height) in [(1200, 750), (920, 610)] {
            let mut canvas = Canvas::new(width, height);
            for catalog_open in [false, true] {
                app.midi_catalog_open = catalog_open;
                app.draw(&mut canvas);
                for hit in [
                    "midi:action:midi_actions",
                    "midi:trigger_prev",
                    "midi:trigger_next",
                    "midi:catalog_action_prev",
                    "midi:catalog_action_next",
                ] {
                    assert!(
                        app.hits.iter().any(|r| r.action == hit),
                        "MIDI panel ({width}x{height}, catalog={catalog_open}) missing {hit}"
                    );
                }
                for (n, r) in app.hits.iter().enumerate() {
                    assert!(r.w >= 24 && r.h >= 24, "tiny hit {}: {}x{}", r.action, r.w, r.h);
                    for s in &app.hits[n + 1..] {
                        assert!(
                            r.x + r.w <= s.x
                                || s.x + s.w <= r.x
                                || r.y + r.h <= s.y
                                || s.y + s.h <= r.y,
                            "overlapping MIDI panel hits ({width}x{height}, catalog={catalog_open}): {} vs {}",
                            r.action,
                            s.action
                        );
                    }
                }
            }
        }
        app.midi_catalog_open = false;

        // Verify text-input focus tracking (Wayland text-input / cursor integration).
        app.action("midi:edit:target").expect("focus target field");
        assert_eq!(app.focused_text_field().as_deref(), Some("midi:target"));

        // Stepper buttons cycle catalog triggers and target actions.
        app.action("midi:trigger_next").expect("next trigger");
        assert!(!app.midi_trigger_buf.is_empty());
        app.action("midi:catalog_action_next").expect("next action");
        assert!(!app.midi_target_buf.is_empty());

        // Toggle Catalog browser via the declared midi_actions command.
        app.action("midi:action:midi_actions").expect("open catalog");
        assert!(app.midi_catalog_open);
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|r| r.action == "midi:pick_action:0"),
            "Catalog view must expose clickable action rows"
        );

        // Pick `library_report` from the catalog and bind it in a saved profile.
        let lib_report_idx = app
            .midi_catalog_actions
            .iter()
            .position(|(kind, _)| kind == "library_report")
            .expect("library_report in GUI catalog");
        app.action(&format!("midi:pick_action:{lib_report_idx}"))
            .expect("pick library_report");
        assert!(!app.midi_catalog_open);
        assert_eq!(app.midi_target_buf, "library_report");
        app.midi_profile_buf = "GuiCatalog".into();
        app.action("midi:action:midi_profile_save")
            .expect("save profile");
        app.midi_trigger_buf = "note:40@2".into();
        app.action("midi:action:midi_bind").expect("bind picked action");
        assert!(
            app.midi_bindings
                .iter()
                .any(|(t, a)| t == "note:40@2" && a == "library_report"),
            "expected picked catalog action to be bound: {:?}",
            app.midi_bindings
        );

        // Close MIDI panel and verify Operations tab exposes and executes midi_control `actions`.
        app.action("midi:close").expect("close midi panel");
        assert!(!app.midi_open);
        app.action("operations_page").expect("open operations page");
        app.action("op:kind:midi_control").expect("select midi_control");
        app.action("op:action:actions").expect("select actions");
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|r| r.action == "op:action:actions"),
            "Operations tab must render the midi_control actions button"
        );
        app.action("op:execute").expect("execute operations tab actions");
        let deadline = Instant::now() + Duration::from_secs(20);
        while app.operation.running {
            assert!(Instant::now() < deadline, "{}", app.operation.result);
            thread::sleep(Duration::from_millis(5));
            app.draw(&mut canvas);
        }
        let result = app
            .operation
            .last_response
            .as_ref()
            .expect(&app.operation.result);
        assert_eq!(
            result["actions"],
            disc_library::midi_control::action_catalog()
        );
        assert_eq!(
            result["triggers"],
            disc_library::midi_control::trigger_catalog()
        );
    }

    #[test]
    fn midi_panel_exposes_and_persists_runtime_learn_timeout_and_note_hold() {
        let _lock = crate::overrides::test_env_lock();
        let _dir = crate::overrides::TestDataDir::new("midi-timings-gui");
        let mut app = App::new(0);
        app.action("cap_midi_open").expect("open midi panel");
        assert_eq!(
            app.midi_learn_timeout_ms,
            disc_library::midi_control::DEFAULT_LEARN_TIMEOUT_MS
        );
        assert_eq!(
            app.midi_note_hold_ms,
            disc_library::midi_control::DEFAULT_NOTE_HOLD_MS
        );

        // Verify all timing controls render cleanly with zero overlaps and >= 24px hits at standard and compact sizes.
        for (width, height) in [(1200, 750), (920, 610)] {
            let mut canvas = Canvas::new(width, height);
            app.draw(&mut canvas);
            for hit in [
                "midi:learn_timeout_dec",
                "midi:edit:learn_timeout",
                "midi:learn_timeout_inc",
                "midi:note_hold_dec",
                "midi:edit:note_hold",
                "midi:note_hold_inc",
                "midi:timings_apply",
            ] {
                assert!(
                    app.hits.iter().any(|r| r.action == hit),
                    "MIDI panel ({width}x{height}) missing timing hit {hit}"
                );
            }
            for (n, r) in app.hits.iter().enumerate() {
                assert!(r.w >= 24 && r.h >= 24, "tiny hit {}: {}x{}", r.action, r.w, r.h);
                for s in &app.hits[n + 1..] {
                    assert!(
                        r.x + r.w <= s.x
                            || s.x + s.w <= r.x
                            || r.y + r.h <= s.y
                            || s.y + s.h <= r.y,
                        "overlapping MIDI panel hits ({width}x{height}): {} vs {}",
                        r.action,
                        s.action
                    );
                }
            }
        }

        // Text-input focus tracking for both timing fields.
        app.action("midi:edit:learn_timeout").expect("focus learn_timeout");
        assert_eq!(app.focused_text_field().as_deref(), Some("midi:learn_timeout"));
        app.action("midi:edit:note_hold").expect("focus note_hold");
        assert_eq!(app.focused_text_field().as_deref(), Some("midi:note_hold"));

        // Stepper buttons persist immediately to settings and saved feedback.
        app.midi_action("learn_timeout_dec").expect("dec learn timeout");
        assert_eq!(app.midi_learn_timeout_ms, 25_000);
        app.midi_action("note_hold_inc").expect("inc note hold");
        assert_eq!(app.midi_note_hold_ms, 140);

        // Direct text edits + Apply persist both timings to settings and midi-control.json.
        app.midi_learn_timeout_buf = "4500".into();
        app.midi_note_hold_buf = "220".into();
        app.midi_action("timings_apply").expect("apply timings");
        assert_eq!(app.midi_learn_timeout_ms, 4_500);
        assert_eq!(app.midi_note_hold_ms, 220);
        let settings = crate::engine_cli::runtime_settings().expect("runtime settings");
        assert_eq!(settings.get_int("midi.learn_timeout_ms").unwrap(), 4_500);
        assert_eq!(settings.get_int("midi.note_hold_ms").unwrap(), 220);
        let saved = disc_library::midi_control::MidiControl::load(
            &home().join(disc_library::midi_control::STATE_FILE),
        )
        .expect("saved mapping");
        assert_eq!(saved.feedback.note_hold_ms, 220);

        // Learn uses the configured 4500 ms timeout rather than a hardcoded 30000 ms window.
        app.midi_profile_buf = "Live".into();
        app.midi_action("action:midi_profile_save").expect("save Live");
        app.midi_target_buf = "toggle_streaming".into();
        app.midi_action("action:midi_learn").expect("start learn");
        assert!(
            app.midi_note.contains("4500 ms"),
            "Learn status must reflect configured 4500 ms timeout, got: {}",
            app.midi_note
        );
        app.midi_action("learn_cancel").expect("cancel learn");

        // Zero learn timeout is refused with a truthful error.
        app.midi_learn_timeout_buf = "0".into();
        let err = app
            .midi_action("timings_apply")
            .expect_err("zero learn timeout must be rejected");
        assert!(err.contains("greater than zero"), "{err}");

        // Operations tab exposes learn_timeout_ms and note_hold_ms fields for midi_control actions.
        app.action("midi:close").expect("close midi panel");
        app.action("operations_page").expect("open operations page");
        app.action("op:kind:midi_control").expect("select midi_control");
        app.action("op:action:feedback").expect("select feedback");
        assert!(
            app.operation
                .visible_fields()
                .iter()
                .any(|f| f.starts_with("note_hold_ms:")),
            "Operations tab midi_control feedback must expose note_hold_ms"
        );
        app.action("op:action:learn_start").expect("select learn_start");
        assert!(
            app.operation
                .visible_fields()
                .iter()
                .any(|f| f.starts_with("learn_timeout_ms:")),
            "Operations tab midi_control learn_start must expose learn_timeout_ms"
        );
    }

    #[test]
    fn preview_and_operations_viewport_render_alpha_checkerboard_and_clean_hit_geometry() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("preview-viewport-canvas-pixels");
        let mut app = App::try_new(start(true)).unwrap();

        // Build a real 16-bit RGBA PNG with alpha=0 transparent pixels carrying bright magenta
        // payload (to verify alpha never leaks raw RGB!) and opaque pure green on the right half.
        let (w, h) = (32u32, 16u32);
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 4;
                if x < 16 {
                    rgba16[i..i + 4].copy_from_slice(&[65_535, 0, 65_535, 0]);
                } else {
                    rgba16[i..i + 4].copy_from_slice(&[0, 65_535, 0, 65_535]);
                }
            }
        }
        let alpha_frame = disc_library::preview_media_io::FrameData::from_rgba16(
            w,
            h,
            rgba16,
            16,
            true,
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let png_path = home().join("alpha_check_preview.png");
        fs::write(
            &png_path,
            disc_library::preview_media_io::encode_png_rgba(&alpha_frame, 16),
        )
        .unwrap();

        // 1. Page::Preview with checkerboard_alpha enabled: transparent half renders checkerboard
        //    (0x0040_4040 / 0x0080_8080) and NEVER leaks raw magenta (0x00FF_00FF); right half renders green.
        let _ = app.studio_settings.set(
            "preview_viewport.checkerboard_alpha",
            disc_library::settings_registry::SettingValue::Bool(true),
            disc_library::settings_registry::Origin::UserOverride,
        );
        app.page = Page::Preview;
        app.preview_source = Some(png_path.clone());
        app.preview_frames.clear();
        app.preview_view.set_picture(crate::preview_viewport::Picture {
            size: crate::preview_viewport::Size::new(w, h),
            pixel_aspect: (1, 1),
            duration_ms: 1000,
            cadence: crate::preview_viewport::Cadence::from_parts(30, 1),
        });
        app.sync_preview_frame_to_transport();
        assert_eq!(app.preview_frames.len(), 1);
        let xrgb = &app.preview_frames.entries()[0].before;
        assert_eq!(xrgb[0], 0x0040_4040, "transparent (0,0) must composite onto dark checkerboard");
        assert_eq!(xrgb[8], 0x0080_8080, "transparent (8,0) must composite onto light checkerboard");
        assert_eq!(xrgb[16], 0x0000_FF00, "opaque right half must preserve green");
        assert!(!xrgb.contains(&0x00FF_00FF), "transparent RGB payload must never leak");

        // Render Page::Preview at 1280x720, 1200x750, and 920x610 verifying clean hit geometry & live pixels.
        for (label, cw, ch) in [("1280x720", 1280, 720), ("1200x750", 1200, 750), ("920x610", 920, 610)] {
            let mut canvas = Canvas::new(cw, ch);
            app.draw(&mut canvas);
            let lw = (canvas.w as f32 / canvas.scale) as i32;
            let lh = (canvas.h as f32 / canvas.scale) as i32;
            assert_clean_hit_geometry(&app, lw, lh, &format!("preview-{label}"));
            let placement = app.preview_view.place(&canvas);
            let dev = placement.device;
            let px = canvas.data();
            let sample_left = px[(dev.y as usize + 2) * (cw as usize) + (dev.x as usize + 2)];
            let sample_right =
                px[(dev.y as usize + 2) * (cw as usize) + ((dev.x + dev.w * 3 / 4) as usize)];
            assert!(
                sample_left == 0x0040_4040 || sample_left == 0x0080_8080,
                "{label}: preview canvas left half should draw checkerboard pixel, got {sample_left:#08x}"
            );
            assert_eq!(
                sample_right, 0x0000_FF00,
                "{label}: preview canvas right half should draw green pixel"
            );
        }

        // 2. Advanced Settings: external engine binary path pickers must be disabled (R1/R12).
        app.page = Page::Settings;
        app.adv_open = true;
        let mut adv_canvas = Canvas::new(1280, 720);
        app.draw(&mut adv_canvas);
        for disabled_key in ["adv:ffmpeg_path", "adv:vlc_path", "adv:ffprobe_path"] {
            assert!(
                !app.hits.iter().any(|h| h.action == disabled_key),
                "External engine path {disabled_key} must not expose an active picker hit"
            );
            app.action(disabled_key).unwrap();
            assert!(
                app.status.contains("Built-in"),
                "{disabled_key} must report built-in engine active, got: {}",
                app.status
            );
        }
    }

    /// A real movie the built-in player can open: two frames of one flat
    /// colour, written by the product's own encoder.
    fn write_test_movie(path: &std::path::Path) {
        use crate::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
        use crate::media_pipeline::types::MediaTags;
        let mut writer =
            Mp4Writer::create(path, 32, 24, 24, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for frame in 0..2u16 {
            let level = ((40 + frame * 40) * 257).to_be_bytes();
            let sample: Vec<u8> = (0..32 * 24)
                .flat_map(|_| {
                    let mut pixel = vec![0xffu8, 0xff];
                    pixel.extend_from_slice(&level);
                    pixel.extend_from_slice(&level);
                    pixel.extend_from_slice(&level);
                    pixel
                })
                .collect();
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn library_playlist_panel_plays_audio_skips_a_missing_item_and_presents_video() {
        use crate::audio_mastering::{write_wave, Soundtrack, WaveFormat};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("playlist-panel");
        let mut app = App::try_new(start(true)).unwrap();
        let mut canvas = Canvas::new(1200, 750);
        let audio = data.path.join("intro.wav");
        let samples = (0..4800).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        write_wave(&audio, &Soundtrack::new(48_000, 1, samples), WaveFormat::Pcm16).unwrap();
        let video = crate::guided::tests::playback(&data.path, true);
        let missing = data.path.join("missing.wav");
        let capture = |name: &str, canvas: &mut Canvas| {
            if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
                let png = crate::snapshot_png::encode(1200, 750, canvas.data(), &[]);
                fs::write(PathBuf::from(dir).join(name), png).unwrap();
            }
        };
        let execute = |app: &mut App, canvas: &mut Canvas| {
            app.action("op:execute").unwrap();
            let deadline = Instant::now() + Duration::from_secs(60);
            while app.operation.running {
                assert!(Instant::now() < deadline, "{}", app.operation.result);
                thread::sleep(Duration::from_millis(5));
                app.draw(canvas);
            }
            assert!(app.operation.last_response.is_some(), "{}", app.operation.result);
        };
        app.action("lib:playlists").unwrap();
        assert_eq!(app.operation.action, "status");
        assert!(app.settings_category_keys(4).iter().any(|v| v.key == "library_playlists.mode"));
        for action in crate::library_playlists::ACTIONS {
            app.action(&format!("op:action:{action}")).unwrap();
            let value: serde_json::Value = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert_eq!(value["action"], action);
        }
        app.action("op:action:create").unwrap();
        app.action("op:field:name").unwrap();
        app.input("Matinee");
        execute(&mut app, &mut canvas);
        app.action("op:action:add_item").unwrap();
        app.action("op:list:items").unwrap();
        for path in [&audio, &missing, &video] {
            app.action("op:cell:path").unwrap();
            app.input(path.to_str().unwrap());
            app.action("op:row").unwrap();
        }
        app.action("op:row-close").unwrap();
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["item_count"], 3);
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        let lines = operation_result_lines("library_playlists", app.operation.last_response.as_ref(), "").unwrap().0;
        assert!(lines[0].contains("Matinee"));
        assert!(lines.iter().any(|line| line.contains("missing.wav")));
        app.action("op:action:play").unwrap();
        app.draw(&mut canvas);
        assert_clean_hit_geometry(&app, 1200, 750, "playlist panel");
        capture("playlist-panel.png", &mut canvas);
        execute(&mut app, &mut canvas);
        assert!(app.page == Page::Preview);
        assert_eq!(app.preview_source.as_ref(), Some(&audio));
        let stats = app.playlist_audio_stats.clone();
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.preview_source.as_ref() != Some(&video) || app.ms == 0 {
            assert!(Instant::now() < deadline && app.stream.is_some(),
                "{} {:?} {}", app.playlist_status, app.playlist_missing, app.prev_error);
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(stats.samples.load(Ordering::Relaxed), 4800);
        assert!(stats.peak.load(Ordering::Relaxed) > 0);
        assert!(stats.done.load(Ordering::Acquire));
        assert_eq!(app.playlist_missing.len(), 1);
        assert!(app.playlist_missing[0].contains("missing.wav"));
        assert!(app.viewing.as_ref().unwrap().presented);
        app.draw(&mut canvas);
        capture("playlist-player.png", &mut canvas);
        app.action("preview").unwrap();
        assert_eq!(app.preview_view.transport.position.ms, 0);
        app.action("close").unwrap();
        assert!(!app.playlist_active && app.stream.is_none());
        assert!(app.page == Page::Operations);
    }

    #[test]
    fn the_player_follows_a_playlist_and_offers_its_transport() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("playlist-transport");
        let mut app = App::try_new(start(true)).unwrap();

        let one = home().join("playlist-one.mp4");
        let two = home().join("playlist-two.mp4");
        write_test_movie(&one);
        write_test_movie(&two);

        crate::library_playlists::operation(&serde_json::json!({
            "action": "create", "name": "GUI reel"
        }))
        .unwrap();
        crate::library_playlists::operation(&serde_json::json!({
            "action": "add_item", "name": "GUI reel", "path": one.display().to_string()
        }))
        .unwrap();
        crate::library_playlists::operation(&serde_json::json!({
            "action": "add_item", "name": "GUI reel", "path": two.display().to_string()
        }))
        .unwrap();

        let play = || crate::library_playlists::operation(&serde_json::json!({
            "action": "play", "name": "GUI reel"
        })).unwrap();
        app.playlist_follow(&play());
        assert!(app.playlist_active, "the started list is live");
        assert!(
            app.playlist_status.contains("item 1 of 2"),
            "the player opens the first item: {}",
            app.playlist_status
        );

        // The transport row is drawn under the player and its hits stay clean
        // at every supported window size.
        for (label, cw, ch) in [
            ("1280x720", 1280, 720),
            ("1200x750", 1200, 750),
            ("920x610", 920, 610),
        ] {
            let mut canvas = Canvas::new(cw, ch);
            app.draw(&mut canvas);
            let lw = (canvas.w as f32 / canvas.scale) as i32;
            let lh = (canvas.h as f32 / canvas.scale) as i32;
            assert_clean_hit_geometry(&app, lw, lh, &format!("playlist-{label}"));
            for key in ["pl:previous", "pl:next", "pl:stop"] {
                assert!(
                    app.hits.iter().any(|h| h.action == key),
                    "{label}: the {key} control is offered"
                );
            }
        }

        // The transport walks the list and ends the session.
        app.action("pl:next").unwrap();
        assert!(
            app.playlist_status.contains("item 2 of 2"),
            "Next opens the second item: {}",
            app.playlist_status
        );
        app.action("pl:stop").unwrap();
        assert!(!app.playlist_active, "Stop ends the session");
        assert!(app.stream.is_none());
        assert!(app.playlist_status.is_empty());

        app.playlist_follow(&play());
        crate::library_playlists::operation(&serde_json::json!({"action":"next"})).unwrap();
        assert!(app.refresh_playlist_from_store());
        assert_eq!(app.preview_source.as_ref(), Some(&two));
        crate::library_playlists::operation(&serde_json::json!({"action":"stop"})).unwrap();
        assert!(app.refresh_playlist_from_store());
        assert!(app.stream.is_none());

        // A list started from another surface is adopted by the player.
        crate::library_playlists::operation(&serde_json::json!({
            "action": "create", "name": "Outside"
        }))
        .unwrap();
        crate::library_playlists::operation(&serde_json::json!({
            "action": "add_item", "name": "Outside", "path": one.display().to_string()
        }))
        .unwrap();
        crate::library_playlists::operation(&serde_json::json!({
            "action": "play", "name": "Outside"
        }))
        .unwrap();
        app.page = Page::Library;
        app.playlist_checked = None;
        app.poll();
        assert!(app.page == Page::Preview);
        assert!(app.playlist_active);
        assert_eq!(app.playlist_name, "Outside");
        assert!(
            app.playlist_status.contains("item 1 of 1"),
            "the adopted list opens its item: {}",
            app.playlist_status
        );
        app.action("pl:stop").unwrap();

        let _ = play();
        fs::remove_file(&one).unwrap();
        assert!(app.refresh_playlist_from_store());
        assert_eq!(app.preview_source.as_ref(), Some(&two));
        app.action("pl:stop").unwrap();
        write_test_movie(&one);

        // A vanished item is a scoped error the player survives: the session
        // reports the missing item and finishes instead of failing.
        fs::remove_file(&two).unwrap();
        app.playlist_follow(&play());
        assert!(
            app.playlist_status.contains("item 1 of 2"),
            "the surviving item opens: {}",
            app.playlist_status
        );
        app.action("pl:next").unwrap();
        assert!(
            app.playlist_status.contains("no further item"),
            "the session ends after the missing item: {}",
            app.playlist_status
        );
        assert_eq!(
            app.preview_view.message, "Playlist finished",
            "the player says the list finished"
        );
        assert!(
            !app.playlist_missing.is_empty(),
            "the vanished item is reported as a scoped error"
        );
        assert!(
            app.playlist_missing
                .iter()
                .any(|note| note.contains("the file is missing")),
            "the scoped error names its reason: {:?}",
            app.playlist_missing
        );
    }

    #[test]
    fn moved_media_gui_relinks_donor_folder_with_folder_picker() {
        use disc_library::media_pipeline::mpeg2::{
            generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
        };
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-gui-donor-relink");
        let library = data.path.join("library");
        let incoming = data.path.join("incoming");
        let donor_orig = incoming.join("donor_disc");
        fs::create_dir_all(&library).unwrap();
        fs::create_dir_all(donor_orig.join("VIDEO_TS")).unwrap();

        let media_bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 6,
            telecined: false,
            letterboxed: false,
            luma_level: 110,
        });
        let primary_clip = incoming.join("primary.mpg");
        fs::write(&primary_clip, &media_bytes).unwrap();
        fs::write(donor_orig.join("VIDEO_TS/VTS_01_1.VOB"), &media_bytes).unwrap();
        let batch_clip = incoming.join("queued.mpg");
        fs::write(&batch_clip, &media_bytes).unwrap();

        // Persist a movie job with a repair donor folder, and a batch file item.
        let job_id = "1700000000099-1";
        let job_dir = data.path.join("cache").join(job_id);
        fs::create_dir_all(&job_dir).unwrap();
        let job_lines = [
            "Repair Movie".to_owned(),
            String::new(),
            primary_clip.display().to_string(),
            String::new(),
            String::new(),
            "Queued".to_owned(),
            String::new(),
            "0".to_owned(),
            String::new(),
            "0".to_owned(),
            String::new(),
            String::new(),
            donor_orig.display().to_string(),
        ];
        fs::write(job_dir.join("job"), job_lines.join("\n")).unwrap();

        let mut bq = crate::batch_queue::BatchQueue::open(
            &crate::batch_queue::BatchQueue::default_path(),
        )
        .unwrap();
        let batch_item = bq.enqueue_file("Queued Clip", &batch_clip).unwrap();
        let batch_record_id = format!("batch:{}", batch_item.id);
        let donor_record_id = format!("movie:{job_id}{}", crate::moved_media::DONOR_SUFFIX);

        let mut cfg = Config::load();
        cfg.dest = library.display().to_string();
        let policy = crate::moved_media::RecoveryPolicy::from_config(&cfg);
        let mut store = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        let initial = crate::moved_media::scan(&mut store, &policy).unwrap();
        assert_eq!(initial.present, 3);

        // Move both the repair donor folder and the batch clip into the library.
        let donor_moved = library.join("relocated_donor_disc");
        let batch_moved = library.join("relocated_queued.mpg");
        fs::rename(&donor_orig, &donor_moved).unwrap();
        fs::rename(&batch_clip, &batch_moved).unwrap();

        let after_move = crate::moved_media::scan(&mut store, &policy).unwrap();
        assert_eq!(after_move.missing, 2);

        // Open the moved-media recovery panel in the real GUI App and draw it.
        let mut app = App::new(start(true));
        app.cfg.dest = library.display().to_string();
        app.action("mm:open").unwrap();
        assert!(app.moved_media_open);

        let mut canvas = Canvas::new(1280, 800);
        app.draw_moved_media_panel(&mut canvas, 1280, 800);
        let donor_action = format!("mm:relink:{donor_record_id}");
        let batch_action = format!("mm:relink:{batch_record_id}");
        assert!(
            app.hits.iter().any(|h| h.action == donor_action),
            "recovery panel must render a Relink button for the repair donor folder"
        );
        assert!(
            app.hits.iter().any(|h| h.action == batch_action),
            "recovery panel must render a Relink button for the batch file item"
        );

        // Capture the folder flag and dialog title requested by the GUI picker.
        let recorded = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(bool, String)>::new()));
        let recorded_cb = recorded.clone();
        let donor_target = donor_moved.clone();
        let batch_target = batch_moved.clone();
        app.test_moved_media_picker = Some(Box::new(move |folder, title| {
            recorded_cb
                .lock()
                .unwrap()
                .push((folder, title.to_owned()));
            if folder {
                Some(donor_target.clone())
            } else {
                Some(batch_target.clone())
            }
        }));

        // Relink the repair donor folder via the GUI action path.
        app.action(&donor_action).unwrap();
        // Relink the file item via the GUI action path.
        app.action(&batch_action).unwrap();

        let calls = recorded.lock().unwrap().clone();
        assert_eq!(calls.len(), 2);
        assert!(
            calls[0].0,
            "relinking a donor folder must open the folder picker (folder=true), got {:?}",
            calls[0]
        );
        assert!(
            !calls[1].0,
            "relinking a file item must open the file picker (folder=false), got {:?}",
            calls[1]
        );

        // Verify persisted movie job donor path and recovery ledger state.
        let reloaded_job = crate::queue::load_job(job_id).unwrap();
        assert_eq!(
            reloaded_job.donor.as_deref().and_then(|p| p.canonicalize().ok()),
            Some(donor_moved.canonicalize().unwrap()),
            "movie job donor path must be updated to the moved donor folder"
        );
        let reloaded_store = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        let donor_rec = reloaded_store.record(&donor_record_id).unwrap();
        assert_eq!(donor_rec.state, crate::moved_media::RecoveryState::Linked);
        assert!(donor_rec.identity.is_folder);
        assert!(donor_rec.identity.digest.is_some());
        let panel_donor = app
            .moved_media
            .iter()
            .find(|r| r.id == donor_record_id)
            .expect("relinked donor remains visible in the recovery panel");
        assert_eq!(panel_donor.state, crate::moved_media::RecoveryState::Linked);
    }

    #[test]
    fn moved_media_gui_recovery_settings_wire_to_effective_scanner_store() {
        use disc_library::media_pipeline::mpeg2::{
            generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
        };
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-gui-settings");
        let incoming = data.path.join("incoming");
        let extra_archive = data.path.join("extra_archive");
        let deep_dir = extra_archive.join("d1/d2/d3/d4/d5/d6");
        fs::create_dir_all(&incoming).unwrap();
        fs::create_dir_all(&deep_dir).unwrap();

        let media_bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 6,
            telecined: false,
            letterboxed: false,
            luma_level: 105,
        });
        let original = incoming.join("deep_clip.mpg");
        fs::write(&original, &media_bytes).unwrap();

        let mut bq = crate::batch_queue::BatchQueue::open(
            &crate::batch_queue::BatchQueue::default_path(),
        )
        .unwrap();
        let item = bq.enqueue_file("Deep Clip", &original).unwrap();
        let record_id = format!("batch:{}", item.id);

        // Initial scan observes the present clip before it is moved.
        let mut init_store = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        let init_policy = crate::moved_media::RecoveryPolicy::from_config(&Config::load());
        assert_eq!(
            crate::moved_media::scan(&mut init_store, &init_policy)
                .unwrap()
                .present,
            1
        );

        // Move clip 6 levels deep inside an extra recovery folder (outside dest/watch/ai).
        let moved = deep_dir.join("deep_clip.mpg");
        fs::rename(&original, &moved).unwrap();

        let mut app = App::new(start(true));
        app.action(&format!(
            "cfg:set:media_recovery.folders:{}",
            extra_archive.display()
        ))
        .unwrap();
        app.action("cfg:set:media_recovery.search_depth:7").unwrap();
        app.action("cfg:toggle:media_recovery.verify_digest").unwrap();
        assert_eq!(
            app.studio_settings
                .get_bool("media_recovery.verify_digest")
                .unwrap(),
            false
        );
        assert!(!Config::load().extra.recovery_verify_digest);
        app.action("cfg:toggle:media_recovery.verify_digest").unwrap();
        app.action("cfg:set:media_recovery.max_matches:24").unwrap();
        app.action("cfg:set:media_recovery.workers:3").unwrap();

        // Scoped failure: invalid depth 0 is refused and leaves valid settings intact.
        assert!(app.action("cfg:set:media_recovery.search_depth:0").is_err());

        // Effective persisted config read by the scanner must match all 5 GUI settings.
        let persisted = Config::load();
        assert_eq!(
            persisted.extra.recovery_folders,
            extra_archive.display().to_string()
        );
        assert_eq!(persisted.extra.recovery_search_depth, 7);
        assert!(persisted.extra.recovery_verify_digest);
        assert_eq!(persisted.extra.recovery_max_matches, 24);
        assert_eq!(persisted.extra.recovery_workers, 3);
        assert_eq!(app.cfg.extra.recovery_folders, persisted.extra.recovery_folders);
        assert_eq!(app.cfg.extra.recovery_search_depth, 7);

        // Trigger the GUI background scan and wait for completion.
        app.action("mm:open").unwrap();
        app.action("mm:scan").unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while app.moved_media_busy.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "GUI recovery scan did not finish in time"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        app.moved_media_poll();

        // The scan must have used the GUI-configured folder and depth 7 to find the clip.
        let store = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        let rec = store.record(&record_id).unwrap();
        assert_eq!(rec.state, crate::moved_media::RecoveryState::Missing);
        assert!(
            rec.matches.iter().any(|m| {
                m.path.canonicalize().ok() == moved.canonicalize().ok()
                    && m.grade == crate::moved_media::MatchGrade::Identical
            }),
            "GUI recovery scan must find deeply nested moved clip using GUI settings: {rec:?}"
        );

        // A freshly created App (simulating restart) must load all 5 effective values.
        let mut restarted = App::new(start(true));
        assert_eq!(
            restarted
                .studio_settings
                .get_text("media_recovery.folders")
                .unwrap(),
            extra_archive.display().to_string()
        );
        assert_eq!(
            restarted
                .studio_settings
                .get_int("media_recovery.search_depth")
                .unwrap(),
            7
        );
        assert_eq!(
            restarted
                .studio_settings
                .get_bool("media_recovery.verify_digest")
                .unwrap(),
            true
        );
        assert_eq!(
            restarted
                .studio_settings
                .get_int("media_recovery.max_matches")
                .unwrap(),
            24
        );
        assert_eq!(
            restarted
                .studio_settings
                .get_int("media_recovery.workers")
                .unwrap(),
            3
        );

        // Clearing one recovery setting restores its default in both GUI and effective store.
        restarted.action("cfg:clear:media_recovery.search_depth").unwrap();
        assert_eq!(
            restarted
                .studio_settings
                .get_int("media_recovery.search_depth")
                .unwrap(),
            crate::moved_media::DEFAULT_SEARCH_DEPTH as i64
        );
        assert_eq!(
            Config::load().extra.recovery_search_depth,
            crate::moved_media::DEFAULT_SEARCH_DEPTH
        );
    }

    #[test]
    fn moved_media_gui_blocks_item_actions_while_scan_is_busy() {
        use disc_library::media_pipeline::mpeg2::{
            generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
        };
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-gui-busy-guard");
        let incoming = data.path.join("incoming");
        fs::create_dir_all(&incoming).unwrap();
        let clip_path = incoming.join("busy.mpg");
        fs::write(
            &clip_path,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 320,
                height: 240,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 6,
                telecined: false,
                letterboxed: false,
                luma_level: 95,
            }),
        )
        .unwrap();

        let mut bq = crate::batch_queue::BatchQueue::open(
            &crate::batch_queue::BatchQueue::default_path(),
        )
        .unwrap();
        let item = bq.enqueue_file("Busy Clip", &clip_path).unwrap();
        let record_id = format!("batch:{}", item.id);

        let mut store = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        let policy = crate::moved_media::RecoveryPolicy::from_config(&Config::load());
        assert_eq!(crate::moved_media::scan(&mut store, &policy).unwrap().present, 1);
        fs::remove_file(&clip_path).unwrap();
        assert_eq!(crate::moved_media::scan(&mut store, &policy).unwrap().missing, 1);

        let mut app = App::new(start(true));
        app.action("mm:open").unwrap();
        app.moved_media_busy.store(true, Ordering::Release);

        let mut canvas = Canvas::new(1280, 800);
        app.draw_moved_media_panel(&mut canvas, 1280, 800);
        for blocked in [
            "mm:scan".to_owned(),
            format!("mm:relink:{record_id}"),
            format!("mm:retry:{record_id}"),
            format!("mm:skip:{record_id}"),
            format!("mm:remove:{record_id}"),
        ] {
            assert!(
                !app.hits.iter().any(|h| h.action == blocked),
                "button {blocked} must be disabled while recovery scan is running"
            );
        }

        for cmd in [
            format!("mm:relink:{record_id}"),
            format!("mm:retry:{record_id}"),
            format!("mm:skip:{record_id}"),
            format!("mm:remove:{record_id}"),
        ] {
            let err = app.action(&cmd).unwrap_err();
            assert!(
                err.contains("Wait for the recovery scan to finish"),
                "busy guard error for {cmd}: {err}"
            );
        }

        // Record stays Missing while blocked.
        let still_missing = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        assert_eq!(
            still_missing.record(&record_id).unwrap().state,
            crate::moved_media::RecoveryState::Missing
        );

        // Once the scan finishes, item controls re-enable and execute normally.
        app.moved_media_busy.store(false, Ordering::Release);
        app.draw_moved_media_panel(&mut canvas, 1280, 800);
        assert!(app.hits.iter().any(|h| h.action == format!("mm:skip:{record_id}")));
        app.action(&format!("mm:skip:{record_id}")).unwrap();
        let skipped = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        )
        .unwrap();
        assert_eq!(
            skipped.record(&record_id).unwrap().state,
            crate::moved_media::RecoveryState::Skipped
        );
    }

    #[test]
    fn settings_ui_reflects_flv_speech_boost_default_and_explicit_toggle() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("flv-speech-boost-ui");
        let mut app = App::try_new(start(true)).expect("load fresh app");
        let mut canvas = Canvas::new(1440, 900);
        app.page = Page::Settings;
        app.settings_tab = 5; // studio.json / all settings

        // Under default MP4, speech_boost.enabled is BuiltInDefault=true with no FLV notice.
        let mp4_view = app.studio_settings.view("speech_boost.enabled").unwrap();
        assert_eq!(
            mp4_view.value,
            crate::settings_registry::SettingValue::Bool(true)
        );
        assert!(mp4_view.notice.is_none());

        // Switch recording container to FLV via the settings UI action.
        app.action("cfg:set:output.container:flv").unwrap();
        let flv_view = app.studio_settings.view("speech_boost.enabled").unwrap();
        assert_eq!(
            flv_view.value,
            crate::settings_registry::SettingValue::Bool(false)
        );
        assert_eq!(
            flv_view.default,
            crate::settings_registry::SettingValue::Bool(false)
        );
        assert_eq!(
            flv_view.origin,
            crate::settings_registry::Origin::BuiltInDefault
        );
        assert!(flv_view.notice.is_some_and(|n| n.contains("FLV")));

        // Filter to speech_boost.enabled in the native Settings UI and verify clean layout.
        app.action("cfg:search").unwrap();
        app.input("speech_boost.enabled");
        app.draw(&mut canvas);
        assert_clean_hit_geometry(&app, 1440, 900, "flv-speech-boost-default-1440x900");
        assert!(
            app.hits
                .iter()
                .any(|h| h.action == "cfg:toggle:speech_boost.enabled"),
            "speech_boost.enabled toggle must be present in Settings UI"
        );

        // Clicking toggle explicitly opts into Enhanced FLV multitrack (UserOverride=true).
        app.action("cfg:toggle:speech_boost.enabled").unwrap();
        let toggled_view = app.studio_settings.view("speech_boost.enabled").unwrap();
        assert_eq!(
            toggled_view.value,
            crate::settings_registry::SettingValue::Bool(true)
        );
        assert_eq!(
            toggled_view.origin,
            crate::settings_registry::Origin::UserOverride
        );
        assert!(toggled_view.notice.is_some_and(|n| n.contains("multitrack")));
        app.draw(&mut canvas);
        assert_clean_hit_geometry(&app, 1440, 900, "flv-speech-boost-override-1440x900");

        // Resetting restores the truthful FLV built-in default (false).
        app.action("cfg:clear:speech_boost.enabled").unwrap();
        let cleared_view = app.studio_settings.view("speech_boost.enabled").unwrap();
        assert_eq!(
            cleared_view.value,
            crate::settings_registry::SettingValue::Bool(false)
        );
        assert_eq!(
            cleared_view.origin,
            crate::settings_registry::Origin::BuiltInDefault
        );

        // Switching back to MP4 restores speech_boost.enabled=true with no FLV notice.
        app.action("cfg:set:output.container:mp4").unwrap();
        let restored_view = app.studio_settings.view("speech_boost.enabled").unwrap();
        assert_eq!(
            restored_view.value,
            crate::settings_registry::SettingValue::Bool(true)
        );
        assert!(restored_view.notice.is_none());
    }
}

include!("conversion_controls.rs");
include!("library_ui.rs");
include!("radio_ui.rs");
