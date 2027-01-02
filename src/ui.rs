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
    power_poll: Instant,
    power_notice: Option<crate::completion_actions::power::Notice>,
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
}
impl App {
    fn try_new(win: H) -> R<Self> {
        Self::try_new_with_options(win, true)
    }

    fn try_new_with_options(win: H, start_schedulers: bool) -> R<Self> {
        let mut cfg = Config::load();
        let (tx, rx) = mpsc::channel();
        let (notice_tx, notice_rx) = mpsc::channel();
        let mut studio_settings = crate::engine_cli::runtime_settings()?;
        crate::engine_cli::sync_target_height_from_settings(&mut studio_settings);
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
        mcp.attach_completion_outputs();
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
            power_poll: Instant::now(),
            power_notice: None,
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
        };
        if !a.cfg.dest.is_empty() {
            a.status = "Settings loaded. Ready for a movie.".into();
            a.radio_schedule = disc_library::radio_podcast::RecordingSchedule::load_from_library(
                std::path::Path::new(&a.cfg.dest),
            );
        }
        a.lib.convert_height = a.cfg.height;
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
    fn is_text_input_focused(&self) -> bool {
        self.focused_text_field().is_some()
            || (self.src_mgr_open && !self.src_mgr_editing.is_empty())
            || (self.radio_open && !self.radio_editing.is_empty())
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
        let previous_height = self.studio_settings.get_int("enc.target_height").ok();
        let next_height = refreshed.get_int("enc.target_height").ok();
        self.studio_settings = refreshed;
        if previous_height != next_height {
            if let Some(height) = next_height.and_then(|v| u32::try_from(v).ok()) {
                if self.edit.height == self.cfg.height {
                    self.edit.height = height;
                }
                self.cfg.height = height;
                if !self.lib.convert_lossless {
                    self.lib.convert_height = height;
                }
            }
        }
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
        if self.power_poll.elapsed() >= Duration::from_millis(200) {
            self.power_poll = Instant::now();
            let notice = crate::completion_actions::power::pending().ok().flatten();
            change |= self.power_notice != notice;
            self.power_notice = notice;
        }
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
        if let Some(notice) = &self.power_notice {
            let key = format!("cancel_power:{}", notice.id);
            let label = if notice.power == "sleep" { "Sleep" } else { "Shutdown" };
            let message = format!("{label} in {} seconds    ·    Save open work", notice.remaining_seconds);
            // Keep the cancellation control reachable on every page, even
            // while a conversion owns the Operations panel.
            self.hits.retain(|hit| hit.y + hit.h <= h - 32);
            c.fill_rect(0, h - 32, w, 32, CHROME);
            c.txt(18, h - 25, w - 200, &message, 15, true, AMBER);
            self.btn(c, w - 174, h - 31, 156, 30, &key, "Cancel power", 4);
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


include!("conversion_controls.rs");
include!("library_ui.rs");
include!("radio_ui.rs");
