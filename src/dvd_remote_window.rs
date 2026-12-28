//! Manual DVD/Blu-ray navigation and live playback window.
//!
//! Owns one native picture surface (`720x405` aspect-fitted) and ten remote
//! buttons driven through [`Remote::open`] and [`Remote::poll`], connected in
//! production to the [`crate::dvd_remote`] playback engine, the desktop
//! Operations event loop, the public `dvd_remote` `window` operation, and
//! interactive disc menu selection.

use crate::{disc::R, native::*, paint::*};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::Ordering,
        mpsc::{self, Sender},
        Mutex, OnceLock,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Navigate(i32),
    Menu,
    Next,
    StopPreview,
    Use,
    Cancel,
}
#[derive(Clone, Copy)]
struct Button(i32, i32, i32, i32, &'static str, Action);
use Action::*;
const BUTTONS: [Button; 10] = [
    Button(80, 478, 52, 36, "↑", Navigate(1)),
    Button(80, 562, 52, 36, "↓", Navigate(2)),
    Button(20, 520, 52, 36, "←", Navigate(3)),
    Button(140, 520, 52, 36, "→", Navigate(4)),
    Button(80, 520, 52, 36, "OK", Navigate(0)),
    Button(216, 552, 100, 42, "Main menu", Menu),
    Button(324, 552, 88, 42, "Next title", Next),
    Button(420, 552, 120, 42, "Stop preview", StopPreview),
    Button(548, 552, 74, 42, "Cancel", Cancel),
    Button(630, 552, 110, 42, "Start copy", Use),
];
fn hit(x: i32, y: i32) -> Option<Action> {
    BUTTONS
        .iter()
        .find(|&&Button(l, t, w, h, _, _)| x >= l && y >= t && x < l + w && y < t + h)
        .map(|b| b.5)
}
fn key(v: usize) -> Option<Action> {
    match v {
        27 => Some(Cancel),
        13 | 32 => Some(Navigate(0)),
        38 => Some(Navigate(1)),
        40 => Some(Navigate(2)),
        37 => Some(Navigate(3)),
        39 => Some(Navigate(4)),
        77 => Some(Menu),
        78 => Some(Next),
        83 => Some(StopPreview),
        85 => Some(Use),
        _ => None,
    }
}
/// The operations panel shares the navigation keys with the preview window.
/// Enter and space retain their usual focused-control behavior on the panel.
pub(crate) fn navigation_button(code: usize) -> Option<&'static str> {
    match key(code) {
        Some(Navigate(1)) => Some("up"),
        Some(Navigate(2)) => Some("down"),
        Some(Navigate(3)) => Some("left"),
        Some(Navigate(4)) => Some("right"),
        Some(Menu) => Some("menu"),
        Some(Next) => Some("title"),
        _ => match code {
            33 => Some("previous"),
            34 => Some("next"),
            36 => Some("top_menu"),
            _ => None,
        },
    }
}

/// Map a native remote window [`Action`] to its canonical [`crate::dvd_remote`] button name.
pub(crate) fn action_to_remote_button(action: Action) -> Option<&'static str> {
    match action {
        Navigate(1) => Some("up"),
        Navigate(2) => Some("down"),
        Navigate(3) => Some("left"),
        Navigate(4) => Some("right"),
        Navigate(0) => Some("enter"),
        Navigate(_) => None,
        Menu => Some("menu"),
        Next => Some("title"),
        StopPreview => Some("pause"),
        Use => Some("play"),
        Cancel => None,
    }
}

fn blit_picture(c: &mut Canvas, frame: &crate::dvd_remote::DecodedFrame) {
    if frame.width == 0 || frame.height == 0 {
        return;
    }
    let vx = c.px(20).max(0) as usize;
    let vy = c.px(58).max(0) as usize;
    let vw = c.px(720).max(1) as usize;
    let vh = c.px(405).max(1) as usize;
    let scale = (vw as f64 / frame.width as f64).min(vh as f64 / frame.height as f64);
    let dw = ((frame.width as f64 * scale).round() as usize).clamp(1, vw);
    let dh = ((frame.height as f64 * scale).round() as usize).clamp(1, vh);
    let left = vx + (vw - dw) / 2;
    let top = vy + (vh - dh) / 2;
    let stride = c.w.max(1) as usize;
    let max_h = c.h.max(1) as usize;
    let pixels = c.data();
    for y in 0..dh {
        let dy = top + y;
        if dy >= max_h {
            break;
        }
        let sy = (y * frame.height / dh).min(frame.height - 1);
        for x in 0..dw {
            let dx = left + x;
            if dx >= stride {
                break;
            }
            let sx = (x * frame.width / dw).min(frame.width - 1);
            let src = (sy * frame.width + sx) * 4;
            if src + 2 < frame.rgba.len() {
                pixels[dy * stride + dx] = u32::from_be_bytes([
                    0,
                    frame.rgba[src],
                    frame.rgba[src + 1],
                    frame.rgba[src + 2],
                ]);
            }
        }
    }
}

fn draw(
    c: &mut Canvas,
    title: &str,
    status: &str,
    hint: &str,
    enabled: bool,
    hover: Option<Action>,
    frame: Option<&crate::dvd_remote::DecodedFrame>,
) {
    c.data().fill(0x080f1a);
    c.disc(36, 29, 15, false);
    c.txt(63, 13, 515, title, 21, true, WHITE);
    c.dot(617, 30, 4, CYAN);
    c.txt(
        630,
        18,
        108,
        if enabled { "PREVIEW" } else { "DVD MENU" },
        14,
        true,
        CYAN,
    );
    c.panel(18, 56, 724, 409, 6, 0x03070c, LINE);
    if let Some(frame) = frame {
        blit_picture(c, frame);
    }
    c.txt(
        216,
        480,
        524,
        status,
        18,
        true,
        if enabled { GREEN } else { WHITE },
    );
    c.txt(216, 510, 524, hint, 14, false, SOFT);
    for Button(x, y, w, h, label, k) in BUTTONS {
        let off = matches!(k, Use | StopPreview) && !enabled;
        let hot = hover == Some(k) && !off;
        let (bg, fg) = if off {
            (PANEL, MUTED)
        } else if k == Use {
            (CYAN, DARK)
        } else if k == Navigate(0) {
            (0x13303e, CYAN)
        } else {
            (FIELD, WHITE)
        };
        c.panel(
            x,
            y,
            w,
            h,
            8,
            if hot { mix(bg, 0xc9ffff, 0.16) } else { bg },
            if hot || k == Use && enabled {
                CYAN
            } else {
                LINE
            },
        );
        c.center(
            x,
            y,
            w,
            h,
            label,
            if matches!(k, Navigate(1..=4)) { 21 } else { 15 },
            true,
            fg,
        );
    }
}

pub struct Remote {
    pub window: DvdWindow,
    canvas: Canvas,
    title: String,
    hover: Option<Action>,
    down: Option<Action>,
    dirty: bool,
    status: String,
    hint: String,
    enabled: bool,
    frame: Option<crate::dvd_remote::DecodedFrame>,
    frame_digest: String,
    last: Instant,
}

impl Remote {
    pub fn open(title: &str, hidden: bool) -> R<Self> {
        let window = DvdWindow::create(&format!("Disc Library  /  {title}"), hidden)?;
        let mut canvas = Canvas::new(
            (760. * window.scale).round() as i32,
            (612. * window.scale).round() as i32,
        );
        canvas.scale = window.scale;
        let mut r = Self {
            window,
            canvas,
            title: title.into(),
            hover: None,
            down: None,
            dirty: true,
            status: String::new(),
            hint: String::new(),
            enabled: false,
            frame: None,
            frame_digest: String::new(),
            last: Instant::now(),
        };
        r.render(
            "Opening disc…",
            "Use arrows and Enter or click a disc menu item.",
            false,
        );
        Ok(r)
    }

    pub fn set_frame(&mut self, frame: Option<&crate::dvd_remote::DecodedFrame>) {
        let digest = frame.map(|f| f.digest.as_str()).unwrap_or("");
        if digest != self.frame_digest {
            self.frame_digest = digest.to_owned();
            self.frame = frame.cloned();
            self.dirty = true;
        }
    }

    pub fn render_report(
        &mut self,
        report: &Value,
        frame: Option<&crate::dvd_remote::DecodedFrame>,
    ) {
        self.set_frame(frame);
        let in_title = report["in_title"] == true;
        let paused = report["paused"] == true;
        let title = report["current_title"].as_u64().unwrap_or(1);
        let total = report["title_count"].as_u64().unwrap_or(1);
        let chapter = report["current_chapter"].as_u64().unwrap_or(1);
        let pos = report["position_ms"].as_u64().unwrap_or(0);
        let secs = pos / 1000;
        let timecode = format!(
            "{:02}:{:02}:{:02}.{:03}",
            secs / 3600,
            (secs / 60) % 60,
            secs % 60,
            pos % 1000
        );
        let mode = if report["playback"]["media_backed"] == false {
            "Metadata"
        } else if !in_title {
            "Menu"
        } else if paused {
            "Paused"
        } else {
            "Playing"
        };
        let status = format!("Title {title}/{total}  ·  Ch {chapter}  ·  {timecode}  ·  {mode}");
        let hint = if in_title {
            "S pauses/resumes · M menu · N next title · U plays · Esc closes"
        } else {
            "Arrows move highlight · Enter starts title · M menu · N next title · Esc closes"
        };
        self.render(&status, hint, in_title);
    }

    pub fn render(&mut self, status: &str, hint: &str, enabled: bool) {
        if self.dirty
            || status != self.status
            || hint != self.hint
            || enabled != self.enabled
            || self.last.elapsed() >= Duration::from_secs(1)
        {
            self.status = status.into();
            self.hint = hint.into();
            self.enabled = enabled;
            draw(
                &mut self.canvas,
                &self.title,
                status,
                hint,
                enabled,
                self.hover,
                self.frame.as_ref(),
            );
            self.canvas.show(self.window.hwnd);
            self.dirty = false;
            self.last = Instant::now()
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    pub fn test_key(&self, k: usize) {
        crate::native::test_key(self.window.hwnd, k);
    }
    #[cfg(all(test, windows))]
    pub fn test_key(&self, k: usize) {
        assert!(post_key_message(self.window.hwnd, k));
    }

    pub fn poll(&mut self) -> Option<Action> {
        let mut m = Msg::default();
        while peek_message(&mut m) {
            if m.id == 0x100 {
                if let Some(v) = key(m.wp) {
                    if m.lp & (1 << 30) == 0 {
                        return Some(v);
                    }
                    continue;
                }
            }
            if m.hwnd == self.window.hwnd {
                match m.id {
                    0x200 | 0x201 | 0x202 => {
                        let k = hit(
                            (m.lp as i16 as f32 / self.window.scale) as i32,
                            ((m.lp >> 16) as i16 as f32 / self.window.scale) as i32,
                        );
                        if k != self.hover {
                            self.hover = k;
                            self.dirty = true;
                        }
                        cursor(
                            k.is_some()
                                && (!matches!(k, Some(Use | StopPreview)) || self.enabled),
                        );
                        if m.id == 0x201 {
                            self.window.focus();
                            self.down = k;
                        }
                        if m.id == 0x202 && self.down.take() == k && k.is_some() {
                            return k;
                        }
                    }
                    15 | 5 => self.dirty = true,
                    _ => {}
                }
            }
            translate_message(&m);
            dispatch_message(&m);
            if QUIT.load(Ordering::Relaxed) {
                return Some(Cancel);
            }
        }
        QUIT.load(Ordering::Relaxed).then_some(Cancel)
    }
}

/// Live production controller binding a native [`Remote`] window to the
/// [`crate::dvd_remote`] playback engine on its owning event-loop thread.
pub struct RemoteSession {
    pub remote: Remote,
    pub audio_sink: disc_os_ffi::audio_out::AudioOutputSink,
    pub source: PathBuf,
    pub data_dir: PathBuf,
    pub hidden: bool,
    pub last_report: Value,
    pub last_frame: Option<crate::dvd_remote::DecodedFrame>,
    pub actions_dispatched: u64,
    last_refresh: Instant,
    last_checkpoint: Instant,
    checkpoint_interval: Duration,
}

impl RemoteSession {
    pub fn open(source: &Path, data_dir: &Path, title: &str, hidden: bool) -> R<Self> {
        let (report, frame) = crate::dvd_remote::operation_with_frame(
            &json!({"source": source, "action": "status"}),
            data_dir,
        )?;
        let mut remote = Remote::open(title, hidden)?;
        remote.render_report(&report, frame.as_ref());
        let audio_sink = disc_os_ffi::audio_out::AudioOutputSink::open(48_000, !hidden);
        let mut session = Self {
            remote,
            audio_sink,
            source: source.to_path_buf(),
            data_dir: data_dir.to_path_buf(),
            hidden,
            last_report: report,
            last_frame: frame,
            actions_dispatched: 0,
            last_refresh: Instant::now(),
            last_checkpoint: Instant::now(),
            checkpoint_interval: Duration::from_millis(crate::watch_state::preferences(data_dir)?.checkpoint_ms),
        };
        session.pump_audio();
        Ok(session)
    }

    /// Deliver any newly decoded PCM audio chunks from the live playback engine
    /// to the native OS audio sink while playing unpaused title media, or flush
    /// the audio device immediately when paused/in-menu.
    pub fn pump_audio(&mut self) {
        let in_title = self.last_report["in_title"].as_bool().unwrap_or(false);
        let paused = self.last_report["paused"].as_bool().unwrap_or(false);
        if in_title && !paused {
            for chunk in crate::dvd_remote::drain_live_audio(&self.data_dir, &self.source) {
                self.audio_sink
                    .write_pcm_i16(&chunk.pcm_i16, chunk.sample_rate, chunk.channels);
            }
        } else {
            self.audio_sink.pause_and_flush();
        }
    }

    pub fn sync_external(
        &mut self,
        report: &Value,
        frame: Option<&crate::dvd_remote::DecodedFrame>,
    ) {
        if self.last_report["profile"] != report["profile"] {
            return;
        }
        self.last_report = report.clone();
        self.last_frame = frame.cloned();
        self.remote.render_report(report, frame);
        self.pump_audio();
        self.last_refresh = Instant::now();
    }

    /// Poll native window input, dispatch any remote action through the live
    /// playback engine, and blit the latest decoded video/menu frame.
    /// Returns `Ok(None)` when the user cancels/closes the window.
    pub fn step(&mut self) -> R<Option<bool>> {
        let mut changed = false;
        if self.last_report["profile"] != crate::watch_state::active_profile(&self.data_dir)? {
            self.audio_sink.pause_and_flush();
            return Ok(None);
        }
        while let Some(action) = self.remote.poll() {
            if action == Cancel {
                self.audio_sink.pause_and_flush();
                return Ok(None);
            }
            self.dispatch_action(action)?;
            changed = true;
        }
        if !changed && self.last_refresh.elapsed() >= Duration::from_millis(50) {
            self.last_refresh = Instant::now();
            if let Some((frame, snap)) =
                crate::dvd_remote::live_frame(&self.data_dir, &self.source)
            {
                let prev_digest = self
                    .last_frame
                    .as_ref()
                    .map(|f| f.digest.as_str())
                    .unwrap_or("");
                let prev_pos = self.last_report["position_ms"].as_u64().unwrap_or(0);
                let live_pos = snap["live_position_ms"].as_u64().unwrap_or(prev_pos);
                if frame.digest != prev_digest || live_pos != prev_pos {
                    self.last_report["position_ms"] = json!(live_pos);
                    self.last_report["playback"] = snap;
                    if self.last_checkpoint.elapsed() >= self.checkpoint_interval
                        || self.last_report["playback"]["end_of_stream"] == true
                    {
                        self.checkpoint()?;
                    }
                    self.last_frame = Some(frame);
                    self.remote
                        .render_report(&self.last_report, self.last_frame.as_ref());
                    changed = true;
                }
            }
            self.pump_audio();
        }
        Ok(Some(changed))
    }

    pub fn dispatch_action(&mut self, action: Action) -> R<()> {
        let Some(button) = action_to_remote_button(action) else {
            return Ok(());
        };
        self.checkpoint()?;
        let (report, frame) = crate::dvd_remote::operation_with_frame(
            &json!({"source": self.source, "action": "press", "button": button}),
            &self.data_dir,
        )?;
        self.actions_dispatched = self.actions_dispatched.saturating_add(1);
        self.last_report = report;
        self.last_frame = frame;
        self.remote
            .render_report(&self.last_report, self.last_frame.as_ref());
        self.pump_audio();
        self.last_refresh = Instant::now();
        Ok(())
    }

    fn checkpoint(&mut self) -> R<()> {
        self.last_checkpoint = Instant::now();
        if self.last_report["in_title"] == true && self.last_report["paused"] == false
            && self.last_report["playback"]["media_backed"] == true
            && self.last_report["profile"] == crate::watch_state::active_profile(&self.data_dir)?
        {
            let report = crate::dvd_remote::operation_in(
                &json!({"source": self.source, "action": "status"}), &self.data_dir,
            )?;
            if let Some(error) = report["watch_error"].as_str() {
                return Err(error.into());
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_key(&mut self, k: usize) {
        self.remote.test_key(k);
    }
}

impl Drop for RemoteSession {
    fn drop(&mut self) {
        if let Err(e) = self.checkpoint() {
            eprintln!("Disc playback checkpoint failed: {e}");
        }
    }
}

/// Interactive disc menu loop used by `playback::menu` when the user opens
/// manual DVD menu selection.
pub(crate) fn run_interactive_menu(
    root: &Path,
    label: &str,
    all: &[Value],
) -> R<(usize, i32)> {
    let data_dir = crate::queue::home();
    let title = if label.trim().is_empty() {
        "DVD menu"
    } else {
        label
    };
    let mut session = RemoteSession::open(root, &data_dir, title, false)?;
    loop {
        if let Some(action) = session.remote.poll() {
            match action {
                Cancel => return Err("DVD menu cancelled".into()),
                Use => {
                    let chosen_title = session.last_report["current_title"]
                        .as_u64()
                        .unwrap_or(1) as usize;
                    let chosen_audio_idx = session.last_report["current_audio"]
                        .as_u64()
                        .unwrap_or(1)
                        .saturating_sub(1) as usize;
                    let stream = all
                        .iter()
                        .find(|v| v["title"] == chosen_title)
                        .and_then(|v| v["tracks"].as_array())
                        .and_then(|tracks| {
                            tracks
                                .get(chosen_audio_idx)
                                .or_else(|| tracks.first())
                                .and_then(|t| t["stream"].as_i64())
                        })
                        .unwrap_or(0) as i32;
                    return Ok((chosen_title, 48512 | (stream & 7)));
                }
                other => {
                    let _ = session.dispatch_action(other);
                }
            }
        }
        let _ = session.step();
        thread::sleep(Duration::from_millis(16));
    }
}

// ---------------------------------------------------------------------------
// Dedicated native-window thread backing `dvd_remote` `action: "window"`
// (used across CLI, `--serve` MCP/ACP/A2A, and background RPC peers).
// ---------------------------------------------------------------------------

enum WindowCommand {
    Status(Sender<Value>),
    Sync {
        report: Value,
        frame: Option<crate::dvd_remote::DecodedFrame>,
    },
    Close(Sender<Value>),
}

struct ActiveRemoteWindow {
    source: PathBuf,
    tx: Sender<WindowCommand>,
    handle: Option<JoinHandle<()>>,
}

fn active_window_slot() -> &'static Mutex<Option<ActiveRemoteWindow>> {
    static SLOT: OnceLock<Mutex<Option<ActiveRemoteWindow>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Notify any open background remote window when an external CLI/RPC command updates playback.
pub(crate) fn notify_window_update(
    source: &Path,
    report: &Value,
    frame: Option<&crate::dvd_remote::DecodedFrame>,
) {
    let canon = std::fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let guard = active_window_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = guard.as_ref() {
        if active.source == canon {
            let _ = active.tx.send(WindowCommand::Sync {
                report: report.clone(),
                frame: frame.cloned(),
            });
        }
    }
}

/// Close any open background native remote window cleanly (called on `--serve` / GUI exit).
pub(crate) fn close_active_window() {
    let taken = {
        let mut guard = active_window_slot().lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    };
    if let Some(mut active) = taken {
        let (reply_tx, reply_rx) = mpsc::channel();
        let _ = active.tx.send(WindowCommand::Close(reply_tx));
        let _ = reply_rx.recv_timeout(Duration::from_secs(2));
        if let Some(handle) = active.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Handle `dvd_remote` `action: "window"` (`window: "open" | "status" | "close"`).
pub(crate) fn window_operation(input: &Value, dir: &Path) -> R<Value> {
    let mode = input
        .get("window")
        .and_then(Value::as_str)
        .unwrap_or("status");
    let contract_version = input
        .get("contract_version")
        .and_then(Value::as_u64)
        .unwrap_or(crate::dvd_remote::CONTRACT_VERSION);
    if !crate::dvd_remote::SUPPORTED_CONTRACT_VERSIONS.contains(&contract_version) {
        return Err(format!(
            "Unsupported dvd_remote contract {contract_version}; supported revisions are {:?}",
            crate::dvd_remote::SUPPORTED_CONTRACT_VERSIONS
        ));
    }
    match mode {
        "open" => {
            let source_raw = input
                .get("source")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("Provide a source disc path")?;
            let hidden = input
                .get("hidden")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let source_path = PathBuf::from(source_raw);
            let canon = std::fs::canonicalize(&source_path).unwrap_or_else(|_| source_path.clone());
            // Validate disc structure before spawning window thread.
            let (initial_report, initial_frame) = crate::dvd_remote::operation_with_frame(
                &json!({"source": &source_path, "action": "status"}),
                dir,
            )?;

            close_active_window();

            let (cmd_tx, cmd_rx) = mpsc::channel::<WindowCommand>();
            let (ready_tx, ready_rx) = mpsc::channel::<R<Value>>();
            let thread_source = source_path.clone();
            let thread_dir = dir.to_path_buf();
            let window_title = initial_report["playback"]["volume_label"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("Disc Remote")
                .to_owned();
            let init_report_clone = initial_report.clone();
            let init_frame_clone = initial_frame.clone();

            let handle = thread::spawn(move || {
                let mut session = match RemoteSession::open(
                    &thread_source,
                    &thread_dir,
                    &window_title,
                    hidden,
                ) {
                    Ok(mut s) => {
                        s.sync_external(&init_report_clone, init_frame_clone.as_ref());
                        let _ = ready_tx.send(Ok(window_status_json(&s, contract_version)));
                        s
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                loop {
                    match session.step() {
                        Ok(None) => break,
                        Ok(Some(_)) => {}
                        Err(_) => {}
                    }
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        match cmd {
                            WindowCommand::Status(reply) => {
                                let _ = reply.send(window_status_json(&session, contract_version));
                            }
                            WindowCommand::Sync { report, frame } => {
                                session.sync_external(&report, frame.as_ref());
                            }
                            WindowCommand::Close(reply) => {
                                let mut closed = window_status_json(&session, contract_version);
                                closed["window_open"] = json!(false);
                                closed["window"] = json!("close");
                                let _ = reply.send(closed);
                                return;
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(16));
                }
            });

            let status = ready_rx
                .recv_timeout(Duration::from_secs(10))
                .map_err(|_| "Timed out waiting for native remote window".to_owned())??;
            let mut guard = active_window_slot().lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(ActiveRemoteWindow {
                source: canon,
                tx: cmd_tx,
                handle: Some(handle),
            });
            Ok(status)
        }
        "status" => {
            let mut guard = active_window_slot().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = guard.as_ref() {
                let (tx, rx) = mpsc::channel();
                if active.tx.send(WindowCommand::Status(tx)).is_ok() {
                    if let Ok(status) = rx.recv_timeout(Duration::from_secs(2)) {
                        return Ok(status);
                    }
                }
                // Thread exited (e.g., user pressed Cancel/closed window).
                *guard = None;
            }
            Ok(json!({
                "operation": "dvd_remote",
                "contract": crate::dvd_remote::CONTRACT_NAME,
                "contract_version": contract_version,
                "supported_contract_versions": crate::dvd_remote::SUPPORTED_CONTRACT_VERSIONS,
                "action": "window",
                "window": "status",
                "window_open": false,
                "actions_dispatched": 0,
            }))
        }
        "close" => {
            let taken = {
                let mut guard = active_window_slot().lock().unwrap_or_else(|e| e.into_inner());
                guard.take()
            };
            if let Some(mut active) = taken {
                let (tx, rx) = mpsc::channel();
                let _ = active.tx.send(WindowCommand::Close(tx));
                let reply = rx.recv_timeout(Duration::from_secs(2)).ok();
                if let Some(handle) = active.handle.take() {
                    let _ = handle.join();
                }
                let _ = crate::dvd_remote::unload_player(dir, &active.source);
                if let Some(r) = reply {
                    return Ok(r);
                }
            }
            Ok(json!({
                "operation": "dvd_remote",
                "contract": crate::dvd_remote::CONTRACT_NAME,
                "contract_version": contract_version,
                "supported_contract_versions": crate::dvd_remote::SUPPORTED_CONTRACT_VERSIONS,
                "action": "window",
                "window": "close",
                "window_open": false,
                "actions_dispatched": 0,
            }))
        }
        other => Err(format!("Unknown window mode \"{other}\"")),
    }
}

fn window_status_json(session: &RemoteSession, contract_version: u64) -> Value {
    let audio = session.audio_sink.stats();
    json!({
        "operation": "dvd_remote",
        "contract": crate::dvd_remote::CONTRACT_NAME,
        "contract_version": contract_version,
        "supported_contract_versions": crate::dvd_remote::SUPPORTED_CONTRACT_VERSIONS,
        "action": "window",
        "window": "open",
        "window_open": true,
        "hidden": session.hidden,
        "source": session.source.to_string_lossy(),
        "actions_dispatched": session.actions_dispatched,
        "frame_digest": session.last_frame.as_ref().map(|f| f.digest.as_str()),
        "frame_width": session.last_frame.as_ref().map_or(0, |f| f.width),
        "frame_height": session.last_frame.as_ref().map_or(0, |f| f.height),
        "current_title": session.last_report["current_title"],
        "current_chapter": session.last_report["current_chapter"],
        "in_title": session.last_report["in_title"],
        "paused": session.last_report["paused"],
        "position_ms": session.last_report["position_ms"],
        "playback": session.last_report["playback"],
        "audio_output": {
            "backend": audio.backend,
            "hardware_active": audio.hardware_active,
            "sample_rate": audio.sample_rate,
            "channels": audio.channels,
            "chunks_written": audio.chunks_written,
            "samples_written": audio.samples_written,
            "last_peak_dbfs": audio.last_peak_dbfs,
            "paused": audio.paused,
            "muted": audio.muted,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hidden_remote_events() {
        let mut remote = Remote::open("DVD control test", true).unwrap();
        for (k, a) in [
            (38, Navigate(1)),
            (40, Navigate(2)),
            (37, Navigate(3)),
            (39, Navigate(4)),
            (13, Navigate(0)),
            (77, Menu),
            (78, Next),
            (83, StopPreview),
            (85, Use),
            (27, Cancel),
        ] {
            remote.test_key(k);
            assert_eq!(remote.poll(), Some(a));
        }
        if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
            let mut c = Canvas::new(760, 612);
            c.scale = 1.;
            let mut demo = Vec::with_capacity(64 * 36 * 4);
            for y in 0..36 {
                for x in 0..64 {
                    demo.extend_from_slice(&[
                        (30 + x * 3) as u8,
                        (50 + y * 4) as u8,
                        120,
                        255,
                    ]);
                }
            }
            let frame = crate::dvd_remote::DecodedFrame {
                width: 64,
                height: 36,
                rgba: demo,
                frame_index: 0,
                pts_ms: 0,
                digest: "demo".into(),
                mean_luma: 90,
            };
            draw(
                &mut c,
                "DVD control test",
                "Title 1/2  ·  Ch 1  ·  00:00:00.000  ·  Playing",
                "S pauses/resumes · M menu · N next title · U plays · Esc closes",
                true,
                None,
                Some(&frame),
            );
            c.save(
                std::path::Path::new(&dir)
                    .join("remote.bmp")
                    .to_str()
                    .unwrap(),
            );
        }
    }

    #[test]
    fn dvd_remote_navigation_and_layout() {
        for Button(l, t, w, h, _, action) in BUTTONS {
            assert_eq!(hit(l + w / 2, t + h / 2), Some(action));
            assert!(l >= 0 && t >= 463 && l + w <= 760 && t + h <= 612);
            for Button(x, y, a, b, _, other) in BUTTONS {
                assert!(action == other || l + w <= x || x + a <= l || t + h <= y || y + b <= t);
            }
        }
        assert_eq!(hit(325, 211), None);
        assert_eq!(key(13), Some(Navigate(0)));
        assert_eq!(key(85), Some(Use));
        assert_eq!(key(27), Some(Cancel));
        assert_eq!(key(39), Some(Navigate(4)));
        assert_eq!(key(37), Some(Navigate(3)));
    }

    #[test]
    fn remote_session_drives_live_disc_playback_through_poll() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("remote-window-session");
        let disc = crate::remote_disc::disc_fixture(&data.path);
        let mut session =
            RemoteSession::open(&disc, &data.path, "Live Remote Test", true).unwrap();
        assert_eq!(session.last_report["in_title"], false);
        assert_eq!(session.last_report["menu_open"], true);
        // Send Enter key through the real native window message queue and poll it.
        session.remote.test_key(13);
        let stepped = session.step().unwrap();
        assert_eq!(stepped, Some(true));
        assert_eq!(session.actions_dispatched, 1);
        assert_eq!(session.last_report["in_title"], true);
        assert_eq!(session.last_report["paused"], false);
        // Send StopPreview (S = 83) to pause live playback through poll().
        session.remote.test_key(83);
        let stepped = session.step().unwrap();
        assert_eq!(stepped, Some(true));
        assert_eq!(session.last_report["paused"], true);
        // Send Cancel (Esc = 27) to close the session cleanly.
        session.remote.test_key(27);
        assert_eq!(session.step().unwrap(), None);
    }
}
