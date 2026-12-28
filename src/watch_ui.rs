// Playback is checkpointed only as pictures reach the surface. A failed
// decode or an abandoned preview must not advance the playhead.
struct Viewing {
    playback: crate::watch_state::Playback,
    preferences: crate::watch_state::Preferences,
    last_save: Instant,
    pending: Option<u64>,
    presented: bool,
}

impl Viewing {
    fn open(
        dir: &std::path::Path,
        profile: Option<&str>,
        path: &std::path::Path,
        duration: u64,
    ) -> R<Self> {
        let preferences = crate::watch_state::preferences(dir)?;
        let playback = crate::watch_state::Playback::open(
            dir,
            profile,
            path,
            0,
            duration,
            preferences.threshold_percent,
        )?;
        Ok(Self {
            playback,
            preferences,
            last_save: Instant::now(),
            pending: None,
            presented: false,
        })
    }
}

impl App {
    fn toggle_preview_watched(&mut self) -> R<()> {
        let viewing = self.viewing.as_ref().ok_or("Open a timed video first")?;
        let action = if viewing.playback.item.watched {
            "unwatched"
        } else {
            "watched"
        };
        self.paused = true;
        self.preview_view.transport.pause();
        self.flush_watch();
        let viewing = self.viewing.as_mut().ok_or("Open a timed video first")?;
        let request = serde_json::json!({
            "action":action, "profile":viewing.playback.profile, "source":viewing.playback.item.source,
        });
        let result = crate::watch_state::operation_in(&request, &crate::queue::home())?;
        viewing.playback.item =
            serde_json::from_value(result["item"].clone()).map_err(|e| e.to_string())?;
        viewing.pending = None;
        Ok(())
    }

    fn watch_frame(&mut self, seek: bool) {
        if let Some(v) = self.viewing.as_mut() {
            v.presented = true;
            v.pending = Some((self.ms.max(0) as u64).min(v.playback.item.duration_ms));
            if seek || v.last_save.elapsed() >= Duration::from_millis(v.preferences.checkpoint_ms) {
                self.flush_watch();
            }
        }
    }

    fn flush_watch(&mut self) {
        if let Some(v) = self.viewing.as_mut() {
            if let Some(ms) = v.pending {
                match v.playback.record(ms) {
                    Ok(()) => v.pending = None,
                    Err(e) => self.status = format!("Could not save viewing history · {e}"),
                }
                v.last_save = Instant::now();
            }
        }
    }
}

fn playback_frames(
    path: &std::path::Path,
    start: u64,
    mut emit: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    let mut presented = false;
    let result = media::preview(path, start, |pixels, size, ms| {
        presented = true;
        emit(pixels, size, ms)
    });
    if presented {
        return result;
    }
    // The indexed reader also handles video codecs outside the streaming
    // decoder. Keep just the current picture and use its own presentation time.
    use disc_library::preview_media_io::{read_source_frame, FrameSelector};
    let mut selector = FrameSelector {
        time_ms: Some(start),
        ..Default::default()
    };
    loop {
        let frame = read_source_frame(path, &selector, 0)?;
        let mut pixels = frame.to_xrgb_with_checkerboard_leased(false, 0)?;
        for p in &mut pixels.data {
            *p = (*p >> 16) | (*p & 0xff00) | ((*p & 0xff) << 16);
        }
        let next = frame.media.frame_index + 1;
        if !emit(
            std::mem::take(&mut pixels.data),
            (frame.width, frame.height),
            frame.media.time_ms as i64,
        ) || next >= frame.media.frame_count
        {
            return Ok(());
        }
        selector = FrameSelector {
            frame: Some(next),
            ..Default::default()
        };
    }
}

fn watch_time(ms: u64) -> String {
    let sec = ms / 1000;
    format!(
        "{}:{:02}:{:02}.{:03}",
        sec / 3600,
        sec / 60 % 60,
        sec % 60,
        ms % 1000
    )
}

fn watch_detail(item: &OperationValue) -> String {
    let pos = item["position_ms"].as_u64().unwrap_or_default();
    let dur = item["duration_ms"].as_u64().unwrap_or_default();
    let state = if item["watched"] == true {
        "Watched"
    } else if pos > 0 {
        "In progress"
    } else {
        "Unwatched"
    };
    let mut text = state.to_owned();
    if dur > 0 {
        text.push_str(&format!(
            "   ·   {} / {}   ·   {:.1}%",
            watch_time(pos),
            watch_time(dur),
            pos as f64 * 100.0 / dur as f64
        ));
    }
    if let Some(when) = item["last_watched_ms"].as_u64() {
        let ago = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            .saturating_sub(when / 1000);
        let label = match ago {
            0..60 => "just now".to_string(),
            60..3600 => format!("{} min ago", ago / 60),
            3600..86400 => format!("{} h ago", ago / 3600),
            _ => format!("{} d ago", ago / 86400),
        };
        text.push_str(&format!("   ·   {label}"));
    }
    text
}

fn watch_summary(response: &OperationValue) -> String {
    let name = response["profile"].as_str().unwrap_or_default();
    if response["item"].is_object() {
        format!("{name}   ·   {}", watch_detail(&response["item"]))
    } else {
        format!(
            "Viewer   {name}     ·     Watched at {}%",
            response["threshold_percent"]
        )
    }
}

impl App {
    fn refresh_watch_list(&mut self) -> R<()> {
        let action = match self.operation.action {
            "profiles" | "select" => "profiles",
            "continue" | "history" | "library" => self.operation.action,
            _ => return Ok(()),
        };
        let response = crate::engine_cli::gui_operation(
            "watch_state",
            &serde_json::json!({"action":action}).to_string(),
        )?;
        self.operation.result = watch_summary(&response);
        self.operation.last_response = Some(response);
        Ok(())
    }

    fn watch_row(&mut self, command: &str) -> R<()> {
        if self.operation.kind != "watch_state" || self.operation.running {
            return Err("Choose a current viewing history row".into());
        }
        let (action, index) = command
            .split_once(':')
            .ok_or("Choose a viewing history row")?;
        let index = index.parse::<usize>().map_err(|_| "Invalid row")?;
        let response = self
            .operation
            .last_response
            .as_ref()
            .ok_or("Refresh viewing history")?;
        if action == "select" {
            let name = response["profiles"][index]
                .as_str()
                .ok_or("Choose a viewer")?
                .to_string();
            self.operation.fields.insert("profile".into(), name);
        } else {
            if !matches!(action, "resume" | "watched" | "unwatched") {
                return Err("Unknown viewing history action".into());
            }
            if crate::watch_state::active_profile(&crate::queue::home())? != response["profile"] {
                self.refresh_watch_list()?;
                return Ok(());
            }
            let row = &response["items"][index];
            self.operation.source = row["source"].as_str().ok_or("Choose an item")?.to_owned();
            self.operation.fields.remove("title");
            if let Some(number) = row["title"].as_u64().filter(|n| *n > 0) {
                self.operation
                    .fields
                    .insert("title".into(), number.to_string());
            }
        }
        self.operation_action_inner(&format!("op:action:{action}"))?;
        self.operation_action_inner("op:execute")
    }

    fn watch_completed(&mut self) -> R<()> {
        let Some(response) = self.operation.last_response.as_ref() else {
            return Ok(());
        };
        if response["action"] == "select" {
            self.operation.fields.remove("profile");
            self.operation.editing = "";
            self.operation.dynamic_editing.clear();
        }
        if response["action"] == "resume" {
            let source = PathBuf::from(
                response["item"]["source"]
                    .as_str()
                    .ok_or("Missing playback source")?,
            );
            let viewer = response["profile"]
                .as_str()
                .ok_or("Missing viewer")?
                .to_owned();
            let start = response["start_ms"].as_u64().ok_or("Missing resume time")?;
            if response["item"]["title"] == 0 {
                self.operation.preview = Some(source);
                self.operation.previewing = true;
                self.preview_for(Some(&viewer), Some(start));
            } else {
                if viewer != crate::watch_state::active_profile(&crate::queue::home())? {
                    return Err("Viewer changed. Select the disc again.".into());
                }
                self.remote_window = Some(crate::dvd_remote_window::RemoteSession::open(
                    &source,
                    &crate::queue::home(),
                    "Disc Remote",
                    self.win == 0,
                )?);
            }
        }
        Ok(())
    }

    fn draw_watch(&mut self, c: &mut Canvas, x: i32, width: i32, bottom: i32) {
        let actions = widget_list("watch_state", "actions");
        let col = (width + 8) / 5;
        for (i, action) in actions.iter().enumerate() {
            let label = match *action {
                "continue" => "Continue Watching",
                "library" => "Library",
                "history" => "History",
                "profiles" => "Viewers",
                "select" => "New / switch viewer",
                "resume" => "Play / resume",
                "status" => "Item details",
                "update" => "Set position",
                "watched" => "Mark watched",
                "unwatched" => "Mark unwatched",
                _ => action,
            };
            let key = format!("op:action:{action}");
            self.btn(
                c,
                x + (i as i32 % 5) * col,
                220 + (i as i32 / 5) * 40,
                col - 8,
                34,
                if self.operation.running { "" } else { &key },
                label,
                if *action == self.operation.action {
                    2
                } else {
                    0
                },
            );
        }
        let action = self.operation.action;
        let list = matches!(
            action,
            "continue" | "library" | "history" | "profiles" | "select"
        );
        let mut y = 310;
        let button = match action {
            "select" => "Use viewer",
            "status" => "Read state",
            "resume" => "Play",
            "update" => "Save position",
            "watched" => "Mark watched",
            "unwatched" => "Mark unwatched",
            _ => "Refresh",
        };
        if !list {
            self.operation_field(c, x, y, width - 205, "source", "Media file or disc path");
            self.operation_field(
                c,
                x + width - 190,
                y,
                190,
                "title",
                "Disc title (blank for file)",
            );
            y += 70;
            if action == "update" {
                self.operation_field(
                    c,
                    x,
                    y,
                    width / 2 - 8,
                    "position_ms",
                    "Playback position (ms)",
                );
                self.operation_field(
                    c,
                    x + width / 2 + 8,
                    y,
                    width / 2 - 8,
                    "threshold_percent",
                    "Watched threshold (%)",
                );
                y += 70;
            }
        } else if action == "select" {
            self.operation_field(c, x, y, width - 188, "profile", "Viewer name");
            y += 68;
        }
        let by = if action == "select" { y - 46 } else { y };
        self.btn(
            c,
            x + width - 172,
            by,
            172,
            35,
            if self.operation.running {
                ""
            } else {
                "op:execute"
            },
            button,
            1,
        );
        let summary = self.operation.result.clone();
        c.txt(
            x,
            y + 7,
            width - 285,
            &summary,
            15,
            true,
            if summary.starts_with("Error") {
                AMBER
            } else {
                CYAN
            },
        );
        if !list {
            return;
        }
        let profiles = matches!(action, "profiles" | "select");
        let Some(response) = self.operation.last_response.as_ref() else {
            return;
        };
        let Some(rows) = response[if profiles { "profiles" } else { "items" }].as_array() else {
            return;
        };
        let height = if profiles { 48 } else { 66 };
        let count = ((bottom - y - 46) / height).max(1) as usize;
        let page = self
            .operation
            .job_page
            .min(rows.len().saturating_sub(1) / count);
        let pages = rows.len().div_ceil(count);
        let active = response["active_profile"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        if rows.is_empty() {
            let hint = match action {
                "library" => "Refresh the library catalog to see your files here.",
                "history" => "Play a video or a disc title to start your viewing history.",
                _ => "No unfinished items. Choose Library or Play / resume to start watching.",
            };
            c.txt(x, y + 58, width, hint, 16, false, SOFT);
            return;
        }
        let visible = rows
            .iter()
            .enumerate()
            .skip(page * count)
            .take(count)
            .map(|(i, row)| (i, row.clone()))
            .collect::<Vec<_>>();
        if pages > 1 {
            for (step, available, next, label) in [
                (0, page > 0, page.saturating_sub(1), "‹"),
                (50, page + 1 < pages, page + 1, "›"),
            ] {
                let key = format!("op:jobs:{next}");
                self.btn(
                    c,
                    x + width - 274 + step,
                    y,
                    42,
                    35,
                    if available { &key } else { "" },
                    label,
                    0,
                );
            }
        }
        y += 45;
        for (i, row) in visible {
            c.panel(x, y, width, height - 6, 6, FIELD, LINE);
            if profiles {
                let viewer = row.as_str().unwrap_or_default();
                c.txt(x + 15, y + 11, width - 170, viewer, 16, true, WHITE);
                let selected = viewer == active;
                self.btn(
                    c,
                    x + width - 146,
                    y + 4,
                    136,
                    34,
                    &format!("op:watch:select:{i}"),
                    if selected {
                        "Active viewer"
                    } else {
                        "Use viewer"
                    },
                    if selected { 2 } else { 0 },
                );
            } else {
                let source = row["source"].as_str().unwrap_or_default();
                let path = std::path::Path::new(source);
                let mut title = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(source)
                    .to_owned();
                if let Some(n) = row["title"].as_u64().filter(|n| *n > 0) {
                    title.push_str(&format!("   ·   Title {n}"));
                }
                if let Some(parent) = path.parent() {
                    title.push_str(&format!("     {}", parent.display()));
                }
                c.txt(x + 15, y + 7, width - 295, &title, 16, true, WHITE);
                c.txt(
                    x + 15,
                    y + 32,
                    width - 295,
                    &watch_detail(&row),
                    13,
                    false,
                    SOFT,
                );
                let watched = row["watched"] == true;
                let (toggle, label) = if watched {
                    ("unwatched", "Mark unwatched")
                } else {
                    ("watched", "Mark watched")
                };
                self.btn(
                    c,
                    x + width - 270,
                    y + 11,
                    143,
                    38,
                    &format!("op:watch:{toggle}:{i}"),
                    label,
                    0,
                );
                self.btn(
                    c,
                    x + width - 117,
                    y + 11,
                    106,
                    38,
                    &format!("op:watch:resume:{i}"),
                    if watched || row["position_ms"] == 0 {
                        "Play"
                    } else {
                        "Resume"
                    },
                    1,
                );
            }
            y += height;
        }
    }
}

#[cfg(test)]
mod watch_state_gui {
    use super::*;
    use serde_json::{json, Value};

    fn wait(app: &mut App, canvas: &mut Canvas) {
        let end = Instant::now() + Duration::from_secs(60);
        while app.operation.running {
            assert!(Instant::now() < end, "{}", app.operation.result);
            thread::sleep(Duration::from_millis(5));
            app.draw(canvas);
        }
        app.draw(canvas);
    }

    fn evidence(c: &mut Canvas, name: &str) {
        if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
            let png = crate::snapshot_png::encode(1200, 750, c.data(), &[]);
            fs::write(PathBuf::from(dir).join(name), png).unwrap();
        }
    }

    #[test]
    fn preview_honours_saved_settings_explicit_replay_and_completion() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("watch-transport");
        let path = std::env::var_os("DISC_TEST_WATCH_MEDIA")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::guided::tests::playback(&data.path, true));
        let duration = crate::watch_state::file_duration(&path).unwrap();
        let saved = duration / 2;
        crate::engine_cli::settings_command(&[
            "--settings-set".into(),
            "watch_state.threshold_percent=100".into(),
        ])
        .unwrap();
        crate::engine_cli::settings_command(&[
            "--settings-set".into(),
            "watch_state.checkpoint_ms=0".into(),
        ])
        .unwrap();
        let inspect = || {
            crate::watch_state::operation_in(&json!({"action":"status","source":path}), &data.path)
                .unwrap()
        };
        crate::watch_state::operation_in(
            &json!({"action":"update","source":path,"position_ms":saved}),
            &data.path,
        )
        .unwrap();
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.operation.preview = Some(path.clone());
        app.action("op:preview").unwrap();
        assert_eq!(
            app.viewing.as_ref().unwrap().preferences.threshold_percent,
            100.0
        );
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.ms == 0 {
            assert!(
                Instant::now() < deadline && app.stream.is_some(),
                "{}",
                app.prev_error
            );
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(app.ms as u64, saved);
        assert_eq!(inspect()["item"]["position_ms"], saved);
        app.action("pv:watched").unwrap();
        assert_eq!(inspect()["item"]["watched"], true);
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        evidence(&mut canvas, "playback.png");
        let header = app.hits.iter().find(|h| h.action == "pv:watched").unwrap();
        let replay = app.hits.iter().find(|h| h.action == "preview").unwrap();
        // The profile has a clear gutter after the title. The transport and
        // its display information must remain inside the preview surface.
        let pixels = canvas.data();
        for y in header.y..header.y + header.h {
            assert_eq!(pixels[(y * 1200 + header.x - 190) as usize], PANEL);
        }
        assert_eq!(
            pixels[((replay.y + replay.h + 30) * 1200 + replay.x) as usize],
            PANEL
        );
        app.action("pv:watched").unwrap();
        assert_eq!(inspect()["item"]["watched"], false);
        app.action("preview").unwrap();
        assert_eq!(app.preview_view.transport.position.ms, 0);
        while app.stream.is_some() {
            assert!(Instant::now() < deadline);
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert!(app.prev_error.is_empty(), "{}", app.prev_error);
        assert_eq!(inspect()["item"]["position_ms"], duration);
        assert_eq!(inspect()["item"]["watched"], true);
        app.action("close").unwrap();
        crate::engine_cli::settings_command(&[
            "--settings-set".into(),
            "watch_state.auto_resume=false".into(),
        ])
        .unwrap();
        crate::watch_state::operation_in(
            &json!({"action":"update","source":path,"position_ms":saved}),
            &data.path,
        )
        .unwrap();
        app.action("op:preview").unwrap();
        assert_eq!(app.preview_view.transport.position.ms, 0);
        app.action("close").unwrap();
        assert_eq!(inspect()["resume_ms"], saved);
    }

    #[test]
    fn watch_state_file_playback_seek_pause_profiles_and_reopen() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("watch-ui");
        let path = crate::guided::tests::playback(&data.path, true);
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        for key in [
            "watch_state",
            "watch_state.threshold_percent",
            "watch_state.auto_resume",
            "watch_state.checkpoint_ms",
        ] {
            assert!(
                app.settings_category_keys(4).iter().any(|v| v.key == key),
                "{key}"
            );
        }
        app.action("lib:watch").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.action, "continue");
        for action in widget_list("watch_state", "actions") {
            assert!(app
                .hits
                .iter()
                .any(|h| h.action == format!("op:action:{action}")));
        }
        app.action("op:action:update").unwrap();
        app.operation.source = path.display().to_string();
        app.operation
            .fields
            .insert("position_ms".into(), "12000".into());
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert!(
            app.operation.result.starts_with("Error"),
            "{}",
            app.operation.result
        );
        app.operation
            .fields
            .insert("position_ms".into(), "250".into());
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(
            app.operation.last_response.as_ref().unwrap()["resume_ms"],
            250
        );
        app.action("op:action:continue").unwrap();
        app.draw(&mut canvas);
        evidence(&mut canvas, "continue.png");
        assert!(app.hits.iter().any(|h| h.action == "op:watch:resume:0"));
        app.action("op:watch:resume:0").unwrap();
        wait(&mut app, &mut canvas);
        assert!(app.page == Page::Preview, "{}", app.operation.result);
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.ms < 330 {
            assert!(
                app.stream.is_some() && Instant::now() < deadline,
                "{} {}",
                app.ms,
                app.prev_error
            );
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        app.action("pause").unwrap();
        let state = || {
            crate::watch_state::operation_in(&json!({"action":"status","source":path}), &data.path)
                .unwrap()
        };
        assert_eq!(state()["item"]["position_ms"], app.ms);
        app.preview_view.transport.seek_frame(7);
        app.sync_preview_frame_to_transport();
        assert!(app.ms >= 580, "{} {}", app.ms, app.prev_error);
        let target = app.ms;
        app.action("pause").unwrap();
        while app.ms <= target {
            assert!(
                app.stream.is_some() && Instant::now() < deadline,
                "{}",
                app.prev_error
            );
            app.poll();
            assert!(app.ms >= target, "stale stream after scrub");
            thread::sleep(Duration::from_millis(5));
        }
        let saved = app.ms;
        app.action("close").unwrap();
        assert_eq!(state()["resume_ms"], saved);
        drop(app);
        let mut app = App::new(start(true));
        app.action("lib:watch").unwrap();
        app.action("op:watch:resume:0").unwrap();
        wait(&mut app, &mut canvas);
        while app.ms == 0 {
            assert!(
                app.stream.is_some() && Instant::now() < deadline,
                "{}",
                app.prev_error
            );
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(app.ms, saved);
        app.draw(&mut canvas);
        evidence(&mut canvas, "resume.png");
        app.action("close").unwrap();
        app.action("op:action:continue").unwrap();
        app.action("op:watch:watched:0").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(state()["item"]["watched"], true);
        app.action("op:action:history").unwrap();
        app.action("op:watch:unwatched:0").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(state()["resume_ms"], 0);
        app.action("op:action:select").unwrap();
        app.action("op:field:profile").unwrap();
        app.operation.input("Shared room");
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        evidence(&mut canvas, "viewers.png");
        assert_eq!(state()["profile"], "Shared room");
        assert_eq!(state()["item"]["last_watched_ms"], Value::Null);
        app.action("op:watch:select:0").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(state()["profile"], "Default");
    }
}
