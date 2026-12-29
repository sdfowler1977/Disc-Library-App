#[derive(Default)]
struct RadioPanel {
    visible: bool,
    source: String,
    query: String,
    kind: String,
    folder: String,
    delay: String,
    duration: String,
    repeat: String,
    timeout_ms: String,
    timeout_edited: bool,
    page: DiscPlan,
    offset: usize,
    selected: Option<usize>,
    feed: Option<u64>,
    pending: Option<Receiver<R<(DiscPlan, String)>>>,
    updated: Option<Instant>,
}

const RADIO_ROWS: usize = 5;

#[test]
fn radio_catalog_ui_import_favorite_and_scheduled_output() {
    let _guard = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("radio-panel");
    let source = data.path.join("news.rss");
    fs::write(&source, r#"<rss><channel><title>Reports</title><item><guid>update</guid><title>Morning report</title><enclosure url="report.wav" type="audio/wav"/></item></channel></rss>"#).unwrap();
    let bytes = b"RIFF&\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x02\0\0\0\0\0";
    fs::write(data.path.join("report.wav"), bytes).unwrap();
    let mut app = App::new(0);
    let mut canvas = Canvas::new(1200, 750);
    let mut click = |app: &mut App, key: &str| {
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == key),
            "Missing {key} {}",
            app.lib.note
        );
        for (i, a) in app.hits.iter().enumerate() {
            for b in &app.hits[..i] {
                assert!(
                    a.x >= b.x + b.w || b.x >= a.x + a.w || a.y >= b.y + b.h || b.y >= a.y + a.h,
                    "{} overlaps {}",
                    a.action,
                    b.action
                );
            }
        }
        app.action(key).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.lib.radio.pending.is_some() {
            assert!(Instant::now() < deadline);
            app.poll_radio();
            thread::sleep(Duration::from_millis(10));
        }
    };
    click(&mut app, "open_stream_capture");
    click(&mut app, "lib:radio-open");
    click(&mut app, "lib:edit:radio-source");
    app.input(source.to_str().unwrap());
    click(&mut app, "lib:radio-import");
    click(&mut app, "lib:radio-kind:episode");
    click(&mut app, "lib:radio-row:0");
    click(&mut app, "lib:radio-favorite");
    assert_eq!(app.lib.radio.row()["favorite"], true);
    click(&mut app, "lib:radio-schedule");
    assert_eq!(app.lib.radio.page["jobs"][0]["state"], "scheduled");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        app.poll_radio();
        let job = &app.lib.radio.page["jobs"][0];
        if job["state"] == "completed" {
            let saved_path = job["output"]["path"].as_str().unwrap();
            let file_name = std::path::Path::new(saved_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap();
            assert!(
                !file_name.contains(&format!(" - {}", job["id"])),
                "recording filename must not contain a job sequence number: {file_name}"
            );
            assert_eq!(fs::read(saved_path).unwrap(), bytes);
            break;
        }
        assert!(Instant::now() < deadline, "{job} {}", app.lib.note);
        thread::sleep(Duration::from_millis(20));
    }
    click(&mut app, "lib:radio-back");
    assert!(app.lib.stream_view && !app.lib.radio.visible);
}

#[test]
fn radio_catalog_ui_honors_configured_transport_timeout_and_itunes_rss() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let _guard = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("radio-panel-timeout");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/ui-slow.rss", listener.local_addr().unwrap());
    let feed_body = concat!(
        r#"<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">"#,
        r#"<channel><title>UI Podcast</title>"#,
        r#"<item><guid>ui-it-1</guid><title>Morning Brief</title>"#,
        r#"<itunes:duration>04:20</itunes:duration>"#,
        r#"<enclosure url="http://127.0.0.1:18142/brief.mp3" type="audio/mpeg"/></item>"#,
        r#"</channel></rss>"#
    );
    let server = thread::spawn(move || {
        let mut workers = Vec::new();
        for _ in 0..2 {
            let Ok((mut socket, _)) = listener.accept() else {
                break;
            };
            workers.push(thread::spawn(move || {
                let _ = socket.set_read_timeout(Some(Duration::from_secs(2)));
                let mut req = [0u8; 1024];
                let _ = socket.read(&mut req);
                thread::sleep(Duration::from_millis(1500));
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

    let mut app = App::new(0);
    let mut canvas = Canvas::new(1200, 750);
    let click = |app: &mut App, canvas: &mut Canvas, key: &str| {
        app.draw(canvas);
        assert!(
            app.hits.iter().any(|h| h.action == key),
            "Missing {key} {}",
            app.lib.note
        );
        for (i, a) in app.hits.iter().enumerate() {
            for b in &app.hits[..i] {
                assert!(
                    a.x >= b.x + b.w || b.x >= a.x + a.w || a.y >= b.y + b.h || b.y >= a.y + a.h,
                    "{} overlaps {}",
                    a.action,
                    b.action
                );
            }
        }
        app.action(key).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.lib.radio.pending.is_some() {
            assert!(Instant::now() < deadline);
            app.poll_radio();
            thread::sleep(Duration::from_millis(10));
        }
    };

    click(&mut app, &mut canvas, "open_stream_capture");
    click(&mut app, &mut canvas, "lib:radio-open");
    assert_eq!(app.lib.radio.timeout_ms, "15000");

    // Configure a short 200 ms transport timeout in the GUI and confirm prompt timeout failure.
    click(&mut app, &mut canvas, "lib:edit:radio-source");
    app.input(&url);
    click(&mut app, &mut canvas, "lib:edit:radio-timeout");
    app.input("200");
    assert_eq!(app.lib.radio.timeout_ms, "200");

    let start = Instant::now();
    click(&mut app, &mut canvas, "lib:radio-import");
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "expected GUI 200 ms timeout to fail promptly, took {:?}",
        start.elapsed()
    );
    assert!(
        !app.lib.note.is_empty() && !app.lib.note.contains("entries loaded"),
        "expected timeout error note, got: {}",
        app.lib.note
    );
    assert_eq!(app.lib.radio.page["total"], 0);

    // Raise transport timeout in the GUI to 5000 ms and confirm feed + itunes:duration parse cleanly.
    click(&mut app, &mut canvas, "lib:edit:radio-timeout");
    app.input("5000");
    click(&mut app, &mut canvas, "lib:radio-import");
    assert!(
        app.lib.note.contains("2 directory entries loaded"),
        "expected successful import note, got: {}",
        app.lib.note
    );
    click(&mut app, &mut canvas, "lib:radio-kind:episode");
    assert_eq!(app.lib.radio.page["entries"][0]["title"], "Morning Brief");
    assert_eq!(app.lib.radio.page["entries"][0]["duration"], "04:20");

    // Verify a custom radio.transport_timeout_ms setting populates the GUI field on open.
    let mut app_from_settings = App::new(0);
    app_from_settings
        .studio_settings
        .set_user(
            "radio.transport_timeout_ms",
            crate::settings_registry::SettingValue::Int(750),
        )
        .unwrap();
    click(&mut app_from_settings, &mut canvas, "open_stream_capture");
    click(&mut app_from_settings, &mut canvas, "lib:radio-open");
    assert_eq!(app_from_settings.lib.radio.timeout_ms, "750");

    server.join().unwrap();
}

impl RadioPanel {
    fn row(&self) -> &DiscPlan {
        let key = if self.kind == "jobs" {
            "jobs"
        } else {
            "entries"
        };
        &self.page[key][self.selected.unwrap_or(usize::MAX)]
    }
    fn request(&mut self, change: Option<DiscPlan>) {
        use serde_json::json;
        let page = if self.kind == "jobs" {
            json!({"action":"jobs","offset":self.offset,"limit":RADIO_ROWS})
        } else {
            json!({"action":"list","query":self.query,"kind":self.kind,"offset":self.offset,"limit":RADIO_ROWS,"id":self.feed})
        };
        let (tx, rx) = mpsc::channel();
        self.pending = Some(rx);
        thread::spawn(move || {
            let op = disc_library::stream_ingest::radio_catalog_operation;
            let result = (|| {
                let mut note = String::new();
                if let Some(input) = change {
                    let report = match op(&input) {
                        Ok(report) => report,
                        Err(error) => return Ok((op(&page)?, error)),
                    };
                    note = match input["action"].as_str().unwrap_or("") {
                        "resolve" => format!(
                            "{}  ·  {}",
                            report["format"].as_str().unwrap_or(""),
                            report["entry"]["url"].as_str().unwrap_or("")
                        ),
                        "discover" | "import" => {
                            format!("{} directory entries loaded", report["imported"])
                        }
                        "refresh" => {
                            let failed = report["feeds"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter(|f| !f["error"].is_null())
                                .count();
                            format!("Feed refresh finished with {failed} errors")
                        }
                        "schedule" => format!(
                            "Recording {} scheduled. Keep the app or server open.",
                            report["job"]["id"]
                        ),
                        "cancel" => "Recording cancelled".into(),
                        "retry" => "Recording queued again".into(),
                        _ => "Catalog updated".into(),
                    };
                }
                Ok((op(&page)?, note))
            })();
            let _ = tx.send(result);
        });
    }
}

impl App {
    fn poll_radio(&mut self) -> bool {
        let radio = &mut self.lib.radio;
        if let Some(rx) = &radio.pending {
            let result = match rx.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(_) => Err("Directory worker stopped".into()),
            };
            radio.pending = None;
            radio.updated = Some(Instant::now());
            match result {
                Ok((page, note)) => {
                    let id = radio.row()["id"].as_u64();
                    radio.page = page;
                    let rows = if radio.kind == "jobs" {
                        "jobs"
                    } else {
                        "entries"
                    };
                    radio.selected = id.and_then(|id| {
                        radio.page[rows]
                            .as_array()?
                            .iter()
                            .position(|r| r["id"] == id)
                    });
                    if !note.is_empty() {
                        self.lib.note = note;
                    }
                    if radio.kind == "jobs" {
                        if let Some(worker) = &self.stream_scheduler {
                            worker.trigger_now();
                        }
                    }
                }
                Err(error) => self.lib.note = error,
            }
            return true;
        }
        if radio.visible
            && self.lib.stream_view
            && self.page == Page::Library
            && radio.kind == "jobs"
            && radio
                .updated
                .is_some_and(|t| t.elapsed() >= Duration::from_secs(2))
        {
            radio.request(None);
        }
        false
    }

    fn radio_action(&mut self, action: &str) -> R<()> {
        use serde_json::json;
        self.lib.field.clear();
        let radio = &mut self.lib.radio;
        if action == "back" {
            radio.visible = false;
            self.lib.note.clear();
            return Ok(());
        }
        if radio.pending.is_some() {
            return Err("A directory request is in progress".into());
        }
        let row = radio.row().clone();
        let id = row["id"].as_u64();
        let parse_timeout_ms = |raw: &str| -> R<Option<u64>> {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let ms = trimmed
                .parse::<u64>()
                .map_err(|_| "Enter a positive number of milliseconds for transport timeout")?;
            if ms == 0 {
                return Err("Transport timeout must be greater than zero milliseconds".into());
            }
            Ok(Some(ms))
        };
        let mut change = None;
        self.lib.note.clear();
        match action {
            "open" => {
                radio.visible = true;
                if radio.duration.is_empty() {
                    radio.duration = self
                        .studio_settings
                        .get_int("radio.duration_seconds")
                        .map_err(|e| e.to_string())?
                        .to_string();
                    radio.folder = self
                        .studio_settings
                        .get_text("radio.recording_folder")
                        .map_err(|e| e.to_string())?;
                    radio.delay = "0".into();
                    radio.repeat = "0".into();
                }
                if !radio.timeout_edited || radio.timeout_ms.is_empty() {
                    radio.timeout_ms = self
                        .studio_settings
                        .get_int("radio.transport_timeout_ms")
                        .map_err(|e| e.to_string())?
                        .to_string();
                }
            }
            "file" | "folder" => {
                if let Some(path) = pick(
                    self.win,
                    action == "folder",
                    if action == "folder" {
                        "Recording folder"
                    } else {
                        "Directory, feed or playlist"
                    },
                ) {
                    let target = if action == "folder" {
                        &mut radio.folder
                    } else {
                        radio.selected = None;
                        &mut radio.source
                    };
                    *target = path.display().to_string();
                }
                return Ok(());
            }
            "stations" | "podcasts" | "import" => {
                let source = if action == "import" {
                    radio.source.trim()
                } else {
                    action
                };
                let mut input = json!({"action":if action=="import"{"import"}else{"discover"},"source":source,"limit":0});
                if let Some(ms) = parse_timeout_ms(&radio.timeout_ms)? {
                    input["timeout_ms"] = json!(ms);
                }
                change = Some(input);
                radio.kind = match action {
                    "stations" => "station",
                    "podcasts" => "feed",
                    _ => "recent",
                }
                .into();
                radio.feed = None;
                radio.offset = 0;
                radio.selected = None;
                radio.query.clear();
            }
            "search" => {
                radio.offset = 0;
                radio.selected = None;
            }
            "next" => {
                radio.offset += RADIO_ROWS;
                radio.selected = None;
            }
            "prev" => {
                radio.offset = radio.offset.saturating_sub(RADIO_ROWS);
                radio.selected = None;
            }
            "favorite" | "subscribe" => {
                let field = if action == "subscribe" {
                    "subscribed"
                } else {
                    "favorite"
                };
                change = Some(
                    json!({"action":action,"id":id.ok_or("Select an entry")?,"enabled":row[field]!=true}),
                );
            }
            "refresh" | "episodes" => {
                let feed = if action == "episodes" {
                    Some(id.ok_or("Select a feed")?)
                } else {
                    None
                };
                let mut input = json!({"action":"refresh","id":feed});
                if let Some(ms) = parse_timeout_ms(&radio.timeout_ms)? {
                    input["timeout_ms"] = json!(ms);
                }
                change = Some(input);
                radio.kind = "episode".into();
                radio.feed = feed;
                radio.query.clear();
                radio.offset = 0;
                radio.selected = None;
            }
            "resolve" | "schedule" => {
                let mut input = if let Some(id) = id {
                    json!({"action":action,"id":id})
                } else {
                    json!({"action":action,"source":radio.source.trim()})
                };
                if let Some(ms) = parse_timeout_ms(&radio.timeout_ms)? {
                    input["timeout_ms"] = json!(ms);
                }
                if action == "schedule" {
                    let seconds = |s: &str| {
                        s.trim()
                            .parse::<u64>()
                            .map_err(|_| "Enter whole seconds for delay, duration and repeat")
                    };
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_err(|e| e.to_string())?
                        .as_secs();
                    input["start"] = json!(now
                        .checked_add(seconds(&radio.delay)?)
                        .ok_or("Start time overflow")?);
                    input["duration"] = json!(seconds(&radio.duration)?);
                    input["repeat_seconds"] = json!(seconds(&radio.repeat)?);
                    if !radio.folder.trim().is_empty() {
                        input["folder"] = json!(radio.folder.trim());
                    }
                    radio.kind = "jobs".into();
                    radio.offset = 0;
                    radio.selected = None;
                }
                change = Some(input);
            }
            "cancel" | "retry" => {
                change = Some(json!({"action":action,"id":id.ok_or("Select a recording")?}))
            }
            _ if action.starts_with("kind:") => {
                radio.kind = action[5..].into();
                radio.offset = 0;
                radio.feed = None;
                radio.selected = None;
            }
            _ if action.starts_with("row:") => {
                let index = action[4..].parse().map_err(|_| "Select a row")?;
                radio.selected = if radio.selected == Some(index) {
                    None
                } else {
                    Some(index)
                };
                return Ok(());
            }
            _ => return Err("Unknown radio action".into()),
        }
        radio.request(change);
        Ok(())
    }

    fn radio_panel(&mut self, c: &mut Canvas, x: i32, t: i32, span: i32, bottom: i32) {
        let right = x + span;
        let busy = self.lib.radio.pending.is_some();
        let button = |app: &mut App,
                      c: &mut Canvas,
                      left: i32,
                      y: i32,
                      w: i32,
                      key: &str,
                      label: &str,
                      style: i32| {
            let action = if key.is_empty() || (busy && key != "back") {
                String::new()
            } else {
                format!("lib:radio-{key}")
            };
            app.btn(c, left, y, w, 32, &action, label, style);
        };
        c.txt(x, t + 15, span - 120, "Radio & Podcasts", 24, true, WHITE);
        button(self, c, right - 92, t + 14, 92, "back", "Back", 0);
        let source = self.lib.radio.source.clone();
        self.disc_field(
            c,
            x,
            t + 61,
            span - 414,
            "radio-source",
            &source,
            "File, feed or stream URL",
        );
        for (i, (key, label, w, dx)) in [
            ("file", "File", 64, 406),
            ("import", "Import", 86, 334),
            ("stations", "Find stations", 114, 240),
            ("podcasts", "Find podcasts", 118, 118),
        ]
        .into_iter()
        .enumerate()
        {
            button(
                self,
                c,
                right - dx,
                t + 62,
                w,
                key,
                label,
                if i == 1 { 1 } else { 0 },
            );
        }
        let width = (span + 6) / 8;
        for (i, (kind, label)) in [
            ("", "All"),
            ("recent", "Last import"),
            ("station", "Stations"),
            ("feed", "Podcasts"),
            ("episode", "Episodes"),
            ("favorite", "Favorites"),
            ("subscription", "Subscriptions"),
            ("jobs", "Recordings"),
        ]
        .into_iter()
        .enumerate()
        {
            button(
                self,
                c,
                x + width * i as i32,
                t + 108,
                width - 6,
                &format!("kind:{kind}"),
                label,
                if self.lib.radio.kind == kind { 2 } else { 0 },
            );
        }
        let jobs = self.lib.radio.kind == "jobs";
        let total = self.lib.radio.page["total"].as_u64().unwrap_or(0) as usize;
        let offset = self.lib.radio.offset;
        if jobs {
            let status = if self.lib.radio.page["scheduler_enabled"] == false {
                "Automatic recording paused in Settings"
            } else {
                "Schedules run while the desktop or server is open"
            };
            c.txt(x, t + 160, span - 316, status, 14, true, AMBER);
        } else {
            let query = self.lib.radio.query.clone();
            self.disc_field(
                c,
                x,
                t + 152,
                span - 498,
                "radio-query",
                &query,
                "Name, genre, language or country",
            );
            button(self, c, right - 490, t + 153, 86, "search", "Search", 1);
            button(
                self,
                c,
                right - 396,
                t + 153,
                144,
                "refresh",
                "Refresh feeds",
                0,
            );
        }
        c.txt(
            right - 240,
            t + 160,
            116,
            &format!(
                "{}–{} of {}",
                (offset + 1).min(total),
                (offset + RADIO_ROWS).min(total),
                total
            ),
            13,
            false,
            SOFT,
        );
        button(
            self,
            c,
            right - 118,
            t + 153,
            55,
            if offset > 0 { "prev" } else { "" },
            "Prev",
            0,
        );
        button(
            self,
            c,
            right - 57,
            t + 153,
            57,
            if offset + RADIO_ROWS < total {
                "next"
            } else {
                ""
            },
            "Next",
            0,
        );
        let rows = self.lib.radio.page[if jobs { "jobs" } else { "entries" }]
            .as_array()
            .cloned()
            .unwrap_or_default();
        c.panel(x, t + 198, span, 190, 10, FIELD, LINE);
        if rows.is_empty() {
            let hint = if busy {
                "Loading…"
            } else if jobs {
                "No recordings on this page."
            } else if !self.lib.radio.query.is_empty() {
                "No matches. Change the search terms or select All."
            } else {
                "Import a local file or configure directory URLs in Settings, then select Find stations or Find podcasts."
            };
            c.txt(x + 16, t + 269, span - 32, hint, 15, false, SOFT);
        }
        for (i, row) in rows.iter().enumerate() {
            let y = t + 202 + 36 * i as i32;
            let selected = self.lib.radio.selected == Some(i);
            let hover = !busy && self.hit(c, x + 4, y, span - 8, 34, &format!("lib:radio-row:{i}"));
            if selected || hover {
                c.panel(
                    x + 4,
                    y,
                    span - 8,
                    34,
                    5,
                    if selected { CYAN_DIM } else { PANEL_HEAD },
                    LINE_HI,
                );
            }
            let item = if jobs {
                row.get("episode").unwrap_or(&row["entry"])
            } else {
                row
            };
            let label = if jobs {
                row["state"].as_str().unwrap_or("")
            } else {
                item["kind"].as_str().unwrap_or("")
            };
            let status = if jobs {
                let time = row["start"].as_u64().unwrap_or(0);
                let (year, month, day, hour, minute, _) =
                    bridge::civil_utc_components(time.min(253402300799) as i64);
                format!(
                    "{year}-{month:02}-{day:02}  {hour:02}:{minute:02} UTC  ·  {} s",
                    row["duration"]
                )
            } else if item["bitrate_kbps"].as_u64().unwrap_or(0) > 0 {
                format!(
                    "{} kbps   {}",
                    item["bitrate_kbps"],
                    item["tags"].as_str().unwrap_or("")
                )
            } else {
                item["tags"].as_str().unwrap_or("").to_string()
            };
            c.txt(x + 14, y + 7, 95, label, 13, true, CYAN);
            c.txt(
                x + 112,
                y + 7,
                span - 405,
                item["title"].as_str().unwrap_or(""),
                14,
                true,
                WHITE,
            );
            c.txt(right - 283, y + 7, 268, &status, 13, false, SOFT);
        }
        let row = self.lib.radio.row().clone();
        let active = row["id"].is_u64();
        let feed = row["kind"] == "feed";
        let detail = if jobs {
            row["output"]["path"]
                .as_str()
                .or_else(|| row["error"].as_str().filter(|s| !s.is_empty()))
                .or_else(|| row["entry"]["url"].as_str())
        } else {
            row["url"].as_str()
        };
        c.txt(
            x,
            t + 398,
            span,
            detail.unwrap_or("Select an entry or enter a source above."),
            13,
            false,
            SOFT,
        );
        if jobs {
            button(
                self,
                c,
                x,
                t + 429,
                150,
                if matches!(row["state"].as_str(), Some("scheduled" | "recording")) {
                    "cancel"
                } else {
                    ""
                },
                "Cancel",
                0,
            );
            button(
                self,
                c,
                x + 160,
                t + 429,
                150,
                if matches!(
                    row["state"].as_str(),
                    Some("missed" | "failed" | "cancelled")
                ) {
                    "retry"
                } else {
                    ""
                },
                "Retry now",
                2,
            );
        } else {
            let target = active || !source.trim().is_empty();
            button(
                self,
                c,
                x,
                t + 429,
                135,
                if target { "resolve" } else { "" },
                "Resolve",
                0,
            );
            button(
                self,
                c,
                x + 143,
                t + 429,
                155,
                if active { "favorite" } else { "" },
                if row["favorite"] == true {
                    "Unfavorite"
                } else {
                    "Favorite"
                },
                0,
            );
            button(
                self,
                c,
                x + 306,
                t + 429,
                145,
                if feed { "subscribe" } else { "" },
                if row["subscribed"] == true {
                    "Unsubscribe"
                } else {
                    "Subscribe"
                },
                0,
            );
            button(
                self,
                c,
                x + 459,
                t + 429,
                140,
                if feed { "episodes" } else { "" },
                "Fetch episodes",
                2,
            );
            let folder = self.lib.radio.folder.clone();
            self.disc_field(
                c,
                x,
                t + 478,
                span - 132,
                "radio-folder",
                &folder,
                "Recording folder from Settings",
            );
            button(self, c, right - 124, t + 479, 124, "folder", "Folder", 0);
            let field = (span - 185) / 4;
            for (i, (key, label, value, placeholder)) in [
                (
                    "radio-delay",
                    "Start delay (s)",
                    self.lib.radio.delay.clone(),
                    "0",
                ),
                (
                    "radio-duration",
                    "Duration (s)",
                    self.lib.radio.duration.clone(),
                    "3600",
                ),
                (
                    "radio-repeat",
                    "Repeat (s) · 0 once",
                    self.lib.radio.repeat.clone(),
                    "0",
                ),
                (
                    "radio-timeout",
                    "Timeout (ms)",
                    self.lib.radio.timeout_ms.clone(),
                    "15000",
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let left = x + i as i32 * field;
                c.txt(left, t + 527, field - 8, label, 13, true, SOFT);
                self.disc_field(c, left, t + 550, field - 8, key, &value, placeholder);
            }
            button(
                self,
                c,
                right - 175,
                t + 551,
                175,
                if target { "schedule" } else { "" },
                if feed { "Schedule latest" } else { "Schedule" },
                1,
            );
        }
        let note = if busy {
            "Working…"
        } else if self.lib.note.is_empty() {
            "Directories use the network only when requested. Imported lists are searchable offline."
        } else {
            &self.lib.note
        };
        c.txt(x, bottom - 46, span, note, 14, false, AMBER);
    }
}
