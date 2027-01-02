// Backend-wired layered popups for:
// 1. Studio Source Manager (`src_mgr_open`): add/configure Browser, Game Capture,
//    Image, Text, Screen, Window, Camera, and Network Stream layers into the active scene.
// 2. Radio & Podcast Studio (`radio_open`): station catalog discovery, live concurrent
//    multi-station recording, track wishlist, recurring scheduler, and podcast subscriptions.
// Included inside ui.rs; fixed layout, zero main-page scroll, strictly neutral labels.

const STUDIO_SOURCE_KINDS: &[(&str, &str, &str)] = &[
    ("browser", "Browser", "https://example.com or <div>Overlay</div>"),
    ("game_capture", "Game", "any_fullscreen, window:<title>, or exe:<app>"),
    ("image", "Image", "Path to PNG, JPEG, GIF, BMP, TGA, or PPM"),
    ("text", "Text", "Overlay text or file:<path>"),
    ("screen", "Screen", "screen"),
    ("window", "Window", "window:<title>"),
    ("camera", "Camera", "camera:0"),
    ("network_stream", "Stream", "rtsp:// or http:// stream URL"),
    ("slideshow", "Slideshow", "Deck name, folder path, or deck=folder"),
];

impl App {
    fn radio_library_root(&self) -> PathBuf {
        if !self.cfg.dest.trim().is_empty() {
            PathBuf::from(self.cfg.dest.trim())
        } else {
            home()
        }
    }

    fn refresh_radio_studio_state(&mut self) {
        let root = self.radio_library_root();
        self.radio_catalog = disc_library::radio_podcast::StationCatalog::load_from_library(&root);
        self.radio_wishlist = disc_library::radio_podcast::RadioWishlist::load_from_library(&root);
        self.radio_schedule = disc_library::radio_podcast::RecordingSchedule::load_from_library(&root);
        self.radio_podcasts =
            disc_library::radio_podcast::PodcastSubscriptionStore::load_from_library(&root);
    }

    fn draw_source_manager_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = mix(*p, 0x050a12, 0.72);
        }
        let sw = (w - 48).min(820);
        let sh = (h - 48).min(560);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 24;
        let span = sw - 48;
        let right = x + span;
        let bottom = t + sh;

        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(x, t + 18, span - 110, "Studio Sources & Layers", 22, true, WHITE);
        self.btn(c, right - 92, t + 16, 92, 32, "srcmgr:close", "Close", 0);

        // Source kind selector grid (2 rows x 5 columns, every hit >= 26px tall)
        c.txt(x, t + 58, span, "Source Type", 13, true, CYAN);
        let col_gap = 8;
        let cols = 5;
        let kw = (span - col_gap * (cols - 1)) / cols;
        for (idx, (_, label, _)) in STUDIO_SOURCE_KINDS.iter().enumerate() {
            let col = (idx as i32) % cols;
            let row = (idx as i32) / cols;
            let bx = x + col * (kw + col_gap);
            let by = t + 80 + row * 32;
            self.btn(
                c,
                bx,
                by,
                kw,
                26,
                &format!("srcmgr:kind:{idx}"),
                label,
                if self.src_mgr_kind == idx { 2 } else { 0 },
            );
        }

        let (_, _, placeholder) = STUDIO_SOURCE_KINDS
            .get(self.src_mgr_kind)
            .copied()
            .unwrap_or(STUDIO_SOURCE_KINDS[0]);

        // Layer Name + Target Input + Add button
        let form_y = t + 152;
        let name_w = 200;
        let add_w = 110;
        let target_x = x + name_w + 10;
        let target_w = (span - name_w - add_w - 20).max(160);
        c.txt(x, form_y, name_w, "Layer Name", 12, true, SOFT);
        c.txt(target_x, form_y, target_w, "Target / URL / Path / Selector", 12, true, SOFT);
        let name_val = self.src_mgr_name.clone();
        let target_val = self.src_mgr_target.clone();
        self.studio_field(
            c,
            x,
            form_y + 18,
            name_w,
            30,
            "srcmgr:edit:name",
            self.src_mgr_editing == "name",
            &name_val,
            "Overlay Layer",
        );
        self.studio_field(
            c,
            target_x,
            form_y + 18,
            target_w,
            30,
            "srcmgr:edit:target",
            self.src_mgr_editing == "target",
            &target_val,
            placeholder,
        );
        self.btn(c, right - add_w, form_y + 18, add_w, 30, "srcmgr:add", "+ Add Layer", 1);

        // Quick preset helpers for Game Capture & Browser
        let preset_y = form_y + 56;
        self.btn(c, x, preset_y, 160, 26, "srcmgr:preset:browser_clock", "Preset: Live Clock", 0);
        self.btn(c, x + 168, preset_y, 176, 26, "srcmgr:preset:game_full", "Preset: Fullscreen Game", 0);
        self.btn(c, x + 352, preset_y, 160, 26, "srcmgr:preset:lower_third", "Preset: Lower Third", 0);

        // Active scene layer list
        let (_, _, layers) = self.mcp.studio_scenes_snapshot().unwrap_or_else(|error| {
            self.status = error;
            Default::default()
        });
        let list_hdr_y = preset_y + 38;
        c.txt(
            x,
            list_hdr_y,
            span - 80,
            &format!("Active Scene Layers ({})", layers.len()),
            14,
            true,
            CYAN,
        );
        let list_y = list_hdr_y + 24;
        let row_h = 32;
        let max_rows = ((bottom - 52 - list_y) / row_h).max(1) as usize;
        let max_scroll = layers.len().saturating_sub(max_rows);
        self.src_mgr_scroll = self.src_mgr_scroll.min(max_scroll);
        if layers.len() > max_rows {
            self.btn(
                c,
                right - 60,
                list_hdr_y - 4,
                26,
                24,
                if self.src_mgr_scroll > 0 { "srcmgr:scroll_prev" } else { "" },
                "<",
                0,
            );
            self.btn(
                c,
                right - 30,
                list_hdr_y - 4,
                26,
                24,
                if self.src_mgr_scroll < max_scroll { "srcmgr:scroll_next" } else { "" },
                ">",
                0,
            );
        }

        for (slot, (idx, (lname, lsrc, visible))) in layers
            .iter()
            .enumerate()
            .skip(self.src_mgr_scroll)
            .take(max_rows)
            .enumerate()
        {
            let ry = list_y + slot as i32 * row_h;
            c.panel(x, ry, span - 140, 26, 6, FIELD, LINE);
            let summary: String = format!("{lname}  ->  {lsrc}").chars().take(68).collect();
            c.txt(x + 8, ry + 6, span - 156, &summary, 12, false, if *visible { WHITE } else { MUTED });
            self.btn(
                c,
                right - 134,
                ry,
                60,
                26,
                &format!("srcmgr:vis:{idx}"),
                if *visible { "Shown" } else { "Hidden" },
                if *visible { 2 } else { 0 },
            );
            self.btn(c, right - 68, ry, 68, 26, &format!("srcmgr:del:{idx}"), "Remove", 0);
        }
        if layers.is_empty() {
            c.txt(x, list_y + 8, span, "No layers in active scene yet.", 12, false, MUTED);
        }

        let note = if self.src_mgr_note.is_empty() {
            "Configure sources and add them directly to the active studio scene."
        } else {
            &self.src_mgr_note
        };
        c.txt(x, bottom - 32, span, note, 12, false, SOFT);
    }

    fn source_manager_action(&mut self, action: &str) -> R<()> {
        match action {
            "close" => {
                self.src_mgr_open = false;
                self.src_mgr_editing.clear();
            }
            "scroll_prev" => {
                self.src_mgr_scroll = self.src_mgr_scroll.saturating_sub(1);
            }
            "scroll_next" => {
                self.src_mgr_scroll = self.src_mgr_scroll.saturating_add(1);
            }
            "add" => {
                let (kind_id, kind_lbl, _) = STUDIO_SOURCE_KINDS
                    .get(self.src_mgr_kind)
                    .copied()
                    .unwrap_or(STUDIO_SOURCE_KINDS[0]);
                let name = if self.src_mgr_name.trim().is_empty() {
                    kind_lbl.to_owned()
                } else {
                    self.src_mgr_name.trim().to_owned()
                };
                let target = if kind_id == "slideshow" {
                    let raw = self.src_mgr_target.trim();
                    if raw.is_empty() {
                        return Err(
                            "Slideshow source needs a deck name, image file path, or picture folder"
                                .into(),
                        );
                    }
                    if let Some((deck_name, folder)) = raw.split_once('=') {
                        let deck = crate::screen_capture::studio::slideshow::deck_from_folder(
                            deck_name.trim(),
                            std::path::Path::new(folder.trim()),
                        )?;
                        crate::screen_capture::studio::slideshow::save_deck(&deck)?;
                        self.cs_slideshow_deck_buf = deck.name.clone();
                        deck.name
                    } else if std::path::Path::new(raw).is_dir() {
                        let folder = std::path::Path::new(raw);
                        let derived = folder
                            .file_name()
                            .and_then(|n| n.to_str())
                            .map(|s| {
                                let clean: String = s
                                    .chars()
                                    .map(|c| {
                                        if c.is_ascii_alphanumeric()
                                            || c == '-'
                                            || c == '_'
                                            || c == '.'
                                        {
                                            c
                                        } else {
                                            '-'
                                        }
                                    })
                                    .collect();
                                let trimmed = clean.trim_start_matches('.');
                                if trimmed.is_empty() {
                                    "slideshow".to_owned()
                                } else {
                                    trimmed.to_owned()
                                }
                            })
                            .unwrap_or_else(|| "slideshow".to_owned());
                        let deck = crate::screen_capture::studio::slideshow::deck_from_folder(
                            &derived, folder,
                        )?;
                        crate::screen_capture::studio::slideshow::save_deck(&deck)?;
                        self.cs_slideshow_deck_buf = deck.name.clone();
                        deck.name
                    } else {
                        if let Some(deck_name) =
                            crate::screen_capture::studio::slideshow::resolve_deck_spec(raw)
                        {
                            crate::screen_capture::studio::slideshow::load_deck(&deck_name)?;
                            self.cs_slideshow_deck_buf = deck_name.clone();
                            deck_name
                        } else {
                            raw.to_owned()
                        }
                    }
                } else if self.src_mgr_target.trim().is_empty() {
                    kind_id.to_owned()
                } else {
                    self.src_mgr_target.trim().to_owned()
                };
                let res = self.mcp.studio_add_layer(&name, kind_id, &target)?;
                if kind_id == "slideshow" {
                    if self.capture_studio.mode()
                        == crate::capture_studio_widgets::ProductMode::Standard
                    {
                        self.capture_studio
                            .set_mode(crate::capture_studio_widgets::ProductMode::Professional);
                    }
                    let _ = self.capture_studio.configure_slideshow(&target, Some(&name));
                    self.cs_slideshow_deck_buf = self.capture_studio.slideshow_deck().to_owned();
                    self.cap_mode = crate::capture::CaptureMode::Studio;
                }
                self.pro_scene_frame_cache.clear();
                self.src_mgr_note = format!(
                    "Added {} layer '{}' ({} total).",
                    kind_lbl,
                    name,
                    res["layer_count"].as_u64().unwrap_or(0)
                );
            }
            "preset:browser_clock" => {
                self.src_mgr_kind = 0;
                self.src_mgr_name = "Live Clock".into();
                self.src_mgr_target = r#"<div style="display:flex;padding:10px;border-radius:8px;background:rgba(16,32,48,0.85);color:#ffffff"><div id="clk">00:00</div></div><script>let s=0;setInterval(()=>{s+=1;document.getElementById("clk").textContent="LIVE "+s+"s";},1000);</script>"#.into();
                self.src_mgr_note = "Loaded live scripted browser clock preset.".into();
            }
            "preset:game_full" => {
                self.src_mgr_kind = 1;
                self.src_mgr_name = "Game Capture".into();
                self.src_mgr_target = "any_fullscreen".into();
                self.src_mgr_note = "Loaded direct fullscreen game capture preset.".into();
            }
            "preset:lower_third" => {
                self.src_mgr_kind = 3;
                self.src_mgr_name = "Lower Third".into();
                self.src_mgr_target = "Live Broadcast".into();
                self.src_mgr_note = "Loaded text lower-third preset.".into();
            }
            _ => {
                if let Some(rest) = action.strip_prefix("kind:") {
                    if let Ok(idx) = rest.parse::<usize>() {
                        if idx < STUDIO_SOURCE_KINDS.len() {
                            self.src_mgr_kind = idx;
                        }
                    }
                } else if let Some(field) = action.strip_prefix("edit:") {
                    self.src_mgr_editing = field.to_owned();
                } else if let Some(rest) = action.strip_prefix("vis:") {
                    if let Ok(idx) = rest.parse::<usize>() {
                        let shown = self.mcp.studio_toggle_layer_visible(idx)?;
                        self.pro_scene_frame_cache.clear();
                        self.src_mgr_note = if shown {
                            format!("Layer {} shown.", idx + 1)
                        } else {
                            format!("Layer {} hidden.", idx + 1)
                        };
                    }
                } else if let Some(rest) = action.strip_prefix("del:") {
                    if let Ok(idx) = rest.parse::<usize>() {
                        let rem = self.mcp.studio_remove_layer(idx)?;
                        self.pro_scene_frame_cache.clear();
                        self.src_mgr_note = format!("Removed layer ({rem} remaining).");
                    }
                }
            }
        }
        Ok(())
    }

    fn draw_radio_podcast_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = mix(*p, 0x050a12, 0.72);
        }
        let sw = (w - 48).min(880);
        let sh = (h - 48).min(600);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 24;
        let span = sw - 48;
        let right = x + span;
        let bottom = t + sh;

        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(x, t + 18, span - 210, "Radio & Podcast Studio", 22, true, WHITE);
        self.btn(c, right - 196, t + 16, 96, 32, "radio:refresh", "Refresh", 0);
        self.btn(c, right - 92, t + 16, 92, 32, "radio:close", "Close", 0);

        // 5-tab bar: Discover | Live Multi-Rec | Wishlist | Schedule | Podcasts
        let active_rec = self
            .radio_session
            .as_ref()
            .map(|s| s.active_count())
            .unwrap_or(0);
        let multi_lbl = if active_rec > 0 {
            format!("Live Multi ({active_rec})")
        } else {
            format!("Live Multi ({})", self.radio_selected_urls.len())
        };
        self.seg_row(
            c,
            x,
            t + 56,
            span,
            28,
            &[
                ("radio:tab:0", "Discover", self.radio_tab == 0),
                ("radio:tab:1", &multi_lbl, self.radio_tab == 1),
                ("radio:tab:2", "Wishlist", self.radio_tab == 2),
                ("radio:tab:3", "Schedule", self.radio_tab == 3),
                ("radio:tab:4", "Podcasts", self.radio_tab == 4),
            ],
        );

        let body_y = t + 96;
        let foot_y = bottom - 34;

        match self.radio_tab {
            0 => {
                // Discover & Catalog tab
                let q = self.radio_query.clone();
                let g = self.radio_genre_filter.clone();
                self.studio_field(
                    c,
                    x,
                    body_y,
                    260,
                    28,
                    "radio:edit:query",
                    self.radio_editing == "query",
                    &q,
                    "Search station name or URL...",
                );
                self.studio_field(
                    c,
                    x + 268,
                    body_y,
                    150,
                    28,
                    "radio:edit:genre",
                    self.radio_editing == "genre",
                    &g,
                    "Genre filter",
                );
                self.btn(
                    c,
                    x + 426,
                    body_y,
                    102,
                    28,
                    "radio:fav_filter",
                    if self.radio_fav_only { "Favorites: On" } else { "Favorites" },
                    if self.radio_fav_only { 2 } else { 0 },
                );
                let custom_url = self.radio_custom_url.clone();
                let add_row_y = body_y + 36;
                self.studio_field(
                    c,
                    x,
                    add_row_y,
                    span - 130,
                    28,
                    "radio:edit:custom_url",
                    self.radio_editing == "custom_url",
                    &custom_url,
                    "Add custom stream URL (http:// or https://)...",
                );
                self.btn(c, right - 122, add_row_y, 122, 28, "radio:add_station", "+ Add Station", 1);

                let filter = disc_library::radio_podcast::StationFilter {
                    query: (!self.radio_query.trim().is_empty()).then(|| self.radio_query.clone()),
                    genre: (!self.radio_genre_filter.trim().is_empty())
                        .then(|| self.radio_genre_filter.clone()),
                    favorites_only: self.radio_fav_only,
                    ..Default::default()
                };
                let found = self.radio_catalog.search(&filter);
                let list_y = add_row_y + 40;
                let row_h = 32;
                let max_rows = ((foot_y - 10 - list_y) / row_h).max(1) as usize;
                let max_scroll = found.len().saturating_sub(max_rows);
                self.radio_scroll = self.radio_scroll.min(max_scroll);

                c.txt(x, list_y - 18, span - 80, &format!("Catalog ({} stations)", found.len()), 12, true, CYAN);
                if found.len() > max_rows {
                    self.btn(c, right - 60, list_y - 22, 26, 24, if self.radio_scroll > 0 { "radio:scroll_prev" } else { "" }, "<", 0);
                    self.btn(c, right - 30, list_y - 22, 26, 24, if self.radio_scroll < max_scroll { "radio:scroll_next" } else { "" }, ">", 0);
                }
                for (slot, st) in found.iter().skip(self.radio_scroll).take(max_rows).enumerate() {
                    let ry = list_y + slot as i32 * row_h;
                    let queued = self.radio_selected_urls.iter().any(|(u, _)| u == &st.stream_url);
                    c.panel(x, ry, span - 166, 26, 6, FIELD, LINE);
                    let lbl: String = format!(
                        "{}  [{} · {} {}k]",
                        st.name, st.genre, st.codec, st.bitrate_kbps
                    )
                    .chars()
                    .take(62)
                    .collect();
                    c.txt(x + 8, ry + 6, span - 182, &lbl, 12, false, WHITE);
                    self.btn(
                        c,
                        right - 160,
                        ry,
                        56,
                        26,
                        &format!("radio:fav:{}", st.id),
                        if st.favorite { "Fav*" } else { "Fav" },
                        if st.favorite { 2 } else { 0 },
                    );
                    self.btn(
                        c,
                        right - 98,
                        ry,
                        98,
                        26,
                        &format!("radio:queue:{}", st.id),
                        if queued { "Queued" } else { "+ Queue" },
                        if queued { 2 } else { 0 },
                    );
                }
            }
            1 => {
                // Live Multi-Station Concurrent Recording tab
                let running = active_rec > 0;
                self.btn(
                    c,
                    x,
                    body_y,
                    184,
                    30,
                    if running { "radio:multi_stop" } else { "radio:multi_start" },
                    if running { "Stop All Stations" } else { "Start Multi-Rec" },
                    if running { 4 } else { 1 },
                );
                self.btn(c, x + 194, body_y, 120, 30, "radio:queue_clear", "Clear Queue", 0);
                c.txt(
                    x + 324,
                    body_y + 7,
                    span - 324,
                    "Concurrent ICY track-split recording with live wishlist matching.",
                    12,
                    false,
                    SOFT,
                );

                let list_y = body_y + 44;
                let row_h = 34;
                let max_rows = ((foot_y - 10 - list_y) / row_h).max(1) as usize;
                if let Some(ref session) = self.radio_session {
                    let stats = session.statuses();
                    for (slot, st) in stats.iter().take(max_rows).enumerate() {
                        let ry = list_y + slot as i32 * row_h;
                        c.panel(x, ry, span - 92, 28, 6, FIELD, if st.running { CYAN } else { LINE });
                        let txt: String = format!(
                            "{} | {} | {} trk | {} KB | {} wish",
                            st.station_name,
                            if st.current_track.is_empty() { "Connecting" } else { &st.current_track },
                            st.tracks_recorded,
                            st.audio_bytes / 1024,
                            st.wishlist_hits,
                        )
                        .chars()
                        .take(78)
                        .collect();
                        c.txt(x + 8, ry + 7, span - 108, &txt, 12, false, WHITE);
                        let stop_key = if st.running {
                            format!("radio:stop_one:{slot}")
                        } else {
                            String::new()
                        };
                        self.btn(
                            c,
                            right - 84,
                            ry,
                            84,
                            28,
                            &stop_key,
                            if st.running { "Stop" } else { "Done" },
                            0,
                        );
                    }
                } else {
                    let queued = self.radio_selected_urls.clone();
                    for (slot, (u, name)) in queued.iter().take(max_rows).enumerate() {
                        let ry = list_y + slot as i32 * row_h;
                        c.panel(x, ry, span - 92, 28, 6, FIELD, LINE);
                        let txt: String = format!("{name}  ({u})").chars().take(74).collect();
                        c.txt(x + 8, ry + 7, span - 108, &txt, 12, false, WHITE);
                        self.btn(c, right - 84, ry, 84, 28, &format!("radio:unqueue:{slot}"), "Remove", 0);
                    }
                    if queued.is_empty() {
                        c.txt(x, list_y + 10, span, "Queue stations from Discover to record multiple streams concurrently.", 12, false, MUTED);
                    }
                }
            }
            2 => {
                // Wishlist tab
                let wa = self.radio_wish_artist.clone();
                let wt = self.radio_wish_title.clone();
                self.studio_field(c, x, body_y, 240, 28, "radio:edit:wish_artist", self.radio_editing == "wish_artist", &wa, "Artist (optional)");
                self.studio_field(c, x + 248, body_y, 260, 28, "radio:edit:wish_title", self.radio_editing == "wish_title", &wt, "Track title (optional)");
                self.btn(c, right - 128, body_y, 128, 28, "radio:wish_add", "+ Add Wish", 1);

                let list_y = body_y + 44;
                let row_h = 32;
                let max_rows = ((foot_y - 10 - list_y) / row_h).max(1) as usize;
                let items = self.radio_wishlist.items.clone();
                for (slot, item) in items.iter().take(max_rows).enumerate() {
                    let ry = list_y + slot as i32 * row_h;
                    c.panel(x, ry, span - 90, 26, 6, FIELD, if item.fulfilled { GREEN } else { LINE });
                    let status = if item.fulfilled { "Captured" } else { "Watching" };
                    let lbl: String = format!(
                        "[{}] {} - {}",
                        status,
                        if item.artist.is_empty() { "*" } else { &item.artist },
                        if item.title.is_empty() { "*" } else { &item.title },
                    )
                    .chars()
                    .take(72)
                    .collect();
                    c.txt(x + 8, ry + 6, span - 106, &lbl, 12, false, WHITE);
                    self.btn(c, right - 82, ry, 82, 26, &format!("radio:wish_del:{}", item.id), "Remove", 0);
                }
                if items.is_empty() {
                    c.txt(x, list_y + 8, span, "Add artist or track titles to capture automatically during radio sessions.", 12, false, MUTED);
                }
            }
            3 => {
                // Schedule tab
                let su = self.radio_sched_url.clone();
                let sd = self.radio_sched_dur.clone();
                let rec = match self.radio_sched_rec {
                    1 => "Daily",
                    2 => "Weekly",
                    3 => "Weekdays",
                    _ => "Once",
                };
                self.studio_field(c, x, body_y, 340, 28, "radio:edit:sched_url", self.radio_editing == "sched_url", &su, "Station URL");
                self.studio_field(c, x + 348, body_y, 90, 28, "radio:edit:sched_dur", self.radio_editing == "sched_dur", &sd, "Secs");
                self.btn(c, x + 446, body_y, 108, 28, "radio:sched_rec", rec, 0);
                self.btn(c, right - 122, body_y, 122, 28, "radio:sched_add", "+ Schedule", 1);

                let list_y = body_y + 44;
                let row_h = 32;
                let max_rows = ((foot_y - 10 - list_y) / row_h).max(1) as usize;
                let entries = self.radio_schedule.entries.clone();
                for (slot, e) in entries.iter().take(max_rows).enumerate() {
                    let ry = list_y + slot as i32 * row_h;
                    c.panel(x, ry, span - 90, 26, 6, FIELD, LINE);
                    let lbl: String = format!(
                        "{} | {} | {}s | {}",
                        e.station_name,
                        e.recurrence.label(),
                        e.duration_secs,
                        if e.enabled { "Enabled" } else { "Done" },
                    )
                    .chars()
                    .take(72)
                    .collect();
                    c.txt(x + 8, ry + 6, span - 106, &lbl, 12, false, WHITE);
                    self.btn(c, right - 82, ry, 82, 26, &format!("radio:sched_del:{}", e.id), "Remove", 0);
                }
                if entries.is_empty() {
                    c.txt(x, list_y + 8, span, "Schedule recurring or one-shot radio recordings.", 12, false, MUTED);
                }
            }
            _ => {
                // Podcasts tab
                let pu = self.radio_pod_url.clone();
                self.studio_field(c, x, body_y, span - 246, 28, "radio:edit:pod_url", self.radio_editing == "pod_url", &pu, "RSS / Atom podcast feed URL...");
                self.btn(c, right - 238, body_y, 114, 28, "radio:pod_sub", "+ Subscribe", 1);
                self.btn(c, right - 116, body_y, 116, 28, "radio:pod_sync", "Sync All", 2);

                let list_y = body_y + 44;
                let row_h = 32;
                let max_rows = ((foot_y - 10 - list_y) / row_h).max(1) as usize;
                let subs = self.radio_podcasts.subscriptions.clone();
                for (slot, sub) in subs.iter().take(max_rows).enumerate() {
                    let ry = list_y + slot as i32 * row_h;
                    c.panel(x, ry, span - 106, 26, 6, FIELD, LINE);
                    let lbl: String = format!("{}  ({})", sub.title, sub.feed_url).chars().take(74).collect();
                    c.txt(x + 8, ry + 6, span - 122, &lbl, 12, false, WHITE);
                    self.btn(c, right - 98, ry, 98, 26, &format!("radio:pod_unsub:{slot}"), "Unsubscribe", 0);
                }
                if subs.is_empty() {
                    c.txt(x, list_y + 8, span, "Subscribe to RSS or Atom podcast feeds for automatic streaming sync.", 12, false, MUTED);
                }
            }
        }

        let note = if self.radio_note.is_empty() {
            "Streaming disk capture under active R16 memory budget."
        } else {
            &self.radio_note
        };
        c.txt(x, foot_y + 6, span, note, 12, false, SOFT);
    }

    fn radio_podcast_action(&mut self, action: &str) -> R<()> {
        let root = self.radio_library_root();
        match action {
            "close" => {
                self.radio_open = false;
                self.radio_editing.clear();
            }
            "refresh" => {
                self.refresh_radio_studio_state();
                self.radio_note = format!(
                    "Loaded {} stations, {} wishlist items, {} podcasts.",
                    self.radio_catalog.stations.len(),
                    self.radio_wishlist.items.len(),
                    self.radio_podcasts.subscriptions.len()
                );
            }
            "scroll_prev" => self.radio_scroll = self.radio_scroll.saturating_sub(1),
            "scroll_next" => self.radio_scroll = self.radio_scroll.saturating_add(1),
            "fav_filter" => {
                self.radio_fav_only = !self.radio_fav_only;
                self.radio_scroll = 0;
            }
            "add_station" => {
                let u = self.radio_custom_url.trim().to_owned();
                if u.is_empty() {
                    return Err("Enter a stream URL first.".into());
                }
                let entry = disc_library::radio_podcast::StationEntry {
                    id: format!("ui-{}", self.radio_catalog.stations.len() + 1),
                    name: u.clone(),
                    stream_url: u,
                    genre: if self.radio_genre_filter.trim().is_empty() {
                        "Radio".into()
                    } else {
                        self.radio_genre_filter.trim().to_owned()
                    },
                    country: String::new(),
                    codec: "MP3".into(),
                    bitrate_kbps: 128,
                    favorite: false,
                };
                self.radio_catalog.add_or_update(entry);
                self.radio_catalog.save_to_library(&root)?;
                self.radio_custom_url.clear();
                self.radio_note = "Added station to catalog.".into();
            }
            "queue_clear" => {
                self.radio_selected_urls.clear();
                self.radio_note = "Cleared multi-station queue.".into();
            }
            "multi_start" => {
                if self.radio_selected_urls.is_empty() {
                    return Err("Queue at least one station in Discover first.".into());
                }
                let jobs: Vec<(String, disc_library::radio_podcast::RadioRecordConfig)> = self
                    .radio_selected_urls
                    .iter()
                    .map(|(u, name)| {
                        let mut cfg = disc_library::radio_podcast::RadioRecordConfig::new(root.clone());
                        cfg.station_name = Some(name.clone());
                        (u.clone(), cfg)
                    })
                    .collect();
                let wl = std::sync::Arc::new(std::sync::Mutex::new(self.radio_wishlist.clone()));
                let count = jobs.len();
                self.radio_session =
                    Some(disc_library::radio_podcast::MultiStationSession::start(jobs, Some(wl)));
                self.radio_note = format!("Recording {count} station(s) concurrently.");
            }
            "multi_stop" => {
                if let Some(session) = self.radio_session.take() {
                    session.stop_all();
                    let _ = session.join_all();
                    self.refresh_radio_studio_state();
                    self.radio_note = "Stopped multi-station recording.".into();
                }
                if let Some(stop) = &self.radio_schedule_stop {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            "wish_add" => {
                if self.radio_wish_artist.trim().is_empty() && self.radio_wish_title.trim().is_empty() {
                    return Err("Enter an artist or track title for the wishlist.".into());
                }
                self.radio_wishlist
                    .add(&self.radio_wish_artist, &self.radio_wish_title, "");
                self.radio_wishlist.save_to_library(&root)?;
                self.radio_wish_artist.clear();
                self.radio_wish_title.clear();
                self.radio_note = "Added track to wishlist.".into();
            }
            "sched_rec" => {
                self.radio_sched_rec = (self.radio_sched_rec + 1) % 4;
            }
            "sched_add" => {
                let u = self.radio_sched_url.trim().to_owned();
                if u.is_empty() {
                    return Err("Enter a station URL to schedule.".into());
                }
                let dur: u64 = self.radio_sched_dur.trim().parse().unwrap_or(1800).max(10);
                let rec = match self.radio_sched_rec {
                    1 => disc_library::radio_podcast::ScheduleRecurrence::Daily,
                    2 => disc_library::radio_podcast::ScheduleRecurrence::Weekly,
                    3 => disc_library::radio_podcast::ScheduleRecurrence::Weekdays,
                    _ => disc_library::radio_podcast::ScheduleRecurrence::Once,
                };
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                self.radio_schedule
                    .add(&u, &u, now.saturating_add(60), dur, rec, true);
                self.radio_schedule.save_to_library(&root)?;
                self.radio_schedule_checked = None;
                self.radio_sched_url.clear();
                self.radio_note = "Saved scheduled recording.".into();
            }
            "pod_sub" => {
                let u = self.radio_pod_url.trim().to_owned();
                if u.is_empty() {
                    return Err("Enter a podcast feed URL.".into());
                }
                self.radio_podcasts.subscribe(&u, None, Some(10));
                self.radio_podcasts.save_to_library(&root)?;
                self.radio_pod_url.clear();
                self.radio_note = "Subscribed to podcast feed.".into();
            }
            "pod_sync" => {
                let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let res = self.radio_podcasts.sync_all(&root, stop);
                let ok_count = res.iter().filter(|(_, r)| r.is_ok()).count();
                self.radio_note = format!("Synced {ok_count}/{} podcast feed(s).", res.len());
            }
            _ => {
                if let Some(t) = action.strip_prefix("tab:") {
                    if let Ok(idx) = t.parse::<usize>() {
                        self.radio_tab = idx.min(4);
                        self.radio_scroll = 0;
                        self.radio_editing.clear();
                    }
                } else if let Some(field) = action.strip_prefix("edit:") {
                    self.radio_editing = field.to_owned();
                } else if let Some(id) = action.strip_prefix("fav:") {
                    self.radio_catalog.toggle_favorite(id);
                    self.radio_catalog.save_to_library(&root)?;
                } else if let Some(id) = action.strip_prefix("queue:") {
                    if let Some(st) = self.radio_catalog.stations.iter().find(|s| s.id == id) {
                        if let Some(pos) = self
                            .radio_selected_urls
                            .iter()
                            .position(|(u, _)| u == &st.stream_url)
                        {
                            self.radio_selected_urls.remove(pos);
                        } else {
                            self.radio_selected_urls
                                .push((st.stream_url.clone(), st.name.clone()));
                        }
                    }
                } else if let Some(idx_s) = action.strip_prefix("unqueue:") {
                    if let Ok(idx) = idx_s.parse::<usize>() {
                        if idx < self.radio_selected_urls.len() {
                            self.radio_selected_urls.remove(idx);
                        }
                    }
                } else if let Some(idx_s) = action.strip_prefix("stop_one:") {
                    if let Ok(idx) = idx_s.parse::<usize>() {
                        if let Some(ref session) = self.radio_session {
                            session.stop_station(idx);
                        }
                    }
                } else if let Some(id) = action.strip_prefix("wish_del:") {
                    self.radio_wishlist.remove(id);
                    self.radio_wishlist.save_to_library(&root)?;
                } else if let Some(id) = action.strip_prefix("sched_del:") {
                    self.radio_schedule.remove(id);
                    self.radio_schedule.save_to_library(&root)?;
                } else if let Some(idx_s) = action.strip_prefix("pod_unsub:") {
                    if let Ok(idx) = idx_s.parse::<usize>() {
                        if let Some(sub) = self.radio_podcasts.subscriptions.get(idx).cloned() {
                            self.radio_podcasts.unsubscribe(&sub.feed_url);
                            self.radio_podcasts.save_to_library(&root)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
