// Professional section panels and actions for all 21 hidden settings (DL-103).
// Included inside ui.rs; matches the existing dark-slate PANEL/FIELD/CYAN/AMBER UI style.
impl App {
    fn draw_adv_row(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        s: i32,
        label: &str,
        value: &str,
        badge: Option<String>,
        btn_key: &str,
        btn_label: &str,
        tip: &[String],
        tips: &mut Vec<(i32, i32, i32, i32, Vec<String>)>,
    ) {
        c.panel(x, y, s, 46, 8, FIELD, if badge.is_some() { AMBER } else { LINE });
        tips.push((x, y, s - 116, 46, tip.to_vec()));
        c.txt(x + 12, y + 5, s - 130, label, 13, true, WHITE);
        let disp: String = if value.is_empty() {
            "Default".to_owned()
        } else {
            value.chars().take(54).collect()
        };
        if let Some(b) = badge {
            c.txt(x + 12, y + 24, (s - 130) / 2, &disp, 12, false, SOFT);
            c.txt(
                x + 12 + (s - 130) / 2,
                y + 24,
                (s - 130) / 2,
                &b,
                12,
                true,
                AMBER,
            );
        } else {
            c.txt(x + 12, y + 24, s - 130, &disp, 12, false, CYAN);
        }
        if !btn_key.is_empty() {
            self.btn(c, x + s - 110, y + 7, 102, 32, btn_key, btn_label, 0);
        }
    }

    fn draw_adv_toggle_row(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        s: i32,
        label: &str,
        effective: bool,
        badge: Option<String>,
        key: &str,
        tip: &[String],
        tips: &mut Vec<(i32, i32, i32, i32, Vec<String>)>,
    ) {
        c.panel(x, y, s, 42, 8, FIELD, if badge.is_some() { AMBER } else { LINE });
        tips.push((x, y, s - 74, 42, tip.to_vec()));
        c.txt(x + 12, y + 11, s - 280, label, 13, true, WHITE);
        if let Some(b) = badge {
            c.txt(x + s - 268, y + 12, 195, &b, 12, true, AMBER);
        }
        let state = if effective { "On" } else { "Off" };
        self.btn(
            c,
            x + s - 68,
            y + 6,
            60,
            30,
            key,
            state,
            if effective { 2 } else { 0 },
        );
    }

    fn draw_advanced(&mut self, c: &mut Canvas, w: i32, h: i32) {
        // The Professional panel covers the page and any dialog under it. Drop their hit regions so
        // a click on a Professional control cannot land on a hidden control registered earlier.
        self.hits.clear();
        c.panel(0, 0, w, h, 0, 0x09111c, 0x09111c);
        let width = 760;
        let ht = match self.page {
            #[cfg(target_os = "linux")]
            Page::Main | Page::Settings => 790,
            #[cfg(not(target_os = "linux"))]
            Page::Main | Page::Settings => 738,
            Page::Connections => 636,
            Page::Details => 260,
            Page::Library => 430,
            _ => 320,
        };
        let l = (w - width) / 2;
        // A panel taller than the window anchors at the top instead of clipping its heading.
        let t = ((h - ht) / 2).max(0);
        let x = l + 24;
        let s = width - 48;
        c.panel(l, t, width, ht, 16, PANEL, 0x2c4259);
        let heading = match self.page {
            Page::Main | Page::Settings => "Professional Mode  —  Data, Engines, Processing & Actions",
            Page::Connections => "Professional Mode  —  Providers, Node & Headless Server",
            Page::Details => "Professional Mode  —  Recovery",
            Page::Library => "Professional Mode  —  Titles & Library Scan",
            _ => "Professional Mode",
        };
        c.txt(x, t + 18, s - 110, heading, 19, true, WHITE);
        self.btn(c, x + s - 96, t + 14, 96, 32, "adv:close", "Done", 1);
        c.line(x, t + 56, x + s, t + 56, 1., LINE);

        let ex = self.edit.extra.clone();
        let hdir = home();
        let mut y = t + 66;
        let mut tips: Vec<(i32, i32, i32, i32, Vec<String>)> = Vec::new();

        match self.page {
            // The Settings tab hosts the same hidden-settings panel as the main page.
            Page::Main | Page::Settings => {
                // Row 50: Data folder
                let r50 = crate::overrides::resolve_data_dir(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_DATA_DIR,
                    &r50.value.display().to_string(),
                    r50.source.badge(),
                    "adv:data_dir", "Choose…",
                &crate::overrides::tooltip_lines("DISC_LIBRARY_DATA", &r50.source),
                &mut tips,
                );
                y += 52;
                // Row 51: FFmpeg path
                let r51 = crate::overrides::resolve_engine("DISC_FFMPEG", &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_VIDEO_ENGINE,
                    &r51.value,
                    r51.source.badge(),
                    "adv:ffmpeg_path", "Choose…",
                &crate::overrides::tooltip_lines("DISC_VIDEO_ENGINE, DVD engines.txt", &r51.source),
                &mut tips,
                );
                y += 52;
                // Row 52: VLC path
                let r52 = crate::overrides::resolve_engine("DISC_VLC", &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_PLAYBACK_ENGINE,
                    &r52.value,
                    r52.source.badge(),
                    "adv:vlc_path", "Choose…",
                &crate::overrides::tooltip_lines("DISC_PLAYBACK_ENGINE, DVD engines.txt", &r52.source),
                &mut tips,
                );
                y += 52;
                #[cfg(target_os = "linux")]
                {
                    // Mount roots (Linux builds only)
                    #[cfg(target_os = "linux")]
                    let r59 = crate::overrides::resolve_mount_roots(&ex);
                    self.draw_adv_row(
                        c, x, y, s,
                        crate::overrides::LBL_MOUNT_ROOTS,
                        if r59.value.is_empty() { "Auto" } else { &r59.value },
                        r59.source.badge(),
                        "adv:mount_roots", "Add root…",
                    &crate::overrides::tooltip_lines("DISC_MOUNTS", &r59.source),
                    &mut tips,
                    );
                    y += 52;
                }
                // Row 56: Sequential processing
                let r56 = crate::overrides::resolve_sequential(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    crate::overrides::LBL_SEQUENTIAL,
                    r56.value,
                    r56.source.badge(),
                    "adv:sequential",
                &crate::overrides::tooltip_lines("DISC_SEQUENTIAL", &r56.source),
                &mut tips,
                );
                y += 48;
                // Row 57: Force software encoder
                let r57 = crate::overrides::resolve_force_software(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    crate::overrides::LBL_FORCE_SOFTWARE,
                    r57.value,
                    r57.source.badge(),
                    "adv:force_software",
                &crate::overrides::tooltip_lines("DISC_SOFTWARE, --cpu", &r57.source),
                &mut tips,
                );
                y += 48;
                // Row 58: Menu navigation Up presses
                let r58 = crate::overrides::resolve_play_up(&ex);
                let up_txt = r58.value.map(|n| n.to_string()).unwrap_or_else(|| "Auto (map-based)".into());
                c.panel(x, y, s, 44, 8, FIELD, if r58.is_overridden() { AMBER } else { LINE });
                tips.push((x, y, s - 204, 44, crate::overrides::tooltip_lines("DISC_PLAY_UP", &r58.source)));
                c.txt(x + 12, y + 6, s - 220, crate::overrides::LBL_PLAY_UP, 13, true, WHITE);
                if let Some(b) = r58.source.badge() {
                    c.txt(x + 12, y + 24, 150, &up_txt, 12, false, SOFT);
                    c.txt(x + 170, y + 24, 240, &b, 12, true, AMBER);
                } else {
                    c.txt(x + 12, y + 24, 260, &up_txt, 12, false, CYAN);
                }
                self.btn(c, x + s - 196, y + 6, 46, 32, "adv:play_up_dec", "-", 0);
                self.btn(c, x + s - 144, y + 6, 46, 32, "adv:play_up_inc", "+", 0);
                self.btn(c, x + s - 92, y + 6, 84, 32, "adv:play_up_auto", "Auto", 0);
                y += 52;
                // Row 65: --import action
                let r65 = crate::overrides::resolve_import_source(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_IMPORT,
                    if r65.value.is_empty() { "Choose source then Run" } else { &r65.value },
                    r65.source.badge(),
                    "adv:import_run", "Run import",
                &crate::overrides::tooltip_lines("--import", &r65.source),
                &mut tips,
                );
                y += 52;
                // Row 66: --queen-dvd action
                let r66 = crate::overrides::resolve_queen_dvd_source(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_GUIDED_DVD,
                    if r66.value.is_empty() { "Uses mounted DVD & settings" } else { &r66.value },
                    r66.source.badge(),
                    "adv:queen_dvd_run", "Run DVD",
                &crate::overrides::tooltip_lines("--guided-dvd", &r66.source),
                &mut tips,
                );
                y += 54;
                // Row 68: Upscale AI backend command
                let r68 = crate::overrides::resolve_upscale_ai_backend(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_UPSCALE_AI_BACKEND,
                    &r68.value,
                    r68.source.badge(),
                    "adv:upscale_ai_backend", "Choose…",
                &crate::overrides::tooltip_lines("DISC_UPSCALE_AI_BACKEND", &r68.source),
                &mut tips,
                );
                y += 52;
                // Row 69: Noise reduction before upscaling
                let r69 = crate::overrides::resolve_upscale_denoise(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    crate::overrides::LBL_UPSCALE_DENOISE,
                    r69.value,
                    r69.source.badge(),
                    "adv:upscale_denoise",
                &crate::overrides::tooltip_lines("DISC_UPSCALE_DENOISE", &r69.source),
                &mut tips,
                );
                y += 48;
                // Row 70: Sharpening after upscaling
                let r70 = crate::overrides::resolve_upscale_sharpen(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    crate::overrides::LBL_UPSCALE_SHARPEN,
                    r70.value,
                    r70.source.badge(),
                    "adv:upscale_sharpen",
                &crate::overrides::tooltip_lines("DISC_UPSCALE_SHARPEN", &r70.source),
                &mut tips,
                );
                y += 54;
                c.txt(x, y + 8, s - 160, "Precedence: CLI > env > config > GUI. Click Apply on Settings to save.", 12, false, SOFT);
                self.btn(c, x + s - 130, y, 130, 34, "apply", "Save & Apply", 1);
            }
            Page::Connections => {
                // Row 54: Planner runner & home
                let r54a = crate::overrides::resolve_planner_runner(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_PLANNER_RUNNER,
                    &r54a.value,
                    r54a.source.badge(),
                    "adv:planner_runner", "Choose…",
                &crate::overrides::tooltip_lines("DISC_PLANNER", &r54a.source),
                &mut tips,
                );
                y += 52;
                let r54b = crate::overrides::resolve_planner_home(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_PLANNER_HOME,
                    &r54b.value,
                    r54b.source.badge(),
                    "adv:planner_home", "Choose…",
                &crate::overrides::tooltip_lines("DISC_PLANNER_HOME", &r54b.source),
                &mut tips,
                );
                y += 52;
                // Row 55: Planner peer file
                let r55 = crate::overrides::resolve_planner_peer(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_PLANNER_PEER,
                    if r55.value.is_empty() { "Absent (local)" } else { &r55.value },
                    r55.source.badge(),
                    "adv:planner_peer", "Choose…",
                &crate::overrides::tooltip_lines("DISC_PLANNER_PEER, planner.peer", &r55.source),
                &mut tips,
                );
                y += 52;
                // Row 53: FFprobe path (node)
                let r53 = crate::overrides::resolve_engine("DISC_FFPROBE", &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_MEDIA_PROBE,
                    &r53.value,
                    r53.source.badge(),
                    "adv:ffprobe_path", "Choose…",
                &crate::overrides::tooltip_lines("DISC_MEDIA_PROBE, DVD engines.txt", &r53.source),
                &mut tips,
                );
                y += 52;
                // Row 63: Node home / weights / bind IP / advertise
                let r63h = crate::overrides::resolve_node_home(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_NODE_HOME,
                    &r63h.value,
                    r63h.source.badge(),
                    "adv:node_home", "Choose…",
                &crate::overrides::tooltip_lines("DISC_NODE_HOME", &r63h.source),
                &mut tips,
                );
                y += 52;
                let r63w = crate::overrides::resolve_node_weights(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_NODE_WEIGHTS,
                    &r63w.value,
                    r63w.source.badge(),
                    "adv:node_weights", "Choose…",
                &crate::overrides::tooltip_lines("DISC_WEIGHTS", &r63w.source),
                &mut tips,
                );
                y += 52;
                let r63i = crate::overrides::resolve_node_ip(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_NODE_IP,
                    if r63i.value.is_empty() { "Loopback" } else { &r63i.value },
                    r63i.source.badge(),
                    "adv:node_ip_toggle", "Cycle IP",
                &crate::overrides::tooltip_lines("DISC_NODE_IP", &r63i.source),
                &mut tips,
                );
                y += 52;
                let r63a = crate::overrides::resolve_node_advertise(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    crate::overrides::LBL_NODE_ADVERTISE,
                    r63a.value,
                    r63a.source.badge(),
                    "adv:node_advertise",
                &crate::overrides::tooltip_lines("DISC_ADVERTISE", &r63a.source),
                &mut tips,
                );
                y += 48;
                // Row 64: Headless MCP server port
                let r64 = crate::overrides::resolve_serve_port(&ex);
                let port_txt = r64.value.map(|p| p.to_string()).unwrap_or_else(|| "Auto (18767)".into());
                c.panel(x, y, s, 46, 8, FIELD, if r64.is_overridden() { AMBER } else { LINE });
                tips.push((x, y, s - 258, 46, crate::overrides::tooltip_lines("DISC_SERVE_PORT, --serve [port]", &r64.source)));
                c.txt(x + 12, y + 6, s - 280, crate::overrides::LBL_SERVE_PORT, 13, true, WHITE);
                if let Some(b) = r64.source.badge() {
                    c.txt(x + 12, y + 25, 130, &port_txt, 12, false, SOFT);
                    c.txt(x + 150, y + 25, 220, &b, 12, true, AMBER);
                } else {
                    c.txt(x + 12, y + 25, 260, &port_txt, 12, false, CYAN);
                }
                self.btn(c, x + s - 250, y + 7, 42, 32, "adv:serve_port_dec", "-", 0);
                self.btn(c, x + s - 202, y + 7, 42, 32, "adv:serve_port_inc", "+", 0);
                self.btn(c, x + s - 154, y + 7, 62, 32, "adv:serve_port_auto", "Auto", 0);
                self.btn(c, x + s - 86, y + 7, 78, 32, "adv:serve_start", if self.serve.is_some() { "Stop" } else { "Serve" }, if self.serve.is_some() { 2 } else { 1 });
            }
            Page::Details => {
                // Row 60: Scene search service peer
                let r60 = crate::overrides::resolve_search_peer(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_SEARCH_PEER,
                    if r60.value.is_empty() { "Absent (skip)" } else { &r60.value },
                    r60.source.badge(),
                    "adv:search_peer", "Choose…",
                &crate::overrides::tooltip_lines("DISC_SEARCH_PEER, search.peer", &r60.source),
                &mut tips,
                );
                y += 66;
                c.txt(x, y + 8, s - 160, "Precedence: CLI > env > config > GUI.", 12, false, SOFT);
                self.btn(c, x + s - 130, y, 130, 34, "apply", "Save & Apply", 1);
            }
            Page::Library => {
                // Row 61: Custom title map
                let r61 = crate::overrides::resolve_titles_tsv(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_TITLES,
                    &r61.value.display().to_string(),
                    r61.source.badge(),
                    "adv:titles_tsv", "Choose…",
                &crate::overrides::tooltip_lines("DISC_TITLES_TSV, titles.tsv", &r61.source),
                &mut tips,
                );
                y += 56;
                // Row 62: Bundled catalog / specials overrides
                let r62a = crate::overrides::resolve_catalog_overrides(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_CATALOG,
                    if r62a.value.is_empty() { "Bundled" } else { &r62a.value },
                    r62a.source.badge(),
                    "adv:catalog_overrides", "Choose…",
                &crate::overrides::tooltip_lines("DISC_CATALOG_TSV, catalog.tsv", &r62a.source),
                &mut tips,
                );
                y += 56;
                let r62b = crate::overrides::resolve_specials_overrides(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    crate::overrides::LBL_SPECIALS,
                    if r62b.value.is_empty() { "Bundled" } else { &r62b.value },
                    r62b.source.badge(),
                    "adv:specials_overrides", "Choose…",
                &crate::overrides::tooltip_lines("DISC_SPECIALS_TSV, specials.tsv", &r62b.source),
                &mut tips,
                );
                y += 56;
                // Row 67: --library-scan [--queen]
                let r67 = crate::overrides::resolve_library_scan_queen(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    crate::overrides::LBL_LIBRARY_SCAN,
                    r67.value,
                    r67.source.badge(),
                    "adv:library_scan_queen",
                &crate::overrides::tooltip_lines("DISC_LIBRARY_SCAN_PLANNER, --library-scan --guided", &r67.source),
                &mut tips,
                );
                y += 54;
                self.btn(c, x, y, 220, 36, "adv:library_scan_run", "Run library scan", 1);
                self.btn(c, x + s - 130, y, 130, 36, "apply", "Save & Apply", 0);
            }
            _ => {}
        }
        self.draw_adv_tooltip(c, w, h, &tips);
    }

    fn draw_adv_tooltip(&mut self, c: &mut Canvas, w: i32, h: i32, tips: &[(i32, i32, i32, i32, Vec<String>)]) {
        for (tx, ty, tw, th, _) in tips {
            self.hit(c, *tx, *ty, *tw, *th, "adv:tip");
        }
        let (hx, hy) = self.hover;
        let Some((_, ry, _, rh, lines)) = tips
            .iter()
            .find(|(tx, ty, tw, th, _)| hx >= *tx && hx < tx + tw && hy >= *ty && hy < ty + th)
        else {
            return;
        };
        let tw = lines.iter().map(|l| l.chars().count() as i32 * 7 + 24).max().unwrap_or(120).min(w - 16);
        let th = lines.len() as i32 * 20 + 12;
        let tx = hx.clamp(8, (w - tw - 8).max(8));
        let mut ty = ry + rh + 6;
        if ty + th > h - 8 {
            ty = ry - th - 6;
        }
        c.panel(tx, ty, tw, th, 8, 0x142539, CYAN);
        for (i, line) in lines.iter().enumerate() {
            let color = if i == 0 { WHITE } else { AMBER };
            c.txt(tx + 12, ty + 6 + i as i32 * 20, tw - 20, line, 12, i > 0, color);
        }
    }

    fn commit_accelerator_edit(&mut self) -> R<()> {
        let Some((field, draft)) = self.accelerator_editing.as_ref() else { return Ok(()); };
        let value = draft.trim();
        match *field {
            "tile" => {
                let number = value.parse::<usize>().map_err(|_| "Tile size must be a positive whole number")?;
                if number == 0 || number > i64::MAX as usize { return Err("Tile size exceeds the supported range".into()); }
                self.edit.extra.accelerator_tile = number;
                self.edit.extra.clear_invalid_policy_row("adv.accelerator_tile");
            }
            "halo" => {
                let number = value.parse::<usize>().map_err(|_| "Tile halo must be a whole number")?;
                if number > i64::MAX as usize { return Err("Tile halo exceeds the supported range".into()); }
                self.edit.extra.accelerator_halo = number;
                self.edit.extra.clear_invalid_policy_row("adv.accelerator_halo");
            }
            "budget" => {
                let number = value.parse::<f64>().map_err(|_| "Frame budget must be a positive number of milliseconds")?;
                if !number.is_finite() || number <= 0.0 { return Err("Frame budget must be finite and positive".into()); }
                self.edit.extra.accelerator_budget_ms = number;
                self.edit.extra.clear_invalid_policy_row("adv.accelerator_budget_ms");
            }
            _ => unreachable!(),
        }
        self.accelerator_editing = None;
        self.all = false;
        self.status = "Picture accelerator value changed. Press Apply to save.".into();
        Ok(())
    }

    fn handle_advanced_action(&mut self, key: &str) -> Option<R<()>> {
        if let Some(field) = key.strip_suffix(":edit").filter(|field| matches!(*field, "tile" | "halo" | "budget")) {
            if self.locked(key) { return Some(Err("Settings unlock when all jobs finish or stop.".into())); }
            if self.accelerator_editing.as_ref().is_some_and(|(active, _)| *active == field) {
                return Some(self.commit_accelerator_edit());
            }
            if let Err(error) = self.commit_accelerator_edit() { return Some(Err(error)); }
            let current = match field {
                "tile" => self.edit.extra.accelerator_tile.to_string(),
                "halo" => self.edit.extra.accelerator_halo.to_string(),
                _ => self.edit.extra.accelerator_budget_ms.to_string(),
            };
            self.accelerator_editing = Some((match field { "tile" => "tile", "halo" => "halo", _ => "budget" }, current));
            self.all = true;
            self.status = format!("Editing {field}. Type a value, then press Enter or Apply.");
            return Some(Ok(()));
        }
        if let Some(mode) = key.strip_prefix("grain:") {
            if self.locked(key) { return Some(Err("Settings unlock when all jobs finish or stop.".into())); }
            if !matches!(mode, "off" | "remove" | "preserve" | "synthesize") { return Some(Err("Unknown grain mode".into())); }
            self.edit.extra.denoise_grain_mode = mode.into();
            self.edit.extra.clear_invalid_policy_row("adv.denoise_grain_mode");
            return Some(Ok(()));
        }
        if let Some(mode) = key.strip_prefix("upscale_mode:") {
            if self.locked(key) { return Some(Err("Settings unlock when all jobs finish or stop.".into())); }
            if !matches!(mode, "auto" | "fast" | "temporal_ai" | "deep_ai") {
                return Some(Err("Unknown AI enhancement level".into()));
            }
            self.edit.extra.upscale_mode = mode.into();
            let _ = self.studio_settings.set_user(
                "upscale.mode",
                crate::settings_registry::SettingValue::Text(mode.to_owned()),
            );
            return Some(Ok(()));
        }
        if matches!(key, "tile:less" | "tile:more" | "halo:less" | "halo:more" | "budget:less" | "budget:more") {
            if self.locked(key) { return Some(Err("Settings unlock when all jobs finish or stop.".into())); }
            if let Err(error) = self.commit_accelerator_edit() { return Some(Err(error)); }
            match key {
                "tile:less" => self.edit.extra.accelerator_tile = (self.edit.extra.accelerator_tile / 2).max(1),
                "tile:more" => {
                    let Some(next) = self.edit.extra.accelerator_tile.checked_mul(2) else {
                        return Some(Err("Tile size exceeds the supported integer range".into()));
                    };
                    if next > i64::MAX as usize { return Some(Err("Tile size exceeds the supported integer range".into())); }
                    self.edit.extra.accelerator_tile = next;
                }
                "halo:less" => self.edit.extra.accelerator_halo = self.edit.extra.accelerator_halo.saturating_sub(1),
                "halo:more" => {
                    let Some(next) = self.edit.extra.accelerator_halo.checked_add(1) else {
                        return Some(Err("Tile halo exceeds the supported integer range".into()));
                    };
                    if next > i64::MAX as usize { return Some(Err("Tile halo exceeds the supported integer range".into())); }
                    self.edit.extra.accelerator_halo = next;
                }
                "budget:less" => {
                    let current = self.edit.extra.accelerator_budget_ms;
                    let next = if current > 1.0 { current - 1.0 } else { current / 2.0 };
                    if next == 0.0 { return Some(Err("Frame budget cannot be reduced further".into())); }
                    self.edit.extra.accelerator_budget_ms = next;
                }
                "budget:more" => {
                    let current = self.edit.extra.accelerator_budget_ms;
                    let next = if current < 1.0 { (current * 2.0).min(1.0) } else { current + 1.0 };
                    if !next.is_finite() { return Some(Err("Frame budget exceeds the supported range".into())); }
                    self.edit.extra.accelerator_budget_ms = next;
                }
                _ => unreachable!(),
            }
            let policy_key = if key.starts_with("tile:") { "adv.accelerator_tile" }
                else if key.starts_with("halo:") { "adv.accelerator_halo" }
                else { "adv.accelerator_budget_ms" };
            self.edit.extra.clear_invalid_policy_row(policy_key);
            return Some(Ok(()));
        }
        if let Some(selection) = key.strip_prefix("accel:") {
            if self.locked(key) {
                return Some(Err("Settings unlock when all jobs finish or stop.".into()));
            }
            let mut choices: Vec<String> = crate::dazzle_catalog_widgets::accelerator_choices().iter().map(|v| (*v).to_owned()).collect();
            for device in crate::accelerator::cached_devices() {
                if device["available"] == true {
                    if let Some(id) = device["id"].as_str() {
                        if !choices.iter().any(|value| value == id) { choices.push(id.to_owned()); }
                    }
                }
            }
            if !choices.contains(&self.edit.extra.accelerator) { choices.push(self.edit.extra.accelerator.clone()); }
            let selection = if matches!(selection, "previous" | "next") {
                let index = choices.iter().position(|value| value == &self.edit.extra.accelerator).unwrap_or(0);
                let next = if selection == "previous" { (index + choices.len() - 1) % choices.len() } else { (index + 1) % choices.len() };
                choices[next].as_str()
            } else { selection };
            if !choices.iter().any(|value| value == selection) {
                return Some(Err("Unknown accelerator selection".into()));
            }
            self.edit.extra.accelerator = selection.into();
            self.edit.extra.clear_invalid_policy_row("adv.accelerator");
            self.status = "Picture accelerator selected. Press Apply to save.".into();
            return Some(Ok(()));
        }
        match key {
            "adv:tip" => Some(Ok(())),
            "adv:open" => {
                self.adv_open = !self.adv_open;
                Some(Ok(()))
            }
            "adv:close" => {
                self.adv_open = false;
                Some(Ok(()))
            }
            "adv:data_dir" => {
                if let Some(p) = pick(self.win, true, "Choose folder").map(|p| p.display().to_string()) {
                    self.edit.extra.data_dir = p;
                    self.status = "Data folder updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:ffmpeg_path" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.ffmpeg_path = p;
                    self.status = "Video engine path updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:vlc_path" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.vlc_path = p;
                    self.status = "Playback engine path updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:ffprobe_path" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.ffprobe_path = p;
                    self.status = "Media probe path updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:planner_runner" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.planner_runner = p;
                    self.status = "Planner runner updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:planner_home" => {
                if let Some(p) = pick(self.win, true, "Choose folder").map(|p| p.display().to_string()) {
                    self.edit.extra.planner_home = p;
                    self.status = "Planner home updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:planner_peer" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.planner_peer = p;
                    self.status = "Planner peer updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:sequential" => {
                self.edit.extra.sequential = !self.edit.extra.sequential;
                Some(Ok(()))
            }
            "adv:force_software" => {
                self.edit.extra.force_software = !self.edit.extra.force_software;
                Some(Ok(()))
            }
            "adv:play_up_dec" => {
                self.edit.extra.play_up = Some(self.edit.extra.play_up.unwrap_or(1).saturating_sub(1));
                Some(Ok(()))
            }
            "adv:play_up_inc" => {
                self.edit.extra.play_up = Some(self.edit.extra.play_up.unwrap_or(0).saturating_add(1).min(20));
                Some(Ok(()))
            }
            "adv:play_up_auto" => {
                self.edit.extra.play_up = None;
                Some(Ok(()))
            }
            "adv:mount_roots" => {
                if let Some(p) = pick(self.win, true, "Choose folder").map(|p| p.display().to_string()) {
                    if self.edit.extra.mount_roots.is_empty() {
                        self.edit.extra.mount_roots = p;
                    } else {
                        let sep = if cfg!(windows) { ";" } else { ":" };
                        self.edit.extra.mount_roots = format!("{}{sep}{p}", self.edit.extra.mount_roots);
                    }
                }
                Some(Ok(()))
            }
            "adv:search_peer" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.search_peer = p;
                }
                Some(Ok(()))
            }
            "adv:titles_tsv" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.titles_tsv = p;
                }
                Some(Ok(()))
            }
            "adv:catalog_overrides" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.catalog_overrides = p;
                }
                Some(Ok(()))
            }
            "adv:specials_overrides" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.specials_overrides = p;
                }
                Some(Ok(()))
            }
            "adv:node_home" => {
                if let Some(p) = pick(self.win, true, "Choose folder").map(|p| p.display().to_string()) {
                    self.edit.extra.node_home = p;
                }
                Some(Ok(()))
            }
            "adv:node_weights" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.node_weights = p;
                }
                Some(Ok(()))
            }
            "adv:node_ip_toggle" => {
                self.edit.extra.node_ip = match self.edit.extra.node_ip.as_str() {
                    "" => "127.0.0.1".into(),
                    "127.0.0.1" => "0.0.0.0".into(),
                    _ => String::new(),
                };
                Some(Ok(()))
            }
            "adv:node_advertise" => {
                self.edit.extra.node_advertise = !self.edit.extra.node_advertise;
                Some(Ok(()))
            }
            "adv:serve_port_dec" => {
                let p = self.edit.extra.serve_port.unwrap_or(crate::serve_controls::SERVE_PORT).saturating_sub(1).max(1024);
                let _ = self.serve_controls.set_port(p);
                self.edit.extra.serve_port = Some(p);
                Some(Ok(()))
            }
            "adv:serve_port_inc" => {
                let p = self.edit.extra.serve_port.unwrap_or(crate::serve_controls::SERVE_PORT).saturating_add(1);
                let _ = self.serve_controls.set_port(p);
                self.edit.extra.serve_port = Some(p);
                Some(Ok(()))
            }
            "adv:serve_port_auto" => {
                let _ = self.serve_controls.set_port(crate::serve_controls::SERVE_PORT);
                self.edit.extra.serve_port = None;
                Some(Ok(()))
            }
            "adv:serve_start" => {
                if let Some((state, _)) = self.serve.take() {
                    let address = state.address();
                    drop(state);
                    self.status = format!("Headless server stopped ({address}).");
                    return Some(Ok(()));
                }
                let port = crate::overrides::resolve_serve_port(&self.edit.extra)
                    .value
                    .unwrap_or(18767);
                self.status = match bridge::State::start_headless(Some(port)) {
                    Ok(started) => {
                        let address = started.0.address();
                        self.serve = Some(started);
                        format!("Headless server serving on {address}.")
                    }
                    Err(e) => format!("Headless server on port {port} did not start: {e}"),
                };
                Some(Ok(()))
            }
            "adv:import_run" => {
                if let Some(src) = pick(self.win, true, "Choose folder").map(|p| p.display().to_string()) {
                    self.edit.extra.import_source = src.clone();
                    let dest = self.cfg.dest.clone();
                    if !dest.is_empty() {
                        let args = vec!["disc-library".into(), "--import".into(), src, dest];
                        match crate::command::cli(&args) {
                            Ok(s) => self.status = format!("Import finished: {s}"),
                            Err(e) => self.status = format!("Import: {e}"),
                        }
                    } else {
                        self.status = "Choose a movie folder first.".into();
                    }
                }
                Some(Ok(()))
            }
            "adv:queen_dvd_run" => {
                let src = self.drives.get(self.di).map(|d| d.root.display().to_string()).unwrap_or_default();
                let dest = self.cfg.dest.clone();
                if !src.is_empty() && !dest.is_empty() {
                    self.edit.extra.queen_dvd_source = src.clone();
                    let args = vec!["disc-library".into(), "--queen-dvd".into(), src, dest];
                    match crate::command::cli(&args) {
                        Ok(s) => self.status = format!("DVD saved: {s}"),
                        Err(e) => self.status = format!("DVD run: {e}"),
                    }
                } else {
                    self.status = "Insert a DVD and choose a movie folder first.".into();
                }
                Some(Ok(()))
            }
            "adv:library_scan_queen" => {
                self.edit.extra.library_scan_queen = !self.edit.extra.library_scan_queen;
                Some(Ok(()))
            }
            "adv:library_scan_run" => {
                let use_planner = crate::overrides::resolve_library_scan_queen(&self.edit.extra).value;
                self.adv_open = false;
                Some(self.library_worker(if use_planner { "queen" } else { "scan" }))
            }
            "adv:upscale_ai_backend" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.upscale_ai_backend = p;
                    self.status = "Upscale AI backend updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:upscale_denoise" => {
                self.edit.extra.upscale_denoise = !self.edit.extra.upscale_denoise;
                Some(Ok(()))
            }
            "adv:upscale_sharpen" => {
                self.edit.extra.upscale_sharpen = !self.edit.extra.upscale_sharpen;
                Some(Ok(()))
            }
            _ => None,
        }
    }
}
