// Advanced section panels and actions for all 18 hidden settings (DL-103).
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
    ) {
        c.panel(x, y, s, 46, 8, FIELD, if badge.is_some() { AMBER } else { LINE });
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
    ) {
        c.panel(x, y, s, 42, 8, FIELD, if badge.is_some() { AMBER } else { LINE });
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
        c.panel(0, 0, w, h, 0, 0x09111c, 0x09111c);
        let width = 760;
        let ht = match self.page {
            Page::Main => 636,
            Page::Connections => 636,
            Page::Details => 260,
            Page::Library => 430,
            _ => 320,
        };
        let l = (w - width) / 2;
        let t = (h - ht) / 2;
        let x = l + 24;
        let s = width - 48;
        c.panel(l, t, width, ht, 16, PANEL, 0x2c4259);
        let heading = match self.page {
            Page::Main => "Advanced  —  Data, Engines, Processing & Actions",
            Page::Connections => "Advanced  —  Providers, Node & Headless Server",
            Page::Details => "Advanced  —  Recovery",
            Page::Library => "Advanced  —  Titles & Library Scan",
            _ => "Advanced",
        };
        c.txt(x, t + 18, s - 110, heading, 19, true, WHITE);
        self.btn(c, x + s - 96, t + 14, 96, 32, "adv:close", "Done", 1);
        c.line(x, t + 56, x + s, t + 56, 1., LINE);

        let ex = self.edit.extra.clone();
        let hdir = home();
        let mut y = t + 66;

        match self.page {
            Page::Main => {
                // Row 50: Data folder
                let r50 = crate::overrides::resolve_data_dir(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#50 Data folder override (DISC_LIBRARY_DATA)",
                    &r50.value.display().to_string(),
                    r50.source.badge(),
                    "adv:data_dir", "Choose…",
                );
                y += 52;
                // Row 51: FFmpeg path
                let r51 = crate::overrides::resolve_engine("DISC_FFMPEG", &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#51 FFmpeg path (DISC_FFMPEG / DVD engines.txt)",
                    &r51.value,
                    r51.source.badge(),
                    "adv:ffmpeg_path", "Choose…",
                );
                y += 52;
                // Row 52: VLC path
                let r52 = crate::overrides::resolve_engine("DISC_VLC", &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#52 VLC path (DISC_VLC / DVD engines.txt)",
                    &r52.value,
                    r52.source.badge(),
                    "adv:vlc_path", "Choose…",
                );
                y += 52;
                // Row 59: Mount roots (Linux)
                let r59 = crate::overrides::resolve_mount_roots(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#59 Mount roots — Linux (DISC_MOUNTS)",
                    if r59.value.is_empty() { "Auto" } else { &r59.value },
                    r59.source.badge(),
                    "adv:mount_roots", "Add root…",
                );
                y += 52;
                // Row 56: Sequential processing
                let r56 = crate::overrides::resolve_sequential(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    "#56 Sequential processing (DISC_SEQUENTIAL)",
                    r56.value,
                    r56.source.badge(),
                    "adv:sequential",
                );
                y += 48;
                // Row 57: Force software encoder
                let r57 = crate::overrides::resolve_force_software(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    "#57 Force software encoder (DISC_SOFTWARE / --cpu)",
                    r57.value,
                    r57.source.badge(),
                    "adv:force_software",
                );
                y += 48;
                // Row 58: Menu navigation Up presses
                let r58 = crate::overrides::resolve_play_up(&ex);
                let up_txt = r58.value.map(|n| n.to_string()).unwrap_or_else(|| "Auto (map-based)".into());
                c.panel(x, y, s, 44, 8, FIELD, if r58.is_overridden() { AMBER } else { LINE });
                c.txt(x + 12, y + 6, s - 220, "#58 Menu nav Up presses (DISC_PLAY_UP)", 13, true, WHITE);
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
                    "#65 Import folder/file (--import)",
                    if r65.value.is_empty() { "Choose source then Run" } else { &r65.value },
                    r65.source.badge(),
                    "adv:import_run", "Run import",
                );
                y += 52;
                // Row 66: --queen-dvd action
                let r66 = crate::overrides::resolve_queen_dvd_source(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#66 Guided DVD conversion (--queen-dvd)",
                    if r66.value.is_empty() { "Uses mounted DVD & settings" } else { &r66.value },
                    r66.source.badge(),
                    "adv:queen_dvd_run", "Run DVD",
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
                    "#54 Planner runner (DISC_RLLM)",
                    &r54a.value,
                    r54a.source.badge(),
                    "adv:planner_runner", "Choose…",
                );
                y += 52;
                let r54b = crate::overrides::resolve_planner_home(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#54 Planner home (DISC_RLLM_HOME)",
                    &r54b.value,
                    r54b.source.badge(),
                    "adv:planner_home", "Choose…",
                );
                y += 52;
                // Row 55: Planner peer file
                let r55 = crate::overrides::resolve_planner_peer(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#55 Planner peer file (queen.peer)",
                    if r55.value.is_empty() { "Absent (local)" } else { &r55.value },
                    r55.source.badge(),
                    "adv:planner_peer", "Choose…",
                );
                y += 52;
                // Row 53: FFprobe path (node)
                let r53 = crate::overrides::resolve_engine("DISC_FFPROBE", &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#53 FFprobe path — node (DISC_FFPROBE)",
                    &r53.value,
                    r53.source.badge(),
                    "adv:ffprobe_path", "Choose…",
                );
                y += 52;
                // Row 63: Node home / weights / bind IP / advertise
                let r63h = crate::overrides::resolve_node_home(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#63 Node home (DISC_NODE_HOME)",
                    &r63h.value,
                    r63h.source.badge(),
                    "adv:node_home", "Choose…",
                );
                y += 52;
                let r63w = crate::overrides::resolve_node_weights(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#63 Node weights (DISC_WEIGHTS)",
                    &r63w.value,
                    r63w.source.badge(),
                    "adv:node_weights", "Choose…",
                );
                y += 52;
                let r63i = crate::overrides::resolve_node_ip(&ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#63 Node bind IP (DISC_NODE_IP)",
                    if r63i.value.is_empty() { "Loopback" } else { &r63i.value },
                    r63i.source.badge(),
                    "adv:node_ip_toggle", "Cycle IP",
                );
                y += 52;
                let r63a = crate::overrides::resolve_node_advertise(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    "#63 Node advertise mDNS (DISC_ADVERTISE)",
                    r63a.value,
                    r63a.source.badge(),
                    "adv:node_advertise",
                );
                y += 48;
                // Row 64: Headless MCP server port
                let r64 = crate::overrides::resolve_serve_port(&ex);
                let port_txt = r64.value.map(|p| p.to_string()).unwrap_or_else(|| "Auto (18767)".into());
                c.panel(x, y, s, 46, 8, FIELD, if r64.is_overridden() { AMBER } else { LINE });
                c.txt(x + 12, y + 6, s - 280, "#64 Headless MCP server port (--serve [port])", 13, true, WHITE);
                if let Some(b) = r64.source.badge() {
                    c.txt(x + 12, y + 25, 130, &port_txt, 12, false, SOFT);
                    c.txt(x + 150, y + 25, 220, &b, 12, true, AMBER);
                } else {
                    c.txt(x + 12, y + 25, 260, &port_txt, 12, false, CYAN);
                }
                self.btn(c, x + s - 250, y + 7, 42, 32, "adv:serve_port_dec", "-", 0);
                self.btn(c, x + s - 202, y + 7, 42, 32, "adv:serve_port_inc", "+", 0);
                self.btn(c, x + s - 154, y + 7, 62, 32, "adv:serve_port_auto", "Auto", 0);
                self.btn(c, x + s - 86, y + 7, 78, 32, "adv:serve_start", "Serve", 1);
            }
            Page::Details => {
                // Row 60: Scene search service peer
                let r60 = crate::overrides::resolve_search_peer(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#60 Scene search service peer (search.peer)",
                    if r60.value.is_empty() { "Absent (skip)" } else { &r60.value },
                    r60.source.badge(),
                    "adv:search_peer", "Choose…",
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
                    "#61 Custom title map (titles.tsv)",
                    &r61.value.display().to_string(),
                    r61.source.badge(),
                    "adv:titles_tsv", "Choose…",
                );
                y += 56;
                // Row 62: Bundled catalog / specials overrides
                let r62a = crate::overrides::resolve_catalog_overrides(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#62 Catalog map override (catalog.tsv)",
                    if r62a.value.is_empty() { "Bundled" } else { &r62a.value },
                    r62a.source.badge(),
                    "adv:catalog_overrides", "Choose…",
                );
                y += 56;
                let r62b = crate::overrides::resolve_specials_overrides(&hdir, &ex);
                self.draw_adv_row(
                    c, x, y, s,
                    "#62 Specials map override (specials.tsv)",
                    if r62b.value.is_empty() { "Bundled" } else { &r62b.value },
                    r62b.source.badge(),
                    "adv:specials_overrides", "Choose…",
                );
                y += 56;
                // Row 67: --library-scan [--queen]
                let r67 = crate::overrides::resolve_library_scan_queen(&ex);
                self.draw_adv_toggle_row(
                    c, x, y, s,
                    "#67 Library scan planner suggestions (--library-scan --queen)",
                    r67.value,
                    r67.source.badge(),
                    "adv:library_scan_queen",
                );
                y += 54;
                self.btn(c, x, y, 220, 36, "adv:library_scan_run", "Run library scan", 1);
                self.btn(c, x + s - 130, y, 130, 36, "apply", "Save & Apply", 0);
            }
            _ => {}
        }
    }

    fn handle_advanced_action(&mut self, key: &str) -> Option<R<()>> {
        match key {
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
                    self.status = "FFmpeg path updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:vlc_path" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.vlc_path = p;
                    self.status = "VLC path updated. Click Save & Apply.".into();
                }
                Some(Ok(()))
            }
            "adv:ffprobe_path" => {
                if let Some(p) = pick(self.win, false, "Choose file").map(|p| p.display().to_string()) {
                    self.edit.extra.ffprobe_path = p;
                    self.status = "FFprobe path updated. Click Save & Apply.".into();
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
                let p = self.edit.extra.serve_port.unwrap_or(18767).saturating_sub(1).max(1024);
                self.edit.extra.serve_port = Some(p);
                Some(Ok(()))
            }
            "adv:serve_port_inc" => {
                let p = self.edit.extra.serve_port.unwrap_or(18767).saturating_add(1);
                self.edit.extra.serve_port = Some(p);
                Some(Ok(()))
            }
            "adv:serve_port_auto" => {
                self.edit.extra.serve_port = None;
                Some(Ok(()))
            }
            "adv:serve_start" => {
                let port = crate::overrides::resolve_serve_port(&self.edit.extra).value;
                self.status = format!(
                    "Headless server configured for port {}.",
                    port.map(|p| p.to_string()).unwrap_or_else(|| "auto (18767)".into())
                );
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
            _ => None,
        }
    }
}
