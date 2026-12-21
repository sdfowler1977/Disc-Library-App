impl App {
    /// What the selected capture mode records, in one line.
    fn mode_hint(&self) -> &'static str {
        match self.cap_mode {
            crate::capture::CaptureMode::Window => {
                "Record the selected window or display with system audio."
            }
            crate::capture::CaptureMode::Automatic => {
                "Ready. The engine follows the picture on the focused monitor and stops itself when it ends."
            }
            crate::capture::CaptureMode::Studio => {
                "Ready. The studio composites its scene on the primary display and records the picture."
            }
        }
    }

    fn overlay(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = (*p >> 2) & 0x3f3f3f
        }
        if matches!(self.page,Page::Library|Page::Batch){self.library_panel(c,w,h);return}
        let width = if self.page == Page::Preview { 696 } else { 632 };
        let ht = if self.page == Page::Connections {
            654
        } else if self.page == Page::Preview {
            548
        } else if self.page == Page::Capture {
            540
        } else {
            504
        };
        let l = (w - width) / 2;
        let t = (h - ht) / 2;
        let x = l + 28;
        let s = width - 56;
        c.panel(l, t, width, ht, 20, PANEL, 0x3c536a);
        self.btn(c, l + width - 63, t + 18, 36, 34, "close", "@close", 0);
        c.txt(
            x,
            t + 17,
            s - 66,
            match self.page {
                Page::Details => "Movie details",
                Page::Preview => "Video preview",
                Page::Quality => "Video quality",
                _ => "Connections",
            },
            23,
            true,
            WHITE,
        );
        c.line(x, t + 68, x + s, t + 68, 1., LINE);
        // Page::Capture is a full-page tab (ui_capture_tab.rs), not a dialog.
        if self.page == Page::Quality {
            use crate::quality::{RATE_LABELS,TEXTURE_LABELS,Quality};
            let q=self.edit.quality;
            if self.edit.remote && self.edit.ai!="@paired"{
                c.txt(x,t+98,s,"The exchange workflow sets its own final bitrate and filters.",16,true,WHITE);
                c.txt(x,t+136,s,"Choose Standard, Adaptive or AI DVD to use local quality controls.",15,false,SOFT);
                self.btn(c,x+s-125,t+436,125,42,"close","Back",1);
                return
            }
            c.txt(x,t+86,s,"Video bitrate",17,true,WHITE);
            let h=self.edit.height;
            for (i,label) in RATE_LABELS.iter().enumerate(){
                let b=Quality{rate_id:i,..q}.kbps(h,self.edit.queen) as f32/1000.;
                let name=if h==0{label.to_string()}else{format!("{label}   {b} Mbps")};
                self.btn(c,x+i as i32*195,t+119,186,40,&format!("rate{i}"),&name,if i==q.rate_id{2}else{0});
            }
            let size=if h==0{"Target depends on the source resolution. Higher rates use more space.".into()}else{
                let gb=(q.kbps(h,self.edit.queen) as f32/1000.+if self.edit.queen{0.65}else{0.22})*0.675;
                format!("About {gb:.1} GB for 90 minutes. File size varies with the film.")
            };
            c.txt(x,t+173,s,&size,15,false,SOFT);
            c.line(x,t+213,x+s,t+213,1.,LINE);
            c.txt(x,t+230,s,"Texture cleanup",17,true,WHITE);
            for (i,label) in TEXTURE_LABELS.iter().enumerate(){
                self.btn(c,x+i as i32*195,t+265,186,40,&format!("texture{i}"),label,if i==q.texture_id{2}else{0});
            }
            let (title,desc)=match q.texture_id{
                1=>("For a mix of soft and blocky areas","Smooths compression edges before scaling and limits sharpening."),
                2=>("For grain, speckles and halos","Reduces flicker and block edges. Turns off added sharpening."),
                _=>("Keep the selected enhancement as usual","Change the bitrate alone without applying extra cleanup.")
            };
            c.panel(x,t+324,s,88,10,FIELD,LINE);
            c.txt(x+16,t+338,s-32,title,16,true,CYAN);
            c.txt(x+16,t+369,s-32,desc,14,false,SOFT);
            self.btn(c,x,t+436,150,42,"quality_reset","Use defaults",0);
            self.btn(c,x+s-158,t+436,158,42,"quality_done","Done",1);
            return
        }
        if matches!(self.page, Page::Connections | Page::Details) {
            self.btn(c, x + s - 226, t + 18, 138, 32, "adv:open", "Professional Mode", if self.adv_open { 2 } else { 0 });
        }
        if self.page == Page::Connections {
            let paired = home().join("worker.peer").is_file();
            let watched = self.edit.watch.clone();
            let path = self.edit.ai.clone();
            c.txt(x, t + 78, s, "Recording intake", 16, true, WHITE);
            self.btn(
                c,
                x,
                t + 108,
                s - 92,
                36,
                "watch",
                if self.edit.watch.is_empty() {
                    "Choose a folder for finished recordings"
                } else {
                    watched.as_str()
                },
                2,
            );
            self.btn(c, x + s - 82, t + 108, 82, 36, "unwatch", "Clear", 0);
            c.line(x, t + 158, x + s, t + 158, 1., LINE);
            c.txt(x, t + 169, 220, "AI processing", 17, true, WHITE);
            self.btn(c, x + 236, t + 166, 96, 32, "loadpeer", "Pair file", 0);
            self.btn(
                c,
                x + 342,
                t + 166,
                104,
                32,
                if paired { "testpeer" } else { "" },
                "Test link",
                0,
            );
            self.btn(c, x + 456, t + 166, 120, 32, "unai", "Use local", 0);
            let selected = self.edit.ai == "@paired";
            self.btn(
                c,
                x,
                t + 212,
                272,
                36,
                if paired { "usepeer" } else { "" },
                if paired {
                    "Paired MCP worker"
                } else {
                    "No worker paired"
                },
                if selected { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 282,
                t + 212,
                s - 282,
                36,
                "ai",
                if !selected && !self.edit.ai.is_empty() {
                    path.as_str()
                } else {
                    "Use exchange folder"
                },
                if !selected && !self.edit.ai.is_empty() {
                    2
                } else {
                    0
                },
            );
            for (i, (label, d)) in [("CPU", "cpu"), ("GPU 0", "cuda:0"), ("GPU 1", "cuda:1")]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    x + i as i32 * 110,
                    t + 259,
                    101,
                    34,
                    if selected { d } else { "" },
                    label,
                    if self.edit.device == *d { 2 } else { 0 },
                )
            }
            c.txt(
                x + 332,
                t + 265,
                s - 332,
                "Real-ESRGAN   /   4× model",
                14,
                false,
                SOFT,
            );
            c.txt(x, t + 300, s, &self.peer_status, 14, false, CYAN);
            c.line(x, t + 338, x + s, t + 338, 1., LINE);
            c.txt(x, t + 350, s, "Harness access", 17, true, WHITE);
            self.toggle(c, x, t + 385, 258, "mcp", "MCP server", self.edit.mcp);
            self.toggle(
                c,
                x + 295,
                t + 385,
                s - 295,
                "share",
                "Allow Tailscale",
                self.edit.share,
            );
            self.toggle(
                c,
                x,
                t + 431,
                258,
                "announce",
                "Advertise via mDNS",
                self.edit.advertise,
            );
            self.btn(
                c,
                x + 295,
                t + 431,
                137,
                37,
                if self.cfg.mcp && !self.mcp.key.is_empty() {
                    "token"
                } else {
                    ""
                },
                "Copy token",
                0,
            );
            self.btn(c, x + 442, t + 431, 134, 37, "browse", "Discover", 0);
            c.txt(x, t + 478, s, &self.network, 15, true, CYAN);
            c.txt(
                x,
                t + 510,
                s,
                "Paired clients can read job data, submit media and download results.",
                14,
                false,
                SOFT,
            );
            c.txt(
                x,
                t + 536,
                s,
                "Keep the token private. Discovery announces addresses only.",
                14,
                false,
                SOFT,
            );
            self.btn(c, x, t + 586, 132, 42, "rekey", "Rotate key", 0);
            self.btn(c, x + s - 232, t + 586, 102, 42, "close", "Back", 0);
            self.btn(c, x + s - 120, t + 586, 120, 42, "apply", "Apply", 1);
            return;
        }
        if self.page == Page::Preview {
            c.panel(x, t + 84, 640, 360, 0, 0x03070c, 0x03070c);
            let presented = self.viewport.present(
                c,
                crate::preview_viewport::Rect::new(x, t + 84, 640, 360),
            );
            if !presented.picture {
                c.center(
                    x + 10,
                    t + 231,
                    620,
                    48,
                    if self.prev_error.is_empty() {
                        "Opening video…"
                    } else {
                        &self.prev_error
                    },
                    15,
                    false,
                    SOFT,
                )
            }
            c.txt(
                x,
                t + 472,
                247,
                &format!(
                    "{:.1} s    /    Audio {:.1} dBFS",
                    self.ms as f32 / 1000.,
                    media::PreviewAudio::db(self.preview_audio.peak.load(std::sync::atomic::Ordering::Relaxed))
                ),
                15,
                false,
                SOFT,
            );
            // What the surface shows of the picture: the frames that
            // arrived, the tone map they were shown with and the displays the
            // picture is placed on.
            let stats = self.viewport.stats();
            let placements = self.viewport.placements();
            let display = if placements.is_empty() {
                "No display".to_owned()
            } else {
                placements
                    .iter()
                    .map(|place| {
                        format!(
                            "Display {}  {}x{} @ {}%",
                            place.display + 1,
                            place.rect.width,
                            place.rect.height,
                            place.density
                        )
                    })
                    .collect::<Vec<String>>()
                    .join("   /   ")
            };
            c.txt(
                x,
                t + 496,
                247,
                &format!("Frames {}    Dropped {}", stats.published, stats.dropped),
                13,
                false,
                MUTED,
            );
            c.txt(
                x,
                t + 520,
                247,
                &self.viewport.tone().label(),
                13,
                false,
                MUTED,
            );
            c.txt(x + 274, t + 520, 366, &display, 13, false, MUTED);
            self.btn(
                c,
                x + 274,
                t + 464,
                106,
                41,
                if self.stream.is_none() { "" } else { "pause" },
                if self.paused { "Resume" } else { "Pause" },
                0,
            );
            self.btn(c, x + 390, t + 464, 108, 41, "preview", "Replay", 0);
            self.btn(c, x + 510, t + 464, 130, 41, "close", "Back", 1);
            return;
        }
        let Some(i) = self.index() else { return };
        let j = self.jobs[i].clone();
        let can = !j.active() && j.phase != "Saved" && j.phase != "Archived";
        c.txt(
            x,
            t + 86,
            s,
            "Movie name and optional year",
            15,
            true,
            WHITE,
        );
        c.panel(x, t + 119, s, 44, 8, FIELD, if can { CYAN } else { LINE });
        if can && self.all {
            c.panel(x + 8, t + 125, s - 16, 32, 5, 0x25495e, 0x25495e)
        }
        c.txt(
            x + 14,
            t + 128,
            s - 28,
            &if self.title.is_empty() {
                "Type a movie name here".into()
            } else if can && !self.all {
                format!("{}│", self.title)
            } else {
                self.title.clone()
            },
            16,
            false,
            if self.title.is_empty() { MUTED } else { WHITE },
        );
        let sel = j.options.get(j.pick);
        c.txt(
            x,
            t + 182,
            s - 110,
            &sel.map(|v| v.summary())
                .unwrap_or_else(|| "Feature information unavailable".into()),
            15,
            true,
            SOFT,
        );
        let canpick = can && j.ready.as_os_str().is_empty();
        self.btn(
            c,
            x + s - 86,
            t + 176,
            38,
            34,
            if canpick && j.pick > 0 { "earlier" } else { "" },
            "@back",
            0,
        );
        self.btn(
            c,
            x + s - 39,
            t + 176,
            38,
            34,
            if canpick && j.pick + 1 < j.options.len() {
                "later"
            } else {
                ""
            },
            "@go",
            0,
        );
        c.line(x, t + 225, x + s, t + 225, 1., LINE);
        c.txt(
            x,
            t + 238,
            s,
            &j.phase,
            17,
            true,
            if j.active() || j.phase == "Saved" || j.phase=="Bonus disc" {
                CYAN
            } else {
                AMBER
            },
        );
        c.txt(x, t + 269, s, &j.note, 15, false, WHITE);
        c.txt(
            x,
            t + 300,
            s,
            &j.playable().display().to_string(),
            14,
            false,
            SOFT,
        );
        if !j.note.is_empty() {
            self.btn(c, x, t + 341, 134, 36, "copy", "Copy details", 0)
        }
        if can {
            self.btn(c, x + 144, t + 341, 165, 36, "archive", "Archive job", 0)
        }
        if self.cfg.queen && j.drive.as_ref().is_some_and(|d|d.kind=="DVD") && (can || Self::can_take_over(&j)){
            self.btn(c,x+320,t+341,158,36,"job_menu","DVD menu",2);
        }
        if can && j.can_repair() {
            self.btn(c,x,t+383,165,36,"donor","Match DVD folder",2);
            self.btn(c,x+174,t+383,162,36,"scene_search","Copy search link",0);
            c.txt(x+350,t+393,s-350,"Title and estimated chapter",13,false,MUTED);
        } else {c.txt(
            x,
            t + 389,
            s,
            if j.phase=="Bonus disc" {
                "For extras, choose DVD menu before reinserting the bonus DVD."
            } else if can {
                "Type to rename. Use Ctrl+A to replace the complete title."
            } else if j.active() {
                "This job uses the settings saved when it was started."
            } else {
                "Your original source is unchanged."
            },
            14,
            false,
            MUTED,
        );}
        self.btn(
            c,
            x,
            t + 432,
            120,
            44,
            if !j.active() && j.phase!="Saved" && j.recovery_folder().is_dir() {
                "recovery"
            } else if matches!(j.phase.as_str(),"Needs file"|"Bonus disc") {""} else {"preview"},
            if !j.active() && j.phase!="Saved" && j.recovery_folder().is_dir() {"Recovery"} else {"Preview"},
            0,
        );
        if j.active() {
            self.btn(
                c,
                x + 130,
                t + 432,
                116,
                44,
                "pause_job",
                if j.paused.load(Ordering::Relaxed) {
                    "Resume"
                } else {
                    "Pause"
                },
                0,
            );
        }
        if can {
            self.btn(c, x + 130, t + 432, 116, 44, "pair", "Pair file", 0);
        }
        self.btn(c, x + s - 255, t + 432, 97, 44, "close", "Back", 0);
        let (k, label) = if j.active() {
            ("stop", "Stop job")
        } else if j.phase == "Saved" {
            ("show", "Show folder")
        } else if j.phase == "Archived" {
            ("restore", "Restore job")
        } else if j.phase == "Needs file" {
            ("listen", "Set intake")
        } else if j.phase=="Bonus disc" {
            ("close","Done")
        } else if j.phase == "Review" {
            ("retry", "Convert")
        } else {
            ("retry", "Retry")
        };
        self.btn(c, x + s - 146, t + 432, 146, 44, k, label, 1)
    }
    fn close(&mut self) {
        self.stream = None;
        self.focus = usize::MAX;
        self.cap_editing.clear();
        self.page = match self.page {
            Page::Preview if self.operation.previewing => { self.operation.previewing = false; Page::Operations },
            Page::Preview => Page::Details,
            _ => Page::Main,
        }
    }
    /// Build the `dazzle_monitor_picker::MonitorLayout` from the enumerated displays
    /// using the live DPI framing setting.
    fn cap_picker_layout(&self) -> crate::dazzle_monitor_picker::MonitorLayout {
        let displays: Vec<crate::dazzle_monitor_picker::Display> = self
            .cap_displays
            .iter()
            .map(|display| display.picker(self.cap_dpi_framing))
            .collect();
        crate::dazzle_monitor_picker::MonitorLayout::measure(&displays)
    }
    /// Synchronize `self.cap_picker` (`PickerState`) through `dazzle_monitor_picker`'s
    /// `select_focus`, `set_assist`, `set_crop`, and `reset_crop`.
    fn sync_cap_picker_state(&mut self) {
        use crate::dazzle_monitor_picker as picker;
        let layout = self.cap_picker_layout();
        let chosen: Vec<usize> = self
            .cap_picks
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(index, _)| index)
            .collect();
        let desired_focus = if chosen.len() == 1 && self.cap_win_idx.is_none() {
            picker::Focus::Single(chosen[0])
        } else {
            picker::Focus::Both
        };
        if let Ok(next) = picker::select_focus(&self.cap_picker, &layout, desired_focus) {
            self.cap_picker = next;
        }
        let assist = self.cap_region_mode == crate::capture_select::RegionMode::Ai;
        if let Ok(next) =
            picker::set_assist(&self.cap_picker, assist, self.cap_picker.max_shrink_percent)
        {
            self.cap_picker = next;
        }
        let trimmed = self.cap_region_text.trim();
        if trimmed.is_empty() {
            self.cap_picker = picker::reset_crop(&self.cap_picker);
        } else if let Ok((x, y, w, h)) = crate::capture_select::parse_region(trimmed) {
            let raw = picker::Crop {
                left: x,
                top: y,
                right: x.saturating_add(w as i32),
                bottom: y.saturating_add(h as i32),
            };
            if let Ok(next) = picker::set_crop(&self.cap_picker, &layout, &raw) {
                self.cap_picker = next;
            }
        }
    }
    /// Enumerates the desktop for the monitor picker and carries the persisted
    /// selection into the picker.
    fn refresh_cap_picker(&mut self) {
        self.cap_displays = crate::capture_select::list_displays();
        self.cap_windows = crate::capture_select::list_windows();
        self.load_cap_selection();
    }
    /// Carries the persisted capture selection from unified `studio.json` into
    /// the picker: the picker shows what the product really runs with.
    fn load_cap_selection(&mut self) {
        let registry = match crate::capture_select::load_registry() {
            Ok(registry) => registry,
            Err(e) => {
                self.status = e;
                self.cap_picks = vec![false; self.cap_displays.len()];
                self.cap_win_idx = None;
                self.sync_cap_picker_state();
                return;
            }
        };
        let (source, _) =
            crate::capture_select::capture_setting(&registry, crate::capture_select::SOURCE_KEY);
        let (region, _) =
            crate::capture_select::capture_setting(&registry, crate::capture_select::REGION_KEY);
        let (mode, _) = crate::capture_select::capture_setting(
            &registry,
            crate::capture_select::REGION_MODE_KEY,
        );
        let (framing, _) = crate::capture_select::capture_setting(
            &registry,
            crate::capture_select::DPI_FRAMING_KEY,
        );
        self.cap_dpi_framing = framing.as_bool().unwrap_or(true);
        self.cap_region_mode = crate::capture_select::RegionMode::parse(
            mode.as_text().unwrap_or("manual"),
        )
        .unwrap_or(crate::capture_select::RegionMode::Manual);
        self.cap_picks = vec![false; self.cap_displays.len()];
        self.cap_win_idx = None;
        if let Ok(selection) =
            crate::capture_select::SourceSelection::parse(source.as_text().unwrap_or("auto"))
        {
            match selection {
                crate::capture_select::SourceSelection::Monitor(index) => {
                    if let Some(slot) = self.cap_picks.get_mut(index) {
                        *slot = true;
                    }
                }
                crate::capture_select::SourceSelection::Monitors(indices) => {
                    for index in indices {
                        if let Some(slot) = self.cap_picks.get_mut(index) {
                            *slot = true;
                        }
                    }
                }
                crate::capture_select::SourceSelection::DisplayId(id) => {
                    if let Some(index) = self.cap_displays.iter().position(|d| d.matches_id(&id)) {
                        if let Some(slot) = self.cap_picks.get_mut(index) {
                            *slot = true;
                        }
                    }
                }
                crate::capture_select::SourceSelection::DisplayIds(ids) => {
                    for id in ids {
                        if let Some(index) =
                            self.cap_displays.iter().position(|d| d.matches_id(&id))
                        {
                            if let Some(slot) = self.cap_picks.get_mut(index) {
                                *slot = true;
                            }
                        }
                    }
                }
                crate::capture_select::SourceSelection::All => {
                    for slot in self.cap_picks.iter_mut() {
                        *slot = true;
                    }
                }
                crate::capture_select::SourceSelection::Window(id) => {
                    self.cap_win_idx = self.cap_windows.iter().position(|window| window.id == id);
                }
                _ => {}
            }
        }
        self.cap_region_text = region.as_text().unwrap_or("").trim().to_owned();
        self.cap_ai_text.clear();
        self.sync_cap_picker_state();
    }
    /// The picker's selection as the source selection the product carries,
    /// using stable display IDs whenever concrete displays are chosen.
    fn cap_selection(&self) -> crate::capture_select::SourceSelection {
        if let Some(index) = self.cap_win_idx {
            if let Some(window) = self.cap_windows.get(index) {
                return crate::capture_select::SourceSelection::Window(window.id);
            }
        }
        let chosen: Vec<usize> = self
            .cap_picks
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(index, _)| index)
            .collect();
        match chosen.len() {
            0 => crate::capture_select::SourceSelection::Auto,
            1 => self
                .cap_displays
                .get(chosen[0])
                .map(|d| crate::capture_select::SourceSelection::DisplayId(d.id.clone()))
                .unwrap_or(crate::capture_select::SourceSelection::Monitor(chosen[0])),
            _ => {
                let ids: Vec<String> = chosen
                    .iter()
                    .filter_map(|&idx| self.cap_displays.get(idx).map(|d| d.id.clone()))
                    .collect();
                if ids.len() == chosen.len() {
                    crate::capture_select::SourceSelection::DisplayIds(ids)
                } else {
                    crate::capture_select::SourceSelection::Monitors(chosen)
                }
            }
        }
    }
    /// Carries the picker's selection, region, region mode, and DPI framing
    /// into unified `studio.json`, the window capture source list, and the
    /// capture engine settings.
    fn apply_cap_selection(&mut self) {
        self.sync_cap_picker_state();
        let selection = self.cap_selection();
        let region = self.cap_region_text.trim().to_owned();
        if !region.is_empty() && crate::capture_select::parse_region(&region).is_err() {
            self.status = "The region is x,y,w,h in physical pixels.".into();
            return;
        }
        let stable_selection = match selection.resolve_stable(&self.cap_displays, &self.cap_windows)
        {
            Ok(stable) => stable,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let mut registry = match crate::capture_select::load_registry() {
            Ok(registry) => registry,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let carried: [(&str, String); 4] = [
            (crate::capture_select::SOURCE_KEY, stable_selection.serialize()),
            (crate::capture_select::REGION_KEY, region),
            (
                crate::capture_select::REGION_MODE_KEY,
                self.cap_region_mode.as_str().to_owned(),
            ),
            (
                crate::capture_select::DPI_FRAMING_KEY,
                if self.cap_dpi_framing { "true" } else { "false" }.to_owned(),
            ),
        ];
        for (key, text) in carried {
            match crate::capture_select::validate_capture_setting(
                key,
                &text,
                &self.cap_displays,
                &self.cap_windows,
            ) {
                Ok(value) => {
                    if let Err(e) = registry.set_user(key, value) {
                        self.status = format!("{key} cannot be saved: {e}");
                        return;
                    }
                    registry.clear_layer(crate::settings_registry::Origin::Profile, key);
                }
                Err(e) => {
                    self.status = format!("{key} refuses '{text}': {e}");
                    return;
                }
            }
        }
        if let Err(e) = crate::capture_select::save_registry(&registry) {
            self.status = e;
        }
        // Sync the window capture source list selection (`cap_src:i`).
        let wanted = match &stable_selection {
            crate::capture_select::SourceSelection::Monitor(index) => format!("monitor:{index}"),
            crate::capture_select::SourceSelection::DisplayId(id) => self
                .cap_displays
                .iter()
                .position(|d| d.matches_id(id))
                .map(|index| format!("monitor:{index}"))
                .unwrap_or_default(),
            crate::capture_select::SourceSelection::Window(id) => format!("hwnd:{id}"),
            _ => String::new(),
        };
        if !wanted.is_empty() {
            if let Some(position) = self.cap_sources.iter().position(|src| src.id == wanted) {
                self.cap_idx = position;
            } else if let Some(idx_str) = wanted.strip_prefix("monitor:") {
                let alt = format!("screen:{idx_str}");
                if let Some(position) = self.cap_sources.iter().position(|src| src.id == alt) {
                    self.cap_idx = position;
                }
            }
        }
        // The capture engine opens the focus written to the capture settings.
        let mut rows = crate::overrides::load_capture_rows();
        let focus = stable_selection.to_monitor_focus().serialize();
        match rows.iter_mut().find(|row| row.0 == "cap.basic.focus") {
            Some(row) => row.1 = focus,
            None => rows.push(("cap.basic.focus".to_owned(), focus)),
        }
        if let Err(e) = crate::overrides::save_capture_rows(&rows) {
            self.status = e;
        }
    }
    /// Compute the scope-relative proposed region for a frame grabbed at
    /// `resolved.grab` inside `resolved.scope`, clamped through
    /// `dazzle_monitor_picker::crop_overlay`.
    fn propose_crop_for_frame(
        &self,
        resolved: &crate::capture_select::ResolvedCapture,
        frame: &crate::capture_select::GrabbedFrame,
    ) -> R<(crate::dazzle_monitor_picker::Crop, crate::dazzle_monitor_picker::DecisionSource)> {
        use crate::dazzle_monitor_picker as picker;
        let luma = frame.luma();
        let advisor = crate::capture_select::ContentAdvisor::new(&luma, frame.width as usize);
        let detect_state = picker::PickerState {
            crop: None,
            assist: true,
            ..self.cap_picker
        };
        let verified =
            picker::apply_crop(&detect_state, &luma, frame.width, frame.height, Some(&advisor))?;
        let offset_x = resolved.grab.x - resolved.scope.x;
        let offset_y = resolved.grab.y - resolved.scope.y;
        let rel_crop = picker::Crop {
            left: offset_x + verified.bounds.left,
            top: offset_y + verified.bounds.top,
            right: offset_x + verified.bounds.right,
            bottom: offset_y + verified.bounds.bottom,
        };
        let layout = self.cap_picker_layout();
        let clamped = picker::crop_overlay(&layout, self.cap_picker.focus, &rel_crop)
            .unwrap_or(rel_crop);
        Ok((clamped, verified.source))
    }
    /// Measures the content region of the chosen source via
    /// `dazzle_monitor_picker::apply_crop` and stores the scope-relative
    /// advisory proposal so "Use proposed" aligns accurately on multi-monitor
    /// virtual desktops.
    fn detect_cap_region(&mut self) {
        let selection = self.cap_selection();
        let region = if self.cap_region_text.trim().is_empty() {
            None
        } else {
            match crate::capture_select::parse_region(self.cap_region_text.trim()) {
                Ok(region) => Some(region),
                Err(e) => {
                    self.status = e;
                    return;
                }
            }
        };
        let resolved = match crate::capture_select::resolve_selection(
            &selection,
            &self.cap_displays,
            &self.cap_windows,
            region,
            self.cap_dpi_framing,
        ) {
            Ok(resolved) => resolved,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let frame = match crate::capture_select::grab_frame(&resolved.grab) {
            Ok(frame) => frame,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        match self.propose_crop_for_frame(&resolved, &frame) {
            Ok((proposed, source)) => {
                self.cap_ai_text = crate::capture_select::format_region(&proposed);
                let src_label = match source {
                    crate::dazzle_monitor_picker::DecisionSource::Deterministic => "deterministic",
                    crate::dazzle_monitor_picker::DecisionSource::Refined => "refined",
                };
                self.status = format!(
                    "Advisory proposal {} · {} · the measured crop stands on its own",
                    self.cap_ai_text, src_label
                );
            }
            Err(e) => self.status = e,
        }
    }
    fn input(&mut self, s: &str) {
        if self.page == Page::Operations {self.operation.input(s);return}
        if self.page==Page::Batch{return self.batch_text(s)}
        if self.page == Page::Settings {
            if let Some((_, draft)) = self.accelerator_editing.as_mut() {
                for ch in s.chars() {
                    if self.all && (ch == '\u{8}' || !ch.is_control()) {
                        draft.clear();
                        self.all = false;
                    }
                    if ch == '\u{8}' { draft.pop(); }
                    else if ch == '\r' || ch == '\n' {
                        if let Err(error) = self.commit_accelerator_edit() { self.status = error; }
                        return;
                    }
                    else if !ch.is_control() { draft.push(ch); }
                }
            }
            return;
        }
        if self.page == Page::Capture && self.capture.is_none() {
            // Keyboard input routes to the capture title, or to the Advanced capture
            // setting whose field was clicked last (cap_editing).
            let field = match self.cap_editing.as_str() {
                "scene" => &mut self.edit.extra.capture_scene,
                "layers" => &mut self.edit.extra.capture_layers,
                "stream" => &mut self.edit.extra.capture_stream,
                "card" => &mut self.edit.extra.capture_card,
                "bitrate" => &mut self.edit.extra.capture_video_bitrate_kbps,
                "fps" => &mut self.edit.extra.capture_fps,
                "audio_tracks" => &mut self.edit.extra.capture_audio_tracks,
                "region" => &mut self.cap_region_text,
                _ => &mut self.cap_title,
            };
            for ch in s.chars() {
                if ch == '\u{8}' {
                    field.pop();
                } else if !ch.is_control() && field.len() < 120 {
                    field.push(ch);
                }
            }
            return;
        }
        if self.page != Page::Details
            || !self
                .index()
                .is_some_and(|i| !self.jobs[i].active() && self.jobs[i].phase != "Saved")
        {
            return;
        }
        if self.all {
            self.title.clear();
            self.all = false
        }
        for ch in s.chars() {
            if ch == '\u{8}' {
                self.title.pop();
            } else if !ch.is_control() && self.title.len() < 156 {
                self.title.push(ch)
            }
        }
    }
    fn apply(&mut self) -> R<()> {
        self.commit_accelerator_edit()?;
        if self.locked("apply") || self.mcp.busy() {
            return Err("Settings unlock when all jobs finish or stop.".into());
        }
        let accelerator_only_without_folder = if self.page == Page::Settings && self.edit.dest.is_empty() {
            let mut permitted = self.cfg.clone();
            permitted.extra.accelerator = self.edit.extra.accelerator.clone();
            permitted.extra.accelerator_tile = self.edit.extra.accelerator_tile;
            permitted.extra.accelerator_halo = self.edit.extra.accelerator_halo;
            permitted.extra.accelerator_budget_ms = self.edit.extra.accelerator_budget_ms;
            permitted.extra.denoise_grain_mode = self.edit.extra.denoise_grain_mode.clone();
            permitted.extra.invalid_policy_rows = self.edit.extra.invalid_policy_rows.clone();
            self.edit == permitted
        } else {
            false
        };
        if !accelerator_only_without_folder && (!self.edit.dest.is_empty() || self.page != Page::Connections) {
            self.edit.validate()?;
        }
        let accelerator = &self.edit.extra;
        if let Some((key, value)) = accelerator.invalid_policy_rows.first() {
            return Err(format!("Invalid saved {key} value {value:?}. Enter a replacement in Settings."));
        }
        if !matches!(accelerator.accelerator.as_str(), "auto" | "npu" | "gpu" | "cpu" | "dsp")
            || accelerator.accelerator_tile == 0
            || !accelerator.accelerator_budget_ms.is_finite()
            || accelerator.accelerator_budget_ms <= 0.0 {
            return Err("Choose a valid accelerator and frame budget.".into());
        }
        fs::create_dir_all(home()).msg()?;
        save(&home().join("settings"), &self.edit.data())?;
        crate::accelerator::configure(
            &accelerator.accelerator,
            accelerator.accelerator_tile,
            accelerator.accelerator_halo,
            accelerator.accelerator_budget_ms,
        )?;
        self.cfg = self.edit.clone();
        self.connect();
        self.page = Page::Main;
        if self.cfg.mcp && !self.network.starts_with("http") {
            self.status = self.network.clone();
            return Ok(());
        }
        self.status = if self.cfg.auto {
            "Settings saved. Auto-start is on."
        } else {
            "Settings saved. Choose Read disc or Add video."
        }
        .into();
        Ok(())
    }
    #[cfg(target_os="linux")]
    fn open(&self,p:PathBuf)->R<()>{
        if !p.is_dir(){return Err("Choose a connected movie folder first".into());}
        let mut child=std::process::Command::new("xdg-open").arg(p.canonicalize().msg()?).spawn().msg()?;
        std::thread::spawn(move || {let _=child.wait();});
        Ok(())
    }
    #[cfg(windows)]
    fn open(&self, p: PathBuf) -> R<()> {
        if !p.is_dir() {
            return Err("Choose a connected movie folder first".into());
        }
        disc_os_ffi::fs::shell_open_folder(self.win, &p)
    }
    fn action(&mut self, key: &str) -> R<()> {
        if key == "reset" { self.accelerator_editing = None; }
        if key == "operations_page" || key.starts_with("op:") {return self.operation_action(key)}
        if let Some(res) = self.handle_advanced_action(key) {
            return res;
        }
        self.focus = usize::MAX;
        if self.locked(key) {
            return Err("Settings unlock when all jobs finish or stop.".into());
        }
        if let Some(action)=key.strip_prefix("lib:"){
            if let Err(e)=self.library_action(action){self.lib.note=e.clone();return Err(e)}
            return Ok(())
        }
        let ii = self.index().unwrap_or(0);
        match key {
            "dvd_menu"|"job_menu"=>self.open_dvd_menu(key=="job_menu")?,
            "quality"=>self.page=Page::Quality,
            "quality_reset"=>self.edit.quality=Default::default(),
            "quality_done"=>{self.page=Page::Main;self.status="Press Apply to save the quality settings.".into()},
            "rate0"|"rate1"|"rate2"=>self.edit.quality.rate_id=key[4..].parse().unwrap(),
            "texture0"|"texture1"|"texture2"=>self.edit.quality.texture_id=key[7..].parse().unwrap(),
            "setup" if self.edit.dest.is_empty() => {
                self.action("dest")?;
                if !self.edit.dest.is_empty() {
                    self.apply()?
                }
            }
            "setup" | "apply" => self.apply()?,
            "watch" | "ai" | "dest" => {
                if let Some(p) = pick(
                    self.win,
                    true,
                    match key {
                        "watch" => "Select a recording intake folder",
                        "ai" => "Select an AI exchange folder",
                        _ => "Where should new MP4 movies be saved?",
                    },
                ) {
                    let s = p.to_string_lossy().to_string();
                    match key {
                        "watch" => self.edit.watch = s,
                        "ai" => {self.edit.ai = s;self.edit.remote=true;self.edit.detail=false;self.edit.queen=false;},
                        _ => self.edit.dest = s,
                    }
                    self.status = "Press Apply to save these settings.".into()
                }
            }
            "auto" => self.edit.auto = !self.edit.auto,
            "eject" => self.edit.eject = !self.edit.eject,
            "hw" => self.edit.hw = !self.edit.hw,
            "mcp" => {self.edit.mcp=!self.edit.mcp;if !self.edit.mcp{self.edit.share=false;self.edit.advertise=false}},
 "share"=>{self.edit.share=!self.edit.share;if self.edit.share{self.edit.mcp=true}else{self.edit.advertise=false}},
 "announce"=>{self.edit.advertise=!self.edit.advertise;if self.edit.advertise{self.edit.share=true;self.edit.mcp=true}},
 "usepeer"=>{self.edit.ai="@paired".into();self.edit.remote=true;self.edit.detail=false;self.edit.queen=false;if self.edit.height==0{self.edit.height=1080}},
 "loadpeer"=>if let Some(p)=pick(self.win,false,"Choose a private Disc Library .peer file"){
 let cl=crate::net::Client::load(&p)?;fs::create_dir_all(home()).msg()?;
 save(&home().join("worker.peer"),&format!("{}\n{}",cl.addr,cl.key))?;
 self.peer_status=format!("Paired with {}. Test the connection.",cl.addr);self.action("usepeer")?
 },
 "testpeer"|"browse"=>{
 let tx=self.notice_tx.clone();let test=key=="testpeer";self.peer_status="Checking services…".into();
 thread::spawn(move||{let r=if test{crate::net::Client::load(&home().join("worker.peer")).and_then(|p|p.negotiate().map(|v|format!("{}   •   {}",p.addr,v["engines"])))}
 else{crate::net::discover().map(|v|if v["peers"].as_array().is_some_and(|a|a.is_empty()){"No local broadcasts found. Pair directly across Tailscale.".into()}else{v["peers"].as_array().unwrap().iter().filter_map(|x|x["url"].as_str()).collect::<Vec<_>>().join("   ")})};
 let _=tx.send(r.unwrap_or_else(|e|e));});},
 "cpu"|"cuda:0"|"cuda:1"=>self.edit.device=key.into(),
 "rekey"=>{if confirm(self.win,"Replace this server's token? All previously paired harnesses will need the new token."){self.mcp.set(false);fs::create_dir_all(home()).msg()?;save(&home().join("harness-v2.key"),&crate::net::random())?;self.connect()}},
 "pause_job"=>{let j=&self.jobs[ii];if j.active(){j.control(false,!j.paused.load(Ordering::Relaxed))?;}},
            "unwatch" => self.edit.watch.clear(),
            "unai" => {
 self.edit.queen=false;
 self.edit.detail=false;
                self.edit.ai.clear();
                self.edit.remote = false
            }
            "token" => {
                clip(self.win, Some(&self.mcp.key));
                self.peer_status = "Harness token copied to clipboard.".into()
            }
            "destination" => self.open(self.cfg.dest.clone().into())?,
            "settings_page" => {
                self.cap_editing.clear();
                self.page = Page::Settings;
            }
            "capture_page" => {
                self.cap_editing.clear();
                self.cap_sources = crate::capture::list_sources();
                if self.cap_idx >= self.cap_sources.len() {
                    self.cap_idx = 0;
                }
                self.refresh_cap_picker();
                self.page = Page::Capture;
            }
            "capmode:basic" => {
                self.edit.extra.capture_mode = "basic".into();
                self.cap_editing.clear();
            }
            "capmode:professional" => {
                self.edit.extra.capture_mode = "professional".into();
                self.cap_editing.clear();
            }
            "capautorec" => {
                self.edit.extra.capture_auto_record = !self.edit.extra.capture_auto_record;
            }
            "aifx" => self.edit.extra.ai_assist = !self.edit.extra.ai_assist,
            "cap_camfx" => {
                self.edit.extra.capture_camera_fx = !self.edit.extra.capture_camera_fx;
            }
            "cap_micfx" => self.edit.extra.capture_mic_fx = !self.edit.extra.capture_mic_fx,
            // The recording settings the capture runs with: every choice is a
            // runtime value, carried through uncapped and persisted.
            "caprc:cbr" => self.edit.extra.capture_rate_control = "cbr".into(),
            "caprc:vbr" => self.edit.extra.capture_rate_control = "vbr".into(),
            "caprc:cqp" => self.edit.extra.capture_rate_control = "cqp".into(),
            "caprc:lossless" => self.edit.extra.capture_rate_control = "lossless".into(),
            "capcodec:h264" => self.edit.extra.capture_codec = "h264".into(),
            "capcodec:hevc" => self.edit.extra.capture_codec = "hevc".into(),
            "capcodec:av1" => self.edit.extra.capture_codec = "av1".into(),
            "captiming:cfr" => self.edit.extra.capture_timing = "cfr".into(),
            "captiming:vfr" => self.edit.extra.capture_timing = "vfr".into(),
            "capcontainer:mp4" => self.edit.extra.capture_container = "mp4".into(),
            k if k.starts_with("capedit:") => {
                self.cap_editing = k["capedit:".len()..].into();
            }
            _ if key.starts_with("tune") => {
                self.edit.extra.capture_encoder_tune = match key {
                    "tune1" => "speed",
                    "tune2" => "quality",
                    "tune3" => "low_latency",
                    _ => "",
                }
                .into();
            }
            "capture_refresh" => {
                self.cap_sources = crate::capture::list_sources();
                if self.cap_idx >= self.cap_sources.len() {
                    self.cap_idx = 0;
                }
                self.refresh_cap_picker();
            }
            // The monitor picker bound to `dazzle_monitor_picker`: displays, pagination,
            // windows, manual/AI crop, DPI framing and region mode.
            k if k.starts_with("cap_mon:") => {
                let index: usize = k["cap_mon:".len()..].parse().unwrap_or(usize::MAX);
                if let Some(slot) = self.cap_picks.get_mut(index) {
                    *slot = !*slot;
                    self.cap_win_idx = None;
                }
                self.apply_cap_selection();
            }
            "cap_mon_all" => {
                let all_on = !self.cap_picks.is_empty() && self.cap_picks.iter().all(|on| *on);
                for slot in self.cap_picks.iter_mut() {
                    *slot = !all_on;
                }
                self.cap_win_idx = None;
                self.apply_cap_selection();
            }
            "cap_mon_prev" => {
                self.cap_display_page = self.cap_display_page.saturating_sub(1);
            }
            "cap_mon_next" => {
                let pages = self.cap_displays.len().div_ceil(3).max(1);
                if self.cap_display_page + 1 < pages {
                    self.cap_display_page += 1;
                }
            }
            "cap_src_prev" => {
                self.cap_src_page = self.cap_src_page.saturating_sub(1);
            }
            "cap_src_next" => {
                let pages = self.cap_sources.len().div_ceil(2).max(1);
                if self.cap_src_page + 1 < pages {
                    self.cap_src_page += 1;
                }
            }
            "cap_win_toggle" => {
                if self.cap_win_idx.is_some() {
                    self.cap_win_idx = None;
                } else if !self.cap_windows.is_empty() {
                    self.cap_win_idx = Some(0);
                    for slot in self.cap_picks.iter_mut() {
                        *slot = false;
                    }
                }
                self.apply_cap_selection();
            }
            "cap_win_prev" | "cap_win_next" => {
                if !self.cap_windows.is_empty() {
                    let next = match self.cap_win_idx {
                        None => 0,
                        Some(index) if key == "cap_win_next" => {
                            (index + 1) % self.cap_windows.len()
                        }
                        Some(index) => (index + self.cap_windows.len() - 1)
                            % self.cap_windows.len(),
                    };
                    self.cap_win_idx = Some(next);
                    for slot in self.cap_picks.iter_mut() {
                        *slot = false;
                    }
                    self.apply_cap_selection();
                }
            }
            "cap_region_clear" => {
                self.cap_picker = crate::dazzle_monitor_picker::reset_crop(&self.cap_picker);
                self.cap_region_text.clear();
                self.cap_editing.clear();
                self.apply_cap_selection();
            }
            "cap_crop_apply" => {
                let text = self.cap_region_text.trim().to_owned();
                if text.is_empty() {
                    self.cap_picker = crate::dazzle_monitor_picker::reset_crop(&self.cap_picker);
                    self.apply_cap_selection();
                } else {
                    match crate::capture_select::parse_region(&text) {
                        Ok((x, y, w, h)) => {
                            let layout = self.cap_picker_layout();
                            let raw = crate::dazzle_monitor_picker::Crop {
                                left: x,
                                top: y,
                                right: x.saturating_add(w as i32),
                                bottom: y.saturating_add(h as i32),
                            };
                            match crate::dazzle_monitor_picker::set_crop(
                                &self.cap_picker,
                                &layout,
                                &raw,
                            ) {
                                Ok(next) => {
                                    self.cap_picker = next;
                                    if let Some(placed) = self.cap_picker.crop {
                                        self.cap_region_text =
                                            crate::capture_select::format_region(&placed);
                                    }
                                    self.apply_cap_selection();
                                    self.status = "Crop applied.".into();
                                }
                                Err(e) => self.status = e,
                            }
                        }
                        Err(e) => self.status = e,
                    }
                }
            }
            "cap_ai_detect" => self.detect_cap_region(),
            "cap_ai_accept" => {
                if let Ok((x, y, w, h)) =
                    crate::capture_select::parse_region(self.cap_ai_text.trim())
                {
                    let layout = self.cap_picker_layout();
                    let raw = crate::dazzle_monitor_picker::Crop {
                        left: x,
                        top: y,
                        right: x.saturating_add(w as i32),
                        bottom: y.saturating_add(h as i32),
                    };
                    let placed = match crate::dazzle_monitor_picker::set_crop(
                        &self.cap_picker,
                        &layout,
                        &raw,
                    ) {
                        Ok(next) => {
                            self.cap_picker = next;
                            next.crop.unwrap_or(raw)
                        }
                        Err(_) => raw,
                    };
                    self.cap_region_text = crate::capture_select::format_region(&placed);
                    self.cap_region_mode = crate::capture_select::RegionMode::Ai;
                    self.apply_cap_selection();
                    self.status = "The proposed region stands; edit it to override.".into();
                } else {
                    self.status = "Detect the region first.".into();
                }
            }
            "cap_dpi_framing" => {
                self.cap_dpi_framing = !self.cap_dpi_framing;
                self.apply_cap_selection();
            }
            "cap_region_mode:manual" => {
                self.cap_region_mode = crate::capture_select::RegionMode::Manual;
                self.apply_cap_selection();
            }
            "cap_region_mode:ai" => {
                self.cap_region_mode = crate::capture_select::RegionMode::Ai;
                self.apply_cap_selection();
            }
            "cap_cat:movie" => {
                self.cap_is_tv = false;
            }
            "cap_cat:tv" => {
                self.cap_is_tv = true;
            }
            "cap_mode:window" => {
                self.cap_mode = crate::capture::CaptureMode::Window;
            }
            "cap_mode:automatic" => {
                self.cap_mode = crate::capture::CaptureMode::Automatic;
            }
            "cap_mode:studio" => {
                self.cap_mode = crate::capture::CaptureMode::Studio;
            }
            "capture_toggle" => {
                if let Some(handle) = self.capture.take() {
                    let finished = match handle {
                        crate::capture::ActiveCapture::Window(handle) => {
                            handle.stop().map(|s| (s.output, s.frames, s.duration_ms, s.backend))
                        }
                        crate::capture::ActiveCapture::Engine(handle) => {
                            handle.stop().map(|s| (s.output, s.frames, s.duration_ms, s.backend))
                        }
                    };
                    match finished {
                        Ok((output, frames, duration_ms, backend)) => {
                            let title = {
                                let t = self.cap_title.trim();
                                if t.is_empty() { "Stream Capture".to_string() } else { t.to_string() }
                            };
                            let mut j = Job::new(output.clone(), None);
                            j.name = title;
                            j.phase = "Saved".into();
                            j.pct = 1.0;
                            j.saved = output.clone();
                            j.note = format!(
                                "Stream capture ({} frames, {:.1}s, {})",
                                frames,
                                duration_ms as f64 / 1000.0,
                                backend
                            );
                            let _ = j.persist();
                            self.jobs.insert(0, j);
                            self.status = format!(
                                "Saved capture {} ({} frames, {:.1}s)",
                                output.display(),
                                frames,
                                duration_ms as f64 / 1000.0
                            );
                        }
                        Err(e) => {
                            self.status = format!("Capture error: {e}");
                        }
                    }
                } else {
                    let out_dir = if !self.cfg.dest.is_empty() {
                        let lib = crate::library::Settings::load(std::path::Path::new(&self.cfg.dest));
                        if self.cap_is_tv { lib.tv } else { lib.movies }
                    } else {
                        home()
                    };
                    fs::create_dir_all(&out_dir).msg()?;
                    let raw_title = self.cap_title.trim();
                    let safe_title = clean(if raw_title.is_empty() { "Stream Capture" } else { raw_title });
                    let base_name = if safe_title.is_empty() { "Stream Capture".to_string() } else { safe_title };
                    match self.cap_mode {
                        crate::capture::CaptureMode::Window => {
                            // The recording runs on the resolved runtime
                            // settings: the GUI's choices promoted over the
                            // persisted settings, then the command line and
                            // the environment over those - all uncapped.
                            let mut settings = crate::screen_capture::config::EngineSettings::load();
                            crate::screen_capture::settings::promote_extra(&mut settings, &self.edit.extra);
                            crate::screen_capture::settings::apply_studio(&mut settings, &crate::engine_cli::runtime_settings()?)?;
                            crate::screen_capture::settings::apply_overrides(&mut settings);
                            settings.validate()?;
                            let ext = "mp4";
                            let candidate = out_dir.join(format!("{base_name}.{ext}"));
                            let out_file = if candidate.exists() {
                                out_dir.join(format!("{base_name}-{}.{ext}", id()))
                            } else {
                                candidate
                            };
                            // The picker's selection is carried into the product
                            // before the capture starts, so the source the capture
                            // opens is the one the picker shows.
                            self.apply_cap_selection();
                            let src = self
                                .cap_sources
                                .get(self.cap_idx)
                                .cloned()
                                .unwrap_or(crate::capture::CaptureSource {
                                    id: "monitor:0".into(),
                                    label: "Primary Display".into(),
                                    hwnd: 0,
                                });
                            let mut settings = capture_engine_settings();
                            crate::screen_capture::settings::promote_extra(&mut settings, &self.edit.extra);
                            crate::screen_capture::settings::apply_studio(&mut settings, &crate::engine_cli::runtime_settings()?)?;
                            crate::screen_capture::settings::apply_overrides(&mut settings);
                            let video = crate::screen_capture::settings::video_settings(
                                &settings,
                                crate::screen_capture::engine::EngineMode::Basic,
                                0,
                                0,
                                disc_os_ffi::encode_settings::EncodePixelFormat::Nv12,
                            );
                            let audio = crate::screen_capture::settings::audio_tracks(
                                &settings,
                                crate::screen_capture::engine::EngineMode::Basic,
                            );
                            let cfr = !settings.basic.timing.trim().eq_ignore_ascii_case("vfr");
                            let handle = crate::capture::start_capture_with(
                                &src,
                                out_file,
                                video,
                                audio,
                                cfr,
                            )?;
                            self.capture = Some(crate::capture::ActiveCapture::Window(handle));
                            self.status = format!("Capturing {} [{}]...", src.label, src.id);
                        }
                        mode => {
                            self.apply_cap_selection();
                            let engine_mode = mode.engine_mode().ok_or("This capture mode has no engine mode")?;
                            let rows = crate::overrides::load_capture_rows();
                            let mut settings = capture_engine_settings_from(&rows);
                            let _ = crate::overrides::save_capture_rows(&rows);
                            crate::screen_capture::settings::promote_extra(&mut settings, &self.edit.extra);
                            crate::screen_capture::settings::apply_studio(&mut settings, &crate::engine_cli::runtime_settings()?)?;
                            crate::screen_capture::settings::apply_overrides(&mut settings);
                            let (replay, control) = self.mcp.capture_bindings()?;
                            let handle = crate::screen_capture::engine::start_capture_with_replay(
                                engine_mode,
                                &settings,
                                &out_dir,
                                &base_name,
                                Some(replay),
                                Some(control),
                            )?;
                            self.capture = Some(crate::capture::ActiveCapture::Engine(handle));
                            self.status = format!(
                                "{} capture running. Studio settings: {}",
                                mode.label(),
                                home().join("settings").display()
                            );
                        }
                    }
                }
            }
            k if k.starts_with("cap_src:") => {
                if let Ok(idx) = k["cap_src:".len()..].parse::<usize>() {
                    if let Some(src) = self.cap_sources.get(idx).cloned() {
                        self.cap_idx = idx;
                        for slot in self.cap_picks.iter_mut() {
                            *slot = false;
                        }
                        self.cap_win_idx = None;
                        if let Some(hwnd_str) = src.id.strip_prefix("hwnd:") {
                            if let Ok(win_id) = hwnd_str.parse::<u64>() {
                                self.cap_win_idx =
                                    self.cap_windows.iter().position(|w| w.id == win_id);
                            }
                        } else if let Some(mon_str) = src
                            .id
                            .strip_prefix("monitor:")
                            .or_else(|| src.id.strip_prefix("screen:"))
                        {
                            if let Ok(mon_idx) = mon_str.parse::<usize>() {
                                if let Some(slot) = self.cap_picks.get_mut(mon_idx) {
                                    *slot = true;
                                }
                            } else if let Some(mon_idx) =
                                self.cap_displays.iter().position(|d| d.matches_id(&src.id))
                            {
                                if let Some(slot) = self.cap_picks.get_mut(mon_idx) {
                                    *slot = true;
                                }
                            }
                        }
                        self.apply_cap_selection();
                    }
                }
            }
            "disc_log" => {
                let dir=crate::reliability::export()?;
                self.open(dir)?;
                self.status="Disc log updated. Open Disc reliability.txt for trends and attempts.".into();
            }
            "show" => {
                if let Some(p) = self.jobs[ii].saved.parent() {
                    self.open(p.into())?
                }
            }
            "export" => {
                if let Some(p) = pick(self.win, true, "Export settings to this folder") {
                    let target = p.join(format!("Movie-settings-{}.txt", id()));
                    let mut f = fs::File::create_new(target).msg()?;
                    std::io::Write::write_all(&mut f, self.edit.data().as_bytes()).msg()?;
                    self.status = "Exported settings without the connection token.".into()
                }
            }
            "reset" => {
                self.edit = self.cfg.clone();
                self.status = "Reverted pending changes.".into()
            }
            "nextdrive" => self.di = (self.di + 1) % self.drives.len().max(1),
            "disc" => {
                if let Some(d) = self.drive().cloned() {
                    self.seen.insert(d.root.display().to_string() + &d.key);
                    self.add(d.root.clone(), Some(d))
                }
            }
            "folder" | "file" => {
                if self.cfg.dest.is_empty() {
                    self.action("setup")?;
                }
                if self.cfg.dest.is_empty() {
                    return Ok(());
                }
                if self.cfg != self.edit {
                    return Err("Apply Settings first".into());
                }
                if let Some(p) = pick(
                    self.win,
                    key == "folder",
                    if key == "folder" {
                        "Select the folder containing VIDEO_TS or BDMV"
                    } else {
                        "Select a playable video"
                    },
                ) {
                    self.add(p, None)
                }
            }
            "pair" => {
                if let Some(p) = pick(self.win, false, "Select a finished recording of this movie")
                {
                    let title = clean(&self.title);
                    if !title.is_empty() {
                        self.jobs[ii].name = title.clone();
                        remember(&self.jobs[ii].label, &title)
                    }
                    self.pair(ii, p)
                }
            }
            "connections" | "listen" => self.page = Page::Connections,
            "close" => self.close(),
            "scene_search"=>{
                let url=self.jobs[ii].scene_search()?;
                clip(self.win,Some(&url));
                self.status="Search link copied. The estimated chapter may differ from the actual scene.".into();
            }
            "donor"=>{
                if !self.jobs[ii].can_repair() || self.cfg!=self.edit{return Err("Apply the original recovery settings first.".into())}
                if let Some(folder)=pick(self.win,true,"Select the matching DVD or VIDEO_TS folder"){
                    self.jobs[ii].donor=Some(folder);
                    let result=self.action("retry");
                    self.jobs[ii].donor=None;
                    result?;
                }
            }
            "recovery" => self.open(self.jobs[ii].recovery_folder())?,
            "preview" => self.preview(),
            "pause" => self.paused = !self.paused,
            "copy" => {
                let j = &self.jobs[ii];
                clip(
                    self.win,
                    Some(&format!(
                        "{}\n{}\n{}\n{}",
                        j.title(),
                        j.phase,
                        j.note,
                        j.playable().display()
                    )),
                );
                self.status = "Job details copied.".into()
            }
            "archive" | "restore" => {
                let j = &mut self.jobs[ii];
                if !j.active() && j.phase != "Saved" {
                    j.phase = if key == "archive" {
                        "Archived"
                    } else if j.note.starts_with("Encrypted disc") {
                        "Needs file"
                    } else {
                        "Review"
                    }
                    .into();
                    j.persist()?;
                    self.close()
                }
            }
            "stop" => {
                self.jobs[ii].control(true,false)?;
                self.status = "Stopping after the current operation…".into();
                self.close()
            }
            "earlier" => self.jobs[ii].pick = self.jobs[ii].pick.saturating_sub(1),
            "later" => self.jobs[ii].pick += 1,
            "retry" => {
                if self.cfg != self.edit {
                    return Err("Apply your settings before retrying".into());
                }
                let title = clean(&self.title);
                if title.is_empty() {
                    return Err("Enter a valid movie name".into());
                }
                let j = &mut self.jobs[ii];
                if !j.active() && j.phase != "Saved" {
                    j.name = title;
                    if j.phase!="Review" {j.manual=Arc::new(AtomicBool::new(false));}
                    remember(&j.label, &j.name);
                    j.stop = Arc::new(AtomicBool::new(false));
                    j.paused = Arc::new(AtomicBool::new(false));
                    j.phase = "Scanning".into();
                    j.trigger="retry";
                    j.clone().spawn(self.tx.clone(), self.cfg.clone(), true);
                    self.mcp.update(&self.jobs);
                    self.close();
                    self.tab = 0;
                    self.offset = 0
                }
            }
            "prev" => self.offset = self.offset.saturating_sub(1),
            "next" => self.offset += 1,
            "mode0" | "mode1" | "mode2" | "mode3" => {
                self.edit.queen = key=="mode3";
                if (self.edit.queen || key=="mode2") && self.edit.height==0 {self.edit.height=1080;}
                self.edit.detail = key == "mode1";
                self.edit.remote = key == "mode2";
                if self.edit.remote && self.edit.ai.is_empty() {
                    self.page = Page::Connections
                }
            }
            _ if key.starts_with("tab") => {
                self.tab = key[3..].parse().unwrap_or(0);
                self.offset = 0
            }
            "size0" if self.edit.queen || self.edit.remote => {
                return Err("Source size requires Standard or Adaptive. Select 1080p or 4K for this mode.".into());
            }
            _ if key.starts_with("size") => self.edit.height = key[4..].parse().unwrap_or(1080),
            _ if key.starts_with("job") => {
                self.selected = key[3..].into();
                if let Some(i) = self.index() {
                    self.title = self.jobs[i].name.clone();
                    self.all = false;
                    if let Some(v)=self.jobs[i].pending_batch().filter(|_|!self.jobs[i].active()&&self.jobs[i].phase!="Saved"){
                        self.batch_editor(v)
                    }else{self.page = Page::Details}
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// The capture engine settings the product runs with.
///
/// The cap.* rows now persist in the unified settings file. When it carries
/// none, the legacy capture-settings file - read-only - is read for
/// migration, so an install that saved its choices before the fold keeps
/// them.
fn capture_engine_settings() -> crate::screen_capture::config::EngineSettings {
    capture_engine_settings_from(&crate::overrides::load_capture_rows())
}

/// Build engine settings from cap.* rows. The parse mirrors the capture
/// engine's own file format: trimmed keys and values, the same truthy
/// words, focus names and encoder names. A configured value passes through
/// unchanged; no artificial ceiling or floor is applied here.
fn capture_engine_settings_from(
    rows: &[(String, String)],
) -> crate::screen_capture::config::EngineSettings {
    use crate::screen_capture::config::{EncoderPreference, EngineSettings, MonitorFocus};
    let mut out = EngineSettings::default();
    for (k, v) in rows {
        let v = v.trim();
        match k.trim() {
            "cap.ai" => out.ai_enabled = capture_row_truthy(v),
            "cap.basic.auto_start" => out.basic.auto_start = capture_row_truthy(v),
            "cap.basic.auto_stop" => out.basic.auto_stop = capture_row_truthy(v),
            "cap.basic.auto_crop" => out.basic.auto_crop = capture_row_truthy(v),
            "cap.basic.inpaint_overlays" => out.basic.inpaint_overlays = capture_row_truthy(v),
            "cap.basic.keep_screen_awake" => out.basic.keep_screen_awake = capture_row_truthy(v),
            "cap.basic.suppress_hotkeys" => out.basic.suppress_hotkeys = capture_row_truthy(v),
            "cap.basic.focus" => out.basic.focus = MonitorFocus::parse(v),
            "cap.basic.fps" => out.basic.fps = v.parse().unwrap_or(out.basic.fps),
            "cap.basic.motion_threshold" => {
                out.basic.motion_threshold = v.parse().unwrap_or(out.basic.motion_threshold)
            }
            "cap.basic.black_luma" => out.basic.black_luma = v.parse().unwrap_or(out.basic.black_luma),
            "cap.basic.min_area" => {
                if let Ok(f) = v.parse::<f32>() {
                    out.basic.min_area_fraction = f;
                }
            }
            "cap.basic.silent_seconds" => {
                out.basic.silent_seconds = v.parse().unwrap_or(out.basic.silent_seconds)
            }
            "cap.basic.max_minutes" => out.basic.max_minutes = v.parse().unwrap_or(out.basic.max_minutes),
            "cap.basic.upscale" => out.basic.upscale_target = v.parse().ok(),
            "cap.adv.fps" => out.studio.fps = v.parse().unwrap_or(out.studio.fps),
            "cap.adv.record" => out.studio.record = capture_row_truthy(v),
            "cap.adv.endpoint" => out.studio.stream_endpoint = v.to_owned(),
            "cap.adv.encoder" => {
                out.studio.encoder = match v.trim() {
                    "software" => EncoderPreference::Software,
                    "hardware" => EncoderPreference::Hardware,
                    _ => EncoderPreference::Auto,
                }
            }
            "cap.adv.video_kbps" => {
                out.studio.video_bitrate_kbps = v.parse().unwrap_or(out.studio.video_bitrate_kbps)
            }
            "cap.adv.audio_kbps" => {
                out.studio.audio_bitrate_kbps = v.parse().unwrap_or(out.studio.audio_bitrate_kbps)
            }
            "cap.adv.output_height" => {
                out.studio.output_height = v.parse().unwrap_or(out.studio.output_height)
            }
            "cap.adv.upscale" => out.studio.upscale_target = v.parse().ok(),
            "cap.adv.camera_effects" => out.studio.camera_effects = capture_row_truthy(v),
            "cap.adv.mic_effects" => out.studio.mic_effects = capture_row_truthy(v),
            "cap.adv.sdi_device" => out.studio.sdi_device = v.to_owned(),
            "cap.adv.sdi_timecode" => out.studio.sdi_timecode = capture_row_truthy(v),
            "cap.adv.sdi_key_fill" => out.studio.sdi_key_fill = capture_row_truthy(v),
            _ => {}
        }
    }
    out
}

/// The truthy words the capture engine's own file format accepts.
fn capture_row_truthy(v: &str) -> bool {
    v == "true" || v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("yes")
}

#[cfg(test)]
mod capture_settings_tests {
    use crate::screen_capture::config::{EncoderPreference, EngineSettings, MonitorFocus};

    fn row(k: &str, v: &str) -> (String, String) {
        (k.to_owned(), v.to_owned())
    }

    #[test]
    fn default_rows_reproduce_the_default_settings() {
        let rows = EngineSettings::default().serialize_lines();
        let rows: Vec<(String, String)> = rows
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.to_owned(), v.to_owned())))
            .collect();
        assert!(!rows.is_empty());
        assert_eq!(
            super::capture_engine_settings_from(&rows),
            EngineSettings::default()
        );
    }

    #[test]
    fn configured_rows_reach_the_engine_unchanged() {
        let rows = vec![
            row("cap.ai", "true"),
            row("cap.basic.fps", "24"),
            row("cap.basic.focus", "primary"),
            row("cap.basic.upscale", "1440"),
            row("cap.adv.fps", "60"),
            row("cap.adv.record", "true"),
            row("cap.adv.encoder", "hardware"),
            row("cap.adv.video_kbps", "2500"),
            row("cap.adv.output_height", "2160"),
        ];
        let s = super::capture_engine_settings_from(&rows);
        assert!(s.ai_enabled);
        assert_eq!(s.basic.fps, 24);
        assert_eq!(s.basic.focus, MonitorFocus::Primary);
        assert_eq!(s.basic.upscale_target, Some(1440));
        assert_eq!(s.studio.fps, 60);
        assert!(s.studio.record);
        assert_eq!(s.studio.encoder, EncoderPreference::Hardware);
        assert_eq!(s.studio.video_bitrate_kbps, 2500);
        assert_eq!(s.studio.output_height, 2160);

        // The settings round trip back through the engine's own
        // serialization: every configured row survives the conversion.
        let text = s.serialize_lines();
        for (k, v) in [
            ("cap.ai", "true"),
            ("cap.basic.fps", "24"),
            ("cap.basic.focus", "primary"),
            ("cap.basic.upscale", "1440"),
            ("cap.adv.fps", "60"),
            ("cap.adv.record", "true"),
            ("cap.adv.encoder", "hardware"),
            ("cap.adv.video_kbps", "2500"),
            ("cap.adv.output_height", "2160"),
        ] {
            assert!(text.contains(&format!("{k}={v}\n")), "missing {k}={v}");
        }
    }

    #[test]
    fn configured_rate_has_no_artificial_ceiling() {
        // A rate above every old ceiling passes through: the conversion
        // applies no clamp of its own.
        let rows = vec![row("cap.basic.fps", "144"), row("cap.adv.fps", "240")];
        let s = super::capture_engine_settings_from(&rows);
        assert_eq!(s.basic.fps, 144);
        assert_eq!(s.studio.fps, 240);
    }
}
