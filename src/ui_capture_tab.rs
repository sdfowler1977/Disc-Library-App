// The Capture tab: a Basic Mode and Professional Mode workspace.
// Basic records played video hands-free; Professional Mode adds the studio controls (scenes, layers,
// streaming outputs, AI camera/microphone effects, capture cards and encoder tuning).
// The automation, AI-assistance and upscaling controls are shared by both modes.
// Included inside ui.rs; matches the existing dark-slate PANEL/FIELD/CYAN/AMBER UI style.
impl App {
    /// A text field for the Professional Mode capture settings. Clicking it routes keyboard input
    /// (see App::input) into the matching setting through cap_editing.
    fn cap_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        key: &str,
        value: &str,
        placeholder: &str,
    ) {
        let hot = self.hit(c, x, y, w, h, key);
        let editing = self.cap_editing == key["capedit:".len()..];
        c.panel(
            x,
            y,
            w,
            h,
            8,
            FIELD,
            if hot || editing { CYAN } else { 0x30485e },
        );
        c.txt(
            x + 10,
            y + (h - 14) / 2,
            w - 20,
            if value.is_empty() { placeholder } else { value },
            13,
            false,
            if value.is_empty() { MUTED } else { WHITE },
        );
    }

    /// The monitor picker bound to `dazzle_monitor_picker`: paginated displays
    /// (never overlapping even with 6+ displays), restored `cap_src:i` capture
    /// source list, window selector, manual crop region + Reset/Apply,
    /// Detect/Use proposed, and live DPI framing and region mode controls.
    fn draw_monitor_picker(&mut self, c: &mut Canvas, top: i32, lw: i32) {
        const DISPLAYS_PER_PAGE: usize = 3;
        const SOURCES_PER_PAGE: usize = 2;

        let left_x = 40;
        let left_w = 244;
        let right_x = left_x + left_w + 12;
        let right_w = (24 + lw - 16) - right_x;

        // Displays header + All toggle + pagination when more than 3 displays exist.
        let total_displays = self.cap_displays.len();
        let display_pages = total_displays.div_ceil(DISPLAYS_PER_PAGE).max(1);
        if self.cap_display_page >= display_pages {
            self.cap_display_page = display_pages - 1;
        }
        let all_selected =
            !self.cap_picks.is_empty() && self.cap_picks.iter().all(|on| *on) && self.cap_win_idx.is_none();
        c.txt(left_x, top + 40, 84, "Displays", 12, true, SOFT);
        self.btn(
            c,
            left_x + 86,
            top + 38,
            38,
            18,
            "cap_mon_all",
            "All",
            if all_selected { 2 } else { 0 },
        );
        if total_displays > DISPLAYS_PER_PAGE {
            let page_text = format!("{}/{}", self.cap_display_page + 1, display_pages);
            self.btn(c, left_x + left_w - 86, top + 38, 22, 18, "cap_mon_prev", "<", 0);
            c.txt(left_x + left_w - 60, top + 40, 34, &page_text, 11, false, MUTED);
            self.btn(c, left_x + left_w - 22, top + 38, 22, 18, "cap_mon_next", ">", 0);
        }

        let start = self.cap_display_page * DISPLAYS_PER_PAGE;
        let end = (start + DISPLAYS_PER_PAGE).min(total_displays);
        let rows: Vec<(usize, String, bool)> = self.cap_displays[start..end]
            .iter()
            .map(|display| {
                let (pw, ph) = display.physical_size(self.cap_dpi_framing);
                let label: String = format!(
                    "D{} {} {}x{}",
                    display.index, display.name, pw, ph
                )
                .chars()
                .take(30)
                .collect();
                let on = self.cap_picks.get(display.index).copied().unwrap_or(false);
                (display.index, label, on)
            })
            .collect();
        for (slot, (index, label, on)) in rows.iter().enumerate() {
            let row_y = top + 58 + slot as i32 * 22;
            self.btn(
                c,
                left_x,
                row_y,
                left_w,
                20,
                &format!("cap_mon:{index}"),
                label,
                if *on { 2 } else { 0 },
            );
        }
        if total_displays == 0 {
            c.txt(left_x, top + 62, left_w, "No displays found. Press Refresh.", 12, false, MUTED);
        }

        // Restored Capture source list (`cap_src:i`), paginated so it never overlaps Mode.
        let total_sources = self.cap_sources.len();
        let src_pages = total_sources.div_ceil(SOURCES_PER_PAGE).max(1);
        if self.cap_src_page >= src_pages {
            self.cap_src_page = src_pages - 1;
        }
        c.txt(left_x, top + 126, 120, "Capture source", 12, true, SOFT);
        if total_sources > SOURCES_PER_PAGE {
            let page_text = format!("{}/{}", self.cap_src_page + 1, src_pages);
            self.btn(c, left_x + left_w - 86, top + 124, 22, 18, "cap_src_prev", "<", 0);
            c.txt(left_x + left_w - 60, top + 126, 34, &page_text, 11, false, MUTED);
            self.btn(c, left_x + left_w - 22, top + 124, 22, 18, "cap_src_next", ">", 0);
        }
        let src_start = self.cap_src_page * SOURCES_PER_PAGE;
        let src_end = (src_start + SOURCES_PER_PAGE).min(total_sources);
        let visible_sources: Vec<(usize, String)> = self.cap_sources[src_start..src_end]
            .iter()
            .enumerate()
            .map(|(offset, src)| {
                let idx = src_start + offset;
                let max_chars = if src_end - src_start == 1 { 30 } else { 15 };
                let label: String = src.label.chars().take(max_chars).collect();
                (idx, label)
            })
            .collect();
        if visible_sources.is_empty() {
            c.txt(left_x, top + 146, left_w, "No capture sources. Press Refresh.", 11, false, MUTED);
        } else {
            let count = visible_sources.len() as i32;
            let btn_w = (left_w - (count - 1) * 4) / count;
            for (slot, (idx, label)) in visible_sources.iter().enumerate() {
                self.btn(
                    c,
                    left_x + slot as i32 * (btn_w + 4),
                    top + 144,
                    btn_w,
                    22,
                    &format!("cap_src:{idx}"),
                    label,
                    if *idx == self.cap_idx { 2 } else { 0 },
                );
            }
        }

        // Right sub-column: window picker, manual crop region + Reset, Detect/Use/Apply,
        // live DPI framing toggle and region mode switch, and physical crop overlay summary.
        let standing = self.cap_win_idx.unwrap_or(0);
        let title: String = self
            .cap_windows
            .get(standing)
            .map(|window| window.title.as_str())
            .unwrap_or("No windows")
            .chars()
            .take(24)
            .collect();
        let row_win = top + 38;
        self.btn(c, right_x, row_win, 24, 22, "cap_win_prev", "@back", 0);
        self.btn(
            c,
            right_x + 28,
            row_win,
            right_w - 56,
            22,
            "cap_win_toggle",
            &title,
            if self.cap_win_idx.is_some() { 2 } else { 0 },
        );
        self.btn(c, right_x + right_w - 24, row_win, 24, 22, "cap_win_next", "@go", 0);

        let region_y = top + 64;
        let region = self.cap_region_text.clone();
        self.cap_field(
            c,
            right_x,
            region_y,
            right_w - 54,
            22,
            "capedit:region",
            &region,
            "Region (whole selection)",
        );
        self.btn(
            c,
            right_x + right_w - 50,
            region_y,
            50,
            22,
            "cap_region_clear",
            "Reset",
            0,
        );

        let ai_y = top + 90;
        let third_w = (right_w - 8) / 3;
        self.btn(c, right_x, ai_y, third_w, 22, "cap_ai_detect", "Detect crop", 0);
        self.btn(
            c,
            right_x + third_w + 4,
            ai_y,
            third_w,
            22,
            "cap_ai_accept",
            "Use proposed",
            0,
        );
        self.btn(
            c,
            right_x + (third_w + 4) * 2,
            ai_y,
            right_w - (third_w + 4) * 2,
            22,
            "cap_crop_apply",
            "Apply crop",
            if self.cap_picker.crop.is_some() { 2 } else { 0 },
        );

        // Live GUI controls for DPI framing and region mode.
        let opts_y = top + 116;
        let dpi_w = 132;
        let mode_w = (right_w - dpi_w - 8) / 2;
        self.btn(
            c,
            right_x,
            opts_y,
            dpi_w,
            22,
            "cap_dpi_framing",
            if self.cap_dpi_framing {
                "DPI framing: On"
            } else {
                "DPI framing: Off"
            },
            if self.cap_dpi_framing { 2 } else { 0 },
        );
        self.btn(
            c,
            right_x + dpi_w + 4,
            opts_y,
            mode_w,
            22,
            "cap_region_mode:manual",
            "Manual",
            if self.cap_region_mode == crate::capture_select::RegionMode::Manual {
                2
            } else {
                0
            },
        );
        self.btn(
            c,
            right_x + dpi_w + 4 + mode_w + 4,
            opts_y,
            right_w - (dpi_w + 4 + mode_w + 4),
            22,
            "cap_region_mode:ai",
            "AI crop",
            if self.cap_region_mode == crate::capture_select::RegionMode::Ai {
                2
            } else {
                0
            },
        );

        // Physical crop readout resolved through `dazzle_monitor_picker::crop_overlay`.
        let crop_line = self.cap_crop_line();
        c.txt(right_x, top + 142, right_w, &crop_line, 11, false, SOFT);
        if !self.cap_ai_text.is_empty() {
            c.txt(
                right_x,
                top + 156,
                right_w,
                &format!("Proposal {} · advisory", self.cap_ai_text),
                11,
                false,
                AMBER,
            );
        }
    }

    /// The physical crop the picker's selection, region, and DPI framing
    /// resolve to through `dazzle_monitor_picker`, as the line under the controls.
    fn cap_crop_line(&self) -> String {
        let selection = self.cap_selection();
        let region = match crate::capture_select::parse_region(self.cap_region_text.trim()) {
            Ok(region) => Some(region),
            Err(_) => self.cap_picker.crop.map(|crop| {
                (crop.left, crop.top, crop.width(), crop.height())
            }),
        };
        let resolved = match crate::capture_select::resolve_selection(
            &selection,
            &self.cap_displays,
            &self.cap_windows,
            region,
            self.cap_dpi_framing,
        ) {
            Ok(resolved) => resolved,
            Err(e) => return e,
        };
        let layout = self.cap_picker_layout();
        let overlay = self.cap_picker.crop.and_then(|crop| {
            crate::dazzle_monitor_picker::crop_overlay(&layout, self.cap_picker.focus, &crop).ok()
        });
        let owner = match &selection {
            crate::capture_select::SourceSelection::Monitor(index) => {
                self.cap_displays.get(*index)
            }
            crate::capture_select::SourceSelection::Monitors(indices) => {
                self.cap_displays.get(indices[0])
            }
            crate::capture_select::SourceSelection::DisplayId(id) => {
                self.cap_displays.iter().find(|d| d.matches_id(id))
            }
            crate::capture_select::SourceSelection::DisplayIds(ids) => ids
                .first()
                .and_then(|id| self.cap_displays.iter().find(|d| d.matches_id(id))),
            crate::capture_select::SourceSelection::Primary => self
                .cap_displays
                .iter()
                .find(|display| display.primary)
                .or_else(|| self.cap_displays.first()),
            crate::capture_select::SourceSelection::Window(id) => self
                .cap_windows
                .iter()
                .find(|window| window.id == *id)
                .and_then(|window| window.monitor_index)
                .and_then(|index| self.cap_displays.get(index))
                .or_else(|| self.cap_displays.first()),
            crate::capture_select::SourceSelection::Auto
            | crate::capture_select::SourceSelection::All => self
                .cap_displays
                .iter()
                .find(|display| display.primary)
                .or_else(|| self.cap_displays.first()),
        };
        let scale = owner
            .map(|display| {
                if self.cap_dpi_framing && display.bounds_are_logical {
                    display.scale_percent.max(1)
                } else {
                    100
                }
            })
            .unwrap_or(100);
        let mode_label = self.cap_region_mode.as_str();
        let (w, h, x, y) = if let Some(crop) = overlay.filter(|_| region.is_none()) {
            (crop.width(), crop.height(), resolved.scope.x + crop.left, resolved.scope.y + crop.top)
        } else {
            (resolved.width, resolved.height, resolved.grab.x, resolved.grab.y)
        };
        format!("Crop {w}x{h} at {x},{y} · {scale}% · {mode_label}")
    }

    fn draw_capture_workspace(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let professional = crate::overrides::capture_mode_is_advanced(&self.edit.extra);
        let cam_fx = self.edit.extra.capture_camera_fx;
        let mic_fx = self.edit.extra.capture_mic_fx;
        let tune_sel = match self.edit.extra.capture_encoder_tune.as_str() {
            "speed" => 1,
            "quality" => 2,
            "low_latency" => 3,
            _ => 0,
        };
        let mode = if self.edit.queen {
            3
        } else if self.edit.remote {
            2
        } else {
            self.edit.detail as usize
        };
        // Header: title, the mode switch and the pending-changes actions.
        c.txt(24, 79, 130, "Capture", 21, true, WHITE);
        self.btn(
            c,
            170,
            76,
            110,
            34,
            "capmode:basic",
            "Basic Mode",
            if !professional { 2 } else { 0 },
        );
        self.btn(
            c,
            288,
            76,
            164,
            34,
            "capmode:professional",
            "Professional Mode",
            if professional { 2 } else { 0 },
        );
        // The header describes the selected capture-engine mode, so the mode buttons and the
        // line that explains them stay together.
        c.txt(465, 86, w - 695, self.mode_hint(), 12, false, SOFT);
        self.btn(c, w - 108, 74, 84, 32, "reset", "Reset", 0);
        self.btn(
            c,
            w - 216,
            74,
            100,
            32,
            "apply",
            if active > 0 {
                "Job running"
            } else {
                design::APPLY
            },
            1,
        );
        let top = 118;
        let ph = 320;
        let lw = 576;
        let rx = 24 + lw + 16;
        let rw = w - rx - 24;
        // Left column: the monitor picker, capture sources, title, library and record control.
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        let picker_title = self
            .cap_picker_decl
            .as_ref()
            .map(|decl| decl.title.clone())
            .unwrap_or_else(|| "Capture monitor picker".to_owned());
        c.txt(40, top + 12, 300, &picker_title, 15, true, WHITE);
        self.btn(c, 24 + lw - 92, top + 10, 76, 24, "capture_refresh", "Refresh", 0);
        self.draw_monitor_picker(c, top, lw);
        // Capture-engine mode: what the recording engine follows.
        c.txt(40, top + 178, 86, "Mode", 14, true, WHITE);
        for (i, engine_mode) in crate::capture::CaptureMode::all().into_iter().enumerate() {
            self.btn(
                c,
                134 + i as i32 * 150,
                top + 174,
                144,
                26,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                if self.cap_mode == engine_mode { 2 } else { 0 },
            );
        }
        c.txt(40, top + 209, 86, "Title", 14, true, WHITE);
        let title = self.cap_title.clone();
        self.cap_field(
            c,
            134,
            top + 205,
            lw - 126,
            26,
            "capedit:",
            &title,
            "Stream Capture",
        );
        c.txt(40, top + 240, 86, "Library", 14, true, WHITE);
        self.btn(
            c,
            134,
            top + 236,
            120,
            26,
            "cap_cat:movie",
            "Movies",
            if !self.cap_is_tv { 2 } else { 0 },
        );
        self.btn(
            c,
            262,
            top + 236,
            120,
            26,
            "cap_cat:tv",
            "TV Shows",
            if self.cap_is_tv { 2 } else { 0 },
        );
        let status_line = if let Some(ref cap) = self.capture {
            let secs = cap.elapsed().as_secs();
            let frames = cap.frames();
            format!(
                "Recording {:02}:{:02}   ({frames} frames)",
                secs / 60,
                secs % 60
            )
        } else {
            let target_dir = if !self.cfg.dest.is_empty() {
                let lib = crate::library::Settings::load(std::path::Path::new(&self.cfg.dest));
                if self.cap_is_tv {
                    lib.tv
                } else {
                    lib.movies
                }
            } else {
                home()
            };
            format!("Destination: {}", target_dir.display())
        };
        c.txt(40, top + 267, lw - 32, &status_line, 12, false, SOFT);
        self.btn(
            c,
            40,
            top + 286,
            lw - 32,
            28,
            "capture_toggle",
            if self.capture.is_some() {
                "Stop capture"
            } else {
                "Start capture"
            },
            1,
        );
        // Right column: mode information (Basic) or the studio controls (Professional Mode).
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        if professional {
            let fw = rw - 48;
            c.txt(rx + 24, top + 14, fw, "Studio", 15, true, WHITE);
            c.txt(rx + 24, top + 34, 200, "Scene", 13, true, WHITE);
            let scene = self.edit.extra.capture_scene.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 50,
                fw,
                28,
                "capedit:scene",
                &scene,
                "Main scene",
            );
            c.txt(rx + 24, top + 84, 200, "Source layers", 13, true, WHITE);
            let layers = self.edit.extra.capture_layers.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 100,
                fw,
                28,
                "capedit:layers",
                &layers,
                "Screen;Audio;Camera",
            );
            c.txt(rx + 24, top + 134, 200, "Stream output", 13, true, WHITE);
            let stream = self.edit.extra.capture_stream.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 150,
                fw,
                28,
                "capedit:stream",
                &stream,
                "Local file only",
            );
            c.txt(rx + 24, top + 184, 200, "Capture card", 13, true, WHITE);
            let card = self.edit.extra.capture_card.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 200,
                fw,
                28,
                "capedit:card",
                &card,
                "Any input device",
            );
            let hw2 = (fw - 8) / 2;
            self.toggle(
                c,
                rx + 24,
                top + 236,
                hw2,
                "cap_camfx",
                "AI camera effects",
                cam_fx,
            );
            self.toggle(
                c,
                rx + 24 + hw2 + 8,
                top + 236,
                hw2,
                "cap_micfx",
                "AI microphone effects",
                mic_fx,
            );
            c.txt(rx + 24, top + 276, 200, "Encoder tuning", 13, true, WHITE);
            let bw = (fw - 18) / 4;
            for (i, s) in ["Auto", "Speed", "Quality", "Low latency"]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    rx + 24 + i as i32 * (bw + 6),
                    top + 292,
                    bw,
                    26,
                    &format!("tune{i}"),
                    s,
                    if tune_sel == i { 2 } else { 0 },
                );
            }
        } else {
            c.txt(rx + 24, top + 14, rw - 48, "Basic Mode", 15, true, WHITE);
            c.txt(
                rx + 24,
                top + 52,
                rw - 48,
                "Records played video hands-free.",
                13,
                false,
                SOFT,
            );
            c.txt(
                rx + 24,
                top + 76,
                rw - 48,
                "Saves a clean, cropped and upscaled copy to your movie folder.",
                13,
                false,
                SOFT,
            );
            c.txt(
                rx + 24,
                top + 100,
                rw - 48,
                "The automation, AI and upscaling controls below work in both capture modes.",
                13,
                false,
                SOFT,
            );
        }
        // The recording settings every capture mode runs with. The rate, the
        // frame rate, the rate control, the codec, the keyframe timing and
        // the audio tracks are all runtime values: the controls carry them
        // through uncapped, and the command line outranks whatever is chosen
        // here.
        let band_y = top + ph + 4;
        let band_h = 64;
        c.panel(24, band_y, w - 48, band_h, 14, PANEL, LINE);
        c.txt(
            40,
            band_y + 4,
            500,
            "RECORDING SETTINGS — EVERY CAPTURE MODE",
            12,
            true,
            SOFT,
        );
        // The recording settings the capture will really run with: the GUI's
        // choices promoted over the persisted settings, so the buttons show
        // what the recording uses.
        let mut cap_settings = crate::screen_capture::config::EngineSettings::load();
        crate::screen_capture::settings::promote_extra(&mut cap_settings, &self.edit.extra);
        let rc_sel = cap_settings.basic.rate_control.trim().to_lowercase();
        let codec_sel = cap_settings.basic.video_codec.trim().to_lowercase();
        let timing_sel = cap_settings.basic.timing.trim().to_lowercase();
        let container_sel = "mp4";
        let row_y = band_y + 34;
        c.txt(40, band_y + 20, 130, "Bitrate (kbps)", 12, true, WHITE);
        let bitrate = self.edit.extra.capture_video_bitrate_kbps.clone();
        self.cap_field(c, 40, row_y, 120, 28, "capedit:bitrate", &bitrate, "8000");
        c.txt(172, band_y + 20, 130, "FPS", 12, true, WHITE);
        let fps = self.edit.extra.capture_fps.clone();
        self.cap_field(c, 172, row_y, 64, 28, "capedit:fps", &fps, "30");
        c.txt(248, band_y + 20, 140, "Rate control", 12, true, WHITE);
        self.btn(
            c,
            248,
            row_y,
            46,
            26,
            "caprc:cbr",
            "CBR",
            if rc_sel == "cbr" { 2 } else { 0 },
        );
        self.btn(
            c,
            298,
            row_y,
            46,
            26,
            "caprc:vbr",
            "VBR",
            if rc_sel == "vbr" { 2 } else { 0 },
        );
        self.btn(
            c,
            348,
            row_y,
            46,
            26,
            "caprc:cqp",
            "CQP",
            if rc_sel == "cqp" { 2 } else { 0 },
        );
        self.btn(
            c,
            398,
            row_y,
            100,
            26,
            "caprc:lossless",
            "Lossless",
            if rc_sel == "lossless" { 2 } else { 0 },
        );
        c.txt(510, band_y + 20, 120, "Codec", 12, true, WHITE);
        self.btn(
            c,
            510,
            row_y,
            68,
            26,
            "capcodec:h264",
            "H.264",
            if codec_sel == "h264" { 2 } else { 0 },
        );
        self.btn(
            c,
            582,
            row_y,
            56,
            26,
            "capcodec:hevc",
            "HEVC",
            if codec_sel == "hevc" { 2 } else { 0 },
        );
        self.btn(
            c,
            642,
            row_y,
            48,
            26,
            "capcodec:av1",
            "AV1",
            if codec_sel == "av1" { 2 } else { 0 },
        );
        c.txt(702, band_y + 20, 100, "Timing", 12, true, WHITE);
        self.btn(
            c,
            702,
            row_y,
            46,
            26,
            "captiming:cfr",
            "CFR",
            if timing_sel == "cfr" { 2 } else { 0 },
        );
        self.btn(
            c,
            752,
            row_y,
            46,
            26,
            "captiming:vfr",
            "VFR",
            if timing_sel == "vfr" { 2 } else { 0 },
        );
        c.txt(810, band_y + 20, 120, "Container", 12, true, WHITE);
        self.btn(
            c,
            810,
            row_y,
            46,
            26,
            "capcontainer:mp4",
            "MP4",
            if container_sel == "mp4" { 2 } else { 0 },
        );
        c.txt(918, band_y + 20, 260, "Audio tracks", 12, true, WHITE);
        let tracks = self.edit.extra.capture_audio_tracks.clone();
        self.cap_field(
            c,
            918,
            row_y,
            (w - 40) - 918,
            28,
            "capedit:audio_tracks",
            &tracks,
            "aac:48000:2:16:192",
        );

        // Shared control strip: automation, AI assistance and the upscaling pipeline.
        // Anchored above the status bar, below the two content columns.
        let strip_y = h - 242;
        let gw = (w - 96) / 3;
        let iw = gw - 32;
        for gx in [24, 24 + gw + 24, 24 + 2 * (gw + 24)] {
            c.panel(gx, strip_y, gw, 190, 14, PANEL, LINE);
        }
        let ix = 24 + 16;
        c.txt(ix, strip_y + 10, iw, "Automation", 14, true, WHITE);
        self.toggle(
            c,
            ix,
            strip_y + 34,
            iw,
            "capautorec",
            "Start recording automatically",
            self.edit.extra.capture_auto_record,
        );
        self.toggle(
            c,
            ix,
            strip_y + 76,
            iw,
            "auto",
            design::AUTO_START_ON_INSERT,
            self.edit.auto,
        );
        self.toggle(
            c,
            ix,
            strip_y + 118,
            iw,
            "eject",
            if self.edit.queen {
                "Eject after saving"
            } else {
                design::EJECT_AFTER_READING
            },
            self.edit.eject,
        );
        let ix = 24 + (gw + 24) + 16;
        c.txt(ix, strip_y + 10, iw, "AI assistance", 14, true, WHITE);
        self.toggle(
            c,
            ix,
            strip_y + 34,
            iw,
            "aifx",
            "Enable AI assistance",
            self.edit.extra.ai_assist,
        );
        c.txt(
            ix,
            strip_y + 80,
            iw,
            "Everything runs locally when AI is off.",
            12,
            false,
            MUTED,
        );
        let bw = (iw - 18) / 4;
        for (i, s) in ["Standard", "Adaptive", "AI worker", "AI DVD"]
            .iter()
            .enumerate()
        {
            self.btn(
                c,
                ix + i as i32 * (bw + 6),
                strip_y + 102,
                bw,
                30,
                &format!("mode{i}"),
                s,
                if mode == i { 2 } else { 0 },
            )
        }
        c.txt(
            ix,
            strip_y + 140,
            iw,
            [
                "Resize without extra sharpening.",
                "Learn a detail filter from the current film.",
                "Uses your selected worker in Connections.",
                "DVD Play  /  configured AI",
            ][mode],
            12,
            false,
            SOFT,
        );
        let ix = 24 + 2 * (gw + 24) + 16;
        c.txt(ix, strip_y + 10, iw, "Upscaling pipeline", 14, true, WHITE);
        let bw = (iw - 16) / 3;
        for (i, (s, n)) in [("Source", 0), ("1080p", 1080), ("4K", 2160)]
            .iter()
            .enumerate()
        {
            self.btn(
                c,
                ix + i as i32 * (bw + 8),
                strip_y + 34,
                bw,
                32,
                &format!("size{n}"),
                s,
                if self.edit.height == *n { 2 } else { 0 },
            )
        }
        self.toggle(
            c,
            ix,
            strip_y + 80,
            iw,
            "hw",
            "Prefer hardware encoding",
            self.edit.hw,
        );
    }
}
