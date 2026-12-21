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

    /// The monitor picker: every display the desktop reports as a toggle, the
    /// windows it carries, the manual region, the adviser's proposal and the
    /// physical crop the selection resolves to. Every change is carried into
    /// the product at once (see apply_cap_selection).
    fn draw_monitor_picker(&mut self, c: &mut Canvas, top: i32, lw: i32) {
        let left_w = 240;
        let right_x = 48 + left_w + 12;
        let right_w = lw - 48 - left_w - 12;
        // The displays, one toggle row each, in enumeration order.
        let rows: Vec<(usize, String, bool)> = self
            .cap_displays
            .iter()
            .map(|display| {
                let label: String = format!(
                    "Display {} · {} · {}x{}",
                    display.index,
                    display.name,
                    display.width,
                    display.height
                )
                .chars()
                .take(33)
                .collect();
                let on = self.cap_picks.get(display.index).copied().unwrap_or(false);
                (display.index, label, on)
            })
            .collect();
        let mut y = top + 44;
        for (index, label, on) in &rows {
            self.btn(
                c,
                48,
                y,
                left_w,
                24,
                &format!("cap_mon:{index}"),
                label,
                if *on { 2 } else { 0 },
            );
            y += 26;
        }
        if self.cap_displays.is_empty() {
            c.txt(48, y, left_w, "No displays found. Press Refresh.", 12, false, MUTED);
        }
        // The windows: the arrows cycle through them and the title carries the choice.
        let standing = self.cap_win_idx.unwrap_or(0);
        let title: String = self
            .cap_windows
            .get(standing)
            .map(|window| window.title.as_str())
            .unwrap_or("No windows")
            .chars()
            .take(20)
            .collect();
        let row = top + 44;
        self.btn(c, right_x, row, 26, 24, "cap_win_prev", "@back", 0);
        self.btn(
            c,
            right_x + 30,
            row,
            right_w - 60,
            24,
            "cap_win_toggle",
            &title,
            if self.cap_win_idx.is_some() { 2 } else { 0 },
        );
        self.btn(c, right_x + right_w - 26, row, 26, 24, "cap_win_next", "@go", 0);
        // The manual region and the adviser's proposal.
        let region_y = row + 30;
        let region = self.cap_region_text.clone();
        self.cap_field(
            c,
            right_x,
            region_y,
            right_w - 52,
            26,
            "capedit:region",
            &region,
            "Region (whole selection)",
        );
        self.btn(
            c,
            right_x + right_w - 48,
            region_y,
            48,
            26,
            "cap_region_clear",
            "Clear",
            0,
        );
        let ai_y = region_y + 30;
        self.btn(c, right_x, ai_y, 110, 26, "cap_ai_detect", "Detect region", 0);
        self.btn(
            c,
            right_x + 114,
            ai_y,
            right_w - 114,
            26,
            "cap_ai_accept",
            "Use proposed",
            0,
        );
        // The physical crop the selection resolves to, and the standing proposal.
        let crop_line = self.cap_crop_line();
        c.txt(right_x, ai_y + 30, right_w, &crop_line, 12, false, SOFT);
        if !self.cap_ai_text.is_empty() {
            c.txt(
                right_x,
                ai_y + 46,
                right_w,
                &format!("Proposal {} · advisory", self.cap_ai_text),
                12,
                false,
                AMBER,
            );
        }
    }

    /// The physical crop the picker's selection and region resolve to, as the
    /// line the picker shows under the controls.
    fn cap_crop_line(&self) -> String {
        let selection = self.cap_selection();
        let region = match crate::capture_select::parse_region(self.cap_region_text.trim()) {
            Ok(region) => Some(region),
            Err(_) => None,
        };
        let resolved = match crate::capture_select::resolve_selection(
            &selection,
            &self.cap_displays,
            &self.cap_windows,
            region,
            true,
        ) {
            Ok(resolved) => resolved,
            Err(e) => return e,
        };
        let owner = match &selection {
            crate::capture_select::SourceSelection::Monitor(index) => {
                self.cap_displays.get(*index)
            }
            crate::capture_select::SourceSelection::Monitors(indices) => {
                self.cap_displays.get(indices[0])
            }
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
                if display.bounds_are_logical {
                    display.scale_percent.max(1)
                } else {
                    100
                }
            })
            .unwrap_or(100);
        format!(
            "Crop {}x{} at {},{} · {}% scaling",
            resolved.width,
            resolved.height,
            resolved.grab.x,
            resolved.grab.y,
            scale
        )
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
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        // Left column: the monitor picker, title, library and the record control (both modes).
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        c.txt(48, top + 14, 300, "Monitor picker", 15, true, WHITE);
        self.btn(c, 24 + lw - 120, top + 10, 96, 28, "capture_refresh", "Refresh", 0);
        self.draw_monitor_picker(c, top, lw);
        // Capture-engine mode: what the recording engine follows. It sits beside the source
        // list because it decides how the selected source is captured.
        c.txt(48, top + 178, 90, "Mode", 14, true, WHITE);
        for (i, engine_mode) in crate::capture::CaptureMode::all().into_iter().enumerate() {
            self.btn(
                c,
                150 + i as i32 * 136,
                top + 174,
                130,
                28,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                if self.cap_mode == engine_mode { 2 } else { 0 },
            );
        }
        c.txt(48, top + 210, 90, "Title", 14, true, WHITE);
        let title = self.cap_title.clone();
        self.cap_field(
            c,
            150,
            top + 206,
            lw - 150,
            28,
            "capedit:",
            &title,
            "Stream Capture",
        );
        c.txt(48, top + 242, 90, "Library", 14, true, WHITE);
        self.btn(
            c,
            150,
            top + 238,
            120,
            28,
            "cap_cat:movie",
            "Movies",
            if !self.cap_is_tv { 2 } else { 0 },
        );
        self.btn(
            c,
            278,
            top + 238,
            120,
            28,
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
        c.txt(48, top + 270, lw - 48, &status_line, 12, false, SOFT);
        self.btn(
            c,
            48,
            top + 288,
            lw - 48,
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
