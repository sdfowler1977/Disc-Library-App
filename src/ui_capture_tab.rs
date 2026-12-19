// The Capture tab: a Basic (Automatic) vs Advanced Capture workspace.
// Basic records played video hands-free; Advanced adds the studio controls (scenes, layers,
// streaming outputs, AI camera/microphone effects, capture cards and encoder tuning).
// The automation, AI-assistance and upscaling controls are shared by both modes.
// Included inside ui.rs; matches the existing dark-slate PANEL/FIELD/CYAN/AMBER UI style.
impl App {
    /// A text field for the Advanced capture settings. Clicking it routes keyboard input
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
            if value.is_empty() {
                placeholder
            } else {
                value
            },
            13,
            false,
            if value.is_empty() { MUTED } else { WHITE },
        );
    }

    fn draw_capture_workspace(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let advanced = self.edit.extra.capture_mode == "advanced";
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
        // Header: title, the Basic/Advanced mode switch and the pending-changes actions.
        c.txt(24, 79, 130, "Capture", 21, true, WHITE);
        self.btn(
            c,
            170,
            76,
            110,
            34,
            "capmode:basic",
            "Basic",
            if !advanced { 2 } else { 0 },
        );
        self.btn(
            c,
            288,
            76,
            130,
            34,
            "capmode:advanced",
            "Advanced",
            if advanced { 2 } else { 0 },
        );
        // The header describes the selected capture-engine mode, so the mode buttons and the
        // line that explains them stay together.
        c.txt(434, 86, w - 664, self.mode_hint(), 12, false, SOFT);
        self.btn(c, w - 108, 74, 84, 32, "reset", "Reset", 0);
        self.btn(
            c,
            w - 216,
            74,
            100,
            32,
            "apply",
            if active > 0 { "Job running" } else { design::APPLY },
            1,
        );
        let top = 118;
        let ph = 384;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        // Left column: capture source, title, library and the record control (both modes).
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        c.txt(48, top + 14, 300, "Capture source", 15, true, WHITE);
        self.btn(c, 24 + lw - 120, top + 10, 96, 28, "capture_refresh", "Refresh", 0);
        let show_n = self.cap_sources.len().min(4);
        for i in 0..show_n {
            let src = &self.cap_sources[i];
            let label: String = src.label.chars().take(52).collect();
            self.btn(
                c,
                48,
                top + 50 + i as i32 * 36,
                lw - 48,
                32,
                &format!("cap_src:{i}"),
                &label,
                if i == self.cap_idx { 2 } else { 0 },
            );
        }
        if show_n == 0 {
            c.txt(
                48,
                top + 54,
                lw - 48,
                "No capture sources found. Press Refresh.",
                13,
                false,
                MUTED,
            );
        }
        // Capture-engine mode: what the recording engine follows. It sits beside the source
        // list because it decides how the selected source is captured.
        c.txt(48, top + 200, 90, "Mode", 14, true, WHITE);
        for (i, engine_mode) in crate::capture::CaptureMode::all().into_iter().enumerate() {
            self.btn(
                c,
                150 + i as i32 * 136,
                top + 194,
                130,
                32,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                if self.cap_mode == engine_mode { 2 } else { 0 },
            );
        }
        c.txt(48, top + 238, 90, "Title", 14, true, WHITE);
        let title = self.cap_title.clone();
        self.cap_field(c, 150, top + 232, lw - 150, 34, "capedit:", &title, "Stream Capture");
        c.txt(48, top + 284, 90, "Library", 14, true, WHITE);
        self.btn(
            c,
            150,
            top + 278,
            120,
            32,
            "cap_cat:movie",
            "Movies",
            if !self.cap_is_tv { 2 } else { 0 },
        );
        self.btn(
            c,
            278,
            top + 278,
            120,
            32,
            "cap_cat:tv",
            "TV Shows",
            if self.cap_is_tv { 2 } else { 0 },
        );
        let status_line = if let Some(ref cap) = self.capture {
            let secs = cap.elapsed().as_secs();
            let frames = cap.frames();
            format!("Recording {:02}:{:02}   ({frames} frames)", secs / 60, secs % 60)
        } else {
            let target_dir = if !self.cfg.dest.is_empty() {
                let lib = crate::library::Settings::load(std::path::Path::new(&self.cfg.dest));
                if self.cap_is_tv { lib.tv } else { lib.movies }
            } else {
                home()
            };
            format!("Destination: {}", target_dir.display())
        };
        c.txt(48, top + 322, lw - 48, &status_line, 12, false, SOFT);
        self.btn(
            c,
            48,
            top + 338,
            lw - 48,
            40,
            "capture_toggle",
            if self.capture.is_some() {
                "Stop capture"
            } else {
                "Start capture"
            },
            1,
        );
        // Right column: mode information (Basic) or the studio controls (Advanced).
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        if advanced {
            let fw = rw - 48;
            c.txt(rx + 24, top + 14, fw, "Studio", 15, true, WHITE);
            c.txt(rx + 24, top + 40, 200, "Scene", 13, true, WHITE);
            let scene = self.edit.extra.capture_scene.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 58,
                fw,
                30,
                "capedit:scene",
                &scene,
                "Main scene",
            );
            c.txt(rx + 24, top + 96, 200, "Source layers", 13, true, WHITE);
            let layers = self.edit.extra.capture_layers.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 114,
                fw,
                30,
                "capedit:layers",
                &layers,
                "Screen;Audio;Camera",
            );
            c.txt(rx + 24, top + 152, 200, "Stream output", 13, true, WHITE);
            let stream = self.edit.extra.capture_stream.clone();
            self.cap_field(
                c,
                rx + 24,
                top + 170,
                fw,
                30,
                "capedit:stream",
                &stream,
                "Local file only",
            );
            c.txt(rx + 24, top + 208, 200, "Capture card", 13, true, WHITE);
            let card = self.edit.extra.capture_card.clone();
            self.cap_field(c, rx + 24, top + 226, fw, 30, "capedit:card", &card, "Any input device");
            let hw2 = (fw - 8) / 2;
            self.toggle(
                c,
                rx + 24,
                top + 264,
                hw2,
                "cap_camfx",
                "AI camera effects",
                cam_fx,
            );
            self.toggle(
                c,
                rx + 24 + hw2 + 8,
                top + 264,
                hw2,
                "cap_micfx",
                "AI microphone effects",
                mic_fx,
            );
            c.txt(rx + 24, top + 308, 200, "Encoder tuning", 13, true, WHITE);
            let bw = (fw - 18) / 4;
            for (i, s) in ["Auto", "Speed", "Quality", "Low latency"]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    rx + 24 + i as i32 * (bw + 6),
                    top + 326,
                    bw,
                    26,
                    &format!("tune{i}"),
                    s,
                    if tune_sel == i { 2 } else { 0 },
                );
            }
            c.txt(
                rx + 24,
                top + 358,
                rw - 48,
                "Live studio workspace: scenes, layers and streaming outputs.",
                12,
                false,
                SOFT,
            );
        } else {
            c.txt(rx + 24, top + 14, rw - 48, "Basic Capture", 15, true, WHITE);
            c.txt(rx + 24, top + 52, rw - 48, "Records played video hands-free.", 13, false, SOFT);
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
        c.txt(ix, strip_y + 80, iw, "Everything runs locally when AI is off.", 12, false, MUTED);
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