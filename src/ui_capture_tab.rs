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
        // Left column: capture source, title, library and the record control (both modes).
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        c.txt(48, top + 14, 300, "Capture source", 15, true, WHITE);
        self.btn(
            c,
            24 + lw - 120,
            top + 10,
            96,
            28,
            "capture_refresh",
            "Refresh",
            0,
        );
        let show_n = self.cap_sources.len().min(4);
        for i in 0..show_n {
            let src = &self.cap_sources[i];
            let label: String = src.label.chars().take(52).collect();
            self.btn(
                c,
                48,
                top + 46 + i as i32 * 32,
                lw - 48,
                28,
                &format!("cap_src:{i}"),
                &label,
                if i == self.cap_idx { 2 } else { 0 },
            );
        }
        if show_n == 0 {
            c.txt(
                48,
                top + 50,
                lw - 48,
                "No capture sources found. Press Refresh.",
                13,
                false,
                MUTED,
            );
        }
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
        let pb_label = self
            .pb_list
            .get(self.pb_idx)
            .map(|name| format!("Run: {name}"))
            .unwrap_or_else(|| "No playbooks".into());
        self.btn(c, ix, strip_y + 158, 30, 26, "cap_pb_prev", "<", 0);
        self.btn(
            c,
            ix + 34,
            strip_y + 158,
            iw - 150,
            26,
            "cap_pb_run",
            &pb_label,
            if self.pb_list.is_empty() { 3 } else { 2 },
        );
        self.btn(c, ix + iw - 112, strip_y + 158, 30, 26, "cap_pb_next", ">", 0);
        self.btn(c, ix + iw - 78, strip_y + 158, 78, 26, "cap_pb_open", "Playbooks", 0);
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
        self.btn(
            c,
            ix,
            strip_y + 124,
            iw,
            26,
            "cap_hk_open",
            "Hotkeys & Macros",
            if !self.hk_profile.bindings.is_empty() || !self.hk_profile.macros.is_empty() {
                2
            } else {
                0
            },
        );
        let macro_label = self
            .hk_profile
            .macros
            .get(self.hk_macro_idx)
            .map(|m| format!("Run macro: {}", m.name))
            .unwrap_or_else(|| "No macros".into());
        self.btn(c, ix, strip_y + 158, 30, 26, "cap_macro_prev", "<", 0);
        self.btn(
            c,
            ix + 34,
            strip_y + 158,
            iw - 68,
            26,
            "cap_macro_run",
            &macro_label,
            if self.hk_profile.macros.is_empty() { 3 } else { 2 },
        );
        self.btn(c, ix + iw - 30, strip_y + 158, 30, 26, "cap_macro_next", ">", 0);
    }

    fn studio_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        action: &str,
        active: bool,
        value: &str,
        placeholder: &str,
    ) {
        let hot = self.hit(c, x, y, w, h, action);
        c.panel(x, y, w, h, 8, FIELD, if hot || active { CYAN } else { 0x30485e });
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

    fn draw_playbook_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = mix(*p, 0x050a12, 0.72);
        }
        let sw = (w - 48).min(860);
        let sh = (h - 48).min(620);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 24;
        let span = sw - 48;
        let right = x + span;
        let bottom = t + sh;
        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(x, t + 18, span - 160, "Capture Playbooks", 22, true, WHITE);
        self.btn(c, right - 92, t + 16, 92, 32, "pb:close", "Close", 0);
        self.btn(c, right - 196, t + 16, 96, 32, "pb:refresh", "Refresh", 0);
        self.toggle(
            c,
            x,
            t + 58,
            span,
            "pb:auto_toggle",
            "Evaluate playbook triggers automatically on studio events",
            self.pb_auto,
        );
        let list_w = 240;
        let edit_x = x + list_w + 18;
        let edit_w = span - list_w - 18;
        c.txt(x, t + 104, list_w, "Saved playbooks", 14, true, CYAN);
        let list = self.pb_list.clone();
        for (idx, name) in list.iter().take(7).enumerate() {
            self.btn(
                c,
                x,
                t + 128 + idx as i32 * 36,
                list_w,
                30,
                &format!("pb:select:{idx}"),
                name,
                if idx == self.pb_idx { 2 } else { 0 },
            );
        }
        if list.is_empty() {
            c.txt(x, t + 132, list_w, "No saved playbooks yet.", 13, false, MUTED);
        }
        self.btn(c, x, bottom - 56, 114, 34, "pb:new", "New playbook", 0);
        self.btn(
            c,
            x + 122,
            bottom - 56,
            118,
            34,
            "pb:run",
            "Run selected",
            if list.is_empty() { 3 } else { 1 },
        );
        c.txt(edit_x, t + 104, edit_w, "Playbook file stem", 13, true, WHITE);
        let pb_name = self.pb_name.clone();
        self.studio_field(
            c,
            edit_x,
            t + 124,
            edit_w,
            32,
            "pb:edit:name",
            self.pb_editing == "name",
            &pb_name,
            "studio-rule",
        );
        c.txt(edit_x, t + 168, edit_w, "Trigger condition (when)", 13, true, WHITE);
        let pb_when = self.pb_when.clone();
        self.studio_field(
            c,
            edit_x,
            t + 188,
            edit_w,
            32,
            "pb:edit:when",
            self.pb_editing == "when",
            &pb_when,
            "capture.running == true",
        );
        c.txt(edit_x, t + 232, edit_w, "Action command", 13, true, WHITE);
        let pb_action = self.pb_action.clone();
        self.studio_field(
            c,
            edit_x,
            t + 252,
            edit_w,
            32,
            "pb:edit:action",
            self.pb_editing == "action",
            &pb_action,
            "audio_gain track=1 gain_db=\"-3\"",
        );
        c.txt(
            edit_x,
            t + 298,
            edit_w,
            "Runtime variables: scene, capture.running, encoder.codec, container, audio.level, video.mean_luma",
            12,
            false,
            SOFT,
        );
        self.btn(c, edit_x, t + 332, 160, 36, "pb:save", "Save playbook", 1);
        let note = self.pb_note.clone();
        c.txt(edit_x, bottom - 52, edit_w, &note, 13, false, AMBER);
    }

    fn draw_hotkey_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = mix(*p, 0x050a12, 0.72);
        }
        let sw = (w - 48).min(880);
        let sh = (h - 48).min(640);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 24;
        let span = sw - 48;
        let right = x + span;
        let bottom = t + sh;
        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(x, t + 18, span - 220, "Hotkeys & Macros", 22, true, WHITE);
        self.btn(c, right - 92, t + 16, 92, 32, "hk:close", "Close", 0);
        self.btn(c, right - 204, t + 16, 104, 32, "hk:load", "Load profile", 0);
        let half = (span - 16) / 2;
        self.toggle(c, x, t + 58, half, "hk:toggle_enabled", "Enable hotkeys", self.hk_enabled);
        self.toggle(
            c,
            x + half + 16,
            t + 58,
            half,
            "hk:toggle_rules",
            "Auto scene rules",
            self.hk_auto_rules,
        );
        let op_names = [
            "Switch scene",
            "Toggle mute",
            "Flush replay",
            "Toggle record",
            "Toggle stream",
            "Run macro",
        ];
        let op_label = op_names[self.hk_op_idx % op_names.len()];
        c.txt(x, t + 104, half, "Key stroke", 13, true, WHITE);
        let stroke = self.hk_stroke.clone();
        self.studio_field(
            c,
            x,
            t + 124,
            half,
            30,
            "hk:edit:stroke",
            self.hk_editing == "stroke",
            &stroke,
            "control+shift+m",
        );
        c.txt(x + half + 16, t + 104, half, "Operation & target", 13, true, WHITE);
        self.btn(c, x + half + 16, t + 124, 150, 30, "hk:op_cycle", op_label, 2);
        let target = self.hk_target.clone();
        self.studio_field(
            c,
            x + half + 174,
            t + 124,
            half - 158,
            30,
            "hk:edit:target",
            self.hk_editing == "target",
            &target,
            "Scene or macro name",
        );
        self.btn(c, x, t + 164, 150, 32, "hk:add_binding", "Add binding", 1);
        c.txt(x + 166, t + 164, 100, "Macro name", 12, true, SOFT);
        let mname = self.hk_macro_name.clone();
        self.studio_field(
            c,
            x + 166,
            t + 180,
            180,
            30,
            "hk:edit:macro_name",
            self.hk_editing == "macro_name",
            &mname,
            "studio-macro",
        );
        c.txt(x + 356, t + 164, 80, "Delay ms", 12, true, SOFT);
        let mdelay = self.hk_macro_delay.clone();
        self.studio_field(
            c,
            x + 356,
            t + 180,
            90,
            30,
            "hk:edit:delay",
            self.hk_editing == "delay",
            &mdelay,
            "0",
        );
        self.btn(c, x + 456, t + 180, 140, 30, "hk:add_macro_step", "Add macro step", 0);
        self.btn(c, x + 604, t + 180, 130, 30, "hk:run_macro", "Run macro", 2);

        c.txt(
            x,
            t + 222,
            span,
            &format!(
                "Bindings ({})   /   Macros ({})   /   Scene rules ({})",
                self.hk_profile.bindings.len(),
                self.hk_profile.macros.len(),
                self.hk_profile.rules.len()
            ),
            13,
            true,
            CYAN,
        );
        let bindings = self.hk_profile.bindings.clone();
        for (idx, binding) in bindings.iter().take(6).enumerate() {
            let y = t + 248 + idx as i32 * 36;
            c.txt(
                x,
                y + 6,
                span - 110,
                &format!("{}   ->   {}", binding.stroke, binding.operation.to_json()),
                13,
                false,
                WHITE,
            );
            self.btn(
                c,
                right - 96,
                y,
                96,
                30,
                &format!("hk:del_binding:{idx}"),
                "Remove",
                0,
            );
        }
        self.btn(c, x, bottom - 56, 152, 36, "hk:save", "Save profile", 1);
        let note = self.hk_note.clone();
        c.txt(x + 168, bottom - 48, span - 168, &note, 13, false, AMBER);
    }

    fn playbook_action(&mut self, action: &str) -> R<()> {
        match action {
            "close" => {
                self.pb_open = false;
                self.pb_editing.clear();
            }
            "refresh" => {
                self.refresh_playbooks_state();
                self.pb_note = format!("Loaded {} playbook(s).", self.pb_list.len());
            }
            "auto_toggle" => {
                self.pb_auto = !self.pb_auto;
                let _ = crate::engine_cli::settings_command(&[
                    "--settings-set".to_owned(),
                    format!("playbooks.auto_trigger={}", self.pb_auto),
                ])?;
                self.pb_note = if self.pb_auto {
                    "Automatic event triggers enabled.".into()
                } else {
                    "Automatic event triggers paused.".into()
                };
            }
            "new" => {
                self.pb_name = "new-playbook".into();
                self.pb_when = "capture.running == true".into();
                self.pb_action = "audio_gain track=1 gain_db=\"-3\"".into();
                self.pb_editing = "name".into();
                self.all = true;
                self.pb_note = "Edit fields and press Save playbook.".into();
            }
            "save" => {
                let stem = self.pb_name.trim().trim_end_matches(".md").to_owned();
                if stem.is_empty()
                    || !stem
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                {
                    return Err("Playbook name may carry letters, digits, dashes and underscores only.".into());
                }
                let when = self.pb_when.trim();
                let act = self.pb_action.trim();
                let mut doc = format!("# {stem}\n\n");
                if !when.is_empty() {
                    doc.push_str(&format!("```trigger\nname: {stem}\nwhen: {when}\n```\n\n"));
                }
                if !act.is_empty() {
                    doc.push_str(&format!("```action\n{act}\n```\n"));
                }
                crate::capture_playbooks::Playbook::parse(&doc).map_err(|e| e.to_string())?;
                let reg = crate::engine_cli::runtime_settings().unwrap_or_default();
                let dir = reg
                    .get_text("playbooks.directory")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| home().join("capture-playbooks"));
                fs::create_dir_all(&dir).msg()?;
                fs::write(dir.join(format!("{stem}.md")), doc).msg()?;
                self.refresh_playbooks_state();
                if let Some(pos) = self.pb_list.iter().position(|n| n == &stem) {
                    self.pb_idx = pos;
                }
                self.pb_note = format!("Saved playbook {stem}.");
                self.status = self.pb_note.clone();
            }
            "run" => {
                let Some(name) = self.pb_list.get(self.pb_idx).cloned() else {
                    return Err("Save or select a playbook first.".into());
                };
                let report = self.mcp.run_studio_playbook(&name)?;
                self.pb_note = format!(
                    "Ran {}: {} trigger(s), {} action(s), {} failure(s).",
                    report["playbook"].as_str().unwrap_or(&name),
                    report["triggers_fired"].as_array().map_or(0, Vec::len),
                    report["actions_run"].as_u64().unwrap_or(0),
                    report["failures"].as_array().map_or(0, Vec::len)
                );
                self.status = self.pb_note.clone();
            }
            _ if action.starts_with("select:") => {
                let idx = action["select:".len()..].parse::<usize>().unwrap_or(0);
                if let Some(stem) = self.pb_list.get(idx).cloned() {
                    self.pb_idx = idx;
                    self.pb_name = stem.clone();
                    let reg = crate::engine_cli::runtime_settings().unwrap_or_default();
                    let dir = reg
                        .get_text("playbooks.directory")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .map(PathBuf::from)
                        .unwrap_or_else(|| home().join("capture-playbooks"));
                    if let Ok(text) = fs::read_to_string(dir.join(format!("{stem}.md"))) {
                        if let Ok(pb) = crate::capture_playbooks::Playbook::parse(&text) {
                            if let Some(trig) = pb.triggers.first() {
                                self.pb_when = trig.when.source().to_owned();
                                if let Some(act) = trig.actions.first() {
                                    let args = act
                                        .arguments
                                        .iter()
                                        .map(|(k, v)| format!("{k}=\"{v}\""))
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                    self.pb_action = if args.is_empty() {
                                        act.command.clone()
                                    } else {
                                        format!("{} {args}", act.command)
                                    };
                                }
                            }
                        }
                    }
                    self.pb_note = format!("Selected playbook {stem}.");
                }
            }
            _ if action.starts_with("edit:") => {
                self.pb_editing = action["edit:".len()..].into();
                self.all = true;
            }
            _ => {}
        }
        Ok(())
    }

    fn current_hotkey_operation(&self) -> R<crate::hotkey_macros::Operation> {
        use crate::hotkey_macros::Operation;
        let target = self.hk_target.trim().to_owned();
        Ok(match self.hk_op_idx % 6 {
            0 => {
                if target.is_empty() {
                    return Err("Enter a target scene name.".into());
                }
                Operation::SwitchScene { scene: target }
            }
            1 => Operation::ToggleSourceMute,
            2 => Operation::FlushReplayBuffer,
            3 => Operation::ToggleRecording,
            4 => Operation::ToggleStreaming,
            _ => {
                if target.is_empty() {
                    return Err("Enter a target macro name.".into());
                }
                Operation::RunMacro { name: target }
            }
        })
    }

    fn hotkey_action(&mut self, action: &str) -> R<()> {
        use crate::hotkey_macros::{Binding, KeyStroke, Macro, MacroStep};
        match action {
            "close" => {
                self.hk_open = false;
                self.hk_editing.clear();
            }
            "toggle_enabled" => {
                self.hk_enabled = !self.hk_enabled;
                let _ = crate::engine_cli::settings_command(&[
                    "--settings-set".to_owned(),
                    format!("hotkeys.enabled={}", self.hk_enabled),
                ])?;
                self.hk_note = if self.hk_enabled {
                    "Hotkey dispatch enabled.".into()
                } else {
                    "Hotkey dispatch paused.".into()
                };
            }
            "toggle_rules" => {
                self.hk_auto_rules = !self.hk_auto_rules;
                let _ = crate::engine_cli::settings_command(&[
                    "--settings-set".to_owned(),
                    format!("hotkeys.auto_scene_rules={}", self.hk_auto_rules),
                ])?;
                self.hk_note = if self.hk_auto_rules {
                    "Automatic scene rules enabled.".into()
                } else {
                    "Automatic scene rules paused.".into()
                };
            }
            "op_cycle" => {
                self.hk_op_idx = (self.hk_op_idx + 1) % 6;
            }
            "add_binding" => {
                let stroke = KeyStroke::parse(self.hk_stroke.trim())?;
                let operation = self.current_hotkey_operation()?;
                let mut draft = self.hk_profile.clone();
                draft.bindings.retain(|b| b.stroke != stroke);
                draft.bindings.push(Binding {
                    stroke: stroke.clone(),
                    operation,
                });
                draft.validate()?;
                self.hk_profile = draft;
                self.hk_note = format!("Added binding {stroke}.");
            }
            "add_macro_step" => {
                let name = self.hk_macro_name.trim().to_owned();
                if name.is_empty() {
                    return Err("Enter a macro name.".into());
                }
                let delay_ms = self
                    .hk_macro_delay
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| "Macro delay must be a non-negative integer in milliseconds.")?;
                let operation = self.current_hotkey_operation()?;
                let mut draft = self.hk_profile.clone();
                if let Some(existing) = draft.macros.iter_mut().find(|m| m.name == name) {
                    existing.steps.push(MacroStep { delay_ms, operation });
                } else {
                    draft.macros.push(Macro {
                        name: name.clone(),
                        steps: vec![MacroStep { delay_ms, operation }],
                    });
                }
                draft.validate()?;
                self.hk_profile = draft;
                self.hk_note = format!("Added step to macro {name}.");
            }
            "run_macro" => {
                let name = self.hk_macro_name.trim().to_owned();
                if name.is_empty() {
                    return Err("Enter a macro name to run.".into());
                }
                self.hk_profile.validate()?;
                let _ = self
                    .mcp
                    .load_studio_hotkey_profile(&serde_json::json!({"profile": self.hk_profile.to_json()}))?;
                let result = self.mcp.run_studio_macro(&name, None)?;
                self.hk_note = format!(
                    "Macro {name} ran {} action(s).",
                    result["actions_run"].as_u64().unwrap_or(0)
                );
                self.status = self.hk_note.clone();
            }
            "save" => {
                self.hk_profile.validate()?;
                let path = if self.hk_path.trim().is_empty() {
                    home().join("hotkey-profile.json")
                } else {
                    PathBuf::from(&self.hk_path)
                };
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent).msg()?;
                }
                self.hk_profile.save(&path)?;
                let path_str = path.display().to_string();
                let _ = crate::engine_cli::settings_command(&[
                    "--settings-set".to_owned(),
                    format!("hotkeys.profile_path={path_str}"),
                ])?;
                let _ = self
                    .mcp
                    .load_studio_hotkey_profile(&serde_json::json!({"path": path_str}))?;
                self.hk_note = "Saved and activated hotkey profile.".into();
                self.status = self.hk_note.clone();
            }
            "load" => {
                let path = PathBuf::from(&self.hk_path);
                let loaded = crate::hotkey_macros::Profile::load(&path)?;
                self.hk_profile = loaded;
                let _ = self
                    .mcp
                    .load_studio_hotkey_profile(&serde_json::json!({"path": self.hk_path}))?;
                self.hk_note = format!(
                    "Loaded {} binding(s), {} macro(s), {} rule(s).",
                    self.hk_profile.bindings.len(),
                    self.hk_profile.macros.len(),
                    self.hk_profile.rules.len()
                );
            }
            _ if action.starts_with("del_binding:") => {
                let idx = action["del_binding:".len()..].parse::<usize>().unwrap_or(usize::MAX);
                if idx < self.hk_profile.bindings.len() {
                    let removed = self.hk_profile.bindings.remove(idx);
                    self.hk_note = format!("Removed binding {}.", removed.stroke);
                }
            }
            _ if action.starts_with("edit:") => {
                self.hk_editing = action["edit:".len()..].into();
                self.all = true;
            }
            _ => {}
        }
        Ok(())
    }
}
